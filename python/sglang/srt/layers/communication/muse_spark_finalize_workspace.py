"""Borrowed CustomAllReduceV2 push buffers for the fused Muse Spark MoE finalize + all-reduce.

The kernel is ``FusedPostExpertNormWeightedSumTRTLLM`` in
``sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce``.
"""

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

TWO_SHOT_MAX_TOKENS = 256


class FinalizePushWorkspace:
    """Borrow TP push buffers before capture; dependency-ordered launches only."""

    one_shot_gate_required = False

    def __init__(
        self,
        communicator,
        device_group: dist.ProcessGroup,
        hidden_dim=4096,
        *,
        multicast=False,
    ):
        self.communicator = communicator  # Keep the allocation owner alive.
        self.group = device_group
        self.rank = communicator.rank
        self.world_size = communicator.world_size
        self.device = communicator.device
        self.sm_count = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        self.hidden_dim = hidden_dim
        self.slot_bytes = communicator.max_push_size
        self.peers = communicator._push_workspaces
        self.counter = communicator._push_counter
        self.multicast = multicast
        self.multicast_ptr = communicator._push_multicast_ptr
        config = (
            self.controller_count,
            self.slot_bytes,
            self.sm_count,
            hidden_dim,
            multicast,
        )
        configs = [None] * self.world_size
        dist.all_gather_object(configs, config, group=communicator.group)
        if any(peer != config for peer in configs):
            raise ValueError(
                "Finalize AR workspace configuration must match across ranks"
            )
        if multicast and not communicator.has_multicast:
            raise ValueError(
                "Finalize multicast requires a multicast-capable push workspace"
            )
        if not 0 < self.controller_count <= self.sm_count:
            raise ValueError("Unsupported finalize AR controller budget")
        if hidden_dim <= 0 or hidden_dim % 256 or self.slot_bytes < hidden_dim * 2:
            raise ValueError(
                "Finalize push requires H divisible by 256 and sufficient buffer capacity"
            )
        self.max_tokens = min(384, self.slot_bytes // (hidden_dim * 2))
        self.one_shot_capacity = min(16, self.max_tokens)
        self.one_shot_gate_required = (
            self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] == 9
        )
        self.one_shot_validated_shapes: frozenset[int] = frozenset()
        self.one_shot_gate_complete = False
        # Two-shot slots hold M * H / world partials plus as many reduced values.
        self.two_shot_capacity = 0
        if (
            envs.SGLANG_ENABLE_MUSE_SPARK_FINALIZE_TWO_SHOT.get()
            and self.world_size > 4
            and hidden_dim % (self.world_size * 8) == 0
        ):
            self.two_shot_capacity = min(
                TWO_SHOT_MAX_TOKENS,
                self.slot_bytes // (hidden_dim // self.world_size * 4),
            )
        # Off until prepare_finalize_two_shot validates it bit for bit, so a
        # skipped or failed startup gate keeps the separate finalize + stock AR.
        self.two_shot_max_tokens = 0
        self.two_shot_validated_shapes: frozenset[int] = frozenset()
        self.two_shot_gate_complete = False
        self.max_tokens = max(self.max_tokens, self.two_shot_capacity)
        self.fallback_logged = False
        self.fusion_logged = False

    def one_shot_candidate(self, num_tokens: int) -> bool:
        # Storage may also serve projection sharding. Capacity alone must never
        # lift TP8's tuned 128 KiB one-shot limit (M=16 at H=4096, BF16).
        return num_tokens > 0 and self.communicator.uses_one_shot_push(
            num_tokens * self.hidden_dim * 2
        )

    def uses_one_shot_push(self, num_tokens: int) -> bool:
        return self.one_shot_candidate(num_tokens) and (
            not self.one_shot_gate_required
            or num_tokens in self.one_shot_validated_shapes
        )

    def uses_two_shot_fusion(self, num_tokens: int) -> bool:
        """Only shapes approved by every layer sharing this workspace may run."""
        return (
            0 < num_tokens <= self.two_shot_max_tokens
            and num_tokens in self.two_shot_validated_shapes
            and not self.one_shot_candidate(num_tokens)
        )

    def can_fuse(self, tp_group, num_tokens: int) -> bool:
        """Use custom AR storage while respecting explicit algorithm overrides.

        Fusion has a different crossover from a standalone AR launch. Allow
        push through 384 tokens when its allocated slot fits, even if ordinary
        CUDA-graph AR would select pull above its 288-token crossover (H=4096),
        but not where the standalone AR would pick 2shot_push.
        No standalone AR thresholds or buffer allocations are changed.
        """
        if (
            torch.compiler.is_compiling()
            or self.communicator is not tp_group.ca_comm
            or self.communicator.disabled
            or not 0 < num_tokens <= self.max_tokens
        ):
            return False
        two_shot = self.uses_two_shot_fusion(num_tokens)
        if (
            (self.world_size > 4 or self.one_shot_gate_required)
            and not two_shot
            and not self.uses_one_shot_push(num_tokens)
        ):
            return False
        if not two_shot and self.communicator.uses_two_shot_push(
            num_tokens * self.hidden_dim * 2
        ):
            return False
        output = (
            self.peers[self.rank]
            .view(torch.bfloat16)
            .view(-1)[: num_tokens * self.hidden_dim]
            .view(num_tokens, self.hidden_dim)
        )
        return (
            not tp_group._can_use_flashinfer_allreduce(output)
            and tp_group._resolve_outplace_all_reduce_method(output) == "ca"
            and (
                self.communicator.override_algo is None
                or (not two_shot and self.uses_one_shot_push(num_tokens))
            )
        )

    @property
    def controller_count(self) -> int:
        return self.counter.numel()

    def validate(self, output: torch.Tensor, cluster_size: int = 1) -> None:
        if (
            output.device != self.device
            or output.dtype != torch.bfloat16
            or output.ndim != 2
            or output.shape[1] != self.hidden_dim
            or output.shape[0] > self.max_tokens
            or not output.is_contiguous()
            or output.data_ptr() % 16
        ):
            raise ValueError("Unsupported output for finalize push workspace")
        if cluster_size not in (1, 2, 4, 8, 16) or cluster_size > self.sm_count:
            raise ValueError("Unsupported cluster size")

        if output.shape[0] == 0:
            raise ValueError("Finalize push requires M>0")
        if (
            (self.world_size > 4 or self.one_shot_gate_required)
            and not self.uses_one_shot_push(output.shape[0])
            and not self.uses_two_shot_fusion(output.shape[0])
        ):
            raise ValueError(
                "Finalize TP>4 requires the one-shot or two-shot push range; "
                "use standalone finalize and the original TP all-reduce"
            )
        if cluster_size > 1 and output.shape[0] * cluster_size > self.controller_count:
            raise ValueError(
                "Single-token clusters require M * C <= controller_count; use C=1 otherwise"
            )

    def arguments(self) -> tuple:
        import cutlass
        from cutlass.cute.runtime import make_ptr

        return (
            tuple(make_ptr(cutlass.Uint32, p.data_ptr()) for p in self.peers),
            make_ptr(cutlass.Uint32, self.counter.data_ptr()),
            cutlass.Int32(self.rank),
            cutlass.Int32(self.slot_bytes // 4),
            make_ptr(cutlass.Uint32, self.peers[self.rank].data_ptr()),
            make_ptr(
                cutlass.Uint32, self.multicast_ptr or self.peers[self.rank].data_ptr()
            ),
        )
