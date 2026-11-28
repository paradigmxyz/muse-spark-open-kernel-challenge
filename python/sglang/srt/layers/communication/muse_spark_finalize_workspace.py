"""Push buffers the Muse Spark MoE finalize writes its partial sums into.

``FinalizePushWorkspace`` borrows CustomAllReduceV2 push buffers for the fused
decode finalize + all-reduce (``FusedPostExpertNormWeightedSumTRTLLM`` in
``sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce``).
``SpExpertPushWorkspace`` is the SP prefill experts' reduce-scatter target.
"""

import torch
import torch.distributed as dist


class FinalizePushWorkspace:
    """Borrow TP push buffers before capture; dependency-ordered launches only."""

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
        self.fallback_logged = False
        self.fusion_logged = False

    def uses_one_shot_push(self, num_tokens: int) -> bool:
        return self.communicator.uses_one_shot_push(num_tokens * self.hidden_dim * 2)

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
        if self.world_size > 4 and not self.uses_one_shot_push(num_tokens):
            return False
        if self.communicator.uses_two_shot_push(num_tokens * self.hidden_dim * 2):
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
                or self.uses_one_shot_push(num_tokens)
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


class SpExpertPushWorkspace:
    """Symmetric receive buffer for the SP experts' reduce-scatter, filled by the
    finalize pushing each token's partial sum to the rank that owns its row.

    Layout per rank: [2 parities][source rank][capacity][hidden] rows, then one
    int32 flag per row. A pushed row's flag is the call's epoch, so rows of
    tokens a source had no route for need no zeroing; parity alternates per call,
    so a row is rewritten only after the barrier of the call in between.
    """

    def __init__(self, group):
        self.group = group
        self.capacity = 0
        self.row_bytes = 0
        self.epoch = 0
        self.disabled = False
        self.buffer = None
        self.handle = None
        self.peer_ptrs = None
        # Smaller buffers stay alive: peers may still be mapping them.
        self._retired = []

    def reserve(self, rows: int, hidden: int, dtype: torch.dtype) -> bool:
        """Grow to `rows` per source if needed; collective, same args on every rank."""
        if self.disabled:
            return False
        row_bytes = hidden * dtype.itemsize
        if rows <= self.capacity and row_bytes == self.row_bytes:
            return True
        import torch.distributed._symmetric_memory as symm_mem

        world = self.group.world_size
        capacity = max(rows, self.capacity)
        nbytes = 2 * world * capacity * (row_bytes + 4)
        try:
            buffer = symm_mem.empty(nbytes, dtype=torch.uint8, device="cuda")
            handle = symm_mem.rendezvous(buffer, self.group.device_group.group_name)
            ok = True
        except RuntimeError:
            ok = False
        everyone = [None] * world
        dist.all_gather_object(everyone, ok, group=self.group.cpu_group)
        if not all(everyone):
            self.disabled = True
            return False
        # Zero flags never match an epoch; peers write only after this rank's
        # next expert-input gather, which the stream orders after this fill.
        buffer.zero_()
        if self.buffer is not None:
            self._retired.append((self.buffer, self.handle))
        self.buffer, self.handle = buffer, handle
        self.capacity, self.row_bytes = capacity, row_bytes
        self.peer_ptrs = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=buffer.device
        )
        return True

    def flags_offset(self) -> int:
        return 2 * self.group.world_size * self.capacity * self.row_bytes

    def next_epoch(self) -> int:
        """A fresh nonzero flag value; its parity selects the half of the buffer."""
        self.epoch = self.epoch % (2**31 - 1) + 1
        return self.epoch

    def slot_row(self, epoch: int, source: int) -> int:
        return ((epoch & 1) * self.group.world_size + source) * self.capacity
