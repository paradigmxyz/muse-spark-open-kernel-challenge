"""Packed NVFP4 routed experts for Muse Spark, on public SGLang + FlashInfer.

Muse applies an RMSNorm to each expert's output *before* the top-k weighted sum.
The fused TRT-LLM MoE kernel folds GEMM2 and that combine together, so the norm
has nowhere to go. We therefore ask the kernel for its un-combined output
(``do_finalize=False``) and run a CuTeDSL unpermute -> norm -> weighted-sum
implementation built on public CUDA Python and CUTLASS APIs.

Weight allocation and scale processing come from the public ModelOpt quant
method, with Muse's gated TRT-LLM alignment substituted through an instance
hook; the GEMMs come from public FlashInfer. The Torch finalize below remains
as the no-post-norm fallback and reference.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    fused_norm_fp4_quant,
    fused_norm_fp4_quant_static,
)
from sglang.kernels.ops.moe.muse_spark_decode_moe import (
    muse_spark_decode_moe,
    muse_spark_decode_moe_supported,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
    push_reduce_rows,
)
from sglang.kernels.ops.moe.muse_spark_prefill_moe import (
    muse_spark_prefill_moe_supported,
)
from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
    SpExpertPushWorkspace,
)
from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils.common import get_device_capability, is_cuda

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
        FinalizePushWorkspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

# 1 / (fp8_e4m3_max * 6)
_NVFP4_PER_TOKEN_SCALE_INV = 1.0 / (448.0 * 6.0)

_MARLIN_SHAPE_ALIGNMENT = 64
_MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
# Largest batch for the decode-size expert kernels. With their SM90 hot-expert
# (wgmma) path they measured faster than Marlin, or level (uniform T = 768), at
# every T up to 1024 on H200 under EP8. Without it they win up to T = 256;
# above, skewed batches favor Marlin's m-blocked tiles.
_DECODE_MOE_MAX_TOKENS = 1024
_DECODE_MOE_MAX_TOKENS_NO_WGMMA = 256
# From this many routes per expert on, dequantizing the local experts to BF16
# once and running grouped BF16 GEMMs beats Marlin's W4A16 GEMM. Measured
# crossover on H200 with 4096 x 4096 experts: 200-250; re-measure for other shapes.
_DEQUANT_PREFILL_MIN_ROUTES_PER_EXPERT = 256
# Same for the SM90 path that decodes the NVFP4 weights inside the grouped GEMMs:
# measured on H200 against Marlin at T = 1025-8191 (break-even near 48 routes)
# and the decode-size kernels at T <= 1024 (faster there).
_FUSED_PREFILL_MIN_ROUTES_PER_EXPERT = 64
# Sorted rows per grouped GEMM call and BF16 expert weight bytes dequantized
# at once; with the FP32 output accumulator they bound the path's scratch.
_DEQUANT_PREFILL_ROWS_PER_CHUNK = 2048
_DEQUANT_PREFILL_WEIGHT_BYTES = 256 << 20
# EP load balancing on that path: experts a rank borrows per layer at most (27 MiB
# of NVFP4 each at 4096 x 4096), and the rows' worth of time a borrowed expert
# costs a rank, also charged once to each rank that leaves the plain path. The
# cost was the best of 512-3072 over nine routings on 8xH200 (a borrowed expert
# measured ~0.2-0.3 ms, a row ~0.11-0.16 us); re-measure for other shapes.
_EP_REBALANCE_MAX_RECEIVED = 8
_EP_REBALANCE_EXPERT_COST_ROWS = 1024
# The same cost on the SM90 path, where a borrowed expert is not dequantized:
# the best of 256, 512 and 1024 over eight routings on 8xH200.
_EP_REBALANCE_FUSED_EXPERT_COST_ROWS = 512


def sorted_route_bounds(expert_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """bounds[e] = the number of ids below e, for e in 0..num_experts (padding is -1):
    where expert e's run starts in the stably sorted ids. A running count rather
    than a search of the sorted ids, so it is ready before the sort is."""
    # Unit-wide bins from -1 count exactly; histc's shared-memory histogram beats
    # a scatter_add of ones, whose atomics all hit these few bins.
    counts = torch.histc(
        expert_ids.float(), bins=num_experts + 1, min=-1, max=num_experts
    )
    return counts.long().cumsum(0)


def plan_ep_rebalance(
    counts: list[int],
    *,
    num_ranks: int,
    max_received: int,
    expert_cost_rows: int = _EP_REBALANCE_EXPERT_COST_ROWS,
) -> list[list[int]]:
    """Moves [expert, helper rank, lo, hi] that bring the busiest EP ranks down,
    taking the tails of their hottest experts' rows; empty if not worth it.

    counts[e] is expert e's routed rows; experts are split evenly and in order
    across ranks. The helper computes rows lo:hi of the expert's rows and the
    owner keeps those below the lowest lo. Bisects for the lowest per-rank
    load the greedy plan reaches. Pure and deterministic: every rank plans the same.
    """
    per_rank = len(counts) // num_ranks
    load = [sum(counts[r * per_rank : (r + 1) * per_rank]) for r in range(num_ranks)]
    best, best_max = [], max(load)
    low, high = -(-sum(load) // num_ranks), best_max - expert_cost_rows
    while low <= high:
        target = (low + high) // 2
        moves, reached = _plan_ep_moves(
            counts, load, per_rank, max_received, expert_cost_rows, target
        )
        if reached <= target:
            best, best_max = moves, reached
            high = target - expert_cost_rows // 4
        else:
            low = target + expert_cost_rows // 4
    return best


def _plan_ep_moves(
    counts: list[int],
    load: list[int],
    per_rank: int,
    max_received: int,
    expert_cost_rows: int,
    target: int,
) -> tuple[list[list[int]], int]:
    """Greedy moves from the busiest to the least-loaded rank toward `target`,
    and the highest load reached. A rank is charged expert_cost_rows once when
    it first gives or takes rows and again per expert it borrows."""
    num_ranks = len(load)
    load = list(load)
    keep = list(counts)
    received = [0] * num_ranks
    involved = [False] * num_ranks
    moves = []
    last_moves = {}
    while True:
        # First maxima and minima, as max/min over the ranks would pick.
        busiest = load.index(max(load))
        helper = -1
        for rank in range(num_ranks):
            if received[rank] < max_received and (
                helper < 0 or load[rank] < load[helper]
            ):
                helper = rank
        if helper < 0:
            break
        first = busiest * per_rank
        rank_keep = keep[first : first + per_rank]
        expert = first + rank_keep.index(max(rank_keep))
        # The expert's last move took the rows just above the ones left.
        last = last_moves.get(expert)
        if last is not None and last[1] != helper:
            last = None
        cost = 0 if last is not None else expert_cost_rows * (2 - involved[helper])
        owner_cost = expert_cost_rows * (1 - involved[busiest])
        rows = min(
            load[busiest] + owner_cost - target,
            target - load[helper] - cost,
            keep[expert],
        )
        if rows < expert_cost_rows // 8:
            break
        keep[expert] -= rows
        if last is not None:
            last[2] = keep[expert]
        else:
            last_moves[expert] = [expert, helper, keep[expert], keep[expert] + rows]
            moves.append(last_moves[expert])
            received[helper] += 1
        load[busiest] += owner_cost - rows
        load[helper] += rows + cost
        involved[busiest] = involved[helper] = True
    return moves, max(load)


@functools.cache
def _ipc_manager():
    from sglang.kernels.ops.communication.all_reduce import IPCManager

    return IPCManager()


@functools.cache
def _cuda_runtime():
    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    return CudaRTLibrary()


def _exchange_peer_pointers(
    tensors: tuple[torch.Tensor, ...],
    group: Optional[GroupCoordinator] = None,
) -> Optional[list[list[int]]]:
    """Map every `group` (default: MoE EP) rank's `tensors` into this process via
    CUDA IPC; returns [tensor][rank] device addresses, or None on every rank unless
    all ranks can."""
    import torch.distributed as dist

    from sglang.srt.distributed.parallel_state import (
        get_moe_ep_group,
        in_the_same_node_as,
    )
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    if group is None:
        group = get_moe_ep_group()
    ptrs = [t.data_ptr() for t in tensors]
    handles = None
    # cudaIpc maps only cudaMalloc memory (not expandable segments) within a node.
    if (
        all(in_the_same_node_as(group.cpu_group, source_rank=0))
        and all(t.is_contiguous() for t in tensors)
        and not any(is_vmm_pointer(p) for p in ptrs)
    ):
        handles = [(list(h), int(o)) for h, o in _ipc_manager().batch_get_handles(ptrs)]
    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, handles, group=group.cpu_group)
    peers = None
    if all(h is not None for h in gathered):
        try:
            peers = [
                ptrs
                if rank == group.rank_in_group
                else list(_ipc_manager().batch_open_handles(h))
                for rank, h in enumerate(gathered)
            ]
        except RuntimeError:
            peers = None
    opened = [None] * group.world_size
    dist.all_gather_object(opened, peers is not None, group=group.cpu_group)
    if not all(opened):
        return None
    return [list(per_tensor) for per_tensor in zip(*peers)]


@functools.cache
def _sp_push_workspace(group: GroupCoordinator) -> SpExpertPushWorkspace:
    return SpExpertPushWorkspace(group)


def _resolve_moe_runner_backend():
    backend = get_moe_runner_backend()
    if not backend.is_auto():
        return backend
    if is_cuda() and (8, 0) <= get_device_capability() < (10, 0):
        return MoeRunnerBackend.MARLIN
    return MoeRunnerBackend.FLASHINFER_TRTLLM


class _DirectDispatcher:
    """Stand-in for a FusedMoE token dispatcher.

    ``process_weights_after_loading`` hands the activation scales to
    ``layer.dispatcher`` so an all-to-all backend can quantize before dispatch.
    We invoke the kernel directly on a single node, so there is nothing to
    configure -- the scales are read straight off the layer in ``forward``.
    """

    local_expert_mapping = None

    def set_quant_config(self, quant_config: dict) -> None:
        self.quant_config = quant_config


class MuseSpark1xFp4Experts(nn.Module):
    """Routed experts held as packed NVFP4 and executed by the TRT-LLM kernel.

    Weight *preparation* is delegated to the public ModelOpt method with Muse's
    gated aligner; only the forward is hand-written, because of the
    post-expert norm.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        num_local_experts: int,
        local_expert_offset: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        quant_config: QuantizationConfig,
        params_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        # create_weights sizes the activation scales from ``num_experts``, so it
        # must be the LOCAL count; the kernel separately wants the global count.
        self.num_experts = num_local_experts
        self.global_num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size
        self.top_k = top_k
        self.params_dtype = params_dtype or torch.get_default_dtype()
        self.quant_config = quant_config
        self.moe_runner_backend = _resolve_moe_runner_backend()
        # SwiGLU, and no routed_scaling here -- Muse folds its route_scale into
        # the topk weights before they reach us.
        self.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            runner_backend=self.moe_runner_backend,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            top_k=top_k,
            num_fused_shared_experts=0,
            params_dtype=self.params_dtype,
            routing_method_type=1,
            activation="silu",
            is_gated=True,
            routed_scaling_factor=1.0,
            inplace=False,
        )
        self.dispatcher = _DirectDispatcher()

        capability = get_device_capability() if is_cuda() else None
        self.use_marlin = self.moe_runner_backend.is_marlin()
        self._sm_major = capability[0] if capability is not None else 0
        if not self.use_marlin and capability is not None and capability < (10, 0):
            raise ValueError(
                f"--moe-runner-backend {self.moe_runner_backend.value} needs a "
                f"Blackwell (SM100+) device for packed NVFP4 experts, but this "
                f"device reports SM{capability[0]}{capability[1]}. Launch with "
                "--moe-runner-backend marlin, or with auto, which selects marlin "
                "on SM80-SM90."
            )
        if self.use_marlin:
            assert hidden_size % _MARLIN_SHAPE_ALIGNMENT == 0, (
                f"NVFP4 Marlin MoE needs expert hidden_size divisible by "
                f"{_MARLIN_SHAPE_ALIGNMENT}, got {hidden_size}. Gated NVFP4 Marlin "
                "preparation asserts on the unpadded shape instead of padding."
            )
            assert intermediate_size % _MARLIN_SHAPE_ALIGNMENT == 0, (
                f"NVFP4 Marlin MoE needs moe_intermediate_size divisible by "
                f"{_MARLIN_SHAPE_ALIGNMENT}, got {intermediate_size}. Gated NVFP4 "
                "Marlin preparation asserts on the unpadded shape instead of "
                "padding."
            )
        self._use_decode_moe = self.use_marlin and muse_spark_decode_moe_supported(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=self.params_dtype,
        )
        self._decode_moe_max_tokens = (
            _DECODE_MOE_MAX_TOKENS
            if self._sm_major == 9
            else _DECODE_MOE_MAX_TOKENS_NO_WGMMA
        )
        # On SM90 every batch runs on the decode-size kernels (they also take
        # 1025-2047 tokens, measured 10-34% faster than Marlin there on H200) or
        # the fused prefill kernels, so the experts' NVFP4 words are permuted
        # after loading into the bit order those decode with fewest instructions
        # (to_decode_order). Marlin and the BF16 dequant cannot read that order.
        self.nvfp4_decode_order = (
            self._use_decode_moe
            and self._sm_major == 9
            and muse_spark_prefill_moe_supported(
                hidden_size, intermediate_size, torch.cuda.current_device()
            )
        )

        # post_expert_norm is unknown until set_post_expert_norm; start with the
        # OSS default (standard, eps=1e-8) and rebuild when the real module arrives.
        self._post_expert_norm: Optional[nn.Module] = None
        self._post_expert_norm_eps = 1e-8
        self._post_expert_norm_weight_first = True
        self._fused_finalize_op = (
            None
            if self.use_marlin
            else FusedPostExpertNormWeightedSumTRTLLM(
                topk=top_k, hidden_dim=hidden_size, eps=1e-8, weight_first=False
            )
        )
        self.register_buffer("_post_expert_norm_weight", None, persistent=False)

        expert_map = None
        if num_local_experts != num_experts:
            start = local_expert_offset
            expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
            expert_map[start : start + num_local_experts] = torch.arange(
                num_local_experts, dtype=torch.int32
            )
        self.register_buffer("_expert_map", expert_map, persistent=False)
        self._ep_local_ptrs: Optional[list[int]] = None
        self._ep_peer_ptrs: Optional[list[list[int]]] = None
        self._ep_stream: Optional[torch.cuda.Stream] = None
        self._gather_stream: Optional[torch.cuda.Stream] = None

        self.quant_method = MuseSparkNvFp4FusedMoEMethod(quant_config)
        if not self.use_marlin and not self.quant_method.enable_flashinfer_trtllm_moe:
            raise ValueError(
                "Packed NVFP4 experts need the FlashInfer TRT-LLM MoE backend, "
                "which prepares the shuffled FP4 weights this forward reads. "
                "Launch with --moe-runner-backend flashinfer_trtllm."
            )
        self.quant_method._moe_runner_backend = self.moe_runner_backend
        self.quant_method.create_weights(
            layer=self,
            num_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=self.params_dtype,
            extra_weight_attrs={},
        )
        if self.use_marlin:
            self.w13_blockscale_swizzled = None
            self.w2_blockscale_swizzled = None

    @torch.no_grad()
    def set_post_expert_norm(self, post_expert_norm: Optional[nn.Module]) -> None:
        """Cache the effective weight and norm form for the fused finalize.

        Which form applies is selected by ``use_ffn_learnable_scales`` in the
        model config (see ``models/muse_spark.py``): ``True`` selects
        ``MuseSpark1xRMSNormWithInputScale`` (weight-first,
        ``rms_norm(weight*x)``), ``False`` selects ``MuseSpark1xRMSNorm``
        (standard, ``rms_norm(x) * weight``). The released checkpoint sets
        ``True``, so deriving the form here is robustness rather than a
        behaviour change for it; a ``False`` export would previously have been
        mis-scaled by the hardcoded weight-first form.

        ``post_expert_norm`` is *not* registered as a submodule — it already
        belongs to the parent block, so registering it here would duplicate its
        weight in ``state_dict`` and create a reference cycle.
        """
        if post_expert_norm is None:
            # Bypass nn.Module.__setattr__ so None (and later the module) are
            # not treated as submodules.
            object.__setattr__(self, "_post_expert_norm", None)
            self._post_expert_norm_weight = None
            return
        # Lazy import to avoid circular import at module load.
        from sglang.srt.layers.muse_spark.muse_spark_layers import (
            MuseSpark1xRMSNormWithInputScale,
        )

        weight = post_expert_norm._get_effective_weight()
        if weight is None:
            weight = torch.ones(
                self.hidden_size,
                dtype=torch.bfloat16,
                device=self.gate_up_proj.device,
            )
        object.__setattr__(self, "_post_expert_norm", post_expert_norm)
        self._post_expert_norm_weight = weight.detach().to(torch.bfloat16)
        eps = float(getattr(post_expert_norm, "eps", 1e-8))
        weight_first = isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)
        self._post_expert_norm_eps = eps
        self._post_expert_norm_weight_first = weight_first
        # Rebuild the fused op with the correct eps/weight_first; the old
        # op (wrong form) is discarded so it cannot silently mis-scale.
        if self._fused_finalize_op is not None and (
            self._fused_finalize_op.eps != eps
            or self._fused_finalize_op.weight_first != weight_first
        ):
            self._fused_finalize_op = FusedPostExpertNormWeightedSumTRTLLM(
                topk=self.top_k,
                hidden_dim=self.hidden_size,
                eps=eps,
                weight_first=weight_first,
            )

    def _pre_norm_weight(self, pre_expert_norm: nn.Module) -> Optional[torch.Tensor]:
        weight = pre_expert_norm._get_effective_weight()
        cached = getattr(self, "_pre_norm_weight_cache", (None, None))
        if cached[0] is not weight:
            cached = (
                weight,
                None if weight is None else weight.to(torch.bfloat16).contiguous(),
            )
            self._pre_norm_weight_cache = cached
        return cached[1]

    def forward_dispatched(
        self,
        dispatch_output: FlashinferDispatchOutput,
        post_expert_norm: Optional[nn.Module],
    ) -> FlashinferCombineInput:
        """Run expert-owned SP rows and build the BF16 A2A combine payload."""
        if self.use_marlin:
            raise ValueError(
                "Muse Spark sequence-parallel prefill dispatches the routed "
                "experts through the TRT-LLM FP4 MoE runner, which needs a "
                f"Blackwell (SM100+) device; this device reports SM{self._sm_major}x "
                "and resolved the Marlin W4A16 backend. Launch without "
                "sequence-parallel prefill on SM80-SM90."
            )
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
            FlashInferTrtllmFp4MoeQuantInfo,
            flashinfer_trtllm_deferred_finalize_context,
            fused_experts_none_to_flashinfer_trtllm_fp4,
        )
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferCombineInput,
        )

        quant_info = FlashInferTrtllmFp4MoeQuantInfo(
            w13_weight=self.gate_up_proj,
            w2_weight=self.down_proj,
            w13_weight_scale=self.gate_up_proj_weight_scale,
            w2_weight_scale=self.down_proj_weight_scale,
            g1_scale_c=self.g1_scale_c,
            g1_alphas=self.g1_alphas,
            g2_alphas=self.g2_alphas,
            w13_input_scale_quant=self.w13_input_scale_quant,
            global_num_experts=self.global_num_experts,
            local_expert_offset=self.local_expert_offset,
            local_num_experts=self.num_local_experts,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            routing_method_type=1,
            use_per_token_activation=self.quant_config.use_per_token_activation,
            gemm1_alpha=getattr(self, "gemm1_alpha", None),
            gemm1_beta=getattr(self, "gemm1_beta", None),
            gemm1_clamp_limit=getattr(self, "gemm1_clamp_limit", None),
        )
        with flashinfer_trtllm_deferred_finalize_context():
            runner_output = fused_experts_none_to_flashinfer_trtllm_fp4(
                dispatch_output,
                quant_info,
                self.moe_runner_config,
                use_routed_topk=True,
            )
        deferred_output = runner_output.hidden_states
        if not isinstance(deferred_output, FlashInferTrtllmDeferredFinalizeOutput):
            raise TypeError(
                "Muse Spark SP prefill requires deferred TRTLLM FP4 output, got "
                f"{type(deferred_output).__name__}."
            )
        combine_payload = self._finalize_deferred_output(
            deferred_output,
            num_tokens=dispatch_output.hidden_states.shape[0],
            post_expert_norm=post_expert_norm,
            out_dtype=torch.bfloat16,
        )
        return FlashinferCombineInput(combine_payload)

    def _finalize_deferred_output(
        self,
        deferred_output,
        *,
        num_tokens: int,
        post_expert_norm: Optional[nn.Module],
        out_dtype: torch.dtype,
        ar_workspace: FinalizePushWorkspace | None = None,
    ) -> torch.Tensor:
        use_fused = (
            self._post_expert_norm is not None
            and self._post_expert_norm is post_expert_norm
            and self._post_expert_norm_weight is not None
        )
        if not use_fused and post_expert_norm is not None:
            self.set_post_expert_norm(post_expert_norm)
            use_fused = self._post_expert_norm_weight is not None

        if not use_fused or post_expert_norm is None:
            output = finalize_with_post_expert_norm(
                gemm2_out=deferred_output.gemm2_out,
                expert_weights=deferred_output.expert_weights,
                expanded_idx_to_permuted_idx=(
                    deferred_output.expanded_idx_to_permuted_idx
                ),
                num_tokens=num_tokens,
                hidden_size=self.hidden_size,
                top_k=deferred_output.top_k,
                post_expert_norm=post_expert_norm,
                out_dtype=out_dtype,
            )

            if ar_workspace is not None:
                torch.distributed.all_reduce(output, group=ar_workspace.group)
            return output

        output = torch.empty(
            num_tokens,
            self.hidden_size,
            dtype=torch.bfloat16,
            device=deferred_output.gemm2_out.device,
        )
        self._fused_finalize_op(
            gemm2_output=deferred_output.gemm2_out,
            expert_weights=deferred_output.expert_weights,
            expanded_idx_to_permuted_idx=(deferred_output.expanded_idx_to_permuted_idx),
            rms_norm_weight=self._post_expert_norm_weight,
            output=output,
            ar_workspace=ar_workspace,
        )
        return output.to(out_dtype)

    def _marlin_expert_outputs(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local routes; finalization skips undefined inactive slots."""
        if self._use_decode_moe and (
            self.nvfp4_decode_order
            or hidden_states.shape[0] <= self._decode_moe_max_tokens
        ):
            return muse_spark_decode_moe(
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                expert_map=self._expert_map,
                w13=self.w13_weight,
                w13_scale=self.w13_weight_scale,
                w13_global_scale=self.w13_weight_scale_2,
                w2=self.w2_weight,
                w2_scale=self.w2_weight_scale,
                w2_global_scale=self.w2_weight_scale_2,
                decode_order=self.nvfp4_decode_order,
            )
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        hidden_states = hidden_states.contiguous()
        num_tokens, size_k = hidden_states.shape
        topk = topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        gemm1_n = 2 * size_n
        expert_map = self._expert_map

        local_topk_ids = topk_ids.to(torch.int32)
        if expert_map is not None:
            local_topk_ids = _map_topk_ids_to_local_experts(local_topk_ids, expert_map)
        local_topk_ids = local_topk_ids.contiguous()
        topk_weights = topk_scores.to(torch.float32).contiguous()

        # Under EP only 1/ep_size of the routes are local, so size blocks by the
        # expected routes per expert across all experts, not per local expert.
        routes_per_expert = num_tokens * topk / self.global_num_experts
        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            if routes_per_expert / block_size_m < 0.9:
                break

        if num_tokens == 1 and topk <= 32 and expert_map is None:
            from sglang.kernels.ops.moe.moe_align_single_token import (
                moe_align_single_token,
            )

            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                moe_align_single_token(
                    local_topk_ids, block_size_m, return_inactive_prefix_count=True
                )
            )
        else:
            align_num_experts = (
                self.global_num_experts
                if expert_map is not None
                else self.num_local_experts
            )
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                local_topk_ids,
                block_size_m,
                align_num_experts,
                return_inactive_prefix_count=expert_map is None,
            )

        # Both aligners emit ascending block IDs with inactive blocks first;
        # no expert remapping occurs after this ordering is established.
        workspace = marlin_make_workspace(hidden_states.device, max_blocks_per_sm=4)
        cache2 = torch.empty(
            (num_tokens * topk, size_n),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cache13 = torch.empty(
            (num_tokens * topk * max(gemm1_n, size_k),),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cache1 = cache13[: num_tokens * topk * gemm1_n].view(-1, gemm1_n)
        cache3 = cache13[: num_tokens * topk * size_k].view(-1, size_k)

        cache1 = moe_wna16_marlin_gemm(
            hidden_states,
            cache1,
            self.w13_weight,
            None,
            self.w13_weight_scale,
            self.w13_weight_scale_2,
            None,
            None,
            None,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=topk,
            mul_topk_weights=False,
            is_ep=expert_map is not None,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=num_tokens,
            size_n=gemm1_n,
            size_k=size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=expert_map is None,
        )
        silu_and_mul(
            cache1.view(-1, gemm1_n),
            cache2,
            expert_ids=local_topk_ids.view(-1),
            expert_step=1,
        )
        return moe_wna16_marlin_gemm(
            cache2,
            cache3,
            self.w2_weight,
            None,
            self.w2_weight_scale,
            self.w2_weight_scale_2,
            None,
            None,
            None,
            workspace,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights,
            moe_block_size=block_size_m,
            top_k=1,
            mul_topk_weights=False,
            is_ep=expert_map is not None,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=num_tokens * topk,
            size_n=size_k,
            size_k=size_n,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=expert_map is None,
        ).view(num_tokens, topk, size_k), local_topk_ids

    def _forward_marlin(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
        input_shard: Optional[torch.Tensor] = None,
        input_group: Optional[GroupCoordinator] = None,
        output: Optional[torch.Tensor] = None,
        output_shard: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if post_expert_norm is None:
            raise ValueError(
                "The NVFP4 Marlin fallback requires moe_use_post_expert_norm=True. "
                "Marlin carries one NVFP4 global scale per expert, so "
                "w13_weight_scale_2 is collapsed to its gate column and every "
                "expert output picks up a constant gain 1/r with "
                "r = w3_weight_scale_2 / w1_weight_scale_2. The post-expert "
                "RMSNorm cancels that gain exactly; without it the expert "
                "outputs are mis-scaled per expert. Run this checkpoint on "
                "SM100+ with --moe-runner-backend flashinfer_trtllm instead."
            )
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        if self._post_expert_norm is not post_expert_norm:
            self.set_post_expert_norm(post_expert_norm)
        if self._post_expert_norm_weight is not None and self._use_dequant_prefill(
            hidden_states, topk_ids
        ):
            output = torch.empty_like(hidden_states)
            peers = self._ep_rebalance_peers()
            # Allocated here, outside the eager break, at sizes that do not depend
            # on the routing: a breakable CUDA graph then keeps them in its pool
            # like `output`, and every EP rank captures the same footprint.
            self._dequant_prefill_into(
                hidden_states,
                topk_scores,
                topk_ids,
                output,
                acc=hidden_states.new_empty(hidden_states.shape, dtype=torch.float32),
                weights=hidden_states.new_empty(self._dequant_weights_numel()),
                row_buffer=hidden_states.new_empty(self._dequant_rows_numel()),
                received=(
                    None
                    if peers is None
                    else hidden_states.new_empty(
                        self._ep_received_nbytes(), dtype=torch.uint8
                    )
                ),
                input_shard=input_shard,
                input_group=input_group,
                reduce_out=output_shard,
            )
            return output if output_shard is None else output_shard
        if input_shard is not None:
            input_group.all_gather_into_tensor(hidden_states, input_shard)
        expert_outputs, local_topk_ids = self._marlin_expert_outputs(
            hidden_states, topk_scores, topk_ids
        )
        if self._post_expert_norm_weight is not None:
            return fused_post_expert_norm_weighted_sum(
                expert_outputs,
                topk_scores,
                norm_weight=self._post_expert_norm_weight,
                eps=self._post_expert_norm_eps,
                weight_first=self._post_expert_norm_weight_first,
                slot_expert_ids=local_topk_ids,
                out=output,
            )
        return finalize_identity_with_post_expert_norm(
            expert_outputs=expert_outputs,
            topk_scores=topk_scores,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
        )

    def _use_dequant_prefill(
        self, hidden_states: torch.Tensor, topk_ids: torch.Tensor
    ) -> bool:
        num_tokens, topk = topk_ids.shape
        min_routes = (
            _FUSED_PREFILL_MIN_ROUTES_PER_EXPERT
            if muse_spark_prefill_moe_supported(
                self.hidden_size,
                self.intermediate_size_per_partition,
                hidden_states.device.index,
            )
            else _DEQUANT_PREFILL_MIN_ROUTES_PER_EXPERT
        )
        # Expected, not this rank's, routes: under EP the busiest rank sets the
        # step time, and it holds at least the expected count.
        if (
            num_tokens * topk < min_routes * self.global_num_experts
            or hidden_states.dtype != torch.bfloat16
        ):
            return False
        # Buffers are sized from the routing on the host, so the path runs only
        # eagerly: outside any capture, or as a breakable CUDA graph break.
        return is_in_breakable_cuda_graph() or not (
            torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling()
        )

    @eager_on_graph(capture_stub=lambda *args, **kwargs: None)
    def _dequant_prefill_into(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor,
        acc: torch.Tensor,
        weights: torch.Tensor,
        row_buffer: torch.Tensor,
        received: Optional[torch.Tensor] = None,
        input_shard: Optional[torch.Tensor] = None,
        input_group: Optional[GroupCoordinator] = None,
        reduce_out: Optional[torch.Tensor] = None,
    ) -> None:
        """Large-batch routed experts: grouped BF16 GEMMs over the routes sorted by
        expert, with the local experts' NVFP4 weights decoded to BF16 in the GEMM on
        SM90, or else dequantized to BF16 a few experts at a time.

        The weights are Marlin's own operands and the global scales are applied
        with Marlin's epilogue rounding, so only the FP32 summation order differs.
        Scratch comes from the caller: `acc` is FP32 [T, H] for tokens whose
        routes span chunks; `weights` holds one chunk's BF16 experts, or on SM90
        its GEMM outputs, and `row_buffer` one chunk's rows.
        With `received`, routes of the busiest EP ranks' hottest experts move to
        the least-loaded ranks, which copy those experts' NVFP4 weights into it.
        With `input_shard`, `hidden_states` is still to be all-gathered from it over
        `input_group`; the gather overlaps everything up to the first GEMM input.
        With `reduce_out`, `output` is reduce-scattered over `input_group` into it;
        on SM90 the finalize pushes each token's row to its owner instead.
        """
        from sglang.kernels.ops.quantization.nvfp4_marlin_dequant import (
            nvfp4_marlin_dequant,
        )
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            nvfp4_marlin_restore_global_scale,
        )

        num_tokens, topk = topk_ids.shape
        device = hidden_states.device
        fused = muse_spark_prefill_moe_supported(
            self.hidden_size, self.intermediate_size_per_partition, device.index
        )
        # Before the gather: peers push only after it, and the workspace may grow.
        push = None
        if reduce_out is not None and fused:
            workspace = _sp_push_workspace(input_group)
            if workspace.reserve(reduce_out.shape[0], output.shape[1], output.dtype):
                push = (workspace, workspace.next_epoch())
        gathered = None
        if input_shard is not None:
            gather_stream = self._input_gather_stream()
            gather_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(gather_stream):
                input_group.all_gather_into_tensor(hidden_states, input_shard)
            gathered = torch.cuda.Event()
            gathered.record(gather_stream)
        # Sorted by global expert: each expert's routes are one run of sorted rows,
        # found the same way on every EP rank. Padding ids (-1) sort first.
        flat_ids = topk_ids.view(-1).to(torch.int32)
        bounds = sorted_route_bounds(flat_ids, self.global_num_experts)
        # The chunk plan needs the bounds on the host. Copy them asynchronously and
        # queue the work that does not depend on them, the sort first, before
        # waiting, so the GPU stays busy while the host plans.
        bounds_host = torch.empty(bounds.shape, dtype=bounds.dtype, pin_memory=True)
        bounds_host.copy_(bounds, non_blocking=True)
        bounds_ready = torch.cuda.Event()
        bounds_ready.record()
        sorted_expert_ids, sorted_slots = torch.sort(flat_ids, stable=True)
        if fused:
            self._fused_prefill_into(
                hidden_states=hidden_states,
                topk_scores=topk_scores,
                sorted_slots=sorted_slots,
                bounds_host=bounds_host,
                bounds_ready=bounds_ready,
                output=output,
                acc=acc,
                buffer=weights,
                received=received,
                gathered=gathered,
                push=push,
                rows_per_rank=None if reduce_out is None else reduce_out.shape[0],
            )
            if push is not None:
                self._reduce_pushed_rows(*push, reduce_out)
            elif reduce_out is not None:
                input_group.reduce_scatter_tensor(reduce_out, output)
            return
        # Rows are positions in the sorted order unless this rank's rows move;
        # this rank's experts are one run of it.
        first, num_local = self.local_expert_offset, self.num_local_experts
        positions = torch.arange(sorted_slots.numel(), dtype=torch.int32, device=device)
        row_sources = sorted_expert_ids - first
        local = (row_sources >= 0) & (row_sources < num_local)
        slot_rows = torch.empty_like(sorted_expert_ids).scatter_(
            0, sorted_slots, torch.where(local, positions, -1)
        )
        permuted_slots = sorted_slots
        # Tokens without a local route stay zero; each token's last chunk writes
        # its row, so there is no final pass.
        output.zero_()
        restore = nvfp4_marlin_restore_global_scale
        w13_global_scale = restore(self.w13_weight_scale_2)
        w2_global_scale = restore(self.w2_weight_scale_2)
        bounds_ready.synchronize()
        bounds = bounds_host.tolist()
        segments, borrowed = self._plan_dequant_segments(
            bounds,
            rebalance=received is not None,
            expert_cost_rows=_EP_REBALANCE_EXPERT_COST_ROWS,
        )
        sources = [source for source, _, _ in segments]
        row_bounds = [bounds[first]]
        for _, start, stop in segments:
            row_bounds.append(row_bounds[-1] + stop - start)
        if borrowed or row_bounds[-1] != bounds[first + num_local]:
            row_bounds = [b - row_bounds[0] for b in row_bounds]
            permuted_slots, row_sources, slot_rows = self._renumber_rows(
                segments, row_bounds, sorted_slots
            )
        chunk_inputs = dict(
            hidden_states=hidden_states,
            topk_scores=topk_scores,
            slot_tokens=permuted_slots // topk,
            permuted_slots=permuted_slots,
            row_sources=row_sources,
            slot_rows=slot_rows.view(num_tokens, topk),
            w13_global_scale=w13_global_scale,
            w2_global_scale=w2_global_scale,
            acc=acc,
            output=output,
        )
        received_views = copy_stream = None
        if borrowed:
            received_views = self._ep_received_views(received)
            copy_stream = self._ep_copy_stream()
            copy_stream.wait_stream(torch.cuda.current_stream())
        chunks = self._plan_dequant_chunks(row_bounds, sources)
        # Cumulative row ends of each chunk's segments, as torch._grouped_mm offsets.
        offsets = torch.tensor(
            [
                min(max(row_bounds[s + 1] - rows.start, 0), rows.stop - rows.start)
                for segs, rows in chunks
                for s in range(segs.start, segs.stop)
            ],
            dtype=torch.int32,
            pin_memory=True,
        ).to(device, non_blocking=True)
        copied = None
        waited = False
        offset_begin = 0
        loaded = None
        for index, (segs, rows) in enumerate(chunks):
            on_received = sources[segs.start] >= self.num_local_experts
            # Copies go after the first local chunk is queued, so the GPU computes
            # while the host issues them, and overlap the local chunks.
            if borrowed and copied is None and (index == 1 or on_received):
                self._pull_borrowed_experts(borrowed, received_views, copy_stream)
                copied = torch.cuda.Event()
                copied.record(copy_stream)
            if on_received and not waited:
                waited = True
                torch.cuda.current_stream().wait_event(copied)
                chunk_inputs.update(
                    w13_global_scale=torch.cat(
                        (w13_global_scale, restore(received_views[4]))
                    ),
                    w2_global_scale=torch.cat(
                        (w2_global_scale, restore(received_views[5]))
                    ),
                )
            experts = slice(sources[segs.start], sources[segs.stop - 1] + 1)
            first_chunk = experts != loaded
            if first_chunk:
                loaded = experts
                w13_q, w13_s, w2_q, w2_s = self._expert_tensors(experts, received_views)
                w13, w2 = self._dequant_weight_views(experts, weights)
                nvfp4_marlin_dequant(w13_q, w13_s, out=w13)
            if gathered is not None:
                torch.cuda.current_stream().wait_event(gathered)
                gathered = None
            offset_end = offset_begin + segs.stop - segs.start
            self._accumulate_dequant_chunk(
                w13=w13,
                w2=w2,
                w2_packed=(w2_q, w2_s) if first_chunk else None,
                rows=rows,
                offsets=offsets[offset_begin:offset_end],
                row_buffer=row_buffer,
                **chunk_inputs,
            )
            offset_begin = offset_end
        if gathered is not None:
            torch.cuda.current_stream().wait_event(gathered)
        if reduce_out is not None:
            input_group.reduce_scatter_tensor(reduce_out, output)

    @staticmethod
    def _reduce_pushed_rows(
        workspace: SpExpertPushWorkspace, epoch: int, reduce_out: torch.Tensor
    ) -> None:
        # Every rank's pushes are in once each has passed the barrier.
        workspace.handle.barrier(channel=0)
        flags_offset = workspace.flags_offset()
        push_reduce_rows(
            workspace.buffer[:flags_offset].view(reduce_out.dtype),
            workspace.buffer[flags_offset:].view(torch.int32),
            reduce_out,
            slot_row=workspace.slot_row(epoch, 0),
            rows_per_source=workspace.capacity,
            epoch=epoch,
            sources=workspace.group.world_size,
        )

    def _fused_prefill_into(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        sorted_slots: torch.Tensor,
        bounds_host: torch.Tensor,
        bounds_ready: torch.cuda.Event,
        output: torch.Tensor,
        acc: torch.Tensor,
        buffer: torch.Tensor,
        received: Optional[torch.Tensor],
        gathered: Optional[torch.cuda.Event],
        push: Optional[tuple[SpExpertPushWorkspace, int]] = None,
        rows_per_rank: Optional[int] = None,
    ) -> None:
        """`_dequant_prefill_into` on SM90: the planned rows through the fused NVFP4
        grouped GEMMs, in chunks of as many rows as `buffer` holds both GEMM outputs of.

        After the bounds reach the host, one upload and one kernel build every
        row index, so the GEMMs start soon after the plan.
        """
        from sglang.kernels.ops.moe.muse_spark_prefill_moe import (
            muse_spark_prefill_moe_gemm1,
            muse_spark_prefill_moe_gemm2,
            prefill_moe_rows,
            prefill_moe_tiles,
        )
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            nvfp4_marlin_restore_global_scale,
        )

        k, n = self.hidden_size, self.intermediate_size_per_partition
        num_local = self.num_local_experts
        num_tokens, topk = topk_scores.shape
        # Queued before the host waits for the bounds.
        slot_rows = torch.full(
            sorted_slots.shape, -1, dtype=torch.int32, device=sorted_slots.device
        )
        push_args = None
        if push is None:
            output.zero_()
        else:
            # Tokens without a local route push nothing; their flags stay stale.
            workspace, epoch = push
            rank = workspace.group.rank_in_group
            push_args = (
                workspace.peer_ptrs,
                rows_per_rank,
                workspace.slot_row(epoch, rank),
                epoch,
                workspace.flags_offset(),
            )
        restore = nvfp4_marlin_restore_global_scale
        w13_global_scale = restore(self.w13_weight_scale_2)
        w2_global_scale = restore(self.w2_weight_scale_2)
        bounds_ready.synchronize()
        segments, borrowed = self._plan_dequant_segments(
            bounds_host.tolist(),
            rebalance=received is not None,
            expert_cost_rows=_EP_REBALANCE_FUSED_EXPERT_COST_ROWS,
        )
        segments = [seg for seg in segments if seg[2] > seg[1]]
        row_bounds = [0]
        for _, start, stop in segments:
            row_bounds.append(row_bounds[-1] + stop - start)
        chunk_rows = buffer.numel() // (n + k)
        intermediate = buffer[: chunk_rows * n].view(chunk_rows, n)
        down = buffer[chunk_rows * n : chunk_rows * (n + k)].view(chunk_rows, k)
        # Local segments come first, then the received ones.
        num_local_segments = sum(source < num_local for source, _, _ in segments)
        weight_rows = [
            (source - num_local * (i >= num_local_segments), lo, hi)
            for i, ((source, _, _), lo, hi) in enumerate(
                zip(segments, row_bounds, row_bounds[1:])
            )
        ]
        # Per chunk: its rows, then its local and its received experts' tiles.
        plans, flat_tiles = [], []
        for start in range(0, row_bounds[-1], chunk_rows):
            stop = min(start + chunk_rows, row_bounds[-1])
            if stop - start != row_bounds[-1]:
                chunk_rows_of = [
                    (expert, max(lo, start), min(hi, stop))
                    for expert, lo, hi in weight_rows
                ]
            else:
                chunk_rows_of = weight_rows
            begin = len(flat_tiles) // 2
            flat_tiles += prefill_moe_tiles(chunk_rows_of[:num_local_segments], start)
            middle = len(flat_tiles) // 2
            flat_tiles += prefill_moe_tiles(chunk_rows_of[num_local_segments:], start)
            plans.append(
                (
                    slice(start, stop),
                    slice(begin, middle),
                    slice(middle, len(flat_tiles) // 2),
                )
            )
        if not plans:
            if gathered is not None:
                torch.cuda.current_stream().wait_event(gathered)
            return
        seg_table = [
            value
            for (source, start, _), first in zip(segments, row_bounds)
            for value in (source, start, first)
        ]
        table = torch.tensor(
            seg_table + flat_tiles, dtype=torch.int32, pin_memory=True
        ).to(hidden_states.device, non_blocking=True)
        tiles = table[len(seg_table) :].view(-1, 2)
        row_slots, row_sources, act_index = prefill_moe_rows(
            sorted_slots,
            table[: len(seg_table)].view(-1, 3),
            slot_rows,
            num_rows=row_bounds[-1],
            topk=topk,
            hidden=k,
            inter=n,
        )
        if gathered is not None:
            torch.cuda.current_stream().wait_event(gathered)

        def run(w13, w2, w13_scale, chunk_tiles, rows):
            num_rows = rows.stop - rows.start
            muse_spark_prefill_moe_gemm1(
                down[:num_rows],
                *w13,
                w13_scale,
                chunk_tiles,
                intermediate[:num_rows],
                decode_order=self.nvfp4_decode_order,
            )
            muse_spark_prefill_moe_gemm2(
                intermediate[:num_rows],
                *w2,
                chunk_tiles,
                down[:num_rows],
                decode_order=self.nvfp4_decode_order,
            )

        local_weights = (
            (self.w13_weight, self.w13_weight_scale),
            (self.w2_weight, self.w2_weight_scale),
            w13_global_scale,
        )
        received_weights = None
        if borrowed:
            copy_stream = self._ep_copy_stream()
            copy_stream.wait_stream(torch.cuda.current_stream())
        for rows, local_tiles, received_tiles in plans:
            # gemm1 reads each row's input packed into `down`: local and received
            # tiles cover disjoint rows, so the local gemm2 overwrites only rows read.
            torch.index_select(
                hidden_states, 0, act_index[rows], out=down[: rows.stop - rows.start]
            )
            run(*local_weights, tiles[local_tiles], rows)
            if borrowed and received_weights is None:
                # Copies go after the first local GEMMs are queued, so they overlap them.
                received_views = self._ep_received_views(received)
                self._pull_borrowed_experts(borrowed, received_views, copy_stream)
                copied = torch.cuda.Event()
                copied.record(copy_stream)
                torch.cuda.current_stream().wait_event(copied)
                received_weights = (
                    received_views[0:2],
                    received_views[2:4],
                    restore(received_views[4]),
                )
                w2_global_scale = torch.cat(
                    (w2_global_scale, restore(received_views[5]))
                )
            if received_weights is not None:
                run(*received_weights, tiles[received_tiles], rows)
            self._finalize_chunk(
                down[: rows.stop - rows.start],
                rows=rows,
                topk_scores=topk_scores,
                permuted_slots=row_slots,
                row_sources=row_sources,
                slot_rows=slot_rows.view(num_tokens, topk),
                w2_global_scale=w2_global_scale,
                acc=acc,
                output=output,
                push=push_args,
            )

    def _dequant_prefill_max_experts(self) -> int:
        """Experts whose w13 fits the weight buffer; one expert's w13 and w2 always fit."""
        expert_bytes = 2 * self.intermediate_size_per_partition * self.hidden_size * 2
        return max(2, _DEQUANT_PREFILL_WEIGHT_BYTES // expert_bytes)

    def _dequant_weights_numel(self) -> int:
        n, k = self.intermediate_size_per_partition, self.hidden_size
        return self._dequant_prefill_max_experts() * 2 * n * k

    def _dequant_rows_numel(self) -> int:
        n, k = self.intermediate_size_per_partition, self.hidden_size
        return _DEQUANT_PREFILL_ROWS_PER_CHUNK * max(k, n)

    def _plan_dequant_segments(
        self, bounds: list[int], rebalance: bool, expert_cost_rows: int
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
        """(source, start, stop) runs of sorted rows this rank computes, and the
        (owner EP rank, owner's local expert) copied into each receive slot.

        Sources below num_local_experts are local experts; num_local_experts + j
        is receive slot j. Every rank derives the same moves from the same routing.
        """
        num_local, first = self.num_local_experts, self.local_expert_offset
        keep = [bounds[e + 1] - bounds[e] for e in range(self.global_num_experts)]
        moves = []
        if rebalance:
            moves = plan_ep_rebalance(
                keep,
                num_ranks=self.global_num_experts // num_local,
                max_received=_EP_REBALANCE_MAX_RECEIVED,
                expert_cost_rows=expert_cost_rows,
            )
        for expert, _, lo, _ in moves:
            keep[expert] = min(keep[expert], lo)
        segments = [
            (e - first, bounds[e], bounds[e] + keep[e])
            for e in range(first, first + num_local)
        ]
        borrowed = []
        for expert, helper, lo, hi in moves:
            if helper == first // num_local:
                segments.append(
                    (
                        num_local + len(borrowed),
                        bounds[expert] + lo,
                        bounds[expert] + hi,
                    )
                )
                borrowed.append(divmod(expert, num_local))
        return segments, borrowed

    def _renumber_rows(
        self,
        segments: list[tuple[int, int, int]],
        row_bounds: list[int],
        sorted_slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rows numbered 0.. through `segments` (sorted-order runs): each row's
        slot and source, and each slot's row or -1."""
        device = sorted_slots.device
        num_rows = row_bounds[-1]
        info = torch.tensor(
            [
                [source for source, _, _ in segments],
                [start - row_bounds[i] for i, (_, start, _) in enumerate(segments)],
                [stop - start for _, start, stop in segments],
            ],
            dtype=torch.int64,
            pin_memory=True,
        ).to(device, non_blocking=True)
        rows = torch.arange(num_rows, device=device)
        permuted_slots = sorted_slots[
            rows + torch.repeat_interleave(info[1], info[2], output_size=num_rows)
        ]
        row_sources = torch.repeat_interleave(info[0], info[2], output_size=num_rows)
        slot_rows = torch.full(
            sorted_slots.shape, -1, dtype=torch.int32, device=device
        ).scatter_(0, permuted_slots, rows.to(torch.int32))
        return permuted_slots, row_sources.to(torch.int32), slot_rows

    def _plan_dequant_chunks(
        self, bounds: list[int], sources: list[int]
    ) -> list[tuple[slice, slice]]:
        """(segments, rows) per GEMM pair: runs of segments with consecutive
        weights and at most a chunk of rows, or one segment's rows split into chunks."""
        chunk_rows = _DEQUANT_PREFILL_ROWS_PER_CHUNK
        chunks = []
        begin = 0
        while begin < len(sources):
            end = begin + 1
            while (
                end < len(sources)
                and end - begin < self._dequant_prefill_max_experts()
                and sources[end] == sources[end - 1] + 1
                and sources[end] != self.num_local_experts
                and bounds[end + 1] - bounds[begin] <= chunk_rows
            ):
                end += 1
            for start in range(bounds[begin], bounds[end], chunk_rows):
                stop = min(start + chunk_rows, bounds[end])
                chunks.append((slice(begin, end), slice(start, stop)))
            begin = end
        return chunks

    def _expert_tensors(
        self, experts: slice, received_views: Optional[list[torch.Tensor]]
    ) -> tuple[torch.Tensor, ...]:
        """Packed w13, w13 scales, w2, w2 scales of local or received `experts`."""
        if experts.start < self.num_local_experts:
            return (
                self.w13_weight[experts],
                self.w13_weight_scale[experts],
                self.w2_weight[experts],
                self.w2_weight_scale[experts],
            )
        slots = slice(
            experts.start - self.num_local_experts,
            experts.stop - self.num_local_experts,
        )
        return tuple(view[slots] for view in received_views[:4])

    def _ep_expert_tensors(self) -> tuple[torch.Tensor, ...]:
        """Per-expert tensors copied to borrow an expert, each [num_local_experts, ...]."""
        return (
            self.w13_weight,
            self.w13_weight_scale,
            self.w2_weight,
            self.w2_weight_scale,
            self.w13_weight_scale_2,
            self.w2_weight_scale_2,
        )

    def _ep_received_views(self, received: torch.Tensor) -> list[torch.Tensor]:
        """Typed [_EP_REBALANCE_MAX_RECEIVED, ...] views of the receive buffer,
        one per `_ep_expert_tensors` entry, each 256-byte aligned."""
        views, start = [], 0
        for t in self._ep_expert_tensors():
            nbytes = _EP_REBALANCE_MAX_RECEIVED * t[0].numel() * t.element_size()
            view = received[start : start + nbytes].view(t.dtype)
            views.append(view.view(_EP_REBALANCE_MAX_RECEIVED, *t.shape[1:]))
            start += -(-nbytes // 256) * 256
        return views

    def _ep_received_nbytes(self) -> int:
        return sum(
            -(-_EP_REBALANCE_MAX_RECEIVED * t[0].numel() * t.element_size() // 256)
            * 256
            for t in self._ep_expert_tensors()
        )

    def _ep_rebalance_peers(self) -> Optional[list[list[int]]]:
        """Every EP rank's `_ep_expert_tensors` addresses, mapped into this process,
        as [tensor][rank]; None without EP or when ranks cannot map each other's memory.

        Exchanged outside a capture on first use, and again once the local tensors
        move (weights reloaded), at the same layer on every rank. Assumes every EP
        rank runs these experts on the same tokens and routing, as `forward` does.
        """
        if (
            _EP_REBALANCE_MAX_RECEIVED == 0
            or self.num_local_experts == self.global_num_experts
        ):
            return None
        tensors = self._ep_expert_tensors()
        local_ptrs = [t.data_ptr() for t in tensors]
        if (
            local_ptrs != self._ep_local_ptrs
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._ep_local_ptrs = local_ptrs
            self._ep_peer_ptrs = _exchange_peer_pointers(tensors)
        return self._ep_peer_ptrs

    def _ep_copy_stream(self) -> torch.cuda.Stream:
        if self._ep_stream is None:
            self._ep_stream = torch.cuda.Stream()
        return self._ep_stream

    def _input_gather_stream(self) -> torch.cuda.Stream:
        if self._gather_stream is None:
            self._gather_stream = torch.cuda.Stream()
        return self._gather_stream

    def _pull_borrowed_experts(
        self,
        borrowed: list[tuple[int, int]],
        received_views: list[torch.Tensor],
        stream: torch.cuda.Stream,
    ) -> None:
        """Copy each borrowed expert from its owner's memory into its receive slot,
        on `stream` (copy engines over NVLink; no SMs)."""
        runtime = _cuda_runtime()
        for slot, (owner, expert) in enumerate(borrowed):
            for ptrs, view in zip(self._ep_peer_ptrs, received_views):
                nbytes = view[slot].numel() * view.element_size()
                runtime.cudaMemcpyAsync(
                    view[slot].data_ptr(),
                    ptrs[owner] + expert * nbytes,
                    nbytes,
                    stream.cuda_stream,
                )

    def _dequant_weight_views(
        self, experts: slice, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BF16 w13 and w2 views of the `weights` buffer for `experts`.

        w2 goes after w13 when both fit, else over w13, which only a group of
        several experts, and so a single chunk, lacks the room for.
        """
        k, n = self.hidden_size, self.intermediate_size_per_partition
        num_experts = experts.stop - experts.start
        w13 = weights[: num_experts * 2 * n * k].view(num_experts, 2 * n, k)
        w2_start = num_experts * 2 * n * k
        if w2_start + num_experts * n * k > weights.numel():
            w2_start = 0
        w2 = weights[w2_start : w2_start + num_experts * n * k]
        return w13, w2.view(num_experts, k, n)

    def _accumulate_dequant_chunk(
        self,
        *,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w2_packed: Optional[tuple[torch.Tensor, torch.Tensor]],
        rows: slice,
        offsets: torch.Tensor,
        acc: torch.Tensor,
        row_buffer: torch.Tensor,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        slot_tokens: torch.Tensor,
        permuted_slots: torch.Tensor,
        row_sources: torch.Tensor,
        slot_rows: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
    ) -> None:
        """Combine one chunk of this rank's rows into acc / output; w2_packed
        (packed w2 and its scales) is dequantized into w2 after GEMM1."""
        from sglang.kernels.ops.moe.expert_row_scale_triton import (
            scale_rows_silu_and_mul,
        )
        from sglang.kernels.ops.quantization.nvfp4_marlin_dequant import (
            nvfp4_marlin_dequant,
        )

        k, n = self.hidden_size, self.intermediate_size_per_partition
        chunk = _DEQUANT_PREFILL_ROWS_PER_CHUNK
        num_rows = rows.stop - rows.start
        expert_input = row_buffer[: chunk * k].view(chunk, k)
        intermediate = row_buffer[: chunk * n].view(chunk, n)
        torch.index_select(
            hidden_states, 0, slot_tokens[rows], out=expert_input[:num_rows]
        )
        row_experts = row_sources[rows]
        # The GEMMs skip rows past the last offset; full-chunk inputs keep
        # their output allocations one size, which the allocator reuses.
        gate_up = torch._grouped_mm(expert_input, w13.transpose(1, 2), offs=offsets)
        scale_rows_silu_and_mul(
            gate_up[:num_rows], w13_global_scale, row_experts, intermediate[:num_rows]
        )
        if w2_packed is not None:
            nvfp4_marlin_dequant(*w2_packed, out=w2)
        down = torch._grouped_mm(intermediate, w2.transpose(1, 2), offs=offsets)
        self._finalize_chunk(
            down[:num_rows],
            rows=rows,
            topk_scores=topk_scores,
            permuted_slots=permuted_slots,
            row_sources=row_sources,
            slot_rows=slot_rows,
            w2_global_scale=w2_global_scale,
            acc=acc,
            output=output,
        )

    def _finalize_chunk(
        self,
        down: torch.Tensor,
        *,
        rows: slice,
        topk_scores: torch.Tensor,
        permuted_slots: torch.Tensor,
        row_sources: torch.Tensor,
        slot_rows: torch.Tensor,
        w2_global_scale: torch.Tensor,
        acc: torch.Tensor,
        output: torch.Tensor,
        push: Optional[tuple] = None,
    ) -> None:
        """Add one chunk's expert outputs `down` (its rows' w2 GEMM, before the
        global scale) into acc / output."""
        fused_post_expert_norm_weighted_sum(
            down,
            topk_scores,
            norm_weight=self._post_expert_norm_weight,
            eps=self._post_expert_norm_eps,
            weight_first=self._post_expert_norm_weight_first,
            expanded_idx_to_permuted_idx=slot_rows,
            permuted_row_offset=rows.start,
            permuted_idx_to_expanded_idx=permuted_slots[rows],
            out=acc,
            accumulate=True,
            expert_scales=w2_global_scale,
            row_experts=row_sources[rows],
            final_out=output,
            push=push,
        )

    def prepare_input(
        self,
        hidden_states: torch.Tensor,
        pre_expert_norm: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Normalize and FP4-quantize activations. Does not depend on routing."""
        seq_len, hidden_size = hidden_states.shape
        if pre_expert_norm is not None and self.quant_config.use_per_token_activation:
            hs_fp4, hs_scale_linear, per_token_scale, _ = fused_norm_fp4_quant(
                hidden_states,
                self._pre_norm_weight(pre_expert_norm),
                pre_expert_norm.eps,
                _NVFP4_PER_TOKEN_SCALE_INV,
            )
        elif self.quant_config.use_per_token_activation:
            # Calibration-free checkpoints ship activation scales of exactly 1.0,
            # so the scale has to be computed per token at runtime instead.
            from flashinfer import SfLayout, nvfp4_quantize

            global_scale_inv = torch.full(
                (1,),
                _NVFP4_PER_TOKEN_SCALE_INV,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            hs_fp4_bytes, hs_sf_bytes, per_token_scale = nvfp4_quantize(
                hidden_states,
                global_scale_inv,
                sfLayout=SfLayout.layout_linear,
                per_token_activation=True,
                backend="cute-dsl",
            )
            seq_len, hidden_size = hidden_states.shape
            hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
            hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
                seq_len, hidden_size // 16
            )
        elif pre_expert_norm is not None:
            per_token_scale = None
            hs_fp4, hs_scale_linear = fused_norm_fp4_quant_static(
                hidden_states,
                self._pre_norm_weight(pre_expert_norm),
                pre_expert_norm.eps,
                self.w13_input_scale_quant,
            )
        else:
            # Match the known-good public vLLM activation path. SGLang's
            # helper selects FlashInfer's experimental CuTeDSL quantizer on
            # SM100, while vLLM's scaled_fp4_quant uses the stable CUDA
            # implementation with a linear scale-factor layout.
            from flashinfer import fp4_quantize

            per_token_scale = None
            hs_fp4_bytes, hs_sf_bytes = fp4_quantize(
                hidden_states,
                self.w13_input_scale_quant,
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
                backend="cuda",
            )
            seq_len, hidden_size = hidden_states.shape
            hs_fp4 = hs_fp4_bytes.reshape(seq_len, hidden_size // 2)
            hs_scale_linear = hs_sf_bytes.view(torch.float8_e4m3fn).reshape(
                seq_len, hidden_size // 16
            )
        hs_scale = hs_scale_linear.view(torch.float8_e4m3fn).reshape(
            *hs_scale_linear.shape[:-1], -1
        )
        return hs_fp4, hs_scale, per_token_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
        packed_topk_ids: Optional[torch.Tensor] = None,
        prepared_input: Optional[
            tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
        ] = None,
        *,
        ar_workspace: FinalizePushWorkspace | None = None,
        input_shard: Optional[torch.Tensor] = None,
        input_group: Optional[GroupCoordinator] = None,
        output: Optional[torch.Tensor] = None,
        output_shard: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # `output` is optional [tokens, hidden] storage for the result;
        # paths that cannot write into it return a new tensor instead.
        # With `output_shard`, the result is reduce-scattered over `input_group`
        # into it and it is returned.
        if self.use_marlin:
            output = self._forward_marlin(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                input_shard=input_shard,
                input_group=input_group,
                output=output,
                output_shard=output_shard,
            )
            if output_shard is not None and output is not output_shard:
                input_group.reduce_scatter_tensor(output_shard, output.contiguous())
            return output if output_shard is None else output_shard
        if input_shard is not None:
            raise NotImplementedError("deferred input gather needs the Marlin experts")

        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return hidden_states.new_zeros((0, self.hidden_size))
        if prepared_input is None:
            prepared_input = self.prepare_input(hidden_states, pre_expert_norm)
        hs_fp4, hs_scale, per_token_scale = prepared_input
        # Preserve Muse's packed fast path; the upstream FlashInfer API also
        # accepts materialized IDs and FP32 routing weights directly.
        routing = packed_topk_ids
        if routing is None:
            routing = (
                topk_ids.to(torch.int32).contiguous(),
                topk_scores.to(torch.float32).contiguous(),
            )

        gemm2_out, expert_weights, expanded_idx_to_permuted_idx = (
            trtllm_fp4_block_scale_routed_moe(
                topk_ids=routing,
                routing_bias=None,
                hidden_states=hs_fp4,
                hidden_states_scale=hs_scale,
                gemm1_weights=self.gate_up_proj,
                gemm1_weights_scale=self.gate_up_proj_weight_scale.view(
                    torch.float8_e4m3fn
                ),
                gemm1_bias=None,
                gemm1_alpha=getattr(self, "gemm1_alpha", None),
                gemm1_beta=getattr(self, "gemm1_beta", None),
                gemm1_clamp_limit=getattr(self, "gemm1_clamp_limit", None),
                gemm2_weights=self.down_proj,
                gemm2_weights_scale=self.down_proj_weight_scale.view(
                    torch.float8_e4m3fn
                ),
                gemm2_bias=None,
                output1_scale_scalar=self.g1_scale_c,
                output1_scale_gate_scalar=self.g1_alphas,
                output2_scale_scalar=self.g2_alphas,
                per_token_scale=per_token_scale,
                num_experts=self.global_num_experts,
                top_k=topk_ids.shape[1],
                n_group=0,
                topk_group=0,
                intermediate_size=self.intermediate_size_per_partition,
                local_expert_offset=self.local_expert_offset,
                local_num_experts=self.num_local_experts,
                # Muse folds its route_scale into the top-k weights, so the
                # kernel applies none of its own -- but it wants 1.0, not None.
                routed_scaling_factor=1.0,
                routing_method_type=1,  # unused on this path, must be 1
                do_finalize=False,  # we need the per-expert outputs
                activation_type=3,  # SwiGLU
            )[:3]
        )

        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
        )

        return self._finalize_deferred_output(
            FlashInferTrtllmDeferredFinalizeOutput(
                gemm2_out=gemm2_out,
                expert_weights=expert_weights,
                expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                top_k=topk_ids.shape[1],
            ),
            num_tokens=num_tokens,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            ar_workspace=ar_workspace,
        )


def finalize_with_post_expert_norm(
    *,
    gemm2_out: torch.Tensor,
    expert_weights: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    post_expert_norm: Optional[nn.Module],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Unpermute, apply the per-expert norm, then the top-k weighted sum.

    ``expanded_idx_to_permuted_idx`` maps each (token, slot) pair to its row in
    the permuted ``gemm2_out``; ``-1`` marks a padded or non-local slot, which
    must contribute nothing.
    """
    flat_map = expanded_idx_to_permuted_idx.reshape(-1)
    valid = flat_map >= 0

    gathered = gemm2_out.new_zeros((flat_map.numel(), hidden_size))
    if valid.any():
        gathered[valid] = gemm2_out[flat_map[valid]].to(gathered.dtype)

    # Norm is per expert output, i.e. before the weighted sum -- not after.
    if post_expert_norm is not None:
        gathered = post_expert_norm(gathered)

    gathered = gathered.view(num_tokens, top_k, hidden_size)
    weights = expert_weights.reshape(num_tokens, top_k).to(gathered.dtype)
    weights = weights * valid.view(num_tokens, top_k).to(gathered.dtype)
    return torch.einsum("tkh,tk->th", gathered, weights).to(out_dtype)


def finalize_identity_with_post_expert_norm(
    *,
    expert_outputs: torch.Tensor,
    topk_scores: torch.Tensor,
    post_expert_norm: nn.Module,
    out_dtype: torch.dtype,
    slot_expert_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply row-local expert normalization before combining live routes."""
    num_tokens, top_k = expert_outputs.shape[0], expert_outputs.shape[1]
    normed = post_expert_norm(expert_outputs)
    weights = topk_scores.reshape(num_tokens, top_k).to(normed.dtype)
    if slot_expert_ids is not None:
        return fused_post_expert_norm_weighted_sum(
            normed,
            weights,
            apply_norm=False,
            slot_expert_ids=slot_expert_ids,
            round_product=True,
        ).to(out_dtype)
    return (normed * weights.unsqueeze(-1)).sum(dim=1).to(out_dtype)


__all__ = [
    "MuseSpark1xFp4Experts",
    "finalize_with_post_expert_norm",
    "finalize_identity_with_post_expert_norm",
]
