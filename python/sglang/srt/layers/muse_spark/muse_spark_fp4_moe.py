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
import logging
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    fused_norm_fp4_quant,
    fused_norm_fp4_quant_static,
)
from sglang.kernels.ops.moe import nvfp4_marlin_moe_small_batch as small_batch_moe
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.utils.common import get_device_capability, is_cuda

if TYPE_CHECKING:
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
# Prefill sizes at which BF16-dequantized experts may replace Marlin; the crossover is
# measured on the device at load time (MuseSpark1xFp4Experts.tune_bf16_prefill).
_BF16_PREFILL_TOKEN_CANDIDATES = (2048, 4096, 8192, 16384)
# The dequantized weights carry 2^64 (dequant_bf16); the per-route global scale takes it back.
_BF16_PREFILL_WEIGHT_GAIN = 2.0**64

logger = logging.getLogger(__name__)


@functools.cache
def _bf16_prefill_config(device_index: int) -> dict:
    """Triton tile for the BF16 expert GEMMs at prefill sizes."""
    props = torch.cuda.get_device_properties(device_index)
    if getattr(props, "shared_memory_per_block_optin", 0) >= 200 * 1024:
        # From the tuned E=8, N=4096 H200 BF16 table (M >= 1024).
        return {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 16,
            "num_warps": 8,
            "num_stages": 4,
        }
    return {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    }


@triton.jit
def _scale_routes_kernel(x_ptr, expert_ids_ptr, scale_ptr, n_cols, BLOCK: tl.constexpr):
    route = tl.program_id(0)
    expert = tl.load(expert_ids_ptr + route)
    if expert < 0:
        return
    scale = tl.load(scale_ptr + expert)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ptrs = x_ptr + route.to(tl.int64) * n_cols + cols
    x = tl.load(ptrs, mask=cols < n_cols).to(tl.float32)
    tl.store(ptrs, (x * scale).to(x_ptr.dtype.element_ty), mask=cols < n_cols)


def _scale_routes(
    x: torch.Tensor, expert_ids: torch.Tensor, scale: torch.Tensor
) -> None:
    """In place: each local route's row of ``x`` times its expert's scale, rounded to x's dtype."""
    block = 1024
    grid = (x.shape[0], triton.cdiv(x.shape[1], block))
    _scale_routes_kernel[grid](x, expert_ids, scale, x.shape[1], BLOCK=block)


def _humming_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("humming") is not None


def _median_ms(fn, iters: int = 5, graph: bool = False) -> float:
    fn()
    torch.cuda.synchronize()
    if graph:
        cuda_graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
            torch.cuda.synchronize()
            with torch.cuda.graph(cuda_graph, stream=stream):
                fn()
        torch.cuda.synchronize()
        fn = cuda_graph.replay
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[iters // 2]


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
        # Decode / verify batches skip Marlin's GEMMs for a kernel over the same weights.
        self.use_small_batch_moe = (
            self.use_marlin
            and envs.SGLANG_ENABLE_MUSE_SPARK_SMALL_BATCH_MOE.get()
            and small_batch_moe.is_supported(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dtype=self.params_dtype,
                group_size=quant_config.group_size,
            )
        )
        if self.use_small_batch_moe:
            small_batch_moe.prepare()
        # Prefill batches may run BF16-dequantized experts instead (tune_bf16_prefill decides).
        self.use_bf16_prefill = (
            self.use_marlin
            and envs.SGLANG_ENABLE_MUSE_SPARK_BF16_PREFILL_MOE.get()
            and self.params_dtype == torch.bfloat16
            and hidden_size % 128 == 0
            and intermediate_size % 128 == 0
        )

        # Humming's NVFP4 x BF16 kernels may replace Marlin for every batch (choose_humming).
        self.allow_humming = (
            self.use_marlin
            and envs.SGLANG_ENABLE_MUSE_SPARK_HUMMING_MOE.get()
            and self.params_dtype == torch.bfloat16
            and hidden_size % 128 == 0
            and intermediate_size % 128 == 0
            and _humming_available()
        )
        self.use_humming = False

    # Whether this process serves the experts with humming; decided on the first layer
    # prepared (choose_humming), None until then.
    _humming_chosen: Optional[bool] = None

    # Smallest batch (tokens) that runs the BF16 prefill path; None keeps Marlin.
    # Measured once per process, on the first layer prepared (tune_bf16_prefill).
    _bf16_prefill_min_tokens: Optional[int] = None
    _bf16_prefill_tuned = False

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
        hidden_states = hidden_states.contiguous()
        num_tokens = hidden_states.shape[0]
        size_n = self.intermediate_size_per_partition
        local_topk_ids = self._local_topk_ids(topk_ids)
        if self.use_humming:
            return self._humming_gemms(hidden_states, local_topk_ids), local_topk_ids
        if self.use_small_batch_moe and num_tokens <= small_batch_moe.MAX_TOKENS:
            expert_outputs = small_batch_moe.nvfp4_marlin_moe_small_batch(
                hidden_states,
                local_topk_ids,
                w13=self.w13_weight,
                w13_scale=self.w13_weight_scale,
                w13_global_scale=self.w13_weight_scale_2,
                w2=self.w2_weight,
                w2_scale=self.w2_weight_scale,
                w2_global_scale=self.w2_weight_scale_2,
                intermediate_size=size_n,
            )
            return expert_outputs, local_topk_ids
        min_tokens = MuseSpark1xFp4Experts._bf16_prefill_min_tokens
        if (
            self.use_bf16_prefill
            and min_tokens is not None
            and num_tokens >= min_tokens
        ):
            return self._bf16_gemms(hidden_states, local_topk_ids), local_topk_ids
        return (
            self._marlin_gemms(hidden_states, topk_scores, local_topk_ids),
            local_topk_ids,
        )

    def _local_topk_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Global expert ids -> this rank's, -1 for experts on other ranks."""
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )

        local_topk_ids = topk_ids.to(torch.int32)
        if self._expert_map is not None:
            local_topk_ids = _map_topk_ids_to_local_experts(
                local_topk_ids, self._expert_map
            )
        return local_topk_ids.contiguous()

    def _marlin_gemms(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        local_topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        num_tokens, size_k = hidden_states.shape
        topk = local_topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        gemm1_n = 2 * size_n
        expert_map = self._expert_map
        topk_weights = topk_scores.to(torch.float32).contiguous()

        # Routes spread over all experts; under EP the ones owned by other ranks
        # are masked out, so a local expert sees num_tokens * topk / global_num_experts.
        tokens_per_expert = num_tokens * topk / self.global_num_experts
        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            if tokens_per_expert / block_size_m < 0.9:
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
        ).view(num_tokens, topk, size_k)

    def _bf16_gemms(
        self, hidden_states: torch.Tensor, local_topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """Marlin's expert GEMMs on BF16 copies of its dequantized weights (same values),
        rounded as Marlin rounds: to BF16, times the global scale, to BF16 again.
        Routes to other ranks' experts are skipped and their rows left unwritten, as Marlin does.
        """
        import triton.language as tl

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            invoke_fused_moe_kernel,
        )
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        num_tokens, size_k = hidden_states.shape
        topk = local_topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        num_experts = self.num_local_experts
        config = _bf16_prefill_config(hidden_states.device.index)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            local_topk_ids,
            config["BLOCK_SIZE_M"],
            num_experts,
            ignore_invalid_expert=True,
        )
        experts = local_topk_ids.clamp(min=0).long()
        w13_route_scale = (self.w13_weight_scale_2.float() / _BF16_PREFILL_WEIGHT_GAIN)[
            experts
        ]
        w2_route_scale = (self.w2_weight_scale_2.float() / _BF16_PREFILL_WEIGHT_GAIN)[
            experts
        ]
        # One expert-stack of BF16 weights, reused for the gate rows, the up rows and w2.
        weights = hidden_states.new_empty((num_experts * size_n * size_k,))
        cache13 = hidden_states.new_empty(
            (num_tokens * topk * max(2 * size_n, size_k),)
        )
        cache1 = cache13[: num_tokens * topk * 2 * size_n].view(
            num_tokens, topk, 2 * size_n
        )
        cache2 = hidden_states.new_empty((num_tokens * topk, size_n))
        gemm = functools.partial(
            invoke_fused_moe_kernel,
            bias=None,
            A_scale=None,
            B_scale=None,
            B_zp=None,
            topk_ids=local_topk_ids,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            mul_routed_weight=True,
            round_before_routed_weight=True,
            config=config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )
        w13 = weights.view(num_experts, size_n, size_k)
        for half in range(2):  # gate rows, then up rows
            small_batch_moe.dequant_bf16(
                self.w13_weight,
                self.w13_weight_scale,
                w13,
                size_k,
                2 * size_n,
                half * size_n,
            )
            gemm(
                A=hidden_states,
                B=w13,
                C=cache1[..., half * size_n : (half + 1) * size_n],
                topk_weights=w13_route_scale,
                top_k=topk,
            )
        silu_and_mul(
            cache1.view(-1, 2 * size_n),
            cache2,
            expert_ids=local_topk_ids.view(-1),
            expert_step=1,
        )
        w2 = weights.view(num_experts, size_k, size_n)
        small_batch_moe.dequant_bf16(
            self.w2_weight, self.w2_weight_scale, w2, size_n, size_k, 0
        )
        cache3 = cache13[: num_tokens * topk * size_k].view(num_tokens * topk, size_k)
        gemm(A=cache2, B=w2, C=cache3, topk_weights=w2_route_scale, top_k=1)
        return cache3.view(num_tokens, topk, size_k)

    def _humming_gemms(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        weights: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """Marlin's expert GEMMs with humming's NVFP4 x BF16 kernels, rounded as Marlin rounds.

        Humming runs at global scale 1 (BF16 accumulator); _scale_routes then applies
        Marlin's BF16 global scales and rounds again, as Marlin's epilogue does.
        """
        from humming.layer import HummingMethod

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        weights = self if weights is None else weights
        num_tokens, size_k = hidden_states.shape
        topk = local_topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        num_experts = self.num_local_experts
        configs = weights.humming_gemm_configs
        # Routes that reach this rank's experts, for humming's tile choice.
        valid_shape_m = max(
            1, num_tokens * topk * num_experts // self.global_num_experts
        )
        block_size_m = configs["w13_tuning_config"][-1][2]["block_shape"][0]
        for min_shape_m, max_shape_m, config in configs["w13_tuning_config"]:
            if min_shape_m < valid_shape_m <= max_shape_m:
                block_size_m = config["block_shape"][0]
                break
        sorted_ids, expert_ids, num_tokens_padded = moe_align_block_size(
            local_topk_ids, block_size_m, num_experts, ignore_invalid_expert=True
        )
        common = dict(
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            valid_shape_m=valid_shape_m,
            compute_config=configs["compute_config_str"],
        )
        route_experts = local_topk_ids.view(-1)
        gate_up = hidden_states.new_empty((num_tokens * topk, 2 * size_n))
        HummingMethod.forward_layer(
            layer=weights,
            inputs=hidden_states,
            outputs=gate_up,
            top_k=topk,
            tuning_config=configs["w13_tuning_config_str"],
            sublayer_name="w13",
            **common,
        )
        _scale_routes(gate_up, route_experts, weights.humming_w13_global_scale)
        act = hidden_states.new_empty((num_tokens * topk, size_n))
        silu_and_mul(gate_up, act, expert_ids=route_experts, expert_step=1)
        down = hidden_states.new_empty((num_tokens * topk, size_k))
        HummingMethod.forward_layer(
            layer=weights,
            inputs=act,
            outputs=down,
            top_k=1,
            tuning_config=configs["w2_tuning_config_str"],
            sublayer_name="w2",
            **common,
        )
        _scale_routes(down, route_experts, weights.humming_w2_global_scale)
        return down.view(num_tokens, topk, size_k)

    def _build_humming(self, native: dict) -> nn.Module:
        """Humming copies of the experts from the checkpoint tensors (``native``: per
        sublayer ``weight``, ``weight_scale``, ``weight_scale_2``), on a new module."""
        import json

        from humming.config import GemmType
        from humming.layer import HummingInputSchema, HummingMethod
        from humming.schema.modelopt import ModeloptNvfp4WeightSchema

        num_experts = self.num_local_experts
        size_k, size_n = self.hidden_size, self.intermediate_size_per_partition
        holder = nn.Module()
        device = native["w13"]["weight"].device
        for sublayer, shape_n, shape_k, stacks in (
            ("w13", 2 * size_n, size_k, [size_n, size_n]),
            ("w2", size_k, size_n, [size_k]),
        ):
            tensors = {
                "weight": native[sublayer]["weight"],
                "weight_scale": native[sublayer]["weight_scale"],
                # Unit global scale: _humming_gemms applies Marlin's after the GEMM.
                "weight_scale_2": torch.ones(
                    num_experts, len(stacks), dtype=torch.float32, device=device
                ),
            }
            schema, tensors = ModeloptNvfp4WeightSchema().convert_humming(
                tensors=tensors,
                shape_n_stacks=stacks,
                shape_k_stacks=[shape_k],
                num_experts=num_experts,
                param_dtype=torch.bfloat16,
            )
            for name, tensor in tensors.items():
                setattr(
                    holder,
                    f"{sublayer}_{name}",
                    nn.Parameter(tensor, requires_grad=False),
                )
            HummingMethod.prepare_layer_meta(
                layer=holder,
                shape_n=shape_n,
                shape_k=shape_k,
                weight_schema=schema,
                input_schema=HummingInputSchema(),
                num_experts=num_experts,
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
                has_bias=False,
                torch_dtype=torch.bfloat16,
                sublayer_name=sublayer,
            )
            HummingMethod.transform_humming_layer(holder, sublayer_name=sublayer)
        holder.locks = torch.zeros(1024, dtype=torch.int32, device=device)
        # Marlin's global scales: per expert, BF16, the gate's for both w13 halves.
        holder.humming_w13_global_scale = (
            native["w13"]["weight_scale_2"][:, 0]
            .to(torch.bfloat16)
            .float()
            .contiguous()
        )
        holder.humming_w2_global_scale = (
            native["w2"]["weight_scale_2"]
            .reshape(-1)
            .to(torch.bfloat16)
            .float()
            .contiguous()
        )
        compute_config = {"use_f16_accum": False, "gemm_type": GemmType.INDEXED.value}
        configs = {"compute_config_str": json.dumps(compute_config)}
        for sublayer in ("w13", "w2"):
            tuning = HummingMethod.get_default_tuning_configs(
                layer=holder,
                use_f16_accum=False,
                gemm_type=GemmType.INDEXED,
                sublayer_name=sublayer,
            )
            # Stream-K adds partial tiles in BF16; whole-K tiles keep Marlin's FP32 sums.
            for _, _, tile in tuning:
                tile["use_stream_k"] = False
            configs[f"{sublayer}_tuning_config"] = tuning
            configs[f"{sublayer}_tuning_config_str"] = json.dumps(tuning)
        holder.humming_gemm_configs = configs
        return holder

    def _adopt_humming(self, holder: nn.Module) -> None:
        for sublayer in ("w13", "w2"):
            for suffix in ("weight", "weight_scale", "weight_scale_2"):
                name = f"{sublayer}_{suffix}"
                setattr(self, name, getattr(holder, name))
        for name in (
            "humming_metas",
            "locks",
            "humming_gemm_configs",
            "humming_w13_global_scale",
            "humming_w2_global_scale",
        ):
            object.__setattr__(self, name, getattr(holder, name))
        self.use_humming = True
        self.use_small_batch_moe = False
        self.use_bf16_prefill = False

    @torch.no_grad()
    def load_humming(self, native: dict) -> None:
        """Serve this layer with humming (the process chose it on its first layer)."""
        self._adopt_humming(self._build_humming(native))

    @torch.no_grad()
    def choose_humming(self, native: dict) -> None:
        """Once per process, on the first layer (already prepared for Marlin): check humming
        against the current path on this layer's weights and time both; adopt it for every
        layer if it matches and is clearly faster on prefill without losing much on decode.
        """
        cls = MuseSpark1xFp4Experts
        cls._humming_chosen = False
        try:
            holder = self._build_humming(native)
            chosen = self._measure_humming(holder)
        except Exception as e:
            logger.warning("Humming MoE disabled: %r", e)
            chosen = False
        if chosen:
            self._adopt_humming(holder)
            cls._humming_chosen = True
        torch.cuda.empty_cache()

    def _measure_humming(self, holder: nn.Module) -> bool:
        device = self.w13_weight.device
        gen = torch.Generator(device=device).manual_seed(0)
        report = []
        prefill_ratio = decode_ratio = 0.0
        for num_tokens in (8, 64, 256, 4096, 16384):
            x = torch.randn(
                num_tokens, self.hidden_size, device=device, generator=gen
            ).to(self.params_dtype)
            router = torch.rand(
                num_tokens, self.global_num_experts, device=device, generator=gen
            )
            topk_scores, topk_ids = router.topk(self.top_k, dim=-1)
            ref, local_topk_ids = self._marlin_expert_outputs(x, topk_scores, topk_ids)
            live = (local_topk_ids >= 0).view(-1)
            if not bool(live.any()):
                continue
            ref = ref.reshape(-1, self.hidden_size)[live].float()
            out = (
                self._humming_gemms(x, local_topk_ids, holder)
                .reshape(-1, self.hidden_size)[live]
                .float()
            )
            err = ((out - ref).norm() / ref.norm().clamp(min=1e-30)).item()
            if not err < 2e-3:
                logger.warning(
                    "Humming MoE disabled: differs from Marlin by %.3g at %d tokens",
                    err,
                    num_tokens,
                )
                return False
            graph = num_tokens <= 256
            t_now = _median_ms(
                lambda: self._marlin_expert_outputs(x, topk_scores, topk_ids),
                graph=graph,
            )
            t_humming = _median_ms(
                lambda: self._humming_gemms(x, local_topk_ids, holder), graph=graph
            )
            ratio = t_humming / t_now
            if graph:
                decode_ratio = max(decode_ratio, ratio)
            else:
                prefill_ratio = max(prefill_ratio, ratio)
            report.append(
                f"{num_tokens}: current {t_now:.3f} ms, humming {t_humming:.3f} ms, err {err:.1e}"
            )
        chosen = 0.0 < prefill_ratio <= 0.8 and decode_ratio <= 1.5
        logger.info(
            "Humming MoE %s (%s)",
            "chosen" if chosen else "not chosen",
            "; ".join(report),
        )
        return chosen

    @torch.no_grad()
    def tune_bf16_prefill(self) -> None:
        """Once per process: check the BF16 prefill path against Marlin on this layer's
        weights and time both; it serves prefill from the smallest candidate batch at which
        it (and every larger candidate) beats Marlin by 5%, or not at all."""
        cls = MuseSpark1xFp4Experts
        if not self.use_bf16_prefill or cls._bf16_prefill_tuned:
            return
        cls._bf16_prefill_tuned = True
        try:
            cls._bf16_prefill_min_tokens = self._measure_bf16_prefill()
        except Exception as e:
            logger.warning("BF16 prefill MoE disabled: %r", e)
            cls._bf16_prefill_min_tokens = None
        torch.cuda.empty_cache()

    def _measure_bf16_prefill(self) -> Optional[int]:
        device = self.w13_weight.device
        gen = torch.Generator(device=device).manual_seed(0)
        faster = {}
        report = []
        for num_tokens in _BF16_PREFILL_TOKEN_CANDIDATES:
            x = torch.randn(
                num_tokens, self.hidden_size, device=device, generator=gen
            ).to(self.params_dtype)
            router = torch.rand(
                num_tokens, self.global_num_experts, device=device, generator=gen
            )
            topk_scores, topk_ids = router.topk(self.top_k, dim=-1)
            local_topk_ids = self._local_topk_ids(topk_ids)
            live = (local_topk_ids >= 0).view(-1)
            ref = (
                self._marlin_gemms(x, topk_scores, local_topk_ids)
                .view(-1, self.hidden_size)[live]
                .float()
            )
            out = (
                self._bf16_gemms(x, local_topk_ids)
                .view(-1, self.hidden_size)[live]
                .float()
            )
            err = ((out - ref).norm() / ref.norm().clamp(min=1e-30)).item()
            if not err < 5e-3:
                logger.warning(
                    "BF16 prefill MoE disabled: differs from Marlin by %.3g at %d tokens",
                    err,
                    num_tokens,
                )
                return None
            t_marlin = _median_ms(
                lambda: self._marlin_gemms(x, topk_scores, local_topk_ids)
            )
            t_bf16 = _median_ms(lambda: self._bf16_gemms(x, local_topk_ids))
            faster[num_tokens] = t_bf16 < 0.95 * t_marlin
            report.append(
                f"{num_tokens}: marlin {t_marlin:.3f} ms, bf16 {t_bf16:.3f} ms, err {err:.1e}"
            )
        min_tokens = None
        for num_tokens in reversed(_BF16_PREFILL_TOKEN_CANDIDATES):
            if not faster[num_tokens]:
                break
            min_tokens = num_tokens
        logger.info(
            "BF16 prefill MoE from %s tokens (%s)", min_tokens, "; ".join(report)
        )
        return min_tokens

    def _forward_marlin(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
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
        expert_outputs, local_topk_ids = self._marlin_expert_outputs(
            hidden_states, topk_scores, topk_ids
        )
        if self._post_expert_norm is not post_expert_norm:
            self.set_post_expert_norm(post_expert_norm)
        if self._post_expert_norm_weight is not None:
            return fused_post_expert_norm_weighted_sum(
                expert_outputs,
                topk_scores,
                norm_weight=self._post_expert_norm_weight,
                eps=self._post_expert_norm_eps,
                weight_first=self._post_expert_norm_weight_first,
                slot_expert_ids=local_topk_ids,
            )
        return finalize_identity_with_post_expert_norm(
            expert_outputs=expert_outputs,
            topk_scores=topk_scores,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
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
    ) -> torch.Tensor:
        if self.use_marlin:
            return self._forward_marlin(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
            )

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
