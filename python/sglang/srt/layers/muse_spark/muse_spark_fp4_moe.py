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

import contextlib
import logging
import time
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
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
    fused_post_expert_norm_weighted_sum_rows,
)
from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.muse_spark.muse_spark_w4a16_experts import (
    FusedW4A16Experts,
    fused_w4a16_status,
    report_fused_w4a16,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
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

logger = logging.getLogger(__name__)

_MARLIN_SHAPE_ALIGNMENT = 64
_MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)

# From this many tokens up, a forward runs the Marlin-packed experts as dense bf16
# GEMMs (MuseSpark1xFp4Experts._dense_expert_outputs). Marlin covers at most 64 rows
# per pass over an expert's 4-bit weights and dequantizes them again on every pass, so
# a prefill chunk that routes hundreds of rows to each expert reads every expert many
# times over; the dense path expands an expert once and runs cuBLAS over all of its
# rows. At 4096 tokens (top-8 of 256 experts) an expert averages two full passes;
# smaller batches stay on Marlin, where a pass or two costs less than the expansion.
# The dense path plans its GEMMs on the host from the routing, so in a breakable
# prefill CUDA graph these batches run the experts as an eager break.
_DENSE_MIN_TOKENS = 4096
# Uses of prefetched operands each layer verifies against a fresh expansion.
_PREFETCH_RUNTIME_CHECKS = 2
# Load-time self-check of the dense path. The exact part: one-hot inputs per expert,
# one for each position of a 16-weight k-tile. The end-to-end part: a random batch
# whose two results differ by fp32 summation order only, i.e. by a bf16 rounding step
# or two on some elements; its bounds (deviation relative to the largest element of
# the row, share of identical elements) only have to tell that from a wrong result.
_DENSE_CHECK_PROBES = 16
_DENSE_CHECK_TOKENS = 256
_DENSE_CHECK_MAX_ERROR = 2.0**-4
_DENSE_CHECK_MIN_IDENTICAL = 0.1
# Seconds between two of the startup reports that eager forwards trigger outside the capture passes.
_REPORT_INTERVAL_S = 30.0


class _DensePathState:
    """Process-wide state of the dense large-batch path."""

    broken = False  # a kernel failed to build or launch: do not try again
    armed = 0  # layers whose self-check passed
    disabled = 0  # layers whose self-check failed
    detail = ""  # the first self-check result (the first failure, if any)
    reported = False  # the summary below has been logged for the last time
    reported_in_capture = False  # ... and once between the CUDA graph capture passes
    serving_reports = 2  # ... and at this many more eager forwards after them,
    last_report = float("-inf")  # the time of the latest of those (time.monotonic)
    seen_breakable = False  # a forward ran inside a breakable CUDA graph
    seen_captured = False  # a forward was captured into a plain CUDA graph
    fallback = ""  # the first runtime fall back of a large-batch path, if any
    pipelined = 0  # layers whose overlapped loop matched the sequential one
    pipeline_mismatch = 0  # layers kept on the sequential loop
    row_shard_forwards = 0  # forwards whose residual stream was split by rows across TP
    row_shard_tokens = 0  # ... and the size of the largest of them
    large_forward_tune = "not run"  # what the first eager large forward found and chose
    placement = "contiguous"  # which experts each EP rank holds
    prefetched_batches = 0  # dense batches that found their operands prefetched


def note_expert_placement(outcome: str) -> None:
    """Record how the experts were placed on the EP ranks at load (for the report)."""
    _DensePathState.placement = outcome


def note_large_forward_tune(outcome: str) -> None:
    """Record what the first eager large forward found and chose (for the report)."""
    _DensePathState.large_forward_tune = outcome


def note_row_shard_forward(num_tokens: int) -> None:
    """Count a model forward that kept its residual stream split by rows (for the report)."""
    state = _DensePathState
    state.row_shard_forwards += 1
    state.row_shard_tokens = max(state.row_shard_tokens, num_tokens)


def _report_dense_path(final: bool = True) -> None:
    """Log the outcome of the load-time self-checks and what the large-batch paths have done since."""
    state = _DensePathState
    state.reported = state.reported or final
    if state.armed or state.disabled:
        logger.info(
            "Muse NVFP4 experts: dense bf16 GEMM path for batches of >= %d tokens "
            "armed on %d layers, off on %d (%s)",
            _DENSE_MIN_TOKENS,
            state.armed,
            state.disabled,
            state.detail,
        )
    from sglang.srt.layers.muse_spark.muse_spark_gated_attention import (
        fused_decode_attention_status,
    )

    # What changes from run to run comes first: a long line may be cut short by a log collector.
    logger.info(
        "Muse fused kernels: expert placement: %s; large forward: %s; row-split stream: %d forwards (up to %d "
        "tokens); prefetched dense batches: %d; large-batch fall back: %s; %s; decode attention: %s",
        state.placement,
        state.large_forward_tune,
        state.row_shard_forwards,
        state.row_shard_tokens,
        state.prefetched_batches,
        state.fallback or "none",
        fused_w4a16_status(),
        fused_decode_attention_status(),
    )
    if state.pipelined or state.pipeline_mismatch:
        logger.info(
            "Muse NVFP4 experts: overlapped dequant on %d layers, sequential on %d",
            state.pipelined,
            state.pipeline_mismatch,
        )


def _maybe_report_dense_path() -> None:
    """Report at eager forwards that follow the capture of the CUDA graphs.

    Once at the first warm-up forward of a later capture pass, and at the first
    eager forwards outside the capture passes: those serve requests, after the
    load and capture output, and show what the captures' warm-up batches did to
    the large-batch paths. Without graphs, the first large batch reports.
    """
    state = _DensePathState
    if is_in_breakable_cuda_graph():
        state.seen_breakable = True
    elif torch.cuda.is_current_stream_capturing():
        state.seen_captured = True
    elif state.seen_breakable and state.seen_captured:
        try:
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                get_is_capture_mode,
            )

            if get_is_capture_mode():
                if not state.reported_in_capture:
                    state.reported_in_capture = True
                    _report_dense_path(final=False)
            elif time.monotonic() - state.last_report >= _REPORT_INTERVAL_S:
                # (the interval also skips the other layers of the forward that just reported)
                state.last_report = time.monotonic()
                state.serving_reports -= 1
                _report_dense_path(final=state.serving_reports <= 0)
        except Exception:  # a report never fails the forward it rides on
            state.reported = True
            logger.exception("Muse fused kernels: startup report failed")


@contextlib.contextmanager
def _fp32_split_k_sums():
    """Keep the split-K partial sums of the enclosed bf16 GEMMs in fp32.

    PyTorch lets cuBLAS reduce them in bf16 by default; Marlin reduces these GEMMs
    in fp32 (use_fp32_reduce), and so does the dense path. The switch is
    process-wide, so it is flipped once around a run of GEMMs and then restored.
    """
    matmul = torch.backends.cuda.matmul
    allowed = matmul.allow_bf16_reduced_precision_reduction
    matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = allowed


def _bf16_gemm(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``x @ weight^T`` as one cuBLAS GEMM, written to ``out`` when one is given.

    The same GEMM ``torch.nn.functional.linear`` runs for a 2-D input without
    bias, with the destination left to the caller.
    """
    return torch.mm(x, weight.t(), out=out)


def _scaled_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    alpha,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``alpha * (x @ weight^T)`` into ``out`` (or a new tensor). A float ``alpha`` is applied in the GEMM epilogue; a tensor one multiplies the bf16 product."""
    if not isinstance(alpha, float):
        return _bf16_gemm(x, weight, out).mul_(alpha)
    if out is None:
        out = x.new_empty((x.shape[0], weight.shape[0]))
    # beta = 0: cuBLAS does not read ``out``, so its prior contents never propagate.
    return out.addmm_(x, weight.t(), beta=0, alpha=alpha)


# Blocks of the dense path's dequant kernel resident on one SM (256 threads each).
_DEQUANT_BLOCKS_PER_SM = 8


@contextlib.contextmanager
def _gemm_sm_carveout(sms: int):
    """Have the GEMMs launched inside leave ``sms`` SMs free (cuBLASLt carve-out; process-wide switches, restored on exit); no-op for 0."""
    if not sms:
        yield
        return
    previous = torch._C._get_sm_carveout_experimental()
    library = torch.backends.cuda.preferred_blas_library()
    torch._C._set_sm_carveout_experimental(sms)
    try:
        torch.backends.cuda.preferred_blas_library("cublaslt")
        yield
    finally:
        torch.backends.cuda.preferred_blas_library(library)
        # A carve-out of 0 targets every SM, which is what no carve-out means;
        # restoring it explicitly leaves no reduced target behind.
        torch._C._set_sm_carveout_experimental(
            previous if previous is not None else 0
        )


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
        # Marlin's split-K lock words. The kernel leaves every lock at zero, so one
        # workspace per layer serves every call (as the other Marlin layers do) and
        # the per-call zero-fill launch goes away.
        self._marlin_workspace: Optional[torch.Tensor] = None
        # Armed by enable_dense_prefill once the load-time self-check has passed.
        self._dense_ready = False
        # Set to True by enable_dense_prefill when the pipeline can be armed.
        self._dense_pipeline_armed = False
        # The experts in the fused W4A16 kernel's layout, in place of Marlin's
        # (installed at load by muse_spark_w4a16_experts.arm_fused_w4a16).
        self._fused: Optional[FusedW4A16Experts] = None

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
        *,
        large_batch: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local routes; finalization skips undefined inactive slots."""
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        hidden_states = hidden_states.contiguous()
        num_tokens, size_k = hidden_states.shape
        topk = topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        gemm1_n = 2 * size_n
        expert_map = self._expert_map

        local_topk_ids = topk_ids.to(torch.int32)
        if expert_map is not None:
            # The router emits only valid global ids, so the ``-1`` sentinel path of
            # ``_map_topk_ids_to_local_experts`` is not needed: one gather instead of
            # a clamp, a gather and a where.
            local_topk_ids = expert_map.index_select(0, local_topk_ids.view(-1)).view(
                num_tokens, topk
            )
        local_topk_ids = local_topk_ids.contiguous()
        if (
            large_batch
            and num_tokens >= _DENSE_MIN_TOKENS
            and hidden_states.dtype == torch.bfloat16
            and (
                is_in_breakable_cuda_graph()
                or not torch.cuda.is_current_stream_capturing()
            )
        ):
            # Host-planned experts: eager, and in a breakable CUDA graph a break
            # between two captured segments that fills this static buffer. The
            # condition is the same on every rank, so all ranks break alike.
            outputs = torch.empty(
                (num_tokens * topk, size_k),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._large_batch_outputs_into(
                hidden_states, topk_scores, topk_ids, local_topk_ids, outputs
            )
            return outputs.view(num_tokens, topk, size_k), local_topk_ids
        topk_weights = topk_scores.to(torch.float32).contiguous()

        # Under expert parallelism every rank sees all token rows but only its share
        # of their routes, so a local expert receives num_tokens * topk /
        # global_num_experts routes on average. Dividing by the local count picked
        # m-blocks up to 6x too large at EP8 (48 rows for 128 tokens, 8 is right).
        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * topk / self.global_num_experts / block_size_m < 0.9:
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
        workspace = self._marlin_workspace
        if workspace is None or workspace.device != hidden_states.device:
            workspace = marlin_make_workspace(hidden_states.device, max_blocks_per_sm=4)
            self._marlin_workspace = workspace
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

    def _dense_gemm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        global_scale: torch.Tensor,
        expert: int,
        operand: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``x @ W_expert^T`` as one bf16 cuBLAS GEMM, then Marlin's global scale.

        ``operand`` receives the expert's weight exactly as the Marlin kernel
        dequantizes it for mma (bit-identical bf16 values). The GEMM accumulates in
        fp32 and rounds to bf16 once, and the expert's bf16 ``global_scale``
        multiplies the rounded product, as in Marlin's epilogue. The result can
        differ from Marlin's only through the order of the fp32 summation.

        Call inside ``_fp32_split_k_sums()``. The result goes to ``out`` when one
        is given (it may not overlap ``x``), otherwise to a new tensor.
        """
        from sglang.kernels.ops.moe.nvfp4_marlin_dequant import (
            nvfp4_marlin_dequant_bf16,
        )

        nvfp4_marlin_dequant_bf16(weight, scale, operand, expert)
        return _bf16_gemm(x, operand, out).mul_(global_scale)

    def _large_batch_outputs_into_impl(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        local_topk_ids: torch.Tensor,
        outputs: torch.Tensor,
    ) -> None:
        """Fill ``outputs`` ([tokens * topk, hidden]) with a large batch's outputs.

        Tensors in, buffer filled in place: as a break of a breakable CUDA graph
        this replays with the buffers it was captured with. Each rank chooses
        between the dense path and Marlin here, on its own: nothing below talks
        to other ranks, so the choice need not agree across them.
        """
        state = _DensePathState
        if not (state.reported or is_in_breakable_cuda_graph()):
            _report_dense_path()
        if self._dense_ready:
            try:
                self._dense_expert_outputs(hidden_states, local_topk_ids, outputs)
                return
            except Exception as exc:  # keep serving this layer through Marlin
                self._dense_ready = False
                if not state.fallback:
                    state.fallback = f"dense to Marlin ({type(exc).__name__}: {str(exc)[:300]})"
                    logger.warning(
                        "Muse NVFP4 experts: large-batch path failed, %s", state.fallback
                    )
        marlin_outputs, _ = self._marlin_expert_outputs(
            hidden_states, topk_scores, topk_ids, large_batch=False
        )
        outputs.copy_(marlin_outputs.view(outputs.shape))

    # Capture runs a break only to record its buffers, before any captured kernel
    # has produced the routing; warmup and replay run the body.
    _large_batch_outputs_into = eager_on_graph(
        capture_stub=lambda *args, **kwargs: None
    )(_large_batch_outputs_into_impl)

    def _dense_expert_outputs(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        outputs: torch.Tensor,
    ) -> None:
        """Large-batch expert outputs from one dense GEMM pair per local expert.

        Fills ``outputs`` ([tokens * topk, hidden]) like the Marlin branch of
        ``_marlin_expert_outputs`` fills its result: the rows of routes owned by
        other ranks stay undefined. Eager only (see ``_dense_expert_rows``).
        """
        result = self._dense_expert_rows(hidden_states, local_topk_ids)
        if result is not None:
            rows, local_routes = result
            outputs.index_copy_(0, local_routes, rows)

    def _dense_expert_rows(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """This rank's route outputs grouped by expert, ``(rows, local_routes)`` (flat route = token * topk + slot), or None when no route is local. Eager only: route counts are read on the host."""
        from sglang.kernels.ops.activation.activation import silu_and_mul

        num_tokens, topk = local_topk_ids.shape
        size_k = hidden_states.shape[1]
        size_n = self.intermediate_size_per_partition
        device, dtype = hidden_states.device, hidden_states.dtype
        # Group this rank's routes by expert. A route is the flat index
        # token * topk + slot; the -1 ids of other ranks' routes sort first.
        sorted_ids, routes = torch.sort(local_topk_ids.view(-1), stable=True)
        edges = torch.arange(
            self.num_local_experts + 1, dtype=sorted_ids.dtype, device=device
        )
        found = torch.searchsorted(sorted_ids, edges)
        prefetched = self._prefetched_operands()
        if prefetched is None:
            bounds = found.tolist()
        else:
            # One host read for the route counts and the owner of the operands.
            *bounds, owner = torch.cat((found, prefetched[2])).tolist()
            if owner != self._dense_uid:
                prefetched = None
        first, last = bounds[0], bounds[-1]
        if first == last:
            return None
        local_routes = routes[first:last]
        x = hidden_states.index_select(
            0, torch.div(local_routes, topk, rounding_mode="floor")
        )
        counts = [
            bounds[expert + 1] - bounds[expert]
            for expert in range(self.num_local_experts)
        ]
        expert_rows = x.split(counts)
        expert_ids = sorted_ids[first:last].split(counts)
        dequant, w13_alphas, w2_alphas = self._dense_operands()
        # Active experts only (skip experts with no routes on this rank).
        active = [
            (e, expert_rows[e], expert_ids[e])
            for e in range(self.num_local_experts)
            if counts[e] > 0
        ]
        if prefetched is not None and not self._prefetch_intact(prefetched, dequant):
            prefetched = None
        with _fp32_split_k_sums():
            if prefetched is not None:
                # Every expert's operands were expanded ahead of this call
                # (``prefetch_dense``): the loop is the GEMMs alone.
                w13_ready, w2_ready, _ = prefetched
                _DensePathState.prefetched_batches += 1
                for ei, rows, eids in active:
                    gate_up = _scaled_bf16_gemm(rows, w13_ready[ei], w13_alphas[ei])
                    act = silu_and_mul(gate_up, expert_ids=eids)
                    _scaled_bf16_gemm(act, w2_ready[ei], w2_alphas[ei], out=rows)
            elif self._dense_pipeline_armed:
                # Double-buffered weight dequant operands: two of each so the
                # dequant of expert N+1 can run on a secondary stream while the
                # GEMM of expert N reads from the other buffer. The CUDA caching
                # allocator serves these from its free list after the first call.
                w13_bufs = (
                    torch.empty(
                        (2 * size_n, size_k), dtype=dtype, device=device
                    ),
                    torch.empty(
                        (2 * size_n, size_k), dtype=dtype, device=device
                    ),
                )
                w2_bufs = (
                    torch.empty((size_k, size_n), dtype=dtype, device=device),
                    torch.empty((size_k, size_n), dtype=dtype, device=device),
                )
                dq_stream = MuseSpark1xFp4Experts._dense_dq_streams[
                    device.index
                ]
                self._dense_loop_pipelined(
                    active,
                    w13_alphas,
                    w2_alphas,
                    w13_bufs,
                    w2_bufs,
                    dq_stream,
                    dequant,
                    silu_and_mul,
                )
            else:
                # Sequential single-buffer path (self-check or fallback).
                w13 = torch.empty(
                    (2 * size_n, size_k), dtype=dtype, device=device
                )
                w2 = torch.empty((size_k, size_n), dtype=dtype, device=device)
                for ei, rows, eids in active:
                    dequant(True, ei, w13)
                    gate_up = _scaled_bf16_gemm(rows, w13, w13_alphas[ei])
                    act = silu_and_mul(gate_up, expert_ids=eids)
                    dequant(False, ei, w2)
                    _scaled_bf16_gemm(act, w2, w2_alphas[ei], out=rows)
        return x, local_routes

    def _dense_loop_pipelined(
        self,
        active: list[tuple[int, torch.Tensor, torch.Tensor]],
        w13_alphas,
        w2_alphas,
        w13_bufs: tuple[torch.Tensor, torch.Tensor],
        w2_bufs: tuple[torch.Tensor, torch.Tensor],
        dq_stream: torch.cuda.Stream,
        dequant,
        silu_and_mul,
    ) -> None:
        """Dense expert loop with the dequant of the next operand on a secondary stream (ping-pong buffers; optional SM split, see ``_dense_sm_split``)."""
        main_stream = torch.cuda.current_stream()
        set_stream = torch.cuda.set_stream
        n_active = len(active)
        split = MuseSpark1xFp4Experts._dense_sm_split if self._fused is not None else 0
        blocks = split * _DEQUANT_BLOCKS_PER_SM
        # Slot s of w13/w2 is free again once the GEMM that last read it is done.
        w13_free = (torch.cuda.Event(), torch.cuda.Event())
        w2_free = (torch.cuda.Event(), torch.cuda.Event())
        dequant(True, active[0][0], w13_bufs[0])
        # The fresh buffers may reuse blocks main-stream kernels still read.
        dq_stream.wait_stream(main_stream)
        try:
            with _gemm_sm_carveout(split):
                for idx in range(n_active):
                    ei, rows, eids = active[idx]
                    cur = idx & 1
                    nxt = 1 - cur
                    if idx > 0:
                        main_stream.wait_stream(dq_stream)
                    gate_up = _scaled_bf16_gemm(rows, w13_bufs[cur], w13_alphas[ei])
                    w13_free[cur].record(main_stream)
                    if idx >= 2:
                        dq_stream.wait_event(w2_free[cur])
                    set_stream(dq_stream)
                    if blocks:
                        dequant(False, ei, w2_bufs[cur], blocks)
                    else:
                        dequant(False, ei, w2_bufs[cur])
                    set_stream(main_stream)
                    act = silu_and_mul(gate_up, expert_ids=eids)
                    main_stream.wait_stream(dq_stream)
                    _scaled_bf16_gemm(act, w2_bufs[cur], w2_alphas[ei], out=rows)
                    w2_free[cur].record(main_stream)
                    if idx + 1 < n_active:
                        if idx >= 1:
                            dq_stream.wait_event(w13_free[nxt])
                        set_stream(dq_stream)
                        if blocks:
                            dequant(True, active[idx + 1][0], w13_bufs[nxt], blocks)
                        else:
                            dequant(True, active[idx + 1][0], w13_bufs[nxt])
                        set_stream(main_stream)
        finally:
            set_stream(main_stream)

    @torch.no_grad()
    def enable_dense_prefill(self) -> None:
        """Arm the dense large-batch path if it reproduces Marlin on these weights.

        Called once the Marlin weights are in place. The path stays off unless the
        self-check passes, so a platform where the dense operand cannot be built,
        or does not match Marlin's, keeps serving every batch through Marlin.
        """
        self._dense_ready = False
        if (
            not self.use_marlin
            or self.params_dtype != torch.bfloat16
            or not self.w13_weight.is_cuda
        ):
            return
        state = _DensePathState
        if state.broken:
            state.disabled += 1
            return
        try:
            failure, detail = self._dense_self_check()
        except Exception as exc:  # e.g. the kernel does not build on this toolchain
            state.broken = True
            failure, detail = f"{type(exc).__name__}: {str(exc)[:300]}", ""
        self._dense_ready = failure is None
        if failure is None:
            state.armed += 1
            state.detail = state.detail or detail
            self._alloc_dense_pipeline_buffers()
            if self._pipeline_matches_sequential():
                state.pipelined += 1
                if state.pipelined == 1:
                    logger.info("Muse NVFP4 experts: overlapped dequant matches")
            else:
                self._dense_pipeline_armed = False
                state.pipeline_mismatch += 1
                if state.pipeline_mismatch == 1:
                    logger.warning(
                        "Muse NVFP4 experts: overlapped dequant differs from the "
                        "sequential loop; keeping the sequential loop"
                    )
        else:
            if not state.disabled:
                state.detail = failure
                logger.warning(
                    "Muse NVFP4 experts: dense large-batch path disabled, Marlin "
                    "serves every batch (%s)",
                    failure,
                )
            state.disabled += 1

    # Shared secondary CUDA stream for the double-buffered dequant-GEMM overlap.
    # Created once for all layers on a device; all 62 layers execute sequentially,
    # so one stream suffices. Keyed by device ordinal.
    _dense_dq_streams: dict[int, torch.cuda.Stream] = {}
    # SMs the overlapped loop leaves to the dequant (0: none reserved). Process-wide,
    # chosen by timing the candidates at load (muse_spark_w4a16_experts).
    _dense_sm_split = 0
    # Large batches on the fused layout combine the compact route rows through a row
    # map (no [tokens * topk, hidden] buffer). Turned off at load if it ever differs
    # from the buffered combine.
    _dense_rows_combine = True

    # Large batches on the fused layout can find every local expert's dense operands
    # ready: ``prefetch_dense`` expands them on the secondary stream while the forward
    # is busy with the collectives and projections between the attention and the
    # experts, into one set of buffers per device (experts x 3 x intermediate x hidden
    # bf16 values), shared by all layers. Allocated by the load-time check, which
    # keeps them only if the dense loop reproduces its own result from them; the
    # model's first eager large forward then keeps them only if they make it faster.
    _dense_prefetch = True
    _prefetch_failed = False  # a run-time comparison failed: never prefetch again
    _prefetch_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    # Devices whose secondary stream holds a prefetch the current stream has not joined.
    _prefetch_pending: set[int] = set()
    _dense_uid = 0  # > 0 once the fused layout is installed: names the layer in the owner tag
    # Run-time comparisons this layer has made (``_prefetch_intact``): on prefetches its
    # own forward launched, and on ones a CUDA graph replayed.
    _prefetch_eager_checks = 0
    _prefetch_replay_checks = 0
    _prefetch_launched_here = False  # ``prefetch_dense`` ran since the last dense batch
    _dense_uids = 0

    @classmethod
    def alloc_dense_prefetch(cls, fused: FusedW4A16Experts) -> None:
        """Allocate the device's prefetch buffers (once; load time)."""
        device = fused.w13.device
        if device.index in cls._prefetch_buffers:
            return
        if device.index not in cls._dense_dq_streams:
            cls._dense_dq_streams[device.index] = torch.cuda.Stream(device=device)
        experts = fused.num_local_experts
        hidden, inter = fused.dense_shape
        cls._prefetch_buffers[device.index] = (
            torch.empty((experts, 2 * inter, hidden), dtype=torch.bfloat16, device=device),
            torch.empty((experts, hidden, inter), dtype=torch.bfloat16, device=device),
            # The layer whose operands the buffers hold (or are being filled with).
            torch.zeros(1, dtype=torch.int64, device=device),
        )

    @classmethod
    def release_dense_prefetch(cls) -> None:
        """Stop prefetching and drop the buffers (a check failed, or it does not pay)."""
        cls._dense_prefetch = False
        cls._prefetch_buffers.clear()
        cls._prefetch_pending.clear()

    @classmethod
    def dense_prefetch_ready(cls) -> bool:
        """Whether large batches find their operands prefetched as things stand."""
        return cls._dense_prefetch and bool(cls._prefetch_buffers)

    @classmethod
    def set_dense_prefetch(cls, enabled: bool) -> None:
        """Switch the prefetch on or off, keeping its buffers (the model times both)."""
        cls._dense_prefetch = enabled and not cls._prefetch_failed

    def _prefetched_operands(self):
        """The device's prefetch buffers when this layer may have filled them, else None."""
        fused = self._fused
        if fused is None or not MuseSpark1xFp4Experts._dense_prefetch:
            return None
        return MuseSpark1xFp4Experts._prefetch_buffers.get(fused.w13.device.index)

    def _prefetch_intact(self, prefetched, dequant) -> bool:
        """Join the prefetch; on a layer's first uses (eager and replayed), compare the operand written last with a fresh expansion and stop prefetching if they differ."""
        w2_ready = prefetched[1]
        self._join_prefetch(w2_ready.device)
        # A replay runs the captured kernels without calling ``prefetch_dense``.
        counter = (
            "_prefetch_eager_checks"
            if self._prefetch_launched_here
            else "_prefetch_replay_checks"
        )
        self._prefetch_launched_here = False
        checks = getattr(self, counter)
        if checks >= _PREFETCH_RUNTIME_CHECKS:
            return True
        setattr(self, counter, checks + 1)
        last = self.num_local_experts - 1
        fresh = torch.empty_like(w2_ready[last])
        dequant(False, last, fresh)
        if torch.equal(fresh.view(torch.int16), w2_ready[last].view(torch.int16)):
            return True
        MuseSpark1xFp4Experts._dense_prefetch = False
        MuseSpark1xFp4Experts._prefetch_failed = True
        _DensePathState.fallback = _DensePathState.fallback or (
            "prefetched operands differed at run time, expanding in the loop"
        )
        logger.warning("Muse NVFP4 experts: %s", _DensePathState.fallback)
        return False

    @classmethod
    def _join_prefetch(cls, device: torch.device) -> None:
        """Make the current stream wait for a prefetch launched on the secondary one."""
        if device.index in cls._prefetch_pending:
            cls._prefetch_pending.discard(device.index)
            torch.cuda.current_stream().wait_stream(cls._dense_dq_streams[device.index])

    def prefetch_dense(self, num_tokens: int) -> None:
        """Start expanding this layer's dense operands for a ``num_tokens``-token batch on the secondary stream, behind everything queued so far; the owner tag makes the dense loop use them only when they hold this layer's operands. No host sync: a CUDA graph captures it."""
        fused = self._fused
        prefetched = self._prefetched_operands()
        if (
            prefetched is None
            or not fused.dense_ready
            or num_tokens < _DENSE_MIN_TOKENS
            or (
                torch.cuda.is_current_stream_capturing()
                and not is_in_breakable_cuda_graph()
            )
        ):
            return
        w13_ready, w2_ready, owner = prefetched
        device = fused.w13.device
        main_stream = torch.cuda.current_stream()
        dq_stream = MuseSpark1xFp4Experts._dense_dq_streams[device.index]
        if device.index in MuseSpark1xFp4Experts._prefetch_pending:
            # An earlier prefetch was never consumed: keep the streams joined.
            self._join_prefetch(device)
        # No owner while the buffers change. The new owner is written on the
        # secondary stream, behind the kernels: the tag and the operands reach the
        # dense loop together or not at all (e.g. were that stream's work ever
        # left out of a captured graph, the tag would stay 0 and the loop would
        # expand its own operands).
        owner.zero_()
        dq_stream.wait_stream(main_stream)
        torch.cuda.set_stream(dq_stream)
        try:
            for expert in range(fused.num_local_experts):
                fused.dequant(True, expert, w13_ready[expert])
                fused.dequant(False, expert, w2_ready[expert])
            owner.fill_(self._dense_uid)
        finally:
            torch.cuda.set_stream(main_stream)
        MuseSpark1xFp4Experts._prefetch_pending.add(device.index)
        self._prefetch_launched_here = True

    def _alloc_dense_pipeline_buffers(self) -> None:
        """Arm the double-buffered dequant-GEMM pipeline on this layer.

        Creates the shared secondary stream once per device. The double-buffered
        weight operand tensors are allocated per call (the CUDA caching allocator
        makes re-allocation at the same size fast), so 62 layers do not each hold
        a permanent copy.
        """
        packed = self._fused.w13 if self._fused is not None else self.w13_weight
        device = packed.device
        dev_idx = device.index
        if dev_idx not in MuseSpark1xFp4Experts._dense_dq_streams:
            MuseSpark1xFp4Experts._dense_dq_streams[dev_idx] = torch.cuda.Stream(
                device=device
            )
        self._dense_pipeline_armed = True

    def _pipeline_matches_sequential(self) -> bool:
        """Run both expert loops on a side stream, as serving does; bit-exact or off."""
        device = self.w13_weight.device
        generator = torch.Generator().manual_seed(1)
        x = torch.randn(
            (_DENSE_CHECK_TOKENS, self.hidden_size), generator=generator
        ).to(device=device, dtype=torch.bfloat16)
        topk_ids = torch.rand(
            (_DENSE_CHECK_TOKENS, self.global_num_experts), generator=generator
        )
        topk_ids = topk_ids.topk(self.top_k, dim=1).indices.to(device)
        scores = torch.ones(topk_ids.shape, dtype=torch.float32, device=device)
        _, local_ids = self._marlin_expert_outputs(
            x, scores, topk_ids, large_batch=False
        )
        main = torch.cuda.current_stream()
        side = torch.cuda.Stream(device=device)
        side.wait_stream(main)
        results = []
        with torch.cuda.stream(side):
            for armed in (False, True):
                self._dense_pipeline_armed = armed
                out = torch.zeros(
                    (local_ids.numel(), self.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self._dense_expert_outputs(x, local_ids, out)
                results.append(out)
        main.wait_stream(side)
        self._dense_pipeline_armed = True
        live = local_ids.view(-1) >= 0
        return torch.equal(
            results[0][live].view(torch.int16), results[1][live].view(torch.int16)
        )

    def _dense_self_check(self) -> tuple[Optional[str], str]:
        """Compare the dense path with Marlin on this layer's weights.

        Returns ``(failure, detail)``; ``failure`` is None when the paths agree.
        """
        device = self.w13_weight.device
        experts, probes = self.num_local_experts, _DENSE_CHECK_PROBES
        size_h, size_i = self.hidden_size, self.intermediate_size_per_partition
        rows = experts * probes
        row_expert = torch.arange(
            experts, dtype=torch.int32, device=device
        ).repeat_interleave(probes)
        row_probe = torch.arange(probes, device=device).repeat(experts)
        # 1. A one-hot input reads one column of the operand back through either
        #    path with nothing to sum, so the two must agree exactly. Every expert
        #    is probed at all 16 positions of a k-tile: in its first tile, its last
        #    and tiles in between.
        for name, weight, scale, scale_2, size_n, size_k in (
            (
                "gate_up",
                self.w13_weight,
                self.w13_weight_scale,
                self.w13_weight_scale_2,
                2 * size_i,
                size_h,
            ),
            (
                "down",
                self.w2_weight,
                self.w2_weight_scale,
                self.w2_weight_scale_2,
                size_h,
                size_i,
            ),
        ):
            k_tiles = size_k // 16
            tile = (row_expert * 11 + row_probe * 37) % k_tiles
            tile = tile.masked_fill(row_probe == 0, 0)
            tile = tile.masked_fill(row_probe == probes - 1, k_tiles - 1)
            a = torch.zeros((rows, size_k), dtype=torch.bfloat16, device=device)
            a[torch.arange(rows, device=device), tile * 16 + row_probe] = 1.0
            want = self._marlin_probe(a, row_expert, weight, scale, scale_2, size_n)
            operand = torch.empty(
                (size_n, size_k), dtype=torch.bfloat16, device=device
            )
            differing = torch.zeros((), dtype=torch.int64, device=device)
            with _fp32_split_k_sums():
                for expert in range(experts):
                    sel = slice(expert * probes, (expert + 1) * probes)
                    got = self._dense_gemm(
                        a[sel], weight, scale, scale_2[expert], expert, operand
                    )
                    # Equal as numbers (+0 and -0) or as bit patterns (NaN payloads).
                    differing += (
                        (got != want[sel])
                        & (got.view(torch.int16) != want[sel].view(torch.int16))
                    ).sum()
            differing = int(differing)
            if differing:
                return (
                    f"{name}: {differing} of {rows * size_n} one-hot products "
                    "differ from Marlin",
                    "",
                )
        # 2. End to end on a random batch. The two paths share every operand and
        #    differ by the order of the fp32 summations only, i.e. by the bf16
        #    rounding of the occasional sum that sits on a rounding boundary.
        # A private CPU generator: the process-wide RNG streams stay untouched.
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(
            (_DENSE_CHECK_TOKENS, size_h), generator=generator, dtype=torch.float32
        )
        x = x.to(device=device, dtype=torch.bfloat16)
        topk_ids = torch.rand(
            (_DENSE_CHECK_TOKENS, self.global_num_experts),
            generator=generator,
            dtype=torch.float32,
        )
        topk_ids = topk_ids.topk(self.top_k, dim=1).indices.to(device)
        scores = torch.ones(topk_ids.shape, dtype=torch.float32, device=device)
        want, local_ids = self._marlin_expert_outputs(
            x, scores, topk_ids, large_batch=False
        )
        got = torch.empty_like(want).view(-1, size_h)
        self._dense_expert_outputs(x, local_ids, got)
        live = local_ids.view(-1) >= 0
        want = want.reshape(-1, size_h)[live].float()
        got = got[live].float()
        if want.shape[0] == 0:
            return "the random batch routed nothing to this rank", ""
        row_max = want.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
        error = ((got - want).abs() / row_max).max().item()
        identical = (got == want).float().mean().item()
        detail = (
            f"one-hot products exact; random batch: max deviation {error:.1e} of "
            f"the row maximum, {identical:.1%} of the elements identical"
        )
        if not (
            error <= _DENSE_CHECK_MAX_ERROR and identical >= _DENSE_CHECK_MIN_IDENTICAL
        ):
            return f"random batch disagrees with Marlin ({detail})", detail
        return None, detail

    def _marlin_probe(
        self,
        a: torch.Tensor,
        row_expert: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        scale_2: torch.Tensor,
        size_n: int,
    ) -> torch.Tensor:
        """One stock Marlin GEMM: row i of ``a`` through local expert ``row_expert[i]``.

        The call is the second GEMM of ``_marlin_expert_outputs`` (one route per
        input row) with its operands exchanged.
        """
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        rows, size_k = a.shape
        is_ep = self._expert_map is not None
        block_size_m = 16
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            row_expert.view(rows, 1),
            block_size_m,
            self.global_num_experts if is_ep else self.num_local_experts,
            return_inactive_prefix_count=not is_ep,
        )
        return moe_wna16_marlin_gemm(
            a,
            torch.empty((rows, size_n), dtype=a.dtype, device=a.device),
            weight,
            None,
            scale,
            scale_2,
            None,
            None,
            None,
            marlin_make_workspace(a.device, max_blocks_per_sm=4),
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            torch.ones((rows, 1), dtype=torch.float32, device=a.device),
            moe_block_size=block_size_m,
            top_k=1,
            mul_topk_weights=False,
            is_ep=is_ep,
            b_q_type=scalar_types.float4_e2m1f,
            size_m=rows,
            size_n=size_n,
            size_k=size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=not is_ep,
        )

    def _dense_operands(self):
        """(dequant(gate_up, expert, out), gate/up scales, down scales) of the packed experts.

        The dense path scales each GEMM result by the expert's scale; both layouts expand to a scaled copy
        of the checkpoint values (Marlin's carries 2^-119, the fused kernel's 2^-62). The fused layout's
        scales are host floats (bf16 values, exact), applied in the GEMM epilogue; Marlin's are bf16
        tensors that multiply the rounded product, as in Marlin's own epilogue.
        """
        if self._fused is not None:
            fused = self._fused
            return fused.dequant, *fused.dense_alphas()
        from sglang.kernels.ops.moe.nvfp4_marlin_dequant import (
            nvfp4_marlin_dequant_bf16,
        )

        def dequant(gate_up: bool, expert: int, out: torch.Tensor) -> None:
            if gate_up:
                nvfp4_marlin_dequant_bf16(
                    self.w13_weight, self.w13_weight_scale, out, expert
                )
            else:
                nvfp4_marlin_dequant_bf16(
                    self.w2_weight, self.w2_weight_scale, out, expert
                )

        return (
            dequant,
            self.w13_weight_scale_2.unbind(0),
            self.w2_weight_scale_2.unbind(0),
        )

    def set_dense_pipeline(self, pipelined: bool) -> None:
        """Run the dense large-batch loop with the dequant on a second stream, or in line."""
        if pipelined:
            self._alloc_dense_pipeline_buffers()
        else:
            self._dense_pipeline_armed = False

    def install_fused_w4a16(self, fused: FusedW4A16Experts) -> None:
        """Serve this layer from the fused kernel's layout; the checkpoint tensors are dropped."""
        self._fused = fused
        MuseSpark1xFp4Experts._dense_uids += 1
        self._dense_uid = MuseSpark1xFp4Experts._dense_uids
        for name in (
            "gate_up_proj",
            "down_proj",
            "gate_up_proj_weight_scale",
            "down_proj_weight_scale",
            "gate_up_proj_weight_scale_2",
            "down_proj_weight_scale_2",
        ):
            self._parameters.pop(name, None)

    def _forward_fused(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Experts, post-expert norm and weighted sum on the fused W4A16 layout.

        Batches of up to ``max_tokens`` tokens (decode, verify) run as one kernel call, which CUDA graphs
        capture; larger ones run host-planned (an eager break in a breakable graph).
        """
        fused = self._fused
        x = hidden_states.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        if ids.data_ptr() % 16:  # the kernel loads the ids 16 bytes at a time
            ids = ids.clone()
        weights = topk_scores.to(torch.float32).contiguous()
        out = torch.empty(
            (x.shape[0], self.hidden_size), dtype=torch.bfloat16, device=x.device
        )
        if x.shape[0] == 0:
            return out
        self._join_prefetch(x.device)
        if x.shape[0] <= fused.max_tokens or (
            torch.cuda.is_current_stream_capturing() and not is_in_breakable_cuda_graph()
        ):
            fused.token_major(
                x,
                ids,
                weights,
                out,
                self._post_expert_norm_weight,
                self._post_expert_norm_eps,
            )
        else:
            self._fused_large_batch_into(x, ids, weights, out)
        return out

    def _fused_large_batch_into_impl(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Fill ``out`` for a large batch on the fused layout, planned on the host.

        Dense GEMMs from ``_DENSE_MIN_TOKENS`` tokens on, else expert-sorted kernel calls; a path that
        fails is switched off and the batch runs as token slices of the kernel, which always work.
        """
        report_fused_w4a16(large_batch=True)
        fused = self._fused
        norm_weight = self._post_expert_norm_weight
        eps = self._post_expert_norm_eps
        dense = fused.dense_ready and x.shape[0] >= _DENSE_MIN_TOKENS
        try:
            if dense:
                self.fused_dense_into(x, ids, weights, out, norm_weight, eps)
                return
            if fused.route_major_ready:
                fused.route_major(x, ids, weights, out, norm_weight, eps)
                return
        except Exception as exc:  # keep serving through token slices
            if dense:
                fused.dense_ready = False
            else:
                fused.route_major_ready = False
            if not _DensePathState.fallback:
                _DensePathState.fallback = (
                    f"fused {'dense' if dense else 'host-planned'} to token slices "
                    f"({type(exc).__name__}: {str(exc)[:300]})"
                )
                logger.warning(
                    "Muse NVFP4 experts: large-batch path failed, %s",
                    _DensePathState.fallback,
                )
        fused.token_major(x, ids, weights, out, norm_weight, eps)

    # Capture runs a break only to record its buffers; warmup and replay run the body.
    _fused_large_batch_into = eager_on_graph(
        capture_stub=lambda *args, **kwargs: None
    )(_fused_large_batch_into_impl)

    def fused_dense_into(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> None:
        """Dense large-batch path on the fused layout: per-route outputs of cuBLAS GEMMs over each
        expert's expanded operand, then the post-expert norm and weighted sum into ``out``. Eager only."""
        num_tokens, topk = ids.shape
        local_ids = self._expert_map.index_select(0, ids.view(-1)).view(
            num_tokens, topk
        )
        if not MuseSpark1xFp4Experts._dense_rows_combine:
            self._fused_dense_into_buffered(x, local_ids, weights, out, norm_weight, eps)
            return
        result = self._dense_expert_rows(x, local_ids)
        if result is None:  # no route on this rank
            out.zero_()
            return
        rows, local_routes = result
        # Route -> its row in ``rows``, -1 for other ranks' routes: the combine reads
        # the compact rows in place of a [tokens * topk, hidden] copy.
        row_of_route = torch.full(
            (num_tokens * topk,), -1, dtype=torch.int32, device=x.device
        )
        row_of_route.index_copy_(
            0,
            local_routes,
            torch.arange(local_routes.numel(), dtype=torch.int32, device=x.device),
        )
        try:
            fused_post_expert_norm_weighted_sum_rows(
                rows,
                row_of_route.view(num_tokens, topk),
                weights,
                norm_weight,
                eps,
                out,
            )
        except Exception as exc:  # e.g. the kernel does not build: combine through the buffer
            MuseSpark1xFp4Experts._dense_rows_combine = False
            logger.warning(
                "Muse NVFP4 experts: row-map combine failed (%s: %s); using the route buffer",
                type(exc).__name__,
                str(exc)[:300],
            )
            outputs = torch.empty(
                (num_tokens * topk, self.hidden_size), dtype=x.dtype, device=x.device
            )
            outputs.index_copy_(0, local_routes, rows)
            out.copy_(
                fused_post_expert_norm_weighted_sum(
                    outputs.view(num_tokens, topk, self.hidden_size),
                    weights,
                    norm_weight=norm_weight,
                    eps=eps,
                    weight_first=True,
                    slot_expert_ids=local_ids,
                )
            )

    def _fused_dense_into_buffered(
        self,
        x: torch.Tensor,
        local_ids: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> None:
        """``fused_dense_into`` through a [tokens * topk, hidden] route buffer (the
        reference for the row-map combine, and its fallback)."""
        num_tokens, topk = local_ids.shape
        outputs = torch.empty(
            (num_tokens * topk, self.hidden_size), dtype=x.dtype, device=x.device
        )
        self._dense_expert_outputs(x, local_ids, outputs)
        out.copy_(
            fused_post_expert_norm_weighted_sum(
                outputs.view(num_tokens, topk, self.hidden_size),
                weights,
                norm_weight=norm_weight,
                eps=eps,
                weight_first=True,
                slot_expert_ids=local_ids,
            )
        )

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
        if not _DensePathState.reported:
            _maybe_report_dense_path()
        report_fused_w4a16()
        if pre_expert_norm is not None:
            hidden_states = pre_expert_norm(hidden_states)
        if self._fused is not None:
            if self._post_expert_norm is not post_expert_norm:
                self.set_post_expert_norm(post_expert_norm)
            return self._forward_fused(hidden_states, topk_scores, topk_ids)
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
