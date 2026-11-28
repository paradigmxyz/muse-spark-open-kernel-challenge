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
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import torch
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    fused_norm_fp4_quant,
    fused_norm_fp4_quant_static,
)
from sglang.kernels.ops.moe import marlin_nvfp4_moe_wgmma as moe_wgmma
from sglang.kernels.ops.moe import muse_spark_ep_rebalance as ep_rebalance
from sglang.kernels.ops.moe import nvfp4_marlin_moe_decode as moe_decode
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.runtime_context import get_exec, get_schedule, get_spec
from sglang.srt.utils.common import get_device_capability, is_cuda, print_warning_once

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


class MarlinRoutePlan(msgspec.Struct, frozen=True):
    """Expert schedule of one routed batch: block tables, or the decode kernel's plan."""

    local_topk_ids: torch.Tensor
    sorted_token_ids: Optional[torch.Tensor] = None
    expert_ids: Optional[torch.Tensor] = None
    num_tokens_post_padded: Optional[torch.Tensor] = None
    block_size_m: int = 0
    use_wgmma: bool = False
    decode_plan: Optional[torch.Tensor] = None
    decode_mid: bool = False

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            t for t in msgspec.structs.astuple(self) if isinstance(t, torch.Tensor)
        )


class MarlinRoutedOutputs(msgspec.Struct, frozen=True, kw_only=True):
    """Per-route Marlin expert outputs before the post-expert norm and top-k sum."""

    expert_outputs: torch.Tensor
    topk_scores: torch.Tensor
    local_topk_ids: torch.Tensor
    post_expert_norm: nn.Module
    norm_weight: Optional[torch.Tensor]
    norm_eps: float
    norm_weight_first: bool

    def finalize(
        self, rows: slice = slice(None), out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Finalized ``[tokens, hidden]`` rows, identical to finalizing all at once."""
        if self.norm_weight is None:
            output = finalize_identity_with_post_expert_norm(
                expert_outputs=self.expert_outputs[rows],
                topk_scores=self.topk_scores[rows],
                post_expert_norm=self.post_expert_norm,
                out_dtype=self.expert_outputs.dtype,
                slot_expert_ids=self.local_topk_ids[rows],
            )
            return output if out is None else out.copy_(output)
        return fused_post_expert_norm_weighted_sum(
            self.expert_outputs[rows],
            self.topk_scores[rows],
            norm_weight=self.norm_weight,
            eps=self.norm_eps,
            weight_first=self.norm_weight_first,
            slot_expert_ids=self.local_topk_ids[rows],
            out=out,
        )


def align_wgmma_routes(
    local_topk_ids: torch.Tensor, *, num_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block tables of the SM90 wgmma expert GEMMs for local ids (-1 elsewhere)."""
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        local_topk_ids,
        moe_wgmma.MARLIN_NVFP4_MOE_WGMMA_BLOCK_M,
        num_local_experts,
        ignore_invalid_expert=True,
    )
    num_tokens_post_padded = torch.cat(
        (num_tokens_post_padded, num_tokens_post_padded.new_zeros(1))
    )
    return sorted_token_ids, expert_ids, num_tokens_post_padded


def wgmma_buffer_rows(num_sorted: int) -> int:
    """wgmma pass buffer rows: ``num_sorted`` plus an EP rebalance table's borrowed slots."""
    block_m = moe_wgmma.MARLIN_NVFP4_MOE_WGMMA_BLOCK_M
    return (
        -(-(num_sorted + (ep_rebalance.MAX_SLOTS - 1) * (block_m - 1)) // block_m)
        * block_m
    )


def wgmma_expert_outputs(
    hidden_states: torch.Tensor,
    *,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    intermediate_size: int,
    gate_up_gemm: Callable[..., torch.Tensor],
    down_gemm: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """[tokens, top_k, hidden] local-route outputs of the SM90 wgmma GEMMs (others undefined)."""
    hidden_states = hidden_states.contiguous()
    num_tokens, size_k = hidden_states.shape
    num_routes = num_tokens * top_k
    num_sorted, rows = (
        sorted_token_ids.numel(),
        wgmma_buffer_rows(sorted_token_ids.numel()),
    )
    sorted_input = hidden_states.new_empty((rows, size_k))[:num_sorted]
    intermediate = hidden_states.new_empty((rows, intermediate_size))[:num_sorted]
    output = sorted_input.view(-1)[: num_routes * size_k].view(num_routes, size_k)
    alignment = dict(
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=num_routes,
    )
    moe_wgmma.marlin_nvfp4_moe_wgmma_gather_rows(
        a=hidden_states,
        a_sorted=sorted_input,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        top_k=top_k,
        num_valid_tokens=num_routes,
    )
    gate_up_gemm(
        a_sorted=sorted_input,
        c=intermediate,
        c_rows_sorted=True,
        silu_and_mul=True,
        **alignment,
    )
    down_gemm(a_sorted=intermediate, c=output, c_rows_sorted=False, **alignment)
    return output.view(num_tokens, top_k, size_k)


def _nvfp4_gemm(codes: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor):
    return functools.partial(
        moe_wgmma.marlin_nvfp4_moe_wgmma_gemm,
        b_q_weight=codes,
        b_scales=scales,
        global_scale=global_scale,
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
        self.ep_rebalance: Optional[EpRebalance] = None
        self._resolve_sm90_kernels(
            capability, hidden_size, intermediate_size, num_local_experts
        )

    def _resolve_sm90_kernels(
        self,
        capability: Optional[tuple[int, int]],
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
    ) -> None:
        """Flag thresholds if this layer runs all SM90 decode/mid/wgmma kernels, else 0."""
        moe = get_exec().moe
        for name in ("_ep_perm", "_ep_local", "_ep_load"):
            self.register_buffer(name, None, persistent=False)
        min_rows = moe.marlin_moe_wgmma_prefill_min_rows_per_expert
        max_rows = moe.marlin_moe_decode_kernel_max_rows_per_expert
        self.wgmma_prefill_min_rows_per_expert = 0
        self.decode_kernel_max_rows_per_expert = 0
        self._decode_kernel_max_routes = self._mid_kernel_max_routes = 0
        self.relayouts_marlin_codes = False
        if min_rows == 0 and max_rows == 0:
            return
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled

        if not (
            min_rows > 0
            and max_rows > 0
            and not is_dp_attention_enabled()
            and self.use_marlin
            and capability == (9, 0)
            and self.params_dtype == torch.bfloat16
            and moe_decode.nvfp4_marlin_moe_decode_supported(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_local_experts=num_local_experts,
            )
        ):
            print_warning_once("NVFP4 experts: --marlin-moe-*-rows-per-expert ignored")
            return
        moe_wgmma.warmup_marlin_nvfp4_moe_wgmma()
        moe_decode.build_nvfp4_marlin_moe_decode(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
        self._decode_kernel_max_routes = moe_decode.nvfp4_marlin_moe_decode_max_routes(
            num_local_experts
        )
        self._mid_kernel_max_routes = moe_decode.nvfp4_marlin_moe_decode_max_routes(
            num_local_experts, mid=True
        )
        self.wgmma_prefill_min_rows_per_expert = min_rows
        self.decode_kernel_max_rows_per_expert = max_rows
        self.relayouts_marlin_codes = True
        if moe.muse_spark_ep_placement_steps > 0 and self._expert_map is not None:
            dev = self._expert_map.device
            self._ep_perm = torch.arange(
                self.global_num_experts, dtype=torch.int32, device=dev
            )
            self._ep_local = self._expert_map.clone()
            self._ep_load = torch.zeros(
                num_local_experts, dtype=torch.int32, device=dev
            )

    @property
    def expert_map(self) -> Optional[torch.Tensor]:
        """Global expert id to local slot (-1 off this rank); None if all are local."""
        return self._expert_map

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

    def plan_marlin_routes(
        self,
        topk_ids: torch.Tensor,
        *,
        ids_are_local: bool = False,
        allow_wgmma: bool = False,
    ) -> MarlinRoutePlan:
        """Map routes to local experts and plan them (shape/config only, so graphs replay it)."""
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )

        num_tokens, topk = topk_ids.shape
        expert_map = self._expert_map
        if ids_are_local:
            local_topk_ids = topk_ids
        elif expert_map is not None:
            local_topk_ids = _map_topk_ids_to_local_experts(topk_ids, expert_map)
        else:
            local_topk_ids = topk_ids.to(torch.int32).contiguous()

        num_routes = num_tokens * topk
        rows_per_expert = num_routes / self.global_num_experts
        if self.relayouts_marlin_codes:
            # Marlin can't read r1 codes: every batch size runs wgmma, mid or decode.
            min_rows = self.wgmma_prefill_min_rows_per_expert
            use_wgmma = allow_wgmma and rows_per_expert >= min_rows
            if use_wgmma or num_routes > self._mid_kernel_max_routes:
                return self._plan_wgmma_routes(local_topk_ids)
            return self._plan_decode_kernel_routes(
                local_topk_ids,
                mid=rows_per_expert > self.decode_kernel_max_rows_per_expert
                or num_routes > self._decode_kernel_max_routes,
            )

        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            if rows_per_expert / block_size_m < 0.9:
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
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                local_topk_ids,
                block_size_m,
                self.num_local_experts,
                return_inactive_prefix_count=expert_map is None,
            )

        return MarlinRoutePlan(
            local_topk_ids=local_topk_ids,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            block_size_m=block_size_m,
        )

    def _plan_decode_kernel_routes(
        self, local_topk_ids: torch.Tensor, *, mid: bool
    ) -> MarlinRoutePlan:
        return MarlinRoutePlan(
            local_topk_ids=local_topk_ids,
            decode_plan=moe_decode.nvfp4_marlin_moe_decode_plan(
                local_topk_ids,
                num_local_experts=self.num_local_experts,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size_per_partition,
                mid=mid,
                load=self._ep_load,
            ),
            decode_mid=mid,
        )

    def _plan_wgmma_routes(self, local_topk_ids: torch.Tensor) -> MarlinRoutePlan:
        sorted_token_ids, expert_ids, num_tokens_post_padded = align_wgmma_routes(
            local_topk_ids, num_local_experts=self.num_local_experts
        )

        return MarlinRoutePlan(
            local_topk_ids=local_topk_ids,
            sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            block_size_m=moe_wgmma.MARLIN_NVFP4_MOE_WGMMA_BLOCK_M,
            use_wgmma=True,
        )

    def _wgmma_expert_outputs(
        self, hidden_states: torch.Tensor, route_plan: MarlinRoutePlan
    ) -> torch.Tensor:
        """Expert outputs from the SM90 wgmma GEMMs on Marlin's weights."""
        return wgmma_expert_outputs(
            hidden_states,
            sorted_token_ids=route_plan.sorted_token_ids,
            expert_ids=route_plan.expert_ids,
            num_tokens_post_padded=route_plan.num_tokens_post_padded,
            top_k=route_plan.local_topk_ids.shape[1],
            intermediate_size=self.intermediate_size_per_partition,
            gate_up_gemm=_nvfp4_gemm(
                self.w13_weight, self.w13_weight_scale, self.w13_weight_scale_2
            ),
            down_gemm=_nvfp4_gemm(
                self.w2_weight, self.w2_weight_scale, self.w2_weight_scale_2
            ),
        )

    def _marlin_expert_outputs(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        route_plan: Optional[MarlinRoutePlan] = None,
        allow_wgmma: bool = False,
        rebalance: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local routes; finalization skips undefined inactive slots."""
        if (
            rebalance is not None
            and route_plan is None
            and self.ep_rebalance is not None
            and topk_ids.numel()
            >= self.wgmma_prefill_min_rows_per_expert * self.global_num_experts
        ):
            return self.ep_rebalance.expert_outputs(
                self, hidden_states, topk_ids, rebalance
            )
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm

        if route_plan is None:
            route_plan = self.plan_marlin_routes(topk_ids, allow_wgmma=allow_wgmma)
        hidden_states = hidden_states.contiguous()
        local_topk_ids = route_plan.local_topk_ids
        if route_plan.use_wgmma:
            return (
                self._wgmma_expert_outputs(hidden_states, route_plan),
                local_topk_ids,
            )
        if route_plan.decode_plan is not None:
            return (
                moe_decode.nvfp4_marlin_moe_decode(
                    hidden_states,
                    route_plan.decode_plan,
                    local_topk_ids.shape[1],
                    self.w13_weight,
                    self.w13_weight_scale,
                    self.w13_weight_scale_2,
                    self.w2_weight,
                    self.w2_weight_scale,
                    self.w2_weight_scale_2,
                    mid=route_plan.decode_mid,
                ),
                local_topk_ids,
            )
        num_tokens, size_k = hidden_states.shape
        topk = topk_ids.shape[1]
        size_n = self.intermediate_size_per_partition
        gemm1_n = 2 * size_n
        expert_map = self._expert_map
        sorted_token_ids = route_plan.sorted_token_ids
        expert_ids = route_plan.expert_ids
        num_tokens_post_padded = route_plan.num_tokens_post_padded
        block_size_m = route_plan.block_size_m
        topk_weights = topk_scores.to(torch.float32).contiguous()

        # Both aligners emit ascending block IDs with inactive blocks first;
        # no expert remapping occurs after this ordering is established.
        # Zeroed at Marlin prep; each GEMM resets the locks it takes.
        workspace = self.workspace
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
        route_plan: Optional[MarlinRoutePlan] = None,
        allow_wgmma: bool = False,
        rebalance: Optional[torch.Tensor] = None,
        finalize: bool = True,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | MarlinRoutedOutputs:
        """Without ``finalize``: before the post-expert norm and top-k sum."""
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
            hidden_states,
            topk_scores,
            topk_ids,
            route_plan=route_plan,
            allow_wgmma=allow_wgmma,
            rebalance=rebalance,
        )
        if self._post_expert_norm is not post_expert_norm:
            self.set_post_expert_norm(post_expert_norm)
        routed = MarlinRoutedOutputs(
            expert_outputs=expert_outputs,
            topk_scores=topk_scores,
            local_topk_ids=local_topk_ids,
            post_expert_norm=post_expert_norm,
            norm_weight=self._post_expert_norm_weight,
            norm_eps=self._post_expert_norm_eps,
            norm_weight_first=self._post_expert_norm_weight_first,
        )
        return routed.finalize(out=out) if finalize else routed

    marlin_routed_outputs = functools.partialmethod(_forward_marlin, finalize=False)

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
        route_plan: Optional[MarlinRoutePlan] = None,
        allow_wgmma: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``out`` (Marlin only): storage for the finalized output."""
        if self.use_marlin:
            return self._forward_marlin(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                route_plan=route_plan,
                allow_wgmma=allow_wgmma,
                out=out,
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


class EpRebalance(msgspec.Struct, frozen=True, kw_only=True):
    """One layer's view of --muse-spark-prefill-ep-rebalance-pull-blocks (see that flag's help)."""

    rank: int
    peers: torch.Tensor
    gs_all: tuple
    scratch: tuple
    gs: tuple
    stream: torch.cuda.Stream
    pull_blocks: int

    def expert_outputs(self, experts, x, topk_ids, real):
        """Wgmma-path expert outputs with lent routes left out and borrowed ones computed here."""
        ids, x = topk_ids.to(torch.int32).contiguous(), x.contiguous()
        num_ranks, slots = self.peers.shape[1], self.scratch[0].shape[0]
        real = real.view(1).to(torch.int32)
        # H200-measured tuning, as is setup slots=4 (SM90 wgmma path). Costs in rows (~0.134 us each): first pull ~50 us, each slot ~6 us.
        assign, slot, borrowed, _ = ep_rebalance.plan(
            ids, real, num_experts=experts.global_num_experts, num_ranks=num_ranks,
            slots=slots, min_move=256, first_cost=374, slot_cost=44,
            cap=ids.numel() // (2 * num_ranks), max_lend=3,
        )  # fmt: skip
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            ep_rebalance.pull(borrowed[self.rank], self.peers, self.scratch, self.gs_all,
                              self.gs, num_ctas=self.pull_blocks)  # fmt: skip
        own, bor, fin = ep_rebalance.map_routes(ids, real, assign, slot, rank=self.rank)
        routes, bm = ids.numel(), moe_wgmma.MARLIN_NVFP4_MOE_WGMMA_BLOCK_M
        rows = wgmma_buffer_rows(
            (routes + (experts.num_local_experts + 1) * (bm - 1) + 3) // 4 * 4
        )
        sorted_ids, expert_ids, ntpp = ep_rebalance.route_tables(
            own, bor, num_experts=experts.global_num_experts, num_ranks=num_ranks, slots=slots, rows=rows, block_m=bm
        )  # fmt: skip
        x_sorted = x.new_empty((rows, x.shape[1]))
        mid = x.new_empty((rows, experts.intermediate_size_per_partition))
        moe_wgmma.marlin_nvfp4_moe_wgmma_gather_rows(
            a=x, a_sorted=x_sorted, sorted_token_ids=sorted_ids, num_tokens_post_padded=ntpp[0],
            top_k=ids.shape[1], num_valid_tokens=routes,
        )  # fmt: skip
        codes13, scales13, codes2, scales2 = (
            t.view(slots, *w.view(torch.uint8).shape[1:])
            for t, w in zip(self.scratch, (experts.w13_weight, experts.w13_weight_scale,
                                           experts.w2_weight, experts.w2_weight_scale))
        )  # fmt: skip
        gemms = (
            (_nvfp4_gemm(experts.w13_weight, experts.w13_weight_scale, experts.w13_weight_scale_2),
             _nvfp4_gemm(experts.w2_weight, experts.w2_weight_scale, experts.w2_weight_scale_2), ntpp[1]),
            (_nvfp4_gemm(codes13, scales13, self.gs[0]), _nvfp4_gemm(codes2, scales2, self.gs[1]), ntpp[2]),
        )  # fmt: skip
        table = dict(
            sorted_token_ids=sorted_ids, expert_ids=expert_ids, num_valid_tokens=routes
        )
        for i, (gate_up, _, padded) in enumerate(gemms):
            if i:
                main.wait_stream(self.stream)
            gate_up(a_sorted=x_sorted, c=mid, c_rows_sorted=True, silu_and_mul=True,
                    num_tokens_post_padded=padded, **table)  # fmt: skip
        out = x_sorted.view(-1)[: routes * x.shape[1]].view(routes, x.shape[1])
        for _, down, padded in gemms:
            down(a_sorted=mid, c=out, c_rows_sorted=False, num_tokens_post_padded=padded, **table)  # fmt: skip
        return out.view(ids.shape[0], ids.shape[1], x.shape[1]), fin


def setup_ep_rebalance(
    layers: list, *, pull_blocks: int, group, slots: int = 4
) -> bool:
    """Bind an ``EpRebalance`` to every layer if all ranks can IPC-map each other's experts."""
    import torch.distributed as dist

    from sglang.kernels.ops.communication.all_reduce import IPCManager
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    rank, size, cpu = group.rank_in_group, group.world_size, group.cpu_group
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")

    def agree(value):
        got = [None] * size
        dist.all_gather_object(got, value, group=cpu)
        return got if all(g is not None for g in got) else None

    if not dist.is_initialized() or not all(
        e.relayouts_marlin_codes and e.local_expert_offset == rank * e.num_local_experts
        and e.global_num_experts == size * e.num_local_experts for e in layers
    ):  # fmt: skip
        return False
    handles, mgr, tensors = None, None, [getattr(e, n) for e in layers for n in names]
    try:
        if not any(
            is_vmm_pointer(t.data_ptr()) or not t.is_contiguous() for t in tensors
        ):
            mgr = IPCManager()
            handles = [
                (list(h), int(o))
                for h, o in mgr.batch_get_handles([t.data_ptr() for t in tensors])
            ]
    except Exception:
        pass
    got = agree(handles)
    ptrs = None
    if got is not None:
        try:
            ptrs = [[t.data_ptr() for t in tensors] if r == rank else list(mgr.batch_open_handles(g))
                    for r, g in enumerate(got)]  # fmt: skip
        except Exception:
            pass
    if agree(ptrs is not None or None) is None:
        print_warning_once(
            "--muse-spark-prefill-ep-rebalance-pull-blocks: no peer mapping of the experts; off"
        )
        return False
    dev = tensors[0].device
    peers = (
        torch.tensor(ptrs, dtype=torch.int64, device=dev)
        .T.reshape(len(layers), 4, size)
        .contiguous()
    )
    local = torch.stack(
        [
            torch.stack((e.w13_weight_scale_2, e.w2_weight_scale_2)).float().cpu()
            for e in layers
        ]
    )
    gs_all = torch.cat(agree(local), dim=2).to(dev, torch.bfloat16)
    per_expert = [
        t.numel() * t.element_size() // layers[0].num_local_experts for t in tensors[:4]
    ]
    scratch = tuple(
        torch.empty((slots, b), dtype=torch.uint8, device=dev) for b in per_expert
    )
    gs = tuple(torch.empty(slots, dtype=torch.bfloat16, device=dev) for _ in range(2))
    stream = torch.cuda.Stream()
    ep_rebalance._module(layers[0].global_num_experts, size)
    for i, e in enumerate(layers):
        e.ep_rebalance = EpRebalance(rank=rank, peers=peers[i], gs_all=(gs_all[i, 0], gs_all[i, 1]),
                                     scratch=scratch, gs=gs, stream=stream, pull_blocks=pull_blocks)  # fmt: skip
    _IPC_KEEPALIVE.append(mgr)
    print_warning_once(
        f"EP rebalance on: {len(layers)} MoE layers, {slots} slots of {sum(per_expert)} B per rank"
    )
    return True


_IPC_KEEPALIVE: list = []
_EP_SCALARS = (
    "w13_weight_scale_2",
    "w2_weight_scale_2",
    "gate_up_proj_input_scale",
    "down_proj_input_scale",
)


@functools.lru_cache(maxsize=4)
def _ep_cost_table(tokens: int):
    """Measured H200 (SM90-only) decode/mid-kernel us of an expert with m <= tokens routes, and log m!."""
    import math

    import numpy as np

    def rows(m: int) -> float:
        n = -(-m // 32)
        return sum(
            max(7.0, 6.0 + 1.27 * -(-(m // n + (i < m % n)) // 8)) for i in range(n)
        )

    return np.array([rows(m) if m else 0.0 for m in range(tokens + 1)]), np.array(
        [math.lgamma(m + 1.0) for m in range(tokens + 1)]
    )


def ep_expected_cost(counts, top_k: int, tokens: int):
    """Each expert's expected decode time at ``tokens`` per batch, given its routes ``counts``."""
    import numpy as np

    cost, lg = _ep_cost_table(tokens)
    m = np.arange(tokens + 1)
    p = np.clip(counts * top_k / max(counts.sum(), 1), 1e-9, 1 - 1e-9)[:, None]
    logpmf = lg[-1] - lg - lg[::-1] + m * np.log(p) + (tokens - m) * np.log1p(-p)
    return np.exp(logpmf) @ cost


def ep_place(cost, perm, ranks: int, max_swaps: int = 8):
    """Greedy swaps between the costliest and cheapest rank; ``perm``: logical -> physical."""
    import numpy as np

    perm, n = perm.copy(), len(perm) // ranks
    for _ in range(max_swaps):
        load = np.bincount(perm // n, weights=cost, minlength=ranks)
        hi, lo = int(np.argmax(load)), int(np.argmin(load))
        a, b = np.where(perm // n == hi)[0], np.where(perm // n == lo)[0]
        d = cost[a][:, None] - cost[b][None, :]
        gap = load[hi] - load[lo]
        score = np.where(d > 0, np.abs(gap - 2 * d), np.inf)
        i, j = np.unravel_index(np.argmin(score), score.shape)
        if not score[i, j] < gap:
            break
        perm[a[i]], perm[b[j]] = perm[b[j]], perm[a[i]]
    return perm


def _ep_rounds(src, dst, n: int, slots: int):
    """Movers in rounds of whole permutation cycles, <= ``slots`` arrivals per rank each."""
    import collections

    movers = [x for x in range(len(src)) if src[x] != dst[x]]
    nxt, seen, rounds, cur = {int(src[x]): x for x in movers}, set(), [], []
    wide = lambda ms: (
        max(collections.Counter(int(dst[c] // n) for c in ms).values()) > slots
    )
    for x in movers:
        cyc = []
        while x not in seen:
            seen.add(x), cyc.append(x)
            x = nxt[int(dst[x])]
        if not cyc:
            continue
        if wide(cyc):
            return None
        if cur and wide(cur + cyc):
            rounds, cur = rounds + [cur], []
        cur += cyc
    return rounds + [cur] if cur else rounds


def apply_ep_placement(layers: list, group) -> None:
    """--muse-spark-ep-placement-steps: one expert swap pass evening each layer's expected
    decode time; routing maps ids through ``_ep_perm`` (expert outputs unchanged)."""
    import time

    import numpy as np
    import torch.distributed as dist

    t0 = time.perf_counter()
    rank, size, cpu = group.rank_in_group, group.world_size, group.cpu_group
    n, L = layers[0].num_local_experts, len(layers)
    # Tokens in a full decode/verify batch.
    spec = get_spec()
    reqs = (
        get_schedule().max_running_requests
        or get_exec().graph.cuda_graph_config.decode.max_bs
        or 1
    )
    tokens = reqs * (
        (spec.speculative_num_draft_tokens or 1) if spec.speculative_algorithm else 1
    )

    def gather(t):
        b = t.detach().reshape(t.shape[0], -1).view(torch.uint8).cpu()
        out = b.new_empty((size * b.shape[0], b.shape[1]))
        dist.all_gather_into_tensor(out, b, group=cpu)
        return out.view(t.dtype).view((-1,) + tuple(t.shape[1:]))

    counts = (
        gather(torch.stack([e._ep_load for e in layers], 1))
        .view(size, n, L)
        .permute(2, 0, 1)
    )
    counts = counts.reshape(L, -1).double().numpy()
    old = torch.stack([e._ep_perm for e in layers]).cpu().numpy().astype(np.int64)
    new, spread = old.copy(), []
    for i, e in enumerate(layers):
        if counts[i].sum() > 0 and e.ep_rebalance is not None:
            cost = ep_expected_cost(counts[i][old[i]], e.top_k, tokens)
            new[i] = ep_place(cost, old[i], size)
            spread.append(
                [
                    np.bincount(q // n, weights=cost, minlength=size).max()
                    / cost.sum()
                    * size
                    for q in (old[i], new[i])
                ]
            )
    new_t = torch.from_numpy(new).to(torch.int32)
    dist.broadcast(new_t, src=group.ranks[0], group=cpu)
    new = new_t.numpy().astype(np.int64)
    moved = 0
    for i, e in enumerate(layers):
        src, dst, rb = old[i], new[i], e.ep_rebalance
        rounds = (
            _ep_rounds(src, dst, n, rb.scratch[0].shape[0]) if rb is not None else []
        )
        if not rounds:
            new[i] = src
            continue
        moved += int((src != dst).sum())
        held = torch.from_numpy(src[np.argsort(dst)])
        for name in _EP_SCALARS:
            t = getattr(e, name, None)
            if isinstance(t, torch.Tensor) and t.shape[:1] == (n,):
                full = gather(t)[held]
                t.copy_(full[rank * n : (rank + 1) * n])
                if name.endswith("weight_scale_2"):
                    rb.gs_all[name.startswith("w2")].copy_(full.reshape(-1))
        big = [
            t.view(n, -1).view(torch.uint8)
            for t in (e.w13_weight, e.w13_weight_scale, e.w2_weight, e.w2_weight_scale)
        ]
        for movers in rounds:
            mine = [x for x in movers if dst[x] // n == rank]
            ids = torch.full((ep_rebalance.MAX_SLOTS,), -1, dtype=torch.int32)
            ids[: len(mine)] = torch.tensor(
                [int(src[x]) for x in mine], dtype=torch.int32
            )
            ep_rebalance.pull(
                ids.to(big[0].device),
                rb.peers,
                rb.scratch,
                rb.gs_all,
                rb.gs,
                num_ctas=rb.pull_blocks,
            )
            for k in range(2):  # pulls read all sources before any rank writes a slot
                torch.cuda.synchronize()
                dist.barrier(group=cpu)
                for j, x in enumerate(mine if k == 0 else ()):
                    for t, sc in zip(big, rb.scratch):
                        t[int(dst[x]) % n].copy_(sc[j])
        e._ep_perm.copy_(torch.from_numpy(dst).to(e._ep_perm))
        e._ep_local.copy_(e._expert_map[e._ep_perm.long()])
    sp = np.mean(spread, axis=0) if spread else (1.0, 1.0)
    print_warning_once(f"EP placement: {moved} experts moved in {len(layers)} layers, "
                       f"{(time.perf_counter() - t0) * 1e3:.0f} ms, {counts.sum() / L / layers[0].top_k:.0f} "
                       f"tokens counted; expected max/mean rank "
                       f"time {sp[0]:.3f} -> {sp[1]:.3f}")  # fmt: skip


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
