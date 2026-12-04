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

import logging
import weakref
from typing import TYPE_CHECKING, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
    fused_norm_fp4_quant,
    fused_norm_fp4_quant_static,
)
from sglang.kernels.ops.moe import muse_spark_expert_stream as stream_kernel
from sglang.kernels.ops.moe import muse_spark_prefill_experts as prefill_kernel
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_expert_map import (
    bank_experts,
    slot_experts,
)
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.runtime_context import get_disagg, get_exec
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

logger = logging.getLogger(__name__)

# The startup check's bound on the relative L2 distance from the Marlin chain, per
# routed expert. The kernel keeps GEMM outputs in FP32 where the chain rounds them to
# BF16 (0.2-0.4% on H200); a wrong gate, up, block scale layout or global scale gives
# 2% or more.
_PREFILL_EXPERTS_MAX_REL_L2 = 0.006
# Tokens per local expert in the per-expert check: the expert's last tile then takes
# every width the kernel has (32, 64, 128, 160, 192, 256 rows; 96 and 224 round up to
# 128 and 256).
_PREFILL_EXPERTS_CHECK_ROWS = (32, 64, 96, 128, 160, 192, 224, 256)
# Tokens of the mixed-routing check (several local experts per token, fine tiles on).
_PREFILL_EXPERTS_MIXED_TOKENS = 2048

# The decode expert kernel's startup check (_check_expert_stream), per qualifying
# layer. The kernel keeps GEMM outputs in FP32 where the Marlin chain rounds them to
# BF16 (0.2-0.5% relative L2 from the chain on H200, per routed expert); a wrong gate,
# up, block scale or global scale gives 2% or more.
_EXPERT_STREAM_MAX_REL_L2 = 0.01
# Tokens per local expert in the per-expert check, cycled over the experts: skinny
# jobs (2 and 3 tokens: one token's row alone is too noisy for the bound), jobs that
# fill or just overflow an 8-row tile, and jobs long enough to be split at 64 tokens
# (8 experts: 201 tokens). Single-token jobs run in the mixed-routing cases.
_EXPERT_STREAM_CHECK_ROWS = (2, 8, 9, 33, 64, 65, 3, 17)
# The smallest batch the kernel runs: smaller ones are unmeasured and keep Marlin.
_EXPERT_STREAM_MIN_TOKENS = 8
# From this batch on the kernel runs copied experts on their per-batch host: steps of
# 1-2 requests wait on the host, so a less busy rank would not shorten them.
_REPLICA_MIN_TOKENS = 24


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

    # Prompt expert kernel state for layers built without __init__ (tests use
    # __new__): off until prepare_prefill_experts enables it.
    _prefill_enabled = False
    _prefill_min_tokens = 0
    _is_sm90 = False

    # The decode expert kernel's state, off until prepare_expert_stream enables it; the
    # defaults also serve experts built without __init__.
    _stream_max_tokens = 0
    _stream_bank = None
    _marlin_scattered_words = False
    _scattered_refs: tuple = ()
    _deterministic_inference = False
    _pdmux = False
    _replicas = 0
    _layer_idx = -1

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
        layer_idx: int = -1,
    ) -> None:
        super().__init__()
        self._layer_idx = layer_idx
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
        # The prompt and decode expert kernels are built for sm_90a only.
        self._is_sm90 = capability == (9, 0)
        self._prefill_min_tokens = envs.SGLANG_MUSE_SPARK_PREFILL_MOE_MIN_TOKENS.get()
        self._prefill_enabled = False
        # Largest batch (tokens) on the decode expert kernel, read once; 0 keeps Marlin.
        self._stream_max_tokens = min(
            envs.SGLANG_MUSE_SPARK_EXPERT_STREAM_MAX_TOKENS.get(),
            stream_kernel.MAX_TOKENS,
        )
        self._stream_bank: Optional[stream_kernel.Bank] = None
        # True while the bank's words are in scatter_marlin_words order, so Marlin runs
        # its scattered-word build; the weak references name the permuted tensors.
        self._marlin_scattered_words = False
        self._scattered_refs: tuple = ()
        # The kernel sums split work with float atomics (last bits vary run to run):
        # deterministic inference keeps Marlin, as the other MoE kernels do.
        self._deterministic_inference = bool(
            get_exec().deterministic.enable_deterministic_inference
        )
        # PD multiplexing runs streams in green contexts with fewer SMs than the
        # kernel's one CTA per SM of the device: those launches would fail, so it
        # keeps Marlin.
        self._pdmux = bool(get_disagg().enable_pdmux)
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
        # Copies of other ranks' experts (bank_experts), each run on the rank the decode
        # kernel's per-batch sweep picks: the same configuration on every rank.
        self._replicas = 0
        if (
            self.use_marlin
            and self._is_sm90
            and not self._deterministic_inference
            and not self._pdmux
            and (num_experts, num_local_experts) == (256, 32)
            and self._stream_max_tokens >= _REPLICA_MIN_TOKENS
        ):
            copies = envs.SGLANG_MUSE_SPARK_EXPERT_REPLICAS.get()
            self._replicas = min(max(copies, 0), 7)
        self.quant_method.create_weights(
            layer=self,
            num_experts=num_local_experts + self._replicas,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=self.params_dtype,
            extra_weight_attrs={},
        )
        # EP8 placement (muse_spark_expert_map): the routing op renames each chosen
        # expert to its slot (expert_slot); this rank loads the experts of its slots,
        # then its copies.
        slots = slot_experts(layer_idx, num_experts, num_experts // num_local_experts)
        self.register_buffer(
            "expert_slot",
            None if slots is None else torch.tensor(slots).argsort().int(),
            persistent=False,
        )
        if slots is not None or self._replicas:
            rank = local_expert_offset // num_local_experts
            ids = torch.tensor(bank_experts(slots, rank, self._replicas))
            for param in self.parameters(recurse=False):
                param.expert_ids = ids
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
                "Muse Spark sequence-parallel prefill through the FlashInfer A2A "
                "dispatcher runs the routed experts on the TRT-LLM FP4 MoE runner, "
                f"which needs a Blackwell (SM100+) device; this device reports "
                f"SM{self._sm_major}x and resolved the Marlin W4A16 backend, whose "
                "experts take the gathered sequence-parallel path instead "
                "(--moe-a2a-backend none)."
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
        return_gemm1: bool = False,
        gemm2_input: Optional[torch.Tensor] = None,
        block_size_m: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project local routes; finalization skips undefined inactive slots.

        The decode expert kernel's startup check probes one projection at a time:
        ``return_gemm1`` returns GEMM1's route outputs ``[T, top_k, 2 * I]``,
        ``gemm2_input`` (``[T * top_k, I]``) replaces GEMM2's input, and
        ``block_size_m`` sets Marlin's m-block size instead of the batch-size rule.
        """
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

        if block_size_m is None:
            for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
                if num_tokens * topk / self.num_local_experts / block_size_m < 0.9:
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
            scattered_words=self._marlin_scattered_words,
        )
        if return_gemm1:
            return cache1.view(num_tokens, topk, gemm1_n), local_topk_ids
        silu_and_mul(
            cache1.view(-1, gemm1_n),
            cache2,
            expert_ids=local_topk_ids.view(-1),
            expert_step=1,
        )
        if gemm2_input is not None:
            cache2 = gemm2_input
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
            scattered_words=self._marlin_scattered_words,
        ).view(num_tokens, topk, size_k), local_topk_ids

    def applies_plain_pre_norm(self) -> bool:
        """Whether forward runs ``pre_expert_norm`` as a plain call on its input first.

        Then a caller may pass the normalized input with ``pre_expert_norm=None``;
        FlashInfer instead fuses the norm into its FP4 input quantization.
        """
        return self.use_marlin

    def _forward_marlin(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        pre_expert_norm: Optional[nn.Module] = None,
        out: Optional[torch.Tensor] = None,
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
        if self._runs_prefill_experts(hidden_states):
            return self._prefill_experts_output(hidden_states, topk_scores, topk_ids)
        if self._runs_expert_stream(hidden_states):
            return self._expert_stream_output(
                hidden_states, topk_scores, topk_ids, out=out
            )
        return self._marlin_output(
            hidden_states, topk_scores, topk_ids, post_expert_norm
        )

    def _marlin_output(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: nn.Module,
    ) -> torch.Tensor:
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
            )
        return finalize_identity_with_post_expert_norm(
            expert_outputs=expert_outputs,
            topk_scores=topk_scores,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            slot_expert_ids=local_topk_ids,
        )

    def _prefill_experts_supported(self) -> bool:
        """The kernel's static gate: SM90, Marlin, BF16 and the one shape it supports.

        It reads only configuration that every rank shares, so all ranks agree on it.
        """
        return (
            self._prefill_min_tokens > 0
            and self.use_marlin
            and self._is_sm90
            and self.params_dtype == torch.bfloat16
            and self.hidden_size == prefill_kernel.HIDDEN
            and self.intermediate_size_per_partition == prefill_kernel.INTERMEDIATE
            and self.num_local_experts == prefill_kernel.LOCAL_EXPERTS
            and self.top_k == prefill_kernel.TOP_K
        )

    def prepare_prefill_experts(self) -> None:
        """Enable the SM90 prompt expert kernel for this layer, after the Marlin repack.

        Runs at load time, before the KV cache is sized. Past the static gate, the layer
        needs block scales the kernel decodes exactly (positive normal E4M3) and must
        pass a startup check against the Marlin chain on its own weights. Every rank of
        the tensor parallel group then takes the same path for the layer: the kernel
        only if all of them passed; otherwise the layer keeps Marlin and the reason is
        logged.

        Call it again after the layer's weights change (weight updates, expert moves).
        """
        device = self.w13_weight.device
        self._prefill_enabled = False
        if not self._prefill_experts_supported():
            prefill_kernel.release(device, id(self))
            return
        reason, worst = None, 0.0
        try:
            if not prefill_kernel.bank_supported(
                w13_scale=self.w13_weight_scale, w2_scale=self.w2_weight_scale
            ):
                reason = "a block scale is zero or subnormal"
            else:
                prefill_kernel.allocate(device, id(self))
                worst, reason = self._check_prefill_experts()
        except Exception as exc:  # reported, and the layer keeps Marlin on every rank
            logger.warning(
                "Muse Spark prompt expert kernel check failed", exc_info=True
            )
            reason = f"the startup check raised {type(exc).__name__}"
        if self._all_ranks_pass(reason is None):
            self._prefill_enabled = True
            logger.info(
                "Muse Spark prompt expert kernel on from %d tokens (startup check: "
                "worst %.4f relative L2 from Marlin).",
                self._prefill_min_tokens,
                worst,
            )
            return
        prefill_kernel.release(device, id(self))
        logger.warning(
            "Muse Spark prompt expert kernel off; this layer keeps Marlin: %s.",
            reason or "the check failed on another rank",
        )

    def _all_ranks_pass(self, passed: bool) -> bool:
        """Whether all ranks of the tensor parallel group passed (a CPU all-reduce)."""
        dist = torch.distributed
        if not (dist.is_available() and dist.is_initialized()):
            return passed
        from sglang.srt.distributed import get_tp_group

        group = get_tp_group()
        if group.world_size == 1:
            return passed
        flag = torch.tensor([int(passed)], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
        return bool(flag.item())

    def _runs_prefill_experts(self, hidden_states: torch.Tensor) -> bool:
        return (
            self._prefill_enabled
            and hidden_states.shape[0] >= self._prefill_min_tokens
            and hidden_states.dtype == torch.bfloat16
            and self._post_expert_norm_weight is not None
        )

    def _prefill_experts_output(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        return prefill_kernel.prefill_experts(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_scores=topk_scores,
            w13_weight=self.w13_weight,
            w13_scale=self.w13_weight_scale,
            w13_global_scale=self.w13_weight_scale_2,
            w2_weight=self.w2_weight,
            w2_scale=self.w2_weight_scale,
            w2_global_scale=self.w2_weight_scale_2,
            local_expert_offset=self.local_expert_offset,
            norm_weight=self._post_expert_norm_weight,
            eps=self._post_expert_norm_eps,
            weight_first=self._post_expert_norm_weight_first,
            scattered_words=self._marlin_scattered_words,
        )

    @torch.no_grad()
    def _check_prefill_experts(self) -> Tuple[float, Optional[str]]:
        """Compare the kernel with the Marlin chain on this layer's weights.

        Per expert (when there are enough experts on other ranks): every token routes to
        exactly one local expert and to remote ones otherwise, so each expert's output
        is checked on its own, and the experts' token counts give every tile width.
        Mixed: several local experts per token, through the weighted combine.
        Returns the worst relative L2 distance and, on a mismatch, where it was.
        """
        device = self.w13_weight.device
        generator = torch.Generator(device=device).manual_seed(1234)
        post_expert_norm = self.post_expert_norm
        if self._post_expert_norm is not post_expert_norm:
            self.set_post_expert_norm(post_expert_norm)
        num_local, top_k = self.num_local_experts, self.top_k
        start = self.local_expert_offset
        remote = torch.tensor(
            [
                e
                for e in range(self.global_num_experts)
                if not start <= e < start + num_local
            ],
            dtype=torch.long,
            device=device,
        )
        worst = 0.0

        def compare(x, ids, scores, groups, label):
            nonlocal worst
            new = self._prefill_experts_output(x, scores, ids).float()
            marlin = self._marlin_output(x, scores, ids, post_expert_norm).float()
            for name, rows in groups:
                reference = marlin[rows].norm()
                distance = (new[rows] - marlin[rows]).norm()
                rel = float(distance / reference) if reference > 0 else float(distance)
                worst = max(worst, rel)
                if not rel <= _PREFILL_EXPERTS_MAX_REL_L2:
                    return f"{rel:.4f} relative L2 from Marlin on {label} {name}"
            return None

        if remote.numel() >= top_k - 1:
            # Per expert: local expert e gets counts[e] tokens; a token's other routes
            # are distinct remote experts.
            rows = _PREFILL_EXPERTS_CHECK_ROWS
            counts = torch.tensor(
                [rows[e % len(rows)] for e in range(num_local)], device=device
            )
            owner = torch.arange(num_local, device=device).repeat_interleave(counts)
            num_tokens = owner.numel()
            token = torch.arange(num_tokens, device=device)[:, None]
            slots = token + torch.arange(top_k - 1, device=device)
            others = remote[slots % remote.numel()]
            ids = torch.cat([(start + owner)[:, None], others], dim=1)
            scores = torch.rand((num_tokens, top_k), generator=generator, device=device)
            scores = (scores + 0.1) / (scores + 0.1).sum(dim=-1, keepdim=True)
            x = torch.randn(
                (num_tokens, self.hidden_size), generator=generator, device=device
            ).to(torch.bfloat16)
            groups = [(e, (owner == e).nonzero().flatten()) for e in range(num_local)]
            mismatch = compare(x, ids, scores, groups, "local expert")
            if mismatch is not None:
                return worst, mismatch

        # Mixed: random top-k with a graded preference for this rank's experts.
        num_tokens = _PREFILL_EXPERTS_MIXED_TOKENS
        routes = torch.rand(
            (num_tokens, self.global_num_experts), generator=generator, device=device
        )
        local = slice(start, start + num_local)
        routes[:, local] += torch.linspace(0.0, 0.5, num_local, device=device)
        routes = routes.topk(top_k, dim=-1)
        scores = routes.values / routes.values.sum(dim=-1, keepdim=True)
        x = torch.randn(
            (num_tokens, self.hidden_size), generator=generator, device=device
        ).to(torch.bfloat16)
        everything = [("all tokens", torch.arange(num_tokens, device=device))]
        mismatch = compare(x, routes.indices, scores, everything, "mixed routing,")
        return worst, mismatch

    def _expert_stream_supported(self) -> bool:
        """The decode expert kernel's static gate: SM90, Marlin, BF16, nondeterminism
        allowed, no PD multiplexing, expert parallel and the shapes it is built for.

        It reads only configuration that every rank shares, so all ranks agree on it.
        """
        return (
            self._stream_max_tokens >= _EXPERT_STREAM_MIN_TOKENS
            and not self._deterministic_inference
            and not self._pdmux
            and self.use_marlin
            and self._is_sm90
            and self.params_dtype == torch.bfloat16
            and self.hidden_size == stream_kernel.HIDDEN
            and self.intermediate_size_per_partition == stream_kernel.INTERMEDIATE
            and 1 <= self.num_local_experts <= stream_kernel.MAX_LOCAL_EXPERTS
            and self.global_num_experts <= stream_kernel.MAX_GLOBAL_EXPERTS
            and self.global_num_experts - self.num_local_experts >= self.top_k
            and self.top_k == stream_kernel.TOP_K
            and self.w13_weight.dtype == torch.int32
            and self.w13_weight_scale_2.numel() == len(self.w13_weight)
            and self.w2_weight_scale_2.numel() == len(self.w13_weight)
        )

    def prepare_expert_stream(self) -> None:
        """Enable the SM90 decode expert kernel for this layer, after the Marlin repack.

        Runs at load time, before the KV cache is sized. The kernel reads the bank's
        words in the bit order of ``scatter_marlin_words``, so the bank is permuted in
        place and Marlin then runs its scattered-word build (the same BF16 weights from
        a shorter decode). Past the static gate, the layer must pass a startup check
        (``_check_expert_stream``). Every rank of the tensor parallel group then takes
        the same path for the layer: the kernel only if all of them passed; otherwise
        the bank goes back to Marlin's own word order, the layer keeps stock Marlin and
        the reason is logged.

        Call it again after the layer's weights change: the Marlin repack allocates a
        fresh bank in Marlin's own word order, which is then permuted and checked
        anew. A bank this layer already permuted is left as it is.
        """
        if self._marlin_scattered_words:
            banks = (self.w13_weight, self.w2_weight)
            if all(ref() is w for ref, w in zip(self._scattered_refs, banks)):
                return
            # The repack replaced the bank: its words are in Marlin's own order again.
            self._marlin_scattered_words = False
            self._scattered_refs = ()
        self._stream_bank = None
        device = self.w13_weight.device
        norm = getattr(self, "post_expert_norm", None)
        if norm is not None and self._post_expert_norm is not norm:
            self.set_post_expert_norm(norm)
        if not (
            self._expert_stream_supported()
            and self._post_expert_norm_weight is not None
            # The kernel fuses the weight-first post-expert norm only.
            and self._post_expert_norm_weight_first
        ):
            stream_kernel.release(device, id(self))
            return
        reason, worst, bank = None, 0.0, None
        try:
            stream_kernel.allocate(device, id(self))
            # All CTAs must be resident at once (a cooperative launch): room for them?
            reason = stream_kernel.launch_problem(device)
            if reason is None:
                # References: stock Marlin on the bank as the repack left it.
                probes = [self._marlin_projection_probe(gemm) for gemm in (1, 2)]
                cases = self._expert_stream_check_cases()
                self._scatter_bank()
                bank = stream_kernel.make_bank(
                    w13_weight=self.w13_weight,
                    w13_scale=self.w13_weight_scale,
                    w13_global_scale=self.w13_weight_scale_2,
                    w2_weight=self.w2_weight,
                    w2_scale=self.w2_weight_scale,
                    w2_global_scale=self.w2_weight_scale_2,
                )
                worst, reason = self._check_expert_stream(probes, cases, bank)
        except Exception as exc:  # reported, and the layer keeps Marlin on every rank
            logger.warning(
                "Muse Spark decode expert kernel check failed", exc_info=True
            )
            reason = f"the startup check raised {type(exc).__name__}"
        kernel_on = self._all_ranks_pass(reason is None)
        # One line per layer and rank, pass or fail (grep "decode expert check:").
        logger.info(
            "Muse Spark decode expert check: rank %d layer %d worst %.4f %s, "
            "kernel %s.",
            self.local_expert_offset // self.num_local_experts,
            self._layer_idx,
            worst,
            "pass" if reason is None else f"fail ({reason})",
            "on" if kernel_on else "off",
        )
        if kernel_on:
            self._stream_bank = bank
            logger.info(
                "Muse Spark decode expert kernel on for %d to %d tokens (startup "
                "check: worst %.4f relative L2 from Marlin); %d expert copies.",
                _EXPERT_STREAM_MIN_TOKENS,
                self._stream_max_tokens,
                worst,
                self._replicas,
            )
            stream_kernel.park(device)  # SGLang serves on another stream
            return
        self._unscatter_bank()
        stream_kernel.release(device, id(self))
        stream_kernel.park(device)
        logger.warning(
            "Muse Spark decode expert kernel off; this layer keeps Marlin: %s.",
            reason or "the check failed on another rank",
        )

    def _scatter_bank(self) -> None:
        """Permute both banks into the kernel's bit order, recording each one done."""
        for words in (self.w13_weight, self.w2_weight):
            stream_kernel.scatter_marlin_words(words)
            self._scattered_refs += (weakref.ref(words),)
        self._marlin_scattered_words = True

    def _unscatter_bank(self) -> None:
        """Put every bank ``_scatter_bank`` permuted back into Marlin's own order."""
        for ref in self._scattered_refs:
            words = ref()
            if words is not None:
                stream_kernel.scatter_marlin_words(words, inverse=True)
        self._scattered_refs = ()
        self._marlin_scattered_words = False

    def _runs_expert_stream(self, hidden_states: torch.Tensor) -> bool:
        # The kernel takes any batch up to its route table; below 8 tokens it is
        # unmeasured, so those batches keep Marlin.
        num_tokens = hidden_states.shape[0]
        return (
            self._stream_bank is not None
            and self._post_expert_norm_weight_first
            and hidden_states.dtype == torch.bfloat16
            and _EXPERT_STREAM_MIN_TOKENS <= num_tokens <= self._stream_max_tokens
        )

    def _expert_stream_output(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        bank: Optional[stream_kernel.Bank] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # From 24 tokens the kernel also picks each copied expert's host for this batch
        # (the same on every rank); the startup check (an explicit bank) runs 32 slots.
        hosts = bank is None and len(topk_ids) >= _REPLICA_MIN_TOKENS
        return stream_kernel.expert_stream(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_scores=topk_scores,
            bank=self._stream_bank if bank is None else bank,
            norm_weight=self._post_expert_norm_weight,
            local_expert_offset=self.local_expert_offset,
            eps=self._post_expert_norm_eps,
            out=out,
            replicas=self._replicas if hosts else 0,
        )

    def _one_local_route(
        self, owner: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Routes for the check: token t's slot 0 goes to local expert ``owner[t]``
        (none where it is -1), its other slots to distinct experts on other ranks;
        equal route weights."""
        device = owner.device
        start, num_local = self.local_expert_offset, self.num_local_experts
        top_k = self.top_k
        remote = torch.tensor(
            [
                e
                for e in range(self.global_num_experts)
                if not start <= e < start + num_local
            ],
            dtype=torch.long,
            device=device,
        )
        token = torch.arange(owner.numel(), device=device)[:, None]
        ids = remote[(token + torch.arange(top_k, device=device)) % remote.numel()]
        ids[:, 0] = torch.where(owner >= 0, start + owner, ids[:, 0])
        scores = torch.full(ids.shape, 1.0 / top_k, device=device)
        return ids, scores

    @torch.no_grad()
    def _marlin_projection_probe(self, gemm: int) -> torch.Tensor:
        """One Marlin projection of this layer on one-hot activations, at each of
        Marlin's m-block sizes.

        Each local expert gets 16 rows, each a BF16 1.0 at one K position; the
        positions take every residue of K mod 16, so every code slot of a Marlin word,
        at k16 steps spread over K. Each output is then a single exact product, the
        same however Marlin splits K between thread blocks and in whatever order it
        adds the parts, so Marlin's scattered-word build must reproduce stock Marlin bit
        for bit. The rows run once per m-block size (_MARLIN_BLOCK_SIZE_M_CANDIDATES),
        so every Marlin kernel family that serves decode batches is probed. ``gemm`` 1
        probes w13, 2 probes w2. Returns the local routes' outputs,
        ``[block sizes, rows, N]``.
        """
        device = self.w13_weight.device
        top_k = self.top_k
        size_k = self.hidden_size if gemm == 1 else self.intermediate_size_per_partition
        rows = self.num_local_experts * 16
        row = torch.arange(rows, device=device)
        onehot = torch.zeros((rows, size_k), dtype=torch.bfloat16, device=device)
        onehot[row, row % 16 + 16 * ((row * 37) % (size_k // 16))] = 1.0
        ids, scores = self._one_local_route(row // 16)
        hidden, gemm2_input = onehot, None
        if gemm == 2:
            hidden = torch.zeros(
                (rows, self.hidden_size), dtype=torch.bfloat16, device=device
            )
            gemm2_input = torch.zeros(
                (rows, top_k, size_k), dtype=torch.bfloat16, device=device
            )
            gemm2_input[:, 0] = onehot
            gemm2_input = gemm2_input.view(rows * top_k, size_k)
        outputs = []
        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:
            out, _ = self._marlin_expert_outputs(
                hidden,
                scores,
                ids,
                return_gemm1=gemm == 1,
                gemm2_input=gemm2_input,
                block_size_m=block_size_m,
            )
            outputs.append(out[:, 0])
        return torch.stack(outputs)

    @torch.no_grad()
    def _expert_stream_check_cases(self) -> list:
        """Inputs of the decode expert kernel's check, with stock Marlin's chain
        outputs on the unpermuted bank.

        Per expert: every token routes to exactly one local expert (its other routes
        are on other ranks), so each expert's output is checked on its own; the
        experts' token counts (_EXPERT_STREAM_CHECK_ROWS) give skinny, single-tile,
        multi-tile and split jobs, in launches of at most MAX_TOKENS tokens. Mixed:
        random top-k with a graded preference for this rank's experts, through the
        weighted combine, at 8 and 13 tokens and at the largest batch served.
        """
        device = self.w13_weight.device
        generator = torch.Generator(device=device).manual_seed(1234)
        norm = self.post_expert_norm
        num_local, top_k = self.num_local_experts, self.top_k
        start = self.local_expert_offset
        rows_per = _EXPERT_STREAM_CHECK_ROWS
        counts = [rows_per[e % len(rows_per)] for e in range(num_local)]
        launches, group = [], []
        for e in range(num_local):
            room = stream_kernel.MAX_TOKENS - sum(counts[g] for g in group)
            if group and counts[e] > room:
                launches.append(group)
                group = []
            group.append(e)
        launches.append(group)
        cases = []
        for group in launches:
            owner = torch.cat(
                [torch.full((counts[e],), e, dtype=torch.long) for e in group]
            ).to(device)
            ids, scores = self._one_local_route(owner)
            rows = [
                (f"local expert {e}", (owner == e).nonzero().flatten()) for e in group
            ]
            cases.append(self._expert_stream_case(generator, ids, scores, norm, rows))
        sizes = {_EXPERT_STREAM_MIN_TOKENS, 13, self._stream_max_tokens}
        for num_tokens in sorted(n for n in sizes if n <= self._stream_max_tokens):
            routes = torch.rand(
                (num_tokens, self.global_num_experts),
                generator=generator,
                device=device,
            )
            local = slice(start, start + num_local)
            routes[:, local] += torch.linspace(0.0, 0.5, num_local, device=device)
            routes = routes.topk(top_k, dim=-1)
            scores = routes.values / routes.values.sum(dim=-1, keepdim=True)
            rows = [
                (
                    f"mixed routing at {num_tokens} tokens",
                    torch.arange(num_tokens, device=device),
                )
            ]
            cases.append(
                self._expert_stream_case(generator, routes.indices, scores, norm, rows)
            )
        return cases

    def _expert_stream_case(self, generator, ids, scores, norm, rows) -> tuple:
        x = torch.randn(
            (ids.shape[0], self.hidden_size), generator=generator, device=ids.device
        ).to(torch.bfloat16)
        return x, scores, ids, self._marlin_output(x, scores, ids, norm), rows

    @torch.no_grad()
    def _check_expert_stream(
        self, probes: list, cases: list, bank: stream_kernel.Bank
    ) -> Tuple[float, Optional[str]]:
        """The decode expert kernel's startup check on this layer's permuted bank.

        1. Marlin's scattered-word build gives stock Marlin's one-hot probes (taken
           before the permutation) bit for bit: the permutation moved bits without
           changing a weight. Random inputs cannot be compared bit for bit: how Marlin
           splits K between thread blocks depends on its grid (the scattered build
           needs fewer registers, so more blocks can fit per SM) and on the order of
           an expert's tokens (which the alignment kernel sets with atomics), and the
           split changes the last bits of the sums.
        2. The kernel is within _EXPERT_STREAM_MAX_REL_L2 of stock Marlin's chain, per
           routed expert and with mixed routing; on a GPU's first check, also when
           replayed from a CUDA graph.
        Returns the worst relative L2 distance of 2 and, on a mismatch, where it was.
        """
        for gemm, reference in zip((1, 2), probes):
            probe = self._marlin_projection_probe(gemm)
            differ = int((probe.view(torch.int16) != reference.view(torch.int16)).sum())
            if differ:
                return 0.0, (
                    f"Marlin's scattered-word build differs from stock Marlin in "
                    f"{differ} of {probe.numel()} one-hot GEMM{gemm} outputs"
                )
        worst = 0.0
        for x, scores, ids, reference, rows in cases:
            out = self._expert_stream_output(x, scores, ids, bank=bank).float()
            reference = reference.float()
            for name, index in rows:
                norm = reference[index].norm()
                distance = (out[index] - reference[index]).norm()
                rel = float(distance / norm) if norm > 0 else float(distance)
                worst = max(worst, rel)
                if not rel <= _EXPERT_STREAM_MAX_REL_L2:
                    return worst, f"{rel:.4f} relative L2 from Marlin on {name}"
        # Decode graphs capture the kernel: on a GPU's first check, a captured launch (a
        # cooperative node) must replay and match as well; a GPU that fails it keeps
        # Marlin on every later layer too (the verdict is stored per GPU).
        x, scores, ids, reference, rows = cases[-1]

        def compare(replayed: torch.Tensor) -> Optional[str]:
            ref = reference.float()
            rel = float((replayed.float() - ref).norm() / ref.norm())
            if rel <= _EXPERT_STREAM_MAX_REL_L2:
                return None
            return f"{rel:.4f} relative L2 from Marlin from a CUDA graph"

        failure = stream_kernel.graph_check(
            ids.device,
            lambda: self._expert_stream_output(x, scores, ids, bank=bank),
            compare,
        )
        return worst, failure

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
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``out``: storage the decode expert kernel writes its result to; the
        other paths return their own tensor."""
        if self.use_marlin:
            return self._forward_marlin(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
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
