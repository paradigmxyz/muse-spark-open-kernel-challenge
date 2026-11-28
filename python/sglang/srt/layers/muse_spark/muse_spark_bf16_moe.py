"""BF16 routed experts for Muse Spark, on FlashInfer's TRT-LLM MoE kernel.

The NVFP4 checkpoint's ``exclude_modules`` keeps layers 0 and 61 of the 820B
export out of quantization, so their experts stay BF16. Muse's RMSNorm on each
expert output lands before the top-k sum, which the fused MoE finalize cannot
express, so the kernel runs with ``do_finalize=False`` and the FP4 path's
finalize combines the un-permuted output.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    _MIN_TOKENS_FOR_FUSED,
    filter_local_ids,
    fused_post_expert_norm_weighted_sum,
    local_slot_rows,
)
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    finalize_with_post_expert_norm,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph
from sglang.srt.utils import is_cuda
from sglang.srt.utils.common import next_power_of_2, set_weight_attrs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
        FinalizePushWorkspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

# Cap on the batched-expert intermediate, in elements (64 MiB at bf16).
_EXPERT_GROUP_ELEMS = 32 << 20
_LOCAL_WINDOW_ELEMS = 128 << 20

# BlockMajorK blocks along K in 128-*byte* units, and the row shuffle is defined
# on the weight's byte view; both helpers therefore run over a uint8 view.
_EPILOGUE_TILE_M = 128
_BLOCK_K_BYTES = 128

_SWIGLU = 3
# Precomputed routing skips the routing kernel; the launcher branches on this
# only for Llama4, so any other value is inert.
_ROUTING_METHOD_UNUSED = 1
_bf16_triton_warmed: set[tuple] = set()


def _trtllm_bf16_moe_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    # The TRT-LLM Gen BF16 MoE cubins are SM10x-only.
    if torch.cuda.get_device_capability(device)[0] != 10:
        return False
    try:
        from flashinfer.fused_moe import trtllm_bf16_routed_moe  # noqa: F401
        from flashinfer.fused_moe.core import convert_to_block_layout  # noqa: F401
    except ImportError:
        logger.warning(
            "FlashInfer's TRT-LLM BF16 MoE is unavailable; Muse Spark's BF16 "
            "experts fall back to the PyTorch expert loop."
        )
        return False
    return True


def _triton_bf16_moe_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: F401
            fused_experts,
        )
    except ImportError:
        logger.warning(
            "SGLang's Triton fused MoE is unavailable; Muse Spark's BF16 "
            "experts fall back to the PyTorch expert loop."
        )
        return False
    return True


class MuseSpark1xBf16Experts(nn.Module):
    """Local BF16 expert weights, run by TRT-LLM or by the PyTorch loop."""

    def __init__(
        self,
        *,
        num_experts: int,
        num_local_experts: int,
        local_expert_offset: int,
        expert_hidden_size: int,
        intermediate_size: int,
        top_k: int,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.expert_hidden_size = expert_hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
            hidden_size=expert_hidden_size,
            intermediate_size_per_partition=intermediate_size,
            top_k=top_k,
            num_fused_shared_experts=0,
            params_dtype=torch.bfloat16,
            routing_method_type=_ROUTING_METHOD_UNUSED,
            activation="silu",
            is_gated=True,
            routed_scaling_factor=1.0,
            inplace=False,
        )
        self.use_trtllm = False
        self.use_triton = False
        self._gate_up_interleaved = False
        self._triton_runner_config = None
        self._finalize_op: Optional[FusedPostExpertNormWeightedSumTRTLLM] = None
        self.register_buffer("_post_expert_norm_weight", None, persistent=False)
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                num_local_experts,
                2 * intermediate_size,
                expert_hidden_size,
            ),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                num_local_experts,
                expert_hidden_size,
                intermediate_size,
            ),
            requires_grad=False,
        )

        for param in (self.gate_up_proj, self.down_proj):
            set_weight_attrs(param, {"weight_loader": self.weight_loader})

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
    ) -> None:
        if self.use_trtllm or self._gate_up_interleaved:
            raise RuntimeError(
                f"Cannot load {weight_name}: BF16 expert weights are already "
                "repacked, and per-expert loading needs the "
                "checkpoint layout"
            )
        local_id = expert_id - self.local_expert_offset
        if not 0 <= local_id < self.num_local_experts:
            return
        target = param.data[local_id]
        if shard_id in ("w1", "w3"):
            offset = 0 if shard_id == "w1" else self.intermediate_size
            target = target.narrow(0, offset, self.intermediate_size)
        elif shard_id != "w2":
            raise ValueError(f"Unsupported expert shard: {shard_id}")
        if target.shape != loaded_weight.shape:
            raise RuntimeError(
                f"Expert weight shape mismatch for {weight_name}: "
                f"parameter={tuple(target.shape)}, checkpoint={tuple(loaded_weight.shape)}"
            )
        target.copy_(loaded_weight)

    @torch.no_grad()
    def prepare_trtllm_weights(self, post_expert_norm: Optional[nn.Module]) -> None:
        """Shuffle the weights into BlockMajorK and bind the finalize op.

        Must run after the norms' ``precompute_effective_weight``; the norm
        weight is bound here rather than on the first forward because that copy
        would otherwise be captured into a CUDA graph.
        """
        if self.use_trtllm or self.use_triton:
            return
        if not _trtllm_bf16_moe_supported(self.gate_up_proj.device):
            if _triton_bf16_moe_supported(self.gate_up_proj.device):
                self._interleave_gate_up_for_triton()
                self._triton_runner_config = self._build_triton_runner_config()
                self.use_triton = True
                self._prewarm_triton(post_expert_norm)
            return
        if getattr(self, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                build_bf16_megamoe_weights,
            )

            build_bf16_megamoe_weights(self)
        self._shuffle_weights()
        if getattr(self, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                bind_megamoe_shared_weights,
            )

            bind_megamoe_shared_weights(self, "bf16xbf16")
        self._build_finalize_op(post_expert_norm)
        self.use_trtllm = True

    def _prewarm_triton(self, post_expert_norm: Optional[nn.Module]) -> None:
        self._finalize_norm_params(post_expert_norm)
        device = self.gate_up_proj.device
        key = (
            device.index, self.num_local_experts, self.expert_hidden_size,
            self.intermediate_size, self.top_k,
        )
        if key in _bf16_triton_warmed:
            return
        _bf16_triton_warmed.add(key)
        dtype, off = self.gate_up_proj.dtype, self.local_expert_offset
        h_dim = self.expert_hidden_size
        from itertools import groupby
        from sglang.kernels.ops.moe.moe_align_small_numel import SMALL_NUMEL_LIMIT
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import get_moe_configs
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import small_align_limit

        # GDC_EARLY counts input rows for each GEMM.
        early = 512
        down_early = max(1, early // self.top_k)
        # Preserve the established full-forward probes with any tuning table.
        warm = {1, 8, _MIN_TOKENS_FOR_FUSED, 64, 65, 128, down_early, down_early + 1, early, early + 1, 2048}
        warm.add(max(1, SMALL_NUMEL_LIMIT // self.top_k))
        experts = self.num_local_experts
        warm.update(range(1, small_align_limit(experts) // self.top_k + 1))
        for down in (False, True):
            configs = get_moe_configs(experts, self.intermediate_size, None, down_moe=down)
            if configs:
                warm.update(next(rows) for _, rows in groupby(sorted(configs), key=configs.get))
            else:
                warm.update((experts, experts + 1))  # Default tile changes above one row per expert.
        loc, tail = self._use_local_slots(dtype, device), 0
        if loc:
            warm.update(range(1, down_early + 2))  # Tile padding can end early launch sooner.
            bm = configs[max(configs)]["BLOCK_SIZE_M"] if configs else 64
            # Warm dynamic tail (n<=512, GDC_EARLY=True).
            tail = max(1, -(-(32769 - (experts - 1) * (bm - 1)) // self.top_k))
            warm.update((2561, tail, 4096))
        for rows in sorted(r for r in warm if r <= (max(4096, tail) if loc else 2048)):
            hidden = torch.zeros((rows, h_dim), dtype=dtype, device=device)
            scores = torch.zeros((rows, self.top_k), dtype=torch.float32, device=device)
            ids = torch.full((rows, self.top_k), off, dtype=torch.int32, device=device)
            if loc and rows >= tail and experts <= ids.numel():
                ids.view(-1)[:experts] += torch.arange(experts, dtype=ids.dtype, device=device)
            (self._forward_local_slots(hidden, scores, ids, post_expert_norm, None)
             if loc else self._forward_triton(hidden, scores, ids, post_expert_norm))

    def _is_hopper(self, d):
        return is_cuda() and d.type == "cuda" and torch.cuda.get_device_capability(d) == (9, 0)

    def _use_local_slots(self, dtype, dev):
        # Hopper CUDA-only for interleaved (8192, 4096) BF16.
        return (self._gate_up_interleaved and dtype == torch.bfloat16 and self.num_local_experts > 0
                and self.gate_up_proj.shape[1:] == (8192, 4096)
                and self.down_proj.shape == (self.num_local_experts, 4096, 4096) and self._is_hopper(dev))

    def _interleave_gate_up_for_triton(self):
        # Hopper CUDA-only (PTX FUSE_SWIGLU).
        w13, h = self.gate_up_proj, self.intermediate_size
        if self._gate_up_interleaved or w13.dtype != torch.bfloat16 or not self._is_hopper(w13.device) or h <= 0:
            return
        for w in w13.data:
            w.copy_(torch.stack((w[:h], w[h:]), dim=1).reshape_as(w))
        self._gate_up_interleaved = True

    def _build_triton_runner_config(self):
        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig

        return MoeRunnerConfig(
            num_experts=self.num_experts,
            num_local_experts=self.num_local_experts,
            hidden_size=self.expert_hidden_size,
            intermediate_size_per_partition=self.intermediate_size,
            top_k=self.top_k,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            inplace=False,
            no_combine=True,
            gate_up_interleaved=False,
        )

    def _shuffle_weights(self) -> None:
        from flashinfer.fused_moe.core import (
            _maybe_get_cached_w3_w1_permute_indices,
            convert_to_block_layout,
            get_w2_permute_indices_with_cache,
        )

        cache: dict = {}
        half = self.intermediate_size
        old_shape_w13 = self.gate_up_proj.data[0].shape
        old_shape_w2 = self.down_proj.data[0].shape
        new_shape_w13 = new_shape_w2 = None
        for i in range(self.num_local_experts):
            # Muse's checkpoint is [w1, w3]; the kernel's gated row interleave
            # assumes [w3, w1] (see muse_spark_nvfp4_moe for the FP4 twin).
            gate, up = self.gate_up_proj.data[i].split(half, dim=0)
            w13 = torch.cat([up, gate], dim=0).view(torch.uint8)
            indices = _maybe_get_cached_w3_w1_permute_indices(
                cache, w13, _EPILOGUE_TILE_M
            )
            w13 = convert_to_block_layout(
                w13[indices.to(w13.device)].contiguous(), _BLOCK_K_BYTES
            )

            w2 = self.down_proj.data[i].view(torch.uint8)
            indices = get_w2_permute_indices_with_cache(cache, w2, _EPILOGUE_TILE_M)
            w2 = convert_to_block_layout(
                w2[indices.to(w2.device)].contiguous(), _BLOCK_K_BYTES
            )

            new_shape_w13 = w13.view(torch.bfloat16).shape
            new_shape_w2 = w2.view(torch.bfloat16).shape
            self.gate_up_proj.data[i] = w13.view(torch.bfloat16).reshape(old_shape_w13)
            self.down_proj.data[i] = w2.view(torch.bfloat16).reshape(old_shape_w2)
        self.gate_up_proj.data = self.gate_up_proj.data.reshape(
            self.num_local_experts, *new_shape_w13
        )
        self.down_proj.data = self.down_proj.data.reshape(
            self.num_local_experts, *new_shape_w2
        )

    def _build_finalize_op(self, post_expert_norm: Optional[nn.Module]) -> None:
        """Which RMSNorm form applies is selected by ``use_ffn_learnable_scales``
        in the model config; see ``MuseSpark1xFp4Experts.set_post_expert_norm``.
        """
        if post_expert_norm is None:
            return
        from sglang.srt.layers.muse_spark.muse_spark_layers import (
            MuseSpark1xRMSNormWithInputScale,
        )

        weight = post_expert_norm._get_effective_weight()
        if weight is None:
            weight = torch.ones(
                self.expert_hidden_size,
                dtype=torch.bfloat16,
                device=self.gate_up_proj.device,
            )
        self._post_expert_norm_weight = weight.detach().to(torch.bfloat16)
        self._finalize_op = FusedPostExpertNormWeightedSumTRTLLM(
            topk=self.top_k,
            hidden_dim=self.expert_hidden_size,
            eps=float(post_expert_norm.eps),
            weight_first=isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale),
        )

    def forward_dispatched(
        self,
        dispatch_output: FlashinferDispatchOutput,
        post_expert_norm: Optional[nn.Module],
    ) -> FlashinferCombineInput:
        """Run BF16 expert-owned SP rows and build the A2A combine payload."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmBf16MoeQuantInfo,
            FlashInferTrtllmDeferredFinalizeOutput,
            flashinfer_trtllm_deferred_finalize_context,
            fused_experts_none_to_flashinfer_trtllm_bf16,
        )
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferCombineInput,
        )

        if not self.use_trtllm:
            raise RuntimeError(
                "Muse Spark SP prefill requires prepared TRTLLM BF16 expert weights."
            )
        quant_info = FlashInferTrtllmBf16MoeQuantInfo(
            gemm1_weights=self.gate_up_proj,
            gemm2_weights=self.down_proj,
            global_num_experts=self.num_experts,
            local_expert_offset=self.local_expert_offset,
        )
        with flashinfer_trtllm_deferred_finalize_context():
            runner_output = fused_experts_none_to_flashinfer_trtllm_bf16(
                dispatch_output,
                quant_info,
                self.moe_runner_config,
                use_routed_topk=True,
            )
        deferred_output = runner_output.hidden_states
        if not isinstance(deferred_output, FlashInferTrtllmDeferredFinalizeOutput):
            raise TypeError(
                "Muse Spark SP prefill requires deferred TRTLLM BF16 output, got "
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
    ) -> torch.Tensor:
        if self._finalize_op is None:
            return finalize_with_post_expert_norm(
                gemm2_out=deferred_output.gemm2_out,
                expert_weights=deferred_output.expert_weights,
                expanded_idx_to_permuted_idx=(
                    deferred_output.expanded_idx_to_permuted_idx
                ),
                num_tokens=num_tokens,
                hidden_size=self.expert_hidden_size,
                top_k=deferred_output.top_k,
                post_expert_norm=post_expert_norm,
                out_dtype=out_dtype,
            )

        output = torch.empty(
            num_tokens,
            self.expert_hidden_size,
            dtype=torch.bfloat16,
            device=deferred_output.gemm2_out.device,
        )
        self._finalize_op(
            gemm2_output=deferred_output.gemm2_out,
            expert_weights=deferred_output.expert_weights,
            expanded_idx_to_permuted_idx=(deferred_output.expanded_idx_to_permuted_idx),
            rms_norm_weight=self._post_expert_norm_weight,
            output=output,
        )
        return output.to(out_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        packed_topk_ids: Optional[torch.Tensor] = None,
        *,
        ar_workspace: FinalizePushWorkspace | None = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert out is None or (self.use_triton and not self.use_trtllm)
        if self.use_trtllm:
            return self._forward_trtllm(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                packed_topk_ids,
                ar_workspace=ar_workspace,
            )
        if self.use_triton:
            if hidden_states.shape[0] >= 1 and self._use_local_slots(hidden_states.dtype, hidden_states.device):
                return self._forward_local_slots(hidden_states.contiguous(), topk_scores, topk_ids, post_expert_norm, out)
            return self._forward_triton(
                hidden_states, topk_scores, topk_ids, post_expert_norm, out=out
            )
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            output = self._forward_capturable(
                hidden_states, topk_scores, topk_ids, post_expert_norm
            )
            if ar_workspace is not None:
                torch.distributed.all_reduce(output, group=ar_workspace.group)
            return output
        output = torch.zeros_like(hidden_states)
        for local_id in range(self.num_local_experts):
            global_id = self.local_expert_offset + local_id
            token_slot = (topk_ids == global_id).nonzero(as_tuple=False)
            if token_slot.numel() == 0:
                continue
            token_ids = token_slot[:, 0]
            slots = token_slot[:, 1]
            selected = hidden_states.index_select(0, token_ids)
            gate_up = F.linear(selected, self.gate_up_proj[local_id])
            gate, up = gate_up.chunk(2, dim=-1)
            expert_output = F.linear(F.silu(gate) * up, self.down_proj[local_id])
            if post_expert_norm is not None:
                expert_output = post_expert_norm(expert_output)
            expert_output = expert_output * topk_scores[token_ids, slots].unsqueeze(-1)
            output.index_add_(0, token_ids, expert_output.to(output.dtype))
        if ar_workspace is not None:
            torch.distributed.all_reduce(output, group=ar_workspace.group)
        return output

    def _forward_trtllm(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        packed_topk_ids: Optional[torch.Tensor] = None,
        *,
        ar_workspace: FinalizePushWorkspace | None = None,
    ) -> torch.Tensor:
        from flashinfer.fused_moe import trtllm_bf16_routed_moe

        num_tokens = hidden_states.shape[0]
        top_k = topk_ids.shape[1]
        # Preserve Muse's packed fast path; the upstream FlashInfer API also
        # accepts materialized IDs and FP32 routing weights directly.
        routing = packed_topk_ids
        if routing is None:
            routing = (
                topk_ids.to(torch.int32).contiguous(),
                topk_scores.to(torch.float32).contiguous(),
            )

        gemm2_out, expert_weights, expanded_idx_to_permuted_idx = (
            trtllm_bf16_routed_moe(
                topk_ids=routing,
                hidden_states=hidden_states,
                gemm1_weights=self.gate_up_proj,
                gemm2_weights=self.down_proj,
                num_experts=self.num_experts,
                top_k=top_k,
                n_group=None,
                topk_group=None,
                intermediate_size=self.intermediate_size,
                local_expert_offset=self.local_expert_offset,
                local_num_experts=self.num_local_experts,
                # Muse folds its route_scale into the top-k weights, so the
                # kernel applies none of its own -- but it wants 1.0, not None.
                routed_scaling_factor=1.0,
                routing_method_type=_ROUTING_METHOD_UNUSED,
                do_finalize=False,  # we need the per-expert outputs
                tune_max_num_tokens=next_power_of_2(num_tokens),
                activation_type=_SWIGLU,
            )[:3]
        )

        if self._finalize_op is None:
            output = finalize_with_post_expert_norm(
                gemm2_out=gemm2_out,
                expert_weights=expert_weights,
                expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                num_tokens=num_tokens,
                hidden_size=self.expert_hidden_size,
                top_k=top_k,
                post_expert_norm=post_expert_norm,
                out_dtype=hidden_states.dtype,
            )
            if ar_workspace is not None:
                torch.distributed.all_reduce(output, group=ar_workspace.group)
            return output

        output = torch.empty(
            num_tokens,
            self.expert_hidden_size,
            dtype=torch.bfloat16,
            device=gemm2_out.device,
        )
        self._finalize_op(
            gemm2_output=gemm2_out,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            rms_norm_weight=self._post_expert_norm_weight,
            output=output,
            ar_workspace=ar_workspace,
        )
        return output.to(hidden_states.dtype)

    def _forward_local_slots(self, x, scores, ids, norm, out):
        """Project local experts in bounded sorted windows and combine their outputs in token/slot order."""
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm
        w13, w2 = self.gate_up_proj, self.down_proj
        tokens, topk = ids.shape
        cfg, (down_cfg, _) = fm.try_get_optimal_moe_config(w13.shape, w2.shape, topk, None, tokens, return_down_config=True)
        down_cfg = down_cfg or cfg
        bm = cfg["BLOCK_SIZE_M"]
        # Bound the extra down-projection rows from per-expert tile padding.
        pad_elems = self.num_local_experts * (bm - 1) * w2.shape[1]
        if ("USE_TMA" in cfg or "USE_TMA" in down_cfg or down_cfg["BLOCK_SIZE_M"] != bm
                or max(bm * w13.shape[1], pad_elems) > _LOCAL_WINDOW_ELEMS):
            return self._forward_triton(x, scores, ids, norm, out=out)
        # The number of local sorted slots is only known after routing this forward.
        if tokens * topk * w13.shape[1] > _LOCAL_WINDOW_ELEMS:
            if out is None:
                out = x.new_empty(x.shape)
            self._local_windows_break(x, scores, ids, norm, out, cfg, down_cfg)
            return out
        return self._local_windows(x, scores, ids, norm, out, cfg, down_cfg)

    @eager_on_graph
    def _local_windows_break(self, x, scores, ids, norm, out, cfg, down_cfg):
        self._local_windows(x, scores, ids, norm, out, cfg, down_cfg)

    def _local_windows(self, x, scores, ids, norm, out, cfg, down_cfg):
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm
        w13, w2 = self.gate_up_proj, self.down_proj
        tokens, topk = ids.shape
        bm = cfg["BLOCK_SIZE_M"]
        local = filter_local_ids(ids, self.local_expert_offset, self.num_local_experts)
        # Mask padded bucket rows out of BF16 MoE alignment using stock's non-padded token bound.
        from sglang.kernels.ops.moe.nvfp4_swizzled import _real_rows
        from sglang.srt.arg_groups.memory_hook import coarse_prefill_graphs
        from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

        coarse = coarse_prefill_graphs(get_exec().graph.cuda_graph_config.prefill, get_schedule().chunked_prefill_size, get_parallel().enable_layernorm_sp)
        real = _real_rows() if coarse else None
        if real is not None:
            local = torch.where(torch.arange(tokens, device=ids.device, dtype=torch.int32)[:, None] < real, local, -1)
        scores = scores.float().contiguous()
        order, experts, padded = fm.moe_align_block_size(local, bm, self.num_local_experts, ignore_invalid_expert=True)
        rows = order.numel()
        use_tma = fm.support_tensor_descriptor() and w13.is_contiguous() and w2.is_contiguous()
        size = min(_LOCAL_WINDOW_ELEMS // w2.shape[2] // bm * bm, -(-rows // bm) * bm)
        dynamic = rows > size and not torch.cuda.is_current_stream_capturing()
        if dynamic:
            total = torch.empty(1, dtype=torch.int32, pin_memory=True)
            total.copy_(padded, non_blocking=True)
            copied = torch.cuda.current_stream().record_event()
        if rows > size:
            # 16 B stride aligns padded[i].
            counts = x.new_empty((-(-rows // size), 4), dtype=torch.int32)
            counts[:, 0] = (padded - torch.arange(0, rows, size, device=x.device, dtype=torch.int32)).clamp_(0, size)
            padded = counts
        act = x.new_empty(size, w2.shape[2])
        down = None if dynamic else x.new_empty(tokens, topk, w2.shape[1])
        reverse = local
        quant = (fm.tl.bfloat16, False, False, False, False, False)
        for i, start in enumerate(range(0, rows, size)):
            if dynamic and i and start >= active:
                break
            sorted_ids, count = order[start:start + size], (padded[i] if rows > size else padded)
            n = sorted_ids.numel()
            blocks = experts[start // bm:start // bm + -(-n // bm)]
            args = (None, None, None, scores, local, sorted_ids, blocks, count, False)
            fm.invoke_fused_moe_kernel(x, w13, None, act[:n], *args, topk, cfg, *quant,
                                       c_sorted=True, b_use_tma=use_tma, fuse_swiglu=True)
            if dynamic and not i:
                copied.synchronize()
                active = min(int(total[0]), rows)
                reverse = local_slot_rows(order, active, local)
                down = x.new_empty(max(1, active), w2.shape[1])
                if not active:
                    break
            target = down[start:start + n] if dynamic else down
            fm.invoke_fused_moe_kernel(act[:n], w2, None, target, *args, 1, down_cfg, *quant,
                                       a_sorted=True, c_sorted=dynamic,
                                       a_use_tma=(use_tma and dynamic), b_use_tma=use_tma)
        weight, eps, weight_first = self._finalize_norm_params(norm)
        return fused_post_expert_norm_weighted_sum(
            down, scores, norm_weight=weight, eps=eps, weight_first=weight_first,
            apply_norm=norm is not None, slot_expert_ids=reverse, sorted_output=dynamic, out=out,
        )

    def _forward_triton(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_experts
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        offset = self.local_expert_offset
        local_topk_ids = torch.where(
            (topk_ids >= offset) & (topk_ids < offset + self.num_local_experts),
            topk_ids - offset,
            -1,
        )
        local_topk_ids = local_topk_ids.to(torch.int32).contiguous()

        expert_output = fused_experts(
            hidden_states=hidden_states.contiguous(),
            w1=self.gate_up_proj,
            w2=self.down_proj,
            topk_output=StandardTopKOutput(
                topk_weights=topk_scores.to(torch.float32).contiguous(),
                topk_ids=local_topk_ids,
                router_logits=None,
            ),
            moe_runner_config=self._triton_runner_config,
            fuse_swiglu_interleaved=self._gate_up_interleaved,
        )

        weight, eps, weight_first = self._finalize_norm_params(post_expert_norm)
        return fused_post_expert_norm_weighted_sum(
            expert_output,
            topk_scores,
            norm_weight=weight,
            eps=eps,
            weight_first=weight_first,
            apply_norm=post_expert_norm is not None,
            out=out,
        ).to(hidden_states.dtype)

    @torch.no_grad()
    def _finalize_norm_params(self, post_expert_norm):
        if post_expert_norm is None:
            return None, 1e-8, True
        if getattr(self, "_finalize_norm_src", None) is post_expert_norm:
            return self._finalize_norm_cache
        from sglang.srt.layers.muse_spark.muse_spark_layers import (
            MuseSpark1xRMSNormWithInputScale,
        )

        getter = getattr(post_expert_norm, "_get_effective_weight", None)
        weight = (
            getter()
            if getter is not None
            else getattr(post_expert_norm, "weight", None)
        )
        if weight is not None:
            weight = weight.detach().to(torch.bfloat16).contiguous()
        eps = float(getattr(post_expert_norm, "eps", 1e-8))
        weight_first = isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale)
        object.__setattr__(self, "_finalize_norm_src", post_expert_norm)
        object.__setattr__(self, "_finalize_norm_cache", (weight, eps, weight_first))
        return self._finalize_norm_cache

    def _forward_capturable(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
    ) -> torch.Tensor:
        """Fixed-shape equivalent of the expert loop for CUDA graph capture.

        The loop above reads device data on the host (``nonzero``, the empty
        skip), which stream capture rejects. Here every local expert runs over
        all tokens and is scaled by its routing weight, which is zero for a
        token that did not select it.
        """
        # A token's top-k ids are distinct, so at most one slot matches each
        # expert and this sum is exactly that slot's score (zero when unrouted).
        local_ids = torch.arange(
            self.local_expert_offset,
            self.local_expert_offset + self.num_local_experts,
            device=topk_ids.device,
        ).view(-1, 1, 1)
        weights = (topk_scores * (topk_ids == local_ids)).sum(dim=-1, keepdim=True)

        # One group unless the [G, tokens, 2I] intermediate exceeds the budget.
        group_elems = hidden_states.shape[0] * 2 * self.intermediate_size
        group_size = max(1, _EXPERT_GROUP_ELEMS // group_elems)
        output = None
        for start in range(0, self.num_local_experts, group_size):
            stop = min(start + group_size, self.num_local_experts)
            w13 = self.gate_up_proj[start:stop].transpose(1, 2)
            gate, up = torch.matmul(hidden_states, w13).chunk(2, dim=-1)
            group = torch.bmm(
                F.silu(gate) * up, self.down_proj[start:stop].transpose(1, 2)
            )
            if post_expert_norm is not None:
                group = post_expert_norm(group)
            group = (group * weights[start:stop]).sum(dim=0)
            output = group if output is None else output + group
        return output.to(hidden_states.dtype)


__all__ = ["MuseSpark1xBf16Experts"]
