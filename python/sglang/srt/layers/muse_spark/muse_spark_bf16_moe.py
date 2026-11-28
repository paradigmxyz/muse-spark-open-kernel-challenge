"""BF16 routed experts for Muse Spark, on FlashInfer's TRT-LLM MoE kernel.

The NVFP4 checkpoint's ``exclude_modules`` keeps layers 0 and 61 of the 820B
export out of quantization, so their experts stay BF16. Muse's RMSNorm on each
expert output lands before the top-k sum, which the fused MoE finalize cannot
express, so the kernel runs with ``do_finalize=False`` and the FP4 path's
finalize combines the un-permuted output.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    finalize_with_post_expert_norm,
)
from sglang.srt.runtime_context import get_parallel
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
_GROUPED = os.environ.get("SGLANG_BF16_GROUPED", "1") != "0"
_GROUPED_MIN_ROWS = int(os.environ.get("SGLANG_BF16_GROUPED_MIN", "6144"))
_GROUPED_GRAPH = _GROUPED and os.environ.get("SGLANG_BF16_GROUPED_GRAPH", "1") != "0"
_GROUPED_GRAPH_WARM_SHAPES = 32
_grouped_mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)

# BlockMajorK blocks along K in 128-*byte* units, and the row shuffle is defined
# on the weight's byte view; both helpers therefore run over a uint8 view.
_EPILOGUE_TILE_M = 128
_BLOCK_K_BYTES = 128

_SWIGLU = 3
# Precomputed routing skips the routing kernel; the launcher branches on this
# only for Llama4, so any other value is inert.
_ROUTING_METHOD_UNUSED = 1


@triton.jit
def _gather_pair_rows_kernel(x_ptr, order_ptr, offs_ptr, out_ptr, TOPK: tl.constexpr, NE: tl.constexpr, H: tl.constexpr, BLOCK_H: tl.constexpr,):
    row = tl.program_id(0)
    if row < tl.load(offs_ptr + NE - 1):
        tok = tl.load(order_ptr + row) // TOPK
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        vals = tl.load(x_ptr + tok * H + cols, mask=mask)
        tl.store(out_ptr + row.to(tl.int64) * H + cols, vals, mask=mask)
@triton.jit
def _silu_mul_pair_rows_kernel(gate_up_ptr, offs_ptr, out_ptr, NE: tl.constexpr, INTER: tl.constexpr, BLOCK_I: tl.constexpr,):
    row = tl.program_id(0)
    if row < tl.load(offs_ptr + NE - 1):
        cols = tl.arange(0, BLOCK_I)
        mask = cols < INTER
        src = gate_up_ptr + row.to(tl.int64) * (2 * INTER)
        gate = tl.load(src + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(src + INTER + cols, mask=mask, other=0.0).to(tl.float32)
        act = gate * tl.sigmoid(gate) * up
        out_row = out_ptr + row.to(tl.int64) * INTER
        tl.store(out_row + cols, act.to(out_ptr.dtype.element_ty), mask=mask)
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
        self._grouped_graph_ok: Optional[bool] = None
        self._grouped_graph_rows: set[int] = set()
        self.router_mapped_ids = False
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
        if self.use_trtllm:
            raise RuntimeError(
                f"Cannot load {weight_name}: BF16 expert weights are already "
                "shuffled for TRT-LLM, and per-expert loading needs the "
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
                self._triton_runner_config = self._build_triton_runner_config()
                self.use_triton = True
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
    ) -> torch.Tensor:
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
            return self._forward_triton(
                hidden_states, topk_scores, topk_ids, post_expert_norm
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

    def _forward_triton(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        post_expert_norm: Optional[nn.Module],
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_experts
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        offset = self.local_expert_offset
        mapped = self.router_mapped_ids
        local_topk_ids = (
            topk_ids
            if mapped
            else torch.where(
                (topk_ids >= offset) & (topk_ids < offset + self.num_local_experts),
                topk_ids - offset,
                -1,
            )
        )
        local_topk_ids = local_topk_ids.to(torch.int32).contiguous()
        weight, eps, weight_first = self._finalize_norm_params(post_expert_norm)
        norm_args = dict(norm_weight=weight, eps=eps, weight_first=weight_first, apply_norm=post_expert_norm is not None,)

        big = (
            _GROUPED
            and hidden_states.shape[0] >= _GROUPED_MIN_ROWS
            and hidden_states.dtype == torch.bfloat16
        )
        capturing = big and torch.cuda.is_current_stream_capturing()
        if (big and _GROUPED_GRAPH and not capturing and self._grouped_graph_ok is None):
            self._grouped_graph_ok = self._probe_grouped_graph(hidden_states, topk_scores, post_expert_norm)
        if (big and not capturing and self._grouped_graph_ok and hidden_states.shape[0] not in self._grouped_graph_rows and len(self._grouped_graph_rows) <
         _GROUPED_GRAPH_WARM_SHAPES):
            self._grouped_graph_rows.add(hidden_states.shape[0])
            warm, warm_rows = self._grouped_experts_graph(hidden_states.contiguous(), local_topk_ids)
            fused_post_expert_norm_weighted_sum(warm, topk_scores, slot_expert_ids=local_topk_ids, slot_rows=warm_rows, **norm_args,)
            del warm, warm_rows
        grouped = big and not capturing
        slot_rows = None
        if capturing and self._grouped_graph_ok:
            expert_output, slot_rows = self._grouped_experts_graph(hidden_states.contiguous(), local_topk_ids)
        elif grouped:
            expert_output = self._grouped_experts(hidden_states.contiguous(), local_topk_ids)
        else:
            expert_output = fused_experts(hidden_states=hidden_states.contiguous(), w1=self.gate_up_proj, w2=self.down_proj, topk_output=StandardTopKOutput(topk_weights=topk_scores.to(torch.float32).contiguous(),
             topk_ids=local_topk_ids, router_logits=None,), moe_runner_config=self._triton_runner_config,)

        return fused_post_expert_norm_weighted_sum(
            expert_output,
            topk_scores,
            slot_expert_ids=(
                local_topk_ids if (mapped or grouped or slot_rows is not None) else None
            ),
            slot_rows=slot_rows,
            **norm_args,
        ).to(hidden_states.dtype)
    def _grouped_experts(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        from sgl_kernel import silu_and_mul
        rows, hidden = x.shape
        n = self.num_local_experts
        flat = ids.reshape(-1)
        key = torch.where(flat < 0, n, flat)
        order = torch.argsort(key, stable=True)
        counts = torch.bincount(key, minlength=n + 1)[:n].tolist()
        pairs = sum(counts)
        pidx = order[:pairs]
        xs = x.index_select(0, torch.div(pidx, self.top_k, rounding_mode="floor"))
        gate_up = torch.empty((pairs, 2 * self.intermediate_size), dtype=x.dtype, device=x.device)
        o = 0
        for e, c in enumerate(counts):
            if c:
                torch.matmul(xs[o : o + c], self.gate_up_proj[e].t(), out=gate_up[o : o + c])
                o += c
        act = torch.empty((pairs, self.intermediate_size), dtype=x.dtype, device=x.device)
        if pairs:
            silu_and_mul(gate_up, act)
        y = torch.empty((pairs, hidden), dtype=x.dtype, device=x.device)
        o = 0
        for e, c in enumerate(counts):
            if c:
                torch.matmul(act[o : o + c], self.down_proj[e].t(), out=y[o : o + c])
                o += c
        out = torch.empty((rows * self.top_k, hidden), dtype=x.dtype, device=x.device)
        out.index_copy_(0, pidx, y)
        return out.view(rows, self.top_k, hidden)
    def _grouped_experts_graph(self, x: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, hidden = x.shape
        n = self.num_local_experts
        slots = rows * self.top_k
        key = torch.where(ids.reshape(-1) < 0, n, ids.reshape(-1)).to(torch.int32)
        sorted_key, order = torch.sort(key)
        offs = torch.searchsorted(sorted_key, torch.arange(n, dtype=torch.int32, device=x.device), right=True, out_int32=True,)
        xs = torch.empty((slots, hidden), dtype=x.dtype, device=x.device)
        _gather_pair_rows_kernel[(slots,)](x, order, offs, xs, TOPK=self.top_k, NE=n, H=hidden, BLOCK_H=next_power_of_2(hidden), num_warps=8,)
        gate_up = _grouped_mm(xs, self.gate_up_proj.transpose(-2, -1), offs=offs)
        del xs
        act = torch.empty((slots, self.intermediate_size), dtype=x.dtype, device=x.device)
        _silu_mul_pair_rows_kernel[(slots,)](gate_up, offs, act, NE=n, INTER=self.intermediate_size, BLOCK_I=next_power_of_2(self.intermediate_size), num_warps=4,)
        del gate_up
        y = _grouped_mm(act, self.down_proj.transpose(-2, -1), offs=offs)
        slot_rows = torch.empty(slots, dtype=torch.int32, device=x.device)
        slot_rows.index_copy_(0, order, torch.arange(slots, dtype=torch.int32, device=x.device))
        return y, slot_rows.view(rows, self.top_k)
    @torch.no_grad()
    def _probe_grouped_graph(self, x: torch.Tensor, scores: torch.Tensor, post_expert_norm: Optional[nn.Module],) -> bool:
        rows, n = 256, self.num_local_experts
        gen = torch.Generator(device=x.device).manual_seed(0)
        probe_x = torch.randn((rows, x.shape[1]), generator=gen, device=x.device, dtype=torch.float32).to(x.dtype)
        slot = torch.arange(rows * self.top_k, device=x.device)
        ids = (slot * 7 % n).masked_fill(slot % 13 == 12, -1)
        ids = ids.view(rows, self.top_k).to(torch.int32)
        weight, eps, weight_first = self._finalize_norm_params(post_expert_norm)
        finalize = dict(
            norm_weight=weight,
            eps=eps,
            weight_first=weight_first,
            apply_norm=post_expert_norm is not None,
            slot_expert_ids=ids,
        )
        probe_scores = torch.ones((rows, self.top_k), dtype=scores.dtype, device=x.device)
        try:
            y, slot_rows = self._grouped_experts_graph(probe_x, ids)
            got = fused_post_expert_norm_weighted_sum(y, probe_scores, slot_rows=slot_rows, **finalize).float()
            want = fused_post_expert_norm_weighted_sum(self._grouped_experts(probe_x, ids), probe_scores, **finalize).float()
            ok = bool((got - want).abs().max() <= 2e-2 * want.abs().max())
            reason = "its output differs from the eager path"
        except Exception as exc:
            ok, reason = False, f"{type(exc).__name__}: {exc}"
        if not ok:
            logger.warning("Muse BF16 expert layers: the grouped path does not run in CUDA graphs (%s)", reason,)
        elif get_parallel().tp_rank == 0:
            logger.info("Muse BF16 expert layers: grouped multiply in CUDA graphs, pair counts on the device")
        return ok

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
