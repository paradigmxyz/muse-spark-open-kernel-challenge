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
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce import (
    FusedPostExpertNormWeightedSumTRTLLM,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    _MIN_TOKENS_FOR_FUSED,
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.muse_spark import muse_spark_moe_w4a16 as w4a16
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    finalize_with_post_expert_norm,
)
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

# BlockMajorK blocks along K in 128-*byte* units, and the row shuffle is defined
# on the weight's byte view; both helpers therefore run over a uint8 view.
_EPILOGUE_TILE_M = 128
_BLOCK_K_BYTES = 128

_SWIGLU = 3
# Precomputed routing skips the routing kernel; the launcher branches on this
# only for Llama4, so any other value is inert.
_ROUTING_METHOD_UNUSED = 1

# On prompt passes moe_w4a16 migrates whole experts here too, through its plan, slots and kernels.
_MIGR_ROUTE_S = 0.19e-6
_MIGR_TAKEN = 77


@triton.jit
def _moved_rows(
    ids_ptr,
    pre_ptr,
    tab_ptr,
    x_ptr,
    y_ptr,
    idc_ptr,
    E: tl.constexpr,
    HB: tl.constexpr,
    K: tl.constexpr,
    BACK: tl.constexpr,
):
    m = tl.program_id(0)
    sv = tl.arange(0, 8)
    ev = tl.load(ids_ptr + m * 8 + sv)
    lv = (ev >= 0) & (ev < E)
    if tl.sum(lv.to(tl.int32), axis=0) == 0:
        return
    b = m // HB
    j = b * HB * 8 + tl.arange(0, HB * 8)
    ids = tl.load(ids_ptr + j, mask=j < m * 8, other=-1)
    ec = tl.where(lv, ev, 0)
    pos = tl.load(pre_ptr + b * E + ec) + tl.sum(
        (ids[None, :] == ev[:, None]).to(tl.int32), axis=1
    )
    rw = tl.load(tab_ptr + E + ec) + pos
    q = tl.arange(0, K)
    for g in tl.static_range(8):
        hit = (sv == g) & lv
        if tl.sum(hit.to(tl.int32), axis=0) > 0:
            r = tl.sum(tl.where(hit, rw, 0), axis=0).to(tl.int64)
            if BACK:
                tl.store(
                    x_ptr + (m.to(tl.int64) * 8 + g) * K + q, tl.load(y_ptr + r * K + q)
                )
            else:
                tl.store(y_ptr + r * K + q, tl.load(x_ptr + m.to(tl.int64) * K + q))
                tl.store(idc_ptr + r, tl.sum(tl.where(hit, ev, 0), axis=0))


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
        self._triton_runner_config = None
        self._migr = None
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
        if self.use_trtllm or self.use_triton:
            raise RuntimeError(
                f"Cannot load {weight_name}: BF16 expert weights are already "
                "rearranged for TRT-LLM or Triton, and per-expert loading needs "
                "the checkpoint layout"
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
                self._interleave_gate_up()
                self.use_triton = True
                self._bind_migration()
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

    def _bind_migration(self) -> None:
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().moe_ep_group
        w13, w2 = self.gate_up_proj.data, self.down_proj.data
        ok = torch.tensor([int(w4a16._peer_access(group, w13.data_ptr()))])
        torch.distributed.all_reduce(
            ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        if not ok.item():
            return
        E = self.num_local_experts
        ev = torch.arange(group.world_size * E, dtype=torch.int32, device=w13.device)
        none = torch.zeros(E, dtype=torch.float32, device=w13.device)
        ptrs = [w13.data_ptr(), w2.data_ptr(), none.data_ptr(), none.data_ptr()]
        self._migr = {
            "peers": w4a16._peers(ptrs, group),
            "none": none,
            "ev": ev - self.local_expert_offset,
            "mine": ev // E == self.local_expert_offset // E,
        }

    def _migration(self, m: int):
        st, mg = self._migr, w4a16._MIGR.get(self.gate_up_proj.device)
        if (
            st is None
            or mg is None
            or not w4a16.SLICE_G < m <= w4a16._SCRATCH[mg["w13"].device]["plan"]
        ):
            return None
        if "migr" not in st:
            w13, w2 = self.gate_up_proj.data, self.down_proj.data
            n13, n2 = w13[0].nbytes, w2[0].nbytes
            slots = min(mg["w13"].nbytes // n13, mg["w2"].nbytes // n2)
            b13 = mg["w13"].view(-1)[: slots * n13].view(slots, n13)
            b2 = mg["w2"].view(-1)[: slots * n2].view(slots, n2)
            pull = (n13 + n2) / w4a16.MIGR_LINK_BYTES_PER_S / _MIGR_ROUTE_S
            st["scratch"] = w4a16._SCRATCH[w13.device]
            st["migr"] = dict(
                mg,
                slots=slots,
                moves=mg["ne"] // self.num_local_experts * slots // 2,
                pull=int(round(pull, -2)),
                sexp=mg["sexp"][:slots],
            )
            st["b"] = (b13, b2)
            st["w"] = (
                b13.view(torch.bfloat16).view(slots, *w13.shape[1:]),
                b2.view(torch.bfloat16).view(slots, *w2.shape[1:]),
            )
        return st if st["migr"]["slots"] else None

    def _migr_plan(self, st, topk_ids: torch.Tensor):
        mg, lo = st["migr"], self.local_expert_offset
        ids = topk_ids.to(torch.int32).contiguous()
        tab = w4a16._heavy_plan(st, ids, lo, ids.shape[0], count=True)[0]
        w4a16._migration_runs(st, ids, tab, lo, _MIGR_TAKEN, 0, mg["pull"])
        mg["side"].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(mg["side"]):
            w4a16._migrate_module().pull(
                st["peers"], mg["sexp"], *st["b"], mg["gs13"], mg["gs2"]
            )
        gone = mg["gplan"][: mg["ne"]] >= 0
        given = torch.where(st["mine"] & gone, st["ev"], -1)
        return ids, given, torch.where(st["mine"] & ~gone, st["ev"], -1)[ids]

    def _migr_rows(self, st, x, ids, given, out):
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            _fused_moe_kernel_sequence,
            _prepare_fused_moe_run,
        )

        mg, mod, c = st["migr"], w4a16._migrate_module(), self._triton_runner_config
        (m, hdim), E, HB = x.shape, w4a16.LOCAL_COUNT, w4a16.HEAVY_BLOCK
        torch.cuda.current_stream().wait_stream(mg["side"])
        idm, idd = torch.empty_like(ids), torch.empty_like(ids)
        tab, pre = w4a16._heavy_plan(st, ids, 0, m, idm=idm)[:2]
        idc = torch.full((mg["rows"], 1), -1, dtype=torch.int32, device=x.device)
        xt = mg["inter_mig"]
        _moved_rows[(m,)](
            idm, pre, tab, x, xt, idc, E=E, HB=HB, K=hdim, BACK=0, num_warps=8
        )
        q = dict.fromkeys(
            (
                "use_fp8_w8a8",
                "use_int8_w8a8",
                "use_int8_w8a16",
                "use_int4_w4a16",
                "per_channel_quant",
            ),
            False,
        )
        config, down_config, down_tma, up_tma, sorted_ids, expert_ids, padded = (
            _prepare_fused_moe_run(
                x,
                self.gate_up_proj,
                self.down_proj,
                idc,
                block_shape=None,
                ignore_invalid_expert=True,
                **q,
            )
        )
        none = (
            "b1",
            "b2",
            "w1_scale",
            "w2_scale",
            "w1_zp",
            "w2_zp",
            "a1_scale",
            "a2_scale",
            "block_shape",
        )
        y = _fused_moe_kernel_sequence(
            xt,
            *st["w"],
            torch.ones(idc.shape, dtype=torch.float32, device=x.device),
            idc,
            sorted_ids,
            expert_ids,
            padded,
            config,
            down_config,
            down_tma,
            up_tma,
            **q,
            **dict.fromkeys(none),
            activation=c.activation,
            is_gated=c.is_gated,
            no_combine=True,
            inplace=False,
            apply_router_weight_on_input=c.apply_router_weight_on_input,
            routed_scaling_factor=c.routed_scaling_factor,
            gemm1_alpha=c.gemm1_alpha,
            gemm1_limit=c.gemm1_clamp_limit,
            filter_expert=True,
            swiglu_limit=c.swiglu_limit,
            gate_up_interleaved=c.gate_up_interleaved,
            fuse_swiglu_interleaved=True,
            no_combine_keep_router_weight=c.no_combine_keep_router_weight,
        )
        mod.push(
            y.view(-1, hdim),
            tab,
            mg["sexp"],
            mg["gplan"],
            mg["peers"],
            mg["arr"],
            w4a16.MIGR_CHUNKS,
        )
        give = {
            "scratch": st["scratch"],
            "migr": {"smap": given, "gcnt": given, "ne": mg["ne"]},
        }
        tab, pre = w4a16._heavy_plan(give, ids, 0, m, idm=idd)[:2]
        lo = self.local_expert_offset
        mod.land(
            mg["xym"],
            tab,
            mg["gplan"],
            mg["ret"],
            mg["arr"],
            mg["expv"],
            lo,
            w4a16.MIGR_CHUNKS,
        )
        _moved_rows[(m,)](
            idd, pre, tab, out, mg["xym"], idc, E=E, HB=HB, K=hdim, BACK=1, num_warps=8
        )

    def _interleave_gate_up(self) -> None:
        half = self.intermediate_size
        idx = torch.empty(2 * half, dtype=torch.long, device=self.gate_up_proj.device)
        idx[0::2] = torch.arange(half, device=idx.device)
        idx[1::2] = torch.arange(half, 2 * half, device=idx.device)
        for i in range(self.num_local_experts):
            self.gate_up_proj.data[i] = self.gate_up_proj.data[i][idx]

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
        local_topk_ids = torch.where(
            (topk_ids >= offset) & (topk_ids < offset + self.num_local_experts),
            topk_ids - offset,
            -1,
        )
        local_topk_ids = local_topk_ids.to(torch.int32).contiguous()
        local_only = hidden_states.shape[0] >= _MIN_TOKENS_FOR_FUSED
        hidden_states = hidden_states.contiguous()
        migr = self._migration(hidden_states.shape[0])
        run_ids = local_topk_ids
        if migr is not None:
            ids, given, run_ids = self._migr_plan(migr, topk_ids)

        expert_output = fused_experts(
            hidden_states=hidden_states,
            w1=self.gate_up_proj,
            w2=self.down_proj,
            topk_output=StandardTopKOutput(
                topk_weights=topk_scores.to(torch.float32).contiguous(),
                topk_ids=run_ids,
                router_logits=None,
            ),
            moe_runner_config=self._triton_runner_config,
            fuse_swiglu_interleaved=True,
            ignore_invalid_expert=local_only,
        )
        if migr is not None:
            self._migr_rows(migr, hidden_states, ids, given, expert_output)

        weight, eps, weight_first = self._finalize_norm_params(post_expert_norm)
        return fused_post_expert_norm_weighted_sum(
            expert_output,
            topk_scores,
            norm_weight=weight,
            eps=eps,
            weight_first=weight_first,
            apply_norm=post_expert_norm is not None,
            slot_expert_ids=local_topk_ids if local_only else None,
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
