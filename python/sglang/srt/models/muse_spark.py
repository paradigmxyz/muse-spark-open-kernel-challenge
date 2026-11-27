"""Torch-native Muse 1.2 / Muse Spark text model for SGLang.

BF16 checkpoints run a plain ``torch.nn.functional.linear`` expert loop.
Serialized ModelOpt NVFP4 expert weights stay packed and are executed by the
public FlashInfer TRT-LLM MoE kernel via the public ModelOpt quant method. Muse
applies its post-expert norm between GEMM2 and the top-k combine, which that
kernel fuses together, so the combine is finished separately by the CuTeDSL op
in ``sglang_meta_common/ops`` (with a torch fallback).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import logging
from typing import Iterable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    gemm_ag_supported,
    split_projection_preferred,
)
from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
    all_gather_norm_residual,
    all_gather_norm_residual_supported,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
    MAX_TOKENS as ROUTER_GEMM_MAX_TOKENS,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
    router_gemv_cute,
    router_gemv_cute_eligible,
)
from sglang.kernels.ops.gemm.muse_spark_router_split2 import router_split2, router_split2_supported
from sglang.kernels import KernelBackend, get_fused_op_backend
from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
from sglang.kernels.ops.layernorm.muse_spark_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual
from sglang.kernels.ops.moe.muse_spark_routing import (
    FusedMuseSparkRouting,
    route_split2,
)
from sglang.srt.configs.muse_spark import (
    MuseSparkTextConfig,
    should_skip_weight_loading,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    gemm_ag,
    gemm_local,
    reserve_projection_workspace,
)
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor as OSSLogitsProcessor
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
    QKVOGateParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import skip_next_segment
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import get_tc_piecewise_forward_context
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_forward, get_memory, get_parallel, get_schedule
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import ceil_align, get_device_capability, is_cuda

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

_PROJECT_AUX_ON_SHARDS_MIN_TOKENS = 1024
_POOLED_GATHER_CHUNK_ROWS = 512
class _GatheredRouting(NamedTuple):
    scores: Optional[torch.Tensor]
    ids: torch.Tensor
    balanced: Optional[tuple]
    own_scores: torch.Tensor
@eager_on_graph
def _attend_kept_rows(attn: "MuseSpark1xAttention", q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, forward_batch: ForwardBatch, num_rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    context = get_tc_piecewise_forward_context()
    forward_batch = forward_batch if context is None else context.forward_batch
    lens, device = forward_batch.extend_seq_lens_cpu, q.device
    bs, tokens = len(lens), sum(lens)
    plain = bs - (forward_batch.mixed_verify_tail_rows or 0)
    backend = get_attn_backend()
    metadata = backend.forward_metadata
    if forward_batch.return_logprob or forward_batch.return_pooled_hidden_states:
        keep = torch.arange(tokens, device=device)
    else:
        keep = torch.cat([forward_batch.extend_seq_lens.cumsum(0)[:plain] - 1, torch.arange(sum(lens[:plain]), tokens, device=device)])
        counts = torch.ones(bs, dtype=torch.int32, device=device)
        counts[plain:] = forward_batch.extend_seq_lens[plain:].int()
        rows_metadata = copy.copy(metadata)
        rows_metadata.cu_seqlens_q = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        rows_metadata.max_seq_len_q = max(lens[plain:], default=1)
        rows_metadata.cache_seqlens_int32 = metadata.cache_seqlens_int32[:bs]
        rows_metadata.page_table = metadata.page_table[:bs]
        rows_metadata.cu_seqlens_k = metadata.cu_seqlens_k[: bs + 1]
        rows_metadata.scheduler_metadata = None
        backend.forward_metadata = rows_metadata
    forward_batch._attn_output = None
    out_cache_loc = forward_batch.out_cache_loc
    forward_batch.out_cache_loc = out_cache_loc[:tokens]
    try:
        rows = backend.forward(q[keep], k[:tokens], v[:tokens], attn.attn, forward_batch, save_kv_cache=True)
    finally:
        backend.forward_metadata, forward_batch.out_cache_loc = metadata, out_cache_loc
    output = rows.new_zeros((q.shape[0], rows.shape[-1]))
    output[keep] = rows
    mask = torch.zeros(num_rows, dtype=torch.bool, device=device).index_fill_(0, keep, True)
    return output, mask
def _logits_rows(fb, stores_all_rows):
    lens = fb.extend_seq_lens_cpu
    if fb.capture_hidden_mode.is_full() and stores_all_rows or fb.return_logprob and any(e > s for e, s in zip(lens, fb.extend_logprob_start_lens_cpu)) or fb.return_pooled_hidden_states or fb.multi_item_delimiter_indices is not None or fb.token_indices_to_pool is not None or fb.forward_mode.is_dllm_extend():
        return None
    ranges, row = [], 0
    for length in lens[: len(lens) - (fb.mixed_verify_tail_rows or 0)]:
        row += length
        ranges.append((row - 1, row))
    return ranges + [(row, sum(lens))]
def _gather_rows(x, ranges):
    group = get_parallel().tp_group
    n, count, start = x.shape[0], sum(hi - lo for lo, hi in ranges), 0
    own = group.rank_in_group * n
    rows = x.new_empty((count, x.shape[1]))
    for lo, hi in ranges:
        a, b = max(lo, own), min(hi, own + n)
        if a < b:
            rows[start + a - lo : start + b - lo] = x[a - own : b - own]
        start += hi - lo
    out = x.new_empty((group.world_size * count, x.shape[1]))
    torch.distributed.all_gather_into_tensor(out, rows, group=group.device_group)
    picked, start = [], 0
    for lo, hi in ranges:
        while lo < hi:
            end = min(hi, (lo // n + 1) * n)
            picked.append(out[lo // n * count + start : lo // n * count + start + end - lo])
            start, lo = start + end - lo, end
    return torch.cat(picked)
def _place_rows(rows, ranges, num_rows, first=0, out=None):
    out, start = rows.new_empty((num_rows, rows.shape[1])) if out is None else out, 0
    for lo, hi in ranges:
        a, b = max(lo, first), min(hi, first + num_rows)
        if a < b:
            out[a - first : b - first] = rows[start + a - lo : start + b - lo]
        start += hi - lo
    return out
_FINAL_HIDDEN = object()
@eager_on_graph
def _kept_rows_and_final(layer, q, k, v, o_gate, stream, forward_batch, num_rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    context = get_tc_piecewise_forward_context()
    fb = forward_batch if context is None else context.forward_batch
    attn = layer.self_attn
    output, mask = _attend_kept_rows.run_eager(attn, q, k, v, fb, num_rows)
    layer.final_rows = None
    ranges = _logits_rows(fb, not layer.aux_rows_stored)
    if ranges is None:
        return output, mask
    keep = torch.cat([torch.arange(lo, hi, device=q.device) for lo, hi in ranges])
    pad = -keep.numel() % 16
    keep = torch.cat([keep, keep[-1:].expand(pad)])
    layer.mlp.kept_rows = None
    with get_forward().scoped(sp_active=False):
        residual = _gather_rows(stream, ranges)
        residual = torch.cat([residual, residual[-1:].expand(pad, -1)])
        residual, _ = layer.after_attention(attn.o_proj(attn._fused_o_norm_gate(output[keep], o_gate[keep]))[0], residual, fb)
        final = layer.final_norm(residual.to(layer.operator_dtype)).to(layer.operator_dtype)
    layer.final_rows = (final[: final.shape[0] - pad], ranges)
    skip_next_segment()
    return output, mask
@eager_on_graph
def _place_final_rows(layer, hidden: torch.Tensor) -> None:
    rows, layer.final_rows = layer.final_rows, None
    if rows is not None:
        final, ranges = rows
        _place_rows(final, ranges, hidden.shape[0], get_parallel().tp_group.rank_in_group * hidden.shape[0], out=hidden)
def _all_reduce_staging(group, rows, width, dtype):
    if get_forward().sp_active or not torch.cuda.is_current_stream_capturing():
        return None
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    if not isinstance(group.ca_comm, CustomAllReduceV2):
        return None
    staged = group.ca_comm.staging_buffer((rows, width), dtype)
    if staged is None or group._can_use_flashinfer_allreduce(staged):
        return None
    return staged if group._resolve_outplace_all_reduce_method(staged) == "ca" else None
# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


class MuseSpark1xLogitsProcessor(OSSLogitsProcessor):
    """Public logits pipeline with the checkpoint-requested accumulator dtype."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.use_fp32_output = True

    def _compute_lm_head(
        self, hidden_states, lm_head, embedding_bias=None, *, out=None
    ):
        if not hasattr(lm_head, "weight"):
            return super()._compute_lm_head(
                hidden_states, lm_head, embedding_bias, out=out
            )
        output_dtype = torch.float32 if self.use_fp32_output else lm_head.weight.dtype
        if use_intel_amx_backend(lm_head):
            # ParallelLMHead swaps in PackWeightMethod on CPU+AMX, which repacks
            # .weight into a VNNI blocked layout *without changing its shape*, so
            # a plain mm silently returns garbage instead of failing.
            logits = torch.ops.sgl_kernel.weight_packed_linear(
                hidden_states.to(lm_head.weight.dtype),
                lm_head.weight,
                None,
                True,
            ).to(output_dtype)
        else:
            if out is not None and out.shape != (
                hidden_states.shape[0],
                lm_head.weight.shape[0],
            ):
                out = None
            logits = torch.mm(
                hidden_states.to(lm_head.weight.dtype),
                lm_head.weight.T,
                out_dtype=output_dtype,
                out=out,
            )
        if embedding_bias is not None:
            logits = logits + embedding_bias
        return logits


def _quantization_name(quant_config: Optional[QuantizationConfig]) -> Optional[str]:
    if quant_config is None:
        return None
    get_name = getattr(quant_config, "get_name", None)
    return get_name() if get_name is not None else type(quant_config).__name__


def _uses_nvfp4_experts(
    quant_config: Optional[QuantizationConfig], layer_prefix: str
) -> bool:
    if _quantization_name(quant_config) != "modelopt_fp4":
        return False
    excluded = getattr(quant_config, "exclude_modules", None) or []
    return not is_layer_skipped(add_prefix("mlp.experts", layer_prefix), excluded)


def _uses_gptq_int4_experts(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    """Whether the CPU quant config selects the GPTQ-packed expert path."""
    if not _is_cpu or quant_config is None:
        return False
    quant_name = _quantization_name(quant_config)
    if quant_name == "gptq":
        return True
    if quant_name != "auto-round":
        return False
    return "gptq" in getattr(quant_config, "packing_format", "") or "gptq" in getattr(
        quant_config, "backend", ""
    )


@functools.lru_cache(maxsize=1)
def _split_bf16_router_supported() -> bool:
    return is_cuda() and get_device_capability()[0] == 9


def _use_split_bf16_router(num_tokens: int) -> bool:
    if num_tokens <= ROUTER_GEMM_MAX_TOKENS or not _split_bf16_router_supported():
        return False
    return True


def _fused_norm_boundary(
    post_norm: nn.Module, residual_add: nn.Module, pre_norm: nn.Module
) -> FusedPostNormResidualPreNorm:
    return FusedPostNormResidualPreNorm(
        post_norm,
        residual_add,
        pre_norm,
        post_norm_is_input_scale=isinstance(
            post_norm, MuseSpark1xRMSNormWithInputScale
        ),
        use_residual_gate=isinstance(
            residual_add, MuseSpark1xNormPreservingResidualConnection
        ),
    )


class MuseSpark1xRouter(nn.Module):
    """Router stored in HF linear layout: ``[experts, hidden]``."""

    def __init__(self, hidden_size: int, num_experts: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=dtype), requires_grad=False
        )

        self.register_buffer(
            "e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32)
        )
        self._split2_hilo = None
        self._split2_key = None

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        self._split2_hilo = torch.cat([hi.t(), lo.t()], dim=1).contiguous()
        self._split2_key = key

    def forward_split2(self, hidden_states: torch.Tensor, fused: bool = False) -> torch.Tensor:
        self._build_split2()
        x = hidden_states.to(torch.bfloat16)
        if fused and router_split2_supported(x, self._split2_hilo):
            return router_split2(x, self._split2_hilo)
        out = torch.mm(x, self._split2_hilo, out_dtype=torch.float32)
        experts = out.shape[1] // 2
        return out[:, :experts] + out[:, experts:]

    def route_split2(self, x, op, top_k):
        self._build_split2()
        return route_split2(x.to(torch.bfloat16), self._split2_hilo, op, top_k)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Decode-sized FP32 logits: one CuTe GEMV instead of cuBLAS split-K + reduce.
        if router_gemv_cute_eligible(hidden_states, self.weight):
            return router_gemv_cute(hidden_states, self.weight)
        return F.linear(hidden_states, self.weight)


class MuseSpark1xAttention(nn.Module):
    def __init__(self, config: MuseSparkTextConfig, layer_idx: int, prefix: str):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.use_o_gate = True
        self.use_o_norm = True
        self.use_qk_norm = True
        self.use_rope = config.layer_rope_theta[layer_idx] > 0
        sliding_window = (
            config.sliding_window - 1
            if config.layer_types[layer_idx] == "sliding_attention"
            else None
        )

        parallel = get_parallel()
        tp_size = parallel.attn_tp_size
        if config.num_attention_heads % tp_size:
            raise ValueError("num_attention_heads must be divisible by attention TP")
        if config.num_key_value_heads >= tp_size:
            if config.num_key_value_heads % tp_size:
                raise ValueError(
                    "num_key_value_heads must be divisible by attention TP"
                )
        elif tp_size % config.num_key_value_heads:
            raise ValueError("attention TP must divide replicated KV heads")
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.scale_query_by = config.qk_scale_factor
        if self.use_qk_norm:
            # RoPE is a rotation, so this post-QK-norm scalar commutes into the
            # softmax scale instead of being multiplied onto q.
            self.scaling *= self.scale_query_by

        if self.use_o_gate:
            self.qkv_proj = QKVOGateParallelLinear(
                hidden_size=config.hidden_size,
                head_size=self.head_dim,
                total_num_heads=config.num_attention_heads,
                total_num_kv_heads=config.num_key_value_heads,
                bias=False,
                prefix=add_prefix("qkv_proj", prefix),
                parallel_group="attn_tp",
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                hidden_size=config.hidden_size,
                head_size=self.head_dim,
                total_num_heads=config.num_attention_heads,
                total_num_kv_heads=config.num_key_value_heads,
                bias=False,
                quant_config=None,
                prefix=add_prefix("qkv_proj", prefix),
                parallel_group="attn_tp",
            )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            reduce_results=True,
            quant_config=None,
            prefix=add_prefix("o_proj", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=getattr(
                    config, "context_len", config.max_position_embeddings
                ),
                base=config.layer_rope_theta[layer_idx],
                is_neox_style=False,
                dtype=torch.float32,
            )
            if self.use_rope
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_idx,
            prefix=add_prefix("attn", prefix),
            use_irope=self.use_rope,
            sliding_window_size=sliding_window or -1,
        )
        self.norm_eps = config.rms_norm_eps
        # The output norm and the sigmoid gate are one fused kernel. The norm is
        # weightless here, so this module carries no parameters -- it exists to
        # hand the op its eps.
        self._o_norm_module = (
            MuseSpark1xRMSNorm(self.head_dim, eps=self.norm_eps, has_weight=False)
            if self.use_o_norm
            else None
        )
        self._fused_o_norm_gate = FusedRMSNormGate(
            self._o_norm_module, self.use_o_gate, self.head_dim
        )
        self._fused_qk_norm = (
            FusedQKNorm(
                head_dim=self.head_dim,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                eps=self.norm_eps,
            )
            if self.use_qk_norm
            else None
        )

    def _fused_kv_store(
        self, forward_batch: ForwardBatch
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Unified pools interleave layers in each token row. Reuse the prefill
        # path, whose attention-backend cache writer supports these strides.
        if get_memory().enable_unified_memory:
            return None
        backend = get_attn_backend()
        pool = get_token_to_kv_pool()
        trtllm = (
            isinstance(backend, TRTLLMHAAttnBackend)
            and backend.data_type in (torch.bfloat16, torch.float8_e4m3fn)
            and pool.dtype == backend.data_type
            and (pool.dtype == torch.bfloat16 or not backend.is_xqa_impl)
        )
        if not (
            self.attn.k_scale is None
            and self.attn.v_scale is None
            and forward_batch.dcp_kv_mask is None
            # Prefill excluded: the fused store segfaults at breakable prefill replay.
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not is_cp_active(forward_batch)
        ):
            return None
        if trtllm:
            cache_loc = backend._get_layer_cache_loc(self.attn, forward_batch)
        elif isinstance(backend, FlashAttentionBackend) and backend.fa_impl_ver == 3 and not backend.kv_cache_is_mxfp8 and backend.kv_cache_dtype in (torch.bfloat16, torch.float8_e4m3fn) and pool.dtype == backend.kv_cache_dtype:
            cache_loc = forward_batch.out_cache_loc
            if isinstance(pool, SWAKVPool) and pool.layers_mapping[self.layer_idx][1]:
                cache_loc = backend.forward_metadata.swa_out_cache_loc[: cache_loc.shape[0]]
        else:
            return None
        k_cache = pool.get_key_buffer(self.layer_idx)
        v_cache = pool.get_value_buffer(self.layer_idx)
        if not all(buf.is_contiguous() and buf.shape[1:] == (self.num_kv_heads, self.head_dim) for buf in (k_cache, v_cache)):
            return None
        return (
            k_cache.view(k_cache.shape[0], -1),
            v_cache.view(v_cache.shape[0], -1),
            cache_loc,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.qkv_proj(hidden_states)
        two_stage = self.o_proj.sp_two_stage_head_matmul if get_forward().sp_active else None
        if two_stage is None:
            attn_output = self.gated_attention(positions, qkv, forward_batch)
        else:
            output, o_gate = self.gated_attention(positions, qkv, forward_batch, defer_norm=True)
            if self._exchanges_norm_gate(two_stage, output, o_gate):
                return two_stage.matmul(output, self.o_proj, exchange=functools.partial(rms_norm_gate, output, o_gate, head_dim=self.head_dim, eps=self.norm_eps, has_norm=self.use_o_norm))
            attn_output = self._fused_o_norm_gate(output, o_gate)
        group = get_parallel().attn_tp_group
        staged = _all_reduce_staging(group, attn_output.shape[0], self.hidden_size, attn_output.dtype)
        if staged is None:
            return self.o_proj(attn_output)[0]
        self.o_proj(attn_output, skip_all_reduce=True, output_tensor=staged)
        return group.ca_comm.custom_all_reduce(staged)
    def _extend_kv_store(self, positions, qkv, forward_batch):
        backend = get_attn_backend()
        if not (forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED) and self.attn.k_scale is None and self.attn.v_scale is None and isinstance(backend, FlashAttentionBackend) and backend.fa_impl_ver == 3 and backend.kv_cache_dtype_str != "auto" and (buffers := backend.get_fused_kv_write_buffers(self.attn, forward_batch, dtype=torch.float8_e4m3fn))):
            return None
        slot_map = None
        if backend.use_sliding_window_kv_pool and self.attn.sliding_window_size >= 0:
            slot_map = backend.token_to_kv_pool.full_to_swa_index_mapping
            if slot_map is None:
                return None
        rope = self.rotary_emb
        return self._fused_qk_norm.extend_kv_store(qkv, None if rope is None else positions, None if rope is None else rope.cos_sin_cache, (*buffers[:2], forward_batch.out_cache_loc, slot_map))
    def _exchanges_norm_gate(self, two_stage, output, o_gate):
        pair_weight, norm_gate = self.o_proj.sp_pair_weight, self._fused_o_norm_gate
        return output.shape[0] >= two_stage.min_tokens and pair_weight is not None and two_stage.fits(output, pair_weight) and get_fused_op_backend() in (None, KernelBackend.JIT) and not norm_gate.is_torch_compile and norm_gate.backend_eligible(KernelBackend.JIT, output, o_gate)
    def gated_attention(self, positions, qkv, forward_batch, kv_only=False, defer_norm=False):
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        else:
            q, k, v = qkv.split(split_sizes, dim=-1)
            o_gate = None
        if not kv_only and self._fused_qk_norm is not None:
            q_fp8 = self._extend_kv_store(positions, qkv, forward_batch)
            if q_fp8 is not None:
                output = self.attn(q_fp8, None, None, forward_batch, save_kv_cache=False)
                return (output, o_gate) if defer_norm else self._fused_o_norm_gate(output, o_gate)
        fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
        kv_store = (
            self._fused_kv_store(forward_batch)
            if self._fused_qk_norm is not None
            and (self.rotary_emb is None or fuse_rope)
            else None
        )
        if fuse_rope:
            q, k = self._fused_qk_norm(
                qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store
            )
        elif self._fused_qk_norm is not None:
            q, k = self._fused_qk_norm(qkv, kv_store=kv_store)
        if self.rotary_emb is not None and not fuse_rope:
            q, k = self.rotary_emb(positions, q, k)
        if kv_only:
            return q, k, v, o_gate
        output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
        if defer_norm:
            return output, o_gate
        output = self._fused_o_norm_gate(output, o_gate)
        return output


class MuseSpark1xMLP(nn.Module):
    def __init__(self, config: MuseSparkTextConfig, prefix: str):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size] * 2,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        output, _ = self.down_proj(F.silu(gate) * up)
        return output


class MuseSpark1xMoE(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        nvfp4_checkpoint: bool,
        prefix: str,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        if config.num_shared_experts:
            raise ValueError("Muse Spark OSS supports routed experts only")
        parallel = get_parallel()
        int4_checkpoint = _uses_gptq_int4_experts(quant_config)
        if parallel.moe_tp_size != 1:
            if not int4_checkpoint:
                raise ValueError(
                    "The torch-native Muse MoE requires expert TP1; use EP equal "
                    "to TP. Expert TP is implemented for int4 checkpoints only."
                )
            if parallel.moe_ep_size != 1:
                raise ValueError(
                    "Muse int4 experts support either expert TP or EP, not both"
                )
        if config.num_local_experts % parallel.moe_ep_size:
            raise ValueError("num_experts must be divisible by expert parallel size")
        self.layer_idx = layer_idx
        self.tp_size = parallel.tp_size
        self.ep_size = parallel.moe_ep_size
        self.ep_rank = parallel.moe_ep_rank
        self.moe_tp_size = parallel.moe_tp_size
        # Reading the rank resolves the MoE-TP process group, which need not
        # exist when expert TP is off.
        self.moe_tp_rank = parallel.moe_tp_rank if self.moe_tp_size != 1 else 0
        self.num_experts = config.num_local_experts
        self.num_local_experts = self.num_experts // self.ep_size
        self.local_expert_start = self.ep_rank * self.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.routed_scaling_factor
        self.route_eps = 1e-15
        self.router_multiplier = config.output_multiplier
        self.router_in_fp32 = True
        self.hidden_size = config.hidden_size
        self.expert_hidden_size = config.moe_hidden_size
        self.intermediate_size = config.moe_intermediate_size
        router_dtype = (
            torch.float32 if self.router_in_fp32 else torch.get_default_dtype()
        )
        self.gate = MuseSpark1xRouter(
            self.hidden_size, self.num_experts, dtype=router_dtype
        )

        if self.expert_hidden_size != self.hidden_size:
            if _is_cpu:
                self.pre_expert_proj = ReplicatedLinear(
                    self.hidden_size,
                    self.expert_hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=add_prefix("pre_expert_proj", prefix),
                )
                self.post_expert_proj = ReplicatedLinear(
                    self.expert_hidden_size,
                    self.hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=add_prefix("post_expert_proj", prefix),
                )
            else:
                self.pre_expert_proj = nn.Linear(
                    self.hidden_size, self.expert_hidden_size, bias=False
                )
                self.post_expert_proj = nn.Linear(
                    self.expert_hidden_size, self.hidden_size, bias=False
                )
                for linear in (self.pre_expert_proj, self.post_expert_proj):
                    # The CuTe-DSL GEMM exports weights via DLPack, which rejects requires_grad.
                    linear.weight.requires_grad_(False)
        else:
            self.pre_expert_proj = None
            self.post_expert_proj = None
        if (
            self.pre_expert_proj is not None
            and self.tp_size in (4, 8)
            and torch.cuda.is_available()
            and split_projection_preferred()
        ):
            ca_comm = get_parallel().tp_group.ca_comm
            reserve_projection_workspace(
                ca_comm, max(self.expert_hidden_size, self.hidden_size)
            )
        self.pre_expert_norm = MuseSpark1xRMSNorm(
            self.expert_hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            residual_id=2 * layer_idx + 2,
        )
        norm_cls = MuseSpark1xRMSNormWithInputScale
        post_expert_norm = norm_cls(
            self.expert_hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 2,
        )
        self.nvfp4_checkpoint = nvfp4_checkpoint
        self.use_megamoe = getattr(parallel, "enable_megamoe_for_layernorm_sp", False)
        if int4_checkpoint:
            from sglang.srt.layers.muse_spark.muse_spark_int4_moe import (
                MuseSpark1xInt4Experts,
            )

            self.experts = MuseSpark1xInt4Experts(
                num_experts=self.num_experts,
                expert_hidden_size=self.expert_hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                layer_id=layer_idx,
                quant_config=quant_config,
                prefix=add_prefix("experts", prefix),
            )
        elif nvfp4_checkpoint:
            # Packed NVFP4: the FlashInfer TRT-LLM kernel runs the experts and we
            # finalize in torch so the post-expert norm lands before the top-k sum.
            self.experts = MuseSpark1xFp4Experts(
                num_experts=self.num_experts,
                num_local_experts=self.num_local_experts,
                local_expert_offset=self.local_expert_start,
                hidden_size=self.expert_hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                quant_config=quant_config,
            )
        else:
            self.experts = MuseSpark1xBf16Experts(
                num_experts=self.num_experts,
                num_local_experts=self.num_local_experts,
                local_expert_offset=self.local_expert_start,
                expert_hidden_size=self.expert_hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
            )
        self.experts.post_expert_norm = post_expert_norm
        self.experts.use_megamoe = self.use_megamoe
        self.sp_dispatcher = None
        self.finalize_ar_workspace = None
        self.unpool_gather_boundary: Optional[FusedPostNormResidualPreNorm] = None
        self.side_stream = None

    def set_sp_dispatcher(self, dispatcher) -> None:
        """Bind the model-scoped FlashInfer A2A workspace to this MoE layer."""
        self.sp_dispatcher = dispatcher

    def set_finalize_ar_workspace(self, workspace) -> None:
        """Bind the model-scoped decode finalize/all-reduce workspace."""
        self.finalize_ar_workspace = workspace

    def set_unpool_gather_boundary(
        self, boundary: FusedPostNormResidualPreNorm
    ) -> None:
        """Bind the FFN boundary that can absorb the unpooler all-gather."""
        self.unpool_gather_boundary = boundary

    def _side_stream(self) -> torch.cuda.Stream:
        if self.side_stream is None:
            self.side_stream = torch.cuda.Stream()
        return self.side_stream

    def _routing_op(self) -> FusedMuseSparkRouting:
        """The fused router: sigmoid, biased top-k, gather, renormalise, scale.

        Built lazily and rebound if ``expert_bias`` is replaced, because
        ``Module._apply`` (``.to()``, ``.cuda()``) swaps the buffer for a new
        tensor and the op holds a direct reference to it.
        """
        op = getattr(self, "_fused_routing_op", None)
        if op is None or op.expert_bias is not self.gate.e_score_correction_bias:
            op = FusedMuseSparkRouting(
                expert_bias=self.gate.e_score_correction_bias,
                route_scale=self.route_scale,
                router_output_multiplier=self.router_multiplier,
                router_score_division_eps=self.route_eps,
            )
            self._fused_routing_op = op
        return op

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        if (
            forward_batch is not None
            and is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
        ):
            return self._forward_dp_attention(hidden_states, forward_batch)
        return self._forward_tp(hidden_states, router_input, forward_batch)

    def _forward_tp(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        ar_workspace = self.finalize_ar_workspace
        # All TP ranks must select the same reduction owner.
        if ar_workspace is not None and not (
            forward_batch is not None
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and self.moe_tp_size == 1
            and not get_forward().sp_active
            and hidden_states.dtype == torch.bfloat16
            and 0 < hidden_states.shape[0] <= ar_workspace.max_tokens
            and ar_workspace.can_fuse(get_parallel().tp_group, hidden_states.shape[0])
        ):
            if (
                forward_batch is not None
                and (
                    forward_batch.forward_mode.is_decode()
                    or forward_batch.forward_mode.is_target_verify()
                )
                and not ar_workspace.fallback_logged
            ):
                logger.warning(
                    "Finalize AR fusion unavailable for this decode/verify batch "
                    "(SP=%s, dtype=%s, tokens=%s, capacity=%s); "
                    "requires non-SP BF16 decode/verify within capacity and custom "
                    "AR with a compatible push workspace. Using separate finalize and AR.",
                    get_forward().sp_active,
                    hidden_states.dtype,
                    hidden_states.shape[0],
                    ar_workspace.max_tokens,
                )
                ar_workspace.fallback_logged = True
            ar_workspace = None
        staged = None
        if self.nvfp4_checkpoint and ar_workspace is None and self.tp_size > 1 and self.moe_tp_size == 1:
            staged = _all_reduce_staging(get_parallel().tp_group, hidden_states.shape[0], self.expert_hidden_size, hidden_states.dtype)
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            out=staged,
        )
        return self._reduce_and_unpool(output, already_reduced=ar_workspace is not None)

    def _reduce_and_unpool(
        self, output: torch.Tensor, *, already_reduced: bool = False
    ) -> torch.Tensor:
        # Expert TP already reduced across ranks, before its post-expert norm.
        if (
            self.tp_size > 1
            and self.moe_tp_size == 1
            and not getattr(get_forward(), "sp_active", False)
            and not already_reduced
        ):
            output = tensor_model_parallel_all_reduce(output)
        if self.post_expert_proj is not None:
            if _is_cpu:
                output, _ = self.post_expert_proj(output)
                return output
            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None
            if not getattr(get_forward(), "sp_active", False) and gemm_ag_supported(
                comm, output, self.post_expert_proj.weight
            ):
                # Returns this rank's [M, H / world] slice; the FFN boundary gathers it.
                if self._defers_unpool_gather(comm, output.shape[0]):
                    return gemm_local(comm, output, self.post_expert_proj.weight)
                return gemm_ag(comm, output, self.post_expert_proj.weight)
            output = bf16_gemm_dispatch(output, self.post_expert_proj.weight, None)
        return output

    def _defers_unpool_gather(self, comm, num_tokens: int) -> bool:
        boundary = self.unpool_gather_boundary
        return (
            boundary is not None
            and boundary.jit_selected()
            and all_gather_norm_residual_supported(
                comm=comm, num_tokens=num_tokens, hidden_size=self.hidden_size
            )
        )

    def _forward_dp_attention(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        # Every rank runs the experts on the same DP-replicated global batch,
        # so the full-TP all-reduce below stays correct.
        tp_group = get_parallel().tp_group
        global_hidden = get_global_dp_buffer(tp_group)
        dp_gather_replicate(global_hidden, hidden_states, forward_batch)
        output = self._forward_experts(global_hidden)
        if self.tp_size > 1 and (not _is_cpu or self.moe_tp_size == 1):
            output = tensor_model_parallel_all_reduce(output)
        if self.post_expert_proj is not None:
            if _is_cpu:
                output, _ = self.post_expert_proj(output)
            else:
                output = self.post_expert_proj(output)
        local_output = get_local_dp_buffer(tp_group)
        dp_scatter(local_output, output, forward_batch)
        return local_output

    def _forward_experts(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        *,
        ar_workspace=None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states.new_zeros((0, self.expert_hidden_size))
        use_split2 = (
            self.router_in_fp32
            and _use_split_bf16_router(hidden_states.shape[0])
            and self.gate.weight.dtype == torch.float32
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        )
        if not use_split2 and router_input is None:
            router_input = (
                hidden_states.float() if self.router_in_fp32 else hidden_states
            )
        sp_active = getattr(get_forward(), "sp_active", False)
        prepare_early = (
            self.nvfp4_checkpoint
            # Measured to help up to 128 tokens (decode c<=128); untested above.
            and hidden_states.shape[0] <= 128
            and not sp_active
            and not getattr(self.experts, "use_marlin", False)
        )
        pre_expert_norm = self.pre_expert_norm
        norm_early = pre_expert_norm is not None and not sp_active and (not self.nvfp4_checkpoint or getattr(self.experts, "use_marlin", False))
        expert_input = gathered_input = gathered_routing = None
        prepared_input = None
        pulled = False
        use_side_stream = not _is_cpu and torch.cuda.is_available()
        main_stream = torch.cuda.current_stream() if use_side_stream else None
        side_stream = self._side_stream() if use_side_stream else None
        if use_side_stream:
            side_stream.wait_stream(main_stream)
        # nn.Linear bypasses the bf16 GEMM dispatcher.
        if self.pre_expert_proj is None:
            expert_input = hidden_states
        elif _is_cpu:
            expert_input, _ = self.pre_expert_proj(hidden_states)
        else:
            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None
            if (
                self.tp_size in (4, 8)
                and not sp_active
                and split_projection_preferred(hidden_states.device)
                and gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)
            ):
                expert_input = gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
            elif sp_active and self._pulls_pooled_rows(hidden_states):
                gathered_input, pulled = self._pooled_gather(hidden_states), True
            else:
                expert_input = bf16_gemm_dispatch(
                    hidden_states, self.pre_expert_proj.weight, None
                )
        routing_expert_map = self.experts.routing_expert_map if self.nvfp4_checkpoint and not sp_active and get_global_experts_capturer() is None else None
        self._routing_op().set_local_expert_mapping(routing_expert_map)
        with (
            torch.cuda.stream(side_stream)
            if use_side_stream
            else contextlib.nullcontext()
        ):
            routed = use_split2 and not sp_active and self.gate.route_split2(hidden_states, self._routing_op(), self.top_k)
            router_logits = (
                None if routed else self.gate.forward_split2(hidden_states, fused=not sp_active)
                if use_split2
                else self.gate(router_input)
            )
            topk_scores, topk_ids, packed_topk_ids = routed or self._routing_op()(
                None, router_logits, self.top_k, True, want_packed=True
            )
            if sp_active and self.sp_gathers_tokens and not self.use_megamoe:
                gathered_routing = self._gather_routing(topk_scores, topk_ids)
            replica_plan = self.experts.plan_replicas(topk_ids) if self.nvfp4_checkpoint and not sp_active and routing_expert_map is None else None
        if gathered_routing is not None and gathered_input is None and self.sp_routing_gather is not None and self.sp_all_gather is not None and self.sp_all_gather.fits(expert_input, slot="experts"):
            if self.pre_expert_norm is not None:
                expert_input = self.pre_expert_norm(expert_input)
            if use_side_stream:
                main_stream.wait_event(self._routing_gathered)
            gathered_input = self._sp_gather(expert_input, "experts")
        # After the router branch is captured: the experts join the stream of the dependency captured first, so the
        # planner (the later branch at decode sizes) stays in-stream with them.
        if prepare_early:
            prepared_input = self.experts.prepare_input(
                expert_input, self.pre_expert_norm
            )
        elif norm_early:
            expert_input = pre_expert_norm(expert_input)
            pre_expert_norm = None
        if use_side_stream:
            main_stream.wait_stream(side_stream)
        if use_side_stream and not torch.cuda.is_current_stream_capturing():
            cross_stream_tensors = (
                (router_logits, topk_scores, topk_ids)
                if getattr(get_forward(), "sp_active", False)
                else (topk_scores, topk_ids, packed_topk_ids)
            )
            if gathered_routing is not None:
                cross_stream_tensors += gathered_routing[:2]
            for tensor in cross_stream_tensors:
                if tensor is not None:
                    tensor.record_stream(main_stream)

        if (capturer := get_global_experts_capturer()) is not None:
            # Capture on main after the router join, in full unpadded token order.
            # SP experts below still consume the local ids.
            capture_topk_ids = topk_ids
            if sp_active:
                capture_topk_ids = layernorm_sp.sp_exit_gather(
                    topk_ids, num_tokens=layernorm_sp.sp_num_tokens()
                )
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if getattr(get_forward(), "sp_active", False):
            if gathered_routing is not None:
                if gathered_input is None:
                    if self.pre_expert_norm is not None:
                        expert_input = self.pre_expert_norm(expert_input)
                    gathered_input = self._sp_gather(expert_input, "experts")
                return self._experts_on_gathered_tokens(gathered_input, gathered_routing, pulled=pulled)
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits
            )
        if self.nvfp4_checkpoint:
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                prepared_input=prepared_input,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
                topk_ids_are_local=routing_expert_map is not None, out=out, replica_plan=replica_plan,
            )
        else:
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
            )
        return output

    sp_gathers_tokens = False
    sp_all_gather: Optional[layernorm_sp.SymmetricAllGather] = None
    sp_routing_gather: Optional[layernorm_sp.SymmetricAllGather] = None
    _routing_gathered: Optional[torch.cuda.Event] = None
    kept_rows: Optional[torch.Tensor] = None
    def _pulls_pooled_rows(self, hidden_states):
        gather, rows = self.sp_all_gather, hidden_states.shape[0]
        return (
            self.nvfp4_checkpoint and self.sp_gathers_tokens and not self.use_megamoe and gather is not None
            and gather.fits(hidden_states.new_empty((rows, self.expert_hidden_size), device="meta"), slot="experts")
            and self._owners_combine(rows * self.tp_size, self.top_k)
            and rows * self.tp_size * self.top_k >= 56 * self.num_experts
            and not self.experts.dvkx_serves(rows * self.tp_size, scatter=True)
        )
    def _pooled_gather(self, hidden_states):
        rows = hidden_states.shape[0]
        chunk_rows = _POOLED_GATHER_CHUNK_ROWS if rows >= 2 * _POOLED_GATHER_CHUNK_ROWS else rows
        own_rows = None
        for first in range(0, rows, chunk_rows):
            piece = bf16_gemm_dispatch(hidden_states[first : first + chunk_rows], self.pre_expert_proj.weight, None)
            own_rows = own_rows if own_rows is not None else self.sp_all_gather.own_rows("experts", piece, rows)
            mine = own_rows[first : first + piece.shape[0]]
            if self.pre_expert_norm is not None:
                self.pre_expert_norm(piece, out=mine)
            else:
                mine.copy_(piece)
        return self.sp_all_gather.gathered("experts", own_rows, shard_rows=rows)
    def _sp_gather(self, shard, slot):
        all_gather = self.sp_routing_gather if slot == "routing" else self.sp_all_gather
        if all_gather is not None and all_gather.fits(shard, slot=slot):
            return all_gather.gather(shard, slot=slot)
        full = shard.new_empty((shard.shape[0] * self.tp_size, *shard.shape[1:]))
        get_parallel().tp_group.all_gather_into_tensor(full, shard.contiguous())
        return full
    def _gather_routing(self, topk_scores, topk_ids):
        top_k = topk_ids.shape[1]
        owners = self._owners_combine(topk_ids.shape[0] * self.tp_size, top_k)
        if owners:
            full_ids, scores = self._sp_gather(topk_ids.to(torch.int32), "routing"), None
        else:
            routing = torch.cat((topk_ids.to(torch.int32), topk_scores.float().view(torch.int32)), dim=1)
            full_routing = self._sp_gather(routing, "routing")
            full_ids = full_routing[:, :top_k].contiguous()
            scores = full_routing[:, top_k:].contiguous().view(torch.float32)
        if self.sp_routing_gather is not None:
            if self._routing_gathered is None:
                self._routing_gathered = torch.cuda.Event()
            self._routing_gathered.record()
        return _GatheredRouting(scores, full_ids, self.experts.plan_balance(full_ids, owners=owners) if self.nvfp4_checkpoint else None, topk_scores.float())
    def _experts_on_gathered_tokens(self, full_input, routing, *, pulled=False):
        gather, top_k = self.sp_all_gather, routing.ids.shape[1]
        shard_rows = full_input.shape[0] // self.tp_size
        if self._owners_combine(full_input.shape[0], top_k):
            rank = get_parallel().tp_group.rank_in_group
            owner_rows = (gather.peer_rows("combine"), shard_rows * top_k, rank)
            pull_rows = (gather.peer_rows("experts"), shard_rows) if pulled else None
            self.experts.forward_to_owners(full_input, routing.ids, owner_rows=owner_rows, balanced=routing.balanced, pull_rows=pull_rows)
            routes, route_ranks = gather.stored_routes("combine", shard_rows, top_k, self.expert_hidden_size)
            return self.experts.combine_owned_routes(routes, route_ranks, routing.own_scores, rank=rank, world_size=self.tp_size)
        assert not pulled
        ids = routing.ids
        if self.kept_rows is not None:
            ids = torch.where(self.kept_rows[:, None], ids, -1)
        output = self.experts(full_input, routing.scores, ids, self.experts.post_expert_norm, **({"balanced": routing.balanced} if self.nvfp4_checkpoint else {}))
        shard_output = output.new_empty((full_input.shape[0] // self.tp_size, output.shape[1]))
        get_parallel().tp_group.reduce_scatter_tensor(shard_output, output)
        return shard_output
    def _owners_combine(self, num_tokens, top_k):
        gather = self.sp_all_gather
        nbytes = num_tokens // self.tp_size * top_k * (self.expert_hidden_size * 2 + 4)
        return self.nvfp4_checkpoint and gather is not None and num_tokens % self.tp_size == 0 and gather.has_slot("combine", nbytes) and self.experts.owns_routes_of(num_tokens, self.experts.post_expert_norm)
    def _forward_sp_experts(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Return combined source-token shards, before the nonlinear FFN tail."""
        if self.pre_expert_norm is not None:
            expert_input = self.pre_expert_norm(expert_input)
        if self.use_megamoe:
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import forward_megamoe

            return forward_megamoe(
                self.experts,
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
            )
        if self.sp_dispatcher is None:
            raise RuntimeError(
                "Muse Spark SP prefill requires an initialized FlashInfer A2A dispatcher."
            )
        dispatch_output = self.sp_dispatcher.dispatch(
            expert_input, StandardTopKOutput(topk_scores, topk_ids, router_logits)
        )
        combine_input = self.experts.forward_dispatched(
            dispatch_output, self.experts.post_expert_norm
        )
        return self.sp_dispatcher.combine(combine_input)


class MuseSpark1xDecoderLayer(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        nvfp4_checkpoint: bool,
        prefix: str,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.operator_dtype = config.dtype
        self.self_attn = MuseSpark1xAttention(
            config, layer_idx, add_prefix("self_attn", prefix)
        )
        self.post_attn_norm = MuseSpark1xRMSNorm(
            config.hidden_size,
            eps=config.post_norm_eps,
            has_weight=False,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 1,
        )
        self.pre_feedforward_layernorm = MuseSpark1xRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            residual_id=2 * layer_idx + 2,
        )
        ffn_norm_cls = MuseSpark1xRMSNormWithInputScale
        self.post_feedforward_layernorm = ffn_norm_cls(
            config.hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 2,
        )
        self.is_moe_layer = self._is_moe_layer(config, layer_idx)
        self._router_dtype = torch.float32 if self.is_moe_layer else None
        self.mlp = (
            MuseSpark1xMoE(
                config,
                layer_idx,
                nvfp4_checkpoint,
                add_prefix("mlp", prefix),
                quant_config,
            )
            if self.is_moe_layer
            else MuseSpark1xMLP(config, add_prefix("mlp", prefix))
        )
        residual_cls = MuseSpark1xNormPreservingResidualConnection
        self.post_attention_residual_gate = residual_cls(
            config.hidden_size, temperature=config.residual_gate_temperature
        )
        self.post_feedforward_residual_gate = residual_cls(
            config.hidden_size, temperature=config.residual_gate_temperature
        )
        # Each boundary -- post-norm, residual add, next pre-norm -- is one fused
        # kernel. The FFN boundary's pre-norm belongs to the next layer, so the
        # model binds it in bind_next_pre_attn_norm once every layer exists.
        self._fused_attn_boundary = _fused_norm_boundary(
            self.post_attn_norm,
            self.post_attention_residual_gate,
            self.pre_feedforward_layernorm,
        )
        self._fused_ffn_boundary = None

    @staticmethod
    def _is_moe_layer(config: MuseSparkTextConfig, layer_idx: int) -> bool:
        return config.mlp_layer_types[layer_idx] == "sparse"

    def bind_next_pre_attn_norm(self, next_pre_attn_norm: MuseSpark1xRMSNorm) -> None:
        self._fused_ffn_boundary = _fused_norm_boundary(
            self.post_feedforward_layernorm,
            self.post_feedforward_residual_gate,
            next_pre_attn_norm,
        )
        if (
            self.is_moe_layer
            and self.operator_dtype == torch.bfloat16
            and envs.SGLANG_ENABLE_MUSE_SPARK_AG_NORM_FUSION.get()
        ):
            self.mlp.set_unpool_gather_boundary(self._fused_ffn_boundary)

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input."""
        if self.prune_rows:
            attn_output = self._attention_for_kept_rows(positions, attn_input, forward_batch, stream)
            return attn_output if type(attn_output) is tuple else self.after_attention(attn_output, stream, forward_batch)
        attn_output = self.self_attn(positions, attn_input, forward_batch)
        return self.after_attention(attn_output, stream, forward_batch)
    prune_rows = False
    next_qkv_proj: Optional[nn.Module] = None
    def _next_qkv_gather_slot(self, ffn_output):
        pipelined = None if self.next_qkv_proj is None else self.next_qkv_proj.sp_pipelined_all_gather_matmul
        if pipelined is None or not get_forward().sp_active or ffn_output.dtype != torch.bfloat16 or self.operator_dtype != torch.bfloat16 or not ffn_output.is_contiguous() or not self._fused_ffn_boundary.jit_selected():
            return None
        return pipelined.staging(ffn_output.shape[0], ffn_output.shape[1], ffn_output.dtype, self.layer_idx + 1)
    final_norm = None
    final_rows = None
    place_final_rows = False
    aux_rows_stored = False
    def _attention_for_kept_rows(self, positions, attn_input, forward_batch, stream):
        attn, experts = self.self_attn, self.mlp.experts
        sp = layernorm_sp.runs_sp(forward_batch.forward_mode)
        backend = get_attn_backend() if sp else None
        self.mlp.kept_rows = None
        if not (sp and isinstance(experts, MuseSpark1xBf16Experts) and experts.use_triton and isinstance(backend, FlashAttentionBackend) and backend.fa_impl_ver == 3 and not is_cp_active(forward_batch) and (is_in_breakable_cuda_graph() or get_tc_piecewise_forward_context() is None) and get_global_experts_capturer() is None):
            return attn(positions, attn_input, forward_batch)
        qkv, _ = attn.qkv_proj(attn_input)
        q, k, v, o_gate = attn.gated_attention(positions, qkv, forward_batch, kv_only=True)
        padded = attn_input.shape[0] * get_parallel().tp_group.world_size
        if self.final_norm is not None and padded >= 4096:
            output, self.mlp.kept_rows = _kept_rows_and_final(self, q, k, v, o_gate, stream, forward_batch, padded)
            if self.final_rows is not None and not is_in_breakable_cuda_graph():
                (final, ranges), self.final_rows = self.final_rows, None
                return _place_rows(final, ranges, stream.shape[0], get_parallel().tp_group.rank_in_group * stream.shape[0]), _FINAL_HIDDEN
            self.place_final_rows = True
        else:
            output, self.mlp.kept_rows = _attend_kept_rows(attn, q, k, v, forward_batch, padded)
        return attn.o_proj(attn._fused_o_norm_gate(output, o_gate))[0]
    def after_attention(self, attn_output, stream, forward_batch):
        router_dtype = self._router_dtype
        if router_dtype is not None and _use_split_bf16_router(attn_output.shape[0]):
            router_dtype = None
        ffn_input, stream, router_input = self._fused_attn_boundary(
            stream,
            attn_output,
            branch_dtype=self.operator_dtype,
            router_dtype=router_dtype,
        )
        if self.is_moe_layer:
            ffn_output = self.mlp(ffn_input, router_input, forward_batch)
        else:
            ffn_output = self.mlp(ffn_input)
        # A TP-sliced branch means the unpooler gather was deferred to the FFN boundary.
        if ffn_output.shape[-1] != stream.shape[-1]:
            next_attn_input, stream = all_gather_norm_residual(
                get_parallel().tp_group.ca_comm,
                ffn_output,
                stream,
                **self._fused_ffn_boundary.jit_kernel_kwargs(),
            )
            return stream, next_attn_input
        if self._fused_ffn_boundary is None:
            return self.post_feedforward_residual_gate(
                stream, self.post_feedforward_layernorm(ffn_output)
            ), None
        staged = self._next_qkv_gather_slot(ffn_output)
        if staged is not None:
            next_attn_input, stream, _ = fused_norm_residual(ffn_output, stream, **self._fused_ffn_boundary.jit_kernel_kwargs(), output=staged)
            return stream, next_attn_input
        next_attn_input, stream, _ = self._fused_ffn_boundary(
            stream, ffn_output, branch_dtype=self.operator_dtype
        )
        return stream, next_attn_input

    def self_attn_input_norm(self, stream: torch.Tensor) -> torch.Tensor:
        return self.input_layernorm(stream).to(self.operator_dtype)


# Register the input norm at the decoder layer, as in the HF checkpoint.
def _install_pre_attn_norm(
    config: MuseSparkTextConfig, layer: MuseSpark1xDecoderLayer
) -> None:
    layer.input_layernorm = MuseSpark1xRMSNorm(
        config.hidden_size,
        eps=config.rms_norm_eps,
        has_weight=True,
        zero_centered_gamma=True,
        residual_id=2 * layer.layer_idx + 1,
    )


class MuseSpark1xModel(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.operator_dtype = config.dtype
        self.residual_dtype = torch.float32
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix=add_prefix("embed_tokens", prefix),
            **get_embedding_tp_kwargs(),
        )
        self.embed_norm = MuseSpark1xRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )
        self.layers = nn.ModuleList()
        # Safe to share: each MoE joins its side work before returning.
        # torch.cuda.Stream() raises outright in a CPU-only build, so the CPU
        # path never builds one; _forward_experts skips the overlap there.
        side_stream = None if _is_cpu else torch.cuda.Stream()
        for layer_idx in range(config.num_hidden_layers):
            layer_prefix = add_prefix(f"layers.{layer_idx}", prefix)
            layer = MuseSpark1xDecoderLayer(
                config,
                layer_idx,
                _uses_nvfp4_experts(quant_config, layer_prefix),
                layer_prefix,
                quant_config,
            )
            if layer.is_moe_layer:
                layer.mlp.side_stream = side_stream
            _install_pre_attn_norm(config, layer)
            self.layers.append(layer)
        for layer, next_layer in zip(self.layers[:-1], self.layers[1:]):
            layer.bind_next_pre_attn_norm(next_layer.input_layernorm)
            object.__setattr__(layer, "next_qkv_proj", next_layer.self_attn.qkv_proj)
        self._sp_moe_dispatcher = None
        self._finalize_ar_workspace = None
        if is_cuda() and envs.SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR.get():
            from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
                CustomAllReduceV2,
            )
            from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
                FinalizePushWorkspace,
            )

            tp_group = get_parallel().tp_group
            if (
                get_parallel().tp_size not in (4, 8)
                or get_parallel().moe_ep_size != get_parallel().tp_size
                or is_dp_attention_enabled()
                or torch.cuda.get_device_capability()[0] != 10
            ):
                logger.warning(
                    "Finalize AR fusion unavailable: requires Blackwell TP4/EP4 or TP8/EP8 "
                    "without DP attention. Using separate finalize and AR."
                )
            else:
                moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
                comm = tp_group.ca_comm
                if not moe_layers:
                    logger.warning("Finalize AR fusion unavailable: no MoE layers")
                elif not isinstance(comm, CustomAllReduceV2) or comm.disabled:
                    logger.warning(
                        "Finalize AR fusion unavailable: custom AR v2 is required. "
                        "Using separate finalize and AR."
                    )
                elif (
                    moe_layers[0].expert_hidden_size <= 0
                    or moe_layers[0].expert_hidden_size % 256
                    or comm.max_push_size < moe_layers[0].expert_hidden_size * 2
                    or not 0
                    < comm._push_counter.numel()
                    <= torch.cuda.get_device_properties(
                        comm.device
                    ).multi_processor_count
                ):
                    logger.warning(
                        "Finalize AR fusion unavailable: unsupported hidden size "
                        "or push workspace capacity. Using separate finalize and AR."
                    )
                else:
                    self._finalize_ar_workspace = FinalizePushWorkspace(
                        comm,
                        tp_group.device_group,
                        hidden_dim=moe_layers[0].expert_hidden_size,
                        multicast=comm.world_size > 4 and comm.has_multicast,
                    )
                for moe_layer in moe_layers:
                    moe_layer.set_finalize_ar_workspace(self._finalize_ar_workspace)
        if layernorm_sp.layernorm_sp_enabled():
            # Scope CUTLASS collectives to Muse; leave the generic Qwen SP
            # path unchanged. Decode never calls the SP participant hooks.
            sp_on_blackwell = get_device_capability()[0] >= 10
            for layer in self.layers:
                linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
                if not layer.is_moe_layer:
                    linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
                for linear in linears:
                    linear._sp_use_cutlass = sp_on_blackwell
                    linear._sp_use_nccl = not sp_on_blackwell
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            for moe_layer in moe_layers:
                moe_layer.sp_gathers_tokens = not sp_on_blackwell
            if not sp_on_blackwell:
                self._sp_all_gather = self._create_sp_all_gather(config, moe_layers)
                qkv_projs = [layer.self_attn.qkv_proj for layer in self.layers]
                o_projs = [layer.self_attn.o_proj for layer in self.layers]
                gate_up_projs = [layer.mlp.gate_up_proj for layer in self.layers if not layer.is_moe_layer]
                for module in (*qkv_projs, *gate_up_projs, *moe_layers):
                    module.sp_all_gather = self._sp_all_gather
                if moe_layers:
                    routing_gather = layernorm_sp.create_symmetric_all_gather(slot_bytes={"routing": self._sp_max_tokens() * 2 * moe_layers[0].top_k * 4}, device=torch.device("cuda", torch.cuda.current_device()))
                    for moe_layer in moe_layers:
                        moe_layer.sp_routing_gather = routing_gather
                if self._sp_all_gather is not None:
                    for moe_layer in moe_layers:
                        if moe_layer.nvfp4_checkpoint:
                            moe_layer.experts.balance_across_ranks = True
                    layernorm_sp.create_pipelined_all_gather_matmul(qkv_projs=qkv_projs, max_shard_bytes=self._sp_max_tokens() // get_parallel().tp_size * config.hidden_size * 2)
                    self._sp_two_stage_head_matmul = layernorm_sp.create_two_stage_head_matmul(o_projs=o_projs, max_rows=self._sp_max_tokens(), out_width=config.hidden_size)
            elif moe_layers and not getattr(
                get_parallel(), "enable_megamoe_for_layernorm_sp", False
            ):
                from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
                    FlashinferDispatcher,
                )

                first_moe = moe_layers[0]
                self._sp_moe_dispatcher = FlashinferDispatcher(
                    group=get_parallel().tp_group.device_group,
                    router_topk=first_moe.top_k,
                    num_experts=first_moe.num_experts,
                    num_local_experts=first_moe.num_local_experts,
                    hidden_size=first_moe.expert_hidden_size,
                    moe_runner_config=first_moe.experts.moe_runner_config,
                    enable_sp_prefill_a2a=True,
                )
                for moe_layer in moe_layers:
                    moe_layer.set_sp_dispatcher(self._sp_moe_dispatcher)
        self.norm = MuseSpark1xRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            output_norm_gain_center_type="zero",
            residual_id=-1,
        )
        # Layer indices whose output residual stream feeds the DFLASH draft context.
        self.layers_to_capture: List[int] = []

    _sp_all_gather = None
    _sp_two_stage_head_matmul = None
    @staticmethod
    def _sp_max_tokens():
        schedule = get_schedule()
        return ceil_align(max(schedule.chunked_prefill_size or 0, schedule.max_prefill_tokens), get_parallel().tp_size)
    @staticmethod
    def _create_sp_all_gather(config, moe_layers):
        max_tokens = MuseSpark1xModel._sp_max_tokens()
        slot_bytes = {"hidden": max_tokens * config.hidden_size * 2}
        if moe_layers:
            moe = moe_layers[0]
            slot_bytes["experts"] = max_tokens * moe.expert_hidden_size * 2
            slot_bytes["combine"] = max_tokens // get_parallel().tp_size * moe.top_k * (moe.expert_hidden_size * 2 + 4)
        return layernorm_sp.create_symmetric_all_gather(slot_bytes=slot_bytes, device=torch.device("cuda", torch.cuda.current_device()))
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if input_embeds is None and self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode)
        get_forward().set("sp_active", sp_active)
        if sp_active:
            hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        aux_hidden_states = []
        for layer_idx, layer in enumerate(self.layers):
            stream, attn_input = layer(positions, stream, attn_input, forward_batch)
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux_hidden_states.append(stream.to(self.operator_dtype))
        if attn_input is _FINAL_HIDDEN:
            return (stream, aux_hidden_states) if aux_hidden_states else stream
        norm_input = stream.to(self.operator_dtype)
        hidden_states = self.norm(norm_input).to(self.operator_dtype)
        last = self.layers[-1]
        if last.place_final_rows:
            last.place_final_rows = False
            _place_final_rows(last, hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class MuseSparkModel(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.language_model = MuseSpark1xModel(
            config, quant_config, add_prefix("language_model", prefix)
        )

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.language_model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )

    @property
    def layers(self):
        return self.language_model.layers


class MuseSparkTextForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: MuseSparkTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if getattr(config, "inference_moe_w13_interleaved", False):
            raise ValueError("Interleaved expert checkpoints are not supported")
        quant_name = _quantization_name(quant_config)
        int4_checkpoint = _uses_gptq_int4_experts(quant_config)
        if quant_name not in (None, "modelopt_fp4") and not int4_checkpoint:
            raise ValueError(
                "Only BF16, serialized ModelOpt NVFP4 and AutoGPTQ int4 are "
                f"supported, got {quant_name}"
            )
        self.config = config
        self.quant_config = quant_config
        self.nvfp4_checkpoint = quant_name == "modelopt_fp4"
        self.int4_checkpoint = int4_checkpoint
        self.model = MuseSparkModel(config, quant_config, add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        if config.tie_word_embeddings:
            self.lm_head.tie_weights(self.model.language_model.embed_tokens)
        self.logits_processor = MuseSpark1xLogitsProcessor(
            config, logit_scale=config.output_multiplier
        )
        self.capture_aux_hidden_states = False

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )
        if input_ids is not None:
            input_embeds = None
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        if aux_hidden_states is not None and layernorm_sp.runs_sp(
            forward_batch.forward_mode
        ):
            # DFLASH consumes every prompt token in replicated token order.
            # Gather the taps before logits pruning applies full-token indices;
            # FULL capture also needs the entry-scatter padding removed.
            num_tokens = (
                input_ids.shape[0] if input_ids is not None else input_embeds.shape[0]
            )
            # Pack while sequence-sharded so the logits processor does not
            # duplicate the full replicated draft context with torch.cat.
            # Release the tap list before allocating the gathered output.
            aux_hidden_states = pack_aux_hidden_states(aux_hidden_states)
            if self.aux_hidden_projector is not None and num_tokens >= _PROJECT_AUX_ON_SHARDS_MIN_TOKENS:
                aux_hidden_states = self.aux_hidden_projector(aux_hidden_states)
            aux_hidden_states = layernorm_sp.sp_exit_gather(
                aux_hidden_states, num_tokens=num_tokens
            )
        if input_ids is not None and layernorm_sp.runs_sp(forward_batch.forward_mode) and not (torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
            ranges = _logits_rows(forward_batch, aux_hidden_states is None or self.logits_processor.keep_last_hidden_states)
            if ranges is not None:
                logits_hidden = _place_rows(_gather_rows(hidden_states, ranges), ranges, input_ids.shape[0])
                get_forward().set("sp_active", False)
                return self.logits_processor(None, logits_hidden, self.lm_head, forward_batch, aux_hidden_states)
        # Omni prefill calls the language model with materialized embeddings and
        # ``input_ids=None``. The generic logits processor cannot infer the full
        # token count in that form, so close the SP region here using the
        # replicated embedding length before it indexes last-token positions.
        if (
            input_ids is None
            and input_embeds is not None
            and layernorm_sp.runs_sp(forward_batch.forward_mode)
        ):
            hidden_states = layernorm_sp.sp_exit_gather(
                hidden_states, num_tokens=input_embeds.shape[0]
            )
            get_forward().set("sp_active", False)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]) -> None:
        """Capture the residual stream after each listed decoder layer.

        DFLASH drafts consume the target hidden state produced by layer
        ``layer_ids[k]`` (HF ``hidden_states[layer_ids[k] + 1]``).
        """
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        num_layers = len(self.model.language_model.layers)
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"DFLASH target layer ids {bad} are out of range for a "
                f"{num_layers}-layer Muse Spark target."
            )
        self.capture_aux_hidden_states = True
        self.model.language_model.layers_to_capture = list(layer_ids)
        last = self.model.language_model.layers[-1]
        last.prune_rows = last.is_moe_layer and last.layer_idx not in layer_ids and last.self_attn._fused_qk_norm is not None and last.self_attn.attn.sliding_window_size < 0
        if last.prune_rows:
            object.__setattr__(last, "final_norm", self.model.language_model.norm)
            last.aux_rows_stored = bool(layer_ids) and not self.logits_processor.keep_last_hidden_states
    aux_hidden_projector = None
    def set_aux_hidden_projector(self, projector):
        self.aux_hidden_projector = projector
    def on_forward_pass_end(self):
        from sglang.srt.layers.muse_spark.muse_spark_ep_replicas import ep_replica_refresher
        ep_replica_refresher.on_forward_pass_end()

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_layers(self):
        return self.model.language_model.layers

    def get_attention_sliding_window_size(self) -> Optional[int]:
        if "sliding_attention" in self.config.layer_types:
            return self.config.sliding_window - 1
        return None

    def _copy_expert_stack(
        self, param: torch.Tensor, loaded_weight: torch.Tensor, name: str
    ) -> None:
        if param.shape == loaded_weight.shape:
            param.data.copy_(loaded_weight)
            return
        parallel = get_parallel()
        if loaded_weight.shape[0] == self.config.num_local_experts:
            local = loaded_weight.shape[0] // parallel.moe_ep_size
            start = parallel.moe_ep_rank * local
            loaded_weight = loaded_weight.narrow(0, start, local)
        if param.shape != loaded_weight.shape:
            raise RuntimeError(
                f"Expert weight shape mismatch for {name}: "
                f"parameter={tuple(param.shape)}, checkpoint={tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)

    @staticmethod
    def _load_int4_expert_tensor(
        param: torch.Tensor,
        param_name: str,
        loaded_weight: torch.Tensor,
        projection: str,
        suffix: str,
        expert_id: int,
    ) -> None:
        loader = getattr(param, "weight_loader", None)
        if loader is None:
            raise ValueError(f"Parameter '{param_name}' has no expert weight loader")

        if projection == "w13" and suffix != "g_idx":
            gate, up = loaded_weight.chunk(2, dim=-1)
            loader(param, gate, param_name, shard_id="w1", expert_id=expert_id)
            loader(param, up, param_name, shard_id="w3", expert_id=expert_id)
        else:
            loader(
                param,
                loaded_weight,
                param_name,
                shard_id="w1" if projection == "w13" else "w2",
                expert_id=expert_id,
            )

    def _load_packed_int4_expert(
        self,
        params: dict[str, torch.Tensor],
        name: str,
        loaded_weight: torch.Tensor,
    ) -> bool:
        """Load fused per-expert or native stacked GPTQ tensors."""
        import re

        suffix_pattern = r"(qweight|qzeros|scales|g_idx)"
        per_expert = re.match(
            rf"^(.*\.experts)\.(\d+)\."
            rf"(w13_weight|w2_weight|gate_up_proj)\.{suffix_pattern}$",
            name,
        )
        if per_expert is not None:
            prefix, expert_raw, checkpoint_projection, suffix = per_expert.groups()
            projection = (
                "w13"
                if checkpoint_projection in ("w13_weight", "gate_up_proj")
                else "w2"
            )
            param_name = f"{prefix}.{projection}_{suffix}"
            param = params.get(param_name)
            if param is None:
                raise ValueError(
                    f"Checkpoint weight '{name}' has no parameter '{param_name}'"
                )
            self._load_int4_expert_tensor(
                param,
                param_name,
                loaded_weight,
                projection,
                suffix,
                int(expert_raw),
            )
            return True

        stacked = re.match(
            rf"^(.*\.experts)\.(gate_up_proj|down_proj)\.{suffix_pattern}$",
            name,
        )
        if stacked is not None:
            prefix, checkpoint_projection, suffix = stacked.groups()
            projection = "w13" if checkpoint_projection == "gate_up_proj" else "w2"
        else:
            stacked = re.match(
                rf"^(.*\.experts)\.(w13|w2)_{suffix_pattern}$",
                name,
            )
            if stacked is None:
                return False
            prefix, projection, suffix = stacked.groups()
        param_name = f"{prefix}.{projection}_{suffix}"
        param = params.get(param_name)
        if param is None:
            raise ValueError(
                f"Checkpoint weight '{name}' has no parameter '{param_name}'"
            )
        if loaded_weight.shape[0] != self.config.num_local_experts:
            raise RuntimeError(
                f"Expert count mismatch for {name}: "
                f"checkpoint={loaded_weight.shape[0]}, "
                f"config={self.config.num_local_experts}"
            )
        for expert_id, expert_weight in enumerate(loaded_weight):
            self._load_int4_expert_tensor(
                param,
                param_name,
                expert_weight,
                projection,
                suffix,
                expert_id,
            )
        return True

    def _load_expert_projection(
        self,
        params: dict[str, torch.Tensor],
        name: str,
        loaded_weight: torch.Tensor,
    ) -> bool:
        import re

        match = re.match(
            r"^(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)$", name
        )
        if match is None:
            return False
        prefix, expert_raw, projection, suffix = match.groups()
        expert_id = int(expert_raw)
        if expert_id >= self.config.num_local_experts:
            return False
        is_down = projection == "down_proj"
        if self.int4_checkpoint:
            param_name = f"{prefix}.{'w2' if is_down else 'w13'}_{suffix}"
        elif suffix == "weight":
            param_name = f"{prefix}.{'down_proj' if is_down else 'gate_up_proj'}"
        else:
            return False
        param = params.get(param_name)
        if param is None:
            return False
        param.weight_loader(
            param,
            loaded_weight,
            param_name,
            shard_id=_EXPERT_SHARD_IDS[projection],
            expert_id=expert_id,
        )
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        params.update(
            {name: value for name, value in self.named_buffers() if name not in params}
        )
        stacked = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        stacked.append((".qkv_proj", ".gate_proj", "g"))

        skipped = 0
        for raw_name, loaded_weight in weights:
            name = raw_name
            if name.endswith((".self_attn.q_proj.weight", ".self_attn.k_proj.weight")):
                # For below, using padding logic will have this "original_",
                # and currently it only exists under CPU path. Thus no impacts on others paths.
                heads = (
                    getattr(
                        self.config,
                        "original_num_attention_heads",
                        self.config.num_attention_heads,
                    )
                    if name.endswith(".q_proj.weight")
                    else getattr(
                        self.config,
                        "original_total_num_kv_heads",
                        self.config.num_key_value_heads,
                    )
                )
                shape = loaded_weight.shape
                loaded_weight = (
                    loaded_weight.reshape(heads, 2, shape[0] // heads // 2, *shape[1:])
                    .transpose(1, 2)
                    .reshape(shape)
                    .contiguous()
                )
            if should_skip_weight_loading(name, self.config):
                skipped += 1
                continue
            if name.endswith(
                (".self_attn.q_scale", ".self_attn.k_scale", ".self_attn.v_scale")
            ):
                skipped += 1
                continue
            # Expert activation scales are only meaningful when the experts stay
            # packed: the FP4 quant method turns them into w13/w2_input_scale_quant
            # and g1_scale_c. A BF16 expert loop has no use for them.
            if name.endswith((".gate_up_proj_input_scale", ".down_proj_input_scale")):
                if not self.nvfp4_checkpoint:
                    skipped += 1
                    continue
            # Packed NVFP4 experts reuse the BF16 parameter names without an
            # expert weight loader.
            if not self.nvfp4_checkpoint and self._load_expert_projection(
                params, name, loaded_weight
            ):
                continue
            if self.int4_checkpoint and self._load_packed_int4_expert(
                params, name, loaded_weight
            ):
                continue
            handled = False
            original_name = name
            for param_pattern, weight_pattern, shard_id in stacked:
                if weight_pattern not in name:
                    continue
                candidate = name.replace(weight_pattern, param_pattern)
                param = params.get(candidate)
                if param is None:
                    continue
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight, shard_id)
                handled = True
                break
            if handled:
                continue
            name = original_name
            param = params.get(name)
            if param is None:
                raise ValueError(
                    f"Checkpoint weight '{raw_name}' is outside the Muse Spark text model"
                )
            if ".experts." in name and ".post_expert_norm." not in name:
                self._copy_expert_stack(param, loaded_weight, name)
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        self.post_load_weights()

    @torch.no_grad()
    def post_load_weights(self) -> None:
        for layer in self.model.language_model.layers:
            for residual in (
                layer.post_attention_residual_gate,
                layer.post_feedforward_residual_gate,
            ):
                if isinstance(residual, MuseSpark1xNormPreservingResidualConnection):
                    residual.precompute_coefficients()
        for module in self.modules():
            if isinstance(module, MuseSpark1xRMSNorm):
                module.precompute_effective_weight()
        two_stage_head_matmul = self.model.language_model._sp_two_stage_head_matmul
        if two_stage_head_matmul is not None:
            two_stage_head_matmul.adopt_pair_weights()
        # Must follow precompute_effective_weight: the finalize op binds the weight.
        for module in self.modules():
            if (
                isinstance(module, MuseSpark1xMoE)
                and not module.nvfp4_checkpoint
                and not self.int4_checkpoint
            ):
                module.experts.prepare_trtllm_weights(module.experts.post_expert_norm)


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
