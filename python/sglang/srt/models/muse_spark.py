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
import dataclasses
import functools
import itertools
import logging
import time
import zlib
from typing import Iterable, List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    gemm_ag_supported,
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
from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.layernorm.muse_spark_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.kernels.ops.moe.muse_spark_routing import (
    FusedMuseSparkRouting,
)
from sglang.srt.configs.muse_spark import (
    MuseSparkTextConfig,
    should_skip_weight_loading,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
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
from sglang.srt.layers.logits_processor import LogitsMetadata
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
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_forward, get_memory, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import get_device_capability, is_cuda
from sglang.kernels.ops.attention.muse_spark_qkv_prep import (
    prefer_qkv_prep_store,
    qkv_prep,
    qkv_rows_supported,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS as GEMM_AG_MAX_TOKENS,
    SMALL_PROJECTION_MAX_TOKENS,
    sliced_projection_arch,
)
from sglang.srt.layers.communication.muse_spark_gemm_ag import bf16_projection
from sglang.kernels.ops.moe.muse_spark_routing_jit import (
    cache_router_weight,
    fused_muse_spark_router_topk,
    router_eligible,
)
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.graph_utils import attention_input_scope
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_region_end,
    eager_region_gate,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_exec, get_flags, get_schedule, get_server_args


def _mc_output(x: torch.Tensor, width: int, group=None, allow_eager=False):
    """A multicast workspace view the next all-reduce can consume in place."""
    group = get_parallel().tp_group if group is None else group
    comm = getattr(group, "ca_comm", None)
    if not hasattr(comm, "borrow_mc_buffer") or _is_cpu or get_forward().sp_active:
        return None
    return comm.borrow_mc_buffer(x, width, allow_eager=allow_eager)

_is_cpu = is_cpu()
# Pull-plane capacity in BF16 rows per rank for FP32 reduce-scatter.
SP_FP32_REDUCE_SCATTER_ROWS = 4096

logger = logging.getLogger(__name__)

# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


class MuseSpark1xLogitsProcessor(OSSLogitsProcessor):
    """Public logits pipeline with the checkpoint-requested accumulator dtype."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.use_fp32_output = True

    def forward(
        self,
        input_ids,
        hidden_states,
        lm_head,
        logits_metadata,
        aux_hidden_states=None,
        hidden_states_before_norm=None,
        computed_rows=None,
    ):
        if computed_rows is not None:
            _check_rows_read(logits_metadata, aux_hidden_states, computed_rows)
        if (
            input_ids is not None
            and hidden_states.is_cuda
            and hidden_states_before_norm is None
            and isinstance(logits_metadata, ForwardBatch)
            and self.expected_aux_hidden_states is None
            and layernorm_sp.runs_sp(logits_metadata.forward_mode, input_ids.shape[0])
            and not (logits_metadata.capture_hidden_mode.is_last() and aux_hidden_states is not None)
            and not torch.cuda.is_current_stream_capturing()
            and (rows := _rows_read(logits_metadata, aux_hidden_states)) is not None
        ):
            md = LogitsMetadata.from_forward_batch(logits_metadata)
            group, shard = get_parallel().tp_group, hidden_states.shape[0]
            last = _device_rows(rows, hidden_states.device)
            owner, bs = torch.div(last, shard, rounding_mode="floor"), last.shape[0]
            local = hidden_states[torch.where(owner == group.rank_in_group, last - owner * shard, 0)]
            gathered = local.new_empty((group.world_size * bs, local.shape[1]))
            group.all_gather_into_tensor(gathered, local)
            hidden_states = gathered[owner * bs + torch.arange(bs, device=owner.device)]
            get_forward().set("sp_active", False)
            ones = torch.ones(bs, dtype=md.extend_seq_lens.dtype, device=last.device)
            md = dataclasses.replace(md, extend_seq_lens=ones, extend_seq_lens_cpu=[1] * bs, draft_extend_select_index=None)
            logits_metadata, input_ids = md, None
        return super().forward(
            input_ids,
            hidden_states,
            lm_head,
            logits_metadata,
            aux_hidden_states,
            hidden_states_before_norm,
        )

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


def _check_rows_read(batch: ForwardBatch, aux_hidden_states, computed_rows) -> None:
    """Raise unless every final-layer row LogitsProcessor.forward reads for this batch is in ``computed_rows``."""
    read = _rows_read(batch, aux_hidden_states)
    if read is None or not set(read) <= set(computed_rows):
        raise RuntimeError(
            f"logits would read final-layer rows {'all' if read is None else sorted(set(read) - set(computed_rows))}"
            f" that this forward did not compute ({len(computed_rows)} rows computed)"
        )


def _rows_read(batch: ForwardBatch, aux_hidden_states) -> Optional[List[int]]:
    """The final-layer rows LogitsProcessor.forward reads for this batch (each
    request's last, or its row selector's, through the selector's host copy), or
    None for all: derived from the logits metadata, branch by branch as the
    processor reads, independently of final_layer_readers."""
    md = LogitsMetadata.from_forward_batch(batch)
    mode, lens, sel = md.forward_mode, md.extend_seq_lens_cpu, md.draft_extend_select_index
    reads_all = (
        mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
        or not lens
        or md.extend_return_logprob
        or (batch.token_indices_to_pool is not None and md.is_prefill_only)
        or (batch.multi_item_delimiter_indices is not None and md.is_prefill_only)
        or (md.capture_hidden_mode.is_full() and aux_hidden_states is None)
        or (get_exec().features.aux_hidden_state_capture is not None)
        or (sel is not None and batch.logits_row_index_cpu is None)
    )
    if reads_all:
        return None
    return [end - 1 for end in itertools.accumulate(lens)] if sel is None else batch.logits_row_index_cpu


def _reader_plan(batch, rows):
    """How reader_attention computes ``rows``, or None: per attention part, in order, (part, metadata or None for
    the forward's, row count, one row a request) when the part's reader rows are its requests' last rows (one-row
    extends over each request's whole KV) or all of its rows (the part's own attention, as the full layer runs it)."""
    plan, start = [], 0
    for part, meta in batch.attention_parts or [(batch, None)]:
        own = part.extend_seq_lens_cpu or ()
        stop = start + (sum(own) if meta is None else len(part.input_ids))
        mine = [r - start for r in rows if start <= r < stop]
        last = mine == [end - 1 for end in itertools.accumulate(own)]
        if not (last or mine == list(range(stop - start))):
            return None
        plan.append((part, meta, len(mine), last))
        start = stop
    return plan if start == sum(batch.extend_seq_lens_cpu) and sum(p[2] for p in plan) == len(rows) else None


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
        self._split2_hi = None
        self._split2_lo = None
        self._split2_key = None

    _derived_weight_cache_error = "Restart to update weights."

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        self._split2_hi = hi.t().contiguous()
        self._split2_lo = lo.t().contiguous()
        self._split2_key = key

    def forward_split2(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._build_split2()
        x = hidden_states.to(torch.bfloat16)
        acc = torch.mm(x, self._split2_hi, out_dtype=torch.float32)
        acc += torch.mm(x, self._split2_lo, out_dtype=torch.float32)
        return acc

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
        self._cuda_qkv_prep = self.attn.muse_fused_qkv_prep = (
            self.head_dim == 64
            and not envs.SGLANG_FORCE_FUSED_OP_BACKEND.get()
            and is_cuda()
            and get_device_capability()[0] == 9
        )
        self._head_gather = None
        self._halo = None
        self._qkv_scatter = self._qkv_index = None

    def _uses_head_gather(self, forward_batch: ForwardBatch, num_tokens: int) -> bool:
        gather = self._head_gather
        return (
            gather is not None
            and not is_cp_active(forward_batch)
            and gather.applies(num_tokens)
        )

    def _qk_norm(self, qkv, positions, kv_store):
        cos_sin = None if positions is None else self.rotary_emb.cos_sin_cache
        if kv_store is not None and self._cuda_qkv_prep:
            k_cache, v_cache, cache_loc = kv_store
            shape = (-1, self.num_kv_heads, self.head_dim)
            buffers = (k_cache.view(shape), v_cache.view(shape), cache_loc)
            heads = (self.num_heads, self.num_kv_heads)
            if prefer_qkv_prep_store(qkv, buffers, *heads, positions, cos_sin):
                return qkv_prep(qkv, *heads, self.norm_eps, positions, cos_sin, buffers)
        return self._fused_qk_norm(qkv, positions, cos_sin, kv_store=kv_store)

    @eager_on_graph
    def _scatter_qkv(self, hidden_states):
        self._qkv_scatter.scatter(hidden_states, self._qkv_index)

    @eager_on_graph
    def _prefill_qk_attention(self, qkv, positions, output, pull_o_proj=False, pull_qkv=False):
        pulling = pull_o_proj and self._head_gather.pull(self.layer_idx)
        if pull_qkv:
            self._qkv_scatter.pull_next(self._qkv_index)
        self._attend(qkv, positions, output, get_forward_batch())
        if pulling:
            self._head_gather.wait()

    @eager_on_graph(capture_stub=lambda *args: None)
    def _halo_attention(self, hidden_states, positions, out):
        self._halo.run(self, hidden_states, positions, out, get_forward_batch(), get_attn_backend())

    def _attend(self, qkv, positions, output, batch, store_only=False):
        n = batch.global_num_token_non_padded_cpu
        if n == 0:
            if not store_only:
                output.zero_()
            return None
        with attention_input_scope(batch, output, n, n, {}):
            hierarchical = getattr(get_memory(), "enable_hierarchical_cache", False)
            store = self._fused_kv_store(batch)
            if store_only and store is None and not hierarchical:
                return None
            q, k = self._qk_norm(
                qkv[:n], positions[:n] if self.rotary_emb else None, store
            )
            head_shape = (n, self.num_kv_heads, self.head_dim)
            k = k.view(head_shape)
            v = qkv[:n].narrow(1, self.q_size + self.kv_size, self.kv_size)
            v = v.view(head_shape)
            if hierarchical and store is None:
                from sglang.srt.mem_cache.memory_pool import KVWriteLoc
                pool = get_token_to_kv_pool()
                pool.get_kv_buffer(self.layer_idx)
                backend = get_attn_backend()
                select = getattr(backend, "_select_backend", None)
                backend = select(batch.forward_mode) if select is not None else backend
                swa_loc = backend.forward_metadata.swa_out_cache_loc
                loc = KVWriteLoc.for_layer(batch, self.attn, swa_loc=swa_loc)
                pool.set_kv_buffer(
                    self.attn, loc, k, v, self.attn.k_scale, self.attn.v_scale
                )
            if store_only:
                return q
            save = store is None and not hierarchical
            result = get_attn_backend().forward(
                q, k, v, self.attn, batch, save_kv_cache=save
            )
            if result.data_ptr() != output.data_ptr():
                output[:n].copy_(result.view(n, -1))
        output[n:].zero_()

    def reader_attention(self, q, rows, batch, plan):
        """Attention of ``q[rows]`` part by part as ``plan`` (_reader_plan) says: each
        request's last query row over its whole KV, the backend's extend path for
        one-row extends, or every row of a part through that part's own metadata."""
        backend = get_attn_backend()
        select = getattr(backend, "_select_backend", None)
        backend = select(batch.forward_mode) if select is not None else backend
        metadata, out, at = backend.forward_metadata, [], 0
        q = q.view(torch.uint8)[rows].view(q.dtype) if q.element_size() == 1 else q[rows]
        try:
            for part, meta, n, last in plan:
                meta = metadata if meta is None else meta
                if last:
                    starts = torch.arange(n + 1, dtype=torch.int32, device=q.device)
                    meta = dataclasses.replace(meta, cu_seqlens_q=starts, max_seq_len_q=1)
                backend.forward_metadata = meta
                out.append(backend.forward_extend(q[at : at + n], None, None, self.attn, part, False).reshape(n, -1))
                at += n
            return out[0] if len(out) == 1 else torch.cat(out)
        finally:
            backend.forward_metadata = metadata

    def prefill_attention_eligible(self, forward_batch: ForwardBatch) -> bool:
        backend = get_attn_backend()
        return (
            isinstance(backend, FlashAttentionBackend)
            and backend.fa_impl_ver == 3
            and self.head_dim == 64
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and not is_cp_active(forward_batch)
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
        if isinstance(backend, FlashAttentionBackend):
            if pool.dtype != torch.float8_e4m3fn or self.head_dim != 64:
                return None
            buffers = backend.get_fused_kv_write_buffers(
                self.attn, forward_batch, allow_fp8=True
            )
            if buffers is None or not all(c.is_contiguous() for c in buffers[:2]):
                return None
            k_cache, v_cache, cache_loc = buffers
            heads = self.num_heads + 2 * self.num_kv_heads
            width = self.q_size * (2 if self.use_o_gate else 1) + 2 * self.kv_size
            if not qkv_rows_supported(cache_loc.numel(), heads, width):
                return None
            return k_cache.flatten(1), v_cache.flatten(1), cache_loc
        if not (
            isinstance(backend, TRTLLMHAAttnBackend)
            and backend.data_type in (torch.bfloat16, torch.float8_e4m3fn)
            and pool.dtype == backend.data_type
            and (pool.dtype == torch.bfloat16 or not backend.is_xqa_impl)
            and self.attn.k_scale is None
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
        cache_loc = backend._get_layer_cache_loc(self.attn, forward_batch)
        k_cache = pool.get_key_buffer(self.layer_idx)
        v_cache = pool.get_value_buffer(self.layer_idx)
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
        gate=None,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        lora = hasattr(type(self.qkv_proj), "set_lora_info") or hasattr(type(self.o_proj), "set_lora_info")
        if (
            self._halo is not None
            and not lora
            and gate is None
            and is_in_prefill_graph_scope()
            and self.prefill_attention_eligible(forward_batch)
            and get_attn_backend().page_size == 1
            and self._halo.applies(self, hidden_states.shape[0])
        ):
            out = hidden_states.new_empty((hidden_states.shape[0], self.hidden_size))
            self._halo_attention(hidden_states, positions, out)
            return out
        scatter, n = self._qkv_scatter, layernorm_sp.sp_num_tokens()
        scattered = scatter is not None and not lora and gate is None and not is_cp_active(forward_batch) and scatter.applies(n)
        if scattered:
            self._scatter_qkv(hidden_states)
            qkv = scatter.output(hidden_states.shape[0] * scatter.tp_size)[:n]
        else:
            qkv, _ = self.qkv_proj(hidden_states)
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        else:
            q, k, v = qkv.split(split_sizes, dim=-1)
            o_gate = None
        fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
        if (
            is_in_prefill_graph_scope()
            and qkv_rows_supported(
                qkv.shape[0], self.num_heads + 2 * self.num_kv_heads, qkv.stride(0)
            )
            and self.prefill_attention_eligible(forward_batch)
        ):
            if gate is not None:
                gate(qkv, positions)
            output = qkv.new_empty((qkv.shape[0], self.q_size))
            head_gather = not lora and self._uses_head_gather(forward_batch, qkv.shape[0])
            self._prefill_qk_attention(qkv, positions, output, head_gather, scattered)
            output = self._fused_o_norm_gate(output, o_gate)
            if head_gather and self._head_gather.ready:
                return self._head_gather.project(output, self.layer_idx)
            if lora:
                return self.o_proj(output)[0]
            out = _mc_output(output, self.hidden_size, self.o_proj.tp_group)
            return self.o_proj(output, output_tensor=out)[0]
        kv_store = (
            self._fused_kv_store(forward_batch)
            if self._fused_qk_norm is not None
            and (self.rotary_emb is None or fuse_rope)
            else None
        )
        if kv_store is not None and kv_store[2].numel() < qkv.shape[0]:
            kv_store = None
        if self._fused_qk_norm is not None:
            q, k = self._qk_norm(qkv, positions if fuse_rope else None, kv_store)
        if self.rotary_emb is not None and not fuse_rope:
            q, k = self.rotary_emb(positions, q, k)
        head_gather = (
            not lora
            and not is_in_prefill_graph_scope()
            and self._uses_head_gather(forward_batch, q.shape[0])
            and self._head_gather.pull(self.layer_idx)
        )
        if scattered and not is_in_prefill_graph_scope():
            scatter.pull_next(self._qkv_index)
        output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
        output = self._fused_o_norm_gate(output, o_gate)
        if head_gather:
            return self._head_gather.project(output, self.layer_idx)
        if lora:
            return self.o_proj(output)[0]
        extend = forward_batch.forward_mode.is_extend()
        out = _mc_output(output, self.hidden_size, self.o_proj.tp_group, extend)
        output, _ = self.o_proj(output, output_tensor=out)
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


class _ProjectedShard(NamedTuple):
    """An SP expert output the expert engine already projected (post_expert_proj) and reduce-scattered to this
    rank's rows: the MoE block returns it as it is, without _reduce_and_unpool."""

    shard: torch.Tensor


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
            and sliced_projection_arch()
        ):
            ca_comm = get_parallel().tp_group.ca_comm
            reserve_projection_workspace(
                ca_comm, max(self.expert_hidden_size, self.hidden_size)
            )
            if layernorm_sp.layernorm_sp_enabled() and hasattr(
                ca_comm, "reserve_pull_capacity"
            ):
                ca_comm.reserve_pull_capacity(
                    SP_FP32_REDUCE_SCATTER_ROWS * self.hidden_size * 2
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
        self.experts._router_gate = self.gate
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
        op.set_local_expert_mapping(getattr(self.experts, "logical_to_phys", None))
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
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            mc_extend=forward_batch is not None
            and forward_batch.forward_mode.is_extend(),
        )
        if isinstance(output, _ProjectedShard):
            return output.shard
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
                return gemm_ag(
                    comm,
                    output,
                    self.post_expert_proj.weight,
                    # Stock's small multicast projection transmits both signs of zero as -0.
                    signed_zero=output.shape[0] > SMALL_PROJECTION_MAX_TOKENS,
                )
            output = self._project(output, self.post_expert_proj.weight)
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
        mc_extend: bool = False,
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
        fused_input = hidden_states if use_split2 else router_input
        fused_router = (
            self.top_k == 8
            and router_eligible(fused_input, self.gate.weight)
            and (
                use_split2
                or (len(fused_input) <= 8 and fused_input.dtype == torch.float32)
            )
        )
        sp_active = getattr(get_forward(), "sp_active", False)
        id_map = getattr(self.experts, "logical_to_phys", None)
        prepare_early = (
            self.nvfp4_checkpoint
            # Measured to help up to 128 tokens (decode c<=128); untested above.
            and hidden_states.shape[0] <= 128
            and not sp_active
            and not getattr(self.experts, "use_marlin", False)
        )
        prepared_input = None
        use_side_stream = not _is_cpu and torch.cuda.is_available()
        norm_early = (
            use_side_stream
            and not sp_active
            and self.pre_expert_norm is not None
            and (
                not self.nvfp4_checkpoint or getattr(self.experts, "use_marlin", False)
            )
        )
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
                and sliced_projection_arch(hidden_states.device)
                and gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)
            ):
                expert_input = gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
            else:
                expert_input = self._project(hidden_states, self.pre_expert_proj.weight)
        if prepare_early:
            prepared_input = self.experts.prepare_input(
                expert_input, self.pre_expert_norm
            )
        elif norm_early:
            expert_input = self.pre_expert_norm(expert_input)
        with (
            torch.cuda.stream(side_stream)
            if use_side_stream
            else contextlib.nullcontext()
        ):
            router_logits = (
                self.gate.forward_split2(hidden_states)
                if use_split2 and not fused_router
                else None
                if fused_router
                else self.gate(router_input)
            )
            topk_scores, topk_ids, packed_topk_ids = (
                fused_muse_spark_router_topk(
                    fused_input,
                    self.gate.weight,
                    self.gate.e_score_correction_bias,
                    self.route_scale,
                    self.router_multiplier,
                    eps=self.route_eps,
                    id_map=id_map,
                )
                if fused_router
                else self._routing_op()(
                    None, router_logits, self.top_k, True, want_packed=True
                )
            )
        if use_side_stream:
            main_stream.wait_stream(side_stream)
        if use_side_stream and not torch.cuda.is_current_stream_capturing():
            cross_stream_tensors = (
                (router_logits, topk_scores, topk_ids)
                if getattr(get_forward(), "sp_active", False)
                else (topk_scores, topk_ids, packed_topk_ids)
            )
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
            if id_map is not None:
                logical = F.pad(id_map.argsort().int(), (0, 1), value=-1)
                capture_topk_ids = logical[capture_topk_ids]
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if getattr(get_forward(), "sp_active", False):
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits
            )
        out = self._expert_output(expert_input, ar_workspace, mc_extend)
        if self.nvfp4_checkpoint:
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                pre_expert_norm=None if norm_early else self.pre_expert_norm,
                prepared_input=prepared_input,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
                out=out,
            )
        else:
            if self.pre_expert_norm is not None and not norm_early:
                expert_input = self.pre_expert_norm(expert_input)
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
                out=out,
            )
        return output

    def _forward_sp_experts(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | _ProjectedShard:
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
            tp_group = get_parallel().tp_group
            rows = (topk_scores, topk_ids, expert_input)
            plane = getattr(self, "expert_plane", None)
            if plane and plane.applies(expert_input.shape[0] * tp_group.world_size):
                if self.layer_idx == plane.first_moe:
                    plane.flags.zero_()
                rows = rows[:2]
            else:
                plane = None
            if tp_group.world_size > 1:
                rows = tp_group.all_gatherv([t.contiguous() for t in rows])
            if plane:
                rows = (*rows, plane.expert_feed(expert_input, self.experts, self.layer_idx))
            scores, ids, gathered = rows
            comm = getattr(tp_group, "ca_comm", None)
            out = (
                comm.pull_plane_view(gathered.shape[0], self.expert_hidden_size)
                if hasattr(comm, "pull_plane_view") and self._experts_take_out()
                else None
            )
            try:
                if (plane and self.nvfp4_checkpoint and getattr(self.experts, "_nvfp4_swizzled", False)
                    and getattr(self.experts, "use_marlin", False) and not is_dp_attention_enabled()
                    and isinstance(self.post_expert_proj, nn.Linear) and self.post_expert_proj.bias is None
                    and sliced_projection_arch(gathered.device) and hasattr(comm, "return_panels")):
                    from sglang.kernels.ops.moe.nvfp4_swizzled import return_context
                    ctx = return_context(self.experts, gathered, ids, plane, comm, self.post_expert_proj.weight)
                    if ctx is not None:
                        projected = self.experts(gathered, scores, ids, self.experts.post_expert_norm, return_ctx=ctx)
                        return _ProjectedShard(projected)
                output = self.experts(
                    gathered, scores, ids, self.experts.post_expert_norm, out=out
                )
            finally:
                if plane:
                    plane.expert_done(self.experts)
            shard = output.new_empty((expert_input.shape[0], output.shape[-1]))
            tp_group.reduce_scatter_tensor(shard, output.contiguous())
            return shard
        dispatch_output = self.sp_dispatcher.dispatch(
            expert_input, StandardTopKOutput(topk_scores, topk_ids, router_logits)
        )
        combine_input = self.experts.forward_dispatched(
            dispatch_output, self.experts.post_expert_norm
        )
        return self.sp_dispatcher.combine(combine_input)

    def _project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if get_forward().sp_active and sliced_projection_arch(x.device):
            return bf16_projection(x, weight)
        return bf16_gemm_dispatch(x, weight, None)

    def _expert_output(self, expert_input, ar_workspace, allow_eager):
        if self.tp_size <= 1 or self.moe_tp_size != 1 or ar_workspace is not None:
            return None
        if self._experts_take_out():
            return _mc_output(expert_input, self.expert_hidden_size, None, allow_eager)
        return None

    def _experts_take_out(self) -> bool:
        experts = self.experts
        return (
            getattr(experts, "_nvfp4_swizzled", False)
            if self.nvfp4_checkpoint
            else isinstance(experts, MuseSpark1xBf16Experts)
            and experts.use_triton
            and not experts.use_trtllm
        )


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
        gate=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input."""
        if gate is not None:
            gate = functools.partial(gate, stream=stream)
        attn_output = self.self_attn(positions, attn_input, forward_batch, gate)
        return self.forward_tail(stream, attn_output, forward_batch)

    def forward_tail(self, stream, attn_output, forward_batch):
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
            use_cutlass = is_cuda() and get_device_capability()[0] == 10
            for layer in self.layers:
                linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
                if not layer.is_moe_layer:
                    linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
                for linear in linears:
                    linear._sp_use_cutlass = use_cutlass
                    linear._sp_use_symm_mem = False
            if not use_cutlass:
                get_flags().sp.min_tokens = GEMM_AG_MAX_TOKENS + 1
                comm = get_parallel().tp_group.ca_comm
                if getattr(comm, "custom_rs", False):
                    logger.info(
                        "SP reduce-scatter in FP32 over a %d MiB pull plane: up to %d rows",
                        comm.max_pull_size >> 20,
                        comm.max_pull_size // (2 * config.hidden_size),
                    )
                head_gather = layernorm_sp.OProjHeadGather(
                    [layer.self_attn.o_proj for layer in self.layers]
                )
                if head_gather.eligible:
                    for layer in self.layers:
                        layer.self_attn._head_gather = head_gather
                    swa = [
                        layer.self_attn
                        for layer in self.layers
                        if layer.self_attn.attn.sliding_window_size > 0
                    ]
                    halo = layernorm_sp.SlidingWindowHalo(swa, head_gather)
                    if halo.eligible:
                        for attn in swa:
                            attn._halo = halo
                    full = [x.self_attn for x in self.layers[:-1] if x.self_attn.attn.sliding_window_size <= 0]
                    scatter = layernorm_sp.QKVHeadScatter([a.qkv_proj for a in full])
                    if full and scatter.eligible:
                        self._qkv_scatter = scatter
                        for i, attn in enumerate(full):
                            attn._qkv_scatter, attn._qkv_index = scatter, i
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            if (
                moe_layers
                and get_exec().moe.moe_a2a_backend == "flashinfer"
                and not getattr(
                    get_parallel(), "enable_megamoe_for_layernorm_sp", False
                )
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
        self._final_rows = None
        self.rows_computed = None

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
        sp_active = layernorm_sp.runs_sp(
            forward_batch.forward_mode, hidden_states.shape[0]
        )
        get_forward().set("sp_active", sp_active)
        capture_aux = bool(
            self.layers_to_capture and forward_batch.capture_hidden_mode.need_capture()
        )
        if sp_active:
            hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        buf = forward_batch.aux_hidden_states_buffer
        out = (
            buf[: stream.shape[0]]
            if buf is not None and buf.shape[0] >= stream.shape[0]
            else None
        )
        aux_hidden_states = (
            AuxHiddenStatePacker(
                len(self.layers_to_capture), out=out, dtype=self.operator_dtype
            )
            if capture_aux
            else None
        )
        for layer_idx, layer in enumerate(self.layers):
            gate = self._final_layer_gate if layer_idx == len(self.layers) - 1 else None
            stream, attn_input = layer(positions, stream, attn_input, forward_batch, gate)
            if capture_aux and layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux_hidden_states.append(stream)
        norm_input = stream.to(self.operator_dtype)
        hidden_states = self.norm(norm_input).to(self.operator_dtype)
        if is_in_prefill_graph_scope():
            self._write_final_rows(hidden_states)
        if self.layers_to_capture:
            return hidden_states, (
                aux_hidden_states.finalize() if capture_aux else None
            )
        return hidden_states

    def final_layer_readers(self, batch: ForwardBatch) -> Optional[List[int]]:
        """The rows whose final-layer output this forward reads, or None for any."""
        lens, mode = batch.extend_seq_lens_cpu, batch.forward_mode
        if (
            mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
            or not lens
            or min(lens) <= 0
            or sum(lens) <= ROUTER_GEMM_MAX_TOKENS
            or len(self.layers) - 1 in self.layers_to_capture
            or (batch.capture_hidden_mode.is_full() and not self.layers_to_capture)
            or (
                batch.return_logprob
                and any(n > s for n, s in zip(lens, batch.extend_logprob_start_lens_cpu))
            )
            or batch.multi_item_delimiter_indices is not None
            or batch.token_indices_to_pool is not None
            or get_exec().features.aux_hidden_state_capture is not None
            or get_global_experts_capturer() is not None
            or is_dp_attention_enabled()
            or is_cp_active(batch)
            or _lora_wrapped(self.layers[-1])
        ):
            return None
        sel = batch.logits_row_index
        rows = [end - 1 for end in itertools.accumulate(lens)] if sel is None else batch.logits_row_index_cpu
        # The reduced layer runs max(16, 2**k) >= len(rows) rows eagerly; it pays only on forwards of at least twice
        # that (one H200, 225 reader rows: parity at 300 rows, 4.4 to 10.5 ms faster from 557 to 2,387 rows).
        if not rows or 2 * max(16, 1 << (len(rows) - 1).bit_length()) > sum(lens):
            return None
        return rows if _reader_plan(batch, rows) else None
    @eager_region_gate
    def _final_layer_gate(self, qkv, positions, stream):
        """At prefill-graph replay, before the final layer's attention: write K/V for every row, run the rest of the
        layer and the final norm on the reader rows only, and skip the captured layer (True)."""
        batch = get_forward_batch()
        sp = stream.shape[0] != qkv.shape[0]
        rows = self.final_layer_readers(batch)
        if rows is None:
            return False
        layer = self.layers[-1]
        q = layer.self_attn._attend(qkv, positions, qkv, batch, store_only=True)
        if q is None:
            return False
        with get_forward().scoped(sp_active=False):
            values = self._final_layer_rows(layer, qkv, q, stream, rows, sp, batch)
        self._final_rows = (rows, values, sp)
        return True

    def _final_layer_rows(self, layer, qkv, q, stream, rows, sp, batch):
        """The final layer after its K/V write, and the final norm, on ``rows`` through the small-batch path of a
        decode step, padded by repeating the last row to a power of two of at least 16, a verify batch size above
        the router's FP32 small-batch limit, as the full layer routes."""
        attn, num = layer.self_attn, len(rows)
        pad = [num - 1] * (max(16, 1 << (num - 1).bit_length()) - num)
        padded = rows + [rows[-1]] * len(pad)
        index = _device_rows(padded, qkv.device)
        out = attn.reader_attention(q, index[:num], batch, _reader_plan(batch, rows))
        out = out[_device_rows(list(range(num)) + pad, qkv.device)]
        o_gate = qkv.narrow(1, attn.q_size + 2 * attn.kv_size, attn.q_size)[index]
        out = attn.o_proj(attn._fused_o_norm_gate(out, o_gate if attn.use_o_gate else None))[0]
        if sp:
            group, shard = get_parallel().tp_group, stream.shape[0]
            local = stream[_device_rows([r % shard for r in padded], qkv.device)]
            gathered = local.new_empty((group.world_size, *local.shape))
            group.all_gather_into_tensor(gathered.view(-1, local.shape[1]), local)
            owner = _device_rows([r // shard for r in padded], qkv.device)
            stream = gathered[owner, torch.arange(len(padded), device=qkv.device)]
        else:
            stream = stream[index]
        stream = layer.forward_tail(stream, out, batch)[0].to(self.operator_dtype)
        return self.norm(stream).to(self.operator_dtype)[:num]

    @eager_region_end
    def _write_final_rows(self, hidden_states):
        pending, self._final_rows = self._final_rows, None
        if pending is None:
            return
        rows, values, sp = pending
        self.rows_computed = rows
        if sp:
            shard = hidden_states.shape[0]
            first = get_parallel().tp_group.rank_in_group * shard
            mine = [i for i, r in enumerate(rows) if first <= r < first + shard]
            if not mine:
                return
            rows, values = [rows[i] - first for i in mine], values[_device_rows(mine, values.device)]
        hidden_states.index_copy_(0, _device_rows(rows, values.device), values)


@functools.lru_cache(None)
def _lora_wrapped(layer) -> bool:
    """LoRA wraps a module of the layer: its segments span every row of a forward."""
    return any(hasattr(m, "set_lora_info") for m in getattr(layer, "modules", tuple)())


def _device_rows(rows: List[int], device) -> torch.Tensor:
    host = torch.tensor(rows, dtype=torch.int64, pin_memory=not _is_cpu)
    return host.to(device, non_blocking=True)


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
    small_forward_tokens = ROUTER_GEMM_MAX_TOKENS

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
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        num_tokens = (input_ids if input_ids is not None else input_embeds).shape[0]
        sequence_sharded = layernorm_sp.runs_sp(forward_batch.forward_mode, num_tokens)
        projected = False
        if aux_hidden_states is not None and sequence_sharded:
            # DFLASH consumes every prompt token in replicated token order.
            # Gather the taps before logits pruning applies full-token indices;
            # FULL capture also needs the entry-scatter padding removed.
            # Pack while sequence-sharded so the logits processor does not
            # duplicate the full replicated draft context with torch.cat.
            # Release the tap list before allocating the gathered output.
            aux_hidden_states = pack_aux_hidden_states(aux_hidden_states)
            draft = self._dflash_sp_draft
            if (
                draft is not None
                and self.logits_processor.expected_aux_hidden_states is None
                and not is_cp_active(forward_batch)
                and not is_dp_attention_enabled()
                and not getattr(forward_batch, "verify_rows", 0)
                and num_tokens > int(draft.config.hidden_size)
                and aux_hidden_states.shape[-1] == draft.fc.in_features
            ):
                aux_hidden_states = draft.project_target_hidden(aux_hidden_states, True)
                projected = True
            aux_hidden_states = layernorm_sp.sp_exit_gather(
                aux_hidden_states, num_tokens, True
            )
        # Omni prefill calls the language model with materialized embeddings and
        # ``input_ids=None``. The generic logits processor cannot infer the full
        # token count in that form, so close the SP region here using the
        # replicated embedding length before it indexes last-token positions.
        if input_ids is None and sequence_sharded:
            hidden_states = layernorm_sp.sp_exit_gather(
                hidden_states, num_tokens=num_tokens
            )
            get_forward().set("sp_active", False)
        computed, self.model.language_model.rows_computed = (
            self.model.language_model.rows_computed,
            None,
        )
        out = self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states,
            computed_rows=computed,
        )
        out.hidden_states_projected = projected
        return out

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
        self.model.language_model.layers_to_capture = sorted(set(layer_ids))
    _dflash_sp_draft = None

    def set_dflash_sp_projector(self, draft) -> None:
        ok = getattr(draft, "_context_fc_sharded", False) and draft.fc.in_features != int(draft.config.hidden_size)
        self.__dict__["_dflash_sp_draft"] = draft if ok else None

    def get_aux_hidden_states_width(self) -> int:
        return (
            len(self.model.language_model.layers_to_capture) * self.config.hidden_size
        )

    def prefill_body_output_rows(self, num_tokens: int) -> int:
        """Rows the transformer body returns for an extend of ``num_tokens``."""
        if not layernorm_sp.runs_sp(ForwardMode.EXTEND, num_tokens):
            return num_tokens
        return -(-num_tokens // get_parallel().tp_group.world_size)
    _replica_tokens_seen = -1
    _route_done = None

    @property
    def replica_refresh_tokens(self) -> int:
        """Exchange home experts once two full prefill chunks (--chunked-prefill-size,
        else --max-prefill-tokens) of extend rows have been counted."""
        schedule = get_schedule()
        chunk = schedule.chunked_prefill_size
        return chunk if chunk and chunk > 0 else schedule.max_prefill_tokens

    @staticmethod
    def _log_placement(kind, layers, t0, got):
        """One line a rank; the id maps' CRC must agree on every rank."""
        if layers:
            maps = torch.cat([m.logical_to_phys for m in layers]).cpu().numpy()
            logger.info(
                "Expert placement %s: %d layers, %d experts received, maps crc %08x, %.1f ms",
                kind, len(layers), got, zlib.crc32(maps.tobytes()), 1e3 * (time.perf_counter() - t0),
            )

    def _route_window(self, done, width=None, rows=(0, 0)):
        """Writes the route kernel's count cursor (nvfp4_swizzled.route_seen) on this stream: the rows counted so
        far (ROUTE_CLOSED: count nothing), the window rows, and this forward's counted rows (first, count)."""
        from sglang.kernels.ops.moe import nvfp4_swizzled as wide
        cursor = wide.route_seen(torch.device("cuda", torch.cuda.current_device()))
        if width is not None:
            cursor[1:2].fill_(width)
        last = self._route_done or (None,) * 3
        for at, v, old in zip((0, 2, 3), (done, *rows), last):
            if v != old:
                cursor[at : at + 1].fill_(v)
        self._route_done = (done, *rows)

    def prepare_for_forward(self, forward_batch: ForwardBatch) -> None:
        seen = self._replica_tokens_seen
        if (
            seen is None
            or get_parallel().attn_dp_enabled
            or not getattr(forward_batch, "rids", None)
        ):
            return
        from sglang.kernels.ops.moe import nvfp4_swizzled as wide
        chunk = self.replica_refresh_tokens
        if seen < 0:
            self._replica_layers = [
                m
                for m in self.modules()
                if getattr(m, "route_history", None) is not None
                and m.route_history.numel()
            ]
            for layer in self._replica_layers:
                layer.route_history.zero_()
            t0, homes = time.perf_counter(), self._replica_layers
            self._log_placement("reset", homes, t0, wide.place_experts(homes))
            if self._replica_layers:
                self._route_window(wide.ROUTE_CLOSED, 2 * chunk // wide._WINDOWS)
            seen = 0
        if seen >= 2 * chunk or not self._replica_layers:
            if self._replica_layers:
                self._route_window(wide.ROUTE_CLOSED, 0)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            got = wide.place_experts(self._replica_layers, chunk_tokens=chunk)
            self._log_placement("install", self._replica_layers, t0, got)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._replica_tokens_seen = None
            return
        mode = forward_batch.forward_mode
        extend = mode.is_extend() and not mode.is_target_verify() and not mode.is_mixed()
        first = forward_batch.verify_rows
        rows = len(forward_batch.input_ids) - first
        self._route_window(seen if extend else wide.ROUTE_CLOSED, rows=(first, rows) if extend else (0, 0))
        if extend:
            seen += rows
        self._replica_tokens_seen = seen

    def on_flush_cache(self):
        for layer in self.modules():
            if getattr(layer, "route_history", None) is not None:
                layer.route_history.zero_()
        if self._route_done is not None:
            self._route_window(2**31 - 1, 0)
        self._replica_tokens_seen = -1
        halo = next((x.self_attn._halo for x in self.get_layers() if getattr(x.self_attn, "_halo", None)), None)
        if halo is not None:
            halo.on_flush()
        scatter = getattr(self.model.language_model, "_qkv_scatter", None)
        if scatter is not None:
            scatter.on_flush()
        comm = getattr(get_parallel().tp_group, "ca_comm", None)
        if comm is not None and hasattr(comm, "_rs_seen"):
            comm._rs_seen.clear()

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

    def precompile_kernels_after_loading(self) -> None:
        """After the loader packed the experts, before the KV pool is sized: the MoE input
        plane for the native NVFP4 layers (the BF16 edge layers keep the gather)."""
        moe = [
            m
            for m in self.modules()
            if isinstance(m, MuseSpark1xMoE)
            and getattr(m.experts, "_nvfp4_swizzled", False)
        ]
        if not moe:
            return
        head_gather = self.model.language_model.layers[0].self_attn._head_gather
        on = head_gather is not None and head_gather.eligible
        on = on and head_gather.expert_plane(moe)
        for m in moe if on else []:
            m.expert_plane = head_gather
        rows, width = head_gather.xin.shape if on else (0, 0)
        logger.info(
            "expert arrival plane: %d layers, %d x %d, %d MiB a rank",
            len(moe) if on else 0,
            rows,
            width,
            rows * width >> 19,
        )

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
            elif isinstance(module, MuseSpark1xRouter):
                cache_router_weight(module.weight)
        head_gather = self.model.language_model.layers[0].self_attn._head_gather
        if head_gather is not None:
            schedule = get_schedule()
            chunk = schedule.chunked_prefill_size
            chunk = chunk if chunk and chunk > 0 else schedule.max_prefill_tokens
            chunk = min(chunk, get_server_args().cuda_graph_max_bs_prefill or chunk)
            head_gather.prepare(chunk)
            halo = self.model.language_model.layers[0].self_attn._halo
            if halo is not None:
                halo.prepare()
            scatter = getattr(self.model.language_model, "_qkv_scatter", None)
            if scatter is not None:
                scatter.prepare(chunk)
        if not _is_cpu and self.logits_processor.final_logit_softcapping:
            from sglang.kernels.ops.activation.softcap import prewarm_softcap
            prewarm_softcap(
                self.model.language_model.norm.weight.device,
                self.logits_processor.final_logit_softcapping,
            )
        # Must follow precompute_effective_weight: the finalize op binds the weight.
        for module in self.modules():
            if (
                isinstance(module, MuseSpark1xMoE)
                and not module.nvfp4_checkpoint
                and not self.int4_checkpoint
            ):
                module.experts.prepare_trtllm_weights(module.experts.post_expert_norm)
        if not _is_cpu:
            self._prewarm_startup_kernels()

    def _prewarm_startup_kernels(self) -> None:
        lm = self.model.language_model
        device = lm.norm.weight.device
        attn = lm.layers[0].self_attn
        embed = getattr(lm.embed_tokens, "_embed_local_shard", None)
        if embed is not None:
            for id_dtype in (torch.int64, torch.int32):
                ids = torch.zeros(2, dtype=id_dtype, device=device)
                embed(ids[:1])
                embed(ids[1:])
        if attn._fused_qk_norm is not None and attn.rotary_emb is not None:
            cos_sin = attn.rotary_emb.cos_sin_cache
            heads = attn.num_heads + attn.num_kv_heads
            width = (heads + attn.num_kv_heads) * attn.head_dim
            kv_width = attn.num_kv_heads * attn.head_dim
            for target in (1, 1024, 8192, 65536):
                rows = (target + heads - 1) // heads
                qkv = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
                pos = torch.zeros(rows, dtype=torch.int64, device=device)
                attn._fused_qk_norm(qkv, pos, cos_sin, kv_store=None)
                for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
                    kv = torch.zeros((2, kv_width), dtype=kv_dtype, device=device)
                    attn._fused_qk_norm(qkv, pos, cos_sin, kv_store=(kv, kv, pos))
        fast_logprobs = self.logits_processor.input_logprob_processor.enable_fast_input_logprobs
        if fast_logprobs:
            from sglang.srt.layers.logsumexp import prewarm_row_logsumexp
            prewarm_row_logsumexp(self.logits_processor.vocab_size, device)
        from sglang.kernels.ops.memory.small_copy import prewarm_small_copy
        prewarm_small_copy(device)
        logger.info("Prewarmed the graph input copy kernels%s", " and input-logprob kernels" if fast_logprobs else "")


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
