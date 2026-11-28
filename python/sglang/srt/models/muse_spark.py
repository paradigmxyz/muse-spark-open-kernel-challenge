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
import functools
import logging
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

import sglang.srt.layers.muse_spark.router_hilo as _rh
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS as _AG_MAX_TOKENS,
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
from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.layernorm.muse_spark_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.kernels.ops.moe.muse_spark_routing import (
    FusedMuseSparkRouting,
)
from sglang.kernels.spec import KernelBackend
from sglang.srt.configs.muse_spark import (
    MuseSparkTextConfig,
    should_skip_weight_loading,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation, get_global_expert_location_metadata
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication import muse_spark_two_half as two_half
from sglang.srt.layers.communication import nvls_all_reduce
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    RowShards,
    gemm_ag,
    gemm_ag_blocks_supported,
    gemm_ag_norm_residual,
    gemm_ag_rmsnorm,
    gemm_ag_rmsnorm_supported,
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
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod, bf16_gemm_dispatch
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import is_in_tc_piecewise_cuda_graph
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_full_prefill_graph, is_in_prefill_graph_scope
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_forward, get_memory, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import get_device_capability, is_cuda

_is_cpu = is_cpu()
_is_compiling = torch.compiler.is_compiling
_BF16 = torch.bfloat16

logger = logging.getLogger(__name__)

# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


def _expert_copies(placement: List[List[int]], num_local: int) -> List[int]:
    """Expert kernel table ``new_id | rank << 8 | slot << 11`` of a placement's redundant slots, by slot then new_id.

    ``placement[rank]`` lists the checkpoint experts in that EP rank's physical slots; the first ``num_local`` are its
    own experts (new ids ``rank * num_local + j``), slot ``k`` after them holds a copy. The prefill kernel takes at
    most one copy per expert, on a rank other than the expert's own.
    """
    if (per_rank := len(placement[0]) - num_local) > 4:
        raise ValueError(f"Muse Spark expert copies: the expert kernel holds at most 4 per EP rank, got {per_rank}")
    new_id = {e: n for n, e in enumerate(e for row in placement for e in row[:num_local])}
    copies = sorted((k, new_id[e], r) for r, row in enumerate(placement) for k, e in enumerate(row[num_local:]))
    if len({n for _, n, _ in copies}) < len(copies) or any(n // num_local == r for _, n, r in copies):
        raise ValueError("Muse Spark expert copies: at most one per expert, on another EP rank")
    return [n | r << 8 | k << 11 for k, n, r in copies]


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
    """Whether the FP32 router logits may use the bf16 hi + lo weight split.

    The split keeps ~16 mantissa bits of each FP32 weight, takes the bf16
    activations exactly and accumulates in FP32. Up to ROUTER_GEMM_MAX_TOKENS
    rows stock uses F.linear in FP32: one row is a true FP32 GEMV (24-bit
    weights) and keeps that path; 2+ rows run as TF32 (11-bit weights) unless
    float32 matmul precision is "highest", so the split is used only there.
    """
    if num_tokens < 1 or not _split_bf16_router_supported():
        return False
    if num_tokens <= ROUTER_GEMM_MAX_TOKENS:
        return num_tokens > 1 and torch.get_float32_matmul_precision() != "highest"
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
        self._split2_ptr = 0
        self._split2_ver = -1

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self._forward_hooks and not self._forward_pre_hooks and not _is_compiling():
            return self.forward(hidden_states)
        return super().__call__(hidden_states)

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        self._split2_hi = self._split2_lo = None
        self._split2_ptr = 0
        self._split2_ver = -1
        if (p := _rh.build(w)) is not None:
            self._split2_hi = p
            self._split2_key = key
            self._split2_ptr = w.data_ptr()
            self._split2_ver = w._version
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        self._split2_hi = hi.t().contiguous()
        self._split2_lo = lo.t().contiguous()
        self._split2_key = key

    def forward_split2(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w = self.weight
        x = hidden_states if hidden_states.dtype is _BF16 else hidden_states.to(_BF16)
        if (self._split2_lo is None and self._split2_hi is not None and w._version == self._split2_ver
            and w.data_ptr() == self._split2_ptr):
            return _rh.fwd(x, self._split2_hi)
        self._build_split2()
        if self._split2_lo is None:
            return _rh.fwd(x, self._split2_hi)
        acc = torch.mm(x, self._split2_hi, out_dtype=torch.float32)
        acc += torch.mm(x, self._split2_lo, out_dtype=torch.float32)
        return acc

    def forward_split2_into(self, hidden_states: torch.Tensor, out: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
        """forward_split2 of more than 256 bf16 rows into ``out`` (``scratch``: alike)."""
        self._build_split2()
        hi, lo = self._split2_hi, self._split2_lo
        if lo is None:
            hi, lo = hi[0][0].t(), hi[0][1].t()
        torch.mm(hidden_states, hi, out_dtype=torch.float32, out=out)
        out += torch.mm(hidden_states, lo, out_dtype=torch.float32, out=scratch)
        return out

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
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Unified pools interleave layers in each token row. Reuse the prefill
        # path, whose attention-backend cache writer supports these strides.
        if get_memory().enable_unified_memory:
            return None
        attn = self.attn
        if attn.k_scale is not None or attn.v_scale is not None or forward_batch.dcp_kv_mask is not None:
            return None
        mode = forward_batch.forward_mode
        is_verify = mode.is_target_verify()
        if not (mode.is_decode() or is_verify or (mode.is_extend() and not is_in_breakable_cuda_graph() and not is_in_tc_piecewise_cuda_graph() and not is_in_full_prefill_graph())):
            return None
        if not is_verify:
            real_num_tokens = getattr(forward_batch, "global_num_token_non_padded_cpu", None)
            if real_num_tokens is not None and 0 < real_num_tokens < num_tokens:
                return None
        if is_cp_active(forward_batch):
            return None
        backend = get_attn_backend()
        if isinstance(backend, HybridAttnBackend):
            backend = backend._select_backend(mode)
        pool = get_token_to_kv_pool()
        if isinstance(backend, FlashAttentionBackend):
            dtype = backend.kv_cache_dtype
            if not ((dtype == _BF16 or dtype == torch.float8_e4m3fn) and pool.dtype == dtype and not backend.kv_cache_is_mxfp8
                    and (dtype == _BF16 or (backend.kv_cache_dtype_str != "auto" and self.head_dim <= 256 and backend.fa_impl_ver != 4))
                    and not backend.use_mla and not attn.is_cross_attention and not backend.kv_index_translator.is_translating
                    and backend._kv_shard_pool is None and not backend.fa_skip_kv_cache and attn.tp_k_head_num == attn.tp_v_head_num):
                return None
            if (fm := getattr(backend, "forward_metadata", None)) is None:
                return None
            write_loc = KVWriteLoc.for_layer(forward_batch, attn, swa_loc=fm.swa_out_cache_loc)
            cache_loc = write_loc.swa_loc if backend.use_sliding_window_kv_pool and attn.sliding_window_size >= 0 else write_loc.loc
            if cache_loc is None or cache_loc.shape[0] < num_tokens:
                return None
            k_cache, v_cache = pool.get_kv_buffer(self.layer_idx)
            return self._kv_store_target(k_cache, v_cache, cache_loc, dtype)
        if not (
            isinstance(backend, TRTLLMHAAttnBackend)
            and backend.data_type in (torch.bfloat16, torch.float8_e4m3fn)
            and pool.dtype == backend.data_type
            and (pool.dtype == torch.bfloat16 or not backend.is_xqa_impl)
        ):
            return None
        cache_loc = backend._get_layer_cache_loc(self.attn, forward_batch)
        if cache_loc is None or cache_loc.shape[0] < num_tokens:
            return None
        k_cache = pool.get_key_buffer(self.layer_idx)
        v_cache = pool.get_value_buffer(self.layer_idx)
        return self._kv_store_target(k_cache, v_cache, cache_loc, backend.data_type)

    def _kv_store_target(self, k_cache, v_cache, cache_loc, dtype):
        """The fused store's (k_cache, v_cache, cache_loc) for contiguous [slots, kv heads, head_dim] caches of ``dtype``."""
        if not (k_cache.dtype == dtype and v_cache.dtype == dtype and k_cache.shape[1:] == (self.num_kv_heads, self.head_dim) and v_cache.shape == k_cache.shape and k_cache.is_contiguous() and v_cache.is_contiguous()):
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
        shards: Optional[RowShards] = None,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.qkv_proj(hidden_states)
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        else:
            q, k, v = qkv.split(split_sizes, dim=-1)
            o_gate = None
        fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None and positions.is_contiguous()
        kv_store = (
            self._fused_kv_store(forward_batch, hidden_states.shape[0])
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
        output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
        output = self._fused_o_norm_gate(output, o_gate)
        if (buf := nvls_all_reduce.buffer(output.shape[0], self.hidden_size)) is not None:
            self.o_proj(output, skip_all_reduce=True, output_tensor=buf)
            # Sequence-parallel rows: the attention boundary needs only this rank's rows of the sum.
            return nvls_all_reduce.all_reduce(buf) if shards is None else shards.reduce_scatter(buf)
        output, _ = self.o_proj(output)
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
        self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        output, _ = self.down_proj(self.act_fn(gate_up))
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
        # Static expert placement (--init-expert-location): EP rank r's physical slots hold
        # checkpoint experts placement[r]. Its first num_local_experts slots are its own experts,
        # order[new_id] = checkpoint expert id, folded into the router rows and the stacked NVFP4
        # experts when weights load, so top-k emits new ids (None: checkpoint order). Redundant
        # slots (--ep-num-redundant-experts) hold copies for the NVFP4 prefill kernel.
        order = placement = None
        if (metadata := get_global_expert_location_metadata()) is not None:
            placement = metadata.physical_to_logical_map_cpu[layer_idx].view(self.ep_size, -1).tolist()
            order = [e for row in placement for e in row[: self.num_local_experts]]
            if order == list(range(self.num_experts)):
                order = None
            elif not nvfp4_checkpoint or get_exec().moe.enable_eplb or sorted(order) != list(range(self.num_experts)):
                raise ValueError("Muse Spark supports a static expert placement whose first slots on each rank hold every expert once, for NVFP4 experts only")
        self.register_buffer("expert_order", None if order is None else torch.tensor(order), persistent=False)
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
            and torch.cuda.get_device_capability() in ((9, 0), (10, 3))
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
            from sglang.srt.layers.muse_spark.muse_spark_fp4_moe_stream import stream_experts_supported

            # Expert copies: the prefill kernel splits their tokens with the expert's own rank.
            ok = stream_experts_supported(hidden_size=self.expert_hidden_size, intermediate_size=self.intermediate_size,
                top_k=self.top_k, num_experts=self.num_experts, num_local_experts=self.num_local_experts,
                post_expert_norm=post_expert_norm)
            copies = _expert_copies(placement, self.num_local_experts) if ok and placement else []
            self.expert_copy_ids = [v & 255 for v in sorted(copies, key=lambda v: v >> 11) if v >> 8 & 7 == self.ep_rank]
            # Packed NVFP4: the FlashInfer TRT-LLM kernel runs the experts and we
            # finalize in torch so the post-expert norm lands before the top-k sum.
            self.experts = MuseSpark1xFp4Experts(
                copies=copies,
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
        shards: Optional[RowShards] = None,
    ) -> torch.Tensor:
        """``shards``: ``hidden_states`` holds this rank's rows; returns the unreduced expert output for the
        FFN boundary, except in the last layer (reduced and unpooled, every row)."""
        if (
            forward_batch is not None
            and is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
        ):
            return self._forward_dp_attention(hidden_states, forward_batch)
        return self._forward_tp(hidden_states, router_input, forward_batch, shards)

    def _forward_tp(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
        shards: Optional[RowShards] = None,
    ) -> torch.Tensor:
        ar_workspace = self.finalize_ar_workspace
        if getattr(self.experts, "use_triton", False):
            ar_workspace = None
        # All TP ranks must select the same reduction owner.
        use_marlin = getattr(self.experts, "use_marlin", False)
        stream_ar_ready = not use_marlin
        if use_marlin and ar_workspace is not None:
            from sglang.srt.layers.muse_spark.muse_spark_fp4_moe_stream import can_fuse_stream_ar
            stream_ar_ready = can_fuse_stream_ar(getattr(self.experts, "stream_state", None), hidden_states.shape[0], ar_workspace)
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
            and stream_ar_ready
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
            shards=shards,
        )
        if shards is not None and self.boundary_reduces(output):
            return output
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
            output = nvls_all_reduce.all_reduce(output) if nvls_all_reduce.owns(output) else tensor_model_parallel_all_reduce(output)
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
            if self._defers_unpool(comm, output):
                return output
            output = bf16_gemm_dispatch(output, self.post_expert_proj.weight, None)
        return output

    def boundary_reduces(self, output: torch.Tensor) -> bool:
        """Whether the FFN boundary can take the expert output unreduced (``gemm_ag_norm_residual(unreduced=True)``).

        Only an NVLS-bound output that has an unpooler qualifies: its reduce-scatter loads straight from every
        rank's buffer. Below ``nvls_all_reduce.SCATTER_MIN_BYTES`` the plain all-reduce is used.
        """
        if self.post_expert_proj is None or not nvls_all_reduce.owns(output):
            return False
        if output.nbytes < nvls_all_reduce.SCATTER_MIN_BYTES:
            return False
        return self._defers_unpool(get_parallel().tp_group.ca_comm, output)

    def _defers_unpool(self, comm, output: torch.Tensor) -> bool:
        """Whether the FFN boundary takes the reduced expert output and unpools it itself."""
        return (not getattr(get_forward(), "sp_active", False)
            and gemm_ag_blocks_supported(comm, output, self.post_expert_proj.weight)
            and self._defers_unpool_gather(comm, _AG_MAX_TOKENS))

    def _pre_expert_norm_weight(self) -> Optional[torch.Tensor]:
        if self.pre_expert_norm is None:
            return None
        weight = self.pre_expert_norm._get_effective_weight()
        if weight is None:
            return None
        cached = getattr(self, "_pre_expert_norm_weight_cache", (None, None))
        if cached[0] is not weight:
            bf16_w = weight if weight.dtype == torch.bfloat16 and weight.is_contiguous() else weight.to(torch.bfloat16).contiguous()
            cached = (weight, bf16_w)
            self._pre_expert_norm_weight_cache = cached
        return cached[1]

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
        shards: Optional[RowShards] = None,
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
        prepared_input = None
        use_side_stream = not _is_cpu and torch.cuda.is_available()
        main_stream = torch.cuda.current_stream() if use_side_stream else None
        side_stream = self._side_stream() if use_side_stream else None
        if use_side_stream:
            side_stream.wait_stream(main_stream)
        pre_expert_norm = self.pre_expert_norm
        use_marlin = getattr(self.experts, "use_marlin", False)
        # nn.Linear bypasses the bf16 GEMM dispatcher.
        if self.pre_expert_proj is None:
            expert_input = hidden_states
        elif shards is not None:
            # This rank's rows times the whole weight (the column slices' FLOPs), normed, then gathered.
            expert_input = bf16_gemm_dispatch(hidden_states, self.pre_expert_proj.weight, None)
            if use_marlin or not self.nvfp4_checkpoint:
                if pre_expert_norm.weight.dtype != torch.bfloat16:
                    from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

                    # The bf16 weight copy gemm_ag_rmsnorm uses on the column path.
                    expert_input = rmsnorm_fp32(expert_input, self._pre_expert_norm_weight(), pre_expert_norm.eps)
                else:
                    expert_input = pre_expert_norm(expert_input)
                pre_expert_norm = None
            expert_input = shards.gather(expert_input)
        elif _is_cpu:
            expert_input, _ = self.pre_expert_proj(hidden_states)
        else:
            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None
            if (self.tp_size in (4, 8) and not sp_active and not prepare_early and (use_marlin or not self.nvfp4_checkpoint)
                    and pre_expert_norm is not None
                    and gemm_ag_rmsnorm_supported(comm, hidden_states, self.pre_expert_proj.weight, tp_group=get_parallel().tp_group)):
                expert_input = gemm_ag_rmsnorm(comm, hidden_states, self.pre_expert_proj.weight, self._pre_expert_norm_weight(), pre_expert_norm.eps)
                pre_expert_norm = None
            elif (
                self.tp_size in (4, 8)
                and not sp_active
                and is_cuda() and hidden_states.device.type == "cuda"
                and get_device_capability(hidden_states.device) in ((9, 0), (10, 3))
                and gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)
            ):
                expert_input = gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
            else:
                expert_input = bf16_gemm_dispatch(
                    hidden_states, self.pre_expert_proj.weight, None
                )
        if prepare_early:
            prepared_input = self.experts.prepare_input(
                expert_input, self.pre_expert_norm
            )
        with (
            torch.cuda.stream(side_stream)
            if use_side_stream
            else contextlib.nullcontext()
        ):
            router_logits = (
                self.gate.forward_split2(hidden_states)
                if use_split2
                else self.gate(router_input)
            )
            routing_out = self._routing_op()(
                None, router_logits, self.top_k, True, want_packed=not use_marlin
            )
            if shards is not None:
                # Routing is per token: gather the top-k of this rank's rows, a fraction of their logits' bytes.
                routing_out = [shards.gather(t) for t in routing_out]
            if use_marlin:
                topk_scores, topk_ids = routing_out
                packed_topk_ids = None
            else:
                topk_scores, topk_ids, packed_topk_ids = routing_out
        if self.nvfp4_checkpoint and not sp_active and use_marlin and pre_expert_norm is not None:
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
            if self.expert_order is not None:
                # Report checkpoint expert ids, not the load-balancing relabeling.
                capture_topk_ids = self.expert_order[capture_topk_ids.long()].to(topk_ids.dtype)
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if getattr(get_forward(), "sp_active", False):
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
                out=nvls_all_reduce.buffer(*expert_input.shape)
                if ar_workspace is None and self.tp_size > 1 and self.moe_tp_size == 1
                else None,
            )
        else:
            if pre_expert_norm is not None:
                expert_input = pre_expert_norm(expert_input)
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
            )
        return output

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

    _parallel = _ffn_bkw = None

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
        forward_batch: ForwardBatch,
        shards: Optional[RowShards] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input."""
        attn_output = self.self_attn(positions, attn_input, forward_batch, shards)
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
            ffn_output = self.mlp(ffn_input, router_input, forward_batch, shards)
        else:
            ffn_output = self.mlp(ffn_input)
        # A TP-sliced branch means the unpooler gather was deferred to the FFN boundary.
        if ffn_output.shape[-1] != stream.shape[-1]:
            if (parallel := self._parallel) is None:
                parallel = self._parallel = get_parallel()
            if (bkw := self._ffn_bkw) is None:
                bkw = self._ffn_bkw = self._fused_ffn_boundary.jit_kernel_kwargs()
            comm = parallel.tp_group.ca_comm
            if ffn_output.shape[0] > _AG_MAX_TOKENS:
                # Prefill-sized M arrives un-projected: the unpooler GEMM was deferred too. With shards it is
                # unreduced only if the MoE left it so: the same test on the same tensor (not every expert backend
                # writes into the symmetric buffer).
                unreduced = shards is not None and self.mlp.boundary_reduces(ffn_output)
                next_attn_input, stream = gemm_ag_norm_residual(
                    comm, ffn_output, self.mlp.post_expert_proj.weight, stream, shards=shards, unreduced=unreduced, **bkw
                )
                return stream, next_attn_input
            next_attn_input, stream = all_gather_norm_residual(
                comm,
                ffn_output,
                stream,
                **bkw,
            )
            return stream, next_attn_input
        if shards is not None:
            ffn_output = shards.take(ffn_output)  # reduced and unpooled (the last layer): every row
        if self._fused_ffn_boundary is None:
            return self.post_feedforward_residual_gate(
                stream, self.post_feedforward_layernorm(ffn_output)
            ), None
        next_attn_input, stream, _ = self._fused_ffn_boundary(
            stream, ffn_output, branch_dtype=self.operator_dtype
        )
        if shards is not None:
            next_attn_input = shards.gather(next_attn_input)
        return stream, next_attn_input

    def self_attn_input_norm(self, stream: torch.Tensor) -> torch.Tensor:
        return self.input_layernorm(stream).to(self.operator_dtype)


def _linear_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """F.linear into ``out``: bf16_gemm_dispatch's kernel while the fast CUDA linear is on (required by the region)."""
    return torch.mm(x, weight.t(), out=out)


def _fast_linear_on() -> bool:
    from sglang.srt.layers.quantization import unquant

    return bool(unquant._init_fast_cuda_linear()) and not unquant._bi_ops._batch_invariant_MODE


def _jit_dispatched(op, *args) -> bool:
    """Whether ``op(*args)`` dispatches to its JIT kernel."""
    return (get_fused_op_backend() is None and not op.is_torch_compile and not op._forward_hooks
            and not op._forward_pre_hooks and op.backend_eligible(KernelBackend.JIT, *args))


class _TwoHalfStages:
    """muse_spark_two_half.run_layer's stages: MuseSpark1xDecoderLayer.forward's calls with row shards, cut only at
    row-block edges. Every write is a view of one arena reserved before the vote; one buffer set serves every layer."""

    def __init__(self, layer, shards, stream: torch.Tensor, arena: List[torch.Tensor]):
        num_tokens, own = shards.num_tokens, stream.shape[0]
        attn, mlp, bf16, f32 = layer.self_attn, layer.mlp, torch.bfloat16, torch.float32
        h, expert_h, top_k = mlp.hidden_size, mlp.expert_hidden_size, mlp.top_k
        qkv_width = attn.q_size * (2 if attn.use_o_gate else 1) + 2 * attn.kv_size
        specs = [("qkv", (num_tokens, qkv_width), bf16), ("q", (num_tokens, attn.q_size), bf16),
                 ("k", (num_tokens, attn.kv_size), bf16), ("attn_core", (num_tokens, attn.q_size), bf16),
                 ("attn_rows", (own, h), bf16), ("ffn_rows", (own, h), bf16), ("local", (own, h), bf16),
                 ("pooled_raw", (own, expert_h), bf16), ("pooled", (own, expert_h), bf16),
                 ("expert_input", (num_tokens, expert_h), bf16), ("logits", (own, mlp.num_experts), f32),
                 ("logits_lo", (own, mlp.num_experts), f32), ("scores_own", (own, top_k), f32),
                 ("ids_own", (own, top_k), torch.int32), ("scores", (num_tokens, top_k), f32),
                 ("ids", (num_tokens, top_k), torch.int32), ("stream_mid", stream.shape, stream.dtype),
                 ("new_stream", stream.shape, stream.dtype)]
        specs += [(f"reduced{i}", (p.stop - p.start, expert_h), bf16) for i, (_, _, p) in enumerate(shards.blocks)]
        sizes = [-(-dtype.itemsize * shape[0] * shape[1] // 256) * 256 for _, shape, dtype in specs]
        if arena[0] is None or arena[0].numel() < sum(sizes):
            arena[0] = torch.empty(sum(sizes), dtype=torch.uint8, device=stream.device)
        self.arena, offset = arena[0], 0
        for (name, shape, dtype), size in zip(specs, sizes):
            nbytes = dtype.itemsize * shape[0] * shape[1]
            setattr(self, name, arena[0][offset:offset + nbytes].view(dtype).view(shape))
            offset += size
        self.reduced = [getattr(self, f"reduced{i}") for i in range(len(shards.blocks))]
        self.shards, self.layer_args = shards, {}
        self.attn_buf = nvls_all_reduce.buffer(num_tokens, h)
        self.expert_out = nvls_all_reduce.buffer(num_tokens, expert_h)

    def prepare(self, layer, positions: torch.Tensor) -> bool:
        """Before the vote: resolve this layer's per-call arguments once and whether every kernel the stages call for it
        is the one its decoder layer calls (False: the layer stays on the one-call-per-op path)."""
        attn, mlp, rope = layer.self_attn, layer.mlp, layer.self_attn.rotary_emb
        norm, gate, routing = mlp.pre_expert_norm, attn._fused_o_norm_gate, mlp._routing_op()
        mlp.gate._build_split2()
        attn_kw = layer._fused_attn_boundary.jit_kernel_kwargs(layer.operator_dtype)
        norm_weight = mlp._pre_expert_norm_weight() if norm.weight.dtype != torch.bfloat16 else None
        self.layer_args[layer] = (attn_kw, layer._fused_ffn_boundary.jit_kernel_kwargs(), norm_weight)
        own = self.pooled.shape[0]
        same_widths = (attn.qkv_proj.weight.shape[0], attn.q_size, attn.kv_size, mlp.num_experts, mlp.top_k) == (
            self.qkv.shape[1], self.q.shape[1], self.k.shape[1], self.logits.shape[1], self.ids.shape[1])
        return (same_widths and attn.attn.use_prefill_attention_wrapper and attn.attn.qk_head_dim == attn.attn.v_head_dim
                and attn.use_o_gate and attn._fused_qk_norm is not None
                and attn._fused_qk_norm._forward_cuda_fast(self.qkv, None if rope is None else positions,
                                                           None if rope is None else rope.cos_sin_cache, None,
                                                           (self.q, self.k)) is not None
                and _jit_dispatched(gate, self.attn_core, self.qkv[:, -attn.q_size:])
                and _jit_dispatched(routing, None, self.logits, mlp.top_k, True) and routing.sol_topk_out is None
                and (norm_weight is not None or norm.forward_into(self.pooled_raw, self.pooled.data_ptr(), own)))

    def bind(self, layer, positions: torch.Tensor, stream: torch.Tensor) -> None:
        self.positions, self.stream = positions, stream
        self.mlp, self.attn = layer.mlp, layer.self_attn
        self.attn_kw, self.ffn_kw, self.norm_weight = self.layer_args[layer]

    def attention_input(self, half) -> None:
        _linear_into(self.attn_buf[half.rows], self.attn.qkv_proj.weight, self.qkv[half.rows])

    def attention(self) -> None:
        """MuseSpark1xAttention.forward from the QK norm (NVRTC kernel) to the attention output, every row."""
        attn, rope = self.attn, self.attn.rotary_emb
        attn._fused_qk_norm._forward_cuda_fast(self.qkv, None if rope is None else self.positions,
                                               None if rope is None else rope.cos_sin_cache, None, (self.q, self.k))
        radix, v = attn.attn, self.qkv[:, attn.q_size + attn.kv_size:attn.q_size + 2 * attn.kv_size]
        radix._eager_attention.run_eager(self.q, self.k.view(-1, radix.tp_k_head_num, radix.qk_head_dim),
                                         v.view(-1, radix.tp_v_head_num, radix.v_head_dim), self.attn_core)

    def attention_output(self, half) -> None:
        """o-norm-gate and o_proj of the half's rows; the gated rows go to ``q`` (read only by the attention)."""
        attn, rows = self.attn, half.rows
        gate = self.qkv[rows, attn.q_size + 2 * attn.kv_size:]
        attn._fused_o_norm_gate._forward_jit(self.attn_core[rows], gate, out=self.q[rows])
        attn.o_proj(self.q[rows], skip_all_reduce=True, output_tensor=self.attn_buf[rows])

    def reduce_attention(self, half) -> None:
        for i in half.blocks:
            rows, _, part = self.shards.blocks[i]
            nvls_all_reduce.reduce_scatter(self.attn_buf[rows], self.attn_rows[part], beside_other_work=True)

    def attention_boundary(self, half) -> None:
        from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual
        from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

        o, norm = half.own, self.mlp.pre_expert_norm
        fused_norm_residual(self.attn_rows[o], self.stream[o], **self.attn_kw, want_router=False, pre_norm_bf16=False,
                            output=self.ffn_rows[o], new_stream_out=self.stream_mid[o])
        _linear_into(self.ffn_rows[o], self.mlp.pre_expert_proj.weight, self.pooled_raw[o])
        if self.norm_weight is not None:
            rmsnorm_fp32(self.pooled_raw[o], self.norm_weight, norm.eps, out=self.pooled[o])
        else:
            norm.forward_into(self.pooled_raw[o], self.pooled[o].data_ptr(), o.stop - o.start)  # full shard tested in prepare()

    def gather_expert_input(self, half) -> None:
        for i in half.blocks:
            self.shards.gather(self.pooled, self.expert_input, i)

    def route(self) -> None:
        """Router, routing and top-k gathers (on PyNCCL, as in the captured graphs)."""
        self.mlp.gate.forward_split2_into(self.ffn_rows, self.logits, self.logits_lo)
        self.mlp._routing_op().forward_jit(None, self.logits, self.mlp.top_k, True, out=(self.scores_own, self.ids_own))
        with get_parallel().tp_group.pynccl_comm.change_state(enable=True):
            self.shards.gather(self.scores_own, self.scores)
            self.shards.gather(self.ids_own, self.ids)

    def experts(self) -> None:
        self.mlp.experts(self.expert_input, self.scores, self.ids, self.mlp.experts.post_expert_norm,
                         pre_expert_norm=None, prepared_input=None, packed_topk_ids=None,
                         ar_workspace=None, out=self.expert_out)

    def ffn_reduce(self, i: int) -> None:
        nvls_all_reduce.reduce_scatter(self.expert_out[self.shards.blocks[i][0]], self.reduced[i], beside_other_work=True)

    def ffn_unpool(self, i: int) -> None:
        """The unpool GEMM into ``attn_rows`` (free after the attention boundary), then the FFN boundary."""
        from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual

        part = self.shards.blocks[i][2]
        _linear_into(self.reduced[i], self.mlp.post_expert_proj.weight, self.attn_rows[part])
        fused_norm_residual(self.attn_rows[part], self.stream_mid[part], **self.ffn_kw, output=self.local[part],
                            new_stream_out=self.new_stream[part])

    def ffn_gather(self, i: int) -> None:
        self.shards.gather(self.local, self.attn_buf, i)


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
                or torch.cuda.get_device_capability()[0] not in (9, 10)
            ):
                logger.warning(
                    "Finalize AR fusion unavailable: requires Hopper/Blackwell TP4/EP4 or TP8/EP8 "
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
            for layer in self.layers:
                linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
                if not layer.is_moe_layer:
                    linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
                for linear in linears:
                    linear._sp_use_cutlass = True
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            if moe_layers and not getattr(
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
        if (shards := self._row_shards(stream.shape[0])) is not None:
            stream = shards.take(stream)
        aux_hidden_states = []
        ranges, check = self._two_half_plan(positions, attn_input.shape[0], stream, shards, forward_batch)
        same, end = True, 0
        for layer_idx, layer in enumerate(self.layers):
            if layer_idx in ranges:  # layers [layer_idx, end) as one two-half region (cut after captured layers)
                end = ranges[layer_idx]
                if check:
                    stream, attn_input, ok = self._two_half_check(positions, stream, attn_input, shards, layer_idx, end)
                    same &= ok
                else:
                    stream, attn_input = self._two_half(positions, stream, attn_input, shards, layer_idx, end)
            elif layer_idx >= end:
                stream, attn_input = layer(positions, stream, attn_input, forward_batch, shards)
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux_hidden_states.append(stream.to(self.operator_dtype))
                if shards is not None:
                    aux_hidden_states[-1] = shards.gather(aux_hidden_states[-1])
        if check:
            self._two_half_agree(shards.num_tokens, ranges, same)
        norm_input = stream.to(self.operator_dtype)
        hidden_states = self.norm(norm_input).to(self.operator_dtype)
        if shards is not None:
            hidden_states = shards.gather(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _two_half_plan(self, positions, num_tokens: int, stream: torch.Tensor, shards: Optional[RowShards], forward_batch):
        """(ranges {first: end} run as two-half regions, whether this warm-up decides the chunk size). The conditions
        before the vote are chunk size, runner state, config and earlier agreed decisions, so every rank reaches the
        vote of a chunk size at the same point; every rank-local input (row shards, layer eligibility, the preflight)
        is a vote input. Assumed equal on every rank, not voted: config, layer count and layers_to_capture."""
        if (not two_half.validated_rows(num_tokens) or not is_in_breakable_cuda_graph()
                or not is_in_prefill_graph_scope() or not forward_batch.forward_mode.is_extend()
                or forward_batch.forward_mode.is_target_verify()
                or getattr(get_forward(), "sp_active", False) or get_global_experts_capturer() is not None
                or self.__dict__.get("_two_half_off")):
            return {}, False
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph as bcg

        decided = self.__dict__.setdefault("_two_half_ranges", {})
        key = (num_tokens, tuple(self.layers_to_capture))
        if key in decided or bcg._current_capture_var.get() is not None:
            return decided.get(key, {}), False
        # First warm-up of this chunk size: a local preflight, then ONE go / no-go agreed before any region collective.
        try:
            own = num_tokens // get_parallel().tp_size
            shardable = shards is not None and positions.is_contiguous() and two_half.split_halves(shards) is not None
            eligible = [int(shardable and self._two_half_layer(layer, own)) for layer in self.layers]
            if any(eligible):
                eligible = self._two_half_preflight(positions, stream, shards, eligible)
            ok = 1
        except Exception:
            logger.exception("two-half prefill preflight failed; prefill layers run one call per op")
            with contextlib.suppress(Exception):  # drain every stream before freeing
                torch.cuda.synchronize()
            eligible, ok = [0] * len(self.layers), 0
        flags = torch.tensor([ok] + eligible, dtype=torch.int32)
        torch.distributed.all_reduce(flags, torch.distributed.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
        ranges, first = {}, None
        for i, layer_ok in enumerate(flags.tolist()[1:] if flags[0] else []):
            if layer_ok:
                first = i if first is None else first
                if i in self.layers_to_capture:
                    ranges[first], first = i + 1, None
            elif first is not None:
                ranges[first], first = i, None
        if first is not None:
            ranges[first] = len(self.layers)
        if not ranges:
            decided[key] = {}
            self._two_half_release(num_tokens)
        return ranges, bool(ranges)

    @staticmethod
    def _two_half_layer(layer, own: int) -> bool:
        mlp, tp = layer.mlp, get_parallel().tp_group
        experts = getattr(mlp, "experts", None)
        qkv_proj = layer.self_attn.qkv_proj
        return (layer.is_moe_layer and layer.operator_dtype == torch.bfloat16 and mlp.nvfp4_checkpoint
                and _fast_linear_on() and isinstance(qkv_proj.quant_method, UnquantizedLinearMethod)
                and qkv_proj.bias is None and getattr(getattr(tp, "pynccl_comm", None), "comm", None) is not None
                and getattr(tp, "pymscclpp_comm", None) is None
                and getattr(experts, "use_marlin", False)
                and getattr(experts, "stream_state", None) is not None and mlp.moe_tp_size == 1
                and mlp.pre_expert_proj is not None
                and mlp.router_in_fp32 and mlp.gate.weight.dtype == torch.float32 and _use_split_bf16_router(own)
                and own > 256
                and all(getattr(b, "jit_selected", lambda: False)() for b in (layer._fused_attn_boundary,
                                                                              layer._fused_ffn_boundary)))

    def _two_half_preflight(self, positions, stream: torch.Tensor, shards: RowShards, eligible: List[int]) -> List[int]:
        """What can fail on one rank alone, before any collective: the stage buffers (one arena, sized by the first and
        largest chunk; a chunk size decided again keeps its stages), each layer's kernel paths (_TwoHalfStages.prepare),
        the streams, the experts' static-grid launch on zero rows. Returns the layers that passed."""
        from sglang.srt.layers.muse_spark import muse_spark_fp4_moe_stream_kernel as fp4_kernel

        layer = self.layers[eligible.index(1)]
        arena = self.__dict__.setdefault("_two_half_arena", [None])
        stages = self.__dict__.setdefault("_two_half_stages", {}).get(shards.num_tokens)
        stages = stages or _TwoHalfStages(layer, shards, stream, arena)
        eligible = [int(ok and stages.prepare(layer, positions)) for ok, layer in zip(eligible, self.layers)]
        two_half.warm(stream.device)
        x = stages.expert_input.zero_()
        ids = torch.arange(x.shape[0] * layer.mlp.top_k, device=x.device, dtype=torch.int32)
        ids = (ids % layer.mlp.num_experts).view(x.shape[0], layer.mlp.top_k)
        # First GEMM on each region stream (cuBLAS workspaces); the experts' static grid.
        with torch.cuda.stream(two_half.collective_streams(x.device)[2]):
            layer.mlp.gate.forward_split2_into(stages.ffn_rows, stages.logits, stages.logits_lo)
        with fp4_kernel.static_grid(), two_half.on_compute_stream(x.device):
            _linear_into(stages.ffn_rows, layer.mlp.pre_expert_proj.weight, stages.pooled_raw)
            layer.mlp.experts(x, torch.zeros(ids.shape, device=x.device), ids, None, out=torch.empty_like(x))
        self._two_half_stages[shards.num_tokens] = stages
        # The self-check's buffers: between the vote and the end of the self-check only today's layers allocate.
        own = stages.new_stream
        self._two_half_scratch = dict(saved=torch.empty_like(stages.attn_buf), stream=torch.empty_like(own),
                                      next=torch.empty_like(own, dtype=torch.bfloat16),
                                      region_next=torch.empty_like(own, dtype=torch.bfloat16),
                                      diff=torch.empty(own.shape, dtype=torch.bool, device=own.device),
                                      differs=torch.empty((), dtype=torch.bool, device=own.device))
        torch.cuda.synchronize()  # an asynchronous fault of these launches shows here, before the vote
        return eligible

    def _two_half_check(self, positions, stream, attn_input, shards, first: int, end: int):
        """Warm-up self-check: today's layers [first, end), then the region from the same input; returns the region's
        outputs and whether they are bitwise today's on this rank's rows. Once region work began nothing recovers: an
        exception propagates (a code bug raises on every rank; a rank-local fault hangs, as in today's warm-up)."""
        forward_batch, scratch = get_forward_batch(), self._two_half_scratch
        scratch["saved"].copy_(attn_input)
        serial, next_input = stream, attn_input
        for layer in self.layers[first:end]:
            serial, next_input = layer(positions, serial, next_input, forward_batch, shards)
        scratch["stream"].copy_(serial)
        for _, own, part in shards.blocks:
            scratch["next"][part].copy_(next_input[own])
        attn_input.copy_(scratch["saved"])
        stream, attn_input = self._two_half(positions, stream, attn_input, shards, first, end)
        for _, own, part in shards.blocks:
            scratch["region_next"][part].copy_(attn_input[own])
        # Bit patterns (equal NaNs of uninitialised warm-up memory compare equal), into the reserved scratch. Local and
        # collective-free: a failure here (e.g. the reduction's own scratch) is a mismatch, agreed in the second vote.
        diff, differs = scratch["diff"], scratch["differs"]
        try:
            torch.ne(stream.view(torch.int32), scratch["stream"].view(torch.int32), out=diff)
            same = not torch.any(diff, out=differs).item()
            torch.ne(scratch["region_next"].view(torch.int16), scratch["next"].view(torch.int16), out=diff)
            same = same and not torch.any(diff, out=differs).item()
        except Exception:
            logger.exception("two-half prefill self-check comparison failed")
            same = False
        return stream, attn_input, same

    def _two_half_agree(self, num_tokens: int, ranges: dict, same: bool) -> None:
        """The self-check's go / no-go, agreed over the TP group: a mismatch on any rank turns the regions off."""
        flag = torch.tensor([int(same)], dtype=torch.int32)
        torch.distributed.all_reduce(flag, torch.distributed.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
        self._two_half_ranges[(num_tokens, tuple(self.layers_to_capture))] = ranges if flag.item() else {}
        self._two_half_scratch = None
        if flag.item():
            logger.info("two-half prefill region on at %d rows: layers %s", num_tokens, ranges)
        else:
            logger.warning("two-half prefill region differs from the one-call-per-op layers at %d rows; turned off",
                           num_tokens)
            self._two_half_off = True
            self._two_half_release(num_tokens)

    def _two_half_release(self, num_tokens: int) -> None:
        """Drop a rejected size's check buffers, its stages unless an enabled decision at that size keeps them."""
        stages = self.__dict__.get("_two_half_stages", {})
        if not any(ranges for (rows, _), ranges in self._two_half_ranges.items() if rows == num_tokens):
            stages.pop(num_tokens, None)
        self._two_half_scratch = None
        if self.__dict__.get("_two_half_arena"):
            self._two_half_arena[0] = max((s.arena for s in stages.values()), key=torch.numel, default=None)

    @eager_on_graph(capture_stub=lambda self, positions, stream, attn_input, shards, first, end: (
        self._two_half_stages[shards.num_tokens].new_stream, self._two_half_stages[shards.num_tokens].attn_buf))
    def _two_half(self, positions, stream, attn_input, shards, first: int, end: int):
        """Layers [first, end) as one eager break, two halves per layer; nothing waits for the GPU (static grid) or
        allocates (stage buffers, banked events). A capture records only the break."""
        from sglang.srt.layers.muse_spark import muse_spark_fp4_moe_stream_kernel as fp4_kernel

        stages = self._two_half_stages[shards.num_tokens]
        halves = two_half.split_halves(shards)
        if attn_input.data_ptr() != stages.attn_buf.data_ptr():
            stages.attn_buf.copy_(attn_input)
        with fp4_kernel.static_grid(), two_half.on_compute_stream(stream.device):
            ready = [None] * len(halves)
            for layer in self.layers[first:end]:
                stages.bind(layer, positions, stream)
                ready = two_half.run_layer(stages, halves, ready)
                stream = stages.new_stream
            two_half.join(stream.device, ready)
        return stream, stages.attn_buf

    def _row_shards(self, num_tokens: int) -> Optional[RowShards]:
        """Sequence-parallel rows (``RowShards``) for a batch whose attention and expert outputs are both
        NVLS-reduced and whose every FFN boundary but the last unpools them, else None. Each layer decides at run
        time whether its expert output is reduce-scattered (``boundary_reduces``) or all-reduced first."""
        h = self.config.hidden_size
        if (num_tokens % get_parallel().tp_size or not all(layer.is_moe_layer for layer in self.layers)
                or nvls_all_reduce.buffer(num_tokens, h) is None
                or (out := nvls_all_reduce.buffer(num_tokens, self.layers[0].mlp.expert_hidden_size)) is None
                or not all(layer.mlp.boundary_reduces(out) for layer in self.layers[:-1])):
            return None
        return RowShards(get_parallel().tp_group.ca_comm, num_tokens, h)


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
            aux_hidden_states = layernorm_sp.sp_exit_gather(
                aux_hidden_states, num_tokens=num_tokens
            )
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

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_layers(self):
        return self.model.language_model.layers

    def get_attention_sliding_window_size(self) -> Optional[int]:
        if "sliding_attention" in self.config.layer_types:
            return self.config.sliding_window - 1
        return None

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        config = getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(num_layers=config.num_hidden_layers, num_logical_experts=config.num_local_experts)

    def _copy_expert_stack(
        self, param: torch.Tensor, loaded_weight: torch.Tensor, name: str, order: Optional[List[int]] = None, copies=()
    ) -> None:
        """Copy this rank's experts out of a stacked ``[num_experts, ...]`` tensor.

        Without ``order`` the rank owns a contiguous block of checkpoint ids. With
        ``order`` (``order[new_id] = checkpoint id``) its local slot ``j`` holds
        checkpoint expert ``order[start + j]``, then the copies of new ids ``copies``.
        """
        if order is None and param.shape == loaded_weight.shape:
            param.data.copy_(loaded_weight)
            return
        parallel = get_parallel()
        if loaded_weight.shape[0] == self.config.num_local_experts:
            local = loaded_weight.shape[0] // parallel.moe_ep_size
            start = parallel.moe_ep_rank * local
            if order is None and not copies:
                loaded_weight = loaded_weight.narrow(0, start, local)
            elif param.shape == (local + len(copies), *loaded_weight.shape[1:]):
                order = order or list(range(loaded_weight.shape[0]))
                # Per-expert views keep this dtype-agnostic (FP8 scales included).
                for slot, expert in enumerate(order[start : start + local] + [order[g] for g in copies]):
                    param.data[slot].copy_(loaded_weight[expert])
                return
        if order is not None or param.shape != loaded_weight.shape:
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
        # MoE module name -> order[new_id] = checkpoint expert id, for relabeled layers.
        orders = {name: module.expert_order.tolist() for name, module in self.named_modules()
            if isinstance(module, MuseSpark1xMoE) and module.expert_order is not None}
        relabeled = set()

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
                moe_name = name.rpartition(".experts.")[0]
                copies = getattr(self.get_submodule(moe_name), "expert_copy_ids", ())
                self._copy_expert_stack(param, loaded_weight, name, orders.get(moe_name), copies)
                relabeled.add((moe_name, "experts"))
            else:
                moe_name = name.rpartition(".gate.")[0]
                if moe_name in orders:
                    # Router rows and bias in the new order: top-k emits new ids.
                    loaded_weight = loaded_weight[orders[moe_name]]
                    relabeled.add((moe_name, name.rpartition(".")[2]))
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        for moe_name in orders:
            # A half-applied relabeling would silently route tokens to wrong experts.
            if not {(moe_name, "weight"), (moe_name, "experts")} <= relabeled:
                raise RuntimeError(f"Expert map for {moe_name} did not reach both its router and experts")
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
