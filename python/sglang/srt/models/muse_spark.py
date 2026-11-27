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
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_verify_store import(
    fp8_cast_flavour_verify, qk_norm_rope_verify_store
)
from sglang.kernels.ops.gemm.hopper_bf16_lt_gemm import LtConfig,LtGemm,LtRule
from sglang.kernels.ops.moe.muse_spark_routing_verify import fused_muse_spark_routing_split2_verify
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    HOPPER_POOLER_MAX_TOKENS,
    HOPPER_UNPOOLER_MAX_TOKENS,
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
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication import muse_spark_gemm_ag
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    gemm_ag,
    gemm_local,
    reserve_hopper_projection_workspace,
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
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode,ForwardBatch,ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import get_prefill_raw_num_tokens,is_in_full_prefill_graph
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec,get_forward,get_memory,get_parallel,get_spec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.kernels.ops.moe.muse_spark_l2_prefetch_verify import(
    l2_prefetch_verify,l2_prefetch_verify_eligible,verify_attn,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.layers.muse_spark.muse_spark_hopper_prefill import(
    MuseSparkHopperPrefill,prepare_o_stream,hopper_prefill_layer_supported
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc,MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import get_device_capability, is_cuda

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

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


_VERIFY_POOLER_LT_RULES=(
    LtRule(8 ,16 ,(LtConfig(66 ,10 ,8 ,2 ,0 ,1 ,35 ,0 ,4 ),)),
    LtRule(16 ,40 ,(LtConfig(66 ,13 ,8 ,2 ,0 ,1 ,35 ,0 ,4 ),)),
    LtRule(72 ,136 ,(LtConfig(66 ,17 ,12 ,2 ,0 ,0 ,35 ,0 ,4 ),)),
)
_VERIFY_UNPOOLER_LT_RULES=(
    LtRule(8 ,16 ,(LtConfig(66 ,393 ,8 ,2 ,0 ,1 ,35 ,0 ,4 ),)),LtRule(16 ,40 ,(LtConfig(66 ,13 ,4 ,2 ,0 ,1 ,35 ,0 ,4 ),))
)
_VERIFY_UNPOOLER_FULL_LT_RULES=(
    LtRule(137 ,168 ,(LtConfig(66 ,400 ,1 ,0 ,0 ,3 ,35 ,0 ,5 ),)),
    LtRule(168 ,200 ,(LtConfig(66 ,33 ,1 ,0 ,0 ,3 ,35 ,0 ,5 ),)),
    LtRule(200 ,232 ,(LtConfig(66 ,403 ,1 ,0 ,0 ,3 ,35 ,0 ,5 ),)),
)
_VERIFY_ROUTER_TF32_RULES=(LtRule(2 ,ROUTER_GEMM_MAX_TOKENS+1 ,(LtConfig(21 ,15 ,32 ,2 ,0 ,0 ,12 ,0 ,0 ),)),)
_VERIFY_ROUTER_LT_RULES=_VERIFY_POOLER_LT_RULES[1 :]


_verify_lt_supported=_split_bf16_router_supported


def _verify_lt_gemm(owner:nn.Module,attr:str,rules,out_dtype:torch.dtype,cls=LtGemm)->LtGemm:
  gemm=getattr(owner,attr,None)
  if gemm is None:
    gemm=cls(rules,out_dtype)
    setattr(owner,attr,gemm)
  return gemm


_VERIFY_UNPOOL_PREFETCH_CTAS=32
_VERIFY_UNPOOL_PREFETCH_MIN_TOKENS=16
_VERIFY_UNPOOL_PREFETCH_PREFIX_BYTES=2 <<20

_VERIFY_O_PREFETCH_BYTES=2 <<20
_VERIFY_O_PREFETCH_CTAS=32
_VERIFY_O_PREFETCH_MAX_TOKENS=48


def _split2_add(both:torch.Tensor)->torch.Tensor:
  num_experts=both.shape[1 ]//2
  return both[:,:num_experts]+both[:,num_experts:]


def _verify_rank_slice(comm,weight:torch.Tensor)->torch.Tensor:
  n_local=weight.shape[0 ]//comm.world_size
  return weight[comm.rank*n_local:(comm.rank+1 )*n_local]


STOCK_TP_SLICE_MIN_T=1024


def _stock_dense(x:torch.Tensor,weight:torch.Tensor)->torch.Tensor:
    """bf16_gemm_dispatch(x, weight, None) on rows every TP rank holds: from STOCK_TP_SLICE_MIN_T rows each rank
    runs it on its T / world rows, then one all-gather (as the Hopper prefill layer's _dense)."""
    group,T=get_parallel().tp_group,x.shape[0 ]
    n=group.world_size
    if(
        n==1
        or T<STOCK_TP_SLICE_MIN_T
        or T%n
        or getattr(get_forward(), "sp_active",False)
        or not envs.SGLANG_MUSE_SPARK_STOCK_TP_SLICE.get()
    ):
      return bf16_gemm_dispatch(x,weight,None)
    m=T//n
    out=x.new_empty((T,weight.shape[0 ]))
    group.all_gather_into_tensor(out,bf16_gemm_dispatch(x[group.rank_in_group*m:][:m],weight,None))
    return out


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
        self._split2_hilo=None
        self._split2_key = None

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        self._split2_hilo=torch.cat((hi,lo),dim=0 ).contiguous()
        self._split2_key = key

    def forward_split2(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._build_split2()
        x = hidden_states.to(torch.bfloat16)
        return _split2_add(torch.mm(x,self._split2_hilo.t(),out_dtype=torch.float32))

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

    def _verify_fp8_kv_store(
        self,forward_batch:ForwardBatch,qkv:torch.Tensor
    )->Optional[Tuple[torch.Tensor,torch.Tensor,torch.Tensor]]:
      if get_memory().enable_unified_memory:
        return None
      backend=get_attn_backend()
      pool=get_token_to_kv_pool()
      if not(
          qkv.is_cuda
          and qkv.dtype==torch.bfloat16
          and self._verify_fa3_eligible(backend,forward_batch)
          and backend.kv_cache_dtype == torch.float8_e4m3fn
          and backend.kv_cache_dtype_str!= "auto"
          and backend._kv_shard_pool is None
          and self.head_dim<=256
          and forward_batch.dcp_kv_mask is None
          and(
              forward_batch.forward_mode.is_decode()
              or forward_batch.forward_mode.is_target_verify()
          )
          and fp8_cast_flavour_verify(qkv.device) is not None
      ):
        return None
      layer_id=self.attn.layer_id
      if not backend.use_sliding_window_kv_pool:
        if type(pool)is not MHATokenToKVPool:
          return None
        sub_pool,pool_layer_id,is_swa_layer=pool,layer_id,False
      else:
        if type(pool)is not SWAKVPool or layer_id not in pool.layers_mapping:
          return None
        pool_layer_id,is_swa_layer=pool.layers_mapping[layer_id]
        sub_pool=pool.swa_kv_pool if is_swa_layer else pool.full_kv_pool
        if type(sub_pool)is not MHATokenToKVPool:
          return None
      if not(
          sub_pool.dtype == torch.float8_e4m3fn
          and sub_pool.store_dtype==torch.uint8
          and not sub_pool.is_quantized_kv_cache
          and not sub_pool.use_hnd
          and sub_pool.kv_cache_layout== "nhd"
      ):
        return None
      k_cache=sub_pool.k_buffer[pool_layer_id-sub_pool.start_layer]
      v_cache=sub_pool.v_buffer[pool_layer_id-sub_pool.start_layer]
      if k_cache.shape[1 :]!=(self.attn.tp_k_head_num,self.head_dim)or(
          v_cache.shape[1 :]!=(self.attn.tp_v_head_num,self.attn.v_head_dim)
      ):
        return None
      loc=KVWriteLoc.for_layer(forward_batch,self.attn).loc
      if loc is None:
        return None
      if is_swa_layer:
        swa_loc=backend.forward_metadata.swa_out_cache_loc
        if swa_loc is None or swa_loc.shape[0 ]<loc.shape[0 ]:
          return None
        loc=swa_loc[:loc.shape[0 ]]
      if loc.shape[0 ]!=qkv.shape[0 ]:
        return None
      return(k_cache.view(k_cache.shape[0 ],-1 ),v_cache.view(v_cache.shape[0 ],-1 ),loc)

    def _verify_fa3_eligible(self,backend,forward_batch:ForwardBatch)->bool:
      return(
          type(backend)is FlashAttentionBackend
          and backend.fa_impl_ver==3
          and not backend.use_mla
          and not backend.fa_skip_kv_cache
          and not backend.kv_cache_is_mxfp8
          and not backend.kv_index_translator.is_translating
          and self.attn.k_scale is None
          and self.attn.v_scale is None
          and not self.attn.is_cross_attention
          and not is_cp_active(forward_batch)
      )

    def _verify_fa3_schedule_begin(self,forward_batch:ForwardBatch):
      if not forward_batch.forward_mode.is_target_verify():
        return None
      backend=get_attn_backend()
      layer=self.attn
      if not(
          self._verify_fa3_eligible(backend,forward_batch)
          and backend.local_attn_builder is None
          and backend.topk<=1
          and layer.attn_type==AttentionType.DECODER
      ):
        return None
      metadata=backend.forward_metadata
      if metadata is None or metadata.swa_spec_metadata is not None or metadata.image_token_ranges is not None:
        return None
      is_swa_layer=layer.sliding_window_size is not None and layer.sliding_window_size>-1
      window_size=(layer.sliding_window_size,0 )if is_swa_layer else(-1 ,-1 )
      page_table=metadata.page_table
      if is_swa_layer and backend.use_sliding_window_kv_pool:
        page_table=metadata.swa_page_table
        if page_table is None:
          return None
      if getattr(self, "verify_schedule_stream",None)is None:
        self.verify_schedule_stream=torch.cuda.Stream()
      return backend,metadata,window_size,None,self.verify_schedule_stream,page_table,backend.num_splits

    def _verify_o_prefetch_weight(self,num_tokens:int)->Optional[torch.Tensor]:
      if num_tokens>_VERIFY_O_PREFETCH_MAX_TOKENS:
        return None
      flat=self.o_proj.weight.view(-1 )
      prefix=flat[:_VERIFY_O_PREFETCH_BYTES//flat.element_size()]
      return prefix if l2_prefetch_verify_eligible(prefix)else None

    def _verify_fa3_attention(self,q:torch.Tensor,forward_batch:ForwardBatch,plan)->Tuple[torch.Tensor,bool]:
      backend,metadata,window_size,scheduler_metadata,_,page_table,num_splits=plan
      layer=self.attn
      o_prefix=self._verify_o_prefetch_weight(q.shape[0 ])
      if o_prefix is not None:
        plan[4 ].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(plan[4 ]):
          l2_prefetch_verify(o_prefix,_VERIFY_O_PREFETCH_CTAS)
      q,_,_,_,_=backend.prepare_paged_mha_query(
          q,None,None,layer,logical_batch_size=forward_batch.batch_size,kv_head_num=layer.tp_k_head_num,
          is_prefill=True,
      )
      key_cache,value_cache=backend.get_paged_mha_kv_cache(layer)
      attn_output=forward_batch._attn_output
      out=attn_output.view(-1 ,layer.tp_q_head_num,layer.v_head_dim)if attn_output is not None else None
      q=q.contiguous().view(-1 ,layer.tp_q_head_num,layer.head_dim)
      batch=metadata.cu_seqlens_q.shape[0 ]-1
      if(
          (batch>1 or window_size[0 ]>=0 )and metadata.max_seq_len_q<=8 and layer.tp_q_head_num==16
          and layer.logit_cap == 0 and key_cache.dtype == torch.float8_e4m3fn
          and all(c.shape[1 :]==(1 ,2 ,64 )and c.is_contiguous()for c in(key_cache,value_cache))
      ):
        num_splits=max(1 ,torch.cuda.get_device_properties(q.device).multi_processor_count//batch)
        if out is None or out.shape!=q.shape or not out.is_contiguous():
          out=torch.empty_like(q,dtype=torch.bfloat16)
        verify_attn(
            q,key_cache,value_cache,page_table,metadata.cache_seqlens_int32,metadata.cu_seqlens_q,out,
            q.new_empty((num_splits,*q.shape),dtype=torch.float32),
            q.new_empty((num_splits,*q.shape[:2 ]),dtype=torch.float32),layer.scaling,window_size[0 ],
        )
      else:
        out=flash_attn_with_kvcache(
            q=q,k_cache=key_cache,v_cache=value_cache,page_table=page_table,
            cache_seqlens=metadata.cache_seqlens_int32,cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k_new=metadata.cu_seqlens_k,max_seqlen_q=metadata.max_seq_len_q,
            softmax_scale=layer.scaling,causal=True,window_size=window_size,softcap=layer.logit_cap,
            scheduler_metadata=scheduler_metadata,num_splits=num_splits,out=out,ver=backend.fa_impl_ver,
        )
      return out.view(-1 ,layer.tp_q_head_num*layer.v_head_dim),o_prefix is not None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        pre_o:bool=False,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        verify_fa3=self._verify_fa3_schedule_begin(forward_batch)
        qkv, _ = self.qkv_proj(hidden_states)
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        else:
            q, k, v = qkv.split(split_sizes, dim=-1)
            o_gate = None
        fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
        kv_store = (
            self._fused_kv_store(forward_batch)
            if self._fused_qk_norm is not None
            and (self.rotary_emb is None or fuse_rope)
            else None
        )
        verify_store=(
            self._verify_fp8_kv_store(forward_batch, qkv)
            if kv_store is None and self._fused_qk_norm is not None
            else None
        )
        if verify_store is not None:
          q,k=qk_norm_rope_verify_store(
              self._fused_qk_norm,qkv,positions if fuse_rope else None,
              self.rotary_emb.cos_sin_cache if fuse_rope else None,verify_store,
          )
          kv_store=verify_store
        elif fuse_rope:
            q, k = self._fused_qk_norm(
                qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store
            )
        elif self._fused_qk_norm is not None:
            q, k = self._fused_qk_norm(qkv, kv_store=kv_store)
        if self.rotary_emb is not None and not fuse_rope:
            q, k = self.rotary_emb(positions, q, k)
        o_prefetched=False
        if verify_store is not None and verify_fa3 is not None:
          output,o_prefetched=self._verify_fa3_attention(q,forward_batch,verify_fa3)
        else:
          output=self.attn(q,k,v,forward_batch,save_kv_cache=kv_store is None)
        if pre_o:  # attention output and o-gate of every row; the caller runs the rest
          return output,o_gate
        output = self._fused_o_norm_gate(output, o_gate)
        if o_prefetched:
          torch.cuda.current_stream().wait_stream(verify_fa3[4 ])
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
            and torch.cuda.get_device_capability() == (10, 3)
        ):
            ca_comm = get_parallel().tp_group.ca_comm
            reserve_projection_workspace(
                ca_comm, max(self.expert_hidden_size, self.hidden_size)
            )
        elif(
            self.pre_expert_proj is not None
            and self.tp_size in(4 ,8 )
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()==(9 ,0 )
        ):
          reserve_hopper_projection_workspace(
              get_parallel().tp_group.ca_comm,
              pooler_n=self.expert_hidden_size,
              unpooler_n=self.hidden_size,
              dflash_fc_n=(
                  self.hidden_size
                  if SpeculativeAlgorithm.from_string(
                      get_spec().speculative_algorithm
                  ).is_dflash()
                  else 0
              ),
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
        if getattr(self.experts, "hopper",None)is not None:
          ar_workspace=None
        verify_gemms=forward_batch is not None and forward_batch.forward_mode.is_target_verify()
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            verify_gemms=verify_gemms,
        )
        return self._reduce_and_unpool(
            output,already_reduced=ar_workspace is not None,verify_gemms=verify_gemms
        )

    def _reduce_and_unpool(
        self,
        output:torch.Tensor,
        *,
        already_reduced:bool=False,
        verify_gemms:bool=False,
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
                comm,
                output,
                self.post_expert_proj.weight,
                hopper_max_tokens=HOPPER_UNPOOLER_MAX_TOKENS,
            ):
                if verify_gemms:
                  self._verify_join_unpool_prefetch(output)
                # Returns this rank's [M, H / world] slice; the FFN boundary gathers it.
                if self._defers_unpool_gather(comm, output.shape[0]):
                    if verify_gemms:
                      return self._verify_unpooler_local(comm,output)
                    return gemm_local(comm, output, self.post_expert_proj.weight)
                if verify_gemms:
                  return self._verify_slice_gemm_ag(
                      comm,
                      output,
                      self.post_expert_proj.weight,
                      "_verify_unpooler_lt",
                      _VERIFY_UNPOOLER_LT_RULES,
                  )
                return gemm_ag(comm, output, self.post_expert_proj.weight)
            if verify_gemms:
              return self._verify_unpooler_full(output)
            output=_stock_dense(output,self.post_expert_proj.weight)
        return output

    def _verify_unpooler_full(self,output:torch.Tensor)->torch.Tensor:
      weight=self.post_expert_proj.weight
      x=output.contiguous()
      lt=_verify_lt_gemm(self, "_verify_unpooler_full_lt",_VERIFY_UNPOOLER_FULL_LT_RULES,torch.bfloat16)
      if _verify_lt_supported()and lt.applies(x,weight):
        return lt(x,weight)
      return bf16_gemm_dispatch(output,weight,None)

    def _verify_unpooler_local(self,comm,output:torch.Tensor)->torch.Tensor:
      weight=self.post_expert_proj.weight
      w_slice=_verify_rank_slice(comm,weight)
      x=output.contiguous()
      lt=_verify_lt_gemm(self, "_verify_unpooler_lt",_VERIFY_UNPOOLER_LT_RULES,torch.bfloat16)
      if _verify_lt_supported()and lt.applies(x,w_slice):
        return lt(x,w_slice)
      return gemm_local(comm,output,weight)

    def _verify_slice_gemm_ag(
        self,comm,hidden_states:torch.Tensor,weight:torch.Tensor,attr:str,rules
    )->torch.Tensor:
      w_slice=_verify_rank_slice(comm,weight)
      x=hidden_states.contiguous()
      lt=_verify_lt_gemm(self,attr,rules,torch.bfloat16)
      if not(_verify_lt_supported()and lt.applies(x,w_slice)):
        return gemm_ag(comm,hidden_states,weight)
      out=torch.empty(x.shape[0 ],weight.shape[0 ],dtype=x.dtype,device=x.device)
      return muse_spark_gemm_ag.all_gather(comm,lt(x,w_slice),out)

    def _verify_unpool_prefetch_weight(
        self,expert_output:torch.Tensor
    )->Optional[torch.Tensor]:
      if(
          self.post_expert_proj is None
          or _is_cpu
          or self.tp_size<=1
          or getattr(get_forward(), "sp_active",False)
          or not _verify_lt_supported()
      ):
        return None
      comm=get_parallel().tp_group.ca_comm
      weight=self.post_expert_proj.weight
      if not gemm_ag_supported(
          comm,
          expert_output,
          weight,
          hopper_max_tokens=HOPPER_UNPOOLER_MAX_TOKENS,
      ):
        return None
      w_slice=_verify_rank_slice(comm,weight)
      if expert_output.shape[0 ]<_VERIFY_UNPOOL_PREFETCH_MIN_TOKENS:
        w_slice=w_slice.view(-1 )[
            :_VERIFY_UNPOOL_PREFETCH_PREFIX_BYTES//w_slice.element_size()
        ]
      return w_slice if l2_prefetch_verify_eligible(w_slice)else None

    def _verify_join_unpool_prefetch(self,output:torch.Tensor)->None:
      if self._verify_unpool_prefetch_weight(output)is not None:
        torch.cuda.current_stream().wait_stream(self._side_stream())

    def _engine_flags_branch(
        self,num_tokens:int,ar_workspace,sp_active:bool,fork_event
    )->Tuple[Optional[torch.Tensor],Optional[torch.cuda.Stream]]:
      if not self.nvfp4_checkpoint or sp_active or ar_workspace is not None:
        return None,None
      hopper=getattr(self.experts, "hopper",None)
      engine=getattr(hopper, "engine",None)
      if engine is None or not engine.applies(num_tokens):
        return None,None
      flags_stream=getattr(self, "engine_flags_stream",None)
      if flags_stream is None:
        flags_stream=self.engine_flags_stream=torch.cuda.Stream()
      flags_stream.wait_event(fork_event)
      with torch.cuda.stream(flags_stream):
        engine_flags=engine.zeroed_flags_engine()
      return engine_flags,flags_stream

    def _verify_router_tf32(self,router_input:torch.Tensor)->torch.Tensor:
      gemm=_verify_lt_gemm(
          self, "_verify_router_tf32_gemm",_VERIFY_ROUTER_TF32_RULES,torch.float32,
          functools.partial(LtGemm,in_dtype=torch.float32,max_workspace=16 <<20 ),
      )
      weight=self.gate.weight
      if(
          _verify_lt_supported()
          and not router_gemv_cute_eligible(router_input,weight)
          and gemm.applies(router_input,weight)
      ):
        return gemm(router_input,weight)
      return self.gate(router_input)

    def _verify_router_split2_halves(self,hidden_states:torch.Tensor,*,verify_gemms:bool=False)->torch.Tensor:
      self.gate._build_split2()
      x=hidden_states.to(torch.bfloat16)
      hilo=self.gate._split2_hilo
      if verify_gemms and _verify_lt_supported():
        lt=_verify_lt_gemm(self, "_verify_router_lt",_VERIFY_ROUTER_LT_RULES,torch.float32)
        if lt.applies(x,hilo):
          return lt(x,hilo)
      return torch.mm(x,hilo.t(),out_dtype=torch.float32)

    def _verify_split2_routing(self,split2_logits:torch.Tensor):
      op=self._routing_op()
      out=fused_muse_spark_routing_split2_verify(op,split2_logits,self.top_k)
      if out is None:
        out=op(None,_split2_add(split2_logits),self.top_k,True,want_packed=True)
      return out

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
        verify_gemms:bool=False,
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
        fork_event=main_stream.record_event()if use_side_stream else None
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
                and torch.cuda.get_device_capability(hidden_states.device)
                in((10 ,3 ),(9 ,0 ))
                and gemm_ag_supported(
                    comm,
                    hidden_states,
                    self.pre_expert_proj.weight,
                    hopper_max_tokens=HOPPER_POOLER_MAX_TOKENS,
                )
            ):
                expert_input=(
                    self._verify_slice_gemm_ag(
                        comm,
                        hidden_states,
                        self.pre_expert_proj.weight,
                        "_verify_pooler_lt",
                        _VERIFY_POOLER_LT_RULES,
                    )
                    if verify_gemms
                    else gemm_ag(comm,hidden_states,self.pre_expert_proj.weight)
                )
            else:
              expert_input=_stock_dense(hidden_states,self.pre_expert_proj.weight)
        if prepare_early:
            prepared_input = self.experts.prepare_input(
                expert_input, self.pre_expert_norm
            )
        with (
            torch.cuda.stream(side_stream)
            if use_side_stream
            else contextlib.nullcontext()
        ):
            fused_split2=use_split2 and not sp_active
            router_logits = (
                self._verify_router_split2_halves(
                    hidden_states,verify_gemms=verify_gemms
                )
                if fused_split2
                else _split2_add(self._verify_router_split2_halves(hidden_states))
                if use_split2
                else self._verify_router_tf32(router_input)
                if verify_gemms
                else self.gate(router_input)
            )
            engine_flags,flags_stream=(
                self._engine_flags_branch(
                    hidden_states.shape[0 ],ar_workspace,sp_active,fork_event
                )
                if use_side_stream
                else(None,None)
            )
            topk_scores,topk_ids,packed_topk_ids=(
                self._verify_split2_routing(router_logits)
                if fused_split2
                else self._routing_op()(
                    None,router_logits,self.top_k,True,want_packed=True
                )
            )
            engine_output=None
            engine_done=None
            if engine_flags is not None:
              side_stream.wait_stream(main_stream)
              side_stream.wait_stream(flags_stream)
              if not torch.cuda.is_current_stream_capturing():
                expert_input.record_stream(side_stream)
                engine_flags.record_stream(side_stream)
              engine_output=self.experts._forward_hopper(
                  expert_input,
                  topk_scores,
                  topk_ids,
                  self.experts.post_expert_norm,
                  pre_expert_norm=self.pre_expert_norm,
                  engine_flags=engine_flags,
              )
              if verify_gemms:
                unpool_weight=self._verify_unpool_prefetch_weight(engine_output)
                if unpool_weight is not None:
                  engine_done=side_stream.record_event()
                  l2_prefetch_verify(
                      unpool_weight,
                      _VERIFY_UNPOOL_PREFETCH_CTAS,
                      programmatic=True,
                  )
        if engine_done is not None:
          main_stream.wait_event(engine_done)
        elif use_side_stream:
            main_stream.wait_stream(side_stream)
        if engine_output is not None and not torch.cuda.is_current_stream_capturing():
          engine_output.record_stream(main_stream)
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
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if getattr(get_forward(), "sp_active", False):
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits
            )
        if engine_output is not None:
          output=engine_output
        elif self.nvfp4_checkpoint:
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                pre_expert_norm=self.pre_expert_norm,
                prepared_input=prepared_input,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
            )
        else:
            if self.pre_expert_norm is not None:
                expert_input = self.pre_expert_norm(expert_input)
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
        self._ffn_pre_norm_dtype=None
        self._hopper_prefill:Optional[MuseSparkHopperPrefill]=None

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
        if(
            envs.SGLANG_MUSE_SPARK_HOPPER_PREFILL.get()
            and self.operator_dtype==torch.bfloat16
            and not is_dp_attention_enabled()
            and hopper_prefill_layer_supported(self)
        ):
          self._hopper_prefill=MuseSparkHopperPrefill(self,next_pre_attn_norm)

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input."""
        fast=self._hopper_prefill
        if fast is not None and fast.applies(attn_input,forward_batch):
          return fast.forward(positions,stream,attn_input,forward_batch)
        if fast is not None:
          fast.check_full_stream(stream)
        attn_output = self.self_attn(positions, attn_input, forward_batch)
        return self._post_attention(stream,attn_output,forward_batch)

    def _post_attention(self,stream,attn_output,forward_batch):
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
            stream,ffn_output,branch_dtype=self.operator_dtype,pre_norm_dtype=self._ffn_pre_norm_dtype
        )
        return stream, next_attn_input

    def forward_read_rows(self, positions, stream, attn_input, forward_batch, final_norm, exit_rows=None) -> torch.Tensor:
        """Last layer of an EXTEND forward, returning the final-norm hidden states. Q/K/V, the K/V cache write and
        the attention run on every row as in forward(); the o-projection, FFN, residual and final norm run only on
        the rows read after the model (_read_rows); the other rows of the result are zero."""
        attn, gate = self.self_attn(positions, attn_input, forward_batch, pre_o=True)
        out = attn_input.new_empty(attn_input.shape)
        _read_rows_tail(self, forward_batch, attn, gate, stream, out, final_norm, exit_rows)
        return out

    def _read_rows_tail(self, forward_batch, attn, gate, stream, out, final_norm, exit_rows=None) -> None:
        rows, T = _read_rows(forward_batch), attn.shape[0]
        n = T if rows is None else rows.numel()
        if exit_rows is not None and (rows is None or n > ROUTER_GEMM_MAX_TOKENS + 1):
            _exit_full(stream, *exit_rows)  # many rows read: the full stream, gathered in place (no [w * n] buffer)
            exit_rows = None
        if n < T:
            out.zero_()
        # The eager tail allocates outside the prefill graph's pool: equal slices of at most READ_ROWS_SLICE rows
        # bound it; every op of the tail is per row, so each row's value is the one the tail gives it at that T.
        k = -(-n // envs.SGLANG_MUSE_SPARK_READ_ROWS_SLICE.get())
        step = -(-n // k)
        for a in range(0, n, step):
            m = min(step, n - a)
            if rows is None:
                out[a : a + m].copy_(self._tail_rows(attn[a : a + m], gate[a : a + m], stream[a : a + m],
                                                     forward_batch, final_norm))
                continue
            r = idx = rows[a : a + m]
            if m <= ROUTER_GEMM_MAX_TOKENS < T:  # keep the router stock uses at this T (BF16 hi/lo)
                idx = torch.cat([r, r[-1:].expand(ROUTER_GEMM_MAX_TOKENS + 1 - m)])
            s = stream[idx] if exit_rows is None else _exit_rows(stream, idx, *exit_rows)
            out.index_copy_(0, r, self._tail_rows(attn[idx], gate[idx], s, forward_batch, final_norm)[:m])

    def _tail_rows(self, attn, gate, stream, forward_batch, final_norm) -> torch.Tensor:
        o, _ = self.self_attn.o_proj(self.self_attn._fused_o_norm_gate(attn, gate))
        stream, hidden = self._post_attention(stream, o, forward_batch)  # set when a fused boundary ran the final norm
        return (final_norm(stream.to(self.operator_dtype)) if hidden is None else hidden).to(self.operator_dtype)

    def self_attn_input_norm(self, stream: torch.Tensor) -> torch.Tensor:
        return self.input_layernorm(stream).to(self.operator_dtype)


def _read_rows(fb: ForwardBatch) -> Optional[torch.Tensor]:
    """The rows the logits processor reads after the model in this EXTEND forward (_get_pruned_states): each
    request's last row (its last_index); with input logprobs, each request's rows from its logprob start (one row
    earlier when the start is the extend length) to its end. None (every row) for scoring / pooling positions."""
    if (
        fb.forward_mode != ForwardMode.EXTEND
        or fb.token_indices_to_pool is not None
        or fb.multi_item_delimiter_indices is not None
    ):
        return None
    if fb.return_logprob and any(e > s for e, s in zip(fb.extend_seq_lens_cpu, fb.extend_logprob_start_lens_cpu)):
        pt, rows = 0, []
        for e, s in zip(fb.extend_seq_lens_cpu, fb.extend_logprob_start_lens_cpu):
            rows.append(torch.arange(pt + (s - 1 if e == s else s), pt + e))
            pt += e
        return torch.cat(rows).to(fb.extend_seq_lens.device)
    return torch.cumsum(fb.extend_seq_lens, dim=0) - 1


# An eager break in a breakable prefill graph: the rows come from the live batch. Capture records only the break (the
# body forks the MoE side stream, which a capture would not join); warm-up and replay run it.
@eager_on_graph(capture_stub=lambda *args, **kwargs: None)
def _read_rows_tail(layer, forward_batch, attn, gate, stream, out, final_norm, exit_rows=None) -> None:
    try:
        forward_batch = get_forward_batch()
    except RuntimeError:  # not run by the prefill graph runner
        pass
    layer._read_rows_tail(forward_batch, attn, gate, stream, out, final_norm, exit_rows)


def _exit_ag(group,out,inp)->None:
  pc=group.pynccl_comm
  if pc is None:
    return group.all_gather_into_tensor(out,inp)
  with pc.change_state(enable=True):
    pc.all_gather(out,inp)


def _exit_rows(stream,idx,group,m)->torch.Tensor:
  """stream[idx] of a residual stream whose rows [r*m, (r+1)*m) are valid on rank r only (the last fast layer skipped
    its full gather): every rank sends its copy of the rows, each row comes from its owner. Same bytes as stream[idx]
    after the full gather."""
  sel,w=stream[idx],group.world_size
  if w==1 :
    return sel
  g=sel.new_empty((w*sel.shape[0 ],sel.shape[1 ]))
  _exit_ag(group,g,sel)
  return g.view(w,*sel.shape)[torch.div(idx,m,rounding_mode= "floor"),torch.arange(idx.numel(),device=idx.device)]


def _exit_full(stream,group,m)->None:
  if group.world_size>1 :
    _exit_ag(group,stream,stream[group.rank_in_group*m:][:m].clone())




@triton.jit
def _mul_rn(a, b):  # IEEE fp32 product with subnormals kept (torch's kernels do not flush; Triton's mul may)
  return tl.inline_asm_elementwise("{.reg .f32 a, b; mov.b32 a, $1; mov.b32 b, $2; mul.rn.f32 a, a, b; mov.b32 $0, a;}", "=r,r,r",
                                   [a.to(tl.int32, bitcast=True), b.to(tl.int32, bitcast=True)], dtype=tl.int32, is_pure=True,
                                   pack=1).to(tl.float32, bitcast=True)
@triton.jit
def _l0_up_sq_kernel(h_ptr, s_ptr, q_ptr, H: tl.constexpr):
  o = tl.program_id(0).to(tl.int64) * H + tl.arange(0, H)
  x = (tl.load(h_ptr + o).to(tl.int32) << 16).to(tl.float32, bitcast=True)
  tl.store(s_ptr + o, x)
  tl.store(q_ptr + o, _mul_rn(x, x))
@triton.jit
def _l0_scale_kernel(h_ptr, r_ptr, w_ptr, o_ptr, H: tl.constexpr):
  i = tl.program_id(0).to(tl.int64)
  c = tl.arange(0, H)
  x = (tl.load(h_ptr + i * H + c).to(tl.int32) << 16).to(tl.float32, bitcast=True)
  y = _mul_rn(_mul_rn(x, tl.load(r_ptr + i)), tl.load(w_ptr + c).to(tl.float32))
  tl.store(o_ptr + i * H + c, y.to(tl.bfloat16).to(tl.int16, bitcast=True))
def _l0_stream_norm(model,h):
  """stock's `stream = h.to(fp32)` + layer 0's input norm, bitwise: F.rms_norm of the fp32 stream with the bf16 weight is
  torch's composite (pow, mean, add_, rsqrt, mul, mul, then .to(bf16): 7 passes, ~1.9 ms per 16K rows). mean / add_ / rsqrt
  stay torch's own ops on the same fp32 squares; upcast + square and the two products + RNE cast (cvt.rn.bf16.f32 = stock's) run
  in one pass each. None: stock's lines run."""
  n=model.layers[0 ].input_layernorm
  w,H=n._get_effective_weight(),n.hidden_size
  if(type(n)is not MuseSpark1xRMSNorm or w is None or not h.is_cuda or h.dtype!=torch.bfloat16 or h.dim()!=2
      or h.shape[0 ]==0 or h.shape[1 ]!=H or H&(H-1 )or not h.is_contiguous()or tuple(w.shape)!=(H,)
      or not w.is_contiguous()or w.dtype not in(torch.bfloat16,torch.float32)or model.residual_dtype!=torch.float32
      or model.operator_dtype!=torch.bfloat16):
    return None
  T,hv=h.shape[0 ],h.view(torch.int16)
  s=torch.empty((T,H),dtype=torch.float32,device=h.device)
  q=torch.empty_like(s)
  _l0_up_sq_kernel[(T,)](hv,s,q,H=H,num_warps=8 )
  r=torch.rsqrt(q.mean(-1 ,keepdim=True).add_(n.eps))
  del q
  o=torch.empty((T,H),dtype=torch.bfloat16,device=h.device)
  _l0_scale_kernel[(T,)](hv,r,w,o.view(torch.int16),H=H,num_warps=8 )
  return s,o
def _tap_start(model,fast,stream):
  if model._dflash_fc is None or fast is None or fast.slice_group is None or not envs.SGLANG_MUSE_SPARK_DFLASH_TAP_FC.get():
    return None
  if is_in_full_prefill_graph()or torch.compiler.is_compiling():
    return None
  draft,_,tp=model._dflash_fc
  g=fast.slice_group
  ref=fast._sliced_out
  n,w=len(model.layers_to_capture),g.world_size
  if ref is None or ref()is not stream or w==1 or tp!=(w,g.rank_in_group)or stream.shape[0 ]%w:
    return None
  if tuple(draft.fc.weight.shape)!=(stream.shape[1 ],n*stream.shape[1 ])or not draft.row_split_fc or n<2 :
    return None
  T,m,dt=stream.shape[0 ],stream.shape[0 ]//w,model.operator_dtype
  loc=torch.empty((m,n*stream.shape[1 ]),dtype=dt,device=stream.device)
  return[loc,torch.empty((T,stream.shape[1 ]),dtype=dt,device=stream.device),g,m,0 ]


def _tap_put(taps,stream)->None:
  loc,_,g,m,i=taps
  h=stream.shape[1 ]
  loc[:,i*h:(i+1 )*h].copy_(stream[g.rank_in_group*m:][:m])
  taps[4 ]=i+1


def _tap_finish(model,taps,forward_batch)->torch.Tensor:
  loc,out,g,m,i=taps
  assert i==len(model.layers_to_capture),(i,model.layers_to_capture)
  draft,project,_=model._dflash_fc
  _tap_fc(draft,project,forward_batch,loc,out,g,m)
  return out


@eager_on_graph(capture_stub=lambda*args,**kwargs:None)
def _tap_fc(draft,project,forward_batch,loc,out,group,m)->None:
  from sglang.srt.models.dflash import DFLASH_FC_ROW_SPLIT_MIN_TOKENS

  from sglang.srt.model_executor.runner_utils import prefill_graph

  t=get_prefill_raw_num_tokens()
  warmup=t is None and prefill_graph._current.get()is not None
  if t is None:
    t=forward_batch.extend_num_tokens
  t=out.shape[0 ]if t is None else int(t)
  w,r,wt=group.world_size,group.rank_in_group,draft.fc.weight
  if t==w*m and t>=DFLASH_FC_ROW_SPLIT_MIN_TOKENS:
    local=out.new_empty((m,out.shape[1 ]))
    torch.mm(loc,wt.t(),out=local)
    _exit_ag(group,out,local)
  else:
    k=-(-t//w)if t>=DFLASH_FC_ROW_SPLIT_MIN_TOKENS else t
    a=r*k if t>=DFLASH_FC_ROW_SPLIT_MIN_TOKENS else 0
    b,h=min(a+k,t),out.shape[1 ]
    x=loc.new_empty((max(b-a,0 ),loc.shape[1 ]))
    tmp=loc.new_empty((w*m,h))
    for i in range(loc.shape[1 ]//h):
      _exit_ag(group,tmp,loc[:,i*h:(i+1 )*h].contiguous())
      x[:,i*h:(i+1 )*h].copy_(tmp[a:b])
    if t>=DFLASH_FC_ROW_SPLIT_MIN_TOKENS:
      local=loc.new_empty((k,wt.shape[0 ]))
      torch.mm(x,wt.t(),out=local[:x.shape[0 ]])
      g=loc.new_empty((k*w,wt.shape[0 ]))
      _exit_ag(group,g,local)
      out[:t].copy_(g[:t])
    else:
      out[:t].copy_(project(x))
    out[t:].zero_()
  draft.tap_fc_rows=0 if warmup else t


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
        if envs.SGLANG_MUSE_SPARK_FINAL_NORM_FUSION.get():
            # The last FFN boundary runs this norm on the stream rounded to bf16, as the unfused tail does.
          last=self.layers[-1 ]
          last._fused_ffn_boundary=_fused_norm_boundary(
              last.post_feedforward_layernorm,last.post_feedforward_residual_gate,self.norm
          )
          last._ffn_pre_norm_dtype=torch.bfloat16
        # Layer indices whose output residual stream feeds the DFLASH draft context.
        self.layers_to_capture: List[int] = []
        self._dflash_fc=None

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
        so=_l0_stream_norm(self,hidden_states)
        stream=so[0 ]if so else hidden_states.to(self.residual_dtype)
        attn_input=so[1 ]if so else self.layers[0 ].self_attn_input_norm(stream)
        aux_hidden_states = []
        taps=None
        hidden_states=None
        last=len(self.layers)-1
        read_rows=(
            envs.SGLANG_MUSE_SPARK_LAST_LAYER_READ_ROWS.get()
            and forward_batch.forward_mode==ForwardMode.EXTEND
            and not sp_active
            and not is_dp_attention_enabled()
            and last not in self.layers_to_capture
            # FULL capture stores every row's final hidden state unless DFLASH / EAGLE3 taps replace it.
            and(self.layers_to_capture or forward_batch.capture_hidden_mode!=CaptureHiddenMode.FULL)
            and get_exec().features.aux_hidden_state_capture is None
            and get_global_experts_capturer()is None
            and not is_in_full_prefill_graph()
            and not torch.compiler.is_compiling()
            # the stock-path tail needs the full residual stream: a hopper fast last layer may get a row-sliced one
            and self.layers[last]._hopper_prefill is None
        )
        prev=self.layers[last-1 ]._hopper_prefill if last>0 else None
        if prev is not None:
          prev.exit_m=0
          prev.defer_exit=(
              read_rows and envs.SGLANG_MUSE_SPARK_EXIT_READ_ROWS.get()and last-1 not in self.layers_to_capture
          )
        for layer_idx, layer in enumerate(self.layers):
            if layer_idx==last and read_rows:
              exit_rows=(prev.slice_group,prev.exit_m)if prev is not None and prev.exit_m else None
              hidden_states=layer.forward_read_rows(positions,stream,attn_input,forward_batch,self.norm,exit_rows)
              break
            stream, attn_input = layer(positions, stream, attn_input, forward_batch)
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
              fast=layer._hopper_prefill
              if taps is None and not aux_hidden_states:
                taps=_tap_start(self,fast,stream)
              if taps is not None:
                _tap_put(taps,stream)
              elif fast is None:
                aux_hidden_states.append(stream.to(self.operator_dtype))
              else:
                aux_hidden_states.append(fast.stream_for_capture(stream,self.operator_dtype))
        if hidden_states is None:  # merge (serving_checks_1116): last-layer skip leaves it set; else stock (b) tail
          if attn_input is None:
            attn_input=self.norm(stream.to(self.operator_dtype))
          hidden_states=attn_input.to(self.operator_dtype)
        if taps is not None:
          aux_hidden_states=[_tap_finish(self,taps,forward_batch)]*len(self.layers_to_capture)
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
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
            fc=self.model.language_model._dflash_fc
            if fc and fc[0 ].tap_fc_rows:
              aux_hidden_states=aux_hidden_states[:1 ]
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

    def bind_dflash_fc(self,draft,project,tp)->None:
      self.model.language_model._dflash_fc=(draft,project,tp)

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
        # Must follow precompute_effective_weight: the finalize op binds the weight.
        for module in self.modules():
            if (
                isinstance(module, MuseSpark1xMoE)
                and not module.nvfp4_checkpoint
                and not self.int4_checkpoint
            ):
                module.experts.prepare_trtllm_weights(module.experts.post_expert_norm)
        fasts=[layer._hopper_prefill for layer in self.model.language_model.layers]
        for fast,nxt in zip(fasts,fasts[1 :]+[None]):
          if fast is not None:
            fast.prepare()
            fast.next_fast=nxt

    def prepare_before_cuda_graph_capture(self,model_runner)->None:
      lm=getattr(getattr(self, "model",None), "language_model",None)
      if lm is not None:
        prepare_o_stream([getattr(x, "_hopper_prefill",None)for x in lm.layers])


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
