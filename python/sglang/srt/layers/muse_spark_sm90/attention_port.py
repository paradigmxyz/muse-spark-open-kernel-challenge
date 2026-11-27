from __future__ import annotations
import logging
import os
import torch
from sglang.srt.layers.muse_spark_sm90 import kattn as K
from sglang.srt.layers.muse_spark_sm90 import register
logger=logging.getLogger(__name__)
NAME="kattn"
_CHECK=os.environ.get("SGLANG_MUSE_SPARK_KATTN_CHECK","0")=="1"
_bypass=False
_stats={}
_FP8=torch.float8_e4m3fn
_noted=set()
_ones={}
def _decline(reason:str):
 if reason not in _noted:
  _noted.add(reason)
  logger.warning("Muse Spark gated_attention kernel declined: %s",reason)
 return None
def _one(device)->torch.Tensor:
 t=_ones.get(device)
 if t is None:
  t=_ones[device]=torch.ones((),dtype=torch.float32,device=device)
 return t
def _scale(s,device):
 if s is None:
  return _one(device),1.0
 if isinstance(s,torch.Tensor):
  return s.to(torch.float32).reshape(()),None
 return torch.tensor(float(s),dtype=torch.float32,device=device),float(s)
def _seq_lens(forward_batch,cache_seqlens:torch.Tensor,q_len:int)->torch.Tensor:
 memo=getattr(forward_batch,"_muse_spark_seq_lens",None)
 if memo is None:
  memo={}
  forward_batch._muse_spark_seq_lens=memo
 key=(cache_seqlens.data_ptr(),q_len,torch.cuda.is_current_stream_capturing())
 out=memo.get(key)
 if out is None:
  out=memo[key]=(cache_seqlens-q_len).to(torch.int32)
 return out
def _check(attn,positions,qkv,forward_batch,out):
 global _bypass
 _bypass=True
 try:
  ref=attn.gated_attention(positions,qkv,forward_batch)
 finally:
  _bypass=False
 err=float((out.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12))
 key=(attn.layer_idx,"verify" if forward_batch.forward_mode.is_target_verify()else "decode")
 n,worst,total=_stats.get(key,(0,0.0,0.0))
 _stats[key]=(n+1,max(worst,err),total+err)
 if(n+1)in(1,10,100)or(n+1)%1000==0:
  n,worst,total=_stats[key]
  logger.warning("kattn check layer %d %s: %d calls, rel L2 mean %.4f max %.4f",key[0],key[1],n,total/n,worst,)
def _gated_attention(attn,positions,qkv,forward_batch):
 if _bypass:
  return None
 out=_run(attn,positions,qkv,forward_batch)
 if out is not None and _CHECK and not torch.cuda.is_current_stream_capturing():
  _check(attn,positions,qkv,forward_batch,out)
 return out
def _run(attn,positions,qkv,forward_batch):
 from sglang.srt.layers.attention.flashattention_backend import(FlashAttentionBackend,)
 from sglang.srt.model_executor.forward_context import get_attn_backend
 backend=get_attn_backend()
 if not isinstance(backend,FlashAttentionBackend):
  return _decline(f"backend {type(backend).__name__} is not FA3")
 layer=attn.attn
 if backend.use_mla or layer.is_cross_attention:
  return _decline("MLA or cross attention")
 if(backend.topk or 0)>1:
  return _decline("speculative top-k > 1 (cascade attention)")
 if not(attn.use_qk_norm and attn.use_o_gate and attn.use_o_norm):
  return _decline("layer without QK norm, output norm or gate")
 md=backend.forward_metadata
 if md is None:
  return _decline("no forward metadata")
 if backend.local_attn_builder is not None and backend.local_attn_builder.applies(layer,md):
  return _decline("chunked local attention")
 if backend.is_prefill_aware_swa and md.pa_swa_page_table is not None:
  return _decline("prefill-aware SWA table active")
 verify=forward_batch.forward_mode.is_target_verify()
 q_len=int(forward_batch.spec_info.draft_token_num)if verify else 1
 batch=int(forward_batch.batch_size)
 if qkv.dim()!=2 or qkv.shape[0]!=batch*q_len:
  return _decline(f"{qkv.shape[0]} tokens for batch {batch} x q_len {q_len}")
 if qkv.dtype!=torch.bfloat16:
  return _decline(f"qkv dtype {qkv.dtype}")
 is_swa=layer.sliding_window_size is not None and layer.sliding_window_size>-1
 pool=backend.token_to_kv_pool
 if verify and is_swa and md.swa_spec_metadata is not None:
  page_table=md.swa_spec_metadata.page_table
  cache_seqlens=md.swa_spec_metadata.cache_seqlens_int32
 else:
  page_table=md.page_table
  cache_seqlens=md.cache_seqlens_int32
  if is_swa and backend.use_sliding_window_kv_pool:
   if md.swa_page_table is None:
    return _decline("SWA layer without a translated page table")
   page_table=md.swa_page_table
 if page_table is None or cache_seqlens is None:
  return _decline("missing page table or lengths")
 if page_table.shape[0]!=batch or cache_seqlens.shape[0]!=batch:
  return _decline("padded batch metadata")
 loc=forward_batch.out_cache_loc
 if is_swa and backend.use_sliding_window_kv_pool:
  swa_loc=md.swa_out_cache_loc
  loc=(swa_loc[:loc.shape[0]]if swa_loc is not None else pool.translate_loc_from_full_to_swa(loc))
 if loc.shape[0]!=qkv.shape[0]:
  return _decline("write locations do not match the tokens")
 k_cache,v_cache=backend.get_paged_mha_kv_cache(layer)
 if k_cache.dtype!=_FP8 or v_cache.dtype!=_FP8:
  return _decline(f"KV cache dtype {k_cache.dtype}")
 if not(k_cache.is_contiguous()and v_cache.is_contiguous()):
  return _decline("KV cache view is strided")
 k_scale,k_val=_scale(layer.k_scale,qkv.device)
 v_scale,v_val=_scale(layer.v_scale,qkv.device)
 kv_scale=k_val if k_val is not None else 1.0
 if k_val is not None and v_val is not None and k_val!=v_val:
  return _decline("different K and V cache scales")
 window=layer.sliding_window_size+1 if is_swa else 0
 rope_theta=0.0
 if attn.rotary_emb is not None:
  rope_theta=float(attn.rotary_emb.base)
 if is_swa!=(rope_theta>0):
  return _decline("RoPE and sliding window disagree")
 cfg={"batch":batch,"q_len":q_len,"num_q_heads":attn.num_heads,"num_kv_heads":attn.num_kv_heads,"head_dim":attn.head_dim,"page_size":int(backend.page_size),"window":int(window),"rope_theta":rope_theta,"qk_scale_factor":float(attn.scale_query_by),"sm_scale":float(attn.head_dim**-0.5),"kv_scale":float(kv_scale),}
 if not K._supported(cfg):
  return _decline(f"shape not supported by the kernel: {cfg}")
 data={"qkv":qkv,"positions":positions,"cache_loc":loc,"cache_seqlens":cache_seqlens,"cu_seqlens_q":md.cu_seqlens_q,"scheduler_metadata":None,"k_cache":k_cache,"v_cache":v_cache,"k_scale":k_scale,"v_scale":v_scale,"page_table":page_table,"seq_lens":_seq_lens(forward_batch,cache_seqlens,q_len),"config":cfg,}
 if not K._fits(data):
  return _decline("past the kernel's 32-bit indexing")
 out=K.kernel_fn(data)
 return out.reshape(qkv.shape[0],attn.q_size)
register("gated_attention",NAME,_gated_attention)
