# okc: problem=muse_decode_layer
# One Muse Spark Open decoder layer (one GPU of a TP8/EP8 deployment) for the task's decode / verify steps.
# Structure: BF16 projections (qkv, o-proj, pooler + router, unpooler; some weights re-packed at prepare), paged
# FP8-KV attention with one kernel family per case (sliding or full window, q_len 1 or 8, batch 1 or 2..64, page
# size 1; CUDA C++, CuTe DSL for full-window verify at batch 2..64), and the NVFP4 W4A16 MoE with one CUDA section per token-count
# range (1, 2-8, 9-16, 17-32, 33-192, 193-512). Routes are picked in Python from the call's shape; other shapes, or a
# route whose prepare-time self-check fails, use this file's general implementation (custom Triton/CUDA kernels,
# FA3 / SGLang library kernels in places). _IID_ROUTES is the per-(component, tokens) route table. Python local
# names and whitespace are machine-minified, and unreachable definitions removed, to fit 1 MB.
from typing import TypedDict
import types
import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import(_post_expert_norm_weighted_sum_kernel,fused_post_expert_norm_weighted_sum,)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import(MuseSpark1xNormPreservingResidualConnection,MuseSpark1xRMSNorm,MuseSpark1xRMSNormWithInputScale,)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
# ==== S2 PREBUILD BEGIN ====
import concurrent.futures as _pb_cf
import inspect as _pb_inspect
import os as _pb_os
_PB_ON=True
_PB_MAX_WORKERS=8
_PB_STATE={"pool":None,"jobs":[],"early":[],"done":False}
def _pb_workers():
 n=_pb_os.cpu_count()or 1
 try:
  n=min(n,len(_pb_os.sched_getaffinity(0)))
 except Exception:
  pass
 return max(1,min(_PB_MAX_WORKERS,n))
class _PBExt:
 def __init__(self,key,fut,fn,args,kwargs):
  self._pb=[key,fut,fn,args,kwargs,None]
 def _pb_get(self):
  p=self._pb
  if p[5]is None:
   _pb_cf.wait([p[1]])
   e=p[1].exception()
   if e is None:
    p[5]=p[1].result()
   else:
    print("S2 prebuild of",p[0],"failed:",str(e)[-3000:],"-> retry in the main thread",flush=True)
    try:
     p[5]=p[2](*p[3],**p[4])
    except Exception:
     if _PB_STATE["pool"]is not None:
      _PB_STATE["pool"].shutdown(wait=False,cancel_futures=True)
     raise e
  return p[5]
 def __getattr__(self,attr):
  if attr.startswith("__")or attr=="_pb":
   raise AttributeError(attr)
  return getattr(self._pb_get(),attr)
def _pb_pool():
 if _PB_STATE["pool"]is None:
  _PB_STATE["pool"]=_pb_cf.ThreadPoolExecutor(_pb_workers(),thread_name_prefix="s2pb")
 return _PB_STATE["pool"]
def _pb_defer(key,fn,*args,**kwargs):
 if _PB_ON and not _PB_STATE["done"]:
  try:
   ext=_PBExt(key,_pb_pool().submit(fn,*args,**kwargs),fn,args,kwargs)
   _PB_STATE["jobs"].append(ext)
   return ext
  except Exception as e:
   print("S2 prebuild: could not start",key,repr(e),"-> sequential build",flush=True)
 return fn(*args,**kwargs)
def _pb_early_getters():
 g=globals()
 if not _PB_ON or _PB_STATE["done"]or("_dl_prebuild"not in g and "_ds_prebuild"not in g):
  return
 try:
  a=[f for f in list(g.values())if _pb_inspect.isfunction(f)and f.__module__==__name__ and "load_inline"in f.__code__.co_names and all(p.default is not _pb_inspect.Parameter.empty or p.kind in(p.VAR_POSITIONAL,p.VAR_KEYWORD)for p in _pb_inspect.signature(f).parameters.values())]
  for f in a:
   _PB_STATE["early"].append((f.__name__,_pb_pool().submit(f)))
 except Exception as e:
  print("S2 prebuild: early getters not started:",repr(e),flush=True)
def _pb_join(final=True):
 for ext in list(_PB_STATE["jobs"]):
  ext._pb_get()
 g=globals()
 for k,v in list(g.items()):
  if type(v)is _PBExt:
   g[k]=v._pb_get()
 if final and not _PB_STATE["done"]:
  _PB_STATE["done"]=True
  _pb_cf.wait([a for _,a in _PB_STATE["early"]])
  for b,a in _PB_STATE["early"]:
   if a.exception()is not None:
    print("S2 prebuild of",b,"failed:",str(a.exception())[-3000:],flush=True)
  if _PB_STATE["pool"]is not None:
   _PB_STATE["pool"].shutdown(wait=True)
# ==== S2 PREBUILD END ====
HIDDEN=8192
RMS_EPS=1e-5
POST_NORM_EPS=1e-8
N_EXPERTS=256
TOP_K=8
LOCAL_EXPERTS=32
D_EXPERT=4096
ROUTER_FP32_MAX_TOKENS=8
SMALL_MAX_TOKENS=32
SLICED_UNPOOL_MAX_TOKENS=8
UNPOOL_SLICE=HIDDEN//8
BLOCK_SIZE_M_CANDIDATES=(8,16,32,48,64)
ROPE_POSITIONS=1<<21
ROPE_THETA=500_000.0
def _gemm(x,w):
 return _bf16_gemm_dispatch_impl(x,w,None)
def _param(w):
 return nn.Parameter(w.contiguous(),requires_grad=False)
def _norm(cls,w,size,eps,**kw):
 norm=cls(size,eps=eps,has_weight=w is not None,zero_centered_gamma=True,**kw)
 if w is not None:
  norm.weight=_param(w)
  norm.precompute_effective_weight()
 return norm
def _residual(w):
 a=MuseSpark1xNormPreservingResidualConnection(HIDDEN,temperature=0.3)
 a.gate=_param(w)
 a.precompute_coefficients()
 return a
def _marlin_bank(weights):
 b=weights["w13"].device
 a=types.SimpleNamespace(quant_config=types.SimpleNamespace(group_size=16),moe_runner_config=types.SimpleNamespace(is_gated=True),intermediate_size_per_partition=weights["w13"].shape[1]//2,params_dtype=torch.bfloat16,w13_weight=weights["w13"].contiguous(),w2_weight=weights["w2"].contiguous(),w13_weight_scale=weights["w13_sf"].contiguous(),w2_weight_scale=weights["w2_sf"].contiguous(),w13_weight_scale_2=weights["w13_gs"].contiguous(),w2_weight_scale_2=weights["w2_gs"].contiguous(),)
 prepare_moe_nvfp4_layer_for_marlin(a)
 expert_map=torch.full((N_EXPERTS,),-1,dtype=torch.int32,device=b)
 expert_map[:LOCAL_EXPERTS]=torch.arange(LOCAL_EXPERTS,dtype=torch.int32,device=b)
 return{"w13":a.w13_weight.data,"w13_s":a.w13_weight_scale.data,"w13_gs":a.w13_weight_scale_2.data,"w2":a.w2_weight.data,"w2_s":a.w2_weight_scale.data,"w2_gs":a.w2_weight_scale_2.data,"expert_map":expert_map,"size_n":a.intermediate_size_per_partition,"workspace":marlin_make_workspace(b,max_blocks_per_sm=4),}
def _prepare_sglang(weights):
 e=weights["qkv_gate"].device
 router=weights["router"]
 t=router.to(torch.bfloat16)
 lo=(router-t.float()).to(torch.bfloat16)
 m=1.0/(ROPE_THETA**(torch.arange(0,64,2,dtype=torch.float,device=e)/64))
 j=torch.einsum("i,j -> ij",torch.arange(ROPE_POSITIONS,dtype=torch.float,device=e),m)
 h=_norm(MuseSpark1xRMSNorm,weights["pre_ffn_norm"],HIDDEN,RMS_EPS)
 a=_norm(MuseSpark1xRMSNorm,weights["next_pre_attn_norm"],HIDDEN,RMS_EPS)
 c=_norm(MuseSpark1xRMSNorm,None,HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=1)
 g=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_ffn_norm"],HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=2)
 b=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_expert_norm"],D_EXPERT,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=2)
 q={"dense":{name:weights[name].contiguous()for name in("qkv_gate","o","pooler","unpooler")},"router":router.contiguous(),"router_hi_t":t.t().contiguous(),"router_lo_t":lo.t().contiguous(),"routing":FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(),route_scale=1.0,router_output_multiplier=0.1767766952966369,router_score_division_eps=1e-15),"cos_sin":torch.cat((j.cos(),j.sin()),dim=-1),"qk_norm":FusedQKNorm(head_dim=64,num_q_heads=16,num_kv_heads=2,eps=RMS_EPS),"o_norm_gate":FusedRMSNormGate(MuseSpark1xRMSNorm(64,eps=RMS_EPS,has_weight=False),True,64),"attn_boundary":FusedPostNormResidualPreNorm(c,_residual(weights["attn_residual_gate"]),h),"ffn_boundary":FusedPostNormResidualPreNorm(g,_residual(weights["ffn_residual_gate"]),a),"pre_expert_norm":_norm(MuseSpark1xRMSNorm,weights["pre_expert_norm"],D_EXPERT,RMS_EPS),"post_expert_w":b._get_effective_weight().detach().to(torch.bfloat16),"bank":_marlin_bank(weights),"side_stream":torch.cuda.Stream(e),"_modules":(h,a,c,g,b),}
 del j
 torch.cuda.synchronize()
 return q
def _experts(x,topk_weights,topk_ids,state):
 if x.shape[0]<=SMALL_MAX_TOKENS and state.get("ms")is not None:
  return experts_small(x,topk_weights,topk_ids,state)
 if LARGE_MIN_TOKENS<=x.shape[0]<=512 and state.get("large_ok"):
  return experts_large(x,topk_weights,topk_ids,state)
 bank=state["bank"]
 a,b=x.shape
 size_n=bank["size_n"]
 e=2*size_n
 h=topk_ids
 topk_weights=topk_weights.to(torch.float32).contiguous()
 for c in BLOCK_SIZE_M_CANDIDATES:
  if a*TOP_K/LOCAL_EXPERTS/c<0.9:
   break
 j,g,q=moe_align_block_size(h,c,N_EXPERTS)
 u=torch.empty((a*TOP_K,size_n),device=x.device,dtype=x.dtype)
 t=torch.empty((a*TOP_K*max(e,b),),device=x.device,dtype=x.dtype)
 m=t[:a*TOP_K*e].view(-1,e)
 A=t[:a*TOP_K*b].view(-1,b)
 z=dict(moe_block_size=c,mul_topk_weights=False,is_ep=True,b_q_type=scalar_types.float4_e2m1f,is_k_full=True,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)
 ws=bank["workspace"]
 m=moe_wna16_marlin_gemm(x,m,bank["w13"],None,bank["w13_s"],bank["w13_gs"],None,None,None,ws,j,g,q,topk_weights,top_k=TOP_K,size_m=a,size_n=e,size_k=b,**z)
 silu_and_mul(m.view(-1,e),u,expert_ids=h.view(-1),expert_step=1)
 y=moe_wna16_marlin_gemm(u,A,bank["w2"],None,bank["w2_s"],bank["w2_gs"],None,None,None,ws,j,g,q,topk_weights,top_k=1,size_m=a*TOP_K,size_n=b,size_k=size_n,**z).view(a,TOP_K,b)
 out=torch.empty((a,b),dtype=y.dtype,device=y.device)
 _post_expert_norm_weighted_sum_kernel[(a,)](y,state["post_expert_w"],topk_weights,out,h,TOPK=TOP_K,H=b,eps=POST_NORM_EPS,APPLY_NORM=True,HAS_WEIGHT=True,WEIGHT_FIRST=True,HAS_IDS=True,BLOCK_H=b,num_warps=8,num_stages=2)
 return out
def _boundary(module,stream,branch,want_router):
 tokens=branch.shape[0]
 a=16 if tokens<=8 else(8 if tokens<=32 else 1)
 module._ensure_cached_weights(torch.bfloat16)
 return fused_norm_residual(branch,stream,module._post_norm.eps,module._pre_norm.eps,post_norm_is_input_scale=module._post_norm_is_input_scale,post_weight=module._cc_post_weight if module._post_norm.has_weight else None,pre_weight=module._cc_pre_weight if module._pre_norm.has_weight else None,alpha=module._cc_alpha if module._use_residual_gate else None,beta=module._cc_beta if module._use_residual_gate else None,want_router=want_router,pre_norm_bf16=False,cluster_size=a)
def kernel_fn(data,state):
 cfg=data["config"]
 batch,u,tokens=cfg["batch"],cfg["q_len"],cfg["tokens"]
 y,x,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 dense=state["dense"]
 r=s2b_route(state,tokens,"qkv_gate")
 r=s3q_q8f_route(_s2alt_qkv_route(r,data),data,state)
 qkv=r(data["attn_input"])if r else _s2s_proj("qkv_gate",data["attn_input"],state,lambda:_s1d_gemm(data["attn_input"],dense["qkv_gate"],S1D_ROWS_QKV_MAX_TOKENS))
 o=attn_block(qkv,_s3p_data(data,state))
 r=s2b_route(state,tokens,"o")
 m=r(o)if r else _s2s_proj("o",o,state,lambda:_s1d_gemm(o,dense["o"],S1D_ROWS_O_MAX_TOKENS),data)
 a=tokens>ROUTER_FP32_MAX_TOKENS
 c,stream,j=_s2g_boundary(state["attn_boundary"],data["stream"],m,not a,early=True)
 s2b=s2b_pool_route(c,data,state)if a else None
 if s2b is not None:
  h,topk_weights,topk_ids,b=s2b
 elif a:
  t=torch.mm(c,state["pool_router"].t(),out_dtype=torch.float32)
  h,topk_weights,topk_ids,b=_s2g_route_norm(t,state,data["local_start"])
 else:
  h,topk_weights,topk_ids,b=_s2s_pool_route(c,j,data,state)
 q=b
 expert_output=_experts(h,topk_weights,q,state)
 if tokens<=SLICED_UNPOOL_MAX_TOKENS:
  e=_s2s_proj("unpooler",expert_output,state,lambda:_s1d_unpool_sliced(expert_output,state))
 else:
  r=s2b_route(state,tokens,"unpooler")
  e=_s2g_unpool(r,expert_output)if r else _gemm(expert_output,dense["unpooler"])
 g,stream,_=_s2g_boundary(state["ffn_boundary"],stream,e,False)
 return g,stream,topk_ids
import triton
import triton.language as tl
@triton.jit
def _route_kernel(LOGITS,BIAS,START,W,IDS,LOCAL,STRIDE:tl.constexpr=256,LO:tl.constexpr=0):
 token=tl.program_id(0)
 experts=tl.arange(0,256)
 slots=tl.arange(0,8)
 logits=tl.load(LOGITS+token*STRIDE+experts).to(tl.float32)
 if LO:
  logits+=tl.load(LOGITS+token*STRIDE+LO+experts)
 scores=1.0/(1.0+tl.exp(-logits*0.1767766952966369))
 biased=scores+tl.load(BIAS+experts)
 picked=tl.full((8,),0.0,tl.float32)
 ids=tl.full((8,),0,tl.int32)
 for slot in tl.static_range(8):
  best=tl.max(biased,0)
  expert=tl.min(tl.where(biased==best,experts,2147483647),0)
  weight=tl.sum(tl.where(experts==expert,scores,0.0),0)
  picked=tl.where(slots==slot,weight,picked)
  ids=tl.where(slots==slot,expert,ids)
  biased=tl.where(experts==expert,-float("inf"),biased)
 picked=picked/(tl.sum(picked,0)+1.0e-15)
 local=(ids-tl.load(START)+256)%256
 local=tl.where(local<32,local,-1)
 tl.store(W+token*8+slots,picked)
 tl.store(IDS+token*8+slots,ids)
 tl.store(LOCAL+token*8+slots,local)
def _decode_route2(pooled,bias,local_start):
 tokens=pooled.shape[0]
 a=torch.empty((tokens,8),device=pooled.device,dtype=torch.float32)
 c=torch.empty((tokens,8),device=pooled.device,dtype=torch.int32)
 b=torch.empty_like(c)
 _route_kernel[(tokens,)](pooled[:,D_EXPERT:],bias,local_start,a,c,b,STRIDE=pooled.stride(0),LO=N_EXPERTS,num_warps=1)
 return a,c,b
@triton.jit
def _expert_input_norm_kernel(X,W,O,XS:tl.constexpr=4096):
 token=tl.program_id(0)
 d=tl.arange(0,4096)
 x=tl.load(X+token*XS+d).to(tl.bfloat16).to(tl.float32)
 effective=tl.load(W+d).to(tl.float32)
 normalized=(x*tl.rsqrt(tl.sum(x*x,0)/4096+1.0e-5)).to(tl.bfloat16).to(tl.float32)
 result=(normalized*effective).to(tl.bfloat16)
 tl.store(O+token*4096+d,result)
def _decode_expert_input_norm(x,state):
 out=torch.empty((x.shape[0],D_EXPERT),device=x.device,dtype=torch.bfloat16)
 _expert_input_norm_kernel[(x.shape[0],)](x,state["pre_expert_w"],out,XS=x.stride(0),num_warps=8)
 return out
def prepare(weights):
 a=_prepare_sglang(weights)
 a["router_bias"]=weights["router_bias"].contiguous()
 prepare_experts_large(weights,a)
 _s1d_prepare(weights,a)
 prepare_experts_small(weights,a)
 a["pool_router"]=torch.cat((weights["pooler"],a["router_hi_t"].t(),a["router_lo_t"].t())).contiguous()
 a["pre_expert_w"]=a["pre_expert_norm"]._get_effective_weight().detach().to(torch.bfloat16)
 s2b_prepare(weights,a)
 _s2s_prepare(weights,a)
 s3q_q8f_prepare(a)
 return a
"""Fused Q/K normalization, RoPE, FP8 conversion and cache update around FA3."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from sgl_kernel.flash_attn import flash_attn_with_kvcache
@triton.jit
def _s1_prepare(QKV,Q,KC,VC,POS,LOC,KS,VS,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,THETA:tl.constexpr,W:tl.constexpr):
 token=tl.program_id(0)
 h=tl.program_id(1)*4+tl.arange(0,4)
 d=tl.arange(0,D)
 x=tl.load(QKV+token*W+h[:,None]*D+d[None,:],h[:,None]<HQ+HK,0).to(tl.float32)
 x=x*tl.rsqrt(tl.sum(x*x,1)/D+1.0e-5)[:,None]
 if THETA>0:
  other=tl.load(QKV+token*W+h[:,None]*D+(d[None,:]^1),h[:,None]<HQ+HK,0).to(tl.float32)
  norm=tl.rsqrt(tl.sum(other*other,1)/D+1.0e-5)
  other=other*norm[:,None]
  p=tl.load(POS+token).to(tl.float32)
  angle=p*tl.exp((-tl.log(THETA)/D)*(d//2*2).to(tl.float32))
  c=libdevice.cos(angle);s=libdevice.sin(angle)
  x=x*c[None,:]+tl.where(d[None,:]%2==0,-other,other)*s[None,:]
 x=x.to(tl.bfloat16).to(tl.float32)
 tl.store(Q+(token*HQ+h[:,None])*D+d[None,:],x.to(tl.float8e4nv),h[:,None]<HQ)
 row=tl.load(LOC+token)
 kscale=tl.load(KS);vscale=tl.load(VS)
 off=(row*HK+(h[:,None]-HQ))*D+d[None,:]
 tl.store(KC+off,(x/kscale).to(tl.float8e4nv),(h[:,None]>=HQ)&(h[:,None]<HQ+HK))
 v=tl.load(QKV+token*W+(h[:,None]+HK)*D+d[None,:],(h[:,None]>=HQ)&(h[:,None]<HQ+HK),0).to(tl.float32)
 tl.store(VC+off,(v/vscale).to(tl.float8e4nv),(h[:,None]>=HQ)&(h[:,None]<HQ+HK))
@triton.jit
def _s1_finish(A,QKV,O,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,W:tl.constexpr):
 t=tl.program_id(0);h=tl.program_id(1)*4+tl.arange(0,4);d=tl.arange(0,D)
 a=tl.load(A+(t*HQ+h[:,None])*D+d[None,:],h[:,None]<HQ,0).to(tl.float32)
 a=a*tl.rsqrt(tl.sum(a*a,1)/D+1.0e-5)[:,None]
 g=tl.load(QKV+t*W+(HQ+2*HK+h[:,None])*D+d[None,:],h[:,None]<HQ,0).to(tl.float32)
 tl.store(O+(t*HQ+h[:,None])*D+d[None,:],a/(1.0+tl.exp(-g)),h[:,None]<HQ)
def _s1_fa3(data):
 c=data['config'];b=c['batch'];l=c['q_len'];g=c['num_q_heads'];j=c['num_kv_heads'];d=c['head_dim'];t=b*l
 q=torch.empty((t,g,d),device=data['qkv'].device,dtype=torch.float8_e4m3fn)
 _s1_prepare[(t,triton.cdiv(g+j,4))](data['qkv'],q,data['k_cache'],data['v_cache'],data['positions'],data['cache_loc'],data['k_scale'],data['v_scale'],g,j,d,c['rope_theta'],data['qkv'].shape[-1],num_warps=4)
 e={}
 if c['kv_scale']!=1.0:
  e={'k_descale':data['k_scale'].reshape(1,1).expand(b,j),'v_descale':data['v_scale'].reshape(1,1).expand(b,j)}
 a=flash_attn_with_kvcache(q=q,k_cache=data['k_cache'],v_cache=data['v_cache'],page_table=data['page_table'],cache_seqlens=data['cache_seqlens'],cu_seqlens_q=data['cu_seqlens_q'],max_seqlen_q=l,softmax_scale=c['sm_scale']*c['qk_scale_factor'],causal=True,window_size=(c['window']-1,0)if c['window']else(-1,-1),scheduler_metadata=data['scheduler_metadata'],**e)
 if isinstance(a,tuple):a=a[0]
 out=torch.empty((b,l,g*d),device=q.device,dtype=torch.bfloat16)
 _s1_finish[(t,triton.cdiv(g,4))](a,data['qkv'],out,g,j,d,data['qkv'].shape[-1],num_warps=4)
 return out
import json
print('OKC_RUNTIME '+json.dumps({'torch':torch.__version__,'triton':triton.__version__,'cuda':torch.version.cuda}),flush=True)
@triton.jit
def _s1_partials(Q,KC,VC,TABLE,SEQ,POS,KS,VS,P,M,Z,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,L:tl.constexpr,PAGE:tl.constexpr,TSTRIDE:tl.constexpr,WINDOW:tl.constexpr,SCALE:tl.constexpr,SPLITS:tl.constexpr,CHUNK:tl.constexpr,BN:tl.constexpr,BM:tl.constexpr):
 b=tl.program_id(0);kh=tl.program_id(1);split=tl.program_id(2)
 m=tl.arange(0,BM);d=tl.arange(0,D);n=tl.arange(0,BN)
 group=HQ//HK;j=m//group;qh=kh*group+m%group
 q=tl.load(Q+((b*L+j[:,None])*HQ+qh[:,None])*D+d[None,:],j[:,None]<L,0.0)
 seq=tl.load(SEQ+b)
 maxp=seq+L-1
 first=tl.maximum(0,seq-WINDOW+1)if WINDOW>0 else 0
 end=maxp+1
 at=first+split*CHUNK
 rowmax=tl.full((BM,),float('-inf'),tl.float32);den=tl.full((BM,),0.0,tl.float32);acc=tl.full((BM,D),0.0,tl.float32)
 for block in range(CHUNK//BN):
  idx=at+block*BN+n
  phys=tl.load(TABLE+b*TSTRIDE+idx//PAGE,idx<end,0)
  rows=phys*PAGE+idx%PAGE
  k=tl.trans(tl.load(KC+(rows[:,None]*HK+kh)*D+d[None,:],idx[:,None]<end,0.0,cache_modifier=".cg"))
  v=tl.load(VC+(rows[:,None]*HK+kh)*D+d[None,:],idx[:,None]<end,0.0,cache_modifier=".cg").to(tl.bfloat16)
  logits=tl.dot(q,k)*SCALE*tl.load(KS)
  valid=(idx[None,:]<=seq+j[:,None])&(j[:,None]<L)&(idx[None,:]<end)
  if WINDOW>0:valid=valid&(idx[None,:]>seq+j[:,None]-WINDOW)
  logits=tl.where(valid,logits,float('-inf'))
  newmax=tl.maximum(rowmax,tl.max(logits,1))
  safe=tl.where(newmax==float('-inf'),0.0,newmax)
  alpha=tl.exp(rowmax-safe)
  prob=tl.exp(logits-safe[:,None])
  den=den*alpha+tl.sum(prob,1)
  acc=acc*alpha[:,None]+tl.dot(prob.to(tl.bfloat16),v)
  rowmax=newmax
 off=((b*HK+kh)*SPLITS+split)*BM+m
 tl.store(M+off,rowmax)
 tl.store(Z+off,den)
 tl.store(P+off[:,None]*D+d[None,:],acc*tl.load(VS))
@triton.jit
def _s1_reduce(P,M,Z,QKV,O,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,L:tl.constexpr,W:tl.constexpr,SPLITS:tl.constexpr,BM:tl.constexpr,BS:tl.constexpr):
 b=tl.program_id(0);h=tl.program_id(1);j=tl.program_id(2)
 s=tl.arange(0,BS);d=tl.arange(0,D);group=HQ//HK;kh=h//group;r=j*group+h%group
 off=((b*HK+kh)*SPLITS+s)*BM+r
 mx=tl.load(M+off,s<SPLITS,float('-inf'));den=tl.load(Z+off,s<SPLITS,0)
 scale=tl.exp(mx-tl.max(mx,0));denom=tl.sum(den*scale,0)
 val=tl.load(P+off[:,None]*D+d[None,:],s[:,None]<SPLITS,0)
 a=tl.sum(val*scale[:,None],0)/denom
 a=a.to(tl.bfloat16).to(tl.float32)
 a=a*tl.rsqrt(tl.sum(a*a,0)/D+1.0e-5)
 gate=tl.load(QKV+(b*L+j)*W+(HQ+2*HK+h)*D+d).to(tl.float32)
 tl.store(O+((b*L+j)*HQ+h)*D+d,a/(1.0+tl.exp(-gate)))
@triton.jit
def _s1_rope_tile(x,other,pos,dd,D:tl.constexpr,THETA:tl.constexpr):
 angle=pos.to(tl.float32)*tl.exp((-tl.log(THETA)/D)*(dd//2*2).to(tl.float32))
 a=angle.to(tl.float64)
 r=(a-tl.floor(a*0.15915494309189535+0.5)*6.283185307179586).to(tl.float32)
 return x*libdevice.fast_cosf(r)[None,:]+tl.where(dd[None,:]%2==0,-other,other)*libdevice.fast_sinf(r)[None,:]
@triton.jit
def _s1_tile(q,k,v,live,rowmax,den,acc,scale,PV8:tl.constexpr=False):
 s=tl.dot(q,tl.trans(k))*scale
 s=tl.where(live[None,:],s,float('-inf'))
 newmax=tl.maximum(rowmax,tl.max(s,1))
 safe=tl.where(newmax==float('-inf'),0.0,newmax)
 alpha=tl.exp(rowmax-safe)
 p=tl.exp(s-safe[:,None])
 den=den*alpha+tl.sum(p,1)
 if PV8:
  acc=acc*alpha[:,None]+tl.dot(p.to(tl.float8e4nv),v)
 else:
  acc=acc*alpha[:,None]+tl.dot(p.to(tl.bfloat16),v.to(tl.bfloat16))
 return newmax,den,acc
@triton.jit
def _s1_fdec(QKV,POS,LOC,KC,VC,TABLE,SEQ,KS,VS,P,M,Z,THETA:tl.constexpr,WINDOW:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,W:tl.constexpr,TSTRIDE:tl.constexpr,PAGE:tl.constexpr,SCALE:tl.constexpr,SPLITS:tl.constexpr,CHUNK:tl.constexpr,BN:tl.constexpr,PREF:tl.constexpr,PV8:tl.constexpr):
 b=tl.program_id(0);split=tl.program_id(1)
 tl.extra.cuda.gdc_launch_dependents()
 G:tl.constexpr=HQ//HK
 DK:tl.constexpr=HK*D
 r=tl.arange(0,HQ);c=tl.arange(0,DK);n=tl.arange(0,BN)
 own=(c[None,:]//D)==(r[:,None]//G)
 x=tl.load(QKV+b*W+r[:,None]*D+(c[None,:]%D)).to(tl.float32)
 x=tl.where(own,x,0.0)
 rstd=tl.rsqrt(tl.sum(x*x,1)/D+1.0e-5)[:,None]
 x=x*rstd
 if THETA>0:
  pos=tl.load(POS+b)
  other=tl.load(QKV+b*W+r[:,None]*D+((c[None,:]%D)^1)).to(tl.float32)
  x=_s1_rope_tile(x,tl.where(own,other,0.0)*rstd,pos,c%D,D,THETA)
 q=x.to(tl.bfloat16).to(tl.float8e4nv)
 seq=tl.load(SEQ+b)
 ks=tl.load(KS);vs=tl.load(VS)
 rowmax=tl.full((HQ,),float('-inf'),tl.float32)
 den=tl.full((HQ,),0.0,tl.float32)
 acc=tl.full((HQ,DK),0.0,tl.float32)
 first=tl.maximum(0,seq-WINDOW+1)if WINDOW>0 else 0
 start=first+split*CHUNK
 if split<SPLITS-1:
  if start<seq:
   if PREF==0:
    for blk in range(CHUNK//BN):
     idx=start+blk*BN+n
     live=idx<seq
     phys=tl.load(TABLE+b*TSTRIDE+idx//PAGE,live,0)
     rows=phys*PAGE+idx%PAGE
     k=tl.load(KC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
     v=tl.load(VC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
     rowmax,den,acc=_s1_tile(q,k,v,live,rowmax,den,acc,SCALE*ks,PV8)
   elif PREF==1:
    idx=start+n
    live=idx<seq
    phys=tl.load(TABLE+b*TSTRIDE+idx//PAGE,live,0)
    for blk in range(CHUNK//BN):
     rows=phys*PAGE+idx%PAGE
     k=tl.load(KC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
     v=tl.load(VC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
     idx2=idx+BN
     live2=(idx2<seq)&(blk+1<CHUNK//BN)
     phys=tl.load(TABLE+b*TSTRIDE+idx2//PAGE,live2,0)
     rowmax,den,acc=_s1_tile(q,k,v,live,rowmax,den,acc,SCALE*ks,PV8)
     idx=idx2;live=live2
   else:
    idx=start+n
    live=idx<seq
    phys=tl.load(TABLE+b*TSTRIDE+idx//PAGE,live,0)
    rows=phys*PAGE+idx%PAGE
    k=tl.load(KC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
    v=tl.load(VC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
    idx2=idx+BN
    live2=(idx2<seq)&(CHUNK//BN>1)
    phys=tl.load(TABLE+b*TSTRIDE+idx2//PAGE,live2,0)
    for blk in range(CHUNK//BN):
     rows2=phys*PAGE+idx2%PAGE
     k2=tl.load(KC+rows2[:,None]*DK+c[None,:],live2[:,None],0.0,cache_modifier='.cg')
     v2=tl.load(VC+rows2[:,None]*DK+c[None,:],live2[:,None],0.0,cache_modifier='.cg')
     idx3=idx2+BN
     live3=(idx3<seq)&(blk+2<CHUNK//BN)
     phys=tl.load(TABLE+b*TSTRIDE+idx3//PAGE,live3,0)
     rowmax,den,acc=_s1_tile(q,k,v,live,rowmax,den,acc,SCALE*ks,PV8)
     k=k2;v=v2;live=live2;live2=live3;idx2=idx3
 else:
  i=tl.arange(0,16);inew=i<1
  xk=tl.load(QKV+(b+i[:,None])*W+HQ*D+c[None,:],inew[:,None],0.0).to(tl.float32)
  lo=c[None,:]<D
  s0=tl.sum(tl.where(lo,xk*xk,0.0),1);s1=tl.sum(tl.where(lo,0.0,xk*xk),1)
  rk=tl.where(lo,tl.rsqrt(s0/D+1.0e-5)[:,None],tl.rsqrt(s1/D+1.0e-5)[:,None])
  xk=xk*rk
  if THETA>0:
   ok2=tl.load(QKV+(b+i[:,None])*W+HQ*D+(c[None,:]^1),inew[:,None],0.0).to(tl.float32)
   xk=_s1_rope_tile(xk,ok2*rk,tl.load(POS+b),c%D,D,THETA)
  kn=(xk/ks).to(tl.float8e4nv)
  vn=(tl.load(QKV+(b+i[:,None])*W+(HQ+HK)*D+c[None,:],inew[:,None],0.0).to(tl.float32)/vs).to(tl.float8e4nv)
  loc=tl.load(LOC+b+i,inew,0)
  tl.store(KC+loc[:,None]*DK+c[None,:],kn,inew[:,None])
  tl.store(VC+loc[:,None]*DK+c[None,:],vn,inew[:,None])
  s=tl.dot(q,tl.trans(kn))*(SCALE*ks)
  s=tl.where(inew[None,:],s,float('-inf'))
  rowmax=tl.max(s,1)
  p=tl.exp(s-rowmax[:,None])
  den=tl.sum(p,1)
  acc=tl.dot(p.to(tl.bfloat16),vn.to(tl.bfloat16))
 off=(b*SPLITS+split)*HQ+r
 tl.store(M+off,rowmax)
 tl.store(Z+off,den)
 tl.store(P+off[:,None]*D+(c[None,:]%D),acc*vs,own)
@triton.jit
def _s1_fred(P,M,Z,QKV,O,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,W:tl.constexpr,SPLITS:tl.constexpr,BS:tl.constexpr):
 b=tl.program_id(0);h=tl.program_id(1)
 tl.extra.cuda.gdc_wait()
 s=tl.arange(0,BS);d=tl.arange(0,D)
 off=(b*SPLITS+s)*HQ+h
 mx=tl.load(M+off,s<SPLITS,float('-inf'));den=tl.load(Z+off,s<SPLITS,0)
 scale=tl.exp(mx-tl.max(mx,0));denom=tl.sum(den*scale,0)
 val=tl.load(P+off[:,None]*D+d[None,:],s[:,None]<SPLITS,0)
 a=tl.sum(val*scale[:,None],0)/denom
 a=a.to(tl.bfloat16).to(tl.float32)
 a=a*tl.rsqrt(tl.sum(a*a,0)/D+1.0e-5)
 gate=tl.load(QKV+b*W+(HQ+2*HK+h)*D+d).to(tl.float32)
 tl.store(O+(b*HQ+h)*D+d,a/(1.0+tl.exp(-gate)))
S1_FCFG=[(1,(384,128,4,2,1,1)),(8,(512,128,4,2,1,1)),(16,(1024,128,4,2,1,1)),(1<<30,(2048,128,4,2,1,1))]
S1_SCFG=[(16,(128,128,4,2,1,1)),(1<<30,(512,128,4,2,1,1))]
def _s1_full_decode(data):
 c=data['config'];b=c['batch'];h=c['num_q_heads'];A=c['num_kv_heads'];d=c['head_dim']
 j=data['qkv'].device;w=data['qkv'].shape[-1]
 cfg=S1_SCFG if c['window']else S1_FCFG
 e,D,nw,E,x,C,*B=next(v for top,v in cfg if b<=top)
 t={'maxnreg':B[0]}if B else{}
 m=c['window']-1 if c['window']else data['page_table'].shape[1]*c['page_size']
 a=triton.cdiv(m,e)+1
 q=torch.empty((b,a,h,d),device=j,dtype=torch.float32)
 u=torch.empty((b,a,h),device=j,dtype=torch.float32);z=torch.empty_like(u)
 _s1_fdec[(b,a)](data['qkv'],data['positions'],data['cache_loc'],data['k_cache'],data['v_cache'],data['page_table'],data['seq_lens'],data['k_scale'],data['v_scale'],q,u,z,c['rope_theta'],c['window'],h,A,d,w,data['page_table'].shape[1],c['page_size'],c['sm_scale']*c['qk_scale_factor'],a,e,D,x,C,num_warps=nw,num_stages=E,**t)
 out=torch.empty((b,1,h*d),device=j,dtype=torch.bfloat16)
 _s1_fred[(b,h)](q,u,z,data['qkv'],out,h,A,d,w,a,triton.next_power_of_2(a),num_warps=4,launch_pdl=True)
 return out
def _s1_base_kernel_fn(data):
 c=data['config']
 if c['q_len']==1 and c['num_kv_heads']==2 and c['head_dim']==64:return _s1_full_decode(data)
 c=data['config']
 if c['q_len']>1 and((not c['window']and(c['batch']>1 or data['page_table'].shape[1]*c['page_size']>131072))or(c['window']and c['batch']>=8)):return _s1_fa3(data)
 b=c['batch'];l=c['q_len'];h=c['num_q_heads'];g=c['num_kv_heads'];d=c['head_dim'];t=b*l
 m=data['qkv'].device;w=data['qkv'].shape[-1]
 q=torch.empty((t,h,d),device=m,dtype=torch.float8_e4m3fn)
 _s1_prepare[(t,triton.cdiv(h+g,4))](data['qkv'],q,data['k_cache'],data['v_cache'],data['positions'],data['cache_loc'],data['k_scale'],data['v_scale'],h,g,d,c['rope_theta'],w,num_warps=4)
 j=(256 if b>=32 else 128)if c['window']else(512 if b==1 else 1024)
 u=min(data['page_table'].shape[1]*c['page_size'],c['window']+l-1)if c['window']else data['page_table'].shape[1]*c['page_size']
 a=triton.cdiv(u,j);y=max(16,triton.next_power_of_2(l*(h//g)))
 x=torch.empty((b,g,a,y,d),device=m,dtype=torch.float32)
 B=torch.empty((b,g,a,y),device=m,dtype=torch.float32);z=torch.empty_like(B)
 _s1_partials[(b,g,a)](q,data['k_cache'],data['v_cache'],data['page_table'],data['seq_lens'],data['positions'],data['k_scale'],data['v_scale'],x,B,z,h,g,d,l,c['page_size'],data['page_table'].shape[1],c['window'],c['sm_scale']*c['qk_scale_factor'],a,j,128,y,num_warps=4,num_stages=2)
 out=torch.empty((b,l,h*d),device=m,dtype=torch.bfloat16)
 _s1_reduce[(b,h,l)](x,B,z,data['qkv'],out,h,g,d,l,w,a,y,triton.next_power_of_2(a),num_warps=4)
 return out
cx_freq_cache_d16q_d16s={}
def cx_freq_d16q_d16s(theta):
 if theta not in cx_freq_cache_d16q_d16s:
  a=1.0/(theta**(torch.arange(0,64,2,dtype=torch.int64).float()/64))
  cx_freq_cache_d16q_d16s[theta]=[float(x)for x in a.tolist()]
 return cx_freq_cache_d16q_d16s[theta]
import cutlass as cx16_cutlass
import cutlass.cute as cx16_cute
import cutlass.utils as cx16_cutils
from cutlass import Int32 as CxI32,Float32 as CxF32,Int64 as CxI64
from cutlass._mlir.dialects import llvm as cx16_llvm
from cutlass.cutlass_dsl import T as cx16_T
def cx16_ri_v16f(x):
 return CxI32(x).ir_value()
def cx16_rl_v16f(x):
 return CxI64(x).ir_value()
def cx16_asm_v16f(rts,s,cons,args,side=True):
 a=dict(has_side_effects=side,is_align_stack=False,asm_dialect=cx16_llvm.AsmDialect.AD_ATT)
 if not rts:
  cx16_llvm.inline_asm(None,args,s,cons,**a)
  return None
 if len(rts)==1:
  return[cx16_llvm.inline_asm(rts[0],args,s,cons,**a)]
 st=cx16_llvm.StructType.get_literal(rts)
 r=cx16_llvm.inline_asm(st,args,s,cons,**a)
 return[cx16_llvm.extractvalue(rts[i],r,[i])for i in range(len(rts))]
def cx16_i1_v16f(s,cons,args,side=False):
 return CxI32(cx16_asm_v16f([cx16_T.i32()],s,cons,args,side)[0])
def cx16_sel_v16f(c,a,b):
 return cx16_i1_v16f("{ .reg .pred cxp; setp.ne.s32 cxp, $1, 0; selp.b32 $0, $2, $3, cxp; }","=r,r,r,r",[cx16_ri_v16f(c),cx16_ri_v16f(a),cx16_ri_v16f(b)])
def cx16_ldg_s32_v16f(base,idx):
 return cx16_i1_v16f("{ .reg .b64 cxa; mul.wide.s32 cxa, $2, 4; add.s64 cxa, cxa, $1; ld.global.nc.s32 $0, [cxa]; }","=r,l,r",[cx16_rl_v16f(base),cx16_ri_v16f(idx)],True)
import cutlass.utils as cx_cutlass_utils
import cutlass.cute as cx_cute
from cutlass import Float32 as cx_F32,Int32 as cx_I32,Int64 as cx_I64
from cutlass.cutlass_dsl import T as cx_T
from cutlass._mlir.dialects import llvm as cx_llvm
import struct as cx_v32c_struct
CX_V32C_STAGE_v32f=16384
CX_V32C_VTST_v32f=18432
CX_V32C_VTH_v32f=9216
CX_V32C_OFF_VR_v32f=65536
CX_V32C_OFF_VT_v32f=131072
CX_V32C_OFF_BAR_v32f=221184
CX_V32C_OFF_PRE_v32f=221248
def cx_v32c_irv_v32f(v):
    if isinstance(v,bool):
        v=cx_I32(int(v))
    elif isinstance(v,int):
        v=cx_I32(v)
    elif isinstance(v,float):
        v=cx_F32(v)
    if hasattr(v,'ir_value'):
        return v.ir_value()
    return v
def cx_v32c_asm_v32f(ret,args,s,cons,side=True):
    return cx_llvm.inline_asm(ret,[cx_v32c_irv_v32f(a)for a in args],s,cons,has_side_effects=side,is_align_stack=False,asm_dialect=cx_llvm.AsmDialect.AD_ATT)
def cx_v32c_r32_v32f(args,s,cons,side=True):
    return cx_I32(cx_v32c_asm_v32f(cx_T.i32(),args,s,cons,side))
def cx_v32c_f32_v32f(args,s,cons,side=False):
    return cx_F32(cx_v32c_asm_v32f(cx_T.f32(),args,s,cons,side))
def cx_v32c_r64_v32f(args,s,cons,side=False):
    return cx_I64(cx_v32c_asm_v32f(cx_T.i64(),args,s,cons,side))
def cx_v32c_void_v32f(args,s,cons):
    cx_v32c_asm_v32f(None,args,s,cons,True)
def cx_v32c_multi_v32f(n,ty,args,s,cons,side=True):
    st=cx_llvm.StructType.get_literal([ty]*n)
    r=cx_v32c_asm_v32f(st,args,s,cons,side)
    return[cx_llvm.extractvalue(ty,r,[i])for i in range(n)]
_cx_d36_v32f=','.join('$%d'%i for i in range(36))
CX_V32C_C_F36_v32f=','.join(['=f']*36)+','+','.join(str(i)for i in range(36))
def cx_v32c_i64_v32f(x):
    return cx_v32c_r64_v32f([x],'cvt.s64.s32 $0, $1;','=l,r',False)
def cx_v32c_lds_v32f(a):
    return cx_v32c_r32_v32f([a],'ld.shared.s32 $0, [$1];','=r,r',True)
def cx_v32c_sts_v32f(a,v):
    cx_v32c_void_v32f([a,v],'st.shared.s32 [$0], $1;','r,r')
def cx_v32c_sts4_v32f(a,x,y,z,w):
    cx_v32c_void_v32f([a,x,y,z,w],'st.shared.v4.u32 [$0], {$1, $2, $3, $4};','r,r,r,r,r')
def cx_v32c_ld_seq_v32f(a,is64):
    return cx_v32c_r32_v32f([a,is64],'{ .reg .pred p; .reg .s64 x; setp.ne.s32 p, $2, 0; @p ld.global.nc.s64 x, [$1]; ' '@p cvt.u32.u64 $0, x; @!p ld.global.nc.s32 $0, [$1]; }','=r,l,r',True)
def cx_v32c_ldf_v32f(a):
    return cx_v32c_f32_v32f([a],'ld.global.nc.f32 $0, [$1];','=f,l',True)
def cx_v32c_policy_v32f():
    return cx_v32c_r64_v32f([],'createpolicy.fractional.L2::evict_first.b64 $0, 1.0;','=l',True)
def cx_v32c_commit_v32f():
    cx_v32c_void_v32f([],'cp.async.commit_group;','')
def cx_v32c_cpwait1_v32f():
    cx_v32c_void_v32f([],'cp.async.wait_group 1;','')
def cx_v32c_cpwait_all_v32f():
    cx_v32c_void_v32f([],'cp.async.wait_all;','')
def cx_v32c_shfl_v32f(v,src):
    return cx_v32c_r32_v32f([v,src],'shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;','=r,r,r',True)
def cx_v32c_bfly_v32f(v,m):
    return cx_v32c_f32_v32f([v],'shfl.sync.bfly.b32 $0, $1, %d, 31, 0xffffffff;'%m,'=f,f',True)
def cx_v32c_bar0_v32f():
    cx_v32c_void_v32f([],'bar.sync 0;','')
def cx_v32c_mbar_init_v32f(a,c):
    cx_v32c_void_v32f([a,c],'mbarrier.init.shared::cta.b64 [$0], $1;','r,r')
def cx_v32c_mbar_arrive_v32f(a):
    cx_v32c_void_v32f([a],'{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [$0]; }','r')
def cx_v32c_mbar_wait_v32f(a,par):
    cx_v32c_void_v32f([a,par],'{ .reg .pred p; CXV32CW: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; ' '@!p bra CXV32CW; }','r,r')
def cx_v32c_fence_async_v32f():
    cx_v32c_void_v32f([],'fence.proxy.async.shared::cta;','')
def cx_v32c_wgfence_v32f():
    cx_v32c_void_v32f([],'wgmma.fence.sync.aligned;','')
def cx_v32c_wgcommit_v32f():
    cx_v32c_void_v32f([],'wgmma.commit_group.sync.aligned;','')
def cx_v32c_wgwait0_v32f():
    cx_v32c_void_v32f([],'wgmma.wait_group.sync.aligned 0;','')
def cx_v32c_pdl_launch_v32f():
    cx_v32c_void_v32f([],'griddepcontrol.launch_dependents;','')
def cx_v32c_prmt_v32f(a,b,sel):
    return cx_v32c_r32_v32f([a,b],'prmt.b32 $0, $1, $2, %d;'%sel,'=r,r,r',False)
def cx_v32c_imin_v32f(a,b):
    return cx_v32c_r32_v32f([a,b],'min.s32 $0, $1, $2;','=r,r,r',False)
def cx_v32c_imax_v32f(a,b):
    return cx_v32c_r32_v32f([a,b],'max.s32 $0, $1, $2;','=r,r,r',False)
def cx_v32c_lt_v32f(a,b):
    return cx_v32c_r32_v32f([a,b],'{ .reg .pred p; setp.lt.s32 p, $1, $2; selp.s32 $0, 1, 0, p; }','=r,r,r',False)
def cx_v32c_fma_v32f(a,b,c):
    return cx_v32c_f32_v32f([a,b,c],'fma.rn.f32 $0, $1, $2, $3;','=f,f,f,f')
def cx_v32c_pk4_v32f(a,b,c,d):
    return cx_v32c_r32_v32f([a,b,c,d],'{ .reg .b16 rl, rh; cvt.rn.satfinite.e4m3x2.f32 rl, $2, $1; ' 'cvt.rn.satfinite.e4m3x2.f32 rh, $4, $3; mov.b32 $0, {rl, rh}; }','=r,f,f,f,f',False)
CX_V32C_MK_v32f=getattr(cx_cute,'make_rmem_tensor',None)or getattr(cx_cute,'make_fragment')
def cx_v32c_mkfrag_v32f(n):
    return CX_V32C_MK_v32f(cx_cute.make_layout(n),cx_F32)
def cx_v32c_init_bars_v32f(fullb,emptyb):
    for s in range(4):
        cx_v32c_mbar_init_v32f(fullb+s*8,128)
        cx_v32c_mbar_init_v32f(emptyb+s*8,256)
def cx_v32c_ones_v32f(sb,i):
    o1=0x38383838
    cx_v32c_sts4_v32f(sb+CX_V32C_OFF_VT_v32f+(i>>7)*CX_V32C_VTST_v32f+((i>>6)&1)*CX_V32C_VTH_v32f+8192+(i&63)*16,o1,o1,o1,o1)
def cx_v32c_fence_o_v32f(o):
    a=cx_v32c_multi_v32f(36,cx_T.f32(),[o[i]for i in range(36)],'',CX_V32C_C_F36_v32f,True)
    for i in range(36):
        o[i]=cx_F32(a[i])
def cx_v32c_zero_v32f(o):
    for i in range(36):
        o[i]=cx_F32(0.0)
CX_V32R_S_CP2_v32f=('{ .reg .pred cxp; .reg .b32 cxr, cxn; .reg .b64 cxa, cxka, cxva; setp.lt.s32 cxp, $2, 0; ' 'selp.b32 cxn, 0, 16, cxp; max.s32 cxr, $2, 0; mul.wide.u32 cxa, cxr, 128; ' 'add.s64 cxka, cxa, $3; add.s64 cxva, cxa, $4; ' 'cp.async.cg.shared.global.L2::cache_hint [$0], [cxka], 16, cxn, $5; ' 'cp.async.cg.shared.global.L2::cache_hint [$1], [cxva], 16, cxn, $5; }')
def cx_v32r_ld_pt_v32f(a,pred):
    return cx_v32c_r32_v32f([a,pred],'{ .reg .pred p; setp.ne.s32 p, $2, 0; mov.b32 $0, -1; @p ld.global.nc.s32 $0, [$1]; }','=r,l,r',True)
def cx_v32r_warpsync_v32f():
    cx_v32c_void_v32f([],'bar.warp.sync -1;','')
def cx_v32r_ldsm4t_v32f(a):
    return[cx_I32(v)for v in cx_v32c_multi_v32f(4,cx_T.i32(),[a],'ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];','=r,=r,=r,=r,r',True)]
def cx_v32r_stsm4_v32f(a,x,y,z,w):
    cx_v32c_void_v32f([a,x,y,z,w],'stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};','r,r,r,r,r')
def cx_v32r_issue_v32f(kd,vd,ph,warp,lane,kcl,vcl,pol):
    e=lane&7
    b=lane>>3
    for k in range(8):
        r=b+4*k
        c=cx_v32c_shfl_v32f(ph,r)
        a=(warp*32+r)*128+((e^(b+4*(k&1)))<<4)
        cx_v32c_void_v32f([kd+a,vd+a,c,kcl,vcl,pol],CX_V32R_S_CP2_v32f,'r,r,r,l,l,l')
def cx_v32r_trans_v32f(vr,vt,ldoff,stoff,lr):
    # each warp transposes its own 32 keys: ldmatrix.trans (keys x dim pairs) -> byte prmt -> stmatrix into V^T
    for h in range(2):
        rs=[]
        for a in range(4):
            c=4*h+a
            rs.append(cx_v32r_ldsm4t_v32f(vr+ldoff+((lr^c)<<4)))
        for a in range(4):
            R=rs[a]
            e=cx_v32c_prmt_v32f(R[0],R[1],0x6420)
            j=cx_v32c_prmt_v32f(R[0],R[1],0x7531)
            g=cx_v32c_prmt_v32f(R[2],R[3],0x6420)
            o1=cx_v32c_prmt_v32f(R[2],R[3],0x7531)
            cx_v32r_stsm4_v32f(vt+h*CX_V32C_VTH_v32f+a*2048+stoff,e,j,g,o1)
CX_R32_PAD_v32f=320
CX_R32_RL_OFF_v32f=CX_V32C_OFF_PRE_v32f+320
def cx_r32_bcount_v32f(x):
    return cx_v32c_r32_v32f([x],'{ .reg .pred p; .reg .b32 t; setp.ne.s32 p, $1, 0; ' 'vote.sync.ballot.b32 t, p, 0xffffffff; popc.b32 $0, t; }','=r,r',True)
def cx_r32_redux_v32f(x):
    return cx_v32c_r32_v32f([x],'redux.sync.add.s32 $0, $1, 0xffffffff;','=r,r',True)
def cx_p32_bfl_v32f_v32f(u):
    return cx_v32c_f32_v32f([u],'{ .reg .b32 cxt; shl.b32 cxt, $1, 16; mov.b32 $0, cxt; }','=f,r')
def cx_p32_bfh_v32f_v32f(u):
    return cx_v32c_f32_v32f([u],'{ .reg .b32 cxt; and.b32 cxt, $1, -65536; mov.b32 $0, cxt; }','=f,r')
def cx_p32_rsqrt_v32f_v32f(x):
    return cx_v32c_f32_v32f([x],'rsqrt.approx.ftz.f32 $0, $1;','=f,f')
def cx_p32_bfr_v32f_v32f(x):
    return cx_v32c_f32_v32f([x],'{ .reg .b16 cxh, cxz; .reg .b32 cxu; cvt.rn.bf16.f32 cxh, $1; mov.b16 cxz, 0; ' 'mov.b32 cxu, {cxz, cxh}; mov.b32 $0, cxu; }','=f,f')
def cx_p32_qaddr_v32f_v32f(qkv_a,b,wq,h,g,t,W,j,k):
    a=((b*8+wq*2+j)*W+(h*8+g)*64+t*4+k*16)*2
    return qkv_a+cx_v32c_i64_v32f(a)
def cx_p32_qload_v32f_v32f(qkv_a,b,wq,h,g,t,W):
    c=[]
    for j in range(2):
        for k in range(4):
            a=cx_p32_qaddr_v32f_v32f(qkv_a,b,wq,h,g,t,W,j,k)
            r=cx_v32c_multi_v32f(2,cx_T.i32(),[a],'ld.global.nc.v2.u32 {$0, $1}, [$2];','=r,=r,l',True)
            c.append(cx_I32(r[0]))
            c.append(cx_I32(r[1]))
    return c
def cx_p32_qpref_v32f_v32f(qkv_a,b,wq,h,g,t,W):
    for j in range(2):
        a=cx_p32_qaddr_v32f_v32f(qkv_a,b,wq,h,g,t,W,j,0)
        cx_v32c_void_v32f([a],'prefetch.global.L2 [$0];','l')
CX_N32_NB_OFF_v32f=CX_R32_RL_OFF_v32f+256
CX_N32_ALLOC_v32f=CX_N32_NB_OFF_v32f+16+1024
CX_N32_SMEM_LAUNCH_v32f=CX_N32_ALLOC_v32f+1024
def cx_n32_smem_base_v32f():
    c=cx_cutlass_utils.SmemAllocator()
    b=c.allocate(CX_N32_ALLOC_v32f,byte_alignment=1024)
    if hasattr(b,'iterator'):
        b=b.iterator
    a=b.toint()
    if isinstance(a,cx_I64):
        a=cx_v32c_r32_v32f([a],'{ .reg .u64 x; cvta.to.shared.u64 x, $1; cvt.u32.u64 $0, x; }','=r,l',False)
    return(a+1023)&(-1024)
def cx_n32_i2f_v32f(x):
    return cx_v32c_f32_v32f([x],'cvt.rn.f32.s32 $0, $1;','=f,r')
def cx_n32_rcp_v32f(x):
    return cx_v32c_f32_v32f([x],'div.rn.f32 $0, 0f3F800000, $1;','=f,f')
def cx_n32_ld4_v32f(a):
    return[cx_I32(v)for v in cx_v32c_multi_v32f(4,cx_T.i32(),[a],'ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];','=r,=r,=r,=r,l',True)]
def cx_n32_addr_v32f(base,idx,mul):
    return cx_v32c_r64_v32f([base,idx],'{ .reg .b64 cxt; mul.wide.s32 cxt, $2, %d; add.s64 $0, cxt, $1; }'%mul,'=l,l,r',False)
def cx_n32_sel64_v32f(c,a,b):
    return cx_v32c_r64_v32f([c,a,b],'{ .reg .pred cxp; setp.ne.s32 cxp, $1, 0; selp.b64 $0, $2, $3, cxp; }','=l,r,l,l',False)
def cx_n32_st2_v32f(a,x,y):
    cx_v32c_void_v32f([a,x,y],'st.global.v2.u32 [$0], {$1, $2};','l,r,r')
CX_M32_DHI_v32f=1073741888   # hi word of the wgmma smem descriptor (0x40000040), lo = (addr >> 4) | (1 << 16)
CX_M32_S_PV_v32f=('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $77, 0;\nmov.b32 cxh, %d;\n' 'mov.b64 cxd, {$40, cxh};\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {'%CX_M32_DHI_v32f+_cx_d36_v32f+'}, {$36,$37,$38,$39}, cxd, p, 1, 1;\n}')
CX_M32_C_PV_v32f=','.join(['=f']*36)+',r,r,r,r,r,'+','.join(str(i)for i in range(36))+',r'
def cx_m32_lo_v32f(addr):
    return cx_v32c_r32_v32f([addr],'{ .reg .b32 cxt; shr.u32 cxt, $1, 4; add.u32 $0, cxt, 65536; }','=r,r',False)
def cx_m32_pv_v32f(o,pa,vlo):
    a=[o[i]for i in range(36)]
    cx_v32c_wgfence_v32f()
    for b in range(4):
        a=cx_v32c_multi_v32f(36,cx_T.f32(),pa[b]+[vlo+2*b]+a+[cx_I32(1)],CX_M32_S_PV_v32f,CX_M32_C_PV_v32f,True)
    cx_v32c_wgcommit_v32f()
    for i in range(36):
        o[i]=cx_F32(a[i])
CX_S5_DHI_v32f=CX_M32_DHI_v32f
CX_F16Q_D32_v32f=','.join('$%d'%i for i in range(32))
CX_F16Q_S_QK1_v32f=('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $37, 0;\nmov.b32 cxh, %d;\n' 'mov.b64 cxd, {$36, cxh};\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {'%CX_S5_DHI_v32f+CX_F16Q_D32_v32f+'}, {$32,$33,$34,$35}, cxd, p, 1, 1;\n}')
CX_F16Q_C_QK1_v32f=','.join(['=r']*32)+',r,r,r,r,r,r'
CX_F16Q_S_QK2_v32f=('{\n.reg .pred p;\n.reg .b32 cxh;\n.reg .b64 cxd;\nsetp.ne.b32 p, $69, 0;\nmov.b32 cxh, %d;\n' 'mov.b64 cxd, {$36, cxh};\nwgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {'%CX_S5_DHI_v32f+CX_F16Q_D32_v32f+'}, {$32,$33,$34,$35}, cxd, p, 1, 1;\n}')
CX_F16Q_C_QK2_v32f=','.join(['=r']*32)+',r,r,r,r,r,'+','.join(str(i)for i in range(32))+',r'
CX_F16Q_C_FI32_v32f=','.join(['=r']*32)+','+','.join(str(i)for i in range(32))
CX_F16Q_S_MASK_v32f=('{ .reg .pred cxp, cxq; .reg .b32 cxv; mov.b32 cxv, $1; setp.ge.s32 cxp, $2, $4; ' 'setp.ge.s32 cxq, $3, $4; @cxq and.b32 cxv, cxv, 65535; @cxq or.b32 cxv, cxv, 0xFC000000; ' '@cxp mov.b32 cxv, 0xFC00FC00; mov.b32 $0, cxv; }')
def cx_f16q_mkfragi_v32f(n):
    return CX_V32C_MK_v32f(cx_cute.make_layout(n),cx_I32)
def cx_f16q_qk_issue_v32f(sc,qr,klo):
    cx_v32c_wgfence_v32f()
    a=cx_v32c_multi_v32f(32,cx_T.i32(),[qr[0],qr[1],qr[2],qr[3],klo,cx_I32(0)],CX_F16Q_S_QK1_v32f,CX_F16Q_C_QK1_v32f,True)
    b=cx_v32c_multi_v32f(32,cx_T.i32(),[qr[4],qr[5],qr[6],qr[7],klo+2]+a+[cx_I32(1)],CX_F16Q_S_QK2_v32f,CX_F16Q_C_QK2_v32f,True)
    cx_v32c_wgcommit_v32f()
    for i in range(32):
        sc[i]=cx_I32(b[i])
def cx_f16q_fence_sc_v32f(sc):
    a=cx_v32c_multi_v32f(32,cx_T.i32(),[sc[i]for i in range(32)],'',CX_F16Q_C_FI32_v32f,True)
    for i in range(32):
        sc[i]=cx_I32(a[i])
def cx_f16q_hmax_v32f(a,b):
    return cx_v32c_r32_v32f([a,b],'max.f16x2 $0, $1, $2;','=r,r,r',False)
def cx_f16q_mask_v32f(sc,kt,t,lim0,lim1):
    for a in range(16):
        b=kt+8*a+t*2
        c=b+1
        sc[2*a]=cx_v32c_r32_v32f([sc[2*a],b,c,lim0],CX_F16Q_S_MASK_v32f,'=r,r,r,r,r',False)
        sc[2*a+1]=cx_v32c_r32_v32f([sc[2*a+1],b,c,lim1],CX_F16Q_S_MASK_v32f,'=r,r,r,r,r',False)
def cx_s5_fx_v32f(v):
    return '0f%08X'%cx_v32c_struct.unpack('<I',cx_v32c_struct.pack('<f',v))[0]
CX_W32_K_v32f_v32f=1143.549   # 64 + 1079.549: D = floor(1143.549 - 8*n)
CX_W32_S_ROW_v32f_v32f=('{ .reg .b32 cxu, cxv, cxz, cxw, cxp0, cxp1; .reg .b16 cxl, cxh, cxg0, cxg1; ' '.reg .f32 cxx0, cxx1, cxn0, cxn1, cxa0, cxa1, cxt0, cxt1, cxe0, cxe1; ' 'prmt.b32 cxu, $6, $7, 0x5410; prmt.b32 cxv, $6, $7, 0x7632; max.f16x2 cxz, cxu, cxv; ' 'shfl.sync.bfly.b32 cxw, cxz, 1, 31, 0xffffffff; max.f16x2 cxz, cxz, cxw; ' 'shfl.sync.bfly.b32 cxw, cxz, 2, 31, 0xffffffff; max.f16x2 cxz, cxz, cxw; ' 'mov.b32 {cxl, cxh}, cxz; cvt.f32.f16 cxx0, cxl; cvt.f32.f16 cxx1, cxh; ' 'fma.rn.f32 cxt0, cxx0, 0fBF800000, '+cx_s5_fx_v32f(CX_W32_K_v32f_v32f)+'; ' 'fma.rn.f32 cxt1, cxx1, 0fBF800000, '+cx_s5_fx_v32f(CX_W32_K_v32f_v32f)+'; ' 'cvt.rmi.f32.f32 cxt0, cxt0; cvt.rmi.f32.f32 cxt1, cxt1; ' 'max.f32 cxt0, cxt0, '+cx_s5_fx_v32f(-1024.0)+'; max.f32 cxt1, cxt1, '+cx_s5_fx_v32f(-1024.0)+'; ' 'min.f32 cxn0, cxt0, $8; min.f32 cxn1, cxt1, $9; ' 'sub.f32 cxe0, cxn0, $8; sub.f32 cxe1, cxn1, $9; ' 'mul.f32 cxe0, cxe0, '+cx_s5_fx_v32f(0.125)+'; mul.f32 cxe1, cxe1, '+cx_s5_fx_v32f(0.125)+'; ' 'ex2.approx.ftz.f32 cxa0, cxe0; ex2.approx.ftz.f32 cxa1, cxe1; ' 'add.f32 cxt0, cxn0, '+cx_s5_fx_v32f(-1024.0)+'; add.f32 cxt1, cxn1, '+cx_s5_fx_v32f(-1024.0)+'; ' 'mul.f32 cxt0, cxt0, '+cx_s5_fx_v32f(2.0**-24)+'; mul.f32 cxt1, cxt1, '+cx_s5_fx_v32f(2.0**-24)+'; ' 'cvt.rn.f16.f32 cxg0, cxt0; cvt.rn.f16.f32 cxg1, cxt1; ' 'mov.b32 cxp0, {cxg0, cxg0}; mov.b32 cxp1, {cxg1, cxg1}; ' 'mov.f32 $0, cxn0; mov.f32 $1, cxn1; mov.f32 $2, cxa0; mov.f32 $3, cxa1; mov.b32 $4, cxp0; mov.b32 $5, cxp1; }')
CX_W32_S_P_v32f_v32f=('{ .reg .b32 cxa, cxb; fma.rn.relu.f16x2 cxa, $1, $3, $4; fma.rn.relu.f16x2 cxb, $2, $3, $4; ' 'prmt.b32 $0, cxa, cxb, 0x6420; }')
def cx_w32_rowd_v32f_v32f(t0,t1,d0,d1):
    a=[cx_T.f32(),cx_T.f32(),cx_T.f32(),cx_T.f32(),cx_T.i32(),cx_T.i32()]
    st=cx_llvm.StructType.get_literal(a)
    r=cx_v32c_asm_v32f(st,[t0,t1,d0,d1],CX_W32_S_ROW_v32f_v32f,'=f,=f,=f,=f,=r,=r,r,r,f,f',True)
    v=[cx_llvm.extractvalue(a[i],r,[i])for i in range(6)]
    return cx_F32(v[0]),cx_F32(v[1]),cx_F32(v[2]),cx_F32(v[3]),cx_I32(v[4]),cx_I32(v[5])
def cx_w32_lp_v32f_v32f(a,b,k1,d):
    return cx_v32c_r32_v32f([a,b,k1,d],CX_W32_S_P_v32f_v32f,'=r,r,r,r,r',False)
def cx_w32_softmax_v32f_v32f(sc,o,dm0,dm1,k1):
    a=[sc[i]for i in range(32)]
    c=[a[2*j]for j in range(16)]
    e=[a[2*j+1]for j in range(16)]
    while len(c)>1:
        c=[cx_f16q_hmax_v32f(c[2*k],c[2*k+1])for k in range(len(c)//2)]
        e=[cx_f16q_hmax_v32f(e[2*k],e[2*k+1])for k in range(len(e)//2)]
    g,h,u,x,m,q=cx_w32_rowd_v32f_v32f(c[0],e[0],dm0,dm1)
    t=[]
    for y in range(4):
        b=8*y
        t.append([cx_w32_lp_v32f_v32f(a[b+0],a[b+2],k1,m),cx_w32_lp_v32f_v32f(a[b+1],a[b+3],k1,q),cx_w32_lp_v32f_v32f(a[b+4],a[b+6],k1,m),cx_w32_lp_v32f_v32f(a[b+5],a[b+7],k1,q)])
    for i in range(36):
        if i==33 or i==35:
            continue
        o[i]=o[i]*(u if(i&2)==0 else x)
    return g,h,t
def cx_w32_qpack_v32f_v32f(raws,c8):
    e=[None]*8
    for j in range(2):
        b=[]
        for k in range(4):
            g=raws[j*8+2*k]
            h=raws[j*8+2*k+1]
            b.append(cx_p32_bfl_v32f_v32f(g))
            b.append(cx_p32_bfh_v32f_v32f(g))
            b.append(cx_p32_bfl_v32f_v32f(h))
            b.append(cx_p32_bfh_v32f_v32f(h))
        a=b[0]*b[0]
        for i in range(1,16):
            a=a+b[i]*b[i]
        a=a+cx_v32c_bfly_v32f(a,1)
        a=a+cx_v32c_bfly_v32f(a,2)
        r=cx_p32_rsqrt_v32f_v32f(a*(1.0/64.0)+1.0e-5)
        c=[cx_p32_bfr_v32f_v32f(b[i]*r)*c8 for i in range(16)]
        for k in range(4):
            e[2*k+j]=cx_v32c_pk4_v32f(c[4*k],c[4*k+1],c[4*k+2],c[4*k+3])
    return e
CX_Y32_REF_v32f=16.0
def cx_y32_ex2_v32f(x):
    return cx_v32c_f32_v32f([x],'ex2.approx.ftz.f32 $0, $1;','=f,f')
def cx_y32_pk_v32f(hi,lo):
    return cx_v32c_r32_v32f([hi,lo],'cvt.rn.bf16x2.f32 $0, $1, $2;','=r,f,f',False)
def cx_y32_xor_v32f(a,k):
    return cx_v32c_r32_v32f([a,cx_I32(k)],'xor.b32 $0, $1, $2;','=r,r,r',False)
def cx_y32_shx_v32f(v,k):
    return cx_v32c_r32_v32f([v],'shfl.sync.bfly.b32 $0, $1, %d, 31, 0xffffffff;'%k,'=r,r',True)
def cx_y32_sel4_v32f(ix,a):
    b=ix&1
    c=ix&2
    lo=cx16_sel_v16f(b,a[1],a[0])
    e=cx16_sel_v16f(b,a[3],a[2])
    return cx16_sel_v16f(c,e,lo)
def cx_y32_red4_v32f(addr,a,b,c,d):
    cx_v32c_void_v32f([addr,a,b,c,d],'red.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};','l,r,r,r,r')
def cx_y32_redf_v32f(addr,x,t):
    cx_v32c_void_v32f([addr,x,t],'{ .reg .pred p; setp.eq.s32 p, $2, 0; @p red.global.add.f32 [$0], $1; }','l,f,r')
def cx_y32_store_v32f(o,m0,m1,acc_a,den_a,rb,wq,g,t):
    m=wq*16+g
    e=[m,m+8]
    ws=[cx_y32_ex2_v32f(cx_v32c_fma_v32f(m0,-0.125,142.943625-CX_Y32_REF_v32f)),cx_y32_ex2_v32f(cx_v32c_fma_v32f(m1,-0.125,142.943625-CX_Y32_REF_v32f))]
    for b in range(2):
        w=ws[b]
        q=[cx_y32_pk_v32f(o[4*jn+2*b+1]*w,o[4*jn+2*b]*w)for jn in range(8)]
        for bk in range(2):
            h=q[4*bk:4*bk+4]
            c=[]
            for k in range(4):
                if k==0:
                    c.append(cx_y32_sel4_v32f(t,h))
                else:
                    c.append(cx_y32_shx_v32f(cx_y32_sel4_v32f(cx_y32_xor_v32f(t,k),h),k))
            a=[cx_y32_sel4_v32f(cx_y32_xor_v32f(t,s),c)for s in range(4)]
            j=acc_a+cx_v32c_i64_v32f(((rb+e[b])*64+32*bk+8*t)*2)
            cx_y32_red4_v32f(j,a[0],a[1],a[2],a[3])
        cx_y32_redf_v32f(den_a+cx_v32c_i64_v32f((rb+e[b])*4),o[32+2*b]*w,t)
@cx_cute.kernel
def cx_y32_attn_k_v32f(qkv_a:cx_I64,kc_a:cx_I64,vc_a:cx_I64,pt_a:cx_I64,seq_a:cx_I64,ks_a:cx_I64,vs_a:cx_I64,loc_a:cx_I64,op_a:cx_I64,mp_a:cx_I64,lp_a:cx_I64,nb:cx_I32,pstride:cx_I32,W:cx_I32,l64:cx_I32,scale:cx_F32,G:cx_I32):
    tid,_,_=cx_cute.arch.thread_idx()
    bid,_,_=cx_cute.arch.block_idx()
    sb=cx_n32_smem_base_v32f()
    lane=tid&31
    warp=tid>>5
    fullb=sb+CX_V32C_OFF_BAR_v32f
    emptyb=fullb+32
    pre=sb+CX_V32C_OFF_PRE_v32f
    rl=sb+CX_R32_RL_OFF_v32f
    newb=sb+CX_N32_NB_OFF_v32f
    r_i1=lane+32
    r_sq0=cx16_ldg_s32_v16f(seq_a,cx_v32c_imin_v32f(lane,nb-1))
    r_sq1=cx16_ldg_s32_v16f(seq_a,cx_v32c_imin_v32f(r_i1,nb-1))
    r_ok0=cx_v32c_lt_v32f(lane,nb)
    r_ok1=cx_v32c_lt_v32f(r_i1,nb)
    r_w0=(((r_sq0+(8+CX_R32_PAD_v32f+127))>>7)<<7)*r_ok0
    r_w1=(((r_sq1+(8+CX_R32_PAD_v32f+127))>>7)<<7)*r_ok1
    r_v0=r_w0
    r_v1=r_w1
    for k in cx16_cutlass.range_constexpr(5):
        r_m=cx_v32c_lt_v32f((1<<k)-1,lane)
        r_u0=cx_q16_shup_v16f(r_v0,1<<k)
        r_u1=cx_q16_shup_v16f(r_v1,1<<k)
        r_v0=r_v0+r_u0*r_m
        r_v1=r_v1+r_u1*r_m
    r_t0=cx_v32c_shfl_v32f(r_v0,31)
    r_v1=r_v1+r_t0
    total=cx_v32c_shfl_v32f(r_v1,31)
    if warp==0:
        if lane<nb:
            cx_v32c_sts_v32f(pre+(lane+1)*4,r_v0)
            cx_v32c_sts_v32f(rl+lane*4,r_sq0+8)
        if r_i1<nb:
            cx_v32c_sts_v32f(pre+(r_i1+1)*4,r_v1)
            cx_v32c_sts_v32f(rl+r_i1*4,r_sq1+8)
        if lane==0:
            cx_v32c_sts_v32f(pre,cx_I32(0))
    if tid==0:
        cx_v32c_init_bars_v32f(fullb,emptyb)
        cx_v32c_mbar_init_v32f(newb,256)
    cx_v32c_ones_v32f(sb,tid)
    if tid<128:
        cx_v32c_ones_v32f(sb,tid+384)
    cx_v32c_fence_async_v32f()
    cx_v32c_bar0_v32f()
    cx_v32c_pdl_launch_v32f()
    tt_=((((total+G-1)//G)+127)>>7)<<7
    lo=bid*tt_
    hi=cx_v32c_imin_v32f(lo+tt_,total)
    r_qa=r_v0-r_w0
    r_qb=r_v1-r_w1
    r_ea=r_qa+r_sq0+8
    r_eb=r_qb+r_sq1+8
    bfirst=(cx_r32_bcount_v32f(r_ok0*cx_v32c_lt_v32f(r_ea-1,lo))+cx_r32_bcount_v32f(r_ok1*cx_v32c_lt_v32f(r_eb-1,lo)))
    bend=(cx_r32_bcount_v32f(r_ok0*cx_v32c_lt_v32f(r_qa,hi))+cx_r32_bcount_v32f(r_ok1*cx_v32c_lt_v32f(r_qb,hi)))
    r_c0=r_ok0*((cx_v32c_imax_v32f(cx_v32c_imin_v32f(hi,r_ea)-cx_v32c_imax_v32f(lo,r_qa),0)+127)>>7)
    r_c1=r_ok1*((cx_v32c_imax_v32f(cx_v32c_imin_v32f(hi,r_eb)-cx_v32c_imax_v32f(lo,r_qb),0)+127)>>7)
    ntot=cx_r32_redux_v32f(r_c0+r_c1)
    if warp<4:
        p_pol=cx_v32c_policy_v32f()
        p_myr=warp*32+lane
        p_ch16=(lane&7)*16
        p_kcl=kc_a+cx_v32c_i64_v32f(p_ch16)
        p_vcl=vc_a+cx_v32c_i64_v32f(p_ch16)
        p_m=lane>>3
        p_lr=lane&7
        p_ldoff=(warp*32+p_m*8+p_lr)*128
        p_nl=p_lr*2+(p_m&1)
        p_stoff=p_nl*128+(((warp*2+(p_m>>1))^(p_nl&7))<<4)
        p_b=bfirst
        p_p0=cx_v32c_lds_v32f(pre+cx_v32c_imin_v32f(p_b,nb)*4)
        p_rl=cx_v32c_lds_v32f(rl+cx_v32c_imin_v32f(p_b,nb-1)*4)
        p_kt=cx_v32c_imax_v32f(lo,p_p0)-p_p0
        p_ke=cx_v32c_imin_v32f(hi,p_p0+p_rl)-p_p0
        p_sq=p_rl-8
        p_ph0,p_f0=cx_q16_ldph_v16f(pt_a,p_b,p_kt,p_ke,p_sq,p_myr,pstride,cx_v32c_lt_v32f(0,ntot))
        p_b,p_kt,p_ke,p_sq=cx_q16_adv_v16f(p_b,p_kt,p_ke,p_sq,pre,rl,hi,nb)
        p_ph1,p_f1=cx_q16_ldph_v16f(pt_a,p_b,p_kt,p_ke,p_sq,p_myr,pstride,cx_v32c_lt_v32f(1,ntot))
        p_b,p_kt,p_ke,p_sq=cx_q16_adv_v16f(p_b,p_kt,p_ke,p_sq,pre,rl,hi,nb)
        for p_i in range(ntot+2):
            if p_i>=2:
                p_s0=(p_i-2)&3
                cx_v32c_cpwait1_v32f()
                cx_v32r_warpsync_v32f()
                cx_v32r_trans_v32f(sb+CX_V32C_OFF_VR_v32f+p_s0*CX_V32C_STAGE_v32f,sb+CX_V32C_OFF_VT_v32f+p_s0*CX_V32C_VTST_v32f,p_ldoff,p_stoff,p_lr)
                cx_v32c_fence_async_v32f()
                cx_v32c_mbar_arrive_v32f(fullb+p_s0*8)
            if p_i<ntot:
                p_s=p_i&3
                if p_i>=4:
                    cx_v32c_mbar_wait_v32f(emptyb+p_s*8,((p_i>>2)-1)&1)
                if p_f0>0:
                    cx_v32c_mbar_wait_v32f(newb,0)
                cx_v32r_issue_v32f(sb+p_s*CX_V32C_STAGE_v32f,sb+CX_V32C_OFF_VR_v32f+p_s*CX_V32C_STAGE_v32f,p_ph0,warp,lane,p_kcl,p_vcl,p_pol)
                p_ph0=p_ph1
                p_f0=p_f1
                p_ph1,p_f1=cx_q16_ldph_v16f(pt_a,p_b,p_kt,p_ke,p_sq,p_myr,pstride,cx_v32c_lt_v32f(p_i+2,ntot))
                p_b,p_kt,p_ke,p_sq=cx_q16_adv_v16f(p_b,p_kt,p_ke,p_sq,pre,rl,hi,nb)
            cx_v32c_commit_v32f()
        cx_v32c_cpwait_all_v32f()
    else:
        c_h=(warp>>2)-1
        c_wq=warp&3
        c_g=lane>>2
        c_t=lane&3
        c_ksv=cx_v32c_ldf_v32f(ks_a)
        c_vsv=cx_v32c_ldf_v32f(vs_a)
        c_c8=scale*c_ksv*11.541560327111707
        c_k1=cx_v32c_r32_v32f([],'mov.b32 $0, 0x00010001;','=r',False)
        w_c=tid-128
        w_j=w_c>>5
        w_kv=(w_c>>4)&1
        w_hh=(w_c>>3)&1
        w_pt=w_c&7
        w_kf=cx_F32(1.0)-cx_n32_i2f_v32f(w_kv)
        w_om=cx_F32(1.0)-w_kf
        w_inv=cx_n32_rcp_v32f(c_ksv)*w_kf+cx_n32_rcp_v32f(c_vsv)*w_om
        for w_bi in range(bend-bfirst):
            w_b=bfirst+w_bi
            w_p0=cx_v32c_lds_v32f(pre+w_b*4)
            w_sq=cx_v32c_lds_v32f(rl+w_b*4)-8
            w_gs=w_p0+w_sq
            w_cond=cx_v32c_lt_v32f(w_gs,hi)*cx_v32c_lt_v32f(lo,w_gs+8)
            if w_cond>0:
                w_tok=w_b*8+w_j
                w_src=cx_n32_addr_v32f(qkv_a,w_tok*W+1024+w_kv*128+w_hh*64+w_pt*8,2)
                w_raw=cx_n32_ld4_v32f(w_src)
                w_la=cx_n32_addr_v32f(loc_a,w_tok*(4+4*l64),1)
                w_loc=cx_v32c_ld_seq_v32f(w_la,l64)
                w_xs=[]
                for k in cx16_cutlass.range_constexpr(4):
                    w_xs.append(cx_p32_bfl_v32f_v32f(w_raw[k]))
                    w_xs.append(cx_p32_bfh_v32f_v32f(w_raw[k]))
                w_ss=w_xs[0]*w_xs[0]
                for k in cx16_cutlass.range_constexpr(7):
                    w_ss=w_ss+w_xs[k+1]*w_xs[k+1]
                w_ss=w_ss+cx_v32c_bfly_v32f(w_ss,1)
                w_ss=w_ss+cx_v32c_bfly_v32f(w_ss,2)
                w_ss=w_ss+cx_v32c_bfly_v32f(w_ss,4)
                w_r=cx_p32_rsqrt_v32f_v32f(w_ss*(1.0/64.0)+1.0e-5)
                w_rr=w_r*w_kf+w_om
                w_ys=[]
                for k in cx16_cutlass.range_constexpr(8):
                    w_ys.append(cx_p32_bfr_v32f_v32f(w_xs[k]*w_rr)*w_inv)
                w_q0=cx_v32c_pk4_v32f(w_ys[0],w_ys[1],w_ys[2],w_ys[3])
                w_q1=cx_v32c_pk4_v32f(w_ys[4],w_ys[5],w_ys[6],w_ys[7])
                w_base=cx_n32_sel64_v32f(w_kv,vc_a,kc_a)
                w_dst=cx_n32_addr_v32f(w_base,w_hh*64+w_pt*8,1)
                w_dst2=cx_n32_addr_v32f(w_dst,w_loc,128)
                cx_n32_st2_v32f(w_dst2,w_q0,w_q1)
        cx_v32c_void_v32f([],'membar.gl;','')
        cx_v32c_mbar_arrive_v32f(newb)
        c_klo0=cx_m32_lo_v32f(sb)+c_h*4
        c_vlo0=cx_m32_lo_v32f(sb+CX_V32C_OFF_VT_v32f)+c_h*(CX_V32C_VTH_v32f>>4)
        sc=cx_f16q_mkfragi_v32f(32)
        o=cx_v32c_mkfrag_v32f(36)
        cx_v32c_zero_v32f(o)
        m0=cx_F32(2047.0)
        m1=cx_F32(2047.0)
        c_it=cx_I32(0)
        for c_bi in range(bend-bfirst):
            c_b=bfirst+c_bi
            c_raw=cx_p32_qload_v32f_v32f(qkv_a,c_b,c_wq,c_h,c_g,c_t,W)
            if c_b+1<bend:
                cx_p32_qpref_v32f_v32f(qkv_a,c_b+1,c_wq,c_h,c_g,c_t,W)
            c_p0=cx_v32c_lds_v32f(pre+c_b*4)
            c_rl=cx_v32c_lds_v32f(rl+c_b*4)
            c_seqb=c_rl-8
            c_kt0=cx_v32c_imax_v32f(lo,c_p0)-c_p0
            c_ke=cx_v32c_imin_v32f(hi,c_p0+c_rl)-c_p0
            c_ntile=(c_ke-c_kt0+127)>>7
            c_lim0=cx_v32c_imin_v32f(c_ke,c_seqb+c_wq*2+1)
            c_lim1=cx_v32c_imin_v32f(c_ke,c_seqb+c_wq*2+2)
            c_qr=cx_w32_qpack_v32f_v32f(c_raw,c_c8)
            m0=cx_F32(2047.0)
            m1=cx_F32(2047.0)
            c_s0=c_it&3
            cx_v32c_mbar_wait_v32f(fullb+c_s0*8,(c_it>>2)&1)
            cx_f16q_qk_issue_v32f(sc,c_qr,c_klo0+c_s0*1024)
            for c_tl in range(c_ntile-1):
                c_kt=c_kt0+c_tl*128
                c_s=c_it&3
                cx_v32c_wgwait0_v32f()
                cx_f16q_fence_sc_v32f(sc)
                cx_v32c_fence_o_v32f(o)
                if c_tl>0:
                    cx_v32c_mbar_arrive_v32f(emptyb+((c_it-1)&3)*8)
                if c_kt+128>c_lim0:
                    cx_f16q_mask_v32f(sc,c_kt,c_t,c_lim0,c_lim1)
                c_n0,c_n1,c_pa=cx_w32_softmax_v32f_v32f(sc,o,m0,m1,c_k1)
                m0=c_n0
                m1=c_n1
                c_sn=(c_it+1)&3
                cx_v32c_mbar_wait_v32f(fullb+c_sn*8,((c_it+1)>>2)&1)
                cx_m32_pv_v32f(o,c_pa,c_vlo0+c_s*1152)
                cx_f16q_qk_issue_v32f(sc,c_qr,c_klo0+c_sn*1024)
                c_it=c_it+1
            e_kt=c_kt0+(c_ntile-1)*128
            e_s=c_it&3
            cx_v32c_wgwait0_v32f()
            cx_f16q_fence_sc_v32f(sc)
            cx_v32c_fence_o_v32f(o)
            if c_ntile>1:
                cx_v32c_mbar_arrive_v32f(emptyb+((c_it-1)&3)*8)
            if e_kt+128>c_lim0:
                cx_f16q_mask_v32f(sc,e_kt,c_t,c_lim0,c_lim1)
            e_n0,e_n1,e_pa=cx_w32_softmax_v32f_v32f(sc,o,m0,m1,c_k1)
            m0=e_n0
            m1=e_n1
            cx_m32_pv_v32f(o,e_pa,c_vlo0+e_s*1152)
            c_it=c_it+1
            cx_v32c_wgwait0_v32f()
            cx_v32c_fence_o_v32f(o)
            cx_v32c_mbar_arrive_v32f(emptyb+((c_it-1)&3)*8)
            c_rb=(c_b*2+c_h)*64
            cx_y32_store_v32f(o,m0,m1,op_a,lp_a,c_rb,c_wq,c_g,c_t)
@cx_cute.jit
def cx_y32_host_v32f(t_op:cx_cute.Tensor,qkv_a:cx_I64,kc_a:cx_I64,vc_a:cx_I64,pt_a:cx_I64,seq_a:cx_I64,ks_a:cx_I64,vs_a:cx_I64,loc_a:cx_I64,op_a:cx_I64,mp_a:cx_I64,lp_a:cx_I64,nb:cx_I32,pstride:cx_I32,W:cx_I32,l64:cx_I32,scale:cx_F32,G:cx_I32,stream):
    cx_y32_attn_k_v32f(qkv_a,kc_a,vc_a,pt_a,seq_a,ks_a,vs_a,loc_a,op_a,mp_a,lp_a,nb,pstride,W,l64,scale,G).launch(grid=[G,1,1],block=[384,1,1],smem=CX_N32_SMEM_LAUNCH_v32f,stream=stream,min_blocks_per_mp=1)
CX_Y32_FN_v32f={}
def cx_y32_get_v32f():
    f=CX_Y32_FN_v32f.get('attn')
    if f is None:
        s=cx_cute.sym_int()
        b=cx_cute.runtime.make_fake_compact_tensor(cx_F32,(s,),assumed_align=16)
        st=cx_cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        z=cx_I64(0)
        f=cx_cute.compile(cx_y32_host_v32f,b,z,z,z,z,z,z,z,z,z,z,z,cx_I32(1),cx_I32(1),cx_I32(1),cx_I32(0),cx_F32(1.0),cx_I32(1),st,options="--enable-tvm-ffi")
        CX_Y32_FN_v32f['attn']=f
    return f
@triton.jit
def cx_y32_red_v32f(ACC,DEN,QKV,VS,OUT,W:tl.constexpr):
    t=tl.program_id(0)
    kh=tl.program_id(1)
    b=t//8
    j=t%8
    hh=tl.arange(0,8)
    d=tl.arange(0,64)
    hq=kh*8+hh
    gt=tl.load(QKV+t*W+1280+hq[:,None]*64+d[None,:]).to(tl.float32)
    sig=1.0/(1.0+tl.exp(-gt))
    vs=tl.load(VS)
    row=(b*2+kh)*64+j*8+hh
    tl.extra.cuda.gdc_wait()
    aptr=ACC+row[:,None]*64+d[None,:]
    acc=tl.load(aptr,cache_modifier='.cg').to(tl.float32)
    den=tl.load(DEN+row,cache_modifier='.cg')
    tl.store(aptr,tl.zeros([8,64],tl.bfloat16))
    tl.store(DEN+row,tl.zeros([8],tl.float32))
    a=acc/den[:,None]*vs
    a=a.to(tl.bfloat16).to(tl.float32)
    a=a*tl.rsqrt(tl.sum(a*a,1)/64+1.0e-5)[:,None]
    tl.store(OUT+t*1024+hq[:,None]*64+d[None,:],(a*sig).to(tl.bfloat16))
CX_Y32_WS_v32f={}
CX_Y32_NSM_v32f=torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
def cand_run_v32f(data):
    c=data['config']
    qkv=data['qkv']
    if not qkv.is_contiguous():
        qkv=qkv.contiguous()
    B=qkv.shape[0]
    W=qkv.shape[-1]
    m=qkv.device
    g=data['page_table']
    if g.dtype!=torch.int32:
        g=g.to(torch.int32)
    if g.stride(1)!=1:
        g=g.contiguous()
    e=data['seq_lens']
    if e.dtype!=torch.int32:
        e=e.to(torch.int32)
    e=e.contiguous()
    a=data['cache_loc']
    if a.dtype not in(torch.int32,torch.int64):
        a=a.to(torch.int32)
    a=a.contiguous()
    y=1 if a.dtype==torch.int64 else 0
    q=data['k_scale'].reshape(-1)
    h=data['v_scale'].reshape(-1)
    if q.dtype!=torch.float32:
        q=q.float()
    if h.dtype!=torch.float32:
        h=h.float()
    q=q.contiguous()
    h=h.contiguous()
    A=data['k_cache']
    C=data['v_cache']
    t=(str(m),B)
    ws=CX_Y32_WS_v32f.get(t)
    if ws is None:
        # zero-initialized once; every finisher CTA re-zeroes exactly the slots it consumed (no input data kept)
        j=torch.zeros((B*2*64*64,),device=m,dtype=torch.bfloat16)
        b=torch.zeros((B*2*64,),device=m,dtype=torch.float32)
        ws=(j,b)
        CX_Y32_WS_v32f[t]=ws
    j,b=ws
    out=torch.empty((B,8,1024),device=m,dtype=torch.bfloat16)
    u=CX_Y32_NSM_v32f
    z=cx_y32_get_v32f()
    z(b,qkv.data_ptr(),A.data_ptr(),C.data_ptr(),g.data_ptr(),e.data_ptr(),q.data_ptr(),h.data_ptr(),a.data_ptr(),j.data_ptr(),b.data_ptr(),b.data_ptr(),int(B),int(g.stride(0)),int(W),int(y),float(c['sm_scale']*c['qk_scale_factor']),int(u))
    cx_y32_red_v32f[(B*8,2)](j,b,qkv,h,out,W,num_warps=4,launch_pdl=True)
    return out
def cx_q16_shup_v16f(v,o):
 return cx_v32c_r32_v32f([v],'shfl.sync.up.b32 $0, $1, %d, 0, 0xffffffff;'%o,'=r,r',True)
def cx_q16_adv_v16f(b,kt,ke,sq,pre,rl,hi,nb):
 e=kt+128
 a=cx_v32c_lt_v32f(e,ke)
 c=b+1
 g=cx_v32c_lds_v32f(pre+cx_v32c_imin_v32f(c,nb)*4)
 h=cx_v32c_lds_v32f(rl+cx_v32c_imin_v32f(c,nb-1)*4)
 j=cx_v32c_imin_v32f(hi,g+h)-g
 return(cx16_sel_v16f(a,b,c),cx16_sel_v16f(a,e,0),cx16_sel_v16f(a,ke,j),cx16_sel_v16f(a,sq,h-8))
def cx_q16_ldph_v16f(pt_a,b,kt,ke,sq,myr,pstride,pred):
 a=kt+myr
 c=cx_v32c_lt_v32f(a,ke)*pred
 e=cx_v32r_ld_pt_v32f(pt_a+cx_v32c_i64_v32f(b*pstride+a)*4,c)
 f=cx_v32c_lt_v32f(sq,cx_v32c_imin_v32f(kt+128,ke))
 return e,f
S2A_PDL={'d1s':1,'v1s':1}
S2A_TRIG={'d1s':1,'v1s':3}
S2A_PAD={'d1s':0,'v1s':72}
def s2a_mode(route):
 return(int(S2A_PDL.get(route,0))|(int(S2A_TRIG.get(route,0))<<1)|(int(S2A_PAD.get(route,0))<<4))
def cand_run_d1s(data):
 c=data['config']
 a=data['page_table']
 if a.dtype!=torch.int32:
  a=a.to(torch.int32)
 a=a.contiguous()
 e=data['k_scale'].reshape(-1)
 g=data['v_scale'].reshape(-1)
 if e.dtype!=torch.float32:
  e=e.float()
 if g.dtype!=torch.float32:
  g=g.float()
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 h=cx_freq_d16q_d16s(float(c['rope_theta']))
 b=float(c['sm_scale']*c['qk_scale_factor']*1.4426950408889634)
 return cx_d1u_mod_d1s.cx_d1u_run(qkv,data['k_cache'],data['v_cache'],a,data['positions'].contiguous(),data['cache_loc'].contiguous(),e.contiguous(),g.contiguous(),h,int(c['window']),b,s2a_mode('d1s'))
CX_D1V_NSM_d1f_d1f=torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
CX_D1V_BUF_d1f_d1f={}
def cx_d1v_buf_d1f_d1f(dev):
 a=str(dev)
 b=CX_D1V_BUF_d1f_d1f.get(a)
 if b is None:
  b=torch.zeros((4*1088,),device=dev,dtype=torch.float32)
  CX_D1V_BUF_d1f_d1f[a]=b
 return b
def cand_run_d1f(data):
 c=data['config']
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 j=qkv.device
 b=data['page_table']
 if b.dtype!=torch.int32:
  b=b.to(torch.int32)
 b=b.contiguous()
 m=b.shape[1]
 e=max(1,CX_D1V_NSM_d1f_d1f-1)
 a=(m+e-1)//e
 a=max(32,(a+31)//32*32)
 a=min(768,a)
 G=max(1,(m+a-1)//a)
 g=data['k_scale'].reshape(-1)
 h=data['v_scale'].reshape(-1)
 if g.dtype!=torch.float32:
  g=g.float()
 if h.dtype!=torch.float32:
  h=h.float()
 buf=cx_d1v_buf_d1f_d1f(j)
 out=torch.empty((1,1,1024),device=j,dtype=torch.bfloat16)
 q=float(c['sm_scale']*c['qk_scale_factor']*1.4426950408889634)
 cx_d1v_mod_d1f_d1f.cx_d1v_run(qkv,data['k_cache'],data['v_cache'],b,data['seq_lens'].contiguous(),data['cache_loc'].contiguous(),g.contiguous(),h.contiguous(),buf,out,G,a,q)
 return out
cx_d32x_bufs_d32s={}
def cx_d32x_getbuf_d32s(dev,b):
 a=(str(dev),b)
 buf=cx_d32x_bufs_d32s.get(a)
 if buf is None:
  buf=torch.zeros((b*2*1088,),device=dev,dtype=torch.float32)
  cx_d32x_bufs_d32s[a]=buf
 return buf
def cand_run_d32s(data):
 c=data['config']
 a=data['page_table']
 if a.dtype!=torch.int32:
  a=a.to(torch.int32)
 if a.stride(1)!=1:
  a=a.contiguous()
 g=data['k_scale'].reshape(-1)
 h=data['v_scale'].reshape(-1)
 if g.dtype!=torch.float32:
  g=g.float()
 if h.dtype!=torch.float32:
  h=h.float()
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 b=qkv.shape[0]
 j=cx_freq_d16q_d16s(float(c['rope_theta']))
 e=float(c['sm_scale']*c['qk_scale_factor']*1.4426950408889634)
 buf=cx_d32x_getbuf_d32s(qkv.device,b)
 return cx_d32x_mod_d32s.cx_d32x_run(qkv,data['k_cache'],data['v_cache'],a,data['seq_lens'].contiguous(),data['positions'].contiguous(),data['cache_loc'].contiguous(),g.contiguous(),h.contiguous(),buf,j,int(c['window']),e)
CX_E32_NSM_d32f=torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
CX_E32_BUFS_d32f={}
def cx_e32_getbuf_d32f(dev):
 a=str(dev)
 b=CX_E32_BUFS_d32f.get(a)
 if b is None:
  b=torch.zeros((64*1024+64*16,),device=dev,dtype=torch.float32)
  CX_E32_BUFS_d32f[a]=b
 return b
def cand_run_d32f(data):
 c=data['config']
 b=float(c['sm_scale'])*float(c['qk_scale_factor'])*1.4426950408889634
 e=data['k_scale'].reshape(-1).to(torch.float32).contiguous()
 g=data['v_scale'].reshape(-1).to(torch.float32).contiguous()
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 a=data['page_table']
 if a.dtype!=torch.int32:
  a=a.to(torch.int32)
 if a.stride(1)!=1:
  a=a.contiguous()
 buf=cx_e32_getbuf_d32f(qkv.device)
 return cx_e32_mod_d32f.cx_e32_run(qkv,data['k_cache'],data['v_cache'],a,data['seq_lens'].contiguous(),data['cache_loc'].contiguous(),e,g,buf,b,2*CX_E32_NSM_d32f)
import math as cx_v1sa_math
def cand_run_v1s(data):
 c=data['config']
 a=data['page_table']
 if a.dtype!=torch.int32:
  a=a.to(torch.int32)
 if a.stride(1)!=1:
  a=a.contiguous()
 e=data['k_scale'].reshape(-1)
 g=data['v_scale'].reshape(-1)
 if e.dtype!=torch.float32:
  e=e.float()
 if g.dtype!=torch.float32:
  g=g.float()
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 h=-cx_v1sa_math.log2(float(c['rope_theta']))/32.0
 b=float(c['sm_scale']*c['qk_scale_factor']*1.4426950408889634)
 return cx_v1sa_mod_v1s_v1s.cx_v1sa_run(qkv,data['k_cache'],data['v_cache'],a,data['seq_lens'].contiguous(),data['positions'].contiguous(),data['cache_loc'].contiguous(),e.contiguous(),g.contiguous(),float(h),int(c['window']),b,s2a_mode('v1s'))
cx_v1u_bufs_v1f_v1f={}
def cand_run_v1f(data):
 c=data['config']
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 b=qkv.shape[0]
 g=qkv.device
 e=data['page_table']
 if e.dtype!=torch.int32:
  e=e.to(torch.int32)
 e=e.contiguous()
 h=data['k_scale'].reshape(-1)
 j=data['v_scale'].reshape(-1)
 if h.dtype!=torch.float32:
  h=h.to(torch.float32)
 if j.dtype!=torch.float32:
  j=j.to(torch.float32)
 y=g.index if g.index is not None else torch.cuda.current_device()
 m=(y,b)
 buf=cx_v1u_bufs_v1f_v1f.get(m)
 if buf is None:
  buf=torch.zeros((4*b*2*64*64+8*b*2*64,),device=g,dtype=torch.float32)
  cx_v1u_bufs_v1f_v1f[m]=buf
 a=4*b*2*64*64
 q=buf[:a]
 t=buf[a:]
 return cx_v1u_mod_v1f_v1f.cx_v1u_run(qkv,data['k_cache'],data['v_cache'],e,data['seq_lens'].contiguous(),data['cache_loc'].contiguous(),h.contiguous(),j.contiguous(),q,t,float(c['sm_scale']*c['qk_scale_factor']),float(c['kv_scale'])!=1.0)
import math as cx_v32k_math
def cand_run_v32s(data):
 c=data['config']
 b=data['k_scale']
 e=data['v_scale']
 if b.dtype!=torch.float32:
  b=b.float()
 if e.dtype!=torch.float32:
  e=e.float()
 qkv=data['qkv']
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 a=data['page_table']
 if a.dtype not in(torch.int32,torch.int64):
  a=a.to(torch.int32)
 a=a.contiguous()
 return cx_v32k_mod_v32s_v32s.cx_v32k_run(qkv,data['k_cache'],data['v_cache'],a,data['seq_lens'].contiguous(),data['positions'].contiguous(),data['cache_loc'].contiguous(),b.reshape(-1).contiguous(),e.reshape(-1).contiguous(),float(c['sm_scale']*c['qk_scale_factor']),float(cx_v32k_math.log2(float(c['rope_theta']))),int(c['window']),float(c['kv_scale'])==1.0)
def attn_kernel_fn(data):
 c=data['config']
 if c['q_len']==1 and c['window']>0 and c['batch']==1 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_d1s(data)
 if c['q_len']==1 and c['window']==0 and c['batch']==1 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_d1f(data)
 if c['q_len']==1 and c['window']>0 and 1<c['batch']<=64 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_d32s(data)
 if c['q_len']==1 and c['window']==0 and 1<c['batch']<=64 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_d32f(data)
 if c['q_len']==8 and c['window']>0 and c['batch']==1 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_v1s(data)
 if c['q_len']==8 and c['window']==0 and c['batch']==1 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_v1f(data)
 if c['q_len']==8 and c['window']>0 and 1<c['batch']<=64 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_v32s(data)
 if c['q_len']==8 and c['window']==0 and 1<c['batch']<=64 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64:
  return cand_run_v32f(data)
 return _s1_base_kernel_fn(data)
from types import SimpleNamespace
from torch.utils.cpp_extension import load_inline
_CX_CPP0=r'''
namespace cxr_d1s {
torch::Tensor cx_d1u_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, std::vector<double> freq, int64_t window, double scale2, int64_t s2);
}  // namespace cxr_d1s

namespace cxr_v1s {
torch::Tensor cx_v1sa_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double nl2t, int64_t window, double scale2, int64_t s2);
}  // namespace cxr_v1s

namespace cxr_v1f {
torch::Tensor cx_v1u_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor acc, torch::Tensor den, double scale, bool wide);
}  // namespace cxr_v1f

// forwarding functions bound to Python
torch::Tensor cx_d1s__cx_d1u_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, std::vector<double> a8, int64_t a9, double a10, int64_t a11) { return cxr_d1s::cx_d1u_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
torch::Tensor cx_v1s__cx_v1sa_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, int64_t a10, double a11, int64_t a12) { return cxr_v1s::cx_v1sa_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
torch::Tensor cx_v1f__cx_v1u_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, torch::Tensor a9, double a10, bool a11) { return cxr_v1f::cx_v1u_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11); }
'''
_CX_CUDA0=r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>
namespace cxr_d1s{

#define CXU_NEG __int_as_float(0xff800000)
#define CXU_QROW 160
#define CXU_RS 64
#define CXU_OS 68
#define CXU_FULL 0xffffffffu

struct CxD1uParams{const int*table;const __nv_bfloat16*qkv;const void*posp;unsigned char*kc;unsigned char*vc;const float*ksp;int mp;int window;int flags;float scale2;const float*vsp;const void*locp;__nv_bfloat16*out;float f[32];};__device__ __forceinline__ void cxu_cp16(unsigned s,const void*g,int bytes){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(s),"l"(g),"r"(bytes):"memory");}__device__ __forceinline__ void cxu_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}template<int N>__device__ __forceinline__ void cxu_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}__device__ __forceinline__ void cxu_ldsm4(unsigned a,unsigned&r0,unsigned&r1,unsigned&r2,unsigned&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");}__device__ __forceinline__ void cxu_ldsm4t(unsigned a,unsigned&r0,unsigned&r1,unsigned&r2,unsigned&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");}__device__ __forceinline__ unsigned cxu_h2(unsigned v){__half2_raw h=__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v&0xffffu),__NV_E4M3);return(unsigned)h.x|((unsigned)h.y<<16);}__device__ __forceinline__ void cxu_h2x2(unsigned v,unsigned&lo,unsigned&hi){asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }":"=r"(lo),"=r"(hi):"r"(v));}__device__ __forceinline__ unsigned cxu_movt(unsigned x){unsigned y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));return y;}__device__ __forceinline__ float2 cxu_h2f2(unsigned u){__half2 h=*reinterpret_cast<__half2*>(&u);return __half22float2(h);}__device__ __forceinline__ unsigned cxu_pk(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<unsigned*>(&h);}__device__ __forceinline__ float cxu_bfr(float x){return __bfloat162float(__float2bfloat16(x));}__device__ __forceinline__ float cxu_bf(unsigned u,int hi){return __uint_as_float(hi?(u&0xffff0000u):(u<<16));}
__device__ __forceinline__ long long cxu_ldi(const void*p,int i,int is64){return is64?((const long long*)p)[i]:(long long)((const int*)p)[i];}__device__ __forceinline__ void cxu_mma4(float*d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ unsigned cxu_mapa(unsigned a,unsigned r){unsigned d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(d):"r"(a),"r"(r));return d;}__device__ __forceinline__ void cxu_sta4(unsigned a,float x,float y,float z,float w,unsigned bar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"::"r"(a),"f"(x),"f"(y),"f"(z),"f"(w),"r"(bar):"memory");}__device__ __forceinline__ void cxu_sta1(unsigned a,float x,unsigned bar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
::"r"(a),"r"(__float_as_uint(x)),"r"(bar):"memory");}__device__ __forceinline__ unsigned cxu_trywait(unsigned bar){unsigned r;asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n":"=r"(r):"r"(bar),"r"(0):"memory");return r;}__device__ __forceinline__ void cxu_sincos(float ang,float&cs,float&sn){const float k=floorf(ang*0.15915494309189535f+0.5f);float r=fmaf(-k,6.2831854820251465f,ang);r=fmaf(-k,-1.7484555314695172e-07f,r);sn=__sinf(r);cs=__cosf(r);}__device__ __forceinline__ void cxu_issue(unsigned ring_s,const unsigned char*kc,const unsigned char*vc,int ph,int nvv,int kh,int lane){if(nvv>0){const int c4=lane&3;
#pragma unroll
for(int it=0;it<4;++it){const int r=it*8+(lane>>2);const int p=__shfl_sync(CXU_FULL,ph,r);const size_t off=(size_t)(p>=0?p:0)*128+kh*64+c4*16;cxu_cp16(ring_s+r*64+((c4^((r>>1)&3))<<4),kc+off,p>=0?16:0);}cxu_commit();
#pragma unroll
for(int it=0;it<4;++it){const int r=it*8+(lane>>2);const int p=__shfl_sync(CXU_FULL,ph,r);const size_t off=(size_t)(p>=0?p:0)*128+kh*64+c4*16;cxu_cp16(ring_s+2048+r*64+((c4^((r>>1)&3))<<4),vc+off,p>=0?16:0);}cxu_commit();}else{cxu_commit();cxu_commit();}}__global__ void __launch_bounds__(160,1)cx_d1u_kernel(const __grid_constant__ CxD1uParams P){__shared__ __align__(128)unsigned char sRing[4][4096];__shared__ __align__(16)unsigned char sQ[8*CXU_QROW];__shared__ __align__(16)float sRecv[16*CXU_RS];__shared__ __align__(16)float sLr[16];__shared__ __align__(8)unsigned long long sMb;const int tid=threadIdx.x,lane=tid&31,w=tid>>5,g=lane>>2,t=lane&3;const int rank=blockIdx.x,kh=blockIdx.y;const unsigned mb_s=(unsigned)__cvta_generic_to_shared(&sMb);if(((P.flags>>8)&3)==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");if(w==4){if(rank>=8){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");asm volatile("barrier.cluster.wait.aligned;\n":::"memory");return;}if(lane==0){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"::"r"(mb_s):"memory");
asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], 4160; }\n"::"r"(mb_s):"memory");asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}__syncwarp();asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");const int hq=kh*8+rank,d=2*lane;const __nv_bfloat16*qkv=P.qkv;const float posf=(float)cxu_ldi(P.posp,0,P.flags&2);const float ks=__ldg(P.ksp),vs=__ldg(P.vsp);long long locv=0;if(rank==0)locv=cxu_ldi(P.locp,0,P.flags&4);asm volatile("griddepcontrol.wait;":::"memory");if(((P.flags>>8)&3)==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");const unsigned uq=*(const unsigned*)(qkv+hq*64+d);const unsigned uk=*(const unsigned*)(qkv+1024+kh*64+d);const unsigned uv=*(const unsigned*)(qkv+1152+kh*64+d);const unsigned ug=*(const unsigned*)(qkv+1280+hq*64+d);float csl,snl;cxu_sincos(posf*P.f[lane],csl,snl);float q0=cxu_bf(uq,0),q1=cxu_bf(uq,1),k0=cxu_bf(uk,0),k1=cxu_bf(uk,1);float sq=q0*q0+q1*q1,sk=k0*k0+k1*k1;
#pragma unroll
for(int o=16;o>0;o>>=1){sq+=__shfl_xor_sync(CXU_FULL,sq,o);sk+=__shfl_xor_sync(CXU_FULL,sk,o);}const float rq=rsqrtf(sq*(1.f/64.f)+1e-5f),rk=rsqrtf(sk*(1.f/64.f)+1e-5f);q0*=rq;q1*=rq;k0*=rk;k1*=rk;const float a0r=q0*csl-q1*snl,a1r=q1*csl+q0*snl;const float c0=k0*csl-k1*snl,c1=k1*csl+k0*snl;const float qsc=P.scale2*ks;const float qa=__half2float(__float2half(cxu_bfr(a0r)*qsc));const float qb=__half2float(__float2half(cxu_bfr(a1r)*qsc));const unsigned k8=(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxu_bfr(c0)/ks,cxu_bfr(c1)/ks),__NV_SATFINITE,__NV_E4M3);const unsigned v8=(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cxu_bf(uv,0)/vs,cxu_bf(uv,1)/vs),__NV_SATFINITE,__NV_E4M3);const float2 kd=cxu_h2f2(cxu_h2(k8)),vd=cxu_h2f2(cxu_h2(v8));float dot=qa*kd.x+qb*kd.y;
#pragma unroll
for(int o=16;o>0;o>>=1)dot+=__shfl_xor_sync(CXU_FULL,dot,o);if(rank==0){const size_t off=(size_t)locv*128+kh*64+d;*(unsigned short*)(P.kc+off)=(unsigned short)(k8&0xffffu);*(unsigned short*)(P.vc+off)=(unsigned short)(v8&0xffffu);}const float wn=exp2f(dot);const float sg0=1.f/(1.f+__expf(-cxu_bf(ug,0))),sg1=1.f/(1.f+__expf(-cxu_bf(ug,1)));asm volatile("barrier.cluster.wait.aligned;\n":::"memory");while(!cxu_trywait(mb_s)){}const float4 la=*(const float4*)&sLr[0];const float4 lb=*(const float4*)&sLr[4];const float4 lc=*(const float4*)&sLr[8];const float4 ld=*(const float4*)&sLr[12];float A0a=wn*vd.x,A1a=wn*vd.y,A0b=0.f,A1b=0.f;
#pragma unroll
for(int src=0;src<16;src+=2){const float2 ov=*(const float2*)(sRecv+src*CXU_RS+d);const float2 ow=*(const float2*)(sRecv+(src+1)*CXU_RS+d);A0a+=ov.x;A1a+=ov.y;A0b+=ow.x;A1b+=ow.y;}const float A0=A0a+A0b,A1=A1a+A1b;const float e0=A0*5.9604644775390625e-08f,e1=A1*5.9604644775390625e-08f;float ss=e0*e0+e1*e1;const float L=wn+((((la.x+la.y)+(la.z+la.w))+((lb.x+lb.y)+(lb.z+lb.w)))+(((lc.x+lc.y)+(lc.z+lc.w))+((ld.x+ld.y)+(ld.z+ld.w))));const float inv=__fdividef(vs,L);const float x0=cxu_bfr(A0*inv),x1=cxu_bfr(A1*inv);const float is=inv*16777216.f;const float is2=is*is*(1.f/64.f);ss+=__shfl_xor_sync(CXU_FULL,ss,16);ss+=__shfl_xor_sync(CXU_FULL,ss,8);ss+=__shfl_xor_sync(CXU_FULL,ss,4);ss+=__shfl_xor_sync(CXU_FULL,ss,2);ss+=__shfl_xor_sync(CXU_FULL,ss,1);const float rn=rsqrtf(fmaf(ss,is2,1e-5f));*(__nv_bfloat162*)(P.out+hq*64+d)=__floats2bfloat162_rn(x0*rn*sg0,x1*rn*sg1);return;}const int gs=P.mp-1;const int window=P.window;const int sfirst=max(0,gs-window+1);const int skb=sfirst+(rank*4+w)*32;const int snv=min(32,gs-skb);int ph=-1;
if(lane<snv)ph=__ldg(P.table+skb+lane);const long long posi=cxu_ldi(P.posp,0,P.flags&2);const int qm=2*w+(lane>>4),q4=lane&15;const float ks=__ldg(P.ksp);const unsigned ring_s=(unsigned)__cvta_generic_to_shared(&sRing[w][0]);cxu_issue(ring_s,P.kc,P.vc,ph,snv,kh,lane);const int seq=(int)posi;const float posf=(float)posi;const int first=max(0,seq-window+1);const int kb=first+(rank*4+w)*32;const int nv=min(32,seq-kb);if(kb!=skb||(nv!=snv&&(nv>0||snv>0))){cxu_wait<0>();__syncwarp();ph=-1;if(lane<nv)ph=__ldg(P.table+kb+lane);cxu_issue(ring_s,P.kc,P.vc,ph,nv,kh,lane);}asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");asm volatile("griddepcontrol.wait;":::"memory");if(((P.flags>>8)&3)==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");const uint2 qraw=*(const uint2*)(P.qkv+(kh*8+qm)*64+4*q4);{float x0=cxu_bf(qraw.x,0),x1=cxu_bf(qraw.x,1),x2=cxu_bf(qraw.y,0),x3=cxu_bf(qraw.y,1);float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(CXU_FULL,ss,1);ss+=__shfl_xor_sync(CXU_FULL,ss,2);ss+=__shfl_xor_sync(CXU_FULL,ss,4);ss+=__shfl_xor_sync(CXU_FULL,ss,8);
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);x0*=r;x1*=r;x2*=r;x3*=r;float c0,s0,c1,s1;cxu_sincos(posf*P.f[2*q4],c0,s0);cxu_sincos(posf*P.f[2*q4+1],c1,s1);const float y0=x0*c0-x1*s0,y1=x1*c0+x0*s0;const float y2=x2*c1-x3*s1,y3=x3*c1+x2*s1;const float qsc=P.scale2*ks;uint2 qw;qw.x=cxu_pk(cxu_bfr(y0)*qsc,cxu_bfr(y1)*qsc);qw.y=cxu_pk(cxu_bfr(y2)*qsc,cxu_bfr(y3)*qsc);*(uint2*)(sQ+qm*CXU_QROW+q4*8)=qw;}asm volatile("bar.sync 1, 128;":::"memory");const int mh=tid>>4,mpart=tid&15;const unsigned recv_s=(unsigned)__cvta_generic_to_shared(sRecv);const unsigned m_ra=cxu_mapa(recv_s+(unsigned)(rank*CXU_RS*4),(unsigned)mh);const unsigned m_la=cxu_mapa((unsigned)__cvta_generic_to_shared(&sLr[rank]),(unsigned)mh);const unsigned m_rb=cxu_mapa(mb_s,(unsigned)mh);asm volatile("barrier.cluster.wait.aligned;\n":::"memory");float*cm=(float*)&sRing[w][0];if(nv>0){uint2 qb[4];
#pragma unroll
for(int c=0;c<4;++c)qb[c]=*(const uint2*)(sQ+g*CXU_QROW+(16*c+4*t)*2);const int mi=lane>>3;unsigned roff[2][2];
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int cc=0;cc<2;++cc){const int row=16*j+8*(mi&1)+(lane&7);const int ch=2*cc+(mi>>1);roff[j][cc]=(unsigned)(row*64+((ch^((row>>1)&3))<<4));}cxu_wait<1>();__syncwarp();float s[2][4];
#pragma unroll
for(int j=0;j<2;++j){s[j][0]=s[j][1]=s[j][2]=s[j][3]=0.f;
#pragma unroll
for(int cc=0;cc<2;++cc){unsigned r0,r1,r2,r3;cxu_ldsm4(ring_s+roff[j][cc],r0,r1,r2,r3);unsigned l0,h0,l1,h1;cxu_h2x2(r0,l0,h0);cxu_h2x2(r1,l1,h1);cxu_mma4(s[j],l0,l1,h0,h1,qb[2*cc].x,qb[2*cc].y);cxu_h2x2(r2,l0,h0);cxu_h2x2(r3,l1,h1);cxu_mma4(s[j],l0,l1,h0,h1,qb[2*cc+1].x,qb[2*cc+1].y);}}if(nv<32){
#pragma unroll
for(int j=0;j<2;++j){const int key=16*j+g;if(key>=nv){s[j][0]=CXU_NEG;s[j][1]=CXU_NEG;}if(key+8>=nv){s[j][2]=CXU_NEG;s[j][3]=CXU_NEG;}}}float m0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));float m1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int o=4;o<32;o<<=1){m0=fmaxf(m0,__shfl_xor_sync(CXU_FULL,m0,o));m1=fmaxf(m1,__shfl_xor_sync(CXU_FULL,m1,o));}float l0=0.f,l1=0.f;unsigned bb[2][2];
#pragma unroll
for(int j=0;j<2;++j){s[j][0]=exp2f(s[j][0]-m0);s[j][2]=exp2f(s[j][2]-m0);s[j][1]=exp2f(s[j][1]-m1);s[j][3]=exp2f(s[j][3]-m1);l0+=s[j][0]+s[j][2];l1+=s[j][1]+s[j][3];bb[j][0]=cxu_movt(cxu_pk(s[j][0],s[j][1]));bb[j][1]=cxu_movt(cxu_pk(s[j][2],s[j][3]));}
#pragma unroll
for(int o=4;o<32;o<<=1){l0+=__shfl_xor_sync(CXU_FULL,l0,o);l1+=__shfl_xor_sync(CXU_FULL,l1,o);}cxu_wait<0>();__syncwarp();float o[4][4];
#pragma unroll
for(int c=0;c<4;++c){o[c][0]=o[c][1]=o[c][2]=o[c][3]=0.f;}const unsigned vS=ring_s+2048;
#pragma unroll
for(int j=0;j<2;++j){
#pragma unroll
for(int cc=0;cc<2;++cc){unsigned R0,R1,R2,R3;cxu_ldsm4t(vS+roff[j][cc],R0,R1,R2,R3);unsigned a0,a1,a2,a3;cxu_h2x2(__byte_perm(R0,R1,0x6420),a0,a2);cxu_h2x2(__byte_perm(R0,R1,0x7531),a1,a3);cxu_mma4(o[2*cc],a0,a1,a2,a3,bb[j][0],bb[j][1]);cxu_h2x2(__byte_perm(R2,R3,0x6420),a0,a2);cxu_h2x2(__byte_perm(R2,R3,0x7531),a1,a3);cxu_mma4(o[2*cc+1],a0,a1,a2,a3,bb[j][0],bb[j][1]);}}__syncwarp();const float f0=exp2f(m0),f1=exp2f(m1);if(g==0){cm[2*t]=f0*l0;cm[2*t+1]=f1*l1;}
#pragma unroll
for(int c=0;c<4;++c){*(float2*)(cm+8+(2*t)*CXU_OS+16*c+2*g)=make_float2(o[c][0]*f0,o[c][2]*f0);*(float2*)(cm+8+(2*t+1)*CXU_OS+16*c+2*g)=make_float2(o[c][1]*f1,o[c][3]*f1);}}else{const float4 z4=make_float4(0.f,0.f,0.f,0.f);for(int i=lane;i<138;i+=32)*(float4*)(cm+4*i)=z4;}asm volatile("bar.sync 1, 128;":::"memory");if(((P.flags>>8)&3)==3)asm volatile("griddepcontrol.launch_dependents;":::"memory");{float L=0.f,a0=0.f,a1=0.f,a2=0.f,a3=0.f;
#pragma unroll
for(int ww=0;ww<4;++ww){const float*cw=(const float*)&sRing[ww][0];L+=cw[mh];const float4 v=*(const float4*)(cw+8+mh*CXU_OS+4*mpart);a0+=v.x;a1+=v.y;a2+=v.z;a3+=v.w;}cxu_sta4(m_ra+mpart*16,a0,a1,a2,a3,m_rb);if(mpart==0)cxu_sta1(m_la,L,m_rb);}}torch::Tensor cx_d1u_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor pos,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,std::vector<double>freq,int64_t window,double scale2,int64_t s2){TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_d1u: window too large");CxD1uParams P;P.table=(const int*)pt.data_ptr();P.qkv=(const __nv_bfloat16*)qkv.data_ptr();P.posp=(const void*)pos.data_ptr();P.kc=(unsigned char*)kc.data_ptr();P.vc=(unsigned char*)vc.data_ptr();P.ksp=(const float*)ks.data_ptr();P.mp=(int)pt.size(1);P.window=(int)window;P.flags=(pos.scalar_type()==torch::kInt64?2:0)|(loc.scalar_type()==torch::kInt64?4:0)|(int)(((s2>>1)&3)<<8);P.scale2=(float)scale2;P.vsp=(const float*)vs.data_ptr();P.locp=(const void*)loc.data_ptr();auto out=torch::empty({1,1,1024},qkv.options().dtype(torch::kBFloat16));
P.out=(__nv_bfloat16*)out.data_ptr();for(int i=0;i<32;++i)P.f[i]=(float)freq[i];cudaStream_t st=at::cuda::getCurrentCUDAStream();static bool attr_done=false;if(!attr_done){cudaFuncSetAttribute(cx_d1u_kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1);attr_done=true;}cudaLaunchConfig_t cfg={};const int s2pad=(int)((s2>>4)&255)*1024;static bool s2pad_attr=false;if(!s2pad_attr){cudaFuncSetAttribute(cx_d1u_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,160*1024);s2pad_attr=true;}cfg.gridDim=dim3(16,2);cfg.blockDim=dim3(160);cfg.dynamicSmemBytes=s2pad;cfg.stream=st;cudaLaunchAttribute attr[2];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim.x=16;attr[0].val.clusterDim.y=1;attr[0].val.clusterDim.z=1;attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=(int)(s2&1);cfg.attrs=attr;cfg.numAttrs=2;cudaLaunchKernelEx(&cfg,cx_d1u_kernel,P);return out;}}
#undef CXU_NEG
#undef CXU_QROW
#undef CXU_RS
#undef CXU_OS
#undef CXU_FULL

namespace cxr_v1s{

#define CXY_NEG __int_as_float(0xff800000)
#define CXY_QROW 160
#define CXY_RING 4352
#define CXY_RS 68
#define CXY_FULL 0xffffffffu

__device__ __forceinline__ void cxy_cp16(unsigned s,const void*g,int bytes){asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"::"r"(s),"l"(g),"r"(bytes):"memory");}__device__ __forceinline__ void cxy_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}template<int N>__device__ __forceinline__ void cxy_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}__device__ __forceinline__ void cxy_ldsm4(unsigned a,unsigned&r0,unsigned&r1,unsigned&r2,unsigned&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");}__device__ __forceinline__ void cxy_ldsm2t(unsigned a,unsigned&r0,unsigned&r1){asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n":"=r"(r0),"=r"(r1):"r"(a):"memory");}__device__ __forceinline__ void cxy_ldsm4t(unsigned a,unsigned&r0,unsigned&r1,unsigned&r2,unsigned&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");
}__device__ __forceinline__ unsigned cxy_h2(unsigned v){__half2_raw h=__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v&0xffffu),__NV_E4M3);return(unsigned)h.x|((unsigned)h.y<<16);}__device__ __forceinline__ void cxy_h2x2(unsigned v,unsigned&lo,unsigned&hi){asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }":"=r"(lo),"=r"(hi):"r"(v));}__device__ __forceinline__ float2 cxy_h2f2(unsigned u){__half2 h=*reinterpret_cast<__half2*>(&u);return __half22float2(h);}__device__ __forceinline__ unsigned cxy_pk(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<unsigned*>(&h);}__device__ __forceinline__ float cxy_bfr(float x){return __bfloat162float(__float2bfloat16(x));}__device__ __forceinline__ float cxy_bf(unsigned u,int hi){return __uint_as_float(hi?(u&0xffff0000u):(u<<16));}__device__ __forceinline__ unsigned cxy_rb2(float a,float b){__nv_bfloat162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<unsigned*>(&h);}__device__ __forceinline__ uint4 cxy_q8(const
__nv_bfloat16*p){return*(const uint4*)p;}__device__ __forceinline__ uint4 cxy_q8(const float*p){const float4 a=*(const float4*)p,c=*(const float4*)(p+4);return make_uint4(cxy_rb2(a.x,a.y),cxy_rb2(a.z,a.w),cxy_rb2(c.x,c.y),cxy_rb2(c.z,c.w));}__device__ __forceinline__ uint2 cxy_q4(const __nv_bfloat16*p){return*(const uint2*)p;}__device__ __forceinline__ uint2 cxy_q4(const float*p){const float4 a=*(const float4*)p;return make_uint2(cxy_rb2(a.x,a.y),cxy_rb2(a.z,a.w));}__device__ __forceinline__ unsigned cxy_q2(const __nv_bfloat16*p){return*(const unsigned*)p;}__device__ __forceinline__ unsigned cxy_q2(const float*p){const float2 a=*(const float2*)p;return cxy_rb2(a.x,a.y);}__device__ __forceinline__ long long cxy_ldi(const void*p,long long i,int is64){return is64?((const long long*)p)[i]:(long long)((const int*)p)[i];}__device__ __forceinline__ void cxy_mma4(float*d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ unsigned cxy_mapa(unsigned a,unsigned r){unsigned d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(d):"r"(a),"r"(r));return d;}__device__ __forceinline__ void cxy_sta4(unsigned a,float x,float y,float z,float w,unsigned bar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"::"r"(a),"f"(x),"f"(y),"f"(z),"f"(w),"r"(bar):"memory");}__device__ __forceinline__ void cxy_sta1(unsigned a,float x,unsigned bar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"::"r"(a),"r"(__float_as_uint(x)),"r"(bar):"memory");}__device__ __forceinline__ unsigned cxy_trywait(unsigned bar){unsigned r;asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n":"=r"(r):"r"(bar),"r"(0):"memory");return r;}__device__ __forceinline__ void cxy_sincos(float ang,float&cs,float&sn){
const float k=floorf(ang*0.15915494309189535f+0.5f);float r=fmaf(-k,6.2831854820251465f,ang);r=fmaf(-k,-1.7484555314695172e-07f,r);sn=__sinf(r);cs=__cosf(r);}__device__ __forceinline__ void cxy_issue(unsigned ring_s,const unsigned char*kc,const unsigned char*vc,int ph,int nvv,int kh,int lane){if(nvv<=0)return;const int c4=lane&3;unsigned so[4];size_t go[4];int nb[4];
#pragma unroll
for(int it=0;it<4;++it){const int r=it*8+(lane>>2);const int p=__shfl_sync(CXY_FULL,ph,r);go[it]=(size_t)(p>=0?p:0)*128+kh*64+c4*16;nb[it]=p>=0?16:0;so[it]=ring_s+r*64+((c4^((r>>1)&3))<<4);cxy_cp16(so[it],kc+go[it],nb[it]);if(it==1)cxy_commit();}cxy_commit();
#pragma unroll
for(int it=0;it<4;++it){cxy_cp16(so[it]+2048,vc+go[it],nb[it]);if(it==1)cxy_commit();}cxy_commit();}__device__ __forceinline__ unsigned cxv_ex2h(float ya,float yb){ya=fmaxf(ya,-13.f);yb=fmaxf(yb,-13.f);const float ta=__fadd_rn(ya,12582927.f),tb=__fadd_rn(yb,12582927.f);const float fa=__fsub_rn(ya,__fsub_rn(ta,12582927.f));const float fb=__fsub_rn(yb,__fsub_rn(tb,12582927.f));unsigned fh;asm("cvt.rn.f16x2.f32 %0, %1, %2;":"=r"(fh):"f"(fb),"f"(fa));unsigned p;asm("{\n\t.reg .b32 c3, c2, c1, c0;\n\t""mov.b32 c3, 0x2B1B2B1B;\n\tmov.b32 c2, 0x33B033B0;\n\tmov.b32 c1, 0x398C398C;\n\tmov.b32 c0, 0x3C003C00;\n\t""fma.rn.f16x2 %0, %1, c3, c2;\n\t""fma.rn.f16x2 %0, %0, %1, c1;\n\t""fma.rn.f16x2 %0, %0, %1, c0;\n\t}":"=&r"(p):"r"(fh));const unsigned e=__byte_perm(__float_as_uint(ta),__float_as_uint(tb),0x5410)<<10;return p+e-0x3C003C00u;}__device__ __forceinline__ unsigned cxy_e2h2(float a,float b){unsigned r;asm("{ .reg .b32 cxx; cvt.rn.f16x2.f32 cxx, %2, %1; ex2.approx.f16x2 %0, cxx; }":"=r"(r):"f"(a),"f"(b));return r;
}template<typename QT>__global__ void __cluster_dims__(8,1,1)__launch_bounds__(320,1)cx_v1sa_kernel(const int*__restrict__ table,long long tstride,int mp,int window,unsigned char*kc,unsigned char*vc,const void*__restrict__ seqp,const void*__restrict__ posp,const QT*qkv,const void*__restrict__ locp,const float*__restrict__ ksp,const float*__restrict__ vsp,__nv_bfloat16*__restrict__ out,int W,float scale2,int flags,float nl2t){__shared__ __align__(128)unsigned char sRing[8][CXY_RING];__shared__ __align__(16)unsigned char sQ[16*CXY_QROW];__shared__ __align__(16)float sRecv[16*CXY_RS];__shared__ __align__(16)float sLr[2][8];__shared__ __align__(16)float sK[8][68];__shared__ __align__(16)float sV[8][64];__shared__ __align__(16)float sQo[2][64];__shared__ __align__(8)unsigned long long sMb;const int tid=threadIdx.x,lane=tid&31,w=tid>>5,g=lane>>2,t=lane&3;const int rank=blockIdx.x,kh=blockIdx.y>>2,pr=blockIdx.y&3,b=blockIdx.z;const long long tok0=(long long)b*8;const unsigned mb_s=(unsigned)__cvta_generic_to_shared(&sMb);if(((flags>>8)&3)==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");
if(w>=8){const int a=tid-256,e=w-8;if(a==0){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"::"r"(mb_s):"memory");asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], 4160; }\n"::"r"(mb_s):"memory");asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}__syncwarp();asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");const int ni=a>>3,d0=8*(a&7);const QT*nrow=qkv+(tok0+ni)*W;asm volatile("griddepcontrol.wait;":::"memory");if(((flags>>8)&3)==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");const uint4 kraw=cxy_q8(nrow+1024+kh*64+d0);const uint4 vraw=cxy_q8(nrow+1152+kh*64+d0);const int fm=2*rank+e,fj=2*pr+(fm>>3),fh=kh*8+(fm&7);const unsigned ug=cxy_q2(qkv+(tok0+fj)*W+1280+fh*64+2*lane);const unsigned uq=cxy_q2(qkv+(tok0+fj)*W+fh*64+2*lane);const float fpos=(float)cxy_ldi(posp,tok0+fj,flags&2);const float npos=fpos+(float)(ni-fj);long long locv=0;const bool writer=(pr==0)&&(ni==rank);if(writer)locv=cxy_ldi(locp,tok0+rank,flags&4);const float
ks=__ldg(ksp),vs=__ldg(vsp);const float rks=1.f/ks,rvs=1.f/vs;{const unsigned kw[4]={kraw.x,kraw.y,kraw.z,kraw.w};const unsigned vw[4]={vraw.x,vraw.y,vraw.z,vraw.w};float x[8],y[8];
#pragma unroll
for(int k=0;k<4;++k){x[2*k]=cxy_bf(kw[k],0);x[2*k+1]=cxy_bf(kw[k],1);y[2*k]=cxy_bf(vw[k],0)*rvs;y[2*k+1]=cxy_bf(vw[k],1)*rvs;}float ss=0.f;
#pragma unroll
for(int k=0;k<8;++k)ss+=x[k]*x[k];ss+=__shfl_xor_sync(CXY_FULL,ss,1);ss+=__shfl_xor_sync(CXY_FULL,ss,2);ss+=__shfl_xor_sync(CXY_FULL,ss,4);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int p=0;p<4;++p){float cs,sn;cxy_sincos(npos*exp2f((float)(4*(a&7)+p)*nl2t),cs,sn);const float e0=x[2*p]*r,e1=x[2*p+1]*r;const float y0=e0*cs-e1*sn,y1=e1*cs+e0*sn;x[2*p]=cxy_bfr(y0)*rks;x[2*p+1]=cxy_bfr(y1)*rks;}unsigned k8[4],v8[4];
#pragma unroll
for(int p=0;p<4;++p){k8[p]=(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(x[2*p],x[2*p+1]),__NV_SATFINITE,__NV_E4M3)&0xffffu;v8[p]=(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(y[2*p],y[2*p+1]),__NV_SATFINITE,__NV_E4M3)&0xffffu;}float kd[8],vd[8];
#pragma unroll
for(int p=0;p<4;++p){const float2 kf=cxy_h2f2(cxy_h2(k8[p])),vf=cxy_h2f2(cxy_h2(v8[p]));kd[2*p]=kf.x;kd[2*p+1]=kf.y;vd[2*p]=vf.x;vd[2*p+1]=vf.y;}*(float4*)(&sK[ni][d0])=make_float4(kd[0],kd[1],kd[2],kd[3]);*(float4*)(&sK[ni][d0+4])=make_float4(kd[4],kd[5],kd[6],kd[7]);*(float4*)(&sV[ni][d0])=make_float4(vd[0],vd[1],vd[2],vd[3]);*(float4*)(&sV[ni][d0+4])=make_float4(vd[4],vd[5],vd[6],vd[7]);if(writer){const size_t off=(size_t)locv*128+kh*64+d0;*(uint2*)(kc+off)=make_uint2(k8[0]|(k8[1]<<16),k8[2]|(k8[3]<<16));*(uint2*)(vc+off)=make_uint2(v8[0]|(v8[1]<<16),v8[2]|(v8[3]<<16));}}const float sg0=1.f/(1.f+__expf(-cxy_bf(ug,0))),sg1=1.f/(1.f+__expf(-cxy_bf(ug,1)));{float q0=cxy_bf(uq,0),q1=cxy_bf(uq,1);float sq=q0*q0+q1*q1;
#pragma unroll
for(int o=16;o>0;o>>=1)sq+=__shfl_xor_sync(CXY_FULL,sq,o);const float rq=rsqrtf(sq*(1.f/64.f)+1e-5f);q0*=rq;q1*=rq;float cs,sn;cxy_sincos(fpos*exp2f((float)lane*nl2t),cs,sn);const float y0=q0*cs-q1*sn,y1=q1*cs+q0*sn;const float qsc=scale2*ks;const float2 qh=cxy_h2f2(cxy_pk(cxy_bfr(y0)*qsc,cxy_bfr(y1)*qsc));*(float2*)(&sQo[e][2*lane])=qh;}asm volatile("bar.sync 3, 64;":::"memory");float nL=0.f,na0=0.f,na1=0.f;{const int i=lane>>2,pt4=lane&3;const float*qr=&sQo[e][16*pt4];const float*kr=&sK[i][16*pt4];float dot=0.f;
#pragma unroll
for(int k=0;k<16;++k)dot=fmaf(qr[k],kr[k],dot);dot+=__shfl_xor_sync(CXY_FULL,dot,1);dot+=__shfl_xor_sync(CXY_FULL,dot,2);const float pn=(i<=fj)?exp2f(dot):0.f;
#pragma unroll
for(int i2=0;i2<8;++i2){const float pi=__shfl_sync(CXY_FULL,pn,4*i2);const float2 vv=*(const float2*)(&sV[i2][2*lane]);nL+=pi;na0=fmaf(pi,vv.x,na0);na1=fmaf(pi,vv.y,na1);}}__nv_bfloat162*optr=(__nv_bfloat162*)(out+(size_t)(tok0+fj)*1024+fh*64+2*lane);const float*rbase=sRecv+e*CXY_RS;while(!cxy_trywait(mb_s)){}float Lv[8];float2 Ov[8];{const float4 la4=*(const float4*)&sLr[e][0];const float4 lb4=*(const float4*)&sLr[e][4];Lv[0]=la4.x;Lv[1]=la4.y;Lv[2]=la4.z;Lv[3]=la4.w;Lv[4]=lb4.x;Lv[5]=lb4.y;Lv[6]=lb4.z;Lv[7]=lb4.w;}
#pragma unroll
for(int src=0;src<8;++src){const float*rp=rbase+src*2*CXY_RS;Ov[src]=*(const float2*)(rp+2*lane);}
#pragma unroll
for(int q=0;q<4;++q){Lv[q]+=Lv[q+4];Ov[q].x+=Ov[q+4].x;Ov[q].y+=Ov[q+4].y;}
#pragma unroll
for(int q=0;q<2;++q){Lv[q]+=Lv[q+2];Ov[q].x+=Ov[q+2].x;Ov[q].y+=Ov[q+2].y;}const float a0=na0+(Ov[0].x+Ov[1].x);const float a1=na1+(Ov[0].y+Ov[1].y);const float c0=a0*2.3283064365386963e-10f,c1=a1*2.3283064365386963e-10f;float ss;{unsigned sq0,sq1;asm("cvt.rna.tf32.f32 %0, %1;":"=r"(sq0):"f"(c0*c0));asm("cvt.rna.tf32.f32 %0, %1;":"=r"(sq1):"f"(c1*c1));float e0,e1,e2,e3;asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%6}, {%7,%7,%7,%7};":"=f"(e0),"=f"(e1),"=f"(e2),"=f"(e3):"r"(0x3F800000u),"r"(sq0),"r"(sq1),"f"(0.f));unsigned gs0,gs1;asm("cvt.rna.tf32.f32 %0, %1;":"=r"(gs0):"f"(e0));asm("cvt.rna.tf32.f32 %0, %1;":"=r"(gs1):"f"(e1));float f0,f1,f2,f3;asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%6}, {%7,%7,%7,%7};":"=f"(f0),"=f"(f1),"=f"(f2),"=f"(f3):"r"(0x3F800000u),"r"(gs0),"r"(gs1),"f"(0.f));(void)e2;(void)e3;(void)f1;(void)f2;(void)f3;ss=f0;}const float L=nL+(Lv[0]+Lv[1]);const float inv=__fdividef(vs,L);const float
x0=cxy_bfr(a0*inv),x1=cxy_bfr(a1*inv);const float is=inv*4294967296.f;const float is2=is*is*(1.f/64.f);const float rn=rsqrtf(fmaf(ss,is2,1e-5f));*optr=__floats2bfloat162_rn(x0*rn*sg0,x1*rn*sg1);return;}const int gs=mp-8;const int sfirst=max(0,gs-window+1);const int skb=sfirst+(rank*8+w)*32;const int snv=min(32,gs-skb);int ph=-1;if(lane<snv)ph=__ldg(table+(size_t)b*tstride+skb+lane);const int qm=tid>>4,q4=tid&15;const int qj=2*pr+(qm>>3),qhd=kh*8+(qm&7);const long long qposi=cxy_ldi(posp,tok0+qj,flags&2);const float qpos=(float)qposi;const int seq=(int)qposi-qj;(void)seqp;const float ks=__ldg(ksp);const unsigned ring_s=(unsigned)__cvta_generic_to_shared(&sRing[w][0]);cxy_issue(ring_s,kc,vc,ph,snv,kh,lane);const int first=max(0,seq-window+1);const int kb=first+(rank*8+w)*32;const int nv=min(32,seq-kb);if(kb!=skb||(nv!=snv&&(nv>0||snv>0))){cxy_wait<0>();__syncwarp();ph=-1;if(lane<nv)ph=__ldg(table+(size_t)b*tstride+kb+lane);cxy_issue(ring_s,kc,vc,ph,nv,kh,lane);}asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");
asm volatile("griddepcontrol.wait;":::"memory");if(((flags>>8)&3)==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");const uint2 qraw=cxy_q4(qkv+(tok0+qj)*W+qhd*64+4*q4);{float x0=cxy_bf(qraw.x,0),x1=cxy_bf(qraw.x,1),x2=cxy_bf(qraw.y,0),x3=cxy_bf(qraw.y,1);float ss=x0*x0+x1*x1+x2*x2+x3*x3;ss+=__shfl_xor_sync(CXY_FULL,ss,1);ss+=__shfl_xor_sync(CXY_FULL,ss,2);ss+=__shfl_xor_sync(CXY_FULL,ss,4);ss+=__shfl_xor_sync(CXY_FULL,ss,8);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);x0*=r;x1*=r;x2*=r;x3*=r;float c0,s0,c1,s1;cxy_sincos(qpos*exp2f((float)(2*q4)*nl2t),c0,s0);cxy_sincos(qpos*exp2f((float)(2*q4+1)*nl2t),c1,s1);const float y0=x0*c0-x1*s0,y1=x1*c0+x0*s0;const float y2=x2*c1-x3*s1,y3=x3*c1+x2*s1;const float qsc=scale2*ks;uint2 qw;qw.x=cxy_pk(cxy_bfr(y0)*qsc,cxy_bfr(y1)*qsc);qw.y=cxy_pk(cxy_bfr(y2)*qsc,cxy_bfr(y3)*qsc);*(uint2*)(sQ+qm*CXY_QROW+q4*8)=qw;}asm volatile("bar.sync 2, 256;":::"memory");float*cm=(float*)&sRing[w][0];if(nv>0){unsigned qg[4][2],qh[4][2];
#pragma unroll
for(int c=0;c<4;++c){const uint2 a=*(const uint2*)(sQ+g*CXY_QROW+(16*c+4*t)*2);const uint2 bq=*(const uint2*)(sQ+(g+8)*CXY_QROW+(16*c+4*t)*2);qg[c][0]=a.x;qg[c][1]=a.y;qh[c][0]=bq.x;qh[c][1]=bq.y;}cxy_wait<3>();__syncwarp();float s[4][4];
#pragma unroll
for(int j=0;j<4;++j){if(j==2){cxy_wait<2>();__syncwarp();}s[j][0]=s[j][1]=s[j][2]=s[j][3]=0.f;float sx[4]={0.f,0.f,0.f,0.f};const int row=8*j+(lane&7);unsigned rr[4];cxy_ldsm4(ring_s+row*64+((((lane>>3))^((row>>1)&3))<<4),rr[0],rr[1],rr[2],rr[3]);
#pragma unroll
for(int mi=0;mi<4;++mi){unsigned b0,b1;cxy_h2x2(rr[mi],b0,b1);cxy_mma4((mi&1)?sx:s[j],qg[mi][0],qh[mi][0],qg[mi][1],qh[mi][1],b0,b1);}s[j][0]+=sx[0];s[j][1]+=sx[1];s[j][2]+=sx[2];s[j][3]+=sx[3];}const int lo0=seq+2*pr-window+1,lo1=lo0+1;if(nv<32||kb<lo1){
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int e=0;e<2;++e){const int key=kb+8*j+2*t+e;const bool ok=key<seq;if(!(ok&&key>=lo0))s[j][e]=CXY_NEG;if(!(ok&&key>=lo1))s[j][2+e]=CXY_NEG;}}float m0=fmaxf(fmaxf(fmaxf(s[0][0],s[0][1]),fmaxf(s[1][0],s[1][1])),fmaxf(fmaxf(s[2][0],s[2][1]),fmaxf(s[3][0],s[3][1])));float m1=fmaxf(fmaxf(fmaxf(s[0][2],s[0][3]),fmaxf(s[1][2],s[1][3])),fmaxf(fmaxf(s[2][2],s[2][3]),fmaxf(s[3][2],s[3][3])));m0=fmaxf(m0,__shfl_xor_sync(CXY_FULL,m0,1));m0=fmaxf(m0,__shfl_xor_sync(CXY_FULL,m0,2));m1=fmaxf(m1,__shfl_xor_sync(CXY_FULL,m1,1));m1=fmaxf(m1,__shfl_xor_sync(CXY_FULL,m1,2));const float sm0=(m0==CXY_NEG)?0.f:m0,sm1=(m1==CXY_NEG)?0.f:m1;const float f0=(m0==CXY_NEG)?0.f:exp2f(m0);const float f1=(m1==CXY_NEG)?0.f:exp2f(m1);unsigned pa[2][4];
#pragma unroll
for(int u=0;u<2;++u){pa[u][0]=cxy_e2h2(s[2*u][0]-sm0,s[2*u][1]-sm0);pa[u][1]=cxy_e2h2(s[2*u][2]-sm1,s[2*u][3]-sm1);pa[u][2]=cxy_e2h2(s[2*u+1][0]-sm0,s[2*u+1][1]-sm0);pa[u][3]=cxy_e2h2(s[2*u+1][2]-sm1,s[2*u+1][3]-sm1);}float dl[4]={0.f,0.f,0.f,0.f};cxy_mma4(dl,pa[0][0],pa[0][1],pa[0][2],pa[0][3],0x3C003C00u,0x3C003C00u);cxy_mma4(dl,pa[1][0],pa[1][1],pa[1][2],pa[1][3],0x3C003C00u,0x3C003C00u);const float l0=dl[0],l1=dl[2];float o[4][2][4];
#pragma unroll
for(int cg=0;cg<4;++cg)
#pragma unroll
for(int e=0;e<2;++e){o[cg][e][0]=o[cg][e][1]=o[cg][e][2]=o[cg][e][3]=0.f;}const unsigned vS=ring_s+2048;cxy_wait<0>();__syncwarp();
#pragma unroll
for(int cg=0;cg<4;++cg){unsigned R[4];cxy_ldsm4t(vS+lane*64+((cg^((lane>>1)&3))<<4),R[0],R[1],R[2],R[3]);
#pragma unroll
for(int u=0;u<2;++u){const unsigned ev=__byte_perm(R[2*u],R[2*u+1],0x6420);const unsigned od=__byte_perm(R[2*u],R[2*u+1],0x7531);unsigned ce0,ce1,co0,co1;cxy_h2x2(ev,ce0,ce1);cxy_h2x2(od,co0,co1);cxy_mma4(o[cg][0],pa[u][0],pa[u][1],pa[u][2],pa[u][3],ce0,ce1);cxy_mma4(o[cg][1],pa[u][0],pa[u][1],pa[u][2],pa[u][3],co0,co1);}}__syncwarp();if(t==0){cm[g]=f0*l0;cm[g+8]=f1*l1;}
#pragma unroll
for(int cg=0;cg<4;++cg){*(float4*)(cm+16+g*64+((16*cg+4*t)^((g&1)<<4)))=make_float4(o[cg][0][0]*f0,o[cg][1][0]*f0,o[cg][0][1]*f0,o[cg][1][1]*f0);*(float4*)(cm+16+(g+8)*64+((16*cg+4*t)^((g&1)<<4)))=make_float4(o[cg][0][2]*f1,o[cg][1][2]*f1,o[cg][0][3]*f1,o[cg][1][3]*f1);}}else{const float4 z4=make_float4(0.f,0.f,0.f,0.f);for(int i=lane;i<260;i+=32)*(float4*)(cm+4*i)=z4;}asm volatile("bar.sync 2, 256;":::"memory");if(((flags>>8)&3)==3)asm volatile("griddepcontrol.launch_dependents;":::"memory");{const int h=tid>>4,part=tid&15;const unsigned recv_s=(unsigned)__cvta_generic_to_shared(sRecv);const unsigned dst=(unsigned)(h>>1);const unsigned la=recv_s+(unsigned)(((rank*2+(h&1))*CXY_RS)*4);float Lw[8];float4 vw[8];const int voff=16+h*64+((4*part)^((h&1)<<4));
#pragma unroll
for(int ww=0;ww<8;++ww){const float*cw=(const float*)&sRing[ww][0];Lw[ww]=cw[h];vw[ww]=*(const float4*)(cw+voff);}
#pragma unroll
for(int q=0;q<4;++q){Lw[q]+=Lw[q+4];vw[q].x+=vw[q+4].x;vw[q].y+=vw[q+4].y;vw[q].z+=vw[q+4].z;vw[q].w+=vw[q+4].w;}
#pragma unroll
for(int q=0;q<2;++q){Lw[q]+=Lw[q+2];vw[q].x+=vw[q+2].x;vw[q].y+=vw[q+2].y;vw[q].z+=vw[q+2].z;vw[q].w+=vw[q+2].w;}const float L=Lw[0]+Lw[1];const float a0=vw[0].x+vw[1].x,a1=vw[0].y+vw[1].y,a2=vw[0].z+vw[1].z,a3=vw[0].w+vw[1].w;asm volatile("barrier.cluster.wait.aligned;\n":::"memory");const unsigned ra=cxy_mapa(la,dst);const unsigned rb=cxy_mapa(mb_s,dst);cxy_sta4(ra+part*16,a0,a1,a2,a3,rb);if(part==0)cxy_sta1(cxy_mapa((unsigned)__cvta_generic_to_shared(&sLr[h&1][rank]),dst),L,rb);}}template<typename QT>torch::Tensor cx_v1sa_go(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,torch::Tensor pos,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,double nl2t,int64_t window,double scale2,int64_t s2){TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_v1sa: window too large");const int B=(int)seq.numel();const int W=(int)qkv.size(-1);const int mp=(int)pt.size(1);const int flags=(seq.scalar_type()==torch::kInt64?1:0)|(pos.scalar_type()==torch::kInt64?2:0)|(loc.scalar_type()==torch::kInt64?4:0);
auto out=torch::empty({B,8,1024},qkv.options().dtype(torch::kBFloat16));cudaStream_t st=at::cuda::getCurrentCUDAStream();cudaLaunchConfig_t cfg={};const int s2pad=(int)((s2>>4)&255)*1024;static bool s2pad_attr=false;if(!s2pad_attr){cudaFuncSetAttribute(cx_v1sa_kernel<QT>,cudaFuncAttributeMaxDynamicSharedMemorySize,160*1024);s2pad_attr=true;}cfg.gridDim=dim3(8,8,B);cfg.blockDim=dim3(320);cfg.dynamicSmemBytes=s2pad;cfg.stream=st;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=(int)(s2&1);cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,cx_v1sa_kernel<QT>,(const int*)pt.data_ptr(),(long long)pt.stride(0),mp,(int)window,(unsigned char*)kc.data_ptr(),(unsigned char*)vc.data_ptr(),(const void*)seq.data_ptr(),(const void*)pos.data_ptr(),(const QT*)qkv.data_ptr(),(const void*)loc.data_ptr(),(const float*)ks.data_ptr(),(const float*)vs.data_ptr(),(__nv_bfloat16*)out.data_ptr(),W,(float)scale2,flags|(int)(((s2>>1)&3)<<8),(float)nl2t);
return out;}torch::Tensor cx_v1sa_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,torch::Tensor pos,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,double nl2t,int64_t window,double scale2,int64_t s2){if(qkv.scalar_type()==torch::kFloat32)return cx_v1sa_go<float>(qkv,kc,vc,pt,seq,pos,loc,ks,vs,nl2t,window,scale2,s2);TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16, "cx_v1sa: qkv bf16 or fp32");return cx_v1sa_go<__nv_bfloat16>(qkv,kc,vc,pt,seq,pos,loc,ks,vs,nl2t,window,scale2,s2);}}
#undef CXY_NEG
#undef CXY_QROW
#undef CXY_RING
#undef CXY_RS
#undef CXY_FULL

namespace cxr_v1f{

#define CX_VQA_NST 4
#define CX_VQA_KST 16384
#define CX_VQA_VTST 18432
#define CX_VQA_VTH 9216
#define CX_VQA_OFF_R (CX_VQA_NST * CX_VQA_KST)
#define CX_VQA_OFF_VT (CX_VQA_OFF_R + CX_VQA_NST * CX_VQA_KST)
#define CX_VQA_OFF_Q (CX_VQA_OFF_VT + CX_VQA_NST * CX_VQA_VTST)
#define CX_VQA_OFF_BAR (CX_VQA_OFF_Q + 16384)
#define CX_VQA_SMEM (CX_VQA_OFF_BAR + 128 + 1024)
#define CX_VQA_NINF __int_as_float(0xff800000)
#define CX_VQA_FULLM 0xffffffffu

__device__ __forceinline__ void cx_vqa_h_pdl_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}__device__ __forceinline__ void cx_vqa_h_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__ void cx_vqa_h_mbar_init(uint32_t a,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(a),"r"(c):"memory");}__device__ __forceinline__ void cx_vqa_h_mbar_arrive(uint32_t a){asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }"::"r"(a):"memory");}__device__ __forceinline__ void cx_vqa_h_mbar_wait(uint32_t a,int par){asm volatile("{ .reg .pred p; CXUW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXUW; }"::"r"(a),"r"(par):"memory");}__device__ __forceinline__ void cx_vqa_h_cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(a):"memory");}__device__ __forceinline__ void cx_vqa_h_cp16(uint32_t s,const void*g,int n,uint64_t pol){(void)pol;asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
::"r"(s),"l"(g),"r"(n):"memory");}__device__ __forceinline__ void cx_vqa_h_commit(){asm volatile("cp.async.commit_group;":::"memory");}template<int N>__device__ __forceinline__ void cx_vqa_h_cpwait(){asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");}__device__ __forceinline__ void cx_vqa_h_fence_async(){asm volatile("fence.proxy.async.shared::cta;":::"memory");}__device__ __forceinline__ void cx_vqa_h_bar(int id){asm volatile("bar.sync %0, 128;"::"r"(id):"memory");}__device__ __forceinline__ void cx_vqa_h_wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}__device__ __forceinline__ void cx_vqa_h_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}__device__ __forceinline__ void cx_vqa_h_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}__device__ __forceinline__ uint64_t cx_vqa_h_desc(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)64<<32)|((uint64_t)1<<62);}__device__ __forceinline__ void cx_vqa_h_sts4(uint32_t a,uint4 v){asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
::"r"(a),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__ __forceinline__ void cx_vqa_h_stsf2(uint32_t a,float x,float y){asm volatile("st.shared.v2.f32 [%0], {%1, %2};"::"r"(a),"f"(x),"f"(y):"memory");}__device__ __forceinline__ void cx_vqa_h_stsf1(uint32_t a,float x){asm volatile("st.shared.f32 [%0], %1;"::"r"(a),"f"(x):"memory");}__device__ __forceinline__ void cx_vqa_h_ldsm4t(uint32_t a,uint32_t*r){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a):"memory");}__device__ __forceinline__ void cx_vqa_h_stsm4(uint32_t a,uint32_t x,uint32_t y,uint32_t z,uint32_t w){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(x),"r"(y),"r"(z),"r"(w):"memory");}__device__ __forceinline__ void cx_vqa_h_bulk_red(float*g,uint32_t s,int bytes){asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"::"l"(g),"r"(s),"r"(bytes):"memory");}__device__ __forceinline__ uint32_t cx_vqa_h_pk4(float
a,float b,float c,float d){unsigned short lo,hi;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(lo):"f"(b),"f"(a));asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(hi):"f"(d),"f"(c));return(uint32_t)lo|((uint32_t)hi<<16);}__device__ __forceinline__ unsigned short cx_vqa_h_pk2(float a,float b){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(r):"f"(b),"f"(a));return r;}__device__ __forceinline__ float2 cx_vqa_h_dec2(unsigned short u){unsigned r;asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(r):"h"(u));__half2 hh=*reinterpret_cast<__half2*>(&r);return __half22float2(hh);}__device__ __forceinline__ float cx_vqa_h_bl(unsigned u){return __uint_as_float(u<<16);}__device__ __forceinline__ float cx_vqa_h_bh(unsigned u){return __uint_as_float(u&0xffff0000u);}__device__ __forceinline__ float cx_vqa_h_bfr(float x){return __bfloat162float(__float2bfloat16(x));}__device__ __forceinline__ float cx_vqa_h_exp2p(float x){x=fmaxf(x,-126.f);const float y=__fadd_rn(x,12582912.f);const float j=__fsub_rn(y,12582912.f);const float f=__fsub_rn(x,
j);const float p=fmaf(fmaf(fmaf(0.05550411f,f,0.24022651f),f,0.69314718f),f,1.0f);return __int_as_float(__float_as_int(p)+(__float_as_int(y)<<23));}__device__ __forceinline__ float2 cx_vqa_h_ldcg2(const float*p){float2 v;asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];":"=f"(v.x),"=f"(v.y):"l"(p):"memory");return v;}__device__ __forceinline__ float cx_vqa_h_ldcg(const float*p){float v;asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void cx_vqa_h_qk(float*d,uint64_t da,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),
"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"l"(da),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_vqa_h_pv(float*d,const uint32_t*a,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1; }"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_vqa_h_issue(uint32_t kd,uint32_t vd,const uint8_t*kc,const uint8_t*vc,int ph,int warp,int lane,uint32_t kb,uint64_t pol){const int ch=lane&7;int prow[8];
#pragma unroll
for(int k=0;k<8;++k)prow[k]=__shfl_sync(CX_VQA_FULLM,ph,4*k+(lane>>3));
#pragma unroll
for(int k=0;k<8;++k){const int row=32*warp+4*k+(lane>>3);const uint32_t off=row*128+((ch^(row&7))<<4);const bool ok=prow[k]>=0;const size_t src=ok?(size_t)prow[k]*128+ch*16:0;cx_vqa_h_cp16(kd+off,kc+src,ok?16:0,pol);}cx_vqa_h_cp_mbar_arrive(kb);
#pragma unroll
for(int k=0;k<8;++k){const int row=32*warp+4*k+(lane>>3);const uint32_t off=row*128+((ch^(row&7))<<4);const bool ok=prow[k]>=0;const size_t src=ok?(size_t)prow[k]*128+ch*16:0;cx_vqa_h_cp16(vd+off,vc+src,ok?16:0,pol);}}__device__ __forceinline__ void cx_vqa_h_trans(uint32_t raw,uint32_t vt,uint32_t ldoff,uint32_t stoff,int lr){
#pragma unroll
for(int h=0;h<2;++h){uint32_t R[4][4];
#pragma unroll
for(int cd=0;cd<4;++cd)cx_vqa_h_ldsm4t(raw+ldoff+((lr^(4*h+cd))<<4),R[cd]);
#pragma unroll
for(int cd=0;cd<4;++cd){const uint32_t e0=__byte_perm(R[cd][0],R[cd][1],0x6420);const uint32_t o0=__byte_perm(R[cd][0],R[cd][1],0x7531);const uint32_t e1=__byte_perm(R[cd][2],R[cd][3],0x6420);const uint32_t o1=__byte_perm(R[cd][2],R[cd][3],0x7531);cx_vqa_h_stsm4(vt+h*CX_VQA_VTH+cd*2048+stoff,e0,o0,e1,o1);}}}__device__ __forceinline__ uint32_t cx_vqa_h_ex2h(float ya,float yb){uint32_t r;asm("{\n\t.reg .b32 x, t, j, f, p, e, cm, cg, c3, c2, c1, c0;\n\t""mov.b32 cm, 0xCB00CB00;\n\tmov.b32 cg, 0x660F660F;\n\t""mov.b32 c3, 0x2B1B2B1B;\n\tmov.b32 c2, 0x33B033B0;\n\tmov.b32 c1, 0x398C398C;\n\tmov.b32 c0, 0x3C003C00;\n\t""cvt.rn.f16x2.f32 x, %2, %1;\n\t""max.f16x2 x, x, cm;\n\t""add.rn.f16x2 t, x, cg;\n\t""sub.rn.f16x2 j, t, cg;\n\t""sub.rn.f16x2 f, x, j;\n\t""fma.rn.f16x2 p, f, c3, c2;\n\t""fma.rn.f16x2 p, p, f, c1;\n\t""fma.rn.f16x2 p, p, f, c0;\n\t""and.b32 e, t, 0x001F001F;\n\t""shl.b32 e, e, 10;\n\t""add.u32 p, p, e;\n\t""sub.u32 %0, p, 0x3C003C00;\n\t}":"=r"(r):"f"(ya),"f"(yb));return r;}__device__ __forceinline__
unsigned short cx_vqa_h_e8h(uint32_t h){unsigned short r;asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(r):"r"(h));return r;}__device__ __forceinline__ uint32_t cx_vqa_h_cat(unsigned short lo,unsigned short hi){uint32_t r;asm("mov.b32 %0, {%1, %2};":"=r"(r):"h"(lo),"h"(hi));return r;}__device__ __forceinline__ void cx_vqa_h_issue_sf(uint32_t kd,uint32_t vd,const uint8_t*kc,const uint8_t*vc,int ph,int warp,int lane,uint32_t kb,uint64_t pol,int kbase,int seqv){const int ch=lane&7;int prow[8];
#pragma unroll
for(int k=0;k<8;++k)prow[k]=__shfl_sync(CX_VQA_FULLM,ph,4*k+(lane>>3));
#pragma unroll
for(int k=0;k<8;++k){const int row=32*warp+4*k+(lane>>3);const uint32_t off=row*128+((ch^(row&7))<<4);const bool ok=prow[k]>=0;const size_t src=ok?(size_t)prow[k]*128+ch*16:0;cx_vqa_h_cp16(kd+off,kc+src,ok?16:0,pol);}cx_vqa_h_cp_mbar_arrive(kb);
#pragma unroll
for(int k=0;k<8;++k){const int row=32*warp+4*k+(lane>>3);const uint32_t off=row*128+((ch^(row&7))<<4);const bool okv=(prow[k]>=0)&&(kbase+row<seqv);const size_t src=okv?(size_t)prow[k]*128+ch*16:0;cx_vqa_h_cp16(vd+off,vc+src,okv?16:0,pol);}}__device__ __forceinline__ void cx_vqa_h_qkh(uint32_t*d,uint64_t da,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1; }":"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]):"l"(da),"l"(db),"r"(sc):"memory");
}__device__ __forceinline__ uint32_t cx_vqa_h_hmax2(uint32_t a,uint32_t b){uint32_t r;asm("max.f16x2 %0, %1, %2;":"=r"(r):"r"(a),"r"(b));return r;}__device__ __forceinline__ float cx_vqa_h_hrow(uint32_t v){float r;asm("{ .reg .b16 l, h; .reg .f32 a, b; mov.b32 {l, h}, %1; cvt.f32.f16 a, l; cvt.f32.f16 b, h; max.f32 %0, a, b; }":"=f"(r):"r"(v));return r;}__device__ __forceinline__ uint32_t cx_vqa_h_h2(float x){uint32_t r;asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }":"=r"(r):"f"(x));return r;}__device__ __forceinline__ uint32_t cx_vqa_h_lp(uint32_t a,uint32_t b,uint32_t c8,uint32_t d){uint32_t r;asm("{ .reg .b32 cxa, cxb, cxk; fma.rn.f16x2 cxa, %1, %3, %4; fma.rn.f16x2 cxb, %2, %3, %4; mov.b32 cxk, 0x64006400; ""max.f16x2 cxa, cxa, cxk; max.f16x2 cxb, cxb, cxk; prmt.b32 %0, cxa, cxb, 0x6420; }":"=r"(r):"r"(a),"r"(b),"r"(c8),"r"(d));return r;}__device__ __forceinline__ float cx_vqa_h_dsnap(float n){return fminf(fmaxf(floorf(fmaf(n,-8.f,1143.549f)),-1024.f),2047.f);}__device__ __forceinline__ uint32_t cx_vqa_h_pkbf(float
a,float b){__nv_bfloat162 r=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&r);}__device__ __forceinline__ void cx_vqa_h_stsu(uint32_t a,uint32_t v){asm volatile("st.shared.b32 [%0], %1;"::"r"(a),"r"(v):"memory");}__device__ __forceinline__ void cx_vqa_h_bulk_redh(unsigned short*g,uint32_t s,int bytes){asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;"::"l"(g),"r"(s),"r"(bytes):"memory");}__device__ __forceinline__ uint2 cx_vqa_h_ldcgu2(const unsigned short*p){uint2 v;asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(p):"memory");return v;}__device__ __forceinline__ void cx_vqa_red4(unsigned short*p,uint32_t a,uint32_t b,uint32_t c,uint32_t d){asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"::"l"(p),"r"(a),"r"(b),"r"(c),"r"(d):"memory");}__device__ __forceinline__ void cx_vqa_redf(float*p,float v){asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"::"l"(p),"f"(v):"memory");}__device__ __forceinline__ void
cx_vqa_qkr(uint32_t*d,const uint32_t*a,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }":"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ uint32_t cx_vqa_lds(uint32_t a){uint32_t v;asm volatile("ld.shared.b32 %0, [%1];":"=r"(v):"r"(a):"memory");return v;}__device__ __forceinline__ unsigned qpv_rn2(float a,float b){__nv_bfloat162
h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<unsigned*>(&h);}__device__ __forceinline__ void qpv_sts2(uint32_t a,unsigned x,unsigned y){asm volatile("st.shared.v2.b32 [%0], {%1, %2};"::"r"(a),"r"(x),"r"(y):"memory");}__device__ __forceinline__ uint4 qpv_lds4(uint32_t a){uint4 v;asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}__device__ __forceinline__ uint32_t cx_v1u_q2(const unsigned short*p){return*(const uint32_t*)p;}__device__ __forceinline__ uint32_t cx_v1u_q2(const float*p){const float2 a=*(const float2*)p;return qpv_rn2(a.x,a.y);}template<typename QT,bool cx_wide>__global__ void __launch_bounds__(384,1)cx_vqa_attn(const QT*__restrict__ qkv,const uint8_t*__restrict__ kc,const uint8_t*__restrict__ vc,const int*__restrict__ ptab,const void*__restrict__ seqp,const float*__restrict__ ksp,float*ACC,int mpf,float scale_l2){constexpr int W=2304;const int mp=mpf&0x7fffffff;const int s64=(int)((unsigned)mpf>>31);const int pstride=mp;unsigned short*ACCH=(unsigned
short*)ACC;float*DEN=ACC+(size_t)4*gridDim.y*2*64*64;extern __shared__ uint8_t cx_vqa_h_smem_raw_cxr_v1f[];uint8_t*sm=(uint8_t*)(((uintptr_t)cx_vqa_h_smem_raw_cxr_v1f+1023)&~(uintptr_t)1023);const uint32_t sb=(uint32_t)__cvta_generic_to_shared(sm);const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int bid=blockIdx.x,b=blockIdx.y,NS=gridDim.x,B=gridDim.y;const uint32_t kfull=sb+CX_VQA_OFF_BAR,vtful=kfull+8*CX_VQA_NST,emptyb=vtful+8*CX_VQA_NST;const int rl=32*warp+lane;const int*ptb=ptab+(size_t)b*pstride;int ph[CX_VQA_NST];int cx_ph4=-1;if(warp<4){{const int idx=(bid+CX_VQA_NST*NS)*128+rl;cx_ph4=idx<mp?__ldg(ptb+idx):-1;}
#pragma unroll
for(int s=0;s<CX_VQA_NST;++s){const int idx=(bid+s*NS)*128+rl;ph[s]=idx<mp?__ldg(ptb+idx):-1;}}else{
#pragma unroll
for(int s=0;s<CX_VQA_NST;++s)ph[s]=-1;}const int seq=s64?(int)((const long long*)seqp)[b]:((const int*)seqp)[b];const int TSW=(mp+127)>>7;const int nt=TSW>bid?(TSW-bid+NS-1)/NS:0;const int h=(warp>>2)-1;const int ctid=tid-128*(h+1);uint4 qr[4];float4 qw[8];
#pragma unroll
for(int i=0;i<4;++i)qr[i]=make_uint4(0u,0u,0u,0u);
#pragma unroll
for(int i=0;i<8;++i)qw[i]=make_float4(0.f,0.f,0.f,0.f);if(warp>=4){if constexpr(sizeof(QT)==4){const int wq4=warp&3;
#pragma unroll
for(int i=0;i<8;++i){const int g4=i*32+lane;qw[i]=__ldg((const float4*)(qkv+(size_t)(b*8+2*wq4+(g4>>7))*W+h*512)+(g4&127));}}else{const int m=ctid>>1,hf=ctid&1,j=m>>3,hh=m&7;const uint4*src=(const uint4*)(qkv+(size_t)(b*8+j)*W+(h*8+hh)*64+hf*32);
#pragma unroll
for(int i=0;i<4;++i)qr[i]=__ldg(src+i);}}if(warp<4){if(tid==0){for(int s=0;s<CX_VQA_NST;++s){cx_vqa_h_mbar_init(kfull+s*8,128);cx_vqa_h_mbar_init(vtful+s*8,128);cx_vqa_h_mbar_init(emptyb+s*8,256);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}asm volatile("bar.sync 4, 128;":::"memory");asm volatile("bar.arrive 5, 384;":::"memory");cx_vqa_h_pdl_launch();uint64_t pol;pol=0ull;
#pragma unroll
for(int s=0;s<CX_VQA_NST;++s){const int idx=(bid+s*NS)*128+rl;if(!(s<nt))ph[s]=-1;(void)idx;}
#pragma unroll
for(int s=0;s<CX_VQA_NST;++s){if(s<nt)cx_vqa_h_issue_sf(sb+s*CX_VQA_KST,sb+CX_VQA_OFF_R+s*CX_VQA_KST,kc,vc,ph[s],warp,lane,kfull+s*8,pol,(bid+s*NS)*128,seq);cx_vqa_h_commit();}int nph=(CX_VQA_NST<nt)?cx_ph4:-1;const int mm=lane>>3,lr=lane&7;const uint32_t ldoff=(uint32_t)((warp*32+mm*8+lr)*128);const int nl=lr*2+(mm&1);const uint32_t stoff=(uint32_t)(nl*128+(((warp*2+(mm>>1))^(nl&7))<<4));for(int d=0;d<nt;++d){const int s=d&(CX_VQA_NST-1);if(d==0)cx_vqa_h_cpwait<3>();else if(d==1)cx_vqa_h_cpwait<2>();else cx_vqa_h_cpwait<1>();__syncwarp();cx_vqa_h_trans(sb+CX_VQA_OFF_R+s*CX_VQA_KST,sb+CX_VQA_OFF_VT+s*CX_VQA_VTST,ldoff,stoff,lr);cx_vqa_h_fence_async();cx_vqa_h_mbar_arrive(vtful+s*8);if(d>=2){const int i=d+2;if(i<nt){const int s2=i&(CX_VQA_NST-1);cx_vqa_h_mbar_wait(emptyb+s2*8,((i>>2)-1)&1);cx_vqa_h_issue_sf(sb+s2*CX_VQA_KST,sb+CX_VQA_OFF_R+s2*CX_VQA_KST,kc,vc,nph,warp,lane,kfull+s2*8,pol,(bid+i*NS)*128,seq);const int idx2=(bid+(i+1)*NS)*128+rl;nph=(i+1<nt&&idx2<mp)?__ldg(ptb+idx2):-1;}cx_vqa_h_commit();}}asm
volatile("cp.async.wait_all;":::"memory");return;}const int wq=warp&3,g=lane>>2,t=lane&3;const uint32_t qs=sb+CX_VQA_OFF_Q+h*8192;const float cx_ks=__ldg(ksp);const float cexp=scale_l2*(cx_wide?1.f:cx_ks);const uint32_t c8h=cx_vqa_h_h2(8.f*cexp);for(int i=ctid;i<CX_VQA_NST*64;i+=128)cx_vqa_h_sts4(sb+CX_VQA_OFF_VT+(i>>6)*CX_VQA_VTST+h*CX_VQA_VTH+8192+(i&63)*16,make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u));{const int m=ctid>>1,hf=ctid&1;float x[32];if constexpr(sizeof(QT)==4){const uint32_t qst=qs+wq*2048;
#pragma unroll
for(int i=0;i<8;++i)qpv_sts2(qst+(i*32+lane)*8,qpv_rn2(qw[i].x,qw[i].y),qpv_rn2(qw[i].z,qw[i].w));__syncwarp();
#pragma unroll
for(int i=0;i<4;++i)qr[i]=qpv_lds4(qst+lane*64+16*i);__syncwarp();}
#pragma unroll
for(int i=0;i<4;++i){x[8*i+0]=cx_vqa_h_bl(qr[i].x);x[8*i+1]=cx_vqa_h_bh(qr[i].x);x[8*i+2]=cx_vqa_h_bl(qr[i].y);x[8*i+3]=cx_vqa_h_bh(qr[i].y);x[8*i+4]=cx_vqa_h_bl(qr[i].z);x[8*i+5]=cx_vqa_h_bh(qr[i].z);x[8*i+6]=cx_vqa_h_bl(qr[i].w);x[8*i+7]=cx_vqa_h_bh(qr[i].w);}float ss=0.f;
#pragma unroll
for(int i=0;i<32;++i)ss+=x[i]*x[i];ss+=__shfl_xor_sync(CX_VQA_FULLM,ss,1);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);uint32_t w[8];
#pragma unroll
for(int i=0;i<8;++i)w[i]=cx_vqa_h_pk4(cx_vqa_h_bfr(x[4*i]*r),cx_vqa_h_bfr(x[4*i+1]*r),cx_vqa_h_bfr(x[4*i+2]*r),cx_vqa_h_bfr(x[4*i+3]*r));cx_vqa_h_sts4(qs+m*128+(((2*hf)^(m&7))<<4),make_uint4(w[0],w[1],w[2],w[3]));cx_vqa_h_sts4(qs+m*128+(((2*hf+1)^(m&7))<<4),make_uint4(w[4],w[5],w[6],w[7]));}cx_vqa_h_fence_async();cx_vqa_h_bar(1+h);uint32_t cx_qa[2][4];{const int cx_r0=16*wq+g;const uint32_t cx_b0=qs+cx_r0*128+4*t;const uint32_t cx_b1=cx_b0+8*128;const int cx_sw=cx_r0&7;
#pragma unroll
for(int cx_k=0;cx_k<2;++cx_k){cx_qa[cx_k][0]=cx_vqa_lds(cx_b0+(((2*cx_k)^cx_sw)<<4));cx_qa[cx_k][1]=cx_vqa_lds(cx_b1+(((2*cx_k)^cx_sw)<<4));cx_qa[cx_k][2]=cx_vqa_lds(cx_b0+(((2*cx_k+1)^cx_sw)<<4));cx_qa[cx_k][3]=cx_vqa_lds(cx_b1+(((2*cx_k+1)^cx_sw)<<4));}}asm volatile("bar.sync 5, 384;":::"memory");cx_vqa_h_pdl_launch();float o[36];
#pragma unroll
for(int i=0;i<36;++i)o[i]=0.f;float m0=CX_VQA_NINF,m1=CX_VQA_NINF;uint32_t pa[4][4];
#pragma unroll
for(int i=0;i<4;++i){pa[i][0]=pa[i][1]=pa[i][2]=pa[i][3]=0u;}int prev_s=-1;const uint64_t dq0=cx_vqa_h_desc(qs);const uint64_t dk0=cx_vqa_h_desc(sb+h*64);const uint64_t dv0=cx_vqa_h_desc(sb+CX_VQA_OFF_VT+h*CX_VQA_VTH);for(int it=0;it<nt;++it){const int s=it&(CX_VQA_NST-1),par=(it>>2)&1;const int kt=(bid+it*NS)*128;cx_vqa_h_mbar_wait(kfull+s*8,par);cx_vqa_h_fence_async();const uint64_t dk=dk0+(uint64_t)((s*CX_VQA_KST)>>4);uint32_t sc[32];cx_vqa_h_wg_fence();if constexpr(cx_wide){float cx_sf[64];cx_vqa_h_qk(cx_sf,dq0,dk,0);cx_vqa_h_qk(cx_sf,dq0+2ull,dk+2ull,1);cx_vqa_h_wg_commit();cx_vqa_h_wg_wait0();
#pragma unroll
for(int cx_i=0;cx_i<16;++cx_i){float cx_a=cx_sf[4*cx_i]*cx_ks;float cx_b=cx_sf[4*cx_i+1]*cx_ks;float cx_c=cx_sf[4*cx_i+2]*cx_ks;float cx_d=cx_sf[4*cx_i+3]*cx_ks;asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(sc[2*cx_i]):"f"(cx_a),"f"(cx_b));asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(sc[2*cx_i+1]):"f"(cx_c),"f"(cx_d));}}else{cx_vqa_qkr(sc,cx_qa[0],dk,0);cx_vqa_qkr(sc,cx_qa[1],dk+2ull,1);cx_vqa_h_wg_commit();cx_vqa_h_wg_wait0();}
#pragma unroll
for(int i=0;i<32;++i)asm volatile("":"+r"(sc[i])::"memory");
#pragma unroll
for(int i=0;i<36;++i)asm volatile("":"+f"(o[i])::"memory");if(prev_s>=0)cx_vqa_h_mbar_arrive(emptyb+prev_s*8);if(kt+128>seq){
#pragma unroll
for(int jn=0;jn<16;++jn){const int key=kt+8*jn+2*t;uint32_t k0=0xffffffffu,f0=0u;if(key>=seq){k0&=0xffff0000u;f0|=0x0000fc00u;}if(key+1>=seq){k0&=0x0000ffffu;f0|=0xfc000000u;}sc[2*jn]=(sc[2*jn]&k0)|f0;sc[2*jn+1]=(sc[2*jn+1]&k0)|f0;}}uint32_t t0[8],t1[8];
#pragma unroll
for(int k=0;k<8;++k){t0[k]=cx_vqa_h_hmax2(sc[4*k],sc[4*k+2]);t1[k]=cx_vqa_h_hmax2(sc[4*k+1],sc[4*k+3]);}
#pragma unroll
for(int k=0;k<4;++k){t0[k]=cx_vqa_h_hmax2(t0[2*k],t0[2*k+1]);t1[k]=cx_vqa_h_hmax2(t1[2*k],t1[2*k+1]);}
#pragma unroll
for(int k=0;k<2;++k){t0[k]=cx_vqa_h_hmax2(t0[2*k],t0[2*k+1]);t1[k]=cx_vqa_h_hmax2(t1[2*k],t1[2*k+1]);}float x0m=cx_vqa_h_hrow(cx_vqa_h_hmax2(t0[0],t0[1])),x1m=cx_vqa_h_hrow(cx_vqa_h_hmax2(t1[0],t1[1]));x0m=fmaxf(x0m,__shfl_xor_sync(CX_VQA_FULLM,x0m,1));x0m=fmaxf(x0m,__shfl_xor_sync(CX_VQA_FULLM,x0m,2));x1m=fmaxf(x1m,__shfl_xor_sync(CX_VQA_FULLM,x1m,1));x1m=fmaxf(x1m,__shfl_xor_sync(CX_VQA_FULLM,x1m,2));const float n0=fmaxf(m0,x0m*cexp),n1=fmaxf(m1,x1m*cexp);const float dd0=cx_vqa_h_dsnap(n0),dd1=cx_vqa_h_dsnap(n1);const float q0=fmaf(dd0,-0.125f,142.943625f),q1=fmaf(dd1,-0.125f,142.943625f);const float a0=exp2f(m0-q0),a1=exp2f(m1-q1);m0=q0;m1=q1;const uint32_t D0=cx_vqa_h_h2(dd0),D1=cx_vqa_h_h2(dd1);
#pragma unroll
for(int i=0;i<32;++i)asm volatile("":"+r"(sc[i])::"memory");
#pragma unroll
for(int kk=0;kk<4;++kk){const int b8=8*kk;pa[kk][0]=cx_vqa_h_lp(sc[b8+0],sc[b8+2],c8h,D0);pa[kk][1]=cx_vqa_h_lp(sc[b8+1],sc[b8+3],c8h,D1);pa[kk][2]=cx_vqa_h_lp(sc[b8+4],sc[b8+6],c8h,D0);pa[kk][3]=cx_vqa_h_lp(sc[b8+5],sc[b8+7],c8h,D1);}
#pragma unroll
for(int kk=0;kk<4;++kk){asm volatile("":"+r"(pa[kk][0]),"+r"(pa[kk][1]),"+r"(pa[kk][2]),"+r"(pa[kk][3])::"memory");}
#pragma unroll
for(int jn=0;jn<8;++jn){o[4*jn]*=a0;o[4*jn+1]*=a0;o[4*jn+2]*=a1;o[4*jn+3]*=a1;}o[32]*=a0;o[34]*=a1;cx_vqa_h_mbar_wait(vtful+s*8,par);const uint64_t dv=dv0+(uint64_t)((s*CX_VQA_VTST)>>4);
#pragma unroll
for(int i=0;i<36;++i)asm volatile("":"+f"(o[i])::"memory");cx_vqa_h_wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)cx_vqa_h_pv(o,pa[kk],dv+(uint64_t)(2*kk),1);cx_vqa_h_wg_commit();prev_s=s;}cx_vqa_h_wg_wait0();
#pragma unroll
for(int i=0;i<36;++i)asm volatile("":"+f"(o[i])::"memory");if(prev_s>=0)cx_vqa_h_mbar_arrive(emptyb+prev_s*8);if(nt>0){const float w0=exp2f(m0-8.f),w1=exp2f(m1-8.f);const int r0=16*wq+g,r1=r0+8;cx_vqa_h_fence_async();{const size_t rbase=((size_t)((bid&7)*B+b)*2+h)*64;unsigned short*a0p=ACCH+(rbase+r0)*64+8*t;unsigned short*a1p=ACCH+(rbase+r1)*64+8*t;uint32_t p0[8],p1[8];
#pragma unroll
for(int jn=0;jn<8;++jn){p0[jn]=cx_vqa_h_pkbf(o[4*jn]*w0,o[4*jn+1]*w0);p1[jn]=cx_vqa_h_pkbf(o[4*jn+2]*w1,o[4*jn+3]*w1);}cx_vqa_red4(a0p,p0[0],p0[1],p0[2],p0[3]);cx_vqa_red4(a0p+32,p0[4],p0[5],p0[6],p0[7]);cx_vqa_red4(a1p,p1[0],p1[1],p1[2],p1[3]);cx_vqa_red4(a1p+32,p1[4],p1[5],p1[6],p1[7]);if(t==0){cx_vqa_redf(DEN+rbase+r0,o[32]*w0);cx_vqa_redf(DEN+rbase+r1,o[34]*w1);}}}}__device__ __forceinline__ float4 cx_vqa_h_ldcg4(const float*p){float4 v;asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(p):"memory");return v;}__device__ __forceinline__ void cx_vqa_h_dec4(uint32_t w,float*f){const float2 a=cx_vqa_h_dec2((unsigned short)(w&0xffffu));const float2 c=cx_vqa_h_dec2((unsigned short)(w>>16));f[0]=a.x;f[1]=a.y;f[2]=c.x;f[3]=c.y;}__device__ __forceinline__ float cx_vqa_h_hsum(float v){v+=__shfl_xor_sync(CX_VQA_FULLM,v,8);v+=__shfl_xor_sync(CX_VQA_FULLM,v,4);v+=__shfl_xor_sync(CX_VQA_FULLM,v,2);v+=__shfl_xor_sync(CX_VQA_FULLM,v,1);return v;}__device__ __forceinline__
float cx_vqa_wsum(float x){
#pragma unroll
for(int d=16;d>=1;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);return x;}__device__ __forceinline__ uint32_t cx_vqa_ld32(const unsigned short*p){uint32_t r;asm volatile("ld.global.cg.u32 %0, [%1];":"=r"(r):"l"(p):"memory");return r;}template<typename QT>__global__ void __launch_bounds__(64,12)cx_vqa_fin(const QT*qkv,uint8_t*kc,uint8_t*vc,const void*locp,int l64,const float*ksp,const float*vsp,float scale_l2,unsigned short*ACC,float*DEN,unsigned short*out,int W){__shared__ __align__(16)unsigned short cx_sk[8][64];__shared__ __align__(16)unsigned short cx_sv[8][64];const int cx_lane=threadIdx.x&31;const int cx_warp=threadIdx.x>>5;const int cx_j=blockIdx.x>>3;const int cx_kh=(blockIdx.x>>2)&1;const int cx_pair=blockIdx.x&3;const int cx_hw=2*cx_pair+cx_warp;const int cx_qh=8*cx_kh+cx_hw;const int cx_b=blockIdx.y;const int cx_B=gridDim.y;const QT*cx_tb=qkv+(size_t)(cx_b*8)*W;const float cx_ks=*ksp,cx_vs=*vsp;const float cx_iks=1.f/cx_ks,cx_ivs=1.f/cx_vs;

#pragma unroll
for(int cx_i=0;cx_i<4;++cx_i){const int cx_tok=cx_warp*4+cx_i;const QT*cx_kp=cx_tb+(size_t)cx_tok*W+1024+cx_kh*64;const QT*cx_vp=cx_tb+(size_t)cx_tok*W+1152+cx_kh*64;const uint32_t cx_ku=cx_v1u_q2(cx_kp+2*cx_lane);const uint32_t cx_vu=cx_v1u_q2(cx_vp+2*cx_lane);float cx_k0=cx_vqa_h_bl(cx_ku),cx_k1=cx_vqa_h_bh(cx_ku);const float cx_rr=rsqrtf(cx_vqa_wsum(cx_k0*cx_k0+cx_k1*cx_k1)/64.f+1e-5f);cx_sk[cx_tok][cx_lane]=cx_vqa_h_pk2(cx_vqa_h_bfr(cx_k0*cx_rr)*cx_iks,cx_vqa_h_bfr(cx_k1*cx_rr)*cx_iks);cx_sv[cx_tok][cx_lane]=cx_vqa_h_pk2(cx_vqa_h_bl(cx_vu)*cx_ivs,cx_vqa_h_bh(cx_vu)*cx_ivs);}const uint32_t cx_qu=cx_v1u_q2(cx_tb+(size_t)cx_j*W+cx_qh*64+2*cx_lane);const uint32_t cx_gu=cx_v1u_q2(cx_tb+(size_t)cx_j*W+1280+cx_qh*64+2*cx_lane);float cx_q0=cx_vqa_h_bl(cx_qu),cx_q1=cx_vqa_h_bh(cx_qu);const float cx_rq=rsqrtf(cx_vqa_wsum(cx_q0*cx_q0+cx_q1*cx_q1)/64.f+1e-5f);const float2 cx_q=cx_vqa_h_dec2(cx_vqa_h_pk2(cx_vqa_h_bfr(cx_q0*cx_rq),cx_vqa_h_bfr(cx_q1*cx_rq)));const float cx_g0=1.f/(1.f+__expf(-cx_vqa_h_bl(cx_gu)));const
float cx_g1=1.f/(1.f+__expf(-cx_vqa_h_bh(cx_gu)));long long cx_loc=l64?((const long long*)locp)[cx_b*8+cx_j]:(long long)((const int*)locp)[cx_b*8+cx_j];__syncthreads();if(cx_pair==0){const size_t cx_off=(size_t)cx_loc*128+cx_kh*64;if(cx_warp==0)*(unsigned short*)(kc+cx_off+2*cx_lane)=cx_sk[cx_j][cx_lane];else*(unsigned short*)(vc+cx_off+2*cx_lane)=cx_sv[cx_j][cx_lane];}float cx_n0=0.f,cx_n1=0.f,cx_den=0.f;
#pragma unroll
for(int cx_i=0;cx_i<8;++cx_i){if(cx_i<=cx_j){const float2 cx_k=cx_vqa_h_dec2(cx_sk[cx_i][cx_lane]);const float2 cx_v=cx_vqa_h_dec2(cx_sv[cx_i][cx_lane]);const float cx_dt=cx_vqa_wsum(cx_q.x*cx_k.x+cx_q.y*cx_k.y);const float cx_p=exp2f(cx_dt*(scale_l2*cx_ks));cx_n0=fmaf(cx_p,cx_v.x,cx_n0);cx_n1=fmaf(cx_p,cx_v.y,cx_n1);cx_den+=cx_p;}}const int cx_m=cx_j*8+cx_hw;const int cx_col=(cx_lane>>4)*32+(cx_lane&3)*8+((cx_lane>>2)&3)*2;cx_vqa_h_pdl_wait();uint32_t cx_av[8];float cx_zv[8];
#pragma unroll
for(int cx_c=0;cx_c<8;++cx_c){const size_t cx_idx=((size_t)(cx_c*cx_B+cx_b)*2+cx_kh)*64+cx_m;cx_av[cx_c]=cx_vqa_ld32(ACC+cx_idx*64+cx_col);cx_zv[cx_c]=cx_vqa_h_ldcg(DEN+cx_idx);}
#pragma unroll
for(int cx_c=0;cx_c<8;++cx_c){cx_n0+=cx_vqa_h_bl(cx_av[cx_c]);cx_n1+=cx_vqa_h_bh(cx_av[cx_c]);cx_den+=cx_zv[cx_c];}__syncwarp();
#pragma unroll
for(int cx_c=0;cx_c<8;++cx_c){const size_t cx_idx=((size_t)(cx_c*cx_B+cx_b)*2+cx_kh)*64+cx_m;*(uint32_t*)(ACC+cx_idx*64+cx_col)=0u;if(cx_lane==0)DEN[cx_idx]=0.f;}const float cx_scale=cx_vs/cx_den;const float cx_a0=cx_vqa_h_bfr(cx_n0*cx_scale);const float cx_a1=cx_vqa_h_bfr(cx_n1*cx_scale);const float cx_ra=rsqrtf(cx_vqa_wsum(cx_a0*cx_a0+cx_a1*cx_a1)/64.f+1e-5f);const __nv_bfloat162 cx_o=__floats2bfloat162_rn(cx_a0*cx_ra*cx_g0,cx_a1*cx_ra*cx_g1);*(uint32_t*)(out+(size_t)(cx_b*8+cx_j)*1024+cx_qh*64+2*cx_lane)=*reinterpret_cast<const uint32_t*>(&cx_o);}template<typename QT>torch::Tensor cx_v1u_go(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,torch::Tensor acc,torch::Tensor den,double scale,bool cx_wide){const int B=(int)qkv.size(0);const int W=(int)qkv.size(2);const int mp=(int)pt.size(1);static int nsm=0;if(!nsm){int dev=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);cudaFuncSetAttribute(cx_vqa_attn<QT,
false>,cudaFuncAttributeMaxDynamicSharedMemorySize,CX_VQA_SMEM);cudaFuncSetAttribute(cx_vqa_attn<QT,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,CX_VQA_SMEM);}int NS=nsm;if(NS<1)NS=1;const int s64=seq.scalar_type()==torch::kInt64?1:0;const int l64=loc.scalar_type()==torch::kInt64?1:0;auto out=torch::empty({B,8,1024},qkv.options().dtype(torch::kBFloat16));cudaStream_t st=at::cuda::getCurrentCUDAStream();const float sl2=(float)(scale*1.4426950408889634);TORCH_CHECK(W == 2304, "cx_vqa: qkv width must be 2304");TORCH_CHECK((int)pt.stride(0) == mp, "cx_vqa: page table must be contiguous");TORCH_CHECK(den.data_ptr<float>() == acc.data_ptr<float>() + (size_t)4 * B * 2 * 64 * 64, "cx_vqa: den layout");if(cx_wide){cx_vqa_attn<QT,true><<<dim3(NS,B),384,CX_VQA_SMEM,st>>>((const QT*)qkv.data_ptr(),(const uint8_t*)kc.data_ptr(),(const uint8_t*)vc.data_ptr(),(const int*)pt.data_ptr(),(const void*)seq.data_ptr(),(const float*)ks.data_ptr(),acc.data_ptr<float>(),(int)((unsigned)mp|((unsigned)s64<<31)),sl2);}else
{cx_vqa_attn<QT,false><<<dim3(NS,B),384,CX_VQA_SMEM,st>>>((const QT*)qkv.data_ptr(),(const uint8_t*)kc.data_ptr(),(const uint8_t*)vc.data_ptr(),(const int*)pt.data_ptr(),(const void*)seq.data_ptr(),(const float*)ks.data_ptr(),acc.data_ptr<float>(),(int)((unsigned)mp|((unsigned)s64<<31)),sl2);}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(64,B);cfg.blockDim=dim3(64);cfg.dynamicSmemBytes=0;cfg.stream=st;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,cx_vqa_fin<QT>,(const QT*)qkv.data_ptr(),(uint8_t*)kc.data_ptr(),(uint8_t*)vc.data_ptr(),(const void*)loc.data_ptr(),l64,(const float*)ks.data_ptr(),(const float*)vs.data_ptr(),sl2,(unsigned short*)acc.data_ptr<float>(),den.data_ptr<float>(),(unsigned short*)out.data_ptr(),W);return out;}torch::Tensor cx_v1u_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,torch::Tensor loc,torch::Tensor
ks,torch::Tensor vs,torch::Tensor acc,torch::Tensor den,double scale,bool cx_wide=false){if(qkv.scalar_type()==torch::kFloat32)return cx_v1u_go<float>(qkv,kc,vc,pt,seq,loc,ks,vs,acc,den,scale,cx_wide);TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16, "cx_v1u: qkv bf16 or fp32");return cx_v1u_go<unsigned short>(qkv,kc,vc,pt,seq,loc,ks,vs,acc,den,scale,cx_wide);}}
#undef CXU_NST
#undef CXU_KST
#undef CXU_VTST
#undef CXU_VTH
#undef CXU_OFF_R
#undef CXU_OFF_VT
#undef CXU_OFF_Q
#undef CXU_OFF_BAR
#undef CXU_SMEM
#undef CXU_NINF
#undef CXU_FULLM
'''
cxall0=_pb_defer('cxall0',load_inline,name='s2acxall0_s3qv1s1qr_v1ob',cpp_sources=_CX_CPP0,cuda_sources=_CX_CUDA0,functions=['cx_d1s__cx_d1u_run','cx_v1s__cx_v1sa_run','cx_v1f__cx_v1u_run'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'],verbose=False)
_CX_CPP1=r'''
namespace cxr_d1f {
void cx_d1v_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, torch::Tensor out, int64_t G, int64_t chunk, double qs);
}  // namespace cxr_d1f


namespace cxr_d32f {
torch::Tensor cx_e32_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, double qscale, int64_t ncta);
}  // namespace cxr_d32f

// forwarding functions bound to Python
void cx_d1f__cx_d1v_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, torch::Tensor a9, int64_t a10, int64_t a11, double a12) { cxr_d1f::cx_d1v_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
torch::Tensor cx_d32f__cx_e32_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, int64_t a10) { return cxr_d32f::cx_e32_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10); }
'''
_CX_CUDA1=r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace cxr_d1f{

#define CXV_STAGE 8192
#define CXV_PAIRB (3 * CXV_STAGE)
#define CXV_RING (8 * CXV_PAIRB)
#define CXV_SCR 2112
#define CXV_BAR_OFF (CXV_RING + 16 * CXV_SCR)
#define CXV_SMEM (CXV_BAR_OFF + 8 * 48)
#define CXV_FULL 0xffffffffu
#define CXV_BUFN 1088

__device__ __forceinline__ void cxv_cp16(unsigned s,const void*g,int bytes){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(s),"l"(g),"r"(bytes):"memory");
}
__device__ __forceinline__ void cxv_pdl_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
__device__ __forceinline__ void cxv_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
__device__ __forceinline__ void cxv_mbar_init(unsigned a,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(a),"r"(c):"memory");}
__device__ __forceinline__ void cxv_cp_arrive(unsigned a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(a):"memory");}
__device__ __forceinline__ void cxv_mbar_wait(unsigned a,int par){
asm volatile("{ .reg .pred p; CXVW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXVW; }"::"r"(a),"r"(par):"memory");
}
__device__ __forceinline__ int cxv_swz(int r){return(r&6)^((r&1)<<2);}
__device__ __forceinline__ void cxv_h2x2(unsigned v,unsigned&lo,unsigned&hi){
asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }"
:"=r"(lo),"=r"(hi):"r"(v));
}
__device__ __forceinline__ unsigned cxv_pk(float a,float b){
__half2 h=__floats2half2_rn(a,b);return*reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned cxv_prmt(unsigned a,unsigned b,unsigned s){
unsigned r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(s));return r;
}
__device__ __forceinline__ unsigned cxv_movt(unsigned x){
unsigned y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));return y;
}
__device__ __forceinline__ void cxv_mma(float*d,const unsigned*a,const unsigned*b){
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ float cxv_bfr(float x){return __bfloat162float(__float2bfloat16(x));}
__device__ __forceinline__ void cxv_red4(float*p,float4 v){
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"::"l"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
}
__device__ __forceinline__ void cxv_red1(float*p,float v){
asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"::"l"(p),"f"(v):"memory");
}
__device__ __forceinline__ float cxv_ldcg(const float*p){
float v;asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;
}
__device__ __forceinline__ float2 cxv_ldcg2(const float*p){
float2 v;asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];":"=f"(v.x),"=f"(v.y):"l"(p):"memory");return v;
}

__global__ void __launch_bounds__(512,1)cx_d1v_main(const __nv_bfloat16*__restrict__ qkv,
const uint8_t*__restrict__ KC,const uint8_t*__restrict__ VC,const int*__restrict__ PT,
const void*__restrict__ seqp,int seq64,int mp,const float*__restrict__ ksp,
float*buf,int chunk,float qs){
extern __shared__ __align__(128)uint8_t cxv_smem_cxr_d1f[];
cxv_pdl_launch();
const int tid=threadIdx.x,lane=tid&31,w=tid>>5,g=lane>>2,t=lane&3;
const int p=w>>1,h=w&1;
const int lo=blockIdx.x*chunk;
const int cend=min(lo+chunk,mp);
const int k0=lo+p*32+lane,k1=k0+256,k2=k0+512;
const int c0=(k0<cend)?__ldg(PT+k0):-1;
const int c1=(k1<cend)?__ldg(PT+k1):-1;
const int c2=(k2<cend)?__ldg(PT+k2):-1;
const int seq=seq64?(int)__ldg((const long long*)seqp):__ldg((const int*)seqp);
uint4 qr0,qr1;
{
const uint4*qp=(const uint4*)(qkv+(h*8+g)*64+16*t);
qr0=__ldg(qp);qr1=__ldg(qp+1);
}
const float ks=__ldg(ksp);
const unsigned smem_s=(unsigned)__cvta_generic_to_shared(cxv_smem_cxr_d1f);
const unsigned barb=smem_s+CXV_BAR_OFF+p*48;
const int ntS=cend>lo?(cend-lo+31)>>5:0;
const int nw=ntS>p?(ntS-p+7)>>3:0;
const uint8_t*ring=cxv_smem_cxr_d1f+p*CXV_PAIRB;
const unsigned ring_s=smem_s+p*CXV_PAIRB;
const int cc=lane&7,sub=lane>>3;
auto issue=[&](int j,int ph_reg,const uint8_t*base,int voff,unsigned bar,int bend){
const unsigned st=ring_s+(unsigned)j*CXV_STAGE+voff;
const int key0=lo+(p+8*j)*32;
#pragma unroll
for(int it=0;it<4;++it){
const int r=h*16+it*4+sub;
const int ph=__shfl_sync(CXV_FULL,ph_reg,r);
const bool ok=(ph>=0)&&(key0+r<bend);
const long long off=(long long)(ok?ph:0)*128+cc*16;
cxv_cp16(st+r*128+((cc^cxv_swz(r))<<4),base+off,ok?16:0);
}
if(bar)cxv_cp_arrive(bar);
};
if(0<nw)issue(0,c0,KC,0,0u,cend);
if((tid&63)==0){
#pragma unroll
for(int s=0;s<3;++s){cxv_mbar_init(barb+s*16,64);cxv_mbar_init(barb+s*16+8,64);}
}
asm volatile("bar.sync %0, 64;"::"r"(1+p):"memory");
if(0<nw)cxv_cp_arrive(barb);
if(1<nw)issue(1,c1,KC,0,barb+16,cend);
if(2<nw)issue(2,c2,KC,0,barb+32,cend);
const int vend=min(cend,seq);
if(0<nw)issue(0,c0,VC,4096,barb+8,vend);
if(1<nw)issue(1,c1,VC,4096,barb+24,vend);
if(2<nw)issue(2,c2,VC,4096,barb+40,vend);

if(lo>=seq){
#pragma unroll
for(int j=0;j<3;++j){
if(j<nw){cxv_mbar_wait(barb+j*16,0);cxv_mbar_wait(barb+j*16+8,0);}
}
asm volatile("cp.async.wait_all;":::"memory");
return;
}

unsigned qf[4][2];
const float qsk=qs*ks;
{
float x[16];float ss=0.f;
#pragma unroll
for(int j=0;j<8;++j){
unsigned wv=(j<4)?((const unsigned*)&qr0)[j]:((const unsigned*)&qr1)[j-4];
x[2*j]=__uint_as_float(wv<<16);x[2*j+1]=__uint_as_float(wv&0xffff0000u);
ss+=x[2*j]*x[2*j]+x[2*j+1]*x[2*j+1];
}
ss+=__shfl_xor_sync(CXV_FULL,ss,1);ss+=__shfl_xor_sync(CXV_FULL,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int st=0;st<4;++st){
qf[st][0]=cxv_pk(cxv_bfr(x[4*st]*r)*qsk,cxv_bfr(x[4*st+1]*r)*qsk);
qf[st][1]=cxv_pk(cxv_bfr(x[4*st+2]*r)*qsk,cxv_bfr(x[4*st+3]*r)*qsk);
}
}
float m0=-INFINITY,m1=-INFINITY,l0=0.f,l1=0.f,acc[4][4];
#pragma unroll
for(int i=0;i<4;++i){acc[i][0]=acc[i][1]=acc[i][2]=acc[i][3]=0.f;}
float wt0=0.f,wt1=0.f,ls0=0.f,ls1=0.f;
if(nw>0){
const int fg=cxv_swz(g);
unsigned bb[3][2][2];
float alv0[3],alv1[3];
#pragma unroll
for(int j=0;j<3;++j){
bb[j][0][0]=bb[j][0][1]=bb[j][1][0]=bb[j][1][1]=0u;
alv0[j]=1.f;alv1[j]=1.f;
if(j<nw){
float s[2][4];
#pragma unroll
for(int mt=0;mt<2;++mt){s[mt][0]=s[mt][1]=s[mt][2]=s[mt][3]=0.f;}
cxv_mbar_wait(barb+j*16,0);
const uint8_t*Ks=ring+j*CXV_STAGE;
const int nval=seq-(lo+(p+8*j)*32);
#pragma unroll
for(int mt=0;mt<2;++mt){
uint4 ka=*(const uint4*)(Ks+(mt*16+g)*128+(((4*h+t)^fg)<<4));
uint4 kb=*(const uint4*)(Ks+(mt*16+g+8)*128+(((4*h+t)^fg)<<4));
#pragma unroll
for(int st=0;st<4;++st){
unsigned w0=((const unsigned*)&ka)[st],w1=((const unsigned*)&kb)[st];
unsigned A[4];
cxv_h2x2(w0,A[0],A[2]);
cxv_h2x2(w1,A[1],A[3]);
cxv_mma(s[mt],A,qf[st]);
}
if(mt*16+g>=nval){s[mt][0]=-INFINITY;s[mt][1]=-INFINITY;}
if(mt*16+g+8>=nval){s[mt][2]=-INFINITY;s[mt][3]=-INFINITY;}
}
float mx0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));
float mx1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int o=4;o<32;o<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(CXV_FULL,mx0,o));
mx1=fmaxf(mx1,__shfl_xor_sync(CXV_FULL,mx1,o));
}
const float mn0=fmaxf(m0,mx0),mn1=fmaxf(m1,mx1);
const float ms0=(mn0==-INFINITY)?0.f:mn0,ms1=(mn1==-INFINITY)?0.f:mn1;
const float a0=exp2f(m0-ms0),a1=exp2f(m1-ms1);
alv0[j]=a0;alv1[j]=a1;
m0=mn0;m1=mn1;
float sum0=0.f,sum1=0.f;
#pragma unroll
for(int mt=0;mt<2;++mt){
const float e0=exp2f(s[mt][0]-ms0),e2=exp2f(s[mt][2]-ms0);
const float e1=exp2f(s[mt][1]-ms1),e3=exp2f(s[mt][3]-ms1);
sum0+=e0+e2;sum1+=e1+e3;
bb[j][mt][0]=cxv_movt(cxv_pk(e0,e1));
bb[j][mt][1]=cxv_movt(cxv_pk(e2,e3));
}
l0=l0*a0+sum0;l1=l1*a1+sum1;
}
}
ls0=l0;ls1=l1;
ls0+=__shfl_xor_sync(CXV_FULL,ls0,4);ls1+=__shfl_xor_sync(CXV_FULL,ls1,4);
ls0+=__shfl_xor_sync(CXV_FULL,ls0,8);ls1+=__shfl_xor_sync(CXV_FULL,ls1,8);
ls0+=__shfl_xor_sync(CXV_FULL,ls0,16);ls1+=__shfl_xor_sync(CXV_FULL,ls1,16);
wt0=(m0==-INFINITY)?0.f:exp2f(m0);
wt1=(m1==-INFINITY)?0.f:exp2f(m1);
#pragma unroll
for(int j=0;j<3;++j){
if(j<nw){
cxv_mbar_wait(barb+j*16+8,0);
const float a0=alv0[j],a1=alv1[j];
const uint8_t*Vs=ring+j*CXV_STAGE+4096;
const int cl=4*h+(g>>2),ch=cl+2,bo=(g&3)*4;
const int f0=2*t,f1=(2*t)^4;
#pragma unroll
for(int mt=0;mt<2;++mt){
const int ra=mt*16+2*t;
const uint8_t*pa=Vs+ra*128+bo;
const uint8_t*pb=pa+128;
const uint8_t*pc=pa+8*128;
const uint8_t*pd=pa+9*128;
unsigned va_lo=*(const unsigned*)(pa+((cl^f0)<<4)),va_hi=*(const unsigned*)(pa+((ch^f0)<<4));
unsigned vb_lo=*(const unsigned*)(pb+((cl^f1)<<4)),vb_hi=*(const unsigned*)(pb+((ch^f1)<<4));
unsigned vc_lo=*(const unsigned*)(pc+((cl^f0)<<4)),vc_hi=*(const unsigned*)(pc+((ch^f0)<<4));
unsigned vd_lo=*(const unsigned*)(pd+((cl^f1)<<4)),vd_hi=*(const unsigned*)(pd+((ch^f1)<<4));
unsigned x01=cxv_prmt(va_lo,vb_lo,0x5140u),x23=cxv_prmt(va_lo,vb_lo,0x7362u);
unsigned y01=cxv_prmt(va_hi,vb_hi,0x5140u),y23=cxv_prmt(va_hi,vb_hi,0x7362u);
unsigned z01=cxv_prmt(vc_lo,vd_lo,0x5140u),z23=cxv_prmt(vc_lo,vd_lo,0x7362u);
unsigned w01=cxv_prmt(vc_hi,vd_hi,0x5140u),w23=cxv_prmt(vc_hi,vd_hi,0x7362u);
if(mt==0){
#pragma unroll
for(int ii=0;ii<4;++ii){acc[ii][0]*=a0;acc[ii][2]*=a0;acc[ii][1]*=a1;acc[ii][3]*=a1;}
}
unsigned L[4],H[4];
cxv_h2x2(x01,L[0],H[0]);cxv_h2x2(y01,L[1],H[1]);
cxv_h2x2(z01,L[2],H[2]);cxv_h2x2(w01,L[3],H[3]);
cxv_mma(acc[0],L,bb[j][mt]);
cxv_mma(acc[1],H,bb[j][mt]);
cxv_h2x2(x23,L[0],H[0]);cxv_h2x2(y23,L[1],H[1]);
cxv_h2x2(z23,L[2],H[2]);cxv_h2x2(w23,L[3],H[3]);
cxv_mma(acc[2],L,bb[j][mt]);
cxv_mma(acc[3],H,bb[j][mt]);
}
}
}
}
float*cm=(float*)(cxv_smem_cxr_d1f+CXV_RING+w*CXV_SCR);
#pragma unroll
for(int c=0;c<2;++c){
const float wt=c?wt1:wt0;
const float l=c?ls1:ls0;
const int hh=2*t+c;
if(g==0)cm[8+hh]=l*wt;
float*op=cm+16+hh*64;
*(float4*)(op+4*(g^(t<<1)))=make_float4(acc[0][c]*wt,acc[1][c]*wt,acc[2][c]*wt,acc[3][c]*wt);
*(float4*)(op+32+4*(g^(t<<1)))=make_float4(acc[0][c+2]*wt,acc[1][c+2]*wt,acc[2][c+2]*wt,acc[3][c+2]*wt);
}
asm volatile("bar.sync %0, 256;"::"r"(9+h):"memory");
if(p<4){
const int idx=p*32+lane;
const int hh=idx>>4,d0=(idx&15)*4;
float lv[8];float4 vv[8];
#pragma unroll
for(int pp=0;pp<8;++pp){
const float*cw=(const float*)(cxv_smem_cxr_d1f+CXV_RING+(2*pp+h)*CXV_SCR);
lv[pp]=cw[8+hh];
vv[pp]=*(const float4*)(cw+16+hh*64+(d0^((hh>>1)<<3)));
}
float Ls=0.f;float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int pp=0;pp<8;++pp){
Ls+=lv[pp];a.x+=vv[pp].x;a.y+=vv[pp].y;a.z+=vv[pp].z;a.w+=vv[pp].w;
}
const int qh=h*8+hh;
float*bp=buf+(blockIdx.x&3)*CXV_BUFN;
cxv_red4(bp+qh*64+d0,a);
if((idx&15)==0)cxv_red1(bp+1024+qh,Ls);
}
}

__global__ void __launch_bounds__(32)cx_d1v_fin(const __nv_bfloat16*__restrict__ qkv,
uint8_t*kc,uint8_t*vc,const void*__restrict__ locp,int loc64,
const float*__restrict__ ksp,const float*__restrict__ vsp,float*buf,
__nv_bfloat16*__restrict__ out,float qs){
cxv_pdl_launch();
const int h=blockIdx.x,lane=threadIdx.x,kh=h>>3;
const int d=2*lane;
const float ks=__ldg(ksp),vs=__ldg(vsp);
float2 q=__bfloat1622float2(*(const __nv_bfloat162*)(qkv+h*64+d));
float2 k=__bfloat1622float2(*(const __nv_bfloat162*)(qkv+1024+kh*64+d));
float2 v=__bfloat1622float2(*(const __nv_bfloat162*)(qkv+1152+kh*64+d));
float2 gg=__bfloat1622float2(*(const __nv_bfloat162*)(qkv+1280+h*64+d));
long long loc=0;
if((h&7)==0)loc=loc64?((const long long*)locp)[0]:(long long)((const int*)locp)[0];
float ss=q.x*q.x+q.y*q.y,sk=k.x*k.x+k.y*k.y;
#pragma unroll
for(int o=16;o>0;o>>=1){ss+=__shfl_xor_sync(CXV_FULL,ss,o);sk+=__shfl_xor_sync(CXV_FULL,sk,o);}
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f),rk=rsqrtf(sk*(1.f/64.f)+1e-5f);
const float qa=__half2float(__float2half(cxv_bfr(q.x*r)*qs));
const float qb=__half2float(__float2half(cxv_bfr(q.y*r)*qs));
__nv_fp8_e4m3 k8a(cxv_bfr(k.x*rk)/ks),k8b(cxv_bfr(k.y*rk)/ks);
__nv_fp8_e4m3 v8a(v.x/vs),v8b(v.y/vs);
const float vf0=float(v8a)*vs,vf1=float(v8b)*vs;
if((h&7)==0){
const size_t off=(size_t)loc*128+kh*64+d;
*(unsigned short*)(kc+off)=(unsigned short)((unsigned)k8a.__x|((unsigned)k8b.__x<<8));
*(unsigned short*)(vc+off)=(unsigned short)((unsigned)v8a.__x|((unsigned)v8b.__x<<8));
}
float sd=qa*float(k8a)+qb*float(k8b);
#pragma unroll
for(int o=16;o>0;o>>=1)sd+=__shfl_xor_sync(CXV_FULL,sd,o);
const float wn=exp2f(sd*ks);
const float wv0=wn*vf0,wv1=wn*vf1;
const float sg0=1.f/(1.f+__expf(-gg.x)),sg1=1.f/(1.f+__expf(-gg.y));
cxv_pdl_wait();
float2 a[4];float z[4];
#pragma unroll
for(int s=0;s<4;++s){
a[s]=cxv_ldcg2(buf+s*CXV_BUFN+h*64+d);
z[s]=cxv_ldcg(buf+s*CXV_BUFN+1024+h);
}
__syncwarp();
#pragma unroll
for(int s=0;s<4;++s){
*(float2*)(buf+s*CXV_BUFN+h*64+d)=make_float2(0.f,0.f);
if(lane==0)buf[s*CXV_BUFN+1024+h]=0.f;
}
const float ax=(a[0].x+a[1].x)+(a[2].x+a[3].x);
const float ay=(a[0].y+a[1].y)+(a[2].y+a[3].y);
const float zz=(z[0]+z[1])+(z[2]+z[3]);
const float inv=1.f/(zz+wn);
const float x0=cxv_bfr(fmaf(ax,vs,wv0)*inv);
const float x1=cxv_bfr(fmaf(ay,vs,wv1)*inv);
float s2=x0*x0+x1*x1;
#pragma unroll
for(int o=16;o>0;o>>=1)s2+=__shfl_xor_sync(CXV_FULL,s2,o);
const float rn=rsqrtf(s2*(1.f/64.f)+1e-5f);
*(__nv_bfloat162*)(out+h*64+d)=__floats2bfloat162_rn(x0*rn*sg0,x1*rn*sg1);
}

void cx_d1v_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,torch::Tensor buf,torch::Tensor out,
int64_t G,int64_t chunk,double qs){
const int mp=(int)pt.size(1);
const int seq64=seq.scalar_type()==torch::kInt64?1:0;
const int loc64=loc.scalar_type()==torch::kInt64?1:0;
cudaStream_t st=at::cuda::getCurrentCUDAStream();
static bool attr_done=false;
if(!attr_done){cudaFuncSetAttribute(cx_d1v_main,cudaFuncAttributeMaxDynamicSharedMemorySize,CXV_SMEM);attr_done=true;}
cx_d1v_main<<<(unsigned)G,512,CXV_SMEM,st>>>((const __nv_bfloat16*)qkv.data_ptr(),(const uint8_t*)kc.data_ptr(),
(const uint8_t*)vc.data_ptr(),(const int*)pt.data_ptr(),(const void*)seq.data_ptr(),seq64,mp,
(const float*)ks.data_ptr(),buf.data_ptr<float>(),(int)chunk,(float)qs);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(16);cfg.blockDim=dim3(32);cfg.dynamicSmemBytes=0;cfg.stream=st;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,cx_d1v_fin,(const __nv_bfloat16*)qkv.data_ptr(),(uint8_t*)kc.data_ptr(),
(uint8_t*)vc.data_ptr(),(const void*)loc.data_ptr(),loc64,(const float*)ks.data_ptr(),
(const float*)vs.data_ptr(),buf.data_ptr<float>(),(__nv_bfloat16*)out.data_ptr(),(float)qs);
}

}
#undef CXV_STAGE
#undef CXV_PAIRB
#undef CXV_RING
#undef CXV_SCR
#undef CXV_BAR_OFF
#undef CXV_SMEM
#undef CXV_FULL
#undef CXV_BUFN

namespace cxr_d32f{

#define CXE_TK 32
#define CXE_NST 3
#define CXE_STAGE 8192
#define CXE_LOFF (64 * 1024)

__device__ __forceinline__ void cxe_cp16p(void*smem,const void*gmem,int n,unsigned long long pol){
unsigned s=(unsigned)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"::"r"(s),"l"(gmem),"r"(n),"l"(pol):"memory");
}
__device__ __forceinline__ void cxe_cp16z(void*smem,const void*gmem,int n){
unsigned s=(unsigned)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(s),"l"(gmem),"r"(n):"memory");
}
template<typename QT>struct CxeHint{
static __device__ __forceinline__ unsigned long long pol(){
unsigned long long p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p));return p;
}
static __device__ __forceinline__ void cp(void*smem,const void*gmem,int n,unsigned long long p){cxe_cp16p(smem,gmem,n,p);}
};
template<>struct CxeHint<float>{
static __device__ __forceinline__ unsigned long long pol(){return 0ull;}
static __device__ __forceinline__ void cp(void*smem,const void*gmem,int n,unsigned long long){cxe_cp16z(smem,gmem,n);}
};
__device__ __forceinline__ void cxe_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}
template<int N>__device__ __forceinline__ void cxe_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}
__device__ __forceinline__ void cxe_pdl_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
__device__ __forceinline__ void cxe_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
__device__ __forceinline__ int cxe_lds32(const void*p){int v;asm volatile("ld.global.nc.s32 %0, [%1];":"=r"(v):"l"(p));return v;}
__device__ __forceinline__ long long cxe_lds64(const void*p){long long v;asm volatile("ld.global.nc.s64 %0, [%1];":"=l"(v):"l"(p));return v;}
__device__ __forceinline__ long long cxe_ldi(const void*p,long long i,int is64){
return is64?cxe_lds64((const long long*)p+i):(long long)cxe_lds32((const int*)p+i);
}
__device__ __forceinline__ uint4 cxe_ldv4(const void*p){
uint4 v;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;
}
__device__ __forceinline__ void cxe_pf_l2(const void*p){
asm volatile("prefetch.global.L2::evict_last [%0];"::"l"(p));
}
__device__ __forceinline__ int cxe_swz(int r){return(r&6)^((r&1)<<2);}
__device__ __forceinline__ unsigned cxe_cv8(unsigned x){
unsigned r;unsigned short h=(unsigned short)(x&0xffffu);
asm("cvt.rn.f16x2.e4m3x2 %0, %1;":"=r"(r):"h"(h));return r;
}
__device__ __forceinline__ void cxe_h2x2(unsigned v,unsigned&lo,unsigned&hi){
asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }":"=r"(lo),"=r"(hi):"r"(v));
}
__device__ __forceinline__ unsigned cxe_pk(float a,float b){
__half2 h=__floats2half2_rn(a,b);return*reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned cxe_prmt(unsigned a,unsigned b,unsigned s){
unsigned r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(s));return r;
}
__device__ __forceinline__ unsigned cxe_movt(unsigned x){
unsigned y;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));return y;
}
__device__ __forceinline__ void cxe_mma(float*d,const unsigned*a,const unsigned*b){
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ float cxe_bfr(float x){return __bfloat162float(__float2bfloat16(x));}
__device__ __forceinline__ void cxe_red4(float*p,float a,float b,float c,float d){
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"::"l"(p),"f"(a),"f"(b),"f"(c),"f"(d):"memory");
}
__device__ __forceinline__ void cxe_red1(float*p,float v){
asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"::"l"(p),"f"(v):"memory");
}
__device__ __forceinline__ float cxe_ldcg(const float*p){
float v;asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;
}
__device__ __forceinline__ float2 cxe_ldcg2(const float*p){
float2 v;asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];":"=f"(v.x),"=f"(v.y):"l"(p):"memory");return v;
}
__device__ __forceinline__ int cxe_sel(int v0,int v1,int b){
int e0=__shfl_sync(0xffffffffu,v0,b&31),e1=__shfl_sync(0xffffffffu,v1,b&31);
return b<32?e0:e1;
}

__device__ __forceinline__ uint4 cxe_q8(const __nv_bfloat16*p){return cxe_ldv4(p);}
__device__ __forceinline__ unsigned cxe_rb2(float a,float b){
__nv_bfloat162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ uint4 cxe_q8(const float*p){
const float4 a=*reinterpret_cast<const float4*>(p),c=*reinterpret_cast<const float4*>(p+4);
return make_uint4(cxe_rb2(a.x,a.y),cxe_rb2(a.z,a.w),cxe_rb2(c.x,c.y),cxe_rb2(c.z,c.w));
}
__device__ __forceinline__ float2 cxe_q2(const __nv_bfloat16*p){return __bfloat1622float2(*(const __nv_bfloat162*)p);}
__device__ __forceinline__ float2 cxe_q2(const float*p){
const float2 a=*reinterpret_cast<const float2*>(p);return make_float2(cxe_bfr(a.x),cxe_bfr(a.y));
}
__device__ __forceinline__ unsigned cxe_h2b(unsigned u){
const float2 f=__half22float2(*reinterpret_cast<const __half2*>(&u));return cxe_rb2(f.x,f.y);
}
__device__ __forceinline__ uint4 cxe_q8(const __half*p){
const uint4 u=cxe_ldv4(p);return make_uint4(cxe_h2b(u.x),cxe_h2b(u.y),cxe_h2b(u.z),cxe_h2b(u.w));
}
__device__ __forceinline__ float2 cxe_q2(const __half*p){
const float2 a=__half22float2(*reinterpret_cast<const __half2*>(p));return make_float2(cxe_bfr(a.x),cxe_bfr(a.y));
}

template<typename QT>
__global__ void __launch_bounds__(128,2)cx_e32_attn(
const QT*__restrict__ qkv,int W,const uint8_t*__restrict__ kc,const uint8_t*__restrict__ vc,
const void*__restrict__ pt,long long pts,const void*__restrict__ seqp,int B,const float*__restrict__ ksp,
float*buf,int NW,int s64,int p64,float qs){
extern __shared__ __align__(128)uint8_t cxe_smem_cxr_d32f[];
cxe_pdl_launch();
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int gw=warp*gridDim.x+blockIdx.x;
uint8_t*sbase=cxe_smem_cxr_d32f+warp*(CXE_NST*CXE_STAGE);
const int g=lane>>2,t=lane&3;
int sq0=0,sq1=0;
if(lane<B)sq0=(int)cxe_ldi(seqp,lane,s64);
if(lane+32<B)sq1=(int)cxe_ldi(seqp,lane+32,s64);
const float ks=*ksp;
const float qsk=qs*ks;
const unsigned long long pol=CxeHint<QT>::pol();
const int nt0=(sq0+CXE_TK-1)/CXE_TK,nt1=(sq1+CXE_TK-1)/CXE_TK;
int inc0=nt0,inc1=nt1;
#pragma unroll
for(int o=1;o<32;o<<=1){
int v0=__shfl_up_sync(0xffffffffu,inc0,o),v1=__shfl_up_sync(0xffffffffu,inc1,o);
if(lane>=o){inc0+=v0;inc1+=v1;}
}
inc1+=__shfl_sync(0xffffffffu,inc0,31);
const int T=__shfl_sync(0xffffffffu,inc1,31);
int t0=(int)(((long long)gw*T)/NW);
const int t1=(int)(((long long)(gw+1)*T)/NW);
const int fg=cxe_swz(g);
const int esz=p64?8:4;

while(t0<t1){
int b=__popc(__ballot_sync(0xffffffffu,inc0<=t0))+__popc(__ballot_sync(0xffffffffu,inc1<=t0));
b=min(b,B-1);
const int inb=cxe_sel(inc0,inc1,b);
const int ntb=cxe_sel(nt0,nt1,b);
const int seqb=cxe_sel(sq0,sq1,b);
const int exb=inb-ntb;
const int segend=min(t1,inb);
const int lo=(t0-exb)*CXE_TK;
const int hi=min(seqb,(segend-exb)*CXE_TK);
const int ntiles=segend-t0;
const long long ptrow=(long long)b*pts;
{
const int plo=min(lo+4*CXE_TK,hi);
const uintptr_t a0=(uintptr_t)pt+(uintptr_t)((ptrow+plo)*esz);
const uintptr_t a1=(uintptr_t)pt+(uintptr_t)((ptrow+hi)*esz);
const uintptr_t al=a0&~(uintptr_t)127;
const int nl=(a1>a0)?(int)((a1-al+127)>>7):0;
for(int i=lane;i<nl;i+=32)cxe_pf_l2((const void*)(al+(uintptr_t)i*128));
}
auto ldphys=[&](int tile)->int{
int key=lo+tile*CXE_TK+lane;int p=0;
if(tile<ntiles&&key<hi)p=(int)cxe_ldi(pt,ptrow+key,p64);
return p;
};
int p0=ldphys(0),p1=ldphys(1),p2=ldphys(2),p3=ldphys(3);
uint4 qr[2][2];
#pragma unroll
for(int h=0;h<2;h++){
const QT*qp=qkv+(size_t)b*W+(h*8+g)*64+16*t;
qr[h][0]=cxe_q8(qp);qr[h][1]=cxe_q8(qp+8);
}
const int cc=lane&7,sub=lane>>3;
auto issue=[&](int tile,int phys,int stage){
int tb=lo+tile*CXE_TK;
uint8_t*kd=sbase+stage*CXE_STAGE;uint8_t*vd=kd+4096;
#pragma unroll
for(int i=0;i<8;i++){
int r=i*4+sub;
int ph=__shfl_sync(0xffffffffu,phys,r);
int n=(tb+r<hi)?16:0;
size_t off=(size_t)ph*128+cc*16;
int so=r*128+((cc^cxe_swz(r))<<4);
CxeHint<QT>::cp(kd+so,kc+off,n,pol);
CxeHint<QT>::cp(vd+so,vc+off,n,pol);
}
};
if(0<ntiles)issue(0,p0,0);
cxe_commit();
if(1<ntiles)issue(1,p1,1);
cxe_commit();
unsigned qf[2][4][2];
#pragma unroll
for(int h=0;h<2;h++){
float x[16];float ss=0.f;
#pragma unroll
for(int j=0;j<8;j++){
unsigned w=(j<4)?((const unsigned*)&qr[h][0])[j]:((const unsigned*)&qr[h][1])[j-4];
x[2*j]=__uint_as_float(w<<16);x[2*j+1]=__uint_as_float(w&0xffff0000u);
ss+=x[2*j]*x[2*j]+x[2*j+1]*x[2*j+1];
}
ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);
float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int st=0;st<4;st++){
qf[h][st][0]=cxe_pk(cxe_bfr(x[4*st]*r)*qsk,cxe_bfr(x[4*st+1]*r)*qsk);
qf[h][st][1]=cxe_pk(cxe_bfr(x[4*st+2]*r)*qsk,cxe_bfr(x[4*st+3]*r)*qsk);
}
}
float mrun[2][2],lrun[2][2],acc[2][4][4];
#pragma unroll
for(int h=0;h<2;h++){
mrun[h][0]=mrun[h][1]=-INFINITY;lrun[h][0]=lrun[h][1]=0.f;
#pragma unroll
for(int i=0;i<4;i++){acc[h][i][0]=acc[h][i][1]=acc[h][i][2]=acc[h][i][3]=0.f;}
}
int istage=2,cstage=0;
for(int j=0;j<ntiles;j++){
if(j+2<ntiles)issue(j+2,p2,istage);
cxe_commit();
istage=(istage==2)?0:istage+1;
p2=p3;p3=ldphys(j+4);
cxe_wait<2>();
__syncwarp();
const uint8_t*Ks=sbase+cstage*CXE_STAGE;
const uint8_t*Vs=Ks+4096;
cstage=(cstage==2)?0:cstage+1;
const int nval=hi-(lo+j*CXE_TK);
float s[2][2][4];
#pragma unroll
for(int h=0;h<2;h++){
#pragma unroll
for(int mt=0;mt<2;mt++){
s[h][mt][0]=s[h][mt][1]=s[h][mt][2]=s[h][mt][3]=0.f;
uint4 k0=*(const uint4*)(Ks+(mt*16+g)*128+(((4*h+t)^fg)<<4));
uint4 k1=*(const uint4*)(Ks+(mt*16+g+8)*128+(((4*h+t)^fg)<<4));
#pragma unroll
for(int st=0;st<4;st++){
unsigned w0=((const unsigned*)&k0)[st],w1=((const unsigned*)&k1)[st];
unsigned A[4];
cxe_h2x2(w0,A[0],A[2]);cxe_h2x2(w1,A[1],A[3]);
cxe_mma(s[h][mt],A,qf[h][st]);
}
if(mt*16+g>=nval){s[h][mt][0]=-INFINITY;s[h][mt][1]=-INFINITY;}
if(mt*16+g+8>=nval){s[h][mt][2]=-INFINITY;s[h][mt][3]=-INFINITY;}
}
}
#pragma unroll
for(int h=0;h<2;h++){
float mx0=fmaxf(fmaxf(s[h][0][0],s[h][0][2]),fmaxf(s[h][1][0],s[h][1][2]));
float mx1=fmaxf(fmaxf(s[h][0][1],s[h][0][3]),fmaxf(s[h][1][1],s[h][1][3]));
#pragma unroll
for(int o=4;o<32;o<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,o));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,o));
}
float mn0=fmaxf(mrun[h][0],mx0),mn1=fmaxf(mrun[h][1],mx1);
float al0=exp2f(mrun[h][0]-mn0),al1=exp2f(mrun[h][1]-mn1);
mrun[h][0]=mn0;mrun[h][1]=mn1;
float sum0=0.f,sum1=0.f;
#pragma unroll
for(int mt=0;mt<2;mt++){
s[h][mt][0]=exp2f(s[h][mt][0]-mn0);s[h][mt][2]=exp2f(s[h][mt][2]-mn0);
s[h][mt][1]=exp2f(s[h][mt][1]-mn1);s[h][mt][3]=exp2f(s[h][mt][3]-mn1);
sum0+=s[h][mt][0]+s[h][mt][2];sum1+=s[h][mt][1]+s[h][mt][3];
}
lrun[h][0]=lrun[h][0]*al0+sum0;lrun[h][1]=lrun[h][1]*al1+sum1;
#pragma unroll
for(int i=0;i<4;i++){
acc[h][i][0]*=al0;acc[h][i][2]*=al0;acc[h][i][1]*=al1;acc[h][i][3]*=al1;
}
const int cl=4*h+(g>>2),ch=cl+2,bo=(g&3)*4;
const int f0=2*t,f1=(2*t)^4;
#pragma unroll
for(int mt=0;mt<2;mt++){
unsigned bb[2];
bb[0]=cxe_movt(cxe_pk(s[h][mt][0],s[h][mt][1]));
bb[1]=cxe_movt(cxe_pk(s[h][mt][2],s[h][mt][3]));
const int ra=mt*16+2*t;
const uint8_t*pa=Vs+ra*128+bo;
const uint8_t*pb=pa+128;
const uint8_t*pc=pa+8*128;
const uint8_t*pd=pa+9*128;
unsigned va_lo=*(const unsigned*)(pa+((cl^f0)<<4)),va_hi=*(const unsigned*)(pa+((ch^f0)<<4));
unsigned vb_lo=*(const unsigned*)(pb+((cl^f1)<<4)),vb_hi=*(const unsigned*)(pb+((ch^f1)<<4));
unsigned vc_lo=*(const unsigned*)(pc+((cl^f0)<<4)),vc_hi=*(const unsigned*)(pc+((ch^f0)<<4));
unsigned vd_lo=*(const unsigned*)(pd+((cl^f1)<<4)),vd_hi=*(const unsigned*)(pd+((ch^f1)<<4));
unsigned x01=cxe_prmt(va_lo,vb_lo,0x5140u),x23=cxe_prmt(va_lo,vb_lo,0x7362u);
unsigned y01=cxe_prmt(va_hi,vb_hi,0x5140u),y23=cxe_prmt(va_hi,vb_hi,0x7362u);
unsigned z01=cxe_prmt(vc_lo,vd_lo,0x5140u),z23=cxe_prmt(vc_lo,vd_lo,0x7362u);
unsigned w01=cxe_prmt(vc_hi,vd_hi,0x5140u),w23=cxe_prmt(vc_hi,vd_hi,0x7362u);
unsigned RL[4],RH[4];
cxe_h2x2(x01,RL[0],RH[0]);cxe_h2x2(y01,RL[1],RH[1]);cxe_h2x2(z01,RL[2],RH[2]);cxe_h2x2(w01,RL[3],RH[3]);
cxe_mma(acc[h][0],RL,bb);
cxe_mma(acc[h][1],RH,bb);
cxe_h2x2(x23,RL[0],RH[0]);cxe_h2x2(y23,RL[1],RH[1]);cxe_h2x2(z23,RL[2],RH[2]);cxe_h2x2(w23,RL[3],RH[3]);
cxe_mma(acc[h][2],RL,bb);
cxe_mma(acc[h][3],RH,bb);
}
}
__syncwarp();
}
cxe_wait<0>();
__syncwarp();
#pragma unroll
for(int h=0;h<2;h++){
#pragma unroll
for(int c=0;c<2;c++){
float l=lrun[h][c];
l+=__shfl_xor_sync(0xffffffffu,l,4);l+=__shfl_xor_sync(0xffffffffu,l,8);l+=__shfl_xor_sync(0xffffffffu,l,16);
const float wM=(mrun[h][c]==-INFINITY)?0.f:exp2f(mrun[h][c]);
const int qh=h*8+2*t+c;
float*bp=buf+((size_t)b*16+qh)*64;
cxe_red4(bp+4*g,acc[h][0][c]*wM,acc[h][1][c]*wM,acc[h][2][c]*wM,acc[h][3][c]*wM);
cxe_red4(bp+32+4*g,acc[h][0][c+2]*wM,acc[h][1][c+2]*wM,acc[h][2][c+2]*wM,acc[h][3][c+2]*wM);
if(g==0)cxe_red1(buf+CXE_LOFF+b*16+qh,l*wM);
}
}
t0=segend;
}
}

template<typename QT>
__global__ void __launch_bounds__(128)cx_e32_fin(const QT*qkv,int W,
uint8_t*kc,uint8_t*vc,const void*__restrict__ locp,int l64,
const float*__restrict__ ksp,const float*__restrict__ vsp,float*buf,
__nv_bfloat16*__restrict__ out,float qs){
cxe_pdl_launch();
const int b=blockIdx.y,warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int h=blockIdx.x*4+warp,kh=h>>3,d=2*lane;
const QT*row=qkv+(size_t)b*W;
const float ks=__ldg(ksp),vs=__ldg(vsp);
float2 q=cxe_q2(row+h*64+d);
float2 k=cxe_q2(row+1024+kh*64+d);
float2 v=cxe_q2(row+1152+kh*64+d);
float2 gg=cxe_q2(row+1280+h*64+d);
long long loc=0;
if((h&7)==0)loc=l64?((const long long*)locp)[b]:(long long)((const int*)locp)[b];
float ss=q.x*q.x+q.y*q.y,sk=k.x*k.x+k.y*k.y;
#pragma unroll
for(int o=16;o>0;o>>=1){ss+=__shfl_xor_sync(0xffffffffu,ss,o);sk+=__shfl_xor_sync(0xffffffffu,sk,o);}
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f),rk=rsqrtf(sk*(1.f/64.f)+1e-5f);
const float qa=__half2float(__float2half(cxe_bfr(q.x*r)*qs));
const float qb=__half2float(__float2half(cxe_bfr(q.y*r)*qs));
__nv_fp8_e4m3 k8a(cxe_bfr(k.x*rk)/ks),k8b(cxe_bfr(k.y*rk)/ks);
__nv_fp8_e4m3 v8a(v.x/vs),v8b(v.y/vs);
const float vf0=float(v8a)*vs,vf1=float(v8b)*vs;
if((h&7)==0){
const size_t off=(size_t)loc*128+kh*64+d;
*(unsigned short*)(kc+off)=(unsigned short)((unsigned)k8a.__x|((unsigned)k8b.__x<<8));
*(unsigned short*)(vc+off)=(unsigned short)((unsigned)v8a.__x|((unsigned)v8b.__x<<8));
}
float sd=qa*float(k8a)+qb*float(k8b);
#pragma unroll
for(int o=16;o>0;o>>=1)sd+=__shfl_xor_sync(0xffffffffu,sd,o);
const float wn=exp2f(sd*ks);
const float sg0=1.f/(1.f+__expf(-gg.x)),sg1=1.f/(1.f+__expf(-gg.y));
cxe_pdl_wait();
float*p=buf+((size_t)b*16+h)*64+d;
float*zp=buf+CXE_LOFF+b*16+h;
const float2 a=cxe_ldcg2(p);
const float z=cxe_ldcg(zp);
__syncwarp();
*(float2*)p=make_float2(0.f,0.f);
if(lane==0)*zp=0.f;
const float inv=1.f/(z+wn);
const float x0=cxe_bfr((a.x*vs+wn*vf0)*inv);
const float x1=cxe_bfr((a.y*vs+wn*vf1)*inv);
float s2=x0*x0+x1*x1;
#pragma unroll
for(int o=16;o>0;o>>=1)s2+=__shfl_xor_sync(0xffffffffu,s2,o);
const float rn=rsqrtf(s2*(1.f/64.f)+1e-5f);
*(__nv_bfloat162*)(out+((size_t)b*16+h)*64+d)=__floats2bfloat162_rn(x0*rn*sg0,x1*rn*sg1);
}

template<typename QT>
torch::Tensor cx_e32_go(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,torch::Tensor buf,double qscale,int64_t ncta){
const int B=(int)seq.numel();
TORCH_CHECK(B <= 64, "cx_e32: batch <= 64");
const int W=(int)qkv.size(-1);
const int NW=(int)ncta*4;
auto out=torch::empty({(long)B,1,1024},qkv.options().dtype(torch::kBFloat16));
cudaStream_t st=at::cuda::getCurrentCUDAStream();
const int smem=4*CXE_NST*CXE_STAGE;
static bool attr_set=false;
if(!attr_set){cudaFuncSetAttribute(cx_e32_attn<QT>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);attr_set=true;}
const int s64=seq.scalar_type()==torch::kInt64?1:0;
const int p64=pt.scalar_type()==torch::kInt64?1:0;
const int l64=loc.scalar_type()==torch::kInt64?1:0;
cx_e32_attn<QT><<<(unsigned)ncta,128,smem,st>>>(
(const QT*)qkv.data_ptr(),W,(const uint8_t*)kc.data_ptr(),(const uint8_t*)vc.data_ptr(),
pt.data_ptr(),(long long)pt.stride(0),seq.data_ptr(),B,(const float*)ks.data_ptr(),
buf.data_ptr<float>(),NW,s64,p64,(float)qscale);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(4,B);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=0;cfg.stream=st;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,cx_e32_fin<QT>,(const QT*)qkv.data_ptr(),W,(uint8_t*)kc.data_ptr(),
(uint8_t*)vc.data_ptr(),(const void*)loc.data_ptr(),l64,(const float*)ks.data_ptr(),
(const float*)vs.data_ptr(),buf.data_ptr<float>(),(__nv_bfloat16*)out.data_ptr(),(float)qscale);
return out;
}

torch::Tensor cx_e32_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,torch::Tensor buf,double qscale,int64_t ncta){
if(qkv.scalar_type()==torch::kFloat32)return cx_e32_go<float>(qkv,kc,vc,pt,seq,loc,ks,vs,buf,qscale,ncta);
if(qkv.scalar_type()==torch::kHalf)return cx_e32_go<__half>(qkv,kc,vc,pt,seq,loc,ks,vs,buf,qscale,ncta);
TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16, "cx_e32: qkv bf16 or fp32");
return cx_e32_go<__nv_bfloat16>(qkv,kc,vc,pt,seq,loc,ks,vs,buf,qscale,ncta);
}

}
#undef CXE_TK
#undef CXE_NST
#undef CXE_STAGE
#undef CXE_LOFF
'''
cxall1=_pb_defer('cxall1',load_inline,name='cxall1_s3qtrig4_e32s_h16',cpp_sources=_CX_CPP1,cuda_sources=_CX_CUDA1,functions=['cx_d1f__cx_d1v_run','cx_d32f__cx_e32_run'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'],verbose=False)
_CX_CPP2=r'''

namespace cxr_d32s {
torch::Tensor cx_d32x_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor buf, std::vector<double> freq, int64_t window, double scale2);
}  // namespace cxr_d32s


namespace cxr_v32s {
torch::Tensor cx_v32k_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double scale, double l2t, int64_t win, bool half);
}  // namespace cxr_v32s

// forwarding functions bound to Python
torch::Tensor cx_d32s__cx_d32x_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, torch::Tensor a9, std::vector<double> a10, int64_t a11, double a12) { return cxr_d32s::cx_d32x_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
torch::Tensor cx_v32s__cx_v32k_run(torch::Tensor a0, torch::Tensor a1, torch::Tensor a2, torch::Tensor a3, torch::Tensor a4, torch::Tensor a5, torch::Tensor a6, torch::Tensor a7, torch::Tensor a8, double a9, double a10, int64_t a11, bool a12) { return cxr_v32s::cx_v32k_run(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12); }
'''
_CX_CUDA2=r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstdint>
#include <math.h>
namespace cxr_d32s{

#define CX_NEG __int_as_float(0xff800000)
#define CX_QROW 160
#define CX_FULL 0xffffffffu
#define CX_STR 1088
#define CX_OS 68

struct CxD32xFreq{float f[32];};

__device__ __forceinline__ void cx_cp16h(unsigned s,const void*g,int bytes,unsigned long long pol){
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"::"r"(s),"l"(g),"r"(bytes),"l"(pol):"memory");
}
__device__ __forceinline__ void cx_cp16z(unsigned s,const void*g,int bytes){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(s),"l"(g),"r"(bytes):"memory");
}
template<typename QT>struct CxHint{
static __device__ __forceinline__ unsigned long long pol(){
unsigned long long p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p));return p;
}
static __device__ __forceinline__ void cp(unsigned s,const void*g,int bytes,unsigned long long p){cx_cp16h(s,g,bytes,p);}
};
template<>struct CxHint<float>{
static __device__ __forceinline__ unsigned long long pol(){return 0ull;}
static __device__ __forceinline__ void cp(unsigned s,const void*g,int bytes,unsigned long long){cx_cp16z(s,g,bytes);}
};
__device__ __forceinline__ void cx_commit(){asm volatile("cp.async.commit_group;\n":::"memory");}
template<int N>__device__ __forceinline__ void cx_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");}
__device__ __forceinline__ void cx_pdl_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
__device__ __forceinline__ void cx_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
__device__ __forceinline__ void cx_ldsm4(unsigned a,unsigned&r0,unsigned&r1,unsigned&r2,unsigned&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");
}
__device__ __forceinline__ void cx_ldsm4t(unsigned a,unsigned&r0,unsigned&r1,unsigned&r2,unsigned&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(a):"memory");
}
__device__ __forceinline__ unsigned cx_h2(unsigned v){
__half2_raw h=__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v&0xffffu),__NV_E4M3);
return(unsigned)h.x|((unsigned)h.y<<16);
}
__device__ __forceinline__ void cx_h2x2(unsigned v,unsigned&lo,unsigned&hi){
asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }":"=r"(lo),"=r"(hi):"r"(v));
}
__device__ __forceinline__ float2 cx_h2f2(unsigned u){__half2 h=*reinterpret_cast<__half2*>(&u);return __half22float2(h);}
__device__ __forceinline__ unsigned cx_pk(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<unsigned*>(&h);}
__device__ __forceinline__ float cx_bfr(float x){return __bfloat162float(__float2bfloat16(x));}
__device__ __forceinline__ float cx_bf(unsigned u,int hi){return __uint_as_float(hi?(u&0xffff0000u):(u<<16));}
__device__ __forceinline__ long long cx_ldi(const void*p,int i,int is64){
return is64?((const long long*)p)[i]:(long long)((const int*)p)[i];
}
__device__ __forceinline__ void cx_mma4(float*d,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
:"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void cx_mma_top(float&x0,float&x1,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
float y0,y1;
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%10,%10};\n"
:"+f"(x0),"+f"(x1),"=&f"(y0),"=&f"(y1):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(0.f));
}
__device__ __forceinline__ void cx_mma_bot(float&x0,float&x1,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
float y0,y1;
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%2,%3};\n"
:"=&f"(y0),"=&f"(y1),"+f"(x0),"+f"(x1):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(0.f));
}
__device__ __forceinline__ void cx_red4(float*p,float a,float b,float c,float d){
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};"::"l"(p),"f"(a),"f"(b),"f"(c),"f"(d):"memory");
}
__device__ __forceinline__ void cx_red1(float*p,float v){
asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"::"l"(p),"f"(v):"memory");
}
__device__ __forceinline__ float cx_ldcg(const float*p){
float v;asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p):"memory");return v;
}
__device__ __forceinline__ float2 cx_ldcg2(const float*p){
float2 v;asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];":"=f"(v.x),"=f"(v.y):"l"(p):"memory");return v;
}
__device__ __forceinline__ void cx_sincos_p(float ang,float&cs,float&sn){
const float k=floorf(ang*0.15915494309189535f+0.5f);
float r=fmaf(-k,6.2831854820251465f,ang);
r=fmaf(-k,-1.7484555314695172e-07f,r);
sn=__sinf(r);cs=__cosf(r);
}

__device__ __forceinline__ unsigned cx_rb2(float a,float b){
__nv_bfloat162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ uint4 cx_q8(const __nv_bfloat16*p){return*(const uint4*)p;}
__device__ __forceinline__ uint4 cx_q8(const float*p){
const float4 a=*reinterpret_cast<const float4*>(p),c=*reinterpret_cast<const float4*>(p+4);
return make_uint4(cx_rb2(a.x,a.y),cx_rb2(a.z,a.w),cx_rb2(c.x,c.y),cx_rb2(c.z,c.w));
}
__device__ __forceinline__ unsigned cx_q2(const __nv_bfloat16*p){return*(const unsigned*)p;}
__device__ __forceinline__ unsigned cx_q2(const float*p){
const float2 a=*reinterpret_cast<const float2*>(p);return cx_rb2(a.x,a.y);
}
__device__ __forceinline__ unsigned cx_h2b(unsigned u){
const float2 f=__half22float2(*reinterpret_cast<const __half2*>(&u));return cx_rb2(f.x,f.y);
}
__device__ __forceinline__ uint4 cx_q8(const __half*p){
const uint4 u=*(const uint4*)p;return make_uint4(cx_h2b(u.x),cx_h2b(u.y),cx_h2b(u.z),cx_h2b(u.w));
}
__device__ __forceinline__ unsigned cx_q2(const __half*p){return cx_h2b(*(const unsigned*)p);}

template<typename QT>
__global__ void __launch_bounds__(128,3)cx_d32x_main(
const QT*__restrict__ qkv,const unsigned char*__restrict__ kc,const unsigned char*__restrict__ vc,
const int*__restrict__ table,long long tstride,const void*__restrict__ seqp,const void*__restrict__ posp,
const float*__restrict__ ksp,float*buf,int W,int window,float scale2,int flags,
const __grid_constant__ CxD32xFreq fq)
{
extern __shared__ __align__(1024)unsigned char cx_smem_cxr_d32s[];
__shared__ __align__(16)unsigned char cx_qs[16*CX_QROW];
cx_pdl_launch();
const int tid=threadIdx.x,lane=tid&31,w=tid>>5,g=lane>>2,t=lane&3;
const int rank=blockIdx.x,b=blockIdx.y;
const QT*row=qkv+(size_t)b*W;
const int seq=(int)cx_ldi(seqp,b,flags&1);
const float posf=(float)cx_ldi(posp,b,flags&2);
const int qhd=4*w+(lane>>3),qd=8*(lane&7);
const uint4 qraw=cx_q8(row+qhd*64+qd);
const float ks=__ldg(ksp);
const int first=max(0,seq-window+1);
if(first+rank*256>=seq)return;
const int kb=first+(rank*4+w)*64;
int ph[2],nv[2];
#pragma unroll
for(int i=0;i<2;++i){
nv[i]=min(32,seq-(kb+32*i));
ph[i]=-1;
if(lane<nv[i])ph[i]=table[(size_t)b*tstride+kb+32*i+lane];
}
const bool active=nv[0]>0;
unsigned char*ring=cx_smem_cxr_d32s+w*16384;
const unsigned ring_s=(unsigned)__cvta_generic_to_shared(ring);
if(active){
const unsigned long long pol=CxHint<QT>::pol();
const int c8=lane&7;
#pragma unroll
for(int i=0;i<2;++i){
#pragma unroll
for(int it=0;it<8;++it){
const int r=it*4+(lane>>3);
const int p=__shfl_sync(CX_FULL,ph[i],r);
const size_t off=(size_t)(p>=0?p:0)*128+c8*16;
CxHint<QT>::cp(ring_s+i*4096+r*128+((c8^(r&7))<<4),kc+off,p>=0?16:0,pol);
}
cx_commit();
}
#pragma unroll
for(int i=0;i<2;++i){
#pragma unroll
for(int it=0;it<8;++it){
const int r=it*4+(lane>>3);
const int p=__shfl_sync(CX_FULL,ph[i],r);
const size_t off=(size_t)(p>=0?p:0)*128+c8*16;
CxHint<QT>::cp(ring_s+8192+i*4096+r*128+((c8^(r&7))<<4),vc+off,p>=0?16:0,pol);
}
cx_commit();
}
}
float csl,snl;
cx_sincos_p(posf*fq.f[lane],csl,snl);
{
const unsigned qw4[4]={qraw.x,qraw.y,qraw.z,qraw.w};
float x[8];
#pragma unroll
for(int k=0;k<4;++k){x[2*k]=cx_bf(qw4[k],0);x[2*k+1]=cx_bf(qw4[k],1);}
float ss=0.f;
#pragma unroll
for(int k=0;k<8;++k)ss+=x[k]*x[k];
ss+=__shfl_xor_sync(CX_FULL,ss,1);ss+=__shfl_xor_sync(CX_FULL,ss,2);ss+=__shfl_xor_sync(CX_FULL,ss,4);
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
const float qsc=scale2*ks;
const int p0=4*(lane&7);
unsigned pk[4];
#pragma unroll
for(int k=0;k<4;++k){
const float cs=__shfl_sync(CX_FULL,csl,p0+k),sn=__shfl_sync(CX_FULL,snl,p0+k);
const float e0=x[2*k]*r,e1=x[2*k+1]*r;
const float y0=e0*cs-e1*sn,y1=e1*cs+e0*sn;
pk[k]=cx_pk(cx_bfr(y0)*qsc,cx_bfr(y1)*qsc);
}
*(uint4*)(cx_qs+qhd*CX_QROW+qd*2)=make_uint4(pk[0],pk[1],pk[2],pk[3]);
}
__syncthreads();

float*cm=(float*)ring;
if(active){
unsigned qg[4][2],qh[4][2];
#pragma unroll
for(int c=0;c<4;++c){
const uint2 a=*(const uint2*)(cx_qs+g*CX_QROW+(16*c+4*t)*2);
const uint2 bq=*(const uint2*)(cx_qs+(g+8)*CX_QROW+(16*c+4*t)*2);
qg[c][0]=a.x;qg[c][1]=a.y;
qh[c][0]=bq.x;qh[c][1]=bq.y;
}
float s[2][4][4];
#pragma unroll
for(int i=0;i<2;++i){
if(i==0)cx_wait<3>();else cx_wait<2>();
__syncwarp();
const unsigned kS=ring_s+i*4096;
#pragma unroll
for(int j=0;j<4;++j){
s[i][j][0]=s[i][j][1]=s[i][j][2]=s[i][j][3]=0.f;
#pragma unroll
for(int hf=0;hf<2;++hf){
unsigned rr[4];
cx_ldsm4(kS+(8*j+(lane&7))*128+(((hf*4+(lane>>3))^(lane&7))<<4),rr[0],rr[1],rr[2],rr[3]);
#pragma unroll
for(int mi=0;mi<4;++mi){
unsigned b0,b1;cx_h2x2(rr[mi],b0,b1);
if(hf==0)cx_mma4(s[i][j],qg[mi][0],0u,qg[mi][1],0u,b0,b1);
else cx_mma4(s[i][j],0u,qh[mi][0],0u,qh[mi][1],b0,b1);
}
}
}
if(nv[i]<32){
#pragma unroll
for(int j=0;j<4;++j){
#pragma unroll
for(int e=0;e<2;++e){
if(8*j+2*t+e>=nv[i]){s[i][j][e]=CX_NEG;s[i][j][2+e]=CX_NEG;}
}
}
}
}
float m0=CX_NEG,m1=CX_NEG;
#pragma unroll
for(int i=0;i<2;++i){
#pragma unroll
for(int j=0;j<4;++j){
m0=fmaxf(m0,fmaxf(s[i][j][0],s[i][j][1]));
m1=fmaxf(m1,fmaxf(s[i][j][2],s[i][j][3]));
}
}
m0=fmaxf(m0,__shfl_xor_sync(CX_FULL,m0,1));m0=fmaxf(m0,__shfl_xor_sync(CX_FULL,m0,2));
m1=fmaxf(m1,__shfl_xor_sync(CX_FULL,m1,1));m1=fmaxf(m1,__shfl_xor_sync(CX_FULL,m1,2));
float l0=0.f,l1=0.f;
unsigned pa[2][2][4];
#pragma unroll
for(int i=0;i<2;++i){
#pragma unroll
for(int j=0;j<4;++j){
s[i][j][0]=exp2f(s[i][j][0]-m0);s[i][j][1]=exp2f(s[i][j][1]-m0);
s[i][j][2]=exp2f(s[i][j][2]-m1);s[i][j][3]=exp2f(s[i][j][3]-m1);
l0+=s[i][j][0]+s[i][j][1];l1+=s[i][j][2]+s[i][j][3];
}
#pragma unroll
for(int u=0;u<2;++u){
pa[i][u][0]=cx_pk(s[i][2*u][0],s[i][2*u][1]);
pa[i][u][1]=cx_pk(s[i][2*u][2],s[i][2*u][3]);
pa[i][u][2]=cx_pk(s[i][2*u+1][0],s[i][2*u+1][1]);
pa[i][u][3]=cx_pk(s[i][2*u+1][2],s[i][2*u+1][3]);
}
}
l0+=__shfl_xor_sync(CX_FULL,l0,1);l0+=__shfl_xor_sync(CX_FULL,l0,2);
l1+=__shfl_xor_sync(CX_FULL,l1,1);l1+=__shfl_xor_sync(CX_FULL,l1,2);
float o[8][4];
#pragma unroll
for(int cg=0;cg<8;++cg){o[cg][0]=o[cg][1]=o[cg][2]=o[cg][3]=0.f;}
#pragma unroll
for(int i=0;i<2;++i){
if(i==0)cx_wait<1>();else cx_wait<0>();
__syncwarp();
const unsigned vS=ring_s+8192+i*4096;
#pragma unroll
for(int cg=0;cg<8;++cg){
unsigned R[4];
cx_ldsm4t(vS+lane*128+((cg^(lane&7))<<4),R[0],R[1],R[2],R[3]);
#pragma unroll
for(int u=0;u<2;++u){
const unsigned ev=__byte_perm(R[2*u],R[2*u+1],0x6420);
const unsigned od=__byte_perm(R[2*u],R[2*u+1],0x7531);
unsigned el,eh,ol,oh;
cx_h2x2(ev,el,eh);
cx_h2x2(od,ol,oh);
if(cg<4)cx_mma4(o[cg],el,ol,eh,oh,pa[i][u][0],pa[i][u][2]);
else cx_mma4(o[cg],el,ol,eh,oh,pa[i][u][1],pa[i][u][3]);
}
}
}
__syncwarp();
if(t==0){cm[g]=m0;cm[g+8]=m1;cm[16+g]=l0;cm[24+g]=l1;}
#pragma unroll
for(int cg=0;cg<8;++cg){
const int h0=(cg<4?0:8)+2*t;
const int db=(cg&3)*16+2*g;
*(float2*)(cm+32+h0*CX_OS+db)=make_float2(o[cg][0],o[cg][2]);
*(float2*)(cm+32+(h0+1)*CX_OS+db)=make_float2(o[cg][1],o[cg][3]);
}
}else{
if(lane<16){cm[lane]=CX_NEG;cm[16+lane]=0.f;}
const float4 z4=make_float4(0.f,0.f,0.f,0.f);
for(int i=lane;i<272;i+=32)*(float4*)(cm+32+4*i)=z4;
}
__syncthreads();

float*st=buf+((size_t)b*2+(rank&1))*CX_STR;
#pragma unroll
for(int it=0;it<2;++it){
const int item=tid+it*128,h=item>>4,part=item&15;
float L=0.f,a0=0.f,a1=0.f,a2=0.f,a3=0.f;
#pragma unroll
for(int ww=0;ww<4;++ww){
const float*cw=(const float*)(cx_smem_cxr_d32s+ww*16384);
const float mw=cw[h];
const float f=(mw==CX_NEG)?0.f:exp2f(mw);
L+=f*cw[16+h];
const float4 v=*(const float4*)(cw+32+h*CX_OS+4*part);
a0+=f*v.x;a1+=f*v.y;a2+=f*v.z;a3+=f*v.w;
}
cx_red4(st+h*64+4*part,a0,a1,a2,a3);
if(part==0)cx_red1(st+1024+h,L);
}
}

template<typename QT>
__global__ void __launch_bounds__(256)cx_d32x_fin(
const QT*__restrict__ qkv,unsigned char*kc,unsigned char*vc,
const void*__restrict__ posp,const void*__restrict__ locp,const float*__restrict__ ksp,
const float*__restrict__ vsp,float*buf,__nv_bfloat16*__restrict__ out,int W,float scale2,int flags,
const __grid_constant__ CxD32xFreq fq)
{
cx_pdl_launch();
const int kh=blockIdx.x,b=blockIdx.y,w=threadIdx.x>>5,lane=threadIdx.x&31;
const int h=kh*8+w,d=2*lane;
const QT*row=qkv+(size_t)b*W;
const unsigned uq=cx_q2(row+h*64+d);
const unsigned uk=cx_q2(row+1024+kh*64+d);
const unsigned uv=cx_q2(row+1152+kh*64+d);
const unsigned ug=cx_q2(row+1280+h*64+d);
const float posf=(float)cx_ldi(posp,b,flags&2);
const float ks=__ldg(ksp),vs=__ldg(vsp);
long long locv=0;
if(w==0)locv=cx_ldi(locp,b,flags&4);
float csl,snl;
cx_sincos_p(posf*fq.f[lane],csl,snl);
float q0=cx_bf(uq,0),q1=cx_bf(uq,1),k0=cx_bf(uk,0),k1=cx_bf(uk,1);
float sq=q0*q0+q1*q1,sk=k0*k0+k1*k1;
#pragma unroll
for(int o=16;o>0;o>>=1){sq+=__shfl_xor_sync(CX_FULL,sq,o);sk+=__shfl_xor_sync(CX_FULL,sk,o);}
const float rq=rsqrtf(sq*(1.f/64.f)+1e-5f),rk=rsqrtf(sk*(1.f/64.f)+1e-5f);
q0*=rq;q1*=rq;k0*=rk;k1*=rk;
const float a0=q0*csl-q1*snl,a1=q1*csl+q0*snl;
const float c0=k0*csl-k1*snl,c1=k1*csl+k0*snl;
const float qsc=scale2*ks;
const float qa=__half2float(__float2half(cx_bfr(a0)*qsc));
const float qb=__half2float(__float2half(cx_bfr(a1)*qsc));
const unsigned k8=(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cx_bfr(c0)/ks,cx_bfr(c1)/ks),__NV_SATFINITE,__NV_E4M3);
const unsigned v8=(unsigned)__nv_cvt_float2_to_fp8x2(make_float2(cx_bf(uv,0)/vs,cx_bf(uv,1)/vs),__NV_SATFINITE,__NV_E4M3);
const float2 kd=cx_h2f2(cx_h2(k8)),vd=cx_h2f2(cx_h2(v8));
float dot=qa*kd.x+qb*kd.y;
#pragma unroll
for(int o=16;o>0;o>>=1)dot+=__shfl_xor_sync(CX_FULL,dot,o);
if(w==0){
const size_t off=(size_t)locv*128+kh*64+d;
*(unsigned short*)(kc+off)=(unsigned short)(k8&0xffffu);
*(unsigned short*)(vc+off)=(unsigned short)(v8&0xffffu);
}
const float wn=exp2f(dot);
const float sg0=1.f/(1.f+__expf(-cx_bf(ug,0))),sg1=1.f/(1.f+__expf(-cx_bf(ug,1)));
float*s0=buf+(size_t)b*2*CX_STR;
float*s1=s0+CX_STR;
cx_pdl_wait();
const float2 o0=cx_ldcg2(s0+h*64+d),o1=cx_ldcg2(s1+h*64+d);
const float z0=cx_ldcg(s0+1024+h),z1=cx_ldcg(s1+1024+h);
__syncwarp();
*(float2*)(s0+h*64+d)=make_float2(0.f,0.f);
*(float2*)(s1+h*64+d)=make_float2(0.f,0.f);
if(lane==0){s0[1024+h]=0.f;s1[1024+h]=0.f;}
const float L=z0+z1+wn;
const float inv=vs/L;
const float x0=cx_bfr((o0.x+o1.x+wn*vd.x)*inv);
const float x1=cx_bfr((o0.y+o1.y+wn*vd.y)*inv);
float ss=x0*x0+x1*x1;
#pragma unroll
for(int o=16;o>0;o>>=1)ss+=__shfl_xor_sync(CX_FULL,ss,o);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
*(__nv_bfloat162*)(out+(size_t)b*1024+h*64+d)=__floats2bfloat162_rn(x0*rn*sg0,x1*rn*sg1);
}

template<typename QT>
torch::Tensor cx_d32x_go(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
torch::Tensor pos,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,torch::Tensor buf,
std::vector<double>freq,int64_t window,double scale2){
TORCH_CHECK(window >= 1 && window - 1 <= 2048, "cx_d32x: window too large");
const int B=(int)qkv.size(0);
const int W=(int)qkv.size(-1);
CxD32xFreq fq;
for(int i=0;i<32;++i)fq.f[i]=(float)freq[i];
const int flags=(seq.scalar_type()==torch::kInt64?1:0)|(pos.scalar_type()==torch::kInt64?2:0)|
(loc.scalar_type()==torch::kInt64?4:0);
auto out=torch::empty({B,1,1024},qkv.options().dtype(torch::kBFloat16));
static bool attr_done=false;
if(!attr_done){cudaFuncSetAttribute(cx_d32x_main<QT>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);attr_done=true;}
cudaStream_t st=at::cuda::getCurrentCUDAStream();
cx_d32x_main<QT><<<dim3(8,B),128,65536,st>>>(
(const QT*)qkv.data_ptr(),(const unsigned char*)kc.data_ptr(),(const unsigned char*)vc.data_ptr(),
(const int*)pt.data_ptr(),(long long)pt.stride(0),(const void*)seq.data_ptr(),(const void*)pos.data_ptr(),
(const float*)ks.data_ptr(),buf.data_ptr<float>(),W,(int)window,(float)scale2,flags,fq);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(2,B);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;cfg.stream=st;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,cx_d32x_fin<QT>,(const QT*)qkv.data_ptr(),(unsigned char*)kc.data_ptr(),
(unsigned char*)vc.data_ptr(),(const void*)pos.data_ptr(),(const void*)loc.data_ptr(),
(const float*)ks.data_ptr(),(const float*)vs.data_ptr(),buf.data_ptr<float>(),
(__nv_bfloat16*)out.data_ptr(),W,(float)scale2,flags,fq);
return out;
}

torch::Tensor cx_d32x_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
torch::Tensor pos,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,torch::Tensor buf,
std::vector<double>freq,int64_t window,double scale2){
if(qkv.scalar_type()==torch::kFloat32)
return cx_d32x_go<float>(qkv,kc,vc,pt,seq,pos,loc,ks,vs,buf,freq,window,scale2);
if(qkv.scalar_type()==torch::kHalf)
return cx_d32x_go<__half>(qkv,kc,vc,pt,seq,pos,loc,ks,vs,buf,freq,window,scale2);
TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16, "cx_d32x: qkv bf16 or fp32");
return cx_d32x_go<__nv_bfloat16>(qkv,kc,vc,pt,seq,pos,loc,ks,vs,buf,freq,window,scale2);
}

}
#undef CX_NEG
#undef CX_QROW
#undef CX_FULL
#undef CX_STR
#undef CX_OS

namespace cxr_v32s{

#define CX_VTST 18432
#define CX_VTH 9216
#define CX_OFF_K 0
#define CX_OFF_V 65536
#define CX_OFF_VT 131072
#define CX_OFF_KN 204800
#define CX_OFF_VTN (CX_OFF_VT + 3 * CX_VTST)
#define CX_OFF_CS 212992
#define CX_OFF_VNT 217088
#define CX_OFF_BAR 218112
#define CX_SMEM (CX_OFF_BAR + 128 + 1024)
#define CX_FULLM 0xffffffffu
#define CX_NINF __int_as_float(0xff800000)

__device__ __forceinline__ void cx_pdl_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}__device__ __forceinline__ void cx_qdiet32_pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__ void cx_qdiet32_mbar_init(uint32_t a,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(a),"r"(c):"memory");}__device__ __forceinline__ void cx_qdiet32_mbar_arrive(uint32_t a){asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }"::"r"(a):"memory");}__device__ __forceinline__ void cx_qdiet32_mbar_wait(uint32_t a,int par){asm volatile("{ .reg .pred p; CXQW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra CXQW; }"::"r"(a),"r"(par):"memory");}__device__ __forceinline__ void cx_qdiet32_cp_mbar_arrive(uint32_t a){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(a):"memory");}__device__ __forceinline__ void cx_qdiet32_cp16h(uint32_t s,const void*g,int n,uint64_t pol){asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
::"r"(s),"l"(g),"r"(n):"memory");}__device__ __forceinline__ void cx_qdiet32_fence_async(){asm volatile("fence.proxy.async.shared::cta;":::"memory");}__device__ __forceinline__ void cx_qdiet32_bar(int id){asm volatile("bar.sync %0, 128;"::"r"(id):"memory");}__device__ __forceinline__ void cx_qdiet32_wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}__device__ __forceinline__ void cx_qdiet32_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}__device__ __forceinline__ void cx_qdiet32_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}__device__ __forceinline__ uint64_t cx_qdiet32_desc(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)64<<32)|((uint64_t)1<<62);}__device__ __forceinline__ void cx_qdiet32_sts4(uint32_t a,uint4 v){asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__ __forceinline__ void cx_qdiet32_sts1(uint32_t a,uint32_t v){asm volatile("st.shared.u32 [%0], %1;"
::"r"(a),"r"(v):"memory");}__device__ __forceinline__ void cx_qdiet32_sts8(uint32_t a,unsigned short v){asm volatile("st.shared.u8 [%0], %1;"::"r"(a),"h"(v):"memory");}__device__ __forceinline__ void cx_qdiet32_stsf2(uint32_t a,float x,float y){asm volatile("st.shared.v2.f32 [%0], {%1, %2};"::"r"(a),"f"(x),"f"(y):"memory");}__device__ __forceinline__ uint4 cx_qdiet32_lds4(uint32_t a){uint4 v;asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}__device__ __forceinline__ float2 cx_qdiet32_ldsf2(uint32_t a){float2 v;asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];":"=f"(v.x),"=f"(v.y):"r"(a):"memory");return v;}__device__ __forceinline__ uint2 cx_qdiet32_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a):"memory");return v;}__device__ __forceinline__ uint32_t cx_qdiet32_pk4(float a,float b,float c,float d){unsigned short lo,hi;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;":"=h"(lo):"f"(b),"f"(a));asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
:"=h"(hi):"f"(d),"f"(c));return(uint32_t)lo|((uint32_t)hi<<16);}__device__ __forceinline__ float cx_qdiet32_bfr(float x){return __bfloat162float(__float2bfloat16(x));}__device__ __forceinline__ float cx_qdiet32_bl(unsigned u){return __uint_as_float(u<<16);}__device__ __forceinline__ float cx_qdiet32_bhi(unsigned u){return __uint_as_float(u&0xffff0000u);}__device__ __forceinline__ long long cx_qdiet32_ldi(const void*p,long long i,int is64){return is64?__ldg((const long long*)p+i):(long long)__ldg((const int*)p+i);}template<int N>__device__ __forceinline__ void cx_qdiet32_fregs(float*d){
#pragma unroll
for(int i=0;i<N;++i)asm volatile("":"+f"(d[i])::"memory");}__device__ __forceinline__ float cx_qdiet32_exp2p(float x){x=fmaxf(x,-126.f);const float y=__fadd_rn(x,12582912.f);const float j=__fsub_rn(y,12582912.f);const float f=__fsub_rn(x,j);const float p=fmaf(fmaf(fmaf(0.05550411f,f,0.24022651f),f,0.69314718f),f,1.0f);return __int_as_float(__float_as_int(p)+(__float_as_int(y)<<23));}__device__ __forceinline__ void cx_qdiet32_wg_qk(float*d,uint64_t da,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"l"(da),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_qdiet32_wg_qk32(float*d,uint64_t da,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),
"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"l"(da),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_qdiet32_wg_pv(float*d,const uint32_t*a,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}__device__
__forceinline__ void cx_qdiet32_wg_qkr(float*d,const uint32_t*a,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %69, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_qdiet32_wg_qk32r(float*d,const uint32_t*a,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0; wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_qdiet32_wg_pv72(float*d,const uint32_t*a,uint64_t db,int sc){
asm volatile("{ .reg .pred p; setp.ne.b32 p, %41, 0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1; }":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}__device__ __forceinline__ void cx_qdiet32_ldsm4t(uint32_t a,uint32_t*r){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a)
:"memory");}__device__ __forceinline__ void cx_qdiet32_stsm4(uint32_t a,uint32_t x,uint32_t y,uint32_t z,uint32_t w){asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(a),"r"(x),"r"(y),"r"(z),"r"(w):"memory");}__device__ __forceinline__ void cx_qdiet32_commit(){asm volatile("cp.async.commit_group;":::"memory");}template<int N>__device__ __forceinline__ void cx_qdiet32_cpwait(){asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");}__device__ __forceinline__ void cx_qdiet32_wtrans(uint32_t raw,uint32_t vt,uint32_t ldoff,uint32_t stoff,int lr){
#pragma unroll
for(int h=0;h<2;++h){uint32_t R[4][4];
#pragma unroll
for(int cd=0;cd<4;++cd)cx_qdiet32_ldsm4t(raw+ldoff+((lr^(4*h+cd))<<4),R[cd]);
#pragma unroll
for(int cd=0;cd<4;++cd){const uint32_t e0=__byte_perm(R[cd][0],R[cd][1],0x6420);const uint32_t o0=__byte_perm(R[cd][0],R[cd][1],0x7531);const uint32_t e1=__byte_perm(R[cd][2],R[cd][3],0x6420);const uint32_t o1=__byte_perm(R[cd][2],R[cd][3],0x7531);cx_qdiet32_stsm4(vt+h*CX_VTH+cd*2048+stoff,e0,o0,e1,o1);}}}__device__ __forceinline__ void cx_qdiet32_ptrans(uint32_t vst,int wq,int lane){const int q=lane,kk=q>>3,hi2=(q>>2)&1,tt=q&3;uint4 x[2][4];
#pragma unroll
for(int h=0;h<2;++h){const int chv=h*4+wq;
#pragma unroll
for(int i=0;i<4;++i){const int key=32*kk+16*hi2+8*(i>>1)+2*tt+(i&1);x[h][i]=cx_qdiet32_lds4(vst+key*128+((chv^(key&7))<<4));}}cx_qdiet32_bar(3);
#pragma unroll
for(int h=0;h<2;++h){const uint32_t*x0=(const uint32_t*)&x[h][0];const uint32_t*x1=(const uint32_t*)&x[h][1];const uint32_t*x2=(const uint32_t*)&x[h][2];const uint32_t*x3=(const uint32_t*)&x[h][3];const uint32_t vt=vst+h*8192;
#pragma unroll
for(int w=0;w<4;++w){const uint32_t t0=__byte_perm(x0[w],x1[w],0x5140),t1=__byte_perm(x0[w],x1[w],0x7362);const uint32_t t2=__byte_perm(x2[w],x3[w],0x5140),t3=__byte_perm(x2[w],x3[w],0x7362);uint32_t y[4];y[0]=__byte_perm(t0,t2,0x5410);y[1]=__byte_perm(t0,t2,0x7632);y[2]=__byte_perm(t1,t3,0x5410);y[3]=__byte_perm(t1,t3,0x7632);
#pragma unroll
for(int dd=0;dd<4;++dd){const int n=16*wq+4*w+dd;cx_qdiet32_sts1(vt+n*128+(((q>>2)^(n&7))<<4)+((q&3)<<2),y[dd]);}}}cx_qdiet32_fence_async();}__device__ __forceinline__ uint32_t cx_qdiet32_hyb(float a,float b,float y0,float y1){uint32_t r;asm("{ .reg .b32 cxh, cxt, cxj, cxf, cxp, cxu, cxk; .reg .b16 cxlo, cxhi;\n\t""cvt.rn.satfinite.e4m3x2.f32 cxlo, %2, %1;\n\t""cvt.rn.f16x2.f32 cxh, %4, %3;\n\t""mov.b32 cxk, 0xCB00CB00;\n\t""max.f16x2 cxh, cxh, cxk;\n\t""mov.b32 cxk, 0x66106610;\n\t""add.rn.f16x2 cxt, cxh, cxk;\n\t""sub.rn.f16x2 cxj, cxt, cxk;\n\t""sub.rn.f16x2 cxf, cxh, cxj;\n\t""mov.b32 cxp, 0x2B1B2B1B;\n\t""mov.b32 cxk, 0x33B033B0;\n\t""fma.rn.f16x2 cxp, cxp, cxf, cxk;\n\t""mov.b32 cxk, 0x398C398C;\n\t""fma.rn.f16x2 cxp, cxp, cxf, cxk;\n\t""mov.b32 cxk, 0x3C003C00;\n\t""fma.rn.f16x2 cxp, cxp, cxf, cxk;\n\t""and.b32 cxu, cxt, 0x003F003F;\n\t""shl.b32 cxu, cxu, 10;\n\t""add.u32 cxp, cxp, cxu;\n\t""sub.u32 cxp, cxp, 0x40004000;\n\t""cvt.rn.satfinite.e4m3x2.f16x2 cxhi, cxp;\n\t""mov.b32 %0, {cxlo, cxhi}; }"
:"=r"(r):"f"(a),"f"(b),"f"(y0),"f"(y1));return r;}__device__ __forceinline__ void cx_qdiet32_wg_qkh(uint32_t*d,const uint32_t*a,uint64_t db,int sc){asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1; }":"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(sc):"memory");}template<int N>__device__ __forceinline__ void cx_qdiet32_uregs(uint32_t*d){
#pragma unroll
for(int i=0;i<N;++i)asm volatile("":"+r"(d[i])::"memory");}__device__ __forceinline__ uint32_t cx_qdiet32_hmax2(uint32_t a,uint32_t b){uint32_t r;asm("max.f16x2 %0, %1, %2;":"=r"(r):"r"(a),"r"(b));return r;}__device__ __forceinline__ float cx_qdiet32_hrow(uint32_t v){float r;asm("{ .reg .b16 l, h; .reg .f32 a, b; mov.b32 {l, h}, %1; cvt.f32.f16 a, l; cvt.f32.f16 b, h; max.f32 %0, a, b; }":"=f"(r):"r"(v));return r;}__device__ __forceinline__ uint32_t cx_qdiet32_h2(float x){uint32_t r;asm("{ .reg .b16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }":"=r"(r):"f"(x));return r;}__device__ __forceinline__ uint32_t cx_qdiet32_lp(uint32_t a,uint32_t b,uint32_t c8,uint32_t d){uint32_t r;asm("{ .reg .b32 cxa, cxb, cxk; fma.rn.f16x2 cxa, %1, %3, %4; fma.rn.f16x2 cxb, %2, %3, %4; mov.b32 cxk, 0x64006400; ""max.f16x2 cxa, cxa, cxk; max.f16x2 cxb, cxb, cxk; prmt.b32 %0, cxa, cxb, 0x6420; }":"=r"(r):"r"(a),"r"(b),"r"(c8),"r"(d));return r;}__device__ __forceinline__ float cx_qdiet32_dsnap(float n){return fminf(fmaxf(floorf(fmaf(n,-8.f,1143.549f)),
-1024.f),2047.f);}__device__ __forceinline__ unsigned cx_qdiet32_pack_bf(float cx_qdiet32_a,float cx_qdiet32_b){unsigned cx_qdiet32_r;asm("cvt.rn.bf16x2.f32 %0, %2, %1;":"=r"(cx_qdiet32_r):"f"(cx_qdiet32_a),"f"(cx_qdiet32_b));return cx_qdiet32_r;}__device__ __forceinline__ float cx_qdiet32_quad_hmax(uint32_t cx_x){uint32_t cx_y;asm volatile("{ .reg .b32 cx_a, cx_b; ""shfl.sync.bfly.b32 cx_a, %1, 1, 31, 0xffffffff; ""max.f16x2 cx_b, %1, cx_a; ""shfl.sync.bfly.b32 cx_a, cx_b, 2, 31, 0xffffffff; ""max.f16x2 %0, cx_b, cx_a; }":"=r"(cx_y):"r"(cx_x));return cx_qdiet32_hrow(cx_y);}template<bool cx_qdiet32_half_scores>__global__ void __launch_bounds__(384,1)cx_qdiet32_v32h_attn(const unsigned short*__restrict__ qkv,uint8_t*KC,uint8_t*VC,const void*__restrict__ PT,int p64,long long pstride,const void*__restrict__ SEQ,int s64,const void*__restrict__ POS,int pos64,const void*__restrict__ LOC,int l64,const float*__restrict__ KSp,const float*__restrict__ VSp,float scale,double l2t,unsigned*OP,float*MP,float*LP,int NS,int TPS,int W,int win){extern
__shared__ __align__(1024)uint8_t cx_qdiet32_smraw_cxr_v32s[];const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int split=blockIdx.x,b=blockIdx.y;const bool last=(split==NS-1);if(tid>=128&&tid<256){const int pi=tid-128,pj=pi>>4;if((pj%NS)==split)asm volatile("prefetch.global.L2 [%0];"::"l"(qkv+(size_t)(b*8+pj)*W+1280+(pi&15)*64));}const float ks=warp>=4?__ldg(KSp):1.f;const float vs=warp>=4?__ldg(VSp):1.f;const int seq=(int)cx_qdiet32_ldi(SEQ,b,s64);const int h=(warp>>2)-1;const int ctid=tid-128*(h+1);const int qm=ctid>>1,qhalf=ctid&1,qj=qm>>3,qhh=qm&7;const int nj=ctid>>4,part=ctid&15;uint2 qra[4],qrb[4];
#pragma unroll
for(int c=0;c<4;++c){qra[c]=make_uint2(0u,0u);qrb[c]=qra[c];}uint2 kr=make_uint2(0u,0u),vr=make_uint2(0u,0u);long long locv=0;float pf0=0.f,pf1=0.f;if(warp>=4){const unsigned short*qpa=qkv+(size_t)(b*8+2*(warp&3))*W+(h*8+(lane>>2))*64+4*(lane&3);
#pragma unroll
for(int c=0;c<4;++c){qra[c]=__ldg((const uint2*)(qpa+16*c));qrb[c]=__ldg((const uint2*)(qpa+W+16*c));}{const long long pz=cx_qdiet32_ldi(POS,(long long)b*8,pos64);pf0=(float)(pz+(ctid>>5));pf1=(float)(pz+(ctid>>5)+4);}if(last){const unsigned short*rp=qkv+(size_t)(b*8+nj)*W;kr=__ldg((const uint2*)(rp+1024+h*64+4*part));vr=__ldg((const uint2*)(rp+1152+h*64+4*part));locv=cx_qdiet32_ldi(LOC,b*8+nj,l64);}}const int first=max(0,seq-(win-1));const int ntt=(seq-first+127)>>7;const int vtt=NS*TPS;const int t0=max(split*TPS,vtt-ntt);const int nt=max(0,min(split*TPS+TPS,vtt)-t0);const int kstart=seq-(vtt-t0)*128;int ph[4];
#pragma unroll
for(int i=0;i<4;++i)ph[i]=-1;if(warp<4){
#pragma unroll
for(int i=0;i<4;++i){const int idx=kstart+i*128+32*warp+lane;if(i<nt&&idx<seq&&idx>=first)ph[i]=(int)cx_qdiet32_ldi(PT,(long long)b*pstride+idx,p64);}}const uint32_t rawb=(uint32_t)__cvta_generic_to_shared(cx_qdiet32_smraw_cxr_v32s);const uint32_t sb=rawb+((1024u-(rawb&1023u))&1023u);const uint32_t landK=sb+CX_OFF_BAR,landV=landK+32,vtB=landK+64,vfree=landK+96;if(warp<4&&nt>0){const int cx_ch0=lane&7;const uint32_t cx_kd0=sb+CX_OFF_K;
#pragma unroll
for(int cx_k0=0;cx_k0<8;++cx_k0){const int cx_r0=4*cx_k0+(lane>>3);const int cx_prow0=__shfl_sync(CX_FULLM,ph[0],cx_r0);const int cx_row0=32*warp+cx_r0;const uint32_t cx_off0=cx_row0*128+((cx_ch0^(cx_row0&7))<<4);const size_t cx_src0=(size_t)(cx_prow0>=0?cx_prow0:0)*128+cx_ch0*16;cx_qdiet32_cp16h(cx_kd0+cx_off0,KC+cx_src0,cx_prow0>=0?16:0,0);}}if(tid==0){for(int s=0;s<4;++s){cx_qdiet32_mbar_init(landK+8*s,128);cx_qdiet32_mbar_init(landV+8*s,128);cx_qdiet32_mbar_init(vtB+8*s,128);}cx_qdiet32_mbar_init(vfree,256);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}__syncthreads();if(warp<4){const uint64_t pol=0;const int ch=lane&7;
#pragma unroll
for(int i=0;i<4;++i){if(i<nt){const uint32_t kd=sb+CX_OFF_K+i*16384,vd=sb+CX_OFF_V+i*16384;if(i!=0){
#pragma unroll
for(int k=0;k<8;++k){const int r=4*k+(lane>>3);const int prow=__shfl_sync(CX_FULLM,ph[i],r);const int row=32*warp+r;const uint32_t off=row*128+((ch^(row&7))<<4);const size_t src=(size_t)(prow>=0?prow:0)*128+ch*16;cx_qdiet32_cp16h(kd+off,KC+src,prow>=0?16:0,pol);}}cx_qdiet32_cp_mbar_arrive(landK+8*i);
#pragma unroll
for(int k=0;k<8;++k){const int r=4*k+(lane>>3);const int prow=__shfl_sync(CX_FULLM,ph[i],r);const int row=32*warp+r;const uint32_t off=row*128+((ch^(row&7))<<4);const size_t src=(size_t)(prow>=0?prow:0)*128+ch*16;cx_qdiet32_cp16h(vd+off,VC+src,prow>=0?16:0,pol);}cx_qdiet32_commit();}}cx_pdl_launch();{const int mm=lane>>3,lr=lane&7;const uint32_t ldoff=(uint32_t)((warp*32+mm*8+lr)*128);const int nl=lr*2+(mm&1);const uint32_t stoff=(uint32_t)(nl*128+(((warp*2+(mm>>1))^(nl&7))<<4));
#pragma unroll
for(int i=0;i<4;++i){if(i<nt){const int rem=nt-1-i;if(rem>=3)cx_qdiet32_cpwait<3>();else if(rem==2)cx_qdiet32_cpwait<2>();else if(rem==1)cx_qdiet32_cpwait<1>();else cx_qdiet32_cpwait<0>();__syncwarp();if(i==3&&last)cx_qdiet32_mbar_wait(vfree,0);cx_qdiet32_wtrans(sb+CX_OFF_V+i*16384,sb+CX_OFF_VT+i*CX_VTST,ldoff,stoff,lr);cx_qdiet32_fence_async();cx_qdiet32_mbar_arrive(vtB+8*i);}}}asm volatile("cp.async.wait_all;":::"memory");return;}const int wq=warp&3,g=lane>>2,t=lane&3;const int barid=1+h;
#pragma unroll
for(int i2=ctid;i2<256;i2+=128)cx_qdiet32_sts4(sb+CX_OFF_VT+(i2>>6)*CX_VTST+h*CX_VTH+8192+(i2&63)*16,make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u));const uint32_t kn=sb+CX_OFF_KN+h*4096,vtn=sb+CX_OFF_VTN+h*CX_VTH;const uint32_t csb=sb+CX_OFF_CS+h*2048,vnt=sb+CX_OFF_VNT+h*512;const float cexp=scale*ks*1.4426950408889634f;const uint32_t c8h=cx_qdiet32_h2(8.f*cexp);{const int i=ctid&31;const float fq=(float)exp2(-(double)(2*i)*(1.0/64.0)*l2t);
#pragma unroll
for(int u=0;u<2;++u){const int j=(ctid>>5)+4*u;const float pf=u?pf1:pf0;const float ang=pf*fq;const double a=(double)ang;const float r=(float)(a-floor(a*0.15915494309189535+0.5)*6.283185307179586);float sn,cs;__sincosf(r,&sn,&cs);cx_qdiet32_stsf2(csb+(j*32+i)*8,cs,sn);}}cx_qdiet32_bar(barid);uint32_t qf[8];
#pragma unroll
for(int rsel=0;rsel<2;++rsel){const int jt=2*wq+rsel;float x[16];
#pragma unroll
for(int c=0;c<4;++c){const uint2 u=rsel?qrb[c]:qra[c];x[4*c]=cx_qdiet32_bl(u.x);x[4*c+1]=cx_qdiet32_bhi(u.x);x[4*c+2]=cx_qdiet32_bl(u.y);x[4*c+3]=cx_qdiet32_bhi(u.y);}float ss=0.f;
#pragma unroll
for(int k=0;k<16;++k)ss+=x[k]*x[k];ss+=__shfl_xor_sync(CX_FULLM,ss,1);ss+=__shfl_xor_sync(CX_FULLM,ss,2);const float rr=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int c=0;c<4;++c){const float2 c0=cx_qdiet32_ldsf2(csb+(jt*32+8*c+2*t)*8);const float2 c1=cx_qdiet32_ldsf2(csb+(jt*32+8*c+2*t+1)*8);const float e0=x[4*c]*rr,e1=x[4*c+1]*rr,e2=x[4*c+2]*rr,e3=x[4*c+3]*rr;qf[2*c+rsel]=cx_qdiet32_pk4(cx_qdiet32_bfr(e0*c0.x-e1*c0.y),cx_qdiet32_bfr(e1*c0.x+e0*c0.y),cx_qdiet32_bfr(e2*c1.x-e3*c1.y),cx_qdiet32_bfr(e3*c1.x+e2*c1.y));}}if(last){float k0=cx_qdiet32_bl(kr.x),k1=cx_qdiet32_bhi(kr.x),k2=cx_qdiet32_bl(kr.y),k3=cx_qdiet32_bhi(kr.y);float s2=k0*k0+k1*k1+k2*k2+k3*k3;s2+=__shfl_xor_sync(CX_FULLM,s2,1);s2+=__shfl_xor_sync(CX_FULLM,s2,2);s2+=__shfl_xor_sync(CX_FULLM,s2,4);s2+=__shfl_xor_sync(CX_FULLM,s2,8);const float rk=rsqrtf(s2*(1.f/64.f)+1e-5f);k0*=rk;k1*=rk;k2*=rk;k3*=rk;const float2 c0=cx_qdiet32_ldsf2(csb+(nj*32+2*part)*8);const float2 c1=cx_qdiet32_ldsf2(csb+(nj*32+2*part+1)*8);const float y0=cx_qdiet32_bfr(k0*c0.x-k1*c0.y),y1=cx_qdiet32_bfr(k1*c0.x+k0*c0.y);const float y2=cx_qdiet32_bfr(k2*c1.x-k3*c1.y),y3=cx_qdiet32_bfr(k3*c1.x+k2*c1.y);const uint32_t kw=cx_qdiet32_pk4(y0
/ks,y1/ks,y2/ks,y3/ks);const uint32_t vw=cx_qdiet32_pk4(cx_qdiet32_bl(vr.x)/vs,cx_qdiet32_bhi(vr.x)/vs,cx_qdiet32_bl(vr.y)/vs,cx_qdiet32_bhi(vr.y)/vs);*(uint32_t*)(KC+(size_t)locv*128+h*64+4*part)=kw;*(uint32_t*)(VC+(size_t)locv*128+h*64+4*part)=vw;const int bo=h*64+4*part;cx_qdiet32_sts1(kn+nj*128+((((bo>>4))^(nj&7))<<4)+(bo&15),kw);
#pragma unroll
for(int e=0;e<4;++e)cx_qdiet32_sts8(vnt+(4*part+e)*8+nj,(unsigned short)((vw>>(8*e))&0xffu));if(ctid<96){const int row=8+(ctid>>2),lc=4*h+(ctid&3);cx_qdiet32_sts4(kn+row*128+((lc^(row&7))<<4),make_uint4(0u,0u,0u,0u));}}cx_qdiet32_fence_async();cx_qdiet32_bar(barid);if(last){if(ctid<64){const int n=ctid;const uint2 bb=cx_qdiet32_lds64(vnt+n*8);cx_qdiet32_sts4(vtn+n*128+((0^(n&7))<<4),make_uint4(bb.x&0xffffu,bb.x>>16,bb.y&0xffffu,bb.y>>16));cx_qdiet32_sts4(vtn+n*128+((1^(n&7))<<4),make_uint4(0u,0u,0u,0u));}cx_qdiet32_fence_async();cx_qdiet32_bar(barid);}float o[36];
#pragma unroll
for(int i=0;i<36;++i)o[i]=0.f;float m0=-1e30f,m1=-1e30f,l0=0.f,l1=0.f;const int jq0=2*wq,jq1=jq0+1;if(last){float sn[16];cx_qdiet32_wg_fence();cx_qdiet32_wg_qk32r(sn,qf,cx_qdiet32_desc(kn+h*64),0);cx_qdiet32_wg_qk32r(sn,qf+4,cx_qdiet32_desc(kn+h*64+32),1);cx_qdiet32_wg_commit();cx_qdiet32_wg_wait0();cx_qdiet32_fregs<16>(sn);const int ca=2*t,cb=2*t+1;const float s00=ca<=jq0?sn[0]*cexp:CX_NINF;const float s01=cb<=jq0?sn[1]*cexp:CX_NINF;const float s10=ca<=jq1?sn[2]*cexp:CX_NINF;const float s11=cb<=jq1?sn[3]*cexp:CX_NINF;float x0=fmaxf(s00,s01),x1=fmaxf(s10,s11);x0=fmaxf(x0,__shfl_xor_sync(CX_FULLM,x0,1));x0=fmaxf(x0,__shfl_xor_sync(CX_FULLM,x0,2));x1=fmaxf(x1,__shfl_xor_sync(CX_FULLM,x1,1));x1=fmaxf(x1,__shfl_xor_sync(CX_FULLM,x1,2));m0=x0;m1=x1;const float p00=exp2f(s00+(8.f-m0)),p01=exp2f(s01+(8.f-m0));const float p10=exp2f(s10+(8.f-m1)),p11=exp2f(s11+(8.f-m1));uint32_t pn[4];pn[0]=cx_qdiet32_pk4(p00,p01,0.f,0.f);pn[1]=cx_qdiet32_pk4(p10,p11,0.f,0.f);pn[2]=0u;pn[3]=0u;cx_qdiet32_fregs<36>(o);cx_qdiet32_wg_fence();
cx_qdiet32_wg_pv72(o,pn,cx_qdiet32_desc(vtn),1);cx_qdiet32_wg_commit();cx_qdiet32_wg_wait0();cx_qdiet32_fregs<36>(o);cx_qdiet32_mbar_arrive(vfree);}const int lo0=max(0,seq+jq0-(win-1)),lo1=max(0,seq+jq0+1-(win-1));uint32_t pa[4][4];
#pragma unroll
for(int i=0;i<4;++i){pa[i][0]=pa[i][1]=pa[i][2]=pa[i][3]=0u;}
#pragma unroll 1
for(int i=0;i<nt;++i){cx_qdiet32_mbar_wait(landK+8*i,0);cx_qdiet32_fence_async();const uint32_t kst=sb+CX_OFF_K+i*16384+h*64;const uint32_t vtb=sb+CX_OFF_VT+i*CX_VTST+h*CX_VTH;if constexpr(cx_qdiet32_half_scores){uint32_t sc[32];cx_qdiet32_wg_fence();cx_qdiet32_wg_qkh(sc,qf,cx_qdiet32_desc(kst),0);cx_qdiet32_wg_qkh(sc,qf+4,cx_qdiet32_desc(kst+32),1);cx_qdiet32_wg_commit();cx_qdiet32_wg_wait0();cx_qdiet32_uregs<32>(sc);cx_qdiet32_fregs<36>(o);const int ts=kstart+i*128;if(ts+128>seq||ts<max(0,seq+8-win)){
#pragma unroll
for(int jn=0;jn<16;++jn){const int key=ts+8*jn+2*t;const bool ok0=key<seq,ok1=key+1<seq;uint32_t k0=0xffffffffu,k1=0xffffffffu,f0=0u,f1=0u;if(!(ok0&&key>=lo0)){k0&=0xffff0000u;f0|=0x0000fc00u;}if(!(ok1&&key+1>=lo0)){k0&=0x0000ffffu;f0|=0xfc000000u;}if(!(ok0&&key>=lo1)){k1&=0xffff0000u;f1|=0x0000fc00u;}if(!(ok1&&key+1>=lo1)){k1&=0x0000ffffu;f1|=0xfc000000u;}sc[2*jn]=(sc[2*jn]&k0)|f0;sc[2*jn+1]=(sc[2*jn+1]&k1)|f1;}}uint32_t t0[8],t1[8];
#pragma unroll
for(int k=0;k<8;++k){t0[k]=cx_qdiet32_hmax2(sc[4*k],sc[4*k+2]);t1[k]=cx_qdiet32_hmax2(sc[4*k+1],sc[4*k+3]);}
#pragma unroll
for(int k=0;k<4;++k){t0[k]=cx_qdiet32_hmax2(t0[2*k],t0[2*k+1]);t1[k]=cx_qdiet32_hmax2(t1[2*k],t1[2*k+1]);}
#pragma unroll
for(int k=0;k<2;++k){t0[k]=cx_qdiet32_hmax2(t0[2*k],t0[2*k+1]);t1[k]=cx_qdiet32_hmax2(t1[2*k],t1[2*k+1]);}const uint32_t cx_pm0=cx_qdiet32_hmax2(t0[0],t0[1]);const uint32_t cx_pm1=cx_qdiet32_hmax2(t1[0],t1[1]);const float x0m=cx_qdiet32_quad_hmax(cx_pm0);const float x1m=cx_qdiet32_quad_hmax(cx_pm1);const float n0=fmaxf(m0,x0m*cexp),n1=fmaxf(m1,x1m*cexp);const float dd0=cx_qdiet32_dsnap(n0),dd1=cx_qdiet32_dsnap(n1);const float q0=fmaf(dd0,-0.125f,142.943625f),q1=fmaf(dd1,-0.125f,142.943625f);const float a0=exp2f(m0-q0),a1=exp2f(m1-q1);m0=q0;m1=q1;const uint32_t D0=cx_qdiet32_h2(dd0),D1=cx_qdiet32_h2(dd1);cx_qdiet32_uregs<32>(sc);
#pragma unroll
for(int kk=0;kk<4;++kk){const int b8=8*kk;pa[kk][0]=cx_qdiet32_lp(sc[b8+0],sc[b8+2],c8h,D0);pa[kk][1]=cx_qdiet32_lp(sc[b8+1],sc[b8+3],c8h,D1);pa[kk][2]=cx_qdiet32_lp(sc[b8+4],sc[b8+6],c8h,D0);pa[kk][3]=cx_qdiet32_lp(sc[b8+5],sc[b8+7],c8h,D1);}
#pragma unroll
for(int jn=0;jn<9;++jn){o[4*jn]*=a0;o[4*jn+1]*=a0;o[4*jn+2]*=a1;o[4*jn+3]*=a1;}}else{float cx_qdiet32_sf[64];cx_qdiet32_wg_fence();cx_qdiet32_wg_qkr(cx_qdiet32_sf,qf,cx_qdiet32_desc(kst),0);cx_qdiet32_wg_qkr(cx_qdiet32_sf,qf+4,cx_qdiet32_desc(kst+32),1);cx_qdiet32_wg_commit();cx_qdiet32_wg_wait0();cx_qdiet32_fregs<64>(cx_qdiet32_sf);cx_qdiet32_fregs<36>(o);const int cx_qdiet32_ts=kstart+i*128;float cx_qdiet32_xm0=-1e30f,cx_qdiet32_xm1=-1e30f;
#pragma unroll
for(int cx_qdiet32_jn=0;cx_qdiet32_jn<16;++cx_qdiet32_jn){const int cx_qdiet32_key=cx_qdiet32_ts+8*cx_qdiet32_jn+2*t;cx_qdiet32_sf[4*cx_qdiet32_jn+0]=(cx_qdiet32_key<seq&&cx_qdiet32_key>=lo0)?cx_qdiet32_sf[4*cx_qdiet32_jn+0]*cexp:CX_NINF;cx_qdiet32_sf[4*cx_qdiet32_jn+1]=(cx_qdiet32_key+1<seq&&cx_qdiet32_key+1>=lo0)?cx_qdiet32_sf[4*cx_qdiet32_jn+1]*cexp:CX_NINF;cx_qdiet32_sf[4*cx_qdiet32_jn+2]=(cx_qdiet32_key<seq&&cx_qdiet32_key>=lo1)?cx_qdiet32_sf[4*cx_qdiet32_jn+2]*cexp:CX_NINF;cx_qdiet32_sf[4*cx_qdiet32_jn+3]=(cx_qdiet32_key+1<seq&&cx_qdiet32_key+1>=lo1)?cx_qdiet32_sf[4*cx_qdiet32_jn+3]*cexp:CX_NINF;cx_qdiet32_xm0=fmaxf(cx_qdiet32_xm0,fmaxf(cx_qdiet32_sf[4*cx_qdiet32_jn],cx_qdiet32_sf[4*cx_qdiet32_jn+1]));cx_qdiet32_xm1=fmaxf(cx_qdiet32_xm1,fmaxf(cx_qdiet32_sf[4*cx_qdiet32_jn+2],cx_qdiet32_sf[4*cx_qdiet32_jn+3]));}cx_qdiet32_xm0=fmaxf(cx_qdiet32_xm0,__shfl_xor_sync(CX_FULLM,cx_qdiet32_xm0,1));cx_qdiet32_xm0=fmaxf(cx_qdiet32_xm0,__shfl_xor_sync(CX_FULLM,cx_qdiet32_xm0,2));cx_qdiet32_xm1=fmaxf(cx_qdiet32_xm1,
__shfl_xor_sync(CX_FULLM,cx_qdiet32_xm1,1));cx_qdiet32_xm1=fmaxf(cx_qdiet32_xm1,__shfl_xor_sync(CX_FULLM,cx_qdiet32_xm1,2));const float cx_qdiet32_nm0=fmaxf(m0,cx_qdiet32_xm0);const float cx_qdiet32_nm1=fmaxf(m1,cx_qdiet32_xm1);const float cx_qdiet32_a0=exp2f(m0-cx_qdiet32_nm0);const float cx_qdiet32_a1=exp2f(m1-cx_qdiet32_nm1);m0=cx_qdiet32_nm0;m1=cx_qdiet32_nm1;

#pragma unroll
for(int cx_qdiet32_kk=0;cx_qdiet32_kk<4;++cx_qdiet32_kk){const int cx_qdiet32_base=16*cx_qdiet32_kk;pa[cx_qdiet32_kk][0]=cx_qdiet32_pk4(exp2f(cx_qdiet32_sf[cx_qdiet32_base+0]+8.f-m0),exp2f(cx_qdiet32_sf[cx_qdiet32_base+1]+8.f-m0),exp2f(cx_qdiet32_sf[cx_qdiet32_base+4]+8.f-m0),exp2f(cx_qdiet32_sf[cx_qdiet32_base+5]+8.f-m0));pa[cx_qdiet32_kk][1]=cx_qdiet32_pk4(exp2f(cx_qdiet32_sf[cx_qdiet32_base+2]+8.f-m1),exp2f(cx_qdiet32_sf[cx_qdiet32_base+3]+8.f-m1),exp2f(cx_qdiet32_sf[cx_qdiet32_base+6]+8.f-m1),exp2f(cx_qdiet32_sf[cx_qdiet32_base+7]+8.f-m1));pa[cx_qdiet32_kk][2]=cx_qdiet32_pk4(exp2f(cx_qdiet32_sf[cx_qdiet32_base+8]+8.f-m0),exp2f(cx_qdiet32_sf[cx_qdiet32_base+9]+8.f-m0),exp2f(cx_qdiet32_sf[cx_qdiet32_base+12]+8.f-m0),exp2f(cx_qdiet32_sf[cx_qdiet32_base+13]+8.f-m0));pa[cx_qdiet32_kk][3]=cx_qdiet32_pk4(exp2f(cx_qdiet32_sf[cx_qdiet32_base+10]+8.f-m1),exp2f(cx_qdiet32_sf[cx_qdiet32_base+11]+8.f-m1),exp2f(cx_qdiet32_sf[cx_qdiet32_base+14]+8.f-m1),exp2f(cx_qdiet32_sf[cx_qdiet32_base+15]+8.f-m1));
}
#pragma unroll
for(int cx_qdiet32_jn=0;cx_qdiet32_jn<9;++cx_qdiet32_jn){o[4*cx_qdiet32_jn]*=cx_qdiet32_a0;o[4*cx_qdiet32_jn+1]*=cx_qdiet32_a0;o[4*cx_qdiet32_jn+2]*=cx_qdiet32_a1;o[4*cx_qdiet32_jn+3]*=cx_qdiet32_a1;}}cx_qdiet32_mbar_wait(vtB+8*i,0);cx_qdiet32_fregs<36>(o);cx_qdiet32_wg_fence();
#pragma unroll
for(int kk=0;kk<4;++kk)cx_qdiet32_wg_pv72(o,pa[kk],cx_qdiet32_desc(vtb+kk*32),1);cx_qdiet32_wg_commit();}cx_pdl_launch();cx_qdiet32_wg_wait0();cx_qdiet32_fregs<36>(o);l0=o[32];l1=o[34];const size_t rb=((size_t)(b*NS+split)*2+h)*64;const int r0i=16*wq+g,r1i=r0i+8;

#pragma unroll
for(int cx_qdiet32_u=0;cx_qdiet32_u<2;++cx_qdiet32_u){unsigned cx_qdiet32_w0[4],cx_qdiet32_w1[4];
#pragma unroll
for(int cx_qdiet32_j=0;cx_qdiet32_j<4;++cx_qdiet32_j){const int cx_qdiet32_k=4*(4*cx_qdiet32_u+cx_qdiet32_j);cx_qdiet32_w0[cx_qdiet32_j]=cx_qdiet32_pack_bf(o[cx_qdiet32_k],o[cx_qdiet32_k+1]);cx_qdiet32_w1[cx_qdiet32_j]=cx_qdiet32_pack_bf(o[cx_qdiet32_k+2],o[cx_qdiet32_k+3]);}*(uint4*)(OP+(rb+r0i)*32+16*cx_qdiet32_u+4*t)=make_uint4(cx_qdiet32_w0[0],cx_qdiet32_w0[1],cx_qdiet32_w0[2],cx_qdiet32_w0[3]);*(uint4*)(OP+(rb+r1i)*32+16*cx_qdiet32_u+4*t)=make_uint4(cx_qdiet32_w1[0],cx_qdiet32_w1[1],cx_qdiet32_w1[2],cx_qdiet32_w1[3]);}if(t==0){*(float2*)(MP+2*(rb+r0i))=make_float2(m0,l0);*(float2*)(MP+2*(rb+r1i))=make_float2(m1,l1);}}template<int cx_NSC>__global__ void __launch_bounds__(128,4)cx_qdiet32_v32h_red(const unsigned*OP,const float*MP,const float*LP,const unsigned short*qkv,const float*__restrict__ VSp,unsigned short*__restrict__ out,int NS,int W){const int b=blockIdx.x>>5,j=(blockIdx.x>>2)&7;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int hq=(blockIdx.x&3)*4+warp,kh=hq>>3,row=j*8+(hq&7);constexpr int
cx_N=cx_NSC;constexpr int cx_ns=cx_NSC;const size_t tok=(size_t)b*8+j;const int cx_qdiet32_col=8*((lane>>4)*4+(lane&3))+2*((lane>>2)&3);const unsigned gr=*(const unsigned*)(qkv+tok*W+1280+hq*64+cx_qdiet32_col);const float vs=__ldg(VSp);const float g0=cx_qdiet32_bl(gr),g1=cx_qdiet32_bhi(gr);const float sg0=1.f/(1.f+__expf(-g0)),sg1=1.f/(1.f+__expf(-g1));cx_qdiet32_pdl_wait();float mv[cx_N],lv[cx_N];float2 ov[cx_N];
#pragma unroll
for(int s=0;s<cx_N;++s){{const size_t r=((size_t)(b*cx_ns+s)*2+kh)*64+row;const float2 cx_qdiet32_ml=*(const float2*)(MP+2*r);const unsigned cx_qdiet32_word=OP[r*32+lane];mv[s]=cx_qdiet32_ml.x;lv[s]=cx_qdiet32_ml.y;ov[s]=make_float2(cx_qdiet32_bl(cx_qdiet32_word),cx_qdiet32_bhi(cx_qdiet32_word));}}float M=mv[0];
#pragma unroll
for(int s=1;s<cx_N;++s)M=fmaxf(M,mv[s]);float den=0.f,a0=0.f,a1=0.f;
#pragma unroll
for(int s=0;s<cx_N;++s){const float w=exp2f(mv[s]-M);den+=w*lv[s];a0+=w*ov[s].x;a1+=w*ov[s].y;}const float sc=vs/den;a0=cx_qdiet32_bfr(a0*sc);a1=cx_qdiet32_bfr(a1*sc);float ss=a0*a0+a1*a1;
#pragma unroll
for(int o=16;o>0;o>>=1)ss+=__shfl_xor_sync(CX_FULLM,ss,o);const float rs=rsqrtf(ss*(1.f/64.f)+1e-5f);__nv_bfloat162 res=__floats2bfloat162_rn(a0*rs*sg0,a1*rs*sg1);*(__nv_bfloat162*)(out+tok*1024+hq*64+cx_qdiet32_col)=res;}torch::Tensor cx_v32k_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,torch::Tensor pos,torch::Tensor loc,torch::Tensor ks,torch::Tensor vs,double scale,double l2t,int64_t win,bool cx_qdiet32_half=false){const int B=(int)seq.size(0);const int W=(int)qkv.size(-1);static int nsm=0;if(!nsm){int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);cudaFuncSetAttribute(cx_qdiet32_v32h_attn<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,CX_SMEM);cudaFuncSetAttribute(cx_qdiet32_v32h_attn<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,CX_SMEM);}const int maxt=(int)((win-1+127)/128);int tps=(maxt*B+nsm-1)/nsm;if(tps<1)tps=1;if(tps>4)tps=4;if((maxt+tps-1)/tps>8)tps=(maxt+7)/8;const int NS=(maxt+tps-1)/tps;TORCH_CHECK(NS <= 8 && tps <= 4, "cx_v32k: too many splits");
auto fo=qkv.options().dtype(torch::kFloat32);auto OP=torch::empty({(long)B*NS*2*64*32},qkv.options().dtype(torch::kInt32));auto MP=torch::empty({(long)B*NS*2*64*2},fo);auto LP=torch::empty({0},fo);auto out=torch::empty({B,8,1024},qkv.options().dtype(torch::kBFloat16));cudaStream_t st=at::cuda::getCurrentCUDAStream();const int p64=pt.scalar_type()==torch::kInt64?1:0;const int s64=seq.scalar_type()==torch::kInt64?1:0;const int pos64=pos.scalar_type()==torch::kInt64?1:0;const int l64=loc.scalar_type()==torch::kInt64?1:0;if(cx_qdiet32_half){cx_qdiet32_v32h_attn<true><<<dim3(NS,B),384,CX_SMEM,st>>>((const unsigned short*)qkv.data_ptr(),(uint8_t*)kc.data_ptr(),(uint8_t*)vc.data_ptr(),(const void*)pt.data_ptr(),p64,(long long)pt.stride(0),(const void*)seq.data_ptr(),s64,(const void*)pos.data_ptr(),pos64,(const void*)loc.data_ptr(),l64,(const float*)ks.data_ptr(),(const float*)vs.data_ptr(),(float)scale,l2t,(unsigned*)OP.data_ptr<int>(),MP.data_ptr<float>(),LP.data_ptr<float>(),NS,tps,W,(int)win);}else{cx_qdiet32_v32h_attn<false><<<dim3(NS,
B),384,CX_SMEM,st>>>((const unsigned short*)qkv.data_ptr(),(uint8_t*)kc.data_ptr(),(uint8_t*)vc.data_ptr(),(const void*)pt.data_ptr(),p64,(long long)pt.stride(0),(const void*)seq.data_ptr(),s64,(const void*)pos.data_ptr(),pos64,(const void*)loc.data_ptr(),l64,(const float*)ks.data_ptr(),(const float*)vs.data_ptr(),(float)scale,l2t,(unsigned*)OP.data_ptr<int>(),MP.data_ptr<float>(),LP.data_ptr<float>(),NS,tps,W,(int)win);}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(B*32);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=0;cfg.stream=st;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;using cx_red_fn=void(*)(const unsigned*,const float*,const float*,const unsigned short*,const float*,unsigned short*,int,int);cx_red_fn cx_rk=nullptr;switch(NS){case 1:cx_rk=&cx_qdiet32_v32h_red<1>;break;case 2:cx_rk=&cx_qdiet32_v32h_red<2>;break;case 3:cx_rk=&cx_qdiet32_v32h_red<3>;break;case 4:cx_rk=&cx_qdiet32_v32h_red<4>;
break;case 5:cx_rk=&cx_qdiet32_v32h_red<5>;break;case 6:cx_rk=&cx_qdiet32_v32h_red<6>;break;case 7:cx_rk=&cx_qdiet32_v32h_red<7>;break;case 8:cx_rk=&cx_qdiet32_v32h_red<8>;break;default:TORCH_CHECK(false, "cx_qdiet32: unsupported split count");}cudaLaunchKernelEx(&cfg,cx_rk,(const unsigned*)OP.data_ptr<int>(),(const float*)MP.data_ptr<float>(),(const float*)LP.data_ptr<float>(),(const unsigned short*)qkv.data_ptr(),(const float*)vs.data_ptr(),(unsigned short*)out.data_ptr(),NS,W);return out;}}
#undef CX_VTST
#undef CX_VTH
#undef CX_OFF_K
#undef CX_OFF_V
#undef CX_OFF_VT
#undef CX_OFF_KN
#undef CX_OFF_VTN
#undef CX_OFF_CS
#undef CX_OFF_VNT
#undef CX_OFF_BAR
#undef CX_SMEM
#undef CX_FULLM
#undef CX_NINF
'''
cxall2=_pb_defer('cxall2',load_inline,name='cxall2_s3qtrig1_h16',cpp_sources=_CX_CPP2,cuda_sources=_CX_CUDA2,functions=['cx_d32s__cx_d32x_run','cx_v32s__cx_v32k_run'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'],verbose=False)
def attn_block(qkv,data):
 cfg=data['config']
 batch,a=cfg['batch'],cfg['q_len']
 out=attn_kernel_fn({**data,'qkv':qkv.view(batch,a,qkv.shape[-1])})
 return out.view(batch*a,out.shape[-1])
S3P_KV32=True
def _s3p_data(data,state):
 w=(state.get('dense')or{}).get('qkv_gate')if S3P_KV32 and data['config']['q_len']==1 else None
 return data if w is None else{**data,'s3p_w':w}
@triton.jit
def _s3p_gemv(X,Wq,O,XS,K:tl.constexpr,R0:tl.constexpr,NR:tl.constexpr,ROWS:tl.constexpr,BK:tl.constexpr):
 j=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
 t=tl.program_id(1)
 acc=tl.zeros((ROWS,BK),tl.float32)
 for k0 in range(0,K,BK):
  kk=k0+tl.arange(0,BK)
  acc+=tl.load(X+t*XS+kk).to(tl.float32)[None,:]*tl.load(Wq+(R0+j)[:,None]*K+kk[None,:]).to(tl.float32)
 tl.store(O+t*NR+j,tl.sum(acc,1))
@triton.jit
def _s3p_tile(q,k,v,live,rowmax,den,acc,scale):
 s=tl.dot(q,tl.trans(k.to(tl.bfloat16)))*scale
 s=tl.where(live[None,:],s,float('-inf'))
 newmax=tl.maximum(rowmax,tl.max(s,1))
 safe=tl.where(newmax==float('-inf'),0.0,newmax)
 alpha=tl.exp(rowmax-safe)
 p=tl.exp(s-safe[:,None])
 den=den*alpha+tl.sum(p,1)
 acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),v.to(tl.float16))
 return newmax,den,acc
@triton.jit
def _s3p_fdec(QKV,KV32,POS,LOC,KC,VC,TABLE,SEQ,KS,VS,P,M,Z,THETA:tl.constexpr,WINDOW:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,W:tl.constexpr,TSTRIDE:tl.constexpr,PAGE:tl.constexpr,SMS:tl.constexpr,QKSF:tl.constexpr,SPLITS:tl.constexpr,CHUNK:tl.constexpr,BN:tl.constexpr,KF:tl.constexpr):
 b=tl.program_id(0);split=tl.program_id(1)
 tl.extra.cuda.gdc_launch_dependents()
 G:tl.constexpr=HQ//HK
 DK:tl.constexpr=HK*D
 r=tl.arange(0,HQ);c=tl.arange(0,DK);n=tl.arange(0,BN)
 own=(c[None,:]//D)==(r[:,None]//G)
 x=tl.load(QKV+b*W+r[:,None]*D+(c[None,:]%D)).to(tl.float32)
 x=tl.where(own,x,0.0)
 rstd=tl.rsqrt(tl.sum(x*x,1)/D+1.0e-5)[:,None]
 x=x*rstd
 if THETA>0:
  other=tl.load(QKV+b*W+r[:,None]*D+((c[None,:]%D)^1)).to(tl.float32)
  x=_s1_rope_tile(x,tl.where(own,other,0.0)*rstd,tl.load(POS+b),c%D,D,THETA)
 q=(x*QKSF).to(tl.bfloat16)
 seq=tl.load(SEQ+b)
 ks=tl.load(KS);vs=tl.load(VS)
 rowmax=tl.full((HQ,),float('-inf'),tl.float32)
 den=tl.full((HQ,),0.0,tl.float32)
 acc=tl.full((HQ,DK),0.0,tl.float32)
 first=tl.maximum(0,seq-WINDOW+1)if WINDOW>0 else 0
 start=first+split*CHUNK
 if split<SPLITS-1:
  if start<seq:
   idx=start+n
   live=idx<seq
   phys=tl.load(TABLE+b*TSTRIDE+idx//PAGE,live,0)
   for blk in range(CHUNK//BN):
    rows=phys*PAGE+idx%PAGE
    k=tl.load(KC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
    v=tl.load(VC+rows[:,None]*DK+c[None,:],live[:,None],0.0,cache_modifier='.cg')
    idx2=idx+BN
    live2=(idx2<seq)&(blk+1<CHUNK//BN)
    phys=tl.load(TABLE+b*TSTRIDE+idx2//PAGE,live2,0)
    rowmax,den,acc=_s3p_tile(q,k,v,live,rowmax,den,acc,SMS*ks)
    idx=idx2;live=live2
 else:
  i=tl.arange(0,16);inew=i<1
  if KF:
   ksrc=KV32+(b+i[:,None])*DK*2
  else:
   ksrc=QKV+(b+i[:,None])*W+HQ*D
  xk=tl.load(ksrc+c[None,:],inew[:,None],0.0).to(tl.float32)
  lo=c[None,:]<D
  s0=tl.sum(tl.where(lo,xk*xk,0.0),1);s1=tl.sum(tl.where(lo,0.0,xk*xk),1)
  rk=tl.where(lo,tl.rsqrt(s0/D+1.0e-5)[:,None],tl.rsqrt(s1/D+1.0e-5)[:,None])
  xk=xk*rk
  if THETA>0:
   ok2=tl.load(ksrc+(c[None,:]^1),inew[:,None],0.0).to(tl.float32)
   xk=_s1_rope_tile(xk,ok2*rk,tl.load(POS+b),c%D,D,THETA)
  kn=(xk/ks).to(tl.float8e4nv)
  vn=(tl.load(ksrc+DK+c[None,:],inew[:,None],0.0).to(tl.float32)/vs).to(tl.float8e4nv)
  loc=tl.load(LOC+b+i,inew,0)
  tl.store(KC+loc[:,None]*DK+c[None,:],kn,inew[:,None])
  tl.store(VC+loc[:,None]*DK+c[None,:],vn,inew[:,None])
  s=tl.dot(q,tl.trans(kn.to(tl.bfloat16)))*(SMS*ks)
  s=tl.where(inew[None,:],s,float('-inf'))
  rowmax=tl.max(s,1)
  p=tl.exp(s-rowmax[:,None])
  den=tl.sum(p,1)
  acc=tl.dot(p.to(tl.float16),vn.to(tl.float16))
 off=(b*SPLITS+split)*HQ+r
 tl.store(M+off,rowmax)
 tl.store(Z+off,den)
 tl.store(P+off[:,None]*D+(c[None,:]%D),acc*vs,own)
def _s3p_full_decode(data):
 c=data['config'];b=c['batch'];g=c['num_q_heads'];y=c['num_kv_heads'];d=c['head_dim']
 j=data['qkv'].device;w=data['qkv'].shape[-1]
 h,G,nw,I=next(v for top,v in(S1_SCFG if c['window']else S1_FCFG)if b<=top)[:4]
 q=c['window']-1 if c['window']else data['page_table'].shape[1]*c['page_size']
 a=triton.cdiv(q,h)+1
 t=torch.empty((b,a,g,d),device=j,dtype=torch.float32)
 B=torch.empty((b,a,g),device=j,dtype=torch.float32);z=torch.empty_like(B)
 wq,x=data.get('s3p_w'),data.get('attn_input')
 E=(wq is not None and x is not None and wq.dtype==x.dtype==torch.bfloat16 and wq.is_contiguous()and wq.shape[0]>=(g+2*y)*d and x.shape==(b,wq.shape[1])and x.stride(1)==1)
 e=data['qkv']
 if E:
  C,A=g*d,2*y*d
  if b<=8:
   e=torch.empty((b,A),device=j,dtype=torch.float32)
   _s3p_gemv[(A//2,b)](x,wq,e,x.stride(0),wq.shape[1],C,A,2,2048,num_warps=8,num_stages=2)
  else:
   e=torch.mm(x,wq[C:C+A].t(),out_dtype=torch.float32)
 _s3p_fdec[(b,a)](data['qkv'],e,data['positions'],data['cache_loc'],data['k_cache'],data['v_cache'],data['page_table'],data['seq_lens'],data['k_scale'],data['v_scale'],t,B,z,c['rope_theta'],c['window'],g,y,d,w,data['page_table'].shape[1],c['page_size'],c['sm_scale'],c['qk_scale_factor'],a,h,G,E,num_warps=nw,num_stages=I)
 out=torch.empty((b,1,g*d),device=j,dtype=torch.bfloat16)
 _s1_fred[(b,g)](t,B,z,data['qkv'],out,g,y,d,w,a,triton.next_power_of_2(a),num_warps=4,launch_pdl=True)
 return out
_s1_full_decode=_s3p_full_decode
import torch as _torch
LARGE_MIN_TOKENS=33
KSPLIT_Q=2
KS4_E=2
_MOE_LARGE_CUDA=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define KC 128
#define NCHUNK 32
#define WCHUNK 18432
#define CODEB 16384
#ifndef STAGES
#define STAGES 3
#endif
#define TOKMAX 64
#ifndef KSPLIT_Q
#define KSPLIT_Q 2
#endif
#define KS_MAX 1024
#define KS4_E 2
#ifndef G1ALT
#define G1ALT 0
#endif
#ifndef WGMIN
#define WGMIN 2
#endif
#ifndef WGPIPE
#define WGPIPE 0
#endif
#define XSTAGE (TOKMAX * 256)
#define SMEM_BYTES (STAGES * WCHUNK + STAGES * XSTAGE + 1024 + 2 * TOKMAX * 4)
#define MAX_ITEMS 160
#define T1 32
#define T2 16

__device__ __forceinline__ void cp_async16(uint32_t dst,const void*src,int bytes){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(bytes));
}
__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;\n"::);}
template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}

__device__ __forceinline__ void mbar_init(uint32_t a,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(n):"memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a,uint32_t bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a,uint32_t parity){
uint32_t done;
do{
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
:"=r"(done):"r"(a),"r"(parity):"memory");
}while(!done);
}
__device__ __forceinline__ void pdl_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
__device__ __forceinline__ void pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;\n":::"memory");}

__device__ __forceinline__ int ld_acquire(const int*p){
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");
return v;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a,uint32_t b){
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;\n":"=r"(d):"r"(a),"r"(b));
return d;
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a,uint32_t s){
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
:"=r"(d):"r"(a),"r"(s));
return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a,uint32_t s){
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
:"=r"(d):"r"(a),"r"(s));
return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n":"=r"(d):"r"(a),"r"(b),"r"(sel));
return d;
}
__device__ __forceinline__ void mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr,uint32_t&r0,uint32_t&r1){
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
:"=r"(r0),"=r"(r1):"r"(addr));
}

__device__ __forceinline__ void e2m1x8(uint32_t q,uint32_t*r){
const uint32_t s5u=__funnelshift_r(q,q,10);
r[0]=q&0x81C081C0u;
r[1]=(q&0x10381038u)*8u;
r[2]=s5u&0x81C081C0u;
r[3]=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr){
return uint64_t((addr>>4)&0x3fffu)|(uint64_t(1)<<16)|(uint64_t(64)<<32)|(uint64_t(1)<<62);
}
__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}
__device__ __forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}
__device__ __forceinline__ void wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}
__device__ __forceinline__ void wg_wait1(){asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");}
template<int NT>__device__ __forceinline__ void wg_mma(float*c,const uint32_t*a,uint64_t desc){
if constexpr(NT==2){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");
}
if constexpr(NT==3){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");
}
if constexpr(NT==4){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");
}
if constexpr(NT==5){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");
}
if constexpr(NT==6){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");
}
if constexpr(NT==8){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");
}
}

__global__ void moe_route_kernel(const int*ids,int n,int id_start,int*__restrict__ lid_out,
int*__restrict__ routes,int4*__restrict__ items,
int*__restrict__ meta,int*__restrict__ g1cnt,int*__restrict__ kscnt){
__shared__ int scnt[32],spos[32];
const int tid=threadIdx.x;
pdl_trigger();
if(tid<32)scnt[tid]=0;
if(tid<MAX_ITEMS)g1cnt[tid]=0;
if(tid<KS_MAX)kscnt[tid]=0;
int ev[4];
#pragma unroll
for(int k=0;k<4;++k){
const int r=tid+k*1024;
int e=r<n?ids[r]-id_start:-1;
if(e<0||e>=32)e=-1;
ev[k]=e;
if(r<n)lid_out[r]=e;
}
__syncthreads();
#pragma unroll
for(int k=0;k<4;++k)
if(ev[k]>=0)atomicAdd(&scnt[ev[k]],1);
__syncthreads();
if(tid<32){
const unsigned full=0xffffffffu;
const int c=scnt[tid];
int inc=c;
#pragma unroll
for(int o=1;o<32;o<<=1){
int v=__shfl_up_sync(full,inc,o);
if(tid>=o)inc+=v;
}
const int off=inc-c;
spos[tid]=off;
const int nch=(c+TOKMAX-1)/TOKMAX;
int i0=0,total=0;
for(int j=0;j<32;++j){
int cj=__shfl_sync(full,c,j);
int nj=(cj+TOKMAX-1)/TOKMAX;
total+=nj;
if(cj>c||(cj==c&&j<tid))i0+=nj;
}
for(int k=0;k<nch;++k){
items[2*(i0+k)]=make_int4(tid,k*TOKMAX,min(c-k*TOKMAX,TOKMAX),off+k*TOKMAX);
items[2*(i0+k)+1]=make_int4(i0,nch,0,0);
}
if(tid==31){meta[0]=total;meta[1]=0;}
}
__syncthreads();
#pragma unroll
for(int k=0;k<4;++k)
if(ev[k]>=0)routes[atomicAdd(&spos[ev[k]],1)]=tid+k*1024;
}

template<int MODE,int NT,int KS>
__device__ __forceinline__ void gemm_unit(const uint8_t*__restrict__ wbase,const __nv_bfloat16*act,
const int*rows_s,const int*rid_s,const int m,int out_base,
float gsc,int tile,uint8_t*smem,__nv_bfloat16*out,
int*qctr,int*s_next,int kbeg,float*part,int*kscnt,int*s_flag,
uint32_t bar0,uint32_t&phases,
const __nv_bfloat16*nw,float*__restrict__ ssp){
constexpr int NCH=KS==4?NCHUNK/4:(KS?NCHUNK/2:NCHUNK);
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
uint8_t*smem_w=smem;
const uint32_t k16=((uint32_t)threadIdx.x>>10)*3u+16u;
const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem_w);
const uint32_t sx=((uint32_t)__cvta_generic_to_shared(smem+STAGES*WCHUNK)+1023u)&~1023u;
constexpr bool WG=NT>=WGMIN;
constexpr int ROWS=NT*8;
constexpr int MT=2;

float acc[MT][NT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;

auto load_w=[&](int c,int st){
if(tid==0){
const uint32_t bar=bar0+8u*st;
asm volatile("fence.proxy.async.shared::cta;":::"memory");
mbar_expect(bar,WCHUNK);
bulk_g2s(sw+st*WCHUNK,wbase+(size_t)(kbeg+c)*WCHUNK,WCHUNK,bar);
}
};
constexpr int NSEG=(ROWS+15)/16;
const uint32_t xdst0=(uint32_t)((tid>>4)*128+(((tid&7)^((tid>>4)&7))<<4)+((tid&8)?TOKMAX*128:0));
int xsrc[NSEG];
#pragma unroll
for(int k=0;k<NSEG;++k){
const int r=(tid>>4)+16*k;
const int row=r<ROWS?rows_s[r]:-2;
xsrc[k]=row>=0?row*4096+(tid&15)*8:row;
}
auto load_x=[&](int c,int st){
const uint32_t xdst=sx+st*XSTAGE+xdst0;
#pragma unroll
for(int k=0;k<NSEG;++k){
if(xsrc[k]>=-1){
const bool ok=xsrc[k]>=0;
cp_async16(xdst+k*16*128,act+(ok?xsrc[k]+(kbeg+c)*KC:0),ok?16:0);
}
}
};

#pragma unroll
for(int s=0;s<STAGES-1;++s)load_x(s,s);
#pragma unroll
for(int s=0;s<STAGES-1;++s)cp_commit();

const uint32_t xlane=(uint32_t)(((lane>>4)*8+(lane&7))*128+((((lane>>3)&1)^(lane&7))<<4));
if constexpr(NT==5||NT==6){
#pragma unroll 1
for(int c=0;c<NCH;++c){
cp_wait<STAGES-2>();
{
const int stw=c%STAGES;
mbar_wait(bar0+8u*stw,(phases>>stw)&1u);
phases^=1u<<stw;
}
__syncthreads();
if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");
auto issue_loads=[&](){
const int nc=c+STAGES-1;
if(nc<NCH){load_w(nc,nc%STAGES);load_x(nc,nc%STAGES);}
cp_commit();
};
if(!(WG&&WGPIPE))issue_loads();
const int st=c%STAGES;
const uint8_t*wst=smem_w+st*WCHUNK;
uint4 sc[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)sc[mt]=*reinterpret_cast<const uint4*>(wst+CODEB+((warp*MT+mt)*8+g)*16);
const uint32_t xst=sx+st*XSTAGE;
if constexpr(WG){
uint32_t afr[2][MT][4];
const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
uint4 q[MT];
#pragma unroll
for(int ks=0;ks<8;++ks){
const int kg=ks>>2,j=ks&3;
if(j==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)
q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+kg)*32+lane)*16);
}
if(WGPIPE||ks>=2)wg_wait1();
if(WGPIPE&&ks==1){
__syncthreads();
issue_loads();
}
uint32_t(&a)[MT][4]=afr[ks&1];
#pragma unroll
for(int mt=0;mt<MT;++mt){
const uint32_t wsg=kg?sc[mt].y:sc[mt].x;
const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;
const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));
const uint32_t sp=prmt(wsg,wsg8,sel)*k16+0x70007000u;
const uint32_t qq=j==0?q[mt].x:j==1?q[mt].y:j==2?q[mt].z:q[mt].w;
uint32_t rr[4];
e2m1x8(qq,rr);
a[mt][0]=bmul2_lo(rr[0],sp);
a[mt][1]=bmul2_hi(rr[1],sp);
a[mt][2]=bmul2_lo(rr[2],sp);
a[mt][3]=bmul2_hi(rr[3],sp);
}
wg_fence();
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)wg_mma<NT>(&acc[mt][0][0],a[mt],desc);
wg_commit();
}
if(!WGPIPE)wg_wait0();
}else{
const uint32_t xbase=xst+xlane;
#pragma unroll
for(int kg=0;kg<2;++kg){
uint4 q[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)
q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+kg)*32+lane)*16);
#pragma unroll
for(int j=0;j<4;++j){
const int ks=kg*4+j;
uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt){
const uint32_t wsg=kg?sc[mt].y:sc[mt].x;
const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;
const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));
const uint32_t sp=prmt(wsg,wsg8,sel)*k16+0x70007000u;
const uint32_t qq=j==0?q[mt].x:j==1?q[mt].y:j==2?q[mt].z:q[mt].w;
uint32_t rr[4];
e2m1x8(qq,rr);
a[mt][0]=bmul2_lo(rr[0],sp);
a[mt][1]=bmul2_hi(rr[1],sp);
a[mt][2]=bmul2_lo(rr[2],sp);
a[mt][3]=bmul2_hi(rr[3],sp);
}
const uint32_t xa=(xbase^(uint32_t)((ks&3)<<5))+(ks>>2)*TOKMAX*128;
if constexpr(NT==1){
uint32_t b0,b1;
ldsm_x2(xa,b0,b1);
#pragma unroll
for(int mt=0;mt<MT;++mt)mma16816(acc[mt][0],a[mt],b0,b1);
}else{
#pragma unroll
for(int np=0;np<NT/2;++np){
if(NT>2&&np*16>=m)break;
uint32_t b0,b1,b2,b3;
ldsm_x4(xa+np*16*128,b0,b1,b2,b3);
#pragma unroll
for(int mt=0;mt<MT;++mt){
mma16816(acc[mt][np*2],a[mt],b0,b1);
mma16816(acc[mt][np*2+1],a[mt],b2,b3);
}
}
}
}
}
}
}
}else{
#pragma unroll 3
for(int c=0;c<NCH;++c){
cp_wait<STAGES-2>();
{
const int stw=c%STAGES;
mbar_wait(bar0+8u*stw,(phases>>stw)&1u);
phases^=1u<<stw;
}
__syncthreads();
if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");
auto issue_loads=[&](){
const int nc=c+STAGES-1;
if(nc<NCH){load_w(nc,nc%STAGES);load_x(nc,nc%STAGES);}
cp_commit();
};
if(!(WG&&WGPIPE))issue_loads();
const int st=c%STAGES;
const uint8_t*wst=smem_w+st*WCHUNK;
uint4 sc[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)sc[mt]=*reinterpret_cast<const uint4*>(wst+CODEB+((warp*MT+mt)*8+g)*16);
const uint32_t xst=sx+st*XSTAGE;
if constexpr(WG){
uint32_t afr[2][MT][4];
const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
uint4 q[MT];
#pragma unroll
for(int ks=0;ks<8;++ks){
const int kg=ks>>2,j=ks&3;
if(j==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)
q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+kg)*32+lane)*16);
}
if(WGPIPE||ks>=2)wg_wait1();
if(WGPIPE&&ks==1){
__syncthreads();
issue_loads();
}
uint32_t(&a)[MT][4]=afr[ks&1];
#pragma unroll
for(int mt=0;mt<MT;++mt){
const uint32_t wsg=kg?sc[mt].y:sc[mt].x;
const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;
const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));
const uint32_t sp=prmt(wsg,wsg8,sel)*k16+0x70007000u;
const uint32_t qq=j==0?q[mt].x:j==1?q[mt].y:j==2?q[mt].z:q[mt].w;
uint32_t rr[4];
e2m1x8(qq,rr);
a[mt][0]=bmul2_lo(rr[0],sp);
a[mt][1]=bmul2_hi(rr[1],sp);
a[mt][2]=bmul2_lo(rr[2],sp);
a[mt][3]=bmul2_hi(rr[3],sp);
}
wg_fence();
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)wg_mma<NT>(&acc[mt][0][0],a[mt],desc);
wg_commit();
}
if(!WGPIPE)wg_wait0();
}else{
const uint32_t xbase=xst+xlane;
#pragma unroll
for(int kg=0;kg<2;++kg){
uint4 q[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)
q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+kg)*32+lane)*16);
#pragma unroll
for(int j=0;j<4;++j){
const int ks=kg*4+j;
uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt){
const uint32_t wsg=kg?sc[mt].y:sc[mt].x;
const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;
const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));
const uint32_t sp=prmt(wsg,wsg8,sel)*k16+0x70007000u;
const uint32_t qq=j==0?q[mt].x:j==1?q[mt].y:j==2?q[mt].z:q[mt].w;
uint32_t rr[4];
e2m1x8(qq,rr);
a[mt][0]=bmul2_lo(rr[0],sp);
a[mt][1]=bmul2_hi(rr[1],sp);
a[mt][2]=bmul2_lo(rr[2],sp);
a[mt][3]=bmul2_hi(rr[3],sp);
}
const uint32_t xa=(xbase^(uint32_t)((ks&3)<<5))+(ks>>2)*TOKMAX*128;
if constexpr(NT==1){
uint32_t b0,b1;
ldsm_x2(xa,b0,b1);
#pragma unroll
for(int mt=0;mt<MT;++mt)mma16816(acc[mt][0],a[mt],b0,b1);
}else{
#pragma unroll
for(int np=0;np<NT/2;++np){
if(NT>2&&np*16>=m)break;
uint32_t b0,b1,b2,b3;
ldsm_x4(xa+np*16*128,b0,b1,b2,b3);
#pragma unroll
for(int mt=0;mt<MT;++mt){
mma16816(acc[mt][np*2],a[mt],b0,b1);
mma16816(acc[mt][np*2+1],a[mt],b2,b3);
}
}
}
}
}
}
}
}
if constexpr(WG&&WGPIPE)wg_wait0();
cp_wait<0>();
__syncthreads();
int claimed=0;
if(tid==0)claimed=atomicAdd(qctr,1);

bool second=true;
if constexpr(KS){
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
const int r=warp*16+g+8*h;
float*pp=part+((size_t)(KS==4?kbeg/NCH:(kbeg?1:0))*TOKMAX+tok)*256+r;
pp[0]=acc[0][nt][h*2+cc];
pp[128]=acc[1][nt][h*2+cc];
}
}
__syncthreads();
if(tid==0){
__threadfence();
const int old=atomicAdd(kscnt,1);
__threadfence();
*s_flag=old;
}
__syncthreads();
second=*s_flag==(KS==4?3:1);
if(KS==4&&second){
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
const int r=warp*16+g+8*h;
const float*pp=part+(size_t)tok*256+r;
float s0=__ldcg(pp),s1=__ldcg(pp+128);
#pragma unroll
for(int p=1;p<4;++p){
s0+=__ldcg(pp+(size_t)p*TOKMAX*256);
s1+=__ldcg(pp+(size_t)p*TOKMAX*256+128);
}
acc[0][nt][h*2+cc]=s0;
acc[1][nt][h*2+cc]=s1;
}
}
}else if(second){
const float*po=part+(size_t)(kbeg?0:1)*TOKMAX*256;
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
const int r=warp*16+g+8*h;
const float*pp=po+(size_t)tok*256+r;
acc[0][nt][h*2+cc]+=__ldcg(pp);
acc[1][nt][h*2+cc]+=__ldcg(pp+128);
}
}
}
}

if(second){
if constexpr(MODE==0){
#pragma unroll
for(int nt=0;nt<NT;++nt){
#pragma unroll
for(int h=0;h<2;++h){
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
const int r=warp*16+g+8*h;
if constexpr(MODE==0){
float gt=__bfloat162float(__float2bfloat16(acc[0][nt][h*2+cc]*gsc));
float up=__bfloat162float(__float2bfloat16(acc[1][nt][h*2+cc]*gsc));
float v=gt/(1.0f+expf(-gt))*up;
out[(size_t)(out_base+tok)*4096+tile*128+r]=__float2bfloat16(v);
}
}
}
}
}
}else{
float*red=reinterpret_cast<float*>(smem+STAGES*WCHUNK);
float wv[2][2];
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h)wv[a][h]=gsc*__bfloat162float(__ldcg(nw+tile*256+a*128+warp*16+g+8*h));
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
float p=0.f;
if(tok<m){
__nv_bfloat16*o=out+(size_t)rid_s[tok]*4096+tile*256+warp*16+g;
#pragma unroll
for(int h=0;h<2;++h){
const float z0=acc[0][nt][h*2+cc]*wv[0][h];
const float z1=acc[1][nt][h*2+cc]*wv[1][h];
o[8*h]=__float2bfloat16(z0);
o[128+8*h]=__float2bfloat16(z1);
p+=z0*z0+z1*z1;
}
}
p+=__shfl_xor_sync(0xffffffffu,p,4);
p+=__shfl_xor_sync(0xffffffffu,p,8);
p+=__shfl_xor_sync(0xffffffffu,p,16);
if(g==0&&tok<m)red[warp*TOKMAX+tok]=p;
}
__syncthreads();
if(tid<m){
float sum=red[tid];
#pragma unroll
for(int w=1;w<8;++w)sum+=red[w*TOKMAX+tid];
ssp[(size_t)rid_s[tid]*16+tile]=sum;
}
}
}
if(tid==0)*s_next=claimed;
}

template<int MODE,int KS>
__device__ __forceinline__ void run_unit(const uint8_t*wbase,const __nv_bfloat16*act,const int*rows_s,
const int*rid_s,int m,int ex,int ob,float gsc,int tile,uint8_t*smem,
__nv_bfloat16*out,int*qctr,int*s_next,int kbeg,float*part,
int*kscnt,int*s_flag,uint32_t bar0,uint32_t&ph,
const __nv_bfloat16*nw,float*__restrict__ ssp){
if constexpr(KS==4){
gemm_unit<MODE,1,4>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);
}else{
if constexpr(MODE==0){
const int nx=(m+7)>>3;
switch(ex?(nx==7?8:nx):(nx<=2?nx:(nx<=4?4:8))){
case 1:gemm_unit<MODE,1,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
case 2:gemm_unit<MODE,2,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
case 3:gemm_unit<MODE,3,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
case 4:gemm_unit<MODE,4,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
case 5:gemm_unit<MODE,5,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
case 6:gemm_unit<MODE,6,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
default:gemm_unit<MODE,8,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);break;
}
}else{
if(m<=8)gemm_unit<MODE,1,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);
else if(m<=16)gemm_unit<MODE,2,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);
else if(m<=32)gemm_unit<MODE,4,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);
else gemm_unit<MODE,8,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,qctr,s_next,kbeg,part,kscnt,s_flag,bar0,ph,nw,ssp);
}
}
}

__global__ void __launch_bounds__(256,2)
moe_fused_kernel(const uint8_t*__restrict__ w13,const float*__restrict__ gs13,
const uint8_t*__restrict__ w2,const float*__restrict__ gs2,
const __nv_bfloat16*x,__nv_bfloat16*inter,const int*routes,const int4*items,
int*meta,int*g1cnt,__nv_bfloat16*y,float*part,int*kscnt,
const __nv_bfloat16*nw,float*__restrict__ ssp){
extern __shared__ __align__(1024)uint8_t smem[];
__shared__ int s_next,s_flag;
__shared__ int s_geo[6];
__shared__ int4 s_items[2*MAX_ITEMS];
__shared__ __align__(8)uint64_t s_bar[STAGES];
int*rows_s=reinterpret_cast<int*>(smem+STAGES*WCHUNK+STAGES*XSTAGE+1024);
int*rid_s=rows_s+TOKMAX;
const int tid=threadIdx.x;
const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar0=(uint32_t)__cvta_generic_to_shared(&s_bar[0]);
if(tid==0){
#pragma unroll
for(int s=0;s<STAGES;++s)mbar_init(bar0+8u*s,1);
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
}
pdl_trigger();
uint32_t phases=0;
pdl_wait();
const int n_items=meta[0];
for(int i=tid;i<2*n_items;i+=256)s_items[i]=items[i];
if(tid==0)s_next=atomicAdd(meta+1,1);
__syncthreads();
{
const int n1=n_items*T1;
const int n2=n_items*T2;
const int nl=__syncthreads_count(tid<n_items&&s_items[2*tid].z<=8&&s_items[2*tid+1].y==1);
const int hs4=min(min(min((int)(KS4_E*gridDim.x)/8,nl*T2),n2),KS_MAX/2);
int hs2=max(0,min((int)(KSPLIT_Q*gridDim.x)/4-2*hs4,n2-hs4));
if(hs2>0){
const int b=n2-hs4-hs2;
const int4 gb=s_items[2*(b/T2)+1];
const int lb=b-gb.x*T2;
hs2=n2-hs4-(gb.x*T2+(lb+gb.y-1)/gb.y*gb.y);
}
if(tid==0){
s_geo[0]=n1;s_geo[1]=n2;s_geo[2]=hs2;s_geo[3]=hs4;
s_geo[4]=n1+n2-hs2-hs4;s_geo[5]=n1+n2+hs2+3*hs4;
}
__syncthreads();
}
int u=s_next;
while(u<s_geo[5]){
const int n1=s_geo[0],n2=s_geo[1],hs2=s_geo[2],hs4=s_geo[3],nfull=s_geo[4];
const bool g2=u>=n1;
const bool ks=u>=nfull;
const int v=u-nfull;
const bool k4=ks&&v>=2*hs2;
const int w4=v-2*hs2;
const int slot=ks?(k4?hs2+(w4>>2):v>>1):0;
const int kbeg=ks?(k4?(w4&3)*(NCHUNK/4):(v&1)*(NCHUNK/2)):0;
const int uu=ks?(n2-hs4-hs2+slot):(g2?u-n1:(G1ALT?((u&1)?n1-1-(u>>1):(u>>1)):u));
const int tiles=g2?T2:T1;
const int4 grp=s_items[2*(uu/tiles)+1];
const int local=uu-grp.x*tiles;
const int tile=local/grp.y;
const int item=grp.x+local-tile*grp.y;
const int4 it=s_items[2*item];
const int e=it.x,m=it.z,ob=it.w;
const int ex=grp.y==1;
const uint8_t*wbase=(g2?w2:w13)+(size_t)(e*tiles+tile)*NCHUNK*WCHUNK;
if(tid==0){
asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
for(int st=0;st<STAGES-1;++st){
mbar_expect(bar0+8u*st,WCHUNK);
bulk_g2s(sw+st*WCHUNK,wbase+(size_t)(kbeg+st)*WCHUNK,WCHUNK,bar0+8u*st);
}
}
if(g2){
if(tid==0){
while(ld_acquire(g1cnt+item)<T1)__nanosleep(128);
}
__syncthreads();
}
for(int i=tid;i<TOKMAX;i+=256){
const int r=i<m?routes[ob+i]:-1;
rid_s[i]=r;
rows_s[i]=i<m?(g2?(ob+i):(r>>3)):-1;
}
__syncthreads();
if(g2){
if(k4)run_unit<1,4>(wbase,inter,rows_s,rid_s,m,ex,ob,gs2[e],tile,smem,y,meta+1,&s_next,kbeg,
part+(size_t)(4*slot-2*hs2)*TOKMAX*256,kscnt+slot,&s_flag,bar0,phases,nw,ssp);
else if(ks)run_unit<1,1>(wbase,inter,rows_s,rid_s,m,ex,ob,gs2[e],tile,smem,y,meta+1,&s_next,kbeg,
part+(size_t)slot*2*TOKMAX*256,kscnt+slot,&s_flag,bar0,phases,nw,ssp);
else run_unit<1,0>(wbase,inter,rows_s,rid_s,m,ex,ob,gs2[e],tile,smem,y,meta+1,&s_next,0,nullptr,nullptr,&s_flag,bar0,phases,nw,ssp);
}else{
run_unit<0,0>(wbase,x,rows_s,rid_s,m,ex,ob,gs13[e],tile,smem,inter,meta+1,&s_next,0,nullptr,nullptr,&s_flag,bar0,phases,nw,ssp);
__syncthreads();
if(tid==0){
__threadfence();
atomicAdd(g1cnt+item,1);
}
}
__syncthreads();
u=s_next;
}
}

__global__ void __launch_bounds__(512)moe_final_kernel(const __nv_bfloat16*y,const float*ssp,const float*tw,
const int*ids,int id_start,__nv_bfloat16*out){
const int t=blockIdx.x,tid=threadIdx.x;
const int col=tid*8;
__shared__ float coef[8];
unsigned live=0;
#pragma unroll
for(int s=0;s<8;++s){
const int e=ids[t*8+s]-id_start;
live|=(e>=0&&e<32)?(1u<<s):0u;
}
const int sl=tid>>4;
const float tws=tid<128?tw[t*8+sl]:0.f;
pdl_wait();
__syncthreads();
if(tid<128){
const bool lv=(live>>sl)&1u;
float v=lv?ssp[(size_t)(t*8+sl)*16+(tid&15)]:0.f;
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
v+=__shfl_xor_sync(0xffffffffu,v,4);
v+=__shfl_xor_sync(0xffffffffu,v,8);
if((tid&15)==0)coef[sl]=lv?tws*rsqrtf(v*(1.f/4096.f)+1e-8f):0.f;
}
__syncthreads();
uint4 yv[8];
#pragma unroll
for(int s=0;s<8;++s)
yv[s]=((live>>s)&1u)?*reinterpret_cast<const uint4*>(y+(size_t)(t*8+s)*4096+col)
:make_uint4(0u,0u,0u,0u);
__syncthreads();
float acc[8];
#pragma unroll
for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
for(int s=0;s<8;++s){
const float c=coef[s];
const __nv_bfloat16*ab=reinterpret_cast<const __nv_bfloat16*>(&yv[s]);
#pragma unroll
for(int i=0;i<8;++i)acc[i]+=c*__bfloat162float(ab[i]);
}
uint4 o;
__nv_bfloat162 b0=__floats2bfloat162_rn(acc[0],acc[1]);
__nv_bfloat162 b1=__floats2bfloat162_rn(acc[2],acc[3]);
__nv_bfloat162 b2=__floats2bfloat162_rn(acc[4],acc[5]);
__nv_bfloat162 b3=__floats2bfloat162_rn(acc[6],acc[7]);
o.x=*reinterpret_cast<uint32_t*>(&b0);
o.y=*reinterpret_cast<uint32_t*>(&b1);
o.z=*reinterpret_cast<uint32_t*>(&b2);
o.w=*reinterpret_cast<uint32_t*>(&b3);
*reinterpret_cast<uint4*>(out+(size_t)t*4096+col)=o;
}

static bool g_attr_set=false;
static int g_num_sms=132;

void moe_large_run(torch::Tensor x,torch::Tensor local_ids,torch::Tensor w13,torch::Tensor gs13,
torch::Tensor w2,torch::Tensor gs2,torch::Tensor routes,torch::Tensor items,
torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor inter,torch::Tensor y,
torch::Tensor part,torch::Tensor kscnt,torch::Tensor tw,torch::Tensor nw,torch::Tensor ssp,
torch::Tensor out,
int64_t id_start,torch::Tensor lid_out,int64_t pdl_final){
auto stream=at::cuda::getCurrentCUDAStream();
const int n=(int)local_ids.numel();
TORCH_CHECK(n <= 4096, "too many routes");
if(!g_attr_set){
cudaFuncSetAttribute(moe_fused_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_BYTES);
int dev;cudaGetDevice(&dev);
cudaDeviceGetAttribute(&g_num_sms,cudaDevAttrMultiProcessorCount,dev);
g_attr_set=true;
}
moe_route_kernel<<<1,1024,0,stream>>>(local_ids.data_ptr<int>(),n,(int)id_start,lid_out.data_ptr<int>(),
routes.data_ptr<int>(),
(int4*)items.data_ptr<int>(),meta.data_ptr<int>(),g1cnt.data_ptr<int>(),
kscnt.data_ptr<int>());
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(g_num_sms*2);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=SMEM_BYTES;
cfg.stream=stream;
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,moe_fused_kernel,(const uint8_t*)w13.data_ptr(),(const float*)gs13.data_ptr<float>(),
(const uint8_t*)w2.data_ptr(),(const float*)gs2.data_ptr<float>(),
(const __nv_bfloat16*)x.data_ptr(),(__nv_bfloat16*)inter.data_ptr(),
(const int*)routes.data_ptr<int>(),(const int4*)items.data_ptr<int>(),
meta.data_ptr<int>(),g1cnt.data_ptr<int>(),(__nv_bfloat16*)y.data_ptr(),
(float*)part.data_ptr(),kscnt.data_ptr<int>(),(const __nv_bfloat16*)nw.data_ptr(),
(float*)ssp.data_ptr());
(void)pdl_final;
cudaLaunchConfig_t fcfg={};
fcfg.gridDim=dim3((int)x.size(0));
fcfg.blockDim=dim3(512);
fcfg.dynamicSmemBytes=0;
fcfg.stream=stream;
fcfg.attrs=attr;
fcfg.numAttrs=1;
cudaLaunchKernelEx(&fcfg,moe_final_kernel,(const __nv_bfloat16*)y.data_ptr(),(const float*)ssp.data_ptr(),
(const float*)tw.data_ptr<float>(),(const int*)local_ids.data_ptr<int>(),(int)id_start,
(__nv_bfloat16*)out.data_ptr());
}
"""
_MOE_LARGE_CPP=r"""
#include <torch/extension.h>
void moe_large_run(torch::Tensor x,torch::Tensor local_ids,torch::Tensor w13,torch::Tensor gs13,
torch::Tensor w2,torch::Tensor gs2,torch::Tensor routes,torch::Tensor items,
torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor inter,torch::Tensor y,
torch::Tensor part,torch::Tensor kscnt,torch::Tensor tw,torch::Tensor nw,torch::Tensor ssp,
torch::Tensor out,
int64_t id_start,torch::Tensor lid_out,int64_t pdl_final);
"""
_MOE_LARGE_EXT=None
def _moe_large_ext(extra_flags=None,verbose=False):
 global _MOE_LARGE_EXT
 if extra_flags is None:
  extra_flags=()
 if _MOE_LARGE_EXT is None:
  from torch.utils.cpp_extension import load_inline
  _MOE_LARGE_EXT=load_inline(name="pl_moe_large_v56_ext_s5clf7e56b3b"+"".join(f.replace("-","_").replace("=","_")for f in extra_flags),cpp_sources=_MOE_LARGE_CPP,cuda_sources=_MOE_LARGE_CUDA,functions=["moe_large_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo",*extra_flags],verbose=verbose)
 return _MOE_LARGE_EXT
_CELL_MAP={0:(2,22),1:(2,23),2:(2,24),3:(1,6),4:(1,7),5:(1,8),6:(0,6),7:(0,7),8:(0,8),9:(2,31),10:(3,7),11:(3,8),12:(1,15),13:(3,15),14:(3,6),15:(0,15),16:(2,6),17:(2,7),18:(2,8),19:(1,22),20:(1,23),21:(1,24),22:(0,22),23:(0,23),24:(0,24),25:(2,15),26:(3,23),27:(3,24),28:(1,31),29:(3,31),30:(3,22),31:(0,31)}
def _pack_words(c):
 a=_torch.zeros(c.shape[:-1],dtype=_torch.int64,device=c.device)
 for e,(g,p)in _CELL_MAP.items():
  n=g+4*(p>=16)
  b={6:0,7:1,8:2,15:3}[p%16]
  a|=((c[...,n]>>b)&1)<<e
 return _torch.where(a>=2**31,a-2**32,a).to(_torch.int32)
def _repack_expert(packed,sf,mode):
 q=packed.shape[0]
 p=packed.view(_torch.uint8)
 e=_torch.stack((p&0xF,p>>4),dim=-1).reshape(q,4096).to(_torch.int32)
 b=(32,2,4,2,4,2)
 if mode==0:
  c=e.view(2,32,8,2,8,*b)
  c=c.permute(1,5,2,0,6,4,9,7,10,8,3)
  s=sf.view(_torch.uint8).view(2,32,8,2,8,32,8)
  s=s.permute(1,5,2,0,4,3,6)
  a=32
 else:
  c=e.view(16,2,8,2,8,*b)
  c=c.permute(0,5,2,1,6,4,9,7,10,8,3)
  s=sf.view(_torch.uint8).view(16,2,8,2,8,32,8)
  s=s.permute(0,5,2,1,4,3,6)
  a=16
 c=c.contiguous().view(a,32,-1,8)
 j=_pack_words(c.to(_torch.int64))
 h=j.view(a,32,-1).contiguous().view(_torch.uint8).view(a,32,-1)
 g=s.contiguous().view(a,32,-1)
 return _torch.cat((h,g),dim=-1).contiguous()
def prepare_experts_large(weights,state):
 c=True
 for j in("w13_sf","w2_sf"):
  b=weights[j].view(_torch.uint8)
  if bool((((b&0x78)==0)|((b&0x7F)==0x7F)|(b>=0x80)).any()):
   c=False
 state["large_ok"]=c
 if not c:
  return state
 ext=_moe_large_ext()
 w13,w2=weights["w13"],weights["w2"]
 a=w13.shape[0]
 g=_torch.empty((a,32,32,18432),dtype=_torch.uint8,device=w13.device)
 h=_torch.empty((a,16,32,18432),dtype=_torch.uint8,device=w13.device)
 for e in range(a):
  g[e]=_repack_expert(w13[e],weights["w13_sf"][e],0)
  h[e]=_repack_expert(w2[e],weights["w2_sf"][e],1)
 state["large"]={"w13":g,"w2":h,"gs13":(weights["w13_gs"].float()*2.0**22).contiguous(),"gs2":(weights["w2_gs"].float()*2.0**22).contiguous(),"items":_torch.zeros((320,4),dtype=_torch.int32,device=w13.device),"meta":_torch.zeros(4,dtype=_torch.int32,device=w13.device),"g1cnt":_torch.zeros(160,dtype=_torch.int32,device=w13.device),"kscnt":_torch.zeros(1024,dtype=_torch.int32,device=w13.device),"ext":ext,}
 _torch.cuda.synchronize()
 return state
def _experts_large_run(x,topk_weights,ids,id_start,state):
 L=state["large"]
 T=x.shape[0]
 n=T*8
 a=x.device
 c=_torch.empty(n,dtype=_torch.int32,device=a)
 j=_torch.empty((T,8),dtype=_torch.int32,device=a)
 g=_torch.empty((n,4096),dtype=_torch.bfloat16,device=a)
 y=_torch.empty((T,8,4096),dtype=_torch.bfloat16,device=a)
 out=_torch.empty((T,4096),dtype=_torch.bfloat16,device=a)
 m=_torch.empty((n,16),dtype=_torch.float32,device=a)
 b=_torch.cuda.get_device_properties(a).multi_processor_count
 h=_torch.empty((KSPLIT_Q*b+KS4_E*b,64,256),dtype=_torch.float32,device=a)
 ids=ids.to(_torch.int32).contiguous()
 q=topk_weights.to(_torch.float32).contiguous()
 nw=state["post_expert_w"].to(_torch.bfloat16).contiguous()
 L["ext"].moe_large_run(x.contiguous(),ids,L["w13"],L["gs13"],L["w2"],L["gs2"],c,L["items"],L["meta"],L["g1cnt"],g,y,h,L["kscnt"],q,nw,m,out,int(id_start),j,1)
 return out
def experts_large(x,topk_weights,local_ids,state):
 return _experts_large_run(x,topk_weights,local_ids,0,state)
from torch.utils.cpp_extension import load_inline as _s1d_load_inline
S1_DENSE_CUDA=r'''
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace s1d{

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint4 ld_w(const bf16*p){
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
return r;
}

__device__ __forceinline__ void cp_async16(void*smem,const void*gmem){
const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(s),"l"(gmem):"memory");
}
__device__ __forceinline__ void cp_async_wait_all(){asm volatile("cp.async.wait_all;":::"memory");}
__device__ __forceinline__ void pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
__device__ __forceinline__ void pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}

__device__ __forceinline__ void mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

template<int NT>
__device__ __forceinline__ void mma_chunk(float(&acc)[NT][4],const uint4*a,const uint4(&xb)[NT][2]){
const uint32_t*ag=reinterpret_cast<const uint32_t*>(a);
const uint32_t*a8=reinterpret_cast<const uint32_t*>(a+2);
#pragma unroll
for(int j=0;j<NT;j++){
const uint32_t*xg=reinterpret_cast<const uint32_t*>(&xb[j][0]);
#pragma unroll
for(int i=0;i<4;i++)
mma(acc[j],ag[2*i],a8[2*i],ag[2*i+1],a8[2*i+1],xg[2*i],xg[2*i+1]);
}
}

__device__ __forceinline__ float4 ld_w4f(const float*p){
float4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
:"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p));
return r;
}

__device__ __forceinline__ void route_tokens(const float*logits,int ldl,int T,const float*bias,int start,
float*rw,int*rids,int*rlocal){
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
for(int tok=warp;tok<T;tok+=(int)(blockDim.x>>5)){
float sc[8];
unsigned key[8];
#pragma unroll
for(int i=0;i<8;i++){
const int e=lane+32*i;
const float l=__ldcg(logits+(size_t)tok*ldl+e);
sc[i]=1.0f/(1.0f+expf(-l*0.1767766952966369f));
const unsigned u=__float_as_uint(sc[i]+bias[e]);
key[i]=(u&0x80000000u)?~u:(u|0x80000000u);
}
float picked=0.f,total=0.f;
int myid=0;
#pragma unroll
for(int k=0;k<8;k++){
unsigned lmax=key[0];
#pragma unroll
for(int i=1;i<8;i++)lmax=max(lmax,key[i]);
const unsigned best=__reduce_max_sync(0xffffffffu,lmax);
int lidx=0x7fffffff;
#pragma unroll
for(int i=7;i>=0;i--)
if(key[i]==best)lidx=lane+32*i;
const int bidx=(int)__reduce_min_sync(0xffffffffu,(unsigned)lidx);
float bs=0.f;
#pragma unroll
for(int i=0;i<8;i++)
if(lane+32*i==bidx){bs=sc[i];key[i]=0u;}
bs=__shfl_sync(0xffffffffu,bs,bidx&31);
total+=bs;
if(lane==k){picked=bs;myid=bidx;}
}
if(lane<8){
rw[tok*8+lane]=picked/(total+1e-15f);
rids[tok*8+lane]=myid;
const int loc=(myid-start+256)%256;
rlocal[tok*8+lane]=loc<32?loc:-1;
}
}
}

struct RouterParams{
const float*X;int ldx;int T;
const float*W;
float*acc;
int*cnt;
float*logits;
const float*bias;const int*start;float*rw;int*rids;int*rlocal;
};

__global__ void __launch_bounds__(256)router_fp32_kernel(const RouterParams p){
constexpr int K=8192,S=16,KSEG=K/S,RPC=32,NRG=256/RPC;
__shared__ __align__(16)float xs[8*KSEG];
__shared__ int s_flag;
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int rg=blockIdx.x/S,s=blockIdx.x-rg*S;
const int row0=rg*RPC+warp*4;
const int T=p.T;
float4 w[4][4];
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int j=0;j<4;j++)
w[r][j]=ld_w4f(p.W+(size_t)(row0+r)*K+s*KSEG+j*128+lane*4);
pdl_wait();
for(int v=threadIdx.x;v<T*(KSEG/4);v+=blockDim.x){
const int t=v/(KSEG/4),c=v-t*(KSEG/4);
cp_async16(xs+t*KSEG+c*4,p.X+(size_t)t*p.ldx+s*KSEG+c*4);
}
cp_async_wait_all();
__syncthreads();
pdl_trigger();
float a[4][8];
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int t=0;t<8;t++)a[r][t]=0.f;
#pragma unroll
for(int t=0;t<8;t++){
if(t<T){
#pragma unroll
for(int j=0;j<4;j++){
const float4 xv=*reinterpret_cast<const float4*>(xs+t*KSEG+j*128+lane*4);
#pragma unroll
for(int r=0;r<4;r++){
a[r][t]=fmaf(w[r][j].x,xv.x,a[r][t]);
a[r][t]=fmaf(w[r][j].y,xv.y,a[r][t]);
a[r][t]=fmaf(w[r][j].z,xv.z,a[r][t]);
a[r][t]=fmaf(w[r][j].w,xv.w,a[r][t]);
}
}
}
}
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int t=0;t<8;t++)
#pragma unroll
for(int off=16;off>0;off>>=1)a[r][t]+=__shfl_xor_sync(0xffffffffu,a[r][t],off);
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int t=0;t<8;t++)
if(lane==r*8+t&&t<T)atomicAdd(p.acc+t*256+row0+r,a[r][t]);
__threadfence();
__syncthreads();
if(threadIdx.x==0){
const int old=atomicAdd(&p.cnt[0],1);
s_flag=(old==(int)gridDim.x-1);
if(s_flag)p.cnt[0]=0;
}
__syncthreads();
if(!s_flag)return;
__threadfence();
route_tokens(p.acc,256,T,p.bias,p.start[0],p.rw,p.rids,p.rlocal);
__syncthreads();
for(int v=threadIdx.x;v<T*256;v+=blockDim.x)__stcg(p.acc+v,0.f);
}

template<int D,int NWP,int NT>
__global__ void __launch_bounds__(NWP*32)gemv_rows_kernel(const bf16*__restrict__ X,int ldx,int T,int K,
const bf16*__restrict__ W,bf16*__restrict__ Y,int ldy,
int N,int zcols){
__shared__ float red[NWP][16][NT*8+1];
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int g=lane>>2,t=lane&3;
const int row=blockIdx.x*16+g;
const int kseg=K/NWP,k0=warp*kseg,nc=kseg/64;
constexpr int GRP=D>=4?D/2:1;
const bf16*r0=W+(size_t)row*K+k0+8*t;
const bf16*r1=r0+(size_t)8*K;
const bf16*xp[NT];
bool xok[NT];
#pragma unroll
for(int j=0;j<NT;j++){
xok[j]=j*8+g<T;
xp[j]=X+(size_t)(xok[j]?j*8+g:0)*ldx+k0+8*t;
}
uint4 wb[D][4];
uint4 xb[D][NT][2];
#pragma unroll
for(int i=0;i<D;i++)
if(i<nc){
wb[i][0]=ld_w(r0+i*64);wb[i][1]=ld_w(r0+i*64+32);
wb[i][2]=ld_w(r1+i*64);wb[i][3]=ld_w(r1+i*64+32);
}
pdl_wait();
#pragma unroll
for(int i=0;i<D;i++)
#pragma unroll
for(int j=0;j<NT;j++){
xb[i][j][0]=make_uint4(0,0,0,0);xb[i][j][1]=make_uint4(0,0,0,0);
if(i<nc&&xok[j]){
xb[i][j][0]=__ldcg(reinterpret_cast<const uint4*>(xp[j]+i*64));
xb[i][j][1]=__ldcg(reinterpret_cast<const uint4*>(xp[j]+i*64+32));
}
}
pdl_trigger();
if(zcols){
const int half=zcols/2,total=T*half;
uint32_t*y32=reinterpret_cast<uint32_t*>(Y);
for(int v=blockIdx.x*blockDim.x+threadIdx.x;v<total;v+=gridDim.x*blockDim.x){
const int tok=v/half,c=v-tok*half;
y32[(size_t)tok*(ldy/2)+N/2+c]=0u;
}
}
float acc[NT][4];
#pragma unroll
for(int j=0;j<NT;j++)acc[j][0]=acc[j][1]=acc[j][2]=acc[j][3]=0.f;
for(int c0=0;c0<nc;c0+=D){
#pragma unroll
for(int i=0;i<D;i++){
if(c0+i<nc)mma_chunk<NT>(acc,&wb[i][0],xb[i]);
if((i%GRP)==GRP-1){
#pragma unroll
for(int k=i-GRP+1;k<=i;k++){
const int cn=c0+k+D;
if(cn<nc){
wb[k][0]=ld_w(r0+cn*64);wb[k][1]=ld_w(r0+cn*64+32);
wb[k][2]=ld_w(r1+cn*64);wb[k][3]=ld_w(r1+cn*64+32);
#pragma unroll
for(int j=0;j<NT;j++)
if(xok[j]){
xb[k][j][0]=__ldcg(reinterpret_cast<const uint4*>(xp[j]+cn*64));
xb[k][j][1]=__ldcg(reinterpret_cast<const uint4*>(xp[j]+cn*64+32));
}
}
}
}
}
}
#pragma unroll
for(int j=0;j<NT;j++){
red[warp][g][j*8+2*t]=acc[j][0];
red[warp][g][j*8+2*t+1]=acc[j][1];
red[warp][g+8][j*8+2*t]=acc[j][2];
red[warp][g+8][j*8+2*t+1]=acc[j][3];
}
__syncthreads();
for(int v=threadIdx.x;v<16*T;v+=NWP*32){
const int tok=v>>4,r=v&15;
float sum=0.f;
#pragma unroll
for(int w=0;w<NWP;w++)sum+=red[w][r][tok];
Y[(size_t)tok*ldy+blockIdx.x*16+r]=__float2bfloat16(sum);
}
}

}

void s1d_gemv_rows(torch::Tensor X,torch::Tensor W,torch::Tensor Y,int64_t D,bool pdl){
using namespace s1d;
const int T=X.size(0),K=X.size(1),N=W.size(0);
TORCH_CHECK(T >= 1 && T <= 8 && W.size(1) == K && K % ((D / 10) * 64) == 0 && N % 16 == 0 && X.stride(1) == 1 && X.stride(0) % 8 == 0);
TORCH_CHECK(Y.size(0) == T && Y.size(1) >= N && (Y.size(1) - N) % 2 == 0 && Y.stride(1) == 1 && Y.stride(0) % 2 == 0 && W.is_contiguous());
const int zcols=Y.size(1)-N;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(N/16);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=pdl?1:0;
cfg.attrs=attr;
cfg.numAttrs=1;
const bf16*xp=reinterpret_cast<const bf16*>(X.data_ptr());
const bf16*wp=reinterpret_cast<const bf16*>(W.data_ptr());
bf16*yp=reinterpret_cast<bf16*>(Y.data_ptr());
const int ldx=X.stride(0),ldy=Y.stride(0);
const int nwp=(int)(D/10),d=(int)(D%10);
cfg.blockDim=dim3(nwp*32);
#define S1R(dd, ww) if (d == dd && nwp == ww) { cudaLaunchKernelEx(&cfg, gemv_rows_kernel<dd, ww, 1>, xp, ldx, T, K, wp, yp, ldy, N, zcols); return; }
S1R(1,16)S1R(1,32)
#undef S1R
TORCH_CHECK(false, "unsupported config");
}

void s1d_router_fp32(torch::Tensor X,torch::Tensor W,torch::Tensor acc,torch::Tensor cnt,torch::Tensor logits,
torch::Tensor bias,torch::Tensor start,torch::Tensor rw,torch::Tensor rids,
torch::Tensor rlocal,bool pdl){
using namespace s1d;
TORCH_CHECK(X.scalar_type() == torch::kFloat32 && W.scalar_type() == torch::kFloat32);
TORCH_CHECK(X.size(0) >= 1 && X.size(0) <= 8 && X.size(1) == 8192 && X.stride(1) == 1 && X.stride(0) % 4 == 0);
TORCH_CHECK(W.size(0) == 256 && W.size(1) == 8192 && W.is_contiguous());
TORCH_CHECK(acc.numel() >= 8 * 256 && cnt.numel() >= 1 && logits.is_contiguous());
RouterParams p;
p.X=X.data_ptr<float>();p.ldx=X.stride(0);p.T=X.size(0);
p.W=W.data_ptr<float>();p.acc=acc.data_ptr<float>();p.cnt=cnt.data_ptr<int>();
p.logits=logits.data_ptr<float>();p.bias=bias.data_ptr<float>();p.start=start.data_ptr<int>();
p.rw=rw.data_ptr<float>();p.rids=rids.data_ptr<int>();p.rlocal=rlocal.data_ptr<int>();
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(128);
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=pdl?1:0;
cfg.attrs=attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,router_fp32_kernel,p);
}
'''
S1_DENSE_CPP=r'''
void s1d_gemv_rows(torch::Tensor X, torch::Tensor W, torch::Tensor Y, int64_t D, bool pdl);
void s1d_router_fp32(torch::Tensor X, torch::Tensor W, torch::Tensor acc, torch::Tensor cnt, torch::Tensor logits,
                     torch::Tensor bias, torch::Tensor start, torch::Tensor rw, torch::Tensor rids,
                     torch::Tensor rlocal, bool pdl);
'''
_s1d_ext=_pb_defer('_s1d_ext',_s1d_load_inline,name="s1dense_v9_d0f4b7",cpp_sources=S1_DENSE_CPP,cuda_sources=S1_DENSE_CUDA,functions=["s1d_router_fp32","s1d_gemv_rows"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","--use_fast_math"],verbose=False)
S1D_PDL_UNPOOL=True
S1D_ROWS_QKV_MAX_TOKENS=8
S1D_ROWS_O_MAX_TOKENS=1
S1D_ROWS_POOL_MAX_TOKENS=8
S1D_ROWS_CFG=161
S1D_PDL_ROWS=True
def _s1d_rows(x,w):
 out=torch.empty((x.shape[0],w.shape[0]),device=x.device,dtype=torch.bfloat16)
 _s1d_ext.s1d_gemv_rows(x,w,out,S1D_ROWS_CFG,S1D_PDL_ROWS)
 return out
def _s1d_gemm(x,w,max_tokens):
 if x.shape[0]<=max_tokens:
  return _s1d_rows(x,w)
 return _gemm(x,w)
def _s1d_pool_route(ffn_input,router_input,data,state):
 s1=state["s1d"]
 tokens=ffn_input.shape[0]
 h=ffn_input.device
 m=torch.empty((tokens,8),device=h,dtype=torch.float32)
 e=torch.empty((tokens,8),device=h,dtype=torch.int32)
 c=torch.empty_like(e)
 g=torch.empty((tokens,N_EXPERTS),device=h,dtype=torch.float32)
 a=torch.cuda.current_stream()
 side_stream=state["side_stream"]
 side_stream.wait_stream(a)
 b=_s1d_gemm(ffn_input,state["dense"]["pooler"],S1D_ROWS_POOL_MAX_TOKENS)
 with torch.cuda.stream(side_stream):
  _s1d_ext.s1d_router_fp32(router_input,state["router"],s1["acc_router"],s1["cnt_router"],g,state["router_bias"],data["local_start"],m,e,c,False)
 a.wait_stream(side_stream)
 if not torch.cuda.is_current_stream_capturing():
  for j in(m,e,c,g,router_input,ffn_input):
   j.record_stream(side_stream)
 return _decode_expert_input_norm(b,state),m,e,c
def _s1d_unpool_sliced(expert_output,state):
 s1=state["s1d"]
 tokens=expert_output.shape[0]
 a=expert_output.device
 out=torch.empty((tokens,HIDDEN),device=a,dtype=torch.bfloat16)
 _s1d_ext.s1d_gemv_rows(expert_output,s1["unpool_slice"],out,321,S1D_PDL_UNPOOL)
 return out
def _s1d_prepare(weights,state):
 a=weights["qkv_gate"].device
 state["s1d"]={"unpool_slice":state["dense"]["unpooler"][:UNPOOL_SLICE].contiguous(),"cnt_router":torch.zeros(1,dtype=torch.int32,device=a),"acc_router":torch.zeros(8*N_EXPERTS,dtype=torch.float32,device=a),}
import torch as _ms_torch
_MS_BIG16=0
_MS_CUDA=r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__

DEV uint4 ldg_w(const uint4*p){
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
return r;
}
DEV void griddep_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
DEV void griddep_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}

DEV uint32_t bmul2(uint32_t a,uint32_t b){
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));
return d;
}
DEV void dq8(uint32_t w,uint32_t s_lo,uint32_t s_hi,uint32_t(&a)[4]){
const uint32_t M=0x81C081C0u;
a[0]=bmul2(w&M,s_lo);
a[1]=bmul2((w<<3)&M,s_hi);
a[2]=bmul2((w<<6)&M,s_lo);
const uint32_t c9=((uint32_t)threadIdx.x>>10)*3u+0x821u;
a[3]=bmul2((((w>>7)&0x00D800D8u)*c9)&M,s_hi);
}
DEV void scales2(uint32_t b16,uint32_t&s_lo,uint32_t&s_hi){
uint32_t h2;
asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }":"=r"(h2):"r"(b16));
__half2 hh=*reinterpret_cast<__half2*>(&h2);
const float k=6.646139978924579e+35f;
float lo=__low2float(hh)*k,hi=__high2float(hh)*k;
__nv_bfloat162 a=__floats2bfloat162_rn(lo,lo),b=__floats2bfloat162_rn(hi,hi);
s_lo=*reinterpret_cast<uint32_t*>(&a);
s_hi=*reinterpret_cast<uint32_t*>(&b);
}
DEV void mma16816(float(&c)[4],const uint32_t(&a)[4],uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

template<int NBMAX,int WARPS,bool G1>
__global__ void __launch_bounds__(WARPS*32,(WARPS==8?2:1))
ms_gemm(const uint4*__restrict__ Wp,const uint4*__restrict__ Sp,const float*__restrict__ gs,
const __nv_bfloat16*act,const int*ids,int npairs,
__nv_bfloat16*inter_out,float*ybuf,float*ss,const __nv_bfloat16*__restrict__ pnw){
constexpr int GPW=64/WARPS;
constexpr int IPE=G1?256:128;
__shared__ int s_cnt[32];
__shared__ int s_list[32][32];
__shared__ int s_act[128];
__shared__ int s_nact;
__shared__ float s_ss[NBMAX*8];
extern __shared__ float4 s_red[];
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int r=lane>>2,q=lane&3;
if(tid<32)s_cnt[tid]=0;
__syncthreads();
if(warp==0){
for(int c0=0;c0<npairs;c0+=32){
const int p=c0+lane;
const int e=(p<npairs)?ids[p]:-1;
const unsigned mm=__match_any_sync(0xffffffffu,e);
const int base=(e>=0)?s_cnt[e]:0;
const int rank=__popc(mm&((1u<<lane)-1u));
if(e>=0)s_list[e][base+rank]=p;
__syncwarp();
if(e>=0&&rank==0)s_cnt[e]=base+__popc(mm);
__syncwarp();
}
}
__syncthreads();
if(warp==0){
const int c=s_cnt[lane];
const int np=(((c+7)>>3)+NBMAX-1)/NBMAX;
int x=np;
#pragma unroll
for(int o=1;o<32;o<<=1){
const int y=__shfl_up_sync(0xffffffffu,x,o);
if(lane>=o)x+=y;
}
for(int k=0;k<np;++k)s_act[x-np+k]=lane|((k*NBMAX)<<8);
if(lane==31)s_nact=x;
}
__syncthreads();
if(G1)griddep_launch();
const int nitems=s_nact*IPE;
bool waited=G1;
for(int it=blockIdx.x;it<nitems;it+=gridDim.x){
const int ent=s_act[it/IPE],item=it-(it/IPE)*IPE;
const int e=ent&0xff,jb=ent>>8;
const int te=s_cnt[e];
const int nb=min(NBMAX,((te+7)>>3)-jb);
const uint4*wp=Wp+((size_t)(e*IPE+item)*64+warp*GPW)*64+lane;
uint4 wr[GPW][2];
#pragma unroll
for(int g=0;g<GPW;++g){
wr[g][0]=ldg_w(wp+g*64);
wr[g][1]=ldg_w(wp+g*64+32);
}
uint4 sr[(GPW+3)/4];
{
const int w8=(WARPS==8)?warp:(warp>>1);
const uint4*sp=Sp+((size_t)(e*IPE+item)*8+w8)*64+lane*2+((WARPS==8)?0:(warp&1));
#pragma unroll
for(int i=0;i<(GPW+3)/4;++i)sr[i]=ldg_w(sp+i);
}
if(!waited){griddep_wait();waited=true;}
const __nv_bfloat16*brow[NBMAX];
#pragma unroll
for(int j=0;j<NBMAX;++j){
int idx=min(8*(jb+j)+r,te-1);
int pr=s_list[e][idx];
brow[j]=act+(size_t)(G1?(pr>>3):pr)*4096+q*16;
}
float acc[2][NBMAX][4];
#pragma unroll
for(int b=0;b<2;++b)
#pragma unroll
for(int j=0;j<NBMAX;++j)
#pragma unroll
for(int i=0;i<4;++i)acc[b][j][i]=0.f;
#pragma unroll
for(int g=0;g<GPW;++g){
const int kg=warp*GPW+g;
uint4 bv[NBMAX][2];
#pragma unroll
for(int j=0;j<NBMAX;++j){
if(j<nb){
const uint4*bp=reinterpret_cast<const uint4*>(brow[j]+kg*64);
bv[j][0]=bp[0];
bv[j][1]=bp[1];
}
}
const uint32_t sw=reinterpret_cast<const uint32_t*>(sr)[g];
uint32_t s0l,s0h,s1l,s1h;
scales2(sw&0xffffu,s0l,s0h);
scales2(sw>>16,s1l,s1h);
#pragma unroll
for(int s=0;s<4;++s){
uint32_t a0[4],a1[4];
const uint32_t w0=reinterpret_cast<const uint32_t*>(&wr[g][0])[s];
const uint32_t w1=reinterpret_cast<const uint32_t*>(&wr[g][1])[s];
dq8(w0,s0l,s0h,a0);
dq8(w1,s1l,s1h,a1);
#pragma unroll
for(int j=0;j<NBMAX;++j){
if(j<nb){
const uint32_t*bw=reinterpret_cast<const uint32_t*>(&bv[j][s>>1]);
const uint32_t b0=bw[(s&1)*2],b1=bw[(s&1)*2+1];
mma16816(acc[0][j],a0,b0,b1);
mma16816(acc[1][j],a1,b0,b1);
}
}
}
}
#pragma unroll
for(int b=0;b<2;++b)
#pragma unroll
for(int j=0;j<NBMAX;++j)
if(j<nb)s_red[((warp*2+b)*NBMAX+j)*32+lane]=make_float4(acc[b][j][0],acc[b][j][1],acc[b][j][2],acc[b][j][3]);
if(!G1&&tid<NBMAX*8)s_ss[tid]=0.f;
__syncthreads();
const float sc=gs[e]*128.0f;
if(warp<2*nb){
const int b=warp/nb,j=warp-(warp/nb)*nb;
float4 v=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int w=0;w<WARPS;++w){
float4 t=s_red[((w*2+b)*NBMAX+j)*32+lane];
v.x+=t.x;v.y+=t.y;v.z+=t.z;v.w+=t.w;
}
const int c0=8*(jb+j)+2*q;
const int cl=8*j+2*q;
if(G1){
const int row=16*item+8*b+r;
float g0=v.x*sc,g1=v.y*sc,u0=v.z*sc,u1=v.w*sc;
float o0=g0/(1.f+__expf(-g0))*u0;
float o1=g1/(1.f+__expf(-g1))*u1;
if(c0<te)inter_out[(size_t)s_list[e][c0]*4096+row]=__float2bfloat16_rn(o0);
if(c0+1<te)inter_out[(size_t)s_list[e][c0+1]*4096+row]=__float2bfloat16_rn(o1);
}else{
const int row=32*item+16*b+r;
const float w0=1.f+__bfloat162float(pnw[row]);
const float w8=1.f+__bfloat162float(pnw[row+8]);
float z0=v.x*sc*w0,z1=v.y*sc*w0,z2=v.z*sc*w8,z3=v.w*sc*w8;
if(c0<te){
float*yp=ybuf+(size_t)s_list[e][c0]*4096;
yp[row]=z0;yp[row+8]=z2;
}
if(c0+1<te){
float*yp=ybuf+(size_t)s_list[e][c0+1]*4096;
yp[row]=z1;yp[row+8]=z3;
}
float p0=z0*z0+z2*z2,p1=z1*z1+z3*z3;
#pragma unroll
for(int o=4;o<32;o<<=1){
p0+=__shfl_xor_sync(0xffffffffu,p0,o);
p1+=__shfl_xor_sync(0xffffffffu,p1,o);
}
if(r==0){atomicAdd(&s_ss[cl],p0);atomicAdd(&s_ss[cl+1],p1);}
}
}
if(!G1){
__syncthreads();
if(tid<8*nb&&8*jb+tid<te)ss[(size_t)s_list[e][8*jb+tid]*128+item]=s_ss[tid];
}
__syncthreads();
}
}

__global__ void __launch_bounds__(256)ms_final(const float*ybuf,const float*ss,const float*tw,
const int*ids,__nv_bfloat16*out){
griddep_wait();
const int t=blockIdx.x,part=blockIdx.y;
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
__shared__ float coef[8];
__shared__ int live[8];
{
const int pair=t*8+warp;
const int e=ids[pair];
float sum=0.f;
if(e>=0){
float4 v=reinterpret_cast<const float4*>(ss+(size_t)pair*128)[lane];
sum=v.x+v.y+v.z+v.w;
}
#pragma unroll
for(int o=16;o>0;o>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,o);
if(lane==0){
live[warp]=e>=0;
coef[warp]=(e>=0)?tw[pair]*rsqrtf(sum*(1.f/4096.f)+1e-8f):0.f;
}
}
__syncthreads();
const int col=part*1024+tid*4;
float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<8;++s){
if(live[s]){
float4 v=*reinterpret_cast<const float4*>(ybuf+(size_t)(t*8+s)*4096+col);
const float c=coef[s];
a.x+=c*v.x;a.y+=c*v.y;a.z+=c*v.z;a.w+=c*v.w;
}
}
__nv_bfloat162 lo=__floats2bfloat162_rn(a.x,a.y),hi=__floats2bfloat162_rn(a.z,a.w);
uint2 o;
o.x=*reinterpret_cast<uint32_t*>(&lo);
o.y=*reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(out+(size_t)t*4096+col)=o;
}

template<typename K,typename...Args>
static void launch(K kern,dim3 grid,dim3 block,size_t smem,bool pdl,Args...args){
cudaLaunchConfig_t cfg={};
cfg.gridDim=grid;
cfg.blockDim=block;
cfg.dynamicSmemBytes=smem;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;
cfg.numAttrs=pdl?1:0;
cudaLaunchKernelEx(&cfg,kern,args...);
}

template<int NBMAX,int WARPS>
static void run_t(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,
torch::Tensor w1,torch::Tensor s1,torch::Tensor g1,
torch::Tensor w2,torch::Tensor s2,torch::Tensor g2,torch::Tensor pnw,
torch::Tensor inter,torch::Tensor ybuf,torch::Tensor ss,torch::Tensor out,
int grid1,int grid2,bool pdl){
const int T=x.size(0);
const int npairs=T*8;
const size_t smem=(size_t)WARPS*2*NBMAX*32*sizeof(float4);
auto k1=ms_gemm<NBMAX,WARPS,true>;
auto k2=ms_gemm<NBMAX,WARPS,false>;
static bool init=false;
if(!init){
cudaFuncSetAttribute(k1,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem);
cudaFuncSetAttribute(k2,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem);
init=true;
}
launch(k1,dim3(grid1),dim3(WARPS*32),smem,false,
(const uint4*)w1.data_ptr(),(const uint4*)s1.data_ptr(),(const float*)g1.data_ptr(),
(const __nv_bfloat16*)x.data_ptr(),(const int*)ids.data_ptr(),npairs,
(__nv_bfloat16*)inter.data_ptr(),(float*)nullptr,(float*)nullptr,(const __nv_bfloat16*)nullptr);
launch(k2,dim3(grid2),dim3(WARPS*32),smem,pdl,
(const uint4*)w2.data_ptr(),(const uint4*)s2.data_ptr(),(const float*)g2.data_ptr(),
(const __nv_bfloat16*)inter.data_ptr(),(const int*)ids.data_ptr(),npairs,
(__nv_bfloat16*)nullptr,(float*)ybuf.data_ptr(),(float*)ss.data_ptr(),(const __nv_bfloat16*)pnw.data_ptr());
launch(ms_final,dim3(T,4),dim3(256),0,pdl,
(const float*)ybuf.data_ptr(),(const float*)ss.data_ptr(),(const float*)tw.data_ptr(),
(const int*)ids.data_ptr(),(__nv_bfloat16*)out.data_ptr());
}

void ms_run(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,
torch::Tensor w1,torch::Tensor s1,torch::Tensor g1,
torch::Tensor w2,torch::Tensor s2,torch::Tensor g2,torch::Tensor pnw,
torch::Tensor inter,torch::Tensor ybuf,torch::Tensor ss,torch::Tensor out,
int64_t grid1,int64_t grid2,int64_t pdl){
const int T=x.size(0);
if(T<=8)
run_t<1,8>(x,ids,tw,w1,s1,g1,w2,s2,g2,pnw,inter,ybuf,ss,out,grid1,grid2,pdl!=0);
else if(T<=16)
run_t<2,8>(x,ids,tw,w1,s1,g1,w2,s2,g2,pnw,inter,ybuf,ss,out,grid1,grid2,pdl!=0);
else if(MS_BIG16)
run_t<4,16>(x,ids,tw,w1,s1,g1,w2,s2,g2,pnw,inter,ybuf,ss,out,grid1,grid2,pdl!=0);
else
run_t<2,8>(x,ids,tw,w1,s1,g1,w2,s2,g2,pnw,inter,ybuf,ss,out,grid1,grid2,pdl!=0);
}
"""
_MS_CPP=r"""
void ms_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
            torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
            torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
            torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
            int64_t grid1, int64_t grid2, int64_t pdl);
"""
_MS_EXT=None
def _ms_ext():
 global _MS_EXT
 if _MS_EXT is None:
  from torch.utils.cpp_extension import load_inline
  _MS_EXT=load_inline(name="s1_moe_small_ext_v9b_ms9_b%d"%_MS_BIG16,cpp_sources=_MS_CPP,cuda_sources=_MS_CUDA,functions=["ms_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo","-DMS_BIG16=%d"%_MS_BIG16],verbose=False)
 return _MS_EXT
def _ms_repack(packed,sf,g1):
 t=_ms_torch
 R=packed.shape[0]
 p=packed.view(t.uint8)
 e=t.stack((p&0xF,p>>4),dim=-1).reshape(R,4096)
 b=(64,4,4,2,2)
 if g1:
  c=e.view(2,256,2,8,*b)
  c=c.permute(1,4,2,3,5,6,7,8,0)
  g=sf.view(t.uint8).view(2,256,2,8,8,8,4)
  g=g.permute(1,4,3,6,5,2,0)
  m=256
 else:
  c=e.view(128,2,2,8,*b)
  c=c.permute(0,4,1,3,5,6,7,8,2)
  g=sf.view(t.uint8).view(128,2,2,8,8,8,4)
  g=g.permute(0,4,3,6,5,1,2)
  m=128
 c=c.contiguous().to(t.int64)
 x={(0,0):(15,8,7,6),(0,1):(31,24,23,22),(1,0):(12,5,4,3),(1,1):(28,21,20,19),(2,0):(9,2,1,0),(2,1):(25,18,17,16),(3,0):(11,10,14,13),(3,1):(27,26,30,29)}
 a=t.zeros(c.shape[:-3],dtype=t.int64,device=c.device)
 for q in range(2):
  for u in range(2):
   for y in range(2):
    v=c[...,q,u,y]
    B,p2,A,z=x[(2*q+y,u)]
    a|=((v>>3)&1)<<B
    a|=((v>>2)&1)<<p2
    a|=((v>>1)&1)<<A
    a|=(v&1)<<z
 a=t.where(a>=2**31,a-2**32,a).to(t.int32)
 return a.contiguous(),g.contiguous().view(-1)
def prepare_experts_small(weights,state):
 t=_ms_torch
 g,c,h,s2s=[],[],[],[]
 for e in range(weights["w13"].shape[0]):
  a,b=_ms_repack(weights["w13"][e],weights["w13_sf"][e],True)
  g.append(a);c.append(b)
  a,b=_ms_repack(weights["w2"][e],weights["w2_sf"][e],False)
  h.append(a);s2s.append(b)
 m=weights["w13"].device
 sm=t.cuda.get_device_properties(m).multi_processor_count
 state["ms"]={"w1":t.stack(g).contiguous(),"s1":t.stack(c).contiguous(),"w2":t.stack(h).contiguous(),"s2":t.stack(s2s).contiguous(),"g1":weights["w13_gs"].float().contiguous(),"g2":weights["w2_gs"].float().contiguous(),"pnw":weights["post_expert_norm"].contiguous(),"sm":sm,}
 del g,c,h,s2s
 _ms_ext()
 t.cuda.synchronize()
def experts_small(x,topk_weights,local_ids,state,pdl=True,ctas=None):
 t=_ms_torch
 ms=state["ms"]
 T=x.shape[0]
 a=x.device
 b=t.empty((T*8,4096),dtype=t.bfloat16,device=a)
 ybuf=t.empty((T*8,4096),dtype=t.float32,device=a)
 h=t.empty((T*8,128),dtype=t.float32,device=a)
 out=t.empty((T,4096),dtype=t.bfloat16,device=a)
 if ctas is None:
  ctas=1 if(T>16 and _MS_BIG16)else 3
 e,g=(ctas,ctas)if isinstance(ctas,int)else ctas
 _ms_ext().ms_run(x.contiguous(),local_ids.contiguous(),topk_weights.float().contiguous(),ms["w1"],ms["s1"],ms["g1"],ms["w2"],ms["s2"],ms["g2"],ms["pnw"],b,ybuf,h,out,ms["sm"]*e,ms["sm"]*g,1 if pdl else 0)
 return out
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2,async_copy
from triton.experimental.gluon.language.nvidia.hopper import tma,mbarrier,fence_async_shared,warpgroup_mma,warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
import triton.language as tl
s2b_red8f=gl.constexpr("""{
red.global.add.v4.f32 [$8], {$16, $17, $18, $19};
red.global.add.v4.f32 [$12], {$20, $21, $22, $23};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
mov.b32 $4, 0;
mov.b32 $5, 0;
mov.b32 $6, 0;
mov.b32 $7, 0;
}""")
s2b_red8f_cons=gl.constexpr("=r,=r,=r,=r,=r,=r,=r,=r,l,l,l,l,l,l,l,l,r,r,r,r,r,r,r,r")
@triton.jit
def s2b_cvt_kernel(X,Y,NUMEL:tl.constexpr,BLOCK:tl.constexpr):
 tl.extra.cuda.gdc_wait()
 tl.extra.cuda.gdc_launch_dependents()
 i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
 tl.store(Y+i,tl.load(X+i,mask=i<NUMEL).to(tl.bfloat16),mask=i<NUMEL)
def s2b_cvt(x):
 if x.dtype==torch.bfloat16:
  return x
 y=torch.empty(x.shape,device=x.device,dtype=torch.bfloat16)
 n=x.numel()
 s2b_cvt_kernel[(triton.cdiv(n,2048),)](x,y,n,2048,num_warps=4,launch_pdl=True)
 return y
@gluon.jit
def s2b_gdc_wait():
 gl.inline_asm_elementwise("griddepcontrol.wait; // $0","=r",[],dtype=gl.int32,is_pure=False,pack=1)
@gluon.jit
def s2b_gdc_launch():
 gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0","=r",[],dtype=gl.int32,is_pure=False,pack=1)
def compress12(w,bk=128):
 bk=int(bk)
 """w: bf16 [N, K] -> lo uint8 [N, K], nb uint8 [N, K//2], base7, exceptions (n, k, bf16 bits)."""
 N,K=w.shape
 b=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 lo=b&0xFF
 s=(b>>15)&1
 g=(b>>8)&0x7F
 e=torch.bincount(g.flatten(),minlength=128)
 j=e.unfold(0,8,1).sum(1)
 base7=int(j.argmax())
 c=g-base7
 a=(c>=0)&(c<=7)
 q=torch.where(a,c|(s<<3),torch.zeros_like(c))
 lo=torch.where(a,lo,torch.zeros_like(lo)).to(torch.uint8)
 h=q.view(N,K//bk,2,bk//2)
 nb=(h[:,:,0,:]|(h[:,:,1,:]<<4)).to(torch.uint8).reshape(N,K//2).contiguous()
 exc=(~a).nonzero()
 v0=torch.tensor([base7<<8],dtype=torch.int16).view(torch.bfloat16).float().item()
 return dict(lo=lo.contiguous(),nb=nb,base7=base7,exc=exc,excw=w[exc[:,0],exc[:,1]],v0=v0,N=N,K=K,bk=bk)
def exc_lists(c,rb,min_emax=16):
 N=c['N'];e=N//rb
 exc,excw=c['exc'],c['excw']
 a=exc[:,0]//rb
 cnt=torch.bincount(a,minlength=e)
 emax=max(min_emax,triton.next_power_of_2(int(cnt.max().item())if len(exc)else 1))
 b=torch.argsort(a,stable=True)
 exc,excw,a=exc[b],excw[b],a[b]
 start=torch.cumsum(cnt,0)-cnt
 g=torch.arange(len(exc),device=exc.device)-start[a]
 ek=torch.zeros(e,emax,dtype=torch.int32,device=exc.device)
 ew=torch.full((e,emax),c['v0'],dtype=torch.bfloat16,device=exc.device)
 ek[a,g]=(((exc[:,0]%rb)<<16)|exc[:,1]).to(torch.int32)
 ew[a,g]=excw
 return ek.contiguous(),ew.contiguous(),emax
def pack_tiles(c,bn):
 N,K,bk=c['N'],c['K'],c['bk']
 h=bk//2
 lo=c['lo'].view(N//bn,bn,K//bk,2,h).permute(0,2,3,1,4)
 nb=c['nb'].view(N//bn,bn,K//bk,1,h).permute(0,2,3,1,4)
 return torch.cat([lo,nb],2).contiguous()
ASM0=gl.constexpr("""{
.reg .b32 t, m, h;
and.b32 t, $3, 0x0F0F0F0F;
and.b32 m, t, 0x08080808;
mad.lo.u32 h, m, 15, t;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
ASM1=gl.constexpr("""{
.reg .b32 t, m, h;
shr.b32 t, $3, 4;
and.b32 t, t, 0x0F0F0F0F;
and.b32 m, t, 0x08080808;
mad.lo.u32 h, m, 15, t;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
def pack_frag64(c,bw):
 P=pack_tiles(c,bw)
 e,b=P.shape[0],P.shape[1]
 nw=bw//16
 return P.view(e,b,3,nw,2,8,2,2,4,2).permute(0,1,2,3,5,8,6,7,4,9).contiguous()
def cx_check_qkv_gate32(run,w,wf,exc_cols):
 n,k=w.shape
 b=w.device
 g=torch.Generator(device=b)
 g.manual_seed(4321)
 for m,e in((32,False),(31,False),(17,False),(32,True)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=min(32,m//2)
  x[:a]=0
  q=exc_cols[torch.arange(a,device=b)%max(1,exc_cols.numel())]if exc_cols.numel()else \
   torch.arange(a,device=b)*37
  u=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x[torch.arange(a,device=b),q]=u
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x).float()
   torch.cuda.synchronize()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   y=c.norm(dim=1).clamp_min(1e-20)
   j=((o-c).norm(dim=1)/y)
   if t>7e-3 or j[a:].max().item()>3e-2 or j[:a].max().item()>5e-4:
    return False
 return True
def cx_check_qkv_gate16(run,w,wf,exc_cols):
 n,k=w.shape
 b=w.device
 g=torch.Generator(device=b)
 g.manual_seed(4321)
 for m,e in((16,False),(15,False),(9,False),(16,True)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=min(32,m//2)
  x[:a]=0
  q=exc_cols[torch.arange(a,device=b)%max(1,exc_cols.numel())]if exc_cols.numel()else \
   torch.arange(a,device=b)*37
  u=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x[torch.arange(a,device=b),q]=u
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x).float()
   torch.cuda.synchronize()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   y=c.norm(dim=1).clamp_min(1e-20)
   j=((o-c).norm(dim=1)/y)
   if t>7e-3 or j[a:].max().item()>3e-2 or j[:a].max().item()>5e-4:
    return False
 return True
cx_rt_red_a_router256=gl.constexpr("""{
.reg .pred p;
setp.ne.b32 p, $12, 0;
@p red.global.add.v4.f32 [$4], {$8, $9, $10, $11};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
cx_rt_red_cons_router256=gl.constexpr("=r,=r,=r,=r,l,l,l,l,r,r,r,r,r,r,r,r")
def cx_r32_check_router32(run,w):
 n,k=w.shape
 a=w.device
 g=torch.Generator(device=a)
 g.manual_seed(1234)
 wd=w.double()
 for m,e in((32,False),(31,False),(17,False),(32,True)):
  x=torch.randn(m,k,generator=g,device=a)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  b=8
  x[:b]=0
  j=torch.arange(b,device=a)*1013+5
  x[torch.arange(b,device=a),j]=(2.0**(torch.arange(b,device=a)%7-3)).to(torch.bfloat16)
  x=x.contiguous()
  c=x.double()@wd.T
  for _ in range(3):
   o=run(x).double()
   torch.cuda.synchronize()
   if not torch.isfinite(o).all():
    return False
   q=((o-c).norm()/c.norm()).item()
   t=(o-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-30)
   if q>2e-5 or t.max().item()>1e-4:
    return False
 return True
def cx_r16_check_router16(run,w):
 n,k=w.shape
 a=w.device
 g=torch.Generator(device=a)
 g.manual_seed(1616)
 wd=w.double()
 for m,e in((16,False),(15,False),(9,False),(16,True),(12,False)):
  x=torch.randn(m,k,generator=g,device=a)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  c=4
  x[:c]=0
  j=torch.arange(c,device=a)*1013+5
  x[torch.arange(c,device=a),j]=(2.0**(torch.arange(c,device=a)%7-3)).to(torch.bfloat16)
  x=x.contiguous()
  b=x.double()@wd.T
  for _ in range(3):
   o=run(x)
   torch.cuda.synchronize()
   if o.shape!=b.shape or o.dtype!=torch.float32:
    return False
   o=o.double()
   if not torch.isfinite(o).all():
    return False
   q=((o-b).norm()/b.norm()).item()
   t=(o-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-30)
   if q>2e-5 or t.max().item()>1e-4:
    return False
 return True
def cx_p_check_pooler256b(run,wf,k):
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(4321)
 for m,e in((256,False),(255,False),(129,False),(256,True)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=16
  x[:a]=0
  q=torch.arange(a,device=b)*37+3
  u=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x[torch.arange(a,device=b),q]=u
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x)
   if o.shape!=c.shape:
    return False
   o=o.float()
   torch.cuda.synchronize()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   y=c.norm(dim=1).clamp_min(1e-20)
   j=(o-c).norm(dim=1)/y
   if t>7e-3 or j[a:].max().item()>3e-2 or j[:a].max().item()>5e-4:
    return False
 return True
@gluon.jit
def cx_ps_dec_pooler16(wl,wn,s,cid:gl.constexpr,h:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,base,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 ca=wl.index(s)._reinterpret(gl.uint8,[256*H*NC,16],flat).slice((2*h*NC+cid)*128,128).load(tl_l)
 cb=wl.index(s)._reinterpret(gl.uint8,[256*H*NC,16],flat).slice(((2*h+1)*NC+cid)*128,128).load(tl_l)
 cn=wn.index(s)._reinterpret(gl.uint8,[128*H*NC,16],flat).slice((h*NC+cid)*128,128).load(tl_l)
 t0=gl.inline_asm_elementwise(ASM0,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 t1=gl.inline_asm_elementwise(ASM1,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 u0=t0.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 u1=t1.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 return gl.convert_layout(gl.join(u0,u1).permute([0,2,1]).reshape([64,64]),la)
def cx_ps_check_pooler16(run,wf,exc_cols,ms):
 k=wf.shape[1]
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(4321)
 for m,e in[(mm,False)for mm in ms]+[(ms[0],True)]:
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[min(3,m-1)]*=100.0
  x=x.to(torch.bfloat16)
  a=m//2
  x[:a]=0
  q=exc_cols[torch.arange(a,device=b)%max(1,exc_cols.numel())]if exc_cols.numel()else \
   torch.arange(a,device=b)*37
  y=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x[torch.arange(a,device=b),q]=y
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x).float()
   torch.cuda.synchronize()
   if o.shape!=c.shape or not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   j=(o-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-20)
   if t>7e-3 or j[a:].max().item()>3e-2 or(a and j[:a].max().item()>5e-4):
    return False
 return True
def cx_o16_check_o16(run,wf,exc_cols,k):
 h=wf.device
 g=torch.Generator(device=h)
 g.manual_seed(1616)
 for m,e in((16,False),(15,False),(9,False),(16,True),(12,False)):
  x=torch.randn(m,k,generator=g,device=h)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=max(1,min(6,m//2))
  x[:a]=0
  c=torch.arange(a,device=h)
  t=exc_cols[c%max(1,exc_cols.numel())]if exc_cols.numel()else c*37
  x[c,t]=(2.0**(c%7-3)).to(torch.bfloat16)
  x=x.contiguous()
  b=x.float()@wf.T
  for _ in range(3):
   o=run(x)
   torch.cuda.synchronize()
   if o.shape!=b.shape or o.dtype!=torch.bfloat16:
    return False
   o=o.float()
   if not torch.isfinite(o).all():
    return False
   u=((o-b).norm()/b.norm()).item()
   q=(o-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)
   if u>7e-3 or q[a:].max().item()>3e-2 or q[:a].max().item()>5e-4:
    return False
 return True
def cx_qb_exc_lists_qkv_gate16c(c,rb,bounds,min_emax=16):
 N,K=c['N'],c['K']
 S=len(bounds)-1
 e=(N//rb)*S
 exc,excw=c['exc'],c['excw']
 g=exc.device
 m=exc[:,1]//64
 j=torch.zeros_like(m)
 for q in range(1,S):
  j+=(m>=bounds[q]).to(m.dtype)
 a=(exc[:,0]//rb)*S+j
 cnt=torch.bincount(a,minlength=e)
 emax=max(min_emax,triton.next_power_of_2(int(cnt.max().item())if len(exc)else 1))
 b=torch.argsort(a,stable=True)
 exc,excw,a=exc[b],excw[b],a[b]
 start=torch.cumsum(cnt,0)-cnt
 h=torch.arange(len(exc),device=g)-start[a]
 ek=torch.zeros(e,emax,dtype=torch.int32,device=g)
 ew=torch.full((e,emax),c['v0'],dtype=torch.bfloat16,device=g)
 if len(exc):
  ek[a,h]=(((exc[:,0]%rb)<<16)|exc[:,1]).to(torch.int32)
  ew[a,h]=excw
 return ek.contiguous(),ew.contiguous(),emax
@gluon.jit
def cx_tq_load_pooler32d(xdesc,ldesc,ndesc,xs,wl,wn,ready,empty,q0,pn,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr):
 NB:gl.constexpr=H*BT*64*2+3*H*NC*2048
 RW:gl.constexpr=16*H*NC+8*H*NC
 rot=(pn*ROT)%NIT
 for it in range(STAGES,NIT):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  q=q0+(it+rot)%NIT
  r=(it*G+gid)*RW
  tma.async_load(ldesc,[r,0],ready.index(s),wl.index(s))
  tma.async_load(ndesc,[r+16*H*NC,0],ready.index(s),wn.index(s))
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(s),xs.index(H*s+h))
@gluon.jit
def cx_p32e_load_pooler32e(xdesc,ldesc,ndesc,xs,wl,wn,ready,empty,q0,pn,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr):
 NB:gl.constexpr=H*BT*64*2+3*H*NC*2048
 RW:gl.constexpr=16*H*NC+8*H*NC
 rot=(pn*ROT)%NIT
 for it in range(STAGES,NIT):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  q=q0+(it+rot)%NIT
  r=(it*G+gid)*RW
  tma.async_load(ldesc,[r,0],ready.index(s),wl.index(s))
  tma.async_load(ndesc,[r+16*H*NC,0],ready.index(s),wn.index(s))
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(s),xs.index(H*s+h))
@gluon.jit
def cx_p32e_step_pooler32e(j,acc,xs,wl,wn,ready,empty,base,cid:gl.constexpr,NC:gl.constexpr,STAGES:gl.constexpr,H:gl.constexpr,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 s=j%STAGES
 mbarrier.wait(ready.index(s),(j//STAGES)&1)
 w0=cx_ps_dec_pooler16(wl,wn,s,cid,0,NC,H,base,tl_l,flat,la)
 w1=cx_ps_dec_pooler16(wl,wn,s,cid,1,NC,H,base,tl_l,flat,la)
 acc=warpgroup_mma(w0,xs.index(H*s).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma(w1,xs.index(H*s+1).permute([1,0]),acc,is_async=True)
 acc,w0,w1=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0,w1])
 mbarrier.arrive(empty.index(s),count=1)
 return acc
@gluon.jit
def s2b_p32e_exc_pooler32e(X,EK,EW,O,CNT,dh,dl,xgs,excb,zb,ready,M,v0,pn,sp,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,EMAX:gl.constexpr,NC:gl.constexpr,MODE:gl.constexpr,RED:gl.constexpr,DOEXC:gl.constexpr,STAGES:gl.constexpr,DLY:gl.constexpr):
 RB:gl.constexpr=64*NC
 TPW1:gl.constexpr=32 if EMAX>=32 else EMAX
 L:gl.constexpr=gl.BlockedLayout([1,1],[32//TPW1,TPW1],[2,1],[1,0])
 TB:gl.constexpr=min(BT,1024//EMAX)
 e=gl.arange(0,EMAX,layout=gl.SliceLayout(0,L))
 if MODE==7:
  gl.static_assert(NC==2)
  gl.static_assert(TB==BT)
  ek0=gl.load(EK+((pn*NC)*S+sp)*EMAX+e)
  ek1=gl.load(EK+((pn*NC+1)*S+sp)*EMAX+e)
  tg=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(1,L)),1)
  xg0=gl.load(X+tg*K+gl.expand_dims(ek0&0xFFFF,0),mask=tg<M,other=0.0)
  xg1=gl.load(X+tg*K+gl.expand_dims(ek1&0xFFFF,0),mask=tg<M,other=0.0)
 if RED==1:
  if sp==0:
   Z:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[2,1],[1,0])
   zc=gl.expand_dims(gl.arange(0,RB,layout=gl.SliceLayout(0,Z)),0)
   zero_o=gl.zeros([4,RB],gl.float32,layout=Z)
   for t0 in gl.static_range(0,BT,4):
    t=gl.expand_dims(t0+gl.arange(0,4,layout=gl.SliceLayout(1,Z)),1)
    gl.store(O+t*N+pn*RB+zc,zero_o)
   gl.barrier()
   gl.atomic_add(CNT+pn,64-NC*S,sem='release')
 if MODE==21:
  zero=gl.zeros([16,EMAX],gl.bfloat16,layout=L)
  for c in gl.static_range(NC):
   eb=(pn*NC+c)*S+sp
   ek=gl.load(EK+eb*EMAX+e)
   ewv=gl.load(EW+eb*EMAX+e)
   real=ewv.to(gl.float32)!=v0
   placeholder=(gl.full([EMAX],-1.0,gl.float32,layout=gl.SliceLayout(0,L))*v0).to(gl.bfloat16)
   dhv=gl.where(real,placeholder,0.0).to(gl.bfloat16)
   dlv=gl.where(real,ewv,0.0).to(gl.bfloat16)
   dhe=gl.expand_dims(dhv,0)
   dle=gl.expand_dims(dlv,0)
   rlx=gl.expand_dims(ek>>16,0)
   for r0 in gl.static_range(0,64,16):
    rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
    hit=rows==rlx
    dh.slice(c*64+r0,16).store(gl.where(hit,dhe,zero))
    dl.slice(c*64+r0,16).store(gl.where(hit,dle,zero))
  kk0=gl.expand_dims(gl.load(EK+((pn*NC)*S+sp)*EMAX+e)&0xFFFF,0)
  kk1=gl.expand_dims(gl.load(EK+((pn*NC+1)*S+sp)*EMAX+e)&0xFFFF,0)
  for ch in gl.static_range(BT//8):
   mbarrier.wait(ready.index((2*ch+1)%STAGES),((2*ch+1)//STAGES)&1)
   t=gl.expand_dims(ch*8+gl.arange(0,8,layout=gl.SliceLayout(1,L)),1)
   xgs.slice(ch*8,8).store(gl.load(X+t*K+kk0,mask=t<M,other=0.0))
   xgs.slice(BT+ch*8,8).store(gl.load(X+t*K+kk1,mask=t<M,other=0.0))
  fence_async_shared()
  gl.barrier()
  mbarrier.arrive(excb,count=1)
 elif DOEXC>=1:
  zero=gl.zeros([16,EMAX],gl.bfloat16,layout=L)
  for c in gl.static_range(NC):
   eb=(pn*NC+c)*S+sp
   ek=gl.load(EK+eb*EMAX+e)
   ewv=gl.load(EW+eb*EMAX+e)
   real=ewv.to(gl.float32)!=v0
   placeholder=(gl.full([EMAX],-1.0,gl.float32,layout=gl.SliceLayout(0,L))*v0).to(gl.bfloat16)
   dhv=gl.where(real,placeholder,0.0).to(gl.bfloat16)
   dlv=gl.where(real,ewv,0.0).to(gl.bfloat16)
   dhe=gl.expand_dims(dhv,0)
   dle=gl.expand_dims(dlv,0)
   rlx=gl.expand_dims(ek>>16,0)
   kk=gl.expand_dims(ek&0xFFFF,0)
   valid=gl.expand_dims(ek>=0,0)
   for r0 in gl.static_range(0,64,16):
    rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
    hit=rows==rlx
    dh.slice(c*64+r0,16).store(gl.where(hit,dhe,zero))
    dl.slice(c*64+r0,16).store(gl.where(hit,dle,zero))
   if DLY>0:
    if c==0:
     mbarrier.wait(ready.index(DLY%STAGES),(DLY//STAGES)&1)
   if MODE==7:
    if c==0:
     xgs.slice(0,BT).store(xg0)
    else:
     xgs.slice(BT,BT).store(xg1)
   else:
    for t0 in gl.static_range(0,BT,TB):
     t=gl.expand_dims(t0+gl.arange(0,TB,layout=gl.SliceLayout(1,L)),1)
     if MODE==5:
      xg=gl.zeros([TB,EMAX],gl.bfloat16,layout=L)
     elif MODE==12:
      xg=gl.load(X+t*K+kk*0,mask=(t<M)&valid,other=0.0)
     elif MODE==13:
      xg=gl.load(X+t*K+(kk&63),mask=(t<M)&valid,other=0.0)
     elif MODE==14:
      xg=gl.load(X+t*K+(kk&1023),mask=(t<M)&valid,other=0.0)
     elif MODE==17:
      xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0,cache_modifier=".cg")
     elif MODE==18:
      xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0,cache_modifier=".cv")
     elif MODE==19:
      xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0,eviction_policy="evict_last")
     else:
      xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0)
     xgs.slice(c*BT+t0,TB).store(xg)
  fence_async_shared()
  gl.barrier()
  mbarrier.arrive(excb,count=1)
 if RED==1:
  A:gl.constexpr=64-NC*S
  cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  while(cv&63)<A:
   cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  gl.barrier()
  mbarrier.arrive(zb,count=1)
def cx_tm16_pack_router16d(hi,lo,S):
 n,k=hi.shape
 b,e=n//64,k//64
 P=torch.stack([hi.view(b,64,e,64).permute(0,2,1,3),lo.view(b,64,e,64).permute(0,2,1,3)],dim=2).contiguous()
 G=b*S
 Q=torch.zeros((4*G,2,64,64),device=hi.device,dtype=torch.bfloat16)
 a,j,h=[],[],[]
 for m in range(S):
  g=(m*e)//S
  nit=((m+1)*e)//S-g
  for q in range(nit):
   for t in range(b):
    a.append(q*G+m*b+t)
    j.append(t)
    h.append(g+q)
 c=hi.device
 Q[torch.tensor(a,device=c)]=P[torch.tensor(j,device=c),torch.tensor(h,device=c)]
 del P
 return Q.contiguous()
def cx_tm32t_pack_router32d(hi,lo,S):
 n,k=hi.shape
 b,e=n//64,k//64
 P=torch.stack([hi.view(b,64,e,64).permute(0,2,1,3),lo.view(b,64,e,64).permute(0,2,1,3)],dim=2).contiguous()
 G=b*S
 Q=torch.zeros((4*G,2,64,64),device=hi.device,dtype=torch.bfloat16)
 a,j,h=[],[],[]
 for m in range(S):
  g=(m*e)//S
  nit=((m+1)*e)//S-g
  for q in range(nit):
   for t in range(b):
    a.append(q*G+m*b+t)
    j.append(t)
    h.append(g+q)
 c=hi.device
 Q[torch.tensor(a,device=c)]=P[torch.tensor(j,device=c),torch.tensor(h,device=c)]
 del P
 return Q.contiguous()
@gluon.jit
def s2b_h2_cons_pooler32f(cid:gl.constexpr,xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,NIT:gl.constexpr,EXI:gl.constexpr,H:gl.constexpr,SC:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 ro=pn*(64*NC)+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,NIT):
  acc=cx_p32e_step_pooler32e(j,acc,xs,wl,wn,ready,empty,base,cid,NC,STAGES,H,tl_l,flat,la)
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dh.slice(64*cid,64),xgs.slice(BT*cid,BT).permute([1,0]),acc)
 acc=warpgroup_mma(dl.slice(64*cid,64),xgs.slice(BT*cid,BT).permute([1,0]),acc)
 if SC==2:
  acc=acc*2.0
 v=gl.convert_layout(acc,rl)
 mbarrier.wait(zb,0)
 addr=OADDR+offs.to(gl.int64)*4
 gl.inline_asm_elementwise(s2b_red8f,s2b_red8f_cons,[addr,v],dtype=gl.int32,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def cx_h2_c0_pooler32f(xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,NIT:gl.constexpr,EXI:gl.constexpr,H:gl.constexpr,SC:gl.constexpr):
 s2b_h2_cons_pooler32f(0,xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)
@gluon.jit
def cx_h2_c1_pooler32f(xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,NIT:gl.constexpr,EXI:gl.constexpr,H:gl.constexpr,SC:gl.constexpr):
 s2b_h2_cons_pooler32f(1,xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)
@gluon.jit
def s2b_k_pooler16(xdesc,ldesc,ndesc,X,EK,EW,O,OADDR,CNT,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr,NC:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,EXI:gl.constexpr,SC:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB2:gl.constexpr=K//(64*H)
 NIT:gl.constexpr=KB2//S
 NT:gl.constexpr=N//(64*NC)
 G:gl.constexpr=NT*S
 gl.static_assert(KB2%S==0)
 gl.static_assert(NIT>=STAGES)
 q0=sp*NIT
 gid=sp*NT+pn
 xs=gl.allocate_shared_memory(gl.bfloat16,[H*STAGES,BT,64],xdesc.layout)
 wl=gl.allocate_shared_memory(gl.uint8,[STAGES,16*H*NC,256],ldesc.layout)
 wn=gl.allocate_shared_memory(gl.uint8,[STAGES,8*H*NC,256],ndesc.layout)
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,EMAX*2),element_bitwidth=16,rank=2)
 dh=gl.allocate_shared_memory(gl.bfloat16,[64*NC,EMAX],d_l)
 dl=gl.allocate_shared_memory(gl.bfloat16,[64*NC,EMAX],d_l)
 xgs=gl.allocate_shared_memory(gl.bfloat16,[BT*NC,EMAX],d_l)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  mbarrier.init(empty.index(i),count=NC)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 fence_async_shared()
 NB:gl.constexpr=H*BT*64*2+3*H*NC*2048
 RW:gl.constexpr=16*H*NC+8*H*NC
 rot=(pn*ROT)%NIT
 s2b_gdc_launch()
 for i in gl.static_range(STAGES):
  r=(i*G+gid)*RW
  mbarrier.expect(ready.index(i),NB)
  tma.async_load(ldesc,[r,0],ready.index(i),wl.index(i))
  tma.async_load(ndesc,[r+16*H*NC,0],ready.index(i),wn.index(i))
 s2b_gdc_wait()
 for i in gl.static_range(STAGES):
  q=q0+(i+rot)%NIT
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(i),xs.index(H*i+h))
 gl.warp_specialize([(cx_h2_c0_pooler32f,(xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)),(cx_h2_c1_pooler32f,(xs,wl,wn,dh,dl,xgs,ready,empty,excb,zb,OADDR,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)),(cx_p32e_load_pooler32e,(xdesc,ldesc,ndesc,xs,wl,wn,ready,empty,q0,pn,gid,G,BT,STAGES,NC,ROT,H,NIT)),(s2b_p32e_exc_pooler32e,(X,EK,EW,O,CNT,dh,dl,xgs,excb,zb,ready,M,v0,pn,sp,N,K,BT,S,EMAX,NC,0,1,1,STAGES,0))],[4,1,2],[REGS,40,XREGS])
def cx_h2_nexc_pooler32f(w):
 b=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 e=(b>>8)&0x7F
 a=torch.bincount(e.flatten(),minlength=128)
 c=int(a.unfold(0,8,1).sum(1).max().item())
 del b,e
 return int(a.sum().item())-c
def cx_p16x_build_pooler16c(w,cfg):
 n,k=w.shape
 h=w.device
 S,NC,H,ST,ROT=cfg['S'],cfg['NC'],cfg['H'],cfg['ST'],cfg['ROT']
 b=k//(64*H)
 assert n%(64*NC)==0 and k%(64*H)==0 and b%S==0 and NC*S<64
 g=n//(64*NC)
 assert g*S<=132
 e=b//S
 assert e>=ST
 G=g*S
 c=compress12(w,64)
 v0,base7=float(c['v0']),int(c['base7'])
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=h)
 x=pack_frag64(c,64)
 A,E=x.shape[0],x.shape[1]
 q=x.view(A//NC,NC,E//H,H,3,2048)
 lo=q[:,:,:,:,:2].permute(0,2,3,4,1,5).reshape(g,b,2*H*NC*2048)
 nb=q[:,:,:,:,2].permute(0,2,3,1,4).reshape(g,b,H*NC*2048)
 del x,q
 B=3*H*NC*2048
 j=torch.cat([lo,nb],2).reshape(g*b,B)
 del lo,nb
 t=torch.arange(g,device=h)[:,None]
 y=torch.arange(b,device=h)[None,:]
 u=y//e
 D=y-u*e
 C=(D-(t*ROT)%e)%e
 I=(C*G+u*g+t).reshape(-1)
 TM=torch.empty(e*G,B,device=h,dtype=torch.uint8)
 TM[I]=j
 del j
 TM=TM.view(-1,256).contiguous()
 a=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 m=[H*((s*b)//S)for s in range(S+1)]
 ek,ew,emax=cx_qb_exc_lists_qkv_gate16c(c,64,m)
 del c
 st=dict(n=n,k=k,TM=TM,cfg=dict(cfg),nit=e,ldesc=TensorDescriptor.from_tensor(TM,[16*H*NC,256],a),ndesc=TensorDescriptor.from_tensor(TM,[8*H*NC,256],a),lhdesc=TensorDescriptor.from_tensor(TM,[16*NC,256],a),nhdesc=TensorDescriptor.from_tensor(TM,[8*NC,256],a),ek=ek,ew=ew,emax=emax,v0=v0,base7=base7,xlay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2),xlay3=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=3),cnt=torch.zeros(g+1,device=h,dtype=torch.int32))
 return st,exc_cols
@gluon.jit
def cx_tm16_load_qkv_gate16f(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 NB:gl.constexpr=BT*64*2+9*2048
 for it in range(STAGES,n_it):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  kb=kb0+it
  r=(it*G+gid)*72
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(s),wbig.index(s))
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(s),wsm.index(s))
  tma.async_copy_global_to_shared(xdesc,[0,kb*64],ready.index(s),xs.index(s))
cx_hp16_CFG_pooler16d=dict(S=4,NC=2,H=2,ST=3,ROT=1,EXI=10,PIPE=0,WREL=0,REGS=200,XREGS=128,KH=1,XP=0,TS=0,WARM=0)
cx_hp16_BT_pooler16d=16
cx_hp16_MS_pooler16d=(16,15,9,12)
def s2b_hp16_run_pooler16d(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 a=cx_hp16_CFG_pooler16d
 out=torch.empty((cx_hp16_BT_pooler16d,n),device=x.device,dtype=torch.float32)
 b=TensorDescriptor.from_tensor(x,[cx_hp16_BT_pooler16d,64],st['xlay'])
 s2b_k_pooler16[(n//(64*a['NC']),a['S'])](b,st['ldesc'],st['ndesc'],x,st['ek'],st['ew'],out,out.data_ptr(),st['cnt'],st['v0'],m,st['base7'],n,k,cx_hp16_BT_pooler16d,a['S'],a['ST'],st['emax'],a['NC'],a['REGS'],a['XREGS'],a['ROT'],a['H'],min(a['EXI'],st['nit']),st['SC'],launch_pdl=True,num_warps=4)
 return out[:m]
def cx_pr_build_pooler32g(w,cfg,nrows=8192):
 w=w[:nrows].contiguous()
 n,k=w.shape
 j=w.device
 NC,RPC,H,S,ROT=cfg['NC'],cfg['RPC'],cfg['H'],cfg['S'],cfg['ROT']
 a=NC*RPC
 assert NC==2 and RPC in(1,2)
 b=k//(64*H)
 assert n%(64*a)==0 and k%(64*H)==0 and b%S==0 and NC*S<64
 g=n//(64*a)
 assert g*S<=132
 e=b//S
 assert e>=cfg['ST']
 G=g*S
 c=compress12(w,64)
 v0,base7=float(c['v0']),int(c['base7'])
 y=pack_frag64(c,64)
 A,I=y.shape[0],y.shape[1]
 t=y.view(A//a,a,I//H,H,3,2048)
 lo=t[:,:,:,:,:2].permute(0,2,3,4,1,5).reshape(g,b,2*H*a*2048)
 nb=t[:,:,:,:,2].permute(0,2,3,1,4).reshape(g,b,H*a*2048)
 del y,t
 B=3*H*a*2048
 h=torch.cat([lo,nb],2).reshape(g*b,B)
 del lo,nb
 u=torch.arange(g,device=j)[:,None]
 z=torch.arange(b,device=j)[None,:]
 x=z//e
 E=z-x*e
 D=(E-(u*ROT)%e)%e
 J=(D*G+x*g+u).reshape(-1)
 TM=torch.empty(e*G,B,device=j,dtype=torch.uint8)
 TM[J]=h
 del h
 TM=TM.view(-1,256).contiguous()
 m=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 q=[H*((s*b)//S)for s in range(S+1)]
 ek,ew,emax=cx_qb_exc_lists_qkv_gate16c(c,64,q)
 del c
 st=dict(n=n,k=k,TM=TM,cfg=dict(cfg),ldesc=TensorDescriptor.from_tensor(TM,[16*H*a,256],m),ndesc=TensorDescriptor.from_tensor(TM,[8*H*a,256],m),ek=ek,ew=ew,emax=emax,v0=v0,base7=base7,exi=min(cfg['EXI'],e),xlay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2),cnt=torch.zeros(g+1,device=j,dtype=torch.int32))
 return st
@gluon.jit
def s2b_pr3_exc_pooler32g(EK,EW,O,CNT,dh,dl,excb,zb,prog,v0,pn,sp,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,KE:gl.constexpr,NC:gl.constexpr,MODE:gl.constexpr,DLY:gl.constexpr):
 RB:gl.constexpr=64*NC
 if DLY==0:
  if S>1:
   if sp==0:
    Z:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[2,1],[1,0])
    zc=gl.expand_dims(gl.arange(0,RB,layout=gl.SliceLayout(0,Z)),0)
    zero_o=gl.zeros([4,RB],gl.float32,layout=Z)
    for t0 in gl.static_range(0,BT,4):
     t=gl.expand_dims(t0+gl.arange(0,4,layout=gl.SliceLayout(1,Z)),1)
     gl.store(O+t*N+pn*RB+zc,zero_o)
    gl.barrier()
    gl.atomic_add(CNT+pn,64-NC*S,sem='release')
 if MODE==0 or MODE==11 or MODE==20:
  TPW1:gl.constexpr=32 if KE>=32 else KE
  L:gl.constexpr=gl.BlockedLayout([1,1],[32//TPW1,TPW1],[2,1],[1,0])
  zero=gl.zeros([16,KE],gl.bfloat16,layout=L)
  e=gl.arange(0,KE,layout=gl.SliceLayout(0,L))
  for c in gl.static_range(NC):
   eb=((pn*S+sp)*NC+c)*KE
   ek=gl.load(EK+eb+e)
   ewv=gl.load(EW+eb+e)
   real=ewv.to(gl.float32)!=v0
   placeholder=(gl.full([KE],-1.0,gl.float32,layout=gl.SliceLayout(0,L))*v0).to(gl.bfloat16)
   dhv=gl.where(real,placeholder,0.0).to(gl.bfloat16)
   dlv=gl.where(real,ewv,0.0).to(gl.bfloat16)
   dhe=gl.expand_dims(dhv,0)
   dle=gl.expand_dims(dlv,0)
   rlx=gl.expand_dims(ek>>16,0)
   for r0 in gl.static_range(0,64,16):
    rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
    hit=rows==rlx
    dh.slice(c*64+r0,16).store(gl.where(hit,dhe,zero))
    dl.slice(c*64+r0,16).store(gl.where(hit,dle,zero))
  fence_async_shared()
  gl.barrier()
  mbarrier.arrive(excb,count=1)
 if DLY>0:
  if S>1:
   if sp==0:
    mbarrier.wait(prog,0)
    Z2:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[2,1],[1,0])
    zc2=gl.expand_dims(gl.arange(0,RB,layout=gl.SliceLayout(0,Z2)),0)
    zero_o2=gl.zeros([4,RB],gl.float32,layout=Z2)
    for t0 in gl.static_range(0,BT,4):
     t2=gl.expand_dims(t0+gl.arange(0,4,layout=gl.SliceLayout(1,Z2)),1)
     gl.store(O+t2*N+pn*RB+zc2,zero_o2)
    gl.barrier()
    gl.atomic_add(CNT+pn,64-NC*S,sem='release')
 if S>1:
  A:gl.constexpr=64-NC*S
  cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  while(cv&63)<A:
   cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  gl.barrier()
  mbarrier.arrive(zb,count=1)
def cx_pr3_build_pooler32g(w,cfg,nrows=8192,sc=1):
 L=dict(cfg);L['RPC']=1;L['EXI']=1
 st=cx_pr_build_pooler32g(w,L,nrows)
 st['SC']=sc
 w=w[:nrows]
 n,k=st['n'],st['k']
 C=w.device
 NC,H,S,ROT=cfg['NC'],cfg['H'],cfg['S'],cfg['ROT']
 V=n//(64*NC)
 U=k//(64*H)
 a=U//S
 c=compress12(w.contiguous(),64)
 exc,excw=c['exc'].cpu(),c['excw'].float().cpu()
 G,P=exc[:,0],exc[:,1]
 X=G//(64*NC)
 cc=(G//64)%NC
 r=G%64
 q=P//(64*H)
 Y=q//a
 jj=q-Y*a
 j=(jj-(X*ROT)%a)%a
 E=(X*S+Y)*NC+cc
 z=V*S*NC
 D=E*a+j
 e=torch.bincount(E,minlength=z)
 h=torch.bincount(D,minlength=z*a)
 x=max(16,triton.next_power_of_2(int(e.max())))
 u=max(4,triton.next_power_of_2(int(h.max())))
 b=torch.argsort(D*65536+P,stable=True)
 g,J=E[b],D[b]
 B=torch.cumsum(e,0)-e
 A=torch.cumsum(h,0)-h
 m=torch.arange(len(exc))-B[g]
 M=torch.arange(len(exc))-A[J]
 ek3=torch.full((z,x),-65536,dtype=torch.int32)
 ew3=torch.full((z,x),c['v0'],dtype=torch.float32)
 ek3[g,m]=(r[b]<<16).to(torch.int32)
 ew3[g,m]=excw[b]
 y=torch.full((z,a,u),255<<8,dtype=torch.int32)
 y[g,j[b],M]=((m<<8)|(P[b]%(64*H))).to(torch.int32)
 for W in range(z):
  I=int(e[W])
  if I==x:
   continue
  g2=y[W].view(-1)
  t=(g2==(255<<8)).nonzero().flatten()[:x-I]
  g2[t]=(torch.arange(I,I+len(t),dtype=torch.int32)<<8)
 R=V*S
 y=y.view(R,NC*a*u).contiguous().to(C)
 O=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=32,rank=2)
 st.update(ek3=ek3.view(-1).contiguous().to(C),ew3=ew3.view(-1).to(torch.bfloat16).contiguous().to(C),gt=y,gdesc=TensorDescriptor.from_tensor(y,[1,NC*a*u],O),cfg=dict(cfg),ke=x,eb=u)
 st['ok3']=NC*a*u<=256 and x<=a*u
 return st
cx_nd_A0_qkv_gate32h=gl.constexpr("""{
.reg .b32 h;
and.b32 h, $3, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
cx_nd_A1_qkv_gate32h=gl.constexpr("""{
.reg .b32 h;
shf.r.wrap.b32 h, $3, $3, 4;
and.b32 h, h, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
@gluon.jit
def cx_nd_dec_qkv_gate32h(wbig,wsm,s,cid:gl.constexpr,base,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 big=wbig.index(s)._reinterpret(gl.uint8,[1024,16],flat)
 ca=big.slice(128*(3*cid),128).load(tl_l)
 cb=big.slice(128*(3*cid+1),128).load(tl_l)
 if cid==2:
  cn=wsm.index(s)._reinterpret(gl.uint8,[128,16],flat).load(tl_l)
 else:
  cn=big.slice(128*(3*cid+2),128).load(tl_l)
 t0=gl.inline_asm_elementwise(cx_nd_A0_qkv_gate32h,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 t1=gl.inline_asm_elementwise(cx_nd_A1_qkv_gate32h,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 u0=t0.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 u1=t1.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 return gl.convert_layout(gl.join(u0,u1).permute([0,2,1]).reshape([64,64]),la)
@gluon.jit
def cx_nd_step_qkv_gate32h(j,acc,xs,wbig,wsm,ready,empty,base,cid:gl.constexpr,STAGES:gl.constexpr,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 s=j%STAGES
 mbarrier.wait(ready.index(s),(j//STAGES)&1)
 w=cx_nd_dec_qkv_gate32h(wbig,wsm,s,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w,xs.index(s).permute([1,0]),acc,is_async=True)
 acc,w=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w])
 mbarrier.arrive(empty.index(s),count=1)
 return acc
def cx_nd_recode_qkv_gate32h(nbp):
 h=nbp.shape
 b=nbp.reshape(-1,4).to(torch.int32)
 c=b&15
 e=b>>4
 j,q=c&7,c>>3
 m,t=e&7,e>>3
 g=torch.roll(t,1,dims=1)
 a=j|(g<<3)|(m<<4)|(q<<7)
 return a.to(torch.uint8).reshape(h)
cx_n_ASM0_qkv_gate16g=gl.constexpr("""{
.reg .b32 t, h;
and.b32 t, $3, 0x87878787;
add.u32 h, t, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
cx_n_ASM1_qkv_gate16g=gl.constexpr("""{
.reg .b32 t, h;
shf.r.wrap.b32 t, $3, $3, 4;
and.b32 t, t, 0x87878787;
add.u32 h, t, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
@gluon.jit
def cx_n_dec_qkv_gate16g(wbig,wsm,s,cid:gl.constexpr,base,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 big=wbig.index(s)._reinterpret(gl.uint8,[1024,16],flat)
 ca=big.slice(128*(3*cid),128).load(tl_l)
 cb=big.slice(128*(3*cid+1),128).load(tl_l)
 if cid==2:
  cn=wsm.index(s)._reinterpret(gl.uint8,[128,16],flat).load(tl_l)
 else:
  cn=big.slice(128*(3*cid+2),128).load(tl_l)
 t0=gl.inline_asm_elementwise(cx_n_ASM0_qkv_gate16g,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 t1=gl.inline_asm_elementwise(cx_n_ASM1_qkv_gate16g,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 u0=t0.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 u1=t1.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 return gl.convert_layout(gl.join(u0,u1).permute([0,2,1]).reshape([64,64]),la)
@gluon.jit
def cx_n_step_qkv_gate16g(j,acc,xs,wbig,wsm,ready,empty,base,cid:gl.constexpr,STAGES:gl.constexpr,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 s=j%STAGES
 mbarrier.wait(ready.index(s),(j//STAGES)&1)
 w=cx_n_dec_qkv_gate16g(wbig,wsm,s,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w,xs.index(s).permute([1,0]),acc,is_async=True)
 acc,w=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w])
 mbarrier.arrive(empty.index(s),count=1)
 return acc
def cx_n_recode_qkv_gate16g(nbp):
 c=nbp.shape
 B=nbp.reshape(-1,4).to(torch.int32)
 a=torch.roll(B,1,dims=1)
 b=(B&7)|(((B>>3)&1)<<7)|(((B>>4)&7)<<4)|(((a>>7)&1)<<3)
 return b.to(torch.uint8).reshape(c)
def cx_o_check_o128b(run,wf,k):
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(2468)
 for m,e in((128,False),(127,False),(65,False),(128,True)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=16
  x[:a]=0
  q=(torch.arange(a,device=b)*61+3)%k
  x[torch.arange(a,device=b),q]=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x).float()
   torch.cuda.synchronize()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   j=(o-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-20)
   if t>5e-3 or j[a:].max().item()>2e-2 or j[:a].max().item()>5e-4:
    return False
 return True
@gluon.jit
def cx_us_cons_unpooler128b(xs,ws,ready,empty,O,pn,tb,N:gl.constexpr,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,128,16])
 acc=gl.zeros([BT,128],gl.float32,layout=acc_l)
 for j in range(KB):
  s=j%STAGES
  mbarrier.wait(ready.index(s),(j//STAGES)&1)
  acc=warpgroup_mma(xs.index(s),ws.index(s).permute([1,0]),acc,is_async=True)
  acc=warpgroup_mma_wait(num_outstanding=1,deps=(acc,))
  if j>0:
   mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 BL:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[4,1],[1,0])
 v=gl.convert_layout(acc.to(gl.bfloat16),BL)
 to=tb*BT+gl.arange(0,BT,layout=gl.SliceLayout(1,BL))
 ro=pn*128+gl.arange(0,128,layout=gl.SliceLayout(0,BL))
 gl.store(O+gl.expand_dims(to,1)*N+gl.expand_dims(ro,0),v)
@gluon.jit
def cx_us_load_unpooler128b(xdesc,wdesc,xs,ws,ready,empty,pn,tb,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 NB:gl.constexpr=BT*64*2+128*64*2
 for it in range(STAGES,KB):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  tma.async_copy_global_to_shared(wdesc,[(pn*KB+it)*128,0],ready.index(s),ws.index(s))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,it*64],ready.index(s),xs.index(s))
def cx_us_check_unpooler128b(run,wf,k):
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(9128)
 for m,e in((128,False),(127,False),(65,False),(128,True),(100,False),(33,False)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=16
  x[:a]=0
  q=(torch.arange(a,device=b)*509+3)%k
  x[torch.arange(a,device=b),q]=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x)
   torch.cuda.synchronize()
   if o.shape!=c.shape or o.dtype!=torch.bfloat16:
    return False
   o=o.float()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   j=(o-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-20)
   if t>7e-3 or j[a:].max().item()>3e-2 or j[:a].max().item()>5e-4:
    return False
 return True
@gluon.jit
def cx_q3_load_qkv_gate32i(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 NB:gl.constexpr=BT*64*2+9*2048
 for it in range(STAGES,n_it):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  kb=kb0+it
  r=(it*G+gid)*72
  tma.async_copy_global_to_shared(xdesc,[0,kb*64],ready.index(s),xs.index(s))
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(s),wbig.index(s))
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(s),wsm.index(s))
cx_r32g_S_router32e=33
cx_r32g_BT_router32e=32
cx_r32g_MOD_router32e=128
@gluon.jit
def s2b_k_router32(X,Q,O,OADDR,CNT,M,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,MOD:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 NT:gl.constexpr=N//64
 G:gl.constexpr=NT*S
 GS:gl.constexpr=G*8192
 KB:gl.constexpr=K//64
 kb0=(sp*KB)//S
 n_it=((sp+1)*KB)//S-kb0
 has4=n_it>3
 lay:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 xs=gl.allocate_shared_memory(gl.bfloat16,[4,BT,64],lay)
 ws=gl.allocate_shared_memory(gl.bfloat16,[512,64],lay)
 cl:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
 rr=gl.expand_dims(gl.arange(0,128,layout=gl.SliceLayout(1,cl)),1)
 cc=gl.expand_dims(gl.arange(0,64,layout=gl.SliceLayout(0,cl)),0)
 woff=rr*64+cc
 wtrue=(rr>=0)&(cc>=0)
 wbase=Q+(sp*NT+pn)*8192
 xr=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(1,cl)),1)
 xoff=xr*K+cc+kb0*64
 xm=(xr<M)&(cc>=0)
 s2b_gdc_launch()
 async_copy.async_copy_global_to_shared(ws.slice(0,128),wbase+woff)
 async_copy.async_copy_global_to_shared(ws.slice(128,128),wbase+GS+woff)
 async_copy.async_copy_global_to_shared(ws.slice(256,128),wbase+2*GS+woff)
 async_copy.async_copy_global_to_shared(ws.slice(384,128),wbase+3*GS+woff,mask=wtrue&has4)
 s2b_gdc_wait()
 async_copy.async_copy_global_to_shared(xs.index(0),X+xoff,mask=xm)
 async_copy.async_copy_global_to_shared(xs.index(1),X+xoff+64,mask=xm)
 async_copy.async_copy_global_to_shared(xs.index(2),X+xoff+128,mask=xm)
 async_copy.async_copy_global_to_shared(xs.index(3),X+xoff+192,mask=xm&has4)
 async_copy.commit_group()
 if sp==0:
  Z:gl.constexpr=gl.BlockedLayout([1,4],[2,16],[4,1],[1,0])
  zc=gl.expand_dims(pn*64+gl.arange(0,64,layout=gl.SliceLayout(0,Z)),0)
  zero_o=gl.zeros([8,64],gl.float32,layout=Z)
  for t0 in gl.static_range(0,BT,8):
   t=gl.expand_dims(t0+gl.arange(0,8,layout=gl.SliceLayout(1,Z)),1)
   gl.store(O+t*N+zc,zero_o,mask=(t<M)&(zc>=0))
  gl.barrier()
  gl.atomic_add(CNT+pn,MOD-S,sem='release')
 ol:gl.constexpr=gl.BlockedLayout([4,1],[16,2],[1,4],[0,1])
 ro=pn*64+gl.arange(0,64,layout=gl.SliceLayout(1,ol))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,ol))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 msk=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 addr=OADDR+offs.to(gl.int64)*4
 mi=msk.to(gl.int32)
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 async_copy.wait_group(0)
 fence_async_shared()
 gl.barrier()
 xt0=xs.index(0).permute([1,0])
 acc=warpgroup_mma(ws.slice(0,64),xt0,acc,is_async=True)
 acc=warpgroup_mma(ws.slice(64,64),xt0,acc,is_async=True)
 async_copy.wait_group(2)
 fence_async_shared()
 gl.barrier()
 xt1=xs.index(1).permute([1,0])
 acc=warpgroup_mma(ws.slice(128,64),xt1,acc,is_async=True)
 acc=warpgroup_mma(ws.slice(192,64),xt1,acc,is_async=True)
 async_copy.wait_group(1)
 fence_async_shared()
 gl.barrier()
 xt2=xs.index(2).permute([1,0])
 acc=warpgroup_mma(ws.slice(256,64),xt2,acc,is_async=True)
 acc=warpgroup_mma(ws.slice(320,64),xt2,acc,is_async=True)
 async_copy.wait_group(0)
 if has4:
  fence_async_shared()
  gl.barrier()
  xt3=xs.index(3).permute([1,0])
  acc=warpgroup_mma(ws.slice(384,64),xt3,acc,is_async=True)
  acc=warpgroup_mma(ws.slice(448,64),xt3,acc,is_async=True)
 A:gl.constexpr=MOD-S
 c=gl.atomic_add(CNT+pn,0,sem='acquire')
 while(c&(MOD-1))<A:
  c=gl.atomic_add(CNT+pn,0,sem='acquire')
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 gl.barrier()
 v=gl.convert_layout(acc,ol)
 gl.inline_asm_elementwise(cx_rt_red_a_router256,cx_rt_red_cons_router256,[addr,v,mi],dtype=gl.int32,is_pure=False,pack=4)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
def cx_r32g_run_router32e(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((m,n),device=x.device,dtype=torch.float32)
 s2b_k_router32[(n//64,cx_r32g_S_router32e)](x,st['Q'],out,out.data_ptr(),st['cnt'],m,n,k,cx_r32g_BT_router32e,cx_r32g_S_router32e,cx_r32g_MOD_router32e,launch_pdl=True,num_warps=4)
 return out
cx_r16x_S_router16e=33
cx_r16x_BT_router16e=16
cx_r16x_MOD_router16e=128
@gluon.jit
def s2b_k_router16(X,Q,O,OADDR,CNT,M:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,MOD:gl.constexpr):
 gl.static_assert(N==256 and K==8192 and BT==16 and S==33 and MOD==128)
 NT:gl.constexpr=4
 KB:gl.constexpr=128
 GS:gl.constexpr=NT*S*8192
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 kb0=(sp*KB)//S
 nit=((sp+1)*KB)//S-kb0
 has4=nit>3
 sl:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 xs=gl.allocate_shared_memory(gl.bfloat16,[4,BT,64],sl)
 ws=gl.allocate_shared_memory(gl.bfloat16,[512,64],sl)
 cp:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
 copy_rows=gl.expand_dims(gl.arange(0,128,layout=gl.SliceLayout(1,cp)),1)
 copy_cols=gl.expand_dims(gl.arange(0,64,layout=gl.SliceLayout(0,cp)),0)
 weight_offsets=copy_rows*64+copy_cols
 weight_base=Q+(sp*NT+pn)*8192
 weight_mask=(copy_rows>=0)&(copy_cols>=0)
 copy_tokens=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(1,cp)),1)
 x_offsets=copy_tokens*K+copy_cols+kb0*64
 x_mask=(copy_tokens<M)&(copy_cols>=0)
 s2b_gdc_launch()
 async_copy.async_copy_global_to_shared(ws.slice(0,128,dim=0),weight_base+weight_offsets)
 async_copy.async_copy_global_to_shared(ws.slice(128,128,dim=0),weight_base+GS+weight_offsets)
 async_copy.async_copy_global_to_shared(ws.slice(256,128,dim=0),weight_base+2*GS+weight_offsets)
 async_copy.async_copy_global_to_shared(ws.slice(384,128,dim=0),weight_base+3*GS+weight_offsets,mask=weight_mask&has4)
 s2b_gdc_wait()
 async_copy.async_copy_global_to_shared(xs.index(0),X+x_offsets,mask=x_mask)
 async_copy.async_copy_global_to_shared(xs.index(1),X+x_offsets+64,mask=x_mask)
 async_copy.async_copy_global_to_shared(xs.index(2),X+x_offsets+128,mask=x_mask)
 async_copy.async_copy_global_to_shared(xs.index(3),X+x_offsets+192,mask=x_mask&has4)
 async_copy.commit_group()
 if sp==0:
  zl:gl.constexpr=gl.BlockedLayout([1,4],[2,16],[4,1],[1,0])
  zero_rows=gl.expand_dims(pn*64+gl.arange(0,64,layout=gl.SliceLayout(0,zl)),0)
  zero_values=gl.zeros([8,64],gl.float32,zl)
  for token_start in gl.static_range(0,BT,8):
   zero_tokens=gl.expand_dims(token_start+gl.arange(0,8,layout=gl.SliceLayout(1,zl)),1)
   gl.store(O+zero_tokens*N+zero_rows,zero_values,mask=zero_tokens<M)
  gl.barrier()
  gl.atomic_add(CNT+pn,MOD-S,sem="release")
 al:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 acc=gl.zeros([64,BT],gl.float32,al)
 async_copy.wait_group(0)
 fence_async_shared()
 gl.barrier()
 xt0=xs.index(0).permute([1,0])
 acc=warpgroup_mma(ws.slice(0,64,dim=0),xt0,acc,is_async=True)
 acc=warpgroup_mma(ws.slice(64,64,dim=0),xt0,acc,is_async=True)
 async_copy.wait_group(2)
 fence_async_shared()
 gl.barrier()
 xt1=xs.index(1).permute([1,0])
 acc=warpgroup_mma(ws.slice(128,64,dim=0),xt1,acc,is_async=True)
 acc=warpgroup_mma(ws.slice(192,64,dim=0),xt1,acc,is_async=True)
 async_copy.wait_group(1)
 fence_async_shared()
 gl.barrier()
 xt2=xs.index(2).permute([1,0])
 acc=warpgroup_mma(ws.slice(256,64,dim=0),xt2,acc,is_async=True)
 acc=warpgroup_mma(ws.slice(320,64,dim=0),xt2,acc,is_async=True)
 async_copy.wait_group(0)
 if has4:
  fence_async_shared()
  gl.barrier()
  xt3=xs.index(3).permute([1,0])
  acc=warpgroup_mma(ws.slice(384,64,dim=0),xt3,acc,is_async=True)
  acc=warpgroup_mma(ws.slice(448,64,dim=0),xt3,acc,is_async=True)
 epoch=cx_s5_r16finish_acquire(CNT,pn)
 while(epoch&(MOD-1))<MOD-S:
  epoch=cx_s5_r16finish_acquire(CNT,pn)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 ol:gl.constexpr=gl.BlockedLayout([4,1],[16,2],[1,4],[0,1])
 out_rows=gl.expand_dims(pn*64+gl.arange(0,64,layout=gl.SliceLayout(1,ol)),1)
 out_tokens=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(0,ol)),0)
 offsets=out_tokens*N+out_rows
 values=gl.convert_layout(acc,ol)
 addresses=OADDR+offsets.to(gl.int64)*4
 masks=(out_tokens<M)&(out_rows>=0)
 gl.inline_asm_elementwise(cx_rt_red_a_router256,cx_rt_red_cons_router256,[addresses,values,masks.to(gl.int32)],dtype=gl.int32,is_pure=False,pack=4)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem="relaxed")
def cx_r16x_run_router16e(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((m,n),device=x.device,dtype=torch.float32)
 s2b_k_router16[(n//64,cx_r16x_S_router16e)](x,st['Q'],out,out.data_ptr(),st['cnt'],m,n,k,cx_r16x_BT_router16e,cx_r16x_S_router16e,cx_r16x_MOD_router16e,launch_pdl=True,num_warps=4)
 return out
cx_o32t_BT_o32s45a=32
cx_o32t_CH_o32s45a=4
@gluon.jit
def s2b_k_o32(xdesc,xdesc2,wdesc,wdesc2,O,M,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,CH:gl.constexpr):
 s2b_gdc_launch()
 pn=gl.program_id(0)
 KB:gl.constexpr=K//64
 NC:gl.constexpr=KB//CH
 HC:gl.constexpr=CH//2
 xl2:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 ws=gl.allocate_shared_memory(gl.bfloat16,[NC,CH*64,64],wdesc.layout)
 xs=gl.allocate_shared_memory(gl.bfloat16,[NC,CH*BT,64],xl2)
 bars=gl.allocate_shared_memory(gl.int64,[8,1],mbarrier.MBarrierLayout())
 for c in gl.static_range(NC+1):
  mbarrier.init(bars.index(c),count=1)
 fence_async_shared()
 NB:gl.constexpr=CH*64*64*2+CH*BT*64*2
 NBH:gl.constexpr=HC*64*64*2+HC*BT*64*2
 for c in gl.static_range(NC-1):
  cc=(c+pn)%NC
  mbarrier.expect(bars.index(c),NB)
  tma.async_load(wdesc,[(pn*KB+cc*CH)*64,0],bars.index(c),ws.index(c))
  tma.async_load(xdesc,[cc*CH,0,0],bars.index(c),xs.index(c)._reinterpret(gl.bfloat16,[CH,BT,64],xdesc.layout))
 cl:gl.constexpr=NC-1
 ccl=(cl+pn)%NC
 xr3=xs.index(cl)._reinterpret(gl.bfloat16,[CH,BT,64],xdesc.layout)
 wl=ws.index(cl)
 mbarrier.expect(bars.index(cl),NBH)
 tma.async_load(wdesc2,[(pn*KB+ccl*CH)*64,0],bars.index(cl),wl.slice(0,HC*64))
 tma.async_load(xdesc2,[ccl*CH,0,0],bars.index(cl),xr3.slice(0,HC))
 mbarrier.expect(bars.index(cl+1),NBH)
 tma.async_load(wdesc2,[(pn*KB+ccl*CH+HC)*64,0],bars.index(cl+1),wl.slice(HC*64,HC*64))
 tma.async_load(xdesc2,[ccl*CH+HC,0,0],bars.index(cl+1),xr3.slice(HC,HC))
 ol:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 ro=pn*64+gl.arange(0,64,layout=gl.SliceLayout(1,ol))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,ol))
 msk=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 optr=O+gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for c in gl.static_range(NC-1):
  mbarrier.wait(bars.index(c),0)
  for j in gl.static_range(CH):
   acc=warpgroup_mma(ws.index(c).slice(64*j,64),xs.index(c).slice(BT*j,BT).permute([1,0]),acc,is_async=True)
 mbarrier.wait(bars.index(cl),0)
 for j in gl.static_range(HC):
  acc=warpgroup_mma(wl.slice(64*j,64),xs.index(cl).slice(BT*j,BT).permute([1,0]),acc,is_async=True)
 mbarrier.wait(bars.index(cl+1),0)
 for j in gl.static_range(HC,CH):
  acc=warpgroup_mma(wl.slice(64*j,64),xs.index(cl).slice(BT*j,BT).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 v=gl.convert_layout(acc.to(gl.bfloat16),ol)
 gl.store(optr,v,mask=msk)
def cx_o32t_launch_o32s45a(x,st):
 m,k=x.shape
 n=st['n']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 c=x.view(m,k//64,64).permute(1,0,2)
 b=TensorDescriptor.from_tensor(c,[cx_o32t_CH_o32s45a,cx_o32t_BT_o32s45a,64],st['xlay3'])
 a=TensorDescriptor.from_tensor(c,[cx_o32t_CH_o32s45a//2,cx_o32t_BT_o32s45a,64],st['xlay3'])
 s2b_k_o32[(n//64,)](b,a,st['wdesc'],st['wdesc2'],out,m,n,k,cx_o32t_BT_o32s45a,cx_o32t_CH_o32s45a,num_warps=4)
 return out
def cx_o32t_check_o32s45a(st,w):
 k=st['k']
 c=w.device
 g=torch.Generator(device=c)
 g.manual_seed(3237)
 j=w.float()
 for m in(32,31,17,24):
  x=torch.randn(m,k,generator=g,device=c)
  if m==24:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  x[0]=0
  x[0,77]=0.5
  x[1]=0
  x[1,1000]=2.0
  x=x.contiguous()
  a=x.float()@j.T
  for _ in range(2):
   o=cx_o32t_launch_o32s45a(x,st)
   torch.cuda.synchronize()
   if o.shape!=a.shape or not torch.isfinite(o.float()).all():
    return 'shape/finite'
   o=o.float()
   e=((o-a).norm()/a.norm()).item()
   h=(o-a).norm(dim=1)/a.norm(dim=1).clamp_min(1e-20)
   if e>5e-3 or h.max().item()>2e-2:
    return 'error m=%d err=%g row=%g'%(m,e,h.max().item())
   if(o[0]-0.5*j[:,77]).abs().max().item()>1e-3:
    return 'probe0'
   if(o[1]-2.0*j[:,1000]).abs().max().item()>4e-3:
    return 'probe1'
 return None
def cand_prepare_o32s45a(w):
 b=w[:8192].contiguous()
 n,k=b.shape
 g=b.device
 e=b.view(n//64,64,k//64,64).permute(0,2,1,3).contiguous().view(-1,64)
 a=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 st=dict(n=n,k=k,wp=e,wdesc=TensorDescriptor.from_tensor(e,[cx_o32t_CH_o32s45a*64,64],a),wdesc2=TensorDescriptor.from_tensor(e,[cx_o32t_CH_o32s45a//2*64,64],a),xlay3=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=3))
 c=cx_o32t_check_o32s45a(st,b)
 if c is not None:
  raise RuntimeError('cx_o32t: self-check failed: %s'%c)
 for m in range(17,33):
  cx_o32t_launch_o32s45a(torch.zeros((m,k),device=g,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 return st
def cand_run_o32s45a(x,st):
 return cx_o32t_launch_o32s45a(x,st)
import re as cx_re
cx_o8r_ASM0_o8e=gl.constexpr("""{
.reg .b32 h;
and.b32 h, $3, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
cx_o8r_ASM1_o8e=gl.constexpr("""{
.reg .b32 h;
shf.r.wrap.b32 h, $3, $3, 4;
and.b32 h, h, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
@gluon.jit
def cx_o8r_step_o8e(it:gl.constexpr,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT:gl.constexpr,STAGES:gl.constexpr,TILE:gl.constexpr,BN:gl.constexpr,H:gl.constexpr,BK:gl.constexpr,la:gl.constexpr,lb:gl.constexpr,NACC:gl.constexpr):
 async_copy.wait_group(STAGES-2)
 gl.barrier()
 nxt:gl.constexpr=it+STAGES-1
 if nxt<NIT:
  ns:gl.constexpr=nxt%STAGES
  async_copy.async_copy_global_to_shared(sma.index(ns),w_ptrs+nxt*TILE)
  async_copy.async_copy_global_to_shared(smb.index(ns),w_ptrs+nxt*TILE+BN*H)
  async_copy.async_copy_global_to_shared(smn.index(ns),w_ptrs+nxt*TILE+2*BN*H)
  async_copy.async_copy_global_to_shared(smx.index(ns),x_ptrs+nxt*BK,mask=xrow_ok)
 async_copy.commit_group()
 cs:gl.constexpr=it%STAGES
 xv=smx.index(cs)
 ca=sma.index(cs).load(la)
 cb=smb.index(cs).load(la)
 cn=smn.index(cs).load(la)
 xa=xv.slice(0,H,dim=1).permute([1,0]).load(lb)
 xb=xv.slice(H,H,dim=1).permute([1,0]).load(lb)
 tA=gl.inline_asm_elementwise(cx_o8r_ASM0_o8e,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 tB=gl.inline_asm_elementwise(cx_o8r_ASM1_o8e,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 if NACC==4:
  if it%2==0:
   acc0=mma_v2(tA,xa,acc0)
   acc1=mma_v2(tB,xb,acc1)
  else:
   acc2=mma_v2(tA,xa,acc2)
   acc3=mma_v2(tB,xb,acc3)
 else:
  acc0=mma_v2(tA,xa,acc0)
  acc1=mma_v2(tB,xb,acc1)
 return acc0,acc1,acc2,acc3
def cx_o8r_recode_o8e(nbp):
 g=nbp.shape
 q=nbp.contiguous().reshape(-1,4).to(torch.int32)
 b,c=q&15,q>>4
 h,m,j,t=b&7,b>>3,c&7,c>>3
 e=torch.roll(t,1,dims=1)
 a=h|(e<<3)|(j<<4)|(m<<7)
 return a.to(torch.uint8).reshape(g)
def cx_o8r_verify_buffer_o8e(p,w,c,BN):
 N,K=w.shape
 base7=int(c['base7'])
 B,A=p.shape[0],p.shape[1]
 h=p[:,:,0].to(torch.int64)
 j=p[:,:,1].to(torch.int64)
 b=p[:,:,2].contiguous().reshape(-1,4).to(torch.int64)
 a=b[:,0]|(b[:,1]<<8)|(b[:,2]<<16)|(b[:,3]<<24)
 m=((a>>4)|(a<<28))&0xFFFFFFFF
 y=(a&0x87878787)+base7*0x01010101
 z=(m&0x87878787)+base7*0x01010101
 sh=torch.arange(4,device=p.device,dtype=torch.int64)*8
 u=((y[:,None]>>sh[None,:])&0xFF).reshape(h.shape)
 x=((z[:,None]>>sh[None,:])&0xFF).reshape(j.shape)
 q=(u<<8)|h
 t=(x<<8)|j
 e=torch.stack([q,t],2)
 e=e.permute(0,3,1,2,4).reshape(N,K)
 g=w.contiguous().view(torch.int16).to(torch.int64)&0xFFFF
 if len(c['exc']):
  g[c['exc'][:,0],c['exc'][:,1]]=base7<<8
 ok=bool(torch.equal(e,g))
 del e,g,q,t,u,x,h,j,b,a,m,y,z
 return ok
cx_q5_BT_o256s45a=128
cx_q5_ST_o256s45a=6
cx_q5_REGS_o256s45a=192
cx_q5_D_o256s45a=5
cx_q5_PRE_o256s45a=2
@gluon.jit
def cx_q5_cons_o256s45a(cid:gl.constexpr,xs,ws,ready,empty,gate,odesc,pn,tb,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,D:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,128,16])
 acc=gl.zeros([64,128],gl.float32,layout=acc_l)
 if cid==0:
  for j in range(KB-1):
   s=j%STAGES
   mbarrier.wait(ready.index(s),(j//STAGES)&1)
   acc=warpgroup_mma(xs.index(s).slice(0,64),ws.index(s).permute([1,0]),acc,is_async=True)
   acc=warpgroup_mma_wait(num_outstanding=1,deps=(acc,))
   if j>0:
    mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
  mbarrier.wait(ready.index((KB-1)%STAGES),((KB-1)//STAGES)&1)
  acc=warpgroup_mma(xs.index((KB-1)%STAGES).slice(0,64),ws.index((KB-1)%STAGES).permute([1,0]),acc,is_async=True)
  mbarrier.arrive(gate,count=1)
  acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 else:
  for j in range(KB-D):
   s=j%STAGES
   mbarrier.wait(ready.index(s),(j//STAGES)&1)
   acc=warpgroup_mma(xs.index(s).slice(64,64),ws.index(s).permute([1,0]),acc,is_async=True)
   acc=warpgroup_mma_wait(num_outstanding=1,deps=(acc,))
   if j>0:
    mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
  acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
  mbarrier.arrive(empty.index((KB-D-1)%STAGES),count=1)
  mbarrier.wait(gate,0)
  for i in gl.static_range(D):
   mbarrier.wait(ready.index((KB-D+i)%STAGES),((KB-D+i)//STAGES)&1)
   acc=warpgroup_mma(xs.index((KB-D+i)%STAGES).slice(64,64),ws.index((KB-D+i)%STAGES).permute([1,0]),acc,is_async=True)
  acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 v=acc.to(gl.bfloat16)
 v0,v1=gl.split(v.reshape([64,2,64]).permute([0,2,1]))
 st0=xs.index(0).slice(64*cid,64)
 st1=xs.index(1).slice(64*cid,64)
 st0.store(v0)
 fence_async_shared()
 gl.barrier()
 tma.async_copy_shared_to_global(odesc,[tb*BT+64*cid,pn*128],st0)
 st1.store(v1)
 fence_async_shared()
 gl.barrier()
 tma.async_copy_shared_to_global(odesc,[tb*BT+64*cid,pn*128+64],st1)
 tma.store_wait(0)
@gluon.jit
def cx_q5_c0_o256s45a(xs,ws,ready,empty,gate,odesc,pn,tb,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,D:gl.constexpr):
 cx_q5_cons_o256s45a(0,xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)
@gluon.jit
def cx_q5_c1_o256s45a(xs,ws,ready,empty,gate,odesc,pn,tb,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,D:gl.constexpr):
 cx_q5_cons_o256s45a(1,xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)
@gluon.jit
def cx_q5_load_o256s45a(xdesc,wdesc,xs,ws,ready,empty,pn,tb,NT:gl.constexpr,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 NB:gl.constexpr=BT*64*2+128*64*2
 for it in range(STAGES,KB):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  tma.async_copy_global_to_shared(xdesc,[tb*BT,it*64],ready.index(s),xs.index(s))
  tma.async_copy_global_to_shared(wdesc,[(it*NT+pn)*128,0],ready.index(s),ws.index(s))
@gluon.jit
def s2b_k_o256(xdesc,wdesc,odesc,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,REGS:gl.constexpr,D:gl.constexpr,PRE:gl.constexpr):
 s2b_gdc_launch()
 tb=gl.program_id(0)
 pn=gl.program_id(1)
 KB:gl.constexpr=K//64
 NT:gl.constexpr=N//128
 gl.static_assert(KB>=STAGES)
 gl.static_assert(KB-D>STAGES-1)
 gl.static_assert(D<=STAGES)
 gl.static_assert(PRE<=STAGES)
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 gate=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=BT*64*2+128*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  mbarrier.expect(ready.index(i),NB)
  tma.async_copy_global_to_shared(wdesc,[(i*NT+pn)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=2)
 mbarrier.init(gate,count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  mbarrier.expect(ready.index(i),NB)
  tma.async_copy_global_to_shared(wdesc,[(i*NT+pn)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 gl.warp_specialize([(cx_q5_c0_o256s45a,(xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)),(cx_q5_c1_o256s45a,(xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)),(cx_q5_load_o256s45a,(xdesc,wdesc,xs,ws,ready,empty,pn,tb,NT,KB,BT,STAGES))],[4,1],[REGS,40])
def cx_q5_run_o256s45a(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 b=TensorDescriptor.from_tensor(x,[cx_q5_BT_o256s45a,64],st['lay'])
 a=TensorDescriptor.from_tensor(out,[64,64],st['lay'])
 c=triton.cdiv(m,cx_q5_BT_o256s45a)
 s2b_k_o256[(c,n//128)](b,st['wdesc'],a,n,k,cx_q5_BT_o256s45a,cx_q5_ST_o256s45a,cx_q5_REGS_o256s45a,cx_q5_D_o256s45a,cx_q5_PRE_o256s45a,num_warps=4)
 return out
def cand_prepare_o256s45a(w):
 w=w[:8192].contiguous()
 n,k=w.shape
 c=w.device
 if not(n%128==0 and k%64==0 and k//64-cx_q5_D_o256s45a>cx_q5_ST_o256s45a-1):
  raise RuntimeError('cx_q5: unsupported shape %s'%(tuple(w.shape),))
 lay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 B,A=n//128,k//64
 wt=w.view(B,128,A,64).permute(2,0,1,3).contiguous().view(-1,64)
 st=dict(n=n,k=k,wt=wt,lay=lay,wdesc=TensorDescriptor.from_tensor(wt,[128,64],lay))
 q=w.float()
 g=torch.Generator(device=c)
 g.manual_seed(7173)
 for m,b in((256,False),(255,False),(129,False),(256,True)):
  x=torch.randn(m,k,generator=g,device=c)
  if b:
   x[:,::97]*=40.0
   x[5]*=100.0
  x=x.to(torch.bfloat16)
  x[3]=0
  x[3,7]=0.5
  x=x.contiguous()
  a=x.float()@q.T
  for _ in range(2):
   y=cx_q5_run_o256s45a(x,st)
   torch.cuda.synchronize()
   t=y.float()
   if not torch.isfinite(t).all():
    raise RuntimeError(f'cx_q5 non-finite output at m={m}')
   u=((t-a).norm()/a.norm()).item()
   if not(u<5e-3):
    raise RuntimeError(f'cx_q5 rel-L2 {u} at m={m}')
   h=((t-a).norm(dim=1)/a.norm(dim=1).clamp_min(1e-12)).max().item()
   if not(h<2e-2):
    raise RuntimeError(f'cx_q5 per-row err {h} at m={m}')
   e=(t[3]-0.5*q[:,7]).abs().max().item()
   if not(e<=1e-3*max(1.0,q[:,7].abs().max().item())):
    raise RuntimeError(f'cx_q5 probe err {e} at m={m}')
 del q
 for m in(256,255,129,200,160,256):
  cx_q5_run_o256s45a(torch.zeros((m,k),device=c,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 st['path']='cx_q5_staged_d5'
 return st
def cand_run_o256s45a(x,st):
 return cx_q5_run_o256s45a(x,st)
cx_ps_BT_qkv_gate32j=32
cx_ps_RB_qkv_gate32j=192
cx_ps_S_qkv_gate32j=11
cx_ps_STAGES_qkv_gate32j=3
cx_ps_REGS_qkv_gate32j=152
cx_ps_XREGS_qkv_gate32j=88
cx_ps_TAIL_qkv_gate32j=2
cx_ps_info_qkv_gate32j={}
@gluon.jit
def s2b_k_qkv32(xdesc,bdesc,sdesc,X,EK,EW,O,OADDR,CNT,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,TAIL:gl.constexpr):
 s2b_gdc_launch()
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB:gl.constexpr=K//64
 NT:gl.constexpr=N//192
 G:gl.constexpr=NT*S
 kb0=(sp*KB)//S
 n_it=((sp+1)*KB)//S-kb0
 gid=sp*NT+pn
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 wbig=gl.allocate_shared_memory(gl.uint8,[STAGES,64,256],bdesc.layout)
 wsm=gl.allocate_shared_memory(gl.uint8,[STAGES,8,256],sdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 E2:gl.constexpr=2*EMAX
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,EMAX*2),element_bitwidth=16,rank=2)
 dc0=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc1=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc2=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 xgs=gl.allocate_shared_memory(gl.bfloat16,[BT,E2],d_l)
 NB:gl.constexpr=BT*64*2+9*2048
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  fence_async_shared()
  ok=i<n_it
  kb=kb0+i
  r=(i*G+gid)*72
  mbarrier.expect(ready.index(i),NB,pred=ok)
  tma.async_copy_global_to_shared(xdesc,[0,kb*64],ready.index(i),xs.index(i),pred=ok)
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(i),wbig.index(i),pred=ok)
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(i),wsm.index(i),pred=ok)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=3)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 fence_async_shared()
 gl.warp_specialize([(cx_nd_c0_qkv_gate32h_s5qfix_b,(xs,wbig,wsm,dc0,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,TAIL,EMAX)),(cx_nd_c1_qkv_gate32h_s5qfix_b,(xs,wbig,wsm,dc1,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,TAIL,EMAX)),(cx_nd_c2_qkv_gate32h_s5qfix_b,(xs,wbig,wsm,dc2,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,TAIL,EMAX)),(cx_q3_load_qkv_gate32i,(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G,BT,STAGES)),(s2b_t_exc_qkv_gate32f_s5qfix_b,(X,EK,EW,O,CNT,dc0,dc1,dc2,xgs,excb,zb,M,v0,pn,sp,N,K,BT,S,EMAX))],[4,4,1,2],[REGS,REGS,40,XREGS])
def s2b_ps_run_qkv_gate32j(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((cx_ps_BT_qkv_gate32j,n),device=x.device,dtype=torch.float16)
 a=TensorDescriptor.from_tensor(x,[cx_ps_BT_qkv_gate32j,64],st['xlay'])
 s2b_k_qkv32[(n//cx_ps_RB_qkv_gate32j,cx_ps_S_qkv_gate32j)](a,st['bdesc'],st['sdesc'],x,st['ek'],st['ew'],out,out.data_ptr(),st['cnt'],st['v0'],m,st['base7'],n,k,cx_ps_BT_qkv_gate32j,cx_ps_S_qkv_gate32j,cx_ps_STAGES_qkv_gate32j,st['emax'],cx_ps_REGS_qkv_gate32j,cx_ps_XREGS_qkv_gate32j,cx_ps_TAIL_qkv_gate32j,num_warps=4)
 return s2b_cvt(out[:m])
def cand_prepare_qkv_gate32j(w):
 w=w[:2304].contiguous()
 n,k=w.shape
 b=w.device
 S=cx_ps_S_qkv_gate32j
 A=k//64
 assert n%cx_ps_RB_qkv_gate32j==0 and k%64==0 and 3*S<64,"shape constraints"
 u=n//cx_ps_RB_qkv_gate32j
 G=u*S
 assert G<=132,"grid must be co-resident"
 a=[(s*A)//S for s in range(S+1)]
 g=[a[s+1]-a[s]for s in range(S)]
 assert min(g)>cx_ps_TAIL_qkv_gate32j and min(g)>=cx_ps_STAGES_qkv_gate32j
 x=max(g)
 L=w.float()
 c=compress12(w,64)
 assert int(c['base7'])<=120
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=b)
 y=pack_frag64(c,64)
 B,I=y.shape[0],y.shape[1]
 t=y.reshape(B//3,3,I,3,2048).permute(0,2,1,3,4).contiguous()
 del y
 t[:,:,:,2,:]=cx_nd_recode_qkv_gate32h(t[:,:,:,2,:].contiguous())
 t=t.view(u*A,9*2048)
 e=torch.arange(A,device=b)
 h=torch.zeros_like(e)
 for q in range(1,S):
  h+=(e>=a[q]).to(e.dtype)
 O=torch.tensor(a,device=b,dtype=torch.long)[h]
 E=e-O
 C=torch.arange(u,device=b)[:,None]
 J=(E[None,:]*G+h[None,:]*u+C).reshape(-1)
 TM=torch.zeros(x*G,9*2048,device=b,dtype=torch.uint8)
 TM[J]=t
 del t
 TM=TM.view(-1,256).contiguous()
 j=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 ek,ew,emax=cx_qb_exc_lists_qkv_gate16c(c,cx_ps_RB_qkv_gate32j,a)
 assert emax<=128,"too many exceptions per (tile, split)"
 st=dict(n=n,k=k,TM=TM,bdesc=TensorDescriptor.from_tensor(TM,[64,256],j),sdesc=TensorDescriptor.from_tensor(TM,[8,256],j),ek=ek,ew=ew,emax=emax,v0=float(c['v0']),base7=int(c['base7']),xlay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2),cnt=torch.zeros(u+1,device=b,dtype=torch.int32))
 del c
 D=(lambda xx,st=st:s2b_ps_run_qkv_gate32j(xx,st))
 if not cx_check_qkv_gate32(D,w,L,exc_cols):
  raise RuntimeError("s2b_k_qkv32 (early-issue prologue 32:qkv_gate) failed its self-check")
 del L
 cx_ps_info_qkv_gate32j['path']='early_issue'
 for m in(32,31,17,24,20,28,32):
  D(torch.zeros((m,k),device=b,dtype=torch.bfloat16))
 torch.cuda.synchronize()
 return st
def cand_run_qkv_gate32j(x,st):
 return s2b_ps_run_qkv_gate32j(x,st)
cx_q16a_BT_qkv_gate16h=16
cx_q16a_RB_qkv_gate16h=192
cx_q16a_S_qkv_gate16h=11
cx_q16a_STAGES_qkv_gate16h=4
cx_q16a_REGS_qkv_gate16h=152
cx_q16a_XREGS_qkv_gate16h=88
cx_q16a_WARM_qkv_gate16h=(16,15,9,10,11,12,13,14,16)
@gluon.jit
def s2b_k_qkv16(xdesc,bdesc,sdesc,X,EK,EW,O,OADDR,CNT,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr):
 s2b_gdc_launch()
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB:gl.constexpr=K//64
 NT:gl.constexpr=N//192
 G:gl.constexpr=NT*S
 kb0=(sp*KB)//S
 n_it=((sp+1)*KB)//S-kb0
 gid=sp*NT+pn
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 wbig=gl.allocate_shared_memory(gl.uint8,[STAGES,64,256],bdesc.layout)
 wsm=gl.allocate_shared_memory(gl.uint8,[STAGES,8,256],sdesc.layout)
 E2:gl.constexpr=2*EMAX
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,EMAX*2),element_bitwidth=16,rank=2)
 dc0=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc1=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc2=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 xgs=gl.allocate_shared_memory(gl.bfloat16,[BT,E2],d_l)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  mbarrier.init(empty.index(i),count=3)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 fence_async_shared()
 NB:gl.constexpr=BT*64*2+9*2048
 for i in gl.static_range(STAGES):
  ok=i<n_it
  kb=kb0+i
  r=(i*G+gid)*72
  mbarrier.expect(ready.index(i),NB,pred=ok)
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(i),wbig.index(i),pred=ok)
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(i),wsm.index(i),pred=ok)
  tma.async_copy_global_to_shared(xdesc,[0,kb*64],ready.index(i),xs.index(i),pred=ok)
 gl.warp_specialize([(cx_q16a_c0_qkv_gate16h_s5qfix_b,(xs,wbig,wsm,dc0,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)),(cx_q16a_c1_qkv_gate16h_s5qfix_b,(xs,wbig,wsm,dc1,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)),(cx_q16a_c2_qkv_gate16h_s5qfix_b,(xs,wbig,wsm,dc2,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)),(cx_tm16_load_qkv_gate16f,(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G,BT,STAGES)),(s2b_t_exc_qkv_gate32f_s5qfix_b,(X,EK,EW,O,CNT,dc0,dc1,dc2,xgs,excb,zb,M,v0,pn,sp,N,K,BT,S,EMAX))],[4,4,1,2],[REGS,REGS,40,XREGS])
def cx_q16a_exc_lists_qkv_gate16h(c,S,rb,KB):
 N=c['N']
 z=N//rb
 exc,excw=c['exc'],c['excw']
 b=excw.device
 a=z*S
 j=[(s*KB)//S for s in range(S+1)]
 if len(exc)==0:
  ek=torch.full((a,16),-1,dtype=torch.int32,device=b)
  ew=torch.full((a,16),c['v0'],dtype=torch.bfloat16,device=b)
  return ek,ew,16
 exc=exc.to(b)
 x=exc[:,1]//64
 u=torch.zeros_like(x)
 for q in range(1,S):
  u+=(x>=j[q]).to(x.dtype)
 h=(exc[:,0]//rb)*S+u
 cnt=torch.bincount(h,minlength=a)
 emax=max(16,triton.next_power_of_2(int(cnt.max().item())))
 e=torch.argsort(h,stable=True)
 m,y,g=exc[e],excw[e],h[e]
 start=torch.cumsum(cnt,0)-cnt
 t=torch.arange(len(m),device=b)-start[g]
 ek=torch.full((a,emax),-1,dtype=torch.int32,device=b)
 ew=torch.full((a,emax),c['v0'],dtype=torch.bfloat16,device=b)
 ek[g,t]=(((m[:,0]%rb)<<16)|m[:,1]).to(torch.int32)
 ew[g,t]=y.to(torch.bfloat16)
 return ek.contiguous(),ew.contiguous(),emax
def s2b_q16a_run_qkv_gate16h(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((cx_q16a_BT_qkv_gate16h,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[cx_q16a_BT_qkv_gate16h,64],st['xlay'])
 s2b_k_qkv16[(n//cx_q16a_RB_qkv_gate16h,cx_q16a_S_qkv_gate16h)](a,st['bdesc'],st['sdesc'],x,st['ek'],st['ew'],out,out.data_ptr(),st['cnt'],st['v0'],m,st['base7'],n,k,cx_q16a_BT_qkv_gate16h,cx_q16a_S_qkv_gate16h,cx_q16a_STAGES_qkv_gate16h,st['emax'],cx_q16a_REGS_qkv_gate16h,cx_q16a_XREGS_qkv_gate16h,num_warps=4)
 return s2b_cvt(out[:m])
def cand_prepare_qkv_gate16h(w):
 w=w[:2304].contiguous()
 n,k=w.shape
 b=w.device
 S=cx_q16a_S_qkv_gate16h
 x=k//64
 if not(n%cx_q16a_RB_qkv_gate16h==0 and k%64==0 and 3*S<64):
  raise RuntimeError('cx_q16a: unsupported shape')
 u=n//cx_q16a_RB_qkv_gate16h
 G=u*S
 if G>132:
  raise RuntimeError('cx_q16a: grid not co-resident')
 a=[(s*x)//S for s in range(S+1)]
 g=[a[s+1]-a[s]for s in range(S)]
 if not(min(g)>2 and min(g)>=cx_q16a_STAGES_qkv_gate16h):
  raise RuntimeError('cx_q16a: too few k blocks per split')
 y=max(g)
 J=w.float()
 c=compress12(w,64)
 base7=int(c['base7'])
 if base7+7>127:
  raise RuntimeError('cx_q16a: exponent window does not fit the recoded nibble decode')
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=b)
 z=pack_frag64(c,64)
 B,E=z.shape[0],z.shape[1]
 t=z.reshape(B//3,3,E,3,2048).permute(0,2,1,3,4).contiguous()
 del z
 t[:,:,:,2,:]=cx_n_recode_qkv_gate16g(t[:,:,:,2,:].contiguous())
 t=t.view(u*x,9*2048)
 e=torch.arange(x,device=b)
 h=torch.zeros_like(e)
 for q in range(1,S):
  h+=(e>=a[q]).to(e.dtype)
 M=torch.tensor(a,device=b,dtype=torch.long)[h]
 D=e-M
 C=torch.arange(u,device=b)[:,None]
 I=(D[None,:]*G+h[None,:]*u+C).reshape(-1)
 TM=torch.zeros(y*G,9*2048,device=b,dtype=torch.uint8)
 TM[I]=t
 del t
 TM=TM.view(-1,256).contiguous()
 j=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 ek,ew,emax=cx_q16a_exc_lists_qkv_gate16h(c,S,cx_q16a_RB_qkv_gate16h,x)
 if emax>128:
  raise RuntimeError('cx_q16a: too many exceptions per (tile, split): %d'%emax)
 st=dict(n=n,k=k,TM=TM,bdesc=TensorDescriptor.from_tensor(TM,[64,256],j),sdesc=TensorDescriptor.from_tensor(TM,[8,256],j),ek=ek,ew=ew,emax=emax,v0=float(c['v0']),base7=base7,xlay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2),cnt=torch.zeros(u+1,device=b,dtype=torch.int32))
 del c
 if not cx_check_qkv_gate16(lambda xx:s2b_q16a_run_qkv_gate16h(xx,st),w,J,exc_cols):
  raise RuntimeError('cx_q16a: self-check failed (accuracy / probe rows)')
 del J
 for m in cx_q16a_WARM_qkv_gate16h:
  s2b_q16a_run_qkv_gate16h(torch.zeros((m,k),device=b,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 return st
def cand_run_qkv_gate16h(x,st):
 return s2b_q16a_run_qkv_gate16h(x,st)
cx_pf_BT_unpooler128_unpooler128c=64
cx_pf_ST_unpooler128_unpooler128c=8
cx_pf_PRE_unpooler128_unpooler128c=2
@gluon.jit
def s2b_k_unpooler128(xdesc,wdesc,O,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,PRE:gl.constexpr,PFASM:gl.constexpr,USEPF:gl.constexpr):
 s2b_gdc_launch()
 if USEPF:
  pl:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0])
  dmy=gl.inline_asm_elementwise(PFASM,"=r,r",[gl.full([128],0,gl.int32,layout=pl)],dtype=gl.int32,is_pure=False,pack=1)
 tb=gl.program_id(0)
 pn=gl.program_id(1)
 KB:gl.constexpr=K//64
 gl.static_assert(KB>=STAGES)
 gl.static_assert(PRE<=STAGES)
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=BT*64*2+128*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  mbarrier.expect(ready.index(i),NB)
  tma.async_copy_global_to_shared(wdesc,[(pn*KB+i)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  mbarrier.expect(ready.index(i),NB)
  tma.async_copy_global_to_shared(wdesc,[(pn*KB+i)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 gl.warp_specialize([(cx_us_cons_unpooler128b,(xs,ws,ready,empty,O,pn,tb,N,KB,BT,STAGES)),(cx_us_load_unpooler128b,(xdesc,wdesc,xs,ws,ready,empty,pn,tb,KB,BT,STAGES))],[1],[40])
def cx_pf_launch_unpooler128_unpooler128c(x,st,asm,usepf):
 n,k=st['n'],st['k']
 out=torch.empty((2*cx_pf_BT_unpooler128_unpooler128c,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[cx_pf_BT_unpooler128_unpooler128c,64],st['lay'])
 b=s2b_k_unpooler128[(2,n//128)](a,st['wd'],out,n,k,cx_pf_BT_unpooler128_unpooler128c,cx_pf_ST_unpooler128_unpooler128c,cx_pf_PRE_unpooler128_unpooler128c,asm,usepf,num_warps=4)
 return out[:x.shape[0]],b
def cx_pf_asm_forms_unpooler128c(names):
 a,b=names[0],names[1]
 c=("prefetch.param.tensormap ["+a+"];\n" "prefetch.param.tensormap ["+b+"];\n" "mov.b32 $0, $1;")
 e=("{\n.reg .b64 cxpa, cxpb;\n" "mov.b64 cxpa, "+a+";\ncvta.param.u64 cxpa, cxpa;\nprefetch.tensormap [cxpa];\n" "mov.b64 cxpb, "+b+";\ncvta.param.u64 cxpb, cxpb;\nprefetch.tensormap [cxpb];\n" "mov.b32 $0, $1;\n}")
 return[c,e]
def cand_prepare_unpooler128c(w):
 w=w.contiguous()
 n,k=w.shape
 e=w.device
 if not(n%128==0 and k%64==0 and k//64>=cx_pf_ST_unpooler128_unpooler128c):
  raise RuntimeError("cx_pf: unsupported shape %s"%(tuple(w.shape),))
 lay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 h=w.view(n//128,128,k//64,64).permute(0,2,1,3).contiguous().view(-1,64)
 st=dict(n=n,k=k,wp=h,lay=lay,wd=TensorDescriptor.from_tensor(h,[128,64],lay))
 g=w.float()
 _,j=cx_pf_launch_unpooler128_unpooler128c(torch.zeros((128,k),device=e,dtype=torch.bfloat16),st,"",False)
 torch.cuda.synchronize()
 a=(lambda xx:cx_pf_launch_unpooler128_unpooler128c(xx,st,"",False)[0])
 if not cx_us_check_unpooler128b(a,g,k):
  raise RuntimeError("cx_pf: staged-init kernel failed the correctness check")
 run=a
 st['path']='staged'
 ptx=None
 try:
  ptx=j.asm['ptx']
 except Exception:
  ptx=None
 if ptx is not None and 'prefetch.tensormap'not in ptx and 'prefetch.param.tensormap'not in ptx:
  c=cx_re.findall(r'\.param\s+\.align\s+\d+\s+\.b8\s+(\w+)\[128\]',ptx)
  if len(c)>=2:
   for form in cx_pf_asm_forms_unpooler128c(c):
    try:
     b=(lambda xx,f=form:cx_pf_launch_unpooler128_unpooler128c(xx,st,f,True)[0])
     b(torch.zeros((128,k),device=e,dtype=torch.bfloat16))
     torch.cuda.synchronize()
     if cx_us_check_unpooler128b(b,g,k):
      run=b
      st['path']='prefetch'
      st['asm']=form
      break
    except Exception as ex:
     torch.cuda.synchronize()
     st.setdefault('pf_err',[]).append(str(ex)[-300:])
 del g
 st['run']=run
 for m in(128,127,65,96,100,112,128):
  run(torch.zeros((m,k),device=e,dtype=torch.bfloat16))
 torch.cuda.synchronize()
 return st
def cand_run_unpooler128c(x,st):
 return st['run'](x)
cx_rp_A0_pooler32h=gl.constexpr("""{
.reg .b32 h;
and.b32 h, $3, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
cx_rp_A1_pooler32h=gl.constexpr("""{
.reg .b32 h;
shf.r.wrap.b32 h, $3, $3, 4;
and.b32 h, h, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
def cx_rp_recode_pooler32h(nbp):
 h=nbp.shape
 b=nbp.reshape(-1,4).to(torch.int32)
 c=b&15
 e=b>>4
 j,q=c&7,c>>3
 m,t=e&7,e>>3
 g=torch.roll(t,1,dims=1)
 a=j|(g<<3)|(m<<4)|(q<<7)
 return a.to(torch.uint8).reshape(h)
def cx_rp_verify_pooler32h(old,new,base7):
 o=old.reshape(-1,4).to(torch.int64)
 nw=new.reshape(-1,4).to(torch.int64)
 b=o&15
 c=(o>>4)&15
 g=(b&8)*15+b+base7
 h=(c&8)*15+c+base7
 del b,c
 a=nw[:,0]|(nw[:,1]<<8)|(nw[:,2]<<16)|(nw[:,3]<<24)
 j=((a>>4)|(a<<28))&0xFFFFFFFF
 m=(a&0x87878787)+base7*0x01010101
 q=(j&0x87878787)+base7*0x01010101
 sh=torch.arange(4,device=o.device,dtype=torch.int64)*8
 t=(m[:,None]>>sh[None,:])&0xFF
 e=(q[:,None]>>sh[None,:])&0xFF
 ok=bool(torch.equal(g,t))and bool(torch.equal(h,e))
 ok=ok and int(g.max())<=255 and int(h.max())<=255
 return ok
s3c_B0=gl.constexpr("{.reg .b32 h;lop3.b32 h,$3,0x87878787,$4,0xEA;prmt.b32 $0,$2,h,0x5140;prmt.b32 $1,$2,h,0x7362;}")
s3c_B1=gl.constexpr("{.reg .b32 h;shf.r.wrap.b32 h,$3,$3,4;lop3.b32 h,h,0x87878787,$4,0xEA;prmt.b32 $0,$2,h,0x5140;prmt.b32 $1,$2,h,0x7362;}")
@gluon.jit
def cx_rp_dec_pooler32h(wl,wn,s,cid:gl.constexpr,h:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,base,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr,L:gl.constexpr=0):
 ca=wl.index(s)._reinterpret(gl.uint8,[256*H*NC,16],flat).slice((2*h*NC+cid)*128,128).load(tl_l)
 cb=wl.index(s)._reinterpret(gl.uint8,[256*H*NC,16],flat).slice(((2*h+1)*NC+cid)*128,128).load(tl_l)
 cn=wn.index(s)._reinterpret(gl.uint8,[128*H*NC,16],flat).slice((h*NC+cid)*128,128).load(tl_l)
 t0=gl.inline_asm_elementwise(s3c_B0 if L else cx_rp_A0_pooler32h,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 t1=gl.inline_asm_elementwise(s3c_B1 if L else cx_rp_A1_pooler32h,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 u0=t0.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 u1=t1.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 return gl.convert_layout(gl.join(u0,u1).permute([0,2,1]).reshape([64,64]),la)
cx_pz_CFG_pooler32s45a=dict(NC=2,S=4,H=2,ST=3,SA=4,ROT=3,REGS=200,XREGS=128,DLY=4)
cx_pz_BT_pooler32s45a=32
cx_pz_MS_pooler32s45a=(32,31,17,24)
cx_pz_WARM_pooler32s45a=(32,31,17,24,20,28,30,18,32)
cx_pz_keep_pooler32s45a=gl.constexpr("mov.b32 $0, $1;")
@gluon.jit
def s2b_pz_cons_pooler32s45a(cid:gl.constexpr,xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 gl.static_assert(H==2)
 gl.static_assert(S>1)
 NCT:gl.constexpr=NC
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 G1:gl.constexpr=gl.BlockedLayout([EB*BT//128],[32],[4],[0])
 f1:gl.constexpr=gl.SwizzledSharedLayout(vec=1,per_phase=1,max_phase=1,order=[0])
 RBY:gl.constexpr=KE*2
 PPH:gl.constexpr=max(1,128//RBY)
 MPH:gl.constexpr=min(128,RBY)//16
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 c0:gl.constexpr=cid
 ro=pn*(64*NCT)+64*c0+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*4
 cptr=CNT+pn
 ii=gl.arange(0,EB*BT,layout=G1)
 ie=ii//BT
 it_=ii%BT
 xrow=BT*c0+it_
 xflat=xs._reinterpret(gl.bfloat16,[H*SA*BT*64],f1)
 kflat=ksm._reinterpret(gl.int32,[NC*NIT*EB],f1)
 gflat=xgk._reinterpret(gl.bfloat16,[2*BT*NC*KE],f1)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,NIT-1):
  s=j%STAGES
  mbarrier.wait(ready.index(s),(j//STAGES)&1)
  g=kflat.gather((c0*NIT+j)*EB+ie,0)
  kl=g&255
  ts=g>>8
  idx=((s*H+(kl>>6))*BT+it_)*64+((((kl&63)>>3)^(it_&7))<<3)+(kl&7)
  xv=xflat.gather(idx,0)
  dst=xrow*KE+((((ts>>3)^((xrow//PPH)%MPH)))<<3)+(ts&7)
  dst=gl.where(ts<KE,dst,BT*NC*KE+ii)
  w0=cx_rp_dec_pooler32h(wl,wn,s,c0,0,NCT,2,base,tl_l,flat,la)
  w1=cx_rp_dec_pooler32h(wl,wn,s,c0,1,NCT,2,base,tl_l,flat,la)
  acc=warpgroup_mma(w0,xs.index(2*s).permute([1,0]),acc,is_async=True)
  acc=warpgroup_mma(w1,xs.index(2*s+1).permute([1,0]),acc,is_async=True)
  acc,w0,w1=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0,w1])
  gflat.scatter(xv,dst,0)
  mbarrier.arrive(empty.index(s),count=1)
  if DLY>0:
   if cid==0:
    if j==NIT-DLY:
     mbarrier.arrive(prog,count=1)
 jl:gl.constexpr=NIT-1
 sl:gl.constexpr=jl%STAGES
 g=kflat.gather((c0*NIT+jl)*EB+ie,0)
 kl=g&255
 ts=g>>8
 idx=((sl*H+(kl>>6))*BT+it_)*64+((((kl&63)>>3)^(it_&7))<<3)+(kl&7)
 dst=xrow*KE+((((ts>>3)^((xrow//PPH)%MPH)))<<3)+(ts&7)
 dst=gl.where(ts<KE,dst,BT*NC*KE+ii)
 mbarrier.wait(ready.index(sl),(jl//STAGES)&1)
 xv=xflat.gather(idx,0)
 w0=cx_rp_dec_pooler32h(wl,wn,sl,c0,0,NCT,2,base,tl_l,flat,la)
 w1=cx_rp_dec_pooler32h(wl,wn,sl,c0,1,NCT,2,base,tl_l,flat,la)
 acc=warpgroup_mma(w0,xs.index(2*sl).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma(w1,xs.index(2*sl+1).permute([1,0]),acc,is_async=True)
 acc,w0,w1=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0,w1])
 gl.inline_asm_elementwise(cx_pz_keep_pooler32s45a,"=r,r",[w0],dtype=gl.bfloat16,is_pure=False,pack=2)
 gl.inline_asm_elementwise(cx_pz_keep_pooler32s45a,"=r,r",[w1],dtype=gl.bfloat16,is_pure=False,pack=2)
 gflat.scatter(xv,dst,0)
 fence_async_shared()
 gl.barrier()
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dh.slice(64*c0,64),xgk.slice(BT*c0,BT).permute([1,0]),acc)
 acc=warpgroup_mma(dl.slice(64*c0,64),xgk.slice(BT*c0,BT).permute([1,0]),acc)
 mbarrier.arrive(empty.index(sl),count=1)
 if SC==2:
  acc=acc*2.0
 v=gl.convert_layout(acc,rl)
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(s2b_red8f,s2b_red8f_cons,[addr,v],dtype=gl.int32,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(cptr,1,sem='relaxed')
@gluon.jit
def cx_pz_c0_pooler32s45a(xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 s2b_pz_cons_pooler32s45a(0,xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)
@gluon.jit
def cx_pz_c1_pooler32s45a(xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 s2b_pz_cons_pooler32s45a(1,xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)
@gluon.jit
def s2b_k_pooler32(xdesc,ldesc,ndesc,gdesc,EK,EW,O,OADDR,CNT,v0,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 s2b_gdc_launch()
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 NCT:gl.constexpr=NC
 KB2:gl.constexpr=K//(64*H)
 NIT:gl.constexpr=KB2//S
 NT:gl.constexpr=N//(64*NCT)
 G:gl.constexpr=NT*S
 gl.static_assert(KB2%S==0)
 gl.static_assert(NIT>=STAGES)
 gl.static_assert(SA>=STAGES)
 q0=sp*NIT
 gid=sp*NT+pn
 xs=gl.allocate_shared_memory(gl.bfloat16,[H*SA,BT,64],xdesc.layout)
 wl=gl.allocate_shared_memory(gl.uint8,[SA,16*H*NCT,256],ldesc.layout)
 wn=gl.allocate_shared_memory(gl.uint8,[SA,8*H*NCT,256],ndesc.layout)
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,KE*2),element_bitwidth=16,rank=2)
 dh=gl.allocate_shared_memory(gl.bfloat16,[64*NCT,KE],d_l)
 dl=gl.allocate_shared_memory(gl.bfloat16,[64*NCT,KE],d_l)
 xgk=gl.allocate_shared_memory(gl.bfloat16,[2*BT*NCT,KE],d_l)
 ksm=gl.allocate_shared_memory(gl.int32,[1,NC*NIT*EB],gdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[SA,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[SA,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 prog=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=H*BT*64*2+3*H*NCT*2048
 RW:gl.constexpr=16*H*NCT+8*H*NCT
 rot=(pn*ROT)%NIT
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  fence_async_shared()
  q=q0+(i+rot)%NIT
  r=(i*G+gid)*RW
  if i==0:
   mbarrier.expect(ready.index(i),NB+NC*NIT*EB*4)
   tma.async_load(gdesc,[pn*S+sp,0],ready.index(i),ksm)
  else:
   mbarrier.expect(ready.index(i),NB)
  tma.async_load(ldesc,[r,0],ready.index(i),wl.index(i))
  tma.async_load(ndesc,[r+16*H*NCT,0],ready.index(i),wn.index(i))
 s2b_gdc_wait()
 for i in gl.static_range(STAGES):
  q=q0+(i+rot)%NIT
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(i),xs.index(H*i+h))
 for i in gl.static_range(STAGES,SA):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(SA):
  mbarrier.init(empty.index(i),count=NC)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 mbarrier.init(prog,count=1)
 fence_async_shared()
 gl.warp_specialize([(cx_pz_c0_pooler32s45a,(xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)),(cx_pz_c1_pooler32s45a,(xs,wl,wn,dh,dl,xgk,ksm,ready,empty,excb,zb,prog,OADDR,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)),(cx_tq_load_pooler32d,(xdesc,ldesc,ndesc,xs,wl,wn,ready,empty,q0,pn,gid,G,BT,STAGES,NCT,ROT,H,NIT)),(s2b_pr3_exc_pooler32g,(EK,EW,O,CNT,dh,dl,excb,zb,prog,v0,pn,sp,N,BT,S,KE,NC,20,DLY))],[4,1,2],[REGS,40,XREGS])
def s2b_pz_run_pooler32s45a(x,st):
 n,k,a=st['n'],st['k'],st['cfg']
 out=torch.empty((cx_pz_BT_pooler32s45a,n),device=x.device,dtype=torch.float32)
 b=TensorDescriptor.from_tensor(x,[cx_pz_BT_pooler32s45a,64],st['xlay'])
 s2b_k_pooler32[(n//(64*a['NC']),a['S'])](b,st['ldesc'],st['ndesc'],st['gdesc'],st['ek3'],st['ew3'],out,out.data_ptr(),st['cnt'],st['v0'],st['base7'],n,k,cx_pz_BT_pooler32s45a,a['S'],a['ST'],a['SA'],a['NC'],a['REGS'],a['XREGS'],a['ROT'],a['H'],st['eb'],st['ke'],a['DLY'],st['SC'],launch_pdl=True,num_warps=4)
 return out[:x.shape[0]]
def cand_prepare_pooler32s45a(w):
 w=w[:4096].contiguous()
 n,k=w.shape
 x=w.device
 cfg=dict(cx_pz_CFG_pooler32s45a)
 q=w.float()
 t=(q*0.5).to(torch.bfloat16).contiguous()
 b=bool((t.float()*2.0==q).all().item())
 a=cx_h2_nexc_pooler32f(w)
 e=cx_h2_nexc_pooler32f(t)if b else a+1
 j,C=(t,2)if(b and e<a)else(w,1)
 del t
 st=cx_pr3_build_pooler32g(j,cfg,nrows=4096,sc=C)
 if not st['ok3']:
  raise RuntimeError('cx_pz: exception gather tables do not fit (ok3 False)')
 base7=int(st['base7'])
 if base7+7>127:
  raise RuntimeError('cx_pz: base7 %d + 7 > 127, recoded decode would carry into the sign bit'%base7)
 TM=st['TM']
 A=3*cfg['H']*cfg['NC']*2048
 y=A//256
 u=2*cfg['H']*cfg['NC']*2048//256
 z=TM.view(-1,y,256)
 h=z[:,u:,:].contiguous()
 g=cx_rp_recode_pooler32h(h)
 if not cx_rp_verify_pooler32h(h,g,base7):
  raise RuntimeError('cx_pz: recoded nibble decode is not bit-exact vs the original decode')
 z[:,u:,:]=g
 del h,g
 torch.cuda.synchronize()
 c=compress12(j.contiguous(),64)
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=x)
 del c,j
 run=(lambda xx,st=st:s2b_pz_run_pooler32s45a(xx,st))
 if not cx_ps_check_pooler16(run,q,exc_cols,cx_pz_MS_pooler32s45a):
  raise RuntimeError('cx_pz: correctness self-check failed (decode-first peel + early-issue prologue)')
 del q
 for m in cx_pz_WARM_pooler32s45a:
  run(torch.zeros((m,k),device=x,dtype=torch.bfloat16))
 torch.cuda.synchronize()
 return st
def cand_run_pooler32s45a(x,st):
 return s2b_pz_run_pooler32s45a(x,st)
cx_o16r_CFG_o16e=(32,2,2,6,4)
@gluon.jit
def s2b_k_o16(X,P,EK,EW,O,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BN:gl.constexpr,BM:gl.constexpr,W:gl.constexpr,EMAX:gl.constexpr,STAGES:gl.constexpr,GAT:gl.constexpr,NACC:gl.constexpr):
 s2b_gdc_launch()
 BK:gl.constexpr=128
 H:gl.constexpr=64
 mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[W,1],instr_shape=[16,8])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=16)
 lb:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=16)
 cpw:gl.constexpr=gl.BlockedLayout([1,16],[8,4],[W,1],[1,0])
 cpx:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[W,1],[1,0])
 sw:gl.constexpr=gl.SwizzledSharedLayout(vec=16,per_phase=2,max_phase=8,order=[1,0])
 sx:gl.constexpr=gl.SwizzledSharedLayout(vec=8,per_phase=1,max_phase=8,order=[1,0])
 pn=gl.program_id(0)
 NIT:gl.constexpr=K//BK
 NT:gl.constexpr=N//BN
 TILE1:gl.constexpr=3*BN*H
 TSTR:gl.constexpr=NT*TILE1
 sma=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smb=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smn=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smx=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BM,BK],sx)
 cr=gl.arange(0,BN,layout=gl.SliceLayout(1,cpw))
 cc=gl.arange(0,H,layout=gl.SliceLayout(0,cpw))
 w_ptrs=P+pn*TILE1+gl.expand_dims(cr,1)*H+gl.expand_dims(cc,0)
 xr=gl.arange(0,BM,layout=gl.SliceLayout(1,cpx))
 xc=gl.arange(0,BK,layout=gl.SliceLayout(0,cpx))
 x_ptrs=X+gl.expand_dims(xr,1)*K+gl.expand_dims(xc,0)
 xrow_ok=gl.expand_dims(xr,1)<M
 for i in gl.static_range(STAGES-1):
  async_copy.async_copy_global_to_shared(sma.index(i),w_ptrs+i*TSTR)
  async_copy.async_copy_global_to_shared(smb.index(i),w_ptrs+i*TSTR+BN*H)
  async_copy.async_copy_global_to_shared(smn.index(i),w_ptrs+i*TSTR+2*BN*H)
  async_copy.async_copy_global_to_shared(smx.index(i),x_ptrs+i*BK,mask=xrow_ok)
  async_copy.commit_group()
 la2:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=2)
 lb2:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=2)
 rows_a=gl.arange(0,BN,layout=gl.SliceLayout(1,la2))
 tx=gl.arange(0,BM,layout=gl.SliceLayout(0,lb2))
 e_a=gl.arange(0,EMAX,layout=gl.SliceLayout(0,la2))
 e_b=gl.arange(0,EMAX,layout=gl.SliceLayout(1,lb2))
 ek_a=gl.load(EK+pn*EMAX+e_a)
 ek_b=gl.load(EK+pn*EMAX+e_b)
 original_a=gl.load(EW+pn*EMAX+e_a)
 base=gl.full([BN,H],BASE7,gl.uint8,layout=la)
 acc0=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc1=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc2=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc3=gl.zeros([BN,BM],gl.float32,layout=mma)
 for it in gl.static_range(0,GAT):
  acc0,acc1,acc2,acc3=cx_o8r_step_o8e(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TSTR,BN,H,BK,la,lb,NACC)
 xe_mask=(gl.expand_dims(tx,0)<M)&(gl.expand_dims(e_b,1)>=0)
 xk=gl.load(X+gl.expand_dims(tx,0)*K+gl.expand_dims(ek_b&0xFFFF,1),mask=xe_mask,other=0.0)
 for it in gl.static_range(GAT,NIT):
  acc0,acc1,acc2,acc3=cx_o8r_step_o8e(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TSTR,BN,H,BK,la,lb,NACC)
 async_copy.wait_group(0)
 hit=gl.expand_dims(rows_a,1)==gl.expand_dims(ek_a>>16,0)
 zero=gl.zeros([BN,EMAX],gl.bfloat16,layout=la2)
 a_original=gl.where(hit,gl.expand_dims(original_a,0),zero)
 placeholder=gl.full([BN,EMAX],BASE7<<8,gl.uint16,layout=la2).to(gl.bfloat16,bitcast=True)
 a_placeholder=gl.where(hit,placeholder,zero)
 main=(acc0+acc1)+(acc2+acc3)
 removed=mma_v2(a_placeholder,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 restored=mma_v2(a_original,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 acc=(main-removed)+restored
 ro=pn*BN+gl.arange(0,BN,layout=gl.SliceLayout(1,mma))
 to=gl.arange(0,BM,layout=gl.SliceLayout(0,mma))
 omask=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 gl.store(O+gl.expand_dims(to,0)*N+gl.expand_dims(ro,1),acc.to(gl.bfloat16),mask=omask)
def cx_o16r_run_o16e(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 c,W,b,e,a=st['cfg']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 s2b_k_o16[(n//c,)](x,st['p'],st['ek'],st['ew'],out,st['v0'],m,st['base7'],n,k,c,16,W,st['emax'],a,e,b,num_warps=W,enable_fp_fusion=False)
 return out
def cand_prepare_o16e(w):
 w=w[:8192].contiguous()
 n,k=w.shape
 g=w.device
 a,W,t,q,b=cx_o16r_CFG_o16e
 if not(n%a==0 and k%128==0 and a>=16*W and q<=k//128 and b-1<=k//128):
  raise RuntimeError('cx_o16r: unsupported shape %s'%(tuple(w.shape),))
 c=compress12(w,128)
 base7=int(c['base7'])
 if base7+7>127:
  raise RuntimeError('cx_o16r: base7 %d + 7 > 127, recoded decode would carry'%base7)
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=g)
 p=pack_tiles(c,a)
 p[:,:,2]=cx_o8r_recode_o8e(p[:,:,2].contiguous())
 p=p.contiguous()
 if not cx_o8r_verify_buffer_o8e(p,w,c,a):
  raise RuntimeError('cx_o16r: recoded packed buffer does not decode bit-exactly')
 y=p.permute(1,0,2,3,4).contiguous()
 del p
 ek,ew,emax=exc_lists(c,a,16)
 e=torch.bincount(c['exc'][:,0]//a,minlength=n//a)
 h=torch.arange(emax,device=g)[None,:]<e[:,None]
 ek=torch.where(h,ek,a<<16).contiguous()
 ew=torch.where(h,ew,0).contiguous()
 st=dict(n=n,k=k,cfg=(a,W,t,q,b),p=y,ek=ek,ew=ew,emax=emax,v0=float(c['v0']),base7=base7,path='o16r_recoded_timemajor')
 del c
 x=w.float()
 u=(lambda xx,st=st:cx_o16r_run_o16e(xx,st))
 if not cx_o16_check_o16(u,x,exc_cols,k):
  raise RuntimeError('cx_o16r: kernel failed the correctness self-check')
 del x
 st['run']=u
 for m in(16,15,9,10,11,12,13,14,16):
  u(torch.zeros((m,k),device=g,dtype=torch.bfloat16))
 torch.cuda.synchronize()
 return st
def cand_run_o16e(x,st):
 return cx_o16r_run_o16e(x,st)
cx_s128_BT_o128g_o128s45a=64
cx_s128_BW_o128g_o128s45a=128
cx_s128_STAGES_o128g_o128s45a=8
cx_s128_PRE_o128g_o128s45a=2
cx_s128_info_o128g_o128s45a={}
@gluon.jit
def cx_s128_store_o128g_o128s45a(acc,stg,O,M,t,pn,half:gl.constexpr,N:gl.constexpr):
 stg.store(acc.to(gl.bfloat16))
 gl.barrier()
 ol:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
 v=stg.load(ol)
 tok=t*64+gl.arange(0,64,layout=gl.SliceLayout(1,ol))
 col=pn*128+half*64+gl.arange(0,64,layout=gl.SliceLayout(0,ol))
 msk=(gl.expand_dims(tok,1)<M)&(gl.expand_dims(col,0)>=0)
 gl.store(O+gl.expand_dims(tok,1)*N+gl.expand_dims(col,0),v,mask=msk)
@gluon.jit
def cx_s128_cons_o128g_o128s45a(xs,ws,stg0,stg1,ready,empty,O,M,t,pn,N:gl.constexpr,KB:gl.constexpr,STAGES:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,16])
 acc0=gl.zeros([64,64],gl.float32,layout=acc_l)
 acc1=gl.zeros([64,64],gl.float32,layout=acc_l)
 for j in range(KB):
  s=j%STAGES
  mbarrier.wait(ready.index(s),(j//STAGES)&1)
  xa=xs.index(s)
  wt=ws.index(s)
  acc0=warpgroup_mma(xa,wt.slice(0,64).permute([1,0]),acc0,is_async=True)
  acc1=warpgroup_mma(xa,wt.slice(64,64).permute([1,0]),acc1,is_async=True)
  acc0,acc1=warpgroup_mma_wait(num_outstanding=2,deps=[acc0,acc1])
  if j>0:
   mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
 acc0=warpgroup_mma_wait(num_outstanding=1,deps=(acc0,))
 cx_s128_store_o128g_o128s45a(acc0,stg0,O,M,t,pn,0,N)
 acc1=warpgroup_mma_wait(num_outstanding=0,deps=(acc1,))
 cx_s128_store_o128g_o128s45a(acc1,stg1,O,M,t,pn,1,N)
@gluon.jit
def cx_s128_load_o128g_o128s45a(xdesc,wdesc,xs,ws,ready,empty,t,pn,KB:gl.constexpr,STAGES:gl.constexpr):
 NB:gl.constexpr=64*64*2+128*64*2
 for it in range(STAGES,KB):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  kb=KB-1-it
  tma.async_load(wdesc,[(pn*KB+kb)*128,0],ready.index(s),ws.index(s))
  tma.async_load(xdesc,[t*64,kb*64],ready.index(s),xs.index(s))
@gluon.jit
def s2b_k_o128(xdesc,wdesc,O,M,N:gl.constexpr,K:gl.constexpr,STAGES:gl.constexpr,PRE:gl.constexpr):
 s2b_gdc_launch()
 pid=gl.program_id(0)
 t=pid%2
 pn=pid//2
 KB:gl.constexpr=K//64
 gl.static_assert(KB>=STAGES)
 gl.static_assert(PRE<=STAGES)
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,64,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wdesc.layout)
 sl:gl.constexpr=gl.SwizzledSharedLayout(8,1,8,order=[1,0])
 stg0=gl.allocate_shared_memory(gl.bfloat16,[64,64],sl)
 stg1=gl.allocate_shared_memory(gl.bfloat16,[64,64],sl)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=64*64*2+128*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  kb=KB-1-i
  mbarrier.expect(ready.index(i),NB)
  tma.async_load(wdesc,[(pn*KB+kb)*128,0],ready.index(i),ws.index(i))
  tma.async_load(xdesc,[t*64,kb*64],ready.index(i),xs.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  kb=KB-1-i
  mbarrier.expect(ready.index(i),NB)
  tma.async_load(wdesc,[(pn*KB+kb)*128,0],ready.index(i),ws.index(i))
  tma.async_load(xdesc,[t*64,kb*64],ready.index(i),xs.index(i))
 gl.warp_specialize([(cx_s128_cons_o128g_o128s45a,(xs,ws,stg0,stg1,ready,empty,O,M,t,pn,N,KB,STAGES)),(cx_s128_load_o128g_o128s45a,(xdesc,wdesc,xs,ws,ready,empty,t,pn,KB,STAGES))],[1],[40])
def cx_s128_launch_o128g_o128s45a(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[cx_s128_BT_o128g_o128s45a,64],st['lay'])
 s2b_k_o128[(2*(n//cx_s128_BW_o128g_o128s45a),)](a,st['wdp'],out,m,n,k,cx_s128_STAGES_o128g_o128s45a,cx_s128_PRE_o128g_o128s45a,num_warps=4)
 return out
def cand_prepare_o128s45a(w):
 w=w[:8192].contiguous()
 n,k=w.shape
 a=w.device
 if not(n%cx_s128_BW_o128g_o128s45a==0 and k%64==0 and k//64>=cx_s128_STAGES_o128g_o128s45a):
  raise RuntimeError('cx_s128: unsupported shape %s'%(tuple(w.shape),))
 lay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 c=w.view(n//cx_s128_BW_o128g_o128s45a,cx_s128_BW_o128g_o128s45a,k//64,64).permute(0,2,1,3).contiguous().view(-1,64)
 st=dict(n=n,k=k,wp=c,lay=lay,wdp=TensorDescriptor.from_tensor(c,[cx_s128_BW_o128g_o128s45a,64],lay),path='cx_s128_staged')
 b=w.float()
 ok=cx_o_check_o128b(lambda xx:cx_s128_launch_o128g_o128s45a(xx,st),b,k)
 del b
 if not ok:
  raise RuntimeError('cx_s128: staged-epilogue 128:o kernel failed the correctness self-check')
 cx_s128_info_o128g_o128s45a['path']='cx_s128_staged'
 for m in(128,127,65,96,112,128):
  cx_s128_launch_o128g_o128s45a(torch.zeros((m,k),device=a,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 return st
def cand_run_o128s45a(x,st):
 return cx_s128_launch_o128g_o128s45a(x,st)
@gluon.jit
def s2b_t_exc_qkv_gate32f_s5qfix_b(X,EK,EW,O,CNT,dc0,dc1,dc2,xgs,excb,zb,M,v0,pn,sp,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,EMAX:gl.constexpr):
 if sp==0:
  Z:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[2,1],[1,0])
  zc=gl.expand_dims(gl.arange(0,64,layout=gl.SliceLayout(0,Z)),0)
  zero_o=gl.zeros([16,64],O.dtype.element_ty,layout=Z)
  for t0 in gl.static_range(0,BT,16):
   t=gl.expand_dims(t0+gl.arange(0,16,layout=gl.SliceLayout(1,Z)),1)
   for c0 in gl.static_range(0,192,64):
    gl.store(O+t*N+(pn*192+c0)+zc,zero_o)
  gl.barrier()
  gl.atomic_add(CNT+pn,64-3*S,sem='release')
 E2:gl.constexpr=2*EMAX
 L:gl.constexpr=gl.BlockedLayout([1,1],[1,32],[2,1],[1,0])
 TB:gl.constexpr=min(BT,1024//E2)
 eb=pn*S+sp
 e2=gl.arange(0,E2,layout=gl.SliceLayout(0,L))
 ei=e2&(EMAX-1)
 ek=gl.load(EK+eb*EMAX+ei)
 actual=gl.load(EW+eb*EMAX+ei).to(gl.bfloat16)
 dv=gl.where(actual.to(gl.float32)!=v0,gl.where(e2<EMAX,(-v0).to(gl.bfloat16),actual),0.0).to(gl.bfloat16)
 dve=gl.expand_dims(dv,0)
 rlx=gl.expand_dims(ek>>16,0)
 kk=gl.expand_dims(ek&0xFFFF,0)
 valid=gl.expand_dims(actual.to(gl.float32)!=v0,0)
 zero=gl.zeros([16,E2],gl.bfloat16,layout=L)
 for r0 in gl.static_range(0,64,16):
  rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
  dc0.slice(r0,16).store(gl.where(rows==rlx,dve,zero))
  dc1.slice(r0,16).store(gl.where((rows+64)==rlx,dve,zero))
  dc2.slice(r0,16).store(gl.where((rows+128)==rlx,dve,zero))
 for t0 in gl.static_range(0,BT,TB):
  t=gl.expand_dims(t0+gl.arange(0,TB,layout=gl.SliceLayout(1,L)),1)
  xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0)
  xgs.slice(t0,TB).store(xg)
 fence_async_shared()
 gl.barrier()
 mbarrier.arrive(excb,count=1)
 A:gl.constexpr=64-3*S
 cv=gl.atomic_add(CNT+pn,0,sem='acquire')
 while(cv&63)<A:
  cv=gl.atomic_add(CNT+pn,0,sem='acquire')
 gl.barrier()
 mbarrier.arrive(zb,count=1)
@gluon.jit
def s2b_nd_cons_qkv_gate32h_s5qfix_b(cid:gl.constexpr,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,EMAX:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,n_it-TAIL):
  acc=cx_nd_step_qkv_gate32h(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 for j in range(n_it-TAIL,n_it):
  acc=cx_nd_step_qkv_gate32h(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dc.slice(0,EMAX,dim=1),xgs.slice(0,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 acc=warpgroup_mma(dc.slice(EMAX,EMAX,dim=1),xgs.slice(EMAX,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 v=gl.convert_layout(acc,rl)
 ro=pn*192+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*4
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(s2b_red8f,s2b_red8f_cons,[addr,v],dtype=gl.int32,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def cx_nd_c0_qkv_gate32h_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,EMAX:gl.constexpr):
 s2b_nd_cons_qkv_gate32h_s5qfix_b(0,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,TAIL,EMAX)
@gluon.jit
def cx_nd_c1_qkv_gate32h_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,EMAX:gl.constexpr):
 s2b_nd_cons_qkv_gate32h_s5qfix_b(1,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,TAIL,EMAX)
@gluon.jit
def cx_nd_c2_qkv_gate32h_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,EMAX:gl.constexpr):
 s2b_nd_cons_qkv_gate32h_s5qfix_b(2,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,TAIL,EMAX)
@gluon.jit
def s2b_q16a_cons_qkv_gate16h_s5qfix_b(cid:gl.constexpr,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 ro=pn*192+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*4
 for j in range(0,n_it-2):
  acc=cx_n_step_qkv_gate16g(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 j0=n_it-2
 s0=j0%STAGES
 mbarrier.wait(ready.index(s0),(j0//STAGES)&1)
 w0=cx_n_dec_qkv_gate16g(wbig,wsm,s0,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w0,xs.index(s0).permute([1,0]),acc,is_async=True)
 acc,w0=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0])
 j1=n_it-1
 s1=j1%STAGES
 mbarrier.wait(ready.index(s1),(j1//STAGES)&1)
 w1=cx_n_dec_qkv_gate16g(wbig,wsm,s1,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w1,xs.index(s1).permute([1,0]),acc,is_async=True)
 acc,w1=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w1])
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dc.slice(0,EMAX,dim=1),xgs.slice(0,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 acc=warpgroup_mma(dc.slice(EMAX,EMAX,dim=1),xgs.slice(EMAX,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 v=gl.convert_layout(acc,rl)
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(s2b_red8f,s2b_red8f_cons,[addr,v],dtype=gl.int32,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def cx_q16a_c0_qkv_gate16h_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 s2b_q16a_cons_qkv_gate16h_s5qfix_b(0,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)
@gluon.jit
def cx_q16a_c1_qkv_gate16h_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 s2b_q16a_cons_qkv_gate16h_s5qfix_b(1,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)
@gluon.jit
def cx_q16a_c2_qkv_gate16h_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 s2b_q16a_cons_qkv_gate16h_s5qfix_b(2,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)
@gluon.jit
def cx_s5_r16finish_acquire(CNT,pn):
 address=CNT.to(gl.uint64)+pn.to(gl.uint64)*4
 return gl.inline_asm_elementwise("ld.acquire.gpu.global.u32 $0, [$1];","=r,l",[address],dtype=gl.int32,is_pure=False,pack=1)
def s2b_prepare_pooler16(w):
 w=w[:4096].contiguous()
 n,k=w.shape
 h=w.device
 e=w.float()
 g=(e*0.5).to(torch.bfloat16).contiguous()
 b=bool((g.float()*2.0==e).all().item())
 a=cx_h2_nexc_pooler32f(w)
 c=cx_h2_nexc_pooler32f(g)if b else a+1
 if b and c<a:
  j,t=g,2
 else:
  j,t=w,1
 del g
 st,_=cx_p16x_build_pooler16c(j,cx_hp16_CFG_pooler16d)
 st['SC']=t
 st['cnt']=torch.zeros(n//(64*cx_hp16_CFG_pooler16d['NC'])+1,device=h,dtype=torch.int32)
 m=compress12(w,64)
 exc_cols=m['exc'][:,1].contiguous()if len(m['exc'])else torch.zeros(0,dtype=torch.long,device=h)
 del m
 if st['emax']>256:
  return None
 q=(lambda xx,st=st:s2b_hp16_run_pooler16d(xx,st))
 if not cx_ps_check_pooler16(q,e,exc_cols,cx_hp16_MS_pooler16d):
  return None
 del e
 return dict(run=q,n=n)
def s2b_prepare_router16(w):
 a=w[:256].float().contiguous()
 n,k=a.shape
 h=a.device
 S=cx_r16x_S_router16e
 g,e=n//64,k//64
 ok=(n%64==0 and k%64==0 and(e//S)==3 and e<4*S and g*S<=132 and S<cx_r16x_MOD_router16e)
 if not ok:
  return None
 c=a.to(torch.bfloat16).contiguous()
 lo=(a-c.float()).to(torch.bfloat16).contiguous()
 Q=cx_tm16_pack_router16d(c,lo,S)
 del c,lo
 st=dict(n=n,k=k,Q=Q,cnt=torch.zeros(g+4,device=h,dtype=torch.int32))
 b=(lambda xx,st=st:cx_r16x_run_router16e(xx,st))
 if not cx_r16_check_router16(b,a):
  return None
 return dict(run=b,n=n)
def s2b_prepare_router32(w):
 a=w[:256].float().contiguous()
 n,k=a.shape
 h=a.device
 S=cx_r32g_S_router32e
 g,e=n//64,k//64
 ok=(n%64==0 and k%64==0 and(e//S)==3 and e<4*S and g*S<=132 and S<cx_r32g_MOD_router32e)
 if not ok:
  return None
 c=a.to(torch.bfloat16).contiguous()
 lo=(a-c.float()).to(torch.bfloat16).contiguous()
 Q=cx_tm32t_pack_router32d(c,lo,S)
 del c,lo
 st=dict(n=n,k=k,Q=Q,cnt=torch.zeros(g+4,device=h,dtype=torch.int32))
 b=(lambda xx,st=st:cx_r32g_run_router32e(xx,st))
 if not cx_r32_check_router32(b,a):
  return None
 return dict(run=b,n=n)
def s2b_run_st(x,st):
 return st['run'](x)
S2B_ROUTES=((16,'qkv_gate',cand_prepare_qkv_gate16h,cand_run_qkv_gate16h),(16,'o',cand_prepare_o16e,cand_run_o16e),(16,'pooler',s2b_prepare_pooler16,s2b_run_st),(16,'router',s2b_prepare_router16,s2b_run_st),(32,'qkv_gate',cand_prepare_qkv_gate32j,cand_run_qkv_gate32j),(32,'o',cand_prepare_o32s45a,cand_run_o32s45a),(32,'pooler',cand_prepare_pooler32s45a,cand_run_pooler32s45a),(32,'router',s2b_prepare_router32,s2b_run_st),)
cx_ux9_BT=128
cx_ux9_ST=6
cx_ux9_PRE=2
cx_ux9_D=4
@gluon.jit
def cx_ux9_epi(a,O,row0,col0,N:gl.constexpr):
 BL:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[4,1],[1,0])
 v=gl.convert_layout(a.to(gl.bfloat16),BL)
 to=row0+gl.arange(0,64,layout=gl.SliceLayout(1,BL))
 ro=col0+gl.arange(0,128,layout=gl.SliceLayout(0,BL))
 gl.store(O+gl.expand_dims(to,1)*N+gl.expand_dims(ro,0),v)
@gluon.jit
def cx_ux9_cons(xs,ws,ready,empty,O,pn,tb,N:gl.constexpr,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,D:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,128,16])
 a0=gl.zeros([64,128],gl.float32,layout=acc_l)
 a1=gl.zeros([64,128],gl.float32,layout=acc_l)
 mbarrier.wait(ready.index(0),0)
 a0=warpgroup_mma(xs.index(0).slice(0,64),ws.index(0).permute([1,0]),a0,is_async=True)
 a1=warpgroup_mma(xs.index(0).slice(64,64),ws.index(0).permute([1,0]),a1,is_async=True)
 a0,a1=warpgroup_mma_wait(num_outstanding=2,deps=(a0,a1))
 for j in range(1,KB-D):
  s=j%STAGES
  mbarrier.wait(ready.index(s),(j//STAGES)&1)
  a0=warpgroup_mma(xs.index(s).slice(0,64),ws.index(s).permute([1,0]),a0,is_async=True)
  a1=warpgroup_mma(xs.index(s).slice(64,64),ws.index(s).permute([1,0]),a1,is_async=True)
  a0,a1=warpgroup_mma_wait(num_outstanding=2,deps=(a0,a1))
  mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
 for t in gl.static_range(D):
  jj=KB-D+t
  ss=jj%STAGES
  mbarrier.wait(ready.index(ss),(jj//STAGES)&1)
  a0=warpgroup_mma(xs.index(ss).slice(0,64),ws.index(ss).permute([1,0]),a0,is_async=True)
  a0=warpgroup_mma_wait(num_outstanding=1,deps=(a0,))
 for t in gl.static_range(D):
  jj=KB-D+t
  ss=jj%STAGES
  a1=warpgroup_mma(xs.index(ss).slice(64,64),ws.index(ss).permute([1,0]),a1,is_async=True)
  a1=warpgroup_mma_wait(num_outstanding=t+1,deps=(a1,))
 cx_ux9_epi(a0,O,tb*BT,pn*128,N)
 a1=warpgroup_mma_wait(num_outstanding=0,deps=(a1,))
 cx_ux9_epi(a1,O,tb*BT+64,pn*128,N)
@gluon.jit
def s2b_k_ux9(xdesc,wdesc,O,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,PRE:gl.constexpr,D:gl.constexpr):
 s2b_gdc_launch()
 tb=gl.program_id(0)
 pn=gl.program_id(1)
 KB:gl.constexpr=K//64
 gl.static_assert(KB>=STAGES)
 gl.static_assert(PRE<=STAGES)
 gl.static_assert(D<=STAGES-1)
 gl.static_assert(KB-D>=2)
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=BT*64*2+128*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  mbarrier.expect(ready.index(i),NB)
  tma.async_copy_global_to_shared(wdesc,[(pn*KB+i)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  mbarrier.expect(ready.index(i),NB)
  tma.async_copy_global_to_shared(wdesc,[(pn*KB+i)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 gl.warp_specialize([(cx_ux9_cons,(xs,ws,ready,empty,O,pn,tb,N,KB,BT,STAGES,D)),(cx_us_load_unpooler128b,(xdesc,wdesc,xs,ws,ready,empty,pn,tb,KB,BT,STAGES))],[1],[40])
def cx_ux9_run(x,st):
 n,k=st['n'],st['k']
 m=x.shape[0]
 c=triton.cdiv(m,cx_ux9_BT)
 out=torch.empty((c*cx_ux9_BT,n),device=x.device,dtype=torch.bfloat16)
 b=TensorDescriptor.from_tensor(x,[cx_ux9_BT,64],st['lay'])
 s2b_k_ux9[(c,n//128)](b,st['wdesc'],out,n,k,cx_ux9_BT,cx_ux9_ST,cx_ux9_PRE,cx_ux9_D,num_warps=4)
 return out[:m]
def s2b_prepare_unpooler256(w):
 w=w[:8192].contiguous()
 n,k=w.shape
 if not(n%128==0 and k%64==0 and k//64>=cx_ux9_ST+2):
  return None
 lay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 b=w.view(n//128,128,k//64,64).permute(0,2,1,3).contiguous().view(-1,64)
 st=dict(n=n,k=k,wp=b,lay=lay,wdesc=TensorDescriptor.from_tensor(b,[128,64],lay))
 a=w.float()
 if not cx_p_check_pooler256b(lambda xx:cx_ux9_run(xx,st),a,k):
  return None
 del a
 st['run']=lambda xx:cx_ux9_run(xx,st)
 return st
S2B_ROUTES_BIG=((128,'o',cand_prepare_o128s45a,cand_run_o128s45a),(128,'unpooler',cand_prepare_unpooler128c,cand_run_unpooler128c),(256,'o',cand_prepare_o256s45a,cand_run_o256s45a),(256,'unpooler',s2b_prepare_unpooler256,s2b_run_st),)
S2B_ROUTES=S2B_ROUTES+S2B_ROUTES_BIG
import re as _s3ao_re
_s3ao_c2=_CX_CUDA2
_s3ao_m=[_s3ao_re.search(p,_s3ao_c2)for p in(r'namespace\s+cxr_d32s\s*\{',r'namespace\s+cxr_v32s\s*\{')]
_s3ao_e=_s3ao_c2.find('#undef CX_VTST',_s3ao_m[1].end())if all(_s3ao_m)else-1
_s3ao_blk=_s3ao_c2[_s3ao_m[1].start():_s3ao_e]if _s3ao_e>0 else ''
_s3ao_r=_s3ao_re.search(r'const\s+int\s+b\s*=\s*blockIdx\.x\s*>>\s*5\s*,',_s3ao_blk)
S3AO_TRIG=_s3ao_r is not None and len(_s3ao_re.findall(r'const\s+int\s+b\s*=\s*blockIdx\.x\s*>>\s*5\s*,',_s3ao_blk))==1
_S3AO_SIG=('torch::Tensor s3ao_v32k_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, ' 'torch::Tensor seq, torch::Tensor pos, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double scale, ' 'double l2t, int64_t win, bool half)')
_S3AO_CUDA=((_s3ao_c2[:_s3ao_m[0].start()]+_s3ao_blk[:_s3ao_r.start()]+'cx_pdl_launch();\n'+_s3ao_blk[_s3ao_r.start():]+'\n'+_S3AO_SIG+' {\n  return cxr_v32s::cx_v32k_run(qkv, kc, vc, pt, seq, pos, loc, ks, vs, scale, l2t, win, half);\n}\n')if S3AO_TRIG else '#include <torch/types.h>\n'+_S3AO_SIG+' { TORCH_CHECK(false, "s3ao: no v32s block"); return qkv; }\n')
_S3AO_CPP=_S3AO_SIG+';'
s3ao_ext=_pb_defer('s3ao_ext',load_inline,name='s3ao_v32s_trig1',cpp_sources=_S3AO_CPP,cuda_sources=_S3AO_CUDA,functions=['s3ao_v32k_run'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'],verbose=False)
S3AO={'on':True,'pdl':False}
S3AO_PREW={128:4,256:2}
@gluon.jit
def s3ao_load_o128(xdesc,wdesc,xs,ws,ready,empty,t,pn,KB:gl.constexpr,STAGES:gl.constexpr):
 s2b_gdc_wait()
 cx_s128_load_o128g_o128s45a(xdesc,wdesc,xs,ws,ready,empty,t,pn,KB,STAGES)
@gluon.jit
def s3ao_k_o128(xdesc,wdesc,O,M,N:gl.constexpr,K:gl.constexpr,STAGES:gl.constexpr,PRE:gl.constexpr,PREW:gl.constexpr):
 pid=gl.program_id(0)
 t=pid%2
 pn=pid//2
 KB:gl.constexpr=K//64
 gl.static_assert(KB>=STAGES)
 gl.static_assert(PRE<=STAGES)
 gl.static_assert(PREW<=STAGES)
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,64,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wdesc.layout)
 sl:gl.constexpr=gl.SwizzledSharedLayout(8,1,8,order=[1,0])
 stg0=gl.allocate_shared_memory(gl.bfloat16,[64,64],sl)
 stg1=gl.allocate_shared_memory(gl.bfloat16,[64,64],sl)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=64*64*2+128*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  mbarrier.expect(ready.index(i),NB)
  if i<PREW:
   tma.async_load(wdesc,[(pn*KB+KB-1-i)*128,0],ready.index(i),ws.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  mbarrier.expect(ready.index(i),NB)
  if i<PREW:
   tma.async_load(wdesc,[(pn*KB+KB-1-i)*128,0],ready.index(i),ws.index(i))
 s2b_gdc_wait()
 s2b_gdc_launch()
 for i in gl.static_range(STAGES):
  if i>=PREW:
   tma.async_load(wdesc,[(pn*KB+KB-1-i)*128,0],ready.index(i),ws.index(i))
  tma.async_load(xdesc,[t*64,(KB-1-i)*64],ready.index(i),xs.index(i))
 gl.warp_specialize([(cx_s128_cons_o128g_o128s45a,(xs,ws,stg0,stg1,ready,empty,O,M,t,pn,N,KB,STAGES)),(s3ao_load_o128,(xdesc,wdesc,xs,ws,ready,empty,t,pn,KB,STAGES))],[1],[40])
def s3ao_run_o128(x,st,check=False):
 pdl=S3AO['pdl']
 S3AO['pdl']=False
 if not(S3AO['on']and(pdl or check)):
  return cand_run_o128s45a(x,st)
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[64,64],st['lay'])
 s3ao_k_o128[(2*(n//128),)](a,st['wdp'],out,m,n,k,cx_s128_STAGES_o128g_o128s45a,cx_s128_PRE_o128g_o128s45a,S3AO_PREW[128],num_warps=4,launch_pdl=True)
 return out
def s3ao_prepare_o128(w):
 st=cand_prepare_o128s45a(w)
 a=w[:8192].float()
 ok=cx_o_check_o128b(lambda xx:s3ao_run_o128(xx,st,True),a,st['k'])
 del a
 if not ok:
  raise RuntimeError('s3ao: PDL o128 failed the correctness self-check')
 return st
@gluon.jit
def s3ao_c1_o256(xs,ws,ready,empty,gate,odesc,pn,tb,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,D:gl.constexpr):
 s2b_gdc_wait()
 cx_q5_cons_o256s45a(1,xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)
@gluon.jit
def s3ao_load_o256(xdesc,wdesc,xs,ws,ready,empty,pn,tb,NT:gl.constexpr,KB:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 s2b_gdc_wait()
 cx_q5_load_o256s45a(xdesc,wdesc,xs,ws,ready,empty,pn,tb,NT,KB,BT,STAGES)
@gluon.jit
def s3ao_k_o256(xdesc,wdesc,odesc,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,REGS:gl.constexpr,D:gl.constexpr,PRE:gl.constexpr,PREW:gl.constexpr):
 tb=gl.program_id(0)
 pn=gl.program_id(1)
 KB:gl.constexpr=K//64
 NT:gl.constexpr=N//128
 gl.static_assert(KB>=STAGES)
 gl.static_assert(KB-D>STAGES-1)
 gl.static_assert(D<=STAGES)
 gl.static_assert(PRE<=STAGES)
 gl.static_assert(PREW<=STAGES)
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 gate=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=BT*64*2+128*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  mbarrier.expect(ready.index(i),NB)
  if i<PREW:
   tma.async_copy_global_to_shared(wdesc,[(i*NT+pn)*128,0],ready.index(i),ws.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=2)
 mbarrier.init(gate,count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  mbarrier.expect(ready.index(i),NB)
  if i<PREW:
   tma.async_copy_global_to_shared(wdesc,[(i*NT+pn)*128,0],ready.index(i),ws.index(i))
 s2b_gdc_wait()
 s2b_gdc_launch()
 for i in gl.static_range(STAGES):
  if i>=PREW:
   tma.async_copy_global_to_shared(wdesc,[(i*NT+pn)*128,0],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[tb*BT,i*64],ready.index(i),xs.index(i))
 gl.warp_specialize([(cx_q5_c0_o256s45a,(xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)),(s3ao_c1_o256,(xs,ws,ready,empty,gate,odesc,pn,tb,KB,BT,STAGES,D)),(s3ao_load_o256,(xdesc,wdesc,xs,ws,ready,empty,pn,tb,NT,KB,BT,STAGES))],[4,1],[REGS,40])
def s3ao_run_o256(x,st,check=False):
 pdl=S3AO['pdl']
 S3AO['pdl']=False
 if not(S3AO['on']and(pdl or check)):
  return cand_run_o256s45a(x,st)
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 b=TensorDescriptor.from_tensor(x,[cx_q5_BT_o256s45a,64],st['lay'])
 a=TensorDescriptor.from_tensor(out,[64,64],st['lay'])
 s3ao_k_o256[(triton.cdiv(m,cx_q5_BT_o256s45a),n//128)](b,st['wdesc'],a,n,k,cx_q5_BT_o256s45a,cx_q5_ST_o256s45a,cx_q5_REGS_o256s45a,cx_q5_D_o256s45a,cx_q5_PRE_o256s45a,S3AO_PREW[256],num_warps=4,launch_pdl=True)
 return out
def s3ao_prepare_o256(w):
 st=cand_prepare_o256s45a(w)
 h=st['wt'].device
 t=w[:8192].float()
 g=torch.Generator(device=h)
 g.manual_seed(7175)
 for m,b in((256,False),(255,False),(129,False),(256,True)):
  x=torch.randn(m,st['k'],generator=g,device=h)
  if b:
   x[:,::97]*=40.0
   x[5]*=100.0
  x=x.to(torch.bfloat16)
  x[3]=0
  x[3,7]=0.5
  x=x.contiguous()
  a=x.float()@t.T
  for _ in range(2):
   q=s3ao_run_o256(x,st,True).float()
   torch.cuda.synchronize()
   j=((q-a).norm()/a.norm()).item()
   c=((q-a).norm(dim=1)/a.norm(dim=1).clamp_min(1e-12)).max().item()
   if not bool(torch.isfinite(q).all())or not(j<5e-3)or not(c<2e-2):
    raise RuntimeError('s3ao: PDL o256 failed the correctness self-check (%g, %g)'%(j,c))
 del t
 return st
s3ao_base_v32s=cand_run_v32s
def cand_run_v32s(data):
 S3AO['pdl']=False
 c=data['config']
 qkv=data['qkv']
 if not(S3AO['on']and S3AO_TRIG and qkv.dim()==3 and qkv.shape[0]*qkv.shape[1]in(128,256)):
  return s3ao_base_v32s(data)
 b=data['k_scale']
 e=data['v_scale']
 if b.dtype!=torch.float32:
  b=b.float()
 if e.dtype!=torch.float32:
  e=e.float()
 if not qkv.is_contiguous():
  qkv=qkv.contiguous()
 a=data['page_table']
 if a.dtype not in(torch.int32,torch.int64):
  a=a.to(torch.int32)
 a=a.contiguous()
 S3AO['pdl']=True
 return s3ao_ext.s3ao_v32k_run(qkv,data['k_cache'],data['v_cache'],a,data['seq_lens'].contiguous(),data['positions'].contiguous(),data['cache_loc'].contiguous(),b.reshape(-1).contiguous(),e.reshape(-1).contiguous(),float(c['sm_scale']*c['qk_scale_factor']),float(cx_v32k_math.log2(float(c['rope_theta']))),int(c['window']),float(c['kv_scale'])==1.0)
S2B_ROUTES=tuple((T,l,s3ao_prepare_o128,s3ao_run_o128)if(T,l)==(128,'o')else((T,l,s3ao_prepare_o256,s3ao_run_o256)if(T,l)==(256,'o')else(T,l,p,r))for T,l,p,r in S2B_ROUTES)
def s2b_prepare(weights,state):
 a={}
 for T,b,c,run in S2B_ROUTES:
  try:
   st=c(weights[b])
  except Exception:
   st=None
  torch.cuda.synchronize()
  if st is not None:
   a[(T,b)]=(lambda x,run=run,st=st:run(x,st))
 state['s2b']=a
def s2b_route(state,tokens,layer):
 return state['s2b'].get((tokens,layer))
def s2b_pool_route(ffn_input,data,state):
 tokens=ffn_input.shape[0]
 c,e=s2b_route(state,tokens,'pooler'),s2b_route(state,tokens,'router')
 if c is None or e is None:
  return None
 a=e(ffn_input)
 b=c(ffn_input)
 return _s2g_route_norm2(a,b,state,data['local_start'])
b1t_r4=gl.constexpr("""{
red.global.add.noftz.v4.bf16x2 [$4], {$12, $13, $14, $15};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
b1t_r4c=gl.constexpr("=r,=r,=r,=r,l,l,l,l,l,l,l,l,r,r,r,r")
@gluon.jit
def b1t_zero(O,CNT,okb,pn,sp,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr):
 if sp==0:
  Z:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[1,1],[1,0])
  zr=gl.expand_dims(gl.arange(0,128,layout=gl.SliceLayout(0,Z)),0)
  zero_o=gl.zeros([8,128],gl.bfloat16,layout=Z)
  for t0 in gl.static_range(0,BT,8):
   t=gl.expand_dims(t0+gl.arange(0,8,layout=gl.SliceLayout(1,Z)),1)
   gl.store(O+t*N+pn*128+zr,zero_o)
  gl.barrier()
  gl.atomic_add(CNT+pn,64-2*S,sem='release')
 A:gl.constexpr=64-2*S
 c=gl.atomic_add(CNT+pn,0,sem='acquire')
 while(c&63)<A:
  c=gl.atomic_add(CNT+pn,0,sem='acquire')
 mbarrier.arrive(okb,count=1)
@gluon.jit
def b1t_off(s,S:gl.constexpr,E:gl.constexpr):
 odd=s%2
 if S%2==1:
  o=odd*E*(1-(s==S).to(gl.int32))-(s==S-1).to(gl.int32)*E
 else:
  o=odd*E
 return o
def b1t_hoff(s,S,E):
 a=s%2
 if S%2==1:
  return a*E*(0 if s==S else 1)-(E if s==S-1 else 0)
 return a*E
@gluon.jit
def b1t_red(stg,v,OADDR,pn,cid:gl.constexpr,T0:gl.constexpr,N:gl.constexpr):
 stg.store(v)
 gl.barrier()
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 ro=pn*128+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 for c in gl.static_range(0,64,16):
  vv=stg.slice(c,16,dim=1).load(rl)
  to=T0+c+gl.arange(0,16,layout=gl.SliceLayout(0,rl))
  offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
  addr=OADDR+offs.to(gl.int64)*2
  gl.inline_asm_elementwise(b1t_r4,b1t_r4c,[addr,vv],dtype=gl.bfloat16,is_pure=False,pack=8)
 gl.barrier()
@gluon.jit
def b1t_load(xdesc,wd128,wd64,xs,ws,ready,empty,pn,sh0,nsh,nso,ps,pl,pe,lng,BT:gl.constexpr,STAGES:gl.constexpr):
 NBF:gl.constexpr=BT*64*2+128*64*2
 NBH:gl.constexpr=BT*64*2+64*64*2
 for it in range(STAGES,nsh+nso):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  r=pn*128
  if it<nsh:
   mbarrier.expect(ready.index(s),NBF)
   tma.async_load(wd128,[r,(sh0+it)*64],ready.index(s),ws.index(s))
   tma.async_load(xdesc,[0,(sh0+it)*64],ready.index(s),xs.index(s))
  else:
   q=it-nsh
   inpre=(q<pl).to(gl.int32)
   kb2=inpre*(ps+q)+(1-inpre)*(pe+q-pl)
   mbarrier.expect(ready.index(s),NBH)
   if lng==1:
    tma.async_load(wd64,[r+64,kb2*64],ready.index(s),ws.index(s).slice(64,64))
   else:
    tma.async_load(wd64,[r,kb2*64],ready.index(s),ws.index(s).slice(0,64))
   tma.async_load(xdesc,[0,kb2*64],ready.index(s),xs.index(s))
def b1t_spl(KB,S,E):
 g=[]
 for b in range(S):
  y=b1t_hoff(b,S,E)
  o1=b1t_hoff(b+1,S,E)
  a,j=abs(y),abs(o1)
  m,t=(b*KB)//S,((b+1)*KB)//S
  h=m+a
  e=t-j-h
  x=2*(a+j)
  B,z,A=m-a,2*a,t-j
  u=1-int(y<=0 and o1>=0)
  c=[h+it for it in range(e)]
  for q in range(x):
   c.append(B+q if q<z else A+q-z)
  g.append((e,c,u))
 return g
b1t_S=7
b1t_BT=256
b1t_ST=4
b1t_REGS=224
b1t_E=2
@gluon.jit
def b1t_cons(cid:gl.constexpr,xs,ws,xsh,wsh,stg,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 isl=1-(lng-cid)*(lng-cid)
 n_my=nsh+nso*isl
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 mbarrier.wait(hb,0)
 acc=warpgroup_mma(wsh.index(0).slice(64*cid,64),xsh.index(0).permute([1,0]),acc,is_async=True)
 mbarrier.wait(ready.index(0),0)
 acc=warpgroup_mma(wsh.index(1).slice(64*cid,64),xsh.index(1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=1,deps=(acc,))
 for j in range(1,n_my):
  s=j%STAGES
  mbarrier.wait(ready.index(s),(j//STAGES)&1)
  acc=warpgroup_mma(ws.index(s).slice(64*cid,64),xs.index(s).permute([1,0]),acc,is_async=True)
  acc=warpgroup_mma_wait(num_outstanding=1,deps=(acc,))
  sq=(j+STAGES-1)%STAGES
  mbarrier.arrive(empty.index(sq),count=1)
  if j-1>=nsh:
   mbarrier.arrive(empty.index(sq),count=1)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 if isl==0:
  mbarrier.arrive(empty.index((nsh-1)%STAGES),count=1)
 v=acc.to(gl.bfloat16)
 h0,h1=gl.split(v.reshape([64,2,128]).permute([0,2,1]))
 q0,q1=gl.split(h0.reshape([64,2,64]).permute([0,2,1]))
 q2,q3=gl.split(h1.reshape([64,2,64]).permute([0,2,1]))
 mbarrier.wait(okb,0)
 b1t_red(stg,q0,OADDR,pn,cid,0,N)
 b1t_red(stg,q1,OADDR,pn,cid,64,N)
 b1t_red(stg,q2,OADDR,pn,cid,128,N)
 b1t_red(stg,q3,OADDR,pn,cid,192,N)
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def b1t_c0(xs,ws,xsh,wsh,stg0,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 b1t_cons(0,xs,ws,xsh,wsh,stg0,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES)
@gluon.jit
def b1t_c1(xs,ws,xsh,wsh,stg1,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 b1t_cons(1,xs,ws,xsh,wsh,stg1,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES)
@gluon.jit
def b1t_k(xdesc,xdh,wd128,wd64,wdh,O,OADDR,CNT,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,REGS:gl.constexpr,E:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB:gl.constexpr=K//64
 NT:gl.constexpr=N//128
 o0=b1t_off(sp,S,E)
 a0=(o0*o0)//E
 b0=(sp*KB)//S
 sh0=b0+a0
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 ws=gl.allocate_shared_memory(gl.bfloat16,[STAGES,128,64],wd128.layout)
 sl:gl.constexpr=gl.SwizzledSharedLayout(8,1,8,order=[0,1])
 stg0=gl.allocate_shared_memory(gl.bfloat16,[64,64],sl)
 stg1=gl.allocate_shared_memory(gl.bfloat16,[64,64],sl)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 okb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 hb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 wsh=ws._reinterpret(gl.bfloat16,[2*STAGES,128,32],wdh.layout)
 xsh=xs._reinterpret(gl.bfloat16,[2*STAGES,BT,32],xdh.layout)
 mbarrier.init(hb,count=1)
 mbarrier.init(ready.index(0),count=1)
 fence_async_shared()
 NBQ:gl.constexpr=BT*32*2+128*32*2
 r0=pn*128
 mbarrier.expect(hb,NBQ)
 tma.async_copy_global_to_shared(wdh,[r0,sh0*64],hb,wsh.index(0))
 tma.async_copy_global_to_shared(xdh,[0,sh0*64],hb,xsh.index(0))
 mbarrier.expect(ready.index(0),NBQ)
 tma.async_copy_global_to_shared(wdh,[r0,sh0*64+32],ready.index(0),wsh.index(1))
 tma.async_copy_global_to_shared(xdh,[0,sh0*64+32],ready.index(0),xsh.index(1))
 for i in gl.static_range(1,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=2)
 mbarrier.init(okb,count=1)
 fence_async_shared()
 NBF:gl.constexpr=BT*64*2+128*64*2
 for i in gl.static_range(1,STAGES):
  mbarrier.expect(ready.index(i),NBF)
  tma.async_copy_global_to_shared(wd128,[r0,(sh0+i)*64],ready.index(i),ws.index(i))
  tma.async_copy_global_to_shared(xdesc,[0,(sh0+i)*64],ready.index(i),xs.index(i))
 o1=b1t_off(sp+1,S,E)
 a1=(o1*o1)//E
 b1=((sp+1)*KB)//S
 nsh=b1-a1-sh0
 nso=2*(a0+a1)
 ps=b0-a0
 pl=2*a0
 pe=b1-a1
 lng=1-((o0<=0)&(o1>=0)).to(gl.int32)
 gl.warp_specialize([(b1t_c0,(xs,ws,xsh,wsh,stg0,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES)),(b1t_c1,(xs,ws,xsh,wsh,stg1,ready,empty,hb,okb,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES)),(b1t_load,(xdesc,wd128,wd64,xs,ws,ready,empty,pn,sh0,nsh,nso,ps,pl,pe,lng,BT,STAGES)),(b1t_zero,(O,CNT,okb,pn,sp,N,BT,S))],[4,1,1],[REGS,40,64])
def b1t_run(x,st):
 n,k=st['n'],st['k']
 out=torch.empty((b1t_BT,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[b1t_BT,64],st['xlay'])
 b=TensorDescriptor.from_tensor(x,[b1t_BT,32],st['hlay'])
 b1t_k[(n//128,b1t_S)](a,b,st['wd128'],st['wd64'],st['wdh'],out,out.data_ptr(),st['cnt'],n,k,b1t_BT,b1t_S,b1t_ST,b1t_REGS,b1t_E,num_warps=4)
 return out[:x.shape[0]]
def b1t_prep(w):
 w=w[:2304].contiguous()
 n,k=w.shape
 m=w.device
 S,E,g,j=b1t_S,b1t_E,k//64,n//128
 e=b1t_ks[0]
 if not(n%128==0 and k%64==0 and 2*S<64 and j*S<=torch.cuda.get_device_properties(m).multi_processor_count and j<=18 and e is not None and e.dtype==torch.int32 and e.numel()==1024):
  return None
 b=torch.zeros(g,2,dtype=torch.int32)
 for c,a,u in b1t_spl(g,S,E):
  if c<b1t_ST or len(a)<=c or min(a)<0 or max(a)>=g:
   return None
  for i,t in enumerate(a):
   if i<c:
    b[t]+=1
   else:
    b[t,u]+=1
 if not bool((b==1).all()):
  return None
 lay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 hlay=gl.NVMMASharedLayout(swizzle_byte_width=64,element_bitwidth=16,rank=2)
 D=TensorDescriptor.from_tensor
 st=dict(n=n,k=k,xlay=lay,hlay=hlay,wd128=D(w,[128,64],lay),wd64=D(w,[64,64],lay),wdh=D(w,[128,32],hlay),cnt=e[1006:])
 h=w.float()
 q=lambda xx:b1t_run(xx,st)
 ok=cx_p_check_pooler256b(q,h,k)and cx_p_check_pooler256b(q,h,k)
 del h
 torch.cuda.synchronize()
 return st if ok else None
b1t_ks=[None]
_b1t_s2bp=s2b_prepare
def s2b_prepare(weights,state):
 b1t_ks[0]=state.get('cxT256',{}).get('t9t',{}).get('kscnt')
 _b1t_s2bp(weights,state)
 b1t_ks[0]=None
S2B_ROUTES=S2B_ROUTES+((256,'qkv_gate',b1t_prep,b1t_run),)
q16b_red4=gl.constexpr("""{
red.global.add.noftz.v4.bf16x2 [$4], {$12, $13, $14, $15};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
q32h_red4=gl.constexpr("""{
red.global.add.noftz.v4.f16x2 [$4], {$12, $13, $14, $15};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
@gluon.jit
def s3q_coal_epi_b(acc,zb,OADDR,CNT,pn,cid:gl.constexpr,N:gl.constexpr,BT:gl.constexpr):
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 v=gl.convert_layout(acc.to(gl.bfloat16),rl)
 ro=pn*192+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*2
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(q16b_red4,"=r,=r,=r,=r,l,l,l,l,l,l,l,l,r,r,r,r",[addr,v],dtype=gl.bfloat16,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def s3q_coal_epi_h(acc,zb,OADDR,CNT,pn,cid:gl.constexpr,N:gl.constexpr,BT:gl.constexpr):
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 v=gl.convert_layout(acc.to(gl.float16),rl)
 ro=pn*192+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*2
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(q32h_red4,"=r,=r,=r,=r,l,l,l,l,l,l,l,l,r,r,r,r",[addr,v],dtype=gl.float16,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def s3q_cons32c(cid:gl.constexpr,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,EMAX:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,n_it-TAIL):
  acc=cx_nd_step_qkv_gate32h(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 for j in range(n_it-TAIL,n_it):
  acc=cx_nd_step_qkv_gate32h(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dc.slice(0,EMAX,dim=1),xgs.slice(0,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 acc=warpgroup_mma(dc.slice(EMAX,EMAX,dim=1),xgs.slice(EMAX,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 s3q_coal_epi_h(acc,zb,OADDR,CNT,pn,cid,N,BT)
@gluon.jit
def s3q_cons16c(cid:gl.constexpr,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,n_it-2):
  acc=cx_n_step_qkv_gate16g(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 j0=n_it-2
 s0=j0%STAGES
 mbarrier.wait(ready.index(s0),(j0//STAGES)&1)
 w0=cx_n_dec_qkv_gate16g(wbig,wsm,s0,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w0,xs.index(s0).permute([1,0]),acc,is_async=True)
 acc,w0=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0])
 j1=n_it-1
 s1=j1%STAGES
 mbarrier.wait(ready.index(s1),(j1//STAGES)&1)
 w1=cx_n_dec_qkv_gate16g(wbig,wsm,s1,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w1,xs.index(s1).permute([1,0]),acc,is_async=True)
 acc,w1=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w1])
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dc.slice(0,EMAX,dim=1),xgs.slice(0,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 acc=warpgroup_mma(dc.slice(EMAX,EMAX,dim=1),xgs.slice(EMAX,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 s3q_coal_epi_b(acc,zb,OADDR,CNT,pn,cid,N,BT)
s2b_nd_cons_qkv_gate32h_s5qfix_b=s3q_cons32c
s2b_q16a_cons_qkv_gate16h_s5qfix_b=s3q_cons16c
@gluon.jit
def s3q_k_o16(X,P,EK,EW,O,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BN:gl.constexpr,BM:gl.constexpr,W:gl.constexpr,EMAX:gl.constexpr,STAGES:gl.constexpr,GAT:gl.constexpr,NACC:gl.constexpr):
 BK:gl.constexpr=128
 H:gl.constexpr=64
 mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[W,1],instr_shape=[16,8])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=16)
 lb:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=16)
 cpw:gl.constexpr=gl.BlockedLayout([1,16],[8,4],[W,1],[1,0])
 cpx:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[W,1],[1,0])
 sw:gl.constexpr=gl.SwizzledSharedLayout(vec=16,per_phase=2,max_phase=8,order=[1,0])
 sx:gl.constexpr=gl.SwizzledSharedLayout(vec=8,per_phase=1,max_phase=8,order=[1,0])
 pn=gl.program_id(0)
 NIT:gl.constexpr=K//BK
 NT:gl.constexpr=N//BN
 TILE1:gl.constexpr=3*BN*H
 TSTR:gl.constexpr=NT*TILE1
 sma=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smb=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smn=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smx=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BM,BK],sx)
 cr=gl.arange(0,BN,layout=gl.SliceLayout(1,cpw))
 cc=gl.arange(0,H,layout=gl.SliceLayout(0,cpw))
 w_ptrs=P+pn*TILE1+gl.expand_dims(cr,1)*H+gl.expand_dims(cc,0)
 xr=gl.arange(0,BM,layout=gl.SliceLayout(1,cpx))
 xc=gl.arange(0,BK,layout=gl.SliceLayout(0,cpx))
 x_ptrs=X+gl.expand_dims(xr,1)*K+gl.expand_dims(xc,0)
 xrow_ok=gl.expand_dims(xr,1)<M
 for i in gl.static_range(STAGES-1):
  async_copy.async_copy_global_to_shared(sma.index(i),w_ptrs+i*TSTR)
  async_copy.async_copy_global_to_shared(smb.index(i),w_ptrs+i*TSTR+BN*H)
  async_copy.async_copy_global_to_shared(smn.index(i),w_ptrs+i*TSTR+2*BN*H)
 la2:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=2)
 lb2:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=2)
 rows_a=gl.arange(0,BN,layout=gl.SliceLayout(1,la2))
 tx=gl.arange(0,BM,layout=gl.SliceLayout(0,lb2))
 e_a=gl.arange(0,EMAX,layout=gl.SliceLayout(0,la2))
 e_b=gl.arange(0,EMAX,layout=gl.SliceLayout(1,lb2))
 ek_a=gl.load(EK+pn*EMAX+e_a)
 ek_b=gl.load(EK+pn*EMAX+e_b)
 original_a=gl.load(EW+pn*EMAX+e_a)
 s2b_gdc_wait()
 s2b_gdc_launch()
 for i in gl.static_range(STAGES-1):
  async_copy.async_copy_global_to_shared(smx.index(i),x_ptrs+i*BK,mask=xrow_ok)
  async_copy.commit_group()
 base=gl.full([BN,H],BASE7,gl.uint8,layout=la)
 acc0=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc1=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc2=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc3=gl.zeros([BN,BM],gl.float32,layout=mma)
 for it in gl.static_range(0,GAT):
  acc0,acc1,acc2,acc3=cx_o8r_step_o8e(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TSTR,BN,H,BK,la,lb,NACC)
 xe_mask=(gl.expand_dims(tx,0)<M)&(gl.expand_dims(e_b,1)>=0)
 xk=gl.load(X+gl.expand_dims(tx,0)*K+gl.expand_dims(ek_b&0xFFFF,1),mask=xe_mask,other=0.0)
 for it in gl.static_range(GAT,NIT):
  acc0,acc1,acc2,acc3=cx_o8r_step_o8e(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TSTR,BN,H,BK,la,lb,NACC)
 async_copy.wait_group(0)
 hit=gl.expand_dims(rows_a,1)==gl.expand_dims(ek_a>>16,0)
 zero=gl.zeros([BN,EMAX],gl.bfloat16,layout=la2)
 a_original=gl.where(hit,gl.expand_dims(original_a,0),zero)
 placeholder=gl.full([BN,EMAX],BASE7<<8,gl.uint16,layout=la2).to(gl.bfloat16,bitcast=True)
 a_placeholder=gl.where(hit,placeholder,zero)
 main=(acc0+acc1)+(acc2+acc3)
 removed=mma_v2(a_placeholder,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 restored=mma_v2(a_original,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 acc=(main-removed)+restored
 ro=pn*BN+gl.arange(0,BN,layout=gl.SliceLayout(1,mma))
 to=gl.arange(0,BM,layout=gl.SliceLayout(0,mma))
 omask=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 gl.store(O+gl.expand_dims(to,0)*N+gl.expand_dims(ro,1),acc.to(gl.bfloat16),mask=omask)
def s3q_launch_o16(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 c,W,b,e,a=st['cfg']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 s3q_k_o16[(n//c,)](x,st['p'],st['ek'],st['ew'],out,st['v0'],m,st['base7'],n,k,c,16,W,st['emax'],a,e,b,num_warps=W,enable_fp_fusion=False,launch_pdl=True)
 return out
def s3q_prepare_o16(w):
 st=cand_prepare_o16e(w)
 g=torch.Generator(device=w.device)
 g.manual_seed(5310)
 for m in(16,9,13,15):
  x=torch.randn(m,st['k'],generator=g,device=w.device).to(torch.bfloat16)
  if not torch.equal(s3q_launch_o16(x,st),cx_o16r_run_o16e(x,st)):
   return st
 for m in(16,15,9,10,11,12,13,14,16):
  s3q_launch_o16(torch.zeros((m,st['k']),device=w.device,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 st['s3q']=True
 return st
def s3q_run_o16(x,st):
 return s3q_launch_o16(x,st)if st.get('s3q')else cx_o16r_run_o16e(x,st)
S2B_ROUTES=tuple((T,l,s3q_prepare_o16,s3q_run_o16)if(T,l)==(16,'o')else(T,l,p,r)for T,l,p,r in S2B_ROUTES)
S3Q_O32_TRIGW=0
@gluon.jit
def s3q_k_o32(xdesc,xdesc2,wdesc,wdesc2,O,M,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,CH:gl.constexpr,TRIGW:gl.constexpr):
 if not TRIGW:
  s2b_gdc_launch()
 pn=gl.program_id(0)
 KB:gl.constexpr=K//64
 NC:gl.constexpr=KB//CH
 HC:gl.constexpr=CH//2
 xl2:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 ws=gl.allocate_shared_memory(gl.bfloat16,[NC,CH*64,64],wdesc.layout)
 xs=gl.allocate_shared_memory(gl.bfloat16,[NC,CH*BT,64],xl2)
 bars=gl.allocate_shared_memory(gl.int64,[8,1],mbarrier.MBarrierLayout())
 for c in gl.static_range(NC+1):
  mbarrier.init(bars.index(c),count=1)
 fence_async_shared()
 NB:gl.constexpr=CH*64*64*2+CH*BT*64*2
 NBH:gl.constexpr=HC*64*64*2+HC*BT*64*2
 cl:gl.constexpr=NC-1
 ccl=(cl+pn)%NC
 wl=ws.index(cl)
 xr3=xs.index(cl)._reinterpret(gl.bfloat16,[CH,BT,64],xdesc.layout)
 for c in gl.static_range(NC-1):
  cc=(c+pn)%NC
  mbarrier.expect(bars.index(c),NB)
  tma.async_load(wdesc,[(pn*KB+cc*CH)*64,0],bars.index(c),ws.index(c))
 mbarrier.expect(bars.index(cl),NBH)
 tma.async_load(wdesc2,[(pn*KB+ccl*CH)*64,0],bars.index(cl),wl.slice(0,HC*64))
 mbarrier.expect(bars.index(cl+1),NBH)
 tma.async_load(wdesc2,[(pn*KB+ccl*CH+HC)*64,0],bars.index(cl+1),wl.slice(HC*64,HC*64))
 s2b_gdc_wait()
 if TRIGW:
  s2b_gdc_launch()
 for c in gl.static_range(NC-1):
  cc=(c+pn)%NC
  tma.async_load(xdesc,[cc*CH,0,0],bars.index(c),xs.index(c)._reinterpret(gl.bfloat16,[CH,BT,64],xdesc.layout))
 tma.async_load(xdesc2,[ccl*CH,0,0],bars.index(cl),xr3.slice(0,HC))
 tma.async_load(xdesc2,[ccl*CH+HC,0,0],bars.index(cl+1),xr3.slice(HC,HC))
 ol:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 ro=pn*64+gl.arange(0,64,layout=gl.SliceLayout(1,ol))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,ol))
 msk=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 optr=O+gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for c in gl.static_range(NC-1):
  mbarrier.wait(bars.index(c),0)
  for j in gl.static_range(CH):
   acc=warpgroup_mma(ws.index(c).slice(64*j,64),xs.index(c).slice(BT*j,BT).permute([1,0]),acc,is_async=True)
 mbarrier.wait(bars.index(cl),0)
 for j in gl.static_range(HC):
  acc=warpgroup_mma(wl.slice(64*j,64),xs.index(cl).slice(BT*j,BT).permute([1,0]),acc,is_async=True)
 mbarrier.wait(bars.index(cl+1),0)
 for j in gl.static_range(HC,CH):
  acc=warpgroup_mma(wl.slice(64*j,64),xs.index(cl).slice(BT*j,BT).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 v=gl.convert_layout(acc.to(gl.bfloat16),ol)
 gl.store(optr,v,mask=msk)
def s3q_launch_o32(x,st):
 m,k=x.shape
 n=st['n']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 c=x.view(m,k//64,64).permute(1,0,2)
 b=TensorDescriptor.from_tensor(c,[cx_o32t_CH_o32s45a,cx_o32t_BT_o32s45a,64],st['xlay3'])
 a=TensorDescriptor.from_tensor(c,[cx_o32t_CH_o32s45a//2,cx_o32t_BT_o32s45a,64],st['xlay3'])
 s3q_k_o32[(n//64,)](b,a,st['wdesc'],st['wdesc2'],out,m,n,k,cx_o32t_BT_o32s45a,cx_o32t_CH_o32s45a,S3Q_O32_TRIGW,num_warps=4,launch_pdl=True)
 return out
def s3q_prepare_o32(w):
 st=cand_prepare_o32s45a(w)
 g=torch.Generator(device=w.device)
 g.manual_seed(5309)
 for m in(32,17,31,24):
  x=torch.randn(m,st['k'],generator=g,device=w.device).to(torch.bfloat16)
  if not torch.equal(s3q_launch_o32(x,st),cx_o32t_launch_o32s45a(x,st)):
   return st
 for m in range(17,33):
  s3q_launch_o32(torch.zeros((m,st['k']),device=w.device,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 st['s3q']=True
 return st
def s3q_run_o32(x,st):
 return s3q_launch_o32(x,st)if st.get('s3q')else cx_o32t_launch_o32s45a(x,st)
S2B_ROUTES=tuple((T,l,s3q_prepare_o32,s3q_run_o32)if(T,l)==(32,'o')else(T,l,p,r)for T,l,p,r in S2B_ROUTES)
s3q_red4f=gl.constexpr("""{
red.global.add.v4.f32 [$4], {$8, $9, $10, $11};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
@gluon.jit
def s3q_q8f_exc(X,EK,EW,O,CNT,ZT,dc0,dc1,dc2,xgs,excb,zb,M,v0,pn,sp,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,EMAX:gl.constexpr):
 if s2s8_TRIG:
  s2s_gdc_trigger()
 tkt=gl.atomic_add(ZT+pn,1,sem='relaxed')
 if tkt%S==0:
  Z:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[2,1],[1,0])
  zt=gl.expand_dims(gl.arange(0,8,layout=gl.SliceLayout(1,Z)),1)
  zc=gl.expand_dims(gl.arange(0,64,layout=gl.SliceLayout(0,Z)),0)
  zero_o=gl.zeros([8,64],gl.float32,layout=Z)
  for c0 in gl.static_range(0,192,64):
   gl.store(O+zt*N+(pn*192+c0)+zc,zero_o)
  gl.barrier()
  gl.atomic_add(CNT+pn,64-3*S,sem='release')
 E2:gl.constexpr=2*EMAX
 L:gl.constexpr=gl.BlockedLayout([1,1],[1,32],[2,1],[1,0])
 TB:gl.constexpr=min(BT,1024//E2)
 eb=pn*S+sp
 e2=gl.arange(0,E2,layout=gl.SliceLayout(0,L))
 ei=e2&(EMAX-1)
 ek=gl.load(EK+eb*EMAX+ei)
 actual=gl.load(EW+eb*EMAX+ei).to(gl.bfloat16)
 dv=gl.where(actual.to(gl.float32)!=v0,gl.where(e2<EMAX,(-v0).to(gl.bfloat16),actual),0.0).to(gl.bfloat16)
 dve=gl.expand_dims(dv,0)
 rlx=gl.expand_dims(ek>>16,0)
 kk=gl.expand_dims(ek&0xFFFF,0)
 valid=gl.expand_dims(actual.to(gl.float32)!=v0,0)
 zero=gl.zeros([16,E2],gl.bfloat16,layout=L)
 for r0 in gl.static_range(0,64,16):
  rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
  dc0.slice(r0,16).store(gl.where(rows==rlx,dve,zero))
  dc1.slice(r0,16).store(gl.where((rows+64)==rlx,dve,zero))
  dc2.slice(r0,16).store(gl.where((rows+128)==rlx,dve,zero))
 for t0 in gl.static_range(0,BT,TB):
  t=gl.expand_dims(t0+gl.arange(0,TB,layout=gl.SliceLayout(1,L)),1)
  xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0)
  xgs.slice(t0,TB).store(xg)
 fence_async_shared()
 gl.barrier()
 mbarrier.arrive(excb,count=1)
 A:gl.constexpr=64-3*S
 cv=gl.atomic_add(CNT+pn,0,sem='acquire')
 while(cv&63)<A:
  cv=gl.atomic_add(CNT+pn,0,sem='acquire')
 gl.barrier()
 mbarrier.arrive(zb,count=1)
@gluon.jit
def s3q_q8f_cons(cid:gl.constexpr,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 if s2s8_TRIG:
  s2s_gdc_trigger()
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,n_it):
  acc=s2s8_cx_rn8_step_qkv_gate8g(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dc.slice(0,EMAX,dim=1),xgs.slice(0,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 acc=warpgroup_mma(dc.slice(EMAX,EMAX,dim=1),xgs.slice(EMAX,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 rl:gl.constexpr=gl.BlockedLayout([4,1],[16,2],[1,4],[0,1])
 v=gl.convert_layout(acc,rl)
 ro=pn*192+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*4
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(s3q_red4f,"=r,=r,=r,=r,l,l,l,l,r,r,r,r",[addr,v],dtype=gl.int32,is_pure=False,pack=4)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def s3q_q8f_c0(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 s3q_q8f_cons(0,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)
@gluon.jit
def s3q_q8f_c1(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 s3q_q8f_cons(1,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)
@gluon.jit
def s3q_q8f_c2(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr):
 s3q_q8f_cons(2,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)
@gluon.jit
def s3q_k_qkv8f(xdesc,bdesc,sdesc,X,EK,EW,O,OADDR,CNT,ZT,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,NT:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB:gl.constexpr=K//64
 G:gl.constexpr=NT*S
 gid=sp*NT+pn
 kb0=(sp*KB)//S
 n_it=((sp+1)*KB)//S-kb0
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 wbig=gl.allocate_shared_memory(gl.uint8,[STAGES,64,256],bdesc.layout)
 wsm=gl.allocate_shared_memory(gl.uint8,[STAGES,8,256],sdesc.layout)
 E2:gl.constexpr=2*EMAX
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,EMAX*2),element_bitwidth=16,rank=2)
 dc0=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc1=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc2=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 xgs=gl.allocate_shared_memory(gl.bfloat16,[BT,E2],d_l)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  mbarrier.init(empty.index(i),count=3)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 fence_async_shared()
 NB:gl.constexpr=BT*64*2+9*2048
 for i in gl.static_range(STAGES):
  ok=i<n_it
  r=(i*G+gid)*72
  mbarrier.expect(ready.index(i),NB,pred=ok)
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(i),wbig.index(i),pred=ok)
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(i),wsm.index(i),pred=ok)
  tma.async_copy_global_to_shared(xdesc,[0,(kb0+i)*64],ready.index(i),xs.index(i),pred=ok)
 gl.warp_specialize([(s3q_q8f_c0,(xs,wbig,wsm,dc0,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)),(s3q_q8f_c1,(xs,wbig,wsm,dc1,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)),(s3q_q8f_c2,(xs,wbig,wsm,dc2,xgs,ready,empty,excb,zb,n_it,OADDR,CNT,pn,BASE7,N,BT,STAGES,EMAX)),(s2s8_cx_tz8_load_qkv_gate8e,(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G,BT,STAGES)),(s3q_q8f_exc,(X,EK,EW,O,CNT,ZT,dc0,dc1,dc2,xgs,excb,zb,M,v0,pn,sp,N,K,BT,S,EMAX))],[4,4,1,2],[REGS,REGS,40,XREGS])
def s3q_q8f_run(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((s2s8_cx_tz8_BT_qkv_gate8e,n),device=x.device,dtype=torch.float32)
 a=TensorDescriptor.from_tensor(x,[s2s8_cx_tz8_BT_qkv_gate8e,64],st['xlay'])
 s3q_k_qkv8f[(n//s2s8_cx_tz8_RB_qkv_gate8e,s2s8_cx_tz8_S_qkv_gate8e)](a,st['bdesc'],st['sdesc'],x,st['ek'],st['ew'],out,out.data_ptr(),st['s3q_cnt'],st['s3q_zt'],st['v0'],m,st['base7'],n,k,s2s8_cx_tz8_BT_qkv_gate8e,s2s8_cx_tz8_S_qkv_gate8e,s2s8_cx_tz8_ST_qkv_gate8e,st['emax'],s2s8_cx_tz8_REGS_qkv_gate8e,s2s8_cx_tz8_XREGS_qkv_gate8e,n//s2s8_cx_tz8_RB_qkv_gate8e,num_warps=4)
 return out[:m]
def s3q_q8f_prepare(state):
 st=(state.get('s2s')or{}).get('qkv8')
 if st is None:
  return
 try:
  st['s3q_cnt']=torch.zeros(st['n']//s2s8_cx_tz8_RB_qkv_gate8e+1,device=st['TM'].device,dtype=torch.int32)
  st['s3q_zt']=torch.zeros(st['n']//s2s8_cx_tz8_RB_qkv_gate8e,device=st['TM'].device,dtype=torch.int64)
  w=state['dense']['qkv_gate'][:st['n']]
  g=torch.Generator(device=w.device)
  g.manual_seed(5323)
  for t in(8,8,1,5,8):
   x=torch.randn((t,st['k']),generator=g,device=w.device).to(torch.bfloat16)
   if t==5:
    x[:,::97]*=30.0
   a=x.double()@w.double().T
   y=s3q_q8f_run(x,st)
   b=s2s8_run(x,st)
   torch.cuda.synchronize()
   e=((y.double()-a).norm()/a.norm()).item()
   eb=((y.to(torch.bfloat16).float()-b.float()).norm()/b.float().norm()).item()
   if not(y.dtype==torch.float32 and e<1e-5 and eb<4e-3 and torch.isfinite(y).all().item()):
    raise RuntimeError('s3q q8f: check failed %g %g'%(e,eb))
  st['s3q_q8f']=True
 except Exception:
  st.pop('s3q_q8f',None)
 torch.cuda.synchronize()
QP_V1F={'on':True}
def s3q_q8f_ok(c):
 return(c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64 and c['q_len']==8 and c['batch']==1 and(c['window']>0 or QP_V1F['on']))
def s3q_q8f_route(r,data,state):
 x=data['attn_input']
 if r is not None or x.shape[0]!=8 or not s3q_q8f_ok(data['config']):
  return r
 st=(state.get('s2s')or{}).get('qkv8')
 if st is None or not st.get('s3q_q8f')or x.dtype!=torch.bfloat16 or not x.is_contiguous():
  return r
 return lambda xx:s3q_q8f_run(xx,st)
from torch.utils.cpp_extension import load_inline as _s2g_load_inline
import hashlib as _s2g_hashlib
import os as _s2g_os
import tempfile as _s2g_tempfile
S2G_CUDA=r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace s2g{

#define S2G_DEV __device__ __forceinline__

S2G_DEV void pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}S2G_DEV void pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}S2G_DEV void prefetch_l2(const void*p){asm volatile("prefetch.global.L2 [%0];"::"l"(p):"memory");}S2G_DEV void discard_l2(const void*p){asm volatile("discard.global.L2 [%0], 128;"::"l"(p):"memory");}S2G_DEV uint4 ldw(const void*p){uint4 r;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p):"memory");return r;}S2G_DEV uint4 lda(const void*p){uint4 r;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p):"memory");return r;}S2G_DEV float lo_f(uint32_t u){return __uint_as_float(u<<16);}S2G_DEV float hi_f(uint32_t u){return __uint_as_float(u&0xffff0000u);}S2G_DEV float bf_get(const uint4&v,int j){const uint32_t w=(j>>1)==0?v.x:(j>>1)==1?v.y:(j>>1)==2?v.z:v.w;return(j&1)?hi_f(w):lo_f(w);}S2G_DEV float f_get(const uint4&v,int j){return __uint_as_float(j==0?v.x:j==1?v.y:j==2?v.z:v.w);
}S2G_DEV float rbf(float x){return __bfloat162float(__float2bfloat16_rn(x));}S2G_DEV uint32_t pack_bf2(float a,float b){__nv_bfloat162 h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}S2G_DEV uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}S2G_DEV float warp_sum(float v){
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}struct BndArgs{const void*branch;const float*stream;__nv_bfloat16*out;float*new_stream;float*router;const __nv_bfloat16*post_w;const __nv_bfloat16*pre_w;const float*alpha;const float*beta;float post_eps,pre_eps;int rows;int dis;int dqn[2];const char*dq[2];};template<int C,int NT,int R,bool IS,bool ROUTER,bool EARLY,bool XB,bool DIS=false>__global__ void __launch_bounds__(NT)bnd_kernel(const __grid_constant__ BndArgs a){constexpr int H=8192;constexpr int P=H/(C*NT*8);static_assert(P>=1&&H%(C*NT*8)==0&&4*R<=NT,"bad config");constexpr int NW=NT/32;const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;int rank=0;if constexpr(C>1)asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));const int row0=(blockIdx.x/C)*R;const int nrows=min(R,a.rows-row0);__shared__ float wsum[4*R][NW];__shared__ __align__(16)float tot[R][4];__shared__ __align__(16)float part[C][R][4];__shared__ __align__(8)uint64_t bar;if constexpr(C>1){if(tid==0){asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
::"r"(smem_u32(&bar)):"memory");asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(smem_u32(&bar)),"r"((C-1)*R*16):"memory");asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");}uint4 prew[P],postw[IS?P:1],al[P][2],be[P][2],st[P][R][2],br[P][R][XB?2:1];
#pragma unroll
for(int k=0;k<P;++k){const int idx=(rank*NT+tid+k*C*NT)*8;prew[k]=ldw(a.pre_w+idx);if constexpr(IS)postw[k]=ldw(a.post_w+idx);al[k][0]=ldw(a.alpha+idx);al[k][1]=ldw(a.alpha+idx+4);be[k][0]=ldw(a.beta+idx);be[k][1]=ldw(a.beta+idx+4);
#pragma unroll
for(int j=0;j<R;++j){if(j<nrows){const float*sp=a.stream+(size_t)(row0+j)*H+idx;if constexpr(EARLY){st[k][j][0]=lda(sp);st[k][j][1]=lda(sp+4);}else{prefetch_l2(sp);}}}}pdl_wait();pdl_trigger();
#pragma unroll
for(int k=0;k<P;++k){const int idx=(rank*NT+tid+k*C*NT)*8;
#pragma unroll
for(int j=0;j<R;++j){if(j<nrows){if constexpr(!EARLY){const float*sp=a.stream+(size_t)(row0+j)*H+idx;st[k][j][0]=lda(sp);st[k][j][1]=lda(sp+4);}if constexpr(XB){const float*bp=static_cast<const float*>(a.branch)+(size_t)(row0+j)*H+idx;br[k][j][0]=lda(bp);br[k][j][XB?1:0]=lda(bp+4);}else{br[k][j][0]=lda(static_cast<const __nv_bfloat16*>(a.branch)+(size_t)(row0+j)*H+idx);}}else{st[k][j][0]=st[k][j][1]=br[k][j][0]=br[k][j][XB?1:0]=make_uint4(0u,0u,0u,0u);}}}float v[P][R][8],r[P][R][8];float s[R][4];
#pragma unroll
for(int j=0;j<R;++j)s[j][0]=s[j][1]=s[j][2]=s[j][3]=0.f;
#pragma unroll
for(int k=0;k<P;++k){
#pragma unroll
for(int j=0;j<R;++j){
#pragma unroll
for(int e=0;e<8;++e){float x=XB?rbf(f_get(br[k][j][(e>>2)&(XB?1:0)],e&3)):bf_get(br[k][j][0],e);if constexpr(IS)x=rbf(x*bf_get(postw[k],e));const float rr=f_get(al[k][e>>2],e&3)*f_get(st[k][j][e>>2],e&3);const float m=f_get(be[k][e>>2],e&3)*x;s[j][0]=fmaf(x,x,s[j][0]);s[j][1]=fmaf(rr,rr,s[j][1]);s[j][2]=fmaf(rr,m,s[j][2]);s[j][3]=fmaf(m,m,s[j][3]);v[k][j][e]=x;r[k][j][e]=rr;}}}
#pragma unroll
for(int j=0;j<R;++j){
#pragma unroll
for(int q=0;q<4;++q){const float w=warp_sum(s[j][q]);if(lane==0)wsum[j*4+q][warp]=w;}}__syncthreads();if constexpr(DIS&&!XB){if((a.dis&1)&&(lane&7)==0){
#pragma unroll
for(int k=0;k<P;++k){const int idx=(rank*NT+tid+k*C*NT)*8;
#pragma unroll
for(int j=0;j<R;++j)if(j<nrows)discard_l2(static_cast<const __nv_bfloat16*>(a.branch)+(size_t)(row0+j)*H+idx);}}
#pragma unroll
for(int i=0;i<2;++i)if((a.dis>>(i+1))&1)for(int l=(int)blockIdx.x*NT+tid;l<a.dqn[i];l+=(int)gridDim.x*NT)discard_l2(a.dq[i]+(size_t)l*128);}if(tid<4*R){float t=0.f;
#pragma unroll
for(int w=0;w<NW;++w)t+=wsum[tid][w];(&tot[0][0])[tid]=t;}__syncthreads();float u[R][4];if constexpr(C>1){asm volatile("barrier.cluster.wait.aligned;":::"memory");for(int i=tid;i<C*R;i+=NT){const int peer=i/R,j=i-peer*R;if(peer!=rank){const float4 q=*reinterpret_cast<const float4*>(&tot[j][0]);uint32_t rd,rb;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rd):"r"(smem_u32(&part[rank][j][0])),"r"(peer));asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rb):"r"(smem_u32(&bar)),"r"(peer));asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(rd),"f"(q.x),"f"(q.y),"f"(q.z),"f"(q.w),"r"(rb):"memory");}}uint32_t ok=0;while(!ok){asm volatile("{\n\t.reg .pred p;\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t""selp.b32 %0, 1, 0, p;\n\t}":"=r"(ok):"r"(smem_u32(&bar)):"memory");}
#pragma unroll
for(int j=0;j<R;++j){u[j][0]=u[j][1]=u[j][2]=u[j][3]=0.f;
#pragma unroll
for(int c=0;c<C;++c){const float4 q=*reinterpret_cast<const float4*>(c==rank?&tot[j][0]:&part[c][j][0]);u[j][0]+=q.x;u[j][1]+=q.y;u[j][2]+=q.z;u[j][3]+=q.w;}}}else{
#pragma unroll
for(int j=0;j<R;++j){const float4 q=*reinterpret_cast<const float4*>(&tot[j][0]);u[j][0]=q.x;u[j][1]=q.y;u[j][2]=q.z;u[j][3]=q.w;}}constexpr float kInv=1.0f/H;
#pragma unroll
for(int j=0;j<R;++j){if(j>=nrows)continue;const float post_rstd=rsqrtf(u[j][0]*kInv+a.post_eps);const float pre_sum=fmaf(post_rstd,fmaf(post_rstd,u[j][3],2.0f*u[j][2]),u[j][1]);const float pre_rstd=rsqrtf(fmaxf(pre_sum,0.0f)*kInv+a.pre_eps);const size_t base=(size_t)(row0+j)*H;
#pragma unroll
for(int k=0;k<P;++k){const int idx=(rank*NT+tid+k*C*NT)*8;float ns[8],o[8];
#pragma unroll
for(int e=0;e<8;++e){const float normed=rbf(v[k][j][e]*post_rstd);const float upd=fmaf(f_get(be[k][e>>2],e&3),normed,r[k][j][e]);ns[e]=upd;o[e]=upd*pre_rstd*bf_get(prew[k],e);}uint4 ov;ov.x=pack_bf2(o[0],o[1]);ov.y=pack_bf2(o[2],o[3]);ov.z=pack_bf2(o[4],o[5]);ov.w=pack_bf2(o[6],o[7]);*reinterpret_cast<uint4*>(a.out+base+idx)=ov;*reinterpret_cast<float4*>(a.new_stream+base+idx)=make_float4(ns[0],ns[1],ns[2],ns[3]);*reinterpret_cast<float4*>(a.new_stream+base+idx+4)=make_float4(ns[4],ns[5],ns[6],ns[7]);if constexpr(ROUTER){*reinterpret_cast<float4*>(a.router+base+idx)=make_float4(o[0],o[1],o[2],o[3]);*reinterpret_cast<float4*>(a.router+base+idx+4)=make_float4(o[4],o[5],o[6],o[7]);}}}}template<int C,int NT,int R,bool IS,bool ROUTER,bool EARLY,bool XB=false,bool DIS=false>static void launch_bnd(const BndArgs&a,int T,bool pdl,cudaStream_t st){auto k=bnd_kernel<C,NT,R,IS,ROUTER,EARLY,XB,DIS>;if(C>8){static bool once=[&]{cudaFuncSetAttribute(k,cudaFuncAttributeNonPortableClusterSizeAllowed,1);return true;}();(void)once;
}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(((T+R-1)/R)*C);cfg.blockDim=dim3(NT);cfg.dynamicSmemBytes=0;cfg.stream=st;cudaLaunchAttribute at[2];int n=0;at[n].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[n].val.programmaticStreamSerializationAllowed=pdl?1:0;++n;if(C>1){at[n].id=cudaLaunchAttributeClusterDimension;at[n].val.clusterDim.x=C;at[n].val.clusterDim.y=1;at[n].val.clusterDim.z=1;++n;}cfg.attrs=at;cfg.numAttrs=n;cudaLaunchKernelEx(&cfg,k,a);}template<int C,int NT,int R>static bool dispatch_bnd(const BndArgs&a,int T,int c,int nt,int rr,int mode,bool pdl,cudaStream_t st){if(c!=C||nt!=NT||rr!=R)return false;switch(mode){case 0:launch_bnd<C,NT,R,false,false,false>(a,T,pdl,st);break;case 1:launch_bnd<C,NT,R,false,true,false>(a,T,pdl,st);break;case 2:launch_bnd<C,NT,R,false,false,true>(a,T,pdl,st);break;case 3:launch_bnd<C,NT,R,false,true,true>(a,T,pdl,st);break;case 4:launch_bnd<C,NT,R,true,false,false>(a,T,pdl,st);break;case 12:launch_bnd<C,NT,R,true,false,false,true>(a,T,pdl,st);break;default:return
false;}return true;}struct RNArgs{const void*x;int ldx;const float*lg;int ldl;int nq;int qs;const __nv_bfloat16*w;__nv_bfloat16*out;const float*bias;const int*start;float*rw;int*rids;int*rlocal;int trig_entry;int dis;int rows;int dxn[3];const char*dx[3];};S2G_DEV uint32_t ord(float f){const uint32_t b=__float_as_uint(f);return(b&0x80000000u)?~b:(b|0x80000000u);}template<bool ROUTE,bool XF32,int MAXQ,bool DIS=false>__global__ void __launch_bounds__(ROUTE?544:512)route_norm_kernel(const __grid_constant__ RNArgs a){constexpr bool STAGED=MAXQ>2;const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int t=blockIdx.x;if constexpr(DIS){if(t>=a.rows){pdl_wait();pdl_trigger();const int nth=((int)gridDim.x-a.rows)*544;
#pragma unroll
for(int i=0;i<3;++i)if((a.dis>>(i+1))&1)for(int l=(t-a.rows)*544+tid;l<a.dxn[i];l+=nth)discard_l2(a.dx[i]+(size_t)l*128);return;}}if(a.trig_entry)pdl_trigger();__shared__ float red[16];__shared__ __align__(16)float lgs[STAGED?16:1][STAGED?256:4];if(tid<512){const uint4 wv=lda(a.w+tid*8);pdl_wait();pdl_trigger();if constexpr(ROUTE&&STAGED){const int q=tid>>5;if(q<a.nq){const float*lp=a.lg+(size_t)q*a.qs+(size_t)t*a.ldl+lane*8;const uint4 u0=lda(lp),u1=lda(lp+4);*reinterpret_cast<uint4*>(&lgs[q][lane*8])=u0;*reinterpret_cast<uint4*>(&lgs[q][lane*8+4])=u1;}asm volatile("bar.arrive 2, 544;":::"memory");}float x[8];if constexpr(XF32){const float*xp=static_cast<const float*>(a.x)+(size_t)t*a.ldx+tid*8;const uint4 u0=lda(xp),u1=lda(xp+4);
#pragma unroll
for(int j=0;j<4;++j){x[j]=rbf(f_get(u0,j));x[4+j]=rbf(f_get(u1,j));}}else{const uint4 u=lda(static_cast<const __nv_bfloat16*>(a.x)+(size_t)t*a.ldx+tid*8);
#pragma unroll
for(int j=0;j<8;++j)x[j]=bf_get(u,j);}float ss=0.f;
#pragma unroll
for(int j=0;j<8;++j)ss=fmaf(x[j],x[j],ss);ss=warp_sum(ss);if(lane==0)red[warp]=ss;asm volatile("bar.sync 1, 512;":::"memory");float tot=0.f;
#pragma unroll
for(int w=0;w<16;++w)tot+=red[w];const float rstd=rsqrtf(tot*(1.0f/4096.0f)+1.0e-5f);float o[8];
#pragma unroll
for(int j=0;j<8;++j)o[j]=rbf(x[j]*rstd)*bf_get(wv,j);uint4 ov;ov.x=pack_bf2(o[0],o[1]);ov.y=pack_bf2(o[2],o[3]);ov.z=pack_bf2(o[4],o[5]);ov.w=pack_bf2(o[6],o[7]);*reinterpret_cast<uint4*>(a.out+(size_t)t*4096+tid*8)=ov;if constexpr(DIS&&XF32){if((a.dis&1)&&(tid&3)==0)discard_l2(static_cast<const float*>(a.x)+(size_t)t*a.ldx+tid*8);}}else if constexpr(ROUTE){const uint4 b0=lda(a.bias+lane*8),b1=lda(a.bias+lane*8+4);const int start=*a.start;pdl_wait();pdl_trigger();float lgt[8];if constexpr(STAGED){asm volatile("bar.sync 2, 544;":::"memory");
#pragma unroll
for(int j=0;j<8;++j)lgt[j]=lgs[0][lane*8+j];for(int q=1;q<a.nq;++q){
#pragma unroll
for(int j=0;j<8;++j)lgt[j]+=lgs[q][lane*8+j];}}else{const float*lp=a.lg+(size_t)t*a.ldl+lane*8;uint4 lq[2][2];lq[0][0]=lda(lp);lq[0][1]=lda(lp+4);if(a.nq>1){lq[1][0]=lda(lp+a.qs);lq[1][1]=lda(lp+a.qs+4);}
#pragma unroll
for(int j=0;j<8;++j){lgt[j]=f_get(lq[0][j>>2],j&3);if(a.nq>1)lgt[j]+=f_get(lq[1][j>>2],j&3);}}float sc[8],bs[8];
#pragma unroll
for(int j=0;j<8;++j){const float logit=lgt[j];sc[j]=__fdividef(1.0f,1.0f+__expf(-logit*0.1767766952966369f));bs[j]=sc[j]+(j<4?f_get(b0,j):f_get(b1,j-4));}if constexpr(DIS&&!STAGED){__syncwarp();if((a.dis&1)&&(lane&3)==0){const float*lp=a.lg+(size_t)t*a.ldl+lane*8;discard_l2(lp);if(a.nq>1)discard_l2(lp+a.qs);}}__shared__ __align__(16)float scs[256];*reinterpret_cast<float4*>(&scs[lane*8])=make_float4(sc[0],sc[1],sc[2],sc[3]);*reinterpret_cast<float4*>(&scs[lane*8+4])=make_float4(sc[4],sc[5],sc[6],sc[7]);uint32_t ky[8];int ix[8];
#pragma unroll
for(int j=0;j<8;++j){ky[j]=ord(bs[j]);ix[j]=lane*8+j;}
#define S2G_CE(p, q) { const bool sw = ky[q] > ky[p] || (ky[q] == ky[p] && ix[q] < ix[p]); const uint32_t tk = sw ? ky[q] : ky[p], uk = sw ? ky[p] : ky[q]; const int ti = sw ? ix[q] : ix[p], ui = sw ? ix[p] : ix[q]; ky[p] = tk; ky[q] = uk; ix[p] = ti; ix[q] = ui; }
S2G_CE(0,1)S2G_CE(2,3)S2G_CE(4,5)S2G_CE(6,7)S2G_CE(0,2)S2G_CE(1,3)S2G_CE(4,6)S2G_CE(5,7)S2G_CE(1,2)S2G_CE(5,6)S2G_CE(0,4)S2G_CE(3,7)S2G_CE(1,5)S2G_CE(2,6)S2G_CE(1,4)S2G_CE(3,6)S2G_CE(2,4)S2G_CE(3,5)S2G_CE(3,4)
#undef S2G_CE
int id[8];unsigned k0_[8];int j0_[8];
#pragma unroll
for(int i=0;i<8;i++){k0_[i]=ky[i];j0_[i]=ix[i];}bool tie_=false;
#pragma unroll
for(int k=0;k<8;k++){const unsigned best=__reduce_max_sync(0xffffffffu,ky[0]);const bool win=ky[0]==best;tie_|=__popc(__ballot_sync(0xffffffffu,win))>1;id[k]=(int)__reduce_min_sync(0xffffffffu,win?(unsigned)ix[0]:0xffffu);
#pragma unroll
for(int i=0;i<7;i++){ky[i]=win?ky[i+1]:ky[i];ix[i]=win?ix[i+1]:ix[i];}ky[7]=win?0u:ky[7];}if(tie_){
#pragma unroll
for(int k=0;k<8;k++){const unsigned best=__reduce_max_sync(0xffffffffu,k0_[0]);const unsigned wid=__reduce_min_sync(0xffffffffu,k0_[0]==best?(unsigned)j0_[0]:0xffffu);const bool win=(unsigned)j0_[0]==wid;
#pragma unroll
for(int i=0;i<7;i++){k0_[i]=win?k0_[i+1]:k0_[i];j0_[i]=win?j0_[i+1]:j0_[i];}k0_[7]=win?0u:k0_[7];id[k]=(int)wid;}}__syncwarp();float pk[8];
#pragma unroll
for(int s=0;s<8;++s)pk[s]=scs[id[s]];float sum=0.f;
#pragma unroll
for(int s=0;s<8;++s)sum+=pk[s];if(lane<8){float p=pk[0];int e=id[0];
#pragma unroll
for(int s=1;s<8;++s)if(lane==s){p=pk[s];e=id[s];}int loc=(e-start+256)%256;loc=loc<32?loc:-1;a.rw[t*8+lane]=__fdividef(p,sum+1.0e-15f);a.rids[t*8+lane]=e;a.rlocal[t*8+lane]=loc;}}}}int s2g_boundary(int64_t branch,int64_t stream,int64_t out,int64_t new_stream,int64_t router,int64_t post_w,int64_t pre_w,int64_t alpha,int64_t beta,double post_eps,double pre_eps,int64_t rows,int64_t c,int64_t nt,int64_t mode,bool pdl,int64_t cuda_stream){using namespace s2g;BndArgs a;a.branch=reinterpret_cast<const void*>(branch);a.stream=reinterpret_cast<const float*>(stream);a.out=reinterpret_cast<__nv_bfloat16*>(out);a.new_stream=reinterpret_cast<float*>(new_stream);a.router=(mode&1)?reinterpret_cast<float*>(router):nullptr;a.post_w=(mode&4)?reinterpret_cast<const __nv_bfloat16*>(post_w):nullptr;a.pre_w=reinterpret_cast<const __nv_bfloat16*>(pre_w);a.alpha=reinterpret_cast<const float*>(alpha);a.beta=reinterpret_cast<const float*>(beta);a.post_eps=(float)post_eps;a.pre_eps=(float)pre_eps;a.rows=(int)rows;a.dis=0;const int T=(int)rows,
ci=(int)c,ni=(int)nt,mi=(int)mode;if(T==0)return 0;cudaStream_t st=reinterpret_cast<cudaStream_t>(cuda_stream);
#define S2G_B(cc, nn) dispatch_bnd<cc, nn, 1>(a, T, ci, ni, 1, mi, pdl, st)
const bool ok=S2G_B(8,64)||S2G_B(8,128)||S2G_B(16,64);
#undef S2G_B
return ok?0:-1;}int s2g_route_norm(int64_t x,int64_t ldx,bool xf32,int64_t lg,int64_t ldl,int64_t nq,int64_t qs,int64_t w,int64_t out,int64_t bias,int64_t start,int64_t rw,int64_t rids,int64_t rlocal,int64_t rows,bool route,bool pdl,bool trig_entry,int64_t cuda_stream){using namespace s2g;RNArgs a;a.x=reinterpret_cast<const void*>(x);a.ldx=(int)ldx;a.lg=route?reinterpret_cast<const float*>(lg):nullptr;a.ldl=(int)ldl;a.nq=(int)nq;a.qs=(int)qs;a.w=reinterpret_cast<const __nv_bfloat16*>(w);a.out=reinterpret_cast<__nv_bfloat16*>(out);a.bias=route?reinterpret_cast<const float*>(bias):nullptr;a.start=route?reinterpret_cast<const int*>(start):nullptr;a.rw=route?reinterpret_cast<float*>(rw):nullptr;a.rids=route?reinterpret_cast<int*>(rids):nullptr;a.rlocal=route?reinterpret_cast<int*>(rlocal):nullptr;a.trig_entry=trig_entry?1:0;a.dis=0;if(route&&(nq<1||nq>16))return-1;if(rows==0)return 0;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)rows);cfg.blockDim=dim3(route?544:512);cfg.stream=reinterpret_cast<cudaStream_t>(cuda_stream);
cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=pdl?1:0;cfg.attrs=at;cfg.numAttrs=1;if(route&&nq<=2){if(xf32)cudaLaunchKernelEx(&cfg,route_norm_kernel<true,true,2>,a);else cudaLaunchKernelEx(&cfg,route_norm_kernel<true,false,2>,a);}else if(route){if(xf32)cudaLaunchKernelEx(&cfg,route_norm_kernel<true,true,16>,a);else cudaLaunchKernelEx(&cfg,route_norm_kernel<true,false,16>,a);}else if(xf32){cudaLaunchKernelEx(&cfg,route_norm_kernel<false,true,1>,a);}else{cudaLaunchKernelEx(&cfg,route_norm_kernel<false,false,1>,a);}return 0;}int s2g_route_norm_dc(int64_t x,int64_t ldx,int64_t lg,int64_t ldl,int64_t nq,int64_t qs,int64_t w,int64_t out,int64_t bias,int64_t start,int64_t rw,int64_t rids,int64_t rlocal,int64_t rows,bool pdl,int64_t dis,int64_t dx0,int64_t rb0,int64_t dx1,int64_t rb1,int64_t dx2,int64_t rb2,int64_t cuda_stream){using namespace s2g;RNArgs a;a.x=reinterpret_cast<const void*>(x);a.ldx=(int)ldx;a.lg=reinterpret_cast<const float*>(lg);
a.ldl=(int)ldl;a.nq=(int)nq;a.qs=(int)qs;a.w=reinterpret_cast<const __nv_bfloat16*>(w);a.out=reinterpret_cast<__nv_bfloat16*>(out);a.bias=reinterpret_cast<const float*>(bias);a.start=reinterpret_cast<const int*>(start);a.rw=reinterpret_cast<float*>(rw);a.rids=reinterpret_cast<int*>(rids);a.rlocal=reinterpret_cast<int*>(rlocal);a.trig_entry=0;a.dis=(int)dis;a.rows=(int)rows;a.dx[0]=reinterpret_cast<const char*>(dx0);a.dxn[0]=(int)(rows*rb0/128);a.dx[1]=reinterpret_cast<const char*>(dx1);a.dxn[1]=(int)(rows*rb1/128);a.dx[2]=reinterpret_cast<const char*>(dx2);a.dxn[2]=(int)(rows*rb2/128);int lines=0;for(int i=0;i<3;++i)if((dis>>(i+1))&1)lines+=a.dxn[i];const int nx=(lines+543)/544;if(nq<1||nq>2||nx>64)return-1;if(rows==0)return 0;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)(rows+nx));cfg.blockDim=dim3(544);cfg.stream=reinterpret_cast<cudaStream_t>(cuda_stream);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=
pdl?1:0;cfg.attrs=at;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,route_norm_kernel<true,true,2,true>,a);return 0;}int s2g_boundary_dc(int64_t branch,int64_t stream,int64_t out,int64_t new_stream,int64_t pre_w,int64_t alpha,int64_t beta,double post_eps,double pre_eps,int64_t rows,bool pdl,int64_t dis,int64_t dq0,int64_t dqb0,int64_t dq1,int64_t dqb1,int64_t cuda_stream){using namespace s2g;BndArgs a;a.branch=reinterpret_cast<const void*>(branch);a.stream=reinterpret_cast<const float*>(stream);a.out=reinterpret_cast<__nv_bfloat16*>(out);a.new_stream=reinterpret_cast<float*>(new_stream);a.router=nullptr;a.post_w=nullptr;a.pre_w=reinterpret_cast<const __nv_bfloat16*>(pre_w);a.alpha=reinterpret_cast<const float*>(alpha);a.beta=reinterpret_cast<const float*>(beta);a.post_eps=(float)post_eps;a.pre_eps=(float)pre_eps;a.rows=(int)rows;a.dis=(int)dis;a.dq[0]=reinterpret_cast<const char*>(dq0);a.dqn[0]=(int)(dqb0/128);a.dq[1]=reinterpret_cast<const char*>(dq1);a.dqn[1]=(int)(dqb1/128);if(rows==0)return 0;launch_bnd<8,128,1,false,false,
true,false,true>(a,(int)rows,pdl,reinterpret_cast<cudaStream_t>(cuda_stream));return 0;}
'''
S2G_CPP=r'''
int s2g_boundary(int64_t branch, int64_t stream, int64_t out, int64_t new_stream, int64_t router, int64_t post_w,
                 int64_t pre_w, int64_t alpha, int64_t beta, double post_eps, double pre_eps, int64_t rows, int64_t c,
                 int64_t nt, int64_t mode, bool pdl, int64_t cuda_stream);
int s2g_route_norm(int64_t x, int64_t ldx, bool xf32, int64_t lg, int64_t ldl, int64_t nq, int64_t qs, int64_t w,
                   int64_t out, int64_t bias, int64_t start, int64_t rw, int64_t rids, int64_t rlocal, int64_t rows,
                   bool route, bool pdl, bool trig_entry, int64_t cuda_stream);
int s2g_route_norm_dc(int64_t x, int64_t ldx, int64_t lg, int64_t ldl, int64_t nq, int64_t qs, int64_t w,
                      int64_t out, int64_t bias, int64_t start, int64_t rw, int64_t rids, int64_t rlocal, int64_t rows,
                      bool pdl, int64_t dis, int64_t dx0, int64_t rb0, int64_t dx1, int64_t rb1, int64_t dx2,
                      int64_t rb2, int64_t cuda_stream);
int s2g_boundary_dc(int64_t branch, int64_t stream, int64_t out, int64_t new_stream, int64_t pre_w, int64_t alpha,
                    int64_t beta, double post_eps, double pre_eps, int64_t rows, bool pdl, int64_t dis, int64_t dq0,
                    int64_t dqb0, int64_t dq1, int64_t dqb1, int64_t cuda_stream);
'''
def _s2g_build():
 try:
  from sglang.kernels.jit.utils import load_jit
  a=_s2g_hashlib.md5(S2G_CUDA.encode()).hexdigest()[:16]
  path=_s2g_os.path.join(_s2g_tempfile.gettempdir(),f"s2glue_{a}.cuh")
  if not _s2g_os.path.exists(path):
   b=f"{path}.{_s2g_os.getpid()}.tmp"
   with open(b,"w")as f:
    f.write(S2G_CUDA)
   _s2g_os.replace(b,path)
  return load_jit("s2glue_v6rxrt3",a,cuda_files=[path],cuda_wrappers=[("s2g_boundary","s2g_boundary"),("s2g_route_norm","s2g_route_norm"),("s2g_route_norm_dc","s2g_route_norm_dc"),("s2g_boundary_dc","s2g_boundary_dc")],extra_cuda_cflags=["-O3"])
 except Exception:
  return _s2g_load_inline(name="s2glue_v6rxrt3",cpp_sources=S2G_CPP,cuda_sources=S2G_CUDA,functions=["s2g_boundary","s2g_route_norm","s2g_route_norm_dc","s2g_boundary_dc"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False)
_s2g_ext=_pb_defer('_s2g_ext',_s2g_build)
S2G_PDL=True
RN_TRIGGER_ENTRY=False
def s2g_bnd_cfg(tokens):
 if tokens<=8:
  return 8,64,1
 if tokens<=32:
  return 8,128,1
 if tokens==128:
  return 8,64,1
 return None
S2G_BND_CFG=s2g_bnd_cfg
def s2g_bnd2_cfg(tokens):
 if 8<tokens<=32:
  return 16,64,1
 if tokens==128:
  return None
 return S2G_BND_CFG(tokens)
S2G_BND2_CFG=s2g_bnd2_cfg
def _s2g_boundary(module,stream,branch,want_router,early=False):
 module._ensure_cached_weights(torch.bfloat16)
 a=module._post_norm_is_input_scale
 cfg=(S2G_BND2_CFG if a else S2G_BND_CFG)(branch.shape[0])
 g=branch.dtype==torch.float32 and a and not want_router
 if branch.dtype==torch.float32 and(cfg is None or not g):
  branch=branch.to(torch.bfloat16)
  g=False
 if(cfg is None or not module._use_residual_gate or module._cc_alpha.numel()!=HIDDEN or module._cc_beta.numel()!=HIDDEN or not module._pre_norm.has_weight or module._cc_pre_weight.numel()!=HIDDEN or module._post_norm.has_weight!=a or(a and module._cc_post_weight.numel()!=HIDDEN)or(want_router and a)or branch.dim()!=2 or branch.shape[1]!=HIDDEN or branch.dtype!=(torch.float32 if g else torch.bfloat16)or stream.dtype!=torch.float32 or stream.shape!=branch.shape or not branch.is_contiguous()or not stream.is_contiguous()):
  return _boundary(module,stream,branch.to(torch.bfloat16)if g else branch,want_router)
 c,j,_=cfg
 out=torch.empty(branch.shape,device=branch.device,dtype=torch.bfloat16)
 b=torch.empty_like(stream)
 router=torch.empty_like(stream)if want_router else b
 h=(12 if g else 4)if a else(2 if early else 0)+(1 if want_router else 0)
 e=module._cc_post_weight if a else module._cc_pre_weight
 m=_s2g_ext.s2g_boundary(branch.data_ptr(),stream.data_ptr(),out.data_ptr(),b.data_ptr(),router.data_ptr(),e.data_ptr(),module._cc_pre_weight.data_ptr(),module._cc_alpha.data_ptr(),module._cc_beta.data_ptr(),module._post_norm.eps,module._pre_norm.eps,branch.shape[0],c,j,h,S2G_PDL,torch.cuda.current_stream().cuda_stream)
 if m!=0:
  raise RuntimeError("s2g_boundary: unsupported config")
 return out,b,(router if want_router else None)
def _s2g_keep_fp32(x):
 return x
def _s2g_unpool(r,x):
 global s2b_cvt
 if S2G_BND2_CFG(x.shape[0])is None or "s2b_cvt"not in globals():
  return r(x)
 a=s2b_cvt
 s2b_cvt=_s2g_keep_fp32
 try:
  return r(x)
 finally:
  s2b_cvt=a
def _s2g_rn_launch(x,state,local_start,lg=None,ldl=0,nq=0,qs=0):
 tokens=x.shape[0]
 e=x.device
 assert x.dim()==2 and x.shape[1]>=D_EXPERT and x.stride(1)==1 and x.stride(0)%8==0
 assert x.dtype in(torch.float32,torch.bfloat16)and x.data_ptr()%16==0
 assert state["pre_expert_w"].numel()==D_EXPERT and state["pre_expert_w"].is_contiguous()
 out=torch.empty((tokens,D_EXPERT),device=e,dtype=torch.bfloat16)
 route=lg is not None
 a=c=b=None
 if route:
  a=torch.empty((tokens,8),device=e,dtype=torch.float32)
  c=torch.empty((tokens,8),device=e,dtype=torch.int32)
  b=torch.empty_like(c)
  assert state["router_bias"].dtype==torch.float32 and state["router_bias"].numel()==N_EXPERTS
  assert local_start.dtype==torch.int32 and 1<=nq<=16 and ldl%4==0 and qs%4==0
 g=_s2g_ext.s2g_route_norm(x.data_ptr(),x.stride(0),x.dtype==torch.float32,lg if route else 0,ldl,nq,qs,state["pre_expert_w"].data_ptr(),out.data_ptr(),state["router_bias"].data_ptr()if route else 0,local_start.data_ptr()if route else 0,a.data_ptr()if route else 0,c.data_ptr()if route else 0,b.data_ptr()if route else 0,tokens,route,S2G_PDL,bool(RN_TRIGGER_ENTRY)and route and tokens==1,torch.cuda.current_stream().cuda_stream)
 if g!=0:
  raise RuntimeError("s2g_route_norm: unsupported input")
 return out,a,c,b
def _s2g_route_norm(pooled,state,local_start):
 assert pooled.dtype==torch.float32 and pooled.shape[1]>=D_EXPERT+2*N_EXPERTS
 return _s2g_rn_launch(pooled,state,local_start,pooled.data_ptr()+4*D_EXPERT,pooled.stride(0),2,N_EXPERTS)
def _s2g_route_norm2(logits,pooled,state,local_start):
 assert logits.dtype==torch.float32 and logits.shape==(pooled.shape[0],N_EXPERTS)and logits.stride(1)==1
 assert logits.data_ptr()%16==0
 return _s2g_rn_launch(pooled,state,local_start,logits.data_ptr(),logits.stride(0),1,0)
def _s2g_route_norm_parts(pooled,part,state,local_start):
 assert part.dtype==torch.float32 and part.dim()==3 and part.shape[1:]==(pooled.shape[0],N_EXPERTS)
 assert part.stride(2)==1 and part.data_ptr()%16==0
 return _s2g_rn_launch(pooled,state,local_start,part.data_ptr(),part.stride(1),part.shape[0],part.stride(0))
def _s2g_expert_input_norm(x,state):
 return _s2g_rn_launch(x,state,None)[0]
_decode_expert_input_norm=_s2g_expert_input_norm
if "_s1d_pool_route"in globals():
 def _s2g_pool_route_t8(ffn_input,router_input,data,state):
  s1=state["s1d"]
  tokens=ffn_input.shape[0]
  h=ffn_input.device
  q=torch.empty((tokens,8),device=h,dtype=torch.float32)
  e=torch.empty((tokens,8),device=h,dtype=torch.int32)
  c=torch.empty_like(e)
  g=torch.empty((tokens,N_EXPERTS),device=h,dtype=torch.float32)
  a=torch.cuda.current_stream()
  side_stream=state["side_stream"]
  side_stream.wait_stream(a)
  b=_s1d_gemm(ffn_input,state["dense"]["pooler"],S1D_ROWS_POOL_MAX_TOKENS)
  with torch.cuda.stream(side_stream):
   _s1d_ext.s1d_router_fp32(router_input,state["router"],s1["acc_router"],s1["cnt_router"],g,state["router_bias"],data["local_start"],q,e,c,False)
  j=_s2g_expert_input_norm(b,state)
  a.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for m in(q,e,c,g,router_input,ffn_input):
    m.record_stream(side_stream)
  return j,q,e,c
 _s1d_pool_route=_s2g_pool_route_t8
B2Q=(7,128,5,192,2,6,2)
b2q_red4=gl.constexpr("""{
red.global.add.noftz.v4.bf16x2 [$4], {$12, $13, $14, $15};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
@gluon.jit
def b2q_aoff(t,S:gl.constexpr,E:gl.constexpr):
 return E*((t%2)*(1-t//S)+t//(S-1)-t//S)
def b2q_haoff(t,S,E):
 return E*((t%2)*(1-t//S)+t//(S-1)-t//S)
def b2q_splits(KB,S,E):
 e=[]
 for b in range(S):
  a,g=b2q_haoff(b,S,E),b2q_haoff(b+1,S,E)
  h,j=(b*KB)//S,((b+1)*KB)//S
  c=j-g-h-a
  m=[h+a+it for it in range(c)]+[h-a+q if q<2*a else j-g+q-2*a for q in range(2*(a+g))]
  e.append((c,m,b%2))
 return e
@gluon.jit
def b2q_zero(O,CNT,okb,prog,pn,sp,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr):
 mbarrier.wait(prog,0)
 if sp==0:
  Z:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[1,1],[1,0])
  zr=gl.expand_dims(gl.arange(0,128,layout=gl.SliceLayout(0,Z)),0)
  zero_o=gl.zeros([8,128],gl.bfloat16,layout=Z)
  for t0 in gl.static_range(0,BT,8):
   t=gl.expand_dims(t0+gl.arange(0,8,layout=gl.SliceLayout(1,Z)),1)
   gl.store(O+t*N+pn*128+zr,zero_o)
  gl.barrier()
  gl.atomic_add(CNT+pn,64-2*S,sem='release')
 A:gl.constexpr=64-2*S
 c=gl.atomic_add(CNT+pn,0,sem='acquire')
 while(c&63)<A:
  c=gl.atomic_add(CNT+pn,0,sem='acquire')
 mbarrier.arrive(okb,count=1)
@gluon.jit
def b2q_step(acc,wc,xs,ready,j,STAGES:gl.constexpr):
 s=j%STAGES
 mbarrier.wait(ready.index(s),(j//STAGES)&1)
 acc=warpgroup_mma(wc.index(s),xs.index(s).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=1,deps=(acc,))
 return acc
@gluon.jit
def b2q_cons(cid:gl.constexpr,xs,wc,stg,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,DLY:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 isl=1-(lng-cid)*(lng-cid)
 n_my=nsh+nso*isl
 JP=nsh-DLY
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 acc=b2q_step(acc,wc,xs,ready,0,STAGES)
 for j in range(1,JP):
  acc=b2q_step(acc,wc,xs,ready,j,STAGES)
  mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
 if cid==0:
  mbarrier.arrive(prog,count=1)
 for j in range(JP,nsh):
  acc=b2q_step(acc,wc,xs,ready,j,STAGES)
  mbarrier.arrive(empty.index((j+STAGES-1)%STAGES),count=1)
 for j in range(nsh,n_my):
  acc=b2q_step(acc,wc,xs,ready,j,STAGES)
  sq=(j+STAGES-1)%STAGES
  mbarrier.arrive(empty.index(sq),count=1)
  mbarrier.arrive(empty.index(sq),count=1,pred=j>nsh)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=(acc,))
 mbarrier.arrive(empty.index((nsh-1)%STAGES),count=1,pred=isl==0)
 stg.store(acc.to(gl.bfloat16))
 gl.barrier()
 mbarrier.wait(okb,0)
 rl:gl.constexpr=gl.BlockedLayout([8,1],[8,4],[1,4],[0,1])
 ro=pn*128+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 for t0 in gl.static_range(0,BT,16):
  v=stg.slice(t0,16,dim=1).load(rl)
  to=t0+gl.arange(0,16,layout=gl.SliceLayout(0,rl))
  offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
  addr=OADDR+offs.to(gl.int64)*2
  gl.inline_asm_elementwise(b2q_red4,"=r,=r,=r,=r,l,l,l,l,l,l,l,l,r,r,r,r",[addr,v],dtype=gl.bfloat16,is_pure=False,pack=8)
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def b2q_c0(xs,w0,stg0,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,DLY:gl.constexpr):
 b2q_cons(0,xs,w0,stg0,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES,DLY)
@gluon.jit
def b2q_c1(xs,w1,stg1,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,DLY:gl.constexpr):
 b2q_cons(1,xs,w1,stg1,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES,DLY)
@gluon.jit
def b2q_load(xdesc,wdesc,xs,w0,w1,ready,empty,pn,sh0,nsh,nso,ps,pl,pe,lng,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 NBF:gl.constexpr=BT*64*2+2*64*64*2
 NBH:gl.constexpr=BT*64*2+64*64*2
 for it in range(STAGES,nsh):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  r=pn*128
  kc=(sh0+it)*64
  mbarrier.expect(ready.index(s),NBF)
  tma.async_copy_global_to_shared(wdesc,[r,kc],ready.index(s),w0.index(s))
  tma.async_copy_global_to_shared(wdesc,[r+64,kc],ready.index(s),w1.index(s))
  tma.async_copy_global_to_shared(xdesc,[0,kc],ready.index(s),xs.index(s))
 is1=lng==1
 is0=lng==0
 for it in range(nsh,nsh+nso):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  r=pn*128
  q=it-nsh
  inpre=(q<pl).to(gl.int32)
  kc=(inpre*(ps+q)+(1-inpre)*(pe+q-pl))*64
  mbarrier.expect(ready.index(s),NBH)
  tma.async_copy_global_to_shared(wdesc,[r+64,kc],ready.index(s),w1.index(s),pred=is1)
  tma.async_copy_global_to_shared(wdesc,[r,kc],ready.index(s),w0.index(s),pred=is0)
  tma.async_copy_global_to_shared(xdesc,[0,kc],ready.index(s),xs.index(s))
@gluon.jit
def b2q_k(xdesc,wdesc,O,OADDR,CNT,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,REGS:gl.constexpr,E:gl.constexpr,DLY:gl.constexpr,PRE:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB:gl.constexpr=K//64
 NT:gl.constexpr=N//128
 G:gl.constexpr=NT*S
 gl.static_assert(PRE<=STAGES)
 gid=sp*NT+pn
 a0=b2q_aoff(sp,S,E)
 a1=b2q_aoff(sp+1,S,E)
 b0=(sp*KB)//S
 b1=((sp+1)*KB)//S
 sh0=b0+a0
 nsh=b1-a1-sh0
 nso=2*(a0+a1)
 ps=b0-a0
 pl=2*a0
 pe=b1-a1
 lng=sp%2
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 w0=gl.allocate_shared_memory(gl.bfloat16,[STAGES,64,64],wdesc.layout)
 w1=gl.allocate_shared_memory(gl.bfloat16,[STAGES,64,64],wdesc.layout)
 sl:gl.constexpr=gl.SwizzledSharedLayout(8,1,8,order=[0,1])
 stg0=gl.allocate_shared_memory(gl.bfloat16,[64,BT],sl)
 stg1=gl.allocate_shared_memory(gl.bfloat16,[64,BT],sl)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 okb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 prog=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 NBF:gl.constexpr=BT*64*2+2*64*64*2
 for i in gl.static_range(PRE):
  mbarrier.init(ready.index(i),count=1)
 fence_async_shared()
 for i in gl.static_range(PRE):
  kc=(sh0+i)*64
  mbarrier.expect(ready.index(i),NBF)
  tma.async_copy_global_to_shared(wdesc,[pn*128,kc],ready.index(i),w0.index(i))
  tma.async_copy_global_to_shared(wdesc,[pn*128+64,kc],ready.index(i),w1.index(i))
  tma.async_copy_global_to_shared(xdesc,[0,kc],ready.index(i),xs.index(i))
 for i in gl.static_range(PRE,STAGES):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(STAGES):
  mbarrier.init(empty.index(i),count=2)
 mbarrier.init(okb,count=1)
 mbarrier.init(prog,count=1)
 fence_async_shared()
 for i in gl.static_range(PRE,STAGES):
  kc=(sh0+i)*64
  mbarrier.expect(ready.index(i),NBF)
  tma.async_copy_global_to_shared(wdesc,[pn*128,kc],ready.index(i),w0.index(i))
  tma.async_copy_global_to_shared(wdesc,[pn*128+64,kc],ready.index(i),w1.index(i))
  tma.async_copy_global_to_shared(xdesc,[0,kc],ready.index(i),xs.index(i))
 gl.warp_specialize([(b2q_c0,(xs,w0,stg0,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES,DLY)),(b2q_c1,(xs,w1,stg1,ready,empty,okb,prog,nsh,nso,lng,OADDR,CNT,pn,N,BT,STAGES,DLY)),(b2q_load,(xdesc,wdesc,xs,w0,w1,ready,empty,pn,sh0,nsh,nso,ps,pl,pe,lng,G,BT,STAGES)),(b2q_zero,(O,CNT,okb,prog,pn,sp,N,BT,S))],[4,1,1],[REGS,40,64])
def b2q_run(x,st):
 n,k=st['n'],st['k']
 S,b,ST,REGS,E,DLY,c=B2Q
 if not x.is_contiguous():
  x=x.contiguous()
 out=torch.empty((b,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[b,64],st['xlay'])
 b2q_k[(n//128,S)](a,st['wdesc'],out,out.data_ptr(),st['cnt'],n,k,b,S,ST,REGS,E,DLY,c,num_warps=4)
 return out[:x.shape[0]]
def b2q_check(run,wf,k):
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(9128)
 for m,e in((128,False),(127,False),(65,False),(128,True),(100,False)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=16
  x[:a]=0
  q=(torch.arange(a,device=b)*509+3)%k
  x[torch.arange(a,device=b),q]=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(2):
   o=run(x)
   torch.cuda.synchronize()
   if o.shape!=c.shape or o.dtype!=torch.bfloat16:
    return False
   o=o.float()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   j=(o-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-20)
   if t>7e-3 or j[a:].max().item()>3e-2 or j[:a].max().item()>5e-4:
    return False
 return True
def b2q_prepare(w):
 w=w[:2304].contiguous()
 n,k=w.shape
 b=w.device
 S,B,ST,REGS,E,DLY,A=B2Q
 if w.dtype!=torch.bfloat16 or S%2!=1 or 2*S>=64 or not(n%128==0 and k%64==0 and(n//128)*S<=torch.cuda.get_device_properties(b).multi_processor_count):
  return None
 e,y=k//64,n//128
 x=b2q_splits(e,S,E)
 g=[[0]*e,[0]*e]
 for a,j,u in x:
  if a<ST or a<=DLY or len(j)==a:
   return None
  for i,t in enumerate(j):
   if not 0<=t<e:
    return None
   for h in((0,1)if i<a else(u,)):
    g[h][t]+=1
 if any(c!=1 for h in g for c in h):
  return None
 lay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
 st=dict(n=n,k=k,w=w,xlay=lay,wdesc=TensorDescriptor.from_tensor(w,[64,64],lay),cnt=torch.zeros(y+1,device=b,dtype=torch.int32))
 q=w.float()
 ok=b2q_check(lambda xx:b2q_run(xx,st),q,k)and b2q_check(lambda xx:b2q_run(xx,st),q,k)
 del q
 if not ok:
  return None
 for m in(128,127,65,128):
  b2q_run(torch.zeros((m,k),device=b,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 if int((st['cnt']%64).abs().sum())!=0:
  return None
 return st
S2B_ROUTES=S2B_ROUTES+((128,'qkv_gate',b2q_prepare,b2q_run),)
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait as s2s_gdc_wait,gdc_launch_dependents as s2s_gdc_trigger
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2,async_copy
def s2s_compress12(w,bk=128):
 bk=int(bk)
 """w: bf16 [N, K] -> lo uint8 [N, K], nb uint8 [N, K//2], base7, exceptions (n, k, bf16 bits)."""
 N,K=w.shape
 b=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 lo=b&0xFF
 s=(b>>15)&1
 g=(b>>8)&0x7F
 e=torch.bincount(g.flatten(),minlength=128)
 j=e.unfold(0,8,1).sum(1)
 base7=int(j.argmax())
 c=g-base7
 a=(c>=0)&(c<=7)
 q=torch.where(a,c|(s<<3),torch.zeros_like(c))
 lo=torch.where(a,lo,torch.zeros_like(lo)).to(torch.uint8)
 h=q.view(N,K//bk,2,bk//2)
 nb=(h[:,:,0,:]|(h[:,:,1,:]<<4)).to(torch.uint8).reshape(N,K//2).contiguous()
 exc=(~a).nonzero()
 v0=torch.tensor([base7<<8],dtype=torch.int16).view(torch.bfloat16).float().item()
 return dict(lo=lo.contiguous(),nb=nb,base7=base7,exc=exc,excw=w[exc[:,0],exc[:,1]],v0=v0,N=N,K=K,bk=bk)
def s2s_exc_lists(c,rb,min_emax=16):
 N=c['N'];e=N//rb
 exc,excw=c['exc'],c['excw']
 a=exc[:,0]//rb
 cnt=torch.bincount(a,minlength=e)
 emax=max(min_emax,triton.next_power_of_2(int(cnt.max().item())if len(exc)else 1))
 b=torch.argsort(a,stable=True)
 exc,excw,a=exc[b],excw[b],a[b]
 start=torch.cumsum(cnt,0)-cnt
 g=torch.arange(len(exc),device=exc.device)-start[a]
 ek=torch.zeros(e,emax,dtype=torch.int32,device=exc.device)
 ew=torch.full((e,emax),c['v0'],dtype=torch.bfloat16,device=exc.device)
 ek[a,g]=(((exc[:,0]%rb)<<16)|exc[:,1]).to(torch.int32)
 ew[a,g]=excw
 return ek.contiguous(),ew.contiguous(),emax
def s2s_pack_tiles(c,bn):
 N,K,bk=c['N'],c['K'],c['bk']
 h=bk//2
 lo=c['lo'].view(N//bn,bn,K//bk,2,h).permute(0,2,3,1,4)
 nb=c['nb'].view(N//bn,bn,K//bk,1,h).permute(0,2,3,1,4)
 return torch.cat([lo,nb],2).contiguous()
def s2s_cx_o8_check_o8(run,wf,exc_cols,k):
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(808)
 for m,e in((8,False),(7,False),(2,False),(8,True),(5,False)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[3]*=100.0
  x=x.to(torch.bfloat16)
  a=max(1,min(4,m//2))
  x[:a]=0
  q=exc_cols[torch.arange(a,device=b)%max(1,exc_cols.numel())]if exc_cols.numel()else \
   torch.arange(a,device=b)*37
  u=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x[torch.arange(a,device=b),q]=u
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(3):
   o=run(x)
   torch.cuda.synchronize()
   if o.shape!=c.shape or o.dtype!=torch.bfloat16:
    return False
   o=o.float()
   if not torch.isfinite(o).all():
    return False
   t=((o-c).norm()/c.norm()).item()
   j=(o-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-20)
   if t>7e-3 or j[a:].max().item()>3e-2 or j[:a].max().item()>5e-4:
    return False
 return True
def s2s_cx_q1r_check_qkv_gate1r_qkv_gate1s5a(fn,w,cols):
 n,k=w.shape
 b=w.device
 wd=w.double()
 g=torch.Generator(device=b)
 g.manual_seed(7171)
 for t in range(4):
  x=torch.randn(1,k,generator=g,device=b)
  if t==1:
   x[:,::97]*=40.0
   x*=100.0
  x=x.to(torch.bfloat16).contiguous()
  a=x.double()@wd.T
  for _ in range(2):
   o=fn(x)
   torch.cuda.synchronize()
   if o.shape!=(1,n)or o.dtype!=torch.bfloat16:
    return False
   o=o.double()
   if not torch.isfinite(o).all():
    return False
   if((o-a).norm()/a.norm().clamp_min(1e-30)).item()>0.008:
    return False
   e=((o-a).norm(dim=1)/a.norm(dim=1).clamp_min(1e-30)).max().item()
   if e>0.03:
    return False
 for i,h in enumerate(cols):
  x=torch.zeros(1,k,device=b,dtype=torch.bfloat16)
  x[0,h]=2.0**(i%7-3)
  a=x.double()@wd.T
  o=fn(x)
  torch.cuda.synchronize()
  o=o.double()
  if not torch.isfinite(o).all():
   return False
  if((o-a).norm()/a.norm().clamp_min(1e-30)).item()>0.0005:
   return False
 return True
s2s_cx_e11_CH_qkv_gate1s45b_qkv_gate1s5a=1408
s2s_cx_e11_CONS_qkv_gate1s45b_qkv_gate1s5a=gl.constexpr(','.join(['=r']*4+['r']*12+['l']*8))
def s2s_cx_e11_make_asm_qkv_gate1s45b_qkv_gate1s5a(base7):
 B='0x%08X'%(base7*16843009)
 s=['{','.reg .b32 h, g, p0, p1, q0, q1, xa0, xa1, xb0, xb1, a, b, f0, f1, f2, f3;']
 for i in range(4):
  b,c,g,h=('$%d'%(4+i),'$%d'%(8+i),'$%d'%(16+i),'$%d'%(20+i))
  if i<3:
   a='$%d'%(12+i)
   s+=['shf.r.wrap.b32 h, %s, %s, 1;'%(a,a),'and.b32 h, h, 0x83838383;','add.u32 h, h, %s;'%B,'shf.r.wrap.b32 g, %s, %s, 4;'%(a,a),'and.b32 g, g, 0x83838383;','add.u32 g, g, %s;'%B]
  else:
   s+=['shr.u32 h, $12, 6;','and.b32 h, h, 0x03030303;','shl.b32 f0, $14, 1;','and.b32 f0, f0, 0x80808080;','or.b32 h, h, f0;','add.u32 h, h, %s;'%B,'shr.u32 g, $13, 6;','and.b32 g, g, 0x03030303;','and.b32 f0, $14, 0x80808080;','or.b32 g, g, f0;','add.u32 g, g, %s;'%B]
  s+=['prmt.b32 p0, %s, h, 0x5140;'%b,'prmt.b32 p1, %s, h, 0x7362;'%b,'prmt.b32 q0, %s, g, 0x5140;'%c,'prmt.b32 q1, %s, g, 0x7362;'%c,'mov.b64 {xa0, xa1}, %s;'%g,'mov.b64 {xb0, xb1}, %s;'%h,'mov.b32 a, 0;','fma.rn.bf16x2 a, p0, xa0, a;','fma.rn.bf16x2 a, p1, xa1, a;','fma.rn.bf16x2 a, q0, xb0, a;','fma.rn.bf16x2 a, q1, xb1, a;','shl.b32 f0, a, 16;','and.b32 f1, a, 0xFFFF0000;','add.f32 $%d, f0, f1;'%i]
 s.append('}')
 return '\n'.join(s)
def s2s_cx_e11_verify_qkv_gate1s45b_qkv_gate1s5a(buf,w,base7,nw):
 n,k=w.shape
 H=k//2
 T=32*nw
 y=w.device
 m=buf.view(nw,n,s2s_cx_e11_CH_qkv_gate1s45b_qkv_gate1s5a)
 a=base7*16843009
 sh=torch.arange(4,device=y,dtype=torch.int64)*8
 M=4294967295
 def rot(v,r):
  return(v>>r|v<<32-r)&M
 for g in range(0,n,256):
  u=min(n,g+256)
  R=u-g
  ch=m[:,g:u].permute(1,0,2).reshape(R,nw,s2s_cx_e11_CH_qkv_gate1s45b_qkv_gate1s5a).to(torch.int64)
  G=ch[:,:,:512].reshape(R,T,16)
  I=ch[:,:,512:1024].reshape(R,T,16)
  def word(o):
   return(ch[:,:,o:o+128].reshape(R,T,4)<<sh).sum(-1)
  h,j,e=(word(1024),word(1152),word(1280))
  A=[(rot(h,1)&2206434179)+a,(rot(j,1)&2206434179)+a,(rot(e,1)&2206434179)+a,(h>>6&50529027|e<<1&2155905152)+a]
  B=[(rot(h,4)&2206434179)+a,(rot(j,4)&2206434179)+a,(rot(e,4)&2206434179)+a,(j>>6&50529027|e&2155905152)+a]
  if max((int(v.max().item())for v in A+B))>M:
   return False
  q=torch.stack([(A[i][...,None]>>sh&255)<<8|G[:,:,4*i:4*i+4]for i in range(4)],2)
  t=torch.stack([(B[i][...,None]>>sh&255)<<8|I[:,:,4*i:4*i+4]for i in range(4)],2)
  x=torch.cat([q.reshape(R,H),t.reshape(R,H)],1)
  b=w[g:u].contiguous().view(torch.int16).to(torch.int64)&65535
  E=b>>8&127
  c=E-base7
  C=(c>=0)&(c<=3)
  z=torch.where(C,b,torch.full_like(b,base7<<8))
  if not torch.equal(x,z):
   return False
 return True
def s2s_cx_e11_build_qkv_gate1s45b_qkv_gate1s5a(w,nw):
 n,k=w.shape
 H=k//2
 T=32*nw
 h=w.device
 assert H==16*T,'cx_e11: K must be 32*T'
 b=w.contiguous().view(torch.int16).to(torch.int32)&65535
 B=b>>8&127
 D=torch.bincount(B.flatten(),minlength=128)
 J=D.unfold(0,4,1).sum(1)
 base7=int(J.argmax())
 if base7+3>127:
  raise RuntimeError('cx_e11: exponent window overflows (base7=%d)'%base7)
 c=B-base7
 a=(c>=0)&(c<=3)
 del B
 E=torch.zeros_like(b)
 m=torch.where(a,c,E)
 I=torch.where(a,b>>15&1,E)
 lo=torch.where(a,b&255,E).to(torch.uint8)
 del c
 code5=m.view(n,2,T,4,4)
 sg5=I.view(n,2,T,4,4)
 def C(i,hf):
  return code5[:,hf,:,i,:]
 def S(i,hf):
  return sg5[:,hf,:,i,:]
 def SP(i,hf):
  return torch.roll(S(i,hf),1,dims=-1)
 t=SP(0,0)|C(0,0)<<1|SP(0,1)<<3|C(0,1)<<4|C(3,0)<<6
 u=SP(1,0)|C(1,0)<<1|SP(1,1)<<3|C(1,1)<<4|C(3,1)<<6
 x=SP(2,0)|C(2,0)<<1|SP(2,1)<<3|C(2,1)<<4|S(3,0)<<6|S(3,1)<<7
 t,u,x=(t.to(torch.uint8),u.to(torch.uint8),x.to(torch.uint8))
 del m,I,code5,sg5
 y=lo[:,:H].reshape(n,nw,512)
 z=lo[:,H:].reshape(n,nw,512)
 j=torch.cat([y,z,t.reshape(n,nw,128),u.reshape(n,nw,128),x.reshape(n,nw,128)],2)
 buf=j.permute(1,0,2).contiguous().view(-1)
 del j,y,z,t,u,x,lo
 if not s2s_cx_e11_verify_qkv_gate1s45b_qkv_gate1s5a(buf,w,base7,nw):
  raise RuntimeError('cx_e11: 11-bit decode emulation is not bit-exact')
 exc=(~a).nonzero()
 del a,b
 v0=torch.tensor([base7<<8],dtype=torch.int16).view(torch.bfloat16).float().item()
 cnt=torch.bincount(exc[:,0],minlength=n)if len(exc)else torch.zeros(n,dtype=torch.long,device=h)
 emax=max(4,int(cnt.max().item()))
 if emax>T:
  raise RuntimeError('cx_e11: too many exceptions per row (%d > %d)'%(emax,T))
 ek=torch.zeros(n,emax,dtype=torch.int32,device=h)
 ew=torch.full((n,emax),v0,dtype=torch.bfloat16,device=h)
 if len(exc):
  e,g=(exc[:,0],exc[:,1])
  start=torch.cumsum(cnt,0)-cnt
  A=torch.arange(len(e),device=h)-start[e]
  ek[e,A]=g.to(torch.int32)
  ew[e,A]=w[e,g]
 tbl=(ek&65535|ew.view(torch.int16).to(torch.int32)<<16).contiguous()
 q=exc[:,1]if len(exc)else torch.zeros(0,dtype=torch.long,device=h)
 g=[int(v)for v in q[:8].tolist()]+[int(v)for v in q[-4:].tolist()]+[0,5,k//2-1,k//2,k//2+1,k-1]
 st=dict(n=n,k=k,buf=buf,b32=buf.view(torch.int32),tbl=tbl,emax=emax,base7=base7,v0=float(v0),w=nw,asm=s2s_cx_e11_make_asm_qkv_gate1s45b_qkv_gate1s5a(base7),nexc=int(len(exc)))
 return(st,g)
@gluon.jit
def s2s_cx_rowplan_pair_reduce_qkv_gate1s5b(a,b,c,d):
 return a+c,b+d
@gluon.jit
def s2s_cx_rowplan_qkv1_kernel_qkv_gate1s5b(X,X64,P,O,V0,ASM:gl.constexpr,STRIDE:gl.constexpr,HEADER:gl.constexpr,EMAX:gl.constexpr,):
 T:gl.constexpr=256
 H:gl.constexpr=4096
 L:gl.constexpr=gl.BlockedLayout([1,4],[32,1],[4,1],[1,0])
 LT:gl.constexpr=gl.SliceLayout(1,L)
 LC:gl.constexpr=gl.SliceLayout(0,L)
 pn=gl.program_id(0)
 t=gl.arange(0,T,layout=LT)
 columns=gl.expand_dims(gl.arange(0,4,layout=LC),0)
 record=P+pn*STRIDE
 ent=gl.load(record+t,mask=t<EMAX,other=0)
 body=record+HEADER
 low_offsets=gl.expand_dims(t*4,1)+columns
 low_a=gl.load(body+low_offsets,eviction_policy="evict_first")
 low_b=gl.load(body+1024+low_offsets,eviction_policy="evict_first")
 meta0=gl.load(body+2048+t,eviction_policy="evict_first")
 meta1=gl.load(body+2304+t,eviction_policy="evict_first")
 meta2=gl.load(body+2560+t,eviction_policy="evict_first")
 x_offsets=gl.expand_dims(t*4,1)+columns
 xa=gl.load(X64+x_offsets)
 xb=gl.load(X64+H//4+x_offsets)
 s2s_gdc_trigger()
 ek=ent&65535
 original=(ent>>16<<16).to(gl.float32,bitcast=True)
 real=(t<EMAX)&(original!=V0)
 exception_x=gl.load(X+ek,mask=real,other=0.0).to(gl.float32)
 zeros=gl.zeros([T,4],gl.int32,layout=L)
 column_grid=columns+zeros
 m0=gl.expand_dims(meta0,1)+zeros
 m1=gl.expand_dims(meta1,1)+zeros
 m2=gl.expand_dims(meta2,1)+zeros
 metadata=gl.where(column_grid==0,m0,gl.where(column_grid==1,m1,m2))
 partials=gl.inline_asm_elementwise(ASM,s2s_cx_e11_CONS_qkv_gate1s45b_qkv_gate1s5a,[low_a,low_b,metadata,xa,xb],dtype=gl.float32,is_pure=True,pack=4,)
 placeholder_removed=gl.sum(partials,axis=1)-exception_x*V0
 actual=exception_x*original
 removed_sum,actual_sum=gl.reduce((placeholder_removed,actual),axis=0,combine_fn=s2s_cx_rowplan_pair_reduce_qkv_gate1s5b,)
 result=removed_sum+actual_sum
 gl.store(O+pn,result.to(gl.bfloat16))
def s2s_cand_run_qkv_gate1s5b(x,st):
 m=x.shape[0]
 out=torch.empty((m,2304),device=x.device,dtype=torch.bfloat16)
 if m==0:
  return out
 s2s_cx_rowplan_qkv1_kernel_qkv_gate1s5b[(2304,)](x,x.view(torch.int64),st["records"],out,st["v0"],st["asm"],st["stride"],st["header"],st["emax"],num_warps=4,maxnreg=80,)
 return out
def s2s_cx_rowplan_probe_check_qkv_gate1s5b(st,w):
 tbl=st["exception_table"]
 j=(tbl>>16<<16).contiguous().view(torch.float32)
 t=j!=st["v0"]
 a=tbl[t]
 if a.numel():
  positions=torch.linspace(0,a.numel()-1,6,device=w.device,dtype=torch.float64).to(torch.long)
  h=(a[positions]&65535).tolist()
 else:
  h=[0,17,511,4095,4096,8191]
 for q,c in zip(h,(-3,0,3,-20,-40,-60)):
  x=torch.zeros((1,8192),device=w.device,dtype=torch.bfloat16)
  x[0,int(q)]=2.0**c
  b=w[:,int(q)].double()*(2.0**c)
  g=s2s_cand_run_qkv_gate1s5b(x,st)[0].double()
  torch.cuda.synchronize()
  m=(g-b).norm()
  e=b.norm().clamp_min(1e-300)
  if not torch.isfinite(g).all().item():
   raise RuntimeError("row-planar qkv1: nonfinite exception probe")
  if(m/e).item()>1e-3:
   raise RuntimeError("row-planar qkv1: exact/tiny exception probe failed")
def s2s_cand_prepare_qkv_gate1s5b(w):
 w=w[:2304].contiguous()
 if w.shape!=(2304,8192)or w.dtype!=torch.bfloat16:
  raise ValueError("row-planar qkv1 requires BF16 [2304, 8192]")
 a,h=s2s_cx_e11_build_qkv_gate1s45b_qkv_gate1s5a(w,8)
 n=2304
 emax=a["emax"]
 b=triton.cdiv(emax*4,128)*128
 m=11264
 c=b+m
 j=a["buf"].view(8,n,1408).permute(1,0,2)
 records=torch.zeros((n,c//4),device=w.device,dtype=torch.int32)
 records[:,:emax]=a["tbl"]
 e=records.view(torch.uint8)
 g=e[:,b:]
 g[:,:4096]=j[:,:,:512].reshape(n,4096)
 g[:,4096:8192]=j[:,:,512:1024].reshape(n,4096)
 g[:,8192:9216]=j[:,:,1024:1152].reshape(n,1024)
 g[:,9216:10240]=j[:,:,1152:1280].reshape(n,1024)
 g[:,10240:11264]=j[:,:,1280:1408].reshape(n,1024)
 st=dict(records=records,stride=c//4,header=b//4,emax=emax,v0=a["v0"],asm=a["asm"],exception_table=a["tbl"],)
 del j,g,e,a
 run=lambda x:s2s_cand_run_qkv_gate1s5b(x,st)
 if not s2s_cx_q1r_check_qkv_gate1r_qkv_gate1s5a(run,w,h):
  raise RuntimeError("row-planar qkv1: random/outlier/column self-check failed")
 s2s_cx_rowplan_probe_check_qkv_gate1s5b(st,w)
 s2s_cand_run_qkv_gate1s5b(torch.empty((0,8192),device=w.device,dtype=torch.bfloat16),st)
 for _ in range(2):
  s2s_cand_run_qkv_gate1s5b(torch.zeros((1,8192),device=w.device,dtype=torch.bfloat16),st)
 torch.cuda.synchronize()
 del st["exception_table"]
 return st
s2s_cx_o8r_ASM0_o8e=gl.constexpr("""{
.reg .b32 h;
and.b32 h, $3, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
s2s_cx_o8r_ASM1_o8e=gl.constexpr("""{
.reg .b32 h;
shf.r.wrap.b32 h, $3, $3, 4;
and.b32 h, h, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
@gluon.jit
def s2s_cx_o8r_step_o8e(it:gl.constexpr,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT:gl.constexpr,STAGES:gl.constexpr,TILE:gl.constexpr,BN:gl.constexpr,H:gl.constexpr,BK:gl.constexpr,la:gl.constexpr,lb:gl.constexpr,NACC:gl.constexpr):
 async_copy.wait_group(STAGES-2)
 gl.barrier()
 nxt:gl.constexpr=it+STAGES-1
 if nxt<NIT:
  ns:gl.constexpr=nxt%STAGES
  async_copy.async_copy_global_to_shared(sma.index(ns),w_ptrs+nxt*TILE)
  async_copy.async_copy_global_to_shared(smb.index(ns),w_ptrs+nxt*TILE+BN*H)
  async_copy.async_copy_global_to_shared(smn.index(ns),w_ptrs+nxt*TILE+2*BN*H)
  async_copy.async_copy_global_to_shared(smx.index(ns),x_ptrs+nxt*BK,mask=xrow_ok)
 async_copy.commit_group()
 cs:gl.constexpr=it%STAGES
 xv=smx.index(cs)
 ca=sma.index(cs).load(la)
 cb=smb.index(cs).load(la)
 cn=smn.index(cs).load(la)
 xa=xv.slice(0,H,dim=1).permute([1,0]).load(lb)
 xb=xv.slice(H,H,dim=1).permute([1,0]).load(lb)
 tA=gl.inline_asm_elementwise(s2s_cx_o8r_ASM0_o8e,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 tB=gl.inline_asm_elementwise(s2s_cx_o8r_ASM1_o8e,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 if NACC==4:
  if it%2==0:
   acc0=mma_v2(tA,xa,acc0)
   acc1=mma_v2(tB,xb,acc1)
  else:
   acc2=mma_v2(tA,xa,acc2)
   acc3=mma_v2(tB,xb,acc3)
 else:
  acc0=mma_v2(tA,xa,acc0)
  acc1=mma_v2(tB,xb,acc1)
 return acc0,acc1,acc2,acc3
def s2s_cx_o8r_recode_o8e(nbp):
 g=nbp.shape
 q=nbp.contiguous().reshape(-1,4).to(torch.int32)
 b,c=q&15,q>>4
 h,m,j,t=b&7,b>>3,c&7,c>>3
 e=torch.roll(t,1,dims=1)
 a=h|(e<<3)|(j<<4)|(m<<7)
 return a.to(torch.uint8).reshape(g)
def s2s_cx_o8r_verify_buffer_o8e(p,w,c,BN):
 N,K=w.shape
 base7=int(c['base7'])
 B,A=p.shape[0],p.shape[1]
 h=p[:,:,0].to(torch.int64)
 j=p[:,:,1].to(torch.int64)
 b=p[:,:,2].contiguous().reshape(-1,4).to(torch.int64)
 a=b[:,0]|(b[:,1]<<8)|(b[:,2]<<16)|(b[:,3]<<24)
 m=((a>>4)|(a<<28))&0xFFFFFFFF
 y=(a&0x87878787)+base7*0x01010101
 z=(m&0x87878787)+base7*0x01010101
 sh=torch.arange(4,device=p.device,dtype=torch.int64)*8
 u=((y[:,None]>>sh[None,:])&0xFF).reshape(h.shape)
 x=((z[:,None]>>sh[None,:])&0xFF).reshape(j.shape)
 q=(u<<8)|h
 t=(x<<8)|j
 e=torch.stack([q,t],2)
 e=e.permute(0,3,1,2,4).reshape(N,K)
 g=w.contiguous().view(torch.int16).to(torch.int64)&0xFFFF
 if len(c['exc']):
  g[c['exc'][:,0],c['exc'][:,1]]=base7<<8
 ok=bool(torch.equal(e,g))
 del e,g,q,t,u,x,h,j,b,a,m,y,z
 return ok
s2s_cx_o8s_CFG_o8s45a=(32,2,4,6,5)
@gluon.jit
def s2s_cx_o8s_k_o8s45a(X,P,EKD,O,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BN:gl.constexpr,BM:gl.constexpr,W:gl.constexpr,EMAX:gl.constexpr,STAGES:gl.constexpr,SALLOC:gl.constexpr,GAT:gl.constexpr,NACC:gl.constexpr,PDL:gl.constexpr=False):
 BK:gl.constexpr=128
 H:gl.constexpr=64
 mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[W,1],instr_shape=[16,8])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=16)
 lb:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=16)
 la2:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=2)
 lb2:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=2)
 cpw:gl.constexpr=gl.BlockedLayout([1,16],[8,4],[W,1],[1,0])
 cpx:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[W,1],[1,0])
 ol:gl.constexpr=gl.BlockedLayout([4,1],[8,4],[1,W],[0,1])
 sw:gl.constexpr=gl.SwizzledSharedLayout(vec=16,per_phase=2,max_phase=8,order=[1,0])
 sx:gl.constexpr=gl.SwizzledSharedLayout(vec=8,per_phase=1,max_phase=8,order=[1,0])
 pn=gl.program_id(0)
 NIT:gl.constexpr=K//BK
 TILE:gl.constexpr=3*BN*H
 sma=gl.allocate_shared_memory(gl.uint8,[SALLOC,BN,H],sw)
 smb=gl.allocate_shared_memory(gl.uint8,[SALLOC,BN,H],sw)
 smn=gl.allocate_shared_memory(gl.uint8,[SALLOC,BN,H],sw)
 smx=gl.allocate_shared_memory(gl.bfloat16,[SALLOC,BM,BK],sx)
 cr=gl.arange(0,BN,layout=gl.SliceLayout(1,cpw))
 cc=gl.arange(0,H,layout=gl.SliceLayout(0,cpw))
 w_ptrs=P+pn*(NIT*TILE)+gl.expand_dims(cr,1)*H+gl.expand_dims(cc,0)
 xr=gl.arange(0,BM,layout=gl.SliceLayout(1,cpx))
 xc=gl.arange(0,BK,layout=gl.SliceLayout(0,cpx))
 x_ptrs=X+gl.expand_dims(xr,1)*K+gl.expand_dims(xc,0)
 xrow_ok=gl.expand_dims(xr,1)<M
 e_a=gl.arange(0,EMAX,layout=gl.SliceLayout(0,la2))
 e_b=gl.arange(0,EMAX,layout=gl.SliceLayout(1,lb2))
 if PDL:
  for i in gl.static_range(STAGES-1):
   async_copy.async_copy_global_to_shared(sma.index(i),w_ptrs+i*TILE)
   async_copy.async_copy_global_to_shared(smb.index(i),w_ptrs+i*TILE+BN*H)
   async_copy.async_copy_global_to_shared(smn.index(i),w_ptrs+i*TILE+2*BN*H)
  ea64=gl.load(EKD+pn*EMAX+e_a)
  eb64=gl.load(EKD+pn*EMAX+e_b)
  s2s_gdc_wait()
  for i in gl.static_range(STAGES-1):
   async_copy.async_copy_global_to_shared(smx.index(i),x_ptrs+i*BK,mask=xrow_ok)
   async_copy.commit_group()
 else:
  for i in gl.static_range(STAGES-1):
   async_copy.async_copy_global_to_shared(sma.index(i),w_ptrs+i*TILE)
   async_copy.async_copy_global_to_shared(smb.index(i),w_ptrs+i*TILE+BN*H)
   async_copy.async_copy_global_to_shared(smn.index(i),w_ptrs+i*TILE+2*BN*H)
   async_copy.async_copy_global_to_shared(smx.index(i),x_ptrs+i*BK,mask=xrow_ok)
   async_copy.commit_group()
  ea64=gl.load(EKD+pn*EMAX+e_a)
  eb64=gl.load(EKD+pn*EMAX+e_b)
 rows_a=gl.arange(0,BN,layout=gl.SliceLayout(1,la2))
 ek_a=(ea64&0xFFFFFFFF).to(gl.int32)
 original_a=((ea64>>32)&0xFFFF).to(gl.uint16).to(gl.bfloat16,bitcast=True)
 hit=gl.expand_dims(rows_a,1)==gl.expand_dims(ek_a>>16,0)
 zero=gl.zeros([BN,EMAX],gl.bfloat16,layout=la2)
 a_original=gl.where(hit,gl.expand_dims(original_a,0),zero)
 placeholder=gl.full([BN,EMAX],BASE7<<8,gl.uint16,layout=la2).to(gl.bfloat16,bitcast=True)
 a_placeholder=gl.where(hit,placeholder,zero)
 ek_b=(eb64&0xFFFF).to(gl.int32)
 tx=gl.arange(0,BM,layout=gl.SliceLayout(0,lb2))
 base=gl.full([BN,H],BASE7,gl.uint8,layout=la)
 acc0=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc1=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc2=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc3=gl.zeros([BN,BM],gl.float32,layout=mma)
 for it in gl.static_range(0,GAT):
  acc0,acc1,acc2,acc3=s2s_cx_o8r_step_o8e(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TILE,BN,H,BK,la,lb,NACC)
 xe_mask=(gl.expand_dims(tx,0)<M)&(gl.expand_dims(e_b,1)>=0)
 xk=gl.load(X+gl.expand_dims(tx,0)*K+gl.expand_dims(ek_b,1),mask=xe_mask,other=0.0)
 for it in gl.static_range(GAT,NIT):
  acc0,acc1,acc2,acc3=s2s_cx_o8r_step_o8e(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TILE,BN,H,BK,la,lb,NACC)
 async_copy.wait_group(0)
 main=(acc0+acc1)+(acc2+acc3)
 removed=mma_v2(a_placeholder,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 restored=mma_v2(a_original,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 acc=(main-removed)+restored
 accb=gl.convert_layout(acc.to(gl.bfloat16),ol)
 ro=pn*BN+gl.arange(0,BN,layout=gl.SliceLayout(1,ol))
 to=gl.arange(0,BM,layout=gl.SliceLayout(0,ol))
 omask=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 gl.store(O+gl.expand_dims(to,0)*N+gl.expand_dims(ro,1),accb,mask=omask)
S2S_PDL_O8=True
def s2s_cx_o8s_run_o8s45a(x,st,pdl=False):
 m=x.shape[0]
 n,k=st['n'],st['k']
 c,W,b,e,a=st['cfg']
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 s2s_cx_o8s_k_o8s45a[(n//c,)](x,st['p'],st['ekd'],out,m,st['base7'],n,k,c,8,W,st['emax'],a,triton.next_power_of_2(a),e,b,pdl,num_warps=W,enable_fp_fusion=False,launch_pdl=pdl)
 return out
def s2s_cand_prepare_o8s45a(w):
 w=w[:8192].contiguous()
 n,k=w.shape
 h=w.device
 a,W,t,e,b=s2s_cx_o8s_CFG_o8s45a
 if not(n%a==0 and k%128==0 and a>=16*W and b-1<=k//128):
  raise RuntimeError('cx_o8s: unsupported shape %s'%(tuple(w.shape),))
 e=min(e,k//128)
 c=s2s_compress12(w,128)
 base7=int(c['base7'])
 if base7+7>127:
  raise RuntimeError('cx_o8s: base7 %d + 7 > 127, recoded decode would carry'%base7)
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=h)
 p=s2s_pack_tiles(c,a)
 p[:,:,2]=s2s_cx_o8r_recode_o8e(p[:,:,2].contiguous())
 p=p.contiguous()
 if not s2s_cx_o8r_verify_buffer_o8e(p,w,c,a):
  raise RuntimeError('cx_o8s: recoded packed buffer does not decode bit-exactly')
 ek,ew,emax=s2s_exc_lists(c,a,16)
 g=torch.bincount(c['exc'][:,0]//a,minlength=n//a)
 j=torch.arange(emax,device=h)[None,:]<g[:,None]
 y=torch.where(j,ek.to(torch.int64),a<<16)
 u=torch.where(j,ew.view(torch.int16).to(torch.int64)&0xFFFF,0)
 ekd=((y&0xFFFFFFFF)|(u<<32)).contiguous()
 st=dict(n=n,k=k,cfg=(a,W,t,e,b),p=p,ekd=ekd,emax=emax,base7=base7)
 del c
 z=w.float()
 x=(lambda xx,st=st:s2s_cx_o8s_run_o8s45a(xx,st))
 ok=s2s_cx_o8_check_o8(x,z,exc_cols,k)
 del z
 if not ok:
  raise RuntimeError('cx_o8s: 5-stage 8:o kernel failed its correctness self-check')
 st['run']=x
 for m in(8,7,2,1,3,4,5,6,8):
  x(torch.zeros((m,k),device=h,dtype=torch.bfloat16))
 torch.cuda.synchronize()
 return st
def s2s_q11_check_unpooler1s45c_unpooler1s5a(fn,w,cols):
 n,k=w.shape
 b=w.device
 wd=w.double()
 g=torch.Generator(device=b)
 g.manual_seed(7171)
 for t in range(4):
  x=torch.randn(1,k,generator=g,device=b)
  if t==1:
   x[:,::97]*=40.0
   x*=100.0
  x=x.to(torch.bfloat16).contiguous()
  a=x.double()@wd.T
  for _ in range(2):
   o=fn(x)
   torch.cuda.synchronize()
   if o.shape!=(1,n)or o.dtype!=torch.bfloat16:
    return False
   o=o.double()
   if not torch.isfinite(o).all():
    return False
   if((o-a).norm()/a.norm().clamp_min(1e-30)).item()>0.008:
    return False
   e=((o-a).norm(dim=1)/a.norm(dim=1).clamp_min(1e-30)).max().item()
   if e>0.03:
    return False
 for i,h in enumerate(cols):
  x=torch.zeros(1,k,device=b,dtype=torch.bfloat16)
  x[0,h]=2.0**(i%7-3)
  a=x.double()@wd.T
  o=fn(x)
  torch.cuda.synchronize()
  o=o.double()
  if not torch.isfinite(o).all():
   return False
  if((o-a).norm()/a.norm().clamp_min(1e-30)).item()>0.0005:
   return False
 return True
s2s_cx_q11_W_unpooler1s45c_unpooler1s5a=4
s2s_cx_q11_T_unpooler1s45c_unpooler1s5a=32*s2s_cx_q11_W_unpooler1s45c_unpooler1s5a
def s2s_cx_q11_i32_unpooler1s45c_unpooler1s5a(v):
 v=v.to(torch.int64)
 return((v+2**31)%2**32-2**31).to(torch.int32)
def s2s_cx_q11_build_unpooler1s45c_unpooler1s5a(w):
 n,k=w.shape
 T=s2s_cx_q11_T_unpooler1s45c_unpooler1s5a
 H=k//2
 if H!=16*T:
  raise RuntimeError('cx_q11: K must be 32*T')
 e=None
 for sh in(0,1):
  if sh==0:
   wq=w
  else:
   wq=(w.float()*2.0).to(torch.bfloat16)
   if not bool(torch.isfinite(wq).all())or not torch.equal(wq.float(),w.float()*2.0):
    continue
  b=wq.contiguous().view(torch.int16).to(torch.int32)&65535
  u=b>>8&127
  D=torch.bincount(u.flatten(),minlength=128)
  z=D.unfold(0,4,1).sum(1)[:125]
  L=int(z.argmax())
  nexc=b.numel()-int(z[L].item())
  if e is None or nexc<e[0]:
   e=(nexc,sh,L)
  del b,u
 _,sh,base7=e
 wq=w if sh==0 else(w.float()*2.0).to(torch.bfloat16)
 b=wq.contiguous().view(torch.int16).to(torch.int32)&65535
 u=b>>8&127
 c=u-base7
 a=(c>=0)&(c<=3)
 lo=torch.where(a,b&255,torch.zeros_like(b)).to(torch.uint8)
 B=torch.where(a,c,torch.zeros_like(c)).to(torch.int64)
 G=torch.where(a,b>>15&1,torch.zeros_like(b)).to(torch.int64)
 del c,u
 I=lo[:,:H].contiguous().view(torch.int32)
 J=lo[:,H:].contiguous().view(torch.int32)
 m=(8*torch.arange(4,device=w.device,dtype=torch.int64)).view(1,1,1,4)
 O=B[:,:H].reshape(n,4,T,4)
 P=B[:,H:].reshape(n,4,T,4)
 X=G[:,:H].reshape(n,4,T,4)
 Y=G[:,H:].reshape(n,4,T,4)
 x=torch.zeros(n,2,T,dtype=torch.int64,device=w.device)
 for j in range(2):
  for E in range(2):
   i=2*j+E
   x[:,j]+=((O[:,i]<<m[:,0]+2*(2*E))+(P[:,i]<<m[:,0]+2*(2*E+1))).sum(-1)
 y=torch.zeros(n,T,dtype=torch.int64,device=w.device)
 for i in range(4):
  y+=((X[:,i]<<m[:,0]+2*i)+(Y[:,i]<<m[:,0]+2*i+1)).sum(-1)
 x=s2s_cx_q11_i32_unpooler1s45c_unpooler1s5a(x).reshape(n,2*T)
 y=s2s_cx_q11_i32_unpooler1s45c_unpooler1s5a(y)
 del O,P,X,Y,B,G
 h=base7<<8
 v0=torch.tensor([h],dtype=torch.int16).view(torch.bfloat16).float().item()
 exc=(~a).nonzero()
 cnt=torch.bincount(exc[:,0],minlength=n)if len(exc)else torch.zeros(n,dtype=torch.long,device=w.device)
 Z=int(cnt.max().item())
 emax=max(8,(Z+7)//8*8)
 q=(emax+31)//32*32
 V=s2s_cx_q11_i32_unpooler1s45c_unpooler1s5a(torch.tensor([(h&65535)<<16],dtype=torch.int64)).item()
 tbl=torch.full((n,q),V,dtype=torch.int32,device=w.device)
 if len(exc):
  g,U=(exc[:,0],exc[:,1])
  start=torch.cumsum(cnt,0)-cnt
  W=torch.arange(len(g),device=w.device)-start[g]
  R=(b[g,U].to(torch.int64)&65535)<<16|U.to(torch.int64)
  tbl[g,W]=s2s_cx_q11_i32_unpooler1s45c_unpooler1s5a(R)
 buf=torch.cat([I,J,x,y,tbl],1).contiguous()
 rs=buf.shape[1]
 assert rs==11*T+q
 C=exc[:,1]if len(exc)else torch.zeros(0,dtype=torch.long,device=w.device)
 A=[int(v)for v in C[:8].tolist()]+[0,5,k//2-1,k//2,k//2+1,k-1]
 st=dict(n=n,k=k,buf=buf,rs=rs,emax=emax,basew=base7*16843009,v0=float(v0),scale=0.5 if sh else 1.0,nexc=len(exc),sh=sh)
 del b,a,lo,I,J,tbl,exc
 return(st,A)
s2s_CW8_0_unpooler1s45c_unpooler1s5a=gl.constexpr('{\n.reg .b32 h, s, w0, w1, a, b, xl, xh, yl, yh, fa, fb, fc, fd, sh;\nmov.b64 {xl, xh}, $5;\nmov.b64 {yl, yh}, $6;\nshr.b32 h, $3, 0;\nand.b32 h, h, 0x03030303;\nsub.u32 sh, 7, $8;\nshl.b32 s, $4, sh;\nand.b32 s, s, 0x80808080;\nor.b32 h, h, s;\nadd.u32 h, h, $7;\nprmt.b32 w0, $1, h, 0x5140;\nprmt.b32 w1, $1, h, 0x7362;\nmov.b32 a, 0;\nshl.b32 fa, w0, 16;\nand.b32 fb, w0, 0xFFFF0000;\nshl.b32 fc, xl, 16;\nand.b32 fd, xl, 0xFFFF0000;\nfma.rn.f32 a, fa, fc, a;\nfma.rn.f32 a, fb, fd, a;\nshl.b32 fa, w1, 16;\nand.b32 fb, w1, 0xFFFF0000;\nshl.b32 fc, xh, 16;\nand.b32 fd, xh, 0xFFFF0000;\nfma.rn.f32 a, fa, fc, a;\nfma.rn.f32 a, fb, fd, a;\nshr.b32 h, $3, 2;\nand.b32 h, h, 0x03030303;\nsub.u32 sh, 6, $8;\nshl.b32 s, $4, sh;\nand.b32 s, s, 0x80808080;\nor.b32 h, h, s;\nadd.u32 h, h, $7;\nprmt.b32 w0, $2, h, 0x5140;\nprmt.b32 w1, $2, h, 0x7362;\nmov.b32 b, 0;\nshl.b32 fa, w0, 16;\nand.b32 fb, w0, 0xFFFF0000;\nshl.b32 fc, yl, 16;\nand.b32 fd, yl, 0xFFFF0000;\nfma.rn.f32 b, fa, fc, b;\nfma.rn.f32 b, fb, fd, b;\nshl.b32 fa, w1, 16;\nand.b32 fb, w1, 0xFFFF0000;\nshl.b32 fc, yh, 16;\nand.b32 fd, yh, 0xFFFF0000;\nfma.rn.f32 b, fa, fc, b;\nfma.rn.f32 b, fb, fd, b;\nadd.f32 $0, a, b;\n}')
s2s_CW8_1_unpooler1s45c_unpooler1s5a=gl.constexpr('{\n.reg .b32 h, s, w0, w1, a, b, xl, xh, yl, yh, fa, fb, fc, fd, sh;\nmov.b64 {xl, xh}, $5;\nmov.b64 {yl, yh}, $6;\nshr.b32 h, $3, 4;\nand.b32 h, h, 0x03030303;\nsub.u32 sh, 5, $8;\nshl.b32 s, $4, sh;\nand.b32 s, s, 0x80808080;\nor.b32 h, h, s;\nadd.u32 h, h, $7;\nprmt.b32 w0, $1, h, 0x5140;\nprmt.b32 w1, $1, h, 0x7362;\nmov.b32 a, 0;\nshl.b32 fa, w0, 16;\nand.b32 fb, w0, 0xFFFF0000;\nshl.b32 fc, xl, 16;\nand.b32 fd, xl, 0xFFFF0000;\nfma.rn.f32 a, fa, fc, a;\nfma.rn.f32 a, fb, fd, a;\nshl.b32 fa, w1, 16;\nand.b32 fb, w1, 0xFFFF0000;\nshl.b32 fc, xh, 16;\nand.b32 fd, xh, 0xFFFF0000;\nfma.rn.f32 a, fa, fc, a;\nfma.rn.f32 a, fb, fd, a;\nshr.b32 h, $3, 6;\nand.b32 h, h, 0x03030303;\nsub.u32 sh, 4, $8;\nshl.b32 s, $4, sh;\nand.b32 s, s, 0x80808080;\nor.b32 h, h, s;\nadd.u32 h, h, $7;\nprmt.b32 w0, $2, h, 0x5140;\nprmt.b32 w1, $2, h, 0x7362;\nmov.b32 b, 0;\nshl.b32 fa, w0, 16;\nand.b32 fb, w0, 0xFFFF0000;\nshl.b32 fc, yl, 16;\nand.b32 fd, yl, 0xFFFF0000;\nfma.rn.f32 b, fa, fc, b;\nfma.rn.f32 b, fb, fd, b;\nshl.b32 fa, w1, 16;\nand.b32 fb, w1, 0xFFFF0000;\nshl.b32 fc, yh, 16;\nand.b32 fd, yh, 0xFFFF0000;\nfma.rn.f32 b, fa, fc, b;\nfma.rn.f32 b, fb, fd, b;\nadd.f32 $0, a, b;\n}')
@gluon.jit
def s2s_q11_w8_unpooler1s45c_unpooler1s5a(X,X64,B,O,v0,scale,BASEW:gl.constexpr,EMAX:gl.constexpr,RS:gl.constexpr,ZP:gl.constexpr=0):
 L:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0])
 t=gl.arange(0,256,layout=L)
 j=t%128
 group=t//128
 g4=group*4
 row=B+gl.program_id(0)*RS
 la0=gl.load(row+group*256+j,eviction_policy='evict_first')
 la1=gl.load(row+group*256+128+j,eviction_policy='evict_first')
 lb0=gl.load(row+512+group*256+j,eviction_policy='evict_first')
 lb1=gl.load(row+512+group*256+128+j,eviction_policy='evict_first')
 cw=gl.load(row+1024+group*128+j,eviction_policy='evict_first')
 sg=gl.load(row+1280+j,eviction_policy='evict_first')
 if ZP>0:
  s2s_gdc_wait()
 xa0=gl.load(X64+group*256+j)
 xa1=gl.load(X64+group*256+128+j)
 xb0=gl.load(X64+512+group*256+j)
 xb1=gl.load(X64+512+group*256+128+j)
 if ZP>0:
  s2s_gdc_trigger()
 base=gl.full([256],BASEW,gl.int32,layout=L)
 p0=gl.inline_asm_elementwise(s2s_CW8_0_unpooler1s45c_unpooler1s5a,'=r,r,r,r,r,l,l,r,r',[la0,lb0,cw,sg,xa0,xb0,base,g4],dtype=gl.float32,is_pure=True,pack=1)
 p1=gl.inline_asm_elementwise(s2s_CW8_1_unpooler1s45c_unpooler1s5a,'=r,r,r,r,r,l,l,r,r',[la1,lb1,cw,sg,xa1,xb1,base,g4],dtype=gl.float32,is_pure=True,pack=1)
 part=p0+p1
 actual=gl.full([256],0.0,gl.float32,layout=L)
 for ei in range(gl.cdiv(EMAX,256)):
  e=ei*256+t
  ent=gl.load(row+1408+e,mask=e<EMAX,other=0)
  ek=ent&65535
  ew=(ent>>16<<16).to(gl.float32,bitcast=True)
  real=(e<EMAX)&(ew!=v0)
  xk=gl.load(X+ek,mask=real,other=0.0).to(gl.float32)
  part-=xk*v0
  actual+=xk*ew
 rv=(gl.sum(part,0)+gl.sum(actual,0))*scale
 gl.store(O+gl.program_id(0),rv.to(gl.bfloat16))
 if ZP>0:
  gl.store(O+1024+gl.program_id(0)*ZP+t,gl.zeros([256],gl.bfloat16,layout=L),mask=t<ZP)
def s2s_cx_q11_run_unpooler1s45c_unpooler1s5a(x,st):
 n=st['n']
 out=torch.empty((1,n),device=x.device,dtype=torch.bfloat16)
 s2s_q11_w8_unpooler1s45c_unpooler1s5a[n,](x,x.view(torch.int64),st['buf'],out,st['v0'],st['scale'],st['basew'],st['emax'],st['rs'],num_warps=4,maxnreg=48)
 return out
def s2s_cand_prepare_unpooler1s45c_unpooler1s5a(w):
 w=w[:1024].contiguous()
 n,k=w.shape
 c=w.device
 st,a=s2s_cx_q11_build_unpooler1s45c_unpooler1s5a(w)
 b=lambda xx,st=st:s2s_cx_q11_run_unpooler1s45c_unpooler1s5a(xx,st)
 if not s2s_q11_check_unpooler1s45c_unpooler1s5a(b,w,a):
  raise RuntimeError('cx_q11: correctness self-check failed (sh=%d, nexc=%d, emax=%d)'%(st['sh'],st['nexc'],st['emax']))
 for _ in range(2):
  b(torch.zeros((1,k),device=c,dtype=torch.bfloat16))
 torch.cuda.synchronize()
 return dict(run=b,n=n,st=st,info=dict(path='q11',nexc=st['nexc'],emax=st['emax'],sh=st['sh']))
def s2s_cand_prepare_unpooler1s5a(w):
 return s2s_cand_prepare_unpooler1s45c_unpooler1s5a(w)
def s2s_unpool1_pad(x,st,pdl=False):
 out=torch.empty((1,8192),device=x.device,dtype=torch.bfloat16)
 s2s_q11_w8_unpooler1s45c_unpooler1s5a[1024,](x,x.view(torch.int64),st['buf'],out,st['v0'],st['scale'],st['basew'],st['emax'],st['rs'],7,num_warps=4,maxnreg=48,launch_pdl=pdl)
 return out
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import tma,mbarrier,fence_async_shared,warpgroup_mma,warpgroup_mma_wait
def s2s8_compress12(w,bk=128):
 bk=int(bk)
 """w: bf16 [N, K] -> lo uint8 [N, K], nb uint8 [N, K//2], base7, exceptions (n, k, bf16 bits)."""
 N,K=w.shape
 b=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 lo=b&0xFF
 s=(b>>15)&1
 g=(b>>8)&0x7F
 e=torch.bincount(g.flatten(),minlength=128)
 j=e.unfold(0,8,1).sum(1)
 base7=int(j.argmax())
 c=g-base7
 a=(c>=0)&(c<=7)
 q=torch.where(a,c|(s<<3),torch.zeros_like(c))
 lo=torch.where(a,lo,torch.zeros_like(lo)).to(torch.uint8)
 h=q.view(N,K//bk,2,bk//2)
 nb=(h[:,:,0,:]|(h[:,:,1,:]<<4)).to(torch.uint8).reshape(N,K//2).contiguous()
 exc=(~a).nonzero()
 v0=torch.tensor([base7<<8],dtype=torch.int16).view(torch.bfloat16).float().item()
 return dict(lo=lo.contiguous(),nb=nb,base7=base7,exc=exc,excw=w[exc[:,0],exc[:,1]],v0=v0,N=N,K=K,bk=bk)
def s2s8_pack_tiles(c,bn):
 N,K,bk=c['N'],c['K'],c['bk']
 h=bk//2
 lo=c['lo'].view(N//bn,bn,K//bk,2,h).permute(0,2,3,1,4)
 nb=c['nb'].view(N//bn,bn,K//bk,1,h).permute(0,2,3,1,4)
 return torch.cat([lo,nb],2).contiguous()
def s2s8_pack_frag64(c,bw):
 P=s2s8_pack_tiles(c,bw)
 e,b=P.shape[0],P.shape[1]
 nw=bw//16
 return P.view(e,b,3,nw,2,8,2,2,4,2).permute(0,1,2,3,5,8,6,7,4,9).contiguous()
def s2s8_cx_q8_check_qkv_gate8b(run,wf,exc_cols,k):
 b=wf.device
 g=torch.Generator(device=b)
 g.manual_seed(808)
 for m,e in((8,False),(7,False),(2,False),(8,True),(5,False)):
  x=torch.randn(m,k,generator=g,device=b)
  if e:
   x[:,::97]*=40.0
   x[min(3,m-1)]*=100.0
  x=x.to(torch.bfloat16)
  a=max(1,m//2)
  x[:a]=0
  t=exc_cols[torch.arange(a,device=b)%max(1,exc_cols.numel())]if exc_cols.numel()else \
   torch.arange(a,device=b)*37
  y=(2.0**(torch.arange(a,device=b)%7-3)).to(torch.bfloat16)
  x[torch.arange(a,device=b),t]=y
  x=x.contiguous()
  c=x.float()@wf.T
  for _ in range(3):
   o=run(x)
   torch.cuda.synchronize()
   if o.shape!=c.shape or o.dtype!=torch.bfloat16:
    return False
   o=o.float()
   if not torch.isfinite(o).all():
    return False
   j=((o-c).norm()/c.norm()).item()
   z=c.norm(dim=1).clamp_min(1e-20)
   q=(o-c).norm(dim=1)/z
   if j>7e-3 or q[a:].max().item()>3e-2 if m>a else j>7e-3:
    return False
   if q[:a].max().item()>5e-4:
    return False
 return True
def s2s8_cx_qb_exc_lists_qkv_gate16c(c,rb,bounds,min_emax=16):
 N,K=c['N'],c['K']
 S=len(bounds)-1
 e=(N//rb)*S
 exc,excw=c['exc'],c['excw']
 g=exc.device
 m=exc[:,1]//64
 j=torch.zeros_like(m)
 for q in range(1,S):
  j+=(m>=bounds[q]).to(m.dtype)
 a=(exc[:,0]//rb)*S+j
 cnt=torch.bincount(a,minlength=e)
 emax=max(min_emax,triton.next_power_of_2(int(cnt.max().item())if len(exc)else 1))
 b=torch.argsort(a,stable=True)
 exc,excw,a=exc[b],excw[b],a[b]
 start=torch.cumsum(cnt,0)-cnt
 h=torch.arange(len(exc),device=g)-start[a]
 ek=torch.zeros(e,emax,dtype=torch.int32,device=g)
 ew=torch.full((e,emax),c['v0'],dtype=torch.bfloat16,device=g)
 if len(exc):
  ek[a,h]=(((exc[:,0]%rb)<<16)|exc[:,1]).to(torch.int32)
  ew[a,h]=excw
 return ek.contiguous(),ew.contiguous(),emax
s2s8_cx_tz8_BT_qkv_gate8e=8
s2s8_cx_tz8_RB_qkv_gate8e=192
s2s8_cx_tz8_S_qkv_gate8e=11
s2s8_NSPLIT=gl.constexpr(11)
s2s8_TRIG=gl.constexpr(True)
s2s8_cx_tz8_ST_qkv_gate8e=4
s2s8_cx_tz8_REGS_qkv_gate8e=152
s2s8_cx_tz8_XREGS_qkv_gate8e=88
s2s8_cx_tz8_TAIL_qkv_gate8e=2
s2s8_cx_tz8_DLY_qkv_gate8e=4
@gluon.jit
def s2s8_cx_tz8_load_qkv_gate8e(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr):
 NB:gl.constexpr=BT*64*2+9*2048
 if s2s8_TRIG:
  s2s_gdc_trigger()
 for it in range(STAGES,n_it):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  r=(it*G+gid)*72
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(s),wbig.index(s))
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(s),wsm.index(s))
  tma.async_copy_global_to_shared(xdesc,[0,(kb0+it)*64],ready.index(s),xs.index(s))
s2s8_cx_rn8_ASM0_qkv_gate8g=gl.constexpr("""{
.reg .b32 h;
and.b32 h, $3, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
s2s8_cx_rn8_ASM1_qkv_gate8g=gl.constexpr("""{
.reg .b32 h;
shf.r.wrap.b32 h, $3, $3, 4;
and.b32 h, h, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
@gluon.jit
def s2s8_cx_rn8_dec_qkv_gate8g(wbig,wsm,s,cid:gl.constexpr,base,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 big=wbig.index(s)._reinterpret(gl.uint8,[1024,16],flat)
 ca=big.slice(128*(3*cid),128).load(tl_l)
 cb=big.slice(128*(3*cid+1),128).load(tl_l)
 if cid==2:
  cn=wsm.index(s)._reinterpret(gl.uint8,[128,16],flat).load(tl_l)
 else:
  cn=big.slice(128*(3*cid+2),128).load(tl_l)
 t0=gl.inline_asm_elementwise(s2s8_cx_rn8_ASM0_qkv_gate8g,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 t1=gl.inline_asm_elementwise(s2s8_cx_rn8_ASM1_qkv_gate8g,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 u0=t0.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 u1=t1.reshape([4,8,4,2,2,2,2]).permute([0,5,1,3,4,2,6]).reshape([64,32])
 return gl.convert_layout(gl.join(u0,u1).permute([0,2,1]).reshape([64,64]),la)
@gluon.jit
def s2s8_cx_rn8_step_qkv_gate8g(j,acc,xs,wbig,wsm,ready,empty,base,cid:gl.constexpr,STAGES:gl.constexpr,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 s=j%STAGES
 mbarrier.wait(ready.index(s),(j//STAGES)&1)
 w=s2s8_cx_rn8_dec_qkv_gate8g(wbig,wsm,s,cid,base,tl_l,flat,la)
 acc=warpgroup_mma(w,xs.index(s).permute([1,0]),acc,is_async=True)
 acc,w=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w])
 mbarrier.arrive(empty.index(s),count=1)
 return acc
@gluon.jit
def s2s8_cx_rn8_k_qkv_gate8g(xdesc,bdesc,sdesc,X,EK,EW,O,CNT,WS,CNT2,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,TAIL:gl.constexpr,DLY:gl.constexpr,NT:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB:gl.constexpr=K//64
 G:gl.constexpr=NT*S
 gid=sp*NT+pn
 kb0=(sp*KB)//S
 n_it=((sp+1)*KB)//S-kb0
 xs=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BT,64],xdesc.layout)
 wbig=gl.allocate_shared_memory(gl.uint8,[STAGES,64,256],bdesc.layout)
 wsm=gl.allocate_shared_memory(gl.uint8,[STAGES,8,256],sdesc.layout)
 E2:gl.constexpr=2*EMAX
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,EMAX*2),element_bitwidth=16,rank=2)
 dc0=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc1=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 dc2=gl.allocate_shared_memory(gl.bfloat16,[64,E2],d_l)
 xgs=gl.allocate_shared_memory(gl.bfloat16,[BT,E2],d_l)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 prog=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  mbarrier.init(empty.index(i),count=3)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 mbarrier.init(prog,count=1)
 fence_async_shared()
 NB:gl.constexpr=BT*64*2+9*2048
 for i in gl.static_range(STAGES):
  ok=i<n_it
  r=(i*G+gid)*72
  mbarrier.expect(ready.index(i),NB,pred=ok)
  tma.async_copy_global_to_shared(bdesc,[r,0],ready.index(i),wbig.index(i),pred=ok)
  tma.async_copy_global_to_shared(sdesc,[r+64,0],ready.index(i),wsm.index(i),pred=ok)
  tma.async_copy_global_to_shared(xdesc,[0,(kb0+i)*64],ready.index(i),xs.index(i),pred=ok)
 gl.warp_specialize([(s2s8_cx_rn8_c0_qkv_gate8g_s5qfix_b,(xs,wbig,wsm,dc0,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7,N,BT,STAGES,TAIL,DLY,EMAX)),(s2s8_cx_rn8_c1_qkv_gate8g_s5qfix_b,(xs,wbig,wsm,dc1,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7,N,BT,STAGES,TAIL,DLY,EMAX)),(s2s8_cx_rn8_c2_qkv_gate8g_s5qfix_b,(xs,wbig,wsm,dc2,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7,N,BT,STAGES,TAIL,DLY,EMAX)),(s2s8_cx_tz8_load_qkv_gate8e,(xdesc,bdesc,sdesc,xs,wbig,wsm,ready,empty,n_it,kb0,gid,G,BT,STAGES)),(s2s8_cx_tz8_exc_qkv_gate8e_s5qfix_b,(X,EK,EW,O,CNT,dc0,dc1,dc2,xgs,excb,zb,prog,M,v0,pn,sp,N,K,BT,S,EMAX))],[4,4,1,2],[REGS,REGS,40,XREGS])
def s2s8_cx_rn8_recode_qkv_gate8g(nbp):
 e=nbp.shape
 v=nbp.reshape(-1,4).to(torch.int32)
 a,b=v&15,(v>>4)&15
 g,m,h,q=a&7,a>>3,b&7,b>>3
 c=torch.roll(q,shifts=1,dims=1)
 j=g|(c<<3)|(h<<4)|(m<<7)
 return j.to(torch.uint8).reshape(e)
def s2s8_cx_rn8_verify_qkv_gate8g(old,new,base7):
 o=old.reshape(-1,4).to(torch.int32)
 g,h=o&15,(o>>4)&15
 c=((g&7)+base7)|((g>>3)<<7)
 e=((h&7)+base7)|((h>>3)<<7)
 v=new.reshape(-1,4).to(torch.int32)
 a=(v&0x87)+base7
 j=(v>>4)|((torch.roll(v,shifts=-1,dims=1)&0xF)<<4)
 b=(j&0x87)+base7
 ok=bool(torch.equal(c,a))and bool(torch.equal(e,b))
 ok=ok and int(a.max().item())<=255 and int(b.max().item())<=255
 return ok
@gluon.jit
def s2s8_cx_tz8_exc_qkv_gate8e_s5qfix_b(X,EK,EW,O,CNT,dc0,dc1,dc2,xgs,excb,zb,prog,M,v0,pn,sp,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,EMAX:gl.constexpr):
 if s2s8_TRIG:
  s2s_gdc_trigger()
 E2:gl.constexpr=2*EMAX
 L:gl.constexpr=gl.BlockedLayout([1,1],[1,32],[2,1],[1,0])
 TB:gl.constexpr=min(BT,1024//E2)
 eb=pn*S+sp
 e2=gl.arange(0,E2,layout=gl.SliceLayout(0,L))
 ei=e2&(EMAX-1)
 ek=gl.load(EK+eb*EMAX+ei)
 actual=gl.load(EW+eb*EMAX+ei).to(gl.bfloat16)
 dv=gl.where(actual.to(gl.float32)!=v0,gl.where(e2<EMAX,(-v0).to(gl.bfloat16),actual),0.0).to(gl.bfloat16)
 dve=gl.expand_dims(dv,0)
 rlx=gl.expand_dims(ek>>16,0)
 kk=gl.expand_dims(ek&0xFFFF,0)
 valid=gl.expand_dims(actual.to(gl.float32)!=v0,0)
 zero=gl.zeros([16,E2],gl.bfloat16,layout=L)
 for r0 in gl.static_range(0,64,16):
  rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
  dc0.slice(r0,16).store(gl.where(rows==rlx,dve,zero))
  dc1.slice(r0,16).store(gl.where((rows+64)==rlx,dve,zero))
  dc2.slice(r0,16).store(gl.where((rows+128)==rlx,dve,zero))
 for t0 in gl.static_range(0,BT,TB):
  t=gl.expand_dims(t0+gl.arange(0,TB,layout=gl.SliceLayout(1,L)),1)
  xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0)
  xgs.slice(t0,TB).store(xg)
 fence_async_shared()
 gl.barrier()
 mbarrier.arrive(excb,count=1)
@gluon.jit
def s2s8_cx_rn8_cons_qkv_gate8g_s5qfix_b(cid:gl.constexpr,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,DLY:gl.constexpr,EMAX:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 if s2s8_TRIG:
  s2s_gdc_trigger()
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 for j in range(0,n_it-DLY):
  acc=s2s8_cx_rn8_step_qkv_gate8g(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 if cid==0:
  mbarrier.arrive(prog,count=1)
 for j in range(n_it-DLY,n_it-TAIL):
  acc=s2s8_cx_rn8_step_qkv_gate8g(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 for j in range(n_it-TAIL,n_it):
  acc=s2s8_cx_rn8_step_qkv_gate8g(j,acc,xs,wbig,wsm,ready,empty,base,cid,STAGES,tl_l,flat,la)
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dc.slice(0,EMAX,dim=1),xgs.slice(0,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 acc=warpgroup_mma(dc.slice(EMAX,EMAX,dim=1),xgs.slice(EMAX,EMAX,dim=1).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma_wait(num_outstanding=0,deps=[acc])
 ol:gl.constexpr=gl.BlockedLayout([2,1],[32,1],[1,4],[0,1])
 v=gl.convert_layout(acc,ol)
 ro=pn*192+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,ol))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,ol))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 gl.store(WS+sp*(BT*N)+offs,v)
 gl.barrier()
 cnt=gl.atomic_add(CNT2+pn*3+cid,1,sem='acq_rel')
 if cnt==s2s8_NSPLIT-1:
  tot=gl.load(WS+offs,cache_modifier='.cg')
  for k in gl.static_range(1,s2s8_NSPLIT):
   tot+=gl.load(WS+k*(BT*N)+offs,cache_modifier='.cg')
  gl.store(O+offs,tot.to(gl.bfloat16))
  gl.store(CNT2+pn*3+cid,0)
@gluon.jit
def s2s8_cx_rn8_c0_qkv_gate8g_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,DLY:gl.constexpr,EMAX:gl.constexpr):
 s2s8_cx_rn8_cons_qkv_gate8g_s5qfix_b(0,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7,N,BT,STAGES,TAIL,DLY,EMAX)
@gluon.jit
def s2s8_cx_rn8_c1_qkv_gate8g_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,DLY:gl.constexpr,EMAX:gl.constexpr):
 s2s8_cx_rn8_cons_qkv_gate8g_s5qfix_b(1,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7,N,BT,STAGES,TAIL,DLY,EMAX)
@gluon.jit
def s2s8_cx_rn8_c2_qkv_gate8g_s5qfix_b(xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,TAIL:gl.constexpr,DLY:gl.constexpr,EMAX:gl.constexpr):
 s2s8_cx_rn8_cons_qkv_gate8g_s5qfix_b(2,xs,wbig,wsm,dc,xgs,ready,empty,excb,zb,prog,n_it,O,WS,CNT2,pn,sp,BASE7,N,BT,STAGES,TAIL,DLY,EMAX)
def s2s8_run(x,st):
 m=x.shape[0]
 n,k=st['n'],st['k']
 out=torch.empty((s2s8_cx_tz8_BT_qkv_gate8e,n),device=x.device,dtype=torch.bfloat16)
 a=TensorDescriptor.from_tensor(x,[s2s8_cx_tz8_BT_qkv_gate8e,64],st['xlay'])
 s2s8_cx_rn8_k_qkv_gate8g[(n//s2s8_cx_tz8_RB_qkv_gate8e,s2s8_cx_tz8_S_qkv_gate8e)](a,st['bdesc'],st['sdesc'],x,st['ek'],st['ew'],out,st['cnt'],st['ws'],st['cnt2'],st['v0'],m,st['base7'],n,k,s2s8_cx_tz8_BT_qkv_gate8e,s2s8_cx_tz8_S_qkv_gate8e,s2s8_cx_tz8_ST_qkv_gate8e,st['emax'],s2s8_cx_tz8_REGS_qkv_gate8e,s2s8_cx_tz8_XREGS_qkv_gate8e,s2s8_cx_tz8_TAIL_qkv_gate8e,s2s8_cx_tz8_DLY_qkv_gate8e,n//s2s8_cx_tz8_RB_qkv_gate8e,num_warps=4)
 return out[:m]
def s2s8_prepare(w):
 w=w[:2304].contiguous()
 n,k=w.shape
 a=w.device
 S=s2s8_cx_tz8_S_qkv_gate8e
 B=k//64
 u=n//s2s8_cx_tz8_RB_qkv_gate8e
 G=u*S
 assert n%s2s8_cx_tz8_RB_qkv_gate8e==0 and k%64==0 and 3*S<64 and G<=132
 assert B//S>=s2s8_cx_tz8_ST_qkv_gate8e and B//S>s2s8_cx_tz8_DLY_qkv_gate8e
 V=w.float()
 c=s2s8_compress12(w,64)
 base7=int(c['base7'])
 assert base7+7<=127
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=a)
 j=s2s8_pack_frag64(c,64)
 A,z=j.shape[0],j.shape[1]
 j=j.reshape(A,z,3,2048).clone()
 h=j[:,:,2,:].contiguous()
 e=s2s8_cx_rn8_recode_qkv_gate8g(h)
 assert s2s8_cx_rn8_verify_qkv_gate8g(h,e,base7),'recode not bit-exact'
 j[:,:,2,:]=e
 del h,e
 m=j.reshape(A//3,3,z,3,2048).permute(0,2,1,3,4).contiguous().view(u*z,18432)
 del j
 b=[(s*B)//S for s in range(S+1)]
 C=max(b[s+1]-b[s]for s in range(S))
 L=torch.tensor(b,dtype=torch.long,device=a)
 D=torch.arange(B,device=a)
 R=torch.searchsorted(L,D,right=True)-1
 O=D-L[R]
 P=torch.arange(u,device=a)
 J=(O[None,:]*G+R[None,:]*u+P[:,None]).reshape(-1)
 TM=torch.zeros(C*G,18432,device=a,dtype=torch.uint8)
 TM[J]=m
 del m
 TM=TM.view(-1,256).contiguous()
 q=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 ek,ew,emax=s2s8_cx_qb_exc_lists_qkv_gate16c(c,s2s8_cx_tz8_RB_qkv_gate8e,b)
 assert emax<=128
 st=dict(n=n,k=k,TM=TM,bdesc=TensorDescriptor.from_tensor(TM,[64,256],q),sdesc=TensorDescriptor.from_tensor(TM,[8,256],q),ek=ek,ew=ew,emax=emax,v0=float(c['v0']),base7=base7,xlay=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2),cnt=torch.zeros(u+1,device=a,dtype=torch.int32),ws=torch.empty((S,s2s8_cx_tz8_BT_qkv_gate8e,n),device=a,dtype=torch.float32),cnt2=torch.zeros(u*3,device=a,dtype=torch.int32))
 del c
 M=lambda xx:s2s8_run(xx,st)
 if not s2s8_cx_q8_check_qkv_gate8b(M,V,exc_cols,k):
  raise RuntimeError('qkv8 (FP32 partials) self-check failed')
 g=torch.Generator(device=a)
 g.manual_seed(4245)
 for t in(8,1,5):
  x=torch.randn((t,k),generator=g,device=a).to(torch.bfloat16)
  E=x.double()@w.double().T
  y=M(x)
  if((y.double()-E).norm()/E.norm()).item()>3e-3:
   raise RuntimeError('qkv8 (FP32 partials) precision check failed')
 torch.cuda.synchronize()
 return st
S2S_CUDA=r'''
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace s2s{
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint4 ld_w(const bf16*p){
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
return r;
}
__device__ __forceinline__ float4 ld_w4f(const float*p){
float4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
:"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p));
return r;
}
__device__ __noinline__ void pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
__device__ __forceinline__ void pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
__device__ __forceinline__ void mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

struct PRP{
const bf16*X;int ldx;int T;int K;
const bf16*W;bf16*Y;int N;
const float*XR;int ldxr;
const float*WR;
float*PART;
};

constexpr int RROWS=32,RS=16,RKSEG=8192/RS,NRC=(256/RROWS)*RS;

__device__ __forceinline__ void router_cta(const PRP&p,int b,float*xs){
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int rg=b/RS,s=b-rg*RS;
const int row0=rg*RROWS+warp*2;
float4 w[2][4];
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int j=0;j<4;j++)
w[r][j]=ld_w4f(p.WR+(size_t)(row0+r)*8192+s*RKSEG+j*128+lane*4);
pdl_wait();
const int T=p.T;
for(int v=threadIdx.x;v<T*(RKSEG/4);v+=blockDim.x){
const int t=v/(RKSEG/4),c=v-t*(RKSEG/4);
*reinterpret_cast<float4*>(xs+t*RKSEG+c*4)=
__ldcg(reinterpret_cast<const float4*>(p.XR+(size_t)t*p.ldxr+s*RKSEG)+c);
}
__syncthreads();
pdl_trigger();
float a[2][8];
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int t=0;t<8;t++)a[r][t]=0.f;
#pragma unroll
for(int t=0;t<8;t++){
if(t<T){
#pragma unroll
for(int j=0;j<4;j++){
const float4 xv=*reinterpret_cast<const float4*>(xs+t*RKSEG+j*128+lane*4);
#pragma unroll
for(int r=0;r<2;r++){
a[r][t]=fmaf(w[r][j].x,xv.x,a[r][t]);
a[r][t]=fmaf(w[r][j].y,xv.y,a[r][t]);
a[r][t]=fmaf(w[r][j].z,xv.z,a[r][t]);
a[r][t]=fmaf(w[r][j].w,xv.w,a[r][t]);
}
}
}
}
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int t=0;t<8;t++)
#pragma unroll
for(int off=16;off>0;off>>=1)a[r][t]+=__shfl_xor_sync(0xffffffffu,a[r][t],off);
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int t=0;t<8;t++)
if(lane==r*8+t&&t<T)p.PART[((size_t)s*T+t)*256+row0+r]=a[r][t];
}

__device__ __forceinline__ void pooler_cta(const PRP&p,int blk,float(*red)[16][9]){
constexpr int NWP=16;
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int g=lane>>2,t=lane&3;
const int row=blk*16+g;
const int K=p.K,T=p.T;
const int kseg=K/NWP,k0=warp*kseg,nc=kseg/64;
const bf16*r0=p.W+(size_t)row*K+k0+8*t;
const bf16*r1=r0+(size_t)8*K;
const bool xok=g<T;
const bf16*xp=p.X+(size_t)(xok?g:0)*p.ldx+k0+8*t;
uint4 wb[4],xb[2];
if(nc>0){
wb[0]=ld_w(r0);wb[1]=ld_w(r0+32);wb[2]=ld_w(r1);wb[3]=ld_w(r1+32);
}
pdl_wait();
xb[0]=make_uint4(0,0,0,0);xb[1]=make_uint4(0,0,0,0);
if(nc>0&&xok){
xb[0]=__ldcg(reinterpret_cast<const uint4*>(xp));
xb[1]=__ldcg(reinterpret_cast<const uint4*>(xp+32));
}
pdl_trigger();
float acc[4]={0.f,0.f,0.f,0.f};
for(int c=0;c<nc;c++){
const uint32_t*ag=reinterpret_cast<const uint32_t*>(&wb[0]);
const uint32_t*a8=reinterpret_cast<const uint32_t*>(&wb[2]);
const uint32_t*xg=reinterpret_cast<const uint32_t*>(&xb[0]);
#pragma unroll
for(int i=0;i<4;i++)mma(acc,ag[2*i],a8[2*i],ag[2*i+1],a8[2*i+1],xg[2*i],xg[2*i+1]);
const int cn=c+1;
if(cn<nc){
wb[0]=ld_w(r0+cn*64);wb[1]=ld_w(r0+cn*64+32);
wb[2]=ld_w(r1+cn*64);wb[3]=ld_w(r1+cn*64+32);
if(xok){
xb[0]=__ldcg(reinterpret_cast<const uint4*>(xp+cn*64));
xb[1]=__ldcg(reinterpret_cast<const uint4*>(xp+cn*64+32));
}
}
}
red[warp][g][2*t]=acc[0];
red[warp][g][2*t+1]=acc[1];
red[warp][g+8][2*t]=acc[2];
red[warp][g+8][2*t+1]=acc[3];
__syncthreads();
for(int v=threadIdx.x;v<16*T;v+=NWP*32){
const int tok=v>>4,r=v&15;
float sum=0.f;
#pragma unroll
for(int w=0;w<NWP;w++)sum+=red[w][r][tok];
p.Y[(size_t)tok*p.N+blk*16+r]=__float2bfloat16(sum);
}
}

__global__ void __launch_bounds__(512,2)poolrt_kernel(const PRP p){
__shared__ __align__(16)float smem[8*RKSEG];
if((int)blockIdx.x<NRC)router_cta(p,blockIdx.x,smem);
else pooler_cta(p,blockIdx.x-NRC,reinterpret_cast<float(*)[16][9]>(smem));
}

constexpr int O12_RB=4,O12_NWK=2;
__device__ __forceinline__ void o12_mbar_init(uint32_t bar){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
__device__ __forceinline__ void o12_expect(uint32_t bar,uint32_t bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");
}
__device__ __forceinline__ void o12_bulk(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");
}
__device__ __forceinline__ void o12_wait(uint32_t bar){
asm volatile("{\n.reg .pred p;\nO12W:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra O12W;\n}"
::"r"(bar):"memory");
}
__device__ __forceinline__ uint4 o12_lds(uint32_t a){
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"r"(a));
return r;
}
__device__ __forceinline__ void o12_dec4(uint32_t lo,uint32_t nb,uint32_t base4,uint32_t&r0,uint32_t&r1){
const uint32_t t=nb&0x0F0F0F0Fu;
const uint32_t hi=(t&0x08080808u)*15u+t+base4;
r0=__byte_perm(lo,hi,0x5140);
r1=__byte_perm(lo,hi,0x7362);
}

struct O12P{
const bf16*X;const uint8_t*WQ;const int2*EXC;bf16*Y;
int K,emax,trig,chunk;float v0;uint32_t base4;
};

template<int RB,int NWK>
__global__ void __launch_bounds__(32*RB*NWK)o12_kernel(const O12P p){
constexpr int O12_THREADS=32*RB*NWK;
extern __shared__ __align__(128)uint8_t o12_smem[];
__shared__ __align__(8)uint64_t bar_s;
__shared__ __align__(16)bf16 xs[4096];
__shared__ float red[16*RB][NWK+1];
__shared__ float exx[256],exw[256];
__shared__ int exr[256];
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int K=p.K,nc=K/(NWK*64);
const uint32_t slab=(uint32_t)(RB*NWK*nc*1536);
const uint32_t bar=(uint32_t)__cvta_generic_to_shared(&bar_s);
const uint32_t sbase=(uint32_t)__cvta_generic_to_shared(o12_smem);
if(tid==0)o12_mbar_init(bar);
__syncthreads();
if(tid==0){
o12_expect(bar,slab);
const uint8_t*src=p.WQ+(size_t)blockIdx.x*slab;
const uint32_t ch=(uint32_t)p.chunk;
for(uint32_t off=0;off<slab;off+=ch)
o12_bulk(sbase+off,src+off,min(ch,slab-off),bar);
}
const int ne=RB*p.emax;
int2 ent=make_int2(16<<16,0);
if(tid<ne)ent=__ldg(p.EXC+(size_t)blockIdx.x*ne+tid);
const int g=lane>>2,t=lane&3,rb=warp%RB,kh=warp/RB;
const uint32_t tb=sbase+(uint32_t)((rb*NWK+kh)*nc)*1536u;
constexpr int NCM=4;
const bool pre=nc<=NCM;
uint32_t af[NCM][4][4];
if(pre){
o12_wait(bar);
#pragma unroll
for(int c=0;c<NCM;c++){
if(c<nc){
const uint32_t tc=tb+(uint32_t)c*1536u;
const uint4 l0=o12_lds(tc+lane*32),l1=o12_lds(tc+lane*32+16),nb=o12_lds(tc+1024+lane*16);
const uint32_t lw[8]={l0.x,l0.y,l0.z,l0.w,l1.x,l1.y,l1.z,l1.w};
const uint32_t nw[4]={nb.x,nb.y,nb.z,nb.w};
#pragma unroll
for(int q=0;q<4;q++){
o12_dec4(lw[q],(q&1)?(nw[q>>1]>>4):nw[q>>1],p.base4,af[c][q][0],af[c][q][2]);
o12_dec4(lw[4+q],(q&1)?(nw[2+(q>>1)]>>4):nw[2+(q>>1)],p.base4,af[c][q][1],af[c][q][3]);
}
}
}
}
pdl_wait();
for(int v=tid;v<K/8;v+=O12_THREADS)
reinterpret_cast<uint4*>(xs)[v]=__ldcg(reinterpret_cast<const uint4*>(p.X)+v);
if(tid<ne){
const int r=ent.x>>16;
exr[tid]=r<16?(tid/p.emax)*16+r:1<<20;
exw[tid]=__int_as_float(ent.y<<16);
exx[tid]=r<16?__bfloat162float(__ldcg(p.X+(ent.x&0xFFFF))):0.f;
}
if(p.trig)pdl_trigger();
__syncthreads();
const bf16*xk=xs+kh*(nc*64)+8*t;
float acc[4]={0.f,0.f,0.f,0.f};
if(pre){
#pragma unroll
for(int c=0;c<NCM;c++){
if(c<nc){
uint4 x0=make_uint4(0,0,0,0),x1=make_uint4(0,0,0,0);
if(g==0){
x0=*reinterpret_cast<const uint4*>(xk+c*64);
x1=*reinterpret_cast<const uint4*>(xk+c*64+32);
}
const uint32_t xr[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
#pragma unroll
for(int q=0;q<4;q++)mma(acc,af[c][q][0],af[c][q][1],af[c][q][2],af[c][q][3],xr[2*q],xr[2*q+1]);
}
}
}else{
o12_wait(bar);
for(int c=0;c<nc;c++){
const uint32_t tc=tb+(uint32_t)c*1536u;
const uint4 l0=o12_lds(tc+lane*32),l1=o12_lds(tc+lane*32+16),nb=o12_lds(tc+1024+lane*16);
uint4 x0=make_uint4(0,0,0,0),x1=make_uint4(0,0,0,0);
if(g==0){
x0=*reinterpret_cast<const uint4*>(xk+c*64);
x1=*reinterpret_cast<const uint4*>(xk+c*64+32);
}
const uint32_t lw[8]={l0.x,l0.y,l0.z,l0.w,l1.x,l1.y,l1.z,l1.w};
const uint32_t nw[4]={nb.x,nb.y,nb.z,nb.w};
const uint32_t xr[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
#pragma unroll
for(int q=0;q<4;q++){
uint32_t a0,a1,a2,a3;
o12_dec4(lw[q],(q&1)?(nw[q>>1]>>4):nw[q>>1],p.base4,a0,a2);
o12_dec4(lw[4+q],(q&1)?(nw[2+(q>>1)]>>4):nw[2+(q>>1)],p.base4,a1,a3);
mma(acc,a0,a1,a2,a3,xr[2*q],xr[2*q+1]);
}
}
}
if(t==0){red[rb*16+g][kh]=acc[0];red[rb*16+g+8][kh]=acc[2];}
__syncthreads();
if(tid<16*RB){
float sum=0.f;
#pragma unroll
for(int h=0;h<NWK;h++)sum+=red[tid][h];
float rem=0.f,add=0.f;
for(int e=0;e<ne;e++)
if(exr[e]==tid){rem=fmaf(p.v0,exx[e],rem);add=fmaf(exw[e],exx[e],add);}
p.Y[(size_t)blockIdx.x*16*RB+tid]=__float2bfloat16((sum-rem)+add);
}
}

}

void s2s_poolrt8(torch::Tensor X,torch::Tensor W,torch::Tensor Y,torch::Tensor XR,torch::Tensor WR,
torch::Tensor PART,bool pdl){
using namespace s2s;
const int T=X.size(0),K=X.size(1),N=W.size(0);
TORCH_CHECK(T >= 1 && T <= 8 && K % (16 * 64) == 0 && N % 16 == 0 && X.stride(1) == 1 && X.stride(0) % 8 == 0);
TORCH_CHECK(W.size(1) == K && W.is_contiguous() && Y.is_contiguous() && Y.size(0) == T && Y.size(1) == N);
TORCH_CHECK(XR.size(0) == T && XR.size(1) == 8192 && XR.stride(1) == 1 && XR.stride(0) % 4 == 0);
TORCH_CHECK(WR.size(0) == 256 && WR.size(1) == 8192 && WR.is_contiguous() && PART.is_contiguous() && PART.numel() == RS * T * 256);
PRP p;
p.X=reinterpret_cast<const bf16*>(X.data_ptr());p.ldx=X.stride(0);p.T=T;p.K=K;
p.W=reinterpret_cast<const bf16*>(W.data_ptr());p.Y=reinterpret_cast<bf16*>(Y.data_ptr());p.N=N;
p.XR=XR.data_ptr<float>();p.ldxr=XR.stride(0);p.WR=WR.data_ptr<float>();p.PART=PART.data_ptr<float>();
cudaLaunchConfig_t lc={};
lc.gridDim=dim3(NRC+N/16);
lc.blockDim=dim3(512);
lc.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=pdl?1:0;
lc.attrs=attr;
lc.numAttrs=1;
cudaLaunchKernelEx(&lc,poolrt_kernel,p);
}

template<int RB,int NWK>
static void o12_launch(const s2s::O12P&p,int N,int K,bool pdl){
const int slab=RB*K*16*3/2;
static int attr_set=0;
if(attr_set<slab){cudaFuncSetAttribute(s2s::o12_kernel<RB,NWK>,cudaFuncAttributeMaxDynamicSharedMemorySize,slab);attr_set=slab;}
cudaLaunchConfig_t lc={};
lc.gridDim=dim3(N/(16*RB));
lc.blockDim=dim3(32*RB*NWK);
lc.dynamicSmemBytes=slab;
lc.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=pdl?1:0;
lc.attrs=attr;
lc.numAttrs=1;
cudaLaunchKernelEx(&lc,s2s::o12_kernel<RB,NWK>,p);
}

void s2s_o12(torch::Tensor X,torch::Tensor WQ,torch::Tensor EXC,int64_t emax,int64_t base7,double v0,
torch::Tensor Y,bool pdl,bool trig,int64_t cfg){
using namespace s2s;
const int K=X.size(1),N=Y.size(1);
const int rb=(int)(cfg/100),nwk=(int)((cfg/10)%10),chunk=4096<<(int)(cfg%10);
TORCH_CHECK(X.size(0) == 1 && X.stride(1) == 1 && X.is_contiguous() && K % (nwk * 64) == 0 && K <= 4096);
TORCH_CHECK(N % (16 * rb) == 0 && Y.is_contiguous() && Y.size(0) == 1 && WQ.is_contiguous() && EXC.is_contiguous());
TORCH_CHECK(WQ.numel() == (int64_t)N * K * 3 / 2 && EXC.numel() == (int64_t)(N / 16) * emax * 2 && emax >= 1 && rb * emax <= 32 * rb * nwk && rb * emax <= 256);
TORCH_CHECK(base7 >= 0 && base7 <= 120 && rb * K * 24 <= 200 * 1024);
O12P p;
p.X=reinterpret_cast<const bf16*>(X.data_ptr());p.WQ=reinterpret_cast<const uint8_t*>(WQ.data_ptr());
p.EXC=reinterpret_cast<const int2*>(EXC.data_ptr());p.Y=reinterpret_cast<bf16*>(Y.data_ptr());
p.K=K;p.emax=(int)emax;p.trig=trig?1:0;p.chunk=chunk;p.v0=(float)v0;p.base4=(uint32_t)(base7*0x01010101u);
if(rb==4&&nwk==2){o12_launch<4,2>(p,N,K,pdl);return;}
if(rb==2&&nwk==2){o12_launch<2,2>(p,N,K,pdl);return;}
if(rb==2&&nwk==4){o12_launch<2,4>(p,N,K,pdl);return;}
if(rb==1&&nwk==4){o12_launch<1,4>(p,N,K,pdl);return;}
if(rb==4&&nwk==4){o12_launch<4,4>(p,N,K,pdl);return;}
TORCH_CHECK(false, "s2s_o12: unsupported config");
}
'''
S2S_CPP=r'''
void s2s_poolrt8(torch::Tensor X, torch::Tensor W, torch::Tensor Y, torch::Tensor XR, torch::Tensor WR,
                 torch::Tensor PART, bool pdl);
void s2s_o12(torch::Tensor X, torch::Tensor WQ, torch::Tensor EXC, int64_t emax, int64_t base7, double v0,
             torch::Tensor Y, bool pdl, bool trig, int64_t cfg);
'''
from torch.utils.cpp_extension import load_inline as _s2s_load_inline
_s2s_ext=_pb_defer('_s2s_ext',_s2s_load_inline,name="s2dsmall_o1_s3qpd",cpp_sources=S2S_CPP,cuda_sources=S2S_CUDA,functions=["s2s_poolrt8","s2s_o12"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","--use_fast_math"],verbose=False)
S2S_RS8=16
def s2s_poolrt8(ffn_input,router_input,pooler_w,router_w,pdl=True):
 t=ffn_input.shape[0]
 a=torch.empty((t,pooler_w.shape[0]),device=ffn_input.device,dtype=torch.bfloat16)
 b=torch.empty((S2S_RS8,t,256),device=ffn_input.device,dtype=torch.float32)
 _s2s_ext.s2s_poolrt8(ffn_input,pooler_w,a,router_input,router_w,b,pdl)
 return a,b
def s2s_pack12_rows(w,nwk=16):
 n,k=w.shape
 assert n%16==0 and k%(nwk*64)==0
 nc=k//(nwk*64)
 b=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 E=(b>>8)&0x7F
 I=torch.bincount(E.flatten(),minlength=128).unfold(0,8,1).sum(1)[:121]
 base7=int(I.argmax())
 z=E-base7
 e=(z>=0)&(z<=7)
 lo=torch.where(e,b&0xFF,torch.zeros_like(b))
 G=torch.where(e,((b>>15)&1)<<3|z,torch.zeros_like(b))
 def tiles_of(a):
  return a.view(n//16,2,8,nwk,nc,2,4,8).permute(0,3,4,2,6,1,5,7).reshape(n//16,nwk,nc,32,32)
 x=tiles_of(lo)
 D=tiles_of(G).reshape(n//16,nwk,nc,32,4,2,4)
 y=(D[...,0,:]|(D[...,1,:]<<4)).reshape(n//16,nwk,nc,32,16)
 wq=torch.cat([x.reshape(n//16,nwk,nc,1024),y.reshape(n//16,nwk,nc,512)],3).to(torch.uint8).contiguous()
 del x,D,y
 exc=(~e).nonzero()
 c,g=(exc[:,0],exc[:,1])if len(exc)else(torch.zeros(0,dtype=torch.long,device=w.device),)*2
 q=c//16
 cnt=torch.bincount(q,minlength=n//16)if len(exc)else torch.zeros(n//16,dtype=torch.long,device=w.device)
 emax=max(4,(int(cnt.max().item())+3)//4*4)
 if emax>64:
  raise RuntimeError('pack12_rows: too many exceptions per 16-row block (%d)'%emax)
 tbl=torch.zeros((n//16,emax,2),dtype=torch.int32,device=w.device)
 tbl[:,:,0]=16<<16
 if len(exc):
  start=torch.cumsum(cnt,0)-cnt
  C=torch.arange(len(c),device=w.device)-start[q]
  tbl[q,C,0]=(g|((c%16)<<16)).to(torch.int32)
  tbl[q,C,1]=b[c,g]
 u=wq[...,:1024].reshape(n//16,nwk,nc,32,32).to(torch.int32)
 j=wq[...,1024:].reshape(n//16,nwk,nc,32,4,1,4).to(torch.int32)
 h=torch.cat([j&15,j>>4],5).reshape(n//16,nwk,nc,32,32)
 t=((h&8)<<12)|((base7+(h&7))<<8)|u
 A=t.view(n//16,nwk,nc,8,4,2,2,8).permute(0,5,3,1,2,6,4,7).reshape(n,k).clone()
 del u,j,h,t
 m=bool((A[~e]==(base7<<8)).all())if len(exc)else True
 if len(exc):
  A[c,g]=b[c,g]
 if not m or not torch.equal(A,b):
  raise RuntimeError('pack12_rows: packed tiles do not decode bit-exactly')
 v0=torch.tensor([base7<<8],dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float().item()
 return dict(wq=wq.reshape(-1),exc=tbl.contiguous(),emax=emax,base7=base7,v0=v0,n=n,k=k,nexc=len(exc))
S2S_PDL_O1=True
S2S_TRIG_O1=True
S2S_O1_CFG=140
def s2s_o1(x,pk,cfg=None):
 out=torch.empty((1,pk['n']),device=x.device,dtype=torch.bfloat16)
 _s2s_ext.s2s_o12(x,pk['wq'],pk['exc'],pk['emax'],pk['base7'],pk['v0'],out,S2S_PDL_O1,S2S_TRIG_O1,cfg or S2S_O1_CFG)
 return out
@triton.jit
def s2s_route_tail(PART,BIAS,START,RW,IDS,LOCAL,token,RQ:tl.constexpr,PT:tl.constexpr,PDL:tl.constexpr):
 experts=tl.arange(0,256)
 slots=tl.arange(0,8)
 bias=tl.load(BIAS+experts)
 start=tl.load(START)
 if PDL:
  s2s_gdc_wait()
 logits=tl.load(PART+token*256+experts)
 for q in tl.static_range(1,RQ):
  logits+=tl.load(PART+q*PT+token*256+experts)
 scores=1.0/(1.0+tl.exp(-logits*0.1767766952966369))
 biased=scores+bias
 bi=biased.to(tl.int32,bitcast=True)
 ordered=bi^((bi>>31)&0x7FFFFFFF)
 key=(ordered.to(tl.int64)<<32)|(255-experts).to(tl.int64)
 ids=tl.full((8,),0,tl.int32)
 for slot in tl.static_range(8):
  best=tl.max(key,0)
  expert=255-(best&255).to(tl.int32)
  ids=tl.where(slots==slot,expert,ids)
  key=tl.where(experts==expert,-9223372036854775807,key)
 picked=tl.sum(tl.where(ids[:,None]==experts[None,:],scores[None,:],0.0),1)
 picked=picked/(tl.sum(picked,0)+1.0e-15)
 local=(ids-start+256)%256
 local=tl.where(local<32,local,-1)
 tl.store(RW+token*8+slots,picked)
 tl.store(IDS+token*8+slots,ids)
 tl.store(LOCAL+token*8+slots,local)
@triton.jit
def s2s_norm_route_kernel(X,W,O,PART,BIAS,START,RW,IDS,LOCAL,XS:tl.constexpr,RQ:tl.constexpr,PT:tl.constexpr,PDL:tl.constexpr):
 token=tl.program_id(1)
 if tl.program_id(0)==0:
  s2s_route_tail(PART,BIAS,START,RW,IDS,LOCAL,token,RQ,PT,PDL)
 else:
  d=tl.arange(0,4096)
  effective=tl.load(W+d).to(tl.float32)
  if PDL:
   s2s_gdc_wait()
  x=tl.load(X+token*XS+d).to(tl.bfloat16).to(tl.float32)
  normalized=(x*tl.rsqrt(tl.sum(x*x,0)/4096+1.0e-5)).to(tl.bfloat16).to(tl.float32)
  result=(normalized*effective).to(tl.bfloat16)
  tl.store(O+token*4096+d,result)
S2S_RQ1=16
S2S_PDL_NORM=(1,)
S2S_PDL_UNPOOL1=True
S2S_NORM_GLUE=True
def s2s_norm_route(pooled,part,data,state):
 if S2S_NORM_GLUE and "_s2g_route_norm_parts"in globals():
  return _s2g_route_norm_parts(pooled,part,state,data["local_start"])
 tokens=pooled.shape[0]
 c=pooled.device
 g=torch.empty((tokens,8),device=c,dtype=torch.float32)
 e=torch.empty((tokens,8),device=c,dtype=torch.int32)
 b=torch.empty_like(e)
 a=torch.empty((tokens,D_EXPERT),device=c,dtype=torch.bfloat16)
 pdl=tokens in S2S_PDL_NORM
 s2s_norm_route_kernel[(2,tokens)](pooled,state["pre_expert_w"],a,part,state["router_bias"],data["local_start"],g,e,b,XS=pooled.stride(0),RQ=part.shape[0],PT=part.stride(0),PDL=pdl,num_warps=2 if tokens==1 else 4,launch_pdl=pdl)
 return a,g,e,b
def s2s_try(fn,*args):
 try:
  out=fn(*args)
  torch.cuda.synchronize()
  return out
 except Exception as ex:
  print('S2 DSMALL: route unavailable:',getattr(fn,'__name__',fn),repr(ex)[:200])
  torch.cuda.synchronize()
  return None
def _s2s_check_o8pdl(st,weights):
 g=torch.Generator(device=weights["o"].device)
 g.manual_seed(4245)
 for t in(8,5,1):
  x=torch.randn((t,st['k']),generator=g,device=weights["o"].device).to(torch.bfloat16)
  if not torch.equal(s2s_cx_o8s_run_o8s45a(x,st,True),s2s_cx_o8s_run_o8s45a(x,st,False)):
   raise RuntimeError('o8 PDL variant self-check failed')
 return st
def _s2s_check_norm_route(state):
 j=state["router_bias"].device
 g=torch.Generator(device=j)
 g.manual_seed(4246)
 for t in(1,8):
  h=torch.randn((S2S_RQ1,t,256),generator=g,device=j)*4
  c=torch.randn((t,4096),generator=g,device=j).to(torch.bfloat16)
  A={"local_start":torch.tensor([224],device=j,dtype=torch.int32)}
  u,D,B,z=s2s_norm_route(c,h,A,state)
  b=h[0].clone()
  for q in range(1,S2S_RQ1):
   b+=h[q]
  e=torch.sigmoid(b.double()*0.1767766952966369)
  a=(e+state["router_bias"].double()).topk(8,dim=-1).indices
  if not torch.equal(B.long(),a):
   raise RuntimeError('routing self-check failed (ids)')
  w=e.gather(1,a)
  if(D.double()-w/w.sum(-1,keepdim=True)).abs().max().item()>1e-5:
   raise RuntimeError('routing self-check failed (weights)')
  m=(a-224+256)%256
  if not torch.equal(z.long(),torch.where(m<32,m,-1)):
   raise RuntimeError('routing self-check failed (local ids)')
  x=c.float()
  y=(x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-5)).to(torch.bfloat16).float()*state["pre_expert_w"].float()
  if(u.float()-y).abs().max().item()>0.02*y.abs().max().item():
   raise RuntimeError('pre-expert norm self-check failed')
 return True
def _s2s_prep_o1(weights,state):
 w=state["dense"]["o"]
 b=s2s_pack12_rows(w,(S2S_O1_CFG//10)%10)
 g=torch.Generator(device=w.device)
 g.manual_seed(4248)
 for scale in(1.0,29.0):
  x=(torch.randn((1,w.shape[1]),generator=g,device=w.device)*scale).to(torch.bfloat16)
  y=s2s_o1(x,b)
  a=x.double()@w.double().T
  if not torch.isfinite(y.float()).all()or((y.double()-a).norm()/a.norm()).item()>4e-3:
   raise RuntimeError('o T=1 12-bit self-check failed')
  h=_s1d_rows(x,w)
  if((y.double()-h.double()).norm()/a.norm()).item()>4e-3:
   raise RuntimeError('o T=1 12-bit vs S1 rows mismatch')
 return b
def _s2s_check_poolrt8(weights,state):
 b=weights["pooler"].device
 g=torch.Generator(device=b)
 g.manual_seed(4243)
 for t in(8,3,1):
  x=torch.randn((t,8192),generator=g,device=b).to(torch.bfloat16)
  j=torch.randn((t,8192),generator=g,device=b)
  a,h=s2s_poolrt8(x,j,state["dense"]["pooler"],state["router"],False)
  e=x.double()@weights["pooler"].double().T
  c=j.double()@state["router"].double().T
  if not torch.isfinite(a.float()).all()or((a.double()-e).norm()/e.norm()).item()>4e-3:
   raise RuntimeError('fused T<=8 pooler self-check failed')
  if((h.double().sum(0)-c).norm()/c.norm()).item()>1e-5:
   raise RuntimeError('fused T<=8 router self-check failed')
 return True
def _s2s_prepare(weights,state):
 s={}
 s["qkv1"]=s2s_try(s2s_cand_prepare_qkv_gate1s5b,weights["qkv_gate"])
 s["unpool1"]=s2s_try(s2s_cand_prepare_unpooler1s5a,weights["unpooler"])
 s["o8"]=s2s_try(s2s_cand_prepare_o8s45a,weights["o"])
 if s["o8"]is not None and S2S_PDL_O8:
  s["o8"]=s2s_try(_s2s_check_o8pdl,s["o8"],weights)
 s["qkv8"]=s2s_try(s2s8_prepare,weights["qkv_gate"])
 s["poolrt8"]=s2s_try(_s2s_check_poolrt8,weights,state)is not None
 s["o1"]=s2s_try(_s2s_prep_o1,weights,state)if S2S_O1_ROUTES else None
 if s2s_try(_s2s_check_norm_route,state)is None:
  s["poolrt1"],s["poolrt8"]=None,False
 state["s2s"]=s
S2S_O1_ROUTES=('d1s',)
def _s2s_o1_route(data):
 if data is None:
  return False
 c=data.get("config")or{}
 if c.get("q_len")!=1 or c.get("batch")!=1:
  return False
 route="d1s"if c.get("window",0)>0 else "d1f"
 if route=="d1s"and globals().get("S2A_TRIG",{}).get("d1s",0)!=1:
  return False
 return route in S2S_O1_ROUTES
def _s2s_proj(name,x,state,fallback,data=None):
 s=state.get("s2s")or{}
 t=x.shape[0]
 if x.dtype==torch.bfloat16 and x.is_contiguous():
  if name=="qkv_gate"and t==1 and s.get("qkv1")is not None:
   return s2s_cand_run_qkv_gate1s5b(x,s["qkv1"])
  if name=="unpooler"and t==1 and s.get("unpool1")is not None:
   return s2s_unpool1_pad(x,s["unpool1"]["st"],S2S_PDL_UNPOOL1)
  if name=="qkv_gate"and t==8 and s.get("qkv8")is not None:
   return s2s8_run(x,s["qkv8"])
  if name=="o"and t==1 and s.get("o1")is not None and _s2s_o1_route(data):
   return s2s_o1(x,s["o1"])
  if name=="o"and t==8 and s.get("o8")is not None:
   return s2s_cx_o8s_run_o8s45a(x,s["o8"],S2S_PDL_O8)
 return fallback()
def _s2s_pool_route(ffn_input,router_input,data,state):
 s=state.get("s2s")or{}
 t=ffn_input.shape[0]
 if t==8 and s.get("poolrt8")and ffn_input.stride(1)==1 and router_input.stride(1)==1:
  a,b=s2s_poolrt8(ffn_input,router_input,state["dense"]["pooler"],state["router"])
  return s2s_norm_route(a,b,data,state)
 return _s1d_pool_route(ffn_input,router_input,data,state)
S2S_O1_ROUTES=('d1s','d1f')
S2A_TRIG={**S2A_TRIG,'v1s':2}
import torch as _torch
_CELL_MAP={0:(2,22),1:(2,23),2:(2,24),3:(1,6),4:(1,7),5:(1,8),6:(0,6),7:(0,7),8:(0,8),9:(2,31),10:(3,7),11:(3,8),12:(1,15),13:(3,15),14:(3,6),15:(0,15),16:(2,6),17:(2,7),18:(2,8),19:(1,22),20:(1,23),21:(1,24),22:(0,22),23:(0,23),24:(0,24),25:(2,15),26:(3,23),27:(3,24),28:(1,31),29:(3,31),30:(3,22),31:(0,31)}
def _pack_words(c):
 a=_torch.zeros(c.shape[:-1],dtype=_torch.int64,device=c.device)
 for e,(g,p)in _CELL_MAP.items():
  n=g+4*(p>=16)
  b={6:0,7:1,8:2,15:3}[p%16]
  a|=((c[...,n]>>b)&1)<<e
 return _torch.where(a>=2**31,a-2**32,a).to(_torch.int32)
def _repack_expert(packed,sf,mode):
 q=packed.shape[0]
 p=packed.view(_torch.uint8)
 e=_torch.stack((p&0xF,p>>4),dim=-1).reshape(q,4096).to(_torch.int32)
 b=(32,2,4,2,4,2)
 if mode==0:
  c=e.view(2,32,8,2,8,*b)
  c=c.permute(1,5,2,0,6,4,9,7,10,8,3)
  s=sf.view(_torch.uint8).view(2,32,8,2,8,32,8)
  s=s.permute(1,5,2,0,4,3,6)
  a=32
 else:
  c=e.view(16,2,8,2,8,*b)
  c=c.permute(0,5,2,1,6,4,9,7,10,8,3)
  s=sf.view(_torch.uint8).view(16,2,8,2,8,32,8)
  s=s.permute(0,5,2,1,4,3,6)
  a=16
 c=c.contiguous().view(a,32,-1,8)
 j=_pack_words(c.to(_torch.int64))
 h=j.view(a,32,-1).contiguous().view(_torch.uint8).view(a,32,-1)
 g=s.contiguous().view(a,32,-1)
 return _torch.cat((h,g),dim=-1).contiguous()
def _large_pack_only(weights,state):
 c=True
 for j in("w13_sf","w2_sf"):
  b=weights[j].view(_torch.uint8)
  if bool((((b&0x78)==0)|((b&0x7F)==0x7F)|(b>=0x80)).any()):
   c=False
 state["large_ok"]=c
 if not c:
  return state
 w13,w2=weights["w13"],weights["w2"]
 a=w13.shape[0]
 g=_torch.empty((a,32,32,18432),dtype=_torch.uint8,device=w13.device)
 h=_torch.empty((a,16,32,18432),dtype=_torch.uint8,device=w13.device)
 for e in range(a):
  g[e]=_repack_expert(w13[e],weights["w13_sf"][e],0)
  h[e]=_repack_expert(w2[e],weights["w2_sf"][e],1)
 state["large"]={"w13":g,"w2":h,"gs13":(weights["w13_gs"].float()*2.0**22).contiguous(),"gs2":(weights["w2_gs"].float()*2.0**22).contiguous(),"items":_torch.zeros((320,4),dtype=_torch.int32,device=w13.device),"meta":_torch.zeros(4,dtype=_torch.int32,device=w13.device),"g1cnt":_torch.zeros(160,dtype=_torch.int32,device=w13.device),"kscnt":_torch.zeros(1024,dtype=_torch.int32,device=w13.device),}
 _torch.cuda.synchronize()
 return state
import torch as cxT8_t8u_torch__T8
cxT8_t8u_SRC__T8=r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#ifndef CX_G2_LDCG
#define CX_G2_LDCG 0
#endif
#define DEV __device__ __forceinline__
#define CXU_RB 1040
#define CXU_WBUF (8 * CXU_RB)
#define CXU_ZOFF (8 * CXU_WBUF + 2 * 8 * 2 * 32 * 16)
#define CXU_SMEM (CXU_ZOFF + 1024)
#define CXU_NCTR 257
#define CXU_TGT 32

DEV uint4 cxT8_t8u_ldg_w(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
DEV uint4 cxT8_t8u_ldcg(const uint4* p) {
uint4 r;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
return r;
}
DEV uint32_t cxT8_t8u_ldg_u32(const void* p) {
uint32_t v;
asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
return v;
}
DEV uint32_t cxT8_t8u_ldg_u16(const void* p) {
unsigned short v;
asm volatile("ld.global.nc.b16 %0, [%1];" : "=h"(v) : "l"(p));
return (uint32_t)v;
}
DEV void cxT8_t8u_cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEV void cxT8_t8u_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void cxT8_t8u_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
DEV void cxT8_t8u_lds4(uint32_t addr, uint4& v) {
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
DEV void cxT8_t8u_sts4(uint32_t addr, const uint4& v) {
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void cxT8_t8u_gd_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void cxT8_t8u_gd_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void cxT8_t8u_named_bar(int id, int n) {
asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
DEV int cxT8_t8u_acq(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
return v;
}
DEV void cxT8_t8u_st_rel_cta(int* p, int v) {
const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
asm volatile("st.release.cta.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory");
}
DEV int cxT8_t8u_ld_acq_cta(const int* p) {
const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
int v;
asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
return v;
}
DEV void cxT8_t8u_release(int* p, int n) {
asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(n) : "memory");
}
DEV uint32_t cxT8_t8u_bmul2(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
DEV uint32_t cxT8_t8u_mul_lo(uint32_t a, uint32_t s) {
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
: "=r"(d) : "r"(a), "r"(s));
return d;
}
DEV uint32_t cxT8_t8u_mul_hi(uint32_t a, uint32_t s) {
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
: "=r"(d) : "r"(a), "r"(s));
return d;
}
DEV uint32_t cxT8_t8u_prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
template <int H>
DEV void cxT8_t8u_dq(uint32_t w, uint32_t SA, uint32_t SB, uint32_t (&a)[4], uint32_t m8, uint32_t m64, uint32_t m821) {
const uint32_t r0 = w & 0x81C081C0u;
const uint32_t r1 = (w & 0x10381038u) * m8;
const uint32_t r2 = (w & 0x02070207u) * m64;
const uint32_t r3 = (((w >> 7) & 0x00D800D8u) * m821) & 0x81C081C0u;
if (H == 0) {
a[0] = cxT8_t8u_mul_lo(r0, SA); a[1] = cxT8_t8u_mul_lo(r1, SB); a[2] = cxT8_t8u_mul_lo(r2, SA); a[3] = cxT8_t8u_mul_lo(r3, SB);
} else {
a[0] = cxT8_t8u_mul_hi(r0, SA); a[1] = cxT8_t8u_mul_hi(r1, SB); a[2] = cxT8_t8u_mul_hi(r2, SA); a[3] = cxT8_t8u_mul_hi(r3, SB);
}
}
DEV void cxT8_t8u_dqr(uint32_t w, uint32_t (&a)[4], uint32_t m8, uint32_t m64, uint32_t m821) {
a[0] = w & 0x81C081C0u;
a[1] = (w & 0x10381038u) * m8;
a[2] = (w & 0x02070207u) * m64;
a[3] = (((w >> 7) & 0x00D800D8u) * m821) & 0x81C081C0u;
}
DEV void cxT8_t8u_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void cxT8_t8u_mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
: "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
"f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
DEV uint32_t cxT8_t8u_u4c(const uint4& v, int i) {
return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
DEV int cxT8_t8u_local(const int* gids, int p, int start, int count) {
const int g = gids[p] - start;
return (g >= 0 && g < count) ? g : -1;
}

template <bool LDCG, bool POST, bool P2>
DEV void cxT8_t8u_main(float (&acc)[2][4], uint4 (&wr)[8][2], const uint4 (&sr)[2], const uint4* np, bool hn,
uint32_t baddr, const uint4* bgp, uint32_t m8, uint32_t m16, uint32_t m64, uint32_t m821,
uint32_t m20) {
uint4 bv[8][2];
if constexpr (LDCG) {
bv[0][0] = cxT8_t8u_ldcg(bgp); bv[0][1] = cxT8_t8u_ldcg(bgp + 1);
bv[1][0] = cxT8_t8u_ldcg(bgp + 8); bv[1][1] = cxT8_t8u_ldcg(bgp + 9);
}
#pragma unroll
for (int g = 0; g < 8; ++g) {
if constexpr (LDCG) {
if (g + 2 < 8) {
bv[g + 2][0] = cxT8_t8u_ldcg(bgp + (g + 2) * 8);
bv[g + 2][1] = cxT8_t8u_ldcg(bgp + (g + 2) * 8 + 1);
}
}
const uint32_t sw = (g < 4) ? cxT8_t8u_u4c(sr[0], g) : cxT8_t8u_u4c(sr[1], g - 4);
uint4 bA, bB;
if constexpr (LDCG) { bA = bv[g][0]; bB = bv[g][1]; }
else { cxT8_t8u_lds4(baddr + g * 128, bA); cxT8_t8u_lds4(baddr + g * 128 + 16, bB); }
if constexpr (POST) {
float d0[4], d1[4];
#pragma unroll
for (int s = 0; s < 4; ++s) {
const uint32_t bb0 = s == 0 ? bA.x : s == 1 ? bA.z : s == 2 ? bB.x : bB.z;
const uint32_t bb1 = s == 0 ? bA.y : s == 1 ? bA.w : s == 2 ? bB.y : bB.w;
uint32_t a0[4], a1[4];
cxT8_t8u_dqr(cxT8_t8u_u4c(wr[g][0], s), a0, m8, m64, m821);
cxT8_t8u_dqr(cxT8_t8u_u4c(wr[g][1], s), a1, m8, m64, m821);
if (s == 0) {
cxT8_t8u_mma0(d0, a0, bb0, bb1);
cxT8_t8u_mma0(d1, a1, bb0, bb1);
} else {
cxT8_t8u_mma(d0, a0, bb0, bb1);
cxT8_t8u_mma(d1, a1, bb0, bb1);
}
}
const float f0 = __uint_as_float(cxT8_t8u_prmt(sw, 0u, 0x4440u) * m20 + 0x67800000u);
const float f1 = __uint_as_float(cxT8_t8u_prmt(sw, 0u, 0x4441u) * m20 + 0x67800000u);
const float f2 = __uint_as_float(cxT8_t8u_prmt(sw, 0u, 0x4442u) * m20 + 0x67800000u);
const float f3 = __uint_as_float(cxT8_t8u_prmt(sw, 0u, 0x4443u) * m20 + 0x67800000u);
acc[0][0] = fmaf(d0[0], f0, acc[0][0]);
acc[0][2] = fmaf(d0[2], f1, acc[0][2]);
acc[1][0] = fmaf(d1[0], f2, acc[1][0]);
acc[1][2] = fmaf(d1[2], f3, acc[1][2]);
if constexpr (P2) {
acc[0][1] = fmaf(d0[1], f0, acc[0][1]);
acc[0][3] = fmaf(d0[3], f1, acc[0][3]);
acc[1][1] = fmaf(d1[1], f2, acc[1][1]);
acc[1][3] = fmaf(d1[3], f3, acc[1][3]);
}
} else {
const uint32_t SA = (sw & 0x00FF00FFu) * m16 + 0x77807780u;
const uint32_t SB = cxT8_t8u_prmt(sw, 0u, 0x4341u) * m16 + 0x77807780u;
#pragma unroll
for (int s = 0; s < 4; ++s) {
const uint32_t bb0 = s == 0 ? bA.x : s == 1 ? bA.z : s == 2 ? bB.x : bB.z;
const uint32_t bb1 = s == 0 ? bA.y : s == 1 ? bA.w : s == 2 ? bB.y : bB.w;
uint32_t a0[4], a1[4];
cxT8_t8u_dq<0>(cxT8_t8u_u4c(wr[g][0], s), SA, SB, a0, m8, m64, m821);
cxT8_t8u_dq<1>(cxT8_t8u_u4c(wr[g][1], s), SA, SB, a1, m8, m64, m821);
cxT8_t8u_mma(acc[0], a0, bb0, bb1);
cxT8_t8u_mma(acc[1], a1, bb0, bb1);
}
}
if (hn) {
wr[g][0] = cxT8_t8u_ldg_w(np + g * 64);
wr[g][1] = cxT8_t8u_ldg_w(np + g * 64 + 32);
}
}
}

template <bool P2, bool CARRY>
__global__ void __launch_bounds__(256, 2)
cxT8_t8u_fused(const uint4* __restrict__ W1, const uint4* __restrict__ S1, const float* __restrict__ gs1,
const uint4* __restrict__ W2, const uint4* __restrict__ S2, const float* __restrict__ gs2,
const __nv_bfloat16* x, const int* gids, int T, int start, int count,
__nv_bfloat16* inter, float* ybuf, float* ss, const __nv_bfloat16* __restrict__ pnw, int* ctr,
unsigned m8, unsigned m16, unsigned m64, unsigned m821, unsigned m20, int post_i) {
__shared__ int s_cnt[32];
__shared__ int s_list[32][8];
__shared__ int s_act[32];
__shared__ int s_q0;
__shared__ int s_qb[2];
__shared__ int s_pf[2];
extern __shared__ __align__(16) uint8_t cxT8_t8u_smem[];
float4* s_red = reinterpret_cast<float4*>(cxT8_t8u_smem + 8 * CXU_WBUF);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int r = lane >> 2, q = lane & 3;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(cxT8_t8u_smem);
const uint32_t sxw = sbase + warp * CXU_WBUF;
const uint32_t szero = sbase + CXU_ZOFF;
const int npairs = T * 8;
const bool post = post_i != 0;
constexpr bool kLDCG = CX_G2_LDCG != 0;
constexpr int kPMAX = P2 ? 2 : 1;
const int eb = lane >> 4, er = (lane >> 1) & 7, erh = lane & 1;
const int wslot = lane ^ ((lane >> 3) & 3);

asm volatile("griddepcontrol.wait;" ::: "memory");
const unsigned full = 0xffffffffu;
int q0r = 0;
if (tid == 32) q0r = atomicAdd(ctr, 2);
if (tid < 64) cxT8_t8u_sts4(szero + tid * 16, make_uint4(0u, 0u, 0u, 0u));
int ide0 = -1, ide1 = -1;
if (lane < npairs) ide0 = cxT8_t8u_local(gids, lane, start, count);
if (lane + 32 < npairs) ide1 = cxT8_t8u_local(gids, lane + 32, start, count);
const unsigned bits = (ide0 >= 0 ? (1u << ide0) : 0u) | (ide1 >= 0 ? (1u << ide1) : 0u);
const unsigned pm = __reduce_or_sync(full, bits);
int ecnt;
{
unsigned eq0 = __ballot_sync(full, ide0 >= 0), eq1 = __ballot_sync(full, ide1 >= 0);
#pragma unroll
for (int b = 0; b < 5; ++b) {
const unsigned B0 = __ballot_sync(full, (ide0 >> b) & 1);
const unsigned B1 = __ballot_sync(full, (ide1 >> b) & 1);
const bool mb = (lane >> b) & 1;
eq0 &= mb ? B0 : ~B0;
eq1 &= mb ? B1 : ~B1;
}
ecnt = __popc(eq0) + __popc(eq1);
}
int erank;
{
const int key = ecnt > 0 ? ((min(ecnt, 8) << 5) | (31 - lane)) : 0;
unsigned eq = full, gt = 0u;
#pragma unroll
for (int bit = 8; bit >= 0; --bit) {
const bool mb = (key >> bit) & 1;
const unsigned bb = __ballot_sync(full, mb);
if (mb) eq &= bb;
else { gt |= eq & bb; eq &= ~bb; }
}
erank = __popc(gt);
}
if (warp == 0) s_cnt[lane] = 0;
if (tid == 32) s_q0 = q0r;
if (tid < 2) s_pf[tid] = 0;
__syncthreads();
const int nact = __popc(pm);
const int n1s = nact * 128;
const int n2i = nact * 128;
const int nsg = min(n2i, 2 * (int)gridDim.x);
const int np2 = (n2i - nsg) >> 1;
const int npe = n1s + np2;
const int total = npe + nsg;
int slot = s_q0;
if (slot >= total) { cxT8_t8u_wait_all(); return; }
int nslot = slot + 1;
if (tid == 224) {
asm volatile("fence.release.gpu;" ::: "memory");
cxT8_t8u_gd_launch();
}

auto dec_raw = [&](int sl, int sb, int& ai, int& item, bool& g2) {
if (sl < n1s) { g2 = false; ai = sl >> 7; item = ((sl & 127) << 1) + sb; }
else {
g2 = true;
const int s2 = sl - n1s;
const int gi = (s2 < np2) ? ((s2 << 1) + sb) : (np2 + s2);
ai = gi >> 7; item = gi & 127;
}
};
const uint32_t wlo = ((uint32_t)warp << 9) | (uint32_t)lane;
const uint32_t slo = ((uint32_t)warp << 6) | ((uint32_t)lane << 1);
auto uidx = [&](bool g2, int e, int item) -> uint32_t {
return ((uint32_t)e << (g2 ? 7 : 8)) + (uint32_t)item;
};
auto wptr = [&](bool g2, uint32_t ui) -> const uint4* { return (g2 ? W2 : W1) + ((ui << 12) | wlo); };
auto sptr = [&](bool g2, uint32_t ui) -> const uint4* { return (g2 ? S2 : S1) + ((ui << 9) | slo); };

uint4 wr[8][2];
uint4 sr[2], srn[2];
int staged = -2;
bool pend = false;
bool scl = false;
{
bool g2; int ai, item;
dec_raw(slot, 0, ai, item, g2);
const int e = __ffs(__ballot_sync(full, ecnt > 0 && erank == ai)) - 1;
const uint32_t ui = uidx(g2, e, item);
const uint4* wp = wptr(g2, ui);
#pragma unroll
for (int g = 0; g < 8; ++g) {
wr[g][0] = cxT8_t8u_ldg_w(wp + g * 64);
wr[g][1] = cxT8_t8u_ldg_w(wp + g * 64 + 32);
}
const uint4* sp = sptr(g2, ui);
sr[0] = cxT8_t8u_ldg_w(sp);
sr[1] = cxT8_t8u_ldg_w(sp + 1);
srn[0] = sr[0]; srn[1] = sr[1];
if (!g2) {
const unsigned b0 = __ballot_sync(full, ide0 == e);
const unsigned b1 = __ballot_sync(full, ide1 == e);
unsigned long long mm = (unsigned long long)b0 | ((unsigned long long)b1 << 32);
int rr = 0;
while (mm != 0ull && rr < 8) {
const int p = __ffsll((long long)mm) - 1;
mm &= mm - 1ull;
const __nv_bfloat16* src = x + (size_t)(p >> 3) * 4096 + warp * 512;
cxT8_t8u_cp16(sxw + rr * CXU_RB + lane * 16, src + lane * 8);
cxT8_t8u_cp16(sxw + rr * CXU_RB + (lane + 32) * 16, src + (lane + 32) * 8);
++rr;
}
cxT8_t8u_commit();
staged = e;
pend = true;
scl = post && rr <= kPMAX;
__syncwarp();
}
}
if (warp == 0) {
#pragma unroll
for (int it = 0; it < 2; ++it) {
if (it * 32 >= npairs) break;
const int p = it * 32 + lane;
const int e = it ? ide1 : ide0;
const unsigned mm = __match_any_sync(full, e);
const int base = (e >= 0) ? s_cnt[e] : 0;
const int rank = __popc(mm & ((1u << lane) - 1u));
if (e >= 0 && base + rank < 8) s_list[e][base + rank] = p;
__syncwarp();
if (e >= 0 && rank == 0) s_cnt[e] = min(base + __popc(mm), 8);
__syncwarp();
}
if (ecnt > 0) s_act[erank] = lane;
}
__syncthreads();

auto decode = [&](int sl, int sb, int& e, int& item, bool& g2) {
int ai;
dec_raw(sl, sb, ai, item, g2);
e = s_act[ai];
};
auto stage_rows = [&](int en, bool gg2) {
const int nr = s_cnt[en];
const uint32_t d0 = sxw + lane * 16;
const __nv_bfloat16* xb = (gg2 ? (const __nv_bfloat16*)inter : x) + warp * 512 + lane * 8;
const int sh = gg2 ? 0 : 3;
#pragma unroll 1
for (int rr = 0; rr < nr; ++rr) {
const int p = s_list[en][rr];
const __nv_bfloat16* src = xb + ((p >> sh) << 12);
const uint32_t dst = d0 + rr * CXU_RB;
cxT8_t8u_cp16(dst, src);
cxT8_t8u_cp16(dst + 512, src + 256);
}
cxT8_t8u_commit();
};

uint32_t ready = 0;
int sub = 0, grabbed = 0;
unsigned uc = 0;
int cur = 0;
if constexpr (CARRY) {
int e0, it0; bool g20;
decode(slot, 0, e0, it0, g20);
cur = (int)uidx(g20, e0, it0) | (s_cnt[e0] << 16) | (g20 ? (1 << 24) : 0);
}
while (true) {
const int buf = uc & 1;
int e, item, te; bool g2;
if constexpr (CARRY) {
g2 = ((cur >> 24) & 1) != 0;
const uint32_t cui = (uint32_t)cur & 0xFFFFu;
e = (int)(cui >> (g2 ? 7 : 8));
item = (int)(cui & (g2 ? 127u : 255u));
te = (cur >> 16) & 0xFF;
} else {
decode(slot, sub, e, item, g2);
te = s_cnt[e];
}
const int key = g2 ? e + 32 : e;
const bool upost = post && te <= kPMAX && !(kLDCG && g2);
const bool same = (sub == 0) && (slot < npe);
const bool hn = same || nslot < total;
const int ns = same ? slot : nslot;
const int nsb = same ? 1 : 0;
const bool grab = (!same) && hn;
const uint4* np = W1;
int nxt = 0;
int pe = 0;
bool pg2 = false;
if (hn) {
int e2, it2; bool g22;
decode(ns, nsb, e2, it2, g22);
pe = e2;
pg2 = g22;
const uint32_t ui = uidx(g22, e2, it2);
np = wptr(g22, ui);
const uint4* sp = sptr(g22, ui);
srn[0] = cxT8_t8u_ldg_w(sp);
srn[1] = cxT8_t8u_ldg_w(sp + 1);
if constexpr (CARRY) nxt = (int)ui | (s_cnt[e2] << 16) | (g22 ? (1 << 24) : 0);
}
if (kLDCG && g2) {
if (!((ready >> e) & 1u)) {
while (cxT8_t8u_acq(ctr + 1 + e * 8 + warp) < CXU_TGT) __nanosleep(32);
__syncwarp();
ready |= 1u << e;
}
} else if (staged != key) {
if (pend) cxT8_t8u_wait_all();
if (g2) {
while (cxT8_t8u_acq(ctr + 1 + e * 8 + warp) < CXU_TGT) __nanosleep(32);
}
__syncwarp();
stage_rows(e, g2);
staged = key;
pend = true;
scl = post && te <= kPMAX && !g2;
}
if (pend) {
cxT8_t8u_wait_all();
__syncwarp();
pend = false;
if (scl) {
const int nsc = P2 ? te * 64 : 64;
for (int i = lane; i < nsc; i += 32) {
const uint32_t sa = sxw + (uint32_t)(i >> 6) * CXU_RB + (uint32_t)(i & 63) * 16u;
uint4 v;
cxT8_t8u_lds4(sa, v);
v.x = cxT8_t8u_bmul2(v.x, 0x4F804F80u); v.y = cxT8_t8u_bmul2(v.y, 0x4F804F80u);
v.z = cxT8_t8u_bmul2(v.z, 0x4F804F80u); v.w = cxT8_t8u_bmul2(v.w, 0x4F804F80u);
cxT8_t8u_sts4(sa, v);
}
__syncwarp();
scl = false;
}
}
if (grab && tid == 0) grabbed = atomicAdd(ctr, 1);
if (!kLDCG && grab && pg2 && warp == 1 && (pe + 32) != key) {
bool ok = true;
if (lane < 8) ok = cxT8_t8u_acq(ctr + 1 + pe * 8 + lane) >= CXU_TGT;
const bool all8 = __all_sync(full, ok);
__syncwarp();
if (lane == 0 && all8) cxT8_t8u_st_rel_cta(s_pf + buf, (int)uc + 1);
}
const int col = (warp - (int)(uc & 7u)) & 7;
const bool is_ep = col < te;
uint32_t esc_raw = 0u, pw_raw = 0u;
if (is_ep) {
esc_raw = cxT8_t8u_ldg_u32(g2 ? (const void*)(gs2 + e) : (const void*)(gs1 + e));
if (g2) pw_raw = cxT8_t8u_ldg_u16(pnw + 32 * item + 16 * eb + er + 8 * erh);
}
const int brow = min(r, te - 1);
float acc[2][4];
#pragma unroll
for (int b = 0; b < 2; ++b)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[b][i] = 0.f;
if (kLDCG && g2) {
const int pr = s_list[e][brow];
const uint4* bgp = reinterpret_cast<const uint4*>(inter + (size_t)pr * 4096 + warp * 512 + q * 16);
cxT8_t8u_main<kLDCG, false, false>(acc, wr, sr, np, hn, 0u, bgp, m8, m16, m64, m821, m20);
} else if (upost) {
uint32_t ba = szero;
if (r == 2 * q) ba = sxw + q * 32;
else if (P2 && te == 2 && r == 2 * q + 1) ba = sxw + CXU_RB + q * 32;
cxT8_t8u_main<false, true, P2>(acc, wr, sr, np, hn, ba, nullptr, m8, m16, m64, m821, m20);
#pragma unroll
for (int b = 0; b < 2; ++b) {
float v0 = acc[b][0], v2 = acc[b][2];
v0 += __shfl_xor_sync(full, v0, 1);
v2 += __shfl_xor_sync(full, v2, 1);
v0 += __shfl_xor_sync(full, v0, 2);
v2 += __shfl_xor_sync(full, v2, 2);
acc[b][0] = v0; acc[b][2] = v2;
if constexpr (P2) {
float v1 = acc[b][1], v3 = acc[b][3];
v1 += __shfl_xor_sync(full, v1, 1);
v3 += __shfl_xor_sync(full, v3, 1);
v1 += __shfl_xor_sync(full, v1, 2);
v3 += __shfl_xor_sync(full, v3, 2);
acc[b][1] = v1; acc[b][3] = v3;
} else {
acc[b][1] = 0.f; acc[b][3] = 0.f;
}
}
} else {
const uint32_t baddr = sxw + brow * CXU_RB + q * 32;
cxT8_t8u_main<false, false, false>(acc, wr, sr, np, hn, baddr, nullptr, m8, m16, m64, m821, m20);
}
if (!same && hn) {
int en, ten; bool g2n;
if constexpr (CARRY) {
g2n = ((nxt >> 24) & 1) != 0;
en = (int)(((uint32_t)nxt & 0xFFFFu) >> (g2n ? 7 : 8));
ten = (nxt >> 16) & 0xFF;
} else {
int itn;
decode(nslot, 0, en, itn, g2n);
ten = s_cnt[en];
}
const int keyn = g2n ? en + 32 : en;
if (keyn != staged && !(kLDCG && g2n)) {
bool ok = g2n ? (cxT8_t8u_ld_acq_cta(s_pf + buf) == (int)uc + 1) : true;
if (g2n && !__all_sync(full, ok)) ok = cxT8_t8u_acq(ctr + 1 + en * 8 + warp) >= CXU_TGT;
if (__all_sync(full, ok)) {
__syncwarp();
stage_rows(en, g2n);
staged = keyn;
pend = true;
scl = post && ten <= kPMAX && !g2n;
}
}
}
#pragma unroll
for (int b = 0; b < 2; ++b)
s_red[((buf * 8 + warp) * 2 + b) * 32 + wslot] = make_float4(acc[b][0], acc[b][2], acc[b][1], acc[b][3]);
if (grab && tid == 0) s_qb[buf] = grabbed;
__syncthreads();
const int newn = grab ? s_qb[buf] : nslot;
if (is_ep) {
const float2* rp = reinterpret_cast<const float2*>(
s_red + (buf * 16 + eb) * 32 + (((er << 2) | (col >> 1)) ^ (er >> 1))) + (col & 1);
float s0 = 0.f, s1 = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) {
const float2 t2 = rp[w * 128];
s0 += t2.x;
s1 += t2.y;
}
const float sc = __uint_as_float(esc_raw) * 128.0f;
const uint32_t pr = (uint32_t)s_list[e][col];
if (!g2) {
const uint32_t row = (uint32_t)(16 * item + 8 * eb + er);
const float gg = s0 * sc, uu = s1 * sc;
const float o = __fdividef(gg, 1.f + __expf(-gg)) * uu;
const float osc = (!kLDCG && post && te <= kPMAX) ? 4294967296.0f : 1.0f;
if (erh == 0) inter[(pr << 12) | row] = __float2bfloat16_rn(o * osc);
if (sub == 1) {
__syncwarp();
cxT8_t8u_named_bar(1, 32 * te);
if (col == 0 && lane == 0) cxT8_t8u_release(ctr + 1 + e * 8 + (item >> 5), 2);
}
} else {
const uint32_t row = (uint32_t)(32 * item + 16 * eb + er + 8 * erh);
const float wv = 1.f + __uint_as_float(pw_raw << 16);
const float z = (erh ? s1 : s0) * sc * wv;
ybuf[(pr << 12) | row] = z;
float p = z * z;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) p += __shfl_xor_sync(full, p, o);
__syncwarp();
if (lane == 0) ss[(pr << 7) | (uint32_t)item] = p;
}
}
sr[0] = srn[0];
sr[1] = srn[1];
++uc;
if constexpr (CARRY) cur = nxt;
if (same) { sub = 1; }
else {
if (!hn) break;
slot = nslot; nslot = newn; sub = 0;
}
}
cxT8_t8u_wait_all();
__syncthreads();
}

__global__ void __launch_bounds__(256) cxT8_t8u_final(const float* ybuf, const float* ss, const float* tw,
const int* gids, int start, int count, __nv_bfloat16* out,
int* ctr, int trig) {
if (trig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int t = blockIdx.x, part = blockIdx.y;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
__shared__ float coef[8];
__shared__ unsigned s_live;
if (warp == 0) {
int e = -1;
if (lane < 8) e = cxT8_t8u_local(gids, t * 8 + lane, start, count);
const unsigned m = __ballot_sync(0xffffffffu, lane < 8 && e >= 0);
if (lane == 0) s_live = m;
}
const float twv = tw[t * 8 + warp];
__syncthreads();
const unsigned live = s_live;
cxT8_t8u_gd_wait();
if (trig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int col = part * 1024 + tid * 4;
float4 yv[8];
#pragma unroll
for (int s = 0; s < 8; ++s)
yv[s] = ((live >> s) & 1u) ? *reinterpret_cast<const float4*>(ybuf + (size_t)(t * 8 + s) * 4096 + col)
: make_float4(0.f, 0.f, 0.f, 0.f);
{
const int pair = t * 8 + warp;
const bool lv = (live >> warp) & 1u;
float sum = 0.f;
if (lv) {
const float4 v = reinterpret_cast<const float4*>(ss + (size_t)pair * 128)[lane];
sum = (v.x + v.y) + (v.z + v.w);
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
if (lane == 0) coef[warp] = lv ? twv * rsqrtf(sum * (1.f / 4096.f) + 1e-8f) : 0.f;
}
__syncthreads();
float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int s = 0; s < 8; ++s) {
const float c = coef[s];
a0 += c * yv[s].x; a1 += c * yv[s].y; a2 += c * yv[s].z; a3 += c * yv[s].w;
}
__nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1), hi = __floats2bfloat162_rn(a2, a3);
uint2 o;
o.x = *reinterpret_cast<uint32_t*>(&lo);
o.y = *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(out + (size_t)t * 4096 + col) = o;
__syncthreads();
if (t == 0 && part == 0) {
for (int i = tid; i < CXU_NCTR; i += 256) ctr[i] = 0;
}
}

template <typename K, typename... Args>
static void cxT8_t8u_launch(K kern, dim3 grid, dim3 block, size_t smem, bool pdl, Args... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid;
cfg.blockDim = block;
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
cudaLaunchKernelEx(&cfg, kern, args...);
}

static bool cxT8_t8u_init_done = false;
static void cxT8_t8u_init() {
if (cxT8_t8u_init_done) return;
cudaFuncSetAttribute(cxT8_t8u_fused<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, CXU_SMEM);
cudaFuncSetAttribute(cxT8_t8u_fused<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CXU_SMEM);
cudaFuncSetAttribute(cxT8_t8u_fused<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, CXU_SMEM);
cxT8_t8u_init_done = true;
}

int64_t cxT8_t8u_info(int64_t which) {
cxT8_t8u_init();
cudaFuncAttributes a;
cudaError_t err;
if (which <= 1) err = cudaFuncGetAttributes(&a, cxT8_t8u_fused<false, true>);
else if (which == 2) err = cudaFuncGetAttributes(&a, cxT8_t8u_fused<true, true>);
else err = cudaFuncGetAttributes(&a, cxT8_t8u_fused<false, false>);
if (err != cudaSuccess) { cudaGetLastError(); return -1; }
if (which == 1) return (int64_t)a.numRegs;
return (int64_t)a.localSizeBytes;
}

void cxT8_t8u_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
torch::Tensor ctr, int64_t grid, int64_t start, int64_t count, int64_t trig, int64_t post,
int64_t p2, int64_t carry, int64_t fpdl) {
const int T = x.size(0);
TORCH_CHECK(T >= 1 && T <= 8, "cxT8_t8u path needs T <= 8");
TORCH_CHECK(count >= 1 && count <= 32, "cxT8_t8u path needs <= 32 local experts");
cxT8_t8u_init();
const int st = (int)start, ct = (int)count;
auto kern = carry ? (p2 ? cxT8_t8u_fused<true, true> : cxT8_t8u_fused<false, true>) : cxT8_t8u_fused<false, false>;
cxT8_t8u_launch(kern, dim3((int)grid), dim3(256), CXU_SMEM, fpdl != 0,
(const uint4*)w1.data_ptr(), (const uint4*)s1.data_ptr(), (const float*)g1.data_ptr(),
(const uint4*)w2.data_ptr(), (const uint4*)s2.data_ptr(), (const float*)g2.data_ptr(),
(const __nv_bfloat16*)x.data_ptr(), (const int*)gids.data_ptr(), T, st, ct,
(__nv_bfloat16*)inter.data_ptr(), (float*)ybuf.data_ptr(), (float*)ss.data_ptr(),
(const __nv_bfloat16*)pnw.data_ptr(), (int*)ctr.data_ptr(),
8u, 16u, 64u, 0x821u, 1u << 20, (int)post);
cxT8_t8u_launch(cxT8_t8u_final, dim3(T, 4), dim3(256), 0, true,
(const float*)ybuf.data_ptr(), (const float*)ss.data_ptr(), (const float*)tw.data_ptr(),
(const int*)gids.data_ptr(), st, ct, (__nv_bfloat16*)out.data_ptr(), (int*)ctr.data_ptr(), (int)trig);
}
"""
cxT8_t8u_CPP__T8=r"""
void cxT8_t8u_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
                torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
                torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
                torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
                torch::Tensor ctr, int64_t grid, int64_t start, int64_t count, int64_t trig, int64_t post,
                int64_t p2, int64_t carry, int64_t fpdl);
int64_t cxT8_t8u_info(int64_t which);
"""
cxT8_t8u_HOLD__T8=[None]
def cxT8_t8u_ext__T8():
 if cxT8_t8u_HOLD__T8[0]is None:
  from torch.utils.cpp_extension import load_inline
  cxT8_t8u_HOLD__T8[0]=load_inline(name="cxT8_t8u_poporder_v1_s7c2a_h616b3cb1",cpp_sources=cxT8_t8u_CPP__T8,cuda_sources=cxT8_t8u_SRC__T8,functions=["cxT8_t8u_run","cxT8_t8u_info"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo","-DCX_G2_LDCG=0"],verbose=False)
 return cxT8_t8u_HOLD__T8[0]
def cxT8_t8u_trig_mode__T8():
 o=globals().get("IID_OPT_SMALL",{})
 a=o.get("T8_trigger_at","end")
 if a not in("end","start"):
  raise ValueError("IID_OPT_SMALL['T8_trigger_at'] must be 'end' or 'start', got %r"%(a,))
 if not bool(o.get("T8_trigger",False)):
  if a=="start":
   raise ValueError("IID_OPT_SMALL['T8_trigger_at'] = 'start' positions the trigger that T8_trigger=True enables; set T8_trigger=True or use 'end'")
  return 0
 return 2 if a=="start"else 1
def cxT8_t8u_fpdl_mode__T8():
 v=globals().get("IID_OPT_SMALL",{}).get("T8_fused_pdl",False)
 if not isinstance(v,bool):
  raise ValueError("IID_OPT_SMALL['T8_fused_pdl'] must be True or False, got %r"%(v,))
 return 1 if v else 0
def cxT8_t8u_go__T8(x,gids,tw,state,id_start,w_start,count,p2=None,carry=None):
 t=cxT8_t8u_torch__T8
 x=x.contiguous()
 if gids.dtype!=t.int32:
  gids=gids.to(t.int32)
 gids=gids.contiguous()
 if tw.dtype!=t.float32:
  tw=tw.float()
 tw=tw.contiguous()
 ms=state["ms"]
 C=state["cxT8"]["t8u"]
 T=x.shape[0]
 a=x.device
 b=slice(w_start,w_start+count)
 e=t.empty((T*8,4096),dtype=t.bfloat16,device=a)
 ybuf=t.empty((T*8,4096),dtype=t.float32,device=a)
 u=t.empty((T*8,128),dtype=t.float32,device=a)
 out=t.empty((T,4096),dtype=t.bfloat16,device=a)
 h=cxT8_t8u_trig_mode__T8()
 g=cxT8_t8u_fpdl_mode__T8()
 q=C["p2"]if p2 is None else int(p2)
 m=C["carry"]if carry is None else int(carry)
 if not m:
  q=0
 cxT8_t8u_ext__T8().cxT8_t8u_run(x,gids,tw,ms["w1"][b],ms["s1"][b],ms["g1"][b],ms["w2"][b],ms["s2"][b],ms["g2"][b],ms["pnw"],e,ybuf,u,out,C["ctr"],C["sm"]*2,int(id_start),int(count),h,int(C["post"]),int(q),int(m),g)
 return out
def _cx_s1_ok__T8(c):
 if not isinstance(c,dict):
  return c is not None
 if c.get("ok")is False:
  return False
 return all(_cx_s1_ok__T8(v)for v in c.values()if isinstance(v,dict)and "ok"in v)
def cand_prepare_T8(weights,state):
 cxT8_t8u_fpdl_mode__T8()
 cxT8_t8u_trig_mode__T8()
 if not state.get("large_ok",False):
  return state
 t=cxT8_t8u_torch__T8
 b=state.setdefault("cxT8",{})
 if "ms"not in state:
  prepare_experts_small(weights,state)
 a=weights["w13"].device
 sm=t.cuda.get_device_properties(a).multi_processor_count
 b["t8u"]={"ok":True,"sm":sm,"ctr":t.zeros(512,dtype=t.int32,device=a),"post":1 if state.get("large_ok",False)else 0,"p2":0,"carry":0,}
 cxT8_t8u_ext__T8()
 t.cuda.synchronize()
 b["t8u"]["ctr"].zero_()
 t.cuda.synchronize()
 return state
def cand_run_T8(data,state):
 if "cxT8"not in state or not _cx_s1_ok__T8(state["cxT8"])or data["config"]["local_count"]!=32:
  return _ds_base_kernel_fn(data,state)
 C=state.get("cxT8",{}).get("t8u")
 if C is None or not C.get("ok",False):
  raise RuntimeError("cxT8_t8u: cand_prepare_T8 was not run")
 cfg=data["config"]
 start,a=int(cfg["local_start"]),int(cfg["local_count"])
 if data["hidden_states"].shape[0]>8 or a>32 or a<1:
  raise ValueError("cxT8_t8u path supports T <= 8 and <= 32 local experts")
 return cxT8_t8u_go__T8(data["hidden_states"],data["topk_ids"],data["topk_weights"],state,start,start,a)
import torch as cxT32_t32g_torch__T32
import triton as cxT32_t32g_triton__T32
import triton.language as cxT32_t32g_tl__T32
@cxT32_t32g_triton__T32.jit
def cxT32_t32g_pack_pnw__T32(cxT32_src,cxT32_dst,cxT32_B:cxT32_t32g_tl__T32.constexpr):
 cxT32_i=cxT32_t32g_tl__T32.program_id(0)*cxT32_B+cxT32_t32g_tl__T32.arange(0,cxT32_B)
 cxT32_tile=cxT32_i//256
 cxT32_w=(cxT32_i%256)//32
 cxT32_g=(cxT32_i//4)%8
 cxT32_mt=(cxT32_i//2)%2
 cxT32_h=cxT32_i%2
 cxT32_row=cxT32_tile*256+cxT32_mt*128+cxT32_w*16+cxT32_g+cxT32_h*8
 cxT32_v=cxT32_t32g_tl__T32.load(cxT32_src+cxT32_row,cxT32_i<4096,0)
 cxT32_t32g_tl__T32.store(cxT32_dst+cxT32_i,cxT32_v,cxT32_i<4096)
cxT32_t32g_CUDA__T32=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define cxT32_t32g_KC 128
#define cxT32_t32g_NCHUNK 32
#define cxT32_t32g_WCHUNK 18432
#define cxT32_t32g_CODEB 16384
#define cxT32_t32g_HW 9216
#define cxT32_t32g_TOKMAX 32
#define cxT32_t32g_NTH 128
#define cxT32_t32g_KSN 8
#define cxT32_t32g_NL4 3
#define cxT32_t32g_NL8 1
#define cxT32_t32g_NGRP 8
#define cxT32_t32g_GTGT 8
#define cxT32_t32g_SMEM 54272

__device__ __forceinline__ void cxT32_t32g_cp16(uint32_t dst,const void*src,int bytes){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(bytes));}__device__ __forceinline__ int cxT32_t32g_claim(int*p){int r;asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], 2147483647;\n":"=r"(r):"l"(p):"memory");return r;}__device__ __forceinline__ void cxT32_t32g_commit(){asm volatile("cp.async.commit_group;\n"::);}template<int N>__device__ __forceinline__ void cxT32_t32g_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}__device__ __forceinline__ void cxT32_t32g_pdl_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}__device__ __forceinline__ void cxT32_t32g_silu4(const float*ga,const float*ua,float gsc,float*v){float gt[4],up[4],d[4];
#pragma unroll
for(int i=0;i<4;++i){gt[i]=__bfloat162float(__float2bfloat16_rn(ga[i]*gsc));up[i]=__bfloat162float(__float2bfloat16_rn(ua[i]*gsc));d[i]=1.f+__expf(fminf(-gt[i],20.f));}const float p02=d[0]*d[2],p13=d[1]*d[3];const float rq=__frcp_rn(p02*p13);const float r02=p13*rq,r13=p02*rq;v[0]=gt[0]*(d[2]*r02)*up[0];v[2]=gt[2]*(d[0]*r02)*up[2];v[1]=gt[1]*(d[3]*r13)*up[1];v[3]=gt[3]*(d[1]*r13)*up[3];}__device__ __forceinline__ int cxT32_t32g_ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void cxT32_t32g_red_add(int*p){asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n"::"l"(p):"memory");}__device__ __forceinline__ void cxT32_t32g_red_addn(int*p,int v){asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n"::"l"(p),"r"(v):"memory");}__device__ __forceinline__ void cxT32_t32g_red2v(__nv_bfloat16*p,const uint32_t(&v)[2]){asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1,%2};\n"::"l"(p),"r"(v[0]),"r"(v[1]):"memory");}__device__
__forceinline__ uint2 cxT32_t32g_load_pw(const __nv_bfloat16*p){uint2 v;asm volatile("ld.global.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(p):"memory");return v;}__device__ __forceinline__ void cxT32_t32g_decode_pw(uint2 p,float scale,float(&pw)[2][2]){const __nv_bfloat162 b0=*reinterpret_cast<const __nv_bfloat162*>(&p.x);const __nv_bfloat162 b1=*reinterpret_cast<const __nv_bfloat162*>(&p.y);const float2 f0=__bfloat1622float2(b0);const float2 f1=__bfloat1622float2(b1);pw[0][0]=scale*(1.f+f0.x);pw[0][1]=scale*(1.f+f0.y);pw[1][0]=scale*(1.f+f1.x);pw[1][1]=scale*(1.f+f1.y);}__device__ __forceinline__ void cxT32_t32g_unpack8(const uint4&r,float*f){const __nv_bfloat162*p=reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
for(int i=0;i<4;++i){const float2 v=__bfloat1622float2(p[i]);f[2*i]=v.x;f[2*i+1]=v.y;}}__device__ __forceinline__ void cxT32_t32g_lds4(uint32_t addr,uint4&v){asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");}__device__ __forceinline__ unsigned short cxT32_t32g_lds16(uint32_t addr){unsigned short v;asm volatile("ld.shared.b16 %0, [%1];":"=h"(v):"r"(addr):"memory");return v;}__device__ __forceinline__ void cxT32_t32g_e4m3x2_f32(unsigned short s,float&f0,float&f1){asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; ""mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }":"=f"(f0),"=f"(f1):"h"(s));}__device__ __forceinline__ void cxT32_t32g_sts4(uint32_t addr,const uint4&v){asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"::"r"(addr),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__ __forceinline__ uint32_t cxT32_t32g_bmul2(uint32_t a,uint32_t b){uint32_t d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));return d;}__device__ __forceinline__
uint32_t cxT32_t32g_bmul2_lo(uint32_t a,uint32_t s){uint32_t d;asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; ""mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(s));return d;}__device__ __forceinline__ uint32_t cxT32_t32g_bmul2_hi(uint32_t a,uint32_t s){uint32_t d;asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; ""mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),"r"(s));return d;}__device__ __forceinline__ uint32_t cxT32_t32g_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(sel));return d;}__device__ __forceinline__ void cxT32_t32g_mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ""{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}__device__ __forceinline__ void cxT32_t32g_mma0(float*d,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ""{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),"f"(0.f),"f"(0.f),"f"(0.f),"f"(0.f));}__device__ __forceinline__ void cxT32_t32g_ldsm_x4(uint32_t addr,uint32_t(&r)[4]){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr));}template<int OFF>__device__ __forceinline__ void cxT32_t32g_ldsm_x4o(uint32_t addr,uint32_t(&r)[4]){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr),"n"(OFF));}__device__ __forceinline__ void cxT32_t32g_dq_sp(uint32_t q,uint32_t sp,uint32_t*a){const uint32_t s5u=__funnelshift_r(q,q,10);const uint32_t r0=q&0x81C081C0u;const uint32_t r1=(q&0x10381038u)*8u;const uint32_t r2=s5u&0x81C081C0u;const uint32_t r3=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;a[0]=cxT32_t32g_bmul2_lo(r0,
sp);a[1]=cxT32_t32g_bmul2_hi(r1,sp);a[2]=cxT32_t32g_bmul2_lo(r2,sp);a[3]=cxT32_t32g_bmul2_hi(r3,sp);}__device__ __forceinline__ void cxT32_t32g_dqr(uint32_t q,uint32_t*a){const uint32_t s5u=__funnelshift_r(q,q,10);a[0]=q&0x81C081C0u;a[1]=(q&0x10381038u)*8u;a[2]=s5u&0x81C081C0u;a[3]=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;}__device__ __forceinline__ void cxT32_t32g_scale_conv(const uint8_t*wst,uint4*sbuf,int warp,int lane,uint32_t m16){const uint32_t*src=reinterpret_cast<const uint32_t*>(wst+8192+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);const uint32_t wa=src[0],wb=src[2];uint4 pr;pr.x=cxT32_t32g_prmt(wa,wb,0xC480u)*m16+0x70007000u;pr.y=cxT32_t32g_prmt(wa,wb,0xD591u)*m16+0x70007000u;pr.z=cxT32_t32g_prmt(wa,wb,0xE6A2u)*m16+0x70007000u;pr.w=cxT32_t32g_prmt(wa,wb,0xF7B3u)*m16+0x70007000u;sbuf[lane]=pr;}__device__ __forceinline__ uint32_t cxT32_t32g_u4c(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}__device__ __forceinline__ void cxT32_t32g_wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");
}__device__ __forceinline__ void cxT32_t32g_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}__device__ __forceinline__ void cxT32_t32g_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}__device__ __forceinline__ void cxT32_t32g_wg_wait1(){asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");}template<int NT>__device__ __forceinline__ void cxT32_t32g_wg_mma(float*c,const uint32_t*a,uint64_t desc){if constexpr(NT==2){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; ""wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");}if constexpr(NT==3){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; ""wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, ""{%12,%13,%14,%15}, %16, p, 1, 1, 0; }":"+f"(c[0]),"+f"(c[1]),
"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");}if constexpr(NT==4){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; ""wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 ""{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ""{%16,%17,%18,%19}, %20, p, 1, 1, 0; }":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");}}__device__ __forceinline__ uint32_t cxT32_t32g_ss(int m){const int nt=m<=8?1:(m<=16?2:(m<=24?3:4));return(uint32_t)(cxT32_t32g_HW+nt*2048);}__device__ __forceinline__ int cxT32_t32g_npre(int m){return m<=16?3:2;}__device__ __forceinline__ void cxT32_t32g_load_w(uint32_t sbase,uint32_t ss,const uint8_t*tb,int h,int c,int st,int tid){const uint8_t*src=tb+(size_t)c*cxT32_t32g_WCHUNK;
const uint32_t dst=sbase+(uint32_t)st*ss;
#pragma unroll
for(int i=0;i<4;++i){const int idx=tid+i*cxT32_t32g_NTH;cxT32_t32g_cp16(dst+idx*16,src+h*8192+idx*16,16);}if(tid<64)cxT32_t32g_cp16(dst+8192+tid*16,src+cxT32_t32g_CODEB+h*1024+tid*16,16);}__device__ __forceinline__ void cxT32_t32g_load_w64(uint32_t sbase,uint32_t ss,const uint8_t*tb,int h,int c,int st,int pt){const uint8_t*src=tb+(size_t)c*cxT32_t32g_WCHUNK;const uint32_t dst=sbase+(uint32_t)st*ss;
#pragma unroll
for(int i=0;i<8;++i){const int idx=pt+i*64;cxT32_t32g_cp16(dst+idx*16,src+h*8192+idx*16,16);}cxT32_t32g_cp16(dst+8192+pt*16,src+cxT32_t32g_CODEB+h*1024+pt*16,16);}template<int MODE,int NT,int NCT,int PM>__device__ __forceinline__ void cxT32_t32g_unit(const uint8_t*tb,int h,int c0,const __nv_bfloat16*act,const int*rows_s,const int*rid_s,const int m,int ob,float gsc,int tile,uint8_t*smem,__nv_bfloat16*inter,__nv_bfloat16*ybf,const __nv_bfloat16*pnw,int*qctr,int*s_unit,uint32_t m16,uint32_t m64,uint32_t m20,int ncr){constexpr bool POST=PM!=0;static_assert(!POST||NT==1,"k-spread paths are n8");const int NC=NCT?NCT:ncr;const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int g=lane>>2,t=lane&3;const int W=h*4+warp;constexpr int S=NT<=2?4:3;constexpr bool WG=NT>=2;constexpr int ROWS=NT*8;constexpr int XST=ROWS*256;constexpr uint32_t SS=cxT32_t32g_HW+XST;constexpr uint32_t SLAST=(uint32_t)(S-1)*SS;constexpr int MT=2;constexpr int XL=PM==1?16:32;constexpr uint32_t TOKROWS=PM==1?0x022u:0x8A2u;constexpr bool PWE=MODE==1&&NT==1;static_assert(SS%1024
==0,"X slices stay aligned");static_assert(S*SS+1024<=cxT32_t32g_SMEM,"smem budget");static_assert(NCT==0||NCT>=S-1,"prologue within unit");static_assert(!POST||XST>=13*128,"POST rows fit");const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);const uint32_t sb=(sw+1023u)&~1023u;uint8_t*wgb=smem+(sb-sw);const uint32_t sxb=sb+cxT32_t32g_HW;uint2 pwr=make_uint2(0u,0u);if constexpr(PWE)pwr=cxT32_t32g_load_pw(pnw+tile*256+W*32+g*4);float acc[MT][NT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;constexpr int NSEG=ROWS/8;uint32_t xdst0;if constexpr(POST){const int xr=(tid>>4)&1,xkg=(tid>>3)&1;xdst0=(uint32_t)((1+4*xkg+6*xr)*128+(((tid&7)^(2*xkg+xr))<<4));}else{xdst0=(uint32_t)((tid>>4)*128+(((tid&7)^((tid>>4)&7))<<4)+((tid&8)?ROWS*128:0));}const uint32_t xd0=sxb+xdst0;int xoff[NSEG];unsigned okm=0u;
#pragma unroll
for(int k=0;k<NSEG;++k){const int r=(tid>>4)+8*k;const int row=rows_s[r];if(row>=0)okm|=1u<<k;xoff[k]=(row>=0?row*4096+(tid&15)*8:0)+c0*cxT32_t32g_KC;}const bool xload=!POST||tid<XL;auto load_x=[&](uint32_t so){const uint32_t xdst=xd0+so;if(xload){
#pragma unroll
for(int k=0;k<NSEG;++k)cxT32_t32g_cp16(xdst+k*8*128,act+xoff[k],((okm>>k)&1u)?16:0);}
#pragma unroll
for(int k=0;k<NSEG;++k)xoff[k]+=cxT32_t32g_KC;};const uint8_t*wnext=tb+(size_t)(c0+S-1)*cxT32_t32g_WCHUNK+h*8192+tid*16;const int soff=cxT32_t32g_CODEB-h*7168;const uint32_t wd0=sb+tid*16;auto issue_w=[&](const uint8_t*p,uint32_t so){const uint32_t d=wd0+so;
#pragma unroll
for(int i=0;i<4;++i)cxT32_t32g_cp16(d+i*2048,p+i*2048,16);if(tid<64)cxT32_t32g_cp16(d+8192,p+soff,16);};if constexpr(POST){if(tid<104){const int zr=tid>>3;if(((TOKROWS>>zr)&1u)==0u){const uint32_t za=sxb+(uint32_t)(zr*128+(tid&7)*16);
#pragma unroll
for(int s=0;s<S;++s)cxT32_t32g_sts4(za+(uint32_t)s*SS,make_uint4(0u,0u,0u,0u));}}}
#pragma unroll
for(int s=0;s<S-1;++s){load_x((uint32_t)s*SS);cxT32_t32g_commit();}uint32_t pA=0u;if constexpr(POST){const int n=lane&7,kh=(lane>>3)&1,hi=lane>>4;const int s=(hi<<1)|kh;const int p0=n>>1,kg0=p0>>1;const int c=PM==2?(n&1):0;const bool match=PM==2||((n&1)==hi);const int trow=1+4*kg0+6*c;const int sg=s^(4*(p0&1))^(2*kg0+c);pA=match?sxb+(uint32_t)((trow-p0)*128+sg*16):sxb+(uint32_t)(8*128+(s^1)*16);}const uint32_t cthr=sb+(uint32_t)(warp*2048+lane*16);const uint32_t h1thr=sb+8192u+(uint32_t)((warp*MT*8+g)*16+2*t);const uint32_t xb1=sxb+(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));uint32_t so=0u,lo=SLAST;for(int c=0;c<NC;++c){cxT32_t32g_wait<S-2>();if constexpr(POST&&MODE==0){if(tid<XL){const uint32_t pa=xd0+so;uint4 v;cxT32_t32g_lds4(pa,v);v.x=cxT32_t32g_bmul2(v.x,0x4F804F80u);v.y=cxT32_t32g_bmul2(v.y,0x4F804F80u);v.z=cxT32_t32g_bmul2(v.z,0x4F804F80u);v.w=cxT32_t32g_bmul2(v.w,0x4F804F80u);cxT32_t32g_sts4(pa,v);}}__syncthreads();if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");{if(c+S-1<
NC){issue_w(wnext,lo);wnext+=cxT32_t32g_WCHUNK;load_x(lo);}cxT32_t32g_commit();}uint8_t*wst=wgb+so;const uint32_t xst=sxb+so;uint4 q[MT];if constexpr(POST){unsigned short h0[MT],h8[MT];const uint32_t h1a=h1thr+so;
#pragma unroll
for(int mt=0;mt<MT;++mt){h0[mt]=cxT32_t32g_lds16(h1a+(uint32_t)(mt*128));h8[mt]=cxT32_t32g_lds16(h1a+(uint32_t)(mt*128+8));}const uint32_t cso=cthr+so,pab=pA+so;float dE[MT][4],dO[MT][4];
#pragma unroll
for(int p=0;p<4;++p){const int kg=p>>1;if((p&1)==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT32_t32g_lds4(cso+(uint32_t)((mt*2+kg)*512),q[mt]);}uint32_t bb[4];if(p==0)cxT32_t32g_ldsm_x4o<0>(pab,bb);else if(p==1)cxT32_t32g_ldsm_x4o<128>(pab,bb);else if(p==2)cxT32_t32g_ldsm_x4o<256>(pab,bb);else cxT32_t32g_ldsm_x4o<384>(pab,bb);
#pragma unroll
for(int i=0;i<2;++i){uint32_t a[MT][4];const int j=(p&1)*2+i;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT32_t32g_dqr(cxT32_t32g_u4c(q[mt],j),a[mt]);
#pragma unroll
for(int mt=0;mt<MT;++mt){if constexpr(PM==1){if(p==0&&i==0)cxT32_t32g_mma0(dE[mt],a[mt],bb[2*i],bb[2*i+1]);else cxT32_t32g_mma16816(dE[mt],a[mt],bb[2*i],bb[2*i+1]);}else{float*dd=i?dO[mt]:dE[mt];if(p==0)cxT32_t32g_mma0(dd,a[mt],bb[2*i],bb[2*i+1]);else cxT32_t32g_mma16816(dd,a[mt],bb[2*i],bb[2*i+1]);}}}}
#pragma unroll
for(int mt=0;mt<MT;++mt){float fa0,fa1,fb0,fb1;cxT32_t32g_e4m3x2_f32(h0[mt],fa0,fa1);cxT32_t32g_e4m3x2_f32(h8[mt],fb0,fb1);if constexpr(PM==1){acc[mt][0][0]=fmaf(dE[mt][1],fa1,fmaf(dE[mt][0],fa0,acc[mt][0][0]));acc[mt][0][2]=fmaf(dE[mt][3],fb1,fmaf(dE[mt][2],fb0,acc[mt][0][2]));}else{acc[mt][0][0]=fmaf(dO[mt][0],fa1,fmaf(dE[mt][0],fa0,acc[mt][0][0]));acc[mt][0][1]=fmaf(dO[mt][1],fa1,fmaf(dE[mt][1],fa0,acc[mt][0][1]));acc[mt][0][2]=fmaf(dO[mt][2],fb1,fmaf(dE[mt][2],fb0,acc[mt][0][2]));acc[mt][0][3]=fmaf(dO[mt][3],fb1,fmaf(dE[mt][3],fb0,acc[mt][0][3]));}}}else{
#pragma unroll
for(int mt=0;mt<MT;++mt)q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2)*32+lane)*16);uint4*sbuf=reinterpret_cast<uint4*>(wst+warp*2048);__syncwarp();cxT32_t32g_scale_conv(wst,sbuf,warp,lane,m16);__syncwarp();uint4 ps[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[mt*16+g*2];if constexpr(WG){uint32_t afr[2][2][MT][4];const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
#pragma unroll
for(int kp=0;kp<4;++kp){const int kg=kp>>1;if(kp==2){
#pragma unroll
for(int mt=0;mt<MT;++mt){q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+1)*32+lane)*16);ps[mt]=sbuf[mt*16+g*2+1];}}if(kp>=2)cxT32_t32g_wg_wait1();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT32_t32g_dq_sp(cxT32_t32g_u4c(q[mt],j),cxT32_t32g_u4c(ps[mt],j),afr[kp&1][i][mt]);}cxT32_t32g_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*ROWS*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT32_t32g_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);}cxT32_t32g_wg_commit();}cxT32_t32g_wg_wait0();}else{const uint32_t xb=xb1+so;
#pragma unroll
for(int kg=0;kg<2;++kg){if(kg==1){
#pragma unroll
for(int mt=0;mt<MT;++mt){q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+1)*32+lane)*16);ps[mt]=sbuf[mt*16+g*2+1];}}uint32_t bp[4];
#pragma unroll
for(int j=0;j<4;++j){if((j&1)==0)cxT32_t32g_ldsm_x4((xb^(uint32_t)((j>>1)<<6))+(uint32_t)(kg*ROWS*128),bp);uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT32_t32g_dq_sp(cxT32_t32g_u4c(q[mt],j),cxT32_t32g_u4c(ps[mt],j),a[mt]);const uint32_t b0=bp[(j&1)*2],b1=bp[(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT32_t32g_mma16816(acc[mt][0],a[mt],b0,b1);}}}}so=so==SLAST?0u:so+SS;lo=lo==SLAST?0u:lo+SS;}if constexpr(MODE==1&&!PWE)pwr=cxT32_t32g_load_pw(pnw+tile*256+W*32+g*4);cxT32_t32g_wait<0>();__syncthreads();if constexpr(POST){
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int i=0;i<4;++i){if(PM==2||(i&1)==0){float v=acc[mt][0][i];v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);acc[mt][0][i]=v;}}}int claimed=0;if(tid==0)claimed=cxT32_t32g_claim(qctr);const float gse=POST?gsc*__int_as_float(0x63800000):gsc;if constexpr(MODE==0){const int od=g&1;constexpr float osc=POST?4294967296.f:1.f;const int rp=W*16+(g&~1);
#pragma unroll
for(int nt=0;nt<NT;++nt){float v[4];cxT32_t32g_silu4(acc[0][nt],acc[1][nt],gse,v);const int tok=nt*8+2*t+od;__nv_bfloat16*ip=inter+(size_t)(ob+tok)*4096+tile*128+rp;
#pragma unroll
for(int hh=0;hh<2;++hh){const float a0=v[hh*2]*osc,a1=v[hh*2+1]*osc;const float send=od?a0:a1;const float recv=__shfl_xor_sync(0xffffffffu,send,4);const __nv_bfloat162 pr=od?__floats2bfloat162_rn(recv,a1):__floats2bfloat162_rn(a0,recv);if(tok<m)*reinterpret_cast<__nv_bfloat162*>(ip+8*hh)=pr;}}}else{float pw[MT][2];cxT32_t32g_decode_pw(pwr,gse,pw);const uint32_t pofs=(uint32_t)(tile*256+W*32+g*4);
#pragma unroll
for(int nt=0;nt<NT;++nt){
#pragma unroll
for(int cc=0;cc<2;++cc){const int tok=nt*8+2*t+cc;if(tok<m){uint32_t pk[2];
#pragma unroll
for(int mt=0;mt<MT;++mt){const __nv_bfloat162 pr=__floats2bfloat162_rn(acc[mt][nt][cc]*pw[mt][0],acc[mt][nt][2+cc]*pw[mt][1]);pk[mt]=*reinterpret_cast<const uint32_t*>(&pr);}cxT32_t32g_red2v(ybf+(size_t)rid_s[tok]*4096+pofs,pk);}}}}if(tid==0)*s_unit=claimed;}template<int MODE,int NCT>__device__ __forceinline__ void cxT32_t32g_run_unit(const uint8_t*tb,int h,int c0,const __nv_bfloat16*act,const int*rows_s,const int*rid_s,int m,int ob,float gsc,int tile,uint8_t*smem,__nv_bfloat16*inter,__nv_bfloat16*ybf,const __nv_bfloat16*pnw,int*qctr,int*s_unit,uint32_t m16,uint32_t m64,uint32_t m20,int ncr){if(m==1)cxT32_t32g_unit<MODE,1,NCT,1>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);else if(m<=2)cxT32_t32g_unit<MODE,1,NCT,2>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);else if(m<=8)cxT32_t32g_unit<MODE,1,NCT,0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);else if(m<=16)cxT32_t32g_unit<MODE,2,NCT,0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);else if(m<=24)cxT32_t32g_unit<MODE,3,NCT,0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);else cxT32_t32g_unit<MODE,4,NCT,0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);}__device__ __forceinline__ int cxT32_t32g_atom_addn(int*p,int v){int r;asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;":"=r"(r):"l"(p),"r"(v):"memory");return r;}__device__ __forceinline__ int cxT32_t32g_ld_relaxed(const int*p){int v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void cxT32_t32g_worker(int t,const __nv_bfloat16*ybf,const float*tw,const int*ids,int id_start,__nv_bfloat16*out,int*rtcnt,int*sbuf){const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const unsigned full=0xffffffffu;float*s_red=reinterpret_cast<float*>(sbuf);int*s_rdy=sbuf+8;const int e=lane<8?ids[t*8+lane]-id_start:-1;const bool lv=lane<8&&e>=0&&e<32;const unsigned live=__ballot_sync(full,
lv);const float my_weight=lv?tw[t*8+lane]:0.f;const __nv_bfloat16*yb=ybf+(size_t)t*8*4096+tid*8;float acc[4][8];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]=0.f;unsigned pend=live;while(pend){if(tid==0&&(pend&(pend-1u))==0u){const int sl=__ffs(pend)-1;while(cxT32_t32g_ld_acquire(rtcnt+t*8+sl)<1024)__nanosleep(32);*s_rdy=(int)pend;}else if(tid==0){unsigned rdy=0u;while(true){int c[8];
#pragma unroll
for(int s=0;s<8;++s)c[s]=((pend>>s)&1u)?cxT32_t32g_ld_relaxed(rtcnt+t*8+s):0;
#pragma unroll
for(int s=0;s<8;++s)rdy|=(((pend>>s)&1u)&&c[s]>=1024)?(1u<<s):0u;if(rdy)break;__nanosleep(32);}asm volatile("fence.acq_rel.gpu;":::"memory");*s_rdy=(int)rdy;}__syncthreads();unsigned rdy=(unsigned)*s_rdy;pend&=~rdy;while(rdy){const int sa=__ffs(rdy)-1;rdy&=rdy-1u;const float wa=__shfl_sync(full,my_weight,sa);uint4 ra[4];
#pragma unroll
for(int j=0;j<4;++j)ra[j]=__ldcg(reinterpret_cast<const uint4*>(yb+sa*4096+j*1024));float va[4][8];
#pragma unroll
for(int j=0;j<4;++j)cxT32_t32g_unpack8(ra[j],va[j]);float qs[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int i=0;i<8;++i){
#pragma unroll
for(int j=0;j<4;++j)qs[j]=fmaf(va[j][i],va[j][i],qs[j]);}float qa=(qs[0]+qs[1])+(qs[2]+qs[3]);
#pragma unroll
for(int o=16;o>0;o>>=1)qa+=__shfl_xor_sync(full,qa,o);if(lane==0)s_red[warp]=qa;__syncthreads();const float ca=wa*rsqrtf((s_red[0]+s_red[1]+s_red[2]+s_red[3])*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]=fmaf(ca,va[j][i],acc[j][i]);__syncthreads();}}if(tid==0){
#pragma unroll
for(int s=0;s<8;++s)if((live>>s)&1u)rtcnt[t*8+s]=0;}__nv_bfloat16*ot=out+(size_t)t*4096;const int lbase=(tid>>5)*256+((tid&31)>>2)*16+(tid&3)*2;
#pragma unroll
for(int j=0;j<4;++j){__nv_bfloat16*op=ot+lbase+j*1024;*reinterpret_cast<__nv_bfloat162*>(op)=__floats2bfloat162_rn(acc[j][0],acc[j][4]);*reinterpret_cast<__nv_bfloat162*>(op+8)=__floats2bfloat162_rn(acc[j][1],acc[j][5]);*reinterpret_cast<__nv_bfloat162*>(op+128)=__floats2bfloat162_rn(acc[j][2],acc[j][6]);*reinterpret_cast<__nv_bfloat162*>(op+136)=__floats2bfloat162_rn(acc[j][3],acc[j][7]);}}__global__ void __launch_bounds__(cxT32_t32g_NTH,4)cxT32_t32g_fused(const uint8_t*__restrict__ w13,const float*__restrict__ gs13,const uint8_t*__restrict__ w2,const float*__restrict__ gs2,const __nv_bfloat16*pnw,const __nv_bfloat16*x,const int*ids,int npairs,int id_start,int w_start,__nv_bfloat16*inter,__nv_bfloat16*ybf,int*meta,int*g1cnt,int*rtcnt,const float*tw,__nv_bfloat16*out,uint32_t m16,uint32_t m64,uint32_t m20,int trig){extern __shared__ __align__(1024)uint8_t smem[];__shared__ uint8_t s_list[32][32];__shared__ int s_ie[32],s_im[32],s_io[32];__shared__ unsigned s_wm8[8];__shared__ int s_unit;__shared__ int s_wc[8][32];__shared__
int rows_s[cxT32_t32g_TOKMAX],rid_s[cxT32_t32g_TOKMAX];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const unsigned full=0xffffffffu,ltm=(1u<<lane)-1u;const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);const uint32_t sbase=(sw+1023u)&~1023u;const bool late=blockIdx.x>=3*(gridDim.x>>2);if(tid<8){const int nl=(npairs>>3)*64;const int li=(int)blockIdx.x+tid*(int)gridDim.x;if(li<nl)asm volatile("prefetch.global.L2 [%0];"::"l"(reinterpret_cast<const char*>(x)+(size_t)li*128));}if(tid==32&&!late)s_unit=cxT32_t32g_claim(meta+1);cxT32_t32g_pdl_wait();if(trig==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");int ev[2],my_r[2];
#pragma unroll
for(int k=0;k<2;++k){const int p=(warp+4*k)*32+lane;int e=p<npairs?ids[p]-id_start:-1;if(e<0||e>=32)e=-1;ev[k]=e;}
#pragma unroll
for(int k=0;k<2;++k){const int b=warp+4*k;const unsigned mm=__match_any_sync(full,ev[k]);my_r[k]=__popc(mm&ltm);if(ev[k]>=0&&my_r[k]==0)s_wc[b][ev[k]]=__popc(mm);const unsigned bm=__reduce_or_sync(full,ev[k]>=0?(1u<<ev[k]):0u);if(lane==0)s_wm8[b]=bm;}__syncthreads();unsigned emask=0u;int run=0;
#pragma unroll
for(int b=0;b<8;++b){const unsigned wm=s_wm8[b];emask|=wm;if((wm>>lane)&1u)run+=s_wc[b][lane];}const int ni=__popc(emask),n1=ni*64;int rank;{const int key=(run<<5)|(31-lane);unsigned eq=full,gt=0u;
#pragma unroll
for(int bit=10;bit>=0;--bit){const bool mb=(key>>bit)&1;const unsigned bb=__ballot_sync(full,mb);if(mb)eq&=bb;else{gt|=eq&bb;eq&=~bb;}}rank=__popc(gt);}bool pre=false;if(!late){const int u0=s_unit;if(u0<n1){const int it0=u0>>6,ht0=u0&63;const unsigned own=__ballot_sync(full,run>0&&rank==it0);const int src=__ffs(own)-1;const int m0=__shfl_sync(full,run,src);const int eg0=w_start+src;const uint32_t ss0=cxT32_t32g_ss(m0);const int np0=cxT32_t32g_npre(m0);const uint8_t*tb0=w13+((size_t)eg0*32+(ht0>>1))*cxT32_t32g_NCHUNK*cxT32_t32g_WCHUNK;
#pragma unroll
for(int st=0;st<3;++st)if(st<np0)cxT32_t32g_load_w(sbase,ss0,tb0,ht0&1,st,st,tid);pre=true;}}__syncthreads();if(tid<32){int r2=0;
#pragma unroll
for(int b=0;b<8;++b){const int c=((s_wm8[b]>>tid)&1u)?s_wc[b][tid]:0;s_wc[b][tid]=r2;r2+=c;}int inc=run;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(full,inc,o);if(tid>=o)inc+=v;}if(run>0){s_ie[rank]=tid;s_im[rank]=min(run,32);s_io[rank]=inc-run;}}__syncthreads();
#pragma unroll
for(int k=0;k<2;++k){const int b=warp+4*k;if(ev[k]>=0){const int pos=s_wc[b][ev[k]]+my_r[k];if(pos<32)s_list[ev[k]][pos]=(uint8_t)(b*32+lane);}}__syncthreads();if(late){if(tid==0){if(ni<=cxT32_t32g_KSN){int head;while(true){asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(head):"l"(meta+1):"memory");if(head>=ni*64||head==0)break;__nanosleep(256);}}s_unit=cxT32_t32g_claim(meta+1);}__syncthreads();}const int iB=ni-min(cxT32_t32g_NL8,ni);const int iA=ni<=cxT32_t32g_KSN?0:iB-min(cxT32_t32g_NL4,iB);const int nA=iA*64,nB=nA+(iB-iA)*128;const int nu=n1+nB+(ni-iB)*256;int rel_slot=-1,pend_rt=0,pend_amt=0;while(true){if(pend_amt){__threadfence();cxT32_t32g_red_addn(rtcnt+pend_rt,pend_amt);pend_amt=0;}const int u=s_unit;if(u>=nu)break;const bool g2=u>=n1;int item,ht,kq,ncs=cxT32_t32g_NCHUNK;if(g2){const int uu=u-n1;int rem;if(uu<nA){item=uu>>6;rem=uu&63;ncs=16;}else if(uu<nB){const int v=uu-nA;item=iA+(v>>7);rem=v&127;ncs=8;}else{const int v=uu-nB;item=iB+(v>>8);rem=v&255;ncs=4;}kq=rem>>5;ht=rem&31;}else{item=u>>6;ht=
u&63;kq=0;}const int tile=ht>>1,h=ht&1;const int e=s_ie[item],m=s_im[item],ob=s_io[item];const int eg=w_start+e;const uint8_t*tb=g2?w2+((size_t)eg*16+tile)*cxT32_t32g_NCHUNK*cxT32_t32g_WCHUNK:w13+((size_t)eg*32+tile)*cxT32_t32g_NCHUNK*cxT32_t32g_WCHUNK;const int c0=g2?kq*ncs:0;if(!pre&&(warp==1||warp==2)){const uint32_t ssu=cxT32_t32g_ss(m);const int npu=cxT32_t32g_npre(m),pt=tid-32;
#pragma unroll
for(int st=0;st<3;++st)if(st<npu)cxT32_t32g_load_w64(sbase,ssu,tb,h,c0+st,st,pt);}pre=false;const float gsc=g2?gs2[eg]:gs13[eg];if(tid==0&&rel_slot>=0){__threadfence();cxT32_t32g_red_add(g1cnt+rel_slot);rel_slot=-1;}if(tid<cxT32_t32g_TOKMAX){const int r=tid<m?(int)s_list[e][tid]:-1;rid_s[tid]=r;rows_s[tid]=tid<m?(g2?ob+tid:r>>3):-1;}if(g2){if(tid<cxT32_t32g_NGRP){const int gb=c0>>2,ge=(c0+ncs-1)>>2;if(tid==0||(tid>=gb&&tid<=ge)){const int*cp=g1cnt+item*cxT32_t32g_NGRP+tid;while(cxT32_t32g_ld_acquire(cp)<cxT32_t32g_GTGT)__nanosleep(64);}}__syncthreads();}else{__syncthreads();}if(g2){cxT32_t32g_run_unit<1,0>(tb,h,c0,inter,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,meta+1,&s_unit,m16,m64,m20,ncs);const int pi=tid-96;if(pi>=0&&pi<m){pend_rt=rid_s[pi];pend_amt=ncs;}}else{cxT32_t32g_run_unit<0,cxT32_t32g_NCHUNK>(tb,h,0,x,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybf,pnw,meta+1,&s_unit,m16,m64,m20,cxT32_t32g_NCHUNK);if(tile<4){for(int i=tid;i<m*64;i+=cxT32_t32g_NTH){const int r=i>>6,s=i&63;reinterpret_cast<uint4*>(
ybf+(size_t)rid_s[r]*4096+ht*512)[s]=make_uint4(0u,0u,0u,0u);}}__syncthreads();if(tid==0)rel_slot=item*cxT32_t32g_NGRP+(tile>>2);}__syncthreads();}if(tid==0&&rel_slot>=0){__threadfence();cxT32_t32g_red_add(g1cnt+rel_slot);rel_slot=-1;}int xo=0;{const int wt=s_unit-nu;if(wt<(npairs>>3)){if(tid==0){asm volatile("fence.acq_rel.gpu;":::"memory");xo=cxT32_t32g_atom_addn(meta+2,1);}cxT32_t32g_worker(wt,ybf,tw,ids,id_start,out,rtcnt,&s_wc[2][0]);}else if(tid==0){asm volatile("fence.acq_rel.gpu;":::"memory");xo=cxT32_t32g_atom_addn(meta+2,1);}}if(tid==0&&xo==(int)gridDim.x-1){asm volatile("fence.acq_rel.gpu;":::"memory");meta[1]=0;
#pragma unroll 4
for(int i=0;i<64;++i)reinterpret_cast<int4*>(g1cnt)[i]=make_int4(0,0,0,0);meta[2]=0;}cxT32_t32g_wait<0>();}static bool cxT32_t32g_attr_done=false;void cxT32_t32g_run(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor pnw,torch::Tensor inter,torch::Tensor ybuf,torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor rtcnt,torch::Tensor out,int64_t id_start,int64_t w_start,int64_t sms,int64_t trig){auto stream=at::cuda::getCurrentCUDAStream();const int T=(int)x.size(0),npairs=T*8;TORCH_CHECK(T >= 17 && T <= 32, "cxT32_t32g_run requires 17 <= T <= 32");TORCH_CHECK(g1cnt.numel() >= 256 && rtcnt.numel() >= 256,
"cxT32_t32g counters too small");TORCH_CHECK(ybuf.scalar_type() == at::kFloat &&
ybuf.numel() == (int64_t)npairs * 4096,
"cxT32_t32g must alias the unchanged FP32 y allocation");TORCH_CHECK(pnw.numel() == 4096, "cxT32_t32g packed postnorm size");TORCH_CHECK(sms * 4 - 64 >= T, "cxT32_t32g insufficient overshoot tickets");if(!cxT32_t32g_attr_done)
{cudaFuncSetAttribute(cxT32_t32g_fused,cudaFuncAttributeMaxDynamicSharedMemorySize,cxT32_t32g_SMEM);cudaFuncSetAttribute(cxT32_t32g_fused,cudaFuncAttributePreferredSharedMemoryCarveout,100);cxT32_t32g_attr_done=true;}cxT32_t32g_fused<<<(int)(sms*4-64),cxT32_t32g_NTH,cxT32_t32g_SMEM,stream>>>((const uint8_t*)w13.data_ptr(),(const float*)gs13.data_ptr(),(const uint8_t*)w2.data_ptr(),(const float*)gs2.data_ptr(),(const __nv_bfloat16*)pnw.data_ptr(),(const __nv_bfloat16*)x.data_ptr(),(const int*)ids.data_ptr(),npairs,(int)id_start,(int)w_start,(__nv_bfloat16*)inter.data_ptr(),(__nv_bfloat16*)ybuf.data_ptr(),(int*)meta.data_ptr(),(int*)g1cnt.data_ptr(),(int*)rtcnt.data_ptr(),(const float*)tw.data_ptr(),(__nv_bfloat16*)out.data_ptr(),16u,64u,1u<<20,(int)trig);}
"""
cxT32_t32g_CPP__T32=r"""
#include <torch/extension.h>
void cxT32_t32g_run(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor pnw,torch::Tensor inter,torch::Tensor ybuf,torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor rtcnt,torch::Tensor out,int64_t id_start,int64_t w_start,int64_t sms,int64_t trig);
"""
cxT32_t32g_HOLD__T32=[None]
def cxT32_t32g_ext__T32():
 if cxT32_t32g_HOLD__T32[0]is None:
  from torch.utils.cpp_extension import load_inline
  cxT32_t32g_HOLD__T32[0]=load_inline(name="cxT32_t32g_n13154_s5et_g464_v1",cpp_sources=cxT32_t32g_CPP__T32,cuda_sources=cxT32_t32g_CUDA__T32,functions=["cxT32_t32g_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],verbose=False)
 return cxT32_t32g_HOLD__T32[0]
def _cx_s1_ok__T32(c):
 if not isinstance(c,dict):
  return c is not None
 if c.get("ok")is False:
  return False
 return all(_cx_s1_ok__T32(v)for v in c.values()if isinstance(v,dict)and "ok"in v)
def cxT32_t32g_trig_mode__T32():
 a=globals().get("IID_OPT_SMALL",{}).get("T32_trigger_at","end")
 if a not in("end","start"):
  raise ValueError("IID_OPT_SMALL['T32_trigger_at'] must be 'end' or 'start', got %r"%(a,))
 return 1 if a=="start"else 0
def cand_prepare_T32(weights,state):
 cxT32_t32g_trig_mode__T32()
 if not state.get("large_ok",False):
  return state
 t=cxT32_t32g_torch__T32
 e=state.setdefault("cxT32_t32x",{})
 if not state.get("large_ok",False)or "large"not in state:
  e["t32g"]={"ok":False}
  return state
 a=weights["w13"].device
 b=weights["post_expert_norm"].to(t.bfloat16).contiguous()
 pnw=t.zeros(4096,dtype=t.bfloat16,device=a)
 cxT32_t32g_pack_pnw__T32[(cxT32_t32g_triton__T32.cdiv(4096,256),)](b,pnw,256)
 e["t32g"]={"ok":True,"meta":t.zeros(4,dtype=t.int32,device=a),"g1cnt":t.zeros(256,dtype=t.int32,device=a),"rtcnt":t.zeros(256,dtype=t.int32,device=a),"pnw":pnw,"sm":t.cuda.get_device_properties(a).multi_processor_count,"ext":cxT32_t32g_ext__T32(),}
 t.cuda.synchronize()
 return state
def cand_run_T32(data,state):
 if "cxT32_t32x"not in state or not _cx_s1_ok__T32(state["cxT32_t32x"])or data["config"]["local_count"]!=32:
  return _ds_base_kernel_fn(data,state)
 t=cxT32_t32g_torch__T32
 C=state.get("cxT32_t32x",{}).get("t32g")
 cfg=data["config"]
 if C is None or not C.get("ok",False)or "large"not in state or int(cfg["local_count"])!=32:
  raise RuntimeError("cxT32_t32g path requires 32 local experts and the MOE_LARGE packing")
 start=int(cfg["local_start"])
 L=state["large"]
 x=data["hidden_states"].contiguous()
 T=x.shape[0]
 if T>32:
  raise ValueError("cxT32_t32g path requires T <= 32")
 c=x.device
 n=T*8
 a=data["topk_ids"]
 if a.dtype!=t.int32:
  a=a.to(t.int32)
 a=a.contiguous()
 b=data["topk_weights"]
 if b.dtype!=t.float32:
  b=b.float()
 b=b.contiguous()
 e=t.empty((n,4096),dtype=t.bfloat16,device=c)
 ybuf=t.empty((n,4096),dtype=t.float32,device=c)
 out=t.empty((T,4096),dtype=t.bfloat16,device=c)
 j=cxT32_t32g_trig_mode__T32()
 C["ext"].cxT32_t32g_run(x,a,b,L["w13"],L["gs13"],L["w2"],L["gs2"],C["pnw"],e,ybuf,C["meta"],C["g1cnt"],C["rtcnt"],out,start,start,C["sm"],j)
 return out
import torch as cxT1_t1z_torch__T1
cxT1_t1z_SRC__T1=r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
#define CXZ_STG 36864
#define CXZ_XOFF 147456
#define CXZ_IOFF 155648
#define CXZ_ROFF 221184
#define CXZ_SMEM 225280
#define CXZ_SENT 0x40000000
#define CXZ_BX 24
#define CXZ_CG2 17

struct cxT1_z_mul{uint32_t m8,m16,m64,m821;};

DEV void cxT1_z_lds4(uint32_t addr,uint4&v){
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr));
}
DEV void cxT1_z_sts4(uint32_t addr,const uint4&v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"::"r"(addr),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
DEV int cxT1_z_acq(const int*p){
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");
return v;
}
DEV int cxT1_z_ldcg_s32(const int*p){
int v;
asm volatile("ld.global.cg.b32 %0, [%1];":"=r"(v):"l"(p));
return v;
}
DEV float cxT1_z_ldcg_f32(const float*p){
float v;
asm volatile("ld.global.cg.f32 %0, [%1];":"=f"(v):"l"(p));
return v;
}
DEV void cxT1_z_release_add(int*p){
asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], 1;\n"::"l"(p):"memory");
}
DEV void cxT1_z_mbar_init(uint32_t a,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(n):"memory");
}
DEV void cxT1_z_mbar_expect(uint32_t a,uint32_t bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");
}
DEV void cxT1_z_mbar_arrive(uint32_t a){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(a):"memory");
}
DEV void cxT1_z_bulk(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");
}
DEV void cxT1_z_mbar_wait(uint32_t a,uint32_t parity){
uint32_t done;
do{
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
:"=r"(done):"r"(a),"r"(parity):"memory");
}while(!done);
}
DEV void cxT1_z_named_bar(int id,int n){
asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");
}
DEV uint32_t cxT1_z_bmul2(uint32_t a,uint32_t b){
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));
return d;
}
DEV uint32_t cxT1_z_prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(sel));
return d;
}
DEV uint32_t cxT1_z_mul_lo(uint32_t a,uint32_t s){
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
:"=r"(d):"r"(a),"r"(s));
return d;
}
DEV uint32_t cxT1_z_mul_hi(uint32_t a,uint32_t s){
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
:"=r"(d):"r"(a),"r"(s));
return d;
}
template<bool NORM>
DEV void cxT1_z_scales(uint32_t sw,const cxT1_z_mul&K,uint32_t&SA,uint32_t&SB){
if constexpr(NORM){
SA=cxT1_z_prmt(sw,0u,0x4240u)*K.m16+0x77807780u;
SB=cxT1_z_prmt(sw,0u,0x4341u)*K.m16+0x77807780u;
}else{
uint32_t h01,h23;
asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }":"=r"(h01):"r"(sw&0xffffu));
asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }":"=r"(h23):"r"(sw>>16));
const __half2 p=*reinterpret_cast<const __half2*>(&h01);
const __half2 q=*reinterpret_cast<const __half2*>(&h23);
const float k=6.646139978924579e+35f;
const float f0=__low2float(p)*k,f1=__high2float(p)*k;
const float f2=__low2float(q)*k,f3=__high2float(q)*k;
__nv_bfloat162 A=__floats2bfloat162_rn(f0,f2),B=__floats2bfloat162_rn(f1,f3);
SA=*reinterpret_cast<uint32_t*>(&A);
SB=*reinterpret_cast<uint32_t*>(&B);
}
}
DEV void cxT1_z_dqr(uint32_t w,const cxT1_z_mul&K,uint32_t(&a)[4]){
a[0]=w&0x81C081C0u;
a[1]=(w&0x10381038u)*K.m8;
a[2]=(w&0x02070207u)*K.m64;
a[3]=(((w>>7)&0x00D800D8u)*K.m821)&0x81C081C0u;
}
template<int H>
DEV void cxT1_z_dq(uint32_t w,uint32_t SA,uint32_t SB,const cxT1_z_mul&K,uint32_t(&a)[4]){
uint32_t r[4];
cxT1_z_dqr(w,K,r);
if(H==0){
a[0]=cxT1_z_mul_lo(r[0],SA);a[1]=cxT1_z_mul_lo(r[1],SB);a[2]=cxT1_z_mul_lo(r[2],SA);a[3]=cxT1_z_mul_lo(r[3],SB);
}else{
a[0]=cxT1_z_mul_hi(r[0],SA);a[1]=cxT1_z_mul_hi(r[1],SB);a[2]=cxT1_z_mul_hi(r[2],SA);a[3]=cxT1_z_mul_hi(r[3],SB);
}
}
DEV void cxT1_z_mma(float(&c)[4],const uint32_t(&a)[4],uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
DEV void cxT1_z_mma0(float(&d)[4],const uint32_t(&a)[4],uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
:"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),
"f"(0.f),"f"(0.f),"f"(0.f),"f"(0.f));
}
DEV uint32_t cxT1_z_ldg_u32(const void*p){
uint32_t v;
asm volatile("ld.global.nc.b32 %0, [%1];":"=r"(v):"l"(p));
return v;
}
DEV uint32_t cxT1_z_ldg_u16(const void*p){
unsigned short v;
asm volatile("ld.global.nc.b16 %0, [%1];":"=h"(v):"l"(p));
return(uint32_t)v;
}
DEV uint32_t cxT1_z_late(uint32_t x){
uint32_t d;
asm volatile("mov.b32 %0, %1;":"=r"(d):"r"(x));
return d;
}
DEV uint32_t cxT1_z_u4c(const uint4&v,int i){
return i==0?v.x:i==1?v.y:i==2?v.z:v.w;
}

template<bool NORM,bool POST>
__global__ void __launch_bounds__(544,1)
cxT1_t1z_kernel(const uint8_t*__restrict__ W1,const uint8_t*__restrict__ S1,const float*__restrict__ gs1,
const uint8_t*__restrict__ W2,const uint8_t*__restrict__ S2,const float*__restrict__ gs2,
const __nv_bfloat16*__restrict__ pnw,
const __nv_bfloat16*x,const int*gids,const float*tw,int id_start,int w_start,int count,
__nv_bfloat16*inter,__nv_bfloat16*ybuf,float*ssacc,int*ctr,__nv_bfloat16*out,
cxT1_z_mul K,int trig,int pdl){
extern __shared__ __align__(1024)uint8_t cxT1_z_smem[];
__shared__ __align__(8)uint64_t s_bar[25];
__shared__ __align__(16)uint4 s_zero[2];
__shared__ int s_e[8];
__shared__ float s_tw[8];
__shared__ int s_nact;
__shared__ volatile int s_uid[2];
__shared__ volatile int s_fin;
if(trig==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const uint32_t sb=(uint32_t)__cvta_generic_to_shared(cxT1_z_smem);
const uint32_t bar0=(uint32_t)__cvta_generic_to_shared(&s_bar[0]);
int u_first=CXZ_SENT;
int u_pref=CXZ_SENT;
int u_st2=0;
if(pdl)asm volatile("griddepcontrol.wait;":::"memory");
uint4 xv=make_uint4(0u,0u,0u,0u);
if(tid<512)xv=__ldcg(reinterpret_cast<const uint4*>(x)+tid);

if(warp==16){
int graw=0;
float twv=0.f;
if(lane<8){
graw=cxT1_z_ldcg_s32(gids+lane);
twv=cxT1_z_ldcg_f32(tw+lane);
}
const int bx=(int)blockIdx.x;
const int u2=bx+(int)gridDim.x;
const size_t eb=(size_t)w_start*256;
const uint8_t*w0p=W1+(eb+(size_t)(bx&255))*65536;
const uint8_t*s0p=S1+(eb+(size_t)(bx&255))*8192;
const uint8_t*w2p=W1+(eb+(size_t)(u2&255))*65536;
const uint8_t*s2p=S1+(eb+(size_t)(u2&255))*8192;
if(lane==0){
s_fin=0;
for(int i=0;i<4;++i)cxT1_z_mbar_init(bar0+8u*i,1);
for(int i=0;i<4;++i)cxT1_z_mbar_init(bar0+8u*(4+i),8);
for(int i=0;i<16;++i)cxT1_z_mbar_init(bar0+8u*(8+i),1);
cxT1_z_mbar_init(bar0+8u*CXZ_BX,1);
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
asm volatile("fence.proxy.async.shared::cta;":::"memory");
}
const int g=lane<8?graw-id_start:-1;
const bool v=lane<8&&g>=0&&g<count;
const unsigned bal=__ballot_sync(0xffffffffu,v);
const int nact_l=__popc(bal);
const int f0=__ffs(bal)-1;
const int f1=__ffs(bal&(bal-1u))-1;
const int g0=__shfl_sync(0xffffffffu,g,f0&31);
const int g1s=__shfl_sync(0xffffffffu,g,f1&31);
const int uf=nact_l>0?bx:CXZ_SENT;
const int n1l=nact_l*256;
const int nul=nact_l*384;
const int sst=min(2*(int)gridDim.x,n1l);
const bool st2=uf<n1l&&u2<sst;
const int g2s=(u2>>8)?g1s:g0;
if(lane==0){
u_first=uf;
if(uf<n1l){
s_uid[0]=uf;
const uint8_t*wsrc=w0p+((size_t)g0<<24);
const uint8_t*ssrc=s0p+((size_t)g0<<21);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
for(int h=0;h<2;++h){
const uint32_t fb=bar0+8u*h;
const uint32_t dst=sb+h*CXZ_STG;
cxT1_z_mbar_expect(fb,CXZ_STG);
cxT1_z_bulk(dst,wsrc+h*32768,32768,fb);
cxT1_z_bulk(dst+32768,ssrc+h*4096,4096,fb);
}
if(st2){
s_uid[1]=u2;
const uint8_t*wsrc2=w2p+((size_t)g2s<<24);
const uint8_t*ssrc2=s2p+((size_t)g2s<<21);
#pragma unroll
for(int h=0;h<2;++h){
const uint32_t fb=bar0+8u*(2+h);
const uint32_t dst=sb+(2+h)*CXZ_STG;
cxT1_z_mbar_expect(fb,CXZ_STG);
cxT1_z_bulk(dst,wsrc2+h*32768,32768,fb);
cxT1_z_bulk(dst+32768,ssrc2+h*4096,4096,fb);
}
u_pref=u2;
u_st2=1;
}else{
u_pref=atomicAdd(ctr,1)+sst;
}
}else{
s_uid[0]=(uf<nul)?uf:CXZ_SENT;
}
s_nact=nact_l;
}
if(v){
const int i=__popc(bal&((1u<<lane)-1u));
s_e[i]=w_start+g;
s_tw[i]=twv;
}
__syncwarp();
}
if(tid<2)s_zero[tid]=make_uint4(0u,0u,0u,0u);
__syncthreads();
const int nact=s_nact;
const int n1=nact*256;
const int nu=n1+nact*128;

if(warp==16){
if(lane==0){
uint32_t loaded=0;
int nsent=0;
const bool pre=u_first<n1;
const int sst=min(2*(int)gridDim.x,n1);
for(int j=0;;++j){
const int grp=j&1,k=j>>1,s0=grp*2;
const uint32_t ep=(uint32_t)((k-1)&1);
int raw=CXZ_SENT;
if(nsent==0){
if(j==0)raw=u_first;
else if(j==1&&pre)raw=u_pref;
else{
if(k>=1)cxT1_z_mbar_wait(bar0+8u*s0,ep);
raw=atomicAdd(ctr,1)+sst;
}
}
int u=CXZ_SENT;
if(nsent==0){
u=raw;
if(raw>=nu){
u=CXZ_SENT;
if(raw==nu)s_fin=1;
if(raw==nu+(int)gridDim.x-1){
__threadfence();
atomicExch(ctr,0);
__threadfence();
}
}
}
const bool st2j=(j==1)&&(u_st2!=0);
const bool issue=(u<nu)&&!(j==0&&pre)&&!st2j;
bool g2=false,need_i=false;
int a=0,item=0,pv=0;
if(issue){
g2=u>=n1;
const int vv=g2?u-n1:u;
a=g2?(vv>>7):(vv>>8);
item=g2?(vv&127):(vv&255);
need_i=g2&&!((loaded>>a)&1u);
if(need_i)pv=cxT1_z_acq(ctr+1+2*a);
}
if(k>=1)cxT1_z_mbar_wait(bar0+8u*(4+s0),ep);
if(j!=0&&!st2j)s_uid[grp]=u;
if(u<nu){
if(issue){
const int e=s_e[a];
const size_t ib=g2?(size_t)(e*128+item):(size_t)(e*256+item);
const uint8_t*wsrc=(g2?W2:W1)+ib*65536;
const uint8_t*ssrc=(g2?S2:S1)+ib*8192;
for(int h=0;h<2;++h){
if(h==1&&k>=1)cxT1_z_mbar_wait(bar0+8u*(5+s0),ep);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
const uint32_t fb=bar0+8u*(s0+h);
const uint32_t dst=sb+(s0+h)*CXZ_STG;
cxT1_z_mbar_expect(fb,CXZ_STG);
cxT1_z_bulk(dst,wsrc+h*32768,32768,fb);
cxT1_z_bulk(dst+32768,ssrc+h*4096,4096,fb);
if(need_i){
while(pv<128){__nanosleep(32);pv=cxT1_z_acq(ctr+1+2*a+h);}
asm volatile("fence.proxy.async.global;":::"memory");
const uint32_t ibr=bar0+8u*(8+2*a+h);
cxT1_z_mbar_expect(ibr,4096);
cxT1_z_bulk(sb+CXZ_IOFF+a*8192+h*4096,inter+(size_t)a*4096+h*2048,4096,ibr);
if(h==0)pv=cxT1_z_acq(ctr+1+2*a+1);
}
}
if(need_i)loaded|=1u<<a;
}
}else{
cxT1_z_mbar_arrive(bar0+8u*s0);
if(k>=1)cxT1_z_mbar_wait(bar0+8u*(5+s0),ep);
cxT1_z_mbar_arrive(bar0+8u*(s0+1));
}
if(u==CXZ_SENT){
if(++nsent==2)break;
}
}
}
__syncwarp();
}else{
{
uint4 xs=xv;
if constexpr(POST){
const uint32_t k32=0x4F804F80u;
xs.x=cxT1_z_bmul2(xs.x,k32);xs.y=cxT1_z_bmul2(xs.y,k32);
xs.z=cxT1_z_bmul2(xs.z,k32);xs.w=cxT1_z_bmul2(xs.w,k32);
}
cxT1_z_sts4(sb+CXZ_XOFF+tid*16,xs);
cxT1_z_named_bar(3,512);
}
const int grp=warp>>3,w=warp&7;
const int r=lane>>2,q=lane&3;
float2*s_red=reinterpret_cast<float2*>(cxT1_z_smem+CXZ_ROFF);
const bool keep=(r==2*q);
const uint32_t zaddr=(uint32_t)__cvta_generic_to_shared(&s_zero[0]);
uint32_t imask=0;
int buf=0;
const int s0=grp*2;
for(int k=0;;++k){
const uint32_t par=(uint32_t)(k&1);
cxT1_z_mbar_wait(bar0+8u*s0,par);
const int u=s_uid[grp];
if(u>=nu)break;
const bool g2=u>=n1;
const int v=g2?u-n1:u;
const int a=g2?(v>>7):(v>>8);
const int item=g2?(v&127):(v&255);
const int e=s_e[a];
uint32_t esc_raw=0u,epw0_raw=0u,epw8_raw=0u;
if(w==(k&7)){
esc_raw=cxT1_z_ldg_u32(g2?(const void*)(gs2+e):(const void*)(gs1+e));
if(g2&&lane<16){
const int prow=32*item+16*((lane>>3)&1)+(lane&7);
epw0_raw=cxT1_z_ldg_u16(pnw+prow);
epw8_raw=cxT1_z_ldg_u16(pnw+prow+8);
}
}
const uint32_t bbase=g2?(sb+CXZ_IOFF+a*8192):(sb+CXZ_XOFF);
if constexpr(POST){
float pacc[2][2];
pacc[0][0]=pacc[0][1]=pacc[1][0]=pacc[1][1]=0.f;
const uint32_t bl=keep?(bbase+q*32):zaddr;
const uint32_t bst=keep?128u:0u;
#pragma unroll
for(int h=0;h<2;++h){
const int st=s0+h;
if(h==1)cxT1_z_mbar_wait(bar0+8u*st,par);
if(g2){
const int ibb=2*a+h;
if(!((imask>>ibb)&1u)){cxT1_z_mbar_wait(bar0+8u*(8+ibb),0);imask|=1u<<ibb;}
}
const uint32_t stb=sb+st*CXZ_STG;
const uint32_t cb=stb+(uint32_t)(((w>>1)*8+(w&1)*4)*1024)+lane*16;
uint4 sr;
cxT1_z_lds4(stb+32768+(w>>1)*1024+lane*32+(w&1)*16,sr);
const int kg0=(4*h+(w>>1))*8+(w&1)*4;
#pragma unroll
for(int gg=0;gg<4;++gg){
uint4 c0,c1;
cxT1_z_lds4(cb+gg*1024,c0);
cxT1_z_lds4(cb+gg*1024+512,c1);
uint32_t SA,SB;
cxT1_z_scales<NORM>(cxT1_z_u4c(sr,gg),K,SA,SB);
const float fa0=__uint_as_float(SA<<16),fa1=__uint_as_float(SA&0xFFFF0000u);
const float fb0=__uint_as_float(SB<<16),fb1=__uint_as_float(SB&0xFFFF0000u);
uint4 bA,bB;
const uint32_t ba=bl+(uint32_t)(kg0+gg)*bst;
cxT1_z_lds4(ba,bA);
cxT1_z_lds4(ba+16,bB);
float d0[4],d1[4];
#pragma unroll
for(int s=0;s<4;++s){
const uint32_t bb0=s==0?bA.x:s==1?bA.z:s==2?bB.x:bB.z;
const uint32_t bb1=s==0?bA.y:s==1?bA.w:s==2?bB.y:bB.w;
uint32_t a0[4],a1[4];
cxT1_z_dqr(cxT1_z_u4c(c0,s),K,a0);
cxT1_z_dqr(cxT1_z_u4c(c1,s),K,a1);
if(s==0){
cxT1_z_mma0(d0,a0,bb0,bb1);
cxT1_z_mma0(d1,a1,bb0,bb1);
}else{
cxT1_z_mma(d0,a0,bb0,bb1);
cxT1_z_mma(d1,a1,bb0,bb1);
}
}
pacc[0][0]=fmaf(d0[0],fa0,pacc[0][0]);
pacc[0][1]=fmaf(d0[2],fb0,pacc[0][1]);
pacc[1][0]=fmaf(d1[0],fa1,pacc[1][0]);
pacc[1][1]=fmaf(d1[2],fb1,pacc[1][1]);
}
__syncwarp();
if(lane==0)cxT1_z_mbar_arrive(bar0+8u*(4+st));
}
#pragma unroll
for(int b=0;b<2;++b)
#pragma unroll
for(int i=0;i<2;++i){
pacc[b][i]+=__shfl_xor_sync(0xffffffffu,pacc[b][i],1);
pacc[b][i]+=__shfl_xor_sync(0xffffffffu,pacc[b][i],2);
}
if(q==0){
#pragma unroll
for(int b=0;b<2;++b)
s_red[((grp*2+buf)*8+w)*16+b*8+r]=make_float2(pacc[b][0],pacc[b][1]);
}
}else{
float acc[2][2][4];
#pragma unroll
for(int p=0;p<2;++p)
#pragma unroll
for(int b=0;b<2;++b)
#pragma unroll
for(int i=0;i<4;++i)acc[p][b][i]=0.f;
#pragma unroll
for(int h=0;h<2;++h){
const int st=s0+h;
if(h==1)cxT1_z_mbar_wait(bar0+8u*st,par);
if(g2){
const int ibb=2*a+h;
if(!((imask>>ibb)&1u)){cxT1_z_mbar_wait(bar0+8u*(8+ibb),0);imask|=1u<<ibb;}
}
const uint32_t stb=sb+st*CXZ_STG;
const uint32_t cb=stb+(uint32_t)(((w>>1)*8+(w&1)*4)*1024)+lane*16;
uint4 sr;
cxT1_z_lds4(stb+32768+(w>>1)*1024+lane*32+(w&1)*16,sr);
const int kg0=(4*h+(w>>1))*8+(w&1)*4;
#pragma unroll
for(int gg=0;gg<4;++gg){
uint4 c0,c1;
cxT1_z_lds4(cb+gg*1024,c0);
cxT1_z_lds4(cb+gg*1024+512,c1);
uint32_t SA,SB;
cxT1_z_scales<NORM>(cxT1_z_u4c(sr,gg),K,SA,SB);
uint4 bA,bB;
const uint32_t ba=bbase+q*32+(kg0+gg)*128;
cxT1_z_lds4(ba,bA);
cxT1_z_lds4(ba+16,bB);
#pragma unroll
for(int s=0;s<4;++s){
const uint32_t bb0=s==0?bA.x:s==1?bA.z:s==2?bB.x:bB.z;
const uint32_t bb1=s==0?bA.y:s==1?bA.w:s==2?bB.y:bB.w;
uint32_t a0[4],a1[4];
cxT1_z_dq<0>(cxT1_z_u4c(c0,s),SA,SB,K,a0);
cxT1_z_dq<1>(cxT1_z_u4c(c1,s),SA,SB,K,a1);
cxT1_z_mma(acc[s&1][0],a0,bb0,bb1);
cxT1_z_mma(acc[s&1][1],a1,bb0,bb1);
}
}
__syncwarp();
if(lane==0)cxT1_z_mbar_arrive(bar0+8u*(4+st));
}
if(q==0){
#pragma unroll
for(int b=0;b<2;++b)
s_red[((grp*2+buf)*8+w)*16+b*8+r]=
make_float2(acc[0][b][0]+acc[1][b][0],acc[0][b][2]+acc[1][b][2]);
}
}
cxT1_z_named_bar(1+grp,256);
if(w==(k&7)){
const int idx=lane&15,hf=lane>>4;
float2 t2=make_float2(0.f,0.f);
#pragma unroll
for(int ww=0;ww<4;++ww){
const float2 tt=s_red[((grp*2+buf)*8+hf*4+ww)*16+idx];
t2.x+=tt.x;t2.y+=tt.y;
}
t2.x+=__shfl_xor_sync(0xffffffffu,t2.x,16);
t2.y+=__shfl_xor_sync(0xffffffffu,t2.y,16);
const int b=(lane>>3)&1,rr=lane&7;
const float kf=POST?2.98023223876953125e-08f:128.0f;
if(!g2){
const float sc=__uint_as_float(cxT1_z_late(esc_raw))*kf;
const int row=16*item+8*b+rr;
const float g0=t2.x*sc,u0=t2.y*sc;
const float o0=g0/(1.f+__expf(-g0))*u0;
__nv_bfloat16 hb=__float2bfloat16_rn(o0);
if constexpr(POST)hb=__float2bfloat16_rn(__bfloat162float(hb)*4294967296.0f);
if(lane<16)inter[(size_t)a*4096+row]=hb;
asm volatile("fence.proxy.async.global;":::"memory");
__syncwarp();
if(lane==0)cxT1_z_release_add(ctr+1+2*a+(item>>7));
}else{
const float sc=__uint_as_float(cxT1_z_late(esc_raw))*kf;
const uint32_t pw0=cxT1_z_late(epw0_raw),pw8=cxT1_z_late(epw8_raw);
const int row=32*item+16*b+rr;
float p0=0.f;
if(lane<16){
const float w0=1.f+__uint_as_float(pw0<<16);
const float w8=1.f+__uint_as_float(pw8<<16);
const float z0=t2.x*sc*w0,z2=t2.y*sc*w8;
__nv_bfloat16*yp=ybuf+(size_t)a*4096;
yp[row]=__float2bfloat16_rn(z0);
yp[row+8]=__float2bfloat16_rn(z2);
p0=z0*z0+z2*z2;
}
#pragma unroll
for(int o=1;o<16;o<<=1)p0+=__shfl_xor_sync(0xffffffffu,p0,o);
__syncwarp();
if(lane==0)atomicAdd(ssacc+a,p0);
__syncwarp();
if(lane==0){
asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], 1;\n"
:: "l"(ctr + CXZ_CG2 + a) : "memory");
}
}
}
buf^=1;
}
}
__syncthreads();
if(s_fin){
__threadfence();
if (tid < 512) {
const int col=tid*8;
float acc[8];
#pragma unroll
for(int i=0;i<8;++i)acc[i]=0.f;
for (int a = 0; a < nact; ++a) {
if (lane == 0) {
while (cxT1_z_acq(ctr + CXZ_CG2 + a) < 128) __nanosleep(16);
}
__syncwarp();
const uint4 yv = __ldcg(reinterpret_cast<const uint4*>(ybuf + (size_t)a * 4096 + col));
const float ss = __ldcg(ssacc + a);
const float c = s_tw[a] * rsqrtf(ss * (1.f / 4096.f) + 1e-8f);
const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&yv);
#pragma unroll
for(int i=0;i<4;++i){
const float2 f=__bfloat1622float2(pv[i]);
acc[2*i]+=c*f.x;
acc[2*i+1]+=c*f.y;
}
}
__nv_bfloat162 b0=__floats2bfloat162_rn(acc[0],acc[1]);
__nv_bfloat162 b1=__floats2bfloat162_rn(acc[2],acc[3]);
__nv_bfloat162 b2=__floats2bfloat162_rn(acc[4],acc[5]);
__nv_bfloat162 b3=__floats2bfloat162_rn(acc[6],acc[7]);
uint4 o;
o.x=*reinterpret_cast<uint32_t*>(&b0);
o.y=*reinterpret_cast<uint32_t*>(&b1);
o.z=*reinterpret_cast<uint32_t*>(&b2);
o.w=*reinterpret_cast<uint32_t*>(&b3);
*reinterpret_cast<uint4*>(out+col)=o;
}
__syncthreads();
if (warp == 16) {
if (lane < 8) ssacc[lane] = 0.f;
else if (lane < 24) ctr[lane - 7] = 0;
else ctr[CXZ_CG2 + (lane - 24)] = 0;
}
}else if(nact==0&&blockIdx.x==0){
if(tid<512)*reinterpret_cast<uint4*>(out+tid*8)=make_uint4(0u,0u,0u,0u);
}
__syncthreads();
if(trig==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");
}

static int cxT1_t1z_grid=0;
static int cxT1_t1z_coop=0;
static int cxT1_t1z_devcoop=0;
static int cxT1_t1z_occ=0;

static void cxT1_t1z_init(){
if(cxT1_t1z_grid!=0)return;
cudaFuncSetAttribute(cxT1_t1z_kernel<true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,CXZ_SMEM);
cudaFuncSetAttribute(cxT1_t1z_kernel<true,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,CXZ_SMEM);
cudaFuncSetAttribute(cxT1_t1z_kernel<false,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,CXZ_SMEM);
cudaFuncSetAttribute(cxT1_t1z_kernel<false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,CXZ_SMEM);
int dev;cudaGetDevice(&dev);
int sms=132;
cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
int dc=0;
if(cudaDeviceGetAttribute(&dc,cudaDevAttrCooperativeLaunch,dev)!=cudaSuccess)dc=0;
int occ=1<<20;
int nb=0;
if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,cxT1_t1z_kernel<true,true>,544,CXZ_SMEM)!=cudaSuccess)nb=0;
occ=nb<occ?nb:occ;
if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,cxT1_t1z_kernel<true,false>,544,CXZ_SMEM)!=cudaSuccess)nb=0;
occ=nb<occ?nb:occ;
if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,cxT1_t1z_kernel<false,true>,544,CXZ_SMEM)!=cudaSuccess)nb=0;
occ=nb<occ?nb:occ;
if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb,cxT1_t1z_kernel<false,false>,544,CXZ_SMEM)!=cudaSuccess)nb=0;
occ=nb<occ?nb:occ;
cudaGetLastError();
cxT1_t1z_devcoop=dc;
cxT1_t1z_occ=occ;
cxT1_t1z_coop=(dc!=0&&sms>=1&&sms<=256&&(int64_t)occ*sms>=(int64_t)sms)?1:0;
cxT1_t1z_grid=sms;
}

int64_t cxT1_t1z_coop_info(int64_t what){
cxT1_t1z_init();
if(what==1)return(int64_t)cxT1_t1z_grid;
if(what==2)return(int64_t)cxT1_t1z_devcoop;
if(what==3)return(int64_t)cxT1_t1z_occ;
return(int64_t)cxT1_t1z_coop;
}

void cxT1_t1z_run(torch::Tensor x,torch::Tensor gids,torch::Tensor tw,
torch::Tensor w1,torch::Tensor s1,torch::Tensor g1,
torch::Tensor w2,torch::Tensor s2,torch::Tensor g2,torch::Tensor pnw,
torch::Tensor inter,torch::Tensor ybuf,torch::Tensor ssacc,torch::Tensor ctr,
torch::Tensor out,int64_t id_start,int64_t w_start,int64_t count,int64_t norm,int64_t post,
int64_t m8,int64_t m16,int64_t m64,int64_t m821,int64_t trig,int64_t pdl){
TORCH_CHECK(x.size(0) == 1, "cxT1_t1z path needs T == 1");
cxT1_t1z_init();
TORCH_CHECK(cxT1_t1z_coop == 1, "cxT1_t1z: the full grid cannot be launched cooperatively on this device");
cxT1_z_mul K;
K.m8=(uint32_t)m8;K.m16=(uint32_t)m16;K.m64=(uint32_t)m64;K.m821=(uint32_t)m821;
auto stream=at::cuda::getCurrentCUDAStream();
auto kern=norm?(post?cxT1_t1z_kernel<true,true>:cxT1_t1z_kernel<true,false>)
:(post?cxT1_t1z_kernel<false,true>:cxT1_t1z_kernel<false,false>);
cudaLaunchConfig_t lc={};
lc.gridDim=dim3((unsigned)cxT1_t1z_grid,1,1);
lc.blockDim=dim3(544,1,1);
lc.dynamicSmemBytes=CXZ_SMEM;
lc.stream=stream;
cudaLaunchAttribute la[2];
la[0].id=cudaLaunchAttributeCooperative;
la[0].val.cooperative=1;
la[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
la[1].val.programmaticStreamSerializationAllowed=1;
lc.attrs=la;
lc.numAttrs=pdl?2:1;
const cudaError_t le=cudaLaunchKernelEx(&lc,kern,
(const uint8_t*)w1.data_ptr(),(const uint8_t*)s1.data_ptr(),(const float*)g1.data_ptr(),
(const uint8_t*)w2.data_ptr(),(const uint8_t*)s2.data_ptr(),(const float*)g2.data_ptr(),
(const __nv_bfloat16*)pnw.data_ptr(),
(const __nv_bfloat16*)x.data_ptr(),(const int*)gids.data_ptr(),(const float*)tw.data_ptr(),
(int)id_start,(int)w_start,(int)count,
(__nv_bfloat16*)inter.data_ptr(),(__nv_bfloat16*)ybuf.data_ptr(),(float*)ssacc.data_ptr(),
(int*)ctr.data_ptr(),(__nv_bfloat16*)out.data_ptr(),K,(int)trig,pdl?1:0);
TORCH_CHECK(le == cudaSuccess, "cxT1_t1z cooperative launch failed: ", cudaGetErrorString(le));
}
"""
cxT1_t1z_CPP__T1=r"""
void cxT1_t1z_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
                torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
                torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
                torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ssacc, torch::Tensor ctr,
                torch::Tensor out, int64_t id_start, int64_t w_start, int64_t count, int64_t norm, int64_t post,
                int64_t m8, int64_t m16, int64_t m64, int64_t m821, int64_t trig, int64_t pdl);
int64_t cxT1_t1z_coop_info(int64_t what);
"""
cxT1_t1z_HOLD__T1=[None]
def cxT1_t1z_ext__T1():
 if cxT1_t1z_HOLD__T1[0]is None:
  from torch.utils.cpp_extension import load_inline
  cxT1_t1z_HOLD__T1[0]=load_inline(name="cxT1_t1z_rtpipe_s7c1_hafb0ce0d",cpp_sources=cxT1_t1z_CPP__T1,cuda_sources=cxT1_t1z_SRC__T1,functions=["cxT1_t1z_run","cxT1_t1z_coop_info"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],verbose=False)
 return cxT1_t1z_HOLD__T1[0]
def cxT1_t1z_trig_mode__T1():
 o=globals().get("IID_OPT_SMALL",{})
 a=o.get("T1_trigger_at","end")
 if a not in("end","start"):
  raise ValueError("IID_OPT_SMALL['T1_trigger_at'] must be 'end' or 'start', got %r"%(a,))
 if not bool(o.get("T1_trigger",False)):
  if a=="start":
   raise ValueError("IID_OPT_SMALL['T1_trigger_at'] = 'start' positions the trigger that T1_trigger=True enables; set T1_trigger=True or use 'end'")
  return 0
 return 2 if a=="start"else 1
def cxT1_t1z_pdl_mode__T1():
 v=globals().get("IID_OPT_SMALL",{}).get("T1_pdl",False)
 if not isinstance(v,bool):
  raise ValueError("IID_OPT_SMALL['T1_pdl'] must be True or False, got %r"%(v,))
 return 1 if v else 0
def cxT1_t1z_go__T1(x,ids,tw,state,id_start,w_start,count,post=None):
 t=cxT1_t1z_torch__T1
 if ids.dtype!=t.int32:
  ids=ids.to(t.int32)
 if tw.dtype!=t.float32:
  tw=tw.float()
 ms=state["ms"]
 C=state["cxT1_t1z"]
 a=x.device
 b=t.empty((8,4096),dtype=t.bfloat16,device=a)
 ybuf=t.empty((8,4096),dtype=t.bfloat16,device=a)
 out=t.empty((1,4096),dtype=t.bfloat16,device=a)
 e=cxT1_t1z_trig_mode__T1()
 pdl=cxT1_t1z_pdl_mode__T1()
 h=C["post"]if post is None else int(post)
 cxT1_t1z_ext__T1().cxT1_t1z_run(x.contiguous(),ids.contiguous(),tw.contiguous(),ms["w1"],ms["s1"],ms["g1"],ms["w2"],ms["s2"],ms["g2"],ms["pnw"],b,ybuf,C["ssacc"],C["ctr"],out,int(id_start),int(w_start),int(count),int(C["norm"]),int(h),8,16,64,0x821,e,pdl)
 return out
def cxT1_t1z_prepare_selftest__T1(state):
 t=cxT1_t1z_torch__T1
 c=state["ms"]["w1"].device
 try:
  g=t.Generator(device=c)
  g.manual_seed(20240607)
  j=([3,40,17,100,3,200,250,60],[7,31,0,99,120,7,64,33])
  for m in j:
   x=t.randn((1,4096),device=c,generator=g).to(t.bfloat16)
   h=t.tensor([m],dtype=t.int32,device=c)
   e=t.rand((1,8),device=c,generator=g)+0.05
   e=(e/e.sum()).float()
   a=cxT1_t1z_go__T1(x,h,e,state,0,0,32,post=0).float()
   b=cxT1_t1z_go__T1(x,h,e,state,0,0,32,post=1).float()
   A=cxT1_t1z_go__T1(x,h,e,state,0,0,32,post=1).float()
   t.cuda.synchronize()
   if not bool(t.isfinite(b).all())or not bool(t.isfinite(a).all()):
    return False
   u=float(a.norm())
   if u<=0.0:
    return False
   if not(float((a-b).norm())/u<5e-3):
    return False
   if not(float((A-b).norm())/u<1e-3):
    return False
  return True
 except Exception:
  return False
def cand_prepare_T1(weights,state):
 cxT1_t1z_trig_mode__T1()
 cxT1_t1z_pdl_mode__T1()
 if not state.get("large_ok",False):
  return state
 t=cxT1_t1z_torch__T1
 if "ms"not in state:
  prepare_experts_small(weights,state)
 a=weights["w13"].device
 if "large_ok"in state:
  norm=bool(state["large_ok"])
 else:
  norm=True
  for c in("w13_sf","w2_sf"):
   b=weights[c].view(t.uint8)
   if bool((((b&0x78)==0)|((b&0x7F)==0x7F)|(b>=0x80)).any()):
    norm=False
 state["cxT1_t1z"]={"ctr":t.zeros(64,dtype=t.int32,device=a),"ssacc":t.zeros(8,dtype=t.float32,device=a),"norm":int(norm),"post":0,}
 if int(cxT1_t1z_ext__T1().cxT1_t1z_coop_info(0))!=1:
  del state["cxT1_t1z"]
  return state
 t.cuda.synchronize()
 state["cxT1_t1z"]["post"]=1 if cxT1_t1z_prepare_selftest__T1(state)else 0
 state["cxT1_t1z"]["ctr"].zero_()
 state["cxT1_t1z"]["ssacc"].zero_()
 t.cuda.synchronize()
 return state
def cand_run_T1(data,state):
 if "cxT1_t1z"not in state or data["config"]["local_count"]!=32:
  return _ds_base_kernel_fn(data,state)
 t=cxT1_t1z_torch__T1
 cfg=data["config"]
 start,a=int(cfg["local_start"]),int(cfg["local_count"])
 x=data["hidden_states"]
 b=data["topk_ids"]
 e=data["topk_weights"]
 T=x.shape[0]
 if T==1:
  return cxT1_t1z_go__T1(x,b,e,state,start,start,a)
 c=[cxT1_t1z_go__T1(x[i:i+1],b[i:i+1],e[i:i+1],state,start,start,a)for i in range(T)]
 return t.cat(c,dim=0)
_ds_inner_prepare,_ds_inner_run=prepare_experts_small,experts_small
_DS_CFG={"local_start":0,"local_count":32,"d_hidden":4096,"d_expert":4096,"top_k":8}
def _ds_base_kernel_fn(data,state):
 return _ds_inner_run(data["hidden_states"],data["topk_weights"],data["topk_ids"],state)
IID_OPT_SMALL={'T1':False,'T1_trigger':False,'T1_trigger_at':'end','T1_pdl':False,'T8_trigger':False,'T8_trigger_at':'end','T8_fused_pdl':False,'T16_trigger':False,'T16_trigger_at':'end','T32_trigger':False,'T32_trigger_at':'end','T16_route':'t16r'}
def _ds_prebuild():
 import concurrent.futures,inspect
 b=[f for f in list(globals().values())if inspect.isfunction(f)and f.__module__==__name__ and 'load_inline'in f.__code__.co_names and all(p.default is not inspect.Parameter.empty or p.kind in(p.VAR_POSITIONAL,p.VAR_KEYWORD)for p in inspect.signature(f).parameters.values())]
 for e,h,a in():
  if IID_OPT_SMALL.get(e)==h and a in globals():
   b.append((lambda _g:lambda:_g(True))(globals()[a]))
 if len(b)>1:
  with concurrent.futures.ThreadPoolExecutor(len(b))as m:
   c=[m.submit(g)for g in b]
   concurrent.futures.wait(c)
  for g,j in zip(b,c):
   if j.exception()is not None:
    print('S1 prebuild of',g.__name__,'failed:',str(j.exception())[-3000:],flush=True)
def _ds_removed_flags():
 for a in('T8_pdl','T32_pdl','T16_trigger','T32_trigger'):
  if IID_OPT_SMALL.get(a):
   raise ValueError("IID_OPT_SMALL[%r] is not supported by this export (its kernels were removed or have no such variant); unset it"%(a,))
def prepare_experts_small(weights,state):
 _ds_removed_flags()
 _ds_prebuild()
 _ds_inner_prepare(weights,state)
 if "large"not in state and "large_ok"not in state:
  _large_pack_only(weights,state)
 if IID_OPT_SMALL.get('T1'):
  cand_prepare_T1(weights,state)
 cand_prepare_T8(weights,state)
 cand_prepare_T16(weights,state)
 cand_prepare_T32(weights,state)
 return state
def experts_small(x,topk_weights,local_ids,state):
 T=x.shape[0]
 if IID_OPT_SMALL.get('T8_pdl')or IID_OPT_SMALL.get('T32_pdl')or IID_OPT_SMALL.get('T16_trigger')or IID_OPT_SMALL.get('T32_trigger'):
  _ds_removed_flags()
 if 1<=T<=1 and "cxT1_t1z"in state:
  return cand_run_T1({"hidden_states":x,"topk_weights":topk_weights,"topk_ids":local_ids,"config":_DS_CFG},state)
 if 2<=T<=8 and "cxT8"in state:
  return cand_run_T8({"hidden_states":x,"topk_weights":topk_weights,"topk_ids":local_ids,"config":_DS_CFG},state)
 if 9<=T<=16:
  a=IID_OPT_SMALL.get("T16_route","t16r")
  if a=="small":
   return _ds_inner_run(x,topk_weights,local_ids,state)
  if a=="t16r":
   return cand_run_T16({"hidden_states":x,"topk_weights":topk_weights,"topk_ids":local_ids,"config":_DS_CFG},state)
  raise ValueError("IID_OPT_SMALL['T16_route'] must be 't16r' or 'small', got %r"%(a,))
 if 17<=T<=32 and "cxT32_t32x"in state:
  return cand_run_T32({"hidden_states":x,"topk_weights":topk_weights,"topk_ids":local_ids,"config":_DS_CFG},state)
 return _ds_inner_run(x,topk_weights,local_ids,state)
_dl_inner_prepare,_dl_inner_run=prepare_experts_large,experts_large
_DL_CFG={"local_start":0,"local_count":32,"d_hidden":4096,"d_expert":4096,"top_k":8}
def _dl_base_kernel_fn(data,state):
 return _dl_inner_run(data["hidden_states"],data["topk_weights"],data["topk_ids"],state)
def _dl_prebuild():
 import concurrent.futures,inspect
 a=[f for f in list(globals().values())if inspect.isfunction(f)and f.__module__==__name__ and 'load_inline'in f.__code__.co_names and all(p.default is not inspect.Parameter.empty or p.kind in(p.VAR_POSITIONAL,p.VAR_KEYWORD)for p in inspect.signature(f).parameters.values())]
 if len(a)>1:
  with concurrent.futures.ThreadPoolExecutor(len(a))as e:
   b=[e.submit(g)for g in a]
   concurrent.futures.wait(b)
  for g,c in zip(a,b):
   if c.exception()is not None:
    print('S1 prebuild of',g.__name__,'failed:',str(c.exception())[-3000:],flush=True)
def prepare_experts_large(weights,state):
 _dl_prebuild()
 if "large"not in state or "ext"not in state["large"]:
  _dl_inner_prepare(weights,state)
 cand_prepare_T128(weights,state)
 cand_prepare_T256(weights,state)
 return state
def experts_large(x,topk_weights,local_ids,state):
 T=x.shape[0]
 if 33<=T<=192 and "cxT128"in state:
  return cand_run_T128({"hidden_states":x,"topk_weights":topk_weights,"topk_ids":local_ids,"config":_DL_CFG},state)
 if 193<=T<=512 and "cxT256"in state:
  return cand_run_T256({"hidden_states":x,"topk_weights":topk_weights,"topk_ids":local_ids,"config":_DL_CFG},state)
 return _dl_inner_run(x,topk_weights,local_ids,state)
_IID_ROUTES={}
_IID_CUR=[None]
_IID_REC=None
_IID_STASH=[None,None]
_IID_FIN=[None]
_IID_BNDN=[None]
_IID_DATA=[None]
_IID_NOHOOK=[0]
_IID_ROUTE_ONLY={}
_iid_base_prepare=prepare
_iid_base_kernel_fn=kernel_fn
_iid_o_s1d_gemm=_s1d_gemm
_iid_o_gemm=_gemm
_iid_o_unpool_sliced=_s1d_unpool_sliced
_iid_o_boundary=_boundary
_iid_o_route2=_decode_route2
_iid_o_norm=_decode_expert_input_norm
def _iid_clone(x):
 if isinstance(x,torch.Tensor):
  return x.clone()
 if isinstance(x,(tuple,list)):
  return type(x)(_iid_clone(v)for v in x)
 return x
def _iid_snapshot(state):
 a={k:id(v)for k,v in state.items()}
 a.update({('dense',k):id(v)for k,v in state.get('dense',{}).items()})
 return a
def prepare(weights):
 a=_iid_base_prepare(weights)
 for h in('attn_boundary','ffn_boundary'):
  if hasattr(a.get(h),'_ensure_cached_weights'):
   a[h]._ensure_cached_weights(torch.bfloat16)
 for g in sorted(_IID_ROUTES):
  c=_iid_snapshot(a)
  _IID_ROUTES[g][0](weights,a)
  e=_iid_snapshot(a)
  b=[k for k,v in c.items()if e.get(k)!=v]
  if b:
   raise RuntimeError(f'IID {g}: cand_prepare replaced existing state entries {b[:5]}')
 torch.cuda.synchronize()
 return a
def kernel_fn(data,state):
 _IID_CUR[0]=state
 _IID_DATA[0]=data
 _IID_STASH[0]=_IID_STASH[1]=None
 _IID_FIN[0]=_IID_BNDN[0]=None
 try:
  return _iid_base_kernel_fn(data,state)
 finally:
  _IID_CUR[0]=_IID_DATA[0]=None
def _iid_route_base(pooled,bias,local_start,state):
 w,b,a=_iid_o_route2(pooled,bias,local_start)
 return _iid_o_norm(pooled,state),w,b,a
def _iid_dispatch(comp,args,state,base_fn):
 T=args[0].shape[0]
 if comp=='unpool'and _iid_wants('fin',T):
  b=torch.empty((T,HIDDEN),device=args[0].device,dtype=torch.bfloat16)
  _IID_FIN[0]=(b,args[0],base_fn)
  return b
 if comp=='bnd2'and _IID_FIN[0]is not None and args[0]is _IID_FIN[0][0]:
  c,x,unpool_base=_IID_FIN[0]
  _IID_FIN[0]=None
  return _iid_dispatch('fin',(x,args[1]),state,lambda x_,s_,st_:base_fn(unpool_base(x_,st_),s_,False,st_))
 if(comp=='bnd1'and _IID_DATA[0]is not None and _iid_wants('bndn',T)and(T<=SLICED_UNPOOL_MAX_TOKENS or '_iid_o_s2b_pool_route'in globals())):
  branch,stream,wr=args
  def bndn_base(b_,s_,ls_,st_):
   a,b,c=base_fn(b_,s_,wr,st_)
   return tuple(_iid_poolrt_base(a,c,ls_,st_))+(b,)
  out=_iid_dispatch('bndn',(branch,stream,_IID_DATA[0]['local_start']),state,bndn_base)
  b=torch.empty_like(branch)
  _IID_BNDN[0]=(b,tuple(out[:4]))
  return b,out[4],(torch.empty_like(stream)if wr else None)
 a=_IID_REC
 if a is not None:
  if a.get('comp')==comp and a.get('T')==T and 'args'not in a:
   a['args']=_iid_clone(args)
   a['base_fn']=base_fn
   out=base_fn(*args,state)
   a['out']=_iid_clone(out)
   return out
  return base_fn(*args,state)
 run=_IID_ROUTES.get((comp,T))
 if run is not None and _iid_route_ok(comp,T):
  return run[1](*args,state)
 return base_fn(*args,state)
def _s1d_gemm(x,w,max_tokens):
 st=_IID_CUR[0]
 if st is not None:
  dense=st['dense']
  if w is dense['qkv_gate']or w is dense['o']:
   return _iid_dispatch('qkv'if w is dense['qkv_gate']else 'o',(x,),st,lambda x_,state_:_iid_o_s1d_gemm(x_,w,max_tokens))
 return _iid_o_s1d_gemm(x,w,max_tokens)
def _gemm(x,w):
 st=_IID_CUR[0]
 if st is not None and w is st['dense']['unpooler']:
  return _iid_dispatch('unpool',(x,),st,lambda x_,state_:_iid_o_gemm(x_,w))
 return _iid_o_gemm(x,w)
def _s1d_unpool_sliced(expert_output,state):
 return _iid_dispatch('unpool',(expert_output,),state,_iid_o_unpool_sliced)
def _boundary(module,stream,branch,want_router):
 st=_IID_CUR[0]
 if _IID_NOHOOK[0]==0 and st is not None and(module is st['attn_boundary']or module is st['ffn_boundary']):
  return _iid_dispatch('bnd1'if module is st['attn_boundary']else 'bnd2',(branch,stream,want_router),st,lambda b_,s_,wr_,state_:_iid_o_boundary(module,s_,b_,wr_))
 return _iid_o_boundary(module,stream,branch,want_router)
def _decode_expert_input_norm(x,state):
 if _IID_STASH[0]is not None and x is _IID_STASH[0]:
  out=_IID_STASH[1]
  _IID_STASH[0]=_IID_STASH[1]=None
  return out
 return _iid_o_norm(x,state)
_IID_LAYER_COMP={'qkv_gate':'qkv','o':'o','unpooler':'unpool'}
def _iid_wants_any(comp,T):
 return(_iid_wants(comp,T)or(comp=='unpool'and _iid_wants('fin',T))or(comp=='bnd1'and _iid_wants('bndn',T))or(comp=='bnd2'and _IID_FIN[0]is not None))
def _iid_wants(comp,T):
 a=_IID_REC
 if a is not None:
  return a.get('comp')==comp and a.get('T')==T and 'args'not in a
 return(comp,T)in _IID_ROUTES and _iid_route_ok(comp,T)
def _iid_shape():
 d=_IID_DATA[0]
 c=(d or{}).get('config')or{}
 return('d'if c.get('q_len')==1 else 'v')+str(c.get('batch'))+('s'if c.get('window',0)>0 else 'f')
def _iid_route_ok(comp,T):
 a=_IID_ROUTE_ONLY.get((comp,T))
 return a is None or(_IID_DATA[0]is not None and _iid_shape()in a)
if 's2b_route'in globals():
 _iid_o_s2b_route=s2b_route
 def s2b_route(state,tokens,layer):
  r=_iid_o_s2b_route(state,tokens,layer)
  comp=_IID_LAYER_COMP.get(layer)
  if r is None or comp is None or not _iid_wants_any(comp,tokens):
   return r
  return lambda x:_iid_dispatch(comp,(x,),state,lambda x_,st_:r(x_))
if '_s2s_proj'in globals():
 _iid_o_s2s_proj=_s2s_proj
 def _iid_s2s_fallback(name,x,state):
  if name=='qkv_gate':
   return _iid_o_s1d_gemm(x,state['dense']['qkv_gate'],S1D_ROWS_QKV_MAX_TOKENS)
  if name=='o':
   return _iid_o_s1d_gemm(x,state['dense']['o'],S1D_ROWS_O_MAX_TOKENS)
  if x.shape[0]<=SLICED_UNPOOL_MAX_TOKENS:
   return _iid_o_unpool_sliced(x,state)
  return _iid_o_gemm(x,state['dense']['unpooler'])
 def _s2s_proj(name,x,state,fallback,*rest):
  comp=_IID_LAYER_COMP.get(name)
  if comp is None or not _iid_wants_any(comp,x.shape[0]):
   return _iid_o_s2s_proj(name,x,state,fallback,*rest)
  return _iid_dispatch(comp,(x,),state,lambda x_,st_:_iid_o_s2s_proj(name,x_,st_,lambda:_iid_s2s_fallback(name,x_,st_),*rest))
if '_s2g_boundary'in globals():
 _iid_o_s2g_boundary=_s2g_boundary
 def _iid_s2g_base(module,stream,branch,want_router,early):
  _IID_NOHOOK[0]+=1
  try:
   return _iid_o_s2g_boundary(module,stream,branch,want_router,early=early)
  finally:
   _IID_NOHOOK[0]-=1
 def _s2g_boundary(module,stream,branch,want_router,early=False):
  st=_IID_CUR[0]
  if st is not None and(module is st['attn_boundary']or module is st['ffn_boundary']):
   comp='bnd1'if module is st['attn_boundary']else 'bnd2'
   if _iid_wants_any(comp,branch.shape[0]):
    return _iid_dispatch(comp,(branch,stream,want_router),st,lambda b_,s_,wr_,state_:_iid_s2g_base(module,s_,b_,wr_,early))
  return _iid_s2g_base(module,stream,branch,want_router,early)
if '_s2g_route_norm'in globals():
 _iid_o_s2g_route_norm=_s2g_route_norm
 def _s2g_route_norm(pooled,state,local_start):
  if not _iid_wants('route',pooled.shape[0]):
   return _iid_o_s2g_route_norm(pooled,state,local_start)
  return _iid_dispatch('route',(pooled,state['router_bias'],local_start),state,lambda p_,b_,ls_,st_:_iid_o_s2g_route_norm(p_,st_,ls_))
if '_s2g_unpool'in globals():
 _iid_o_s2g_unpool=_s2g_unpool
 def _s2g_unpool(r,x):
  T=x.shape[0]
  if _iid_wants_any('unpool',T)or _iid_wants('bnd2',T)or _iid_wants('fin',T):
   return r(x)
  return _iid_o_s2g_unpool(r,x)
def _iid_poolrt_stacked(ffn_input,state,local_start):
 a=torch.mm(ffn_input,state['pool_router'].t(),out_dtype=torch.float32)
 if '_iid_o_s2g_route_norm'in globals():
  return _iid_o_s2g_route_norm(a,state,local_start)
 return _iid_route_base(a,state['router_bias'],local_start,state)
if 's2b_pool_route'in globals():
 _iid_o_s2b_pool_route=s2b_pool_route
 def _iid_poolrt_big_base(f,ri,ls,st):
  r=_iid_o_s2b_pool_route(f,{'local_start':ls},st)
  return r if r is not None else _iid_poolrt_stacked(f,st,ls)
 def s2b_pool_route(ffn_input,data,state):
  if _IID_BNDN[0]is not None and ffn_input is _IID_BNDN[0][0]:
   out,_IID_BNDN[0]=_IID_BNDN[0][1],None
   return out
  if not _iid_wants('poolrt',ffn_input.shape[0]):
   return _iid_o_s2b_pool_route(ffn_input,data,state)
  return _iid_dispatch('poolrt',(ffn_input,None,data['local_start']),state,_iid_poolrt_big_base)
_IID_SMALL_POOLRT='_s2s_pool_route'if '_s2s_pool_route'in globals()else '_s1d_pool_route'
_iid_o_small_poolrt=globals()[_IID_SMALL_POOLRT]
def _iid_small_poolrt(ffn_input,router_input,data,state):
 if _IID_BNDN[0]is not None and ffn_input is _IID_BNDN[0][0]:
  out,_IID_BNDN[0]=_IID_BNDN[0][1],None
  return out
 if not _iid_wants('poolrt',ffn_input.shape[0]):
  return _iid_o_small_poolrt(ffn_input,router_input,data,state)
 return _iid_dispatch('poolrt',(ffn_input,router_input,data['local_start']),state,lambda f_,ri_,ls_,st_:_iid_o_small_poolrt(f_,ri_,{'local_start':ls_},st_))
globals()[_IID_SMALL_POOLRT]=_iid_small_poolrt
def _iid_poolrt_base(ffn_input,router_input,local_start,state):
 if ffn_input.shape[0]<=SLICED_UNPOOL_MAX_TOKENS:
  return _iid_o_small_poolrt(ffn_input,router_input,{'local_start':local_start},state)
 if '_iid_poolrt_big_base'in globals():
  return _iid_poolrt_big_base(ffn_input,router_input,local_start,state)
 return _iid_poolrt_stacked(ffn_input,state,local_start)
import torch as cxunpool8h6eda9f_torch
from torch.utils.cpp_extension import load_inline as cxunpool8h6eda9f_load_inline
cxunpool8h6eda9f_cpp=r"""
#include <torch/extension.h>
void cxunpool8h6eda9f_unpool_launch(torch::Tensor x,torch::Tensor w,torch::Tensor y);
"""
cxunpool8h6eda9f_cuda=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ uint4 cxunpool8h6eda9f_load_weight(const void*p){
uint4 v;
asm volatile(
"ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
:"l"(p));
return v;
}

__device__ __forceinline__ uint4 cxunpool8h6eda9f_load_input(const void*p){
uint4 v;
asm volatile(
"ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
:"l"(p):"memory");
return v;
}

__device__ __forceinline__ void cxunpool8h6eda9f_mma(
float*c,uint32_t a0,uint32_t a1,
uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

__global__ void __launch_bounds__(1024)cxunpool8h6eda9f_unpool_kernel(
const __nv_bfloat16*x,const uint4*w,__nv_bfloat16*y){
__shared__ float red[32][16][9];

const int lane=threadIdx.x&31;
const int warp=threadIdx.x>>5;
const int g=lane>>2;
const int t=lane&3;
const int wb=(blockIdx.x*32+warp)*2*4*32;

uint4 a[4];
#pragma unroll
for(int j=0;j<4;++j)
a[j]=cxunpool8h6eda9f_load_weight(w+wb+j*32+lane);

asm volatile("griddepcontrol.wait;":::"memory");

const __nv_bfloat16*xp=x+g*4096+warp*128+t*8;
uint4 b[2];
b[0]=cxunpool8h6eda9f_load_input(xp);
b[1]=cxunpool8h6eda9f_load_input(xp+32);

asm volatile("griddepcontrol.launch_dependents;":::"memory");

uint32_t*y32=reinterpret_cast<uint32_t*>(y);
constexpr int half_pad=(8192-1024)/2;
for(int v=blockIdx.x*blockDim.x+threadIdx.x;
v<8*half_pad;v+=gridDim.x*blockDim.x){
const int tok=v/half_pad;
const int col=v-tok*half_pad;
y32[tok*4096+512+col]=0;
}

float acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int chunk=0;chunk<2;++chunk){
const uint32_t*ag=reinterpret_cast<const uint32_t*>(&a[0]);
const uint32_t*a8=reinterpret_cast<const uint32_t*>(&a[2]);
const uint32_t*bx=reinterpret_cast<const uint32_t*>(&b[0]);
#pragma unroll
for(int i=0;i<4;++i)
cxunpool8h6eda9f_mma(acc,ag[2*i],a8[2*i],
ag[2*i+1],a8[2*i+1],bx[2*i],bx[2*i+1]);

if(chunk==0){
#pragma unroll
for(int j=0;j<4;++j)
a[j]=cxunpool8h6eda9f_load_weight(w+wb+4*32+j*32+lane);
b[0]=cxunpool8h6eda9f_load_input(xp+64);
b[1]=cxunpool8h6eda9f_load_input(xp+96);
}
}

red[warp][g][2*t]=acc[0];
red[warp][g][2*t+1]=acc[1];
red[warp][g+8][2*t]=acc[2];
red[warp][g+8][2*t+1]=acc[3];
__syncthreads();

if(threadIdx.x<16*8){
const int tok=threadIdx.x>>4;
const int row=threadIdx.x&15;
float sum=0.f;
#pragma unroll
for(int k=0;k<32;++k)
sum+=red[k][row][tok];
y[tok*8192+blockIdx.x*16+row]=
__float2bfloat16_rn(sum);
}
}

void cxunpool8h6eda9f_unpool_launch(torch::Tensor x,torch::Tensor w,torch::Tensor y){
cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(64);
cfg.blockDim=dim3(1024);
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr{};
attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed=1;
cfg.attrs=&attr;
cfg.numAttrs=1;
cudaLaunchKernelEx(
&cfg,cxunpool8h6eda9f_unpool_kernel,
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<const uint4*>(w.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
}
"""
cxunpool8h6eda9f_ext=_pb_defer('cxunpool8h6eda9f_ext',cxunpool8h6eda9f_load_inline,name="cxunpool8h6eda9f_unpool8_coalesced",cpp_sources=cxunpool8h6eda9f_cpp,cuda_sources=cxunpool8h6eda9f_cuda,functions=["cxunpool8h6eda9f_unpool_launch"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False,)
def cand_prepare_unpool8_w45910015006(weights,state):
 a=state["s1d"]["unpool_slice"]
 state["cxunpool8h6eda9f_unpool8_weights"]=(a.reshape(64,2,8,32,2,2,4,8).permute(0,3,4,1,5,2,6,7).contiguous())
def cand_run_unpool8_w45910015006(x,state):
 a=cxunpool8h6eda9f_torch.empty((8,8192),device=x.device,dtype=cxunpool8h6eda9f_torch.bfloat16)
 cxunpool8h6eda9f_ext.cxunpool8h6eda9f_unpool_launch(x,state["cxunpool8h6eda9f_unpool8_weights"],a)
 return a
_IID_ROUTES[('unpool',8)]=(cand_prepare_unpool8_w45910015006,cand_run_unpool8_w45910015006)
import torch as cxbnd11hbf6f74_torch
from torch.utils.cpp_extension import load_inline as cxbnd11hbf6f74_load_inline
cxbnd11hbf6f74_cpp=r"""
#include <torch/extension.h>
void cxbnd11hbf6f74_init();
void cxbnd11hbf6f74_run(torch::Tensor branch,torch::Tensor stream,
torch::Tensor alpha,torch::Tensor beta,torch::Tensor weight,
torch::Tensor output,torch::Tensor updated,torch::Tensor router,
bool want_router);
"""
cxbnd11hbf6f74_cuda=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cxk{

struct Storage{
alignas(16)float warp_sums[2][4];
alignas(16)float partials[16][4];
alignas(8)uint64_t barrier;
};

__device__ __forceinline__ unsigned saddr(const void*p){
return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint4 load_b(const void*p){
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
return v;
}

__device__ __forceinline__ float4 load_f(const float*p){
float4 v;
asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
:"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(p));
return v;
}

__device__ __forceinline__ void prefetch_l2(const void*p){
asm volatile("prefetch.global.L2 [%0];"::"l"(p));
}

__device__ __forceinline__ void remote_store(float*dst,const float(&v)[4],
uint64_t*barrier,int peer){
unsigned rd,rb;
const unsigned d=saddr(dst),b=saddr(barrier);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rd):"r"(d),"r"(peer));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rb):"r"(b),"r"(peer));
asm volatile(
"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
"[%0], {%1,%2,%3,%4}, [%5];"
::"r"(rd),"f"(v[0]),"f"(v[1]),"f"(v[2]),"f"(v[3]),"r"(rb)
:"memory");
}

__global__ void __launch_bounds__(64)cxbnd11hbf6f74_bnd1_t1_kernel(
const __nv_bfloat16*branch,const float*stream,
const float*alpha,const float*beta,const __nv_bfloat16*weight,
__nv_bfloat16*output,float*updated,float*router,bool want_router){
asm volatile("griddepcontrol.launch_dependents;":::"memory");
__shared__ Storage s;
const int rank=cooperative_groups::this_cluster().block_rank();
const int lane=threadIdx.x&31;
const int warp=threadIdx.x>>5;
const int offset=(rank*64+threadIdx.x)*8;

if((threadIdx.x&3)==0)prefetch_l2(stream+offset);
if((threadIdx.x&7)==0)prefetch_l2(branch+offset);

const float4 av0=load_f(alpha+offset);
const float4 av1=load_f(alpha+offset+4);
const float4 bv0=load_f(beta+offset);
const float4 bv1=load_f(beta+offset+4);
const uint4 packed_w=load_b(weight+offset);

if(threadIdx.x==0){
const unsigned b=saddr(&s.barrier);
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(b):"memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
::"r"(b),"r"(15*16):"memory");
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");

asm volatile("griddepcontrol.wait;":::"memory");

const uint4 packed_x=load_b(branch+offset);
const float4 sv0=load_f(stream+offset);
const float4 sv1=load_f(stream+offset+4);

const float a[8]={av0.x,av0.y,av0.z,av0.w,av1.x,av1.y,av1.z,av1.w};
const float b[8]={bv0.x,bv0.y,bv0.z,bv0.w,bv1.x,bv1.y,bv1.z,bv1.w};
const float st[8]={sv0.x,sv0.y,sv0.z,sv0.w,sv1.x,sv1.y,sv1.z,sv1.w};

const __nv_bfloat162*xv=reinterpret_cast<const __nv_bfloat162*>(&packed_x);
const __nv_bfloat162*wv=reinterpret_cast<const __nv_bfloat162*>(&packed_w);
float x[8],wf[8],residual[8];
#pragma unroll
for(int p=0;p<4;++p){
const float2 xp=__bfloat1622float2(xv[p]);
const float2 wp=__bfloat1622float2(wv[p]);
x[2*p]=xp.x;x[2*p+1]=xp.y;
wf[2*p]=wp.x;wf[2*p+1]=wp.y;
}

float m[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int i=0;i<8;++i){
residual[i]=a[i]*st[i];
const float scaled=b[i]*x[i];
m[0]=fmaf(x[i],x[i],m[0]);
m[1]=fmaf(residual[i],residual[i],m[1]);
m[2]=fmaf(residual[i],scaled,m[2]);
m[3]=fmaf(scaled,scaled,m[3]);
}


{
const bool hi=(lane&16)!=0;
const float s0=hi?m[0]:m[2];
const float s1=hi?m[1]:m[3];
float k0=hi?m[2]:m[0];
float k1=hi?m[3]:m[1];
k0+=__shfl_xor_sync(0xffffffffu,s0,16);
k1+=__shfl_xor_sync(0xffffffffu,s1,16);
const bool b8=(lane&8)!=0;
const float send=b8?k0:k1;
float keep=b8?k1:k0;
keep+=__shfl_xor_sync(0xffffffffu,send,8);
keep+=__shfl_xor_sync(0xffffffffu,keep,4);
keep+=__shfl_xor_sync(0xffffffffu,keep,2);
keep+=__shfl_xor_sync(0xffffffffu,keep,1);
if((lane&7)==0)s.warp_sums[warp][(hi?2:0)+(b8?1:0)]=keep;
}
__syncthreads();

const int moment=lane&3;
const float agg=s.warp_sums[0][moment]+s.warp_sums[1][moment];

asm volatile("barrier.cluster.wait.aligned;":::"memory");

if(threadIdx.x<16&&threadIdx.x!=rank){
const float4 w0=*reinterpret_cast<const float4*>(s.warp_sums[0]);
const float4 w1=*reinterpret_cast<const float4*>(s.warp_sums[1]);
const float v[4]={w0.x+w1.x,w0.y+w1.y,w0.z+w1.z,w0.w+w1.w};
remote_store(s.partials[rank],v,&s.barrier,threadIdx.x);
}

{
unsigned ready=0;
const unsigned bar=saddr(&s.barrier);
while(!ready){
asm volatile(
"{ .reg .pred p; "
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
"p, [%1], 0; selp.b32 %0, 1, 0, p; }"
:"=r"(ready):"r"(bar):"memory");
}
}

const int peer=lane>>2;
const float low=(peer==rank)?agg:s.partials[peer][moment];
const float high=(peer+8==rank)?agg:s.partials[peer+8][moment];
float total=low+high;
total+=__shfl_xor_sync(0xffffffffu,total,16);
total+=__shfl_xor_sync(0xffffffffu,total,8);
total+=__shfl_xor_sync(0xffffffffu,total,4);

const float t0=__shfl_sync(0xffffffffu,total,0);
const float t1=__shfl_sync(0xffffffffu,total,1);
const float t2=__shfl_sync(0xffffffffu,total,2);
const float t3=__shfl_sync(0xffffffffu,total,3);

const float post_rstd=rsqrtf(t0/8192.f+1.e-8f);
const float pre_sum=fmaf(post_rstd,fmaf(post_rstd,t3,2.f*t2),t1);
const float pre_rstd=rsqrtf(fmaxf(pre_sum,0.f)/8192.f+1.e-5f);

uint4 packed_o;
__nv_bfloat162*ov=reinterpret_cast<__nv_bfloat162*>(&packed_o);
float u[8],h[8];
#pragma unroll
for(int p=0;p<4;++p){
const int i=2*p;
const float2 normed=__bfloat1622float2(
__floats2bfloat162_rn(x[i]*post_rstd,x[i+1]*post_rstd));
u[i]=fmaf(b[i],normed.x,residual[i]);
u[i+1]=fmaf(b[i+1],normed.y,residual[i+1]);
h[i]=(u[i]*pre_rstd)*wf[i];
h[i+1]=(u[i+1]*pre_rstd)*wf[i+1];
ov[p]=__floats2bfloat162_rn(h[i],h[i+1]);
}

*reinterpret_cast<uint4*>(output+offset)=packed_o;
*reinterpret_cast<float4*>(updated+offset)=make_float4(u[0],u[1],u[2],u[3]);
*reinterpret_cast<float4*>(updated+offset+4)=make_float4(u[4],u[5],u[6],u[7]);
if(want_router){
*reinterpret_cast<float4*>(router+offset)=make_float4(h[0],h[1],h[2],h[3]);
*reinterpret_cast<float4*>(router+offset+4)=make_float4(h[4],h[5],h[6],h[7]);
}
}

}

void cxbnd11hbf6f74_init(){
const cudaError_t e=cudaFuncSetAttribute(
cxk::cxbnd11hbf6f74_bnd1_t1_kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

void cxbnd11hbf6f74_run(torch::Tensor branch,torch::Tensor stream,
torch::Tensor alpha,torch::Tensor beta,torch::Tensor weight,
torch::Tensor output,torch::Tensor updated,torch::Tensor router,
bool want_router){
TORCH_CHECK(branch.dim() == 2 && branch.size(0) == 1 && branch.size(1) == 8192);
TORCH_CHECK(branch.scalar_type() == torch::kBFloat16 && stream.scalar_type() == torch::kFloat32);
TORCH_CHECK(branch.is_contiguous() && stream.is_contiguous() && stream.sizes() == branch.sizes());
TORCH_CHECK(alpha.numel() == 8192 && beta.numel() == 8192 && weight.numel() == 8192);

cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(16);
cfg.blockDim=dim3(64);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attrs[2]{};
attrs[0].id=cudaLaunchAttributeClusterDimension;
attrs[0].val.clusterDim.x=16;
attrs[0].val.clusterDim.y=1;
attrs[0].val.clusterDim.z=1;
attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attrs[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attrs;
cfg.numAttrs=2;
const cudaError_t e=cudaLaunchKernelEx(
&cfg,cxk::cxbnd11hbf6f74_bnd1_t1_kernel,
reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()),
stream.data_ptr<float>(),alpha.data_ptr<float>(),beta.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
updated.data_ptr<float>(),
want_router?router.data_ptr<float>():nullptr,want_router);
TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
"""
cxbnd11hbf6f74_ext=_pb_defer('cxbnd11hbf6f74_ext',cxbnd11hbf6f74_load_inline,name="cxbnd11hbf6f74_bnd1_t1_butterfly_prefetch_v1",cpp_sources=cxbnd11hbf6f74_cpp,cuda_sources=cxbnd11hbf6f74_cuda,functions=["cxbnd11hbf6f74_init","cxbnd11hbf6f74_run"],extra_cflags=["-O3"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False,)
def cand_prepare_bnd11_w45863619086(weights,state):
 a=state["attn_boundary"]
 a._ensure_cached_weights(cxbnd11hbf6f74_torch.bfloat16)
 b=a._residual_add
 state["cxbnd11hbf6f74_bf1_alpha"]=b._alpha.detach().reshape(-1).float().contiguous().clone()
 state["cxbnd11hbf6f74_bf1_beta"]=b._beta.detach().reshape(-1).float().contiguous().clone()
 state["cxbnd11hbf6f74_bf1_pre_weight"]=(a._pre_norm._get_effective_weight().detach().to(cxbnd11hbf6f74_torch.bfloat16).contiguous().clone())
 cxbnd11hbf6f74_ext.cxbnd11hbf6f74_init()
def cand_run_bnd11_w45863619086(branch,stream,want_router,state):
 b=cxbnd11hbf6f74_torch.empty_like(branch)
 a=cxbnd11hbf6f74_torch.empty_like(stream)
 c=cxbnd11hbf6f74_torch.empty_like(stream)if want_router else a
 cxbnd11hbf6f74_ext.cxbnd11hbf6f74_run(branch,stream,state["cxbnd11hbf6f74_bf1_alpha"],state["cxbnd11hbf6f74_bf1_beta"],state["cxbnd11hbf6f74_bf1_pre_weight"],b,a,c,want_router,)
 return b,a,(c if want_router else None)
_IID_ROUTES[('bnd1',1)]=(cand_prepare_bnd11_w45863619086,cand_run_bnd11_w45863619086)
def _s2alt_keep_fp32(x):
 return x
def _s2alt_qf_ok(c):
 return(c['q_len']==1 and 1<c['batch']<=64 and c['page_size']==1 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64)
def _s2alt_qkv_route(r,data):
 if r is None or "s2b_cvt"not in globals()or not _s2alt_qf_ok(data['config']):
  return r
 def run(x):
  global s2b_cvt
  a=s2b_cvt
  s2b_cvt=_s2alt_keep_fp32
  try:
   y=r(x)
  finally:
   s2b_cvt=a
  assert y.dtype in(torch.float32,torch.bfloat16,torch.float16)and y.is_contiguous()
  return y
 return run
import torch as cxT16_t16z3_torch__T16
cxT16_t16z3_CUDA__T16=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CXB_KC 128
#define CXB_NCHUNK 32
#define CXB_WCHUNK 18432
#define CXB_CODEB 16384
#define CXB_HW 9216
#define CXB_S 4
#define CXB_TOKMAX 16
#define CXB_NTH 128
#define CXB_KSN 11
#define CXB_NL4 3
#define CXB_NL8 1
#define CXB_NGRP 8
#define CXB_GTGT 8
#define CXB_RTGT 1024
#define CXB_SMEM 54272

__device__ __forceinline__ void cxT16_t16z3_cp16(uint32_t dst,const void*src,int bytes){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(bytes));}__device__ __forceinline__ int cxT16_t16z3_claim(int*p){int r;asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], 2147483647;\n":"=r"(r):"l"(p):"memory");return r;}__device__ __forceinline__ void cxT16_t16z3_commit(){asm volatile("cp.async.commit_group;\n"::);}template<int N>__device__ __forceinline__ void cxT16_t16z3_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}__device__ __forceinline__ void cxT16_t16z3_pdl_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}__device__ __forceinline__ int cxT16_t16z3_ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ int cxT16_t16z3_ld_relaxed(const int*p){int v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void cxT16_t16z3_red_add(int*
p){asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n"::"l"(p):"memory");}__device__ __forceinline__ void cxT16_t16z3_red_addn(int*p,int v){asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n"::"l"(p),"r"(v):"memory");}__device__ __forceinline__ int cxT16_t16z3_atom_addn(int*p,int v){int r;asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(r):"l"(p),"r"(v):"memory");return r;}__device__ __forceinline__ void cxT16_t16z3_red2(__nv_bfloat16*p,float lo,float hi){__nv_bfloat162 v=__floats2bfloat162_rn(lo,hi);const uint32_t u=*reinterpret_cast<uint32_t*>(&v);asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n"::"l"(p),"r"(u):"memory");}__device__ __forceinline__ void cxT16_t16z3_unpack8(const uint4&r,float*f){const __nv_bfloat162*p=reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
for(int i=0;i<4;++i){const float2 v=__bfloat1622float2(p[i]);f[2*i]=v.x;f[2*i+1]=v.y;}}__device__ __forceinline__ void cxT16_t16z3_lds4(uint32_t addr,uint4&v){asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");}__device__ __forceinline__ uint32_t cxT16_t16z3_lds32(uint32_t addr){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];":"=r"(v):"r"(addr):"memory");return v;}__device__ __forceinline__ unsigned short cxT16_t16z3_lds16(uint32_t addr){unsigned short v;asm volatile("ld.shared.b16 %0, [%1];":"=h"(v):"r"(addr):"memory");return v;}__device__ __forceinline__ void cxT16_t16z3_e4m3x2_f32(unsigned short s,float&f0,float&f1){asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }":"=f"(f0),"=f"(f1):"h"(s));}__device__ __forceinline__ void cxT16_t16z3_sts4(uint32_t addr,const uint4&v){asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"::"r"(addr),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__
__forceinline__ uint32_t cxT16_t16z3_ldg_u16(const void*p){unsigned short v;asm volatile("ld.global.b16 %0, [%1];":"=h"(v):"l"(p));return(uint32_t)v;}__device__ __forceinline__ uint32_t cxT16_t16z3_bmul2(uint32_t a,uint32_t b){uint32_t d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));return d;}__device__ __forceinline__ uint32_t cxT16_t16z3_bmul2_lo(uint32_t a,uint32_t s){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n":"=r"(d):"r"(a),"r"(s));return d;}__device__ __forceinline__ uint32_t cxT16_t16z3_bmul2_hi(uint32_t a,uint32_t s){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n":"=r"(d):"r"(a),"r"(s));return d;}__device__ __forceinline__ uint32_t cxT16_t16z3_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;\n":"=r"(d):"r"(a),"r"(b),"r"(sel));return d;}__device__ __forceinline__ float cxT16_t16z3_silu(float g){const float a=fminf(g*-1.4426950408889634f,
28.853900817779268f);float e,r;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e):"f"(a));asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r):"f"(1.0f+e));return g*r;}__device__ __forceinline__ void cxT16_t16z3_mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}__device__ __forceinline__ void cxT16_t16z3_mma0(float*d,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),"f"(0.f),"f"(0.f),"f"(0.f),"f"(0.f));}__device__ __forceinline__ void cxT16_t16z3_ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void cxT16_t16z3_dq_sp(uint32_t q,uint32_t sp,uint32_t*a){const uint32_t s5u=__funnelshift_r(q,q,10);const uint32_t r0=q&0x81C081C0u;const uint32_t r1=(q&0x10381038u)*8u;const uint32_t r2=s5u&0x81C081C0u;const uint32_t r3=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;a[0]=cxT16_t16z3_bmul2_lo(r0,sp);a[1]=cxT16_t16z3_bmul2_hi(r1,sp);a[2]=cxT16_t16z3_bmul2_lo(r2,sp);a[3]=cxT16_t16z3_bmul2_hi(r3,sp);}__device__ __forceinline__ void cxT16_t16z3_dqr(uint32_t q,uint32_t*a){const uint32_t s5u=__funnelshift_r(q,q,10);a[0]=q&0x81C081C0u;a[1]=(q&0x10381038u)*8u;a[2]=s5u&0x81C081C0u;a[3]=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;}__device__ __forceinline__ uint4 cxT16_t16z3_scale_pair(uint32_t wa,uint32_t wb,uint32_t m16){uint4 pr;pr.x=cxT16_t16z3_prmt(wa,wb,0xC480u)*m16+0x70007000u;pr.y=cxT16_t16z3_prmt(wa,wb,0xD591u)*m16+0x70007000u;pr.z=cxT16_t16z3_prmt(wa,wb,0xE6A2u)*m16+0x70007000u;pr.w=cxT16_t16z3_prmt(wa,wb,0xF7B3u)*m16+0x70007000u;return pr;}__device__
__forceinline__ uint32_t cxT16_t16z3_u4c(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}__device__ __forceinline__ float cxT16_t16z3_f4c(float a0,float a1,float a2,float a3,int i){return i==0?a0:i==1?a1:i==2?a2:a3;}__device__ __forceinline__ void cxT16_t16z3_wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}__device__ __forceinline__ void cxT16_t16z3_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}__device__ __forceinline__ void cxT16_t16z3_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}__device__ __forceinline__ void cxT16_t16z3_wg_wait1(){asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");}__device__ __forceinline__ void cxT16_t16z3_wg_mma16(float*c,const uint32_t*a,uint64_t desc){asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]):"r"(a[0]),
"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc):"memory");}__device__ __forceinline__ uint32_t cxT16_t16z3_ss(int m){return(uint32_t)(CXB_HW+(m<=8?2048:4096));}__device__ __forceinline__ void cxT16_t16z3_load_w(uint32_t sbase,uint32_t ss,const uint8_t*tb,int h,int c,int st,int tid){const uint8_t*src=tb+(size_t)c*CXB_WCHUNK;const uint32_t dst=sbase+(uint32_t)st*ss;
#pragma unroll
for(int i=0;i<4;++i){const int idx=tid+i*CXB_NTH;cxT16_t16z3_cp16(dst+idx*16,src+h*8192+idx*16,16);}if(tid<64)cxT16_t16z3_cp16(dst+8192+tid*16,src+CXB_CODEB+h*1024+tid*16,16);}__device__ __forceinline__ void cxT16_t16z3_load_w64(uint32_t sbase,uint32_t ss,const uint8_t*tb,int h,int c,int st,int pt){const uint8_t*src=tb+(size_t)c*CXB_WCHUNK;const uint32_t dst=sbase+(uint32_t)st*ss;
#pragma unroll
for(int i=0;i<8;++i){const int idx=pt+i*64;cxT16_t16z3_cp16(dst+idx*16,src+h*8192+idx*16,16);}cxT16_t16z3_cp16(dst+8192+pt*16,src+CXB_CODEB+h*1024+pt*16,16);}template<int NT,int PM>__device__ __forceinline__ void cxT16_t16z3_unit(const bool g2,const uint8_t*tb,int h,int c0,const __nv_bfloat16*act,const int*rows_s,const int*rid_s,const int m,int ob,float gsc,int tile,uint8_t*smem,__nv_bfloat16*inter,__nv_bfloat16*ybh,const __nv_bfloat16*__restrict__ pnw,int*qctr,int*s_unit,uint32_t m16,uint32_t m20,const int NC){constexpr bool POST=PM!=0;static_assert(!POST||NT==1,"post-scaled paths are n8");static_assert(NT==1||NT==2,"T <= 16");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int g=lane>>2,t=lane&3;constexpr int S=CXB_S;constexpr bool WG=NT>=2;constexpr int ROWS=NT*8;constexpr int XST=ROWS*256;constexpr uint32_t SS=CXB_HW+XST;constexpr uint32_t SLAST=(uint32_t)(S-1)*SS;constexpr uint32_t KGO=(uint32_t)(ROWS*128);constexpr int MT=2;static_assert(SS%1024==0,"X slices stay 1024-B aligned");static_assert(S*SS+1024<=CXB_SMEM,"smem budget");
const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);const uint32_t sb=(sw+1023u)&~1023u;const uint32_t sxb=sb+CXB_HW;float acc[MT][NT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;const int W=h*4+warp;const uint32_t cthr=sb+(uint32_t)(warp*2048+lane*16);const uint32_t pthr=sb+(uint32_t)(warp*2048+g*32);const uint32_t sct=sb+8192u+(uint32_t)(((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);const uint32_t s2thr=sb+8192u+(uint32_t)((warp*MT*8+g)*16);const uint32_t h1thr=sb+8192u+(uint32_t)((warp*MT*8+g)*16+2*t);uint32_t pwr[MT][2]={{0u,0u},{0u,0u}};if(g2){
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int hh=0;hh<2;++hh)pwr[mt][hh]=cxT16_t16z3_ldg_u16(pnw+tile*256+mt*128+W*16+g+8*hh);}constexpr int NSEG=ROWS/8;const uint32_t xdst0=(uint32_t)((tid>>4)*128+(((tid&7)^((tid>>4)&7))<<4)+((tid&8)?KGO:0u));const uint32_t xd0=sxb+xdst0;int xoff[NSEG];unsigned okm=0u;
#pragma unroll
for(int k=0;k<NSEG;++k){const int r=(tid>>4)+8*k;const int row=rows_s[r];if(row>=0)okm|=1u<<k;xoff[k]=(row>=0?row*4096+(tid&15)*8:0)+c0*CXB_KC;}constexpr int XLIM=PM==3?64:(PM==1?16:32);const bool xload=!POST||tid<XLIM||tid>=112;auto load_x=[&](uint32_t so,bool first){const uint32_t xdst=xd0+so;if(xload){
#pragma unroll
for(int k=0;k<NSEG;++k){const bool ok=((okm>>k)&1u)!=0u;if(ok||first)cxT16_t16z3_cp16(xdst+k*8*128,act+xoff[k],ok?16:0);}}
#pragma unroll
for(int k=0;k<NSEG;++k)xoff[k]+=CXB_KC;};const uint8_t*wnext=tb+(size_t)(c0+S-1)*CXB_WCHUNK+h*8192+tid*16;const int soff=CXB_CODEB-h*7168;const uint32_t wd0=sb+tid*16;auto issue_w=[&](const uint8_t*p,uint32_t so){const uint32_t d=wd0+so;
#pragma unroll
for(int i=0;i<4;++i)cxT16_t16z3_cp16(d+i*2048,p+i*2048,16);if(tid<64)cxT16_t16z3_cp16(d+8192,p+soff,16);};
#pragma unroll
for(int s=0;s<S-1;++s){load_x((uint32_t)s*SS,true);cxT16_t16z3_commit();}uint32_t pof[4]={0u,0u,0u,0u};if constexpr(PM==1){const int n=lane&7,kh=(lane>>3)&1,hi=lane>>4;
#pragma unroll
for(int p=0;p<4;++p){const int ks=2*p+hi;const int kg=ks>>2,j=ks&3,R=(n==ks)?0:7;pof[p]=sxb+(uint32_t)kg*KGO+(uint32_t)(R*128+((((j<<1)|kh)^R)<<4));}}else if constexpr(PM==2){const int n=lane&7,kh=(lane>>3)&1,hi=lane>>4;
#pragma unroll
for(int kg=0;kg<2;++kg)
#pragma unroll
for(int pp=0;pp<2;++pp){const int j=2*pp+hi;const int R=((n>>1)==j)?(n&1):7;pof[kg*2+pp]=sxb+(uint32_t)kg*KGO+(uint32_t)(R*128+((((j<<1)|kh)^R)<<4));}}else if constexpr(PM==3){const int n=lane&7,kh=(lane>>3)&1,hi=lane>>4;
#pragma unroll
for(int p=0;p<4;++p){const int kg=p>>1,jp=p&1;const int j=2*jp+hi;const int R=((n>>2)==hi)?(n&3):7;pof[p]=sxb+(uint32_t)kg*KGO+(uint32_t)(R*128+((((j<<1)|kh)^R)<<4));}}else if constexpr(NT==1){const uint32_t xlane1=(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));
#pragma unroll
for(int kg=0;kg<2;++kg)
#pragma unroll
for(int p=0;p<2;++p)pof[kg*2+p]=((sxb+xlane1)^(uint32_t)(p<<6))+(uint32_t)kg*KGO;}const uint32_t psel=0x4440u|(uint32_t)t;const uint32_t pq0=0x4440u|(uint32_t)(t>>1);const uint32_t pq1=pq0+2u;uint32_t so=0u,lo=SLAST;for(int c=0;c<NC;++c){cxT16_t16z3_wait<S-2>();if constexpr(POST){if(!g2&&tid<XLIM){const uint32_t pa=xd0+so;uint4 v;cxT16_t16z3_lds4(pa,v);v.x=cxT16_t16z3_bmul2(v.x,0x4F804F80u);v.y=cxT16_t16z3_bmul2(v.y,0x4F804F80u);v.z=cxT16_t16z3_bmul2(v.z,0x4F804F80u);v.w=cxT16_t16z3_bmul2(v.w,0x4F804F80u);cxT16_t16z3_sts4(pa,v);}}__syncthreads();if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");{if(c+S-1<NC){issue_w(wnext,lo);wnext+=CXB_WCHUNK;load_x(lo,c==0);}cxT16_t16z3_commit();}const uint32_t cso=cthr+so;uint4 q[MT];if constexpr(PM==1){unsigned short h0[MT],h8[MT];const uint32_t h1a=h1thr+so;
#pragma unroll
for(int mt=0;mt<MT;++mt){h0[mt]=cxT16_t16z3_lds16(h1a+(uint32_t)(mt*128));h8[mt]=cxT16_t16z3_lds16(h1a+(uint32_t)(mt*128+8));}float d[MT][4];
#pragma unroll
for(int p=0;p<4;++p){const int kg=p>>1;if((p&1)==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_lds4(cso+(uint32_t)((mt*2+kg)*512),q[mt]);}uint32_t bb[4];cxT16_t16z3_ldsm_x4(pof[p]+so,bb[0],bb[1],bb[2],bb[3]);
#pragma unroll
for(int i=0;i<2;++i){const int j=(p&1)*2+i;uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_dqr(cxT16_t16z3_u4c(q[mt],j),a[mt]);
#pragma unroll
for(int mt=0;mt<MT;++mt){if(p==0&&i==0)cxT16_t16z3_mma0(d[mt],a[mt],bb[2*i],bb[2*i+1]);else cxT16_t16z3_mma16816(d[mt],a[mt],bb[2*i],bb[2*i+1]);}}}
#pragma unroll
for(int mt=0;mt<MT;++mt){float fa0,fa1,fb0,fb1;cxT16_t16z3_e4m3x2_f32(h0[mt],fa0,fa1);cxT16_t16z3_e4m3x2_f32(h8[mt],fb0,fb1);acc[mt][0][0]=fmaf(d[mt][1],fa1,fmaf(d[mt][0],fa0,acc[mt][0][0]));acc[mt][0][2]=fmaf(d[mt][3],fb1,fmaf(d[mt][2],fb0,acc[mt][0][2]));}}else if constexpr(PM==2){uint4 sc[MT];const uint32_t s2a=s2thr+so;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_lds4(s2a+(uint32_t)(mt*128),sc[mt]);
#pragma unroll
for(int kg=0;kg<2;++kg){float fa[MT],fb[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt){cxT16_t16z3_lds4(cso+(uint32_t)((mt*2+kg)*512),q[mt]);const uint32_t wsg=kg?sc[mt].y:sc[mt].x;const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;fa[mt]=__uint_as_float(cxT16_t16z3_prmt(wsg,0u,psel)*m20+0x60000000u);fb[mt]=__uint_as_float(cxT16_t16z3_prmt(wsg8,0u,psel)*m20+0x60000000u);}float d[MT][4];
#pragma unroll
for(int pp=0;pp<2;++pp){uint32_t bb[4];cxT16_t16z3_ldsm_x4(pof[kg*2+pp]+so,bb[0],bb[1],bb[2],bb[3]);
#pragma unroll
for(int i=0;i<2;++i){const int j=2*pp+i;uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_dqr(cxT16_t16z3_u4c(q[mt],j),a[mt]);
#pragma unroll
for(int mt=0;mt<MT;++mt){if(j==0)cxT16_t16z3_mma0(d[mt],a[mt],bb[2*i],bb[2*i+1]);else cxT16_t16z3_mma16816(d[mt],a[mt],bb[2*i],bb[2*i+1]);}}}
#pragma unroll
for(int mt=0;mt<MT;++mt){acc[mt][0][0]=fmaf(d[mt][0],fa[mt],acc[mt][0][0]);acc[mt][0][1]=fmaf(d[mt][1],fa[mt],acc[mt][0][1]);acc[mt][0][2]=fmaf(d[mt][2],fb[mt],acc[mt][0][2]);acc[mt][0][3]=fmaf(d[mt][3],fb[mt],acc[mt][0][3]);}}}else if constexpr(PM==3){uint4 sc[MT];const uint32_t s2a=s2thr+so;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_lds4(s2a+(uint32_t)(mt*128),sc[mt]);
#pragma unroll
for(int kg=0;kg<2;++kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_lds4(cso+(uint32_t)((mt*2+kg)*512),q[mt]);
#pragma unroll
for(int jp=0;jp<2;++jp){uint32_t bb[4];cxT16_t16z3_ldsm_x4(pof[kg*2+jp]+so,bb[0],bb[1],bb[2],bb[3]);float d[MT][4];
#pragma unroll
for(int i=0;i<2;++i){const int j=2*jp+i;uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_dqr(cxT16_t16z3_u4c(q[mt],j),a[mt]);
#pragma unroll
for(int mt=0;mt<MT;++mt){if(i==0)cxT16_t16z3_mma0(d[mt],a[mt],bb[0],bb[1]);else cxT16_t16z3_mma16816(d[mt],a[mt],bb[2],bb[3]);}}const uint32_t pqs=jp?pq1:pq0;
#pragma unroll
for(int mt=0;mt<MT;++mt){const uint32_t wsg=kg?sc[mt].y:sc[mt].x;const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;const float fa=__uint_as_float(cxT16_t16z3_prmt(wsg,0u,pqs)*m20+0x60000000u);const float fb=__uint_as_float(cxT16_t16z3_prmt(wsg8,0u,pqs)*m20+0x60000000u);acc[mt][0][0]=fmaf(d[mt][0],fa,acc[mt][0][0]);acc[mt][0][1]=fmaf(d[mt][1],fa,acc[mt][0][1]);acc[mt][0][2]=fmaf(d[mt][2],fb,acc[mt][0][2]);acc[mt][0][3]=fmaf(d[mt][3],fb,acc[mt][0][3]);}}}}else{
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_lds4(cso+(uint32_t)(mt*1024),q[mt]);{const uint32_t wa=cxT16_t16z3_lds32(sct+so),wb=cxT16_t16z3_lds32(sct+so+8u);const uint4 pr=cxT16_t16z3_scale_pair(wa,wb,m16);__syncwarp();cxT16_t16z3_sts4(cso,pr);__syncwarp();}const uint32_t pso=pthr+so;uint4 ps[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_lds4(pso+(uint32_t)(mt*256),ps[mt]);if constexpr(WG){uint32_t afr[2][2][MT][4];const uint32_t xst=sxb+so;const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
#pragma unroll
for(int kp=0;kp<4;++kp){const int kg=kp>>1;if(kp==2){
#pragma unroll
for(int mt=0;mt<MT;++mt){cxT16_t16z3_lds4(cso+(uint32_t)(mt*1024+512),q[mt]);cxT16_t16z3_lds4(pso+(uint32_t)(mt*256+16),ps[mt]);}}if(kp>=2)cxT16_t16z3_wg_wait1();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_dq_sp(cxT16_t16z3_u4c(q[mt],j),cxT16_t16z3_u4c(ps[mt],j),afr[kp&1][i][mt]);}cxT16_t16z3_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*ROWS*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_wg_mma16(&acc[mt][0][0],afr[kp&1][i][mt],desc);}cxT16_t16z3_wg_commit();}cxT16_t16z3_wg_wait0();}else{
#pragma unroll
for(int kg=0;kg<2;++kg){if(kg==1){
#pragma unroll
for(int mt=0;mt<MT;++mt){cxT16_t16z3_lds4(cso+(uint32_t)(mt*1024+512),q[mt]);cxT16_t16z3_lds4(pso+(uint32_t)(mt*256+16),ps[mt]);}}uint32_t bp[4];
#pragma unroll
for(int j=0;j<4;++j){if((j&1)==0)cxT16_t16z3_ldsm_x4(pof[kg*2+(j>>1)]+so,bp[0],bp[1],bp[2],bp[3]);uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_dq_sp(cxT16_t16z3_u4c(q[mt],j),cxT16_t16z3_u4c(ps[mt],j),a[mt]);const uint32_t b0=bp[(j&1)*2],b1=bp[(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT16_t16z3_mma16816(acc[mt][0],a[mt],b0,b1);}}}}lo=so;so=(so==SLAST)?0u:so+SS;}cxT16_t16z3_wait<0>();__syncthreads();if constexpr(PM==1||PM==2){
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int i=0;i<4;++i){if(PM==2||(i&1)==0){float v=acc[mt][0][i];v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);acc[mt][0][i]=v;}}}else if constexpr(PM==3){
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int i=0;i<4;++i)acc[mt][0][i]+=__shfl_xor_sync(0xffffffffu,acc[mt][0][i],2);}int claimed=0;if(tid==0)claimed=cxT16_t16z3_claim(qctr);const float gse=(PM==1)?gsc*__int_as_float(0x63800000):gsc;const int od=g&1;if(!g2){const float osc=(m<=4)?4294967296.0f:1.0f;if constexpr(PM==1){const int hh=t&1;const float ga=hh?acc[0][0][2]:acc[0][0][0];const float ua=hh?acc[1][0][2]:acc[1][0][0];const float gt=__bfloat162float(__float2bfloat16(ga*gse));const float up=__bfloat162float(__float2bfloat16(ua*gse));const float v=(cxT16_t16z3_silu(gt)*up)*osc;const float recv=__shfl_xor_sync(0xffffffffu,v,4);if(t<2&&od==0)*reinterpret_cast<__nv_bfloat162*>(inter+(size_t)ob*4096+tile*128+W*16+g+8*hh)=__floats2bfloat162_rn(v,recv);}else if constexpr(PM==2){const int hh=t>>1,cc=t&1;const float ga=cxT16_t16z3_f4c(acc[0][0][0],acc[0][0][1],acc[0][0][2],acc[0][0][3],t);const float ua=cxT16_t16z3_f4c(acc[1][0][0],acc[1][0][1],acc[1][0][2],acc[1][0][3],t);const float gt=__bfloat162float(__float2bfloat16(ga*gse));const float up=__bfloat162float(__float2bfloat16(ua
*gse));const float v=(cxT16_t16z3_silu(gt)*up)*osc;const float recv=__shfl_xor_sync(0xffffffffu,v,4);if(od==0&&cc<m)*reinterpret_cast<__nv_bfloat162*>(inter+(size_t)(ob+cc)*4096+tile*128+W*16+g+8*hh)=__floats2bfloat162_rn(v,recv);}else{
#pragma unroll
for(int nt=0;nt<NT;++nt){float v[4];
#pragma unroll
for(int i=0;i<4;++i){const float gt=__bfloat162float(__float2bfloat16(acc[0][nt][i]*gse));const float up=__bfloat162float(__float2bfloat16(acc[1][nt][i]*gse));v[i]=(cxT16_t16z3_silu(gt)*up)*osc;}const int tok=nt*8+2*t+od;__nv_bfloat16*ib=inter+(size_t)(ob+(tok<m?tok:0))*4096+tile*128+W*16+(g&~1);
#pragma unroll
for(int hh=0;hh<2;++hh){const float send=od?v[2*hh]:v[2*hh+1];const float recv=__shfl_xor_sync(0xffffffffu,send,4);const __nv_bfloat162 pr=od?__floats2bfloat162_rn(recv,v[2*hh+1]):__floats2bfloat162_rn(v[2*hh],recv);if(tok<m)*reinterpret_cast<__nv_bfloat162*>(ib+8*hh)=pr;}}}}else{float pw[MT][2];
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int hh=0;hh<2;++hh)pw[mt][hh]=gse*(1.f+__uint_as_float(pwr[mt][hh]<<16));if constexpr(PM==1||PM==2){const int mt=t>>1,hh=t&1;const float w=mt?(hh?pw[1][1]:pw[1][0]):(hh?pw[0][1]:pw[0][0]);const float a0=mt?(hh?acc[1][0][2]:acc[1][0][0]):(hh?acc[0][0][2]:acc[0][0][0]);const int roff=tile*256+W*16+(g&~1)+mt*128+8*hh;const float z0=a0*w;if constexpr(PM==1){const float r0=__shfl_xor_sync(0xffffffffu,z0,4);if(od==0)cxT16_t16z3_red2(ybh+(size_t)rid_s[0]*4096+roff,z0,r0);}else{const float a1=mt?(hh?acc[1][0][3]:acc[1][0][1]):(hh?acc[0][0][3]:acc[0][0][1]);const float z1=a1*w;const float send=od?z0:z1;const float recv=__shfl_xor_sync(0xffffffffu,send,4);if(od==0)cxT16_t16z3_red2(ybh+(size_t)rid_s[0]*4096+roff,z0,recv);else if(m>1)cxT16_t16z3_red2(ybh+(size_t)rid_s[1]*4096+roff,recv,z1);}}else{
#pragma unroll
for(int nt=0;nt<NT;++nt){const int tok=nt*8+2*t+od;const int rt=tok<m?rid_s[tok]:0;__nv_bfloat16*yp=ybh+(size_t)rt*4096+tile*256+W*16+(g&~1);
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int hh=0;hh<2;++hh){const float z0=acc[mt][nt][hh*2]*pw[mt][hh];const float z1=acc[mt][nt][hh*2+1]*pw[mt][hh];const float send=od?z0:z1;const float recv=__shfl_xor_sync(0xffffffffu,send,4);if(tok<m){if(od)cxT16_t16z3_red2(yp+mt*128+8*hh,recv,z1);else cxT16_t16z3_red2(yp+mt*128+8*hh,z0,recv);}}}}}if(tid==0)*s_unit=claimed;}__device__ __forceinline__ void cxT16_t16z3_run_unit(const bool g2,const uint8_t*tb,int h,int c0,const __nv_bfloat16*act,const int*rows_s,const int*rid_s,int m,int ob,float gsc,int tile,uint8_t*smem,__nv_bfloat16*inter,__nv_bfloat16*ybh,const __nv_bfloat16*__restrict__ pnw,int*qctr,int*s_unit,uint32_t m16,uint32_t m20,int nc){if(m==1)cxT16_t16z3_unit<1,1>(g2,tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybh,pnw,qctr,s_unit,m16,m20,nc);else if(m<=2)cxT16_t16z3_unit<1,2>(g2,tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybh,pnw,qctr,s_unit,m16,m20,nc);else if(m<=4)cxT16_t16z3_unit<1,3>(g2,tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybh,pnw,qctr,s_unit,m16,m20,nc);else if(m<=8)cxT16_t16z3_unit<1,
0>(g2,tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybh,pnw,qctr,s_unit,m16,m20,nc);else cxT16_t16z3_unit<2,0>(g2,tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybh,pnw,qctr,s_unit,m16,m20,nc);}__device__ __forceinline__ void cxT16_t16z3_worker(int t,__nv_bfloat16*ybh,const float*tw,const int*ids,int id_start,__nv_bfloat16*out,int*rtcnt,int*sbuf){const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const unsigned full=0xffffffffu;float*s_red=reinterpret_cast<float*>(sbuf);int*s_rdy=sbuf+8;int el=-1;float wl=0.f;if(lane<8){el=ids[t*8+lane]-id_start;wl=tw[t*8+lane];}const bool lvl=lane<8&&el>=0&&el<32;if(!lvl)wl=0.f;const unsigned live=__ballot_sync(full,lvl);int*rc=rtcnt+t*8;__nv_bfloat16*yb=ybh+(size_t)t*8*4096+tid*8;float acc[4][8];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]=0.f;const uint4 z4=make_uint4(0u,0u,0u,0u);unsigned pend=live;while(pend){if(tid==0&&(pend&(pend-1u))==0u){const int sl=__ffs(pend)-1;while(cxT16_t16z3_ld_acquire(rc+sl)<CXB_RTGT)__nanosleep(32);*s_rdy=(int)pend;}else if(tid==0){unsigned rdy=0u;while(true){int c[8];
#pragma unroll
for(int s=0;s<8;++s)c[s]=((pend>>s)&1u)?cxT16_t16z3_ld_relaxed(rc+s):0;
#pragma unroll
for(int s=0;s<8;++s)rdy|=(((pend>>s)&1u)&&c[s]>=CXB_RTGT)?(1u<<s):0u;if(rdy)break;__nanosleep(32);}asm volatile("fence.acq_rel.gpu;":::"memory");*s_rdy=(int)rdy;}__syncthreads();unsigned rdy=(unsigned)*s_rdy;pend&=~rdy;while(rdy){const int sa=__ffs(rdy)-1;rdy&=rdy-1u;if(rdy){const int sb=__ffs(rdy)-1;rdy&=rdy-1u;__nv_bfloat16*ya=yb+sa*4096;__nv_bfloat16*ybb=yb+sb*4096;uint4 ra[4],rb[4];
#pragma unroll
for(int j=0;j<4;++j)ra[j]=__ldcg(reinterpret_cast<const uint4*>(ya+j*1024));
#pragma unroll
for(int j=0;j<4;++j)rb[j]=__ldcg(reinterpret_cast<const uint4*>(ybb+j*1024));const float wa=__shfl_sync(full,wl,sa);const float wb=__shfl_sync(full,wl,sb);
#pragma unroll
for(int j=0;j<4;++j){__stcg(reinterpret_cast<uint4*>(ya+j*1024),z4);__stcg(reinterpret_cast<uint4*>(ybb+j*1024),z4);}float va[4][8],vb[4][8];
#pragma unroll
for(int j=0;j<4;++j){cxT16_t16z3_unpack8(ra[j],va[j]);cxT16_t16z3_unpack8(rb[j],vb[j]);}float qa=0.f,qb=0.f;
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i){qa+=va[j][i]*va[j][i];qb+=vb[j][i]*vb[j][i];}
#pragma unroll
for(int o=16;o>0;o>>=1){qa+=__shfl_xor_sync(full,qa,o);qb+=__shfl_xor_sync(full,qb,o);}if(lane==0){s_red[warp]=qa;s_red[4+warp]=qb;}__syncthreads();const float ca=wa*rsqrtf((s_red[0]+s_red[1]+s_red[2]+s_red[3])*(1.f/4096.f)+1e-8f);const float cb=wb*rsqrtf((s_red[4]+s_red[5]+s_red[6]+s_red[7])*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i){acc[j][i]+=ca*va[j][i];acc[j][i]+=cb*vb[j][i];}__syncthreads();}else{__nv_bfloat16*ya=yb+sa*4096;uint4 ra[4];
#pragma unroll
for(int j=0;j<4;++j)ra[j]=__ldcg(reinterpret_cast<const uint4*>(ya+j*1024));const float wa=__shfl_sync(full,wl,sa);
#pragma unroll
for(int j=0;j<4;++j)__stcg(reinterpret_cast<uint4*>(ya+j*1024),z4);float va[4][8];
#pragma unroll
for(int j=0;j<4;++j)cxT16_t16z3_unpack8(ra[j],va[j]);float qa=0.f;
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i)qa+=va[j][i]*va[j][i];
#pragma unroll
for(int o=16;o>0;o>>=1)qa+=__shfl_xor_sync(full,qa,o);if(lane==0)s_red[warp]=qa;__syncthreads();const float ca=wa*rsqrtf((s_red[0]+s_red[1]+s_red[2]+s_red[3])*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]+=ca*va[j][i];__syncthreads();}}}if(tid<8&&((live>>tid)&1u))rc[tid]=0;__nv_bfloat16*op=out+(size_t)t*4096+tid*8;
#pragma unroll
for(int j=0;j<4;++j){__nv_bfloat162 b0=__floats2bfloat162_rn(acc[j][0],acc[j][1]);__nv_bfloat162 b1=__floats2bfloat162_rn(acc[j][2],acc[j][3]);__nv_bfloat162 b2=__floats2bfloat162_rn(acc[j][4],acc[j][5]);__nv_bfloat162 b3=__floats2bfloat162_rn(acc[j][6],acc[j][7]);uint4 o;o.x=*reinterpret_cast<uint32_t*>(&b0);o.y=*reinterpret_cast<uint32_t*>(&b1);o.z=*reinterpret_cast<uint32_t*>(&b2);o.w=*reinterpret_cast<uint32_t*>(&b3);*reinterpret_cast<uint4*>(op+j*1024)=o;}}__global__ void __launch_bounds__(CXB_NTH,4)cxT16_t16z3_fused(const uint8_t*__restrict__ w13,const float*__restrict__ gs13,const uint8_t*__restrict__ w2,const float*__restrict__ gs2,const __nv_bfloat16*__restrict__ pnw,const __nv_bfloat16*x,const int*ids,int npairs,int id_start,int w_start,__nv_bfloat16*inter,__nv_bfloat16*ybh,int*meta,int*g1cnt,int*rtcnt,const float*tw,__nv_bfloat16*out,uint32_t m16,uint32_t m20,int trig){extern __shared__ __align__(1024)uint8_t smem[];__shared__ uint8_t s_list[32][CXB_TOKMAX];__shared__ int s_ie[32],s_im[32],s_io[32];__shared__
unsigned s_wm[4];__shared__ int s_unit;__shared__ int s_wc[4][32];__shared__ float s_gs[64];__shared__ int rows_s[CXB_TOKMAX],rid_s[CXB_TOKMAX];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const unsigned full=0xffffffffu;const unsigned ltm=(1u<<lane)-1u;const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);const uint32_t sbase=(sw+1023u)&~1023u;const bool late=blockIdx.x>=3*(gridDim.x>>2);const int p0=warp*32+lane;int graw=0;if(p0<npairs)graw=ids[p0];float gsv=0.f;if(tid<64)gsv=tid<32?gs13[w_start+tid]:gs2[w_start+tid-32];if(tid<8){const int nl=(npairs>>3)*64;const int li=(int)blockIdx.x+tid*(int)gridDim.x;if(li<nl)asm volatile("prefetch.global.L2 [%0];"::"l"(reinterpret_cast<const char*>(x)+(size_t)li*128));}else if(tid<12&&blockIdx.x==gridDim.x-1){const int li=tid-8;if(li*128<npairs*4)asm volatile("prefetch.global.L2 [%0];"::"l"(reinterpret_cast<const char*>(tw)+(size_t)li*128));}if(tid==32&&!late)s_unit=cxT16_t16z3_claim(meta+1);cxT16_t16z3_pdl_wait();if(trig==1)asm volatile("griddepcontrol.launch_dependents;"
:::"memory");int ev;unsigned bits=0u;{int e=(p0<npairs)?graw-id_start:-1;if(e<0||e>=32)e=-1;ev=e;if(e>=0)bits|=1u<<e;}{const unsigned wm=__reduce_or_sync(full,bits);if(lane==0)s_wm[warp]=wm;}s_wc[warp][lane]=0;__syncwarp();int my_r;{const unsigned mm=__match_any_sync(full,ev);my_r=__popc(mm&ltm);if(ev>=0&&my_r==0)s_wc[warp][ev]=__popc(mm);}if(tid<64)s_gs[tid]=gsv;__syncthreads();const unsigned emask=s_wm[0]|s_wm[1]|s_wm[2]|s_wm[3];const int ni=__popc(emask);const int n1=ni*64;int run=0;
#pragma unroll
for(int b=0;b<4;++b)run+=s_wc[b][lane];int rank;{const int key=(run<<5)|(31-lane);unsigned eq=full,gt=0u;
#pragma unroll
for(int bit=10;bit>=0;--bit){const bool mb=(key>>bit)&1;const unsigned bb=__ballot_sync(full,mb);if(mb)eq&=bb;else{gt|=eq&bb;eq&=~bb;}}rank=__popc(gt);}bool pre=false;if(!late){const int u0=s_unit;if(u0<n1){const int it0=u0>>6,ht0=u0&63;const unsigned own=__ballot_sync(full,run>0&&rank==it0);const int src=__ffs(own)-1;const int m0=__shfl_sync(full,run,src);const int eg0=w_start+src;const uint32_t ss0=cxT16_t16z3_ss(m0);const uint8_t*tb0=w13+((size_t)eg0*32+(ht0>>1))*CXB_NCHUNK*CXB_WCHUNK;
#pragma unroll
for(int st=0;st<CXB_S-1;++st)cxT16_t16z3_load_w(sbase,ss0,tb0,ht0&1,st,st,tid);pre=true;}}__syncthreads();if(tid<32){int rr=0;
#pragma unroll
for(int b=0;b<4;++b){const int c=s_wc[b][tid];s_wc[b][tid]=rr;rr+=c;}int inc=rr;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(full,inc,o);if(tid>=o)inc+=v;}if(rr>0){s_ie[rank]=tid;s_im[rank]=min(rr,CXB_TOKMAX);s_io[rank]=inc-rr;}}__syncthreads();if(ev>=0){const int pos=s_wc[warp][ev]+my_r;if(pos<CXB_TOKMAX)s_list[ev][pos]=(uint8_t)(warp*32+lane);}__syncthreads();if(late){if(tid==0){if(ni<=CXB_KSN){int head;while(true){asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(head):"l"(meta+1):"memory");if(head>=ni*64||head==0)break;__nanosleep(32);}}s_unit=cxT16_t16z3_claim(meta+1);}__syncthreads();}const int iB=ni-min(CXB_NL8,ni);const int iA=ni<=CXB_KSN?0:iB-min(CXB_NL4,iB);const int nA=iA*64,nB=nA+(iB-iA)*128;const int nu=n1+nB+(ni-iB)*256;int rel_slot=-1;int pend_rt=0,pend_amt=0;while(true){if(pend_amt){__threadfence();cxT16_t16z3_red_addn(rtcnt+pend_rt,pend_amt);pend_amt=0;}const int u=s_unit;if(u>=nu)break;const bool g2=u>=n1;int item,ht,kq,ncs=CXB_NCHUNK;if(g2){const int uu=u-n1;int rem;if(uu<nA){item=uu>>6;rem=uu&63;ncs=16;}else if(uu<nB){const int v=uu-nA;item=iA+(v>>7);rem=v&127;
ncs=8;}else{const int v=uu-nB;item=iB+(v>>8);rem=v&255;ncs=4;}kq=rem>>5;ht=rem&31;}else{item=u>>6;ht=u&63;kq=0;}const int tile=ht>>1,h=ht&1;const int e=s_ie[item],m=s_im[item],ob=s_io[item];const int eg=w_start+e;const uint8_t*tb=g2?w2+((size_t)eg*16+tile)*CXB_NCHUNK*CXB_WCHUNK:w13+((size_t)eg*32+tile)*CXB_NCHUNK*CXB_WCHUNK;const int c0=g2?kq*ncs:0;if(!pre&&(warp==1||warp==2)){const uint32_t ssu=cxT16_t16z3_ss(m);const int pt=tid-32;
#pragma unroll
for(int st=0;st<CXB_S-1;++st)cxT16_t16z3_load_w64(sbase,ssu,tb,h,c0+st,st,pt);}pre=false;if(tid==0&&rel_slot>=0){__threadfence();cxT16_t16z3_red_add(g1cnt+rel_slot);rel_slot=-1;}const float gsc=s_gs[g2?32+e:e];if(tid<CXB_TOKMAX){const int r=tid<m?(int)s_list[e][tid]:-1;rid_s[tid]=r;rows_s[tid]=tid<m?(g2?(ob+tid):(r>>3)):-1;}if(g2){if(tid<CXB_NGRP){const int glo=c0>>2,ghi=(c0+ncs)>>2;if(tid>=glo&&tid<ghi){const int*cp=g1cnt+item*CXB_NGRP+tid;while(cxT16_t16z3_ld_acquire(cp)<CXB_GTGT)__nanosleep(32);}}__syncthreads();}else{__syncthreads();}const __nv_bfloat16*act=g2?(const __nv_bfloat16*)inter:x;cxT16_t16z3_run_unit(g2,tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,smem,inter,ybh,pnw,meta+1,&s_unit,m16,m20,ncs);if(g2){const int pi=tid-96;if(pi>=0&&pi<m){pend_rt=rid_s[pi];pend_amt=ncs;}}else{__syncthreads();if(tid==0)rel_slot=item*CXB_NGRP+(ht>>3);}__syncthreads();}if(tid==0&&rel_slot>=0){__threadfence();cxT16_t16z3_red_add(g1cnt+rel_slot);rel_slot=-1;}int xo=0;{const int wt=s_unit-nu;if(wt<(npairs>>3)){if(tid==
0){asm volatile("fence.acq_rel.gpu;":::"memory");xo=cxT16_t16z3_atom_addn(meta+2,1);}cxT16_t16z3_worker(wt,ybh,tw,ids,id_start,out,rtcnt,&s_wc[2][0]);}else if(tid==0){asm volatile("fence.acq_rel.gpu;":::"memory");xo=cxT16_t16z3_atom_addn(meta+2,1);}}if(tid==0&&xo==(int)gridDim.x-1){asm volatile("fence.acq_rel.gpu;":::"memory");meta[1]=0;
#pragma unroll 4
for(int i=0;i<64;++i)reinterpret_cast<int4*>(g1cnt)[i]=make_int4(0,0,0,0);meta[2]=0;}cxT16_t16z3_wait<0>();}static bool cxT16_t16z3_attr=false;static int cxT16_t16z3_sms=132;void cxT16_t16z3_run(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor pnw,torch::Tensor inter,torch::Tensor ybh,torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor rtcnt,torch::Tensor out,int64_t id_start,int64_t w_start,int64_t trig){auto stream=at::cuda::getCurrentCUDAStream();const int T=x.size(0);const int npairs=T*8;TORCH_CHECK(T >= 1 && T <= 16, "cxT16_t16z3 path supports T <= 16");TORCH_CHECK(g1cnt.numel() >= 256, "cxT16_t16z3 needs 256 group counters");TORCH_CHECK(rtcnt.numel() >= 128, "cxT16_t16z3 needs 128 route counters");TORCH_CHECK(ybh.numel() >= (int64_t)npairs * 4096, "cxT16_t16z3 y workspace too small");TORCH_CHECK(ybh.element_size() == 2, "cxT16_t16z3 y workspace must be a 16-bit view");TORCH_CHECK(gs13.numel() >= w_start + 32 && gs2.numel() >= w_start + 32, "cxT16_t16z3 global scales");
if(!cxT16_t16z3_attr){cudaFuncSetAttribute(cxT16_t16z3_fused,cudaFuncAttributeMaxDynamicSharedMemorySize,CXB_SMEM);cudaFuncSetAttribute(cxT16_t16z3_fused,cudaFuncAttributePreferredSharedMemoryCarveout,100);int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&cxT16_t16z3_sms,cudaDevAttrMultiProcessorCount,dev);cxT16_t16z3_attr=true;}TORCH_CHECK(cxT16_t16z3_sms * 4 - 8 >= T, "fold: every token needs an overshoot ticket");cxT16_t16z3_fused<<<cxT16_t16z3_sms*4-8,CXB_NTH,CXB_SMEM,stream>>>((const uint8_t*)w13.data_ptr(),(const float*)gs13.data_ptr(),(const uint8_t*)w2.data_ptr(),(const float*)gs2.data_ptr(),(const __nv_bfloat16*)pnw.data_ptr(),(const __nv_bfloat16*)x.data_ptr(),(const int*)ids.data_ptr(),npairs,(int)id_start,(int)w_start,(__nv_bfloat16*)inter.data_ptr(),(__nv_bfloat16*)ybh.data_ptr(),(int*)meta.data_ptr(),(int*)g1cnt.data_ptr(),(int*)rtcnt.data_ptr(),(const float*)tw.data_ptr(),(__nv_bfloat16*)out.data_ptr(),16u,1048576u,(int)trig);}
"""
cxT16_t16z3_CPP__T16=r"""
#include <torch/extension.h>
void cxT16_t16z3_run(torch::Tensor x,torch::Tensor ids,torch::Tensor tw,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor pnw,torch::Tensor inter,torch::Tensor ybh,torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor rtcnt,torch::Tensor out,int64_t id_start,int64_t w_start,int64_t trig);
"""
cxT16_t16z3_HOLD__T16=[None]
def cxT16_t16z3_ext__T16():
 if cxT16_t16z3_HOLD__T16[0]is None:
  from torch.utils.cpp_extension import load_inline
  cxT16_t16z3_HOLD__T16[0]=load_inline(name="cxT16_t16z3_t16b_438698_s5et_v1",cpp_sources=cxT16_t16z3_CPP__T16,cuda_sources=cxT16_t16z3_CUDA__T16,functions=["cxT16_t16z3_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],verbose=False)
 return cxT16_t16z3_HOLD__T16[0]
def _cx_s1_ok__T16(c):
 if not isinstance(c,dict):
  return c is not None
 if c.get("ok")is False:
  return False
 return all(_cx_s1_ok__T16(v)for v in c.values()if isinstance(v,dict)and "ok"in v)
def cxT16_t16z3_trig_mode__T16():
 a=globals().get("IID_OPT_SMALL",{}).get("T16_trigger_at","end")
 if a not in("end","start"):
  raise ValueError("IID_OPT_SMALL['T16_trigger_at'] must be 'end' or 'start', got %r"%(a,))
 return 1 if a=="start"else 0
def cand_prepare_T16(weights,state):
 cxT16_t16z3_trig_mode__T16()
 if not state.get("large_ok",False):
  return state
 t=cxT16_t16z3_torch__T16
 e=state.setdefault("cxT16",{})
 if not state.get("large_ok",False)or "large"not in state:
  e["t16z3"]={"ok":False}
  return state
 b=weights["w13"].device
 a=state.get("cxT16",{}).get("t16f")
 if a is not None and a.get("ok",False):
  meta,g1cnt,rtcnt,ybuf=a["meta"],a["g1cnt"],a["rtcnt"],a["ybuf"]
  pnw=a["pnw"]
 else:
  meta=t.zeros(4,dtype=t.int32,device=b)
  g1cnt=t.zeros(256,dtype=t.int32,device=b)
  rtcnt=t.zeros(256,dtype=t.int32,device=b)
  ybuf=t.zeros((128,4096),dtype=t.float32,device=b)
  pnw=weights["post_expert_norm"].to(t.bfloat16).contiguous()
 e["t16z3"]={"ok":True,"meta":meta,"g1cnt":g1cnt,"rtcnt":rtcnt,"ybuf":ybuf,"pnw":pnw,"ybf":ybuf.view(t.bfloat16),"ext":cxT16_t16z3_ext__T16(),}
 t.cuda.synchronize()
 return state
def cand_run_T16(data,state):
 if "cxT16"not in state or not _cx_s1_ok__T16(state["cxT16"])or data["config"]["local_count"]!=32:
  return _ds_base_kernel_fn(data,state)
 t=cxT16_t16z3_torch__T16
 C=state.get("cxT16",{}).get("t16z3")
 cfg=data["config"]
 if C is None or not C.get("ok",False)or "large"not in state:
  raise RuntimeError("cxT16_t16z3 path requires the MOE_LARGE packing (positive normal E4M3 block scales)")
 start,c=int(cfg["local_start"]),int(cfg["local_count"])
 if c!=32:
  raise ValueError("cxT16_t16z3 path requires 32 local experts")
 L=state["large"]
 x=data["hidden_states"].contiguous()
 T=x.shape[0]
 if T>16:
  raise ValueError("cxT16_t16z3 path requires T <= 16")
 h=x.device
 n=T*8
 a=data["topk_ids"]
 if a.dtype!=t.int32:
  a=a.to(t.int32)
 a=a.contiguous()
 b=data["topk_weights"]
 if b.dtype!=t.float32:
  b=b.float()
 b=b.contiguous()
 e=t.empty((n,4096),dtype=t.bfloat16,device=h)
 out=t.empty((T,4096),dtype=t.bfloat16,device=h)
 m=cxT16_t16z3_trig_mode__T16()
 C["ext"].cxT16_t16z3_run(x,a,b,L["w13"],L["gs13"],L["w2"],L["gs2"],C["pnw"],e,C["ybf"],C["meta"],C["g1cnt"],C["rtcnt"],out,start,start,m)
 return out
IID_OPT_SMALL['T1']=True
IID_OPT_SMALL['T1_trigger']=True
IID_OPT_SMALL['T1_trigger_at']='start'
IID_OPT_SMALL['T1_pdl']=True
IID_OPT_SMALL['T8_fused_pdl']=True
import torch
from torch.utils.cpp_extension import load_inline as _cxpoolrt8h80b10a_load_inline
CXPOOLRT8H80b10a_POOLRT8_CUDA=r'''
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace cxp{

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint4 ld_w(const uint4*p){
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
return r;
}
__device__ __forceinline__ float4 ld_w4f(const float*p){
float4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
:"=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w):"l"(p));
return r;
}
__device__ __forceinline__ void cp_async16(void*smem,const void*gmem){
const uint32_t s=static_cast<uint32_t>(__cvta_generic_to_shared(smem));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(s),"l"(gmem):"memory");
}
__device__ __forceinline__ void cp_async_wait_all(){asm volatile("cp.async.wait_all;":::"memory");}
__device__ __forceinline__ void pdl_wait(){asm volatile("griddepcontrol.wait;":::"memory");}
__device__ __forceinline__ void pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
__device__ __forceinline__ void bar_named(int id,int n){
asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");
}
__device__ __forceinline__ void mma16816(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

constexpr int KDIM=8192;

__global__ void __launch_bounds__(512,1)cxpoolrt8h80b10a_poolrt8_gemv(const uint4*__restrict__ Wp,const bf16*X,int ldx,
const float*__restrict__ RW,const float*R,int ldr,
bf16*Y,float*part){
__shared__ float red[8][32][9];
__shared__ __align__(16)float xs[8*512];
const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int b=blockIdx.x;
if(warp<8){
const int g=lane>>2,t=lane&3;
const uint4*wp=Wp+(size_t)(b*8+warp)*(16*256)+lane;
const bf16*xp=X+(size_t)g*ldx+warp*1024+8*t;
uint4 wb[2][8];
uint4 xb[2][2];
#pragma unroll
for(int i=0;i<2;i++)
#pragma unroll
for(int q=0;q<8;q++)wb[i][q]=ld_w(wp+i*256+q*32);
pdl_wait();
#pragma unroll
for(int i=0;i<2;i++){
xb[i][0]=__ldcg(reinterpret_cast<const uint4*>(xp+i*64));
xb[i][1]=__ldcg(reinterpret_cast<const uint4*>(xp+i*64+32));
}
pdl_trigger();
float acc[2][4];
#pragma unroll
for(int tt=0;tt<2;tt++)acc[tt][0]=acc[tt][1]=acc[tt][2]=acc[tt][3]=0.f;
#pragma unroll
for(int c0=0;c0<16;c0+=2){
#pragma unroll
for(int i=0;i<2;i++){
const uint32_t*xg=reinterpret_cast<const uint32_t*>(&xb[i][0]);
#pragma unroll
for(int tt=0;tt<2;tt++){
const uint32_t*ag=reinterpret_cast<const uint32_t*>(&wb[i][tt*4]);
const uint32_t*a8=reinterpret_cast<const uint32_t*>(&wb[i][tt*4+2]);
#pragma unroll
for(int kk=0;kk<4;kk++)
mma16816(acc[tt],ag[2*kk],a8[2*kk],ag[2*kk+1],a8[2*kk+1],xg[2*kk],xg[2*kk+1]);
}
const int cn=c0+i+2;
if(cn<16){
#pragma unroll
for(int q=0;q<8;q++)wb[i][q]=ld_w(wp+cn*256+q*32);
xb[i][0]=__ldcg(reinterpret_cast<const uint4*>(xp+cn*64));
xb[i][1]=__ldcg(reinterpret_cast<const uint4*>(xp+cn*64+32));
}
}
}
#pragma unroll
for(int tt=0;tt<2;tt++){
red[warp][16*tt+g][2*t]=acc[tt][0];
red[warp][16*tt+g][2*t+1]=acc[tt][1];
red[warp][16*tt+g+8][2*t]=acc[tt][2];
red[warp][16*tt+g+8][2*t+1]=acc[tt][3];
}
bar_named(1,256);
const int tid=threadIdx.x;
const int r=tid&31,tok=tid>>5;
float sum=0.f;
#pragma unroll
for(int w=0;w<8;w++)sum+=red[w][r][tok];
Y[(size_t)tok*4096+b*32+r]=__float2bfloat16_rn(sum);
}else{
const int rwp=warp-8,tid=threadIdx.x-256;
const int rg=b>>4,s=b&15;
const int row0=rg*32+rwp*4;
float4 w[4][4];
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int j=0;j<4;j++)
w[r][j]=ld_w4f(RW+(size_t)(row0+r)*KDIM+s*512+j*128+lane*4);
pdl_wait();
for(int v=tid;v<8*128;v+=256){
const int tk=v>>7,c=v&127;
cp_async16(xs+tk*512+c*4,R+(size_t)tk*ldr+s*512+c*4);
}
cp_async_wait_all();
bar_named(2,256);
pdl_trigger();
float a[4][8];
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int tk=0;tk<8;tk++)a[r][tk]=0.f;
#pragma unroll
for(int tk=0;tk<8;tk++){
#pragma unroll
for(int j=0;j<4;j++){
const float4 xv=*reinterpret_cast<const float4*>(xs+tk*512+j*128+lane*4);
#pragma unroll
for(int r=0;r<4;r++){
a[r][tk]=fmaf(w[r][j].x,xv.x,a[r][tk]);
a[r][tk]=fmaf(w[r][j].y,xv.y,a[r][tk]);
a[r][tk]=fmaf(w[r][j].z,xv.z,a[r][tk]);
a[r][tk]=fmaf(w[r][j].w,xv.w,a[r][tk]);
}
}
}
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int tk=0;tk<8;tk++)
#pragma unroll
for(int off=16;off>0;off>>=1)a[r][tk]+=__shfl_xor_sync(0xffffffffu,a[r][tk],off);
float val=0.f;
#pragma unroll
for(int r=0;r<4;r++)
#pragma unroll
for(int tk=0;tk<8;tk++)
if(lane==r*8+tk)val=a[r][tk];
const int rr=lane>>3,tk=lane&7;
part[(size_t)(s*8+tk)*256+row0+rr]=val;
}
}

__global__ void __launch_bounds__(256)cxpoolrt8h80b10a_poolrt8_norm_route(const bf16*Y,const uint4*__restrict__ PW,
const float*part,const float*__restrict__ bias,
const int*start,bf16*out,float*rw,int*rids,
int*rlocal){
__shared__ float ssum[8];
__shared__ float sc_s[256];
__shared__ float bs_s[256];
const int t=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
uint4 wv[2];
wv[0]=ld_w(PW+tid);
wv[1]=ld_w(PW+tid+256);
const float bv=bias[tid];
pdl_wait();
const uint4*yrow=reinterpret_cast<const uint4*>(Y+(size_t)t*4096);
uint4 yv[2];
yv[0]=__ldcg(yrow+tid);
yv[1]=__ldcg(yrow+tid+256);
float lg=0.f;
#pragma unroll
for(int s=0;s<16;s++)lg+=__ldcg(part+(size_t)(s*8+t)*256+tid);
float xf[2][8];
float ss=0.f;
#pragma unroll
for(int j=0;j<2;j++){
const uint32_t*u=reinterpret_cast<const uint32_t*>(&yv[j]);
#pragma unroll
for(int m=0;m<4;m++){
uint32_t uu=u[m];
__nv_bfloat162 h=*reinterpret_cast<__nv_bfloat162*>(&uu);
float2 f=__bfloat1622float2(h);
xf[j][2*m]=f.x;
xf[j][2*m+1]=f.y;
ss=fmaf(f.x,f.x,ss);
ss=fmaf(f.y,f.y,ss);
}
}
#pragma unroll
for(int off=16;off>0;off>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,off);
if(lane==0)ssum[warp]=ss;
const float sc=1.0f/(1.0f+expf(-lg*0.1767766952966369f));
sc_s[tid]=sc;
bs_s[tid]=sc+bv;
__syncthreads();
float total=0.f;
#pragma unroll
for(int w=0;w<8;w++)total+=ssum[w];
const float rstd=rsqrtf(total/4096.0f+1e-5f);
uint4*orow=reinterpret_cast<uint4*>(out+(size_t)t*4096);
#pragma unroll
for(int j=0;j<2;j++){
const uint32_t*wu=reinterpret_cast<const uint32_t*>(&wv[j]);
uint4 o;
uint32_t*ou=reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for(int m=0;m<4;m++){
uint32_t ww=wu[m];
float2 wf=__bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&ww));
const float n0=__bfloat162float(__float2bfloat16_rn(xf[j][2*m]*rstd));
const float n1=__bfloat162float(__float2bfloat16_rn(xf[j][2*m+1]*rstd));
__nv_bfloat162 rr=__floats2bfloat162_rn(n0*wf.x,n1*wf.y);
ou[m]=*reinterpret_cast<uint32_t*>(&rr);
}
orow[tid+j*256]=o;
}
if(warp==0){
const int st=__ldcg(start);
float scv[8];
unsigned key[8];
#pragma unroll
for(int i=0;i<8;i++){
const int e=lane+32*i;
scv[i]=sc_s[e];
const unsigned u=__float_as_uint(bs_s[e]);
key[i]=(u&0x80000000u)?~u:(u|0x80000000u);
}
float picked=0.f,tot=0.f;
int myid=0;
#pragma unroll
for(int k=0;k<8;k++){
unsigned lmax=key[0];
#pragma unroll
for(int i=1;i<8;i++)lmax=max(lmax,key[i]);
const unsigned best=__reduce_max_sync(0xffffffffu,lmax);
int lidx=0x7fffffff;
#pragma unroll
for(int i=7;i>=0;i--)
if(key[i]==best)lidx=lane+32*i;
const int bidx=(int)__reduce_min_sync(0xffffffffu,(unsigned)lidx);
float bsv=0.f;
#pragma unroll
for(int i=0;i<8;i++)
if(lane+32*i==bidx){bsv=scv[i];key[i]=0u;}
bsv=__shfl_sync(0xffffffffu,bsv,bidx&31);
tot+=bsv;
if(lane==k){picked=bsv;myid=bidx;}
}
if(lane<8){
rw[t*8+lane]=picked/(tot+1e-15f);
rids[t*8+lane]=myid;
const int loc=(myid-st+256)%256;
rlocal[t*8+lane]=loc<32?loc:-1;
}
}
}

}

void cxpoolrt8h80b10a_poolrt8_run(torch::Tensor X,torch::Tensor R,torch::Tensor Wp,torch::Tensor RW,torch::Tensor PW,
torch::Tensor bias,torch::Tensor start,torch::Tensor part,torch::Tensor Y,torch::Tensor out,
torch::Tensor rw,torch::Tensor rids,torch::Tensor rlocal,bool pdl){
TORCH_CHECK(X.size(0) == 8 && X.size(1) == 8192 && X.stride(1) == 1 && X.stride(0) % 8 == 0);
TORCH_CHECK(R.size(0) == 8 && R.size(1) == 8192 && R.stride(1) == 1 && R.stride(0) % 4 == 0);
TORCH_CHECK(R.scalar_type() == torch::kFloat32 && RW.scalar_type() == torch::kFloat32);
TORCH_CHECK(RW.size(0) == 256 && RW.size(1) == 8192 && RW.is_contiguous());
TORCH_CHECK(Wp.numel() == (int64_t)4096 * 8192 && PW.numel() == 4096 && bias.numel() == 256);
TORCH_CHECK(part.numel() >= 16 * 8 * 256);
cudaStream_t stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=pdl?1:0;

cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(128);
cfg.blockDim=dim3(512);
cfg.dynamicSmemBytes=0;
cfg.stream=stream;
cfg.attrs=attr;
cfg.numAttrs=1;
const uint4*wp=reinterpret_cast<const uint4*>(Wp.data_ptr());
const cxp::bf16*xp=reinterpret_cast<const cxp::bf16*>(X.data_ptr());
const float*rwp=RW.data_ptr<float>();
const float*rp=R.data_ptr<float>();
cxp::bf16*yp=reinterpret_cast<cxp::bf16*>(Y.data_ptr());
float*pp=part.data_ptr<float>();
int ldx=(int)X.stride(0),ldr=(int)R.stride(0);
cudaLaunchKernelEx(&cfg,cxp::cxpoolrt8h80b10a_poolrt8_gemv,wp,xp,ldx,rwp,rp,ldr,yp,pp);

cudaLaunchAttribute attr2[1];
attr2[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr2[0].val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg2={};
cfg2.gridDim=dim3(8);
cfg2.blockDim=dim3(256);
cfg2.dynamicSmemBytes=0;
cfg2.stream=stream;
cfg2.attrs=attr2;
cfg2.numAttrs=1;
const cxp::bf16*ycp=yp;
const uint4*pwp=reinterpret_cast<const uint4*>(PW.data_ptr());
const float*pcp=pp;
const float*bp=bias.data_ptr<float>();
const int*sp=start.data_ptr<int>();
cxp::bf16*op=reinterpret_cast<cxp::bf16*>(out.data_ptr());
cudaLaunchKernelEx(&cfg2,cxp::cxpoolrt8h80b10a_poolrt8_norm_route,ycp,pwp,pcp,bp,sp,op,rw.data_ptr<float>(),
rids.data_ptr<int>(),rlocal.data_ptr<int>());
}
'''
CXPOOLRT8H80b10a_POOLRT8_CPP=r'''
void cxpoolrt8h80b10a_poolrt8_run(torch::Tensor X, torch::Tensor R, torch::Tensor Wp, torch::Tensor RW, torch::Tensor PW,
                    torch::Tensor bias, torch::Tensor start, torch::Tensor part, torch::Tensor Y, torch::Tensor out,
                    torch::Tensor rw, torch::Tensor rids, torch::Tensor rlocal, bool pdl);
'''
_cxpoolrt8h80b10a_poolrt8_ext=_pb_defer('_cxpoolrt8h80b10a_poolrt8_ext',_cxpoolrt8h80b10a_load_inline,name="cxpoolrt8h80b10a_poolrt8_ext",cpp_sources=CXPOOLRT8H80b10a_POOLRT8_CPP,cuda_sources=CXPOOLRT8H80b10a_POOLRT8_CUDA,functions=["cxpoolrt8h80b10a_poolrt8_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False)
def cand_prepare_poolrt8_w58099673062(weights,state):
 w=state["dense"]["pooler"]
 assert w.shape==(4096,8192)and w.dtype==torch.bfloat16
 a=w.contiguous().view(128,2,2,8,8,16,2,4,8).permute(0,4,5,1,2,6,3,7,8).contiguous()
 state["cxpoolrt8h80b10a_pool8_w"]=a.view(-1)
 state["cxpoolrt8h80b10a_pool8_part"]=torch.zeros(16*8*256,dtype=torch.float32,device=w.device)
 state["cxpoolrt8h80b10a_pool8_bias"]=state["router_bias"].float().contiguous()
 state["cxpoolrt8h80b10a_pool8_pw"]=state["pre_expert_w"].to(torch.bfloat16).contiguous()
 state["cxpoolrt8h80b10a_pool8_rw"]=state["router"].float().contiguous()
 torch.cuda.synchronize()
def cand_run_poolrt8_w58099673062(ffn_input,router_input,local_start,state):
 x=ffn_input
 if not(x.stride(1)==1 and x.stride(0)%8==0 and x.data_ptr()%16==0):
  x=x.contiguous()
 r=router_input
 if not(r.stride(1)==1 and r.stride(0)%4==0 and r.data_ptr()%16==0):
  r=r.contiguous()
 a=x.device
 tokens=x.shape[0]
 y=torch.empty((tokens,4096),device=a,dtype=torch.bfloat16)
 out=torch.empty((tokens,4096),device=a,dtype=torch.bfloat16)
 g=torch.empty((tokens,8),device=a,dtype=torch.float32)
 c=torch.empty((tokens,8),device=a,dtype=torch.int32)
 b=torch.empty((tokens,8),device=a,dtype=torch.int32)
 _cxpoolrt8h80b10a_poolrt8_ext.cxpoolrt8h80b10a_poolrt8_run(x,r,state["cxpoolrt8h80b10a_pool8_w"],state["cxpoolrt8h80b10a_pool8_rw"],state["cxpoolrt8h80b10a_pool8_pw"],state["cxpoolrt8h80b10a_pool8_bias"],local_start,state["cxpoolrt8h80b10a_pool8_part"],y,out,g,c,b,True)
 return out,g,c,b
_IID_ROUTES[('poolrt',8)]=(cand_prepare_poolrt8_w58099673062,cand_run_poolrt8_w58099673062)
import torch as cxbnd1256hce3e39_torch
import triton as cxbnd1256hce3e39_triton
import triton.language as cxbnd1256hce3e39_tl
@cxbnd1256hce3e39_triton.jit
def cxbnd1256hce3e39_bnd1_kernel(BRANCH,STREAM,OUTPUT,NEW_STREAM,ROUTER,ALPHA,BETA,PRE_WEIGHT,POST_EPS:cxbnd1256hce3e39_tl.constexpr,PRE_EPS:cxbnd1256hce3e39_tl.constexpr,HAS_ROUTER:cxbnd1256hce3e39_tl.constexpr,CHANNEL_GATE:cxbnd1256hce3e39_tl.constexpr,H:cxbnd1256hce3e39_tl.constexpr,):
 row=cxbnd1256hce3e39_tl.program_id(0)
 d=cxbnd1256hce3e39_tl.arange(0,H)
 if CHANNEL_GATE:
  alpha=cxbnd1256hce3e39_tl.load(ALPHA+d).to(cxbnd1256hce3e39_tl.float32)
  beta=cxbnd1256hce3e39_tl.load(BETA+d).to(cxbnd1256hce3e39_tl.float32)
 else:
  alpha=cxbnd1256hce3e39_tl.load(ALPHA).to(cxbnd1256hce3e39_tl.float32)
  beta=cxbnd1256hce3e39_tl.load(BETA).to(cxbnd1256hce3e39_tl.float32)
 pre_weight=cxbnd1256hce3e39_tl.load(PRE_WEIGHT+d).to(cxbnd1256hce3e39_tl.float32)
 branch=cxbnd1256hce3e39_tl.load(BRANCH+row*H+d).to(cxbnd1256hce3e39_tl.float32)
 post_sum=cxbnd1256hce3e39_tl.sum(branch*branch,0)
 post_inv=cxbnd1256hce3e39_tl.rsqrt(post_sum/H+POST_EPS)
 normed_branch=(branch*post_inv).to(cxbnd1256hce3e39_tl.bfloat16).to(cxbnd1256hce3e39_tl.float32)
 stream=cxbnd1256hce3e39_tl.load(STREAM+row*H+d).to(cxbnd1256hce3e39_tl.float32)
 updated=alpha*stream+beta*normed_branch
 cxbnd1256hce3e39_tl.store(NEW_STREAM+row*H+d,updated)
 pre_sum=cxbnd1256hce3e39_tl.sum(updated*updated,0)
 pre_inv=cxbnd1256hce3e39_tl.rsqrt(pre_sum/H+PRE_EPS)
 normalized=(updated*pre_inv)*pre_weight
 cxbnd1256hce3e39_tl.store(OUTPUT+row*H+d,normalized)
 if HAS_ROUTER:
  cxbnd1256hce3e39_tl.store(ROUTER+row*H+d,normalized)
def cand_prepare_bnd1256_w49311752088(weights,state):
 a=state["attn_boundary"]
 a._ensure_cached_weights(cxbnd1256hce3e39_torch.bfloat16)
 state["cxbnd1256hce3e39_bnd1_weights"]=(a._cc_alpha,a._cc_beta,a._cc_pre_weight,)
 state["cxbnd1256hce3e39_bnd1_eps"]=(float(a._post_norm.eps),float(a._pre_norm.eps),)
def cand_run_bnd1256_w49311752088(branch,stream,want_router,state):
 c,m,j=state["cxbnd1256hce3e39_bnd1_weights"]
 g,h=state["cxbnd1256hce3e39_bnd1_eps"]
 e=cxbnd1256hce3e39_torch.empty_like(branch)
 a=cxbnd1256hce3e39_torch.empty_like(stream)
 b=cxbnd1256hce3e39_torch.empty_like(stream)if want_router else None
 cxbnd1256hce3e39_bnd1_kernel[(branch.shape[0],)](branch,stream,e,a,b if want_router else a,c,m,j,POST_EPS=g,PRE_EPS=h,HAS_ROUTER=want_router,CHANNEL_GATE=c.numel()!=1,H=8192,num_warps=8,num_stages=1,enable_fp_fusion=False,)
 return e,a,b
_IID_ROUTES[('bnd1',256)]=(cand_prepare_bnd1256_w49311752088,cand_run_bnd1256_w49311752088)
import torch as cxbnd2256hd5d73b_torch
from torch.utils.cpp_extension import load_inline as cxbnd2256hd5d73b_load_inline
cxbnd2256hd5d73b_cpp=r"""
void cxbnd2256hd5d73b_configure_cuda();
void cxbnd2256hd5d73b_run_cuda(torch::Tensor branch, torch::Tensor stream,
                 torch::Tensor post, torch::Tensor pre,
                 torch::Tensor alpha, torch::Tensor beta,
                 torch::Tensor output, torch::Tensor updated,
                 double post_eps, double pre_eps);
"""
cxbnd2256hd5d73b_cuda=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdint.h>

__device__ __forceinline__ void cxbnd2256hd5d73b_load_b8(
const __nv_bfloat16*p,float*v){
uint4 packed=*reinterpret_cast<const uint4*>(p);
const __nv_bfloat16*b=
reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
for(int j=0;j<8;++j)
v[j]=__bfloat162float(b[j]);
}

__device__ __forceinline__ void cxbnd2256hd5d73b_load_f8(const float*p,float*v){
float4 a=*reinterpret_cast<const float4*>(p);
float4 b=*reinterpret_cast<const float4*>(p+4);
v[0]=a.x;v[1]=a.y;v[2]=a.z;v[3]=a.w;
v[4]=b.x;v[5]=b.y;v[6]=b.z;v[7]=b.w;
}

__device__ __forceinline__ void cxbnd2256hd5d73b_store_f8(float*p,const float*v){
*reinterpret_cast<float4*>(p)=
make_float4(v[0],v[1],v[2],v[3]);
*reinterpret_cast<float4*>(p+4)=
make_float4(v[4],v[5],v[6],v[7]);
}

__device__ __forceinline__ void cxbnd2256hd5d73b_store_b8(
__nv_bfloat16*p,const float*v){
uint4 packed;
__nv_bfloat16*b=reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
for(int j=0;j<8;++j)
b[j]=__float2bfloat16_rn(v[j]);
*reinterpret_cast<uint4*>(p)=packed;
}

__device__ __forceinline__ float cxbnd2256hd5d73b_round_b(float v){
return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ void cxbnd2256hd5d73b_cp_async_16(
float*dst,const float*src){
const unsigned int cxbnd2256hd5d73b_shared_addr=
static_cast<unsigned int>(__cvta_generic_to_shared(dst));
asm volatile(
"cp.async.cg.shared.global [%0], [%1], 16;"
:
:"r"(cxbnd2256hd5d73b_shared_addr),"l"(src)
:"memory");
}

__device__ __forceinline__ void cxbnd2256hd5d73b_cp_async_wait_all(){
asm volatile("cp.async.wait_all;":::"memory");
}

__device__ __forceinline__ void cxbnd2256hd5d73b_reduce_pair(
float&a,float&b,float*scratch){
const int lane=threadIdx.x&31;
const int warp=threadIdx.x>>5;
const int nwarps=blockDim.x>>5;
#pragma unroll
for(int d=16;d;d>>=1){
a+=__shfl_down_sync(0xffffffffu,a,d);
b+=__shfl_down_sync(0xffffffffu,b,d);
}
if(lane==0){
scratch[warp]=a;
scratch[nwarps+warp]=b;
}
__syncthreads();

a=lane<nwarps?scratch[lane]:0.0f;
b=lane<nwarps?scratch[nwarps+lane]:0.0f;
#pragma unroll
for(int d=16;d;d>>=1){
a+=__shfl_down_sync(0xffffffffu,a,d);
b+=__shfl_down_sync(0xffffffffu,b,d);
}
a=__shfl_sync(0xffffffffu,a,0);
b=__shfl_sync(0xffffffffu,b,0);
}

__global__ void __launch_bounds__(1024)cxbnd2256hd5d73b_boundary_pair(
const __nv_bfloat16*branch,const float*stream,
const __nv_bfloat16*post,const __nv_bfloat16*pre,
const float*alpha,const float*beta,
__nv_bfloat16*output,float*updated,
float post_eps,float pre_eps){
constexpr int H=8192;
constexpr int PACKS=1;
__shared__ float cxbnd2256hd5d73b_scratch[2][64];
extern __shared__ unsigned char cxbnd2256hd5d73b_dynamic_shared[];
float*cxbnd2256hd5d73b_stream_tile=reinterpret_cast<float*>(cxbnd2256hd5d73b_dynamic_shared);

float pw[PACKS][8],nw[PACKS][8];
float av[PACKS][8],bv[PACKS][8];
float x[2][PACKS][8];

#pragma unroll
for(int p=0;p<PACKS;++p){
const int c=(threadIdx.x+p*1024)*8;
cxbnd2256hd5d73b_load_b8(post+c,pw[p]);
cxbnd2256hd5d73b_load_b8(pre+c,nw[p]);
cxbnd2256hd5d73b_load_f8(alpha+c,av[p]);
cxbnd2256hd5d73b_load_f8(beta+c,bv[p]);
}

asm volatile("griddepcontrol.wait;":::"memory");

#pragma unroll
for(int r=0;r<2;++r){
const int row=blockIdx.x*2+r;
#pragma unroll
for(int p=0;p<PACKS;++p){
const int c=(threadIdx.x+p*1024)*8;
cxbnd2256hd5d73b_cp_async_16(
cxbnd2256hd5d73b_stream_tile+r*H+c,
stream+row*H+c);
cxbnd2256hd5d73b_cp_async_16(
cxbnd2256hd5d73b_stream_tile+r*H+c+4,
stream+row*H+c+4);
}
}

float sums[2]={0.0f,0.0f};
#pragma unroll
for(int r=0;r<2;++r){
const int row=blockIdx.x*2+r;
#pragma unroll
for(int p=0;p<PACKS;++p){
const int c=(threadIdx.x+p*1024)*8;
cxbnd2256hd5d73b_load_b8(branch+row*H+c,x[r][p]);
#pragma unroll
for(int j=0;j<8;++j){
const float v=cxbnd2256hd5d73b_round_b(x[r][p][j]*pw[p][j]);
x[r][p][j]=v;
sums[r]=fmaf(v,v,sums[r]);
}
}
}

cxbnd2256hd5d73b_reduce_pair(sums[0],sums[1],cxbnd2256hd5d73b_scratch[0]);
const float post_inv[2]={
rsqrtf(sums[0]/H+post_eps),
rsqrtf(sums[1]/H+post_eps)
};

cxbnd2256hd5d73b_cp_async_wait_all();

sums[0]=sums[1]=0.0f;
#pragma unroll
for(int r=0;r<2;++r){
const int row=blockIdx.x*2+r;
#pragma unroll
for(int p=0;p<PACKS;++p){
const int c=(threadIdx.x+p*1024)*8;
float sv[8];
cxbnd2256hd5d73b_load_f8(cxbnd2256hd5d73b_stream_tile+r*H+c,sv);
#pragma unroll
for(int j=0;j<8;++j){
const float normed=cxbnd2256hd5d73b_round_b(x[r][p][j]*post_inv[r]);
const float residual=av[p][j]*sv[j];
const float s=__fadd_rn(
residual,__fmul_rn(bv[p][j],normed));
x[r][p][j]=s;
sums[r]=fmaf(s,s,sums[r]);
}
cxbnd2256hd5d73b_store_f8(updated+row*H+c,x[r][p]);
}
}

cxbnd2256hd5d73b_reduce_pair(sums[0],sums[1],cxbnd2256hd5d73b_scratch[1]);
const float pre_inv[2]={
rsqrtf(sums[0]/H+pre_eps),
rsqrtf(sums[1]/H+pre_eps)
};

#pragma unroll
for(int r=0;r<2;++r){
const int row=blockIdx.x*2+r;
#pragma unroll
for(int p=0;p<PACKS;++p){
const int c=(threadIdx.x+p*1024)*8;
#pragma unroll
for(int j=0;j<8;++j)
x[r][p][j]=(x[r][p][j]*pre_inv[r])*nw[p][j];
cxbnd2256hd5d73b_store_b8(output+row*H+c,x[r][p]);
}
}

asm volatile("griddepcontrol.launch_dependents;":::"memory");
}

void cxbnd2256hd5d73b_configure_cuda(){
const int cxbnd2256hd5d73b_dynamic_bytes=2*8192*static_cast<int>(sizeof(float));
const cudaError_t cxbnd2256hd5d73b_err=cudaFuncSetAttribute(
cxbnd2256hd5d73b_boundary_pair,
cudaFuncAttributeMaxDynamicSharedMemorySize,
cxbnd2256hd5d73b_dynamic_bytes);
TORCH_CHECK(cxbnd2256hd5d73b_err == cudaSuccess, cudaGetErrorString(cxbnd2256hd5d73b_err));
}

void cxbnd2256hd5d73b_run_cuda(torch::Tensor branch,torch::Tensor stream,
torch::Tensor post,torch::Tensor pre,
torch::Tensor alpha,torch::Tensor beta,
torch::Tensor output,torch::Tensor updated,
double post_eps,double pre_eps){
cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(128);
cfg.blockDim=dim3(1024);
cfg.dynamicSmemBytes=2*8192*static_cast<int>(sizeof(float));
cfg.stream=at::cuda::getCurrentCUDAStream();

cudaLaunchAttribute attr{};
attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed=1;
cfg.attrs=&attr;
cfg.numAttrs=1;

const cudaError_t err=cudaLaunchKernelEx(
&cfg,cxbnd2256hd5d73b_boundary_pair,
reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()),
stream.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(post.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(pre.data_ptr()),
alpha.data_ptr<float>(),beta.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
updated.data_ptr<float>(),float(post_eps),float(pre_eps));
TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
"""
cxbnd2256hd5d73b_ext=None
def cand_prepare_bnd2256_w59964490009(weights,state):
 global cxbnd2256hd5d73b_ext
 if cxbnd2256hd5d73b_ext is None:
  cxbnd2256hd5d73b_ext=cxbnd2256hd5d73b_load_inline(name="cxbnd2256hd5d73b_bnd2_pair1024_asyncstream",cpp_sources=cxbnd2256hd5d73b_cpp,cuda_sources=cxbnd2256hd5d73b_cuda,functions=["cxbnd2256hd5d73b_configure_cuda","cxbnd2256hd5d73b_run_cuda"],extra_cflags=["-O3"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a",],verbose=False,)
  cxbnd2256hd5d73b_ext.cxbnd2256hd5d73b_configure_cuda()
 a=state["ffn_boundary"]
 state["cxbnd2256hd5d73b_bnd2_pair_weights"]=(a._cc_post_weight,a._cc_pre_weight,a._cc_alpha,a._cc_beta,float(a._post_norm.eps),float(a._pre_norm.eps),)
def cand_run_bnd2256_w59964490009(branch,stream,want_router,state):
 assert branch.shape==(256,8192)and not want_router
 g,h,c,e,m,j=(state["cxbnd2256hd5d73b_bnd2_pair_weights"])
 b=cxbnd2256hd5d73b_torch.empty_like(branch)
 a=cxbnd2256hd5d73b_torch.empty_like(stream)
 cxbnd2256hd5d73b_ext.cxbnd2256hd5d73b_run_cuda(branch,stream,g,h,c,e,b,a,m,j,)
 return b,a,None
_IID_ROUTES[('bnd2',256)]=(cand_prepare_bnd2256_w59964490009,cand_run_bnd2256_w59964490009)
@triton.jit
def cxbnd2128hae6089_bnd2_t128_kernel(BRANCH,STREAM,OUT,NEW_STREAM,POST_W,PRE_W,ALPHA,BETA,H:tl.constexpr,):
 row=tl.program_id(0)
 d=tl.arange(0,H)
 branch=tl.load(BRANCH+row*H+d).to(tl.float32)
 post_w=tl.load(POST_W+d).to(tl.float32)
 pre_w=tl.load(PRE_W+d).to(tl.float32)
 alpha=tl.load(ALPHA+d).to(tl.float32)
 beta=tl.load(BETA+d).to(tl.float32)
 stream=tl.load(STREAM+row*H+d).to(tl.float32)
 post_input=(branch*post_w).to(tl.bfloat16).to(tl.float32)
 post_sum_sq=tl.sum(post_input*post_input,axis=0)
 post_rstd=tl.rsqrt(post_sum_sq/H+1.0e-8)
 normed_branch=(post_input*post_rstd).to(tl.bfloat16).to(tl.float32)
 new_stream=alpha*stream+beta*normed_branch
 tl.store(NEW_STREAM+row*H+d,new_stream)
 pre_sum_sq=tl.sum(new_stream*new_stream,axis=0)
 pre_rstd=tl.rsqrt(pre_sum_sq/H+1.0e-5)
 result=(new_stream*pre_rstd)*pre_w
 tl.store(OUT+row*H+d,result.to(tl.bfloat16))
def cand_prepare_bnd2128_w54911601065(weights,state):
 a=state["ffn_boundary"]
 a._ensure_cached_weights(torch.bfloat16)
 state["cxbnd2128hae6089_bnd2_post_w"]=a._cc_post_weight
 state["cxbnd2128hae6089_bnd2_pre_w"]=a._cc_pre_weight
 state["cxbnd2128hae6089_bnd2_alpha"]=a._cc_alpha
 state["cxbnd2128hae6089_bnd2_beta"]=a._cc_beta
def cand_run_bnd2128_w54911601065(branch,stream,want_router,state):
 out=torch.empty_like(branch)
 a=torch.empty_like(stream)
 cxbnd2128hae6089_bnd2_t128_kernel[(128,)](branch,stream,out,a,state["cxbnd2128hae6089_bnd2_post_w"],state["cxbnd2128hae6089_bnd2_pre_w"],state["cxbnd2128hae6089_bnd2_alpha"],state["cxbnd2128hae6089_bnd2_beta"],8192,num_warps=16,num_stages=1,)
 return out,a,None
_IID_ROUTES[('bnd2',128)]=(cand_prepare_bnd2128_w54911601065,cand_run_bnd2128_w54911601065)
import torch
from torch.utils.cpp_extension import load_inline as _cxbnd21hf840f0_load_inline
CXBND21Hf840f0_BND2_CUDA=r'''
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace cxb2{

__device__ __forceinline__ uint4 ldnc16(const void*p){
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
return r;
}

__device__ __forceinline__ float bflo(uint32_t u){return __uint_as_float(u<<16);}
__device__ __forceinline__ float bfhi(uint32_t u){return __uint_as_float(u&0xffff0000u);}
__device__ __forceinline__ float rbf(float x){return __bfloat162float(__float2bfloat16_rn(x));}

__global__ void __launch_bounds__(128)cxbnd21hf840f0_bnd2_kernel(const uint4*__restrict__ P,const __nv_bfloat16*branch,
const float*stream,__nv_bfloat16*out,float*ns,
float post_eps,float pre_eps){
__shared__ float wsum[4][4];
__shared__ __align__(16)float parts[16][4];
__shared__ __align__(8)uint64_t bar;
const int tid=threadIdx.x;
uint32_t rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(rank));
const int row=blockIdx.x/16;
const uint32_t bar_addr=static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
if(tid==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar_addr):"memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar_addr),"r"(15*16):"memory");
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");

const int g=(int)rank*128+tid;
const uint4 pa=ldnc16(P+(size_t)g*3);
const uint4 pb=ldnc16(P+(size_t)g*3+1);
const uint4 pw=ldnc16(P+(size_t)g*3+2);
const size_t base=(size_t)row*8192+(size_t)g*4;
if((tid&7)==0)asm volatile("prefetch.global.L2 [%0];"::"l"(stream+base));
asm volatile("griddepcontrol.wait;":::"memory");
const uint2 bv=__ldcg(reinterpret_cast<const uint2*>(branch+base));
const float4 sv=__ldcg(reinterpret_cast<const float4*>(stream+base));
asm volatile("griddepcontrol.launch_dependents;":::"memory");

const float al[4]={__uint_as_float(pa.x),__uint_as_float(pa.y),__uint_as_float(pa.z),__uint_as_float(pa.w)};
const float be[4]={__uint_as_float(pb.x),__uint_as_float(pb.y),__uint_as_float(pb.z),__uint_as_float(pb.w)};
const float qw[4]={bflo(pw.x),bfhi(pw.x),bflo(pw.y),bfhi(pw.y)};
const float rw[4]={bflo(pw.z),bfhi(pw.z),bflo(pw.w),bfhi(pw.w)};
const float br[4]={bflo(bv.x),bfhi(bv.x),bflo(bv.y),bfhi(bv.y)};
const float sr[4]={sv.x,sv.y,sv.z,sv.w};

float v[4],res[4];
float b=0.f,r=0.f,c=0.f,q=0.f;
#pragma unroll
for(int i=0;i<4;i++){
v[i]=rbf(br[i]*qw[i]);
res[i]=al[i]*sr[i];
const float sb=be[i]*v[i];
b=fmaf(v[i],v[i],b);
r=fmaf(res[i],res[i],r);
c=fmaf(res[i],sb,c);
q=fmaf(sb,sb,q);
}
#pragma unroll
for(int off=16;off>0;off>>=1){
b+=__shfl_xor_sync(0xffffffffu,b,off);
r+=__shfl_xor_sync(0xffffffffu,r,off);
c+=__shfl_xor_sync(0xffffffffu,c,off);
q+=__shfl_xor_sync(0xffffffffu,q,off);
}
const int lane=tid&31,warp=tid>>5;
if(lane==0){wsum[warp][0]=b;wsum[warp][1]=r;wsum[warp][2]=c;wsum[warp][3]=q;}
__syncthreads();
float4 tot;
tot.x=((wsum[0][0]+wsum[1][0])+wsum[2][0])+wsum[3][0];
tot.y=((wsum[0][1]+wsum[1][1])+wsum[2][1])+wsum[3][1];
tot.z=((wsum[0][2]+wsum[1][2])+wsum[2][2])+wsum[3][2];
tot.w=((wsum[0][3]+wsum[1][3])+wsum[2][3])+wsum[3][3];

asm volatile("barrier.cluster.wait.aligned;":::"memory");
if(tid<16&&tid!=(int)rank){
const uint32_t ldst=static_cast<uint32_t>(__cvta_generic_to_shared(&parts[rank][0]));
uint32_t rdst,rbar;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rdst):"r"(ldst),"r"(tid));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rbar):"r"(bar_addr),"r"(tid));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(rdst),"f"(tot.x),"f"(tot.y),"f"(tot.z),"f"(tot.w),"r"(rbar):"memory");
}
{
uint32_t ready=0;
while(!ready){
asm volatile("{\n\t.reg .pred p;\n\t"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
"selp.b32 %0, 1, 0, p;\n\t}"
:"=r"(ready):"r"(bar_addr):"memory");
}
}
const int sl=lane&15;
float4 p=(sl==(int)rank)?tot:*reinterpret_cast<const float4*>(&parts[sl][0]);
#pragma unroll
for(int off=8;off>0;off>>=1){
p.x+=__shfl_xor_sync(0xffffffffu,p.x,off);
p.y+=__shfl_xor_sync(0xffffffffu,p.y,off);
p.z+=__shfl_xor_sync(0xffffffffu,p.z,off);
p.w+=__shfl_xor_sync(0xffffffffu,p.w,off);
}
const float B=__shfl_sync(0xffffffffu,p.x,0);
const float R=__shfl_sync(0xffffffffu,p.y,0);
const float C=__shfl_sync(0xffffffffu,p.z,0);
const float Q=__shfl_sync(0xffffffffu,p.w,0);
const float inv=1.0f/8192.0f;
const float post_rstd=rsqrtf(B*inv+post_eps);
const float pre_sum=fmaf(post_rstd,fmaf(post_rstd,Q,2.0f*C),R);
const float pre_rstd=rsqrtf(fmaxf(pre_sum,0.0f)*inv+pre_eps);

float up[4];
__nv_bfloat16 ob[4];
#pragma unroll
for(int i=0;i<4;i++){
const float nb=rbf(v[i]*post_rstd);
up[i]=fmaf(be[i],nb,res[i]);
ob[i]=__float2bfloat16_rn(up[i]*pre_rstd*rw[i]);
}
uint2 o;
o.x=(uint32_t)__bfloat16_as_ushort(ob[0])|((uint32_t)__bfloat16_as_ushort(ob[1])<<16);
o.y=(uint32_t)__bfloat16_as_ushort(ob[2])|((uint32_t)__bfloat16_as_ushort(ob[3])<<16);
*reinterpret_cast<uint2*>(out+base)=o;
*reinterpret_cast<float4*>(ns+base)=make_float4(up[0],up[1],up[2],up[3]);
}

}

void cxbnd21hf840f0_bnd2_run(torch::Tensor P,torch::Tensor branch,torch::Tensor stream,torch::Tensor out,torch::Tensor ns,
double post_eps,double pre_eps,bool pdl){
const int T=branch.size(0);
TORCH_CHECK(branch.size(1) == 8192 && stream.size(1) == 8192 && branch.is_contiguous() && stream.is_contiguous());
static bool configured=false;
if(!configured){
cudaFuncSetAttribute(cxb2::cxbnd21hf840f0_bnd2_kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
configured=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(T*16);
cfg.blockDim=dim3(128);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=16;
attr[0].val.clusterDim.y=1;
attr[0].val.clusterDim.z=1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed=pdl?1:0;
cfg.attrs=attr;
cfg.numAttrs=2;
cudaLaunchKernelEx(&cfg,cxb2::cxbnd21hf840f0_bnd2_kernel,
reinterpret_cast<const uint4*>(P.data_ptr()),
reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()),
reinterpret_cast<const float*>(stream.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
reinterpret_cast<float*>(ns.data_ptr()),
(float)post_eps,(float)pre_eps);
}
'''
CXBND21Hf840f0_BND2_CPP=r'''
void cxbnd21hf840f0_bnd2_run(torch::Tensor P, torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor ns,
                 double post_eps, double pre_eps, bool pdl);
'''
_cxbnd21hf840f0_bnd2_ext=_pb_defer('_cxbnd21hf840f0_bnd2_ext',_cxbnd21hf840f0_load_inline,name="cxbnd21hf840f0_bnd2_t1_pack",cpp_sources=CXBND21Hf840f0_BND2_CPP,cuda_sources=CXBND21Hf840f0_BND2_CUDA,functions=["cxbnd21hf840f0_bnd2_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False)
def cand_prepare_bnd21_w55764802034(weights,state):
 c=state["ffn_boundary"]
 c._ensure_cached_weights(torch.bfloat16)
 g=c._cc_alpha.reshape(-1).float().contiguous()
 j=c._cc_beta.reshape(-1).float().contiguous()
 e=c._cc_post_weight.reshape(-1).to(torch.bfloat16).contiguous()
 h=c._cc_pre_weight.reshape(-1).to(torch.bfloat16).contiguous()
 assert g.numel()==8192 and j.numel()==8192 and e.numel()==8192 and h.numel()==8192
 a=g.view(torch.int32).reshape(2048,4)
 b=j.view(torch.int32).reshape(2048,4)
 q=e.view(torch.int16).reshape(2048,4).contiguous().view(torch.int32).reshape(2048,2)
 t=h.view(torch.int16).reshape(2048,4).contiguous().view(torch.int32).reshape(2048,2)
 m=torch.cat((a,b,q,t),dim=1).contiguous()
 state["cxbnd21hf840f0_bnd2_pack"]=m
 state["cxbnd21hf840f0_bnd2_eps"]=(float(c._post_norm.eps),float(c._pre_norm.eps))
 torch.cuda.synchronize()
def cand_run_bnd21_w55764802034(branch,stream,want_router,state):
 branch=branch.contiguous()
 stream=stream.contiguous()
 out=torch.empty_like(branch)
 a=torch.empty_like(stream)
 b,c=state["cxbnd21hf840f0_bnd2_eps"]
 _cxbnd21hf840f0_bnd2_ext.cxbnd21hf840f0_bnd2_run(state["cxbnd21hf840f0_bnd2_pack"],branch,stream,out,a,b,c,True)
 return out,a,None
_IID_ROUTES[('bnd2',1)]=(cand_prepare_bnd21_w55764802034,cand_run_bnd21_w55764802034)
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import tma,mbarrier,fence_async_shared,warpgroup_mma, \
 warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as s3c_TD
s3c_red4c=gl.constexpr("""{
red.global.add.v4.f32 [$4], {$8, $9, $10, $11};
mov.b32 $0, 0;
mov.b32 $1, 0;
mov.b32 $2, 0;
mov.b32 $3, 0;
}""")
@gluon.jit
def s3c_cons_f32(cid:gl.constexpr,xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 gl.static_assert(H==2)
 gl.static_assert(S>1)
 NCT:gl.constexpr=NC
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 rl:gl.constexpr=gl.BlockedLayout([4,1],[16,2],[1,4],[0,1])
 G1:gl.constexpr=gl.BlockedLayout([EB*BT//128],[32],[4],[0])
 f1:gl.constexpr=gl.SwizzledSharedLayout(vec=1,per_phase=1,max_phase=1,order=[0])
 RBY:gl.constexpr=KE*2
 PPH:gl.constexpr=max(1,128//RBY)
 MPH:gl.constexpr=min(128,RBY)//16
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 c0:gl.constexpr=cid
 ro=pn*(64*NCT)+64*c0+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 addr=OADDR+offs.to(gl.int64)*4
 cptr=CNT+pn
 ii=gl.arange(0,EB*BT,layout=G1)
 ie=ii//BT
 it_=ii%BT
 xrow=BT*c0+it_
 xflat=xs._reinterpret(gl.bfloat16,[H*SA*BT*64],f1)
 kflat=ksm._reinterpret(gl.int32,[NC*NIT*EB],f1)
 gflat=xgk._reinterpret(gl.bfloat16,[2*BT*NC*KE],f1)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 racc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 ZR:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
 for i in gl.static_range(STAGES):
  rws.index(2*i+cid).slice(16,16).store(gl.zeros([16,64],gl.bfloat16,layout=ZR))
  rws.index(2*i+cid).slice(32,32).store(gl.zeros([32,64],gl.bfloat16,layout=ZR))
 fence_async_shared()
 gl.barrier()
 for j in range(0,NIT-1):
  s=j%STAGES
  mbarrier.wait(ready.index(s),(j//STAGES)&1)
  g=kflat.gather((c0*NIT+j)*EB+ie,0)
  kl=g&255
  ts=g>>8
  idx=((s*H+(kl>>6))*BT+it_)*64+((((kl&63)>>3)^(it_&7))<<3)+(kl&7)
  xv=xflat.gather(idx,0)
  dst=xrow*KE+((((ts>>3)^((xrow//PPH)%MPH)))<<3)+(ts&7)
  dst=gl.where(ts<KE,dst,BT*NC*KE+ii)
  w0=cx_rp_dec_pooler32h(wl,wn,s,c0,0,NCT,2,base,tl_l,flat,la,1)
  w1=cx_rp_dec_pooler32h(wl,wn,s,c0,1,NCT,2,base,tl_l,flat,la,1)
  acc=warpgroup_mma(w0,xs.index(2*s).permute([1,0]),acc,is_async=True)
  acc=warpgroup_mma(w1,xs.index(2*s+1).permute([1,0]),acc,is_async=True)
  racc=warpgroup_mma(rws.index(2*s+cid),xs.index(2*s+cid).permute([1,0]),racc,is_async=True)
  acc,w0,w1,racc=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0,w1,racc])
  gflat.scatter(xv,dst,0)
  mbarrier.arrive(empty.index(s),count=1)
  if DLY>0:
   if cid==0:
    if j==NIT-DLY:
     mbarrier.arrive(prog,count=1)
 jl:gl.constexpr=NIT-1
 sl:gl.constexpr=jl%STAGES
 g=kflat.gather((c0*NIT+jl)*EB+ie,0)
 kl=g&255
 ts=g>>8
 idx=((sl*H+(kl>>6))*BT+it_)*64+((((kl&63)>>3)^(it_&7))<<3)+(kl&7)
 dst=xrow*KE+((((ts>>3)^((xrow//PPH)%MPH)))<<3)+(ts&7)
 dst=gl.where(ts<KE,dst,BT*NC*KE+ii)
 mbarrier.wait(ready.index(sl),(jl//STAGES)&1)
 xv=xflat.gather(idx,0)
 w0=cx_rp_dec_pooler32h(wl,wn,sl,c0,0,NCT,2,base,tl_l,flat,la,1)
 w1=cx_rp_dec_pooler32h(wl,wn,sl,c0,1,NCT,2,base,tl_l,flat,la,1)
 acc=warpgroup_mma(w0,xs.index(2*sl).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma(w1,xs.index(2*sl+1).permute([1,0]),acc,is_async=True)
 racc=warpgroup_mma(rws.index(2*sl+cid),xs.index(2*sl+cid).permute([1,0]),racc,is_async=True)
 acc,w0,w1,racc=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0,w1,racc])
 gl.inline_asm_elementwise(cx_pz_keep_pooler32s45a,"=r,r",[w0],dtype=gl.bfloat16,is_pure=False,pack=2)
 gl.inline_asm_elementwise(cx_pz_keep_pooler32s45a,"=r,r",[w1],dtype=gl.bfloat16,is_pure=False,pack=2)
 gflat.scatter(xv,dst,0)
 fence_async_shared()
 gl.barrier()
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dh.slice(64*c0,64),xgk.slice(BT*c0,BT).permute([1,0]),acc)
 acc=warpgroup_mma(dl.slice(64*c0,64),xgk.slice(BT*c0,BT).permute([1,0]),acc)
 mbarrier.arrive(empty.index(sl),count=1)
 acc=acc*SC
 v=gl.convert_layout(acc,rl)
 mbarrier.wait(zb,0)
 gl.inline_asm_elementwise(s3c_red4c,"=r,=r,=r,=r,l,l,l,l,r,r,r,r",[addr,v],dtype=gl.int32,is_pure=False,pack=4)
 er=gl.expand_dims(gl.arange(0,64,layout=gl.SliceLayout(1,acc_l)),1)
 et=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(0,acc_l)),0)
 gl.atomic_add(LG+et*256+pn*8+(er%8),racc,mask=(er<16)&(et>=0),sem='relaxed')
 gl.barrier()
 gl.atomic_add(cptr,1,sem='relaxed')
@gluon.jit
def s3c_c0_f32(xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 s3c_cons_f32(0,xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)
@gluon.jit
def s3c_c1_f32(xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr):
 s3c_cons_f32(1,xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)
@gluon.jit
def s3c_exc_f32(EK,EW,O,LG,CNT,dh,dl,excb,zb,prog,v0,pn,sp,N:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,KE:gl.constexpr,NC:gl.constexpr,MODE:gl.constexpr,DLY:gl.constexpr,ESC:gl.constexpr):
 gl.static_assert(DLY>0)
 RB:gl.constexpr=64*NC
 if MODE==0 or MODE==11 or MODE==20:
  TPW1:gl.constexpr=32 if KE>=32 else KE
  L:gl.constexpr=gl.BlockedLayout([1,1],[32//TPW1,TPW1],[2,1],[1,0])
  zero=gl.zeros([16,KE],gl.bfloat16,layout=L)
  e=gl.arange(0,KE,layout=gl.SliceLayout(0,L))
  for c in gl.static_range(NC):
   eb=((pn*S+sp)*NC+c)*KE
   ek=gl.load(EK+eb+e)
   ewv=gl.load(EW+eb+e)
   real=ewv.to(gl.float32)!=v0
   placeholder=(gl.full([KE],-ESC,gl.float32,layout=gl.SliceLayout(0,L))*v0).to(gl.bfloat16)
   dhv=gl.where(real,placeholder,0.0).to(gl.bfloat16)
   dlv=gl.where(real,ewv.to(gl.float32)*ESC,0.0).to(gl.bfloat16)
   dhe=gl.expand_dims(dhv,0)
   dle=gl.expand_dims(dlv,0)
   rlx=gl.expand_dims(ek>>16,0)
   for r0 in gl.static_range(0,64,16):
    rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
    hit=rows==rlx
    dh.slice(c*64+r0,16).store(gl.where(hit,dhe,zero))
    dl.slice(c*64+r0,16).store(gl.where(hit,dle,zero))
  fence_async_shared()
  gl.barrier()
  mbarrier.arrive(excb,count=1)
 if DLY>0:
  if S>1:
   if sp==0:
    mbarrier.wait(prog,0)
    Z2:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[2,1],[1,0])
    zc2=gl.expand_dims(gl.arange(0,RB,layout=gl.SliceLayout(0,Z2)),0)
    zero_o2=gl.zeros([4,RB],gl.float32,layout=Z2)
    for t0 in gl.static_range(0,BT,4):
     t2=gl.expand_dims(t0+gl.arange(0,4,layout=gl.SliceLayout(1,Z2)),1)
     gl.store(O+t2*N+pn*RB+zc2,zero_o2)
    ZL:gl.constexpr=gl.BlockedLayout([1,4],[16,2],[2,1],[1,0])
    zt=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(1,ZL)),1)
    ze=gl.expand_dims(gl.arange(0,8,layout=gl.SliceLayout(0,ZL)),0)
    gl.store(LG+zt*256+pn*8+ze,gl.zeros([BT,8],gl.float32,layout=ZL))
    gl.barrier()
    gl.atomic_add(CNT+pn,64-NC*S,sem='release')
 if S>1:
  A:gl.constexpr=64-NC*S
  cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  while(cv&63)<A:
   cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  gl.barrier()
  mbarrier.arrive(zb,count=1)
@gluon.jit
def s3c_load_f32(xdesc,ldesc,ndesc,rdesc,xs,wl,wn,rws,ready,empty,q0,pn,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr):
 NB:gl.constexpr=H*BT*64*2+3*H*NC*2048+H*2048
 RW:gl.constexpr=16*H*NC+8*H*NC
 rot=(pn*ROT)%NIT
 for it in range(STAGES,NIT):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  q=q0+(it+rot)%NIT
  r=(it*G+gid)*RW
  tma.async_load(ldesc,[r,0],ready.index(s),wl.index(s))
  tma.async_load(ndesc,[r+16*H*NC,0],ready.index(s),wn.index(s))
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(s),xs.index(H*s+h))
   tma.async_load(rdesc,[((it*G+gid)*H+h)*16,0],ready.index(s),rws.index(H*s+h).slice(0,16))
@gluon.jit
def s3c_k_f32(xdesc,ldesc,ndesc,gdesc,rdesc,EK,EW,O,OADDR,LG,CNT,v0,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,SA:gl.constexpr,NC:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,EB:gl.constexpr,KE:gl.constexpr,DLY:gl.constexpr,SC:gl.constexpr,ESC:gl.constexpr):
 s2b_gdc_launch()
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 NCT:gl.constexpr=NC
 KB2:gl.constexpr=K//(64*H)
 NIT:gl.constexpr=KB2//S
 NT:gl.constexpr=N//(64*NCT)
 G:gl.constexpr=NT*S
 gl.static_assert(KB2%S==0)
 gl.static_assert(NIT>=STAGES)
 gl.static_assert(SA>=STAGES)
 q0=sp*NIT
 gid=sp*NT+pn
 xs=gl.allocate_shared_memory(gl.bfloat16,[H*SA,BT,64],xdesc.layout)
 wl=gl.allocate_shared_memory(gl.uint8,[SA,16*H*NCT,256],ldesc.layout)
 wn=gl.allocate_shared_memory(gl.uint8,[SA,8*H*NCT,256],ndesc.layout)
 rws=gl.allocate_shared_memory(gl.bfloat16,[H*STAGES,64,64],xdesc.layout)
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,KE*2),element_bitwidth=16,rank=2)
 dh=gl.allocate_shared_memory(gl.bfloat16,[64*NCT,KE],d_l)
 dl=gl.allocate_shared_memory(gl.bfloat16,[64*NCT,KE],d_l)
 xgk=gl.allocate_shared_memory(gl.bfloat16,[2*BT*NCT,KE],d_l)
 ksm=gl.allocate_shared_memory(gl.int32,[1,NC*NIT*EB],gdesc.layout)
 ready=gl.allocate_shared_memory(gl.int64,[SA,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[SA,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 prog=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 NB:gl.constexpr=H*BT*64*2+3*H*NCT*2048+H*2048
 RW:gl.constexpr=16*H*NCT+8*H*NCT
 rot=(pn*ROT)%NIT
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  fence_async_shared()
  q=q0+(i+rot)%NIT
  r=(i*G+gid)*RW
  if i<1:
   if i==0:
    mbarrier.expect(ready.index(i),NB+NC*NIT*EB*4)
    tma.async_load(gdesc,[pn*S+sp,0],ready.index(i),ksm)
   else:
    mbarrier.expect(ready.index(i),NB)
   tma.async_load(ldesc,[r,0],ready.index(i),wl.index(i))
   tma.async_load(ndesc,[r+16*H*NCT,0],ready.index(i),wn.index(i))
   for h in gl.static_range(H):
    tma.async_load(rdesc,[((i*G+gid)*H+h)*16,0],ready.index(i),rws.index(H*i+h).slice(0,16))
 s2b_gdc_wait()
 for i in gl.static_range(STAGES):
  q=q0+(i+rot)%NIT
  r=(i*G+gid)*RW
  if i>=1:
   mbarrier.expect(ready.index(i),NB)
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(i),xs.index(H*i+h))
  if i>=1:
   tma.async_load(ldesc,[r,0],ready.index(i),wl.index(i))
   tma.async_load(ndesc,[r+16*H*NCT,0],ready.index(i),wn.index(i))
   for h in gl.static_range(H):
    tma.async_load(rdesc,[((i*G+gid)*H+h)*16,0],ready.index(i),rws.index(H*i+h).slice(0,16))
 for i in gl.static_range(STAGES,SA):
  mbarrier.init(ready.index(i),count=1)
 for i in gl.static_range(SA):
  mbarrier.init(empty.index(i),count=NC)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 mbarrier.init(prog,count=1)
 fence_async_shared()
 gl.warp_specialize([(s3c_c0_f32,(xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)),(s3c_c1_f32,(xs,wl,wn,dh,dl,xgk,ksm,rws,ready,empty,excb,zb,prog,OADDR,LG,CNT,pn,BASE7,N,BT,S,STAGES,SA,NC,H,NIT,EB,KE,DLY,SC)),(s3c_load_f32,(xdesc,ldesc,ndesc,rdesc,xs,wl,wn,rws,ready,empty,q0,pn,gid,G,BT,STAGES,NCT,ROT,H,NIT)),(s3c_exc_f32,(EK,EW,O,LG,CNT,dh,dl,excb,zb,prog,v0,pn,sp,N,BT,S,KE,NC,20,DLY,ESC))],[4,1,2],[REGS,40,XREGS])
def s3c_pack_router_tiles(w32,st):
 e=st['cfg']
 n,k=st['n'],st['k']
 NC,H,S,ROT=e['NC'],e['H'],e['S'],e['ROT']
 b=n//(64*NC)
 a=k//(64*H)//S
 assert b*8==w32.shape[0]==256 and w32.shape[1]==k
 g=w32.to(torch.bfloat16)
 lo=(w32-g.float()).to(torch.bfloat16)
 t=torch.stack([g.view(b,8,k),lo.view(b,8,k)],1).reshape(b,16,k//64,64)
 c=w32.device
 u=torch.arange(a,device=c).view(a,1,1,1)
 y=torch.arange(S,device=c).view(1,S,1,1)
 j=torch.arange(b,device=c).view(1,1,b,1)
 h=torch.arange(H,device=c).view(1,1,1,H)
 q=y*a+(u+(j*ROT)%a)%a
 x=(q*H+h).expand(a,S,b,H).reshape(-1)
 m=j.expand(a,S,b,H).reshape(-1)
 return t[m,:,x].reshape(-1,64).contiguous()
def s3c_launch_f32(x,S3,out,lg):
 st=S3['st']
 a=st['cfg']
 n,k=st['n'],st['k']
 A=-st['base7']%8
 E=4.0**A
 b=s3c_TD.from_tensor(x,[32,64],st['xlay'])
 s3c_k_f32[(n//(64*a['NC']),a['S'])](b,st['ldesc'],st['ndesc'],st['gdesc'],S3['rdesc'],st['ek3'],st['ew3'],out,out.data_ptr(),lg,S3['cnt'],st['v0'],st['base7']+A,n,k,32,a['S'],a['ST'],a['SA'],a['NC'],a['REGS'],a['XREGS'],a['ROT'],a['H'],st['eb'],st['ke'],a['DLY'],st['SC']/E,E,launch_pdl=True,num_warps=4)
def s3c_prepare_f32(weights,state):
 try:
  _s3c_prepare_f32_body(weights,state)
 except Exception:
  state.pop('s3c_f32',None)
  torch.cuda.synchronize()
def _s3c_prepare_f32_body(weights,state):
 h=state.get('s2b',{}).get((32,'pooler'))
 if h is None:
  return
 st=h.__defaults__[1]
 b=st['cfg']
 if not(st['n']==4096 and st['k']==8192 and b['NC']==2 and b['H']==2 and b['DLY']>0 and b['S']>1 and 'gdesc'in st):
  return
 a=weights['router'][:256].float().contiguous()
 dev=a.device
 g=s3c_pack_router_tiles(a,st)
 S3=dict(st=st,rt=g,rt8=g.view(-1).view(torch.uint8),rdesc=s3c_TD.from_tensor(g,[16,64],st['xlay']),cnt=torch.zeros(st['n']//128+1,device=dev,dtype=torch.int32))
 def both(x):
  out=torch.empty((32,4096),device=dev,dtype=torch.float32)
  a=torch.empty((32,256),device=dev,dtype=torch.float32)
  s3c_launch_f32(x,S3,out,a)
  return out[:x.shape[0]],a[:x.shape[0]]
 e=weights['pooler'][:4096]
 if st['base7']-st['base7']%-8>112 or max(float(e.max()),-float(e.min()))*4.0**(-st['base7']%8)>3e38:
  return
 c=compress12(e.contiguous(),64)
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=dev)
 del c
 ok=cx_ps_check_pooler16(lambda xx:both(xx)[0],e.float(),exc_cols,cx_pz_MS_pooler32s45a)
 ok=ok and cx_r32_check_router32(lambda xx:both(xx)[1],a)
 torch.cuda.synchronize()
 if ok:
  state['s3c_f32']=S3
def s3c_run_f32(ffn_input,router_input,local_start,state):
 b=state.get('s3c_f32')
 if b is None or ffn_input.shape[0]!=32:
  return _iid_poolrt_big_base(ffn_input,router_input,local_start,state)
 a=ffn_input.device
 out=torch.empty((32,4096),device=a,dtype=torch.float32)
 c=torch.empty((32,256),device=a,dtype=torch.float32)
 s3c_launch_f32(ffn_input,b,out,c)
 return _s2g_route_norm2(c,out,state,local_start)
_IID_ROUTES[('poolrt',32)]=(s3c_prepare_f32,s3c_run_f32)
@gluon.jit
def s3c_step16(j,acc,racc,xs,wl,wn,rws,ready,empty,base,cid:gl.constexpr,NC:gl.constexpr,STAGES:gl.constexpr,H:gl.constexpr,tl_l:gl.constexpr,flat:gl.constexpr,la:gl.constexpr):
 s=j%STAGES
 mbarrier.wait(ready.index(s),(j//STAGES)&1)
 w0=cx_rp_dec_pooler32h(wl,wn,s,cid,0,NC,H,base,tl_l,flat,la,1)
 w1=cx_rp_dec_pooler32h(wl,wn,s,cid,1,NC,H,base,tl_l,flat,la,1)
 acc=warpgroup_mma(w0,xs.index(H*s).permute([1,0]),acc,is_async=True)
 acc=warpgroup_mma(w1,xs.index(H*s+1).permute([1,0]),acc,is_async=True)
 racc=warpgroup_mma(rws.index(H*s+cid),xs.index(H*s+cid).permute([1,0]),racc,is_async=True)
 acc,w0,w1,racc=warpgroup_mma_wait(num_outstanding=0,deps=[acc,w0,w1,racc])
 mbarrier.arrive(empty.index(s),count=1)
 return acc,racc
@gluon.jit
def s3c_cons16(cid:gl.constexpr,xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,NIT:gl.constexpr,EXI:gl.constexpr,H:gl.constexpr,SC:gl.constexpr):
 acc_l:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,BT,16])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=acc_l,k_width=2)
 tl_l:gl.constexpr=gl.BlockedLayout([1,16],[32,1],[4,1],[1,0])
 flat:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=8,rank=2)
 rl:gl.constexpr=gl.BlockedLayout([4,1],[16,2],[1,4],[0,1])
 base=gl.full([128,16],BASE7,gl.uint8,layout=tl_l)
 ro=pn*(64*NC)+64*cid+gl.arange(0,64,layout=gl.SliceLayout(1,rl))
 to=gl.arange(0,BT,layout=gl.SliceLayout(0,rl))
 offs=gl.expand_dims(to,0)*N+gl.expand_dims(ro,1)
 acc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 racc=gl.zeros([64,BT],gl.float32,layout=acc_l)
 ZR:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0])
 for i in gl.static_range(STAGES):
  rws.index(H*i+cid).slice(16,16).store(gl.zeros([16,64],gl.bfloat16,layout=ZR))
  rws.index(H*i+cid).slice(32,32).store(gl.zeros([32,64],gl.bfloat16,layout=ZR))
 fence_async_shared()
 gl.barrier()
 for j in range(0,EXI):
  acc,racc=s3c_step16(j,acc,racc,xs,wl,wn,rws,ready,empty,base,cid,NC,STAGES,H,tl_l,flat,la)
 mbarrier.wait(excb,0)
 acc=warpgroup_mma(dh.slice(64*cid,64),xgs.slice(BT*cid,BT).permute([1,0]),acc)
 acc=warpgroup_mma(dl.slice(64*cid,64),xgs.slice(BT*cid,BT).permute([1,0]),acc)
 for j in range(EXI,NIT):
  acc,racc=s3c_step16(j,acc,racc,xs,wl,wn,rws,ready,empty,base,cid,NC,STAGES,H,tl_l,flat,la)
 acc=acc*SC
 v=gl.convert_layout(acc,rl)
 mbarrier.wait(zb,0)
 addr=OADDR+offs.to(gl.int64)*4
 gl.inline_asm_elementwise(s3c_red4c,"=r,=r,=r,=r,l,l,l,l,r,r,r,r",[addr,v],dtype=gl.int32,is_pure=False,pack=4)
 er=gl.expand_dims(gl.arange(0,64,layout=gl.SliceLayout(1,acc_l)),1)
 et=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(0,acc_l)),0)
 gl.atomic_add(LG+et*256+pn*8+(er%8),racc,mask=(er<16)&(et>=0),sem='relaxed')
 gl.barrier()
 gl.atomic_add(CNT+pn,1,sem='relaxed')
@gluon.jit
def s3c_c0_16(xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,NIT:gl.constexpr,EXI:gl.constexpr,H:gl.constexpr,SC:gl.constexpr):
 s3c_cons16(0,xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)
@gluon.jit
def s3c_c1_16(xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7:gl.constexpr,N:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,NIT:gl.constexpr,EXI:gl.constexpr,H:gl.constexpr,SC:gl.constexpr):
 s3c_cons16(1,xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)
@gluon.jit
def s3c_exc16(X,EK,EW,O,LG,CNT,dh,dl,xgs,excb,zb,ready,M,v0,pn,sp,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,EMAX:gl.constexpr,NC:gl.constexpr,MODE:gl.constexpr,RED:gl.constexpr,DOEXC:gl.constexpr,STAGES:gl.constexpr,DLY:gl.constexpr,ESC:gl.constexpr):
 gl.static_assert(MODE==0)
 RB:gl.constexpr=64*NC
 TPW1:gl.constexpr=32 if EMAX>=32 else EMAX
 L:gl.constexpr=gl.BlockedLayout([1,1],[32//TPW1,TPW1],[2,1],[1,0])
 TB:gl.constexpr=min(BT,1024//EMAX)
 e=gl.arange(0,EMAX,layout=gl.SliceLayout(0,L))
 if MODE==7:
  gl.static_assert(NC==2)
  gl.static_assert(TB==BT)
  ek0=gl.load(EK+((pn*NC)*S+sp)*EMAX+e)
  ek1=gl.load(EK+((pn*NC+1)*S+sp)*EMAX+e)
  tg=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(1,L)),1)
  xg0=gl.load(X+tg*K+gl.expand_dims(ek0&0xFFFF,0),mask=tg<M,other=0.0)
  xg1=gl.load(X+tg*K+gl.expand_dims(ek1&0xFFFF,0),mask=tg<M,other=0.0)
 if RED==1:
  if sp==0:
   Z:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[2,1],[1,0])
   zc=gl.expand_dims(gl.arange(0,RB,layout=gl.SliceLayout(0,Z)),0)
   zero_o=gl.zeros([4,RB],gl.float32,layout=Z)
   for t0 in gl.static_range(0,BT,4):
    t=gl.expand_dims(t0+gl.arange(0,4,layout=gl.SliceLayout(1,Z)),1)
    gl.store(O+t*N+pn*RB+zc,zero_o)
   ZL:gl.constexpr=gl.BlockedLayout([1,4],[16,2],[2,1],[1,0])
   zt=gl.expand_dims(gl.arange(0,BT,layout=gl.SliceLayout(1,ZL)),1)
   ze=gl.expand_dims(gl.arange(0,8,layout=gl.SliceLayout(0,ZL)),0)
   gl.store(LG+zt*256+pn*8+ze,gl.zeros([BT,8],gl.float32,layout=ZL))
   gl.barrier()
   gl.atomic_add(CNT+pn,64-NC*S,sem='release')
 if MODE==21:
  zero=gl.zeros([16,EMAX],gl.bfloat16,layout=L)
  for c in gl.static_range(NC):
   eb=(pn*NC+c)*S+sp
   ek=gl.load(EK+eb*EMAX+e)
   ewv=gl.load(EW+eb*EMAX+e)
   real=ewv.to(gl.float32)!=v0
   placeholder=(gl.full([EMAX],-1.0,gl.float32,layout=gl.SliceLayout(0,L))*v0).to(gl.bfloat16)
   dhv=gl.where(real,placeholder,0.0).to(gl.bfloat16)
   dlv=gl.where(real,ewv,0.0).to(gl.bfloat16)
   dhe=gl.expand_dims(dhv,0)
   dle=gl.expand_dims(dlv,0)
   rlx=gl.expand_dims(ek>>16,0)
   for r0 in gl.static_range(0,64,16):
    rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
    hit=rows==rlx
    dh.slice(c*64+r0,16).store(gl.where(hit,dhe,zero))
    dl.slice(c*64+r0,16).store(gl.where(hit,dle,zero))
  kk0=gl.expand_dims(gl.load(EK+((pn*NC)*S+sp)*EMAX+e)&0xFFFF,0)
  kk1=gl.expand_dims(gl.load(EK+((pn*NC+1)*S+sp)*EMAX+e)&0xFFFF,0)
  for ch in gl.static_range(BT//8):
   mbarrier.wait(ready.index((2*ch+1)%STAGES),((2*ch+1)//STAGES)&1)
   t=gl.expand_dims(ch*8+gl.arange(0,8,layout=gl.SliceLayout(1,L)),1)
   xgs.slice(ch*8,8).store(gl.load(X+t*K+kk0,mask=t<M,other=0.0))
   xgs.slice(BT+ch*8,8).store(gl.load(X+t*K+kk1,mask=t<M,other=0.0))
  fence_async_shared()
  gl.barrier()
  mbarrier.arrive(excb,count=1)
 elif DOEXC>=1:
  zero=gl.zeros([16,EMAX],gl.bfloat16,layout=L)
  for c in gl.static_range(NC):
   eb=(pn*NC+c)*S+sp
   ek=gl.load(EK+eb*EMAX+e)
   ewv=gl.load(EW+eb*EMAX+e)
   real=ewv.to(gl.float32)!=v0
   placeholder=(gl.full([EMAX],-ESC,gl.float32,layout=gl.SliceLayout(0,L))*v0).to(gl.bfloat16)
   dhv=gl.where(real,placeholder,0.0).to(gl.bfloat16)
   dlv=gl.where(real,ewv.to(gl.float32)*ESC,0.0).to(gl.bfloat16)
   dhe=gl.expand_dims(dhv,0)
   dle=gl.expand_dims(dlv,0)
   rlx=gl.expand_dims(ek>>16,0)
   kk=gl.expand_dims(ek&0xFFFF,0)
   valid=gl.expand_dims(ek>=0,0)
   for r0 in gl.static_range(0,64,16):
    rows=gl.expand_dims(r0+gl.arange(0,16,layout=gl.SliceLayout(1,L)),1)
    hit=rows==rlx
    dh.slice(c*64+r0,16).store(gl.where(hit,dhe,zero))
    dl.slice(c*64+r0,16).store(gl.where(hit,dle,zero))
   if DLY>0:
    if c==0:
     mbarrier.wait(ready.index(DLY%STAGES),(DLY//STAGES)&1)
   if MODE==7:
    if c==0:
     xgs.slice(0,BT).store(xg0)
    else:
     xgs.slice(BT,BT).store(xg1)
   else:
    for t0 in gl.static_range(0,BT,TB):
     t=gl.expand_dims(t0+gl.arange(0,TB,layout=gl.SliceLayout(1,L)),1)
     xg=gl.load(X+t*K+kk,mask=(t<M)&valid,other=0.0)
     xgs.slice(c*BT+t0,TB).store(xg)
  fence_async_shared()
  gl.barrier()
  mbarrier.arrive(excb,count=1)
 if RED==1:
  A:gl.constexpr=64-NC*S
  cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  while(cv&63)<A:
   cv=gl.atomic_add(CNT+pn,0,sem='acquire')
  gl.barrier()
  mbarrier.arrive(zb,count=1)
@gluon.jit
def s3c_load16(xdesc,ldesc,ndesc,rdesc,xs,wl,wn,rws,ready,empty,q0,pn,gid,G:gl.constexpr,BT:gl.constexpr,STAGES:gl.constexpr,NC:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,NIT:gl.constexpr):
 NB:gl.constexpr=H*BT*64*2+3*H*NC*2048+H*2048
 RW:gl.constexpr=16*H*NC+8*H*NC
 rot=(pn*ROT)%NIT
 for it in range(STAGES,NIT):
  s=it%STAGES
  mbarrier.wait(empty.index(s),((it//STAGES)&1)^1)
  mbarrier.expect(ready.index(s),NB)
  q=q0+(it+rot)%NIT
  r=(it*G+gid)*RW
  tma.async_load(ldesc,[r,0],ready.index(s),wl.index(s))
  tma.async_load(ndesc,[r+16*H*NC,0],ready.index(s),wn.index(s))
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(s),xs.index(H*s+h))
   tma.async_load(rdesc,[((it*G+gid)*H+h)*16,0],ready.index(s),rws.index(H*s+h).slice(0,16))
@gluon.jit
def s3c_k_f16(xdesc,ldesc,ndesc,rdesc,X,EK,EW,O,OADDR,LG,CNT,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BT:gl.constexpr,S:gl.constexpr,STAGES:gl.constexpr,EMAX:gl.constexpr,NC:gl.constexpr,REGS:gl.constexpr,XREGS:gl.constexpr,ROT:gl.constexpr,H:gl.constexpr,EXI:gl.constexpr,SC:gl.constexpr,ESC:gl.constexpr):
 pn=gl.program_id(0)
 sp=gl.program_id(1)
 KB2:gl.constexpr=K//(64*H)
 NIT:gl.constexpr=KB2//S
 NT:gl.constexpr=N//(64*NC)
 G:gl.constexpr=NT*S
 gl.static_assert(KB2%S==0)
 gl.static_assert(NIT>=STAGES)
 q0=sp*NIT
 gid=sp*NT+pn
 xs=gl.allocate_shared_memory(gl.bfloat16,[H*STAGES,BT,64],xdesc.layout)
 wl=gl.allocate_shared_memory(gl.uint8,[STAGES,16*H*NC,256],ldesc.layout)
 wn=gl.allocate_shared_memory(gl.uint8,[STAGES,8*H*NC,256],ndesc.layout)
 rws=gl.allocate_shared_memory(gl.bfloat16,[H*STAGES,64,64],xdesc.layout)
 d_l:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=min(128,EMAX*2),element_bitwidth=16,rank=2)
 dh=gl.allocate_shared_memory(gl.bfloat16,[64*NC,EMAX],d_l)
 dl=gl.allocate_shared_memory(gl.bfloat16,[64*NC,EMAX],d_l)
 xgs=gl.allocate_shared_memory(gl.bfloat16,[BT*NC,EMAX],d_l)
 ready=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 empty=gl.allocate_shared_memory(gl.int64,[STAGES,1],mbarrier.MBarrierLayout())
 excb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 zb=gl.allocate_shared_memory(gl.int64,[1],mbarrier.MBarrierLayout())
 for i in gl.static_range(STAGES):
  mbarrier.init(ready.index(i),count=1)
  mbarrier.init(empty.index(i),count=NC)
 mbarrier.init(excb,count=1)
 mbarrier.init(zb,count=1)
 fence_async_shared()
 NB:gl.constexpr=H*BT*64*2+3*H*NC*2048+H*2048
 RW:gl.constexpr=16*H*NC+8*H*NC
 rot=(pn*ROT)%NIT
 s2b_gdc_launch()
 for i in gl.static_range(STAGES):
  if i<1:
   r=(i*G+gid)*RW
   mbarrier.expect(ready.index(i),NB)
   tma.async_load(ldesc,[r,0],ready.index(i),wl.index(i))
   tma.async_load(ndesc,[r+16*H*NC,0],ready.index(i),wn.index(i))
   for h in gl.static_range(H):
    tma.async_load(rdesc,[((i*G+gid)*H+h)*16,0],ready.index(i),rws.index(H*i+h).slice(0,16))
 s2b_gdc_wait()
 for i in gl.static_range(STAGES):
  q=q0+(i+rot)%NIT
  if i>=1:
   mbarrier.expect(ready.index(i),NB)
  for h in gl.static_range(H):
   tma.async_load(xdesc,[0,(q*H+h)*64],ready.index(i),xs.index(H*i+h))
  if i>=1:
   r=(i*G+gid)*RW
   tma.async_load(ldesc,[r,0],ready.index(i),wl.index(i))
   tma.async_load(ndesc,[r+16*H*NC,0],ready.index(i),wn.index(i))
   for h in gl.static_range(H):
    tma.async_load(rdesc,[((i*G+gid)*H+h)*16,0],ready.index(i),rws.index(H*i+h).slice(0,16))
 gl.warp_specialize([(s3c_c0_16,(xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)),(s3c_c1_16,(xs,wl,wn,dh,dl,xgs,rws,ready,empty,excb,zb,OADDR,LG,CNT,pn,BASE7,N,BT,STAGES,NC,NIT,EXI,H,SC)),(s3c_load16,(xdesc,ldesc,ndesc,rdesc,xs,wl,wn,rws,ready,empty,q0,pn,gid,G,BT,STAGES,NC,ROT,H,NIT)),(s3c_exc16,(X,EK,EW,O,LG,CNT,dh,dl,xgs,excb,zb,ready,M,v0,pn,sp,N,K,BT,S,EMAX,NC,0,1,1,STAGES,0,ESC))],[4,1,2],[REGS,40,XREGS])
def s3c_launch_f16(x,S3,out,lg):
 st=S3['st']
 m=x.shape[0]
 n,k=st['n'],st['k']
 a=cx_hp16_CFG_pooler16d
 A=-st['base7']%8
 E=4.0**A
 b=s3c_TD.from_tensor(x,[16,64],st['xlay'])
 s3c_k_f16[(n//(64*a['NC']),a['S'])](b,st['ldesc'],st['ndesc'],S3['rdesc'],x,st['ek'],st['ew'],out,out.data_ptr(),lg,S3['cnt'],st['v0'],m,st['base7']+A,n,k,16,a['S'],a['ST'],st['emax'],a['NC'],a['REGS'],a['XREGS'],a['ROT'],a['H'],min(a['EXI'],st['nit']),st['SC']/E,E,launch_pdl=True,num_warps=4)
def s3c_prepare_f16(weights,state):
 try:
  _s3c_prepare_f16_body(weights,state)
 except Exception:
  state.pop('s3c_f16',None)
  torch.cuda.synchronize()
def s3c_unrc(nbp):
 b=nbp.reshape(-1,4).to(torch.int32)
 c=torch.roll((b>>3)&1,-1,dims=1)
 return((b&7)|((b>>7)<<3)|(((b>>4)&7)<<4)|(c<<7)).to(torch.uint8).reshape(nbp.shape)
def _s3c_prepare_f16_body(weights,state):
 q=state.get('s2b',{}).get((16,'pooler'))
 if q is None:
  return
 st=q.__defaults__[1]['run'].__defaults__[0]
 e=st['cfg']
 if not(st['n']==4096 and st['k']==8192 and e['NC']==2 and e['H']==2 and e['S']>1 and e=={**cx_hp16_CFG_pooler16d,**e}):
  return
 g=weights['router'][:256].float().contiguous()
 dev=g.device
 m=s3c_pack_router_tiles(g,st)
 S3=dict(st=st,rt=m,rt8=m.view(-1).view(torch.uint8),rdesc=s3c_TD.from_tensor(m,[16,64],st['xlay']),cnt=torch.zeros(st['n']//128+1,device=dev,dtype=torch.int32))
 def both(x):
  out=torch.empty((16,4096),device=dev,dtype=torch.float32)
  a=torch.empty((16,256),device=dev,dtype=torch.float32)
  s3c_launch_f16(x,S3,out,a)
  return out[:x.shape[0]],a[:x.shape[0]]
 j=weights['pooler'][:4096]
 c=compress12(j.contiguous(),64)
 exc_cols=c['exc'][:,1].contiguous()if len(c['exc'])else torch.zeros(0,dtype=torch.long,device=dev)
 del c
 h=st['TM'].view(-1,96,256)
 b=h[:,64:,:].contiguous()
 a=cx_rp_recode_pooler32h(b)
 if st['base7']-st['base7']%-8>112 or max(float(j.max()),-float(j.min()))*4.0**(-st['base7']%8)>3e38 or not(cx_rp_verify_pooler32h(b,a,st['base7'])and torch.equal(s3c_unrc(a),b)):
  return
 h[:,64:,:]=a
 del b,a
 try:
  ok=cx_ps_check_pooler16(lambda xx:both(xx)[0],j.float(),exc_cols,cx_hp16_MS_pooler16d)
  ok=ok and cx_r16_check_router16(lambda xx:both(xx)[1],g)
  torch.cuda.synchronize()
 except Exception:
  ok=False
 if ok:
  state['s3c_f16']=S3
 else:
  h[:,64:,:]=s3c_unrc(h[:,64:,:].contiguous())
  torch.cuda.synchronize()
def s3c_run_f16(ffn_input,router_input,local_start,state):
 b=state.get('s3c_f16')
 if b is None or ffn_input.shape[0]!=16:
  return _iid_poolrt_big_base(ffn_input,router_input,local_start,state)
 a=ffn_input.device
 out=torch.empty((16,4096),device=a,dtype=torch.float32)
 c=torch.empty((16,256),device=a,dtype=torch.float32)
 s3c_launch_f16(ffn_input,b,out,c)
 return _s2g_route_norm2(c,out,state,local_start)
_IID_ROUTES[('poolrt',16)]=(s3c_prepare_f16,s3c_run_f16)
def _cx_s1_ok(c):
 if not isinstance(c,dict):
  return c is not None
 if c.get("ok")is False:
  return False
 return all(_cx_s1_ok(v)for v in c.values()if isinstance(v,dict)and "ok"in v)
import torch as cxT128_t128b_torch__T128
def cxT128_t128b_wg_src__T128():
 b=[]
 for c in range(2,9):
  a=c*4
  h=",".join("%%%d"%i for i in range(a))
  g=",".join("%%%d"%(a+i)for i in range(4))
  e=", ".join('"+f"(c[%d])'%i for i in range(a))
  b.append('  if constexpr (NT == %d) {\n' 'asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0; }"\n' '      : %s : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");\n' '  }\n'%(c,c*8,h,g,a+4,e))
 return("template <int NT> __device__ __forceinline__ void cxT128_t128b_wg_mma(float* c, const uint32_t* a, uint64_t desc) {\n"+"".join(b)+"}\n")
cxT128_t128b_HEAD__T128=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CX_KC 128
#define CX_NCHUNK 32
#define CX_WCHUNK 18432
#define CX_CODEB 16384
#define CX_STAGES 3
#define CX_TOKMAX 64
#define CX_HS_NUM 1
#define CX_HS_DEN 3
#define CX_HE_DEN 12
#define CX_WGMIN 2
#define CX_WGPIPE 0
#define CX_PAIR_NT 4
#define CX_PAIRMAX 6
#define CX_PF_KP 2
#define CX_PF_KS 5
#define CX_XSTAGE (CX_TOKMAX * 256)
#define CX_SMEM_BYTES (CX_STAGES * CX_WCHUNK + CX_STAGES * CX_XSTAGE + 1024 + 2 * CX_TOKMAX * 4)
#define CX_MAX_ITEMS 64
#define CX_T1 32
#define CX_T2 16
#define CX_MAXR 1536
#define CX_KR 6
#define CX_NB 48
#define CX_DC_WST (2 * CX_WCHUNK)
#define CX_DC_XOFF 73728
#define CX_DC_XST 8192
#define CX_DC_SBOFF 92160
#define CX_RTGT 512

static_assert(CX_STAGES==3,"carried stage index assumes a 3-stage ring");
static_assert(CX_T1==32&&CX_T2==16,"unit decode uses shifts for the tile counts");

__device__ __forceinline__ int cxT128_t128b_snext(int s){return s==CX_STAGES-1?0:s+1;}
__device__ __forceinline__ int cxT128_t128b_sprev(int s){return s==0?CX_STAGES-1:s-1;}

__device__ __forceinline__ void cxT128_t128b_cp16(uint32_t dst,const void*src,int bytes){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(bytes));
}
__device__ __forceinline__ void cxT128_t128b_cp16f(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src));
}
__device__ __forceinline__ void cxT128_t128b_commit(){asm volatile("cp.async.commit_group;\n"::);}
template<int N>__device__ __forceinline__ void cxT128_t128b_cpwait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}
__device__ __forceinline__ void cxT128_t128b_mbar_init(uint32_t a,int n){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(n):"memory");
}
__device__ __forceinline__ void cxT128_t128b_mbar_expect(uint32_t a,uint32_t bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");
}
__device__ __forceinline__ void cxT128_t128b_bulk(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");
}
__device__ __forceinline__ void cxT128_t128b_mbar_wait(uint32_t a,uint32_t parity){
uint32_t done;
do{
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
:"=r"(done):"r"(a),"r"(parity):"memory");
}while(!done);
}
__device__ __forceinline__ void cxT128_t128b_pdl_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
__device__ __forceinline__ void cxT128_t128b_pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;\n":::"memory");}
__device__ __forceinline__ int cxT128_t128b_ld_acquire(const int*p){
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");
return v;
}
__device__ __forceinline__ int cxT128_t128b_ld_relaxed(const int*p){
int v;
asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");
return v;
}
__device__ __forceinline__ void cxT128_t128b_red_addn(int*p,int v){
asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n"::"l"(p),"r"(v):"memory");
}
__device__ __forceinline__ int cxT128_t128b_atom_addn(int*p,int v){
int r;
asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(r):"l"(p),"r"(v):"memory");
return r;
}
__device__ __forceinline__ void cxT128_t128b_red2(__nv_bfloat16*p,__nv_bfloat162 v){
const uint32_t u=*reinterpret_cast<uint32_t*>(&v);
asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n"::"l"(p),"r"(u):"memory");
}
__device__ __forceinline__ void cxT128_t128b_unpack8(const uint4&r,float*f){
const __nv_bfloat162*p=reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
for(int i=0;i<4;++i){
const float2 v=__bfloat1622float2(p[i]);
f[2*i]=v.x;
f[2*i+1]=v.y;
}
}
template<int NT,bool RED>
__device__ __forceinline__ void cxT128_t128b_g2_store(const float(&acc)[2][NT][4],const float(&wv)[2][2],const int*rid_s,
int m,int g,int t,int warp,int tile,__nv_bfloat16*yf){
const int od=g&1;
const int rp=warp*16+(g&~1);
#pragma unroll
for(int nt=0;nt<NT;++nt){
const int tok=nt*8+2*t+od;
const int rt=tok<m?rid_s[tok]:0;
__nv_bfloat16*o=yf+(size_t)rt*4096+tile*256+rp;
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h){
const float z0=acc[a][nt][h*2]*wv[a][h];
const float z1=acc[a][nt][h*2+1]*wv[a][h];
const float send=od?z0:z1;
const float recv=__shfl_xor_sync(0xffffffffu,send,4);
const __nv_bfloat162 pr=od?__floats2bfloat162_rn(recv,z1):__floats2bfloat162_rn(z0,recv);
if(tok<m){
if constexpr(RED)cxT128_t128b_red2(o+a*128+8*h,pr);
else*reinterpret_cast<__nv_bfloat162*>(o+a*128+8*h)=pr;
}
}
}
}
__device__ __forceinline__ void cxT128_t128b_lds4(uint32_t addr,uint4&v){
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");
}
__device__ __forceinline__ void cxT128_t128b_sts4(uint32_t addr,const uint4&v){
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"::"r"(addr),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
__device__ __forceinline__ uint32_t cxT128_t128b_lds32(uint32_t addr){
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];":"=r"(v):"r"(addr):"memory");
return v;
}
__device__ __forceinline__ uint32_t cxT128_t128b_bmul2_lo(uint32_t a,uint32_t s){
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
:"=r"(d):"r"(a),"r"(s));
return d;
}
__device__ __forceinline__ uint32_t cxT128_t128b_bmul2_hi(uint32_t a,uint32_t s){
uint32_t d;
asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
:"=r"(d):"r"(a),"r"(s));
return d;
}
__device__ __forceinline__ uint32_t cxT128_t128b_prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n":"=r"(d):"r"(a),"r"(b),"r"(sel));
return d;
}
__device__ __forceinline__ void cxT128_t128b_mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void cxT128_t128b_ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
:"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));
}
__device__ __forceinline__ void cxT128_t128b_ldsm_x2(uint32_t addr,uint32_t&r0,uint32_t&r1){
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
:"=r"(r0),"=r"(r1):"r"(addr));
}
__device__ __forceinline__ void cxT128_t128b_e2m1x8(uint32_t q,uint32_t*r){
const uint32_t s5u=__funnelshift_r(q,q,10);
r[0]=q&0x81C081C0u;
r[1]=(q&0x10381038u)*8u;
r[2]=s5u&0x81C081C0u;
r[3]=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;
}
__device__ __forceinline__ void cxT128_t128b_dq(uint32_t q,uint32_t sp,uint32_t*a,uint32_t m16,uint32_t m64){
const uint32_t s5u=__funnelshift_r(q,q,10);
const uint32_t r0=q&0x81C081C0u;
const uint32_t r1=(q&0x10381038u)*8u;
const uint32_t r2=s5u&0x81C081C0u;
const uint32_t r3=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;
a[0]=cxT128_t128b_bmul2_lo(r0,sp);
a[1]=cxT128_t128b_bmul2_hi(r1,sp);
a[2]=cxT128_t128b_bmul2_lo(r2,sp);
a[3]=cxT128_t128b_bmul2_hi(r3,sp);
}
__device__ __forceinline__ void cxT128_t128b_wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}
__device__ __forceinline__ void cxT128_t128b_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}
__device__ __forceinline__ void cxT128_t128b_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}
__device__ __forceinline__ void cxT128_t128b_wg_wait1(){asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");}

__device__ __forceinline__ void cxT128_t128b_scale_conv(const uint8_t*wst,uint4*sbuf,int warp,int lane,uint32_t k16){
const uint32_t*src=reinterpret_cast<const uint32_t*>(
wst+CX_CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);
const uint32_t wa=src[0],wb=src[2];
uint4 pr;
pr.x=cxT128_t128b_prmt(wa,wb,0xC480u)*k16+0x70007000u;
pr.y=cxT128_t128b_prmt(wa,wb,0xD591u)*k16+0x70007000u;
pr.z=cxT128_t128b_prmt(wa,wb,0xE6A2u)*k16+0x70007000u;
pr.w=cxT128_t128b_prmt(wa,wb,0xF7B3u)*k16+0x70007000u;
sbuf[lane]=pr;
}
__device__ __forceinline__ uint4 cxT128_t128b_scale_pair(uint32_t wa,uint32_t wb,uint32_t k16){
uint4 pr;
pr.x=cxT128_t128b_prmt(wa,wb,0xC480u)*k16+0x70007000u;
pr.y=cxT128_t128b_prmt(wa,wb,0xD591u)*k16+0x70007000u;
pr.z=cxT128_t128b_prmt(wa,wb,0xE6A2u)*k16+0x70007000u;
pr.w=cxT128_t128b_prmt(wa,wb,0xF7B3u)*k16+0x70007000u;
return pr;
}
__device__ __forceinline__ void cxT128_t128b_scale_conv_ss(uint32_t src,uint32_t dst,uint32_t k16){
const uint32_t wa=cxT128_t128b_lds32(src),wb=cxT128_t128b_lds32(src+8u);
cxT128_t128b_sts4(dst,cxT128_t128b_scale_pair(wa,wb,k16));
}
__device__ __forceinline__ uint32_t cxT128_t128b_u4c(const uint4&v,int i){
return i==0?v.x:i==1?v.y:i==2?v.z:v.w;
}
__device__ __forceinline__ int cxT128_t128b_alt(int p,int n){return(p&1)?(n-1-(p>>1)):(p>>1);}
__device__ __forceinline__ int cxT128_t128b_alt_inv(int gi,int n){
const int h=(n+1)>>1;
return gi<h?2*gi:2*(n-1-gi)+1;
}
__device__ __forceinline__ int cxT128_t128b_isz(int c,int nch){
if(nch<=1)return CX_TOKMAX;
int m1=(c+nch-1)/nch;
m1=min(CX_TOKMAX,(m1+7)&~7);
if(c-(nch-1)*m1<=0)m1=CX_TOKMAX;
return m1;
}
"""
cxT128_t128b_BODY__T128=r"""
__device__ __forceinline__ void cxT128_t128b_silu2(float a0,float a1,float b0,float b1,float gsc,float&v0,float&v1){
const float g0=__bfloat162float(__float2bfloat16(a0*gsc)),g1=__bfloat162float(__float2bfloat16(a1*gsc));
const float u0=__bfloat162float(__float2bfloat16(b0*gsc)),u1=__bfloat162float(__float2bfloat16(b1*gsc));
const float d0=1.0f+__expf(fminf(-g0,40.0f)),d1=1.0f+__expf(fminf(-g1,40.0f));
const float r=__frcp_rn(d0*d1);
v0=g0*(d1*r)*u0;
v1=g1*(d0*r)*u1;
}

template<int MODE,int NT,int KS>
__device__ __forceinline__ void cxT128_t128b_gemm_unit(const uint8_t*__restrict__ wbase,const __nv_bfloat16*act,
const int*rows_s,const int*rid_s,const int m,int out_base,
float gsc,int tile,uint8_t*smem,__nv_bfloat16*out,__nv_bfloat16*yf,
int*qctr,int*s_next,int kbeg,float*part,int*kscnt,int*s_flag,
uint32_t bar0,uint32_t&phases,const __nv_bfloat16*__restrict__ nw,
uint32_t m16,uint32_t m64,int nchr){
constexpr int NCH=KS==4?CX_NCHUNK/4:(KS?CX_NCHUNK/2:CX_NCHUNK);
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
uint8_t*smem_w=smem;
const uint32_t k16=((uint32_t)threadIdx.x>>10)*3u+16u;
const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem_w);
const uint32_t sx=((uint32_t)__cvta_generic_to_shared(smem+CX_STAGES*CX_WCHUNK)+1023u)&~1023u;
constexpr bool WG=NT>=CX_WGMIN;
constexpr int ROWS=NT*8;
constexpr int MT=2;
constexpr bool SCB=NT<=6;
constexpr bool WSB=WG&&NT>=3;
static_assert(!SCB||ROWS<=48,"sbuf rows 48..63 must be unused by the MMA");
uint4*sbuf=reinterpret_cast<uint4*>(smem+(sx-sw)+((warp>>2)?CX_TOKMAX*128:0)+48*128+(warp&3)*512);

float acc[MT][NT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;

auto load_w=[&](int c,int st){
if(tid==0){
const uint32_t bar=bar0+8u*st;
asm volatile("fence.proxy.async.shared::cta;":::"memory");
cxT128_t128b_mbar_expect(bar,CX_WCHUNK);
cxT128_t128b_bulk(sw+st*CX_WCHUNK,wbase+(size_t)(kbeg+c)*CX_WCHUNK,CX_WCHUNK,bar);
}
};
constexpr int NSEG=(ROWS+15)/16;
const uint32_t xdst0=(uint32_t)((tid>>4)*128+(((tid&7)^((tid>>4)&7))<<4)+((tid&8)?CX_TOKMAX*128:0));
int xsrc[NSEG];
#pragma unroll
for(int k=0;k<NSEG;++k){
const int r=(tid>>4)+16*k;
const int row=r<ROWS?rows_s[r]:-2;
xsrc[k]=row>=0?row*4096+(tid&15)*8:row;
}
const int xrow0=rows_s[0];
int xoff[NSEG];
#pragma unroll
for(int k=0;k<NSEG;++k){
const int r=(tid>>4)+16*k;
const int row=r<ROWS?rows_s[r]:-2;
xoff[k]=(row>=0?row:xrow0)*4096+(tid&15)*8+kbeg*CX_KC;
}
const bool xlast=(tid>>4)+16*(NSEG-1)<ROWS;
constexpr bool LT=NT<=2;
uint32_t xdl=sx+xdst0;
const __nv_bfloat16*xgl=act+(xsrc[0]>=0?xsrc[0]+kbeg*CX_KC:0);
int xsl=xsrc[0]>=0?CX_KC:0;
int xby=xsrc[0]>=0?16:0;
if constexpr(LT)asm volatile("":"+r"(xdl),"+l"(xgl),"+r"(xsl),"+r"(xby));
const __nv_bfloat16*xcur=act;
const uint32_t xd0=sx+xdst0;
auto load_x_at=[&](uint32_t xs){
const uint32_t xdst=xd0+xs;
#pragma unroll
for(int k=0;k<NSEG;++k){
if((ROWS%16)==0||k+1<NSEG||xlast)cxT128_t128b_cp16f(xdst+k*16*128,xcur+xoff[k]);
}
xcur+=CX_KC;
};
auto load_x=[&](int c,int st){
if constexpr(LT){
static_assert(NSEG==1,"light units: one X segment");
if(xsrc[0]>=-1)cxT128_t128b_cp16(xdl+st*CX_XSTAGE,xgl+c*xsl,xby);
}else{
load_x_at((uint32_t)st*(uint32_t)CX_XSTAGE);
}
};

#pragma unroll
for(int s=0;s<CX_STAGES-1;++s)load_x(s,s);
#pragma unroll
for(int s=0;s<CX_STAGES-1;++s)cxT128_t128b_commit();

const uint32_t xlane1=(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));
uint32_t xl2[2];
#pragma unroll
for(int p=0;p<2;++p)xl2[p]=(sx+xlane1)^(uint32_t)(p<<6);
if constexpr(!WG)asm volatile("":"+r"(xl2[0]),"+r"(xl2[1]));

auto pf_codes=[&](uint4(&qv)[MT],const uint8_t*wsrc,int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)
qv[mt]=*reinterpret_cast<const uint4*>(wsrc+(((warp*MT+mt)*2+kg)*32+lane)*16);
};
auto pf_scales=[&](const uint8_t*wsrc){
__syncwarp();
cxT128_t128b_scale_conv(wsrc,sbuf,warp,lane,k16);
__syncwarp();
};
auto pf_deq=[&](uint32_t(&a)[MT][4],const uint4(&qv)[MT],const uint4(&pv)[MT],int j){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_dq(cxT128_t128b_u4c(qv[mt],j),cxT128_t128b_u4c(pv[mt],j),a[mt],m16,m64);
};
auto pf_chunk=[&](int c,bool full,uint4(&qa)[MT],uint4(&qb)[MT],uint4(&ps)[MT]){
cxT128_t128b_cpwait<CX_STAGES-2>();
__syncthreads();
if constexpr(NT>=CX_WGMIN)asm volatile("fence.proxy.async.shared::cta;":::"memory");
{
const int nc=c+CX_STAGES-1;
if(full||nc<NCH){load_w(nc,nc%CX_STAGES);load_x(nc,nc%CX_STAGES);}
cxT128_t128b_commit();
}
const int st=c%CX_STAGES;
const uint8_t*wst=smem_w+st*CX_WCHUNK;
const uint32_t xst=sx+st*CX_XSTAGE;
pf_codes(qb,wst,1);
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[(mt*8+g)*2];
auto prefetch_next=[&](){
if(full||c+1<NCH){
const int stn=(c+1)%CX_STAGES;
cxT128_t128b_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);
phases^=1u<<stn;
const uint8_t*wn=smem_w+stn*CX_WCHUNK;
pf_scales(wn);
pf_codes(qa,wn,0);
}
};
if constexpr(NT>=CX_WGMIN&&NT<=CX_PAIR_NT){
uint32_t afr[2][2][MT][4];
const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
#pragma unroll
for(int kp=0;kp<4;++kp){
const int kg=kp>>1;
if(kp>=2)cxT128_t128b_wg_wait1();
if(kp==2){
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[(mt*8+g)*2+1];
}
#pragma unroll
for(int i=0;i<2;++i){
const int j=(kp&1)*2+i;
if(kg)pf_deq(afr[kp&1][i],qb,ps,j);
else pf_deq(afr[kp&1][i],qa,ps,j);
}
cxT128_t128b_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){
const int j=(kp&1)*2+i;
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*CX_TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);
}
cxT128_t128b_wg_commit();
if(kp==CX_PF_KP)prefetch_next();
}
cxT128_t128b_wg_wait0();
}else if constexpr(NT>=CX_WGMIN){
uint32_t afr[2][MT][4];
const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
#pragma unroll
for(int ks=0;ks<8;++ks){
const int kg=ks>>2,j=ks&3;
if(ks>=2)cxT128_t128b_wg_wait1();
if(ks==4){
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[(mt*8+g)*2+1];
}
if(kg)pf_deq(afr[ks&1],qb,ps,j);
else pf_deq(afr[ks&1],qa,ps,j);
cxT128_t128b_wg_fence();
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*CX_TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],afr[ks&1][mt],desc);
cxT128_t128b_wg_commit();
if(ks==CX_PF_KS)prefetch_next();
}
cxT128_t128b_wg_wait0();
}else{
const uint32_t xso=(uint32_t)(st*CX_XSTAGE);
uint32_t bp[4];
#pragma unroll
for(int kg=0;kg<2;++kg){
if(kg==1){
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[(mt*8+g)*2+1];
}
#pragma unroll
for(int j=0;j<4;++j){
if((j&1)==0){
const uint32_t xa=xl2[j>>1]+xso+kg*CX_TOKMAX*128;
cxT128_t128b_ldsm_x4(xa,bp[0],bp[1],bp[2],bp[3]);
}
uint32_t a[MT][4];
if(kg)pf_deq(a,qb,ps,j);
else pf_deq(a,qa,ps,j);
const uint32_t b0=bp[(j&1)*2],b1=bp[(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_mma16816(acc[mt][0],a[mt],b0,b1);
if(kg==1&&j==1)prefetch_next();
}
}
}
};

if constexpr(WSB){
const int NCHR=KS==4?nchr:NCH;
uint4 wq[MT],wps[MT];
const uint32_t cthr=sw+(uint32_t)((warp*MT*2*32+lane)*16);
const uint32_t sthr=sw+(uint32_t)(CX_CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);
const uint32_t dthr=sw+(uint32_t)(warp*2048+lane*16);
const uint32_t pthr=sw+(uint32_t)(warp*2048+g*32);
auto ws_codes=[&](uint32_t wo,int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_lds4(cthr+wo+(uint32_t)((mt*2+kg)*512),wq[mt]);
};
auto ws_pairs=[&](uint32_t wo,int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_lds4(pthr+wo+(uint32_t)(mt*256+kg*16),wps[mt]);
};
auto ws_fill=[&](uint32_t wo){
ws_codes(wo,0);
__syncwarp();
cxT128_t128b_scale_conv_ss(sthr+wo,dthr+wo,k16);
__syncwarp();
};
auto ws_deq=[&](uint32_t(&a)[MT][4],int j){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_dq(cxT128_t128b_u4c(wq[mt],j),cxT128_t128b_u4c(wps[mt],j),a[mt],m16,m64);
};
cxT128_t128b_mbar_wait(bar0,phases&1u);
phases^=1u;
ws_fill(0u);
int st=0;
uint32_t so=0u,xso=0u;
const uint32_t dlo0=((sx>>4)&0x3FFFu)|(1u<<16);
const uint64_t dhi=uint64_t(64u|(1u<<30))<<32;
#pragma unroll 1
for(int c=0;c<NCHR;++c){
const int stn=cxT128_t128b_snext(st);
const uint32_t son=(so==2u*CX_WCHUNK)?0u:so+(uint32_t)CX_WCHUNK;
cxT128_t128b_cpwait<CX_STAGES-2>();
__syncthreads();
asm volatile("fence.proxy.async.shared::cta;":::"memory");
{
const int nc=c+CX_STAGES-1;
if(nc<NCHR){
const int stl=cxT128_t128b_sprev(st);
load_w(nc,stl);
load_x_at(xso==0u?2u*(uint32_t)CX_XSTAGE:xso-(uint32_t)CX_XSTAGE);
}
cxT128_t128b_commit();
}
ws_pairs(so,0);
const uint32_t dlo=dlo0+(xso>>4);
if constexpr(NT<=CX_PAIRMAX){
uint32_t afr[2][2][MT][4];
#pragma unroll
for(int kp=0;kp<4;++kp){
const int kg=kp>>1;
if(kp>=2)cxT128_t128b_wg_wait1();
#pragma unroll
for(int i=0;i<2;++i)ws_deq(afr[kp&1][i],(kp&1)*2+i);
cxT128_t128b_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){
const int j=(kp&1)*2+i;
const uint64_t desc=dhi|uint64_t(dlo+(uint32_t)((kg*CX_TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);
}
cxT128_t128b_wg_commit();
if(kp==1){
ws_codes(so,1);
ws_pairs(so,1);
}
if(kp==3&&c+1<NCHR){
cxT128_t128b_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);
phases^=1u<<stn;
ws_fill(son);
}
}
cxT128_t128b_wg_wait0();
}else{
uint32_t afr[2][MT][4];
#pragma unroll
for(int ks=0;ks<8;++ks){
const int kg=ks>>2,j=ks&3;
if(ks>=2)cxT128_t128b_wg_wait1();
ws_deq(afr[ks&1],j);
cxT128_t128b_wg_fence();
const uint64_t desc=dhi|uint64_t(dlo+(uint32_t)((kg*CX_TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],afr[ks&1][mt],desc);
cxT128_t128b_wg_commit();
if(ks==3){
ws_codes(so,1);
ws_pairs(so,1);
}
if(ks==7&&c+1<NCHR){
cxT128_t128b_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);
phases^=1u<<stn;
ws_fill(son);
}
}
cxT128_t128b_wg_wait0();
}
st=stn;
so=son;
xso=(xso==2u*(uint32_t)CX_XSTAGE)?0u:xso+(uint32_t)CX_XSTAGE;
}
}else if constexpr(SCB){
uint4 qa[MT],qb[MT],ps[MT];
cxT128_t128b_mbar_wait(bar0,phases&1u);
phases^=1u;
pf_scales(smem_w);
pf_codes(qa,smem_w,0);
if constexpr(NT==1){
static_assert(NCH>=CX_STAGES,"peeled tail");
#pragma unroll 3
for(int c=0;c<NCH-2;++c)pf_chunk(c,true,qa,qb,ps);
pf_chunk(NCH-2,false,qa,qb,ps);
pf_chunk(NCH-1,false,qa,qb,ps);
}else if constexpr(NT==5||NT==6){
#pragma unroll 1
for(int c=0;c<NCH;++c)pf_chunk(c,false,qa,qb,ps);
}else{
#pragma unroll 3
for(int c=0;c<NCH;++c)pf_chunk(c,false,qa,qb,ps);
}
}else if constexpr(NT==5||NT==6){
#pragma unroll 1
for(int c=0;c<NCH;++c){
cxT128_t128b_cpwait<CX_STAGES-2>();
{
const int stw=c%CX_STAGES;
cxT128_t128b_mbar_wait(bar0+8u*stw,(phases>>stw)&1u);
phases^=1u<<stw;
}
__syncthreads();
if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");
auto issue_loads=[&](){
const int nc=c+CX_STAGES-1;
if(nc<NCH){load_w(nc,nc%CX_STAGES);load_x(nc,nc%CX_STAGES);}
cxT128_t128b_commit();
};
if(!(WG&&CX_WGPIPE))issue_loads();
const int st=c%CX_STAGES;
const uint8_t*wst=smem_w+st*CX_WCHUNK;
uint4 sc[MT];
if constexpr(SCB){
cxT128_t128b_scale_conv(wst,sbuf,warp,lane,k16);
__syncwarp();
}else{
#pragma unroll
for(int mt=0;mt<MT;++mt)sc[mt]=*reinterpret_cast<const uint4*>(wst+CX_CODEB+((warp*MT+mt)*8+g)*16);
}
const uint32_t xst=sx+st*CX_XSTAGE;
if constexpr(WG){
uint32_t afr[2][MT][4];
const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
uint4 q[MT],ps[MT];
#pragma unroll
for(int ks=0;ks<8;++ks){
const int kg=ks>>2,j=ks&3;
if(j==0){
#pragma unroll
for(int mt=0;mt<MT;++mt){
q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+kg)*32+lane)*16);
if constexpr(SCB)ps[mt]=sbuf[(mt*8+g)*2+kg];
}
}
if(CX_WGPIPE||ks>=2)cxT128_t128b_wg_wait1();
if(CX_WGPIPE&&ks==1){
__syncthreads();
issue_loads();
}
uint32_t(&a)[MT][4]=afr[ks&1];
#pragma unroll
for(int mt=0;mt<MT;++mt){
uint32_t sp;
if constexpr(SCB){
sp=cxT128_t128b_u4c(ps[mt],j);
}else{
const uint32_t wsg=kg?sc[mt].y:sc[mt].x;
const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;
const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));
sp=cxT128_t128b_prmt(wsg,wsg8,sel)*k16+0x70007000u;
}
const uint32_t qq=j==0?q[mt].x:j==1?q[mt].y:j==2?q[mt].z:q[mt].w;
uint32_t rr[4];
cxT128_t128b_e2m1x8(qq,rr);
a[mt][0]=cxT128_t128b_bmul2_lo(rr[0],sp);
a[mt][1]=cxT128_t128b_bmul2_hi(rr[1],sp);
a[mt][2]=cxT128_t128b_bmul2_lo(rr[2],sp);
a[mt][3]=cxT128_t128b_bmul2_hi(rr[3],sp);
}
cxT128_t128b_wg_fence();
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*CX_TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],a[mt],desc);
cxT128_t128b_wg_commit();
}
if(!CX_WGPIPE)cxT128_t128b_wg_wait0();
}
}
}else{
#pragma unroll 1
for(int c=0;c<NCH;++c){
cxT128_t128b_cpwait<CX_STAGES-2>();
{
const int stw=c%CX_STAGES;
cxT128_t128b_mbar_wait(bar0+8u*stw,(phases>>stw)&1u);
phases^=1u<<stw;
}
__syncthreads();
if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");
auto issue_loads=[&](){
const int nc=c+CX_STAGES-1;
if(nc<NCH){load_w(nc,nc%CX_STAGES);load_x(nc,nc%CX_STAGES);}
cxT128_t128b_commit();
};
if(!(WG&&CX_WGPIPE))issue_loads();
const int st=c%CX_STAGES;
const uint8_t*wst=smem_w+st*CX_WCHUNK;
uint4 sc[MT];
if constexpr(SCB){
cxT128_t128b_scale_conv(wst,sbuf,warp,lane,k16);
__syncwarp();
}else{
#pragma unroll
for(int mt=0;mt<MT;++mt)sc[mt]=*reinterpret_cast<const uint4*>(wst+CX_CODEB+((warp*MT+mt)*8+g)*16);
}
const uint32_t xst=sx+st*CX_XSTAGE;
if constexpr(WG){
uint32_t afr[2][MT][4];
const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
uint4 q[MT];
#pragma unroll
for(int ks=0;ks<8;++ks){
const int kg=ks>>2,j=ks&3;
if(j==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)
q[mt]=*reinterpret_cast<const uint4*>(wst+(((warp*MT+mt)*2+kg)*32+lane)*16);
}
if(CX_WGPIPE||ks>=2)cxT128_t128b_wg_wait1();
if(CX_WGPIPE&&ks==1){
__syncthreads();
issue_loads();
}
uint32_t(&a)[MT][4]=afr[ks&1];
#pragma unroll
for(int mt=0;mt<MT;++mt){
const uint32_t wsg=kg?sc[mt].y:sc[mt].x;
const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;
const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));
const uint32_t sp=cxT128_t128b_prmt(wsg,wsg8,sel)*k16+0x70007000u;
const uint32_t qq=j==0?q[mt].x:j==1?q[mt].y:j==2?q[mt].z:q[mt].w;
uint32_t rr[4];
cxT128_t128b_e2m1x8(qq,rr);
a[mt][0]=cxT128_t128b_bmul2_lo(rr[0],sp);
a[mt][1]=cxT128_t128b_bmul2_hi(rr[1],sp);
a[mt][2]=cxT128_t128b_bmul2_lo(rr[2],sp);
a[mt][3]=cxT128_t128b_bmul2_hi(rr[3],sp);
}
cxT128_t128b_wg_fence();
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*CX_TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],a[mt],desc);
cxT128_t128b_wg_commit();
}
if(!CX_WGPIPE)cxT128_t128b_wg_wait0();
}
}
}
if constexpr(WG&&CX_WGPIPE)cxT128_t128b_wg_wait0();
cxT128_t128b_cpwait<0>();
__syncthreads();
int claimed=0;
if(tid==0)claimed=atomicAdd(qctr,1);

bool second=true;
if constexpr(KS==1){
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
const int r=warp*16+g+8*h;
float*pp=part+((size_t)(kbeg?1:0)*CX_TOKMAX+tok)*256+r;
pp[0]=acc[0][nt][h*2+cc];
pp[128]=acc[1][nt][h*2+cc];
}
}
__syncthreads();
if(tid==0){
__threadfence();
const int old=atomicAdd(kscnt,1);
__threadfence();
*s_flag=old;
}
__syncthreads();
second=*s_flag==1;
if(second){
const float*po=part+(size_t)(kbeg?0:1)*CX_TOKMAX*256;
#pragma unroll
for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
const int r=warp*16+g+8*h;
const float*pp=po+(size_t)tok*256+r;
acc[0][nt][h*2+cc]+=__ldcg(pp);
acc[1][nt][h*2+cc]+=__ldcg(pp+128);
}
}
}
}

if(second){
if constexpr(MODE==0){
#pragma unroll

for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
float v0,v1;
cxT128_t128b_silu2(acc[0][nt][cc],acc[0][nt][2+cc],acc[1][nt][cc],acc[1][nt][2+cc],gsc,v0,v1);
const size_t o=(size_t)(out_base+tok)*4096+tile*128+warp*16+g;
out[o]=__float2bfloat16(v0);
out[o+8]=__float2bfloat16(v1);
}
}

}else{
float wv[2][2];
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h)
wv[a][h]=gsc*(1.f+__bfloat162float(nw[tile*256+a*128+warp*16+g+8*h]));
cxT128_t128b_g2_store<NT,KS==4>(acc,wv,rid_s,m,g,t,warp,tile,yf);
__syncthreads();
}
}
if(tid==0)*s_next=claimed;
}

template<int MODE,int NT,int KS>
__device__ __forceinline__ void cxT128_t128b_dcu_gemm_unit(const uint8_t*__restrict__ wbase,const __nv_bfloat16*act,
const int*rows_s,const int*rid_s,const int m,int out_base,
float gsc,int tile,uint8_t*smem,__nv_bfloat16*out,__nv_bfloat16*yf,
int*qctr,int*s_next,int kbeg,uint32_t bar0,uint32_t&phases,
const __nv_bfloat16*__restrict__ nw,uint32_t m16,uint32_t m64,
int nchr){
static_assert(NT<=2,"double-chunk path: light units only");
const int ND=(KS==4?nchr:CX_NCHUNK)>>1;
static_assert(CX_NCHUNK%32==0,"every dcu unit (32, 8 or 4 chunks) has an even double-chunk count ND >= 2: the ND/2-odd parity carry at unit end relies on it");
static_assert(CX_DC_WST==0x9000&&CX_DC_XST==0x2000,"stage offsets toggle by XOR");
constexpr int MT=2;
constexpr int ROWS=NT*8;
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const int g=lane>>2,t=lane&3;
const uint32_t k16=((uint32_t)threadIdx.x>>10)*3u+16u;
const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);
const uint32_t dx=((uint32_t)__cvta_generic_to_shared(smem+CX_DC_XOFF)+1023u)&~1023u;
uint4*sbuf=reinterpret_cast<uint4*>(smem+CX_DC_SBOFF+warp*1024);

float acc[MT][NT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;
float accx[MT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int c=0;c<4;++c)accx[a][c]=0.f;

const int xr=tid>>4,xs=tid&15;
const int xrow=xr<ROWS?rows_s[xr]:-2;
const bool xact=xrow>=-1;
const bool xok=xrow>=0;
const uint32_t xd=dx+(uint32_t)(xr*128+(((xs&7)^(xr&7))<<4)+(xs>>3)*2048);
const __nv_bfloat16*xg=act+(xok?xrow*4096+kbeg*CX_KC+xs*8:0);
const int xsl=xok?2*CX_KC:0;
const int xh=xok?CX_KC:0;
const int xby=xok?16:0;

auto load_w=[&](int d,uint32_t so,uint32_t bar){
if(tid==0){
asm volatile("fence.proxy.async.shared::cta;":::"memory");
cxT128_t128b_mbar_expect(bar,CX_DC_WST);
cxT128_t128b_bulk(sw+so,wbase+(size_t)(kbeg+2*d)*CX_WCHUNK,CX_DC_WST,bar);
}
};
auto load_x=[&](int d,uint32_t so){
if(xact){
const __nv_bfloat16*s=xg+d*xsl;
const uint32_t dd=xd+so;
cxT128_t128b_cp16(dd,s,xby);
cxT128_t128b_cp16(dd+4096,s+xh,xby);
}
};
load_x(0,0u);
cxT128_t128b_commit();

const uint32_t xlane1=(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));
uint32_t xl2[2];
#pragma unroll
for(int p=0;p<2;++p)xl2[p]=(dx+xlane1)^(uint32_t)(p<<6);
const uint32_t cthr=sw+(uint32_t)(warp*2048+lane*16);
const uint32_t sthr=sw+(uint32_t)(CX_CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);

auto codes=[&](uint4(&qv)[MT],uint32_t cb){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_lds4(cb+(uint32_t)(mt*1024),qv[mt]);
};
auto deq=[&](uint32_t(&a)[MT][4],const uint4(&qv)[MT],const uint4(&pv)[MT],int j){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_dq(cxT128_t128b_u4c(qv[mt],j),cxT128_t128b_u4c(pv[mt],j),a[mt],m16,m64);
};

uint4 qa[MT],qb[MT],ps[MT];
uint32_t barc=bar0,barn=bar0+8u;
uint32_t pc=phases&1u,pn=(phases>>1)&1u;
uint32_t wo=0u,xo=0u;
#pragma unroll 1
for(int d=0;d<ND;++d){
cxT128_t128b_cpwait<0>();
__syncthreads();
if constexpr(NT>=CX_WGMIN)asm volatile("fence.proxy.async.shared::cta;":::"memory");
if(d+1<ND){load_w(d+1,wo^(uint32_t)CX_DC_WST,barn);load_x(d+1,xo^(uint32_t)CX_DC_XST);}
cxT128_t128b_commit();
cxT128_t128b_mbar_wait(barc,pc);
const uint32_t cb=cthr+wo;
{
const uint32_t sa=sthr+wo;
const uint32_t a0=cxT128_t128b_lds32(sa),b0=cxT128_t128b_lds32(sa+8u);
const uint32_t a1=cxT128_t128b_lds32(sa+(uint32_t)CX_WCHUNK),b1=cxT128_t128b_lds32(sa+(uint32_t)CX_WCHUNK+8u);
__syncwarp();
sbuf[lane]=cxT128_t128b_scale_pair(a0,b0,k16);
sbuf[32+lane]=cxT128_t128b_scale_pair(a1,b1,k16);
__syncwarp();
}
codes(qa,cb);
#pragma unroll
for(int h=0;h<2;++h){
codes(qb,cb+(uint32_t)(h*CX_WCHUNK+512));
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[h*32+(mt*8+g)*2];
if constexpr(NT==1){
const uint32_t xso=xo+(uint32_t)(h*4096);
uint32_t bp[4];
#pragma unroll
for(int kg=0;kg<2;++kg){
if(kg==1){
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[h*32+(mt*8+g)*2+1];
}
#pragma unroll
for(int j=0;j<4;++j){
if((j&1)==0)cxT128_t128b_ldsm_x4(xl2[j>>1]+xso+(uint32_t)(kg*2048),bp[0],bp[1],bp[2],bp[3]);
uint32_t a[MT][4];
if(kg)deq(a,qb,ps,j);
else deq(a,qa,ps,j);
const uint32_t b0=bp[(j&1)*2],b1=bp[(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt){
if(j&1)cxT128_t128b_mma16816(accx[mt],a[mt],b0,b1);
else cxT128_t128b_mma16816(acc[mt][0],a[mt],b0,b1);
}
if(kg==1&&j==1&&h==0)codes(qa,cb+(uint32_t)CX_WCHUNK);
}
}
}else{
uint32_t afr[2][2][MT][4];
const uint32_t xsth=dx+xo+(uint32_t)(h*4096);
const uint32_t dlo=((xsth>>4)&0x3FFFu)|(1u<<16);
#pragma unroll
for(int kp=0;kp<4;++kp){
const int kg=kp>>1;
if(kp>=2)cxT128_t128b_wg_wait1();
if(kp==2){
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[h*32+(mt*8+g)*2+1];
}
#pragma unroll
for(int i=0;i<2;++i){
const int j=(kp&1)*2+i;
if(kg)deq(afr[kp&1][i],qb,ps,j);
else deq(afr[kp&1][i],qa,ps,j);
}
cxT128_t128b_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){
const int j=(kp&1)*2+i;
const uint64_t desc=(uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo+(uint32_t)((kg*2048+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT128_t128b_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);
}
cxT128_t128b_wg_commit();
if(kp==2&&h==0)codes(qa,cb+(uint32_t)CX_WCHUNK);
}
cxT128_t128b_wg_wait0();
}
}
{
const uint32_t tb=barc;barc=barn;barn=tb;
const uint32_t tp=pc;pc=pn;pn=tp^1u;
}
wo^=(uint32_t)CX_DC_WST;
xo^=(uint32_t)CX_DC_XST;
}
if((ND>>1)&1)phases^=3u;
cxT128_t128b_cpwait<0>();
__syncthreads();
if constexpr(NT==1){
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int c=0;c<4;++c)acc[a][0][c]+=accx[a][c];
}
int claimed=0;
if(tid==0)claimed=atomicAdd(qctr,1);

if constexpr(MODE==0){
#pragma unroll

for(int nt=0;nt<NT;++nt)
#pragma unroll
for(int cc=0;cc<2;++cc){
const int tok=nt*8+2*t+cc;
if(tok<m){
float v0,v1;
cxT128_t128b_silu2(acc[0][nt][cc],acc[0][nt][2+cc],acc[1][nt][cc],acc[1][nt][2+cc],gsc,v0,v1);
const size_t o=(size_t)(out_base+tok)*4096+tile*128+warp*16+g;
out[o]=__float2bfloat16(v0);
out[o+8]=__float2bfloat16(v1);
}
}

}else{
float wv[2][2];
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h)
wv[a][h]=gsc*(1.f+__bfloat162float(nw[tile*256+a*128+warp*16+g+8*h]));
cxT128_t128b_g2_store<NT,KS==4>(acc,wv,rid_s,m,g,t,warp,tile,yf);
__syncthreads();
}
if(tid==0)*s_next=claimed;
}

template<int MODE,int KS>
__device__ __forceinline__ void cxT128_t128b_run_unit(int ntsel,const uint8_t*wbase,const __nv_bfloat16*act,
const int*rows_s,const int*rid_s,int m,int ob,float gsc,int tile,
uint8_t*smem,__nv_bfloat16*out,__nv_bfloat16*yf,int*qctr,int*s_next,
int kbeg,int nchr,int*s_flag,uint32_t bar0,uint32_t&ph,
const __nv_bfloat16*__restrict__ nw,uint32_t m16,uint32_t m64){
switch(ntsel){
case 1:cxT128_t128b_dcu_gemm_unit<MODE,1,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,bar0,ph,nw,m16,m64,nchr);break;
case 2:cxT128_t128b_dcu_gemm_unit<MODE,2,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,bar0,ph,nw,m16,m64,nchr);break;
case 3:cxT128_t128b_gemm_unit<MODE,3,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,nullptr,nullptr,s_flag,bar0,ph,nw,m16,m64,nchr);break;
case 4:cxT128_t128b_gemm_unit<MODE,4,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,nullptr,nullptr,s_flag,bar0,ph,nw,m16,m64,nchr);break;
case 5:cxT128_t128b_gemm_unit<MODE,5,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,nullptr,nullptr,s_flag,bar0,ph,nw,m16,m64,nchr);break;
case 6:cxT128_t128b_gemm_unit<MODE,6,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,nullptr,nullptr,s_flag,bar0,ph,nw,m16,m64,nchr);break;
case 7:cxT128_t128b_gemm_unit<MODE,7,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,nullptr,nullptr,s_flag,bar0,ph,nw,m16,m64,nchr);break;
default:cxT128_t128b_gemm_unit<MODE,8,KS>(wbase,act,rows_s,rid_s,m,ob,gsc,tile,smem,out,yf,qctr,s_next,kbeg,nullptr,nullptr,s_flag,bar0,ph,nw,m16,m64,nchr);break;
}
}

__device__ __forceinline__ void cxT128_t128b_decode(const int4*s_items,int u,int n1,int n2,int hs,int hq,int nfull,
int&g2,int&k4,int&kbeg,int&nchr,int&tile,int&item,
int&gx,int&gy){
g2=u>=n1;
k4=u>=nfull;
const int v=u-nfull;
int slot=0;
kbeg=0;
nchr=CX_NCHUNK;
if(k4){
const int vq=4*hq;
if(v<vq){slot=v>>2;kbeg=(v&3)*(CX_NCHUNK/4);nchr=CX_NCHUNK/4;}
else{const int w=v-vq;slot=hq+(w>>3);kbeg=(w&7)*(CX_NCHUNK/8);nchr=CX_NCHUNK/8;}
}
const int pos=k4?(n2-hs+slot):(g2?u-n1:u);
const int uu=g2?cxT128_t128b_alt(pos,n2):cxT128_t128b_alt(pos,n1);
const int lg=g2?4:5;
const int4 grp=s_items[2*(uu>>lg)+1];
const int local=uu-(grp.x<<lg);
tile=grp.y==1?local:local/grp.y;
item=grp.x+local-tile*grp.y;
gx=grp.x;
gy=grp.y;
}

__device__ __forceinline__ void cxT128_t128b_worker(int t,const __nv_bfloat16*yf,const float*tw,const int*ids,int id_start,
__nv_bfloat16*out,int*rtcnt,float*s_wred,int*s_wrdy){
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
unsigned live=0u;
float wv[8];
#pragma unroll
for(int s=0;s<8;++s){
const int e=ids[t*8+s]-id_start;
const bool lv=e>=0&&e<32;
live|=lv?(1u<<s):0u;
wv[s]=lv?tw[t*8+s]:0.f;
}
const __nv_bfloat16*yb=yf+(size_t)t*8*4096+tid*8;
float acc[2][8];
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]=0.f;
unsigned pend=live;
while(pend){
if(tid==0&&(pend&(pend-1u))==0u){
const int sl=__ffs(pend)-1;
while(cxT128_t128b_ld_acquire(rtcnt+t*8+sl)<CX_RTGT)__nanosleep(32);
*s_wrdy=(int)pend;
}else if(tid==0){
unsigned rdy=0u;
while(true){
int c[8];
#pragma unroll
for(int s=0;s<8;++s)c[s]=((pend>>s)&1u)?cxT128_t128b_ld_relaxed(rtcnt+t*8+s):0;
#pragma unroll
for(int s=0;s<8;++s)rdy|=(((pend>>s)&1u)&&c[s]>=CX_RTGT)?(1u<<s):0u;
if(rdy)break;
__nanosleep(32);
}
asm volatile("fence.acq_rel.gpu;":::"memory");
*s_wrdy=(int)rdy;
}
__syncthreads();
unsigned rdy=(unsigned)*s_wrdy;
pend&=~rdy;
while(rdy){
const int sa=__ffs(rdy)-1;
rdy&=rdy-1u;
if(rdy){
const int sb=__ffs(rdy)-1;
rdy&=rdy-1u;
uint4 ra[2],rb[2];
#pragma unroll
for(int j=0;j<2;++j)ra[j]=__ldcg(reinterpret_cast<const uint4*>(yb+sa*4096+j*2048));
#pragma unroll
for(int j=0;j<2;++j)rb[j]=__ldcg(reinterpret_cast<const uint4*>(yb+sb*4096+j*2048));
float va[2][8],vb[2][8];
#pragma unroll
for(int j=0;j<2;++j){cxT128_t128b_unpack8(ra[j],va[j]);cxT128_t128b_unpack8(rb[j],vb[j]);}
float qa=0.f,qb=0.f;
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int i=0;i<8;++i){qa+=va[j][i]*va[j][i];qb+=vb[j][i]*vb[j][i];}
#pragma unroll
for(int o=16;o>0;o>>=1){
qa+=__shfl_xor_sync(0xffffffffu,qa,o);
qb+=__shfl_xor_sync(0xffffffffu,qb,o);
}
if(lane==0){s_wred[warp]=qa;s_wred[8+warp]=qb;}
__syncthreads();
float wa=0.f,wb=0.f;
#pragma unroll
for(int s=0;s<8;++s){
if(s==sa)wa=wv[s];
if(s==sb)wb=wv[s];
}
float tota=0.f,totb=0.f;
#pragma unroll
for(int w=0;w<8;++w){tota+=s_wred[w];totb+=s_wred[8+w];}
const float ca=wa*rsqrtf(tota*(1.f/4096.f)+1e-8f);
const float cb=wb*rsqrtf(totb*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]+=ca*va[j][i]+cb*vb[j][i];
__syncthreads();
}else{
uint4 ra[2];
#pragma unroll
for(int j=0;j<2;++j)ra[j]=__ldcg(reinterpret_cast<const uint4*>(yb+sa*4096+j*2048));
float va[2][8];
#pragma unroll
for(int j=0;j<2;++j)cxT128_t128b_unpack8(ra[j],va[j]);
float qa=0.f;
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int i=0;i<8;++i)qa+=va[j][i]*va[j][i];
#pragma unroll
for(int o=16;o>0;o>>=1)qa+=__shfl_xor_sync(0xffffffffu,qa,o);
if(lane==0)s_wred[warp]=qa;
__syncthreads();
float wa=0.f;
#pragma unroll
for(int s=0;s<8;++s)if(s==sa)wa=wv[s];
float tot=0.f;
#pragma unroll
for(int w=0;w<8;++w)tot+=s_wred[w];
const float ca=wa*rsqrtf(tot*(1.f/4096.f)+1e-8f);
#pragma unroll
for(int j=0;j<2;++j)
#pragma unroll
for(int i=0;i<8;++i)acc[j][i]+=ca*va[j][i];
__syncthreads();
}
}
}
if(tid==0){
#pragma unroll
for(int s=0;s<8;++s)
if((live>>s)&1u)rtcnt[t*8+s]=0;
}
__nv_bfloat16*op=out+(size_t)t*4096+tid*8;
#pragma unroll
for(int j=0;j<2;++j){
__nv_bfloat162 b0=__floats2bfloat162_rn(acc[j][0],acc[j][1]);
__nv_bfloat162 b1=__floats2bfloat162_rn(acc[j][2],acc[j][3]);
__nv_bfloat162 b2=__floats2bfloat162_rn(acc[j][4],acc[j][5]);
__nv_bfloat162 b3=__floats2bfloat162_rn(acc[j][6],acc[j][7]);
uint4 o;
o.x=*reinterpret_cast<uint32_t*>(&b0);
o.y=*reinterpret_cast<uint32_t*>(&b1);
o.z=*reinterpret_cast<uint32_t*>(&b2);
o.w=*reinterpret_cast<uint32_t*>(&b3);
*reinterpret_cast<uint4*>(op+j*2048)=o;
}
}

__global__ void __launch_bounds__(256,2)
cxT128_t128b_fused_kernel(const uint8_t*__restrict__ w13,const float*__restrict__ gs13,
const uint8_t*__restrict__ w2,const float*__restrict__ gs2,
const __nv_bfloat16*x,const int*ids,int n,int id_start,
__nv_bfloat16*inter,int*meta,int*g1cnt,__nv_bfloat16*yf,
const __nv_bfloat16*__restrict__ nw,uint32_t m16,uint32_t m64,
const float*tw,__nv_bfloat16*outp,int*rtcnt){
extern __shared__ __align__(1024)uint8_t smem[];
__shared__ int s_next,s_flag;
__shared__ int s_nitems;
__shared__ int4 s_items[2*CX_MAX_ITEMS];
__shared__ unsigned short s_routes[CX_MAXR];
__shared__ int s_part[8][32];
__shared__ int s_off[32];
__shared__ int s_cnt[32];
__shared__ float s_wred[16];
__shared__ float s_gs[64];
__shared__ int s_wrdy;
__shared__ __align__(8)uint64_t s_bar[CX_STAGES];
int*rows_s=reinterpret_cast<int*>(smem+CX_STAGES*CX_WCHUNK+CX_STAGES*CX_XSTAGE+1024);
int*rid_s=rows_s+CX_TOKMAX;
int*s_wc=reinterpret_cast<int*>(smem+CX_STAGES*CX_WCHUNK);
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar0=(uint32_t)__cvta_generic_to_shared(&s_bar[0]);
cxT128_t128b_pdl_wait();
float gsv=0.f;
if(tid<64)gsv=tid<32?gs13[tid]:gs2[tid-32];
int ev[CX_KR];
#pragma unroll
for(int k=0;k<CX_KR;++k){
const int r=tid+k*256;
ev[k]=r<n?ids[r]:(id_start-1);
}
if(tid>=64&&tid<96){
const int nl=(n>>3)*64;
for(int li=(int)blockIdx.x+(tid-64)*(int)gridDim.x;li<nl;li+=32*(int)gridDim.x)
asm volatile("prefetch.global.L2 [%0];"::"l"(reinterpret_cast<const char*>(x)+(size_t)li*128));
}
int claim0=0;
if(tid==0){
#pragma unroll
for(int s=0;s<CX_STAGES;++s)cxT128_t128b_mbar_init(bar0+8u*s,1);
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
claim0=atomicAdd(meta+1,1);
}
cxT128_t128b_pdl_trigger();
uint32_t phases=0;
for(int i=tid;i<CX_NB*32;i+=256)s_wc[i]=0;
if(tid<32)s_cnt[tid]=0;
if(tid<64)s_gs[tid]=gsv;
#pragma unroll
for(int k=0;k<CX_KR;++k){
int e=ev[k]-id_start;
if(e<0||e>=32)e=-1;
ev[k]=e;
}
if(tid==0)s_next=claim0;
__syncthreads();
int rk[CX_KR];
#pragma unroll
for(int k=0;k<CX_KR;++k){
const int b=warp+8*k;
const unsigned mm=__match_any_sync(0xffffffffu,ev[k]);
rk[k]=__popc(mm&((1u<<lane)-1u));
if(ev[k]>=0&&rk[k]==0){
const int pc=__popc(mm);
s_wc[b*32+ev[k]]=pc;
atomicAdd(&s_cnt[ev[k]],pc);
}
}
__syncthreads();
const int hs_cap=(int)(gridDim.x*CX_HS_NUM)/CX_HS_DEN;
const int he_cap=(int)gridDim.x/CX_HE_DEN;
auto prologue=[&](const uint8_t*wb,int kb,bool dc){
if(tid==0){
asm volatile("fence.proxy.async.shared::cta;":::"memory");
if(dc){
cxT128_t128b_mbar_expect(bar0,CX_DC_WST);
cxT128_t128b_bulk(sw,wb+(size_t)kb*CX_WCHUNK,CX_DC_WST,bar0);
}else{
#pragma unroll
for(int st=0;st<CX_STAGES-1;++st){
cxT128_t128b_mbar_expect(bar0+8u*st,CX_WCHUNK);
cxT128_t128b_bulk(sw+st*CX_WCHUNK,wb+(size_t)(kb+st)*CX_WCHUNK,CX_WCHUNK,bar0+8u*st);
}
}
}
};
if(warp==0){
const unsigned full=0xffffffffu;
const int c=s_cnt[lane];
const int nch=(c+CX_TOKMAX-1)/CX_TOKMAX;
unsigned gt=0u;
{
unsigned eq=full;
#pragma unroll
for(int bit=10;bit>=0;--bit){
const bool mb=(c>>bit)&1;
const unsigned bb=__ballot_sync(full,mb);
if(mb)eq&=bb;
else{gt|=eq&bb;eq&=~bb;}
}
gt|=eq&((1u<<lane)-1u);
}
int i0=0,total=0;
#pragma unroll
for(int b=0;b<5;++b){
const unsigned nb=__ballot_sync(full,(nch>>b)&1);
i0+=__popc(nb&gt)<<b;
total+=__popc(nb)<<b;
}
const int msz=cxT128_t128b_isz(c,nch);
const int u0=s_next,n1f=total*CX_T1;
if(u0<n1f){
const int l=cxT128_t128b_alt(u0,n1f)-(i0<<5),t=l/max(nch,1),j=__ffs(__ballot_sync(full,l>=0&&l<32*nch))-1,q=__shfl_sync(full,t,j),z=__shfl_sync(full,min(c-(l-t*nch)*msz,msz),j);
if(lane==0)prologue(w13+(size_t)(j*CX_T1+q)*CX_NCHUNK*CX_WCHUNK,0,z<=16);
}
int inc=c;
#pragma unroll
for(int o=1;o<32;o<<=1){
const int v=__shfl_up_sync(full,inc,o);
if(lane>=o)inc+=v;
}
const int off=inc-c;
s_off[lane]=off;
for(int k=0;k<nch;++k){
s_items[2*(i0+k)]=make_int4(lane,k*msz,min(c-k*msz,msz),off+k*msz);
s_items[2*(i0+k)+1]=make_int4(i0,nch,0,0);
}
if(lane==0)s_nitems=total;
__syncwarp();
if(lane==0&&u0>=n1f){
const int n2f=total*CX_T2;
const int hsf=min(hs_cap,n2f);
const int hef=min(he_cap,hsf);
const int nfullf=n1f+n2f-hsf;
const int nuf=n1f+n2f+3*hsf+4*hef;
if(claim0<nuf){
int g2,k4,kbeg,nchr,tile,item,gx,gy;
cxT128_t128b_decode(s_items,claim0,n1f,n2f,hsf,hsf-hef,nfullf,g2,k4,kbeg,nchr,tile,item,gx,gy);
const int4 it0=s_items[2*item];
const int e=it0.x;
const int tiles=g2?CX_T2:CX_T1;
prologue((g2?w2:w13)+(size_t)(e*tiles+tile)*CX_NCHUNK*CX_WCHUNK,kbeg,it0.z<=16);
}
}
}
{
int run=0;
#pragma unroll
for(int j=0;j<6;++j){
const int idx=(6*warp+j)*32+lane;
const int c=s_wc[idx];
s_wc[idx]=run;
run+=c;
}
s_part[warp][lane]=run;
}
__syncthreads();
if(warp==0){
int c=0;
#pragma unroll
for(int w=0;w<8;++w){
const int v=s_part[w][lane];
s_part[w][lane]=c;
c+=v;
}
}
__syncthreads();
const int n_items=s_nitems;
const int n1=n_items*CX_T1;
const int n2=n_items*CX_T2;
const int hs4=min(hs_cap,n2);
const int he8=min(he_cap,hs4);
const int hq=hs4-he8;
const int nfull=n1+n2-hs4;
const int nu=n1+n2+3*hs4+4*he8;
int u=s_next;
#pragma unroll
for(int k=0;k<CX_KR;++k){
const int e=ev[k];
if(e>=0){
const int b=warp+8*k;
const int pos=s_off[e]+s_part[b/6][e]+s_wc[b*32+e]+rk[k];
s_routes[pos]=(unsigned short)(tid+k*256);
}
}
__syncthreads();
bool first=true;
while(u<nu){
int g2,k4,kbeg,nchr,tile,item,gx,gy;
cxT128_t128b_decode(s_items,u,n1,n2,hs4,hq,nfull,g2,k4,kbeg,nchr,tile,item,gx,gy);
const int4 it=s_items[2*item];
const int e=it.x,m=it.z,ob=it.w;
const int tiles=g2?CX_T2:CX_T1;
const uint8_t*wbase=(g2?w2:w13)+(size_t)(e*tiles+tile)*CX_NCHUNK*CX_WCHUNK;
if(!first)prologue(wbase,kbeg,m<=16);
first=false;
const float gsc=s_gs[g2?32+e:e];
if(g2){
if(tid==0){
while(cxT128_t128b_ld_acquire(g1cnt+item)<CX_T1)__nanosleep(128);
}
__syncthreads();
}
if(tid<CX_TOKMAX){
const int r=tid<m?(int)s_routes[ob+tid]:-1;
rid_s[tid]=r;
rows_s[tid]=tid<m?(g2?(ob+tid):(r>>3)):-1;
}
__syncthreads();
const int ntsel=(m+7)>>3;
if(g2){
if(k4)cxT128_t128b_run_unit<1,4>(ntsel,wbase,inter,rows_s,rid_s,m,ob,gsc,tile,smem,inter,yf,meta+1,&s_next,kbeg,nchr,&s_flag,bar0,phases,nw,m16,m64);
else cxT128_t128b_run_unit<1,0>(ntsel,wbase,inter,rows_s,rid_s,m,ob,gsc,tile,smem,inter,yf,meta+1,&s_next,0,CX_NCHUNK,&s_flag,bar0,phases,nw,m16,m64);
if(tid<m){
__threadfence();
cxT128_t128b_red_addn(rtcnt+rid_s[tid],k4?nchr:CX_NCHUNK);
}
}else{
const int gi=gx*CX_T2+(tile>>1)*gy+(item-gx);
if(cxT128_t128b_alt_inv(gi,n2)>=n2-hs4){
uint4*yb=reinterpret_cast<uint4*>(yf+tile*128);
for(int i=tid;i<m*16;i+=256){
const int r=i>>4,s=i&15;
yb[(size_t)rid_s[r]*512+s]=make_uint4(0u,0u,0u,0u);
}
}
cxT128_t128b_run_unit<0,0>(ntsel,wbase,x,rows_s,rid_s,m,ob,gsc,tile,smem,inter,yf,meta+1,&s_next,0,CX_NCHUNK,&s_flag,bar0,phases,nw,m16,m64);
__syncthreads();
if(tid==0){
__threadfence();
atomicAdd(g1cnt+item,1);
}
}
__syncthreads();
u=s_next;
}
const int wt=u-nu;
int xo=0;
if(tid==0){
asm volatile("fence.acq_rel.gpu;":::"memory");
xo=cxT128_t128b_atom_addn(meta+2,1);
}
if(wt<(n>>3))cxT128_t128b_worker(wt,yf,tw,ids,id_start,outp,rtcnt,s_wred,&s_wrdy);
if(tid==0&&xo==(int)gridDim.x-1){
asm volatile("fence.acq_rel.gpu;":::"memory");
meta[1]=0;
for(int i=0;i<CX_MAX_ITEMS;++i)g1cnt[i]=0;
meta[2]=0;
}
}

static bool cxT128_t128b_attr_set=false;
static int cxT128_t128b_num_sms=132;

void cxT128_t128b_run(torch::Tensor x,torch::Tensor ids,torch::Tensor w13,torch::Tensor gs13,
torch::Tensor w2,torch::Tensor gs2,torch::Tensor meta,torch::Tensor g1cnt,
torch::Tensor inter,torch::Tensor yf,torch::Tensor tw,torch::Tensor nw,
torch::Tensor rtcnt,torch::Tensor out,int64_t id_start,int64_t m16,int64_t m64){
auto stream=at::cuda::getCurrentCUDAStream();
const int n=(int)ids.numel();
TORCH_CHECK(n <= CX_MAXR, "cxT128_t128b path supports T <= 192");
TORCH_CHECK(rtcnt.numel() >= n, "cxT128_t128b needs one route counter per route");
if(!cxT128_t128b_attr_set){
cudaFuncSetAttribute(cxT128_t128b_fused_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,CX_SMEM_BYTES);
int dev;cudaGetDevice(&dev);
cudaDeviceGetAttribute(&cxT128_t128b_num_sms,cudaDevAttrMultiProcessorCount,dev);
cxT128_t128b_attr_set=true;
}
const int grid=cxT128_t128b_num_sms*2;
TORCH_CHECK(grid >= (int)x.size(0), "cxT128_t128b fold: every token needs an overshoot ticket (grid >= T)");
cxT128_t128b_fused_kernel<<<grid,256,CX_SMEM_BYTES,stream>>>(
(const uint8_t*)w13.data_ptr(),(const float*)gs13.data_ptr<float>(),
(const uint8_t*)w2.data_ptr(),(const float*)gs2.data_ptr<float>(),
(const __nv_bfloat16*)x.data_ptr(),(const int*)ids.data_ptr<int>(),n,(int)id_start,
(__nv_bfloat16*)inter.data_ptr(),meta.data_ptr<int>(),g1cnt.data_ptr<int>(),
(__nv_bfloat16*)yf.data_ptr(),(const __nv_bfloat16*)nw.data_ptr(),(uint32_t)m16,(uint32_t)m64,
(const float*)tw.data_ptr<float>(),(__nv_bfloat16*)out.data_ptr(),rtcnt.data_ptr<int>());
}
"""
cxT128_t128b_CPP__T128=r"""
#include <torch/extension.h>
void cxT128_t128b_run(torch::Tensor x,torch::Tensor ids,torch::Tensor w13,torch::Tensor gs13,
torch::Tensor w2,torch::Tensor gs2,torch::Tensor meta,torch::Tensor g1cnt,
torch::Tensor inter,torch::Tensor yf,torch::Tensor tw,torch::Tensor nw,
torch::Tensor rtcnt,torch::Tensor out,int64_t id_start,int64_t m16,int64_t m64);
"""
cxT128_t128b_HOLD__T128=[None]
def cxT128_t128b_ext__T128():
 if cxT128_t128b_HOLD__T128[0]is None:
  from torch.utils.cpp_extension import load_inline
  a=cxT128_t128b_HEAD__T128+cxT128_t128b_wg_src__T128()+cxT128_t128b_BODY__T128
  cxT128_t128b_HOLD__T128[0]=load_inline(name="cxT128_t128b_radixrank_xpf_fastsilu_v2_x53c44d353_s6pt40_y16",cpp_sources=cxT128_t128b_CPP__T128,cuda_sources=a,functions=["cxT128_t128b_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],verbose=False)
 return cxT128_t128b_HOLD__T128[0]
def cand_prepare_T128(weights,state):
 if not state.get("large_ok",False):
  return state
 t=cxT128_t128b_torch__T128
 c=state.setdefault("cxT128",{})
 if not state.get("large_ok",False)or "large"not in state:
  c["t128b"]={"ok":False}
  return state
 a=weights["w13"].device
 c["t128b"]={"ok":True,"meta":t.zeros(4,dtype=t.int32,device=a),"g1cnt":t.zeros(64,dtype=t.int32,device=a),"rtcnt":t.zeros(1536,dtype=t.int32,device=a),"pnw":weights["post_expert_norm"].to(t.bfloat16).contiguous(),"ext":cxT128_t128b_ext__T128(),}
 t.cuda.synchronize()
 return state
def cxT128_t128b_go__T128(x,ids,tw,state,id_start,w_start,count):
 t=cxT128_t128b_torch__T128
 C=state.get("cxT128",{}).get("t128b")
 if C is None or not C.get("ok",False)or "large"not in state:
  raise RuntimeError("cxT128_t128b path needs the MOE_LARGE packing (positive normal E4M3 block scales)")
 start=int(w_start)
 if int(count)!=32:
  raise ValueError("cxT128_t128b path requires 32 local experts")
 L=state["large"]
 x=x.contiguous()
 T=x.shape[0]
 if T>192:
  raise ValueError("cxT128_t128b path supports T <= 192")
 n=T*8
 a=x.device
 if ids.dtype!=t.int32:
  ids=ids.to(t.int32)
 ids=ids.contiguous()
 if tw.dtype!=t.float32:
  tw=tw.float()
 tw=tw.contiguous()
 e=slice(start,start+32)
 c=t.empty((n,4096),dtype=t.bfloat16,device=a)
 j=t.empty((n,4096),dtype=t.float32,device=a).view(t.bfloat16)
 out=t.empty((T,4096),dtype=t.bfloat16,device=a)
 C["ext"].cxT128_t128b_run(x,ids,L["w13"][e],L["gs13"][e],L["w2"][e],L["gs2"][e],C["meta"],C["g1cnt"],c,j,tw,C["pnw"],C["rtcnt"],out,int(id_start),16,64)
 return out
def cand_run_T128(data,state):
 if "cxT128"not in state or not _cx_s1_ok(state["cxT128"])or data["config"]["local_count"]!=32:
  return _dl_base_kernel_fn(data,state)
 cfg=data["config"]
 start,a=int(cfg["local_start"]),int(cfg["local_count"])
 return cxT128_t128b_go__T128(data["hidden_states"],data["topk_ids"],data["topk_weights"],state,start,start,a)
import torch as cxT256_t9t_torch__T256
def cxT256_t9t_wg_src__T256():
 b=[]
 for c in range(2,9):
  a=c*4
  h=",".join("%%%d"%i for i in range(a))
  g=",".join("%%%d"%(a+i)for i in range(4))
  e=", ".join('"+f"(c[%d])'%i for i in range(a))
  b.append('  if constexpr (NT == %d) {\n' 'asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0; }"\n' '      : %s : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");\n' '  }\n'%(c,c*8,h,g,a+4,e))
 return("template <int NT> __device__ __forceinline__ void cxT256_t9t_wg_mma(float* c, const uint32_t* a, uint64_t desc) {\n"+"".join(b)+"}\n")
cxT256_t9t_HEAD__T256=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define KC 128
#define NCHUNK 32
#define WCHUNK 18432
#define CODEB 16384
#define STAGES 3
#define TOKMAX 64
#define KSPLIT_Q 2
#define KS_MAX 1024
#define KS4_E 2
#define WGMIN 2
#define XSTAGE (TOKMAX * 256)
#define MAX_ITEMS 160
#define MAX_IT 96
#define MAXR 2560
#define RK 10
#define T1 32
#define T2 16
#define DC_WST (2 * WCHUNK)
#define DC_XOFF 73728
#define DC_SBOFF 90112
#define CX_PAIRMAX 6
#define CX_DCMAXM 32
#define CX_ROWOFF (DC_XOFF + 2 * 4 * 4096)
#define SMEM_BYTES (CX_ROWOFF + 2 * TOKMAX * 4)
#define G1GRP_OFF 160
#define G1CNT_N 160
#define KSG_OFF 384
#define CX_POLL_TID 32
#define CX_TBL_TID 64
#define CX_HE_DIV 12

static_assert(STAGES==3,"carried stage index assumes a 3-stage ring");static_assert(STAGES*WCHUNK+STAGES*XSTAGE+1024<=CX_ROWOFF,"3-stage ring below the row tables");static_assert(DC_SBOFF>=DC_XOFF+2*2048&&DC_SBOFF+8*512<=CX_ROWOFF,"pair scale buffer placement");static_assert(T1==32&&T2==16,"unit decode uses shifts for the tile counts");static_assert(MAX_ITEMS<=G1CNT_N&&KSG_OFF+4*MAX_ITEMS<=KS_MAX,"item counters in g1cnt, group counters in the kscnt tail");static_assert(CX_TBL_TID+TOKMAX<=256&&CX_POLL_TID<CX_TBL_TID&&CX_POLL_TID>=32,"prologue roles disjoint");static_assert(8*256*8<=TOKMAX*256*2,"BF16 fragment-ordered piece fits in half an FP32 piece");static_assert(MAXR<4096,"12-bit count radix in the in-CTA routing path");__device__ __forceinline__ int cxT256_t9t_snext(int s){return s==STAGES-1?0:s+1;}__device__ __forceinline__ int cxT256_t9t_sprev(int s){return s==0?STAGES-1:s-1;}__device__ __forceinline__ void cxT256_t9t_cp_async16(uint32_t dst,const void*src,int bytes){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
::"r"(dst),"l"(src),"r"(bytes));}__device__ __forceinline__ void cxT256_t9t_cp16f(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src));}__device__ __forceinline__ void cxT256_t9t_cp_commit(){asm volatile("cp.async.commit_group;\n"::);}template<int N>__device__ __forceinline__ void cxT256_t9t_cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}__device__ __forceinline__ void cxT256_t9t_mbar_init(uint32_t a,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(a),"r"(n):"memory");}__device__ __forceinline__ void cxT256_t9t_mbar_expect(uint32_t a,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(a),"r"(bytes):"memory");}__device__ __forceinline__ void cxT256_t9t_bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}__device__ __forceinline__
void cxT256_t9t_mbar_wait(uint32_t a,uint32_t parity){uint32_t done;do{asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(done):"r"(a),"r"(parity):"memory");}while(!done);}__device__ __forceinline__ void cxT256_t9t_pdl_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}__device__ __forceinline__ void cxT256_t9t_silu4(const float*ga,const float*ua,float gsc,float*v){float gt[4],up[4],d[4];
#pragma unroll
for(int i=0;i<4;++i){gt[i]=ga[i]*gsc;up[i]=ua[i]*gsc;d[i]=1.0f+__expf(fminf(-gt[i],20.0f));}const float p02=d[0]*d[2],p13=d[1]*d[3];const float rq=__frcp_rn(p02*p13);const float r02=p13*rq,r13=p02*rq;v[0]=gt[0]*(d[2]*r02)*up[0];v[2]=gt[2]*(d[0]*r02)*up[2];v[1]=gt[1]*(d[3]*r13)*up[1];v[3]=gt[3]*(d[1]*r13)*up[3];}__device__ __forceinline__ float cxT256_t9t_tanh(float x){float y;asm("tanh.approx.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__ __forceinline__ void cxT256_t9t_pdl_trigger(){asm volatile("griddepcontrol.launch_dependents;\n":::"memory");}__device__ __forceinline__ int cxT256_t9t_ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void cxT256_t9t_red2(__nv_bfloat16*p,__nv_bfloat162 v){const uint32_t u=*reinterpret_cast<uint32_t*>(&v);asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n"::"l"(p),"r"(u):"memory");}__device__ __forceinline__ uint32_t cxT256_t9t_bmul2(uint32_t a,uint32_t b){uint32_t d;asm("mul.rn.bf16x2 %0, %1, %2;"
:"=r"(d):"r"(a),"r"(b));return d;}__device__ __forceinline__ void cxT256_t9t_lds4(uint32_t addr,uint4&v){asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr):"memory");}__device__ __forceinline__ uint32_t cxT256_t9t_lds32(uint32_t addr){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];":"=r"(v):"r"(addr):"memory");return v;}__device__ __forceinline__ unsigned short cxT256_t9t_lds16(uint32_t addr){unsigned short v;asm volatile("ld.shared.b16 %0, [%1];":"=h"(v):"r"(addr):"memory");return v;}__device__ __forceinline__ void cxT256_t9t_e4m3x2_f32(unsigned short s,float&f0,float&f1){asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }":"=f"(f0),"=f"(f1):"h"(s));}__device__ __forceinline__ void cxT256_t9t_sts4(uint32_t addr,const uint4&v){asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"::"r"(addr),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__ __forceinline__ uint32_t cxT256_t9t_bmul2_lo(uint32_t a,
uint32_t s){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n":"=r"(d):"r"(a),"r"(s));return d;}__device__ __forceinline__ uint32_t cxT256_t9t_bmul2_hi(uint32_t a,uint32_t s){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n":"=r"(d):"r"(a),"r"(s));return d;}__device__ __forceinline__ uint32_t cxT256_t9t_prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;\n":"=r"(d):"r"(a),"r"(b),"r"(sel));return d;}__device__ __forceinline__ void cxT256_t9t_mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}__device__ __forceinline__ void cxT256_t9t_mma0(float*d,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
:"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),"f"(0.f),"f"(0.f),"f"(0.f),"f"(0.f));}__device__ __forceinline__ void cxT256_t9t_ldsm_x2(uint32_t addr,uint32_t&r0,uint32_t&r1){asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n":"=r"(r0),"=r"(r1):"r"(addr));}__device__ __forceinline__ void cxT256_t9t_ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void cxT256_t9t_dq_sp(uint32_t q,uint32_t sp,uint32_t*a,uint32_t m16,uint32_t m64){const uint32_t s5u=__funnelshift_r(q,q,10);const uint32_t r0=q&0x81C081C0u;const uint32_t r1=(q&0x10381038u)*8u;const uint32_t r2=s5u&0x81C081C0u;const uint32_t r3=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;a[0]=cxT256_t9t_bmul2_lo(r0,sp);a[1]=cxT256_t9t_bmul2_hi(r1,sp);a[2]=cxT256_t9t_bmul2_lo(r2,sp);a[3]=cxT256_t9t_bmul2_hi(r3,sp);}__device__ __forceinline__
void cxT256_t9t_dqr(uint32_t q,uint32_t*a,uint32_t m16,uint32_t m64){const uint32_t s5u=__funnelshift_r(q,q,10);a[0]=q&0x81C081C0u;a[1]=(q&0x10381038u)*8u;a[2]=s5u&0x81C081C0u;a[3]=((s5u&0x001B001Bu)*0x1084u)&0x81C081C0u;}__device__ __forceinline__ uint4 cxT256_t9t_scale_pair(uint32_t wa,uint32_t wb,uint32_t m16){uint4 pr;pr.x=cxT256_t9t_prmt(wa,wb,0xC480u)*m16+0x70007000u;pr.y=cxT256_t9t_prmt(wa,wb,0xD591u)*m16+0x70007000u;pr.z=cxT256_t9t_prmt(wa,wb,0xE6A2u)*m16+0x70007000u;pr.w=cxT256_t9t_prmt(wa,wb,0xF7B3u)*m16+0x70007000u;return pr;}__device__ __forceinline__ void cxT256_t9t_scale_conv(const uint8_t*wst,uint4*sbuf,int warp,int lane,uint32_t m16){const uint32_t*src=reinterpret_cast<const uint32_t*>(wst+CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);const uint32_t wa=src[0],wb=src[2];sbuf[lane]=cxT256_t9t_scale_pair(wa,wb,m16);}__device__ __forceinline__ uint32_t cxT256_t9t_u4c(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}__device__ __forceinline__ uint32_t cxT256_t9t_pk2(float a,float b){__nv_bfloat162
h=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&h);}__device__ __forceinline__ float2 cxT256_t9t_up2(uint32_t u){return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u));}__device__ __forceinline__ int cxT256_t9t_alt(int p,int n){return(p&1)?(n-1-(p>>1)):(p>>1);}__device__ __forceinline__ int cxT256_t9t_alt_tail(int p,int n,int w){const int p0=n>w?n-w:0;if(p<p0)return(p&1)?(n-1-(p>>1)):(p>>1);return((p0+1)>>1)+(p-p0);}__device__ __forceinline__ int cxT256_t9t_per(int c,int nch){return nch>0?((((c+nch-1)/nch)+7)&~7):0;}__device__ __forceinline__ bool cxT256_t9t_dc_sel(int k4,int m){return k4||m<=CX_DCMAXM;}__device__ __forceinline__ int cxT256_t9t_hs2(int gridf,int np){return max(0,min(min((KSPLIT_Q*gridf)/16,gridf>>1),np));}__device__ __forceinline__ void cxT256_t9t_wg_fence(){asm volatile("wgmma.fence.sync.aligned;":::"memory");}__device__ __forceinline__ void cxT256_t9t_wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;":::"memory");}__device__ __forceinline__ void cxT256_t9t_wg_wait0(){asm volatile("wgmma.wait_group.sync.aligned 0;"
:::"memory");}__device__ __forceinline__ void cxT256_t9t_wg_wait1(){asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");}
"""
cxT256_t9t_BODY__T256=r"""
__global__ void __launch_bounds__(1024)cxT256_t9t_route_kernel(const int*ids,int n,int id_start,int gridf,int*__restrict__ routes,int4*__restrict__ items,int*__restrict__ meta,int*__restrict__ g1cnt,int*__restrict__ kscnt){__shared__ int scnt[32],spos[32];const int tid=threadIdx.x,lane=tid&31;const unsigned full=0xffffffffu;const unsigned ltmask=(1u<<lane)-1u;int ev[4];
#pragma unroll
for(int k=0;k<4;++k){const int r=tid+k*1024;int e=r<n?ids[r]-id_start:-1;if(e<0||e>=32)e=-1;ev[k]=e;}cxT256_t9t_pdl_trigger();if(tid<32)scnt[tid]=0;if(tid<G1CNT_N)g1cnt[tid]=0;if(tid<KS_MAX)kscnt[tid]=0;__syncthreads();unsigned mm[4];int rk[4];
#pragma unroll
for(int k=0;k<4;++k){mm[k]=0u;rk[k]=0;if(k*1024<n){mm[k]=__match_any_sync(full,ev[k]);rk[k]=__popc(mm[k]&ltmask);if(ev[k]>=0&&rk[k]==0)atomicAdd(&scnt[ev[k]],__popc(mm[k]));}}__syncthreads();if(tid<32){const int c=scnt[tid];int inc=c;
#pragma unroll
for(int o=1;o<32;o<<=1){int v=__shfl_up_sync(full,inc,o);if(tid>=o)inc+=v;}const int off=inc-c;spos[tid]=off;const int nch=(c+TOKMAX-1)/TOKMAX;const int per=cxT256_t9t_per(c,nch);int i0=0,total=0;for(int j=0;j<32;++j){int cj=__shfl_sync(full,c,j);int nj=(cj+TOKMAX-1)/TOKMAX;total+=nj;if(cj>c||(cj==c&&j<tid))i0+=nj;}for(int k=0;k<nch;++k){items[2*(i0+k)]=make_int4(tid,k*per,min(c-k*per,per),off+k*per);items[2*(i0+k)+1]=make_int4(i0,nch,0,0);}const int nl=__popc(__ballot_sync(full,c>0&&c<=8));const int nh1=(total-nl)*T1;const int n1=nh1+nl*(T1/2),n2=total*T2;const int hs4=min(min(min((KS4_E*gridf)/8,nl*T2),n2),KS_MAX/2);const int hs2=cxT256_t9t_hs2(gridf,n2-hs4);const int he=min(hs4,gridf/CX_HE_DIV);if(tid==31){meta[0]=total;meta[2]=n1;meta[3]=n2;meta[4]=hs2;meta[5]=hs4;meta[6]=n1+n2-hs2-hs4;meta[7]=n1+n2+hs2+3*hs4+4*he;meta[8]=nh1;meta[9]=total-nl;meta[10]=he;}}__syncthreads();
#pragma unroll
for(int k=0;k<4;++k){if(k*1024<n){int base=0;if(ev[k]>=0&&rk[k]==0)base=atomicAdd(&spos[ev[k]],__popc(mm[k]));base=__shfl_sync(full,base,__ffs(mm[k])-1);if(ev[k]>=0)routes[base+rk[k]]=tid+k*1024;}}__syncthreads();__syncthreads();}template<int MODE,int NT,int KS>__device__ __forceinline__ void cxT256_t9t_gemm_unit(const uint8_t*__restrict__ wbase,const __nv_bfloat16*act,const int*rows_s,const int*rid_s,const int m,int out_base,float gsc,int tile,uint8_t*smem,__nv_bfloat16*out,int*qctr,int*s_next,int kbeg,float*part,int*kscnt,int*s_flag,uint32_t bar0,uint32_t&phases,const __nv_bfloat16*nw,float*__restrict__ ssp,uint32_t m16,uint32_t m64,uint32_t m20,const int*gwp,int wh,int nchr){constexpr int NCH=KS==4?NCHUNK/4:(KS?NCHUNK/2:NCHUNK);static_assert(KS!=4||(MODE==1&&NT==1),"K-split light pieces are G2 n8 units");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int g=lane>>2,t=lane&3;uint8_t*smem_w=smem;const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem_w);const uint32_t sx=((uint32_t)__cvta_generic_to_shared(smem+STAGES
*WCHUNK)+1023u)&~1023u;constexpr bool WG=NT>=WGMIN;constexpr bool SCB=NT<=6;constexpr bool PF=WG&&NT<=4;constexpr bool PF2=(NT==1||NT==4||NT==5||NT==6);constexpr bool DCN=NT<=4;constexpr bool WSB=WG&&!DCN;constexpr int ROWS=NT*8;constexpr int MT=2;constexpr bool HW=(MODE==1)&&(NT<=3);static_assert(!DCN||ROWS<=CX_DCMAXM,"double-chunk ring row limit");uint4*sbuf=reinterpret_cast<uint4*>(smem+(sx-sw)+((warp>>2)?TOKMAX*128:0)+48*128+(warp&3)*512);float acc[MT][NT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int b=0;b<NT;++b)
#pragma unroll
for(int c=0;c<4;++c)acc[a][b][c]=0.f;float wv[2][2];if constexpr(HW){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h)wv[a][h]=gsc*__bfloat162float(__ldcg(nw+tile*256+a*128+warp*16+g+8*h));}auto load_w=[&](int c,int st){if(tid==0){const uint32_t bar=bar0+8u*st;asm volatile("fence.proxy.async.shared::cta;":::"memory");cxT256_t9t_mbar_expect(bar,WCHUNK);cxT256_t9t_bulk_g2s(sw+st*WCHUNK,wbase+(size_t)(kbeg+c)*WCHUNK,WCHUNK,bar);}};constexpr int NSEG=(ROWS+15)/16;const uint32_t xdst0=(uint32_t)((tid>>4)*128+(((tid&7)^((tid>>4)&7))<<4)+((tid&8)?TOKMAX*128:0));int xsrc[NSEG];
#pragma unroll
for(int k=0;k<NSEG;++k){const int r=(tid>>4)+16*k;const int row=r<ROWS?rows_s[r]:-2;xsrc[k]=row>=0?row*4096+(tid&15)*8:row;}const int xrow0=rows_s[0];int xoff[NSEG];
#pragma unroll
for(int k=0;k<NSEG;++k){const int r=(tid>>4)+16*k;const int row=r<ROWS?rows_s[r]:-2;xoff[k]=(row>=0?row:xrow0)*4096+(tid&15)*8;}const __nv_bfloat16*xcur=act+kbeg*KC;const bool xlast=(tid>>4)+16*(NSEG-1)<ROWS;constexpr bool LT=NT<=2;uint32_t xdl=sx+xdst0;const __nv_bfloat16*xgl=act+(xsrc[0]>=0?xsrc[0]+kbeg*KC:0);int xsl=xsrc[0]>=0?KC:0;int xby=xsrc[0]>=0?16:0;if constexpr(LT)asm volatile("":"+r"(xdl),"+l"(xgl),"+r"(xsl),"+r"(xby));auto load_x=[&](int c,int st){if constexpr(LT){static_assert(NSEG==1,"light units: one X segment");if(xsrc[0]>=-1)cxT256_t9t_cp_async16(xdl+st*XSTAGE,xgl+c*xsl,xby);}else{const uint32_t xdst=sx+st*XSTAGE+xdst0;
#pragma unroll
for(int k=0;k<NSEG;++k){if((ROWS%16)==0||k+1<NSEG||xlast)cxT256_t9t_cp16f(xdst+k*16*128,xcur+xoff[k]);}xcur+=KC;}};if constexpr(!DCN){
#pragma unroll
for(int s=0;s<STAGES-1;++s)load_x(s,s);
#pragma unroll
for(int s=0;s<STAGES-1;++s)cxT256_t9t_cp_commit();}const uint32_t xlane=(uint32_t)(((lane>>4)*8+(lane&7))*128+((((lane>>3)&1)^(lane&7))<<4));uint4 sc[MT],qa[MT],qb[MT],ps[MT];auto lds_codes=[&](uint4(&qv)[MT],const uint8_t*wsrc,int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)qv[mt]=*reinterpret_cast<const uint4*>(wsrc+(((warp*MT+mt)*2+kg)*32+lane)*16);};auto lds_scales=[&](const uint8_t*wsrc){if constexpr(SCB){__syncwarp();cxT256_t9t_scale_conv(wsrc,sbuf,warp,lane,m16);__syncwarp();}else{
#pragma unroll
for(int mt=0;mt<MT;++mt)sc[mt]=*reinterpret_cast<const uint4*>(wsrc+CODEB+((warp*MT+mt)*8+g)*16);}};auto prep_scales=[&](int kg){if constexpr(SCB){
#pragma unroll
for(int mt=0;mt<MT;++mt)ps[mt]=sbuf[mt*16+g*2+kg];}};auto deq=[&](uint32_t(&a)[MT][4],const uint4(&qv)[MT],int kg,int j){
#pragma unroll
for(int mt=0;mt<MT;++mt){const uint32_t qq=j==0?qv[mt].x:j==1?qv[mt].y:j==2?qv[mt].z:qv[mt].w;uint32_t sp;if constexpr(SCB){sp=cxT256_t9t_u4c(ps[mt],j);}else{const uint32_t wsg=kg?sc[mt].y:sc[mt].x;const uint32_t wsg8=kg?sc[mt].w:sc[mt].z;const uint32_t sel=(uint32_t)(j|((8|j)<<4)|((4+j)<<8)|((8|(4+j))<<12));sp=cxT256_t9t_prmt(wsg,wsg8,sel)*m16+0x70007000u;}cxT256_t9t_dq_sp(qq,sp,a[mt],m16,m64);}};auto wg_chunk_plain=[&](uint32_t xst,const uint8_t*wst){const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);if constexpr(NT<=6){uint32_t afr[2][2][MT][4];
#pragma unroll
for(int kp=0;kp<4;++kp){const int kg=kp>>1;if((kp&1)==0){lds_codes(qa,wst,kg);prep_scales(kg);}if(kp>=2)cxT256_t9t_wg_wait1();
#pragma unroll
for(int i=0;i<2;++i)deq(afr[kp&1][i],qa,kg,(kp&1)*2+i);cxT256_t9t_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);}cxT256_t9t_wg_commit();}cxT256_t9t_wg_wait0();}else{uint32_t afr[2][MT][4];
#pragma unroll
for(int ks=0;ks<8;++ks){const int kg=ks>>2,j=ks&3;if(j==0){lds_codes(qa,wst,kg);prep_scales(kg);}if(ks>=2)cxT256_t9t_wg_wait1();deq(afr[ks&1],qa,kg,j);cxT256_t9t_wg_fence();const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[ks&1][mt],desc);cxT256_t9t_wg_commit();}cxT256_t9t_wg_wait0();}};auto mma_chunk=[&](uint32_t xst,const uint8_t*wst){const uint32_t xbase=xst+xlane;
#pragma unroll
for(int kg=0;kg<2;++kg){lds_codes(qa,wst,kg);prep_scales(kg);
#pragma unroll
for(int j=0;j<4;++j){const int ks=kg*4+j;uint32_t a[MT][4];deq(a,qa,kg,j);const uint32_t xa=(xbase^(uint32_t)((ks&3)<<5))+(ks>>2)*TOKMAX*128;uint32_t b0,b1;cxT256_t9t_ldsm_x2(xa,b0,b1);
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_mma16816(acc[mt][0],a[mt],b0,b1);}}};if constexpr(DCN){const int ND=(KS==4)?(nchr>>1):(NCH/2);constexpr int KQB=NT*1024;constexpr int XSTD=NT*4096;constexpr bool QR=NT>=4;static_assert(KS==4||((NCH/2)%4)==0,"DC stage parity: even waits per stage for full units");static_assert(DC_XOFF+2*XSTD<=CX_ROWOFF,"DC X stages below the row tables");const uint32_t sxd=sw+DC_XOFF;const int xseg=tid&31;const int xrw=tid>>5;const uint32_t xdd0=sxd+(uint32_t)((xseg>>3)*KQB+xrw*128+(((xseg&7)^(xrw&7))<<4));const __nv_bfloat16*xgd[NT];int xsd[NT];
#pragma unroll
for(int k=0;k<NT;++k){const int xr=rows_s[xrw+8*k];xgd[k]=act+(xr>=0?(size_t)xr*4096+(size_t)kbeg*KC+(size_t)xseg*8:(size_t)0);xsd[k]=xr>=0?2*KC:0;}const uint8_t*wnd=wbase+(size_t)(kbeg+2)*WCHUNK;auto load_wd=[&](uint32_t so,uint32_t bar){if(tid==0){asm volatile("fence.proxy.async.shared::cta;":::"memory");cxT256_t9t_mbar_expect(bar,DC_WST);cxT256_t9t_bulk_g2s(sw+so,wnd,DC_WST,bar);}wnd+=DC_WST;};auto load_xd=[&](uint32_t so){
#pragma unroll
for(int k=0;k<NT;++k){cxT256_t9t_cp_async16(xdd0+(uint32_t)(k*1024)+so,xgd[k],xsd[k]>>4);xgd[k]+=xsd[k];}};auto grp_wait=[&](int d){if constexpr(MODE==1){if(gwp!=nullptr){const int kc=kbeg+2*d+2;if(d+1<ND&&(kc&7)==0){while(cxT256_t9t_ld_acquire(gwp+(kc>>3))<8)__nanosleep(64);}}}};const uint32_t dcth=sw+(uint32_t)(warp*2048+lane*16);const uint32_t dsth=sw+(uint32_t)(CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);const uint32_t dpth=sw+(uint32_t)(warp*2048+g*32);auto dc_codes=[&](uint4(&qv)[MT],uint32_t so){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(dcth+so+(uint32_t)(mt*1024),qv[mt]);};auto dc_fill=[&](uint4(&qv)[MT],uint32_t so){dc_codes(qv,so);const uint32_t wa=cxT256_t9t_lds32(dsth+so);const uint32_t wb=cxT256_t9t_lds32(dsth+so+8u);__syncwarp();cxT256_t9t_sts4(dcth+so,cxT256_t9t_scale_pair(wa,wb,m16));__syncwarp();};auto dc_prep=[&](uint32_t so,int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(dpth+so+(uint32_t)(mt*256+kg*16),ps[mt]);};uint32_t barc=bar0,barn=bar0+8u;uint32_t pc=phases&1u,pn=(phases>>1)&1u;load_xd(0u);cxT256_t9t_cp_commit();uint32_t wso=0u,xso=0u;int d=0;if constexpr(NT==1){bool post=false;if constexpr(MODE==1)post=m<=2&&wh;if(post){uint32_t pf[4];{const int pn8=lane&7,kh=(lane>>3)&1,hi=lane>>4;
#pragma unroll
for(int p=0;p<4;++p){const int ks=2*p+hi;const int kg=ks>>2,j=ks&3;const int R=((pn8>>1)==p)?(pn8&1):7;pf[p]=(uint32_t)(kg*KQB+R*128+((((j<<1)|kh)^R)<<4));}}const uint32_t h1thr=sw+(uint32_t)(CODEB+(warp*MT*8+g)*16+2*t);
#pragma unroll 1
do{cxT256_t9t_cp_wait<0>();grp_wait(d);__syncthreads();const bool more=d+1<ND;const uint32_t nwso=wso^(uint32_t)DC_WST;if(more){load_wd(nwso,barn);load_xd(xso^(uint32_t)XSTD);}cxT256_t9t_cp_commit();cxT256_t9t_mbar_wait(barc,pc);dc_codes(qa,wso);dc_codes(qb,wso+512u);unsigned short s0[2][MT],s8[2][MT];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int mt=0;mt<MT;++mt){s0[h][mt]=cxT256_t9t_lds16(h1thr+wso+(uint32_t)(h*WCHUNK+mt*128));s8[h][mt]=cxT256_t9t_lds16(h1thr+wso+(uint32_t)(h*WCHUNK+mt*128+8));}
#pragma unroll
for(int h=0;h<2;++h){const uint32_t xb=sxd+xso+(uint32_t)(2*h*KQB);float dE[MT][4],dO[MT][4];
#pragma unroll
for(int p=0;p<4;++p){uint32_t bb[4];cxT256_t9t_ldsm_x4(xb+pf[p],bb[0],bb[1],bb[2],bb[3]);
#pragma unroll
for(int i=0;i<2;++i){const int j=(p&1)*2+i;uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_dqr(cxT256_t9t_u4c(p<2?qa[mt]:qb[mt],j),a[mt],m16,m64);
#pragma unroll
for(int mt=0;mt<MT;++mt){float*dd=i?dO[mt]:dE[mt];if(p==0)cxT256_t9t_mma0(dd,a[mt],bb[2*i],bb[2*i+1]);else cxT256_t9t_mma16816(dd,a[mt],bb[2*i],bb[2*i+1]);}}if(p==1&&h==0)dc_codes(qa,wso+(uint32_t)WCHUNK);if(p==3&&h==0)dc_codes(qb,wso+(uint32_t)WCHUNK+512u);}
#pragma unroll
for(int mt=0;mt<MT;++mt){float fE0,fO0,fE8,fO8;cxT256_t9t_e4m3x2_f32(s0[h][mt],fE0,fO0);cxT256_t9t_e4m3x2_f32(s8[h][mt],fE8,fO8);acc[mt][0][0]=fmaf(dO[mt][0],fO0,fmaf(dE[mt][0],fE0,acc[mt][0][0]));acc[mt][0][1]=fmaf(dO[mt][1],fO0,fmaf(dE[mt][1],fE0,acc[mt][0][1]));acc[mt][0][2]=fmaf(dO[mt][2],fO8,fmaf(dE[mt][2],fE8,acc[mt][0][2]));acc[mt][0][3]=fmaf(dO[mt][3],fO8,fmaf(dE[mt][3],fE8,acc[mt][0][3]));}}wso=nwso;xso^=(uint32_t)XSTD;{const uint32_t tb=barc;barc=barn;barn=tb;const uint32_t tp=pc;pc=pn;pn=tp^1u;}}while(++d<ND);const float k72=__int_as_float(0x63800000);
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int i=0;i<4;++i){float v=acc[mt][0][i];v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);acc[mt][0][i]=v*k72;}}else{const uint32_t xlane1=(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));uint32_t xl2[2];
#pragma unroll
for(int p=0;p<2;++p)xl2[p]=(sxd+xlane1)^(uint32_t)(p<<6);asm volatile("":"+r"(xl2[0]),"+r"(xl2[1]));float accx[MT][4];
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int c=0;c<4;++c)accx[a][c]=0.f;
#pragma unroll 1
do{cxT256_t9t_cp_wait<0>();grp_wait(d);__syncthreads();const bool more=d+1<ND;const uint32_t nwso=wso^(uint32_t)DC_WST;if(more){load_wd(nwso,barn);load_xd(xso^(uint32_t)XSTD);}cxT256_t9t_cp_commit();cxT256_t9t_mbar_wait(barc,pc);dc_fill(qa,wso);dc_codes(qb,wso+512u);
#pragma unroll
for(int h=0;h<2;++h){const uint32_t hso=wso+(uint32_t)(h*WCHUNK);dc_prep(hso,0);uint32_t bp[4];
#pragma unroll
for(int kg=0;kg<2;++kg){if(kg==1)dc_prep(hso,1);
#pragma unroll
for(int j=0;j<4;++j){uint32_t a[MT][4];if(kg)deq(a,qb,1,j);else deq(a,qa,0,j);if((j&1)==0){const uint32_t xa=xl2[j>>1]+xso+(uint32_t)((2*h+kg)*KQB);asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(bp[0]),"=r"(bp[1]),"=r"(bp[2]),"=r"(bp[3]):"r"(xa));}const uint32_t b0=bp[(j&1)*2],b1=bp[(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt){if(j&1)cxT256_t9t_mma16816(accx[mt],a[mt],b0,b1);else cxT256_t9t_mma16816(acc[mt][0],a[mt],b0,b1);}if(kg==1&&j==2&&h==0)dc_fill(qa,wso+(uint32_t)WCHUNK);if(kg==1&&j==3&&h==0)dc_codes(qb,wso+(uint32_t)WCHUNK+512u);}}}wso=nwso;xso^=(uint32_t)XSTD;{const uint32_t tb=barc;barc=barn;barn=tb;const uint32_t tp=pc;pc=pn;pn=tp^1u;}}while(++d<ND);
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int c=0;c<4;++c)acc[a][0][c]+=accx[a][c];}}else{const uint32_t dlod0=((sxd>>4)&0x3FFFu)|(1u<<16);const uint32_t dsum=2u*dlod0+(uint32_t)(XSTD>>4);uint32_t dlo=dlod0;
#pragma unroll 1
do{cxT256_t9t_cp_wait<0>();grp_wait(d);__syncthreads();asm volatile("fence.proxy.async.shared::cta;":::"memory");const bool more=d+1<ND;const uint32_t nwso=wso^(uint32_t)DC_WST;if(more){load_wd(nwso,barn);load_xd(xso^(uint32_t)XSTD);}cxT256_t9t_cp_commit();cxT256_t9t_mbar_wait(barc,pc);dc_fill(qa,wso);if constexpr(!QR)dc_codes(qb,wso+512u);uint32_t afr[2][2][MT][4];
#pragma unroll
for(int h=0;h<2;++h){const uint32_t hso=wso+(uint32_t)(h*WCHUNK);dc_prep(hso,0);
#pragma unroll
for(int kp=0;kp<4;++kp){const int kg=kp>>1;if(kp>=2||h==1)cxT256_t9t_wg_wait1();if(kp==2)dc_prep(hso,1);
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;if constexpr(QR){deq(afr[kp&1][i],qa,kg,j);}else{if(kg)deq(afr[kp&1][i],qb,1,j);else deq(afr[kp&1][i],qa,0,j);}}cxT256_t9t_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)(((2*h+kg)*KQB+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);}cxT256_t9t_wg_commit();if constexpr(QR){if(kp==1)dc_codes(qa,hso+512u);if(kp==3&&h==0)dc_fill(qa,wso+(uint32_t)WCHUNK);}else{if(kp==2&&h==0)dc_fill(qa,wso+(uint32_t)WCHUNK);if(kp==3&&h==0)dc_codes(qb,wso+(uint32_t)WCHUNK+512u);}}}cxT256_t9t_cp_wait<0>();cxT256_t9t_wg_wait0();wso=nwso;xso^=(uint32_t)XSTD;dlo=dsum-dlo;{const uint32_t tb=barc;barc=barn;barn=tb;const uint32_t tp=pc;pc=pn;pn=tp^1u;}}while(++d<ND);}if((ND>>1)&1)phases^=3u;}else if constexpr(WSB){const uint32_t wcth=sw+(uint32_t)(warp*2048+lane*16);const uint32_t wpth=sw+(uint32_t)(warp*2048+g*32);const uint32_t wsth=sw+(uint32_t)(CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);const uint32_t dlo0=((sx>>4)&0x3FFFu)|(1u<<16);auto ws_fill=[&](uint32_t so){const uint32_t cb=wcth+so;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(cb+(uint32_t)(mt*1024),qa[mt]);const uint32_t wa=cxT256_t9t_lds32(wsth+so);const uint32_t wb=cxT256_t9t_lds32(wsth+so+8u);__syncwarp();cxT256_t9t_sts4(cb,cxT256_t9t_scale_pair(wa,wb,m16));__syncwarp();};auto ws_deq=[&](uint32_t(&a)[MT][4],const uint4(&qv)[MT],int j){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_dq_sp(cxT256_t9t_u4c(qv[mt],j),cxT256_t9t_u4c(ps[mt],j),a[mt],m16,m64);};cxT256_t9t_mbar_wait(bar0,phases&1u);phases^=1u;ws_fill(0u);int st=0;uint32_t wso=0u,dlo=dlo0;
#pragma unroll 1
for(int c=0;c<NCH;++c){const int stn=cxT256_t9t_snext(st);const uint32_t wson=(uint32_t)stn*(uint32_t)WCHUNK;cxT256_t9t_cp_wait<STAGES-2>();if constexpr(MODE==1){if(gwp!=nullptr){const int kc=kbeg+c+STAGES-1;if(c+STAGES-1<NCH&&(kc&7)==0){while(cxT256_t9t_ld_acquire(gwp+(kc>>3))<8)__nanosleep(64);}}}__syncthreads();asm volatile("fence.proxy.async.shared::cta;":::"memory");{const int nc=c+STAGES-1;if(nc<NCH){const int stl=cxT256_t9t_sprev(st);load_w(nc,stl);load_x(nc,stl);}cxT256_t9t_cp_commit();}const uint32_t wcb=wcth+wso;const uint32_t wpb=wpth+wso;
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(wpb+(uint32_t)(mt*256),ps[mt]);if constexpr(NT<=CX_PAIRMAX){uint32_t afr[2][2][MT][4];
#pragma unroll
for(int kp=0;kp<4;++kp){const int kg=kp>>1;if(kp>=2)cxT256_t9t_wg_wait1();
#pragma unroll
for(int i=0;i<2;++i)ws_deq(afr[kp&1][i],qa,(kp&1)*2+i);cxT256_t9t_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);}cxT256_t9t_wg_commit();if(kp==1){
#pragma unroll
for(int mt=0;mt<MT;++mt){cxT256_t9t_lds4(wcb+(uint32_t)(mt*1024+512),qa[mt]);cxT256_t9t_lds4(wpb+(uint32_t)(mt*256+16),ps[mt]);}}if(kp==3&&c+1<NCH){cxT256_t9t_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);phases^=1u<<stn;ws_fill(wson);}}cxT256_t9t_wg_wait0();}else{uint32_t afr[2][MT][4];
#pragma unroll
for(int ks=0;ks<8;++ks){const int kg=ks>>2,j=ks&3;if(ks>=2)cxT256_t9t_wg_wait1();ws_deq(afr[ks&1],qa,j);cxT256_t9t_wg_fence();const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[ks&1][mt],desc);cxT256_t9t_wg_commit();if(ks==3){
#pragma unroll
for(int mt=0;mt<MT;++mt){cxT256_t9t_lds4(wcb+(uint32_t)(mt*1024+512),qa[mt]);cxT256_t9t_lds4(wpb+(uint32_t)(mt*256+16),ps[mt]);}}if(ks==7&&c+1<NCH){cxT256_t9t_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);phases^=1u<<stn;ws_fill(wson);}}cxT256_t9t_wg_wait0();}st=stn;wso=wson;dlo=dlo0+(uint32_t)stn*(uint32_t)(XSTAGE>>4);}}else if constexpr(PF2){const uint32_t xlane1=(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));uint32_t xl2[2];
#pragma unroll
for(int p=0;p<2;++p)xl2[p]=(sx+xlane1)^(uint32_t)(p<<6);if constexpr(!WG)asm volatile("":"+r"(xl2[0]),"+r"(xl2[1]));auto pf2_chunk=[&](int c,bool full,int st){cxT256_t9t_cp_wait<STAGES-2>();__syncthreads();if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");{const int nc=c+STAGES-1;if(full||nc<NCH){const int stl=cxT256_t9t_sprev(st);load_w(nc,stl);load_x(nc,stl);}cxT256_t9t_cp_commit();}const uint8_t*wst=smem_w+st*WCHUNK;const uint32_t xst=sx+st*XSTAGE;lds_codes(qb,wst,1);prep_scales(0);auto prefetch_next=[&](){if(full||c+1<NCH){const int stn=cxT256_t9t_snext(st);cxT256_t9t_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);phases^=1u<<stn;const uint8_t*wn=smem_w+stn*WCHUNK;lds_scales(wn);lds_codes(qa,wn,0);}};if constexpr(WG){uint32_t afr[2][MT][4];const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);
#pragma unroll
for(int ks=0;ks<8;++ks){const int kg=ks>>2,j=ks&3;if(ks>=2)cxT256_t9t_wg_wait1();if(ks==4)prep_scales(1);if(kg)deq(afr[ks&1],qb,1,j);else deq(afr[ks&1],qa,0,j);cxT256_t9t_wg_fence();const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[ks&1][mt],desc);cxT256_t9t_wg_commit();if(ks==4)prefetch_next();}cxT256_t9t_wg_wait0();}else{const uint32_t xso=(uint32_t)(st*XSTAGE);uint32_t bp[4];
#pragma unroll
for(int kg=0;kg<2;++kg){if(kg==1)prep_scales(1);
#pragma unroll
for(int j=0;j<4;++j){uint32_t a[MT][4];if(kg)deq(a,qb,1,j);else deq(a,qa,0,j);if((j&1)==0){const uint32_t xa=xl2[j>>1]+xso+kg*TOKMAX*128;asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(bp[0]),"=r"(bp[1]),"=r"(bp[2]),"=r"(bp[3]):"r"(xa));}const uint32_t b0=bp[(j&1)*2],b1=bp[(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_mma16816(acc[mt][0],a[mt],b0,b1);if(kg==1&&j==1)prefetch_next();}}}};cxT256_t9t_mbar_wait(bar0,phases&1u);phases^=1u;lds_scales(smem_w);lds_codes(qa,smem_w,0);int stc=0;if constexpr(NT==1){static_assert(NCH>=STAGES,"peeled tail");
#pragma unroll 3
for(int c=0;c<NCH-2;++c){pf2_chunk(c,true,stc);stc=cxT256_t9t_snext(stc);}pf2_chunk(NCH-2,false,stc);stc=cxT256_t9t_snext(stc);pf2_chunk(NCH-1,false,stc);}else{
#pragma unroll 1
for(int c=0;c<NCH;++c){pf2_chunk(c,false,stc);stc=cxT256_t9t_snext(stc);}}}else if constexpr(NT==5||NT==6||NT==7){
#pragma unroll 1
for(int c=0;c<NCH;++c){cxT256_t9t_cp_wait<STAGES-2>();{const int stw=c%STAGES;cxT256_t9t_mbar_wait(bar0+8u*stw,(phases>>stw)&1u);phases^=1u<<stw;}__syncthreads();if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");{const int nc=c+STAGES-1;if(nc<NCH){load_w(nc,nc%STAGES);load_x(nc,nc%STAGES);}cxT256_t9t_cp_commit();}const int st=c%STAGES;const uint8_t*wst=smem_w+st*WCHUNK;lds_scales(wst);wg_chunk_plain(sx+st*XSTAGE,wst);}}else{if constexpr(PF){cxT256_t9t_mbar_wait(bar0,phases&1u);phases^=1u;lds_scales(smem_w);lds_codes(qa,smem_w,0);}int stc=0;
#pragma unroll 3
for(int c=0;c<NCH;++c){const int st=stc;const int stn=cxT256_t9t_snext(st);cxT256_t9t_cp_wait<STAGES-2>();if constexpr(!PF){const int stw=st;cxT256_t9t_mbar_wait(bar0+8u*stw,(phases>>stw)&1u);phases^=1u<<stw;}__syncthreads();if constexpr(WG)asm volatile("fence.proxy.async.shared::cta;":::"memory");{const int nc=c+STAGES-1;if(nc<NCH){const int stl=cxT256_t9t_sprev(st);load_w(nc,stl);load_x(nc,stl);}cxT256_t9t_cp_commit();}const uint8_t*wst=smem_w+st*WCHUNK;const uint32_t xst=sx+st*XSTAGE;if constexpr(PF){uint32_t afr[2][2][MT][4];const uint32_t dlo=((xst>>4)&0x3FFFu)|(1u<<16);lds_codes(qb,wst,1);prep_scales(0);
#pragma unroll
for(int kp=0;kp<4;++kp){const int kg=kp>>1;if(kp>=2)cxT256_t9t_wg_wait1();if(kp==2)prep_scales(1);
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;if(kg)deq(afr[kp&1][i],qb,1,j);else deq(afr[kp&1][i],qa,0,j);}cxT256_t9t_wg_fence();
#pragma unroll
for(int i=0;i<2;++i){const int j=(kp&1)*2+i;const uint64_t desc=(((uint64_t(64u|(1u<<30))<<32)|uint64_t(dlo))+(uint64_t)(uint32_t)((kg*TOKMAX*128+j*32)>>4));
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_wg_mma<NT>(&acc[mt][0][0],afr[kp&1][i][mt],desc);}cxT256_t9t_wg_commit();if(kp==2&&c+1<NCH){cxT256_t9t_mbar_wait(bar0+8u*stn,(phases>>stn)&1u);phases^=1u<<stn;const uint8_t*wn=smem_w+stn*WCHUNK;lds_scales(wn);lds_codes(qa,wn,0);}}cxT256_t9t_wg_wait0();}else if constexpr(WG){lds_scales(wst);wg_chunk_plain(xst,wst);}else{lds_scales(wst);mma_chunk(xst,wst);}stc=stn;}}cxT256_t9t_cp_wait<0>();__syncthreads();int claimed=0;if(tid==0)claimed=atomicAdd(qctr,1);bool second=true;if constexpr(KS==1){__nv_bfloat16*pb=reinterpret_cast<__nv_bfloat16*>(part);const int pid=kbeg?1:0;
#pragma unroll
for(int nt=0;nt<NT;++nt){uint4 o;o.x=cxT256_t9t_pk2(acc[0][nt][0],acc[1][nt][0]);o.y=cxT256_t9t_pk2(acc[0][nt][1],acc[1][nt][1]);o.z=cxT256_t9t_pk2(acc[0][nt][2],acc[1][nt][2]);o.w=cxT256_t9t_pk2(acc[0][nt][3],acc[1][nt][3]);*reinterpret_cast<uint4*>(pb+((size_t)(pid*NT+nt)*256+tid)*8)=o;}__syncthreads();if(tid==0){__threadfence();const int old=atomicAdd(kscnt,1);__threadfence();*s_flag=old;}__syncthreads();second=*s_flag==1;if(second){const int po=kbeg?0:1;
#pragma unroll
for(int nt=0;nt<NT;++nt){const uint4 r=__ldcg(reinterpret_cast<const uint4*>(pb+((size_t)(po*NT+nt)*256+tid)*8));const float2 f0=cxT256_t9t_up2(r.x),f1=cxT256_t9t_up2(r.y),f2=cxT256_t9t_up2(r.z),f3=cxT256_t9t_up2(r.w);acc[0][nt][0]+=f0.x;acc[1][nt][0]+=f0.y;acc[0][nt][1]+=f1.x;acc[1][nt][1]+=f1.y;acc[0][nt][2]+=f2.x;acc[1][nt][2]+=f2.y;acc[0][nt][3]+=f3.x;acc[1][nt][3]+=f3.y;}}}if(second){const int od=g&1;const int rp=warp*16+(g&~1);if constexpr(MODE==0){
#pragma unroll
for(int nt=0;nt<NT;++nt){float v[4];cxT256_t9t_silu4(acc[0][nt],acc[1][nt],gsc,v);const int tok=nt*8+2*t+od;__nv_bfloat16*ob=out+(size_t)(out_base+tok)*4096+tile*128+rp;
#pragma unroll
for(int h=0;h<2;++h){const float send=od?v[2*h]:v[2*h+1];const float recv=__shfl_xor_sync(0xffffffffu,send,4);const __nv_bfloat162 pr=od?__floats2bfloat162_rn(recv,v[2*h+1]):__floats2bfloat162_rn(v[2*h],recv);if(tok<m)*reinterpret_cast<__nv_bfloat162*>(ob+8*h)=pr;}}}else{if constexpr(!HW){
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h)wv[a][h]=gsc*__bfloat162float(__ldcg(nw+tile*256+a*128+warp*16+g+8*h));}
#pragma unroll
for(int nt=0;nt<NT;++nt){const int tok=nt*8+2*t+od;const int rt=tok<m?rid_s[tok]:0;__nv_bfloat16*ob=out+(size_t)rt*4096+tile*256+rp;
#pragma unroll
for(int a=0;a<2;++a)
#pragma unroll
for(int h=0;h<2;++h){const float z0=acc[a][nt][h*2]*wv[a][h];const float z1=acc[a][nt][h*2+1]*wv[a][h];const float send=od?z0:z1;const float recv=__shfl_xor_sync(0xffffffffu,send,4);const __nv_bfloat162 pr=od?__floats2bfloat162_rn(recv,z1):__floats2bfloat162_rn(z0,recv);if(tok<m){if constexpr(KS==4)cxT256_t9t_red2(ob+a*128+8*h,pr);else*reinterpret_cast<__nv_bfloat162*>(ob+a*128+8*h)=pr;}}}__syncthreads();}}if(tid==0)*s_next=claimed;}

#define CX_U1_ARGS (wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp, m16, m64, m20, gwp, wh, nchr)

template<int MODE,int KS>__device__ __forceinline__ void cxT256_t9t_run_unit(const uint8_t*wbase,const __nv_bfloat16*act,const int*rows_s,const int*rid_s,int m,int ob,float gsc,int tile,uint8_t*smem,__nv_bfloat16*out,int*qctr,int*s_next,int kbeg,float*part,int*kscnt,int*s_flag,uint32_t bar0,uint32_t&ph,const __nv_bfloat16*nw,float*__restrict__ ssp,uint32_t m16,uint32_t m64,uint32_t m20,const int*gwp,int wh,int nchr){if constexpr(KS==4){cxT256_t9t_gemm_unit<MODE,1,4>CX_U1_ARGS;}else{switch((m+7)>>3){case 1:cxT256_t9t_gemm_unit<MODE,1,KS>CX_U1_ARGS;break;case 2:cxT256_t9t_gemm_unit<MODE,2,KS>CX_U1_ARGS;break;case 3:cxT256_t9t_gemm_unit<MODE,3,KS>CX_U1_ARGS;break;case 4:cxT256_t9t_gemm_unit<MODE,4,KS>CX_U1_ARGS;break;case 5:cxT256_t9t_gemm_unit<MODE,5,KS>CX_U1_ARGS;break;case 6:cxT256_t9t_gemm_unit<MODE,6,KS>CX_U1_ARGS;break;case 7:cxT256_t9t_gemm_unit<MODE,7,KS>CX_U1_ARGS;break;default:cxT256_t9t_gemm_unit<MODE,8,KS>CX_U1_ARGS;break;}}}template<bool POST>__device__ __forceinline__ void cxT256_t9t_pair_unit(const uint8_t*__restrict__
wbase,const __nv_bfloat16*act,const int*rows_s,const int m,int out_base,float gsc,int tile,uint8_t*smem,__nv_bfloat16*out,int*qctr,int*s_next,uint32_t bar0,uint32_t&phases,uint32_t m16,uint32_t m64,uint32_t m20){constexpr int MT=2;constexpr int NCH=NCHUNK;constexpr int KQB=1024;constexpr int XSTP=2048;static_assert((NCH%4)==0,"each pair stage waited an even number of times per unit");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int g=lane>>2,t=lane&3;const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);const uint8_t*wbB=wbase+(size_t)NCHUNK*WCHUNK;const uint32_t sxd=sw+DC_XOFF;float acc[2][MT][4];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int a=0;a<MT;++a)
#pragma unroll
for(int c=0;c<4;++c)acc[h][a][c]=0.f;const int xrow=(tid>>4)&7,xseg=tid&15;const int xr=rows_s[xrow];uint32_t xdp=sxd+(uint32_t)((xseg>>3)*KQB+xrow*128+(((xseg&7)^xrow)<<4));const __nv_bfloat16*xgp=act+(xr>=0?(size_t)xr*4096+(size_t)xseg*8:(size_t)0);int xsp=xr>=0?KC:0;int xbp=xr>=0?16:0;asm volatile("":"+r"(xdp),"+l"(xgp),"+r"(xsp),"+r"(xbp));auto load_wp=[&](int c,int st){if(tid==0){const uint32_t bar=bar0+8u*st;asm volatile("fence.proxy.async.shared::cta;":::"memory");cxT256_t9t_mbar_expect(bar,2*WCHUNK);cxT256_t9t_bulk_g2s(sw+st*DC_WST,wbase+(size_t)c*WCHUNK,WCHUNK,bar);cxT256_t9t_bulk_g2s(sw+st*DC_WST+WCHUNK,wbB+(size_t)c*WCHUNK,WCHUNK,bar);}};auto load_xp=[&](int c,int st){if(tid<128)cxT256_t9t_cp_async16(xdp+st*XSTP,xgp+c*xsp,xbp);};const uint32_t pcth=sw+(uint32_t)(warp*2048+lane*16);const uint32_t psth=sw+(uint32_t)(CODEB+((warp*2+(lane>>4))*8+((lane>>1)&7))*16+(lane&1)*4);const uint32_t psbw=sw+(uint32_t)(DC_SBOFF+warp*512+lane*16);const uint32_t psbr=sw+(uint32_t)(DC_SBOFF+warp*512+g*32);const uint32_t ph1
=sw+(uint32_t)(CODEB+(warp*MT*8+g)*16+2*t);uint4 qa[MT],qb[MT],ps[MT];auto lds_codes=[&](uint4(&qv)[MT],uint32_t so,int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(pcth+so+(uint32_t)(mt*1024+kg*512),qv[mt]);};auto lds_scales=[&](uint32_t so){__syncwarp();const uint32_t wa=cxT256_t9t_lds32(psth+so);const uint32_t wb=cxT256_t9t_lds32(psth+so+8u);cxT256_t9t_sts4(psbw,cxT256_t9t_scale_pair(wa,wb,m16));__syncwarp();};auto prep_scales=[&](int kg){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(psbr+(uint32_t)(mt*256+kg*16),ps[mt]);};auto deq=[&](uint32_t(&a)[MT][4],const uint4(&qv)[MT],int j){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_dq_sp(cxT256_t9t_u4c(qv[mt],j),cxT256_t9t_u4c(ps[mt],j),a[mt],m16,m64);};auto p_next=[&](uint32_t so){lds_scales(so+(uint32_t)WCHUNK);lds_codes(qa,so+(uint32_t)WCHUNK,0);};const uint32_t xlane1=(uint32_t)((lane&7)*128+((((lane>>3)&3)^(lane&7))<<4));uint32_t xl2[2];
#pragma unroll
for(int p=0;p<2;++p)xl2[p]=(sxd+xlane1)^(uint32_t)(p<<6);asm volatile("":"+r"(xl2[0]),"+r"(xl2[1]));uint32_t pfo[4];{const int n=lane&7,kh=(lane>>3)&1,hi=lane>>4;
#pragma unroll
for(int p=0;p<4;++p){const int ks=2*p+hi;const int kg=ks>>2,j=ks&3;const int R=((n>>1)==p)?(n&1):7;pfo[p]=(uint32_t)(kg*KQB+R*128+((((j<<1)|kh)^R)<<4));}}load_xp(0,0);cxT256_t9t_cp_commit();
#pragma unroll 2
for(int c=0;c<NCH;++c){cxT256_t9t_cp_wait<0>();if constexpr(POST){if(tid<32){const uint32_t pa=xdp+(uint32_t)((c&1)*XSTP);uint4 v;cxT256_t9t_lds4(pa,v);v.x=cxT256_t9t_bmul2(v.x,0x4F804F80u);v.y=cxT256_t9t_bmul2(v.y,0x4F804F80u);v.z=cxT256_t9t_bmul2(v.z,0x4F804F80u);v.w=cxT256_t9t_bmul2(v.w,0x4F804F80u);cxT256_t9t_sts4(pa,v);}}__syncthreads();if(c+1<NCH){load_wp(c+1,(c+1)&1);load_xp(c+1,(c+1)&1);}cxT256_t9t_cp_commit();const int st=c&1;cxT256_t9t_mbar_wait(bar0+8u*st,(phases>>st)&1u);phases^=1u<<st;const uint32_t so0=(uint32_t)(st*DC_WST);if constexpr(!POST){lds_scales(so0);lds_codes(qa,so0,0);lds_codes(qb,so0,1);}const uint32_t xso=(uint32_t)(st*XSTP);uint32_t bk[4][4];uint32_t bpf[2][2][4];uint4 qv0[MT],qv1[MT];if constexpr(POST){
#pragma unroll
for(int mt=0;mt<MT;++mt){cxT256_t9t_lds4(pcth+so0+(uint32_t)(mt*1024),qv0[mt]);cxT256_t9t_lds4(pcth+so0+(uint32_t)(mt*1024+512),qv1[mt]);}}
#pragma unroll
for(int h=0;h<2;++h){const uint32_t hso=so0+(uint32_t)(h*WCHUNK);if constexpr(POST){unsigned short s0[MT],s8[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt){s0[mt]=cxT256_t9t_lds16(ph1+hso+(uint32_t)(mt*128));s8[mt]=cxT256_t9t_lds16(ph1+hso+(uint32_t)(mt*128+8));}float dE[MT][4],dO[MT][4];
#pragma unroll
for(int p=0;p<4;++p){if(h==0)cxT256_t9t_ldsm_x4(sxd+xso+pfo[p],bk[p][0],bk[p][1],bk[p][2],bk[p][3]);
#pragma unroll
for(int i=0;i<2;++i){const int j=(p&1)*2+i;uint32_t a[MT][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_dqr(cxT256_t9t_u4c(p<2?qv0[mt]:qv1[mt],j),a[mt],m16,m64);
#pragma unroll
for(int mt=0;mt<MT;++mt){float*dd=i?dO[mt]:dE[mt];if(p==0)cxT256_t9t_mma0(dd,a[mt],bk[p][2*i],bk[p][2*i+1]);else cxT256_t9t_mma16816(dd,a[mt],bk[p][2*i],bk[p][2*i+1]);}}if(p==1&&h==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(pcth+so0+(uint32_t)(WCHUNK+mt*1024),qv0[mt]);}if(p==3&&h==0){
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_lds4(pcth+so0+(uint32_t)(WCHUNK+mt*1024+512),qv1[mt]);}}
#pragma unroll
for(int mt=0;mt<MT;++mt){float fE0,fO0,fE8,fO8;cxT256_t9t_e4m3x2_f32(s0[mt],fE0,fO0);cxT256_t9t_e4m3x2_f32(s8[mt],fE8,fO8);acc[h][mt][0]=fmaf(dO[mt][0],fO0,fmaf(dE[mt][0],fE0,acc[h][mt][0]));acc[h][mt][1]=fmaf(dO[mt][1],fO0,fmaf(dE[mt][1],fE0,acc[h][mt][1]));acc[h][mt][2]=fmaf(dO[mt][2],fO8,fmaf(dE[mt][2],fE8,acc[h][mt][2]));acc[h][mt][3]=fmaf(dO[mt][3],fO8,fmaf(dE[mt][3],fE8,acc[h][mt][3]));}}else{prep_scales(0);
#pragma unroll
for(int kg=0;kg<2;++kg){if(kg==1)prep_scales(1);
#pragma unroll
for(int j=0;j<4;++j){uint32_t a[MT][4];if(kg)deq(a,qb,j);else deq(a,qa,j);if(h==0&&(j&1)==0){const uint32_t xa=xl2[j>>1]+xso+(uint32_t)(kg*KQB);asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(bpf[kg][j>>1][0]),"=r"(bpf[kg][j>>1][1]),"=r"(bpf[kg][j>>1][2]),"=r"(bpf[kg][j>>1][3]):"r"(xa));}const uint32_t b0=bpf[kg][j>>1][(j&1)*2],b1=bpf[kg][j>>1][(j&1)*2+1];
#pragma unroll
for(int mt=0;mt<MT;++mt)cxT256_t9t_mma16816(acc[h][mt],a[mt],b0,b1);if(h==0&&kg==1&&j==1)p_next(hso);if(h==0&&kg==1&&j==3)lds_codes(qb,hso+(uint32_t)WCHUNK,1);}}}}}cxT256_t9t_cp_wait<0>();__syncthreads();if constexpr(POST){const float k72=__int_as_float(0x63800000);
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int i=0;i<4;++i){float v=acc[h][mt][i];v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);acc[h][mt][i]=v*k72;}}int claimed=0;if(tid==0)claimed=atomicAdd(qctr,1);const int od=g&1;const int tok=2*t+od;
#pragma unroll
for(int h=0;h<2;++h){float v[4];if constexpr(POST){
#pragma unroll
for(int i=0;i<4;++i){const float gg=acc[h][0][i]*gsc,uu=acc[h][1][i]*gsc;v[i]=(gg*2147483648.0f)*uu*(1.0f+cxT256_t9t_tanh(0.5f*gg));}}else{cxT256_t9t_silu4(acc[h][0],acc[h][1],gsc,v);}__nv_bfloat16*ob=out+(size_t)(out_base+tok)*4096+(tile+h)*128+warp*16+(g&~1);
#pragma unroll
for(int hh=0;hh<2;++hh){const float a0=v[2*hh],a1=v[2*hh+1];const float send=od?a0:a1;const float recv=__shfl_xor_sync(0xffffffffu,send,4);const __nv_bfloat162 pr=od?__floats2bfloat162_rn(recv,a1):__floats2bfloat162_rn(a0,recv);if(tok<m)*reinterpret_cast<__nv_bfloat162*>(ob+8*hh)=pr;}}if(tid==0)*s_next=claimed;}struct cxT256_t9t_Unit{int g2,ks,k4,slot,kbeg,nchr,tile,item,e,m,ob,pair;};__device__ __forceinline__ cxT256_t9t_Unit cxT256_t9t_decode(int u,const int*geo,const int4*sit,const int2*sgrp){cxT256_t9t_Unit U;const int n1=geo[0],n2=geo[1],hs2=geo[2],hs4=geo[3],nfull=geo[4],he=geo[8];U.g2=u>=n1;U.ks=u>=nfull;const int v=u-nfull;U.k4=U.ks&&v>=2*hs2;const int w4=v-2*hs2;const int hq=hs4-he;U.slot=0;U.kbeg=0;U.nchr=NCHUNK;if(U.ks){if(!U.k4){U.slot=v>>1;U.kbeg=(v&1)*(NCHUNK/2);U.nchr=NCHUNK/2;}else if(w4<4*hq){U.slot=hs2+(w4>>2);U.kbeg=(w4&3)*(NCHUNK/4);U.nchr=NCHUNK/4;}else{const int w8=w4-4*hq;U.slot=hs2+hq+(w8>>3);U.kbeg=(w8&7)*(NCHUNK/8);U.nchr=NCHUNK/8;}}const int np=n2-hs4;const int win=(int)(gridDim.x>>1);int uu;if
(U.ks)uu=U.k4?(np+(U.slot-hs2)):cxT256_t9t_alt_tail(np-hs2+U.slot,np,win);else uu=U.g2?cxT256_t9t_alt_tail(u-n1,np,win):cxT256_t9t_alt(u,n1);U.pair=0;if(!U.g2&&uu>=geo[6]){const int pv=uu-geo[6];U.pair=1;U.item=geo[7]+(pv>>4);U.tile=(pv&15)*2;}else{const int lg=U.g2?4:5;const int2 grp=sgrp[sit[uu>>lg].x];const int local=uu-(grp.x<<lg);U.tile=grp.y==1?local:local/grp.y;U.item=grp.x+local-U.tile*grp.y;}const int4 it=sit[U.item];U.e=it.x;U.m=it.z;U.ob=it.w;return U;}template<bool INR>__global__ void __launch_bounds__(256,2)cxT256_t9t_fused_kernel(const uint8_t*__restrict__ w13,const float*__restrict__ gs13,const uint8_t*__restrict__ w2,const float*__restrict__ gs2,const __nv_bfloat16*x,__nv_bfloat16*inter,const int*routes,const int4*items,int*meta,int*g1cnt,__nv_bfloat16*y,float*part,int*kscnt,const __nv_bfloat16*nw,float*__restrict__ ssp,uint32_t m16,uint32_t m64,const int*ids,int n,int id_start,uint32_t m20){extern __shared__ __align__(1024)uint8_t smem[];__shared__ int s_next,s_flag;__shared__ int s_geo[10];__shared__ int4 s_it[MAX_IT];
__shared__ int2 s_grp[32];__shared__ float s_gs[64];__shared__ __align__(8)uint64_t s_bar[STAGES];int*rows_s=reinterpret_cast<int*>(smem+CX_ROWOFF);int*rid_s=rows_s+TOKMAX;uint16_t*s_rt=reinterpret_cast<uint16_t*>(smem+SMEM_BYTES);const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const uint32_t sw=(uint32_t)__cvta_generic_to_shared(smem);const uint32_t bar0=(uint32_t)__cvta_generic_to_shared(&s_bar[0]);int ev[RK];if constexpr(INR){
#pragma unroll
for(int k=0;k<RK;++k){const int r=k*256+tid;ev[k]=r<n?ids[r]:(id_start-1);}}float gsv=0.f;if(tid<64)gsv=*(tid<32?gs13+tid:gs2+(tid-32));if(tid>=64&&tid<128){const int nl=n*8;for(int li=(int)blockIdx.x+(tid-64)*(int)gridDim.x;li<nl;li+=64*(int)gridDim.x)asm volatile("prefetch.global.L2 [%0];"::"l"(reinterpret_cast<const char*>(x)+(size_t)li*128));}int claim0=0;if(tid==0){claim0=atomicAdd(meta+1,1);
#pragma unroll
for(int s=0;s<STAGES;++s)cxT256_t9t_mbar_init(bar0+8u*s,1);asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}cxT256_t9t_pdl_trigger();if(tid<64)s_gs[tid]=gsv;uint32_t phases=0;bool pre=false;if constexpr(INR){const unsigned full=0xffffffffu;int*s_wc=reinterpret_cast<int*>(smem+STAGES*WCHUNK);int lp[RK];
#pragma unroll
for(int k=0;k<RK;++k){int e=ev[k]-id_start;if(e<0||e>=32)e=-1;ev[k]=e;lp[k]=0;}s_wc[warp*32+lane]=0;__syncwarp();const unsigned lt=(1u<<lane)-1u;
#pragma unroll
for(int k=0;k<RK;++k){if(k*256<n){const unsigned mm=__match_any_sync(full,ev[k]);const int rk=__popc(mm&lt);const int base=ev[k]>=0?s_wc[warp*32+ev[k]]:0;lp[k]=base+rk;__syncwarp();if(ev[k]>=0&&rk==0)s_wc[warp*32+ev[k]]=base+__popc(mm);__syncwarp();}}if(tid==0)s_next=claim0;cxT256_t9t_pdl_wait();__syncthreads();if(warp==0){int c=0;
#pragma unroll
for(int w=0;w<8;++w)c+=s_wc[w*32+lane];const int nch=(c+TOKMAX-1)/TOKMAX;int i0=0,total=0;{unsigned eq=full,gt=0u;
#pragma unroll
for(int bit=11;bit>=0;--bit){const bool mb=(c>>bit)&1;const unsigned bb=__ballot_sync(full,mb);if(mb)eq&=bb;else{gt|=eq&bb;eq&=~bb;}}gt|=eq&lt;
#pragma unroll
for(int b=0;b<6;++b){const unsigned nb=__ballot_sync(full,(nch>>b)&1);i0+=__popc(nb&gt)<<b;total+=__popc(nb)<<b;}}const int nl=__popc(__ballot_sync(full,c>0&&c<=8));const int gridf=(int)gridDim.x;const int nh1=(total-nl)*T1;const int n1=nh1+nl*(T1/2),n2=total*T2;const int u0=s_next;bool early=u0<n1;if(early){const int uu=cxT256_t9t_alt(u0,n1);const bool pr=uu>=nh1;const int pv=uu-nh1;const int itp=pr?(total-nl)+(pv>>4):(uu>>5);const unsigned own=__ballot_sync(full,c>0&&itp>=i0&&itp<i0+nch);early=own!=0u;const int src=early?__ffs(own)-1:0;const int ci=__shfl_sync(full,c,src);const int gi0=__shfl_sync(full,i0,src);const int gn=__shfl_sync(full,nch,src);if(early&&lane==0){int tile0,mm0;if(pr){tile0=(pv&15)*2;mm0=ci;}else{const int local=uu-(gi0<<5);tile0=gn==1?local:local/gn;const int k=local-tile0*gn;const int per0=cxT256_t9t_per(ci,gn);mm0=min(ci-k*per0,per0);}const uint8_t*wb0=w13+(size_t)(src*T1+tile0)*NCHUNK*WCHUNK;asm volatile("fence.proxy.async.shared::cta;":::"memory");if(pr){cxT256_t9t_mbar_expect(bar0,2*WCHUNK);cxT256_t9t_bulk_g2s(sw,
wb0,WCHUNK,bar0);cxT256_t9t_bulk_g2s(sw+WCHUNK,wb0+(size_t)NCHUNK*WCHUNK,WCHUNK,bar0);}else if(cxT256_t9t_dc_sel(0,mm0)){cxT256_t9t_mbar_expect(bar0,DC_WST);cxT256_t9t_bulk_g2s(sw,wb0,DC_WST,bar0);}else{
#pragma unroll
for(int st=0;st<STAGES-1;++st){cxT256_t9t_mbar_expect(bar0+8u*st,WCHUNK);cxT256_t9t_bulk_g2s(sw+st*WCHUNK,wb0+(size_t)st*WCHUNK,WCHUNK,bar0+8u*st);}}}}int run=0;
#pragma unroll
for(int w=0;w<8;++w){const int cw=s_wc[w*32+lane];s_wc[w*32+lane]=run;run+=cw;}int inc=c;
#pragma unroll
for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(full,inc,o);if(lane>=o)inc+=v;}const int off=inc-c;
#pragma unroll
for(int w=0;w<8;++w)s_wc[w*32+lane]+=off;const int per=cxT256_t9t_per(c,nch);for(int k=0;k<nch;++k)s_it[i0+k]=make_int4(lane,k*per,min(c-k*per,per),off+k*per);s_grp[lane]=make_int2(i0,nch);const int hs4=min(min(min((KS4_E*gridf)/8,nl*T2),n2),KS_MAX/2);const int hs2=cxT256_t9t_hs2(gridf,n2-hs4);const int he=min(hs4,gridf/CX_HE_DIV);if(lane==31){s_geo[0]=n1;s_geo[1]=n2;s_geo[2]=hs2;s_geo[3]=hs4;s_geo[4]=n1+n2-hs2-hs4;s_geo[5]=n1+n2+hs2+3*hs4+4*he;s_geo[6]=nh1;s_geo[7]=total-nl;s_geo[8]=he;}__syncwarp();if(!early&&lane==0&&s_next<s_geo[5]){const cxT256_t9t_Unit U0=cxT256_t9t_decode(s_next,s_geo,s_it,s_grp);const int tiles0=U0.g2?T2:T1;const uint8_t*wb0=(U0.g2?w2:w13)+(size_t)(U0.e*tiles0+U0.tile)*NCHUNK*WCHUNK;asm volatile("fence.proxy.async.shared::cta;":::"memory");if(U0.pair){cxT256_t9t_mbar_expect(bar0,2*WCHUNK);cxT256_t9t_bulk_g2s(sw,wb0,WCHUNK,bar0);cxT256_t9t_bulk_g2s(sw+WCHUNK,wb0+(size_t)NCHUNK*WCHUNK,WCHUNK,bar0);}else if(cxT256_t9t_dc_sel(U0.k4,U0.m)){cxT256_t9t_mbar_expect(bar0,DC_WST);cxT256_t9t_bulk_g2s(sw,
wb0+(size_t)U0.kbeg*WCHUNK,DC_WST,bar0);}else{
#pragma unroll
for(int st=0;st<STAGES-1;++st){cxT256_t9t_mbar_expect(bar0+8u*st,WCHUNK);cxT256_t9t_bulk_g2s(sw+st*WCHUNK,wb0+(size_t)(U0.kbeg+st)*WCHUNK,WCHUNK,bar0+8u*st);}}}}__syncthreads();pre=s_next<s_geo[5];
#pragma unroll
for(int k=0;k<RK;++k)if(ev[k]>=0)s_rt[s_wc[warp*32+ev[k]]+lp[k]]=(uint16_t)(k*256+tid);__syncthreads();}else{if(tid==0)s_next=claim0;cxT256_t9t_pdl_wait();const int n_items=meta[0];for(int i=tid;i<n_items;i+=256){const int4 it=items[2*i];s_it[i]=it;if(it.y==0){const int4 gg=items[2*i+1];s_grp[it.x]=make_int2(gg.x,gg.y);}}if(tid<8)s_geo[tid]=meta[2+tid];if(tid==8)s_geo[8]=meta[10];__syncthreads();}const int nu=s_geo[5];const int nq0=s_geo[1]-s_geo[3];int u=s_next;while(u<nu){const cxT256_t9t_Unit U=cxT256_t9t_decode(u,s_geo,s_it,s_grp);const int tiles=U.g2?T2:T1;const uint8_t*wbase=(U.g2?w2:w13)+(size_t)(U.e*tiles+U.tile)*NCHUNK*WCHUNK;if(tid==0&&!pre){asm volatile("fence.proxy.async.shared::cta;":::"memory");if(U.pair){cxT256_t9t_mbar_expect(bar0,2*WCHUNK);cxT256_t9t_bulk_g2s(sw,wbase,WCHUNK,bar0);cxT256_t9t_bulk_g2s(sw+WCHUNK,wbase+(size_t)NCHUNK*WCHUNK,WCHUNK,bar0);}else if(cxT256_t9t_dc_sel(U.k4,U.m)){cxT256_t9t_mbar_expect(bar0,DC_WST);cxT256_t9t_bulk_g2s(sw,wbase+(size_t)U.kbeg*WCHUNK,DC_WST,bar0);}else
{
#pragma unroll
for(int st=0;st<STAGES-1;++st){cxT256_t9t_mbar_expect(bar0+8u*st,WCHUNK);cxT256_t9t_bulk_g2s(sw+st*WCHUNK,wbase+(size_t)(U.kbeg+st)*WCHUNK,WCHUNK,bar0+8u*st);}}}pre=false;if(tid>=CX_TBL_TID&&tid<CX_TBL_TID+TOKMAX){const int i=tid-CX_TBL_TID;int r=-1;if(i<U.m){if constexpr(INR)r=(int)s_rt[U.ob+i];else r=routes[U.ob+i];}rid_s[i]=r;rows_s[i]=i<U.m?(U.g2?(U.ob+i):(r>>3)):-1;}const float gsc=s_gs[U.g2?32+U.e:U.e];const int*gwp=nullptr;const int U_wh=s_it[U.item].y==0;if(U.g2){if(tid==CX_POLL_TID){if(cxT256_t9t_ld_acquire(g1cnt+U.item)<T1){const int*gb=kscnt+KSG_OFF+4*U.item;while(cxT256_t9t_ld_acquire(gb+(U.kbeg>>3))<8)__nanosleep(128);if(U.k4){while(cxT256_t9t_ld_acquire(gb+(U.tile>>2))<8)__nanosleep(128);}gwp=gb;}}__syncthreads();}__syncthreads();if(U.g2){if(U.k4)cxT256_t9t_run_unit<1,4>(wbase,inter,rows_s,rid_s,U.m,U.ob,gsc,U.tile,smem,y,meta+1,&s_next,U.kbeg,part,kscnt,&s_flag,bar0,phases,nw,ssp,m16,m64,m20,gwp,U_wh,U.nchr);else if(U.ks)cxT256_t9t_run_unit<1,1>(wbase,inter,rows_s,rid_s,U.m,U.ob,gsc,U.tile,
smem,y,meta+1,&s_next,U.kbeg,part+(size_t)U.slot*2*TOKMAX*256,kscnt+U.slot,&s_flag,bar0,phases,nw,ssp,m16,m64,m20,gwp,U_wh,NCHUNK/2);else cxT256_t9t_run_unit<1,0>(wbase,inter,rows_s,rid_s,U.m,U.ob,gsc,U.tile,smem,y,meta+1,&s_next,0,nullptr,nullptr,&s_flag,bar0,phases,nw,ssp,m16,m64,m20,gwp,U_wh,NCHUNK);}else{if(U.pair){const int j2=U.tile>>1;if(U.item*T2+j2>=nq0){for(int i=tid;i<U.m*32;i+=256){const int r=i>>5,s=i&31;reinterpret_cast<uint4*>(y+(size_t)rid_s[r]*4096+j2*256)[s]=make_uint4(0u,0u,0u,0u);}}if(U.m<=2)cxT256_t9t_pair_unit<true>(wbase,x,rows_s,U.m,U.ob,gsc,U.tile,smem,inter,meta+1,&s_next,bar0,phases,m16,m64,m20);else cxT256_t9t_pair_unit<false>(wbase,x,rows_s,U.m,U.ob,gsc,U.tile,smem,inter,meta+1,&s_next,bar0,phases,m16,m64,m20);}else{cxT256_t9t_run_unit<0,0>(wbase,x,rows_s,rid_s,U.m,U.ob,gsc,U.tile,smem,inter,meta+1,&s_next,0,nullptr,nullptr,&s_flag,bar0,phases,nw,ssp,m16,m64,m20,nullptr,1,NCHUNK);}__syncthreads();if(tid==0){__threadfence();const int inc=U.pair?2:1;atomicAdd(kscnt+KSG_OFF
+4*U.item+(U.tile>>3),inc);atomicAdd(g1cnt+U.item,inc);}}__syncthreads();u=s_next;}}__global__ void __launch_bounds__(512)cxT256_t9t_final_kernel(const __nv_bfloat16*y,const float*tw,const int*ids,int id_start,__nv_bfloat16*out,int*meta,int*g1cnt,int*kscnt){const int t=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int col=tid*8;__shared__ float s_q[16][8];__shared__ float coef[8];int el=-1;if(lane<8)el=ids[t*8+lane]-id_start;const unsigned live=__ballot_sync(0xffffffffu,lane<8&&el>=0&&el<32);const int nl=__popc(live);const int kq=tid>>4;float tws=0.f;if(tid<128&&kq<nl){unsigned mr=live;for(int j=0;j<kq;++j)mr&=mr-1u;tws=tw[t*8+__ffs(mr)-1];}cxT256_t9t_pdl_wait();{const int gi=t*512+tid;if(gi<KS_MAX)kscnt[gi]=0;if(gi<G1CNT_N)g1cnt[gi]=0;}if(t==0&&tid==0){meta[1]=0;__threadfence();}__syncthreads();uint4 yv[8];{unsigned mrem=live;const __nv_bfloat16*yt=y+(size_t)t*8*4096+col;
#pragma unroll
for(int k=0;k<8;++k){if(k>=nl)break;const int s=__ffs(mrem)-1;mrem&=mrem-1u;yv[k]=__ldcg(reinterpret_cast<const uint4*>(yt+(size_t)s*4096));}}
#pragma unroll
for(int k=0;k<8;++k){if(k>=nl)break;const __nv_bfloat162*pv=reinterpret_cast<const __nv_bfloat162*>(&yv[k]);float q=0.f;
#pragma unroll
for(int i=0;i<4;++i){const float2 f=__bfloat1622float2(pv[i]);q=fmaf(f.x,f.x,q);q=fmaf(f.y,f.y,q);}q+=__shfl_xor_sync(0xffffffffu,q,16);q+=__shfl_xor_sync(0xffffffffu,q,8);q+=__shfl_xor_sync(0xffffffffu,q,4);q+=__shfl_xor_sync(0xffffffffu,q,2);q+=__shfl_xor_sync(0xffffffffu,q,1);if(lane==0)s_q[warp][k]=q;}__syncthreads();if(tid<128){float v=kq<nl?s_q[tid&15][kq]:0.f;v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);if((tid&15)==0&&kq<nl)coef[kq]=tws*rsqrtf(v*(1.f/4096.f)+1e-8f);}__syncthreads();float acc[8];
#pragma unroll
for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
for(int k=0;k<8;++k){if(k>=nl)break;const float c=coef[k];const __nv_bfloat162*pv=reinterpret_cast<const __nv_bfloat162*>(&yv[k]);
#pragma unroll
for(int i=0;i<4;++i){const float2 f=__bfloat1622float2(pv[i]);acc[2*i]+=c*f.x;acc[2*i+1]+=c*f.y;}}__syncthreads();__nv_bfloat162 b0=__floats2bfloat162_rn(acc[0],acc[1]);__nv_bfloat162 b1=__floats2bfloat162_rn(acc[2],acc[3]);__nv_bfloat162 b2=__floats2bfloat162_rn(acc[4],acc[5]);__nv_bfloat162 b3=__floats2bfloat162_rn(acc[6],acc[7]);uint4 o;o.x=*reinterpret_cast<uint32_t*>(&b0);o.y=*reinterpret_cast<uint32_t*>(&b1);o.z=*reinterpret_cast<uint32_t*>(&b2);o.w=*reinterpret_cast<uint32_t*>(&b3);*reinterpret_cast<uint4*>(out+(size_t)t*4096+col)=o;}static bool cxT256_t9t_attr_set=false;static int cxT256_t9t_sms=132;static int cxT256_t9t_grid_inr=264;static int cxT256_t9t_grid_rk=264;void cxT256_t9t_run(torch::Tensor x,torch::Tensor ids,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor routes,torch::Tensor items,torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor inter,torch::Tensor y,torch::Tensor part,torch::Tensor kscnt,torch::Tensor tw,torch::Tensor nw,torch::Tensor ssp,torch::Tensor out,int64_t
id_start){auto stream=at::cuda::getCurrentCUDAStream();const int n=(int)ids.numel();TORCH_CHECK(n <= 4096, "too many routes");TORCH_CHECK(g1cnt.numel() >= G1CNT_N && kscnt.numel() >= KS_MAX, "cxT256_t9t needs item counters + kscnt with the K-group tail");TORCH_CHECK(meta.numel() >= 11, "cxT256_t9t needs 11 meta words");TORCH_CHECK((int64_t)x.size(0) * 512 >= KS_MAX, "cxT256_t9t final restores the counters: T >= 2");auto kin=cxT256_t9t_fused_kernel<true>;auto krk=cxT256_t9t_fused_kernel<false>;const int smem_inr=SMEM_BYTES+2*MAXR;if(!cxT256_t9t_attr_set){cudaFuncSetAttribute(kin,cudaFuncAttributeMaxDynamicSharedMemorySize,smem_inr);cudaFuncSetAttribute(krk,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM_BYTES);int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&cxT256_t9t_sms,cudaDevAttrMultiProcessorCount,dev);int occ=0;cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kin,256,smem_inr);cxT256_t9t_grid_inr=cxT256_t9t_sms*(occ<1?1:(occ>2?2:occ));occ=0;cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,
krk,256,SMEM_BYTES);cxT256_t9t_grid_rk=cxT256_t9t_sms*(occ<1?1:(occ>2?2:occ));TORCH_CHECK(KSPLIT_Q * (cxT256_t9t_grid_inr > cxT256_t9t_grid_rk ? cxT256_t9t_grid_inr : cxT256_t9t_grid_rk) / 16 + KS4_E * (cxT256_t9t_grid_inr > cxT256_t9t_grid_rk ? cxT256_t9t_grid_inr : cxT256_t9t_grid_rk) / 8 <= KSG_OFF,
"cxT256_t9t: split-K slots would reach the K-group counters in kscnt");cxT256_t9t_attr_set=true;}const int gmax=cxT256_t9t_grid_inr>cxT256_t9t_grid_rk?cxT256_t9t_grid_inr:cxT256_t9t_grid_rk;TORCH_CHECK(part.size(0) * 4 >= (int64_t)gmax * 5, "cxT256_t9t partial buffer too small");const uint32_t m16=16u,m64=64u,m20=1u<<20;cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;if(n<=MAXR){kin<<<cxT256_t9t_grid_inr,256,smem_inr,stream>>>((const uint8_t*)w13.data_ptr(),(const float*)gs13.data_ptr<float>(),(const uint8_t*)w2.data_ptr(),(const float*)gs2.data_ptr<float>(),(const __nv_bfloat16*)x.data_ptr(),(__nv_bfloat16*)inter.data_ptr(),
(const int*)routes.data_ptr<int>(),(const int4*)items.data_ptr<int>(),meta.data_ptr<int>(),g1cnt.data_ptr<int>(),(__nv_bfloat16*)y.data_ptr(),(float*)part.data_ptr(),kscnt.data_ptr<int>(),(const __nv_bfloat16*)nw.data_ptr(),(float*)ssp.data_ptr(),m16,m64,(const int*)ids.data_ptr<int>(),n,(int)id_start,m20);}else{const int gridf=cxT256_t9t_grid_rk;cxT256_t9t_route_kernel<<<1,1024,0,stream>>>(ids.data_ptr<int>(),n,(int)id_start,gridf,routes.data_ptr<int>(),(int4*)items.data_ptr<int>(),meta.data_ptr<int>(),g1cnt.data_ptr<int>(),kscnt.data_ptr<int>());cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(gridf);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=SMEM_BYTES;cfg.stream=stream;cfg.attrs=attr;cfg.numAttrs=1;cudaLaunchKernelEx(&cfg,krk,(const uint8_t*)w13.data_ptr(),(const float*)gs13.data_ptr<float>(),(const uint8_t*)w2.data_ptr(),(const float*)gs2.data_ptr<float>(),(const __nv_bfloat16*)x.data_ptr(),(__nv_bfloat16*)inter.data_ptr(),(const int*)routes.data_ptr<int>(),(const int4*)items.data_ptr<int>(),meta.data_ptr<int>(),
g1cnt.data_ptr<int>(),(__nv_bfloat16*)y.data_ptr(),(float*)part.data_ptr(),kscnt.data_ptr<int>(),(const __nv_bfloat16*)nw.data_ptr(),(float*)ssp.data_ptr(),m16,m64,(const int*)ids.data_ptr<int>(),n,(int)id_start,m20);}cudaLaunchConfig_t fcfg={};fcfg.gridDim=dim3((int)x.size(0));fcfg.blockDim=dim3(512);fcfg.dynamicSmemBytes=0;fcfg.stream=stream;fcfg.attrs=attr;fcfg.numAttrs=1;cudaLaunchKernelEx(&fcfg,cxT256_t9t_final_kernel,(const __nv_bfloat16*)y.data_ptr(),(const float*)tw.data_ptr<float>(),(const int*)ids.data_ptr<int>(),(int)id_start,(__nv_bfloat16*)out.data_ptr(),meta.data_ptr<int>(),g1cnt.data_ptr<int>(),kscnt.data_ptr<int>());}
"""
cxT256_t9t_CPP__T256=r"""
#include <torch/extension.h>
void cxT256_t9t_run(torch::Tensor x,torch::Tensor ids,torch::Tensor w13,torch::Tensor gs13,torch::Tensor w2,torch::Tensor gs2,torch::Tensor routes,torch::Tensor items,torch::Tensor meta,torch::Tensor g1cnt,torch::Tensor inter,torch::Tensor y,torch::Tensor part,torch::Tensor kscnt,torch::Tensor tw,torch::Tensor nw,torch::Tensor ssp,torch::Tensor out,int64_t id_start);
"""
cxT256_t9t_HOLD__T256=[None]
def cxT256_t9t_ext__T256():
 if cxT256_t9t_HOLD__T256[0]is None:
  from torch.utils.cpp_extension import load_inline
  a=cxT256_t9t_HEAD__T256+cxT256_t9t_wg_src__T256()+cxT256_t9t_BODY__T256
  cxT256_t9t_HOLD__T256[0]=load_inline(name="cxT256_t9t_u1_8730_v1",cpp_sources=cxT256_t9t_CPP__T256,cuda_sources=a,functions=["cxT256_t9t_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],verbose=False)
 return cxT256_t9t_HOLD__T256[0]
def cand_prepare_T256(weights,state):
 if not state.get("large_ok",False):
  return state
 t=cxT256_t9t_torch__T256
 h=state.setdefault("cxT256",{})
 if not state.get("large_ok",False)or "large"not in state:
  h["t9t"]={"ok":False}
  return state
 b=weights["w13"].device
 g=t.cuda.get_device_properties(b).multi_processor_count
 nw=state["post_expert_w"]if "post_expert_w"in state else(weights["post_expert_norm"].float()+1.0).to(t.bfloat16)
 a=state.get("cxT256",{}).get("t9s")
 if a is not None and a.get("ok",False):
  items,meta,g1cnt,kscnt,e=a["items"],a["meta"],a["g1cnt"],a["kscnt"],a["nw"]
 else:
  items=t.zeros((320,4),dtype=t.int32,device=b)
  meta=t.zeros(16,dtype=t.int32,device=b)
  g1cnt=t.zeros(160,dtype=t.int32,device=b)
  kscnt=t.zeros(1024,dtype=t.int32,device=b)
  e=nw.to(t.bfloat16).contiguous()
 h["t9t"]={"ok":True,"items":items,"meta":meta,"g1cnt":g1cnt,"kscnt":kscnt,"nw":e,"npart":(2+2)*g,"ext":cxT256_t9t_ext__T256(),}
 t.cuda.synchronize()
 return state
def cand_run_T256(data,state):
 if "cxT256"not in state or not _cx_s1_ok(state["cxT256"])or data["config"]["local_count"]!=32:
  return _dl_base_kernel_fn(data,state)
 t=cxT256_t9t_torch__T256
 C=state.get("cxT256",{}).get("t9t")
 if C is None or not C.get("ok",False)or "large"not in state:
  raise RuntimeError("cxT256_t9t path requires the MOE_LARGE packing (positive normal E4M3 block scales)")
 cfg=data["config"]
 start,j=int(cfg["local_start"]),int(cfg["local_count"])
 if j!=32:
  raise ValueError("cxT256_t9t path requires 32 local experts")
 L=state["large"]
 x=data["hidden_states"].contiguous()
 T=x.shape[0]
 if T*8>4096:
  raise ValueError("cxT256_t9t path supports T <= 512")
 a=x.device
 n=T*8
 b=data["topk_ids"]
 if b.dtype!=t.int32:
  b=b.to(t.int32)
 b=b.contiguous()
 e=data["topk_weights"]
 if e.dtype!=t.float32:
  e=e.float()
 e=e.contiguous()
 q=slice(start,start+32)
 g=t.empty(n,dtype=t.int32,device=a)
 m=t.empty((n,4096),dtype=t.bfloat16,device=a)
 y=t.empty((n,4096),dtype=t.bfloat16,device=a)
 z=t.empty((n,16),dtype=t.float32,device=a)
 out=t.empty((T,4096),dtype=t.bfloat16,device=a)
 u=t.empty((C["npart"],64,256),dtype=t.float32,device=a)
 C["ext"].cxT256_t9t_run(x,b,L["w13"][q],L["gs13"][q],L["w2"][q],L["gs2"][q],g,C["items"],C["meta"],C["g1cnt"],m,y,u,C["kscnt"],e,C["nw"],z,out,int(start))
 return out
if 's3q_q8f_route'in globals():
 _iid_o_s3q_q8f_route=s3q_q8f_route
 def s3q_q8f_route(r,data,state):
  rr=_iid_o_s3q_q8f_route(r,data,state)
  T=data['attn_input'].shape[0]
  if rr is None or rr is r or not _iid_wants('qkv',T):
   return rr
  return lambda x:_iid_dispatch('qkv',(x,),state,lambda x_,st_:rr(x_))
 _IID_ROUTE_ONLY.setdefault(('qkv',8),{'v1s'})
_IID_BASE_ROUTES=dict(_IID_ROUTES)
from torch.utils.cpp_extension import load_inline as cxpoolrt128h067a2e_pa_load_inline
CXPOOLRT128H067a2e_PA_CUDA=r'''
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace cxpoolrt128h067a2e_pa {
#define CXD __device__ __forceinline__
constexpr int KD = 8192, KC = 64, NCH = KD / KC, XB = 128 * KC * 2;
constexpr int R = 72, S = 2, ST = 8, NROWS = 4608, NPOOL = 4096, NLG = 512;
constexpr int WB = R * 128, SB = XB + WB, RS = R + 4, TPC = 128 / S, NG = R / 8;
constexpr int PART = 128 * RS * 4, SLOT = TPC * RS * 4, CPS = NCH / S;
constexpr int SMEM = ST * SB + 16 * ST + 16 + 1024;
static_assert(PART + (S - 1) * SLOT <= ST * SB, "partials");
static_assert(NROWS % R == 0 && NCH % S == 0 && 128 % S == 0 && CPS > ST, "shape");
static_assert(SB % 1024 == 0 && XB % 1024 == 0, "align");
static_assert(NPOOL % 8 == 0 && R % 8 == 0, "groups");

CXD uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CXD void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
CXD void mb_expect(uint32_t b, int tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
CXD void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
CXD void mb_wait(uint32_t b, int ph) {
asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
:: "r"(b), "r"(ph) : "memory");
}
CXD void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t b) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"(m), "r"(c0), "r"(c1), "r"(b) : "memory");
}
CXD void bulk(uint32_t dst, const void* src, int bytes, uint32_t b) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(b) : "memory");
}
CXD uint64_t desc(uint32_t a) {
return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
CXD void cl_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
CXD void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
CXPOOLRT128H067a2e_WGMMA_SRC

__global__ void __launch_bounds__(384, 1)
cxpoolrt128h067a2e_pa_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wpk,
__nv_bfloat16* pooled, float* logits, int64_t dd0, int dn0, int64_t dd1, int dn1, int64_t dd2, int dn2,
int ddisc) {
extern __shared__ uint8_t smem_raw[];
uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
const uint32_t s0 = sa(sm), bar = s0 + ST * SB, recv = bar + 16 * ST;
const int tid = threadIdx.x, wg = tid >> 7, split = blockIdx.x, p = blockIdx.y;
const int c0 = split * CPS;
if (tid == 0) {
for (int s = 0; s < ST; ++s) { mb_init(bar + 8 * s, 1); mb_init(bar + 8 * (ST + s), 8); }
mb_init(recv, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
}
__syncthreads();
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
if (tid == 0) {
const uint8_t* wsrc = wpk + ((size_t)p * NCH + c0) * WB;
for (int c = 0; c < ST; ++c) {
mb_expect(bar + 8 * c, SB);
bulk(s0 + c * SB + XB, wsrc + (size_t)c * WB, WB, bar + 8 * c);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int c = 0; c < ST; ++c) tma2(s0 + c * SB, &xmap, (c0 + c) * KC, 0, bar + 8 * c);
for (int c = ST; c < CPS; ++c) {
const int s = c % ST;
if (c >= ST) mb_wait(bar + 8 * (ST + s), ((c / ST) - 1) & 1);
mb_expect(bar + 8 * s, SB);
bulk(s0 + s * SB + XB, wsrc + (size_t)c * WB, WB, bar + 8 * s);
tma2(s0 + s * SB, &xmap, (c0 + c) * KC, 0, bar + 8 * s);
}
} else if (ddisc && tid >= 32) {
asm volatile("griddepcontrol.wait;" ::: "memory");
const int nb = gridDim.x * gridDim.y * 96, t = (blockIdx.y * gridDim.x + blockIdx.x) * 96 + tid - 32;
#pragma unroll 1
for (int r = 0; r < 3; ++r) {
const int64_t b = r == 0 ? dd0 : (r == 1 ? dd1 : dd2);
const int n = r == 0 ? dn0 : (r == 1 ? dn1 : dn2);
for (int i = t; i < n; i += nb) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (int64_t)i * 128) : "memory");
}
}
cl_sync();
cl_sync();
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
const int lt = tid & 127, m = wg - 1;
float acc[R / 2];
#pragma unroll
for (int j = 0; j < R / 2; ++j) acc[j] = 0.f;
for (int c = 0; c < CPS; ++c) {
const int s = c % ST;
const uint32_t xs = s0 + s * SB + m * 8192, ws = s0 + s * SB + XB;
mb_wait(bar + 8 * s, (c / ST) & 1);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int kk = 0; kk < 4; ++kk) cxpoolrt128h067a2e_wg(acc, desc(xs + kk * 32), desc(ws + kk * 32));
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
if (c >= 2 && (lt & 31) == 0) mb_arrive(bar + 8 * (ST + (c - 2) % ST));
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
for (int j = 0; j < R / 2; ++j) asm volatile("" : "+f"(acc[j]));
if (tid == 128) mb_expect(recv, (S - 1) * SLOT);
bar_sync(1, 256);
float* part = reinterpret_cast<float*>(sm);
{
const int lane = lt & 31, wi = lt >> 5, g = lane >> 2, cc = lane & 3;
const int tk = m * 64 + wi * 16 + g;
#pragma unroll
for (int i = 0; i < R / 8; ++i) {
const int n = 8 * i + 2 * cc;
*reinterpret_cast<float2*>(part + tk * RS + n) = make_float2(acc[4 * i], acc[4 * i + 1]);
*reinterpret_cast<float2*>(part + (tk + 8) * RS + n) = make_float2(acc[4 * i + 2], acc[4 * i + 3]);
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
cl_sync();
if (tid == 128) {
#pragma unroll
for (int q = 0; q < S; ++q) {
if (q == split) continue;
uint32_t dst, mb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(s0 + PART + (split < q ? split : split - 1) * SLOT), "r"(q));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mb) : "r"(recv), "r"(q));
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "r"(s0 + q * TPC * RS * 4), "r"(SLOT), "r"(mb) : "memory");
}
}
mb_wait(recv, 0);
{
const float* rv = reinterpret_cast<const float*>(sm + PART);
const int ct = tid - 128;
for (int i = ct; i < TPC * NG; i += 256) {
const int tl = i / NG, gq = i - tl * NG, t = split * TPC + tl;
float o[8];
#pragma unroll
for (int q = 0; q < S; ++q) {
const float* src = q == split ? part + t * RS : rv + (q < split ? q : q - 1) * (SLOT / 4) + tl * RS;
const float4 a = *reinterpret_cast<const float4*>(src + gq * 8);
const float4 b = *reinterpret_cast<const float4*>(src + gq * 8 + 4);
if (q == 0) { o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w; }
else { o[0] += a.x; o[1] += a.y; o[2] += a.z; o[3] += a.w; o[4] += b.x; o[5] += b.y; o[6] += b.z; o[7] += b.w; }
}
const int col = p * R + gq * 8;
if (col < NPOOL) {
uint4 u;
__nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
__nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
u.x = *reinterpret_cast<uint32_t*>(&b0); u.y = *reinterpret_cast<uint32_t*>(&b1);
u.z = *reinterpret_cast<uint32_t*>(&b2); u.w = *reinterpret_cast<uint32_t*>(&b3);
*reinterpret_cast<uint4*>(pooled + (size_t)t * NPOOL + col) = u;
} else {
float* lp = logits + (size_t)t * NLG + (col - NPOOL);
*reinterpret_cast<float4*>(lp) = make_float4(o[0], o[1], o[2], o[3]);
*reinterpret_cast<float4*>(lp + 4) = make_float4(o[4], o[5], o[6], o[7]);
}
}
}
cl_sync();
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn encode_fn() {
static EncodeFn fn = nullptr;
if (!fn) {
void* q = nullptr;
cudaDriverEntryPointQueryResult r;
if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) == cudaSuccess &&
r == cudaDriverEntryPointSuccess)
fn = reinterpret_cast<EncodeFn>(q);
}
return fn;
}
static int launch(int64_t x, int64_t wpk, int64_t pooled, int64_t logits, int query, int64_t stream, int64_t dd0, int dn0,
int64_t dd1, int dn1, int64_t dd2, int dn2, int ddisc) {
auto k = cxpoolrt128h067a2e_pa_kernel;
static bool attr_ok = false;
if (!attr_ok) {
if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return -3;
attr_ok = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(S, NROWS / R);
cfg.blockDim = dim3(384);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = reinterpret_cast<cudaStream_t>(stream);
cudaLaunchAttribute at[2];
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at;
cfg.numAttrs = query ? 1 : 2;
if (query) {
int n = 0;
if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) return -5;
return n;
}
EncodeFn fn = encode_fn();
if (!fn) return -6;
CUtensorMap xm;
cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)128};
cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
cuuint32_t box[2] = {64, 128};
cuuint32_t es[2] = {1, 1};
if (fn(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return -6;
cudaError_t e = cudaLaunchKernelEx(&cfg, k, xm, reinterpret_cast<const uint8_t*>(wpk),
reinterpret_cast<__nv_bfloat16*>(pooled), reinterpret_cast<float*>(logits),
dd0, dn0, dd1, dn1, dd2, dn2, ddisc);
return e == cudaSuccess ? 0 : -7;
}
}

int cxpoolrt128h067a2e_pa_run(int64_t x, int64_t wpk, int64_t pooled, int64_t logits, int64_t query, int64_t stream,
int64_t dd0, int64_t dn0, int64_t dd1, int64_t dn1, int64_t dd2, int64_t dn2, int64_t ddisc) {
return cxpoolrt128h067a2e_pa::launch(x, wpk, pooled, logits, (int)query, stream, dd0, (int)dn0, dd1, (int)dn1, dd2,
(int)dn2, (int)ddisc);
}
'''
CXPOOLRT128H067a2e_PA_R=72
def cxpoolrt128h067a2e_pa_wgmma_src(n):
 a=n//2
 c=", ".join("%"+str(i)for i in range(a))
 b=", ".join('"+f"(d['+str(i)+'])'for i in range(a))
 s="__device__ __forceinline__ void cxpoolrt128h067a2e_wg(float* d, uint64_t da, uint64_t db) {\n"
 s+=('asm volatile("{ .reg .pred p; setp.ne.b32 p, %'+str(a+2)+', 0; wgmma.mma_async.sync.aligned.m64n'+str(n)+'k16.f32.bf16.bf16 {'+c+'}, %'+str(a)+', %'+str(a+1)+', p, 1, 1, 0, 0; }" : '+b+' : "l"(da), "l"(db), "r"(1));\n}\n')
 return s
cxpoolrt128h067a2e_pa_ext=_pb_defer('cxpoolrt128h067a2e_pa_ext',cxpoolrt128h067a2e_pa_load_inline,name="cxpoolrt128h067a2e_poolrt128_pa_rxpdl1_sqd1",cpp_sources="int cxpoolrt128h067a2e_pa_run(int64_t x, int64_t wpk, int64_t pooled, int64_t logits, int64_t query, int64_t stream, int64_t dd0, int64_t dn0, int64_t dd1, int64_t dn1, int64_t dd2, int64_t dn2, int64_t ddisc);",cuda_sources=CXPOOLRT128H067a2e_PA_CUDA.replace("CXPOOLRT128H067a2e_WGMMA_SRC",cxpoolrt128h067a2e_pa_wgmma_src(CXPOOLRT128H067a2e_PA_R)),functions=["cxpoolrt128h067a2e_pa_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False)
def cxpoolrt128h067a2e_pa_idx(R,n,k,dev):
 r=torch.arange(R,device=dev).view(R,1)
 q=torch.arange(8,device=dev).view(1,8)
 return(q^(r%8)).view(1,1,R,8,1).expand(n//R,k//64,R,8,8)
def cxpoolrt128h067a2e_pa_pack(w,R):
 n,k=w.shape
 t=w.view(n//R,R,k//64,8,8).permute(0,2,1,3,4)
 return torch.gather(t,3,cxpoolrt128h067a2e_pa_idx(R,n,k,w.device)).contiguous().view(torch.uint8).reshape(-1)
def cxpoolrt128h067a2e_pa_unpack(blob,n,k,R):
 t=blob.view(torch.bfloat16).view(n//R,k//64,R,8,8)
 return torch.gather(t,3,cxpoolrt128h067a2e_pa_idx(R,n,k,blob.device)).permute(0,2,1,3,4).reshape(n,k)
def cxpoolrt128h067a2e_pa_gemm(x,st):
 c=x.device
 b=torch.empty((128,4096),device=c,dtype=torch.bfloat16)
 a=torch.empty((128,512),device=c,dtype=torch.float32)
 e=cxpoolrt128h067a2e_pa_ext.cxpoolrt128h067a2e_pa_run(x.data_ptr(),st['wpk'].data_ptr(),b.data_ptr(),a.data_ptr(),0,torch.cuda.current_stream().cuda_stream,*_sqd_dead128(x))
 if e!=0:
  raise RuntimeError('cxpoolrt128h067a2e_pa launch failed: %d'%e)
 return b,a
def cand_prepare_poolrt128(weights,state):
 w=state['pool_router']
 if w.dtype!=torch.bfloat16 or tuple(w.shape)!=(4608,8192):
  raise RuntimeError('cxpoolrt128h067a2e_pa: unexpected pool_router shape')
 w=w.contiguous()
 n,k=w.shape
 b=w.device
 wpk=cxpoolrt128h067a2e_pa_pack(w,CXPOOLRT128H067a2e_PA_R)
 if not torch.equal(cxpoolrt128h067a2e_pa_unpack(wpk,n,k,CXPOOLRT128H067a2e_PA_R),w):
  raise RuntimeError('cxpoolrt128h067a2e_pa: pack is not lossless')
 if cxpoolrt128h067a2e_pa_ext.cxpoolrt128h067a2e_pa_run(0,wpk.data_ptr(),0,0,1,0,0,0,0,0,0,0,0)<n//CXPOOLRT128H067a2e_PA_R//2:
  raise RuntimeError('cxpoolrt128h067a2e_pa: clusters not co-resident')
 st=dict(wpk=wpk)
 g=torch.Generator(device=b)
 g.manual_seed(12817)
 C=w[:4096].float()
 m=w[4096:4352].double()+w[4352:4608].double()
 for e in(False,True,False):
  x=torch.randn(128,k,generator=g,device=b)
  if e:
   x[:,::613]*=40.0
   x[5]*=100.0
  x=x.to(torch.bfloat16).contiguous()
  B,y=cxpoolrt128h067a2e_pa_gemm(x,st)
  p2,D=cxpoolrt128h067a2e_pa_gemm(x,st)
  torch.cuda.synchronize()
  if not torch.equal(B,p2)or not torch.equal(y,D):
   raise RuntimeError('cxpoolrt128h067a2e_pa: nondeterministic')
  c=x.float()@C.t()
  z=B.float()
  if not bool(torch.isfinite(z).all()):
   raise RuntimeError('cxpoolrt128h067a2e_pa: non-finite')
  q=((z-c).norm()/c.norm()).item()
  t=((z-c).norm(dim=1)/c.norm(dim=1).clamp_min(1e-20)).max().item()
  if q>7e-3 or t>3e-2:
   raise RuntimeError('cxpoolrt128h067a2e_pa: pooler mismatch %g %g'%(q,t))
  a=x.double()@m.t()
  A=y[:,:256].double()+y[:,256:].double()
  h=((A-a).norm()/a.norm()).item()
  j=((A-a).norm(dim=1)/a.norm(dim=1).clamp_min(1e-30)).max().item()
  if h>1e-4 or j>1e-3:
   raise RuntimeError('cxpoolrt128h067a2e_pa: router mismatch %g %g'%(h,j))
 del C,m
 state['cxpoolrt128h067a2e_pa']=st
 I=torch.zeros((128,k),device=b,dtype=torch.bfloat16)
 for _ in range(2):
  G,E=cxpoolrt128h067a2e_pa_gemm(I,st)
  _s2g_rn_launch(G,state,torch.zeros(1,device=b,dtype=torch.int32),E.data_ptr(),512,2,256)
 torch.cuda.synchronize()
def cand_run_poolrt128(ffn_input,router_input,local_start,state):
 st=state['cxpoolrt128h067a2e_pa']
 x=ffn_input if ffn_input.is_contiguous()else ffn_input.contiguous()
 assert x.shape[0]==128 and x.shape[1]==8192 and x.dtype==torch.bfloat16
 b,a=cxpoolrt128h067a2e_pa_gemm(x,st)
 return _s2g_rn_launch(b,state,local_start,a.data_ptr(),512,2,256)
_IID_ROUTES[('poolrt',128)]=(cand_prepare_poolrt128,cand_run_poolrt128)
@triton.jit
def rx_b2_128_kernel(BRANCH,STREAM,OUT,NEW_STREAM,POST_W,PRE_W,ALPHA,BETA,H:tl.constexpr):
 row=tl.program_id(0)
 d=tl.arange(0,H)
 post_w=tl.load(POST_W+d).to(tl.float32)
 pre_w=tl.load(PRE_W+d).to(tl.float32)
 alpha=tl.load(ALPHA+d).to(tl.float32)
 beta=tl.load(BETA+d).to(tl.float32)
 tl.extra.cuda.gdc_wait()
 stream=tl.load(STREAM+row*H+d).to(tl.float32)
 branch=tl.load(BRANCH+row*H+d).to(tl.float32)
 post_input=(branch*post_w).to(tl.bfloat16).to(tl.float32)
 post_sum_sq=tl.sum(post_input*post_input,axis=0)
 post_rstd=tl.rsqrt(post_sum_sq/H+1.0e-8)
 normed_branch=(post_input*post_rstd).to(tl.bfloat16).to(tl.float32)
 new_stream=alpha*stream+beta*normed_branch
 tl.store(NEW_STREAM+row*H+d,new_stream)
 pre_sum_sq=tl.sum(new_stream*new_stream,axis=0)
 pre_rstd=tl.rsqrt(pre_sum_sq/H+1.0e-5)
 result=(new_stream*pre_rstd)*pre_w
 tl.store(OUT+row*H+d,result.to(tl.bfloat16))
def rx_pb_run_b2_128(branch,stream,want_router,state):
 out=torch.empty_like(branch)
 a=torch.empty_like(stream)
 rx_b2_128_kernel[(128,)](branch,stream,out,a,state["cxbnd2128hae6089_bnd2_post_w"],state["cxbnd2128hae6089_bnd2_pre_w"],state["cxbnd2128hae6089_bnd2_alpha"],state["cxbnd2128hae6089_bnd2_beta"],8192,num_warps=16,num_stages=1,launch_pdl=True)
 return out,a,None
_IID_ROUTES[('bnd2',128)]=(_IID_ROUTES[('bnd2',128)][0],rx_pb_run_b2_128)
if 's3q_q8f_route'in globals()and '_iid_o_s3q_q8f_route'not in globals():
 _iid_o_s3q_q8f_route=s3q_q8f_route
 def s3q_q8f_route(r,data,state):
  rr=_iid_o_s3q_q8f_route(r,data,state)
  T=data['attn_input'].shape[0]
  if rr is None or rr is r or not _iid_wants('qkv',T):
   return rr
  return lambda x:_iid_dispatch('qkv',(x,),state,lambda x_,st_:rr(x_))
 _IID_ROUTE_ONLY.setdefault(('qkv',8),{'v1s'})
if 'attn_block'in globals()and '_iid_o_attn_block'not in globals():
 _iid_o_attn_block=attn_block
 def attn_block(qkv,data):
  st=_IID_CUR[0]
  T=qkv.shape[0]
  if st is None or not _iid_wants('attn',T):
   return _iid_o_attn_block(qkv,data)
  if(('attn',T)in _IID_ROUTES and _IID_REC is None and 'S3AO'in globals()):
   S3AO['pdl']=False
  return _iid_dispatch('attn',(qkv,data),st,lambda q_,d_,st_:_iid_o_attn_block(q_,d_))
 for _iid_T,_iid_sh in((16,'d16s'),(32,'d32s'),(128,'v16s'),(256,'v32s')):
  _IID_ROUTE_ONLY.setdefault(('attn',_iid_T),{_iid_sh})
_IID_BASE_PREPARED=globals().get('_IID_BASE_PREPARED')or set()
def _iid_mark_prepared(key,fn):
 if getattr(fn,'_iid_marked',False):
  return fn
 def prep(w,s):
  r=fn(w,s)
  _IID_BASE_PREPARED.add(key)
  return r
 prep._iid_marked=True
 return prep
for _iid_k in list(_IID_ROUTES):
 _IID_ROUTES[_iid_k]=(_iid_mark_prepared(_iid_k,_IID_ROUTES[_iid_k][0]),_IID_ROUTES[_iid_k][1])
_IID_BASE_ROUTES=dict(_IID_ROUTES)
from torch.utils.cpp_extension import load_inline as cxpoolrt8hd61ede_a_load_inline
cxpoolrt8hd61ede_a_router_body='\n    const int rg = b >> 4, s = b & 15;\n    const int row0 = rg * 32 + rwp * 4;\n    float4 w[4][4];\n#pragma unroll\n    for (int r = 0; r < 4; r++)\n#pragma unroll\n      for (int j = 0; j < 4; j++)\n        w[r][j] = ld_w4f(RW + (size_t)(row0 + r) * KDIM + s * 512 + j * 128 + lane * 4);\n    const bool exsm = (PL8F & 1) && ne <= 16;\n    if constexpr ((PL8F & 1) != 0) {\n      if (exsm && tid < 16 * ne)\n        cp_async16(reinterpret_cast<char*>(exs) + tid * 16,\n                   reinterpret_cast<const char*>(EX + (size_t)b * 32 * ne) + tid * 16);\n    }\n    pdl_wait();\n    for (int v = tid; v < 8 * 128; v += 256) {\n      const int tk = v >> 7, c = v & 127;\n      cp_async16(xs + tk * 512 + c * 4, R + (size_t)tk * ldr + s * 512 + c * 4);\n    }\n    cp_async_wait_all();\n    bar_named(2, 256);\n    pdl_trigger();\n    if constexpr ((PL8F & 1) != 0) {\n      const int er = tid & 31, et = tid >> 5;\n      const bf16* xe = X + (size_t)et * ldx;\n      float rem = 0.f, add = 0.f;\n      int e = 0;\n      if (exsm) {\n        const int2* eb = exs + er * ne;\n        for (; e + 4 <= ne; e += 4) {\n          int2 en[4];\n          float xq[4];\n#pragma unroll\n          for (int u = 0; u < 4; ++u) en[u] = eb[e + u];\n#pragma unroll\n          for (int u = 0; u < 4; ++u)\n            xq[u] = en[u].x >= 0 ? __bfloat162float(__ldcg(xe + en[u].x)) : 0.f;\n#pragma unroll\n          for (int u = 0; u < 4; ++u)\n            if (en[u].x >= 0) {\n              rem = fmaf(v0, xq[u], rem);\n              add = fmaf(__uint_as_float((uint32_t)en[u].y << 16), xq[u], add);\n            }\n        }\n        for (; e < ne; ++e) {\n          const int2 ent = eb[e];\n          if (ent.x >= 0) {\n            const float xv = __bfloat162float(__ldcg(xe + ent.x));\n            rem = fmaf(v0, xv, rem);\n            add = fmaf(__uint_as_float((uint32_t)ent.y << 16), xv, add);\n          }\n        }\n      } else {\n        for (; e < ne; ++e) {\n          const int2 ent = __ldg(EX + (size_t)(b * 32 + er) * ne + e);\n          if (ent.x >= 0) {\n            const float xv = __bfloat162float(__ldcg(xe + ent.x));\n            rem = fmaf(v0, xv, rem);\n            add = fmaf(__uint_as_float((uint32_t)ent.y << 16), xv, add);\n          }\n        }\n      }\n      exrem[et][er] = rem;\n      exadd[et][er] = add;\n      asm volatile("bar.arrive 3, 512;" ::: "memory");\n    }\n    float a[4][8];\n#pragma unroll\n    for (int r = 0; r < 4; r++)\n#pragma unroll\n      for (int tk = 0; tk < 8; tk++) a[r][tk] = 0.f;\n#pragma unroll\n    for (int tk = 0; tk < 8; tk++) {\n#pragma unroll\n      for (int j = 0; j < 4; j++) {\n        const float4 xv = *reinterpret_cast<const float4*>(xs + tk * 512 + j * 128 + lane * 4);\n#pragma unroll\n        for (int r = 0; r < 4; r++) {\n          a[r][tk] = fmaf(w[r][j].x, xv.x, a[r][tk]);\n          a[r][tk] = fmaf(w[r][j].y, xv.y, a[r][tk]);\n          a[r][tk] = fmaf(w[r][j].z, xv.z, a[r][tk]);\n          a[r][tk] = fmaf(w[r][j].w, xv.w, a[r][tk]);\n        }\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < 4; r++)\n#pragma unroll\n      for (int tk = 0; tk < 8; tk++)\n#pragma unroll\n        for (int off = 16; off > 0; off >>= 1) a[r][tk] += __shfl_xor_sync(0xffffffffu, a[r][tk], off);\n    float val = 0.f;\n#pragma unroll\n    for (int r = 0; r < 4; r++)\n#pragma unroll\n      for (int tk = 0; tk < 8; tk++)\n        if (lane == r * 8 + tk) val = a[r][tk];\n    const int rr = lane >> 3, tk = lane & 7;\n    part[(size_t)(s * 8 + tk) * 256 + row0 + rr] = val;'
cxpoolrt8hd61ede_a_tail_src='__device__ __forceinline__ void cxpoolrt8hd61ede_a_ce2(unsigned& ka, int& ja, unsigned& kb, int& jb) {\n  const bool sw = (kb > ka) || (kb == ka && jb < ja);\n  const unsigned tk = ka;\n  const int tj = ja;\n  ka = sw ? kb : ka;\n  ja = sw ? jb : ja;\n  kb = sw ? tk : kb;\n  jb = sw ? tj : jb;\n}\ntemplate <int PL8F>\n__global__ void __launch_bounds__(256) cxpoolrt8hd61ede_a_tail(const bf16* Y, const uint4* __restrict__ PW,\n                                                             const float* part, const float* __restrict__ bias,\n                                                             const int* start, bf16* out, float* rw, int* rids,\n                                                             int* rlocal) {\n  pdl_trigger();\n  __shared__ float ssum[8];\n  __shared__ __align__(16) float sc_s[256];\n  __shared__ __align__(16) float bs_s[256];\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  uint4 wv[2];\n  wv[0] = ld_w(PW + tid);\n  wv[1] = ld_w(PW + tid + 256);\n  const float bv = bias[tid];\n  pdl_wait();\n  const uint4* yrow = reinterpret_cast<const uint4*>(Y + (size_t)t * 4096);\n  uint4 yv[2];\n  yv[0] = __ldcg(yrow + tid);\n  yv[1] = __ldcg(yrow + tid + 256);\n  float lg = 0.f;\n#pragma unroll\n  for (int s = 0; s < 16; s++) lg += __ldcg(part + (size_t)(s * 8 + t) * 256 + tid);\n  float xf[2][8];\n  float ss = 0.f;\n#pragma unroll\n  for (int j = 0; j < 2; j++) {\n    const uint32_t* u = reinterpret_cast<const uint32_t*>(&yv[j]);\n#pragma unroll\n    for (int m = 0; m < 4; m++) {\n      uint32_t uu = u[m];\n      __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&uu);\n      float2 f = __bfloat1622float2(h);\n      xf[j][2 * m] = f.x;\n      xf[j][2 * m + 1] = f.y;\n      ss = fmaf(f.x, f.x, ss);\n      ss = fmaf(f.y, f.y, ss);\n    }\n  }\n#pragma unroll\n  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);\n  if (lane == 0) ssum[warp] = ss;\n  const float sc = __fdividef(1.0f, 1.0f + __expf(-lg * 0.1767766952966369f));\n  sc_s[tid] = sc;\n  bs_s[tid] = sc + bv;\n  __syncthreads();\n  if ((PL8F & 4) != 0 && warp == 0) {\n    const int st = __ldcg(start);\n    unsigned kv[8];\n    int jv[8];\n    int ids[8];\n    {\n      const float4 b0 = *reinterpret_cast<const float4*>(bs_s + 8 * lane);\n      const float4 b1 = *reinterpret_cast<const float4*>(bs_s + 8 * lane + 4);\n      const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n      for (int j = 0; j < 8; j++) {\n        const unsigned u = __float_as_uint(bb[j]);\n        kv[j] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n        jv[j] = 8 * lane + j;\n      }\n    }\n    cxpoolrt8hd61ede_a_ce2(kv[0], jv[0], kv[1], jv[1]);\n    cxpoolrt8hd61ede_a_ce2(kv[2], jv[2], kv[3], jv[3]);\n    cxpoolrt8hd61ede_a_ce2(kv[4], jv[4], kv[5], jv[5]);\n    cxpoolrt8hd61ede_a_ce2(kv[6], jv[6], kv[7], jv[7]);\n    cxpoolrt8hd61ede_a_ce2(kv[0], jv[0], kv[2], jv[2]);\n    cxpoolrt8hd61ede_a_ce2(kv[1], jv[1], kv[3], jv[3]);\n    cxpoolrt8hd61ede_a_ce2(kv[4], jv[4], kv[6], jv[6]);\n    cxpoolrt8hd61ede_a_ce2(kv[5], jv[5], kv[7], jv[7]);\n    cxpoolrt8hd61ede_a_ce2(kv[1], jv[1], kv[2], jv[2]);\n    cxpoolrt8hd61ede_a_ce2(kv[5], jv[5], kv[6], jv[6]);\n    cxpoolrt8hd61ede_a_ce2(kv[0], jv[0], kv[4], jv[4]);\n    cxpoolrt8hd61ede_a_ce2(kv[1], jv[1], kv[5], jv[5]);\n    cxpoolrt8hd61ede_a_ce2(kv[2], jv[2], kv[6], jv[6]);\n    cxpoolrt8hd61ede_a_ce2(kv[3], jv[3], kv[7], jv[7]);\n    cxpoolrt8hd61ede_a_ce2(kv[2], jv[2], kv[4], jv[4]);\n    cxpoolrt8hd61ede_a_ce2(kv[3], jv[3], kv[5], jv[5]);\n    cxpoolrt8hd61ede_a_ce2(kv[1], jv[1], kv[2], jv[2]);\n    cxpoolrt8hd61ede_a_ce2(kv[3], jv[3], kv[4], jv[4]);\n    cxpoolrt8hd61ede_a_ce2(kv[5], jv[5], kv[6], jv[6]);\n    unsigned k0_[8];\n    int j0_[8];\n    #pragma unroll\n    for (int i = 0; i < 8; i++) { k0_[i] = kv[i]; j0_[i] = jv[i]; }\n    bool tie_ = false;\n    #pragma unroll\n    for (int k = 0; k < 8; k++) {\n      const unsigned best = __reduce_max_sync(0xffffffffu, kv[0]);\n      const bool win = kv[0] == best;\n      tie_ |= __popc(__ballot_sync(0xffffffffu, win)) > 1;\n      ids[k] = (int)__reduce_min_sync(0xffffffffu, win ? (unsigned)jv[0] : 0xffffu);\n    #pragma unroll\n      for (int i = 0; i < 7; i++) { kv[i] = win ? kv[i + 1] : kv[i]; jv[i] = win ? jv[i + 1] : jv[i]; }\n      kv[7] = win ? 0u : kv[7];\n    }\n    if (tie_) {\n    #pragma unroll\n    for (int k = 0; k < 8; k++) {\n      const unsigned best = __reduce_max_sync(0xffffffffu, k0_[0]);\n      const unsigned wid = __reduce_min_sync(0xffffffffu, k0_[0] == best ? (unsigned)j0_[0] : 0xffffu);\n      const bool win = (unsigned)j0_[0] == wid;\n    #pragma unroll\n      for (int i = 0; i < 7; i++) { k0_[i] = win ? k0_[i + 1] : k0_[i]; j0_[i] = win ? j0_[i + 1] : j0_[i]; }\n      k0_[7] = win ? 0u : k0_[7];\n      ids[k] = (int)wid;\n    }\n    }\n    float tot = 0.f;\n#pragma unroll\n    for (int k = 0; k < 8; k++) tot += sc_s[ids[k]];\n    int myid = ids[0];\n#pragma unroll\n    for (int k = 1; k < 8; k++) myid = lane == k ? ids[k] : myid;\n    if (lane < 8) {\n      rw[t * 8 + lane] = sc_s[myid] / (tot + 1e-15f);\n      rids[t * 8 + lane] = myid;\n      const int loc = (myid - st + 256) % 256;\n      rlocal[t * 8 + lane] = loc < 32 ? loc : -1;\n    }\n  }\n  float total = 0.f;\n#pragma unroll\n  for (int w = 0; w < 8; w++) total += ssum[w];\n  const float rstd = rsqrtf(total / 4096.0f + 1e-5f);\n  uint4* orow = reinterpret_cast<uint4*>(out + (size_t)t * 4096);\n#pragma unroll\n  for (int j = 0; j < 2; j++) {\n    const uint32_t* wu = reinterpret_cast<const uint32_t*>(&wv[j]);\n    uint4 o;\n    uint32_t* ou = reinterpret_cast<uint32_t*>(&o);\n#pragma unroll\n    for (int m = 0; m < 4; m++) {\n      uint32_t ww = wu[m];\n      float2 wf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&ww));\n      const float n0 = __bfloat162float(__float2bfloat16_rn(xf[j][2 * m] * rstd));\n      const float n1 = __bfloat162float(__float2bfloat16_rn(xf[j][2 * m + 1] * rstd));\n      __nv_bfloat162 rr = __floats2bfloat162_rn(n0 * wf.x, n1 * wf.y);\n      ou[m] = *reinterpret_cast<uint32_t*>(&rr);\n    }\n    orow[tid + j * 256] = o;\n  }\n  if ((PL8F & 4) == 0 && warp == 0) {\n    const int st = __ldcg(start);\n    float scv[8];\n    unsigned key[8];\n#pragma unroll\n    for (int i = 0; i < 8; i++) {\n      const int e = lane + 32 * i;\n      scv[i] = sc_s[e];\n      const unsigned u = __float_as_uint(bs_s[e]);\n      key[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n    }\n    float picked = 0.f, tot = 0.f;\n    int myid = 0;\n#pragma unroll\n    for (int k = 0; k < 8; k++) {\n      unsigned lmax = key[0];\n#pragma unroll\n      for (int i = 1; i < 8; i++) lmax = max(lmax, key[i]);\n      const unsigned best = __reduce_max_sync(0xffffffffu, lmax);\n      int lidx = 0x7fffffff;\n#pragma unroll\n      for (int i = 7; i >= 0; i--)\n        if (key[i] == best) lidx = lane + 32 * i;\n      const int bidx = (int)__reduce_min_sync(0xffffffffu, (unsigned)lidx);\n      float bsv = 0.f;\n#pragma unroll\n      for (int i = 0; i < 8; i++)\n        if (lane + 32 * i == bidx) { bsv = scv[i]; key[i] = 0u; }\n      bsv = __shfl_sync(0xffffffffu, bsv, bidx & 31);\n      tot += bsv;\n      if (lane == k) { picked = bsv; myid = bidx; }\n    }\n    if (lane < 8) {\n      rw[t * 8 + lane] = picked / (tot + 1e-15f);\n      rids[t * 8 + lane] = myid;\n      const int loc = (myid - st + 256) % 256;\n      rlocal[t * 8 + lane] = loc < 32 ? loc : -1;\n    }\n  }\n}\n\n'
cxpoolrt8hd61ede_a_cpp=r'''
void cxpoolrt8hd61ede_a_run(int64_t x, int64_t r, int64_t w, int64_t ex,
              int64_t router, int64_t pw, int64_t bias, int64_t start,
              int64_t part, int64_t y, int64_t out, int64_t rw,
              int64_t ids, int64_t loc, int64_t ne, int64_t b7,
              double v0, int64_t ldx, int64_t ldr, int64_t stream, int64_t flags);
'''
cxpoolrt8hd61ede_a_cuda=r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace cxpoolrt8hd61ede_a {
using bf16 = __nv_bfloat16;
constexpr int KDIM = 8192;

__device__ __forceinline__ uint4 ld_w(const uint4* p) {
uint4 r;
asm volatile(
"ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ float4 ld_w4f(const float* p) {
float4 r;
asm volatile(
"ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
:: "r"(s), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
asm volatile("cp.async.wait_all;" ::: "memory");
}
__device__ __noinline__ void pdl_wait() {
asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger() {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void bar_named(int id, int n) {
asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void cxpoolrt8hd61ede_a_mma(
float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cxpoolrt8hd61ede_a_dec(
uint32_t lo, uint32_t nb, uint32_t base,
uint32_t& p, uint32_t& q) {
uint32_t t = nb & 0x0f0f0f0fu;
uint32_t h = t + (t & 0x08080808u) * 15u + base;
p = __byte_perm(lo, h, 0x5140);
q = __byte_perm(lo, h, 0x7362);
}

template <int PL8F>
__global__ void __launch_bounds__(512, 1) cxpoolrt8hd61ede_a_fused(
const uint8_t* Wp, const bf16* X, int ldx,
const float* RW, const float* R, int ldr,
const int2* EX, int ne, uint32_t base, float v0,
bf16* Y, float* part) {
__shared__ float red[8][32][9];
__shared__ __align__(16) float xs[8 * 512];
__shared__ __align__(16) int2 exs[(PL8F & 1) ? 32 * 16 : 2];
__shared__ float exrem[(PL8F & 1) ? 8 : 1][32], exadd[(PL8F & 1) ? 8 : 1][32];
const int lane = threadIdx.x & 31;
const int warp = threadIdx.x >> 5;
const int b = blockIdx.x;

if (warp < 8) {
const int g = lane >> 2, t = lane & 3;
const uint8_t* wp =
Wp + (size_t)(b * 8 + warp) * 16 * 2 * 1536;
const bf16* xp = X + (size_t)g * ldx + warp * 1024 + 8 * t;

uint4 wb[2][2][3];
uint4 xb[2][2];
#pragma unroll
for (int i = 0; i < 2; ++i)
#pragma unroll
for (int tt = 0; tt < 2; ++tt)
#pragma unroll
for (int p = 0; p < 3; ++p)
wb[i][tt][p] = ld_w(reinterpret_cast<const uint4*>(
wp + (i * 2 + tt) * 1536 + p * 512 + lane * 16));

pdl_wait();
#pragma unroll
for (int i = 0; i < 2; ++i) {
xb[i][0] = __ldcg(reinterpret_cast<const uint4*>(xp + i * 64));
xb[i][1] = __ldcg(reinterpret_cast<const uint4*>(xp + i * 64 + 32));
}
pdl_trigger();

float acc[2][4] = {};
#pragma unroll
for (int c0 = 0; c0 < 16; c0 += 2) {
#pragma unroll
for (int i = 0; i < 2; ++i) {
const uint32_t* xr = reinterpret_cast<const uint32_t*>(&xb[i][0]);
#pragma unroll
for (int tt = 0; tt < 2; ++tt) {
const uint32_t* l0 =
reinterpret_cast<const uint32_t*>(&wb[i][tt][0]);
const uint32_t* l1 =
reinterpret_cast<const uint32_t*>(&wb[i][tt][1]);
const uint32_t* nb =
reinterpret_cast<const uint32_t*>(&wb[i][tt][2]);
#pragma unroll
for (int q = 0; q < 4; ++q) {
uint32_t a0, a1, a2, a3;
const int sh = (q >> 1) * 4;
cxpoolrt8hd61ede_a_dec(l0[q], nb[q & 1] >> sh, base, a0, a2);
cxpoolrt8hd61ede_a_dec(l1[q], nb[2 + (q & 1)] >> sh, base, a1, a3);
cxpoolrt8hd61ede_a_mma(acc[tt], a0, a1, a2, a3,
xr[2 * q], xr[2 * q + 1]);
}
}
const int cn = c0 + i + 2;
if (cn < 16) {
#pragma unroll
for (int tt = 0; tt < 2; ++tt)
#pragma unroll
for (int p = 0; p < 3; ++p)
wb[i][tt][p] = ld_w(reinterpret_cast<const uint4*>(
wp + (cn * 2 + tt) * 1536 + p * 512 + lane * 16));
xb[i][0] =
__ldcg(reinterpret_cast<const uint4*>(xp + cn * 64));
xb[i][1] =
__ldcg(reinterpret_cast<const uint4*>(xp + cn * 64 + 32));
}
}
}

#pragma unroll
for (int tt = 0; tt < 2; ++tt) {
red[warp][16 * tt + g][2 * t] = acc[tt][0];
red[warp][16 * tt + g][2 * t + 1] = acc[tt][1];
red[warp][16 * tt + g + 8][2 * t] = acc[tt][2];
red[warp][16 * tt + g + 8][2 * t + 1] = acc[tt][3];
}
bar_named(1, 256);

const int tid = threadIdx.x;
const int rr = tid & 31, tok = tid >> 5;
float sum = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) sum += red[w][rr][tok];

const int row = b * 32 + rr;
float rem = 0.f, add = 0.f;
if constexpr ((PL8F & 1) != 0) {
bar_named(3, 512);
rem = exrem[tok][rr];
add = exadd[tok][rr];
} else {
for (int e = 0; e < ne; ++e) {
int2 ent = __ldg(EX + (size_t)row * ne + e);
if (ent.x >= 0) {
float xv = __bfloat162float(
__ldcg(X + (size_t)tok * ldx + ent.x));
float wv = __uint_as_float((uint32_t)ent.y << 16);
rem = fmaf(v0, xv, rem);
add = fmaf(wv, xv, add);
}
}
}
Y[(size_t)tok * 4096 + row] =
__float2bfloat16_rn((sum - rem) + add);
} else {
const int rwp = warp - 8, tid = threadIdx.x - 256;
CXPOOLRT8Hd61ede_A_ROUTER_BODY
}
}

__device__ __forceinline__ void cxpoolrt8hd61ede_a_ce(unsigned& ka, int& ja, float& sa,
unsigned& kb, int& jb, float& sb) {
const bool sw = (kb > ka) || (kb == ka && jb < ja);
const unsigned tk = ka;
const int tj = ja;
const float ts = sa;
ka = sw ? kb : ka;
ja = sw ? jb : ja;
sa = sw ? sb : sa;
kb = sw ? tk : kb;
jb = sw ? tj : jb;
sb = sw ? ts : sb;
}

CXPOOLRT8Hd61ede_A_TAIL_SOURCE

}

void cxpoolrt8hd61ede_a_run(int64_t x, int64_t r, int64_t w, int64_t ex,
int64_t router, int64_t pw, int64_t bias, int64_t start,
int64_t part, int64_t y, int64_t out, int64_t rw,
int64_t ids, int64_t loc, int64_t ne, int64_t b7,
double v0, int64_t ldx, int64_t ldr, int64_t stream, int64_t flags) {
cudaLaunchAttribute attr{};
attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed = 1;
cudaLaunchConfig_t cfg{};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(512);
cfg.stream = reinterpret_cast<cudaStream_t>(stream);
cfg.attrs = &attr;
cfg.numAttrs = 1;
cudaLaunchKernelEx(
&cfg, (flags & 1) ? cxpoolrt8hd61ede_a::cxpoolrt8hd61ede_a_fused<1> : cxpoolrt8hd61ede_a::cxpoolrt8hd61ede_a_fused<0>,
reinterpret_cast<const uint8_t*>(w),
reinterpret_cast<const cxpoolrt8hd61ede_a::bf16*>(x), (int)ldx,
reinterpret_cast<const float*>(router),
reinterpret_cast<const float*>(r), (int)ldr,
reinterpret_cast<const int2*>(ex), (int)ne,
(uint32_t)b7 * 0x01010101u, (float)v0,
reinterpret_cast<cxpoolrt8hd61ede_a::bf16*>(y),
reinterpret_cast<float*>(part));

cfg.gridDim = dim3(8);
cfg.blockDim = dim3(256);
cudaLaunchKernelEx(
&cfg, (flags & 4) ? cxpoolrt8hd61ede_a::cxpoolrt8hd61ede_a_tail<4> : cxpoolrt8hd61ede_a::cxpoolrt8hd61ede_a_tail<0>,
reinterpret_cast<const cxpoolrt8hd61ede_a::bf16*>(y),
reinterpret_cast<const uint4*>(pw),
reinterpret_cast<const float*>(part),
reinterpret_cast<const float*>(bias),
reinterpret_cast<const int*>(start),
reinterpret_cast<cxpoolrt8hd61ede_a::bf16*>(out),
reinterpret_cast<float*>(rw),
reinterpret_cast<int*>(ids),
reinterpret_cast<int*>(loc));
}
'''
cxpoolrt8hd61ede_a_cuda=cxpoolrt8hd61ede_a_cuda.replace("CXPOOLRT8Hd61ede_A_ROUTER_BODY",cxpoolrt8hd61ede_a_router_body).replace("CXPOOLRT8Hd61ede_A_TAIL_SOURCE",cxpoolrt8hd61ede_a_tail_src)
cxpoolrt8hd61ede_a_ext=_pb_defer('cxpoolrt8hd61ede_a_ext',cxpoolrt8hd61ede_a_load_inline,name="cxpoolrt8hd61ede_a_poolrt8_x5b_rt3tl",cpp_sources=cxpoolrt8hd61ede_a_cpp,cuda_sources=cxpoolrt8hd61ede_a_cuda,functions=["cxpoolrt8hd61ede_a_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False,)
PL8X={'on':True,'topk':True}
def cand_prepare_poolrt8(weights,state):
 w=state["dense"]["pooler"]
 assert w.shape==(4096,8192)and w.dtype==torch.bfloat16
 g=w.contiguous().view(torch.int16).to(torch.int32)&65535
 h=(g>>8)&127
 y=torch.bincount(h.flatten().to(torch.int64),minlength=128)
 b=int(y.unfold(0,8,1).sum(1).argmax().item())
 e=(h>=b)&(h<b+8)
 j=torch.where(e,(h-b)|((g>>15)<<3),0).to(torch.uint8)
 m=torch.where(e,g&255,0).to(torch.uint8)
 m=m.view(128,2,2,8,8,16,2,4,8).permute(0,4,5,1,2,6,3,7,8)
 j=j.view(128,2,2,8,8,16,2,4,8).permute(0,4,5,1,2,6,3,7,8)
 z=m.permute(0,1,2,3,4,6,7,5,8).contiguous()
 z=z.view(128,8,16,2,2,32,16)
 q=j.select(5,0)|(j.select(5,1)<<4)
 q=q.contiguous().view(128,8,16,2,2,32,8)
 q=q.transpose(4,5).contiguous().view(128,8,16,2,1,32,16)
 t=torch.cat((z,q),dim=4).contiguous()
 exc=(~e).nonzero()
 c=torch.bincount(exc[:,0],minlength=4096)
 A=max(1,int(c.max().item()))
 a=torch.zeros((4096,A,2),device=w.device,dtype=torch.int32)
 a[:,:,0].fill_(-1)
 if exc.shape[0]:
  u=c.cumsum(0)-c
  x=torch.arange(exc.shape[0],device=w.device)-u[exc[:,0]]
  a[exc[:,0],x,0]=exc[:,1].to(torch.int32)
  a[exc[:,0],x,1]=g[exc[:,0],exc[:,1]]
 state["cxpoolrt8hd61ede_a_w"]=t
 state["cxpoolrt8hd61ede_a_ex"]=a.contiguous()
 state["cxpoolrt8hd61ede_a_ne"]=A
 state["cxpoolrt8hd61ede_a_base"]=b
 state["cxpoolrt8hd61ede_a_v0"]=torch.tensor([b<<8],dtype=torch.int16).view(torch.bfloat16).float().item()
 state["cxpoolrt8hd61ede_a_part"]=torch.empty((16,8,256),device=w.device,dtype=torch.float32)
def cand_run_poolrt8(ffn_input,router_input,local_start,state):
 x=ffn_input if ffn_input.stride(1)==1 else ffn_input.contiguous()
 r=router_input if router_input.stride(1)==1 else router_input.contiguous()
 y=torch.empty((8,4096),device=x.device,dtype=torch.bfloat16)
 out=torch.empty_like(y)
 c=torch.empty((8,8),device=x.device,dtype=torch.float32)
 b=torch.empty((8,8),device=x.device,dtype=torch.int32)
 a=torch.empty_like(b)
 cxpoolrt8hd61ede_a_ext.cxpoolrt8hd61ede_a_run(x.data_ptr(),r.data_ptr(),state["cxpoolrt8hd61ede_a_w"].data_ptr(),state["cxpoolrt8hd61ede_a_ex"].data_ptr(),state["router"].data_ptr(),state["pre_expert_w"].data_ptr(),state["router_bias"].data_ptr(),local_start.data_ptr(),state["cxpoolrt8hd61ede_a_part"].data_ptr(),y.data_ptr(),out.data_ptr(),c.data_ptr(),b.data_ptr(),a.data_ptr(),state["cxpoolrt8hd61ede_a_ne"],state["cxpoolrt8hd61ede_a_base"],state["cxpoolrt8hd61ede_a_v0"],x.stride(0),r.stride(0),torch.cuda.current_stream().cuda_stream,(1 if PL8X['on']else 0)|(4 if PL8X['topk']else 0),)
 return out,c,b,a
if('poolrt',8)in globals().get('_IID_BASE_ROUTES',{})and '_IID_BASE_PREPARED'in globals():
 def cand_prepare_poolrt8_chain(w,s,_b=_IID_BASE_ROUTES[('poolrt',8)][0],_c=cand_prepare_poolrt8):
  if('poolrt',8)not in _IID_BASE_PREPARED:
   _b(w,s)
  return _c(w,s)
 _IID_ROUTES[('poolrt',8)]=(cand_prepare_poolrt8_chain,cand_run_poolrt8)
else:
 _IID_ROUTES[('poolrt',8)]=(cand_prepare_poolrt8,cand_run_poolrt8)
RN_TRIGGER_ENTRY=True
DC_DISCARD={'on':1,'flags':51}
_DC_STASH={}
_dc_o_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _DC_STASH.clear()
 try:
  return _dc_o_kernel_fn(data,state)
 finally:
  _DC_STASH.clear()
_dc_o_attn_block=attn_block
def attn_block(qkv,data):
 if qkv.dim()==2 and qkv.shape[0]in(16,32):
  _DC_STASH['qkv']=qkv
 return _dc_o_attn_block(qkv,data)
_dc_o_s2g_boundary=_s2g_boundary
def _s2g_boundary(module,stream,branch,want_router,early=False):
 st=_IID_CUR[0]
 if st is not None and module is st.get('attn_boundary')and branch.dim()==2 and branch.shape[0]in(16,32):
  _DC_STASH['branch']=branch
 return _dc_o_s2g_boundary(module,stream,branch,want_router,early=early)
def _dc_rows(t,T):
 if t is None or t.dim()!=2 or t.shape[0]!=T or not t.is_contiguous():
  return 0,0
 a=t.shape[1]*t.element_size()
 if t.data_ptr()%128 or a%128:
  return 0,0
 return t.data_ptr(),a
def _dc_route_norm(lg,out,state,local_start,extra):
 T=out.shape[0]
 c=out.device
 assert out.dtype==torch.float32 and out.shape==(T,D_EXPERT)and out.is_contiguous()
 assert lg.dtype==torch.float32 and lg.shape==(T,N_EXPERTS)and lg.is_contiguous()
 assert local_start.dtype==torch.int32 and state["router_bias"].dtype==torch.float32
 assert state["pre_expert_w"].numel()==D_EXPERT and state["pre_expert_w"].is_contiguous()
 flags=int(DC_DISCARD.get('flags',0))
 h=1 if(flags&1)and out.data_ptr()%128==0 and lg.data_ptr()%128==0 else 0
 j=[]
 for i,e in enumerate(extra):
  p,m=_dc_rows(e,T)if(flags>>(i+1))&1 else(0,0)
  if p:
   h|=1<<(i+1)
  j+=[p,m]
 o=torch.empty((T,D_EXPERT),device=c,dtype=torch.bfloat16)
 a=torch.empty((T,8),device=c,dtype=torch.float32)
 g=torch.empty((T,8),device=c,dtype=torch.int32)
 b=torch.empty_like(g)
 q=_s2g_ext.s2g_route_norm_dc(out.data_ptr(),out.stride(0),lg.data_ptr(),lg.stride(0),1,0,state["pre_expert_w"].data_ptr(),o.data_ptr(),state["router_bias"].data_ptr(),local_start.data_ptr(),a.data_ptr(),g.data_ptr(),b.data_ptr(),T,S2G_PDL,h,*j,torch.cuda.current_stream().cuda_stream)
 if q!=0:
  raise RuntimeError("s2g_route_norm_dc: unsupported input")
 return o,a,g,b
def _dc_extra(ffn_input):
 return(ffn_input,_DC_STASH.get('branch'),_DC_STASH.get('qkv'))
def dc_run_f16(ffn_input,router_input,local_start,state):
 b=state.get('s3c_f16')
 if not DC_DISCARD.get('on')or b is None or ffn_input.shape[0]!=16:
  return s3c_run_f16(ffn_input,router_input,local_start,state)
 a=ffn_input.device
 out=torch.empty((16,4096),device=a,dtype=torch.float32)
 c=torch.empty((16,256),device=a,dtype=torch.float32)
 s3c_launch_f16(ffn_input,b,out,c)
 return _dc_route_norm(c,out,state,local_start,_dc_extra(ffn_input))
def dc_run_f32(ffn_input,router_input,local_start,state):
 b=state.get('s3c_f32')
 if not DC_DISCARD.get('on')or b is None or ffn_input.shape[0]!=32:
  return s3c_run_f32(ffn_input,router_input,local_start,state)
 a=ffn_input.device
 out=torch.empty((32,4096),device=a,dtype=torch.float32)
 c=torch.empty((32,256),device=a,dtype=torch.float32)
 s3c_launch_f32(ffn_input,b,out,c)
 return _dc_route_norm(c,out,state,local_start,_dc_extra(ffn_input))
assert _IID_ROUTES[('poolrt',16)][1]is s3c_run_f16 and _IID_ROUTES[('poolrt',32)][1]is s3c_run_f32
_IID_ROUTES[('poolrt',16)]=(_IID_ROUTES[('poolrt',16)][0],dc_run_f16)
_IID_ROUTES[('poolrt',32)]=(_IID_ROUTES[('poolrt',32)][0],dc_run_f32)
_dc_o2_attn_block=attn_block
def attn_block(qkv,data):
 o=_dc_o2_attn_block(qkv,data)
 if o.dim()==2 and o.shape[0]in(16,32):
  _DC_STASH['o']=o
 return o
def _dc_bnd1(module,stream,branch,f):
 module._ensure_cached_weights(torch.bfloat16)
 T=branch.shape[0]
 if(module._post_norm_is_input_scale or not module._use_residual_gate or S2G_BND_CFG(T)!=(8,128,1)or module._cc_alpha.numel()!=HIDDEN or module._cc_beta.numel()!=HIDDEN or not module._pre_norm.has_weight or module._cc_pre_weight.numel()!=HIDDEN or module._post_norm.has_weight or branch.dtype!=torch.bfloat16 or branch.shape[1]!=HIDDEN or stream.dtype!=torch.float32 or stream.shape!=branch.shape or not branch.is_contiguous()or not stream.is_contiguous()):
  return None
 b=1 if(f&16)and branch.data_ptr()%128==0 else 0
 c=[]
 for i,e in enumerate(('qkv','o')):
  p,g=_dc_rows(_DC_STASH.get(e),T)if f&32 else(0,0)
  if p:
   b|=2<<i
  c+=[p,T*g]
 out=torch.empty(branch.shape,device=branch.device,dtype=torch.bfloat16)
 a=torch.empty_like(stream)
 h=_s2g_ext.s2g_boundary_dc(branch.data_ptr(),stream.data_ptr(),out.data_ptr(),a.data_ptr(),module._cc_pre_weight.data_ptr(),module._cc_alpha.data_ptr(),module._cc_beta.data_ptr(),module._post_norm.eps,module._pre_norm.eps,T,S2G_PDL,b,*c,torch.cuda.current_stream().cuda_stream)
 if h!=0:
  raise RuntimeError("s2g_boundary_dc: unsupported config")
 return out,a,None
_dc_o2_s2g_boundary=_s2g_boundary
def _s2g_boundary(module,stream,branch,want_router,early=False):
 st=_IID_CUR[0]
 f=int(DC_DISCARD.get('flags',0))
 if(DC_DISCARD.get('on')and(f&48)and st is not None and module is st.get('attn_boundary')and early and not want_router and branch.dim()==2 and branch.shape[0]in(16,32)):
  _DC_STASH['branch']=branch
  r=_dc_bnd1(module,stream,branch,f)
  if r is not None:
   return r
 return _dc_o2_s2g_boundary(module,stream,branch,want_router,early=early)
SQD_ON=1
_SQD={}
def _sqd_ok(t):
 return(t is not None and torch.is_tensor(t)and t.is_cuda and t.dtype==torch.bfloat16 and t.is_contiguous()and t.data_ptr()%128==0 and(t.numel()*2)%128==0)
def _sqd_dead128(x):
 q=_SQD.pop('q128',None)
 b=_SQD.pop('ao128',None)
 a=x.shape[0]
 r=[]
 for t in((q[0],q[1])if q is not None else())+((b,)if b is not None else()):
  if _sqd_ok(t)and t.shape[0]==a:
   r+=[t.data_ptr(),t.numel()*2//128]
 r+=[0,0]*(3-len(r)//2)
 return r[:6]+[1 if(SQD_ON and any(r[1::2]))else 0]
if '_s2g_boundary'in globals():
 _sqd_o_s2g_boundary=_s2g_boundary
 def _s2g_boundary(module,stream,branch,want_router,early=False):
  r=_sqd_o_s2g_boundary(module,stream,branch,want_router,early=early)
  st=_IID_CUR[0]if '_IID_CUR'in globals()else None
  if branch.shape[0]==128 and st is not None and module is st['attn_boundary']:
   _SQD['ao128']=branch
  return r
_sqd_o_attn_block=attn_block
def attn_block(qkv,data):
 o=_sqd_o_attn_block(qkv,data)
 if qkv.shape[0]==128:
  _SQD['q128']=(qkv,o)
 return o
_sqd_o_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _SQD.clear()
 try:
  return _sqd_o_kernel_fn(data,state)
 finally:
  _SQD.clear()
UNPX={'pdl16':1,'pdl32':1}
unpx_N,unpx_K=8192,4096
unpx_EPR=8
unpx_EMAX=64
unpx_EVW=4
unpx_ROT=296
unpx_CUDA=r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define UNPX_K 4096
#define UNPX_N 8192
#define UNPX_EPR 8
#define UNPX_EMAX 64
#define UNPX_ROT 296

__device__ __forceinline__ void unpx_cpa(uint32_t dst,const void*src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
}
__device__ __forceinline__ void unpx_cpaz(uint32_t dst,const void*src,uint32_t n){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(n):"memory");
}
__device__ __forceinline__ void unpx_commit(){asm volatile("cp.async.commit_group;":::"memory");}
template<int N>__device__ __forceinline__ void unpx_waitg(){asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");}
__device__ __forceinline__ uint32_t unpx_prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0, %1, %2, %3;":"=r"(r):"r"(a),"r"(b),"r"(s));return r;
}
__device__ __forceinline__ uint4 unpx_lds(uint32_t a){
uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");
return v;
}
__device__ __forceinline__ void unpx_mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
:"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void unpx_dec(uint32_t l0,uint32_t l1,uint32_t nb,uint32_t E4,uint32_t*a){
const uint32_t hA=(nb&0x87878787u)|E4;
const uint32_t hB=(__funnelshift_r(nb,nb,4)&0x87878787u)|E4;
a[0]=unpx_prmt(l0,hA,0x5140);a[1]=unpx_prmt(l0,hA,0x7362);
a[2]=unpx_prmt(l1,hB,0x5140);a[3]=unpx_prmt(l1,hB,0x7362);
}

template<int NT>
__device__ __forceinline__ void unpx_fence_regs(uint4*lo,uint4*nb,uint4*xv){
#pragma unroll
for(int q=0;q<4;++q)asm volatile("":"+r"(lo[q].x),"+r"(lo[q].y),"+r"(lo[q].z),"+r"(lo[q].w));
#pragma unroll
for(int q=0;q<2;++q)asm volatile("":"+r"(nb[q].x),"+r"(nb[q].y),"+r"(nb[q].z),"+r"(nb[q].w));
#pragma unroll
for(int j=0;j<NT;++j)asm volatile("":"+r"(xv[j].x),"+r"(xv[j].y),"+r"(xv[j].z),"+r"(xv[j].w));
}
template<int N>__device__ __forceinline__ void unpx_waitn(int n){
if(n>=N)unpx_waitg<N>();else if constexpr(N>0)unpx_waitn<N-1>(n);
}
template<int NT,int D,int P>
__global__ void __launch_bounds__(256,1)unpx_k(const uint4*__restrict__ TM,const __nv_bfloat16*X,
const int*__restrict__ EG,float*OUT,int M,float osc,float v0,uint32_t E4){
constexpr int NCH=6+NT;
constexpr int SLOT=NCH*256*16;
constexpr int NS=16;
constexpr int T=NT*8;
constexpr int SST=128*8*6*32;
constexpr int NI=T*16/256;
constexpr int TS=T+8;
constexpr int SMR=(D+1)*(6+NT)*256*16,SMD=8*64*TS*4;
constexpr int XSOFF=SMR>SMD?SMR:SMD;
extern __shared__ __align__(128)uint8_t sm[];
asm volatile("griddepcontrol.launch_dependents;":::"memory");
const int tid=threadIdx.x,w=tid>>5,lane=tid&31,g=lane>>2,t4=lane&3,row=tid&63;
const int c=blockIdx.x;
float*red=reinterpret_cast<float*>(sm);
const uint32_t sbase=(uint32_t)__cvta_generic_to_shared(sm)+tid*16;
const uint4*tmw=TM+lane;
const int cw=c*8+w;
uint32_t er[UNPX_EPR];
#pragma unroll
for(int q=0;q<UNPX_EPR/4;++q){
const uint4 v=__ldg(reinterpret_cast<const uint4*>(EG)+(c*64+row)*(UNPX_EPR/4)+q);
er[4*q]=v.x;er[4*q+1]=v.y;er[4*q+2]=v.z;er[4*q+3]=v.w;
}
const int ecm=__ldg(EG+128*64*UNPX_EPR+c);
uint32_t ev0,ev1,ev2,ev3;
{
const uint4 v=__ldg(reinterpret_cast<const uint4*>(EG+128*64*UNPX_EPR+128)+(c*8+w)*4+t4);
ev0=v.x;ev1=v.y;ev2=v.z;ev3=v.w;
}
unsigned short*xs=reinterpret_cast<unsigned short*>(sm+XSOFF);
if(tid<T)xs[(UNPX_EMAX-1)*T+tid]=0;
#pragma unroll
for(int s=0;s<P;++s)
#pragma unroll
for(int q=0;q<6;++q)unpx_cpa(sbase+s*SLOT+q*4096,tmw+(size_t)s*SST+((cw+s*UNPX_ROT)&1023)*192+q*32);
unpx_commit();
asm volatile("griddepcontrol.wait;":::"memory");
const __nv_bfloat16*xr[NT];
uint32_t xn[NT];
#pragma unroll
for(int j=0;j<NT;++j){
const int tok=8*j+g;
xr[j]=X+(size_t)(tok<M?tok:0)*UNPX_K+512*w+8*t4;
xn[j]=tok<M?16u:0u;
}
#pragma unroll
for(int s=0;s<P;++s)
#pragma unroll
for(int j=0;j<NT;++j)unpx_cpaz(sbase+s*SLOT+(6+j)*4096,xr[j]+32*s,xn[j]);
unpx_commit();
#pragma unroll
for(int s=P;s<=D;++s){
#pragma unroll
for(int q=0;q<6;++q)unpx_cpa(sbase+s*SLOT+q*4096,tmw+(size_t)s*SST+((cw+s*UNPX_ROT)&1023)*192+q*32);
#pragma unroll
for(int j=0;j<NT;++j)unpx_cpaz(sbase+s*SLOT+(6+j)*4096,xr[j]+32*s,xn[j]);
unpx_commit();
}
float acc[4][NT][4];
#pragma unroll
for(int r=0;r<4;++r)
#pragma unroll
for(int j=0;j<NT;++j)
#pragma unroll
for(int i=0;i<4;++i)acc[r][j][i]=0.f;
#pragma unroll 1
for(int s=0;s<NS;++s){
if(P>1&&s<P)unpx_waitn<D>(D+1-P+s);
else unpx_waitg<D>();
const uint32_t b=sbase+(s%(D+1))*SLOT;
uint4 lo[4],nb[2],xv[NT];
#pragma unroll
for(int q=0;q<4;++q)lo[q]=unpx_lds(b+q*4096);
#pragma unroll
for(int q=0;q<2;++q)nb[q]=unpx_lds(b+(4+q)*4096);
#pragma unroll
for(int j=0;j<NT;++j)xv[j]=unpx_lds(b+(6+j)*4096);
unpx_fence_regs<NT>(lo,nb,xv);
if(s+D+1<NS){
#pragma unroll
for(int q=0;q<6;++q)unpx_cpa(b+q*4096,tmw+(size_t)(s+D+1)*SST+((cw+(s+D+1)*UNPX_ROT)&1023)*192+q*32);
#pragma unroll
for(int j=0;j<NT;++j)unpx_cpaz(b+(6+j)*4096,xr[j]+32*(s+D+1),xn[j]);
}
unpx_commit();
uint32_t a0[4][4],a1[4][4];
#pragma unroll
for(int r=0;r<4;++r){
const uint32_t n0=(r&1)?nb[r>>1].z:nb[r>>1].x,n1=(r&1)?nb[r>>1].w:nb[r>>1].y;
unpx_dec(lo[r].x,lo[r].y,n0,E4,a0[r]);
unpx_dec(lo[r].z,lo[r].w,n1,E4,a1[r]);
}
#pragma unroll
for(int r=0;r<4;++r)
#pragma unroll
for(int j=0;j<NT;++j)unpx_mma(acc[r][j],a0[r][0],a0[r][1],a0[r][2],a0[r][3],xv[j].x,xv[j].y);
#pragma unroll
for(int r=0;r<4;++r)
#pragma unroll
for(int j=0;j<NT;++j)unpx_mma(acc[r][j],a1[r][0],a1[r][1],a1[r][2],a1[r][3],xv[j].z,xv[j].w);
while((ev0&0x8000u)&&((ev0>>9)&15u)==(uint32_t)s){
const uint32_t cb=(ev0>>6)&7u,e=ev0&63u;
#pragma unroll
for(int j=0;j<NT;++j){
const uint32_t wd=(cb&4)?((cb&2)?xv[j].w:xv[j].z):((cb&2)?xv[j].y:xv[j].x);
xs[e*T+8*j+g]=(unsigned short)(wd>>((cb&1)*16));
}
ev0=(ev0>>16)|(ev1<<16);ev1=(ev1>>16)|(ev2<<16);ev2=(ev2>>16)|(ev3<<16);ev3>>=16;
}
}
unpx_waitg<0>();
__syncthreads();
#pragma unroll
for(int r=0;r<4;++r)
#pragma unroll
for(int j=0;j<NT;++j)
#pragma unroll
for(int hh=0;hh<2;++hh){
const int rw=16*r+8*hh+g;
*reinterpret_cast<float2*>(red+(w*64+rw)*TS+((8*j+2*t4)^(g&4)))=
make_float2(acc[r][j][2*hh],acc[r][j][2*hh+1]);
}
__syncthreads();
#pragma unroll
for(int u=0;u<NI;++u){
const int t0=4*((tid>>6)+4*u);
float o[4];
{
const float4 q0=*reinterpret_cast<const float4*>(red+row*TS+(t0^(row&4)));
o[0]=q0.x;o[1]=q0.y;o[2]=q0.z;o[3]=q0.w;
}
#pragma unroll
for(int ww=1;ww<8;++ww){
const float4 q=*reinterpret_cast<const float4*>(red+(ww*64+row)*TS+(t0^(row&4)));
o[0]+=q.x;o[1]+=q.y;o[2]+=q.z;o[3]+=q.w;
}
#pragma unroll
for(int i=0;i<UNPX_EPR;++i)
if(i<ecm){
const float wv=__uint_as_float(((er[i]>>14)&0xFFFFu)<<16);
const uint2 xw=*reinterpret_cast<const uint2*>(xs+(er[i]&63)*T+t0);
const uint32_t xa[4]={xw.x<<16,xw.x&0xFFFF0000u,xw.y<<16,xw.y&0xFFFF0000u};
#pragma unroll
for(int q=0;q<4;++q){
const float xv=__uint_as_float(xa[q]);
o[q]=fmaf(wv,xv,fmaf(-v0,xv,o[q]));
}
}
#pragma unroll
for(int q=0;q<4;++q)
if(t0+q<M)OUT[(size_t)(t0+q)*UNPX_N+c*64+row]=o[q]*osc;
}
}

template<int NT,int D,int P>
static void unpx_launch_t(int64_t tm,int64_t x,int64_t eg,int64_t out,int M,float osc,float v0,uint32_t E4,
int pdl,int64_t stream){
constexpr int SMR=(D+1)*(6+NT)*256*16,SMD=8*64*(NT*8+8)*4;
constexpr int SM=(SMR>SMD?SMR:SMD)+UNPX_EMAX*NT*8*2;
static bool init=false;
if(!init){
cudaFuncSetAttribute(unpx_k<NT,D,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,SM);
cudaFuncSetAttribute(unpx_k<NT,D,P>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(128);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=SM;cfg.stream=(cudaStream_t)stream;
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=pdl?1:0;
cudaLaunchKernelEx(&cfg,unpx_k<NT,D,P>,(const uint4*)tm,(const __nv_bfloat16*)x,(const int*)eg,(float*)out,M,
osc,v0,E4);
}
void unpx_launch(int64_t nt,int64_t tm,int64_t x,int64_t eg,int64_t out,int64_t M,double osc,double v0,
int64_t E4,int64_t pdl,int64_t stream){
const int m=(int)M;
const float o=(float)osc,z=(float)v0;
const uint32_t e=(uint32_t)E4;
if(nt==2){
if(pdl)unpx_launch_t<2,UNPX_DP16,UNPX_PW16>(tm,x,eg,out,m,o,z,e,1,stream);
else unpx_launch_t<2,UNPX_D16,1>(tm,x,eg,out,m,o,z,e,0,stream);
}else{
if(pdl)unpx_launch_t<4,UNPX_DP32,UNPX_PW32>(tm,x,eg,out,m,o,z,e,1,stream);
else unpx_launch_t<4,UNPX_D32,1>(tm,x,eg,out,m,o,z,e,0,stream);
}
}
"""
unpx_CPP=r"""
#include <stdint.h>
void unpx_launch(int64_t nt,int64_t tm,int64_t x,int64_t eg,int64_t out,int64_t M,double osc,double v0,
int64_t E4,int64_t pdl,int64_t stream);
"""
unpx_EXT=_pb_defer('unpx_EXT',load_inline,name='unpx_rd_v24_3_5_6_2_3_3',cpp_sources=unpx_CPP,cuda_sources=unpx_CUDA,functions=['unpx_launch'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','-DUNPX_D16=3','-DUNPX_DP16=5','-DUNPX_D32=2','-DUNPX_DP32=3','-DUNPX_PW16=6','-DUNPX_PW32=3'],verbose=False)
def unpx_ext():
 return unpx_EXT
def unpx_split(w):
 b=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 j=(b>>8)&0x7F
 g=torch.bincount(j.flatten(),minlength=128)
 base7=int(g.unfold(0,8,1).sum(1).argmax())
 c=j-base7
 a=(c>=0)&(c<=7)
 lo=torch.where(a,b&0xFF,torch.zeros_like(b))
 e=torch.where(a,c|(((b>>15)&1)<<3),torch.zeros_like(b))
 return lo,e,a,base7
def unpx_pack(lo,code):
 L=lo.view(128,4,2,8,8,16,4,2,2,2)
 j=L.permute(0,4,5,1,3,6,7,8,2,9).reshape(128,8,16,4,32,16)
 h=code.view(128,2,2,2,8,8,16,4,2,2,2)
 Q=h.permute(0,5,6,1,4,7,2,8,3,10,9).reshape(128,8,16,2,32,4,4,2)
 c,e=Q[...,0],Q[...,1]
 q,u,t,x=c&7,c>>3,e&7,e>>3
 g=torch.roll(x,1,dims=-1)
 m=(q|(g<<3)|(t<<4)|(u<<7)).reshape(128,8,16,2,32,16)
 a=torch.cat([j,m],3).to(torch.uint8).permute(2,0,1,3,4,5).reshape(16,1024,6*32*16)
 TM=torch.empty_like(a)
 b=(torch.arange(1024,device=lo.device)[None,:]+torch.arange(16,device=lo.device)[:,None]*unpx_ROT)%1024
 TM.scatter_(1,b[:,:,None].expand_as(a),a)
 TM=TM.reshape(-1).contiguous()
 return TM
def unpx_unpack(TM):
 b=TM.view(16,1024,6*32*16)
 e=(torch.arange(1024,device=TM.device)[None,:]+torch.arange(16,device=TM.device)[:,None]*unpx_ROT)%1024
 b=torch.gather(b,1,e[:,:,None].expand_as(b))
 h=b.view(16,128,8,6,32,16).permute(1,2,0,3,4,5).to(torch.int32)
 j=h[:,:,:,:4].reshape(128,8,16,4,8,4,2,2,2,2)
 lo=j.permute(0,3,8,4,1,2,5,6,7,9).reshape(unpx_N,unpx_K)
 a=h[:,:,:,4:].reshape(128,8,16,2,32,4,4)
 m,g,q,t=a&7,(a>>3)&1,(a>>4)&7,(a>>7)&1
 u=torch.roll(g,-1,dims=-1)
 Q=torch.stack([m|(t<<3),q|(u<<3)],-1)
 Q=Q.view(128,8,16,2,8,4,2,2,2,2,2)
 c=Q.permute(0,3,6,8,4,1,2,5,7,10,9).reshape(unpx_N,unpx_K)
 return lo,c
def unpx_build(w):
 w=w.contiguous()
 n,k=w.shape
 if(n,k)!=(unpx_N,unpx_K)or w.dtype!=torch.bfloat16:
  raise RuntimeError('unpx: shape/dtype not supported')
 m=w.device
 lo,e,D,base7=unpx_split(w)
 E=min(120,max(8,8*int(round(base7/8.0))))
 sc=4.0**(E-base7)
 osc=4.0**(base7-E)
 v0=torch.tensor([E<<8],dtype=torch.int16).view(torch.bfloat16).float().item()
 TM=unpx_pack(lo,e)
 P,B=unpx_unpack(TM)
 if not(torch.equal(P,lo)and torch.equal(B,e)):
  raise RuntimeError('unpx: pack/unpack mismatch')
 del P,B
 I=((e>>3)<<15)|((base7+(e&7))<<8)|lo
 exc=(~D).nonzero()
 excw=w[exc[:,0],exc[:,1]]
 R=torch.where(D,I,(w.view(torch.int16).to(torch.int32)&0xFFFF))
 if not torch.equal(R,w.view(torch.int16).to(torch.int32)&0xFFFF):
  raise RuntimeError('unpx: lossless reconstruction failed')
 del I,R,lo,e
 g=excw.float()*sc
 if len(exc)and not(torch.isfinite(g).all()and(g.to(torch.bfloat16).float()==g).all()and(g*osc==excw.float()).all()):
  raise RuntimeError('unpx: exception weights not exact after rescale')
 x=exc[:,0]
 C=x//64
 V=x%64
 c=torch.argsort(x*unpx_K+exc[:,1])
 C,V,U,g=C[c],V[c],exc[:,1][c],g[c]
 t=C*64+V
 j=torch.bincount(t,minlength=128*64)
 if len(exc)and int(j.max())>unpx_EPR:
  raise RuntimeError('unpx: more than %d exceptions in one row'%unpx_EPR)
 Z=torch.cumsum(j,0)-j
 M=torch.arange(len(exc),device=m)-Z[t]
 O=g.to(torch.bfloat16).view(torch.int16).to(torch.int64)&0xFFFF
 A,W=torch.unique(C*unpx_K+U,return_inverse=True)
 z,b=A//unpx_K,A%unpx_K
 y=torch.bincount(z,minlength=128)
 if len(exc)and int(y.max())>unpx_EMAX-1:
  raise RuntimeError('unpx: too many exception columns in one CTA')
 G=torch.arange(len(A),device=m)-(torch.cumsum(y,0)-y)[z]
 h=torch.zeros(128*64*unpx_EPR+128+128*32*unpx_EVW,dtype=torch.int64,device=m)
 h[:128*64*unpx_EPR]=unpx_EMAX-1
 h[t*unpx_EPR+M]=(1<<30)|(O<<14)|G[W]
 h[128*64*unpx_EPR:128*64*unpx_EPR+128]=j.view(128,64).max(1).values
 a=(z*8+b//512)*4+(b%32)//8
 J=(1<<15)|(((b%512)//32)<<9)|((b%8)<<6)|G
 Y=torch.argsort(a*4096+(b%512)//32*8+b%8)
 a,J=a[Y],J[Y]
 u=torch.bincount(a,minlength=128*32)
 if len(exc)and int(u.max())>2*unpx_EVW:
  raise RuntimeError('unpx: too many exception columns for one lane')
 L=torch.arange(len(a),device=m)-(torch.cumsum(u,0)-u)[a]
 q=torch.zeros(128*32*unpx_EVW*2,dtype=torch.int64,device=m)
 q[a*2*unpx_EVW+L]=J
 q=q.view(-1,2)
 h[128*64*unpx_EPR+128:]=q[:,0]|(q[:,1]<<16)
 h=torch.where(h>=2**31,h-2**32,h).to(torch.int32).contiguous()
 return dict(TM=TM,EG=h,osc=float(osc),v0=float(v0),E4=E*0x01010101,base7=base7,E=E,nexc=int(len(exc)),exc_cols=exc[:,1].contiguous())
def unpx_run(x,st,nt,pdl=False):
 m=x.shape[0]
 if not(x.dtype==torch.bfloat16 and x.dim()==2 and x.shape[1]==unpx_K and 1<=m<=8*nt):
  raise RuntimeError('unpx: bad x')
 x=x.contiguous()
 out=torch.empty((m,unpx_N),device=x.device,dtype=torch.float32)
 unpx_ext().unpx_launch(nt,st['TM'].data_ptr(),x.data_ptr(),st['EG'].data_ptr(),out.data_ptr(),m,st['osc'],st['v0'],st['E4'],1 if pdl else 0,torch.cuda.current_stream().cuda_stream)
 return out
def unpx_check(st,w,nt,ms,pdl):
 a=w.device
 E=w.float()
 g=torch.Generator(device=a)
 g.manual_seed(4321)
 T=8*nt
 q=torch.unique(st['exc_cols'])
 h=torch.cat([q,torch.randperm(unpx_K,generator=g,device=a)[:2*T]])
 t=torch.zeros((),dtype=torch.bool,device=a)
 for C in range(0,h.numel(),T):
  y=h[C:C+T]
  m=y.numel()
  x=torch.zeros(m,unpx_K,device=a,dtype=torch.bfloat16)
  A=(2.0**(torch.arange(m,device=a)%7-3)).to(torch.bfloat16)
  x[torch.arange(m,device=a),y]=A
  o=unpx_run(x,st,nt,pdl)
  t|=(o!=E[:,y].T*A.float()[:,None]).any()
 if bool(t):
  return False
 for m in ms:
  for j in range(3):
   x=torch.randn(m,unpx_K,generator=g,device=a)
   if j==1:
    x[:,::97]*=40.0
    x[min(3,m-1)]*=100.0
   x=x.to(torch.bfloat16)
   if j==2:
    b=m//2
    x[:b]=0
    c=torch.arange(b,device=a)
    x[c,q[c%max(1,q.numel())]if q.numel()else c*37]=(2.0**(c%7-3)).to(torch.bfloat16)
   B=x.double()@w.double().T
   z=x.double().abs()@w.double().abs().T
   for _ in range(2):
    o=unpx_run(x,st,nt,pdl)
    torch.cuda.synchronize()
    if o.shape!=(m,unpx_N)or not torch.isfinite(o).all():
     return False
    if float(((o.double()-B).abs()/z.clamp_min(1e-300)).max())>2.0**-18:
     return False
 return True
def unpx_prepare(w,nt):
 st=unpx_build(w)
 T=8*nt
 ms=(T,T//2+1,T-1)if nt==4 else(T,9,T-1)
 for pdl in(False,True):
  if not unpx_check(st,w,nt,ms,pdl):
   raise RuntimeError('unpx: self-check failed')
  for m in range(1,T+1):
   unpx_run(torch.zeros((m,unpx_K),device=w.device,dtype=torch.bfloat16),st,nt,pdl)
 torch.cuda.synchronize()
 return st
def cand_prepare_unpooler16(w):
 return unpx_prepare(w,2)
def cand_prepare_unpooler32(w):
 return unpx_prepare(w,4)
def unpx_route_prep16(w):
 return cand_prepare_unpooler16(w)
def unpx_route_run16(x,st):
 return s2b_cvt(unpx_run(x,st,2,UNPX['pdl16']))
def unpx_route_prep32(w):
 return cand_prepare_unpooler32(w)
def unpx_route_run32(x,st):
 return s2b_cvt(unpx_run(x,st,4,UNPX['pdl32']))
assert not any(r[1]=='unpooler'and r[0]==16 for r in S2B_ROUTES),'unpx: incumbent route left'
S2B_ROUTES=S2B_ROUTES+((16,'unpooler',unpx_route_prep16,unpx_route_run16),)
assert not any(r[1]=='unpooler'and r[0]==32 for r in S2B_ROUTES),'unpx: incumbent route left'
S2B_ROUTES=S2B_ROUTES+((32,'unpooler',unpx_route_prep32,unpx_route_run32),)
IID_OPT_SMALL['T16_trigger_at']='start'
IID_OPT_SMALL['T32_trigger_at']='start'
import torch as cxo1h9d9f0d_b_torch
from torch.utils.cpp_extension import load_inline as cxo1h9d9f0d_b_load_inline
cxo1h9d9f0d_b_ext=None
cxo1h9d9f0d_b_cpp=r"""
#include <torch/extension.h>
void cxo1h9d9f0d_b_run(torch::Tensor x,torch::Tensor lo,torch::Tensor nb,
torch::Tensor meta,torch::Tensor patches,torch::Tensor y,
int64_t base7);
"""
cxo1h9d9f0d_b_cuda=r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ uint2 cxo1h9d9f0d_b_ld2(const uint2*p){
uint2 v;
asm volatile(
"ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
:"=r"(v.x),"=r"(v.y):"l"(p):"memory");
return v;
}

__device__ __forceinline__ uint32_t cxo1h9d9f0d_b_ld1(const uint32_t*p){
uint32_t v;
asm volatile(
"ld.global.nc.L1::no_allocate.u32 %0, [%1];"
:"=r"(v):"l"(p):"memory");
return v;
}

__device__ __forceinline__ uint4 cxo1h9d9f0d_b_ld4(const uint4*p){
uint4 v;
asm volatile(
"ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
:"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
:"l"(p):"memory");
return v;
}

__device__ __forceinline__ uint4 cxo1h9d9f0d_b_decode(
uint2 lo,uint32_t nb,uint32_t base4){
const uint32_t t0=nb&0x0f0f0f0fu;
const uint32_t t1=(nb>>4)&0x0f0f0f0fu;
const uint32_t h0=(t0&0x08080808u)*15u+t0+base4;
const uint32_t h1=(t1&0x08080808u)*15u+t1+base4;
return make_uint4(
__byte_perm(lo.x,h0,0x5140),
__byte_perm(lo.x,h0,0x7362),
__byte_perm(lo.y,h1,0x5140),
__byte_perm(lo.y,h1,0x7362));
}

__device__ __forceinline__ uint4 cxo1h9d9f0d_b_fragment(
const uint2*lo,const uint32_t*nb,const uint2*meta,
const uint4*patches,int group,int lane,uint32_t base4){
const int cxo1h9d9f0d_index=group*32+lane;
const uint2 cxo1h9d9f0d_lv=cxo1h9d9f0d_b_ld2(lo+cxo1h9d9f0d_index);
const uint32_t cxo1h9d9f0d_nv=cxo1h9d9f0d_b_ld1(nb+cxo1h9d9f0d_index);
const uint2 cxo1h9d9f0d_mv=cxo1h9d9f0d_b_ld2(meta+group);
uint4 cxo1h9d9f0d_a=cxo1h9d9f0d_b_decode(cxo1h9d9f0d_lv,cxo1h9d9f0d_nv,base4);

if((cxo1h9d9f0d_mv.x>>lane)&1u){
const uint32_t cxo1h9d9f0d_lower=(1u<<lane)-1u;
const uint32_t cxo1h9d9f0d_offset=cxo1h9d9f0d_mv.y+__popc(cxo1h9d9f0d_mv.x&cxo1h9d9f0d_lower);
cxo1h9d9f0d_a=cxo1h9d9f0d_b_ld4(patches+cxo1h9d9f0d_offset);
}
return cxo1h9d9f0d_a;
}

__device__ __noinline__ void cxo1h9d9f0d_b_wait(){
asm volatile("griddepcontrol.wait;":::"memory");
}

__device__ __forceinline__ void cxo1h9d9f0d_b_trigger(){
asm volatile("griddepcontrol.launch_dependents;":::"memory");
}

__device__ __forceinline__ float cxo1h9d9f0d_b_value(uint32_t word,int half){
return __uint_as_float((word>>(half*16))<<16);
}

__global__ __launch_bounds__(128)void cxo1h9d9f0d_b_o_kernel(
const __nv_bfloat16*x,
const uint2*lo,const uint32_t*nb,
const uint2*meta,const uint4*patches,
__nv_bfloat16*y,uint32_t base4){
const int lane=threadIdx.x&31;
const int warp=threadIdx.x>>5;
const int row0=(int)blockIdx.x*16+warp*4;

uint4 cxo1h9d9f0d_a[4][4];
#pragma unroll
for(int f=0;f<4;++f){
#pragma unroll
for(int j=0;j<4;++j){
const int cxo1h9d9f0d_group=(row0+f)*4+j;
cxo1h9d9f0d_a[f][j]=
cxo1h9d9f0d_b_fragment(lo,nb,meta,patches,cxo1h9d9f0d_group,lane,base4);
}
}

cxo1h9d9f0d_b_wait();

uint4 cxo1h9d9f0d_x[4];
#pragma unroll
for(int j=0;j<4;++j){
const __nv_bfloat16*cxo1h9d9f0d_xp=x+j*256+lane*8;
cxo1h9d9f0d_x[j]=__ldcg(reinterpret_cast<const uint4*>(cxo1h9d9f0d_xp));
}
cxo1h9d9f0d_b_trigger();

float cxo1h9d9f0d_acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int j=0;j<4;++j){
const uint32_t*cxo1h9d9f0d_xwords=
reinterpret_cast<const uint32_t*>(&cxo1h9d9f0d_x[j]);
#pragma unroll
for(int e=0;e<8;++e){
const float cxo1h9d9f0d_xv=cxo1h9d9f0d_b_value(cxo1h9d9f0d_xwords[e>>1],e&1);
#pragma unroll
for(int f=0;f<4;++f){
const uint32_t*cxo1h9d9f0d_wwords=
reinterpret_cast<const uint32_t*>(&cxo1h9d9f0d_a[f][j]);
const float cxo1h9d9f0d_wv=
cxo1h9d9f0d_b_value(cxo1h9d9f0d_wwords[e>>1],e&1);
cxo1h9d9f0d_acc[f]=fmaf(cxo1h9d9f0d_wv,cxo1h9d9f0d_xv,cxo1h9d9f0d_acc[f]);
}
}
}

#pragma unroll
for(int delta=16;delta>0;delta>>=1){
#pragma unroll
for(int f=0;f<4;++f){
cxo1h9d9f0d_acc[f]+=__shfl_xor_sync(0xffffffffu,cxo1h9d9f0d_acc[f],delta);
}
}

float cxo1h9d9f0d_result=cxo1h9d9f0d_acc[3];
if(lane==0)cxo1h9d9f0d_result=cxo1h9d9f0d_acc[0];
if(lane==1)cxo1h9d9f0d_result=cxo1h9d9f0d_acc[1];
if(lane==2)cxo1h9d9f0d_result=cxo1h9d9f0d_acc[2];
if(lane<4){
y[row0+lane]=__float2bfloat16_rn(cxo1h9d9f0d_result);
}
}

void cxo1h9d9f0d_b_run(torch::Tensor x,torch::Tensor lo,torch::Tensor nb,
torch::Tensor meta,torch::Tensor patches,torch::Tensor y,
int64_t base7){
TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
x.size(0) == 1 && x.size(1) == 1024 && x.is_contiguous());
TORCH_CHECK(y.scalar_type() == torch::kBFloat16 &&
y.size(0) == 1 && y.size(1) == 8192 && y.is_contiguous());

cudaLaunchConfig_t cfg{};
cfg.gridDim=dim3(512);
cfg.blockDim=dim3(128);
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr{};
attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed=1;
cfg.attrs=&attr;
cfg.numAttrs=1;

const uint32_t cxo1h9d9f0d_base4=(uint32_t)base7*0x01010101u;
const cudaError_t err=cudaLaunchKernelEx(
&cfg,cxo1h9d9f0d_b_o_kernel,
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<const uint2*>(lo.data_ptr()),
reinterpret_cast<const uint32_t*>(nb.data_ptr()),
reinterpret_cast<const uint2*>(meta.data_ptr()),
reinterpret_cast<const uint4*>(patches.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),cxo1h9d9f0d_base4);
TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
"""
def cxo1h9d9f0d_b_pack_from_o1(cxo1h9d9f0d_b_st):
 I=cxo1h9d9f0d_b_st["n"]
 G=cxo1h9d9f0d_b_st["k"]
 U=cxo1h9d9f0d_b_st["emax"]
 e=cxo1h9d9f0d_b_st["base7"]
 if I!=8192 or G!=1024:
  raise RuntimeError("cxo1h9d9f0d_b expected the T=1 o1 weight shape")
 J=cxo1h9d9f0d_b_st["wq"].view(512,4,4,1536)
 Z=J[...,:1024].reshape(512,4,4,32,32).to(cxo1h9d9f0d_b_torch.int32)
 B=J[...,1024:].reshape(512,4,4,32,4,1,4).to(cxo1h9d9f0d_b_torch.int32)
 z=cxo1h9d9f0d_b_torch.cat((B&15,B>>4),dim=5).reshape(512,4,4,32,32)
 M=(((z&8)<<12)|((e+(z&7))<<8)|Z)
 q=(M.view(512,4,4,8,4,2,2,8).permute(0,5,3,1,2,6,4,7).reshape(I,G).clone())
 h=cxo1h9d9f0d_b_st["exc"].view(512,U,2)
 g=h[...,0]>>16
 c=g<16
 O=cxo1h9d9f0d_b_torch.arange(512,device=q.device,dtype=cxo1h9d9f0d_b_torch.int64).view(512,1).expand_as(g)
 ab=O[c]*16+g[c]
 X=(h[...,0]&0xffff)[c]
 ac=h[...,1][c]&0xffff
 q[ab,X]=ac
 Y=q.to(cxo1h9d9f0d_b_torch.int16).contiguous()
 R=Y.view(cxo1h9d9f0d_b_torch.bfloat16)
 D=R.view(cxo1h9d9f0d_b_torch.int32).reshape(-1,32,4)
 a=D.view(cxo1h9d9f0d_b_torch.int16).to(cxo1h9d9f0d_b_torch.int32)&0xffff
 m=((a>>8)&127)-e
 j=(m>=0)&(m<=7)
 b=(~j).any(dim=-1)
 A=cxo1h9d9f0d_b_torch.where(j,a&255,cxo1h9d9f0d_b_torch.zeros_like(a)).to(cxo1h9d9f0d_b_torch.uint8).contiguous()
 C=cxo1h9d9f0d_b_torch.where(j,(((a>>15)&1)<<3)|m.clamp(0,7),cxo1h9d9f0d_b_torch.zeros_like(a),)
 E=(C[...,:4]|(C[...,4:]<<4)).to(cxo1h9d9f0d_b_torch.uint8).contiguous()
 L=D[b].contiguous()
 aa=cxo1h9d9f0d_b_torch.ones((32,),device=b.device,dtype=cxo1h9d9f0d_b_torch.int64)<<cxo1h9d9f0d_b_torch.arange(32,device=b.device,dtype=cxo1h9d9f0d_b_torch.int64)
 V=(b.to(cxo1h9d9f0d_b_torch.int64)*aa[None,:]).sum(dim=1).to(cxo1h9d9f0d_b_torch.int32)
 x=b.sum(dim=1,dtype=cxo1h9d9f0d_b_torch.int64)
 P=(x.cumsum(0)-x).to(cxo1h9d9f0d_b_torch.int32)
 W=cxo1h9d9f0d_b_torch.stack((V,P),dim=1).contiguous()
 y=E.to(cxo1h9d9f0d_b_torch.int32)
 t=cxo1h9d9f0d_b_torch.cat((y&15,y>>4),dim=-1)
 u=(((t&8)<<12)|((e+(t&7))<<8)|A.to(cxo1h9d9f0d_b_torch.int32))
 u[b]=a[b]
 if not cxo1h9d9f0d_b_torch.equal(u,a):
  raise RuntimeError("cxo1h9d9f0d_b lossless repack check failed")
 return A,E,W,L
def cand_prepare_o1(weights,state):
 global cxo1h9d9f0d_b_ext
 if cxo1h9d9f0d_b_ext is None:
  cxo1h9d9f0d_b_ext=cxo1h9d9f0d_b_load_inline(name="cxo1h9d9f0d_b_o1_warp_fma",cpp_sources=cxo1h9d9f0d_b_cpp,cuda_sources=cxo1h9d9f0d_b_cuda,functions=["cxo1h9d9f0d_b_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False,)
 a=cxo1h9d9f0d_b_pack_from_o1(state["s2s"]["o1"])
 state["cxo1h9d9f0d_b_o1_lo"]=a[0]
 state["cxo1h9d9f0d_b_o1_nb"]=a[1]
 state["cxo1h9d9f0d_b_o1_meta"]=a[2]
 state["cxo1h9d9f0d_b_o1_patches"]=a[3]
 state["cxo1h9d9f0d_b_o1_base7"]=state["s2s"]["o1"]["base7"]
def cand_run_o1(x,state):
 a=cxo1h9d9f0d_b_torch.empty((1,8192),device=x.device,dtype=cxo1h9d9f0d_b_torch.bfloat16)
 cxo1h9d9f0d_b_ext.cxo1h9d9f0d_b_run(x,state["cxo1h9d9f0d_b_o1_lo"],state["cxo1h9d9f0d_b_o1_nb"],state["cxo1h9d9f0d_b_o1_meta"],state["cxo1h9d9f0d_b_o1_patches"],a,state["cxo1h9d9f0d_b_o1_base7"],)
 return a
if('o',1)in globals().get('_IID_BASE_ROUTES',{})and '_IID_BASE_PREPARED'in globals():
 def cand_prepare_o1_chain(w,s,_b=_IID_BASE_ROUTES[('o',1)][0],_c=cand_prepare_o1):
  if('o',1)not in _IID_BASE_PREPARED:
   _b(w,s)
  return _c(w,s)
 _IID_ROUTES[('o',1)]=(cand_prepare_o1_chain,cand_run_o1)
else:
 _IID_ROUTES[('o',1)]=(cand_prepare_o1,cand_run_o1)
import torch as cxunpool1hcdbfd9_torch
from triton.experimental import gluon as cxunpool1hcdbfd9_gluon
from triton.experimental.gluon import language as cxunpool1hcdbfd9_gl
from triton.language.extra.cuda import(gdc_wait as cxunpool1hcdbfd9_gdc_wait,gdc_launch_dependents as cxunpool1hcdbfd9_gdc_launch_dependents,)
cxunpool1hcdbfd9_prewait_asm0=s2s_CW8_0_unpooler1s45c_unpooler1s5a
cxunpool1hcdbfd9_prewait_asm1=s2s_CW8_1_unpooler1s45c_unpooler1s5a
@cxunpool1hcdbfd9_gluon.jit
def cxunpool1hcdbfd9_prewait_unpool_kernel(X,X64,B,O,v0,scale,BASEW:cxunpool1hcdbfd9_gl.constexpr,EMAX:cxunpool1hcdbfd9_gl.constexpr,RS:cxunpool1hcdbfd9_gl.constexpr,):
 L:cxunpool1hcdbfd9_gl.constexpr=cxunpool1hcdbfd9_gl.BlockedLayout([1],[32],[4],[0])
 t=cxunpool1hcdbfd9_gl.arange(0,256,layout=L)
 j=t%128
 group=t//128
 g4=group*4
 row=B+cxunpool1hcdbfd9_gl.program_id(0)*RS
 la0=cxunpool1hcdbfd9_gl.load(row+group*256+j)
 la1=cxunpool1hcdbfd9_gl.load(row+group*256+128+j)
 lb0=cxunpool1hcdbfd9_gl.load(row+512+group*256+j)
 lb1=cxunpool1hcdbfd9_gl.load(row+512+group*256+128+j)
 cw=cxunpool1hcdbfd9_gl.load(row+1024+group*128+j)
 sg=cxunpool1hcdbfd9_gl.load(row+1280+j)
 entries=()
 for ei in cxunpool1hcdbfd9_gl.static_range(cxunpool1hcdbfd9_gl.cdiv(EMAX,256)):
  e=ei*256+t
  ent=cxunpool1hcdbfd9_gl.load(row+1408+e,mask=e<EMAX,other=0)
  ent=cxunpool1hcdbfd9_gl.inline_asm_elementwise("mov.b32 $0, $1;","=r,r",[ent],dtype=cxunpool1hcdbfd9_gl.int32,is_pure=False,pack=1,)
  entries+=(ent,)
 cxunpool1hcdbfd9_gdc_wait()
 cxunpool1hcdbfd9_gdc_launch_dependents()
 xa0=cxunpool1hcdbfd9_gl.load(X64+group*256+j)
 xa1=cxunpool1hcdbfd9_gl.load(X64+group*256+128+j)
 xb0=cxunpool1hcdbfd9_gl.load(X64+512+group*256+j)
 xb1=cxunpool1hcdbfd9_gl.load(X64+512+group*256+128+j)
 base=cxunpool1hcdbfd9_gl.full([256],BASEW,cxunpool1hcdbfd9_gl.int32,layout=L)
 p0=cxunpool1hcdbfd9_gl.inline_asm_elementwise(cxunpool1hcdbfd9_prewait_asm0,"=r,r,r,r,r,l,l,r,r",[la0,lb0,cw,sg,xa0,xb0,base,g4],dtype=cxunpool1hcdbfd9_gl.float32,is_pure=True,pack=1,)
 p1=cxunpool1hcdbfd9_gl.inline_asm_elementwise(cxunpool1hcdbfd9_prewait_asm1,"=r,r,r,r,r,l,l,r,r",[la1,lb1,cw,sg,xa1,xb1,base,g4],dtype=cxunpool1hcdbfd9_gl.float32,is_pure=True,pack=1,)
 part=p0+p1
 for ei in cxunpool1hcdbfd9_gl.static_range(cxunpool1hcdbfd9_gl.cdiv(EMAX,256)):
  e=ei*256+t
  ent=entries[ei]
  ek=ent&65535
  ew=(ent>>16<<16).to(cxunpool1hcdbfd9_gl.float32,bitcast=True)
  real=(e<EMAX)&(ew!=v0)
  xk=cxunpool1hcdbfd9_gl.load(X+ek,mask=real,other=0.0).to(cxunpool1hcdbfd9_gl.float32)
  part=cxunpool1hcdbfd9_gl.fma(xk,ew-v0,part)
 rv=cxunpool1hcdbfd9_gl.sum(part,0)*scale
 cxunpool1hcdbfd9_gl.store(O+cxunpool1hcdbfd9_gl.program_id(0),rv.to(cxunpool1hcdbfd9_gl.bfloat16))
 cxunpool1hcdbfd9_gl.store(O+1024+cxunpool1hcdbfd9_gl.program_id(0)*7+t,cxunpool1hcdbfd9_gl.zeros([256],cxunpool1hcdbfd9_gl.bfloat16,layout=L),mask=t<7,)
def cand_prepare_unpool1(weights,state):
 state["cxunpool1hcdbfd9_prewait_unpool_st"]=state["s2s"]["unpool1"]["st"]
def cand_run_unpool1(x,state):
 st=state["cxunpool1hcdbfd9_prewait_unpool_st"]
 out=cxunpool1hcdbfd9_torch.empty((1,8192),device=x.device,dtype=cxunpool1hcdbfd9_torch.bfloat16)
 cxunpool1hcdbfd9_prewait_unpool_kernel[(1024,)](x,x.view(cxunpool1hcdbfd9_torch.int64),st["buf"],out,st["v0"],st["scale"],st["basew"],st["emax"],st["rs"],num_warps=4,maxnreg=48,launch_pdl=True,)
 return out
if('unpool',1)in globals().get('_IID_BASE_ROUTES',{})and '_IID_BASE_PREPARED'in globals():
 def cand_prepare_unpool1_chain(w,s,_b=_IID_BASE_ROUTES[('unpool',1)][0],_c=cand_prepare_unpool1):
  if('unpool',1)not in _IID_BASE_PREPARED:
   _b(w,s)
  return _c(w,s)
 _IID_ROUTES[('unpool',1)]=(cand_prepare_unpool1_chain,cand_run_unpool1)
else:
 _IID_ROUTES[('unpool',1)]=(cand_prepare_unpool1,cand_run_unpool1)
_IID_ROUTE_ONLY[('o',1)]={'d1s'}
cxo16hd0d1d9_t16_o_asm0=gl.constexpr("""{
.reg .b32 h;
and.b32 h, $3, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
cxo16hd0d1d9_t16_o_asm1=gl.constexpr("""{
.reg .b32 h;
shf.r.wrap.b32 h, $3, $3, 4;
and.b32 h, h, 0x87878787;
add.u32 h, h, $4;
prmt.b32 $0, $2, h, 0x5140;
prmt.b32 $1, $2, h, 0x7362;
}""")
@gluon.jit
def cxo16hd0d1d9_t16_o_wait():
 gl.inline_asm_elementwise("griddepcontrol.wait; // $0","=r",[],dtype=gl.int32,is_pure=False,pack=1)
@gluon.jit
def cxo16hd0d1d9_t16_o_launch_dependents():
 gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // $0","=r",[],dtype=gl.int32,is_pure=False,pack=1)
@gluon.jit
def cxo16hd0d1d9_t16_o_step(it:gl.constexpr,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT:gl.constexpr,STAGES:gl.constexpr,TILE:gl.constexpr,BN:gl.constexpr,H:gl.constexpr,BK:gl.constexpr,la,lb,NACC:gl.constexpr):
 async_copy.wait_group(STAGES-2)
 gl.barrier()
 nxt:gl.constexpr=it+STAGES-1
 if nxt<NIT:
  ns:gl.constexpr=nxt%STAGES
  async_copy.async_copy_global_to_shared(sma.index(ns),w_ptrs+nxt*TILE)
  async_copy.async_copy_global_to_shared(smb.index(ns),w_ptrs+nxt*TILE+BN*H)
  async_copy.async_copy_global_to_shared(smn.index(ns),w_ptrs+nxt*TILE+2*BN*H)
  async_copy.async_copy_global_to_shared(smx.index(ns),x_ptrs+nxt*BK,mask=xrow_ok)
 async_copy.commit_group()
 cs:gl.constexpr=it%STAGES
 xv=smx.index(cs)
 ca=sma.index(cs).load(la)
 cb=smb.index(cs).load(la)
 cn=smn.index(cs).load(la)
 xa=xv.slice(0,H,dim=1).permute([1,0]).load(lb)
 xb=xv.slice(H,H,dim=1).permute([1,0]).load(lb)
 tA=gl.inline_asm_elementwise(cxo16hd0d1d9_t16_o_asm0,"=r,=r,r,r,r",[ca,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 tB=gl.inline_asm_elementwise(cxo16hd0d1d9_t16_o_asm1,"=r,=r,r,r,r",[cb,cn,base],dtype=gl.bfloat16,is_pure=True,pack=4)
 if NACC==4:
  if it%2==0:
   acc0=mma_v2(tA,xa,acc0)
   acc1=mma_v2(tB,xb,acc1)
  else:
   acc2=mma_v2(tA,xa,acc2)
   acc3=mma_v2(tB,xb,acc3)
 else:
  acc0=mma_v2(tA,xa,acc0)
  acc1=mma_v2(tB,xb,acc1)
 return acc0,acc1,acc2,acc3
@gluon.jit
def cxo16hd0d1d9_t16_o_prewarm_kernel(X,P,EK,EW,O,v0,M,BASE7:gl.constexpr,N:gl.constexpr,K:gl.constexpr,BN:gl.constexpr,BM:gl.constexpr,W:gl.constexpr,EMAX:gl.constexpr,STAGES:gl.constexpr,GAT:gl.constexpr,NACC:gl.constexpr):
 BK:gl.constexpr=128
 H:gl.constexpr=64
 mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[W,1],instr_shape=[16,8])
 la:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=16)
 lb:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=16)
 cpw:gl.constexpr=gl.BlockedLayout([1,16],[8,4],[W,1],[1,0])
 cpx:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[W,1],[1,0])
 sw:gl.constexpr=gl.SwizzledSharedLayout(vec=16,per_phase=2,max_phase=8,order=[1,0])
 sx:gl.constexpr=gl.SwizzledSharedLayout(vec=8,per_phase=1,max_phase=8,order=[1,0])
 pn=gl.program_id(0)
 NIT:gl.constexpr=K//BK
 NT:gl.constexpr=N//BN
 TILE1:gl.constexpr=3*BN*H
 TSTR:gl.constexpr=NT*TILE1
 sma=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smb=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smn=gl.allocate_shared_memory(gl.uint8,[STAGES,BN,H],sw)
 smx=gl.allocate_shared_memory(gl.bfloat16,[STAGES,BM,BK],sx)
 cr=gl.arange(0,BN,layout=gl.SliceLayout(1,cpw))
 cc=gl.arange(0,H,layout=gl.SliceLayout(0,cpw))
 w_ptrs=P+pn*TILE1+gl.expand_dims(cr,1)*H+gl.expand_dims(cc,0)
 xr=gl.arange(0,BM,layout=gl.SliceLayout(1,cpx))
 xc=gl.arange(0,BK,layout=gl.SliceLayout(0,cpx))
 x_ptrs=X+gl.expand_dims(xr,1)*K+gl.expand_dims(xc,0)
 xrow_ok=gl.expand_dims(xr,1)<M
 for i in gl.static_range(STAGES-1):
  async_copy.async_copy_global_to_shared(sma.index(i),w_ptrs+i*TSTR)
  async_copy.async_copy_global_to_shared(smb.index(i),w_ptrs+i*TSTR+BN*H)
  async_copy.async_copy_global_to_shared(smn.index(i),w_ptrs+i*TSTR+2*BN*H)
 la2:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=2)
 lb2:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=2)
 rows_a=gl.arange(0,BN,layout=gl.SliceLayout(1,la2))
 tx=gl.arange(0,BM,layout=gl.SliceLayout(0,lb2))
 e_a=gl.arange(0,EMAX,layout=gl.SliceLayout(0,la2))
 e_b=gl.arange(0,EMAX,layout=gl.SliceLayout(1,lb2))
 ek_a=gl.load(EK+pn*EMAX+e_a)
 ek_b=gl.load(EK+pn*EMAX+e_b)
 original_a=gl.load(EW+pn*EMAX+e_a)
 cxo16hd0d1d9_t16_o_wait()
 cxo16hd0d1d9_t16_o_launch_dependents()
 for i in gl.static_range(STAGES-1):
  async_copy.async_copy_global_to_shared(smx.index(i),x_ptrs+i*BK,mask=xrow_ok)
  async_copy.commit_group()
 base=gl.full([BN,H],BASE7,gl.uint8,layout=la)
 acc0=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc1=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc2=gl.zeros([BN,BM],gl.float32,layout=mma)
 acc3=gl.zeros([BN,BM],gl.float32,layout=mma)
 for it in gl.static_range(0,GAT):
  acc0,acc1,acc2,acc3=cxo16hd0d1d9_t16_o_step(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TSTR,BN,H,BK,la,lb,NACC)
 xe_mask=(gl.expand_dims(tx,0)<M)&(gl.expand_dims(e_b,1)>=0)
 xk=gl.load(X+gl.expand_dims(tx,0)*K+gl.expand_dims(ek_b&0xFFFF,1),mask=xe_mask,other=0.0)
 for it in gl.static_range(GAT,NIT):
  acc0,acc1,acc2,acc3=cxo16hd0d1d9_t16_o_step(it,sma,smb,smn,smx,w_ptrs,x_ptrs,xrow_ok,base,acc0,acc1,acc2,acc3,NIT,STAGES,TSTR,BN,H,BK,la,lb,NACC)
 async_copy.wait_group(0)
 hit=gl.expand_dims(rows_a,1)==gl.expand_dims(ek_a>>16,0)
 zero=gl.zeros([BN,EMAX],gl.bfloat16,layout=la2)
 a_original=gl.where(hit,gl.expand_dims(original_a,0),zero)
 placeholder=gl.full([BN,EMAX],BASE7<<8,gl.uint16,layout=la2).to(gl.bfloat16,bitcast=True)
 a_placeholder=gl.where(hit,placeholder,zero)
 main=(acc0+acc1)+(acc2+acc3)
 removed=mma_v2(a_placeholder,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 restored=mma_v2(a_original,xk,gl.zeros([BN,BM],gl.float32,layout=mma))
 acc=(main-removed)+restored
 ro=pn*BN+gl.arange(0,BN,layout=gl.SliceLayout(1,mma))
 to=gl.arange(0,BM,layout=gl.SliceLayout(0,mma))
 omask=(gl.expand_dims(to,0)<M)&(gl.expand_dims(ro,1)>=0)
 gl.store(O+gl.expand_dims(to,0)*N+gl.expand_dims(ro,1),acc.to(gl.bfloat16),mask=omask)
def cand_prepare_o16(weights,state):
 _,a=state["s2b"][(16,"o")].__defaults__
 e,W,b,c,_=a["cfg"]
 state["cxo16hd0d1d9_t16_o_packed"]={"p":a["p"],"ek":a["ek"],"ew":a["ew"],"v0":a["v0"],"base7":a["base7"],"emax":a["emax"],"n":a["n"],"k":a["k"],"cfg":(e,W,b,c,6),}
def cand_run_o16(x,state):
 st=state["cxo16hd0d1d9_t16_o_packed"]
 n,k=st["n"],st["k"]
 c,W,b,e,a=st["cfg"]
 out=torch.empty((x.shape[0],n),device=x.device,dtype=torch.bfloat16)
 cxo16hd0d1d9_t16_o_prewarm_kernel[(n//c,)](x,st["p"],st["ek"],st["ew"],out,st["v0"],x.shape[0],st["base7"],n,k,c,16,W,st["emax"],a,e,b,num_warps=W,enable_fp_fusion=False,launch_pdl=True)
 return out
if('o',16)in globals().get('_IID_BASE_ROUTES',{})and '_IID_BASE_PREPARED'in globals():
 def cand_prepare_o16_chain(w,s,_b=_IID_BASE_ROUTES[('o',16)][0],_c=cand_prepare_o16):
  if('o',16)not in _IID_BASE_PREPARED:
   _b(w,s)
  return _c(w,s)
 _IID_ROUTES[('o',16)]=(cand_prepare_o16_chain,cand_run_o16)
else:
 _IID_ROUTES[('o',16)]=(cand_prepare_o16,cand_run_o16)
_o16p_iid_prepare=_IID_ROUTES[('o',16)][0]
def o16p_prepare(weights,state):
 _o16p_iid_prepare(weights,state)
 _,a=state['s2b'][(16,'o')].__defaults__
 st=state['cxo16hd0d1d9_t16_o_packed']
 b=a['p'].device
 ok=bool(a.get('s3q'))
 g=torch.Generator(device=b)
 g.manual_seed(5316)
 for _ in range(3):
  x=torch.randn(16,st['k'],generator=g,device=b).to(torch.bfloat16)
  ok=ok and torch.equal(cand_run_o16(x,state),s3q_launch_o16(x,a))
 cand_run_o16(torch.zeros((16,st['k']),device=b,dtype=torch.bfloat16),state)
 torch.cuda.synchronize()
 st['ok']=ok
def o16p_run(x,state):
 if state['cxo16hd0d1d9_t16_o_packed']['ok']:
  return cand_run_o16(x,state)
 return s3q_run_o16(x,state['s2b'][(16,'o')].__defaults__[1])
_IID_ROUTES[('o',16)]=(o16p_prepare,o16p_run)
import torch
import triton as cxbnd1128h488190_triton
import triton.language as cxbnd1128h488190_tl
from triton.language.extra.cuda import(gdc_wait as cxbnd1128h488190_gdc_wait,gdc_launch_dependents as cxbnd1128h488190_gdc_launch_dependents,)
@cxbnd1128h488190_triton.jit
def cxbnd1128h488190_bnd1_pdl_kernel(BRANCH,STREAM,OUT,NEW_STREAM,PRE_W,ALPHA,BETA,H:cxbnd1128h488190_tl.constexpr,):
 row=cxbnd1128h488190_tl.program_id(0)
 d=cxbnd1128h488190_tl.arange(0,H)
 pre_w=cxbnd1128h488190_tl.load(PRE_W+d).to(cxbnd1128h488190_tl.float32)
 alpha=cxbnd1128h488190_tl.load(ALPHA+d).to(cxbnd1128h488190_tl.float32)
 beta=cxbnd1128h488190_tl.load(BETA+d).to(cxbnd1128h488190_tl.float32)
 cxbnd1128h488190_gdc_wait()
 cxbnd1128h488190_gdc_launch_dependents()
 branch=cxbnd1128h488190_tl.load(BRANCH+row*H+d,cache_modifier=".cg").to(cxbnd1128h488190_tl.float32)
 stream=cxbnd1128h488190_tl.load(STREAM+row*H+d,cache_modifier=".cg").to(cxbnd1128h488190_tl.float32)
 post_sum_sq=cxbnd1128h488190_tl.sum(branch*branch,axis=0)
 post_rstd=cxbnd1128h488190_tl.rsqrt(post_sum_sq/H+1.0e-8)
 normed_branch=(branch*post_rstd).to(cxbnd1128h488190_tl.bfloat16).to(cxbnd1128h488190_tl.float32)
 new_stream=alpha*stream+beta*normed_branch
 cxbnd1128h488190_tl.store(NEW_STREAM+row*H+d,new_stream)
 pre_sum_sq=cxbnd1128h488190_tl.sum(new_stream*new_stream,axis=0)
 pre_rstd=cxbnd1128h488190_tl.rsqrt(pre_sum_sq/H+1.0e-5)
 result=(new_stream*pre_rstd)*pre_w
 cxbnd1128h488190_tl.store(OUT+row*H+d,result.to(cxbnd1128h488190_tl.bfloat16))
def cand_prepare_bnd1128(weights,state):
 a=state["attn_boundary"]
 a._ensure_cached_weights(torch.bfloat16)
 state["cxbnd1128h488190_bnd1_pdl_pre_w"]=a._cc_pre_weight
 state["cxbnd1128h488190_bnd1_pdl_alpha"]=a._cc_alpha
 state["cxbnd1128h488190_bnd1_pdl_beta"]=a._cc_beta
def cand_run_bnd1128(branch,stream,want_router,state):
 b=torch.empty(branch.shape,device=branch.device,dtype=torch.bfloat16)
 a=torch.empty_like(stream)
 cxbnd1128h488190_bnd1_pdl_kernel[(128,)](branch,stream,b,a,state["cxbnd1128h488190_bnd1_pdl_pre_w"],state["cxbnd1128h488190_bnd1_pdl_alpha"],state["cxbnd1128h488190_bnd1_pdl_beta"],H=8192,num_warps=16,num_stages=1,launch_pdl=True,)
 return b,a,None
if('bnd1',128)in globals().get('_IID_BASE_ROUTES',{})and '_IID_BASE_PREPARED'in globals():
 def cand_prepare_bnd1128_chain(w,s,_b=_IID_BASE_ROUTES[('bnd1',128)][0],_c=cand_prepare_bnd1128):
  if('bnd1',128)not in _IID_BASE_PREPARED:
   _b(w,s)
  return _c(w,s)
 _IID_ROUTES[('bnd1',128)]=(cand_prepare_bnd1128_chain,cand_run_bnd1128)
else:
 _IID_ROUTES[('bnd1',128)]=(cand_prepare_bnd1128,cand_run_bnd1128)
import re as _s5p1_re
S5P1={'on':True}
def _s5p1_cuda():
 s=cxpoolrt8hd61ede_a_cuda.replace('cxpoolrt8hd61ede_a','s5p1')
 b=[(r'#include <cstdint>','#include <cstdint>\n#define S5T 1',1),(r'constexpr\s+int\s+KDIM\s*=\s*8192\s*;','constexpr int KDIM = 8192;\n__device__ __forceinline__ uint4 s5x(int g, const uint4* p) {\n' '  return g < S5T ? __ldcg(p) : make_uint4(0u, 0u, 0u, 0u);\n}',1),(r'__ldcg\(\s*reinterpret_cast\s*<\s*const\s+uint4\s*\*\s*>\s*\(\s*xp\b','s5x(g, reinterpret_cast<const uint4*>(xp',4),(r'Y\[\(size_t\)\s*tok\s*\*\s*4096\s*\+\s*row\]\s*=','if (tok < S5T) Y[(size_t)tok * 4096 + row] =',1),(r'v\s*<\s*8\s*\*\s*128\s*;','v < S5T * 128;',1),(r'for\s*\(\s*int\s+tk\s*=\s*0\s*;\s*tk\s*<\s*8\s*;\s*tk\s*\+\+\s*\)(\s*\{\s*#pragma unroll\s*for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*4\s*;\s*j\s*\+\+\s*\)' r'\s*\{\s*const\s+float4\s+xv)',r'for (int tk = 0; tk < S5T; tk++)\1',1),(r'for\s*\(\s*int\s+tk\s*=\s*0\s*;\s*tk\s*<\s*8\s*;\s*tk\s*\+\+\s*\)(\s*#pragma unroll\s*for\s*\(\s*int\s+off\s*=\s*16\s*;)',r'for (int tk = 0; tk < S5T; tk++)\1',1),(r'if\s*\(\s*exsm\s*\)\s*\{','if (et >= S5T) {\n      } else if (exsm) {',1),(r'\(flags\s*&\s*1\)\s*\?\s*s5p1::s5p1_fused<1>\s*:\s*s5p1::s5p1_fused<0>','s5p1::s5p1_fused<1>',1),(r'\(flags\s*&\s*4\)\s*\?\s*s5p1::s5p1_tail<4>\s*:\s*s5p1::s5p1_tail<0>','s5p1::s5p1_tail<4>',1),(r'cfg\.gridDim\s*=\s*dim3\(\s*8\s*\)\s*;','cfg.gridDim = dim3(S5T);',1),]
 for a,c,n in b:
  s,k=_s5p1_re.subn(a,c,s)
  if k!=n:
   raise RuntimeError('S5 P1X: CUDA patch %r matched %d times (want %d)'%(a[:40],k,n))
 return s
s5p1_ext=_pb_defer('s5p1_ext',cxpoolrt8hd61ede_a_load_inline,name="s5p1_poolrt1x_a_rt3tl",cpp_sources=cxpoolrt8hd61ede_a_cpp.replace('cxpoolrt8hd61ede_a','s5p1'),cuda_sources=_s5p1_cuda(),functions=["s5p1_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False,)
def _s5p1_launch(ffn_input,router_input,local_start,state):
 x=ffn_input if ffn_input.stride(1)==1 else ffn_input.contiguous()
 r=router_input if router_input.stride(1)==1 else router_input.contiguous()
 y=torch.empty((1,4096),device=x.device,dtype=torch.bfloat16)
 out=torch.empty_like(y)
 c=torch.empty((1,8),device=x.device,dtype=torch.float32)
 b=torch.empty((1,8),device=x.device,dtype=torch.int32)
 a=torch.empty_like(b)
 s5p1_ext.s5p1_run(x.data_ptr(),r.data_ptr(),state["cxpoolrt8hd61ede_a_w"].data_ptr(),state["cxpoolrt8hd61ede_a_ex"].data_ptr(),state["router"].data_ptr(),state["pre_expert_w"].data_ptr(),state["router_bias"].data_ptr(),local_start.data_ptr(),state["cxpoolrt8hd61ede_a_part"].data_ptr(),y.data_ptr(),out.data_ptr(),c.data_ptr(),b.data_ptr(),a.data_ptr(),state["cxpoolrt8hd61ede_a_ne"],state["cxpoolrt8hd61ede_a_base"],state["cxpoolrt8hd61ede_a_v0"],x.stride(0),r.stride(0),torch.cuda.current_stream().cuda_stream,5,)
 return out,c,b,a
def cand_prepare_s5p1(weights,state):
 pass
def cand_run_s5p1(ffn_input,router_input,local_start,state):
 if(S5P1['on']and state.get('s5p1_ok')and ffn_input.shape[0]==1 and router_input.shape[0]==1 and router_input.dtype==torch.float32 and ffn_input.dtype==torch.bfloat16):
  return _s5p1_launch(ffn_input,router_input,local_start,state)
 return _iid_poolrt_base(ffn_input,router_input,local_start,state)
def _s5p1_check(state):
 c=("cxpoolrt8hd61ede_a_w","cxpoolrt8hd61ede_a_ex","cxpoolrt8hd61ede_a_part","router","pre_expert_w","router_bias")
 if any(k not in state for k in c):
  return False
 a=state["router"].device
 g=torch.Generator(device=a)
 g.manual_seed(5151)
 for i in range(12):
  m=(1.0,0.05,7.0)[i%3]
  x=(torch.randn((1,8192),generator=g,device=a)*m).to(torch.bfloat16)
  e=torch.randn((1,8192),generator=g,device=a)*m
  h=torch.tensor([(0,96,224,32)[i%4]],dtype=torch.int32,device=a)
  o1,w1,z,B=_s5p1_launch(x,e,h,state)
  j,D,y,A=_iid_poolrt_base(x,e,h,state)
  torch.cuda.synchronize()
  if not(torch.isfinite(o1.float()).all()and torch.isfinite(w1).all()):
   return False
  if((o1.double()-j.double()).norm()/j.double().norm().clamp_min(1e-30)).item()>4e-3:
   return False
  C=e.double()@state["router"].double().T
  t=torch.sigmoid(C*0.1767766952966369)+state["router_bias"].double()
  b=t[0].sort(descending=True).values
  q=(b[7]-b[8]).abs().item()<1e-5
  if not q:
   if sorted(z[0].tolist())!=sorted(y[0].tolist()):
    return False
   if not torch.equal(B.sort(1).values,A.sort(1).values):
    return False
   if(w1.sort(1).values-D.sort(1).values).abs().max().item()>1e-5:
    return False
 return True
_s5p1_o_prepare=prepare
def prepare(weights):
 _pb_join()
 a=_s5p1_o_prepare(weights)
 try:
  a["s5p1_ok"]=bool(_s5p1_check(a))
 except Exception as ex:
  print('S5 P1X: self-check error, serving the base path:',repr(ex)[:200])
  torch.cuda.synchronize()
  a["s5p1_ok"]=False
 if not a["s5p1_ok"]:
  print('S5 P1X: self-check failed, serving the base path')
 torch.cuda.synchronize()
 return a
_IID_ROUTES[('poolrt',1)]=(cand_prepare_s5p1,cand_run_s5p1)
# ==== S2 PREBUILD TAIL BEGIN ====
def _pb_warm(key,thunk):
 if _PB_ON and not _PB_STATE["done"]:
  try:
   _PB_STATE["early"].append((key,_pb_pool().submit(thunk)))
  except Exception as e:
   print("S3 pbx: warm-up of",key,"not started:",repr(e),flush=True)
_pb_warm('cxbnd2256hd5d73b_ext',lambda:cxbnd2256hd5d73b_load_inline(name='cxbnd2256hd5d73b_bnd2_pair1024_asyncstream',cpp_sources=cxbnd2256hd5d73b_cpp,cuda_sources=cxbnd2256hd5d73b_cuda,functions=['cxbnd2256hd5d73b_configure_cuda','cxbnd2256hd5d73b_run_cuda'],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False))
_pb_warm('cxo1h9d9f0d_b_ext',lambda:cxo1h9d9f0d_b_load_inline(name='cxo1h9d9f0d_b_o1_warp_fma',cpp_sources=cxo1h9d9f0d_b_cpp,cuda_sources=cxo1h9d9f0d_b_cuda,functions=['cxo1h9d9f0d_b_run'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False))
_pb_early_getters()
_pb_join()
cx_d1u_mod_d1s=SimpleNamespace(cx_d1u_run=cxall0.cx_d1s__cx_d1u_run)
cx_v1sa_mod_v1s_v1s=SimpleNamespace(cx_v1sa_run=cxall0.cx_v1s__cx_v1sa_run)
cx_v1u_mod_v1f_v1f=SimpleNamespace(cx_v1u_run=cxall0.cx_v1f__cx_v1u_run)
cx_d1v_mod_d1f_d1f=SimpleNamespace(cx_d1v_run=cxall1.cx_d1f__cx_d1v_run)
cx_e32_mod_d32f=SimpleNamespace(cx_e32_run=cxall1.cx_d32f__cx_e32_run)
cx_d32x_mod_d32s=SimpleNamespace(cx_d32x_run=cxall2.cx_d32s__cx_d32x_run)
cx_v32k_mod_v32s_v32s=SimpleNamespace(cx_v32k_run=cxall2.cx_v32s__cx_v32k_run)
# ==== S2 PREBUILD TAIL END ====
