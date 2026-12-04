from __future__ import annotations
import logging
import os
import torch
logger=logging.getLogger(__name__)
NAME="kmoe1"
GS_MODE=os.environ.get("SGLANG_MUSE_SPARK_KMOE_GS","split")
MMAX=384
_GS2_OLD=("    const float gsc = p.gsA[e] * TWO62;\n" "    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n")
_GS2_NEW=("#if OKC_GS2\n" "    const float gsc = p.gsA[2 * e] * TWO62, gsu = p.gsA[2 * e + 1] * TWO62;\n" "#else\n" "    const float gsc = p.gsA[e] * TWO62, gsu = gsc;\n" "#endif\n" "    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n")
_GS2_OLD2="        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n"
_GS2_NEW2="        const float gt = d4[h] * gsc, up = d4[2 + h] * gsu;\n"
_MMAX_OLD="constexpr int MMAX = 384, EMAX = MMAX * 8,"
_MMAX_NEW="constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8,"
_DEFAULTS="#ifndef OKC_GS2\n#define OKC_GS2 0\n#endif\n#ifndef OKC_MMAX\n#define OKC_MMAX 384\n#endif\n"
_MARK="// kmoe1 one-copy patches\n"
def _once(src:str,old:str,new:str)->str:
 n=src.count(old)
 if n!=1:
  raise RuntimeError(f"one-copy MoE patch anchor found {n} times: {old[:70]!r}")
 return src.replace(old,new)
def patch_source(cuda_src:str)->str:
 if cuda_src.startswith(_MARK)or "#define OKC_MMAX 384" in cuda_src:
  return cuda_src
 s=_once(cuda_src,_GS2_OLD,_GS2_NEW)
 s=_once(s,_GS2_OLD2,_GS2_NEW2)
 s=_once(s,_MMAX_OLD,_MMAX_NEW)
 return _MARK+_DEFAULTS+s
def wgs_defines(K,gs2:bool,sc6:bool):
 d=tuple(K.MAIN_DEFINES)+("-DOKC_PRMTSC=1",)+(("-DOKC_SC6W=1",)if sc6 else())
 return d+(f"-DOKC_GS2={1 if gs2 else 0}",f"-DOKC_MMAX={MMAX}")
_scratch={}
def _scratch_for(K,dev):
 s=_scratch.get(dev)
 if s is None:
  s=_scratch[dev]=K._make_scratch(dev)
 return s
def _lut(dev):
 lut=(torch.arange(256,dtype=torch.int32,device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()*2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32)&0xFFFF
 return(lut|(lut<<16)).to(torch.int32).contiguous()
def _wgs_stack(K,codes,sf,rows,sc6):
 first=K._wgs_copy(codes[0],sf[0],rows,sc6)
 out=torch.empty((codes.shape[0],first.numel()),dtype=first.dtype,device=first.device)
 out[0].copy_(first)
 del first
 for e in range(1,codes.shape[0]):
  out[e].copy_(K._wgs_copy(codes[e],sf[e],rows,sc6))
 return out.view(-1)
def build_state(K,w13,w13_sf,gs13,w2,w2_sf,gs2,post_norm_w,gs_mode=GS_MODE):
 dev=w13.device
 I,H=w13.shape[1]//2,w2.shape[1]
 if I!=K.HIDDEN or H!=K.HIDDEN or w13.shape[0]!=K.LOCAL_EXPERTS:
  logger.warning("kmoe1: shape %s / %s not the kernel's",tuple(w13.shape),tuple(w2.shape))
  return None
 if not K._scales_prmt_exact(w13_sf,w2_sf):
  logger.warning("kmoe1: block scales outside 0x08..0x7E; the WGS build cannot decode them")
  return None
 sc6=K._sc6_ok(w13_sf,w2_sf)
 rb=torch.arange(I//8,device=dev)
 g=torch.arange(8,device=dev)
 rowsA=torch.stack((8*rb[:,None]+g[None,:],I+8*rb[:,None]+g[None,:]),1).reshape(-1)
 rowsB=torch.arange(H,device=dev)
 gs13=gs13.float()
 split=gs_mode=="split" and gs13.dim()==2 and gs13.shape[1]>=2
 gsA=(gs13[:,:2].contiguous().view(-1)if split else gs13.reshape(gs13.shape[0],-1)[:,0].contiguous())
 ph=torch.zeros(16,dtype=torch.uint8,device=dev)
 wa=_wgs_stack(K,w13,w13_sf,K._kperm_rows(rowsA),sc6)
 wb=_wgs_stack(K,w2,w2_sf,rowsB,sc6)
 w=[ph,ph,gsA,ph,ph,gs2.float().contiguous(),_lut(dev),post_norm_w.to(torch.bfloat16).contiguous(),ph,ph,ph,ph,wa,wb]
 return{"w":w,"defs":wgs_defines(K,split,sc6),"lo":0,"cnt":w13.shape[0],"grid":torch.cuda.get_device_properties(dev).multi_processor_count,"scratch":_scratch_for(K,dev)}
def run(K,state,x,ids,tw,lo=None):
 K._bind_context(x)
 x=x.contiguous()
 M=x.shape[0]
 ids=ids.to(torch.int32).contiguous()
 if ids.data_ptr()&15:
  ids=ids.clone()
 tw=tw.to(torch.float32).contiguous()
 out=torch.empty((M,K.HIDDEN),dtype=torch.bfloat16,device=x.device)
 ext=K._ext(state["defs"])
 lo=state["lo"]if lo is None else lo
 for m0 in range(0,M,MMAX):
  m1=min(M,m0+MMAX)
  ext.okc_run(state["w"],state["scratch"],x[m0:m1],ids[m0:m1],tw[m0:m1],out[m0:m1],lo,state["cnt"],state["grid"])
 return out
_NATIVE=("gate_up_proj","gate_up_proj_weight_scale","gate_up_proj_weight_scale_2","down_proj","down_proj_weight_scale","down_proj_weight_scale_2")
def _kernel():
 from sglang.srt.layers.muse_spark_sm90 import kmoe as K
 K.CUDA_SRC=patch_source(K.CUDA_SRC)
 return K
def _post_norm(experts):
 n=getattr(experts,"post_expert_norm",None)
 if n is None or getattr(n,"weight",None)is None:
  return None
 if not getattr(n,"zero_centered_gamma",False)or float(getattr(n,"gain_center",1.0))!=1.0:
  logger.warning("kmoe1: post_expert_norm is not zero-centred with gain centre 1")
  return None
 eps=float(getattr(n,"eps",getattr(n,"variance_epsilon",1e-8)))
 if abs(eps-1e-8)>1e-12:
  logger.warning("kmoe1: post_expert_norm eps %g, the kernel uses 1e-8",eps)
  return None
 return n.weight
def _local_start(experts):
 return int(experts.local_expert_offset)
def _moe_weights(experts)->bool:
 try:
  K=_kernel()
  pn=_post_norm(experts)
  if pn is None:
   logger.warning("kmoe1: no post_expert_norm weight on %s; keeping Marlin",type(experts).__name__)
   return False
  st=build_state(K,experts.gate_up_proj,experts.gate_up_proj_weight_scale,experts.gate_up_proj_weight_scale_2,experts.down_proj,experts.down_proj_weight_scale,experts.down_proj_weight_scale_2,pn)
  if st is None:
   return False
  K._ext(st["defs"])
 except Exception:
  logger.exception("kmoe1: one-copy build failed; keeping Marlin")
  return False
 experts._kmoe_state=st
 for n in _NATIVE:
  if n in experts._parameters:
   del experts._parameters[n]
  elif hasattr(experts,n):
   delattr(experts,n)
 return True
def _moe_experts(experts,x,topk_scores,topk_ids):
 st=getattr(experts,"_kmoe_state",None)
 if st is None:
  return None
 if x.shape[0]==0:
  return torch.zeros((0,x.shape[1]),dtype=torch.bfloat16,device=x.device)
 return run(_kernel(),st,x,topk_ids,topk_scores,_local_start(experts))
try:
 from sglang.srt.layers.muse_spark_sm90 import register
 register("moe_weights",NAME,_moe_weights)
 register("moe_experts",NAME,_moe_experts)
except ImportError:
 pass
