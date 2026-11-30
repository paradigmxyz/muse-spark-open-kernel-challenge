# SPDX-License-Identifier: Apache-2.0
# Portions Copyright2026 gauravjain14 / muse-okc-submissions contributors.
# Portions Copyright 2026 gauravjain14 / muse-okc-submissions contributors.
# Source: https://github.com/gauravjain14/muse-okc-submissions, milestone 11.
# Apache-2.0; full text in ../../../kernels/aot/LICENSE.
# Modified: native D2U bank, register fragment mapping, fixed-slot partial join,
# serving epsilon/int64 ABI. Decode only; no alternate resident weight layout.
import ctypes
from functools import cache
from pathlib import Path
import torch
class _ParamsC(ctypes.Structure):
 _fields_ = [
  ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
  ("M", ctypes.c_int), ("local_start", ctypes.c_int),
  ("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p),
  ("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
  ("inter", ctypes.c_void_p), ("ypart", ctypes.c_void_p), ("out", ctypes.c_void_p),
  ("ctr", ctypes.c_void_p), ("pmax", ctypes.c_int), ("xs", ctypes.c_void_p),
  ("ssq", ctypes.c_void_p), ("tmap", ctypes.c_void_p), ("yh", ctypes.c_void_p),
  ("wc13", ctypes.c_void_p), ("wc2", ctypes.c_void_p),
  ("wc13h", ctypes.c_void_p), ("wc2h", ctypes.c_void_p),
  ("w13h", ctypes.c_void_p), ("w2h", ctypes.c_void_p),
  ("wb13", ctypes.c_void_p), ("wb2", ctypes.c_void_p), ("eps", ctypes.c_float),
  ]
class Module:
 def __init__(self,ids64,fast_sf):
  from cuda.bindings import driver as d,nvrtc as n
  self.driver=d;self.funcs={}
  src=f'#define OKCK_S6 0\n#define OKCK_IDS64 {int(ids64)}\n'
  src+=f'#define OKCK_D2U_ORDER 1\n#define OKCK_NATIVE_SF 1\n#define OKCK_FAST_SF {int(fast_sf)}\n'
  src+=Path(__file__).with_suffix('.cuh').read_text()
  src+=''.join('INST(%d,%d,1,%d,%d)\n'%(rw,nt,ns,mw) for rw,nt,ns,mw in configs(False,fast_sf))
  r,p=n.nvrtcCreateProgram(src.encode(),b'okc_moe_public.cu',0,[],[]);self.check(r)
  try:
   r,=n.nvrtcCompileProgram(p,2,[b'--gpu-architecture=sm_90a',b'-std=c++17'])
   if int(r):
    _,size=n.nvrtcGetProgramLogSize(p);log=b' '*size;n.nvrtcGetProgramLog(p,log)
    raise RuntimeError(log.decode(errors='replace'))
   _,size=n.nvrtcGetCUBINSize(p);cubin=b' '*size
   self.check(n.nvrtcGetCUBIN(p,cubin)[0])
   r,self.module=d.cuModuleLoadData(cubin);self.check(r)
  finally:n.nvrtcDestroyProgram(p)
  for cfg in configs(False,fast_sf):
   r,f=d.cuModuleGetFunction(self.module,name(cfg).encode());self.check(r)
   self.check(d.cuFuncSetAttribute(f,d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,smem(cfg,False,fast_sf))[0])
   self.funcs[cfg]=f
 @staticmethod
 def check(r):
  if int(r):raise RuntimeError(f'OKCK CUDA status: {r}')
 def launch(self,cfg,sms,size,params):
  d=self.driver;argv=(ctypes.c_void_p*1)(ctypes.addressof(params))
  self.check(d.cuLaunchKernel(self.funcs[cfg],sms,1,1,384,1,1,size,
   d.CUstream(torch.cuda.current_stream().cuda_stream),ctypes.addressof(argv),0)[0])
def stage_bytes(rw,nt,six):
 kw=8//rw;wb=2*rw*2048*kw;sb=2*rw*(192 if six else 256)*kw
 xb=8*nt*(512*kw+16);align=1024 if rw==8 else 128
 return (wb+sb+xb+align-1)//align*align
def smem(cfg,six,fast_sf=True):
 rw,nt,ns,mw=cfg;kw=8//rw;maxp=mw*256;maxt=32+maxp//(8*nt)
 route=(32*mw*8+maxt*16+maxp*3+127)//128*128
 red=(kw-1)*rw*1024*nt
 size=(1024+route+(2*red+127)//128*128+1023)//1024*1024+ns*stage_bytes(rw,nt,six)
 if (rw,nt,ns,mw)==(8,4,3,1):size+=16384
 if (rw,nt,mw)==(8,8,4) and not fast_sf:size+=13312
 return size
def config(m,six,fast_sf=True):
 rw,nt=(4,1) if m<=8 else ((4,2) if m<=16 else ((8,4) if m<=64 else (8,8)))
 mw=1 if m<=32 else 1<<((m+31)//32-1).bit_length()
 ns=3 if fast_sf and (rw,nt,mw)==(8,4,1) else 4
 while ns>2 and smem((rw,nt,ns,mw),six,fast_sf)>227*1024:ns-=1
 cfg=(rw,nt,ns,mw)
 if smem(cfg,False,fast_sf)>227*1024:raise ValueError('OKCK shared-memory capacity exceeded')
 return cfg
def configs(six=False,fast_sf=True):return sorted({config(m,six,fast_sf) for m in (2,8,16,32,64,128,256)})
def name(cfg):return 'moe_%d_%d_1_%d_%d'%cfg
def run(layer,x,ids,scores,norm,eps,weight_first):
 state=layer._okc_d2u;s=state['public'];m=x.shape[0]
 if m==0:return torch.empty_like(x)
 if not (2<=m<=256 and weight_first):
  raise RuntimeError('Unsupported public MoE contract')
 if x.dtype!=torch.bfloat16 or ids.dtype not in (torch.int32,torch.int64) or scores.dtype!=torch.float32:
  raise TypeError('Unsupported OKCK input dtype')
 if not all(t.is_contiguous() for t in (x,ids,scores)):raise ValueError('OKCK inputs must be contiguous')
 if s['norm'] is None or norm is not s['norm_input']:
  if torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm up immutable norm before capture')
  s['norm']=torch.ones(4096,device=x.device,dtype=torch.float32) if norm is None else norm.float().contiguous()
  s['norm_input']=norm
 fast=state['public_fast_sf'];cfg=config(m,s['six'],fast);rw,nt,ns,mw=cfg;pmax=m*8;xp=512*(8//rw)+16
 tiles=32+(pmax+8*nt-1)//(8*nt)
 inter=torch.empty(tiles*(16//(8//rw))*8*nt*xp//2,device=x.device,dtype=torch.bfloat16)
 xs=torch.empty_like(inter) if nt>=4 else inter
 yp=torch.empty(4*pmax*4096,device=x.device,dtype=torch.float32)
 out=torch.empty_like(x);ssq=torch.empty(pmax*64,device=x.device,dtype=torch.float32)
 yh=torch.empty((pmax,4096),device=x.device,dtype=torch.bfloat16)
 w13,w2=layer.w13_weight,layer.w2_weight
 ptr=lambda t:t.data_ptr()
 z=ptr(s['dummy'])
 params=_ParamsC(ptr(x),ptr(ids),ptr(scores),m,s['start'],ptr(w13),ptr(w13),
  ptr(layer.w13_weight_scale_2),ptr(w2),ptr(w2),ptr(layer.w2_weight_scale_2),ptr(s['norm']),
  ptr(inter),ptr(yp),ptr(out),ptr(s['ctr']),pmax,ptr(xs),ptr(ssq),z,ptr(yh),
  z,z,z,z,z,z,z,z,eps)
 mod=s['mod64'] if ids.dtype==torch.int64 else s['mod32']
 mod.launch(cfg,state['nsm'],smem(cfg,s['six'],fast),params)
 return out
@cache
def module(ids64,fast_sf):return Module(ids64,fast_sf)
@cache
def workspace(device):
 return dict(ctr=torch.zeros(81984,device=device,dtype=torch.int32),
  dummy=torch.empty(1,device=device,dtype=torch.uint8))
def prepare(layer):
 state=layer._okc_d2u
 if 'public' not in state:
  dev=layer.w13_weight.device
  live=(state['expert_map']>=0).nonzero().flatten()
  if live.numel()!=32:raise RuntimeError('OKCK requires32 local EP experts')
  start=int(live[0].item())
  if not torch.equal(live,torch.arange(start,start+32,device=dev)):
   raise RuntimeError('OKCK requires contiguous EP experts')
  fast=state['public_fast_sf']
  state['public']=dict(workspace(dev),start=start,six=False,
   mod32=module(False,fast),mod64=module(True,fast),norm_input=None,norm=None)
 return state['public']
def decode_output(layer,x,ids,scores,norm,eps,weight_first):
 from sglang.srt import okc_flags
 from .okc_d2u import direct_output,shadow
 state=layer._okc_d2u
 rep=state.get('shadow')
 if (rep is not None and x.shape[0]>=rep.get('min_tokens',shadow.MIN_TOKENS)
  and shadow.enabled()):
  return direct_output(layer,x,ids,scores,norm,eps,weight_first)
 if (okc_flags.get('OKC_MOE_OKCK')=='1' and 'public' in state
  and 2<=x.shape[0]<=256 and weight_first and x.dtype==torch.bfloat16
  and ids.dtype in (torch.int32,torch.int64) and scores.dtype==torch.float32
  and all(v.is_contiguous() for v in (x,ids,scores))):
  return run(layer,x,ids,scores,norm,eps,weight_first)
 return direct_output(layer,x,ids,scores,norm,eps,weight_first)
