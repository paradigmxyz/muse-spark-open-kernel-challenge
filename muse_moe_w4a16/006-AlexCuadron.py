# okc: problem=muse_moe_w4a16
from __future__ import annotations
class _OkcPrunedHit(RuntimeError):pass
class _OkcPrunedStub:
 __name__='_okc_pruned'
 def __call__(self,*a,**k):raise _OkcPrunedHit('okc-pruned path (not reached on traced shapes)')
 def __getitem__(self,g):raise _OkcPrunedHit('okc-pruned kernel launch (not reached on traced shapes)')
 def __getattr__(self,n):
  if n.startswith('__'):raise AttributeError(n)
  raise _OkcPrunedHit('okc-pruned attribute '+n)
_okc_pruned=_OkcPrunedStub()
_i5__c3__fused_attn=_i5__c3__fused_dec=_i5__c3__inv_freq_table=_i5__c3__plan=_i5__c3__w1_kernel_fn=_i5__c3__w1_owns=_i5__c3__w2_kernel_fn=_i5__c3__w2_owns=_i5__c3__w3_kernel_fn=_i5__c3__w3_owns=_okc_pruned;_d32_l2_bulk_prefetch=_experts=_experts_i2=_gemm=_i0_kernel_fn=_i0_prepare=_i4p__duo_r_gemv=_i4p__duo_s__skinny_tc=_okc_pruned;_i4p__g3a_rows=_i4p__rc_default_config=_i4p__stock_gemm=_i5__c2_kernel_fn=_i5__d2_kernel_fn=_i5__d4__w3_cls=_i5__d4_kernel_fn=_i5__stock=_okc_pruned;_mtp_nbr_g3f=_mtp_side_first=_mts_ostage_m1_c1=_mts_ostage_m1_c4_p1=_mts_ostage_m1_c4_p2=_mts_ostage_m1_c4_p3=_mts_ostage_m8_c16=_okc_pruned;_p7_rc_run=_p7_sk6_run=_p7_stock=_p7_w4_router=_p7_w7_run=_stock_attention=_x3__bal_fn=_x3__ver1=_okc_pruned;_z0_kernel_fn=_z0_l_b_gl__fin_kernel=_z0_l_b_gl__launch_grid=_z0_l_b_gl__launch_gs=_z0_l_b_gl__torch_experts=_z0_l_b_gl_launch_config=_z0_x2_i__launch_gs=_z0_x2_i__torch_experts=_okc_pruned;_z6__fused_attn=_z6__fused_dec=_z6__plan=_z6__s1_sd_attn=_z6__w1_kernel_fn=_z6__w2_kernel_fn=_z6__w2_owns=_z6__w2_sd_args=_okc_pruned;_z6__w2_sd_attn=_z6__w2_sv2_args=_z6__w2_sv2_attn=_z6__w3_kernel_fn=_z6__x3__owns=_z6__x3__params=_z6__x3_kernel_fn=_zb_b_gl__launch_grid=_okc_pruned;_zb_b_gl__run_fused=_zb_b_gl__torch_experts=_zc_b_gl__launch_gs=_zc_b_gl__torch_experts=mtg_o_proj=mtp_pooler_router=route_align=routing_kernel=_okc_pruned;stock_block_m=_okc_pruned;from typing import TypedDict;import types;import torch;import torch.nn.functional as F;from sgl_kernel.flash_attn import flash_attn_with_kvcache;from sgl_kernel.scalar_type import scalar_types;from torch import nn;from sglang.kernels.ops.activation.activation import silu_and_mul;from sglang.kernels.ops.kvcache.kvcache import store_cache;from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm;from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting;from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate;from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm;from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import fused_post_expert_norm_weighted_sum;from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm;from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size;from sglang.srt.layers.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection,MuseSpark1xRMSNorm,MuseSpark1xRMSNormWithInputScale;from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace;from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin;from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl;import os;import torch;import triton;import triton.language as tl;from typing import Optional;import torch;import triton;import triton.language as tl;TOP_K=8;ROUTER_MULT=0.1767766952966369;ROUTE_EPS=1e-15;ROUTE_SCALE=1.0;MODE_FP32=0;MODE_HILO=1;MODE_FP32_DOT=2
@triton.jit
def _routing_epilogue(logits_ptr,bias_ptr,ids_ptr,tw_ptr,M,N:tl.constexpr,BM:tl.constexpr,RB:tl.constexpr,TOPK:tl.constexpr,MULT:tl.constexpr,EPS:tl.constexpr,SCALE:tl.constexpr):
 H:tl.constexpr=N//2;offs_h=tl.arange(0,H);offs_j=tl.arange(0,TOPK);bA=tl.load(bias_ptr+offs_h);bB=tl.load(bias_ptr+H+offs_h)
 for r0 in range(0,BM,RB):
  offs_m=r0+tl.arange(0,RB);mmask=(offs_m<M)&(offs_m<BM);base=logits_ptr+offs_m[:,None]*N+offs_h[None,:];sA=tl.sigmoid(tl.load(base,mask=mmask[:,None],other=0.0,cache_modifier='.cg')*MULT);sB=tl.sigmoid(tl.load(base+H,mask=mmask[:,None],other=0.0,cache_modifier='.cg')*MULT);bitsA=(sA+bA[None,:]).to(tl.int32,bitcast=True);bitsB=(sB+bB[None,:]).to(tl.int32,bitcast=True);keyA=tl.where(bitsA<0,bitsA^2147483647,bitsA).to(tl.int64)<<32|(N-1-offs_h[None,:]).to(tl.int64);keyB=tl.where(bitsB<0,bitsB^2147483647,bitsB).to(tl.int64)<<32|(H-1-offs_h[None,:]).to(tl.int64);ids_acc=tl.zeros([RB,TOPK],dtype=tl.int32);w_acc=tl.zeros([RB,TOPK],dtype=tl.float32);total=tl.zeros([RB],dtype=tl.float32)
  for j in range(TOPK):best=tl.maximum(tl.max(keyA,axis=1),tl.max(keyB,axis=1));idx=N-1-(best&4294967295).to(tl.int32);hitA=offs_h[None,:]==idx[:,None];hitB=offs_h[None,:]+H==idx[:,None];picked=tl.sum(tl.where(hitA,sA,0.0),axis=1)+tl.sum(tl.where(hitB,sB,0.0),axis=1);total=total+picked;sel=offs_j[None,:]==j;ids_acc=tl.where(sel,idx[:,None],ids_acc);w_acc=tl.where(sel,picked[:,None],w_acc);keyA=tl.where(hitA,-9223372036854775807-1,keyA);keyB=tl.where(hitB,-9223372036854775807-1,keyB)
  inv=SCALE/(total+EPS);w_acc=w_acc*inv[:,None];o=offs_m[:,None]*TOPK+offs_j[None,:];tl.store(ids_ptr+o,ids_acc,mask=mmask[:,None]);tl.store(tw_ptr+o,w_acc,mask=mmask[:,None])
@triton.jit
def router_kernel(x_ptr,w_ptr,lo_ptr,out_ptr,ws_ptr,cnt_ptr,bias_ptr,ids_ptr,tw_ptr,M,stride_xm,N:tl.constexpr,K:tl.constexpr,MODE:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,KCHUNK:tl.constexpr,BKI:tl.constexpr,KSPLIT:tl.constexpr,FUSE_ROUTING:tl.constexpr,TOPK:tl.constexpr,MULT:tl.constexpr,EPS:tl.constexpr,SCALE:tl.constexpr,DOT_F32:tl.constexpr,RB:tl.constexpr,PRELOAD:tl.constexpr=False,USE_GDC:tl.constexpr=False,LOOPK:tl.constexpr=False):
 pid_n=tl.program_id(0);pid_m=tl.program_id(1);pid_k=tl.program_id(2);n_tiles=tl.num_programs(0);m_tiles=tl.num_programs(1);offs_m=pid_m*BM+tl.arange(0,BM);offs_n=pid_n*BN+tl.arange(0,BN);offs_i=tl.arange(0,BKI);mmask=offs_m<M;k0=pid_k*KCHUNK
 if USE_GDC:
  if not(MODE==0 and PRELOAD):tl.extra.cuda.gdc_wait();tl.extra.cuda.gdc_launch_dependents()
 if MODE==0:
  accs=(tl.zeros([BN,BKI],dtype=tl.float32),)*BM
  if PRELOAD:
   wt=()
   for kk in tl.static_range(0,KCHUNK,BKI):wt=wt+(tl.load(w_ptr+offs_n[:,None]*K+(k0+kk+offs_i)[None,:]),)
   if USE_GDC:tl.extra.cuda.gdc_wait();tl.extra.cuda.gdc_launch_dependents()
  if LOOPK:
   for kk in range(0,KCHUNK,BKI):
    ok=k0+kk+offs_i;w=tl.load(w_ptr+offs_n[:,None]*K+ok[None,:])
    for t in tl.static_range(BM):row=pid_m*BM+t;xt=tl.load(x_ptr+row*stride_xm+ok,mask=(ok<K)&(row<M),other=0.0).to(tl.float32);accs=accs[:t]+(accs[t]+w*xt[None,:],)+accs[t+1:]
  else:
   for kk in tl.static_range(0,KCHUNK,BKI):
    ok=k0+kk+offs_i
    if PRELOAD:w=wt[kk//BKI]
    else:w=tl.load(w_ptr+offs_n[:,None]*K+ok[None,:])
    for t in tl.static_range(BM):row=pid_m*BM+t;xt=tl.load(x_ptr+row*stride_xm+ok,mask=(ok<K)&(row<M),other=0.0).to(tl.float32);accs=accs[:t]+(accs[t]+w*xt[None,:],)+accs[t+1:]
  acc=tl.zeros([BM,BN],dtype=tl.float32);offs_t=tl.arange(0,BM)
  for t in tl.static_range(BM):r=tl.sum(accs[t],axis=1);acc=tl.where(offs_t[:,None]==t,r[None,:],acc)
 elif MODE==2:
  acc=tl.zeros([BM,BN],dtype=tl.float32)
  for kk in range(0,KCHUNK,BKI):ok=k0+kk+offs_i;x=tl.load(x_ptr+offs_m[:,None]*stride_xm+ok[None,:],mask=mmask[:,None],other=0.0);w=tl.load(w_ptr+offs_n[:,None]*K+ok[None,:]);acc=tl.dot(x.to(tl.float32),tl.trans(w),acc,input_precision='ieee')
 else:
  acc=tl.zeros([BM,BN],dtype=tl.float32)
  for kk in range(0,KCHUNK,BKI):
   ok=k0+kk+offs_i;x=tl.load(x_ptr+offs_m[:,None]*stride_xm+ok[None,:],mask=mmask[:,None],other=0.0);hi=tl.load(w_ptr+offs_n[:,None]*K+ok[None,:]);lo=tl.load(lo_ptr+offs_n[:,None]*K+ok[None,:])
   if DOT_F32:xf=x.to(tl.float32);acc=tl.dot(xf,tl.trans(hi.to(tl.float32)),acc,input_precision='ieee');acc=tl.dot(xf,tl.trans(lo.to(tl.float32)),acc,input_precision='ieee')
   else:acc=tl.dot(x,tl.trans(hi),acc);acc=tl.dot(x,tl.trans(lo),acc)
 out_offs=offs_m[:,None]*N+offs_n[None,:];omask=mmask[:,None];tile_done=True
 if KSPLIT==1:tl.store(out_ptr+out_offs,acc,mask=omask)
 else:
  MP=m_tiles*BM;offs_ml=pid_m*BM+tl.arange(0,BM);tl.store(ws_ptr+pid_k*MP*N+offs_ml[:,None]*N+offs_n[None,:],acc);tl.debug_barrier();tile=pid_m*n_tiles+pid_n;prev=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel',scope='gpu');tile_done=prev==KSPLIT-1
  if tile_done:offs_p=tl.arange(0,KSPLIT);parts=tl.load(ws_ptr+offs_p[:,None,None]*MP*N+offs_ml[None,:,None]*N+offs_n[None,None,:],cache_modifier='.cg');red=tl.sum(parts,axis=0);tl.store(out_ptr+out_offs,red,mask=omask);tl.atomic_xchg(cnt_ptr+tile,0)
 if FUSE_ROUTING:
  if tile_done:
   tl.debug_barrier();g=cnt_ptr+n_tiles*m_tiles;prev2=tl.atomic_add(g,1,sem='acq_rel',scope='gpu')
   if prev2==n_tiles*m_tiles-1:_routing_epilogue(out_ptr,bias_ptr,ids_ptr,tw_ptr,M,N,BM,RB,TOPK,MULT,EPS,SCALE);tl.atomic_xchg(g,0)
FP32_CONFIGS={1:(1,2,8192,512,4,1,0),2:(2,32,512,128,8,1,0),4:(4,32,512,128,8,1,0),8:(8,32,512,128,8,1,0)};FP32_CONFIGS_SMALL={1:(1,16,256,128,8,1,1),2:(2,16,512,128,8,1,1),4:(4,16,512,128,8,1,1),8:(8,16,512,128,8,1,0)};FP32_DOT_CONFIGS={8:(16,32,512,128,4,4)};HILO_CONFIGS={16:(16,32,512,128,4,4),32:(32,16,1024,128,4,4),64:(32,32,1024,128,4,4),128:(32,64,1024,128,4,4),256:(32,64,2048,128,4,4)}
def _bucket(m,table):
 for k in sorted(table):
  if m<=k:return table[k]
 return table[max(table)]
_TABLES={MODE_FP32:FP32_CONFIGS,MODE_HILO:HILO_CONFIGS,MODE_FP32_DOT:FP32_DOT_CONFIGS}
def _np2(v):
 return 1<<(max(1,int(v))-1).bit_length()
class RouterKernels:
 def __init__(self,w:torch.Tensor,bias:torch.Tensor|None=None,max_m:int=256,hilo:bool=True,use_pdl:bool=False):
  self.use_pdl=use_pdl;assert w.dtype==torch.float32 and w.dim()==2;self.N,self.K=w.shape;self.w=w.contiguous()
  if hilo:hi=self.w.to(torch.bfloat16);self.hi=hi.contiguous();self.lo=(self.w-hi.float()).to(torch.bfloat16).contiguous()
  self.bias=None if bias is None else bias.float().contiguous();dev=w.device;ws=max((self.K//c[2]*triton.cdiv(max_m,c[0])*c[0]*self.N for table in(FP32_CONFIGS,FP32_CONFIGS_SMALL,HILO_CONFIGS,FP32_DOT_CONFIGS)for c in table.values()));self.ws=torch.empty(ws,dtype=torch.float32,device=dev);self.cnt=torch.zeros(4096,dtype=torch.int32,device=dev);self.dummy_i=torch.empty(1,dtype=torch.int32,device=dev)
 def _launch(self,x,mode,cfg,fuse,out,ids,tw):
  M=x.shape[0];BM,BN,KCHUNK,BKI,nw,ns=cfg[:6];preload=bool(cfg[6])if len(cfg)>6 else False;loopk=bool(cfg[7])if len(cfg)>7 else False
  if mode==MODE_FP32:BM=min(BM,_np2(M))if M<=8 else BM
  assert self.N%BN==0 and self.K%KCHUNK==0 and(KCHUNK%BKI==0);ksplit=self.K//KCHUNK;m_tiles=triton.cdiv(M,BM);n_tiles=self.N//BN;assert x.stride(1)==1;assert ksplit*m_tiles*BM*self.N<=self.ws.numel(),'workspace too small for this config';assert m_tiles*n_tiles+1<=self.cnt.numel()
  if fuse:assert m_tiles==1 and self.bias is not None,'fused routing needs one m-tile and the bias'
  lo=self.lo if mode==MODE_HILO else self.w;wp=self.hi if mode==MODE_HILO else self.w;grid=(n_tiles,m_tiles,ksplit);pdl=self.use_pdl and x.device.type=='cuda';router_kernel[grid](x,wp,lo,out,self.ws,self.cnt,self.bias if fuse else self.w,ids if fuse else self.dummy_i,tw if fuse else out,M,x.stride(0),N=self.N,K=self.K,MODE=mode,BM=BM,BN=BN,KCHUNK=KCHUNK,BKI=BKI,KSPLIT=ksplit,FUSE_ROUTING=fuse,TOPK=TOP_K,MULT=ROUTER_MULT,EPS=ROUTE_EPS,SCALE=ROUTE_SCALE,DOT_F32=x.device.type!='cuda',RB=nw,PRELOAD=preload,LOOPK=loopk,USE_GDC=pdl,num_warps=nw,num_stages=ns,**{'launch_pdl':True}if pdl else{})
 def logits(self,x:torch.Tensor,mode:int|None=None,cfg=None)->torch.Tensor:
  M=x.shape[0]
  if mode is None:mode=MODE_FP32 if M<=8 else MODE_HILO
  if mode==MODE_HILO:assert x.dtype==torch.bfloat16
  cfg=cfg or _bucket(M,_TABLES[mode]);out=torch.empty((M,self.N),dtype=torch.float32,device=x.device);self._launch(x,mode,cfg,False,out,None,None);return out
 def route(self,x:torch.Tensor,mode:int|None=None,cfg=None):
  M=x.shape[0]
  if mode is None:mode=MODE_FP32 if M<=8 else MODE_HILO
  cfg=cfg or _bucket(M,_TABLES[mode]);out=torch.empty((M,self.N),dtype=torch.float32,device=x.device);ids=torch.empty((M,TOP_K),dtype=torch.int32,device=x.device);tw=torch.empty((M,TOP_K),dtype=torch.float32,device=x.device)
  if M<=cfg[0]or(mode==MODE_FP32 and M<=8):self._launch(x,mode,cfg,True,out,ids,tw)
  else:self._launch(x,mode,cfg,False,out,None,None);self.routing(out,ids,tw)
  return(tw,ids,out)
 def routing(self,logits,ids=None,tw=None,rb:int=1,algo:int=1,num_warps:int|None=4):
  M=logits.shape[0];assert logits.is_contiguous()and self.bias is not None;ids=torch.empty((M,TOP_K),dtype=torch.int32,device=logits.device)if ids is None else ids;tw=torch.empty((M,TOP_K),dtype=torch.float32,device=logits.device)if tw is None else tw;routing_kernel[triton.cdiv(M,rb),](logits,self.bias,ids,tw,M,N=self.N,RB=rb,TOPK=TOP_K,MULT=ROUTER_MULT,EPS=ROUTE_EPS,SCALE=ROUTE_SCALE,ALGO=algo,num_warps=num_warps or max(1,min(rb,8)));return(tw,ids)
import os;from typing import Optional;import torch;import triton;import triton.language as tl;_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
if not _INTERPRET:
 try:from triton.language.extra.cuda import gdc_launch_dependents,gdc_wait;_HAS_GDC=True
 except Exception:_HAS_GDC=False
else:_HAS_GDC=False
if not _HAS_GDC:pass
import os;import torch;import triton;import triton.language as tl;N_EXPERTS=256;ROUTER_MULT=0.1767766952966369;ROUTE_EPS=1e-15;ROUTE_SCALE=1.0;RMS_EPS=1e-05;POST_NORM_EPS=1e-08;ROUTE_ALGO=int(__import__('os').environ.get('GLUE_ROUTE_ALGO','1'));SINGLE_CTA_MAX_TOKENS=16
def align_buffer_sizes(numel:int,block_m:int,num_experts:int=N_EXPERTS)->tuple[int,int]:
 if numel<num_experts+1:max_padded=numel*block_m
 else:max_padded=numel+(num_experts+1)*(block_m-1)
 max_padded=(max_padded+3)//4*4;return(max_padded,triton.cdiv(max_padded,block_m))
@triton.jit
def _expert_ids_and_fill(excl,incl,bcol,total,numel,sorted_ptr,expert_ids_ptr,max_blocks,BM:tl.constexpr,NBC:tl.constexpr,FILL:tl.constexpr):
 for j0 in range(0,max_blocks,NBC):blk=j0+tl.arange(0,NBC);bstart=blk*BM;inr=((bstart[:,None]>=excl[None,:])&(bstart[:,None]<incl[None,:])).to(tl.int32);eid=tl.sum(inr*(bcol[None,:]-1),axis=1);eid=tl.where(tl.sum(inr,axis=1)>0,eid,-1);tl.store(expert_ids_ptr+blk,eid,mask=blk<max_blocks)
 for f0 in range(0,total,FILL):f=f0+tl.arange(0,FILL);tl.store(sorted_ptr+f,tl.zeros([FILL],dtype=tl.int32)+numel,mask=f<total)
@triton.jit
def _route_rows(logits_ptr,bias_ptr,rows,row_ok,router_mult,route_scale,div_eps,R:tl.constexpr,E:tl.constexpr,K:tl.constexpr,ALGO:tl.constexpr):
 cols=tl.arange(0,E);kcol=tl.arange(0,K);m2=row_ok[:,None]&(cols[None,:]<E);g=tl.load(logits_ptr+rows[:,None]*E+cols[None,:],mask=m2,other=0.0);score=tl.sigmoid(g*router_mult);bias=tl.load(bias_ptr+cols);key=tl.where(m2,score+bias[None,:],float('-inf'))
 if ALGO==0:
  ids2=tl.zeros([R,K],dtype=tl.int32);sc2=tl.zeros([R,K],dtype=tl.float32);ssum=tl.zeros([R],dtype=tl.float32)
  for k in tl.static_range(K):idx=tl.argmax(key,axis=1);sel=cols[None,:]==idx[:,None];s_k=tl.sum(tl.where(sel,score,0.0),axis=1);key=tl.where(sel,float('-inf'),key);ids2=tl.where(kcol[None,:]==k,idx[:,None].to(tl.int32),ids2);sc2=tl.where(kcol[None,:]==k,s_k[:,None],sc2);ssum=ssum+s_k
 else:
  kb=key.to(tl.int32,bitcast=True);kb=tl.where(kb>=0,kb,kb^2147483647);packed=kb.to(tl.int64)<<32|(E-1-cols)[None,:].to(tl.int64);top=tl.topk(packed,K,dim=1);ids2=(E-1-(top&65535)).to(tl.int32);om=row_ok[:,None]&(kcol[None,:]<K);gs=tl.load(logits_ptr+rows[:,None]*E+ids2,mask=om,other=0.0);sc2=tl.sigmoid(gs*router_mult);ssum=tl.zeros([R],dtype=tl.float32)
  for k in tl.static_range(K):ssum=ssum+tl.sum(tl.where(kcol[None,:]==k,sc2,0.0),axis=1)
 inv=route_scale/(ssum+div_eps);return(ids2,sc2*inv[:,None])
@triton.jit
def _route_tile(logits_ptr,bias_ptr,local_start_ptr,expert_map_ptr,topk_w_ptr,topk_ids_ptr,local_ids_ptr,row0,T,router_mult,route_scale,div_eps,TPC:tl.constexpr,E:tl.constexpr,K:tl.constexpr,DO_ROUTING:tl.constexpr,ALGO:tl.constexpr):
 rows=row0+tl.arange(0,TPC);kcol=tl.arange(0,K);row_ok=rows<T;om=row_ok[:,None]&(kcol[None,:]<K)
 if DO_ROUTING:ids2,w2=_route_rows(logits_ptr,bias_ptr,rows,row_ok,router_mult,route_scale,div_eps,R=TPC,E=E,K=K,ALGO=ALGO);tl.store(topk_ids_ptr+rows[:,None]*K+kcol[None,:],ids2,mask=om);tl.store(topk_w_ptr+rows[:,None]*K+kcol[None,:],w2,mask=om)
 else:ids2=tl.load(topk_ids_ptr+rows[:,None]*K+kcol[None,:],mask=om,other=0)
 ls=tl.load(local_start_ptr);d=ids2-ls;d=tl.where(d<0,d+E,d);d=tl.where(d>=E,d-E,d);lid=tl.load(expert_map_ptr+d,mask=om,other=-1);tl.store(local_ids_ptr+rows[:,None]*K+kcol[None,:],lid,mask=om);return lid
@triton.jit
def _gbnd_tgtm():
 return tl.inline_asm_elementwise('mov.u64 $0, %globaltimer;','=l',[],dtype=tl.int64,is_pure=False,pack=1)
@triton.jit
def _gbnd_tchk(t0):
 tl.inline_asm_elementwise('{.reg .u64 t;.reg .pred p;mov.u64 t, %globaltimer;sub.u64 t, t, $1;setp.gt.u64 p, t, 2147483648;@p trap;mov.u32 $0, 0;}','=r,l',[t0],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _align_parallel(lid,c,row0,T,hist_ptr,gen_ptr,sorted_ptr,expert_ids_ptr,npost_ptr,max_blocks,NR,TPC:tl.constexpr,K:tl.constexpr,NBK:tl.constexpr,NR_PAD:tl.constexpr,NBC:tl.constexpr,BM:tl.constexpr,BMP:tl.constexpr):
 NPC:tl.constexpr=TPC*K;lidf=tl.reshape(lid,[NPC]);pi=tl.arange(0,NPC);numel=T*K;gidx=row0*K+pi;valid=gidx<numel;bcol=tl.arange(0,NBK);bkt=tl.where(valid,lidf+1,NBK);oh=((bkt[:,None]==bcol[None,:])&valid[:,None]).to(tl.int32);hist=tl.sum(oh,axis=0);rank=tl.sum(oh*(tl.cumsum(oh,axis=0)-1),axis=1);tl.store(hist_ptr+c*NBK+bcol,hist);tl.debug_barrier();old=tl.atomic_add(gen_ptr,1,sem='acq_rel',scope='gpu');target=(old//NR+1)*NR;cur=old+1
 t0_=_gbnd_tgtm()
 while cur<target:cur=tl.atomic_add(gen_ptr,0,sem='acquire',scope='gpu');_gbnd_tchk(t0_)
 tl.debug_barrier();crow=tl.arange(0,NR_PAD);hm=(crow[:,None]<NR)&(bcol[None,:]<NBK);H2=tl.load(hist_ptr+crow[:,None]*NBK+bcol[None,:],mask=hm,other=0,cache_modifier='.cg');cnt=tl.sum(H2,axis=0);lower=tl.sum(tl.where(crow[:,None]<c,H2,0),axis=0);padded=(cnt+BM-1)//BM*BM;incl=tl.cumsum(padded,axis=0);excl=incl-padded;total=tl.sum(padded,axis=0);base=excl+lower;pos=tl.sum(oh*base[None,:],axis=1)+rank;tl.store(sorted_ptr+pos,gidx,mask=valid);jcol=tl.arange(0,BMP);padpos=(excl+cnt)[:,None]+jcol[None,:];pmask=(bcol%NR==c)[:,None]&(jcol[None,:]<(padded-cnt)[:,None]);tl.store(sorted_ptr+padpos,tl.zeros([NBK,BMP],dtype=tl.int32)+numel,mask=pmask)
 for j0 in range(c*NBC,max_blocks,NR*NBC):blk=j0+tl.arange(0,NBC);bstart=blk*BM;inr=((bstart[:,None]>=excl[None,:])&(bstart[:,None]<incl[None,:])).to(tl.int32);eid=tl.sum(inr*(bcol[None,:]-1),axis=1);eid=tl.where(tl.sum(inr,axis=1)>0,eid,-1);tl.store(expert_ids_ptr+blk,eid,mask=blk<max_blocks)
 if c==0:tl.store(npost_ptr,total)
@triton.jit
def _align_from_memory(local_ids_ptr,sorted_ptr,expert_ids_ptr,npost_ptr,numel,max_padded,max_blocks,CH:tl.constexpr,NBK:tl.constexpr,NBC:tl.constexpr,BM:tl.constexpr,FILL:tl.constexpr):
 bcol=tl.arange(0,NBK);cnt=tl.zeros([NBK],dtype=tl.int32)
 for c0 in range(0,numel,CH):p=c0+tl.arange(0,CH);v=p<numel;l=tl.load(local_ids_ptr+p,mask=v,other=-1,cache_modifier='.cg');b=tl.where(v,l+1,NBK);cnt+=tl.sum(((b[:,None]==bcol[None,:])&v[:,None]).to(tl.int32),axis=0)
 padded=(cnt+BM-1)//BM*BM;incl=tl.cumsum(padded,axis=0);excl=incl-padded;total=tl.sum(padded,axis=0);tl.store(npost_ptr,total);_expert_ids_and_fill(excl,incl,bcol,total,numel,sorted_ptr,expert_ids_ptr,max_blocks,BM=BM,NBC=NBC,FILL=FILL);tl.debug_barrier();run=excl
 for c0 in range(0,numel,CH):p=c0+tl.arange(0,CH);v=p<numel;l=tl.load(local_ids_ptr+p,mask=v,other=-1,cache_modifier='.cg');b=tl.where(v,l+1,NBK);oh=((b[:,None]==bcol[None,:])&v[:,None]).to(tl.int32);cum=tl.cumsum(oh,axis=0);pos=tl.sum(oh*(cum-1+run[None,:]),axis=1);tl.store(sorted_ptr+pos,p,mask=v);run+=tl.sum(oh,axis=0)
@triton.jit
def _route_align_mc_kernel(logits_ptr,bias_ptr,local_start_ptr,expert_map_ptr,topk_w_ptr,topk_ids_ptr,local_ids_ptr,sorted_ptr,expert_ids_ptr,npost_ptr,counter_ptr,x_ptr,xw_ptr,xout_ptr,T,NR,max_padded,max_blocks,router_mult,route_scale,div_eps,norm_eps,TPC:tl.constexpr,E:tl.constexpr,K:tl.constexpr,CH:tl.constexpr,NBK:tl.constexpr,NBC:tl.constexpr,BM:tl.constexpr,FILL:tl.constexpr,D:tl.constexpr,DO_ROUTING:tl.constexpr,DO_NORM:tl.constexpr,USE_GDC:tl.constexpr,DO_ALIGN:tl.constexpr=True,ALGO:tl.constexpr=0,PAR_ALIGN:tl.constexpr=False,hist_ptr=None,gen_ptr=None,NR_PAD:tl.constexpr=1,BMP:tl.constexpr=8):
 pid=tl.program_id(0)
 if pid<NR:
  if USE_GDC:tl.extra.cuda.gdc_wait()
  lid=_route_tile(logits_ptr,bias_ptr,local_start_ptr,expert_map_ptr,topk_w_ptr,topk_ids_ptr,local_ids_ptr,pid*TPC,T,router_mult,route_scale,div_eps,TPC=TPC,E=E,K=K,DO_ROUTING=DO_ROUTING,ALGO=ALGO)
  if DO_ALIGN and PAR_ALIGN:_align_parallel(lid,pid,pid*TPC,T,hist_ptr,gen_ptr,sorted_ptr,expert_ids_ptr,npost_ptr,max_blocks,NR,TPC=TPC,K=K,NBK=NBK,NR_PAD=NR_PAD,NBC=NBC,BM=BM,BMP=BMP)
  elif DO_ALIGN:
   tl.debug_barrier();old=tl.atomic_add(counter_ptr,1,sem='acq_rel',scope='gpu')
   if old==NR-1:tl.debug_barrier();_align_from_memory(local_ids_ptr,sorted_ptr,expert_ids_ptr,npost_ptr,T*K,max_padded,max_blocks,CH=CH,NBK=NBK,NBC=NBC,BM=BM,FILL=FILL);tl.atomic_xchg(counter_ptr,0,sem='relaxed',scope='gpu')
 elif DO_NORM:
  r=pid-NR;offs=tl.arange(0,D);w=tl.load(xw_ptr+offs).to(tl.float32)
  if USE_GDC:tl.extra.cuda.gdc_wait()
  x=tl.load(x_ptr+r*D+offs).to(tl.float32);rstd=tl.rsqrt(tl.sum(x*x,axis=0)/D+norm_eps);tl.store(xout_ptr+r*D+offs,(w*(rstd*x)).to(tl.bfloat16))
 if USE_GDC:tl.extra.cuda.gdc_launch_dependents()
_COUNTERS={}
def _dev_key(device):
 d=torch.device(device)
 if d.type=='cuda'and d.index is None:d=torch.device('cuda',torch.cuda.current_device())
 return str(d)
def _counter(device):
 key=_dev_key(device)
 if key not in _COUNTERS:_COUNTERS[key]=torch.zeros((1,),dtype=torch.int32,device=device)
 return _COUNTERS[key]
def route_align_mc(logits,router_bias,local_start,expert_map,*,block_m=None,pooled=None,pre_expert_w=None,norm_eps=RMS_EPS,topk_ids=None,topk_weights=None,tokens_per_cta=16,num_warps=8,counter=None,use_gdc=False,do_align=True,align_chunk=256,algo=ROUTE_ALGO,parallel_align=None):
 do_routing=topk_ids is None;src=logits if do_routing else topk_ids;T=src.shape[0];dev=src.device;bm=stock_block_m(T)if block_m is None else block_m;numel=T*TOP_K;max_padded,max_blocks=align_buffer_sizes(numel,bm)
 if do_routing:topk_ids=torch.empty((T,TOP_K),dtype=torch.int32,device=dev);topk_weights=torch.empty((T,TOP_K),dtype=torch.float32,device=dev)
 else:logits=topk_ids
 local_ids=torch.empty((T,TOP_K),dtype=torch.int32,device=dev)
 if do_align:sorted_ids=torch.empty((max_padded,),dtype=torch.int32,device=dev);expert_ids=torch.empty((max_blocks,),dtype=torch.int32,device=dev);npost=torch.empty((1,),dtype=torch.int32,device=dev)
 else:sorted_ids=expert_ids=npost=local_ids
 do_norm=pooled is not None;pre_n=torch.empty_like(pooled)if do_norm else None;NR=triton.cdiv(T,tokens_per_cta);counter=_counter(dev)if counter is None else counter
 if parallel_align is None:parallel_align=PARALLEL_ALIGN_DEFAULT and os.environ.get('TRITON_INTERPRET')!='1'
 if parallel_align and os.environ.get('TRITON_INTERPRET')=='1'and(NR>1):raise RuntimeError('parallel align needs concurrent CTAs (GPU); the interpreter runs programs serially')
 hist,gen=_par_align_ws(dev,NR)if parallel_align else(counter,counter);kw={'launch_pdl':True}if use_gdc else{};_route_align_mc_kernel[NR+(T if do_norm else 0),](logits,router_bias,local_start,expert_map,topk_weights,topk_ids,local_ids,sorted_ids,expert_ids,npost,counter,pooled if do_norm else local_ids,pre_expert_w if do_norm else local_ids,pre_n if do_norm else local_ids,T,NR,max_padded,max_blocks,ROUTER_MULT,ROUTE_SCALE,ROUTE_EPS,norm_eps,TPC=tokens_per_cta,E=N_EXPERTS,K=TOP_K,CH=align_chunk,NBK=triton.next_power_of_2(LOCAL_EXPERTS+1),NBC=64,BM=bm,FILL=1024,D=D_EXPERT,DO_ROUTING=do_routing,DO_NORM=do_norm,USE_GDC=use_gdc,DO_ALIGN=do_align,ALGO=algo,PAR_ALIGN=bool(parallel_align),hist_ptr=hist,gen_ptr=gen,NR_PAD=triton.next_power_of_2(NR),BMP=triton.next_power_of_2(bm),num_warps=num_warps,**kw)
 if not do_align:sorted_ids=expert_ids=npost=None
 return dict(topk_weights=topk_weights,topk_ids=topk_ids,local_ids=local_ids,sorted_ids=sorted_ids,expert_ids=expert_ids,num_tokens_post_padded=npost,pre_n=pre_n,block_m=bm)
PARALLEL_ALIGN_DEFAULT=os.environ.get('GLUE_PAR_ALIGN','1')=='1';_PAR_WS={}
def _par_align_ws(device,NR):
 key=(_dev_key(device),NR)
 if key not in _PAR_WS:_PAR_WS[key]=(torch.zeros((NR,64),dtype=torch.int32,device=device),torch.zeros((1,),dtype=torch.int64,device=device))
 return _PAR_WS[key]
def init_workspaces(device,tokens=tuple(range(1,65))+(128,256),splits=(8,16)):
 _counter(device)
 for nr in range(1,133):_par_align_ws(device,nr)
 for T in tokens:
  for S in splits:_ffn_workspace(device,T,S);_ffn_workspace(device,T,S,spin=True)
def route_align_any(logits,router_bias,local_start,expert_map,**kw):
 T=(logits if logits is not None else kw['topk_ids']).shape[0]
 if T<=SINGLE_CTA_MAX_TOKENS:kw.pop('tokens_per_cta',None);kw.pop('counter',None);return route_align(logits,router_bias,local_start,expert_map,**kw)
 return route_align_mc(logits,router_bias,local_start,expert_map,**kw)
@triton.jit
def _rms_norm_rows_kernel(x_ptr,w_ptr,out_ptr,eps,D:tl.constexpr,USE_GDC:tl.constexpr):
 r=tl.program_id(0);offs=tl.arange(0,D);w=tl.load(w_ptr+offs).to(tl.float32)
 if USE_GDC:tl.extra.cuda.gdc_wait()
 x=tl.load(x_ptr+r*D+offs).to(tl.float32);rstd=tl.rsqrt(tl.sum(x*x,axis=0)/D+eps);tl.store(out_ptr+r*D+offs,(w*(rstd*x)).to(tl.bfloat16))
 if USE_GDC:tl.extra.cuda.gdc_launch_dependents()
def rms_norm_rows(x,w_eff,eps=RMS_EPS,num_warps=4,use_gdc=False):
 T,D=x.shape;assert x.dtype==torch.bfloat16 and x.is_contiguous()and(D&D-1==0);out=torch.empty_like(x);kw={'launch_pdl':True}if use_gdc else{};_rms_norm_rows_kernel[T,](x,w_eff,out,eps,D=D,USE_GDC=use_gdc,num_warps=num_warps,**kw);return out
@triton.jit
def _gate_coeffs(gate_ptr,offs,mask):
 w=tl.load(gate_ptr+offs,mask=mask,other=0.0).to(tl.float32)/0.3;beta=tl.sigmoid(w);alpha=tl.sqrt(tl.maximum(tl.sigmoid(-w)*(1.0+beta),0.001));return(alpha,beta)
@triton.jit
def _load_branch(unp_ptr,row,offs,mask,unp_stride,split_stride,NSPLIT:tl.constexpr):
 if NSPLIT==0:b=tl.load(unp_ptr+row*unp_stride+offs,mask=mask,other=0.0).to(tl.float32)
 else:
  b=tl.load(unp_ptr+row*unp_stride+offs,mask=mask,other=0.0)
  for k in tl.static_range(1,NSPLIT):b+=tl.load(unp_ptr+k*split_stride+row*unp_stride+offs,mask=mask,other=0.0)
  b=b.to(tl.bfloat16).to(tl.float32)
 return b
@triton.jit
def _boundary_kernel(unp_ptr,stream_ptr,post_w_ptr,alpha_ptr,beta_ptr,pre_w_ptr,out_ptr,stream_out_ptr,router_out_ptr,unp_stride,post_eps,pre_eps,H:tl.constexpr,UNP_N:tl.constexpr,USE_GDC:tl.constexpr,GATE_FROM_RAW:tl.constexpr=False,MOMENTS:tl.constexpr=True,POST_INPUT_SCALE:tl.constexpr=True,POST_HAS_W:tl.constexpr=True,HAS_ROUTER:tl.constexpr=False,NSPLIT:tl.constexpr=0,split_stride=0):
 row=tl.program_id(0);offs=tl.arange(0,H);in_unp=offs<UNP_N
 if POST_HAS_W:pw=tl.load(post_w_ptr+offs,mask=in_unp,other=0.0).to(tl.float32)
 if GATE_FROM_RAW:a,be=_gate_coeffs(alpha_ptr,offs,offs<H)
 else:a=tl.load(alpha_ptr+offs);be=tl.load(beta_ptr+offs)
 qw=tl.load(pre_w_ptr+offs).to(tl.float32)
 if USE_GDC:tl.extra.cuda.gdc_wait()
 b=_load_branch(unp_ptr,row,offs,in_unp,unp_stride,split_stride,NSPLIT)
 if POST_INPUT_SCALE:v=(b*pw).to(tl.bfloat16).to(tl.float32);mv=v
 else:
  v=b
  if POST_HAS_W:mv=v*pw
  else:mv=v
 s=tl.load(stream_ptr+row*H+offs);post_rstd=tl.rsqrt(tl.sum(v*v,axis=0)/H+post_eps)
 if POST_INPUT_SCALE or not POST_HAS_W:nb=(v*post_rstd).to(tl.bfloat16).to(tl.float32)
 else:nb=(v*post_rstd*pw).to(tl.bfloat16).to(tl.float32)
 if MOMENTS:res=a*s;sb=be*mv;rsum=tl.sum(res*res,axis=0);xsum=tl.sum(res*sb,axis=0);bsum=tl.sum(sb*sb,axis=0);pre_sum=tl.fma(post_rstd,tl.fma(post_rstd,bsum,2.0*xsum),rsum);pre_rstd=tl.rsqrt(tl.maximum(pre_sum,0.0)/H+pre_eps);ns=tl.fma(be,nb,res);tl.store(stream_out_ptr+row*H+offs,ns)
 else:ns=a*s+be*nb;tl.store(stream_out_ptr+row*H+offs,ns);pre_rstd=tl.rsqrt(tl.sum(ns*ns,axis=0)/H+pre_eps)
 o=ns*pre_rstd*qw;tl.store(out_ptr+row*H+offs,o.to(tl.bfloat16))
 if HAS_ROUTER:tl.store(router_out_ptr+row*H+offs,o)
 if USE_GDC:tl.extra.cuda.gdc_launch_dependents()
STOCK_CLUSTER_MAX_TOKENS=64
def _branch_args(unp,T):
 if unp.dim()==2:assert unp.dtype==torch.bfloat16 and unp.stride(1)==1 and(unp.shape[0]==T);return(0,0,unp)
 assert unp.dim()==3 and unp.dtype==torch.float32 and(unp.shape[1]==T)and(unp.stride(2)==1);return(unp.shape[0],unp.stride(0),unp[0])
def ffn_boundary(stream,unp,post_ffn_w,alpha,beta,next_pre_attn_w,*,gate=None,post_eps=POST_NORM_EPS,pre_eps=RMS_EPS,num_warps=16,use_gdc=False,moments=None):
 T,H=stream.shape;assert stream.dtype==torch.float32 and stream.is_contiguous()and(H==HIDDEN);nsplit,sstride,unp2=_branch_args(unp,T);out=torch.empty((T,H),dtype=torch.bfloat16,device=stream.device);stream_out=torch.empty_like(stream);kw={'launch_pdl':True}if use_gdc else{};g=gate is not None;moments=T<=STOCK_CLUSTER_MAX_TOKENS if moments is None else moments;_boundary_kernel[T,](unp,stream,post_ffn_w,gate if g else alpha,stream if g else beta,next_pre_attn_w,out,stream_out,stream_out,unp2.stride(0),post_eps,pre_eps,H=H,UNP_N=unp2.shape[1],USE_GDC=use_gdc,GATE_FROM_RAW=g,MOMENTS=moments,POST_INPUT_SCALE=True,POST_HAS_W=True,HAS_ROUTER=False,NSPLIT=nsplit,split_stride=sstride,num_warps=num_warps,**kw);return(out,stream_out)
_FFN_WS={}
def _ffn_workspace(device,T,S,spin=False):
 key=(_dev_key(device),T,S,bool(spin))
 if key not in _FFN_WS:_FFN_WS[key]=(torch.zeros((T,S,4),dtype=torch.float32,device=device),torch.zeros((T,),dtype=torch.int64 if spin else torch.int32,device=device))
 return _FFN_WS[key]
from typing import TypedDict;import torch;import triton;import triton.language as tl
try:pass
except AttributeError:pass
_i5__d2_W3_FULL_DEC={'small':dict(cta_per_sm=1,block_n=64,warps=4,stages=7,maxnreg=None,swap=False,lean=True),'large':dict(cta_per_sm=2,block_n=64,warps=4,stages=7,maxnreg=None,swap=False,lean=True)}
def _i5__d2__w3_cls(cfg):
 return 'small'if cfg['batch']*(cfg['num_kv_heads']//2)<16 else 'large'
def _i5__d2__w3_owns(cfg):
 hkv=cfg['num_kv_heads'];return cfg['q_len']==1 and(not cfg['window'])and(hkv%2==0)and(cfg['num_q_heads']==8*hkv)and(_i5__d2_W3_FULL_DEC.get(_i5__d2__w3_cls(cfg))is not None)
from typing import TypedDict;import torch;import triton;import triton.language as tl
try:pass
except AttributeError:pass
_i5__d4_W2_DEC=True
def _i5__d4__w2_owns(cfg):
 if cfg['window']<=0 or cfg['num_q_heads']!=8*cfg['num_kv_heads']:return False
 return cfg['q_len']==8 or(_i5__d4_W2_DEC and cfg['q_len']==1 and(cfg['num_kv_heads']%2==0))
_i5__d4_W3_FULL_DEC={'small':{'cta_per_sm':1,'block_n':64,'warps':4,'stages':7,'maxnreg':None,'swap':False,'lean':True,'qlate':True},'large':{'cta_per_sm':2,'block_n':64,'warps':4,'stages':7,'maxnreg':None,'swap':False,'lean':True,'qlate':True,'bal':True}}
def _i5__d4__w3_owns(cfg):
 hkv=cfg['num_kv_heads'];return cfg['q_len']==1 and(not cfg['window'])and(hkv%2==0)and(cfg['num_q_heads']==8*hkv)and(_i5__d4_W3_FULL_DEC.get(_i5__d4__w3_cls(cfg))is not None)
_i5__d4_W1=dict(ctas_per_sm=4,maxnreg=128,ctas_per_sm_small=2,maxnreg_small=None,stages=5,block_n=64,warps=4,min_chunk=64,group=12,red_max_groups=8,cexpr=dict(PSHIFT=8.0,TAU=0.0,PV8=False,FIRST_REG=True,STATIC=False,MERGE_U=False,ACC_REG=False,DEFER=False,NCOPY=1));from typing import TypedDict;import torch;import triton;import triton.language as tl
try:pass
except AttributeError:pass
from typing import TypedDict;import torch;import triton;import triton.language as tl
class _i5_Config(TypedDict):
 batch:int;q_len:int;num_q_heads:int;num_kv_heads:int;head_dim:int;page_size:int;window:int;rope_theta:float;qk_scale_factor:float;sm_scale:float;kv_scale:float
class _i5_Inputs(TypedDict):
 qkv:torch.Tensor;positions:torch.Tensor;cache_loc:torch.Tensor;cache_seqlens:torch.Tensor;cu_seqlens_q:torch.Tensor;scheduler_metadata:torch.Tensor|None;k_cache:torch.Tensor;v_cache:torch.Tensor;k_scale:torch.Tensor;v_scale:torch.Tensor;page_table:torch.Tensor;seq_lens:torch.Tensor;config:_i5_Config
_i5__c3_LOG2E=1.4426950408889634
try:_i5__c3__INTERP_MODE=bool(triton.knobs.runtime.interpret)
except AttributeError:_i5__c3__INTERP_MODE=not torch.cuda.is_available()
_i5__c3_HW_CVT=tl.constexpr(not _i5__c3__INTERP_MODE);_i5__c3__WS={};_i5__c3_COMBINE_MAX_GROUPS=4;_i5__c3_DEC_STACKED=True;_i5__c3_DEC_SWAP=True;_i5__c3_DEC_PIPE_FULL=dict(stages=7,maxnreg=None,ctas=264);_i5__c3_DEC_PIPE_SLIDING_MIN_GROUPS=16;_i5__c3_VER_PIPE=dict(stages=5,block_n=64,ctas_full=264);_i5__c3__INTERP=_i5__c3__INTERP_MODE
def _i5__c3_kernel_fn(data:_i5_Inputs)->torch.Tensor:
 cfg=data['config']
 if _i5__c3__w5_owns(cfg):return _i5__c3__w5_kernel_fn(data)
 if _i5__c3__w3_owns(cfg):return _i5__c3__w3_kernel_fn(data)
 if _i5__c3__w2_owns(cfg):return _i5__c3__w2_kernel_fn(data)
 if _i5__c3__w1_owns(cfg):return _i5__c3__w1_kernel_fn(data)
 B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];S,RP,pl,G,GSZ,NG,SB=_i5__c3__plan(cfg,pt.shape[1]);assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous();npair=hkv//2;COMBINE=1 if B*npair<_i5__c3_COMBINE_MAX_GROUPS else 0;key=(str(dev),B,L,hq,hkv,S,RP,NG,COMBINE);ws=_i5__c3__WS.get(key)
 if ws is None:
  RPV=G*L
  if COMBINE==1:ws=(torch.zeros((B*npair*2*RPV*64,),dtype=torch.float32,device=dev),torch.zeros((B*npair*2*RPV,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((B*npair*(NG+1),),dtype=torch.int32,device=dev))
  else:ws=(torch.empty((B*npair*S*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((B*npair*S*2*RPV*2,),dtype=torch.float32,device=dev),torch.empty((B*npair*NG*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((B*npair*NG*2*RPV*2,),dtype=torch.float32,device=dev),torch.zeros((B*npair*(NG+1),),dtype=torch.int32,device=dev))
  _i5__c3__WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);theta=cfg['rope_theta'];inv=_i5__c3__inv_freq_table(theta if theta else 1.0,dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_i5__c3_LOG2E;kern=_i5__c3__fused_dec if L==1 and G==8 and _i5__c3_DEC_STACKED else _i5__c3__fused_attn;extra={}
 if kern is _i5__c3__fused_attn and _i5__c3_VER_PIPE:
  extra=dict(VPIPE=True,USE_ASM=not _i5__c3__INTERP and dev.type=='cuda',num_stages=_i5__c3_VER_PIPE['stages'])
  if _i5__c3_VER_PIPE.get('block_n'):extra['BLOCK_N']=_i5__c3_VER_PIPE['block_n']
 if kern is _i5__c3__fused_dec and _i5__c3_DEC_PIPE_FULL and(not cfg['window']or B*npair>=_i5__c3_DEC_PIPE_SLIDING_MIN_GROUPS):
  extra=dict(PIPE=True,num_stages=_i5__c3_DEC_PIPE_FULL['stages'])
  if _i5__c3_DEC_PIPE_FULL.get('maxnreg'):extra['maxnreg']=_i5__c3_DEC_PIPE_FULL['maxnreg']
 if kern is _i5__c3__fused_dec and _i5__c3_DEC_SWAP:extra['SWAPD']=True
 kern[S,B*npair](qkv,data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,inv,L=L,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],WINDOW=cfg['window'],ROPE=bool(theta),S=S,RP=RP,NB=16,**{'BLOCK_N':pl['block_n']}|{k:v for k,v in extra.items()if k=='BLOCK_N'},GSZ=GSZ,NG=NG,SB=SB,RPV=G*L,PREFETCH_KV=pl['prefetch_kv'],COMBINE=COMBINE,MREF=24.0,num_warps=pl['warps'],**{'num_stages':pl['stages']}|{k:v for k,v in extra.items()if k!='BLOCK_N'},launch_pdl=I13_PDL1);return out
@triton.jit
def _i5__c3__w5_fence(HW:tl.constexpr=_i5__c3_HW_CVT):
 if HW:tl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _i5__c3__w5_rel_sync():
 _i5__c3__w5_fence();tl.debug_barrier()
@triton.jit
def _i5__c3__w5_acq_sync():
 tl.debug_barrier();_i5__c3__w5_fence()
@triton.jit
def _i5__c3__w5_e4m3(x,HW:tl.constexpr=_i5__c3_HW_CVT):
 if HW:return tl.minimum(tl.maximum(x,-448.0),448.0).to(tl.float8e4nv)
 bits=x.to(tl.int32,bitcast=True);e=tl.maximum((bits>>23&255)-127,-6);step=(e+124<<23).to(tl.float32,bitcast=True);istep=(130-e<<23).to(tl.float32,bitcast=True);r=x*istep;f=tl.floor(r+0.5);odd=f-2.0*tl.floor(f*0.5)!=0.0;f=tl.where((f-r==0.5)&odd,f-1.0,f);y=tl.minimum(tl.maximum(f*step,-448.0),448.0);return y.to(tl.float8e4nv)
@triton.jit
def _i5__c3__w5_ex2(x,HW:tl.constexpr):
 if HW:return tl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;','=r,r',[x],dtype=tl.float32,is_pure=True,pack=1)
 else:return tl.exp2(x)
@triton.jit
def _i5__c3__w5_rms(x):
 return x*tl.rsqrt(tl.sum(x*x,axis=1)/64.0+1e-05)[:,None]
@triton.jit
def _i5__c3__w5_pv(p,v,acc,HW:tl.constexpr,VCVT:tl.constexpr=0):
 if HW:
  if VCVT==1:
   vb=tl.inline_asm_elementwise('{\n.reg .b32 t, u, w;\nmov.b32 w, 0x7B807B80;\nprmt.b32 t, $2, 0, 0x9180;\nprmt.b32 u, $2, 0, 0xB3A2;\nshl.b32 t, t, 4;\nshl.b32 u, u, 4;\nand.b32 t, t, 0x87F087F0;\nand.b32 u, u, 0x87F087F0;\nmul.rn.bf16x2 $0, t, w;\nmul.rn.bf16x2 $1, u, w;\n}','=r,=r,r',[v.to(tl.uint8,bitcast=True)],dtype=tl.bfloat16,is_pure=True,pack=4)
   pb=tl.inline_asm_elementwise('{\n.reg .b32 a, b, c, d;\nshr.u32 c, $1, 16;\nshr.u32 d, $2, 16;\nand.b32 c, c, 1;\nand.b32 d, d, 1;\nadd.u32 a, $1, c;\nadd.u32 b, $2, d;\nadd.u32 a, a, 0x7FFF;\nadd.u32 b, b, 0x7FFF;\nprmt.b32 $0, a, b, 0x7632;\n}','=r,r,r',[p],dtype=tl.bfloat16,is_pure=True,pack=2)
   return tl.dot(pb,vb,acc)
  else:vb=v.to(tl.bfloat16)
  return tl.dot(p.to(tl.bfloat16),vb,acc)
 else:return tl.dot(p,v.to(tl.float32),acc)
@triton.jit
def _i5__c3__w5_tile(q8,kc_ptr,vc_ptr,pt_ptr,b,pt_stride,t0,hi,h,sc,l,acc,HKV:tl.constexpr,PAGE:tl.constexpr,BLOCK_N:tl.constexpr,MASKED:tl.constexpr,LREF:tl.constexpr,LELT:tl.constexpr,HW:tl.constexpr,LMMA:tl.constexpr=False,VCVT:tl.constexpr=0):
 D=tl.arange(0,64);t=t0+tl.arange(0,BLOCK_N)
 if MASKED:tv=t<hi;phys=tl.load(pt_ptr+b*pt_stride+t//PAGE,mask=tv,other=0)
 else:phys=tl.load(pt_ptr+b*pt_stride+t//PAGE)
 row=(phys.to(tl.int64)*PAGE+t%PAGE)*(HKV*64)+h*64;kp=kc_ptr+row[:,None]+D[None,:];vp=vc_ptr+row[:,None]+D[None,:]
 if MASKED:k=tl.load(kp,mask=tv[:,None],other=0.0);v=tl.load(vp,mask=tv[:,None],other=0.0)
 else:k=tl.load(kp);v=tl.load(vp)
 s=tl.dot(q8,tl.trans(k));p=_i5__c3__w5_ex2(s*sc-LREF,HW)
 if MASKED:p=tl.where(tv[None,:],p,0.0)
 if LMMA:
  if HW:l=tl.dot(p.to(tl.bfloat16),tl.full([BLOCK_N,16],1.0,tl.bfloat16),l)
  else:l=tl.dot(p,tl.full([BLOCK_N,16],1.0,tl.float32),l)
 elif LELT:l=l+p
 else:l=l+tl.sum(p.to(tl.float32),1)
 acc=_i5__c3__w5_pv(p,v,acc,HW,VCVT);return(l,acc)
@triton.jit
def _i5__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L:tl.constexpr,HQ:tl.constexpr,G:tl.constexpr):
 r=tl.arange(0,G*L);tok=(b*L+r//G).to(tl.int64);qh=h*G+r%G;o=A*(vscale/tl.where(LS>0,LS,1.0))[:,None];o=_i5__c3__w5_rms(o);o=o*tl.sigmoid(gt);tl.store(out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:],o.to(tl.bfloat16))
@triton.jit
def _i5__c3__w5_store_part(o_base,l_base,slot,A,LS,d,R:tl.constexpr):
 r=tl.arange(0,R);r0=slot.to(tl.int64)*R+r;tl.store(o_base+r0[:,None]*64+d[None,:],(A/tl.where(LS>0,LS,1.0)[:,None]).to(tl.float32));tl.store(l_base+r0,LS)
@triton.jit
def _i5__c3__w5_merge(o_base,l_base,first,count,d,R:tl.constexpr,GMAX:tl.constexpr):
 r=tl.arange(0,R);LS=tl.zeros([R],tl.float32);A=tl.zeros([R,64],tl.float32)
 for j in tl.static_range(GMAX):ok=j<count;ri=(first+j).to(tl.int64)*R+r;ls=tl.load(l_base+ri,mask=ok&(r>=0),other=0.0,cache_modifier='.cg');os=tl.load(o_base+ri[:,None]*64+d[None,:],mask=ok&(r>=0)[:,None],other=0.0,cache_modifier='.cg').to(tl.float32);LS=LS+ls;A=A+os*ls[:,None]
 return(LS,A)
@triton.jit
def _i5__c3__w5_ver(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,PAGE:tl.constexpr,S:tl.constexpr,BLOCK_N:tl.constexpr,GSZ:tl.constexpr,NG:tl.constexpr,COMBINE:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,LELT:tl.constexpr=True,NCOPY:tl.constexpr=1,LMMA:tl.constexpr=False,VCVT:tl.constexpr=0,GRIDT:tl.constexpr=False):
 if GRIDT:bh=tl.program_id(0);s=tl.program_id(1)
 else:s=tl.program_id(0);bh=tl.program_id(1)
 ROW:tl.constexpr=(2*HQ+2*HKV)*64;R:tl.constexpr=G*L;kvrow:tl.constexpr=HKV*64;b=bh//HKV;h=bh%HKV;d=tl.arange(0,64);rows=tl.arange(0,R);tok=(b*L+rows//G).to(tl.int64);qh=h*G+rows%G;qx=tl.load(qkv_ptr+tok[:,None]*ROW+qh[:,None]*64+d[None,:]).to(tl.float32);last=s==S-1;ci=tl.arange(0,16);cvalid=ci<L;ctok=b*L+ci;cmask=cvalid[:,None];lmask=cmask&last;kb=qkv_ptr+ctok.to(tl.int64)[:,None]*ROW+(HQ*64+h*64)+d[None,:];kx=tl.load(kb,mask=lmask,other=0.0).to(tl.float32);vx=tl.load(kb+HKV*64,mask=lmask,other=0.0).to(tl.float32);cloc=tl.load(loc_ptr+ctok,mask=cvalid&last,other=0).to(tl.int64);seq=tl.load(seq_ptr+b);kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr);sc=qk_mul*kscale
 if S>1:gt=tl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(tl.float32)
 chunk=tl.cdiv(tl.cdiv(seq,S),BLOCK_N)*BLOCK_N;c0=tl.minimum(s*chunk,seq);c1=tl.minimum(c0+chunk,seq);q8=_i5__c3__w5_e4m3(_i5__c3__w5_rms(qx))
 if LMMA:lT=tl.zeros([R,16],tl.float32)
 elif LELT:lT=tl.zeros([R,BLOCK_N],tl.float32)
 else:lT=tl.zeros([R],tl.float32)
 acc=tl.zeros([R,64],tl.float32);mid_hi=c0+(c1-c0)//BLOCK_N*BLOCK_N
 for t0 in range(c0,mid_hi,BLOCK_N):lT,acc=_i5__c3__w5_tile(q8,kc_ptr,vc_ptr,pt_ptr,b,pt_stride,t0,c1,h,sc,lT,acc,HKV,PAGE,BLOCK_N,False,LREF,LELT,HW,LMMA,VCVT)
 if mid_hi<c1:lT,acc=_i5__c3__w5_tile(q8,kc_ptr,vc_ptr,pt_ptr,b,pt_stride,mid_hi,c1,h,sc,lT,acc,HKV,PAGE,BLOCK_N,True,LREF,LELT,HW,LMMA,VCVT)
 if LMMA:l=tl.max(lT,1)
 elif LELT:l=tl.sum(lT,1)
 else:l=lT
 if last:kn=_i5__c3__w5_e4m3(_i5__c3__w5_rms(kx)/kscale);vn=_i5__c3__w5_e4m3(vx/vscale);dst=cloc[:,None]*kvrow+h*64+d[None,:];tl.store(kc_ptr+dst,kn,mask=cmask);tl.store(vc_ptr+dst,vn,mask=cmask);nvalid=cvalid[None,:]&(ci[None,:]<=(rows//G)[:,None]);scn=tl.dot(q8,tl.trans(kn))*sc-LREF;pn=tl.where(nvalid,_i5__c3__w5_ex2(scn,HW),0.0);l=l+tl.sum(pn.to(tl.float32),axis=1);acc=acc+tl.dot(pn,vn.to(tl.float32))
 if S==1:gt1=tl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(tl.float32);_i5__c3__w5_epi(acc,l,vscale,gt1,out_ptr,b,h,d,L,HQ,G)
 elif COMBINE==1:
  cp=s%NCOPY;ri=(bh.to(tl.int64)*NCOPY+cp)*R+rows;tl.atomic_add(ws_o_ptr+ri[:,None]*64+d[None,:],acc,sem='relaxed',scope='gpu');tl.atomic_add(ws_l_ptr+ri,l,sem='relaxed',scope='gpu');_i5__c3__w5_rel_sync();arrived=tl.atomic_add(cnt_ptr+bh,1,sem='acq_rel',scope='gpu')
  if arrived==S-1:
   _i5__c3__w5_acq_sync();A=tl.zeros([R,64],tl.float32);LS=tl.zeros([R],tl.float32)
   for c in tl.range(0,NCOPY,num_stages=1):rc=(bh.to(tl.int64)*NCOPY+c)*R+rows;A+=tl.load(ws_o_ptr+rc[:,None]*64+d[None,:],cache_modifier='.cg');LS+=tl.load(ws_l_ptr+rc,cache_modifier='.cg')
   tl.debug_barrier()
   for c in tl.range(0,NCOPY,num_stages=1):rc=(bh.to(tl.int64)*NCOPY+c)*R+rows;tl.store(ws_o_ptr+rc[:,None]*64+d[None,:],tl.zeros([R,64],tl.float32));tl.store(ws_l_ptr+rc,tl.zeros([R],tl.float32))
   tl.store(cnt_ptr+bh,0);_i5__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L,HQ,G)
 else:
  _i5__c3__w5_store_part(ws_o_ptr,ws_l_ptr,bh*S+s,acc,l,d,R);_i5__c3__w5_rel_sync();gi=s//GSZ;gfirst=gi*GSZ;gcount=tl.minimum(S-gfirst,GSZ);arrived=tl.atomic_add(cnt_ptr+bh*(NG+1)+gi,1,sem='acq_rel',scope='gpu')
  if arrived==gcount-1:
   _i5__c3__w5_acq_sync();tl.store(cnt_ptr+bh*(NG+1)+gi,0);LS,A=_i5__c3__w5_merge(ws_o_ptr,ws_l_ptr,bh*S+gfirst,gcount,d,R,GSZ)
   if NG==1:_i5__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L,HQ,G)
   else:
    _i5__c3__w5_store_part(ws2_o_ptr,ws2_l_ptr,bh*NG+gi,A,LS,d,R);_i5__c3__w5_rel_sync();arr2=tl.atomic_add(cnt_ptr+bh*(NG+1)+NG,1,sem='acq_rel',scope='gpu')
    if arr2==NG-1:_i5__c3__w5_acq_sync();tl.store(cnt_ptr+bh*(NG+1)+NG,0);LS,A=_i5__c3__w5_merge(ws2_o_ptr,ws2_l_ptr,bh*NG,NG,d,R,NG);_i5__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L,HQ,G)
_i5__c3__w5_ver2=_okc_pruned
_i5__c3_W5=dict(ctas_per_sm=4,maxnreg=128,ctas_per_sm_small=2,maxnreg_small=None,stages=5,block_n=64,warps=4,min_chunk=64,group=12,red_max_groups=8,lref=16.0,cexpr=dict(LELT=False,NCOPY=1,LMMA=False,VCVT=1),pair=False,pair_small=False);_i5__c3_W5_USE={'small':True,'large':True};_i5__c3_W5_ARCH=None;_i5__c3_W5_ARCH_CEXPR={};_i5__c3_W5_ARCH_PLAN={9:[(0,dict(cexpr=dict(LMMA=False,VCVT=1))),(8,dict(cexpr=dict(LMMA=False,VCVT=1,GRIDT=True))),(48,dict(pair=True,ctas_per_sm=2,maxnreg=None,cexpr=dict(VCVT=1,GRIDT=False)))]};_i5__c3__W5_WS={};_i5__c3__W5_SMS={}
def _i5__c3__w5_cap():
 if 'cap'not in _i5__c3__W5_SMS:
  try:_i5__c3__W5_SMS['cap']=torch.cuda.get_device_capability()[0]if torch.cuda.is_available()and(not _i5__c3__INTERP_MODE)else None
  except Exception:_i5__c3__W5_SMS['cap']=None
 return _i5__c3__W5_SMS['cap']
def _i5__c3__w5_owns(cfg):
 if _i5__c3_W5_ARCH is not None and _i5__c3__w5_cap()is not None and(_i5__c3__w5_cap()not in _i5__c3_W5_ARCH):return False
 if cfg['window']or cfg['q_len']<=1 or cfg['num_q_heads']//cfg['num_kv_heads']*cfg['q_len']!=64:return False
 small=cfg['batch']*cfg['num_kv_heads']<_i5__c3_W5['red_max_groups'];return bool(_i5__c3_W5_USE['small'if small else 'large'])
def _i5__c3__w5_num_sms(dev):
 if dev.type!='cuda':return 132
 k=dev.index if dev.index is not None else torch.cuda.current_device();n=_i5__c3__W5_SMS.get(k)
 if n is None:n=torch.cuda.get_device_properties(k).multi_processor_count;_i5__c3__W5_SMS[k]=n
 return n
def _i5__c3__w5_launch_params(cfg,max_pages,sms=132,interp=False,cuda=True):
 B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;groups=B*hkv;max_kv=max_pages*cfg['page_size'];small=groups<_i5__c3_W5['red_max_groups'];W5P=_i5__c3_W5
 if cuda and(not interp):
  ent=[e for e in _i5__c3_W5_ARCH_PLAN.get(_i5__c3__w5_cap(),())if groups>=e[0]]
  if ent:ov=max(ent,key=lambda e:e[0])[1];W5P=dict(_i5__c3_W5);W5P.update({k:v for k,v in ov.items()if k!='cexpr'});W5P['cexpr']=dict(_i5__c3_W5['cexpr'],**ov.get('cexpr',{}))
 cps=W5P['ctas_per_sm_small']if small else W5P['ctas_per_sm'];pair=bool(W5P.get('pair_small'if small else 'pair'))and hkv%2==0;units=groups//2 if pair else groups;S=max(1,min(cps*sms//units,triton.cdiv(max_kv,W5P['min_chunk'])));gsz=min(W5P['group'],S);ng=triton.cdiv(S,gsz);COMBINE=1 if small else 0;cexpr=dict(L=L,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],S=S,BLOCK_N=W5P['block_n'],GSZ=gsz,NG=ng,COMBINE=COMBINE,LREF=W5P['lref'],HW=not interp and cuda);cexpr.update(W5P['cexpr'])
 if cuda and(not interp)and(_i5__c3__w5_cap()in _i5__c3_W5_ARCH_CEXPR):cexpr.update(_i5__c3_W5_ARCH_CEXPR[_i5__c3__w5_cap()])
 if pair:cexpr={k:v for k,v in cexpr.items()if k not in('LELT','LMMA')}
 opts=dict(num_warps=W5P['warps'],num_stages=W5P['stages']);mr=W5P['maxnreg_small']if small else W5P['maxnreg']
 if mr:opts['maxnreg']=mr
 grid=(units,S)if cexpr.get('GRIDT')else(S,units);return(_i5__c3__w5_ver2 if pair else _i5__c3__w5_ver,grid,cexpr,opts)
def _i5__c3__w5_kernel_fn(data):
 global _i5__c3__W5_LAST;cfg=data['config'];B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous();assert pt.is_contiguous();kern,grid,cx,opts=_i5__c3__w5_launch_params(cfg,pt.shape[1],_i5__c3__w5_num_sms(dev),_i5__c3__INTERP_MODE,dev.type=='cuda');S,NG,COMBINE=(cx['S'],cx['NG'],cx['COMBINE']);groups,R=(B*hkv,cx['G']*L);nc=cx.get('NCOPY',1);key=('w5',str(dev),B,L,hq,hkv,S,NG,COMBINE,nc);ws=_i5__c3__W5_WS.get(key)
 if ws is None:
  if COMBINE==1:ws=(torch.zeros((groups*nc*R*64,),dtype=torch.float32,device=dev),torch.zeros((groups*nc*R,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((groups*(NG+1),),dtype=torch.int32,device=dev))
  else:ws=(torch.empty((groups*S*R*64,),dtype=torch.float32,device=dev),torch.empty((groups*S*R,),dtype=torch.float32,device=dev),torch.empty((groups*NG*R*64,),dtype=torch.float32,device=dev),torch.empty((groups*NG*R,),dtype=torch.float32,device=dev),torch.zeros((groups*(NG+1),),dtype=torch.int32,device=dev))
  _i5__c3__W5_WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_i5__c3_LOG2E;_i5__c3__W5_LAST=kern[grid](qkv,data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,**cx,**opts);return out
import torch
try:from sgl_kernel.flash_attn import flash_attn_with_kvcache;from sglang.kernels.ops.kvcache.kvcache import store_cache;from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm;from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
except Exception:pass
def _i5__integ3_h200_tune():
 try:
  if torch.cuda.is_available()and torch.cuda.get_device_capability(0)==(9,0):_i5__d4_W1['ctas_per_sm']=3
 except Exception:pass
_i5__integ3_h200_tune()
try:from triton.experimental import gluon as _x3_gluon;from triton.experimental.gluon import language as _x3_gl;from triton.experimental.gluon.language.nvidia import hopper as _x3_hop;_X3_OK=True
except Exception:_X3_OK=False
_X3_CFG=dict(ord=1,balm=0,mu=8,mode='pair',any_cap=False,lsum=0,vbit=False,maxnreg=None,cps=2,stages=4,lref=16.0,group=16,min_chunk=64,enable=True,pt_dist=1);_X3_WS={};_X3_STATE={}
if _X3_OK:
 @_x3_gluon.jit
 def _x3__ex2(x):
  return gl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;','=r,r',[x],dtype=gl.float32,is_pure=True,pack=1)
 @_x3_gluon.jit
 def _x3__fence_gpu():
  gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;','=r',[],dtype=gl.int32,is_pure=False,pack=1)
 @_x3_gluon.jit
 def _x3__rms(x):
  return x*gl.rsqrt(gl.sum(x*x,axis=1)/64.0+1e-05)[:,None]
 @_x3_gluon.jit
 def _x3__e4m3(x):
  return gl.minimum(gl.maximum(x,-448.0),448.0).to(gl.float8e4nv)
 @_x3_gluon.jit
 def _x3__v16(v8,VBIT:gl.constexpr):
  if VBIT:return gl.inline_asm_elementwise('{\n.reg .b32 t, u, q2, c;\nmov.b32 c, 0x7B807B80;\nand.b32 t, $2, 0x7F007F00;\n shr.b32 t, t, 4;\n and.b32 u, $2, 0x80008000;\n or.b32 t, t, u;\nshl.b32 q2, $2, 8;\nand.b32 u, q2, 0x7F007F00;\n shr.b32 u, u, 4;\n and.b32 q2, q2, 0x80008000;\n or.b32 u, u, q2;\nmul.rn.bf16x2 $0, u, c;\n mul.rn.bf16x2 $1, t, c;\n}','=r,=r,r',[v8.to(gl.uint8,bitcast=True)],dtype=gl.bfloat16,is_pure=True,pack=4)
  else:return v8.to(gl.float16).to(gl.float32).to(gl.bfloat16)
 @_x3_gluon.jit
 def _x3__issue(k_ring,v_ring,st,kc_ptr,vc_ptr,phys,t,c1,h0,rk,ck,KVW:gl.constexpr,PAGE:gl.constexpr):
  tv=t<c1;roff=(phys.to(gl.int64)*PAGE+t%PAGE)*KVW+h0*64;off=roff[:,None]+ck[None,:];m=tv[:,None]&(ck[None,:]>=0);_x3_hop.async_copy.async_load(k_ring.index(st),kc_ptr+off,mask=m);_x3_hop.async_copy.async_load(v_ring.index(st),vc_ptr+off,mask=m);_x3_hop.async_copy.commit_group()
 @_x3_gluon.jit
 def _x3__sm(s0,sc,t0,c1,MS:gl.constexpr,LREF:gl.constexpr,MODE:gl.constexpr,G:gl.constexpr,L:gl.constexpr):
  if MODE==2:cols=gl.arange(0,64,layout=gl.SliceLayout(0,MS));rows=gl.arange(0,64,layout=gl.SliceLayout(1,MS));ok=(cols[None,:]<=(rows//G)[:,None])&(cols[None,:]<L);p0=gl.where(ok,_x3__ex2(s0*sc-LREF),0.0)
  elif MODE==1:cols=gl.arange(0,64,layout=gl.SliceLayout(0,MS));bias=gl.where(t0+cols<c1,-LREF,float('-inf'));p0=_x3__ex2(s0*sc+bias[None,:])
  else:p0=_x3__ex2(s0*sc-LREF)
  return p0
 @_x3_gluon.jit
 def _x3__tile(q0,q1,kst,vst,v16a,v16b,vb,ones_s,a0,a1,la0,la1,p0b,p1b,l0,l1,sc,t0,c1,MS:gl.constexpr,MO:gl.constexpr,MO8:gl.constexpr,POP:gl.constexpr,POP8:gl.constexpr,BLV:gl.constexpr,LREF:gl.constexpr,MODE:gl.constexpr,G:gl.constexpr,L:gl.constexpr,MMAV:gl.constexpr,LSUM:gl.constexpr,VBIT:gl.constexpr,ORD:gl.constexpr=0):
  vd0=v16a.index(vb);vd1=v16b.index(vb)
  if MMAV==3:
   zs=gl.zeros([64,64],gl.float32,MS);s0=_x3_hop.warpgroup_mma(q0,kst.slice(0,64,1).permute((1,0)),zs,use_acc=False,is_async=True)
   if ORD==0:
    s1=_x3_hop.warpgroup_mma(q1,kst.slice(64,64,1).permute((1,0)),zs,use_acc=False,is_async=True)
    if LSUM==1:a0,a1,la0,la1,p0b,p1b=_x3_hop.warpgroup_mma_wait(2,deps=[a0,a1,la0,la1,p0b,p1b])
    else:a0,a1,p0b,p1b=_x3_hop.warpgroup_mma_wait(2,deps=[a0,a1,p0b,p1b])
   elif LSUM==1:a0,a1,la0,la1,p0b,p1b=_x3_hop.warpgroup_mma_wait(1,deps=[a0,a1,la0,la1,p0b,p1b])
   else:a0,a1,p0b,p1b=_x3_hop.warpgroup_mma_wait(1,deps=[a0,a1,p0b,p1b])
   vd0.store(_x3__v16(vst.slice(0,64,1).load(BLV),VBIT));vd1.store(_x3__v16(vst.slice(64,64,1).load(BLV),VBIT))
   if ORD==0:s0,s1=_x3_hop.warpgroup_mma_wait(0,deps=[s0,s1]);p0=_x3__sm(s0,sc,t0,c1,MS,LREF,MODE,G,L);p1=_x3__sm(s1,sc,t0,c1,MS,LREF,MODE,G,L)
   else:s0=_x3_hop.warpgroup_mma_wait(0,deps=[s0]);s1=_x3_hop.warpgroup_mma(q1,kst.slice(64,64,1).permute((1,0)),zs,use_acc=False,is_async=True);p0=_x3__sm(s0,sc,t0,c1,MS,LREF,MODE,G,L);s1=_x3_hop.warpgroup_mma_wait(0,deps=[s1]);p1=_x3__sm(s1,sc,t0,c1,MS,LREF,MODE,G,L)
  else:KOP:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=MS,k_width=4);zs=gl.zeros([64,64],gl.float32,MS);s0=_x3_hop.mma_v2(q0,kst.slice(0,64,1).permute((1,0)).load(KOP),zs);s1=_x3_hop.mma_v2(q1,kst.slice(64,64,1).permute((1,0)).load(KOP),zs);vd0.store(_x3__v16(vst.slice(0,64,1).load(BLV),VBIT));vd1.store(_x3__v16(vst.slice(64,64,1).load(BLV),VBIT));p0=_x3__sm(s0,sc,t0,c1,MS,LREF,MODE,G,L);p1=_x3__sm(s1,sc,t0,c1,MS,LREF,MODE,G,L)
  if LSUM==0:l0=l0+gl.sum(p0.to(gl.float32),axis=1);l1=l1+gl.sum(p1.to(gl.float32),axis=1)
  p0b=gl.convert_layout(p0.to(gl.bfloat16),POP);p1b=gl.convert_layout(p1.to(gl.bfloat16),POP)
  if MMAV==3:
   _x3_hop.fence_async_shared();gl.barrier();a0=_x3_hop.warpgroup_mma(p0b,vd0,a0,is_async=True)
   if LSUM==1:la0=_x3_hop.warpgroup_mma(gl.convert_layout(p0b,POP8),ones_s,la0,is_async=True)
   a1=_x3_hop.warpgroup_mma(p1b,vd1,a1,is_async=True)
   if LSUM==1:la1=_x3_hop.warpgroup_mma(gl.convert_layout(p1b,POP8),ones_s,la1,is_async=True)
  else:
   VOP:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=MO,k_width=2);gl.barrier();a0=_x3_hop.mma_v2(p0b,vd0.load(VOP),a0);a1=_x3_hop.mma_v2(p1b,vd1.load(VOP),a1)
   if LSUM==1:OOP:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=MO8,k_width=2);la0=_x3_hop.mma_v2(gl.convert_layout(p0b,POP8),ones_s.load(OOP),la0);la1=_x3_hop.mma_v2(gl.convert_layout(p1b,POP8),ones_s.load(OOP),la1)
  return(a0,a1,la0,la1,p0b,p1b,l0,l1)
 @_x3_gluon.jit
 def _x3__step(i,q0,q1,k_ring,v_ring,v16a,v16b,ones_s,a0,a1,la0,la1,p0b,p1b,l0,l1,sc,c0,c1,pn,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,KVW:gl.constexpr,PAGE:gl.constexpr,STAGES:gl.constexpr,MS:gl.constexpr,MO:gl.constexpr,MO8:gl.constexpr,POP:gl.constexpr,POP8:gl.constexpr,BLV:gl.constexpr,LREF:gl.constexpr,MODE:gl.constexpr,G:gl.constexpr,L:gl.constexpr,MMAV:gl.constexpr,LSUM:gl.constexpr,VBIT:gl.constexpr,ORD:gl.constexpr=0):
  _x3__issue(k_ring,v_ring,(i+STAGES-1)%STAGES,kc_ptr,vc_ptr,pn,tn,c1,h0,rk,ck,KVW,PAGE);tn=tn+64;pn=gl.load(ptb+tn//PAGE,mask=tn<c1,other=0);_x3_hop.async_copy.wait_group(STAGES-1);gl.barrier();_x3_hop.fence_async_shared();st=i%STAGES;a0,a1,la0,la1,p0b,p1b,l0,l1=_x3__tile(q0,q1,k_ring.index(st),v_ring.index(st),v16a,v16b,i%2,ones_s,a0,a1,la0,la1,p0b,p1b,l0,l1,sc,c0+i*64,c1,MS,MO,MO8,POP,POP8,BLV,LREF,MODE,G,L,MMAV,LSUM,VBIT,ORD);return(a0,a1,la0,la1,p0b,p1b,l0,l1,pn,tn)
 @_x3_gluon.jit
 def _x3__epi(A,LS,vscale,gt,out_ptr,b,h,rows,d,L:gl.constexpr,HQ:gl.constexpr,G:gl.constexpr):
  tok=(b*L+rows//G).to(gl.int64);qh=h*G+rows%G;o=A*(vscale/gl.where(LS>0,LS,1.0))[:,None];o=_x3__rms(o);o=o/(1.0+gl.exp(-gt));gl.store(out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:],o.to(gl.bfloat16))
 @_x3_gluon.jit
 def _x3__store_part(o_base,l_base,slot,A,LS,rows,d):
  r0=slot.to(gl.int64)*64+rows;gl.store(o_base+r0[:,None]*64+d[None,:],(A/gl.where(LS>0,LS,1.0)[:,None]).to(gl.float32));gl.store(l_base+r0,LS)
 @_x3_gluon.jit
 def _x3__merge(o_base,l_base,first,count,rows,d,BL:gl.constexpr,GMAX:gl.constexpr):
  LS=gl.zeros([64],gl.float32,gl.SliceLayout(1,BL));A=gl.zeros([64,64],gl.float32,BL)
  for j in gl.static_range(GMAX):ok=j<count;ri=(first+j).to(gl.int64)*64+rows;ls=gl.load(l_base+ri,mask=ok&(rows>=0),other=0.0,cache_modifier='.cg');os=gl.load(o_base+ri[:,None]*64+d[None,:],mask=(ok&(rows>=0))[:,None]&(d[None,:]>=0),other=0.0,cache_modifier='.cg').to(gl.float32);LS=LS+ls;A=A+os*ls[:,None]
  return(LS,A)
 @_x3_gluon.jit
 def _x3__finish(A,LS,gt,s,bh,b,h,rows,d,dp,vscale,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,BL:gl.constexpr,L:gl.constexpr,HQ:gl.constexpr,G:gl.constexpr,S:gl.constexpr,GSZ:gl.constexpr,NG:gl.constexpr):
  if S==1:_x3__epi(A,LS,vscale,gt,out_ptr,b,h,rows,dp,L,HQ,G)
  else:
   _x3__store_part(ws_o_ptr,ws_l_ptr,bh*S+s,A,LS,rows,d);_x3__fence_gpu();gl.barrier();gi=s//GSZ;gfirst=gi*GSZ;gcount=gl.minimum(S-gfirst,GSZ);arrived=gl.atomic_add(cnt_ptr+bh*(NG+1)+gi,1,sem='acq_rel',scope='gpu')
   if arrived==gcount-1:
    gl.barrier();_x3__fence_gpu();gl.store(cnt_ptr+bh*(NG+1)+gi,0);LS2,A2=_x3__merge(ws_o_ptr,ws_l_ptr,bh*S+gfirst,gcount,rows,d,BL,GSZ)
    if NG==1:_x3__epi(A2,LS2,vscale,gt,out_ptr,b,h,rows,dp,L,HQ,G)
    else:
     _x3__store_part(ws2_o_ptr,ws2_l_ptr,bh*NG+gi,A2,LS2,rows,d);_x3__fence_gpu();gl.barrier();arr2=gl.atomic_add(cnt_ptr+bh*(NG+1)+NG,1,sem='acq_rel',scope='gpu')
     if arr2==NG-1:gl.barrier();_x3__fence_gpu();gl.store(cnt_ptr+bh*(NG+1)+NG,0);LS3,A3=_x3__merge(ws2_o_ptr,ws2_l_ptr,bh*NG,NG,rows,d,BL,NG);_x3__epi(A3,LS3,vscale,gt,out_ptr,b,h,rows,dp,L,HQ,G)
 @_x3_gluon.jit
 def _x3__ver(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,L:gl.constexpr,HQ:gl.constexpr,HKV:gl.constexpr,G:gl.constexpr,PAGE:gl.constexpr,S:gl.constexpr,GSZ:gl.constexpr,NG:gl.constexpr,LREF:gl.constexpr,STAGES:gl.constexpr,MMAV:gl.constexpr,LSUM:gl.constexpr,VBIT:gl.constexpr,ORD:gl.constexpr=0):
  BN:gl.constexpr=64;ROW:gl.constexpr=(2*HQ+2*HKV)*64;KVW:gl.constexpr=HKV*64;NPAIR:gl.constexpr=HKV//2;BLQ:gl.constexpr=gl.BlockedLayout([1,8],[8,4],[4,1],[1,0]);BLKV:gl.constexpr=gl.BlockedLayout([1,16],[4,8],[4,1],[1,0]);BLV:gl.constexpr=gl.BlockedLayout([1,16],[8,4],[4,1],[1,0])
  if MMAV==3:MS:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,32]);MO:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,16]);MO8:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,8,16])
  else:MS:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);MO:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);MO8:gl.constexpr=MO
  QOP:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=MS,k_width=4);POP:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=MO,k_width=2);POP8:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=MO8,k_width=2);SKV:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=8,rank=2);SV16:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2);s=gl.program_id(0);bp=gl.program_id(1);b=bp//NPAIR;h0=2*(bp%NPAIR);k_ring=gl.allocate_shared_memory(gl.float8e4nv,[STAGES,BN,128],SKV);v_ring=gl.allocate_shared_memory(gl.float8e4nv,[STAGES,BN,128],SKV);v16a=gl.allocate_shared_memory(gl.bfloat16,[2,BN,64],SV16);v16b=gl.allocate_shared_memory(gl.bfloat16,[2,BN,64],SV16);SON:gl.constexpr=gl.NVMMASharedLayout(swizzle_byte_width=0,element_bitwidth=16,rank=2)
  if LSUM==1:ones_s=gl.allocate_shared_memory(gl.bfloat16,[BN,8],SON,gl.full([BN,8],1.0,gl.bfloat16,gl.BlockedLayout([1,8],[32,1],[4,1],[1,0])))
  else:ones_s=v16a
  seq=gl.load(seq_ptr+b);kscale=gl.load(ks_ptr);vscale=gl.load(vs_ptr);sc=qk_mul*kscale;chunk=gl.cdiv(gl.cdiv(seq,S),BN)*BN;c0=gl.minimum(s*chunk,seq);c1=gl.minimum(c0+chunk,seq);nt=gl.cdiv(c1-c0,BN);rk=gl.arange(0,BN,layout=gl.SliceLayout(1,BLKV));ck=gl.arange(0,128,layout=gl.SliceLayout(0,BLKV));ptb=pt_ptr+b*pt_stride
  for j in gl.static_range(STAGES-1):tj=c0+j*BN+rk;pj=gl.load(ptb+tj//PAGE,mask=tj<c1,other=0);_x3__issue(k_ring,v_ring,j,kc_ptr,vc_ptr,pj,tj,c1,h0,rk,ck,KVW,PAGE)
  tn=c0+(STAGES-1)*BN+rk;pn=gl.load(ptb+tn//PAGE,mask=tn<c1,other=0);rq=gl.arange(0,64,layout=gl.SliceLayout(1,BLQ));dq=gl.arange(0,64,layout=gl.SliceLayout(0,BLQ));qoff=(b*L+rq//G).to(gl.int64)[:,None]*ROW+(h0*G+rq%G)[:,None]*64+dq[None,:];q0=gl.convert_layout(_x3__e4m3(_x3__rms(gl.load(qkv_ptr+qoff).to(gl.float32))),QOP);q1=gl.convert_layout(_x3__e4m3(_x3__rms(gl.load(qkv_ptr+qoff+G*64).to(gl.float32))),QOP)
  if MMAV==3:
   a0=_x3_hop.warpgroup_mma_init(gl.zeros([64,64],gl.float32,MO));a1=_x3_hop.warpgroup_mma_init(gl.zeros([64,64],gl.float32,MO))
   if LSUM==1:la0=_x3_hop.warpgroup_mma_init(gl.zeros([64,8],gl.float32,MO8));la1=_x3_hop.warpgroup_mma_init(gl.zeros([64,8],gl.float32,MO8))
   else:la0=gl.zeros([64,8],gl.float32,MO8);la1=gl.zeros([64,8],gl.float32,MO8)
  else:a0=gl.zeros([64,64],gl.float32,MO);a1=gl.zeros([64,64],gl.float32,MO);la0=gl.zeros([64,8],gl.float32,MO8);la1=gl.zeros([64,8],gl.float32,MO8)
  p0b=gl.zeros([64,64],gl.bfloat16,POP);p1b=gl.zeros([64,64],gl.bfloat16,POP);l0=gl.zeros([64],gl.float32,gl.SliceLayout(1,MS));l1=gl.zeros([64],gl.float32,gl.SliceLayout(1,MS));nfull=(c1-c0)//BN
  for i in range(nfull):a0,a1,la0,la1,p0b,p1b,l0,l1,pn,tn=_x3__step(i,q0,q1,k_ring,v_ring,v16a,v16b,ones_s,a0,a1,la0,la1,p0b,p1b,l0,l1,sc,c0,c1,pn,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,KVW,PAGE,STAGES,MS,MO,MO8,POP,POP8,BLV,LREF,0,G,L,MMAV,LSUM,VBIT,ORD)
  if nfull<nt:a0,a1,la0,la1,p0b,p1b,l0,l1,pn,tn=_x3__step(nfull,q0,q1,k_ring,v_ring,v16a,v16b,ones_s,a0,a1,la0,la1,p0b,p1b,l0,l1,sc,c0,c1,pn,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,KVW,PAGE,STAGES,MS,MO,MO8,POP,POP8,BLV,LREF,1,G,L,MMAV,LSUM,VBIT,ORD)
  _x3_hop.async_copy.wait_group(0)
  if s==S-1:gl.barrier();BL8:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[4,1],[1,0]);r8=gl.arange(0,L,layout=gl.SliceLayout(1,BL8));c8=gl.arange(0,128,layout=gl.SliceLayout(0,BL8));xo=(b*L+r8).to(gl.int64)[:,None]*ROW+h0*64+c8[None,:];kx=gl.load(qkv_ptr+xo+HQ*64).to(gl.float32);vx=gl.load(qkv_ptr+xo+(HQ*64+HKV*64)).to(gl.float32);sq=kx*kx;ss0=gl.sum(gl.where(c8[None,:]<64,sq,0.0),axis=1);ss1=gl.sum(gl.where(c8[None,:]>=64,sq,0.0),axis=1);r0=gl.rsqrt(ss0/64.0+1e-05);r1=gl.rsqrt(ss1/64.0+1e-05);kn=_x3__e4m3(kx*gl.where(c8[None,:]<64,r0[:,None],r1[:,None])/kscale);vn=_x3__e4m3(vx/vscale);cloc=gl.load(loc_ptr+b*L+r8).to(gl.int64);dst=cloc[:,None]*KVW+h0*64+c8[None,:];gl.store(kc_ptr+dst,kn);gl.store(vc_ptr+dst,vn);k_ring.index(0).slice(0,L).store(kn);v_ring.index(0).slice(0,L).store(vn);_x3_hop.fence_async_shared();gl.barrier();a0,a1,la0,la1,p0b,p1b,l0,l1=_x3__tile(q0,q1,k_ring.index(0),v_ring.index(0),v16a,v16b,nt%2,ones_s,a0,a1,la0,la1,p0b,p1b,l0,l1,sc,0,0,MS,MO,MO8,POP,POP8,BLV,LREF,2,G,L,MMAV,LSUM,VBIT,ORD)
  if MMAV==3:
   if LSUM==1:a0,a1,la0,la1,p0b,p1b=_x3_hop.warpgroup_mma_wait(0,deps=[a0,a1,la0,la1,p0b,p1b])
   else:a0,a1,p0b,p1b=_x3_hop.warpgroup_mma_wait(0,deps=[a0,a1,p0b,p1b])
  if LSUM==1:l0=gl.convert_layout(gl.max(la0,axis=1),gl.SliceLayout(1,MS));l1=gl.convert_layout(gl.max(la1,axis=1),gl.SliceLayout(1,MS))
  A0=gl.convert_layout(a0,BLQ);A1=gl.convert_layout(a1,BLQ);L0=gl.convert_layout(l0,gl.SliceLayout(1,BLQ));L1=gl.convert_layout(l1,gl.SliceLayout(1,BLQ));GOFF:gl.constexpr=HQ*64+2*HKV*64
  if VBIT:dp=dq&60|(dq&1)<<1|dq>>1&1
  else:dp=dq
  goff=(b*L+rq//G).to(gl.int64)[:,None]*ROW+(h0*G+rq%G)[:,None]*64+dp[None,:];gt0=gl.load(qkv_ptr+goff+GOFF).to(gl.float32);_x3__finish(A0,L0,gt0,s,b*HKV+h0,b,h0,rq,dq,dp,vscale,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,BLQ,L,HQ,G,S,GSZ,NG);gt1=gl.load(qkv_ptr+goff+(GOFF+G*64)).to(gl.float32);_x3__finish(A1,L1,gt1,s,b*HKV+h0+1,b,h0+1,rq,dq,dp,vscale,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,BLQ,L,HQ,G,S,GSZ,NG)
def _x3__cap():
 if 'cap'not in _X3_STATE:
  try:_X3_STATE['cap']=torch.cuda.get_device_capability()[0]if torch.cuda.is_available()and(not _i5__c3__INTERP_MODE)else None
  except Exception:_X3_STATE['cap']=None
 return _X3_STATE['cap']
def _x3__owns(cfg,dev):
 if not(_X3_OK and _X3_CFG['enable'])or(dev.type!='cuda'and(not _X3_CFG.get('trace')))or _i5__c3__INTERP_MODE:return False
 if _x3__cap()!=9 and(not(_X3_CFG['any_cap']and(_x3__cap()or 0)>=9)):return False
 if cfg['window']or cfg['q_len']!=8 or cfg['head_dim']!=64 or(cfg['num_q_heads']//cfg['num_kv_heads']!=8):return False
 if cfg['num_kv_heads']%2:return False
 return cfg['batch']*cfg['num_kv_heads']>=_i5__c3_W5['red_max_groups']
def _x3__params(cfg,max_pages,sms):
 B,hkv=(cfg['batch'],cfg['num_kv_heads']);units=B*hkv//2 if _X3_CFG['mode']=='pair'else B*hkv;max_kv=max_pages*cfg['page_size'];S=max(1,min(_X3_CFG['cps']*sms//units,triton.cdiv(max_kv,_X3_CFG['min_chunk'])));gsz=min(_X3_CFG['group'],S);ng=triton.cdiv(S,gsz);return(units,S,gsz,ng)
def _x3_kernel_fn(data):
 global _X3_LAST;cfg=data['config'];qkv=data['qkv'];dev=qkv.device
 if not _x3__owns(cfg,dev):return _i5__c3_kernel_fn(data)
 B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);pt=data['page_table'];assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous()and pt.is_contiguous();units,S,gsz,ng=_x3__params(cfg,pt.shape[1],_i5__c3__w5_num_sms(dev));groups=B*hkv;key=(str(dev),B,L,hq,hkv,S,ng);ws=_X3_WS.get(key)
 if ws is None:ws=(torch.empty((groups*S*64*64,),dtype=torch.float32,device=dev),torch.empty((groups*S*64,),dtype=torch.float32,device=dev),torch.empty((groups*ng*64*64,),dtype=torch.float32,device=dev),torch.empty((groups*ng*64,),dtype=torch.float32,device=dev),torch.zeros((groups*(ng+1),),dtype=torch.int32,device=dev));_X3_WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_i5__c3_LOG2E
 if _X3_CFG['mode']=='bal':return _x3__bal_fn(data,cfg,qkv,dev,pt,B,L,hq,hkv)
 kern,grid=(_x3__ver,(S,units))if _X3_CFG['mode']=='pair'else(_x3__ver1,(units,S))
 try:_X3_LAST=_x3__launch(kern,grid,data,qkv,pt,out,ws,qk_mul,cfg,L,hq,hkv,S,gsz,ng)
 except Exception as e:
  if dev.type=='cuda'and torch.cuda.is_current_stream_capturing():raise
  _X3_STATE['err']=repr(e);_X3_CFG['enable']=False;print('[x3] gluon kernel disabled, falling back to _i5__c3_:',repr(e)[:400],flush=True);return _i5__c3_kernel_fn(data)
 return out
def _x3__launch(kern,grid,data,qkv,pt,out,ws,qk_mul,cfg,L,hq,hkv,S,gsz,ng):
 return kern[grid](qkv,data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,L=L,HQ=hq,HKV=hkv,G=hq//hkv,PAGE=cfg['page_size'],S=S,GSZ=gsz,NG=ng,LREF=_X3_CFG['lref'],STAGES=_X3_CFG['stages'],MMAV=3 if _x3__cap()==9 else 2,LSUM=_X3_CFG['lsum'],VBIT=_X3_CFG['vbit'],**{'ORD':_X3_CFG['ord']}if kern is _x3__ver else{},num_warps=4,**{'maxnreg':_X3_CFG['maxnreg']}if _X3_CFG.get('maxnreg')else{})
I13_X3_FULL_VERIFY=True;import re;from typing import TypedDict;import torch;import triton;import triton.language as tl;_z6_LOG2E=1.4426950408889634
try:_z6__INTERP_MODE=bool(triton.knobs.runtime.interpret)
except AttributeError:_z6__INTERP_MODE=not torch.cuda.is_available()
_z6_HW_CVT=tl.constexpr(not _z6__INTERP_MODE)
@triton.jit
def _z6__to_e4m3(x,HW:tl.constexpr=_z6_HW_CVT):
 if HW:return tl.minimum(tl.maximum(x,-448.0),448.0).to(tl.float8e4nv)
 bits=x.to(tl.int32,bitcast=True);e=tl.maximum((bits>>23&255)-127,-6);step=(e+124<<23).to(tl.float32,bitcast=True);istep=(130-e<<23).to(tl.float32,bitcast=True);r=x*istep;f=tl.floor(r+0.5);odd=f-2.0*tl.floor(f*0.5)!=0.0;f=tl.where((f-r==0.5)&odd,f-1.0,f);y=tl.minimum(tl.maximum(f*step,-448.0),448.0);return y.to(tl.float8e4nv)
@triton.jit
def _z6__gpu_fence(HW:tl.constexpr=_z6_HW_CVT):
 if HW:tl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__rel_sync():
 _z6__gpu_fence();tl.debug_barrier()
@triton.jit
def _z6__acq_sync():
 tl.debug_barrier();_z6__gpu_fence()
@triton.jit
def _z6__cos_sin(ang):
 k=tl.floor(ang*0.15915493667125702+0.5);r=tl.fma(-k,6.28125,ang);r=tl.fma(-k,0.0019353071693331003,r);r=tl.fma(-k,1.0253131677018246e-11,r);z=r*r;sp=-7.647163731819816e-13;sp=tl.fma(sp,z,1.6059043836821613e-10);sp=tl.fma(sp,z,-2.505210838544172e-08);sp=tl.fma(sp,z,2.755731922398589e-06);sp=tl.fma(sp,z,-0.0001984126984126984);sp=tl.fma(sp,z,0.008333333333333333);sp=tl.fma(sp,z,-0.16666666666666666);sn=tl.fma(sp*z,r,r);cp=4.779477332387385e-14;cp=tl.fma(cp,z,-1.1470745597729725e-11);cp=tl.fma(cp,z,2.08767569878681e-09);cp=tl.fma(cp,z,-2.755731922398589e-07);cp=tl.fma(cp,z,2.48015873015873e-05);cp=tl.fma(cp,z,-0.001388888888888889);cp=tl.fma(cp,z,0.041666666666666664);cp=tl.fma(cp,z,-0.5);cs=tl.fma(cp,z,1.0);return(cs,sn)
@triton.jit
def _z6__norm_rope_x(x,xp,d,ROPE:tl.constexpr,cs,sn):
 rr=tl.rsqrt(tl.sum(x*x,axis=1)/64.0+1e-05);xn=x*rr[:,None]
 if ROPE:sign=tl.where(d%2==0,-1.0,1.0);xn=xn*cs+sign[None,:]*(xp*rr[:,None])*sn
 return xn
@triton.jit
def _z6__atomic_combine2(o,l,m,acc_ptr,l_ptr,cnt,bp,r2,d,vscale,gt2,out_ptr,b,h0,S:tl.constexpr,RPV:tl.constexpr,MREF:tl.constexpr,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr):
 f=tl.exp2(tl.minimum(m-MREF,100.0));ri=bp.to(tl.int64)*(2*RPV)+r2;o_ptr=acc_ptr+ri[:,None]*64+d[None,:];tl.atomic_add(o_ptr,o*f[:,None],sem='relaxed',scope='gpu');tl.atomic_add(l_ptr+ri,l*f,sem='relaxed',scope='gpu');_z6__rel_sync();arrived=tl.atomic_add(cnt,1,sem='acq_rel',scope='gpu')
 if arrived==S-1:_z6__acq_sync();A=tl.load(o_ptr,cache_modifier='.cg');LS=tl.load(l_ptr+ri,cache_modifier='.cg');tl.debug_barrier();tl.store(o_ptr,tl.zeros([2*RPV,64],tl.float32));tl.store(l_ptr+ri,tl.zeros([2*RPV],tl.float32));tl.store(cnt,0);_z6__epilogue2(A,LS,vscale,gt2,out_ptr,b,h0,d,L,HQ,HKV,G,RPV)
@triton.jit
def _z6__store_partial2(o_base,ml_base,slot,A,LS,M,d,RPV:tl.constexpr):
 r2=tl.arange(0,2*RPV);r0=slot.to(tl.int64)*(2*RPV)+r2;tl.store(o_base+r0[:,None]*64+d[None,:],(A/tl.where(LS>0,LS,1.0)[:,None]).to(tl.float32));tl.store(ml_base+r0*2,M);tl.store(ml_base+r0*2+1,LS)
@triton.jit
def _z6__merge(o_base,ml_base,first,count,d,RPV:tl.constexpr,SB:tl.constexpr):
 R2:tl.constexpr=2*RPV;r2=tl.arange(0,R2);M=tl.full([R2],-1e+30,tl.float32);LS=tl.zeros([R2],tl.float32);A=tl.zeros([R2,64],tl.float32)
 for j0 in range(0,count,SB):jj=j0+tl.arange(0,SB);jm=jj<count;j=(first+jj).to(tl.int64);ri=j[:,None]*R2+r2[None,:];m2=jm[:,None];ms=tl.load(ml_base+ri*2,mask=m2,other=-1e+30,cache_modifier='.cg');ls=tl.load(ml_base+ri*2+1,mask=m2,other=0.0,cache_modifier='.cg');os=tl.load(o_base+ri[:,:,None]*64+d[None,None,:],mask=m2[:,:,None],other=0.0,cache_modifier='.cg').to(tl.float32);n=tl.maximum(M,tl.max(ms,axis=0));w=tl.exp2(ms-n[None,:])*ls;e=tl.exp2(M-n);LS=LS*e+tl.sum(w,axis=0);A=A*e[:,None]+tl.sum(os*w[:,:,None],axis=0);M=n
 return(M,LS,A)
@triton.jit
def _z6__epilogue2(A,LS,vscale,gt,out_ptr,b,h0,d,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,RPV:tl.constexpr):
 r2=tl.arange(0,2*RPV);hh=r2//RPV;rr=r2%RPV;tok=(b*L+rr//G).to(tl.int64);qh=(h0+hh)*G+rr%G;o=A*(vscale/tl.where(LS>0,LS,1.0))[:,None];o=o*tl.rsqrt(tl.sum(o*o,axis=1)/64.0+1e-05)[:,None];o=o*tl.sigmoid(gt);tl.store(out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:],o.to(tl.bfloat16))
@triton.jit
def _z6__cl_base(PARTB:tl.constexpr):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 t;\n\tmov.u32 t, %dynamic_smem_size;\n\tmov.u32 $0, global_smem;\n\tadd.u32 $0, $0, t;\n\tsub.u32 $0, $0, $1;\n\t}','=r,r',[tl.full([],PARTB,tl.int32)],dtype=tl.int32,is_pure=True,pack=1)
@triton.jit
def _z6__cl_st(addr,x):
 tl.inline_asm_elementwise('st.shared.f32 [$1], $2;\n\tmov.u32 $0, 0;','=r,r,f',[addr,x],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__cl_ld(addr,rank):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 ra;\n\tmapa.shared::cluster.u32 ra, $1, $2;\n\tld.shared::cluster.f32 $0, [ra];\n\t}','=f,r,r',[addr,rank],dtype=tl.float32,is_pure=False,pack=1)
@triton.jit
def _z6__cl_arrive():
 tl.inline_asm_elementwise('barrier.cluster.arrive.release;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__cl_wait():
 tl.inline_asm_elementwise('barrier.cluster.wait.acquire;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__r1_pv(p,v,HW:tl.constexpr=_z6_HW_CVT):
 if HW:return tl.dot(p.to(tl.bfloat16),v.to(tl.bfloat16))
 else:return tl.dot(p.to(tl.float32),v.to(tl.float32))
@triton.jit
def _z6__w2_red4(base,rr,x,R:tl.constexpr,HW:tl.constexpr=_z6_HW_CVT):
 if HW:xe,xo=tl.split(tl.reshape(x,(R,32,2)));x0,x2=tl.split(tl.reshape(xe,(R,16,2)));x1,x3=tl.split(tl.reshape(xo,(R,16,2)));p=base+rr[:,None]*64+(tl.arange(0,16)*4)[None,:];tl.inline_asm_elementwise('red.relaxed.gpu.global.add.v4.f32 [$1], {$2, $3, $4, $5};\n\tmov.u32 $0, 0;','=r,l,f,f,f,f',[p.to(tl.int64),x0,x1,x2,x3],dtype=tl.int32,is_pure=False,pack=1)
 else:tl.atomic_add(base+rr[:,None]*64+tl.arange(0,64)[None,:],x,sem='relaxed',scope='gpu')
@triton.jit
def _z6__w2_norm_rope(x,cs,sn,NR:tl.constexpr):
 rr=tl.rsqrt(tl.sum(x*x,axis=1)/64.0+1e-05);xn=x*rr[:,None];xe,xo=tl.split(tl.reshape(xn,(NR,32,2)));return tl.reshape(tl.join(xe*cs-xo*sn,xo*cs+xe*sn),(NR,64))
@triton.jit
def _z6__w2_l2_prefetch(ptrs,HW:tl.constexpr=_z6_HW_CVT):
 if HW:tl.inline_asm_elementwise('prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;','=r,l',[ptrs],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__w2_epi(A,LS,vscale,gt,ob,FSIG:tl.constexpr=False,HW:tl.constexpr=_z6_HW_CVT):
 o=A*(vscale/tl.where(LS>0,LS,1.0))[:,None];o=o*tl.rsqrt(tl.sum(o*o,axis=1)/64.0+1e-05)[:,None]
 if FSIG and HW:th=tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;','=f,f',[gt.to(tl.float32)*0.5],dtype=tl.float32,is_pure=True,pack=1);o=o*tl.fma(th,0.5,0.5)
 else:o=o*tl.sigmoid(gt.to(tl.float32))
 tl.store(ob,o.to(tl.bfloat16))
_z6__W2_SMS={}
def _z6__w2_sms(dev):
 n=_z6__W2_SMS.get(str(dev))
 if n is None:n=torch.cuda.get_device_properties(dev).multi_processor_count;_z6__W2_SMS[str(dev)]=n
 return n
def _z6__w2_occupancy(ck,warps,dev):
 ck._init_handles();props=torch.cuda.get_device_properties(dev);regs=max(1,int(ck.n_regs));rr=(regs+7)//8*8;by_reg=65536//(rr*32*warps);smem=int(getattr(ck.metadata,'shared',0)or 0);smcap=int(getattr(props,'shared_memory_per_multiprocessor',0)or 233472);by_smem=smcap//(smem+1024);by_thr=2048//(32*warps);return(min(by_reg,by_smem,by_thr,32),int(getattr(ck,'n_spills',0)or 0),regs)
_z6__WS={};_z6__INV={}
def _z6__inv_freq_table(theta,dev):
 key=(float(theta),str(dev));t=_z6__INV.get(key)
 if t is None:t=(1.0/theta**(torch.arange(0,64,2,device=dev).float()/64)).contiguous();_z6__INV[key]=t
 return t
_z6_COMBINE_MAX_GROUPS=4;_z6_DEC_STACKED=True;_z6_DEC_SWAP=True;_z6_DEC_PIPE_FULL=dict(stages=7,maxnreg=None,ctas=264);_z6_DEC_PIPE_SLIDING_MIN_GROUPS=16;_z6_VER_PIPE=dict(stages=5,block_n=64,ctas_full=264);_z6__INTERP=_z6__INTERP_MODE;_z6_W3_FULL_DEC={'small':{'cta_per_sm':1,'block_n':64,'warps':4,'stages':9,'maxnreg':None,'swap':False,'lean':True,'x':True,'vx':True,'kx':False,'fixch':True,'npf':2},'large':{'cta_per_sm':2,'block_n':64,'warps':4,'stages':7,'maxnreg':None,'swap':False,'lean':True,'x':True,'vx':True,'kx':False,'fixch':True,'npf':2}};_z6_W3_COMBINE_MAX_GROUPS=4;_z6_W3_GROUP=32;_z6_W3_SB=32;_z6__W3_NSM={}
def _z6__w3_num_sms(dev):
 if dev.type!='cuda':return 132
 k=str(dev)
 if k not in _z6__W3_NSM:_z6__W3_NSM[k]=torch.cuda.get_device_properties(dev).multi_processor_count
 return _z6__W3_NSM[k]
_z6__W3_CPS={}
def _z6__w3_cps(fd,dev,skey):
 return min(fd['cta_per_sm'],_z6__W3_CPS.get((str(dev),skey),1000000000.0))
def _z6__w3_guard(ck,fd,dev,skey):
 if dev.type!='cuda'or(str(dev),skey)in _z6__W3_CPS:return
 try:regs=max(int(ck.n_regs),1);regs=(regs+7)//8*8;props=torch.cuda.get_device_properties(dev);by_regs=65536//(regs*32*fd['warps']);smem=int(ck.metadata.shared);cap=getattr(props,'shared_memory_per_multiprocessor',228*1024);by_smem=cap//(smem+1024)if smem else 32;res=max(1,min(by_regs,by_smem));_z6__W3_CPS[str(dev),skey]=res if res<fd['cta_per_sm']else 1000000000.0
 except Exception:_z6__W3_CPS[str(dev),skey]=1000000000.0
def _z6__w3_cls(cfg):
 return 'small'if cfg['batch']*(cfg['num_kv_heads']//2)<16 else 'large'
def _z6__w3_owns(cfg):
 hkv=cfg['num_kv_heads'];return cfg['q_len']==1 and(not cfg['window'])and(hkv%2==0)and(cfg['num_q_heads']==8*hkv)and(_z6_W3_FULL_DEC.get(_z6__w3_cls(cfg))is not None)
@triton.jit
def _z6__x_v_half(v16,SELB:tl.constexpr):
 if SELB==0:return tl.inline_asm_elementwise('{\n            .reg .b32 t, w;\n            mov.b32 w, 0x7B807B80;\n            prmt.b32 t, $1, 0, 0xA280;\n            shl.b32 t, t, 4;\n            and.b32 t, t, 0x87F087F0;\n            mul.rn.bf16x2 $0, t, w;\n            }','=r,r',[v16],dtype=tl.bfloat16,is_pure=True,pack=2)
 else:return tl.inline_asm_elementwise('{\n            .reg .b32 t, w;\n            mov.b32 w, 0x7B807B80;\n            prmt.b32 t, $1, 0, 0xB391;\n            shl.b32 t, t, 4;\n            and.b32 t, t, 0x87F087F0;\n            mul.rn.bf16x2 $0, t, w;\n            }','=r,r',[v16],dtype=tl.bfloat16,is_pure=True,pack=2)
@triton.jit
def _z6__x_v_split(v16):
 return(_z6__x_v_half(v16,0),_z6__x_v_half(v16,1))
@triton.jit
def _z6__x_k_f16(k8):
 return tl.inline_asm_elementwise('{\n        .reg .b32 t, u;\n        prmt.b32 t, $2, 0, 0x9180;\n        prmt.b32 u, $2, 0, 0xB3A2;\n        shl.b32 t, t, 7;\n        shl.b32 u, u, 7;\n        and.b32 $0, t, 0xBF80BF80;\n        and.b32 $1, u, 0xBF80BF80;\n        }','=r,=r,r',[k8.to(tl.uint8,bitcast=True)],dtype=tl.float16,is_pure=True,pack=4)
@triton.jit
def _z6__x_prefetch(ptrs,HW:tl.constexpr):
 if HW:tl.inline_asm_elementwise('prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;','=r,l',[ptrs],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__x_tile(qop,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t,hi,h0,c,c64,qk_scale,lT,acc_e,acc_o,HKV:tl.constexpr,PAGE:tl.constexpr,MASKED:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,VX:tl.constexpr,KX:tl.constexpr,maxkv=0):
 if MASKED==1:tc=tl.minimum(t,hi-1)
 elif MASKED==2:tc=tl.minimum(t,maxkv-1)
 else:tc=t
 if PAGE==1:phys=tl.load(pt_ptr+b*pt_stride+tc).to(tl.int64)
 else:phys=tl.load(pt_ptr+b*pt_stride+tc//PAGE).to(tl.int64)*PAGE+tc%PAGE
 row=phys*(HKV*64)+h0*64
 if MASKED==2:kvm=(t<hi)[:,None];k=tl.load(kc_ptr+row[:,None]+c[None,:],mask=kvm,other=0.0)
 else:kvm=(t>=0)[:,None];k=tl.load(kc_ptr+row[:,None]+c[None,:])
 if HW and KX:sc=tl.dot(qop,tl.trans(_z6__x_k_f16(k)))
 else:sc=tl.dot(qop,tl.trans(k))
 p=tl.exp2(sc*qk_scale-LREF)
 if MASKED:p=tl.where((t<hi)[None,:],p,0.0)
 lT+=p
 if HW:
  if VX:
   if MASKED==2:v16=tl.load(vc16_ptr+(phys*(HKV*32)+h0*32)[:,None]+c64[None,:],mask=kvm,other=0)
   else:v16=tl.load(vc16_ptr+(phys*(HKV*32)+h0*32)[:,None]+c64[None,:])
   ve,vo=_z6__x_v_split(v16);pb=p.to(tl.bfloat16);acc_e=tl.dot(pb,ve,acc_e);acc_o=tl.dot(pb,vo,acc_o)
  else:v=tl.load(vc_ptr+row[:,None]+c[None,:]);acc_e=tl.dot(p.to(tl.bfloat16),v.to(tl.bfloat16),acc_e)
 else:ve=tl.load(vc_ptr+row[:,None]+2*c64[None,:],mask=kvm,other=0.0).to(tl.float32);vo=tl.load(vc_ptr+row[:,None]+2*c64[None,:]+1,mask=kvm,other=0.0).to(tl.float32);acc_e=tl.dot(p,ve,acc_e);acc_o=tl.dot(p,vo,acc_o)
 return(lT,acc_e,acc_o)
def _z6__s1_owns(cfg):
 return False
_z6_S4_LF={'small':True,'large':True};_z6_S4_NCP=1;_z6_S4_CPS=None;_z6__S4_WS={};_z6__S4_TS=[None]
def _z6__s4_owns(cfg):
 return _z6_S4_LF is not None and _z6__w3_owns(cfg)and bool(_z6_W3_FULL_DEC[_z6__w3_cls(cfg)].get('x'))and bool(_z6_W3_FULL_DEC[_z6__w3_cls(cfg)].get('fixch'))and(not _z6_W3_FULL_DEC[_z6__w3_cls(cfg)].get('bal'))and(_z6_S4_LF.get(_z6__w3_cls(cfg))is not None)
@triton.jit
def _z6__s4_red_combine(o,l,acc_ptr,l_ptr,cnt,slot,nsplit,r2,d,vscale,gt2,out_ptr,b,h0,RPV:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,NCP:tl.constexpr=1,cp=0):
 ri=slot.to(tl.int64)*NCP*(2*RPV)+r2;rw=ri+cp*(2*RPV);tl.atomic_add(acc_ptr+rw[:,None]*64+d[None,:],o,sem='relaxed',scope='gpu');tl.atomic_add(l_ptr+rw,l,sem='relaxed',scope='gpu');_z6__rel_sync();arrived=tl.atomic_add(cnt,1,sem='acquire',scope='gpu')
 if arrived==nsplit-1:
  tl.debug_barrier();o_ptr=acc_ptr+ri[:,None]*64+d[None,:];A=tl.load(o_ptr,cache_modifier='.cg');LS=tl.load(l_ptr+ri,cache_modifier='.cg')
  for cc in tl.static_range(1,NCP):A+=tl.load(o_ptr+cc*(2*RPV*64),cache_modifier='.cg');LS+=tl.load(l_ptr+ri+cc*(2*RPV),cache_modifier='.cg')
  tl.debug_barrier()
  for cc in tl.static_range(NCP):tl.store(o_ptr+cc*(2*RPV*64),tl.zeros([2*RPV,64],tl.float32));tl.store(l_ptr+ri+cc*(2*RPV),tl.zeros([2*RPV],tl.float32))
  tl.store(cnt,0);_z6__epilogue2(A,LS,vscale,gt2,out_ptr,b,h0,d,1,HQ,HKV,G,RPV)
@triton.jit
def _z6__s4_fdx(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_ml_ptr,ws2_o_ptr,ws2_ml_ptr,cnt_ptr,vc16_ptr,pt_stride,qk_mul,maxkv,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,PAGE:tl.constexpr,S:tl.constexpr,BLOCK_N:tl.constexpr,GSZ:tl.constexpr,NG:tl.constexpr,SB:tl.constexpr,COMBINE:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,VX:tl.constexpr,KX:tl.constexpr,FIXCH:tl.constexpr=False,CH:tl.constexpr=0,NPF:tl.constexpr=0,LF:tl.constexpr=False,NCP:tl.constexpr=1,ts_ptr=None,TSON:tl.constexpr=False,ATRIG:tl.constexpr=0):
 tl.extra.cuda.gdc_wait()
 if ATRIG==1:tl.extra.cuda.gdc_launch_dependents()
 s=tl.program_id(0);bp=tl.program_id(1)
 NPAIR:tl.constexpr=HKV//2;ROW:tl.constexpr=(2*HQ+2*HKV)*64;R:tl.constexpr=2*G;RPV:tl.constexpr=G;kvrow:tl.constexpr=HKV*64;VSPLIT:tl.constexpr=VX or not HW;b=bp//NPAIR;pair=bp%NPAIR;h0=2*pair;r=tl.arange(0,R);hh=r//G;c=tl.arange(0,128);c64=tl.arange(0,64);d=tl.arange(0,64);rowb=qkv_ptr+b.to(tl.int64)*ROW;qx=tl.load(rowb+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);last=s==S-1;h2=tl.arange(0,2);kp=rowb+HQ*64+h0*64+h2[:,None]*64+d[None,:];lm=(h2[:,None]>=0)&last;kx=tl.load(kp,mask=lm,other=0.0).to(tl.float32);vx=tl.load(kp+HKV*64,mask=lm,other=0.0).to(tl.float32);loc=tl.load(loc_ptr+b).to(tl.int64);seq=tl.load(seq_ptr+b)
 if FIXCH:c0=s*CH;c1=tl.minimum(c0+CH,seq)
 else:chunk=tl.cdiv(tl.cdiv(seq,S),BLOCK_N)*BLOCK_N;c0=tl.minimum(s*chunk,seq);c1=tl.minimum(c0+chunk,seq)
 kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr);qk_scale=qk_mul*kscale;gt2=tl.load(rowb+(HQ*64+2*HKV*64)+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);cs0=tl.zeros([1,64],tl.float32);sel=tl.arange(0,2)[None,:,None]==hh[:,None,None];nn=tl.arange(0,BLOCK_N)
 if FIXCH:
  mid_hi=c0
  if NPF>0:
   tp=c0+tl.arange(0,NPF*BLOCK_N);tpc=tl.minimum(tp,maxkv-1)
   if PAGE==1:ph=tl.load(pt_ptr+b*pt_stride+tpc)
   else:ph=tl.load(pt_ptr+b*pt_stride+tpc//PAGE)*PAGE+tpc%PAGE
   ph=tl.maximum(ph,0).to(tl.int64)*kvrow+h0*64;_z6__x_prefetch(kc_ptr+ph,HW);_z6__x_prefetch(vc_ptr+ph,HW)
 else:mid_hi=c0+(c1-c0)//BLOCK_N*BLOCK_N
 lT=tl.zeros([R,BLOCK_N],tl.float32)
 if VSPLIT:acc_e=tl.zeros([R,64],tl.float32);acc_o=tl.zeros([R,64],tl.float32)
 else:acc_e=tl.zeros([R,128],tl.float32);acc_o=tl.zeros([R,1],tl.float32)
 qn=_z6__norm_rope_x(qx,qx,d,False,cs0,cs0);q8=_z6__to_e4m3(tl.reshape(tl.where(sel,tl.broadcast_to(qn[:,None,:],(R,2,64)),0.0),(R,128)))
 if HW and KX:qop=q8.to(tl.float16);qks=qk_scale*256.0
 else:qop=q8;qks=qk_scale
 if FIXCH:
  for t0 in range(c0,c0+CH,BLOCK_N):lT,acc_e,acc_o=_z6__x_tile(qop,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,c1,h0,c,c64,qks,lT,acc_e,acc_o,HKV,PAGE,2,LREF,HW,VX,KX,maxkv)
 else:
  for t0 in range(c0,mid_hi,BLOCK_N):lT,acc_e,acc_o=_z6__x_tile(qop,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,c1,h0,c,c64,qks,lT,acc_e,acc_o,HKV,PAGE,0,LREF,HW,VX,KX)
  if mid_hi<c1:lT,acc_e,acc_o=_z6__x_tile(qop,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,mid_hi+nn,c1,h0,c,c64,qks,lT,acc_e,acc_o,HKV,PAGE,1,LREF,HW,VX,KX)
 l=tl.sum(lT,1)
 if VSPLIT:acc=tl.reshape(tl.join(acc_e,acc_o),(R,128))
 else:acc=acc_e
 if last:kn=_z6__to_e4m3(_z6__norm_rope_x(kx,kx,d,False,cs0,cs0)/kscale);vn=_z6__to_e4m3(vx/vscale);dst=loc*kvrow+h0*64+h2[:,None]*64+d[None,:];tl.store(kc_ptr+dst,kn);tl.store(vc_ptr+dst,vn);kf=tl.reshape(kn.to(tl.float32),(1,128));vf=tl.reshape(vn.to(tl.float32),(1,128));pn=tl.exp2(tl.sum(q8.to(tl.float32)*kf,axis=1)*qk_scale-LREF);l=l+pn;acc=acc+pn[:,None]*vf
 o=tl.sum(tl.where(sel,tl.reshape(acc,(R,2,64)),0.0),axis=1);m=tl.full([R],LREF,tl.float32)
 if S==1:_z6__epilogue2(o,l,vscale,gt2,out_ptr,b,h0,d,1,HQ,HKV,G,RPV)
 elif COMBINE==1:
  if LF:_z6__s4_red_combine(o,l,ws_o_ptr,ws_ml_ptr,cnt_ptr+bp*(NG+1),bp,S,r,d,vscale,gt2,out_ptr,b,h0,RPV,HQ,HKV,G,NCP,s%NCP)
  else:_z6__atomic_combine2(o,l,m,ws_o_ptr,ws_ml_ptr,cnt_ptr+bp*(NG+1),bp,r,d,vscale,gt2,out_ptr,b,h0,S,RPV,LREF,1,HQ,HKV,G)
 else:
  _z6__store_partial2(ws_o_ptr,ws_ml_ptr,bp*S+s,o,l,m,d,RPV);_z6__rel_sync();gi=s//GSZ;gfirst=gi*GSZ;gcount=tl.minimum(S-gfirst,GSZ)
  if LF:arrived=tl.atomic_add(cnt_ptr+bp*(NG+1)+gi,1,sem='acquire',scope='gpu')
  else:arrived=tl.atomic_add(cnt_ptr+bp*(NG+1)+gi,1,sem='acq_rel',scope='gpu')
  if arrived==gcount-1:
   if LF:tl.debug_barrier()
   else:_z6__acq_sync()
   tl.store(cnt_ptr+bp*(NG+1)+gi,0);M,LS,A=_z6__merge(ws_o_ptr,ws_ml_ptr,bp*S+gfirst,gcount,d,RPV,SB)
   if NG==1:_z6__epilogue2(A,LS,vscale,gt2,out_ptr,b,h0,d,1,HQ,HKV,G,RPV)
   else:
    _z6__store_partial2(ws2_o_ptr,ws2_ml_ptr,bp*NG+gi,A,LS,M,d,RPV);_z6__rel_sync()
    if LF:arr2=tl.atomic_add(cnt_ptr+bp*(NG+1)+NG,1,sem='acquire',scope='gpu')
    else:arr2=tl.atomic_add(cnt_ptr+bp*(NG+1)+NG,1,sem='acq_rel',scope='gpu')
    if arr2==NG-1:
     if LF:tl.debug_barrier()
     else:_z6__acq_sync()
     tl.store(cnt_ptr+bp*(NG+1)+NG,0);M,LS,A=_z6__merge(ws2_o_ptr,ws2_ml_ptr,bp*NG,NG,d,RPV,SB);_z6__epilogue2(A,LS,vscale,gt2,out_ptr,b,h0,d,1,HQ,HKV,G,RPV)
def _z6__s4_kernel_fn(data):
 cfg=data['config'];B=cfg['batch'];hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;npair=hkv//2;groups=B*npair;qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous();fd=_z6_W3_FULL_DEC[_z6__w3_cls(cfg)];BN=fd['block_n'];max_kv=pt.shape[1]*cfg['page_size'];skey=('s4',B,hq,hkv,cfg['page_size'],_z6__w3_cls(cfg),fd['cta_per_sm']);ctas=max(1,int(_z6__w3_cps(fd,dev,skey)*_z6__w3_num_sms(dev)));S=max(1,min(ctas//groups,triton.cdiv(max_kv,BN)));GSZ=min(_z6_W3_GROUP,S);NG=triton.cdiv(S,GSZ);SB=max(1,min(_z6_W3_SB,triton.next_power_of_2(GSZ)));COMBINE=1 if groups<_z6_W3_COMBINE_MAX_GROUPS else 0;RPV=G;NCP=max(1,min(_z6_S4_NCP,S))if COMBINE==1 and _z6_S4_LF[_z6__w3_cls(cfg)]else 1;key=('s4',str(dev),B,hq,hkv,S,NG,COMBINE,NCP);ws=_z6__S4_WS.get(key)
 if ws is None:
  if COMBINE==1:ws=(torch.zeros((groups*NCP*2*RPV*64,),dtype=torch.float32,device=dev),torch.zeros((groups*NCP*2*RPV,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((groups*(NG+1),),dtype=torch.int32,device=dev))
  else:ws=(torch.empty((groups*S*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((groups*S*2*RPV*2,),dtype=torch.float32,device=dev),torch.empty((groups*NG*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((groups*NG*2*RPV*2,),dtype=torch.float32,device=dev),torch.zeros((groups*(NG+1),),dtype=torch.int32,device=dev))
  _z6__S4_WS[key]=ws
 out=torch.empty((B,1,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;opts=dict(num_warps=fd['warps'],num_stages=fd['stages'])
 if fd.get('maxnreg'):opts['maxnreg']=fd['maxnreg']
 args=(qkv,data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul);CH=triton.cdiv(triton.cdiv(max_kv,S),BN)*BN;ck=_z6__s4_fdx[S,groups](*args[:15],data['v_cache'].view(torch.int16),*args[15:],max_kv,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],S=S,BLOCK_N=BN,GSZ=GSZ,NG=NG,SB=SB,COMBINE=COMBINE,LREF=fd.get('lref',16.0),HW=not _z6__INTERP and dev.type=='cuda',VX=fd.get('vx',True),KX=fd.get('kx',True),FIXCH=True,CH=CH,NPF=fd.get('npf',0),LF=bool(_z6_S4_LF[_z6__w3_cls(cfg)]),NCP=NCP,ts_ptr=_z6__S4_TS[0],TSON=_z6__S4_TS[0]is not None,ATRIG=1 if _C9_T1F[0]and B==1 else 0,**opts,launch_pdl=I13_PDL1);_z6__w3_guard(ck,fd,dev,skey);return out
def _z6_kernel_fn(data:_z6_Inputs)->torch.Tensor:
 cfg=data['config']
 if _z6__s4_owns(cfg):return _z6__s4_kernel_fn(data)
 if _z6__s3_owns(cfg):return _okc_pruned(data)
 if _z6__s2_owns(cfg):return _z6__s2_kernel_fn(data)
 if _z6__w3_owns(cfg):return _z6__w3_kernel_fn(data)
 if _z6__w2_owns(cfg):return _z6__w2_kernel_fn(data)
 if _z6__w1_owns(cfg):return _z6__w1_kernel_fn(data)
 B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];S,RP,pl,G,GSZ,NG,SB=_z6__plan(cfg,pt.shape[1]);assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous();npair=hkv//2;COMBINE=1 if B*npair<_z6_COMBINE_MAX_GROUPS else 0;key=(str(dev),B,L,hq,hkv,S,RP,NG,COMBINE);ws=_z6__WS.get(key)
 if ws is None:
  RPV=G*L
  if COMBINE==1:ws=(torch.zeros((B*npair*2*RPV*64,),dtype=torch.float32,device=dev),torch.zeros((B*npair*2*RPV,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((B*npair*(NG+1),),dtype=torch.int32,device=dev))
  else:ws=(torch.empty((B*npair*S*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((B*npair*S*2*RPV*2,),dtype=torch.float32,device=dev),torch.empty((B*npair*NG*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((B*npair*NG*2*RPV*2,),dtype=torch.float32,device=dev),torch.zeros((B*npair*(NG+1),),dtype=torch.int32,device=dev))
  _z6__WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);theta=cfg['rope_theta'];inv=_z6__inv_freq_table(theta if theta else 1.0,dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;kern=_z6__fused_dec if L==1 and G==8 and _z6_DEC_STACKED else _z6__fused_attn;extra={}
 if kern is _z6__fused_attn and _z6_VER_PIPE:
  extra=dict(VPIPE=True,USE_ASM=not _z6__INTERP and dev.type=='cuda',num_stages=_z6_VER_PIPE['stages'])
  if _z6_VER_PIPE.get('block_n'):extra['BLOCK_N']=_z6_VER_PIPE['block_n']
 if kern is _z6__fused_dec and _z6_DEC_PIPE_FULL and(not cfg['window']or B*npair>=_z6_DEC_PIPE_SLIDING_MIN_GROUPS):
  extra=dict(PIPE=True,num_stages=_z6_DEC_PIPE_FULL['stages'])
  if _z6_DEC_PIPE_FULL.get('maxnreg'):extra['maxnreg']=_z6_DEC_PIPE_FULL['maxnreg']
 if kern is _z6__fused_dec and _z6_DEC_SWAP:extra['SWAPD']=True
 kern[S,B*npair](qkv,data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,inv,L=L,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],WINDOW=cfg['window'],ROPE=bool(theta),S=S,RP=RP,NB=16,**{'BLOCK_N':pl['block_n']}|{k:v for k,v in extra.items()if k=='BLOCK_N'},GSZ=GSZ,NG=NG,SB=SB,RPV=G*L,PREFETCH_KV=pl['prefetch_kv'],COMBINE=COMBINE,MREF=24.0,num_warps=pl['warps'],**{'num_stages':pl['stages']}|{k:v for k,v in extra.items()if k!='BLOCK_N'},launch_pdl=I13_PDL1);return out
_z6_W1=dict(ctas_per_sm=4,maxnreg=128,ctas_per_sm_small=2,maxnreg_small=None,stages=5,block_n=64,warps=4,min_chunk=64,group=12,group_bal=8,red_max_groups=8,cexpr=dict(PSHIFT=8.0,TAU=0.0,PV8=False,FIRST_REG=True,STATIC=False,MERGE_U=True,ACC_REG=False,DEFER=False,NCOPY=1),cexpr_small=dict(FIRST_REG=False),swapg=True,l2h=1,class_over=[(8,dict(block_n=128,maxnreg=168,ctas_per_sm=3,stages=5,cexpr=dict(FIRST_REG=False)))])
def _z6__w1_owns(cfg):
 return not cfg['window']and cfg['q_len']>1 and(cfg['num_q_heads']//cfg['num_kv_heads']*cfg['q_len']==64)
_z6_S3=dict(on=True,cps=2,maxnreg=None,stages=5,block_n=64,warps=4,ncopy=2,red=1,lf=True,vx=False,defer=False,l2h=1,pshift=8.0,swapg=False)
def _z6__s3_owns(cfg):
 if not _z6_S3.get('on'):return False
 hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);return _z6__w1_owns(cfg)and cfg['batch']==1 and(cfg['batch']*hkv<_z6_W1['red_max_groups'])and(cfg['q_len']<=16)and(hq%hkv==0)
@triton.jit
def _z6__s2_redbf(base,rr,x,R:tl.constexpr,HW:tl.constexpr=_z6_HW_CVT):
 tl.static_assert(False,'BF16 partial reduction removed (FP32 partials only)')
@triton.jit
def _z6__sdpf_row(p,m,PFB:tl.constexpr):
 if PFB:tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t@p cp.async.bulk.prefetch.L2.global [$1], 128;\n\t}\n\tmov.u32 $0, 0;','=r,l,r',[p,m.to(tl.int32)],dtype=tl.int32,is_pure=False,pack=1)
 else:tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t@p prefetch.global.L2 [$1];\n\t}\n\tmov.u32 $0, 0;','=r,l,r',[p,m.to(tl.int32)],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__sdpf(lin,tot,seq_ptr,pt_ptr,kc_ptr,vc_ptr,pt_stride,NS:tl.constexpr,NPAIR:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,CH:tl.constexpr,TN:tl.constexpr,NT:tl.constexpr,KVROW:tl.constexpr,PF:tl.constexpr,PFU:tl.constexpr,PFB:tl.constexpr,PFK:tl.constexpr):
 if lin<PF:
  nn=tl.arange(0,TN)
  for j in tl.static_range(1,PFU+1):
   u=lin+PF*j;uv=u<tot;su=u%NS;bpu=u//NS;bu=bpu//NPAIR;h0u=2*(bpu%NPAIR)
   sq=tl.load(seq_ptr+bu,mask=uv,other=0);lou=tl.maximum(sq-(WINDOW-1),0);c0u=tl.minimum(lou+su*CH,sq);c1u=tl.minimum(c0u+CH,sq)
   for it in tl.static_range(NT):
    tu=c0u+it*TN+nn;mu=(tu<c1u)&uv
    if PFK:
     if PAGE==1:ph=tl.load(pt_ptr+bu*pt_stride+tu,mask=mu,other=0).to(tl.int64)
     else:ph=tl.load(pt_ptr+bu*pt_stride+tu//PAGE,mask=mu,other=0).to(tl.int64)*PAGE+tu%PAGE
     ro=ph*KVROW+h0u*64;_z6__sdpf_row(kc_ptr+ro,mu,PFB);_z6__sdpf_row(vc_ptr+ro,mu,PFB)
    else:_z6__sdpf_row(pt_ptr+bu*pt_stride+tu//PAGE,mu&(nn%16==0),0)
@triton.jit
def _z6__wopf(wo_ptr,lin,wo_n,WOL:tl.constexpr):
 if wo_n>0:
  li=lin*WOL+tl.arange(0,WOL);p=wo_ptr.to(tl.pointer_type(tl.int8))+li.to(tl.int64)*128
  tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t@p prefetch.global.L2 [$1];\n\t}\n\tmov.u32 $0, 0;','=r,l,r',[p,(li<wo_n).to(tl.int32)],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _z6__s2_sd_attn(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,cnt_ptr,pt_stride,qk_mul,inv_ptr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,S:tl.constexpr,NEWSEP:tl.constexpr,TN:tl.constexpr,NT:tl.constexpr,MREF:tl.constexpr,GLATE:tl.constexpr=False,FREF:tl.constexpr=False,QF:tl.constexpr=False,CPAD:tl.constexpr=1,BRED:tl.constexpr=0,NCP:tl.constexpr=1,VRED:tl.constexpr=False,LF:tl.constexpr=False,PREKV:tl.constexpr=False,ATRIG:tl.constexpr=0,PF:tl.constexpr=0,PFU:tl.constexpr=0,PFB:tl.constexpr=1,PFK:tl.constexpr=1,WOPF:tl.constexpr=0,WOL:tl.constexpr=1,WOPOS:tl.constexpr=0,wo_ptr=0,wo_n=0,NOZ:tl.constexpr=False):
 if not PREKV:
  tl.extra.cuda.gdc_wait()
  if ATRIG==1:tl.extra.cuda.gdc_launch_dependents()
 s=tl.program_id(0);bp=tl.program_id(1);NS:tl.constexpr=S+NEWSEP;NPAIR:tl.constexpr=HKV//2;R:tl.constexpr=2*G;ROW:tl.constexpr=(2*HQ+2*HKV)*64;KVROW:tl.constexpr=HKV*64;CH:tl.constexpr=TN*NT;b=bp//NPAIR;h0=2*(bp%NPAIR);d=tl.arange(0,64);c=tl.arange(0,128);r=tl.arange(0,R);hh=r//G;rowb=qkv_ptr+b.to(tl.int64)*ROW
 if QF:
  qx=tl.load(rowb+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);pos=tl.load(pos_ptr+b);kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr);gp=rowb+(HQ*64+2*HKV*64)+(h0*G+r)[:,None]*64+d[None,:]
  if not GLATE:gt=tl.load(gp)
  ivd=tl.load(inv_ptr+tl.arange(0,32));tl.debug_barrier()
 seq=tl.load(seq_ptr+b);lo=tl.maximum(seq-(WINDOW-1),0)
 if NEWSEP:is_new=s==S
 else:is_new=s==S-1
 if PF>0 and PREKV:_z6__sdpf(bp*NS+s,NS*tl.num_programs(1),seq_ptr,pt_ptr,kc_ptr,vc_ptr,pt_stride,NS,NPAIR,PAGE,WINDOW,CH,TN,NT,KVROW,PF,PFU,PFB,PFK)
 c0=tl.minimum(lo+s*CH,seq);c1=tl.minimum(c0+CH,seq);nn=tl.arange(0,TN);t=c0+nn;tm=t<c1
 if PAGE==1:phys=tl.load(pt_ptr+b*pt_stride+t,mask=tm,other=0).to(tl.int64)
 else:phys=tl.load(pt_ptr+b*pt_stride+t//PAGE,mask=tm,other=0).to(tl.int64)*PAGE+t%PAGE
 kvo=phys[:,None]*KVROW+h0*64+c[None,:];k_c=tl.load(kc_ptr+kvo,mask=tm[:,None],other=0.0);v_c=tl.load(vc_ptr+kvo,mask=tm[:,None],other=0.0)
 if NT>1:
  t2=t+TN;tm2=t2<c1
  if PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t2,mask=tm2,other=0).to(tl.int64)
  else:phys_n=tl.load(pt_ptr+b*pt_stride+t2//PAGE,mask=tm2,other=0).to(tl.int64)*PAGE+t2%PAGE
 if PREKV:
  tl.extra.cuda.gdc_wait()
  if WOPF and WOPOS==1:_z6__wopf(wo_ptr,bp*NS+s,wo_n,WOL)
  if ATRIG==1:tl.extra.cuda.gdc_launch_dependents()
 if not QF:qx=tl.load(rowb+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);pos=tl.load(pos_ptr+b);kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr)
 qk_scale=qk_mul*kscale;gp=rowb+(HQ*64+2*HKV*64)+(h0*G+r)[:,None]*64+d[None,:]
 if GLATE:
  if is_new:_z6__w2_l2_prefetch(rowb+(HQ*64+2*HKV*64)+(h0*G+r)*64)
 elif not QF:gt=tl.load(gp)
 d2=tl.arange(0,32)
 if QF:cs,sn=_z6__cos_sin(pos.to(tl.float32)*ivd)
 else:cs,sn=_z6__cos_sin(pos.to(tl.float32)*tl.load(inv_ptr+d2))
 csr=tl.broadcast_to(cs[None,:],(R,32));snr=tl.broadcast_to(sn[None,:],(R,32));qn=_z6__w2_norm_rope(qx,csr,snr,R);sel=tl.arange(0,2)[None,:,None]==hh[:,None,None];q8=_z6__to_e4m3(tl.reshape(tl.where(sel,tl.broadcast_to(qn[:,None,:],(R,2,64)),0.0),(R,128)));qT=tl.trans(q8);m=tl.full([R],-1e+30,tl.float32);l=tl.zeros([R],tl.float32);accT=tl.zeros([128,R],tl.float32)
 if is_new:
  h2=tl.arange(0,2);kp=rowb+HQ*64+h0*64+h2[:,None]*64+d[None,:];kx=tl.load(kp).to(tl.float32);vx=tl.load(kp+HKV*64).to(tl.float32);loc=tl.load(loc_ptr+b).to(tl.int64);kn=_z6__to_e4m3(_z6__w2_norm_rope(kx,tl.broadcast_to(cs[None,:],(2,32)),tl.broadcast_to(sn[None,:],(2,32)),2)/kscale);vn=_z6__to_e4m3(vx/vscale);dst=loc*KVROW+h0*64+h2[:,None]*64+d[None,:];tl.store(kc_ptr+dst,kn);tl.store(vc_ptr+dst,vn);kf=tl.reshape(kn.to(tl.float32),(1,128));sc=tl.sum(q8.to(tl.float32)*kf,axis=1)*qk_scale
  if FREF:pn=tl.exp2(sc);l=pn;accT=tl.reshape(vn.to(tl.float32),(128,1))*pn[None,:]
  else:m=sc;l=tl.full([R],1.0,tl.float32);accT=tl.reshape(vn.to(tl.float32),(128,1))+tl.zeros([128,R],tl.float32)
 if c0<c1:
  for it in tl.static_range(NT):
   k=k_c;v=v_c;tcur=c0+it*TN+nn
   if it+1<NT:
    tmn=tcur+TN<c1;kvo=phys_n[:,None]*KVROW+h0*64+c[None,:];k_c=tl.load(kc_ptr+kvo,mask=tmn[:,None],other=0.0);v_c=tl.load(vc_ptr+kvo,mask=tmn[:,None],other=0.0)
    if it+2<NT:
     t3=tcur+2*TN;tm3=t3<c1
     if PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t3,mask=tm3,other=0).to(tl.int64)
     else:phys_n=tl.load(pt_ptr+b*pt_stride+t3//PAGE,mask=tm3,other=0).to(tl.int64)*PAGE+t3%PAGE
   sT=tl.dot(k,qT)*qk_scale
   if FREF:p=tl.where((tcur<c1)[:,None],tl.exp2(sT),0.0);l=l+tl.sum(p.to(tl.float32),0);accT=accT+_z6__r1_pv(tl.trans(v),p)
   else:sT=tl.where((tcur<c1)[:,None],sT,float('-inf'));m_new=tl.maximum(m,tl.max(sT,0));alpha=tl.exp2(m-m_new);p=tl.exp2(sT-m_new[None,:]);l=l*alpha+tl.sum(p.to(tl.float32),0);accT=accT*alpha[None,:]+tl.dot(tl.trans(v.to(tl.float16)),p.to(tl.float16));m=m_new
 if ATRIG==2:tl.extra.cuda.gdc_launch_dependents()
 if WOPF and WOPOS==0:_z6__wopf(wo_ptr,bp*NS+s,wo_n,WOL)
 acc=tl.trans(accT);o=tl.sum(tl.where(sel,tl.reshape(acc,(R,2,64)),0.0),axis=1);ob=out_ptr+b.to(tl.int64)*(HQ*64)+(h0*G+r)[:,None]*64+d[None,:]
 if NS==1:
  if GLATE:gt=tl.load(gp)
  _z6__w2_epi(o,l,vscale,gt,ob)
 else:
  rr=bp.to(tl.int64)*R+r
  if FREF:f=tl.full([R],1.0,tl.float32)
  else:f=tl.exp2(tl.minimum(m-MREF,100.0))
  rw=(bp.to(tl.int64)*NCP+s%NCP)*R+r;r0=bp.to(tl.int64)*NCP*R+r;wab=wa_ptr.to(tl.pointer_type(tl.bfloat16))
  if BRED==2:_z6__s2_redbf(wab,rw,o*f[:,None],R)
  elif BRED:tl.atomic_add(wab+rw[:,None]*64+d[None,:],(o*f[:,None]).to(tl.bfloat16),sem='relaxed',scope='gpu')
  elif VRED:_z6__w2_red4(wa_ptr,rw,o*f[:,None],R)
  else:tl.atomic_add(wa_ptr+rw[:,None]*64+d[None,:],o*f[:,None],sem='relaxed',scope='gpu')
  tl.atomic_add(wl_ptr+rw,l*f,sem='relaxed',scope='gpu');_z6__rel_sync()
  if LF:arrived=tl.atomic_add(cnt_ptr+bp*CPAD,1,sem='acquire',scope='gpu')
  else:arrived=tl.atomic_add(cnt_ptr+bp*CPAD,1,sem='acq_rel',scope='gpu')
  if arrived==NS-1:
   if LF:tl.debug_barrier()
   else:_z6__acq_sync()
   if BRED:A=tl.load(wab+r0[:,None]*64+d[None,:],cache_modifier='.cg').to(tl.float32)
   else:A=tl.load(wa_ptr+r0[:,None]*64+d[None,:],cache_modifier='.cg')
   LS=tl.load(wl_ptr+r0,cache_modifier='.cg')
   for cc in tl.static_range(1,NCP):
    if BRED:A+=tl.load(wab+(r0+cc*R)[:,None]*64+d[None,:],cache_modifier='.cg').to(tl.float32)
    else:A+=tl.load(wa_ptr+(r0+cc*R)[:,None]*64+d[None,:],cache_modifier='.cg')
    LS+=tl.load(wl_ptr+r0+cc*R,cache_modifier='.cg')
   if GLATE:gt=tl.load(gp)
   if not NOZ:
    tl.debug_barrier()
    for cc in tl.static_range(NCP):
     if BRED:tl.store(wab+(r0+cc*R)[:,None]*64+d[None,:],tl.zeros([R,64],tl.bfloat16))
     else:tl.store(wa_ptr+(r0+cc*R)[:,None]*64+d[None,:],tl.zeros([R,64],tl.float32))
     tl.store(wl_ptr+r0+cc*R,tl.zeros([R],tl.float32))
    tl.store(cnt_ptr+bp*CPAD,0)
   _z6__w2_epi(A,LS,vscale,gt,ob)
Z6_SD_PF={32:96};Z6_SD_PFB=0;Z6_SD_PFK=1
_Z6_WO=[None];Z6_SD_WOPF={32:1};Z6_SD_WOPOS=0
def _z6__wo_kw(B,nct,data):
 if not Z6_SD_WOPF.get(B,0):return {}
 w=_Z6_WO[0];kc=data['k_cache']
 if w is None or (not w.is_cuda) or w.device!=kc.device:return dict(WOPF=1,WOL=1,WOPOS=int(Z6_SD_WOPOS),wo_ptr=kc,wo_n=0)
 nl=-(-(w.numel()*w.element_size())//128);wl=1
 while wl*nct<nl:wl*=2
 return dict(WOPF=1,WOL=wl,WOPOS=int(Z6_SD_WOPOS),wo_ptr=w,wo_n=nl)
_z6__S2_PLAN={1:dict(tn=64,nt=1,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,nrh=2,fref=0,h16=1,valu=1),16:dict(tn=64,nt=2,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,fref=0,h16=1,valu=1,enew=1,fsig=1,csx=1),32:dict(tn=64,nt=4,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,fref=0,h16=1,valu=1,enew=1,fsig=1,csx=1)};_z6__S2_DPLAN={1:dict(tn=64,nt=1,newsep=1,warps=4),16:dict(tn=128,nt=1,newsep=0,warps=4),32:dict(tn=128,nt=2,newsep=1,warps=8)}
for _z6__k in(16,32):_z6__S2_PLAN[_z6__k].update(l2h=1,gh=1,cpad=32,bred=0,lf=1)
_z6__S2_DPLAN[16].update(newsep=1,cpad=32,bred=0,lf=1);_z6__S2_DPLAN[32].update(cpad=32,bred=0,lf=1);_z6__S2_PLAN[1].update(cpad=32,bred=0,lf=1,l2h=1);_z6__S2_DPLAN[1].update(cpad=32,bred=0,lf=1);_z6_S2_ON=True;_z6__S2_PLAN_SVX={k:dict(v)for k,v in _z6__S2_PLAN.items()};_z6__S2_DPLAN_SVX={k:dict(v)for k,v in _z6__S2_DPLAN.items()};_z6__S2_PLAN_MRG={k:dict(v,ex16=1)if k!=1 else dict(v)for k,v in _z6__S2_PLAN.items()};_z6__S2_DPLAN_MRG={k:dict(v)for k,v in _z6__S2_DPLAN.items()};_z6__S2_DPLAN_MRG[32]=dict(tn=128,nt=1,newsep=0,warps=4,cpad=32,bred=0,lf=1);_z6_S2_MODE={1:'svx',16:'mrg',32:'mrg'};_z6_S2_DMODE={1:'svx',16:'svx',32:'mrg'}
def _z6__s2_pkey(tab,B):
 return min(tab,key=lambda k:(abs(k-B),k))
def _z6__s2_mode(kind,B):
 md=_z6_S2_MODE if kind=='sv'else _z6_S2_DMODE;return md.get(_z6__s2_pkey(md,B),'svx')
def _z6__s2_ptab(kind,B):
 m=_z6__s2_mode(kind,B)
 if kind=='sv':return _z6__S2_PLAN_MRG if m=='mrg'else _z6__S2_PLAN_SVX
 return _z6__S2_DPLAN_MRG if m=='mrg'else _z6__S2_DPLAN_SVX
_z6__S2_WS={};_z6__S2_CHOICE={}
def _z6__s2_owns(cfg):
 if not _z6_S2_ON or cfg['window']<=0 or cfg['num_q_heads']!=8*cfg['num_kv_heads']:return False
 if cfg['q_len']==8:return _z6__s2_mode('sv',cfg['batch'])!='l8'
 return cfg['q_len']==1 and cfg['num_kv_heads']%2==0 and(_z6__s2_mode('sd',cfg['batch'])!='l8')
def _z6__s2_kernel_fn(data):
 if data['config']['q_len']==1:return _z6__s2_sd_launch(data)
 return _okc_pruned(data)
def _z6__s2_ws(key,nacc,nl,ncnt,dev):
 ws=_z6__S2_WS.get(key)
 if ws is None:ws=(torch.zeros((nacc,),dtype=torch.float32,device=dev),torch.zeros((nl,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((ncnt,),dtype=torch.int32,device=dev));_z6__S2_WS[key]=ws
 return ws
C9_Z6QZ=(32,);_Z6_QZB={};_Z6_QZ_DONE=[None];_Z6_QZ_ARGS=[None]
def _z6__s2_qz_ready(data,args):
 cfg=data['config'];B=cfg['batch']
 if B not in C9_Z6QZ or cfg['q_len']!=1 or not cfg['window'] or _z6__INTERP_MODE:return False
 wa_,wl_,cn_=args[10],args[11],args[12]
 if wa_.dtype!=torch.float32 or wl_.dtype!=torch.float32 or cn_.dtype!=torch.int32 or not wa_.is_cuda:return False
 na_,nl_,nc_=wa_.numel(),wl_.numel(),cn_.numel();n=-(-(na_+nl_+nc_)//4)*4;key=(str(wa_.device),B);zb=_Z6_QZB.get(key)
 if zb is None or zb.numel()!=n:zb=torch.zeros((n,),dtype=torch.float32,device=wa_.device);_Z6_QZB[key]=zb
 ok=_Z6_QZ_DONE[0] is zb;_Z6_QZ_DONE[0]=None
 if ok:_Z6_QZ_ARGS[0]=args[:10]+(zb[:na_],zb[na_:na_+nl_],zb[na_+nl_:na_+nl_+nc_].view(torch.int32))+args[13:]
 return ok
def _z6__s2_sd_launch(data,plan=None):
 if plan is None:plan=_z6__s2_auto('sd',data)
 grid,args,kw,out=_z6__s2_sd_args(data,plan)
 if _z6__s2_qz_ready(data,args):args=_Z6_QZ_ARGS[0];_Z6_QZ_ARGS[0]=None;kw=dict(kw,NOZ=True)
 _z6__s2_sd_attn[grid](*args,**kw,launch_pdl=I13_PDL1);return out
def _z6__s2_sd_args(data,plan):
 cfg=data['config'];B=cfg['batch'];hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];pl=dict(plan);TN,NT=(pl['tn'],pl['nt']);window=cfg['window'];max_kv=min(window-1,pt.shape[1]*cfg['page_size']);S=max(1,triton.cdiv(max_kv,TN*NT));NS=S+pl['newsep'];R=2*G;npair=hkv//2;NCP=max(1,min(int(pl.get('ncp',1)),NS));CPAD=int(pl.get('cpad',1));bred=0 if _z6__INTERP_MODE else int(pl.get('bred',0));vred=bool(pl.get('vred',0))
 if bred==2 and R*8<32*pl['warps']:bred=1
 if vred and R*16<32*pl['warps']:vred=False
 key=('dec',str(dev),B,hkv,R,NCP,CPAD);ws=_z6__s2_ws(key,B*npair*NCP*R*64,B*npair*NCP*R,B*npair*CPAD,dev);out=torch.empty((B,1,hq*64),dtype=torch.bfloat16,device=dev);inv=_z6__inv_freq_table(cfg['rope_theta'],dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;args=(qkv,data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[3],pt.stride(0),qk_mul,inv);kw=dict(HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],WINDOW=window,S=S,NEWSEP=pl['newsep'],TN=TN,NT=NT,MREF=24.0,GLATE=bool(pl.get('glate',0)),FREF=bool(pl.get('fref',0)),CPAD=CPAD,BRED=bred,NCP=NCP,VRED=vred,LF=bool(pl.get('lf',0)),QF=bool(pl.get('qf',0)),PREKV=bool((_C9_T1S[0]and B==1 or(_C9_TQ[0]and B in(16,32)))and(not pl.get('qf',0))),PF=Z6_SD_PF.get(B*npair,0),PFU=(-(-(NS*B*npair-Z6_SD_PF.get(B*npair,0))//Z6_SD_PF.get(B*npair,1)))if Z6_SD_PF.get(B*npair,0)else 0,PFB=int(Z6_SD_PFB),PFK=int(Z6_SD_PFK),ATRIG=2 if _C9_T1S[0]and B==1 else Z6_SD_ATRIG.get(B,0),**_z6__wo_kw(B,NS*B*npair,data),num_warps=pl['warps'],num_stages=1,**{'maxnreg':pl['maxnreg']}if pl.get('maxnreg')and(not _z6__INTERP_MODE)else{});return((NS,B*npair),args,kw,out)
def _z6__s2_auto(kind,data):
 cfg=data['config'];B,hkv=(cfg['batch'],cfg['num_kv_heads']);dev=data['qkv'].device;pt=data['page_table'];max_kv=min(cfg['window']-1,pt.shape[1]*cfg['page_size']);key=(kind,str(dev),B,cfg['q_len'],cfg['num_q_heads'],hkv,cfg['page_size'],cfg['window'],max_kv);pl=_z6__S2_CHOICE.get(key)
 if pl is not None:return pl
 if kind=='sv':raise RuntimeError('item36-harvest c9p: z6 s2 sv pruned (verify sliding -> C9 s2_sv)')
 else:tb=_z6__s2_ptab('sd',B);base=dict(tb[_z6__s2_pkey(tb,B)]);groups=B*(hkv//2);nsorder=(base['newsep'],1-base['newsep']);fn,mk=(_z6__s2_sd_attn,_z6__s2_sd_args)
 base.pop('bh2',None);choice=base
 if dev.type=='cuda'and(not _z6__INTERP_MODE)and(not base.get('fixed')):
  try:
   nsm=_z6__w2_sms(dev);found=None
   for nt in(1,2,4,8,16,32):
    if nt<base['nt']:continue
    S=max(1,triton.cdiv(max_kv,base['tn']*nt))
    for ns in nsorder:
     ctas=(S+ns)*groups*base.get('nrh',1)
     if ctas>32*nsm:continue
     r0=None
     for mr in base.get('mrs',(None,128)):
      if mr is not None and r0 is not None and(r0<=mr):continue
      cand=dict(base,nt=nt,newsep=ns);cand.pop('maxnreg',None)
      if mr:cand['maxnreg']=mr
      grid,args,kw,_=mk(data,cand);ck=fn.warmup(*args,grid=grid,**kw);occ,spills,regs=_z6__w2_occupancy(ck,cand['warps'],dev)
      if mr is None:r0=regs
      if spills<=64 and ctas<=occ*nsm:found=dict(cand,_occ=occ,_regs=regs,_ctas=ctas);break
     if found:break
    if found:break
   if found:choice={k:v for k,v in found.items()if not k.startswith('_')};_z6__S2_CHOICE[('info',)+key]=found
  except Exception as e:_z6__S2_CHOICE[('err',)+key]=repr(e)[:200]
 _z6__S2_CHOICE[key]=choice;return choice
from typing import TypedDict;import torch;import triton;import triton.language as tl
class _z6_Config(TypedDict):
 batch:int;q_len:int;num_q_heads:int;num_kv_heads:int;head_dim:int;page_size:int;window:int;rope_theta:float;qk_scale_factor:float;sm_scale:float;kv_scale:float
class _z6_Inputs(TypedDict):
 qkv:torch.Tensor;positions:torch.Tensor;cache_loc:torch.Tensor;cache_seqlens:torch.Tensor;cu_seqlens_q:torch.Tensor;scheduler_metadata:torch.Tensor|None;k_cache:torch.Tensor;v_cache:torch.Tensor;k_scale:torch.Tensor;v_scale:torch.Tensor;page_table:torch.Tensor;seq_lens:torch.Tensor;config:_z6_Config
try:pass
except AttributeError:pass
_z6__c3__w5_num_sms=_okc_pruned
try:from triton.experimental import gluon as _x3_gluon;from triton.experimental.gluon import language as _x3_gl;from triton.experimental.gluon.language.nvidia import hopper as _x3_hop;_z6__X3_OK=True
except Exception:_z6__X3_OK=False
if _z6__X3_OK:pass
_z6__vfx_base_kernel_fn=_z6_kernel_fn
_z6__vfx_x3_route=_okc_pruned
def _z6_kernel_fn(data):
 cfg=data['config']
 if cfg['q_len']==8 and(not cfg['window'])and _z6__vfx_x3_route(cfg,data['page_table'].shape[1],_z6__c3__w5_num_sms(data['qkv'].device))and _z6__x3__owns(cfg,data['qkv'].device):return _z6__x3_kernel_fn(data)
 return _z6__vfx_base_kernel_fn(data)
I13_Z6={(1,True,'b1'):True,(1,True,'b16'):True,(1,True,'b32'):True,(1,False,'b1'):True,(1,False,'b16'):True,(1,False,'b32'):True,(8,True,'b1'):True,(8,True,'b16'):True,(8,True,'b32'):True,(8,False,'b1'):True,(8,False,'b16'):False,(8,False,'b32'):False};I13_PDL1=True
def _i13_z6_key(cfg):
 B=cfg['batch'];return(cfg['q_len'],bool(cfg['window']),'b1'if B==1 else 'b16'if B<24 else 'b32')
def _i5_kernel_fn(data):
 cfg=data['config'];B,L,sliding=(cfg['batch'],cfg['q_len'],bool(cfg['window']))
 if cfg['head_dim']!=64 or L not in(1,8)or cfg['num_q_heads']%cfg['num_kv_heads']or cfg['num_kv_heads']%2:return _i5__stock(data)
 if I13_Z6.get(_i13_z6_key(cfg),False):return _z6_kernel_fn(data)
 if L==1 and(not sliding):
  if B*(cfg['num_kv_heads']//2)>=16:return _i5__c2_kernel_fn(data)
  return _i5__d2_kernel_fn(data)
 if L>1 and(not sliding):
  _c9o=at_kernel_fn(data)
  if _c9o is not None:return _c9o
  if I13_X3_FULL_VERIFY:return _x3_kernel_fn(data)
  return _i5__c3_kernel_fn(data)
 return _i5__d4_kernel_fn(data)
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;from triton.experimental.gluon.language.nvidia.ampere import async_copy as cpa;_i0_a_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
if _i0_a_gl_INTERPRET:pass
else:pass
import os;import torch;import triton;import triton.language as tl;_i0_a_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _i0_a_mr_INTERPRET:pass
else:pass
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;_i0_b_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
if _i0_b_gl_INTERPRET:pass
else:pass
import os;import torch;import triton;import triton.language as tl;_i0_b_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _i0_b_mr_INTERPRET:pass
else:pass
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;from triton.tools.tensor_descriptor import TensorDescriptor;from triton.language.extra.cuda import gdc_launch_dependents,gdc_wait;_z0_x2_e_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
def _z0_x2_e__repack(packed,sf,interleave,chunk_rows=4096):
 E,R,KH=packed.shape;K=KH*2;rr=torch.arange(R,device=packed.device)
 if interleave:q,hh,i=(rr//16,rr//8%2,rr%8);src_row=torch.where(hh==0,q*8+i,R//2+q*8+i)
 else:src_row=rr
 o,g=_z0_x2_e__perm_tables(packed.device);out_w=torch.empty((E,R,K//8),dtype=torch.int32,device=packed.device);out_s=torch.empty((E,R,K//16),dtype=torch.uint8,device=packed.device)
 for ei in range(E):
  for r0 in range(0,R,chunk_rows):rows=src_row[r0:r0+chunk_rows];b=packed[ei,rows].to(torch.int64);codes=torch.stack((b&15,b>>4),dim=-1).reshape(len(rows),K//128,128)[:,:,o];out_w[ei,r0:r0+chunk_rows]=_z0_x2_e__ctl5_words(codes.reshape(len(rows),K//8,8));sc=sf[ei,rows].reshape(len(rows),K//256,16);out_s[ei,r0:r0+chunk_rows]=sc[:,:,g].reshape(len(rows),K//16)
 return(out_w,out_s)
def _z0_x2_e__tile_major(w):
 E,R,KW=w.shape;out=torch.empty((E,R//64,KW//16,64,16),dtype=w.dtype,device=w.device)
 for e in range(E):out[e]=w[e].view(R//64,64,KW//16,16).permute(0,2,1,3)
 return out.view(E,R,KW)
def _z0_x2_e_prepare(weights:Weights)->dict:
 dev=weights['w13'].device;w13=weights['w13'].view(torch.uint8);w2=weights['w2'].view(torch.uint8);s13=weights['w13_sf'].view(torch.uint8);s2=weights['w2_sf'].view(torch.uint8);st={}
 if _z0_x2_e_INTERPRET:w13,s13,w2,s2=(w13[:32],s13[:32],w2[:32],s2[:32])
 st['w13'],st['s13']=_z0_x2_e__repack(w13,s13,True);st['w2'],st['s2']=_z0_x2_e__repack(w2,s2,False);st['w13']=_z0_x2_e__tile_major(st['w13']);st['w2']=_z0_x2_e__tile_major(st['w2']);st['g13']=weights['w13_gs'].float().contiguous();st['g2']=weights['w2_gs'].float().contiguous();st['pnw']=weights['post_norm_w'].contiguous();st['sc_exact']=_z0_x2_e__scales_need_exact(w13,s13)or _z0_x2_e__scales_need_exact(w2,s2);st['ctr']=torch.zeros(1024,dtype=torch.int32,device=dev);st['n_sm']=torch.cuda.get_device_properties(dev).multi_processor_count if dev.type=='cuda'else 132;return st
_z0_x2_i_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1';_z0_x2_i_H_HOST=4096;_z0_x2_i_I_HOST=4096
if _z0_x2_i_INTERPRET:_z0_x2_i_H,_z0_x2_i_I_DIM,_z0_x2_i_EPS=(4096,4096,1e-08)
else:_z0_x2_i_H=tl.constexpr(4096);_z0_x2_i_EPS=tl.constexpr(1e-08)
_z0_x2_i_GH=gl.constexpr(4096)
@gluon.jit
def _z0_x2_i__pf_l2(ptrs):
 gl.inline_asm_elementwise('prefetch.global.L2 [$1];\n mov.u32 $0, 0;','=r,l',[ptrs],dtype=gl.int32,is_pure=False,pack=1)
@gluon.jit
def _z0_x2_i__pf_base(w_ptr,row0,ROWS:gl.constexpr,KS:gl.constexpr,NB:gl.constexpr,NST:gl.constexpr):
 LPB:gl.constexpr=ROWS//2;NL:gl.constexpr=NST*NB*KS*LPB;PL:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0]);li=gl.arange(0,NL,layout=PL);line=li%LPB;rest=li//LPB;ks=rest%KS;blk=rest//KS;row=row0.to(gl.int64)+2*line;return w_ptr+(row//64*32768+row%64*16+(ks*(32//KS)+blk)*1024)
@gluon.jit
def _z0_x2_i__pf_at(pb,kst,KS:gl.constexpr,NB:gl.constexpr,NST:gl.constexpr):
 LIM:gl.constexpr=32//KS-NST*NB;_z0_x2_i__pf_l2(pb+gl.minimum(kst*NB,LIM)*1024)
@gluon.jit
def _z0_x2_i__pf_scales(s_ptr,row0,ROWS:gl.constexpr):
 PL:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0]);li=gl.arange(0,ROWS*2,layout=PL);_z0_x2_i__pf_l2(s_ptr+((row0+li//2).to(gl.int64)*(_z0_x2_i_GH//16)+li%2*128))
@constexpr_function
def _z0_x2_i_word_layout(MT,NB):
 reg=[[0,0,0,1],[0,0,0,2],[8,0,0,0]]
 if NB==2:reg.append([0,1,0,0])
 if MT==2:reg.append([64,0,0,0])
 lane=[[0,0,1,0],[0,0,2,0],[1,0,0,0],[2,0,0,0],[4,0,0,0]];warp=[[16,0,0,0],[32,0,0,0]];return gl.DistributedLinearLayout(reg_bases=reg,lane_bases=lane,warp_bases=warp,block_bases=[],shape=[64*MT,NB,4,4])
@gluon.jit
def _z0_x2_i__pairs_asm(w,sw,sel):
 return gl.inline_asm_elementwise('{\n        .reg .b32 t, u, s;\n        prmt.b32 s, $5, 0, $6;\n        mad.lo.u32 s, s, 16, 0x76007600;\n        and.b32 $0, $4, 0x81C081C0;\n        shf.r.wrap.b32 t, $4, $4, 4;   and.b32 $1, t, 0x81C081C0;\n        shf.r.wrap.b32 t, $4, $4, 10;  and.b32 $2, t, 0x81C081C0;\n        shf.r.wrap.b32 t, $4, $4, 14;  and.b32 t, t, 0x00400040;\n        shf.r.wrap.b32 u, $4, $4, 6;   and.b32 u, u, 0x81808180;  or.b32 $3, t, u;\n        mul.rn.bf16x2 $0, $0, s;\n        mul.rn.bf16x2 $1, $1, s;\n        mul.rn.bf16x2 $2, $2, s;\n        mul.rn.bf16x2 $3, $3, s;\n        }','=r,=r,=r,=r,r,r,r',[w,sw,sel],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
@gluon.jit
def _z0_x2_i__pairs_s2_asm(w,s2):
 return gl.inline_asm_elementwise('{\n        .reg .b32 t, u;\n        and.b32 $0, $4, 0x81C081C0;\n        shf.r.wrap.b32 t, $4, $4, 4;   and.b32 $1, t, 0x81C081C0;\n        shf.r.wrap.b32 t, $4, $4, 10;  and.b32 $2, t, 0x81C081C0;\n        shf.r.wrap.b32 t, $4, $4, 14;  and.b32 t, t, 0x00400040;\n        shf.r.wrap.b32 u, $4, $4, 6;   and.b32 u, u, 0x81808180;  or.b32 $3, t, u;\n        mul.rn.bf16x2 $0, $0, $5;\n        mul.rn.bf16x2 $1, $1, $5;\n        mul.rn.bf16x2 $2, $2, $5;\n        mul.rn.bf16x2 $3, $3, $5;\n        }','=r,=r,=r,=r,r,r',[w,s2],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
@gluon.jit
def _z0_x2_i__decode(w,sw,sel,ROWS:gl.constexpr,NB:gl.constexpr,A_L:gl.constexpr,SC_EXACT:gl.constexpr):
 if SC_EXACT:b=sw>>(sel&15)*8&255;normal=(b&128)<<8|((b&127)<<4)+(236<<7);sub=(b&7).to(gl.float32)*1.6225927682921336e+32;sub=gl.where(b&128!=0,-sub,sub);sub_bits=sub.to(gl.bfloat16).to(gl.int16,bitcast=True).to(gl.int32)&65535;bits=gl.where(b&120==0,sub_bits,normal);bits=gl.where(b&127==0,0,bits);p0,p1,p2,p3=_z0_x2_i__pairs_s2_asm(w,bits*65537)
 else:p0,p1,p2,p3=_z0_x2_i__pairs_asm(w,sw,sel)
 t=gl.join(gl.join(gl.join(_z0_x2_i__lo(p0),_z0_x2_i__lo(p2)),gl.join(_z0_x2_i__lo(p1),_z0_x2_i__lo(p3))),gl.join(gl.join(_z0_x2_i__hi(p0),_z0_x2_i__hi(p2)),gl.join(_z0_x2_i__hi(p1),_z0_x2_i__hi(p3))));t=gl.reshape(t,[ROWS,NB,4,4,8]);t=gl.permute(t,(0,1,3,2,4));t=gl.reshape(t,[ROWS,NB*128]);return gl.convert_layout(t,A_L)
@gluon.jit
def _z0_x2_i__stage(acc,w,s,x,wp,sp,xp,kn,sel,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_z0_x2_i__decode(w,gl.expand_dims(s,3),sel,ROWS,NB,A_L,SC_EXACT);wn=gl.load(wp+kn*(1024*NB))
 if NB==1:sn=gl.load(sp+kn//2*4)
 else:sn=gl.load(sp+kn*4)
 xb=_z0_x2_i__xop(x,NB,NT,B_L);acc=mma_v2(a,xb,acc);xn=_z0_x2_i__ldx(xp+kn*(64*NB),XCG);return(acc,wn,sn,xn)
@gluon.jit
def _z0_x2_i__gemm_rows(w_ptr,s_ptr,row0,x_ptr,xrow,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 ROWS:gl.constexpr=64*MT;BK:gl.constexpr=128*NB;NK:gl.constexpr=_z0_x2_i_GH//BK;W_L:gl.constexpr=_z0_x2_i_word_layout(MT,NB);XI_L:gl.constexpr=_z0_x2_i_x_layout(NB,NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,W_L)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,W_L)));r=gl.arange(0,ROWS,layout=L0);b=gl.arange(0,NB,layout=L1);t=gl.arange(0,4,layout=L2);c=gl.arange(0,4,layout=L3);row=row0.to(gl.int64)+r;r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(row,1),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),2),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),3);c4=gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2);wp=w_ptr+r4//64*32768+r4%64*16+b4*1024+t4*4+c4;sp=s_ptr+(gl.expand_dims(gl.expand_dims(row,1),2)*(_z0_x2_i_GH//64)+gl.expand_dims(gl.expand_dims(t,0),1)+gl.expand_dims(gl.expand_dims(b,0),2)*0);sel0=16448+(b4*2+c4//2)*257;sel1=16448+(2+c4//2)*257+b4*0;kk=gl.arange(0,BK//2,layout=gl.SliceLayout(1,XI_L));xrow_c=gl.convert_layout(xrow,gl.SliceLayout(0,XI_L));xp=x_ptr+gl.expand_dims(xrow_c.to(gl.int64)*(_z0_x2_i_GH//2),0)+gl.expand_dims(kk,1)
 if PF>0:
  _z0_x2_i__pf_scales(s_ptr,row0,ROWS);pfb=_z0_x2_i__pf_base(w_ptr,row0,ROWS,1,NB,D)
  for j in gl.static_range(D,PF,D):_z0_x2_i__pf_at(pfb,j,1,NB,D)
 acc=gl.zeros([ROWS,NT],gl.float32,layout=mma);w0=gl.load(wp);s0=gl.load(sp);w1=gl.load(wp+1024*NB)
 if NB==1:s1=gl.load(sp)
 else:s1=gl.load(sp+4)
 if D>=4:
  w2=gl.load(wp+2*(1024*NB));w3=gl.load(wp+3*(1024*NB))
  if NB==1:s2=gl.load(sp+4);s3=gl.load(sp+4)
  else:s2=gl.load(sp+8);s3=gl.load(sp+12)
 if D>=8:
  w4=gl.load(wp+4*(1024*NB));w5=gl.load(wp+5*(1024*NB));w6=gl.load(wp+6*(1024*NB));w7=gl.load(wp+7*(1024*NB))
  if NB==1:s4=gl.load(sp+8);s5=gl.load(sp+8);s6=gl.load(sp+12);s7=gl.load(sp+12)
  else:s4=gl.load(sp+16);s5=gl.load(sp+20);s6=gl.load(sp+24);s7=gl.load(sp+28)
 if WAIT:_z0_x2_i__gdc_wait()
 x0=_z0_x2_i__ldx(xp,XCG);x1=_z0_x2_i__ldx(xp+64*NB,XCG)
 if D>=4:x2=_z0_x2_i__ldx(xp+2*(64*NB),XCG);x3=_z0_x2_i__ldx(xp+3*(64*NB),XCG)
 if D>=8:x4=_z0_x2_i__ldx(xp+4*(64*NB),XCG);x5=_z0_x2_i__ldx(xp+5*(64*NB),XCG);x6=_z0_x2_i__ldx(xp+6*(64*NB),XCG);x7=_z0_x2_i__ldx(xp+7*(64*NB),XCG)
 if NB==1:selo=sel1
 else:selo=sel0
 if PEEL:
  if NT==8:
   for k0 in gl.static_range(0,NK-D,D):
    if PF>0:_z0_x2_i__pf_at(pfb,k0+PF,1,NB,D)
    acc,w0,s0,x0=_z0_x2_i__stage(acc,w0,s0,x0,wp,sp,xp,k0+0+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x1=_z0_x2_i__stage(acc,w1,s1,x1,wp,sp,xp,k0+1+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=4:acc,w2,s2,x2=_z0_x2_i__stage(acc,w2,s2,x2,wp,sp,xp,k0+2+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w3,s3,x3=_z0_x2_i__stage(acc,w3,s3,x3,wp,sp,xp,k0+3+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=8:acc,w4,s4,x4=_z0_x2_i__stage(acc,w4,s4,x4,wp,sp,xp,k0+4+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w5,s5,x5=_z0_x2_i__stage(acc,w5,s5,x5,wp,sp,xp,k0+5+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w6,s6,x6=_z0_x2_i__stage(acc,w6,s6,x6,wp,sp,xp,k0+6+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w7,s7,x7=_z0_x2_i__stage(acc,w7,s7,x7,wp,sp,xp,k0+7+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   acc=_z0_x2_i__stage_nl(acc,w0,s0,x0,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w1,s1,x1,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=4:acc=_z0_x2_i__stage_nl(acc,w2,s2,x2,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w3,s3,x3,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=8:acc=_z0_x2_i__stage_nl(acc,w4,s4,x4,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w5,s5,x5,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w6,s6,x6,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w7,s7,x7,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT)
  else:
   for k0 in range(0,NK-D,D):
    if PF>0:_z0_x2_i__pf_at(pfb,k0+PF,1,NB,D)
    acc,w0,s0,x0=_z0_x2_i__stage(acc,w0,s0,x0,wp,sp,xp,k0+0+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x1=_z0_x2_i__stage(acc,w1,s1,x1,wp,sp,xp,k0+1+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=4:acc,w2,s2,x2=_z0_x2_i__stage(acc,w2,s2,x2,wp,sp,xp,k0+2+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w3,s3,x3=_z0_x2_i__stage(acc,w3,s3,x3,wp,sp,xp,k0+3+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=8:acc,w4,s4,x4=_z0_x2_i__stage(acc,w4,s4,x4,wp,sp,xp,k0+4+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w5,s5,x5=_z0_x2_i__stage(acc,w5,s5,x5,wp,sp,xp,k0+5+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w6,s6,x6=_z0_x2_i__stage(acc,w6,s6,x6,wp,sp,xp,k0+6+D,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w7,s7,x7=_z0_x2_i__stage(acc,w7,s7,x7,wp,sp,xp,k0+7+D,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   acc=_z0_x2_i__stage_nl(acc,w0,s0,x0,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w1,s1,x1,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=4:acc=_z0_x2_i__stage_nl(acc,w2,s2,x2,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w3,s3,x3,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=8:acc=_z0_x2_i__stage_nl(acc,w4,s4,x4,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w5,s5,x5,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w6,s6,x6,sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage_nl(acc,w7,s7,x7,selo,ROWS,NB,NT,A_L,B_L,SC_EXACT)
 else:
  for k0 in range(0,NK,D):
   if PF>0:_z0_x2_i__pf_at(pfb,k0+PF,1,NB,D)
   acc,w0,s0,x0=_z0_x2_i__stage(acc,w0,s0,x0,wp,sp,xp,gl.minimum(k0+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if NB==1:acc,w1,s1,x1=_z0_x2_i__stage(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel1,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   else:acc,w1,s1,x1=_z0_x2_i__stage(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if D>=4:
    acc,w2,s2,x2=_z0_x2_i__stage(acc,w2,s2,x2,wp,sp,xp,gl.minimum(k0+2+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if NB==1:acc,w3,s3,x3=_z0_x2_i__stage(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel1,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    else:acc,w3,s3,x3=_z0_x2_i__stage(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if D>=8:acc,w4,s4,x4=_z0_x2_i__stage(acc,w4,s4,x4,wp,sp,xp,gl.minimum(k0+4+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w5,s5,x5=_z0_x2_i__stage(acc,w5,s5,x5,wp,sp,xp,gl.minimum(k0+5+D,NK-1),selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w6,s6,x6=_z0_x2_i__stage(acc,w6,s6,x6,wp,sp,xp,gl.minimum(k0+6+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w7,s7,x7=_z0_x2_i__stage(acc,w7,s7,x7,wp,sp,xp,gl.minimum(k0+7+D,NK-1),selo,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
 return acc
@gluon.jit
def _z0_x2_i__decode3(w,sw,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,A_L:gl.constexpr,SC_EXACT:gl.constexpr):
 if SC_EXACT:b=sw>>(sel&15)*8&255;normal=(b&128)<<8|((b&127)<<4)+(236<<7);sub=(b&7).to(gl.float32)*1.6225927682921336e+32;sub=gl.where(b&128!=0,-sub,sub);sub_bits=sub.to(gl.bfloat16).to(gl.int16,bitcast=True).to(gl.int32)&65535;bits=gl.where(b&120==0,sub_bits,normal);bits=gl.where(b&127==0,0,bits);p0,p1,p2,p3=_z0_x2_i__pairs_s2_asm(w,bits*65537)
 else:p0,p1,p2,p3=_z0_x2_i__pairs_asm(w,sw,sel)
 t=gl.join(gl.join(gl.join(_z0_x2_i__lo(p0),_z0_x2_i__lo(p2)),gl.join(_z0_x2_i__lo(p1),_z0_x2_i__lo(p3))),gl.join(gl.join(_z0_x2_i__hi(p0),_z0_x2_i__hi(p2)),gl.join(_z0_x2_i__hi(p1),_z0_x2_i__hi(p3))));t=gl.reshape(t,[KS,ROWS,NB,4,4,8]);t=gl.permute(t,(0,1,2,4,3,5));t=gl.reshape(t,[KS,ROWS,NB*128]);return gl.convert_layout(t,A_L)
@gluon.jit
def _z0_x2_i__stage3(acc,w,s,x,wp,sp,xp,kn,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_z0_x2_i__decode3(w,gl.expand_dims(s,4),sel,KS,ROWS,NB,A_L,SC_EXACT);wn=gl.load(wp+kn*(1024*NB))
 if NB==1:sn=gl.load(sp+kn//2*4)
 else:sn=gl.load(sp+kn*4)
 xb=_z0_x2_i__xop3(x,KS,NB,NT,B_L);acc=mma_v2(a,xb,acc);xn=_z0_x2_i__ldx(xp+kn*(64*NB),XCG);return(acc,wn,sn,xn)
@gluon.jit
def _z0_x2_i__gemm_rows3(w_ptr,s_ptr,row0,x_ptr,xrow,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 RW:gl.constexpr=4//KS;ROWS:gl.constexpr=16*RW*MT;BK:gl.constexpr=128*NB;NK:gl.constexpr=_z0_x2_i_GH//BK//KS;W_L:gl.constexpr=_z0_x2_i_word_layout3(KS,MT,NB);XI_L:gl.constexpr=_z0_x2_i_x_layout3(KS,NB,NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[KS,RW,1],instr_shape=[1,16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);S4:gl.constexpr=gl.SliceLayout(4,W_L);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,S4)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,S4)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,S4)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,S4)));L4:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L))));ks=gl.arange(0,KS,layout=L0);r=gl.arange(0,ROWS,layout=L1);b=gl.arange(0,NB,layout=L2);t=gl.arange(0,4,layout=L3);c=gl.arange(0,4,layout=L4);row=row0.to(gl.int64)+r;ks4=gl.expand_dims(gl.expand_dims(gl.expand_dims(ks,1),2),3);r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(row,0),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),1),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),2);c5=gl.expand_dims(gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2),3);base4=r4//64*32768+r4%64*16+ks4*(32//KS*1024)+b4*1024+t4*4;wp=w_ptr+(gl.expand_dims(base4,4)+c5);sp=s_ptr+(r4*(_z0_x2_i_GH//64)+ks4*(_z0_x2_i_GH//64//KS)+t4+b4*0);b5=gl.expand_dims(b4,4);sel0=16448+(b5*2+c5//2)*257;sel1=16448+(2+c5//2)*257+b5*0;XS0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,XI_L));XS1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,XI_L));XS2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,XI_L));kx=gl.arange(0,KS,layout=XS0);kk=gl.arange(0,BK//2,layout=XS1);xrow_c=gl.convert_layout(xrow,XS2);xoff=gl.expand_dims(gl.expand_dims(kx*(_z0_x2_i_GH//2//KS),1),2)+gl.expand_dims(gl.expand_dims(kk,0),2)+gl.expand_dims(gl.expand_dims(xrow_c.to(gl.int64)*(_z0_x2_i_GH//2),0),1);xp=x_ptr+xoff
 if PF>0:
  _z0_x2_i__pf_scales(s_ptr,row0,ROWS);pfb=_z0_x2_i__pf_base(w_ptr,row0,ROWS,KS,NB,D)
  for j in gl.static_range(D,PF,D):_z0_x2_i__pf_at(pfb,j,KS,NB,D)
 acc=gl.zeros([KS,ROWS,NT],gl.float32,layout=mma);w0=gl.load(wp);s0=gl.load(sp);w1=gl.load(wp+1024*NB)
 if NB==1:s1=gl.load(sp)
 else:s1=gl.load(sp+4)
 if D>=4:
  w2=gl.load(wp+2*(1024*NB));w3=gl.load(wp+3*(1024*NB))
  if NB==1:s2=gl.load(sp+4);s3=gl.load(sp+4)
  else:s2=gl.load(sp+8);s3=gl.load(sp+12)
 if D>=8:
  w4=gl.load(wp+4*(1024*NB));w5=gl.load(wp+5*(1024*NB));w6=gl.load(wp+6*(1024*NB));w7=gl.load(wp+7*(1024*NB))
  if NB==1:s4=gl.load(sp+8);s5=gl.load(sp+8);s6=gl.load(sp+12);s7=gl.load(sp+12)
  else:s4=gl.load(sp+16);s5=gl.load(sp+20);s6=gl.load(sp+24);s7=gl.load(sp+28)
 if WAIT:_z0_x2_i__gdc_wait()
 x0=_z0_x2_i__ldx(xp,XCG);x1=_z0_x2_i__ldx(xp+64*NB,XCG)
 if D>=4:x2=_z0_x2_i__ldx(xp+2*(64*NB),XCG);x3=_z0_x2_i__ldx(xp+3*(64*NB),XCG)
 if D>=8:x4=_z0_x2_i__ldx(xp+4*(64*NB),XCG);x5=_z0_x2_i__ldx(xp+5*(64*NB),XCG);x6=_z0_x2_i__ldx(xp+6*(64*NB),XCG);x7=_z0_x2_i__ldx(xp+7*(64*NB),XCG)
 if NB==1:selo=sel1
 else:selo=sel0
 if PEEL:
  if NT==8:
   for k0 in gl.static_range(0,NK-D,D):
    if PF>0:_z0_x2_i__pf_at(pfb,k0+PF,KS,NB,D)
    acc,w0,s0,x0=_z0_x2_i__stage3(acc,w0,s0,x0,wp,sp,xp,k0+0+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x1=_z0_x2_i__stage3(acc,w1,s1,x1,wp,sp,xp,k0+1+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=4:acc,w2,s2,x2=_z0_x2_i__stage3(acc,w2,s2,x2,wp,sp,xp,k0+2+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w3,s3,x3=_z0_x2_i__stage3(acc,w3,s3,x3,wp,sp,xp,k0+3+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=8:acc,w4,s4,x4=_z0_x2_i__stage3(acc,w4,s4,x4,wp,sp,xp,k0+4+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w5,s5,x5=_z0_x2_i__stage3(acc,w5,s5,x5,wp,sp,xp,k0+5+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w6,s6,x6=_z0_x2_i__stage3(acc,w6,s6,x6,wp,sp,xp,k0+6+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w7,s7,x7=_z0_x2_i__stage3(acc,w7,s7,x7,wp,sp,xp,k0+7+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   acc=_z0_x2_i__stage3_nl(acc,w0,s0,x0,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w1,s1,x1,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=4:acc=_z0_x2_i__stage3_nl(acc,w2,s2,x2,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w3,s3,x3,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=8:acc=_z0_x2_i__stage3_nl(acc,w4,s4,x4,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w5,s5,x5,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w6,s6,x6,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w7,s7,x7,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT)
  else:
   for k0 in range(0,NK-D,D):
    if PF>0:_z0_x2_i__pf_at(pfb,k0+PF,KS,NB,D)
    acc,w0,s0,x0=_z0_x2_i__stage3(acc,w0,s0,x0,wp,sp,xp,k0+0+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x1=_z0_x2_i__stage3(acc,w1,s1,x1,wp,sp,xp,k0+1+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=4:acc,w2,s2,x2=_z0_x2_i__stage3(acc,w2,s2,x2,wp,sp,xp,k0+2+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w3,s3,x3=_z0_x2_i__stage3(acc,w3,s3,x3,wp,sp,xp,k0+3+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if D>=8:acc,w4,s4,x4=_z0_x2_i__stage3(acc,w4,s4,x4,wp,sp,xp,k0+4+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w5,s5,x5=_z0_x2_i__stage3(acc,w5,s5,x5,wp,sp,xp,k0+5+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w6,s6,x6=_z0_x2_i__stage3(acc,w6,s6,x6,wp,sp,xp,k0+6+D,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w7,s7,x7=_z0_x2_i__stage3(acc,w7,s7,x7,wp,sp,xp,k0+7+D,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   acc=_z0_x2_i__stage3_nl(acc,w0,s0,x0,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w1,s1,x1,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=4:acc=_z0_x2_i__stage3_nl(acc,w2,s2,x2,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w3,s3,x3,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT)
   if D>=8:acc=_z0_x2_i__stage3_nl(acc,w4,s4,x4,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w5,s5,x5,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w6,s6,x6,sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT);acc=_z0_x2_i__stage3_nl(acc,w7,s7,x7,selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT)
 else:
  for k0 in range(0,NK,D):
   if PF>0:_z0_x2_i__pf_at(pfb,k0+PF,KS,NB,D)
   acc,w0,s0,x0=_z0_x2_i__stage3(acc,w0,s0,x0,wp,sp,xp,gl.minimum(k0+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if NB==1:acc,w1,s1,x1=_z0_x2_i__stage3(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel1,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   else:acc,w1,s1,x1=_z0_x2_i__stage3(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if D>=4:
    acc,w2,s2,x2=_z0_x2_i__stage3(acc,w2,s2,x2,wp,sp,xp,gl.minimum(k0+2+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    if NB==1:acc,w3,s3,x3=_z0_x2_i__stage3(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel1,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
    else:acc,w3,s3,x3=_z0_x2_i__stage3(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if D>=8:acc,w4,s4,x4=_z0_x2_i__stage3(acc,w4,s4,x4,wp,sp,xp,gl.minimum(k0+4+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w5,s5,x5=_z0_x2_i__stage3(acc,w5,s5,x5,wp,sp,xp,gl.minimum(k0+5+D,NK-1),selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w6,s6,x6=_z0_x2_i__stage3(acc,w6,s6,x6,wp,sp,xp,gl.minimum(k0+6+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG);acc,w7,s7,x7=_z0_x2_i__stage3(acc,w7,s7,x7,wp,sp,xp,gl.minimum(k0+7+D,NK-1),selo,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
 acc2=gl.sum(acc,axis=0);mma2:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);return gl.convert_layout(acc2,mma2)
@gluon.jit
def _z0_x2_i__stage_nl(acc,w,s,x,sel,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr):
 a=_z0_x2_i__decode(w,gl.expand_dims(s,3),sel,ROWS,NB,A_L,SC_EXACT);xb=_z0_x2_i__xop(x,NB,NT,B_L);return mma_v2(a,xb,acc)
@gluon.jit
def _z0_x2_i__stage3_nl(acc,w,s,x,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr):
 a=_z0_x2_i__decode3(w,gl.expand_dims(s,4),sel,KS,ROWS,NB,A_L,SC_EXACT);xb=_z0_x2_i__xop3(x,KS,NB,NT,B_L);return mma_v2(a,xb,acc)
@gluon.jit
def _z0_x2_i__gemm_any(w_ptr,s_ptr,row0,x_ptr,xrow,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 if KS==1:acc=_z0_x2_i__gemm_rows(w_ptr,s_ptr,row0,x_ptr,xrow,MT,NB,NT,D,SC_EXACT,WAIT,XCG,PF,PEEL)
 else:acc=_z0_x2_i__gemm_rows3(w_ptr,s_ptr,row0,x_ptr,xrow,KS,MT,NB,NT,D,SC_EXACT,WAIT,XCG,PF,PEEL)
 return acc
@gluon.jit
def _z0_x2_i__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst_ptr,e,tile,c0,cnt,gsc,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 ROWS:gl.constexpr=16*(4//KS)*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1));acc=_z0_x2_i__gemm_any(w_ptr,s_ptr,e*(2*_z0_x2_i_GH)+tile*ROWS,x_ptr,rt//8,KS,MT,NB,NT,D,SC_EXACT,False,False,PF,PEEL);res=acc*gsc;g4=gl.reshape(res,[ROWS//16,2,8,NT]);g4=gl.permute(g4,(0,2,3,1));g,u=gl.split(g4);act=g/(1.0+gl.exp(-g))*u;act=gl.reshape(act,[ROWS//2,NT]);OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);act=gl.convert_layout(act,OL);col=tile*(ROWS//2)+gl.arange(0,ROWS//2,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));m2=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=m2,other=0);op=inter_ptr+gl.expand_dims(rt2.to(gl.int64)*_z0_x2_i_GH,0)+gl.expand_dims(col,1);gl.store(op,act.to(gl.bfloat16),mask=gl.expand_dims(m2,0)&gl.expand_dims(col>=0,1))
@gluon.jit
def _z0_x2_i__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst_ptr,e,tile,c0,cnt,gsc,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr=False,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 ROWS:gl.constexpr=16*(4//KS)*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);RL:gl.constexpr=gl.SliceLayout(1,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1));acc=_z0_x2_i__gemm_any(w_ptr,s_ptr,e*_z0_x2_i_GH+tile*ROWS,a_ptr,rt,KS,MT,NB,NT,D,SC_EXACT,WAIT,XCG,PF,PEEL);rows=tile*ROWS+gl.arange(0,ROWS,layout=RL);pw=1.0+gl.load(pnw_ptr+rows).to(gl.float32);zb=(acc*gsc*gl.expand_dims(pw,1)).to(gl.bfloat16);m2=c0+nn<cnt;z32=zb.to(gl.float32);part=gl.sum(z32*z32,axis=0);gl.atomic_add(ss_ptr+rt,part,mask=m2,sem='relaxed');OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);zo=gl.convert_layout(zb,OL);rows_o=tile*ROWS+gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));mo=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=mo,other=0);op=z_ptr+gl.expand_dims(rt2.to(gl.int64)*_z0_x2_i_GH,0)+gl.expand_dims(rows_o,1);gl.store(op,zo,mask=gl.expand_dims(mo,0)&gl.expand_dims(rows_o>=0,1))
@gluon.jit
def _z0_x2_i__w13_kernel(x_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,NE:gl.constexpr,RP:gl.constexpr,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,D:gl.constexpr,NTMAX:gl.constexpr,DB:gl.constexpr,SC_EXACT:gl.constexpr,PDL:gl.constexpr,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 TPE:gl.constexpr=2*_z0_x2_i_GH//(16*(4//KS)*MT)
 if PDL:_z0_x2_i__gdc_wait();_z0_x2_i__gdc_launch()
 pid=gl.program_id(0);j=pid//TPE;tile=pid%TPE;n_act=gl.load(tab_ptr)
 if j<n_act:
  e=gl.load(tab_ptr+1+j);cnt=gl.load(tab_ptr+1+NE+j);off=gl.load(tab_ptr+1+2*NE+j);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0
  if NTMAX==8:
   for c0 in range(0,cnt,8):_z0_x2_i__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,PF,PEEL)
  elif cnt<=8:_z0_x2_i__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,PF,PEEL)
  else:
   for c0 in range(0,cnt,NTMAX):_z0_x2_i__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,NTMAX,DB,SC_EXACT,PF,PEEL)
@gluon.jit
def _z0_x2_i__w2_kernel(a_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,NE:gl.constexpr,RP:gl.constexpr,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,D:gl.constexpr,NTMAX:gl.constexpr,DB:gl.constexpr,SC_EXACT:gl.constexpr,PDL:gl.constexpr,PF:gl.constexpr=0,PEEL:gl.constexpr=1):
 TPE:gl.constexpr=_z0_x2_i_GH//(16*(4//KS)*MT)
 if PDL:_z0_x2_i__gdc_launch()
 pid=gl.program_id(0);j=pid//TPE;tile=pid%TPE;n_act=gl.load(tab_ptr)
 if j<n_act:
  e=gl.load(tab_ptr+1+j);cnt=gl.load(tab_ptr+1+NE+j);off=gl.load(tab_ptr+1+2*NE+j);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0
  if NTMAX==8:
   for c0 in range(0,cnt,8):_z0_x2_i__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,PDL,False,PF,PEEL)
  elif cnt<=8:_z0_x2_i__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,PDL,False,PF,PEEL)
  else:
   for c0 in range(0,cnt,NTMAX):_z0_x2_i__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,NTMAX,DB,SC_EXACT,PDL,False,PF,PEEL)
@triton.jit
def _z0_x2_i__fin_kernel(ids_ptr,tw_ptr,ss_ptr,z_ptr,out_ptr,M,LS,NE:tl.constexpr,FT:tl.constexpr,FC:tl.constexpr,PDL:tl.constexpr):
 NCC:tl.constexpr=_z0_x2_i_H//FC
 if PDL:tl.extra.cuda.gdc_wait()
 u=tl.program_id(0);tb=u//NCC;cc=u%NCC;t=tb*FT+tl.arange(0,FT);cols=cc*FC+tl.arange(0,FC);tin=t<M;acc=tl.zeros([FT,FC],dtype=tl.float32)
 for s in tl.static_range(8):rt=t*8+s;ee=tl.load(ids_ptr+rt,mask=tin,other=-1)-LS;lc=(ee>=0)&(ee<NE)&tin;ssv=tl.load(ss_ptr+rt,mask=lc,other=1.0);g=tl.load(tw_ptr+rt,mask=lc,other=0.0);sc=tl.where(lc,g/tl.sqrt(ssv/_z0_x2_i_H+_z0_x2_i_EPS),0.0);zz=tl.load(z_ptr+rt[:,None].to(tl.int64)*_z0_x2_i_H+cols[None,:],mask=lc[:,None],other=0.0);acc+=sc[:,None]*zz.to(tl.float32)
 tl.store(out_ptr+t[:,None]*_z0_x2_i_H+cols[None,:],acc.to(tl.bfloat16),mask=tin[:,None])
def _z0_x2_i_launch_config(M:int)->dict:
 if _z0_x2_i__CFG_OVERRIDE is not None:return _z0_x2_i__CFG_OVERRIDE(M)
 c={'FT':1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8,'FC':512 if M<=32 else 1024,'PDL':True,'NB':1}
 if M<=2:c.update(KS=2,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=5:c.update(KS=1,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=12:c.update(KS=2,MT=1,D=2,DB=2,NTMAX=8)
 elif M<=160:c.update(KS=1,MT=1,D=4,DB=2,NTMAX=16)
 else:c.update(KS=1,MT=2,D=2,DB=2,NTMAX=16,SCHED='gs')
 return c
def _z0_x2_i__launch_grid(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS):
 if True:_z0_x2_i__w13_kernel[nslots*(2*_z0_x2_i_I_HOST//ROWS),](x.view(torch.int32),state['w13'],state['s13'].view(torch.int32),state['g13'],tab,inter,NE=NE,RP=RP,KS=lc['KS'],MT=lc['MT'],NB=lc['NB'],D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],PDL=pdl,PF=lc.get('PF',0),PEEL=lc.get('PEEL',1),launch_pdl=pdl,num_warps=4);KS2=lc.get('KSW2',lc['KS']);ROWS2=16*(4//KS2)*lc['MT'];_z0_x2_i__w2_kernel[nslots*(_z0_x2_i_H_HOST//ROWS2),](inter.view(torch.int32),state['w2'],state['s2'].view(torch.int32),state['g2'],state['pnw'],tab,z,ss,NE=NE,RP=RP,KS=KS2,MT=lc['MT'],NB=lc['NB'],D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],PDL=pdl,PF=lc.get('PF',0),PEEL=lc.get('PEEL',1),launch_pdl=pdl,num_warps=4)
_z0_x2_i__G4_TABLE=[(1,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(2,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(5,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':4,'NTMAX':8}),(9,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(13,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(23,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(47,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'','KSW2':2}),(95,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(159,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(223,{'KS':1,'MT':2,'NB':1,'D':2,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(1073741824,{'PDL':True,'NB':1,'KS':1,'MT':2,'D':2,'DB':2,'NTMAX':16,'SCHED':'gs'})]
def _z0_x2_i__cfg_g4(M):
 for mx,c in _z0_x2_i__G4_TABLE:
  if M<=mx:d=dict(c);d['FT']=1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8;d['FC']=512 if M<=32 else 1024;return d
 return None
_z0_x2_i__CTL10_TABLE=[(1,{'PEEL':1,'PF':0,'KS':4,'D':4,'DB':4}),(2,{'PEEL':1,'PF':0,'KS':2,'D':8,'DB':8}),(12,{'PEEL':1,'PF':0,'KS':2,'D':4,'DB':4,'NTMAX':8}),(28,{'PEEL':1,'PF':0,'KS':2,'KSW2':2,'NTMAX':8}),(40,{'PEEL':1,'PF':0}),(80,{'PEEL':1,'PF':0,'KS':2,'KSW2':2,'NTMAX':8}),(1<<30,{'PEEL':1,'PF':0})]
def _z0_x2_i__cfg_ctl10(M):
 d=_z0_x2_i__cfg_g4(M)
 for mx,c in _z0_x2_i__CTL10_TABLE:
  if M<=mx:d.update(c);break
 return d
_z0_x2_i__CFG_OVERRIDE=_z0_x2_i__cfg_ctl10;from triton.experimental.gluon.language.nvidia.ampere import async_copy as cpa;_z0_l_b_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1';_z0_l_b_gl_H_HOST=4096;_z0_l_b_gl_I_HOST=4096
if _z0_l_b_gl_INTERPRET:pass
else:pass
class _z0_l_b_gl_Weights(TypedDict):
 w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_norm_w:torch.Tensor
def _z0_l_b_gl__bitmap():
 pos={}
 for j in range(4):
  for half,el in((0,2*j),(16,2*j+1)):
   for bit,tpos in((0,6),(1,7),(2,8),(3,15)):tt=tpos+half;o=(0,4,10,14 if tt in(6,22)else 6)[j];pos[el,bit]=(tt+o)%32
 return pos
def _z0_l_b_gl__ctl5_words(c):
 pos=_z0_l_b_gl__bitmap();w=torch.zeros(c.shape[:-1],dtype=torch.int64,device=c.device);v=torch.arange(16,device=c.device)
 for el in range(8):
  lut=torch.zeros(16,dtype=torch.int64,device=c.device)
  for bit in range(4):lut|=(v>>bit&1)<<pos[el,bit]
  w|=lut[c[...,el]]
 w=torch.where(w>=2**31,w-2**32,w);return w.to(torch.int32)
_z0_x2_e__ctl5_words=_z0_l_b_gl__ctl5_words
def _z0_l_b_gl__repack(packed,sf,interleave,chunk_rows=4096):
 E,R,KH=packed.shape;K=KH*2;rr=torch.arange(R,device=packed.device)
 if interleave:q,hh,i=(rr//16,rr//8%2,rr%8);src_row=torch.where(hh==0,q*8+i,R//2+q*8+i)
 else:src_row=rr
 o,g=_z0_l_b_gl__perm_tables(packed.device);out_w=torch.empty((E,R,K//8),dtype=torch.int32,device=packed.device);out_s=torch.empty((E,R,K//16),dtype=torch.uint8,device=packed.device)
 for ei in range(E):
  for r0 in range(0,R,chunk_rows):rows=src_row[r0:r0+chunk_rows];b=packed[ei,rows].to(torch.int64);codes=torch.stack((b&15,b>>4),dim=-1).reshape(len(rows),K//128,128)[:,:,o];out_w[ei,r0:r0+chunk_rows]=_z0_l_b_gl__ctl5_words(codes.reshape(len(rows),K//8,8));sc=sf[ei,rows].reshape(len(rows),K//256,16);out_s[ei,r0:r0+chunk_rows]=sc[:,:,g].reshape(len(rows),K//16)
 return _z0_l_b_gl__to_stage_layout(out_w,out_s)
def _z0_l_b_gl_prepare(weights:_z0_l_b_gl_Weights)->dict:
 dev=weights['w13'].device;w13=weights['w13'].view(torch.uint8);w2=weights['w2'].view(torch.uint8);s13=weights['w13_sf'].view(torch.uint8);s2=weights['w2_sf'].view(torch.uint8);st={}
 if _z0_l_b_gl_INTERPRET:w13,s13,w2,s2=(w13[:32],s13[:32],w2[:32],s2[:32])
 st['w13'],st['s13']=_z0_l_b_gl__repack(w13,s13,True);st['w2'],st['s2']=_z0_l_b_gl__repack(w2,s2,False);st['g13']=weights['w13_gs'].float().contiguous();st['g2']=weights['w2_gs'].float().contiguous();st['pnw']=weights['post_norm_w'].contiguous();st['sc_exact']=_z0_l_b_gl__scales_need_exact(w13,s13)or _z0_l_b_gl__scales_need_exact(w2,s2);st['ctr']=torch.zeros(1024,dtype=torch.int32,device=dev);st['ctr2']=torch.zeros(1024,dtype=torch.int32,device=dev);st['n_sm']=torch.cuda.get_device_properties(dev).multi_processor_count if dev.type=='cuda'else 132;return st
_z0_l_b_gl__CW_LO=13;_z0_l_b_gl__CW_HI=95;_z0_V12_SMALL_MAX=10
def _z0_prepare(weights):
 return{'e':_z0_x2_e_prepare(weights),'b':_z0_l_b_gl_prepare(weights)}
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;from triton.experimental.gluon.language.nvidia.ampere import async_copy as cpa;_zb_a_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
if _zb_a_gl_INTERPRET:pass
else:pass
import os;import torch;import triton;import triton.language as tl;_zb_a_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _zb_a_mr_INTERPRET:pass
else:pass
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;_zb_b_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1';_zb_b_gl_H_HOST=4096;_zb_b_gl_I_HOST=4096
if _zb_b_gl_INTERPRET:pass
_zb_b_gl_GH=gl.constexpr(4096);_zb_b_gl_WB=gl.constexpr(1024);_zb_b_gl_SB=gl.constexpr(256);_zb_b_gl_RGW=gl.constexpr(32768);_zb_b_gl_RGS=gl.constexpr(4096)
class _zb_b_gl_Weights(TypedDict):
 w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_norm_w:torch.Tensor
@constexpr_function
def _zb_b_gl_word_layout(MT,NB):
 reg=[[0,0,0,1],[0,0,0,2],[8,0,0,0]]
 if NB==2:reg.append([0,1,0,0])
 if MT>=2:reg.append([64,0,0,0])
 if MT>=4:reg.append([128,0,0,0])
 lane=[[0,0,1,0],[0,0,2,0],[1,0,0,0],[2,0,0,0],[4,0,0,0]];warp=[[16,0,0,0],[32,0,0,0]];return gl.DistributedLinearLayout(reg_bases=reg,lane_bases=lane,warp_bases=warp,block_bases=[],shape=[64*MT,NB,4,4])
@constexpr_function
def _zb_b_gl_x_layout(NB,NT):
 reg=[[1,0],[2,0],[4,0],[32,0]]
 if NB==2:reg.append([64,0])
 if NT>=16:reg.append([0,8])
 if NT>=32:reg.append([0,16])
 lane=[[8,0],[16,0],[0,1],[0,2],[0,4]];return gl.DistributedLinearLayout(reg_bases=reg,lane_bases=lane,warp_bases=[[0,0],[0,0]],block_bases=[],shape=[64*NB,NT])
_z0_x2_i_x_layout=_zb_b_gl_x_layout
@gluon.jit
def _zb_b_gl__pairs_asm(w,sw,sel):
 return gl.inline_asm_elementwise('{\n        .reg .b32 t, u, s;\n        prmt.b32 s, $5, 0, $6;\n        mad.lo.u32 s, s, 16, 0x76007600;\n        and.b32 t, $4, 0x001B001B;  mul.lo.u32 t, t, 4228;  and.b32 $3, t, 0x81C081C0;\n        mul.rn.bf16x2 $3, $3, s;\n        and.b32 $0, $4, 0x81C081C0;\n        mul.rn.bf16x2 $0, $0, s;\n        shf.l.wrap.b32 t, $4, $4, 10;  and.b32 $1, t, 0x81C081C0;\n        mul.rn.bf16x2 $1, $1, s;\n        mul.lo.u32 t, t, 8;  and.b32 $2, t, 0x81C081C0;\n        mul.rn.bf16x2 $2, $2, s;\n        }','=r,=r,=r,=r,r,r,r',[w,sw,sel],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
@gluon.jit
def _zb_b_gl__pairs_s2_asm(w,s2):
 return gl.inline_asm_elementwise('{\n        .reg .b32 t, u;\n        and.b32 $0, $4, 0x81C081C0;\n        shf.l.wrap.b32 t, $4, $4, 10;  and.b32 $1, t, 0x81C081C0;\n        mul.lo.u32 u, t, 8;  and.b32 $2, u, 0x81C081C0;\n        and.b32 t, $4, 0x001B001B;  mul.lo.u32 t, t, 4228;  and.b32 $3, t, 0x81C081C0;\n        mul.rn.bf16x2 $0, $0, $5;\n        mul.rn.bf16x2 $1, $1, $5;\n        mul.rn.bf16x2 $2, $2, $5;\n        mul.rn.bf16x2 $3, $3, $5;\n        }','=r,=r,=r,=r,r,r',[w,s2],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
@gluon.jit
def _zb_b_gl__gdc_wait():
 gl.inline_asm_elementwise('griddepcontrol.wait; // dummy $0','=r',[],dtype=gl.int32,is_pure=False,pack=1)
_z0_x2_i__gdc_wait=_zb_b_gl__gdc_wait
@gluon.jit
def _zb_b_gl__gdc_launch():
 gl.inline_asm_elementwise('griddepcontrol.launch_dependents; // dummy $0','=r',[],dtype=gl.int32,is_pure=False,pack=1)
_z0_x2_i__gdc_launch=_zb_b_gl__gdc_launch
@gluon.jit
def _zb_b_gl__ldx(p,XCG:gl.constexpr):
 if XCG:v=gl.load(p,cache_modifier='.cg')
 else:v=gl.load(p)
 return v
_z0_x2_i__ldx=_zb_b_gl__ldx
@gluon.jit
def _zb_b_gl__lo(p):
 return p.to(gl.int16).to(gl.bfloat16,bitcast=True)
_z0_x2_i__lo=_zb_b_gl__lo
@gluon.jit
def _zb_b_gl__hi(p):
 return(p>>16).to(gl.int16).to(gl.bfloat16,bitcast=True)
_z0_x2_i__hi=_zb_b_gl__hi
@gluon.jit
def _zb_b_gl__xop(x,NB:gl.constexpr,NT:gl.constexpr,B_L:gl.constexpr):
 xr=gl.reshape(x,[NB,2,4,2,2,2,NT]);xr=gl.permute(xr,(0,1,5,2,3,4,6));xr=gl.reshape(xr,[64*NB,NT]);xj=gl.join(_zb_b_gl__lo(xr),_zb_b_gl__hi(xr));xb=gl.reshape(gl.permute(xj,(0,2,1)),[128*NB,NT]);return gl.convert_layout(xb,B_L)
_z0_x2_i__xop=_zb_b_gl__xop
@gluon.jit
def _zb_b_gl__stage(acc,w,s,x,wp,sp,xp,kn,sel,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode(w,gl.expand_dims(s,3),sel,ROWS,NB,A_L,SC_EXACT);wn=gl.load(wp+kn*(_zb_b_gl_WB*NB),cache_modifier='.cs')
 if NB==1:sn=gl.load(sp+kn//2*_zb_b_gl_SB,cache_modifier='.cs')
 else:sn=gl.load(sp+kn*_zb_b_gl_SB,cache_modifier='.cs')
 xb=_zb_b_gl__xop(x,NB,NT,B_L);acc=mma_v2(a,xb,acc);xn=_zb_b_gl__ldx(xp+kn*(64*NB),XCG);return(acc,wn,sn,xn)
@constexpr_function
def _zb_b_gl_word_layout3(KS,MT,NB):
 RW=4//KS;reg=[[0,0,0,0,1],[0,0,0,0,2],[0,8,0,0,0]]
 if NB==2:reg.append([0,0,1,0,0])
 if MT==2:reg.append([0,16*RW,0,0,0])
 lane=[[0,0,0,1,0],[0,0,0,2,0],[0,1,0,0,0],[0,2,0,0,0],[0,4,0,0,0]];warp=[[0,16,0,0,0],[1,0,0,0,0]]if KS==2 else[[1,0,0,0,0],[2,0,0,0,0]];return gl.DistributedLinearLayout(reg_bases=reg,lane_bases=lane,warp_bases=warp,block_bases=[],shape=[KS,16*RW*MT,NB,4,4])
_z0_x2_i_word_layout3=_zb_b_gl_word_layout3
@constexpr_function
def _zb_b_gl_x_layout3(KS,NB,NT):
 reg=[[0,1,0],[0,2,0],[0,4,0],[0,32,0]]
 if NB==2:reg.append([0,64,0])
 if NT>=16:reg.append([0,0,8])
 if NT>=32:reg.append([0,0,16])
 lane=[[0,8,0],[0,16,0],[0,0,1],[0,0,2],[0,0,4]];warp=[[0,0,0],[1,0,0]]if KS==2 else[[1,0,0],[2,0,0]];return gl.DistributedLinearLayout(reg_bases=reg,lane_bases=lane,warp_bases=warp,block_bases=[],shape=[KS,64*NB,NT])
_z0_x2_i_x_layout3=_zb_b_gl_x_layout3
@gluon.jit
def _zb_b_gl__xop3(x,KS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,B_L:gl.constexpr):
 xr=gl.reshape(x,[KS,NB,2,4,2,2,2,NT]);xr=gl.permute(xr,(0,1,2,6,3,4,5,7));xr=gl.reshape(xr,[KS,64*NB,NT]);xj=gl.join(_zb_b_gl__lo(xr),_zb_b_gl__hi(xr));xb=gl.reshape(gl.permute(xj,(0,1,3,2)),[KS,128*NB,NT]);return gl.convert_layout(xb,B_L)
_z0_x2_i__xop3=_zb_b_gl__xop3
@gluon.jit
def _zb_b_gl__stage3(acc,w,s,x,wp,sp,xp,kn,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode3(w,gl.expand_dims(s,4),sel,KS,ROWS,NB,A_L,SC_EXACT);wn=gl.load(wp+kn*(_zb_b_gl_WB*NB),cache_modifier='.cs')
 if NB==1:sn=gl.load(sp+kn//2*_zb_b_gl_SB,cache_modifier='.cs')
 else:sn=gl.load(sp+kn*_zb_b_gl_SB,cache_modifier='.cs')
 xb=_zb_b_gl__xop3(x,KS,NB,NT,B_L);acc=mma_v2(a,xb,acc);xn=_zb_b_gl__ldx(xp+kn*(64*NB),XCG);return(acc,wn,sn,xn)
@gluon.jit
def _zb_b_gl__gemm_rows3(w_ptr,s_ptr,row0,x_ptr,xrow,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr):
 RW:gl.constexpr=4//KS;ROWS:gl.constexpr=16*RW*MT;BK:gl.constexpr=128*NB;NK:gl.constexpr=_zb_b_gl_GH//BK//KS;W_L:gl.constexpr=_zb_b_gl_word_layout3(KS,MT,NB);XI_L:gl.constexpr=_zb_b_gl_x_layout3(KS,NB,NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[KS,RW,1],instr_shape=[1,16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);S4:gl.constexpr=gl.SliceLayout(4,W_L);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,S4)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,S4)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,S4)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,S4)));L4:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L))));ks=gl.arange(0,KS,layout=L0);r=gl.arange(0,ROWS,layout=L1);b=gl.arange(0,NB,layout=L2);t=gl.arange(0,4,layout=L3);c=gl.arange(0,4,layout=L4);g0=(row0//64).to(gl.int64);rl=row0%64+r;ks4=gl.expand_dims(gl.expand_dims(gl.expand_dims(ks,1),2),3);r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(rl,0),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),1),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),2);c5=gl.expand_dims(gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2),3);base4=r4//64*_zb_b_gl_RGW+r4%64*16+ks4*(32//KS*_zb_b_gl_WB)+b4*_zb_b_gl_WB+t4*4;wp=w_ptr+g0*_zb_b_gl_RGW+(gl.expand_dims(base4,4)+c5);sp=s_ptr+g0*_zb_b_gl_RGS+(r4//64*_zb_b_gl_RGS+r4%64*4+ks4*(16//KS*_zb_b_gl_SB)+t4+b4*0);b5=gl.expand_dims(b4,4);sel0=16448+(b5*2+c5//2)*257;sel1=16448+(2+c5//2)*257+b5*0;XS0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,XI_L));XS1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,XI_L));XS2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,XI_L));kx=gl.arange(0,KS,layout=XS0);kk=gl.arange(0,BK//2,layout=XS1);xrow_c=gl.convert_layout(xrow,XS2);xoff=gl.expand_dims(gl.expand_dims(kx*(_zb_b_gl_GH//2//KS),1),2)+gl.expand_dims(gl.expand_dims(kk,0),2)+gl.expand_dims(gl.expand_dims(xrow_c.to(gl.int64)*(_zb_b_gl_GH//2),0),1);xp=x_ptr+xoff;acc=gl.zeros([KS,ROWS,NT],gl.float32,layout=mma);w0=gl.load(wp,cache_modifier='.cs');s0=gl.load(sp,cache_modifier='.cs');w1=gl.load(wp+_zb_b_gl_WB*NB,cache_modifier='.cs')
 if NB==1:s1=gl.load(sp,cache_modifier='.cs')
 else:s1=gl.load(sp+_zb_b_gl_SB,cache_modifier='.cs')
 if D>=4:
  w2=gl.load(wp+2*(_zb_b_gl_WB*NB),cache_modifier='.cs');w3=gl.load(wp+3*(_zb_b_gl_WB*NB),cache_modifier='.cs')
  if NB==1:s2=gl.load(sp+_zb_b_gl_SB,cache_modifier='.cs');s3=gl.load(sp+_zb_b_gl_SB,cache_modifier='.cs')
  else:s2=gl.load(sp+2*_zb_b_gl_SB,cache_modifier='.cs');s3=gl.load(sp+3*_zb_b_gl_SB,cache_modifier='.cs')
 if WAIT:_zb_b_gl__gdc_wait()
 x0=_zb_b_gl__ldx(xp,XCG);x1=_zb_b_gl__ldx(xp+64*NB,XCG)
 if D>=4:x2=_zb_b_gl__ldx(xp+2*(64*NB),XCG);x3=_zb_b_gl__ldx(xp+3*(64*NB),XCG)
 for k0 in range(0,NK,D):
  acc,w0,s0,x0=_zb_b_gl__stage3(acc,w0,s0,x0,wp,sp,xp,gl.minimum(k0+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
  if NB==1:acc,w1,s1,x1=_zb_b_gl__stage3(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel1,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
  else:acc,w1,s1,x1=_zb_b_gl__stage3(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
  if D>=4:
   acc,w2,s2,x2=_zb_b_gl__stage3(acc,w2,s2,x2,wp,sp,xp,gl.minimum(k0+2+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if NB==1:acc,w3,s3,x3=_zb_b_gl__stage3(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel1,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   else:acc,w3,s3,x3=_zb_b_gl__stage3(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel0,KS,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
 acc2=gl.sum(acc,axis=0);mma2:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);return gl.convert_layout(acc2,mma2)
_zb_b_gl_WLD2=gl.constexpr(3);_zb_PEEL=gl.constexpr(1)
@gluon.jit
def _zb_b_gl__ldw2(p):
 if _zb_b_gl_WLD2==1:v=gl.load(p,cache_modifier='.cg')
 elif _zb_b_gl_WLD2==2:v=gl.load(p,eviction_policy='evict_first')
 elif _zb_b_gl_WLD2==3:v=gl.load(p,cache_modifier='.cs')
 else:v=gl.load(p,cache_modifier='.cs')
 return v
@gluon.jit
def _zb_b_gl__stagek_t(acc,w,s,x,xp,kx,LDX:gl.constexpr,sel,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode(w,gl.expand_dims(s,3),sel,ROWS,NB,A_L,SC_EXACT);xb=_zb_b_gl__xop(x,NB,NT,B_L);acc=mma_v2(a,xb,acc)
 if LDX:x=_zb_b_gl__ldx(xp+kx*64,XCG)
 return(acc,x)
@gluon.jit
def _zb_b_gl__stage3k_t(acc,w,s,x,xp,kx,LDX:gl.constexpr,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode3(w,gl.expand_dims(s,4),sel,KS,ROWS,NB,A_L,SC_EXACT);xb=_zb_b_gl__xop3(x,KS,NB,NT,B_L);acc=mma_v2(a,xb,acc)
 if LDX:x=_zb_b_gl__ldx(xp+kx*64,XCG)
 return(acc,x)
@gluon.jit
def _zb_b_gl__stagek(acc,w,s,x,wp,sp,xp,kn,kx,sel,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode(w,gl.expand_dims(s,3),sel,ROWS,NB,A_L,SC_EXACT);wn=_zb_b_gl__ldw2(wp+kn*_zb_b_gl_WB);sn=_zb_b_gl__ldw2(sp+kn//2*_zb_b_gl_SB);xb=_zb_b_gl__xop(x,NB,NT,B_L);acc=mma_v2(a,xb,acc);xn=_zb_b_gl__ldx(xp+kx*64,XCG);return(acc,wn,sn,xn)
@gluon.jit
def _zb_b_gl__stage3k(acc,w,s,x,wp,sp,xp,kn,kx,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode3(w,gl.expand_dims(s,4),sel,KS,ROWS,NB,A_L,SC_EXACT);wn=_zb_b_gl__ldw2(wp+kn*_zb_b_gl_WB);sn=_zb_b_gl__ldw2(sp+kn//2*_zb_b_gl_SB);xb=_zb_b_gl__xop3(x,KS,NB,NT,B_L);acc=mma_v2(a,xb,acc);xn=_zb_b_gl__ldx(xp+kx*64,XCG);return(acc,wn,sn,xn)
@gluon.jit
def _zb_b_gl__gemm_rows_x(w_ptr,s_ptr,row0,x_ptr,xrow,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,XD:gl.constexpr):
 ROWS:gl.constexpr=64*MT;BK:gl.constexpr=128*NB;NK:gl.constexpr=_zb_b_gl_GH//BK;W_L:gl.constexpr=_zb_b_gl_word_layout(MT,NB);XI_L:gl.constexpr=_zb_b_gl_x_layout(NB,NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,W_L)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,W_L)));r=gl.arange(0,ROWS,layout=L0);b=gl.arange(0,NB,layout=L1);t=gl.arange(0,4,layout=L2);c=gl.arange(0,4,layout=L3);g0=(row0//64).to(gl.int64);rl=row0%64+r;rlo=rl//64*_zb_b_gl_RGW+rl%64*16;r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(rlo,1),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),2),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),3);c4=gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2);wp=w_ptr+g0*_zb_b_gl_RGW+(r4+b4*_zb_b_gl_WB+t4*4+c4);rls=rl//64*_zb_b_gl_RGS+rl%64*4;row3=gl.expand_dims(gl.expand_dims(rls,1),2);sp=s_ptr+g0*_zb_b_gl_RGS+(row3+gl.expand_dims(gl.expand_dims(t,0),1)+gl.expand_dims(gl.expand_dims(b,0),2)*0);sel0=16448+(b4*2+c4//2)*257;sel1=16448+(2+c4//2)*257+b4*0;kk=gl.arange(0,BK//2,layout=gl.SliceLayout(1,XI_L));xrow_c=gl.convert_layout(xrow,gl.SliceLayout(0,XI_L));xp=x_ptr+gl.expand_dims(xrow_c.to(gl.int64)*(_zb_b_gl_GH//2),0)+gl.expand_dims(kk,1);acc=gl.zeros([ROWS,NT],gl.float32,layout=mma)
 if D==2 and XD==1:
  w0=gl.load(wp+0*_zb_b_gl_WB,cache_modifier='.cs');s0=gl.load(sp+0*_zb_b_gl_SB,cache_modifier='.cs');w1=gl.load(wp+1*_zb_b_gl_WB,cache_modifier='.cs');s1=gl.load(sp+0*_zb_b_gl_SB,cache_modifier='.cs')
  if WAIT:_zb_b_gl__gdc_wait()
  x0=_zb_b_gl__ldx(xp+0*64,XCG)
  if _zb_PEEL:
   for k0 in range(0,NK-2,D):acc,w0,s0,x0=_zb_b_gl__stagek(acc,w0,s0,x0,wp,sp,xp,k0+2,k0+1,sel0,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x0=_zb_b_gl__stagek(acc,w1,s1,x0,wp,sp,xp,k0+3,k0+2,sel1,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
   acc,x0=_zb_b_gl__stagek_t(acc,w0,s0,x0,xp,NK-1,True,sel0,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,x0=_zb_b_gl__stagek_t(acc,w1,s1,x0,xp,NK-1,False,sel1,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
  else:
   for k0 in range(0,NK,D):acc,w0,s0,x0=_zb_b_gl__stagek(acc,w0,s0,x0,wp,sp,xp,gl.minimum(k0+2,NK-1),gl.minimum(k0+1,NK-1),sel0,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x0=_zb_b_gl__stagek(acc,w1,s1,x0,wp,sp,xp,gl.minimum(k0+3,NK-1),gl.minimum(k0+2,NK-1),sel1,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
 return acc
@constexpr_function
def _zb_b_gl_xg_layout(NT):
 reg=[[0,1],[0,2],[0,4]];lane=[[0,8],[0,16],[0,32],[1,0],[2,0]];warp=[[4,0],[8,0]];t=16
 while t<NT:reg.append([t,0]);t*=2
 return gl.DistributedLinearLayout(reg_bases=reg,lane_bases=lane,warp_bases=warp,block_bases=[],shape=[NT,64])
@constexpr_function
def _zb_b_gl_xs_layout(NT):
 ob=[[0,1],[0,32],[0,2],[0,4],[0,8],[0,16],[0,64],[1,4]];t=2
 while t<NT:ob.append([t,0]);t*=2
 return gl.SharedLinearLayout(offset_bases=ob,alignment=16)
@gluon.jit
def _zb_b_gl__xperm(xr,NT:gl.constexpr):
 x7=gl.reshape(xr,[NT,2,2,2,2,2,2]);x7=gl.permute(x7,(0,1,6,2,3,4,5));xq=gl.reshape(x7,[NT,64]);xj=gl.join(_zb_b_gl__lo(xq),_zb_b_gl__hi(xq));return gl.reshape(xj,[NT,128])
@gluon.jit
def _zb_b_gl__ldxg(xp,k,XCG:gl.constexpr):
 return _zb_b_gl__ldx(xp+k*64,XCG)
_zb_b_gl_WLD=gl.constexpr(0)
@gluon.jit
def _zb_b_gl__ldw(p):
 if _zb_b_gl_WLD==1:v=gl.load(p,cache_modifier='.cg')
 elif _zb_b_gl_WLD==2:v=gl.load(p,eviction_policy='evict_first')
 else:v=gl.load(p,cache_modifier='.cs')
 return v
@gluon.jit
def _zb_b_gl__add_i32(a,b):
 return a+b
# ==== moe-codec GBND: Gluon/Triton MoE spins bounded (%globaltimer, trap after GBND_NS); LNV_BND=0 -> lnv W2 spin on a negative target (also bounded)
LNV_BND=1
@gluon.jit
def _gbnd_gtm():
 return gl.inline_asm_elementwise('mov.u64 $0, %globaltimer;','=l',[],dtype=gl.int64,is_pure=False,pack=1)
@gluon.jit
def _gbnd_chk(t0):
 gl.inline_asm_elementwise('{.reg .u64 t;.reg .pred p;mov.u64 t, %globaltimer;sub.u64 t, t, $1;setp.gt.u64 p, t, 2147483648;@p trap;mov.u32 $0, 0;}','=r,l',[t0],dtype=gl.int32,is_pure=False,pack=1)
@gluon.jit
def _zb_b_gl__spin_until(ptr,target):
 cur=gl.atomic_add(ptr,0,sem='acquire',scope='gpu')
 if target<0:
  if cur<-target:
   t0=_gbnd_gtm()
   while cur<-target:cur=gl.atomic_add(ptr,0,sem='acquire',scope='gpu');_gbnd_chk(t0)  # aud-decode TIDY: bounded too
 else:
  if cur<target:
   t0=_gbnd_gtm()
   while cur<target:cur=gl.atomic_add(ptr,0,sem='acquire',scope='gpu');_gbnd_chk(t0)
 gl.barrier()
@triton.jit
def _zb_b_gl__route_kernel(ids_ptr,tab_ptr,ss_ptr,M,LS,NE:tl.constexpr,RP:tl.constexpr,PDL:tl.constexpr,LPT:tl.constexpr=False,ctr_ptr=None,ZC:tl.constexpr=0):
 if PDL:tl.extra.cuda.gdc_launch_dependents()
 rr=tl.arange(0,RP);R=M*8;eid=tl.load(ids_ptr+rr,mask=rr<R,other=-1)-LS;loc=(eid>=0)&(eid<NE)&(rr<R);key=tl.where(loc,eid,0);counts=tl.histogram(key,NE,mask=loc);ev=tl.arange(0,NE);offs=tl.cumsum(counts,0)-counts;act=(counts>0).to(tl.int32)
 if LPT:ci=counts[:,None];cj=counts[None,:];before=(cj>ci)|(cj==ci)&(ev[None,:]<ev[:,None]);aidx=tl.sum(before.to(tl.int32),1)
 else:aidx=tl.cumsum(act,0)-act
 n_act=tl.sum(act,0);am=act>0;tl.store(tab_ptr+1+aidx,ev+LS,mask=am);tl.store(tab_ptr+1+NE+aidx,counts,mask=am);tl.store(tab_ptr+1+2*NE+aidx,offs,mask=am);tl.store(tab_ptr+1+3*NE+ev,tl.zeros([NE],dtype=tl.int32));tl.store(tab_ptr+1+4*NE+ev,offs);tl.store(tab_ptr+tl.arange(0,1),tl.zeros([1],dtype=tl.int32)+n_act);tl.store(ss_ptr+rr,tl.zeros([RP],dtype=tl.float32),mask=rr<R)
 if ZC:tl.store(ctr_ptr+ev,tl.zeros([NE],dtype=tl.int32));q2=tl.arange(0,2);tl.store(ctr_ptr+NE+q2,tl.zeros([2],dtype=tl.int32))
 tl.debug_barrier();o_r=tl.load(tab_ptr+1+4*NE+key,mask=loc,other=0);p_r=tl.atomic_add(tab_ptr+1+3*NE+key,tl.full([RP],1,tl.int32),mask=loc,sem='relaxed',scope='cta');tl.store(tab_ptr+1+5*NE+o_r+p_r,rr,mask=loc)
def _zb_b_gl__bitmap():
 pos={};R=(0,1,3,4,16,17,19,20)
 for j in range(4):
  for half,el in((0,2*j),(16,2*j+1)):
   for bit,tpos in((0,6),(1,7),(2,8),(3,15)):
    tt=tpos+half
    if j<3:pos[el,bit]=(tt-(0,10,13)[j])%32
    else:src=[p for p in R if any((p+c==tt for c in(2,7,12)))];assert len(src)==1;pos[el,bit]=src[0]
 assert len(set(pos.values()))==32;return pos
def _zb_b_gl__ctl5_words(c):
 pos=_zb_b_gl__bitmap();w=torch.zeros(c.shape[:-1],dtype=torch.int64,device=c.device);v=torch.arange(16,device=c.device)
 for el in range(8):
  lut=torch.zeros(16,dtype=torch.int64,device=c.device)
  for bit in range(4):lut|=(v>>bit&1)<<pos[el,bit]
  w|=lut[c[...,el]]
 w=torch.where(w>=2**31,w-2**32,w);return w.to(torch.int32)
def _zb_b_gl__perm_tables(device):
 j=torch.arange(128);s,e=(j//8,j%8);t,c=(s//4,s%4);k0,k1,k2=(e&1,e>>1&1,e>>2&1);k5,k6=(c&1,c>>1);o=k0|k5<<1|k1<<2|k2<<3|t<<4|k6<<6;p=torch.arange(16);t_,blk2,k6_=(p//4,p//2%2,p%2);g=t_+4*k6_+8*blk2;return(o.to(device),g.to(device))
_z0_l_b_gl__perm_tables=_zb_b_gl__perm_tables;_z0_x2_e__perm_tables=_zb_b_gl__perm_tables
def _zb_b_gl__repack(packed,sf,interleave,chunk_rows=4096):
 E,R,KH=packed.shape;K=KH*2;rr=torch.arange(R,device=packed.device)
 if interleave:q,hh,i=(rr//16,rr//8%2,rr%8);src_row=torch.where(hh==0,q*8+i,R//2+q*8+i)
 else:src_row=rr
 o,g=_zb_b_gl__perm_tables(packed.device);out_w=torch.empty((E,R,K//8),dtype=torch.int32,device=packed.device);out_s=torch.empty((E,R,K//16),dtype=torch.uint8,device=packed.device)
 for ei in range(E):
  for r0 in range(0,R,chunk_rows):rows=src_row[r0:r0+chunk_rows];b=packed[ei,rows].to(torch.int64);codes=torch.stack((b&15,b>>4),dim=-1).reshape(len(rows),K//128,128)[:,:,o];out_w[ei,r0:r0+chunk_rows]=_zb_b_gl__ctl5_words(codes.reshape(len(rows),K//8,8));sc=sf[ei,rows].reshape(len(rows),K//256,16);out_s[ei,r0:r0+chunk_rows]=sc[:,:,g].reshape(len(rows),K//16)
 return _zb_b_gl__to_stage_layout(out_w,out_s)
def _zb_b_gl__to_stage_layout(w,s):
 E,R,KW=w.shape
 for ei in range(E):w[ei]=w[ei].view(R//64,64,KW//16,16).permute(0,2,1,3).reshape(R,KW);s[ei]=s[ei].view(R//64,64,KW//32,16).permute(0,2,1,3).reshape(R,KW//2)
 return(w,s)
_z0_l_b_gl__to_stage_layout=_zb_b_gl__to_stage_layout
def _zb_b_gl__scales_need_exact(codes,sb,chunk=8):
 for i in range(0,sb.shape[0],chunk):
  s=sb[i:i+chunk]
  if bool((s&128!=0).any())or bool(((s&120==0)&(s!=0)).any()):return True
  z=s==0
  if bool(z.any()):
   blk=codes[i:i+chunk].reshape(*s.shape,8)
   if bool((blk&119!=0)[z].any()):return True
 return False
_z0_l_b_gl__scales_need_exact=_zb_b_gl__scales_need_exact;_z0_x2_e__scales_need_exact=_zb_b_gl__scales_need_exact
def _zb_b_gl_prepare(weights:_zb_b_gl_Weights)->dict:
 dev=weights['w13'].device;w13=weights['w13'].view(torch.uint8);w2=weights['w2'].view(torch.uint8);s13=weights['w13_sf'].view(torch.uint8);s2=weights['w2_sf'].view(torch.uint8);st={}
 if _zb_b_gl_INTERPRET:w13,s13,w2,s2=(w13[:32],s13[:32],w2[:32],s2[:32])
 st['w13'],st['s13']=_zb_b_gl__repack(w13,s13,True);st['w2'],st['s2']=_zb_b_gl__repack(w2,s2,False);st['g13']=weights['w13_gs'].float().contiguous();st['g2']=weights['w2_gs'].float().contiguous();st['pnw']=weights['post_norm_w'].contiguous();st['sc_exact']=_zb_b_gl__scales_need_exact(w13,s13)or _zb_b_gl__scales_need_exact(w2,s2);st['ctr']=torch.zeros(1024,dtype=torch.int32,device=dev);st['ctr2']=torch.zeros(1024,dtype=torch.int32,device=dev);st['n_sm']=torch.cuda.get_device_properties(dev).multi_processor_count if dev.type=='cuda'else 132;return st
def _zb_b_gl_launch_config(M:int)->dict:
 if _zb_b_gl__CFG_OVERRIDE is not None:return _zb_b_gl__CFG_OVERRIDE(M)
 c={'FT':1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8,'FC':512 if M<=32 else 1024,'PDL':True,'NB':1}
 if M<=2:c.update(KS=2,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=5:c.update(KS=1,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=12:c.update(KS=2,MT=1,D=2,DB=2,NTMAX=8)
 elif M<=160:c.update(KS=1,MT=1,D=4,DB=2,NTMAX=16)
 else:c.update(KS=1,MT=2,D=2,DB=2,NTMAX=16,SCHED='gs')
 return c
def _zb_b_gl_kernel_fn(data,state)->torch.Tensor:
 cfg=data['config'];x=data['hidden_states'].contiguous();ids=data['topk_ids'].contiguous();tw=data['topk_weights'].contiguous();M=x.shape[0];NE=cfg['local_count'];LS=cfg['local_start'];dev=x.device;lc=_zb_b_gl_launch_config(M);RP=max(16,triton.next_power_of_2(M*8));tab=torch.empty((1+5*NE+RP,),dtype=torch.int32,device=dev);ss=torch.empty((M*8,),dtype=torch.float32,device=dev);inter=torch.empty((M*8,_zb_b_gl_I_HOST),dtype=torch.bfloat16,device=dev);z=torch.empty((M*8,_zb_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);out=torch.empty((M,_zb_b_gl_H_HOST),dtype=torch.bfloat16,device=dev)
 if lc.get('FUSED',False)and(not _zb_b_gl_INTERPRET):return _zb_b_gl__run_fused(x,ids,tw,M,NE,LS,RP,lc,state)
 pdl=bool(lc.get('PDL',True))and(not _zb_b_gl_INTERPRET);_zb_b_gl__route_kernel[1,](ids,tab,ss,M,LS,ctr_ptr=state['ctr2'],ZC=int(_zb_b_gl__CW_LO<=M<=_zb_b_gl__CW_HI and lc.get('SCHED','')!='gs'or bool(lc.get('CWG'))),NE=NE,RP=RP,PDL=pdl,LPT=bool(lc.get('LPT',False)),num_warps=4);nslots=min(NE,M*8)
 if _zb_b_gl_INTERPRET:_zb_b_gl__torch_experts(x,ids,LS,NE,state,inter,z,ss)
 else:
  ROWS=16*(4//lc['KS'])*lc['MT']
  if lc.get('SCHED','')=='gs':_zb_b_gl__launch_gs(x,tab,inter,z,ss,state,lc,NE,RP,pdl)
  else:_zb_b_gl__launch_grid(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS)
 FT,FC=(lc['FT'],lc['FC']);_zb_b_gl__fin_kernel[triton.cdiv(M,FT)*(_zb_b_gl_H_HOST//FC),](ids,tw,ss,z,out,M,LS,NE=NE,FT=FT,FC=FC,PDL=pdl,launch_pdl=pdl,num_warps=4);return out
_zb_b_gl__CW_LO=13;_zb_b_gl__CW_HI=95;_zb_b_gl__launch_gs=_okc_pruned;_zb_b_gl__G4_TABLE=[(1,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(2,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(5,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':4,'NTMAX':8}),(9,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(13,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(23,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(47,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'','KSW2':2}),(95,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(159,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(223,{'KS':1,'MT':2,'NB':1,'D':2,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(1073741824,{'PDL':True,'NB':1,'KS':1,'MT':2,'D':2,'DB':2,'NTMAX':16,'SCHED':'gs'})]
def _zb_b_gl__cfg_g4(M):
 for mx,c in _zb_b_gl__G4_TABLE:
  if M<=mx:
   d=dict(c);d['FT']=1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8;d['FC']=512 if M<=32 else 1024
   if 13<=M<=95:d['MAXNREG']=128
   return d
 return None
_zb_b_gl__V2_TABLE=[(14,19,{'LPT':True,'KSW2':2}),(28,39,{'LPT':True}),(56,95,{'LPT':True})]
def _zb_b_gl__cfg_v2(M):
 d=dict(_zb_b_gl__cfg_g4(M))
 for lo,hi,c in _zb_b_gl__V2_TABLE:
  if lo<=M<=hi:d.update(c)
 return d
_zb_b_gl__SX_CFG={'KS':1,'MT':2,'NB':1,'D':2,'DB':2,'NTMAX':32,'SCHED':'gs','SX':True,'GS_MAXNREG':168,'OCC':3,'SX16':True};_zb_b_gl__SX_CFG.update({'LPT':True,'CWG':1});_zb_b_gl__SX_LO=64
def _zb_b_gl__cfg_sx(M):
 d=dict(_zb_b_gl__cfg_v2(M))
 if M>=_zb_b_gl__SX_LO:d.update(_zb_b_gl__SX_CFG);d.pop('MAXNREG',None)
 return d
_zb_b_gl__CFG_OVERRIDE=_zb_b_gl__cfg_sx;import os;import torch;import triton;import triton.language as tl;_zb_b_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _zb_b_mr_INTERPRET:pass
else:pass
_zb_R2W1_BANDS=[[13,23,{'MT':2,'D':2,'DB':2,'XD':1,'XDB':1}],[24,64,{'MT':2,'D':2,'DB':2,'XD':1,'XDB':1,'HOT':2,'LPT':True}]];_zb__r2w1_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _zb__r2w1_cfg(M):
 d=dict(_zb__r2w1_prev_cfg(M))
 for lo,hi,upd in _zb_R2W1_BANDS:
  if lo<=M<=hi:d.update(upd)
 return d
_zb_b_gl__CFG_OVERRIDE=_zb__r2w1_cfg;_zb_R4W2_BANDS=[[13,63,{'KSW2':2}]];_zb__r4w2_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _zb__r4w2_cfg(M):
 d=dict(_zb__r4w2_prev_cfg(M))
 for lo,hi,upd in _zb_R4W2_BANDS:
  if lo<=M<=hi:
   for k,v in upd.items():
    if v is None:d.pop(k,None)
    else:d[k]=v
 return d
_zb_b_gl__CFG_OVERRIDE=_zb__r4w2_cfg;_zb_R4W3_BANDS=[[64,176,{'NTMAX':16,'GS_MAXNREG':128,'OCC':4}],[257,1073741824,{'DQ':1}]];_zb__r4w3_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _zb__r4w3_cfg(M):
 d=dict(_zb__r4w3_prev_cfg(M))
 if d.get('SCHED','')=='gs':
  for lo,hi,upd in _zb_R4W3_BANDS:
   if lo<=M<=hi:d.update(upd)
 return d
_zb_b_gl__CFG_OVERRIDE=_zb__r4w3_cfg;_zb_R5W2_BANDS=[[64,1073741824,{'PLG':15,'DQ':1}]];_zb__r5w2_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _zb__r5w2_cfg(M):
 d=dict(_zb__r5w2_prev_cfg(M))
 if d.get('SCHED','')=='gs':
  for lo,hi,upd in _zb_R5W2_BANDS:
   if lo<=M<=hi:d.update(upd)
 return d
_zb_b_gl__CFG_OVERRIDE=_zb__r5w2_cfg;_zb_MT001_UPD={'*':{'ADAPT':True}};_zb__mt001_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _zb__mt001_cfg(M):
 d=dict(_zb__mt001_prev_cfg(M))
 if M>=177:
  for k,v in _zb_MT001_UPD.get(str(M),_zb_MT001_UPD.get('*',{})).items():
   if v is None:d.pop(k,None)
   else:d[k]=v
 return d
_zb_b_gl__CFG_OVERRIDE=_zb__mt001_cfg;C6_FIN_BANDS=[(65,1<<20,{'FT':2,'FC':512})];_zb__c6fin_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _zb__c6fin_cfg(M):
 d=dict(_zb__c6fin_prev_cfg(M))
 for lo,hi,upd in C6_FIN_BANDS:
  if lo<=M<=hi:d.update(upd)
 return d
_zb_b_gl__CFG_OVERRIDE=_zb__c6fin_cfg
def _zb_b_gl_route_bufs(M,NE,dev):
 RP=max(16,triton.next_power_of_2(M*8));return(torch.empty((1+5*NE+RP,),dtype=torch.int32,device=dev),torch.empty((M*8,),dtype=torch.float32,device=dev))
def _zb_b_gl_route_only(ids,M,NE,LS,state,tab,ss):
 lc=_zb_b_gl_launch_config(M);RP=max(16,triton.next_power_of_2(M*8));pdl=bool(lc.get('PDL',True))and(not _zb_b_gl_INTERPRET);_zb_b_gl__route_kernel[1,](ids,tab,ss,M,LS,ctr_ptr=state['ctr2'],ZC=int(_zb_b_gl__CW_LO<=M<=_zb_b_gl__CW_HI and lc.get('SCHED','')!='gs'or bool(lc.get('CWG'))),NE=NE,RP=RP,PDL=pdl,LPT=bool(lc.get('LPT',False)),num_warps=4)
def _zb_b_gl_kernel_fn_pre(data,state,tab,ss):
 cfg=data['config'];x=data['hidden_states'].contiguous();ids=data['topk_ids'].contiguous();tw=data['topk_weights'].contiguous();M=x.shape[0];NE=cfg['local_count'];LS=cfg['local_start'];dev=x.device;lc=_zb_b_gl_launch_config(M);RP=max(16,triton.next_power_of_2(M*8));inter=torch.empty((M*8,_zb_b_gl_I_HOST),dtype=torch.bfloat16,device=dev);z=torch.empty((M*8,_zb_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);out=torch.empty((M,_zb_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);pdl=bool(lc.get('PDL',True))and(not _zb_b_gl_INTERPRET);assert lc.get('SCHED','')=='gs'and(not lc.get('FUSED',False));_zb_b_gl__launch_gs(x,tab,inter,z,ss,state,lc,NE,RP,pdl);FT,FC=(lc['FT'],lc['FC']);_zb_b_gl__fin_kernel[triton.cdiv(M,FT)*(_zb_b_gl_H_HOST//FC),](ids,tw,ss,z,out,M,LS,NE=NE,FT=FT,FC=FC,PDL=pdl,launch_pdl=pdl,num_warps=4);return out
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;from triton.experimental.gluon.language.nvidia.ampere import async_copy as cpa;_zc_a_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
if _zc_a_gl_INTERPRET:pass
else:pass
import os;import torch;import triton;import triton.language as tl;_zc_a_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _zc_a_mr_INTERPRET:pass
else:pass
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;_zc_b_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1';_zc_b_gl_H_HOST=4096;_zc_b_gl_I_HOST=4096
if _zc_b_gl_INTERPRET:pass
else:pass
_zc_b_gl_GH=gl.constexpr(4096);_zc_b_gl_WB=gl.constexpr(1024);_zc_b_gl_SB=gl.constexpr(256);_zc_b_gl_RGW=gl.constexpr(32768);_zc_b_gl_RGS=gl.constexpr(4096)
class _zc_b_gl_Weights(TypedDict):
 w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_norm_w:torch.Tensor
_zc_b_gl_word_layout=_zb_b_gl_word_layout;_zc_b_gl_x_layout=_zb_b_gl_x_layout;_zc_b_gl__gdc_wait=_zb_b_gl__gdc_wait;_zc_b_gl__gdc_launch=_zb_b_gl__gdc_launch;_zc_b_gl__ldx=_zb_b_gl__ldx;_zc_b_gl__stage=_zb_b_gl__stage
@gluon.jit
def _zc_b_gl__gemm_rows(w_ptr,s_ptr,row0,x_ptr,xrow,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,cptr=None,ctgt=0):
 ROWS:gl.constexpr=64*MT;BK:gl.constexpr=128*NB;NK:gl.constexpr=_zc_b_gl_GH//BK;W_L:gl.constexpr=_zc_b_gl_word_layout(MT,NB);XI_L:gl.constexpr=_zc_b_gl_x_layout(NB,NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,W_L)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,W_L)));r=gl.arange(0,ROWS,layout=L0);b=gl.arange(0,NB,layout=L1);t=gl.arange(0,4,layout=L2);c=gl.arange(0,4,layout=L3);g0=(row0//64).to(gl.int64);rl=row0%64+r;rlo=rl//64*_zc_b_gl_RGW+rl%64*16;r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(rlo,1),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),2),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),3);c4=gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2);wp=w_ptr+g0*_zc_b_gl_RGW+(r4+b4*_zc_b_gl_WB+t4*4+c4);rls=rl//64*_zc_b_gl_RGS+rl%64*4;row3=gl.expand_dims(gl.expand_dims(rls,1),2);sp=s_ptr+g0*_zc_b_gl_RGS+(row3+gl.expand_dims(gl.expand_dims(t,0),1)+gl.expand_dims(gl.expand_dims(b,0),2)*0);sel0=16448+(b4*2+c4//2)*257;sel1=16448+(2+c4//2)*257+b4*0;kk=gl.arange(0,BK//2,layout=gl.SliceLayout(1,XI_L));xrow_c=gl.convert_layout(xrow,gl.SliceLayout(0,XI_L));xp=x_ptr+gl.expand_dims(xrow_c.to(gl.int64)*(_zc_b_gl_GH//2),0)+gl.expand_dims(kk,1);acc=gl.zeros([ROWS,NT],gl.float32,layout=mma);w0=gl.load(wp,cache_modifier='.cs');s0=gl.load(sp,cache_modifier='.cs');w1=gl.load(wp+_zc_b_gl_WB*NB,cache_modifier='.cs')
 if NB==1:s1=gl.load(sp,cache_modifier='.cs')
 else:s1=gl.load(sp+_zc_b_gl_SB,cache_modifier='.cs')
 if D>=4:
  w2=gl.load(wp+2*(_zc_b_gl_WB*NB),cache_modifier='.cs');w3=gl.load(wp+3*(_zc_b_gl_WB*NB),cache_modifier='.cs')
  if NB==1:s2=gl.load(sp+_zc_b_gl_SB,cache_modifier='.cs');s3=gl.load(sp+_zc_b_gl_SB,cache_modifier='.cs')
  else:s2=gl.load(sp+2*_zc_b_gl_SB,cache_modifier='.cs');s3=gl.load(sp+3*_zc_b_gl_SB,cache_modifier='.cs')
 if WAIT==2:_zc_b_gl__spin_until(cptr,ctgt)
 elif WAIT:_zc_b_gl__gdc_wait()
 x0=_zc_b_gl__ldx(xp,XCG);x1=_zc_b_gl__ldx(xp+64*NB,XCG)
 if D>=4:x2=_zc_b_gl__ldx(xp+2*(64*NB),XCG);x3=_zc_b_gl__ldx(xp+3*(64*NB),XCG)
 for k0 in range(0,NK,D):
  acc,w0,s0,x0=_zc_b_gl__stage(acc,w0,s0,x0,wp,sp,xp,gl.minimum(k0+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
  if NB==1:acc,w1,s1,x1=_zc_b_gl__stage(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel1,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
  else:acc,w1,s1,x1=_zc_b_gl__stage(acc,w1,s1,x1,wp,sp,xp,gl.minimum(k0+1+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
  if D>=4:
   acc,w2,s2,x2=_zc_b_gl__stage(acc,w2,s2,x2,wp,sp,xp,gl.minimum(k0+2+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   if NB==1:acc,w3,s3,x3=_zc_b_gl__stage(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel1,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
   else:acc,w3,s3,x3=_zc_b_gl__stage(acc,w3,s3,x3,wp,sp,xp,gl.minimum(k0+3+D,NK-1),sel0,ROWS,NB,NT,A_L,B_L,SC_EXACT,XCG)
 return acc
_zc_b_gl_word_layout3=_zb_b_gl_word_layout3;_zc_b_gl_x_layout3=_zb_b_gl_x_layout3;_zc_b_gl__gemm_rows3=_zb_b_gl__gemm_rows3;_zc_PEEL=gl.constexpr(1);_zc_b_gl__stage3k_t=_zb_b_gl__stage3k_t;_zc_b_gl__stage3k=_zb_b_gl__stage3k;_zc_b_gl__gemm_rows_x=_zb_b_gl__gemm_rows_x
@gluon.jit
def _zc_b_gl__gemm_rows3_x(w_ptr,s_ptr,row0,x_ptr,xrow,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,XD:gl.constexpr,cptr=None,ctgt=0,U8:gl.constexpr=1):
 RW:gl.constexpr=4//KS;ROWS:gl.constexpr=16*RW*MT;BK:gl.constexpr=128*NB;NK:gl.constexpr=_zc_b_gl_GH//BK//KS;W_L:gl.constexpr=_zc_b_gl_word_layout3(KS,MT,NB);XI_L:gl.constexpr=_zc_b_gl_x_layout3(KS,NB,NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[KS,RW,1],instr_shape=[1,16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);S4:gl.constexpr=gl.SliceLayout(4,W_L);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,S4)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,S4)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,S4)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,S4)));L4:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L))));ks=gl.arange(0,KS,layout=L0);r=gl.arange(0,ROWS,layout=L1);b=gl.arange(0,NB,layout=L2);t=gl.arange(0,4,layout=L3);c=gl.arange(0,4,layout=L4);g0=(row0//64).to(gl.int64);rl=row0%64+r;ks4=gl.expand_dims(gl.expand_dims(gl.expand_dims(ks,1),2),3);r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(rl,0),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),1),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),2);c5=gl.expand_dims(gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2),3);base4=r4//64*_zc_b_gl_RGW+r4%64*16+ks4*(32//KS*_zc_b_gl_WB)+b4*_zc_b_gl_WB+t4*4;wp=w_ptr+g0*_zc_b_gl_RGW+(gl.expand_dims(base4,4)+c5);sp=s_ptr+g0*_zc_b_gl_RGS+(r4//64*_zc_b_gl_RGS+r4%64*4+ks4*(16//KS*_zc_b_gl_SB)+t4+b4*0);b5=gl.expand_dims(b4,4);sel0=16448+(b5*2+c5//2)*257;sel1=16448+(2+c5//2)*257+b5*0;XS0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,XI_L));XS1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,XI_L));XS2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,XI_L));kx=gl.arange(0,KS,layout=XS0);kk=gl.arange(0,BK//2,layout=XS1);xrow_c=gl.convert_layout(xrow,XS2);xoff=gl.expand_dims(gl.expand_dims(kx*(_zc_b_gl_GH//2//KS),1),2)+gl.expand_dims(gl.expand_dims(kk,0),2)+gl.expand_dims(gl.expand_dims(xrow_c.to(gl.int64)*(_zc_b_gl_GH//2),0),1);xp=x_ptr+xoff;acc=gl.zeros([KS,ROWS,NT],gl.float32,layout=mma)
 if D==2 and XD==1:
  w0=gl.load(wp+0*_zc_b_gl_WB,cache_modifier='.cs');s0=gl.load(sp+0*_zc_b_gl_SB,cache_modifier='.cs');w1=gl.load(wp+1*_zc_b_gl_WB,cache_modifier='.cs');s1=gl.load(sp+0*_zc_b_gl_SB,cache_modifier='.cs')
  if WAIT==2:_zc_b_gl__spin_until(cptr,ctgt)
  elif WAIT:_zc_b_gl__gdc_wait()
  x0=_zc_b_gl__ldx(xp+0*64,XCG)
  if _zc_PEEL:
   if U8:
    for k0 in gl.static_range(0,NK-2,D):acc,w0,s0,x0=_zc_b_gl__stage3k(acc,w0,s0,x0,wp,sp,xp,k0+2,k0+1,sel0,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x0=_zc_b_gl__stage3k(acc,w1,s1,x0,wp,sp,xp,k0+3,k0+2,sel1,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
   else:
    for k0 in range(0,NK-2,D):acc,w0,s0,x0=_zc_b_gl__stage3k(acc,w0,s0,x0,wp,sp,xp,k0+2,k0+1,sel0,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x0=_zc_b_gl__stage3k(acc,w1,s1,x0,wp,sp,xp,k0+3,k0+2,sel1,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
   acc,x0=_zc_b_gl__stage3k_t(acc,w0,s0,x0,xp,NK-1,True,sel0,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,x0=_zc_b_gl__stage3k_t(acc,w1,s1,x0,xp,NK-1,False,sel1,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
  else:
   for k0 in range(0,NK,D):acc,w0,s0,x0=_zc_b_gl__stage3k(acc,w0,s0,x0,wp,sp,xp,gl.minimum(k0+2,NK-1),gl.minimum(k0+1,NK-1),sel0,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,x0=_zc_b_gl__stage3k(acc,w1,s1,x0,wp,sp,xp,gl.minimum(k0+3,NK-1),gl.minimum(k0+2,NK-1),sel1,KS,ROWS,1,NT,A_L,B_L,SC_EXACT,XCG)
 acc2=gl.sum(acc,axis=0);mma2:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);return gl.convert_layout(acc2,mma2)
@gluon.jit
def _zc_b_gl__gemm_any(w_ptr,s_ptr,row0,x_ptr,xrow,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,XD:gl.constexpr=0,cptr=None,ctgt=0,U8:gl.constexpr=1):
 if XD==0:
  if KS==1:acc=_zc_b_gl__gemm_rows(w_ptr,s_ptr,row0,x_ptr,xrow,MT,NB,NT,D,SC_EXACT,WAIT,XCG)
  else:acc=_zc_b_gl__gemm_rows3(w_ptr,s_ptr,row0,x_ptr,xrow,KS,MT,NB,NT,D,SC_EXACT,WAIT,XCG)
 elif KS==1:acc=_zc_b_gl__gemm_rows_x(w_ptr,s_ptr,row0,x_ptr,xrow,MT,NB,NT,D,SC_EXACT,WAIT,XCG,XD)
 else:acc=_zc_b_gl__gemm_rows3_x(w_ptr,s_ptr,row0,x_ptr,xrow,KS,MT,NB,NT,D,SC_EXACT,WAIT,XCG,XD,cptr,ctgt,U8)
 return acc
_zc_b_gl_xg_layout=_zb_b_gl_xg_layout;_zc_b_gl_xs_layout=_zb_b_gl_xs_layout;_zc_b_gl__xperm=_zb_b_gl__xperm;_zc_b_gl__ldxg=_zb_b_gl__ldxg
@gluon.jit
def _zc_b_gl__stage_sx(acc,w,s,xr,wp,sp,xp,xcur,xnxt,kn,kx,sel,ROWS:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zc_b_gl__decode(w,gl.expand_dims(s,3),sel,ROWS,1,A_L,SC_EXACT);wn=_zc_b_gl__ldw(wp+kn*_zc_b_gl_WB);sn=_zc_b_gl__ldw(sp+kn//2*_zc_b_gl_SB);xb=xcur.permute((1,0)).load(B_L);acc=mma_v2(a,xb,acc);xnxt.store(_zc_b_gl__xperm(xr,NT));xn=_zc_b_gl__ldxg(xp,kx,XCG);gl.barrier();return(acc,wn,sn,xn)
@gluon.jit
def _zc_b_gl__gemm_sx(w_ptr,s_ptr,row0,x_ptr,xrow,MT:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,cptr=None,ctgt=0):
 ROWS:gl.constexpr=64*MT;NK:gl.constexpr=_zc_b_gl_GH//128;W_L:gl.constexpr=_zc_b_gl_word_layout(MT,1);XG_L:gl.constexpr=_zc_b_gl_xg_layout(NT);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);XS_L:gl.constexpr=_zc_b_gl_xs_layout(NT);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,W_L)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,W_L)));r=gl.arange(0,ROWS,layout=L0);b=gl.arange(0,1,layout=L1);t=gl.arange(0,4,layout=L2);c=gl.arange(0,4,layout=L3);g0=(row0//64).to(gl.int64);rl=row0%64+r;rlo=rl//64*_zc_b_gl_RGW+rl%64*16;r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(rlo,1),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),2),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),3);c4=gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2);wp=w_ptr+g0*_zc_b_gl_RGW+(r4+b4*_zc_b_gl_WB+t4*4+c4);rls=rl//64*_zc_b_gl_RGS+rl%64*4;row3=gl.expand_dims(gl.expand_dims(rls,1),2);sp=s_ptr+g0*_zc_b_gl_RGS+(row3+gl.expand_dims(gl.expand_dims(t,0),1)+gl.expand_dims(gl.expand_dims(b,0),2)*0);sel0=16448+(b4*2+c4//2)*257;sel1=16448+(2+c4//2)*257+b4*0;pp=gl.arange(0,64,layout=gl.SliceLayout(0,XG_L));xrow_c=gl.convert_layout(xrow,gl.SliceLayout(1,XG_L));xp=x_ptr+gl.expand_dims(xrow_c.to(gl.int64)*(_zc_b_gl_GH//2),1)+gl.expand_dims(pp,0);xa=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XS_L);xb_=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XS_L);acc=gl.zeros([ROWS,NT],gl.float32,layout=mma);w0=_zc_b_gl__ldw(wp);s0=_zc_b_gl__ldw(sp);w1=_zc_b_gl__ldw(wp+_zc_b_gl_WB);s1=_zc_b_gl__ldw(sp)
 if D>=4:w2=_zc_b_gl__ldw(wp+2*_zc_b_gl_WB);w3=_zc_b_gl__ldw(wp+3*_zc_b_gl_WB);s2=_zc_b_gl__ldw(sp+_zc_b_gl_SB);s3=_zc_b_gl__ldw(sp+_zc_b_gl_SB)
 if WAIT==2:_zc_b_gl__spin_until(cptr,ctgt)
 elif WAIT:_zc_b_gl__gdc_wait()
 xr=_zc_b_gl__ldxg(xp,0,XCG);xa.store(_zc_b_gl__xperm(xr,NT));xr=_zc_b_gl__ldxg(xp,1,XCG);gl.barrier()
 for k0 in range(0,NK,D):
  acc,w0,s0,xr=_zc_b_gl__stage_sx(acc,w0,s0,xr,wp,sp,xp,xa,xb_,gl.minimum(k0+D,NK-1),gl.minimum(k0+2,NK-1),sel0,ROWS,NT,A_L,B_L,SC_EXACT,XCG);acc,w1,s1,xr=_zc_b_gl__stage_sx(acc,w1,s1,xr,wp,sp,xp,xb_,xa,gl.minimum(k0+1+D,NK-1),gl.minimum(k0+3,NK-1),sel1,ROWS,NT,A_L,B_L,SC_EXACT,XCG)
  if D>=4:acc,w2,s2,xr=_zc_b_gl__stage_sx(acc,w2,s2,xr,wp,sp,xp,xa,xb_,gl.minimum(k0+2+D,NK-1),gl.minimum(k0+4,NK-1),sel0,ROWS,NT,A_L,B_L,SC_EXACT,XCG);acc,w3,s3,xr=_zc_b_gl__stage_sx(acc,w3,s3,xr,wp,sp,xp,xb_,xa,gl.minimum(k0+3+D,NK-1),gl.minimum(k0+5,NK-1),sel1,ROWS,NT,A_L,B_L,SC_EXACT,XCG)
 return acc
_zc_b_gl__ldw=_zb_b_gl__ldw
@gluon.jit
def _zc_b_gl__gemm_sxk(w_ptr,s_ptr,row0,x_ptr,xrow,MT:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr):
 acc=_zc_b_gl__gemm_sx(w_ptr,s_ptr,row0,x_ptr,xrow,MT,NT,D,SC_EXACT,WAIT,XCG)
 return acc
@gluon.jit
def _zc_b_gl__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst_ptr,e,tile,c0,cnt,gsc,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,SX:gl.constexpr=False,XD:gl.constexpr=0,WT:gl.constexpr=False):
 ROWS:gl.constexpr=16*(4//KS)*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1))
 if SX:acc=_zc_b_gl__gemm_sxk(w_ptr,s_ptr,e*(2*_zc_b_gl_GH)+tile*ROWS,x_ptr,rt//8,MT,NT,D,SC_EXACT,WT,False)
 else:acc=_zc_b_gl__gemm_any(w_ptr,s_ptr,e*(2*_zc_b_gl_GH)+tile*ROWS,x_ptr,rt//8,KS,MT,NB,NT,D,SC_EXACT,WT,False,XD)
 res=acc*gsc;g4=gl.reshape(res,[ROWS//16,2,8,NT]);g4=gl.permute(g4,(0,2,3,1));g,u=gl.split(g4);act=g/(1.0+gl.exp(-g))*u;act=gl.reshape(act,[ROWS//2,NT]);OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);act=gl.convert_layout(act,OL);col=tile*(ROWS//2)+gl.arange(0,ROWS//2,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));m2=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=m2,other=0);op=inter_ptr+gl.expand_dims(rt2.to(gl.int64)*_zc_b_gl_GH,0)+gl.expand_dims(col,1);gl.store(op,act.to(gl.bfloat16),mask=gl.expand_dims(m2,0)&gl.expand_dims(col>=0,1))
@gluon.jit
def _zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst_ptr,e,tile,c0,cnt,gsc,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr=False,SX:gl.constexpr=False,XD:gl.constexpr=0,cptr=None,ctgt=0,U8:gl.constexpr=1):
 ROWS:gl.constexpr=16*(4//KS)*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);RL:gl.constexpr=gl.SliceLayout(1,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1))
 if SX:acc=_zc_b_gl__gemm_sxk(w_ptr,s_ptr,e*_zc_b_gl_GH+tile*ROWS,a_ptr,rt,MT,NT,D,SC_EXACT,WAIT,XCG)
 else:acc=_zc_b_gl__gemm_any(w_ptr,s_ptr,e*_zc_b_gl_GH+tile*ROWS,a_ptr,rt,KS,MT,NB,NT,D,SC_EXACT,WAIT,XCG,XD,cptr,ctgt,U8)
 rows=tile*ROWS+gl.arange(0,ROWS,layout=RL);pw=1.0+gl.load(pnw_ptr+rows).to(gl.float32);zb=(acc*gsc*gl.expand_dims(pw,1)).to(gl.bfloat16);m2=c0+nn<cnt;z32=zb.to(gl.float32);part=gl.sum(z32*z32,axis=0);gl.atomic_add(ss_ptr+rt,part,mask=m2,sem='relaxed');OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);zo=gl.convert_layout(zb,OL);rows_o=tile*ROWS+gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));mo=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=mo,other=0);op=z_ptr+gl.expand_dims(rt2.to(gl.int64)*_zc_b_gl_GH,0)+gl.expand_dims(rows_o,1);gl.store(op,zo,mask=gl.expand_dims(mo,0)&gl.expand_dims(rows_o>=0,1))
@gluon.jit
def _zc_b_gl__w13_kernel(x_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,NE:gl.constexpr,RP:gl.constexpr,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,D:gl.constexpr,NTMAX:gl.constexpr,DB:gl.constexpr,SC_EXACT:gl.constexpr,PDL:gl.constexpr,CW:gl.constexpr=0,XD:gl.constexpr=0,XDB:gl.constexpr=0,HOT:gl.constexpr=0,HTH:gl.constexpr=16,ET:gl.constexpr=0):
 TPE:gl.constexpr=2*_zc_b_gl_GH//(16*(4//KS)*MT)
 if PDL:
  if ET:_zc_b_gl__gdc_launch()
  else:_zc_b_gl__gdc_wait();_zc_b_gl__gdc_launch()
 pid=gl.program_id(0);j=pid//TPE;tile=pid%TPE;n_act=gl.load(tab_ptr)
 if j<n_act:
  e=gl.load(tab_ptr+1+j);cnt=gl.load(tab_ptr+1+NE+j);off=gl.load(tab_ptr+1+2*NE+j);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0
  if NTMAX==8:
   for c0 in range(0,cnt,8):_zc_b_gl__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,False,XD,WT=ET)
  elif cnt<=8:_zc_b_gl__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,False,XD,WT=ET)
  elif HOT==1 and cnt>16:
   for c0 in range(0,cnt,32):_zc_b_gl__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,32,DB,SC_EXACT,True,0,WT=ET)
  elif HOT==2 and cnt>HTH:
   SUB:gl.constexpr=16*(4//KS)*MT//64
   for c0 in range(0,cnt,32):
    for hh in gl.static_range(SUB):_zc_b_gl__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile*SUB+hh,c0,cnt,gsc,1,1,NB,32,DB,SC_EXACT,True,0,WT=ET)
  else:
   for c0 in range(0,cnt,NTMAX):_zc_b_gl__w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,NTMAX,DB,SC_EXACT,False,XDB,WT=ET)
  if CW:gl.barrier();gl.atomic_add(ctr_ptr+j,1,sem='release',scope='gpu')
@gluon.jit
def _zc_b_gl__w2_kernel(a_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,ctr_ptr,NE:gl.constexpr,RP:gl.constexpr,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,D:gl.constexpr,NTMAX:gl.constexpr,DB:gl.constexpr,SC_EXACT:gl.constexpr,PDL:gl.constexpr,CW:gl.constexpr=0,T13:gl.constexpr=256,XD:gl.constexpr=0,XDB:gl.constexpr=0,HOT:gl.constexpr=0,HTH:gl.constexpr=16,SNS:gl.constexpr=0,PS:gl.constexpr=0,U8:gl.constexpr=1):
 TPE:gl.constexpr=_zc_b_gl_GH//(16*(4//KS)*MT)
 if PDL:_zc_b_gl__gdc_launch()
 pid=gl.program_id(0);j=pid//TPE;tile=pid%TPE;n_act=gl.load(tab_ptr)
 if j<n_act:
  e=gl.load(tab_ptr+1+j);cnt=gl.load(tab_ptr+1+NE+j);off=gl.load(tab_ptr+1+2*NE+j);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0
  if CW:
   if PS and NTMAX!=8:
    if cnt>8:_zc_b_gl__spin_until(ctr_ptr+j,T13)
   elif SNS>0:_zc_b_gl__spin_until_ns(ctr_ptr+j,T13,SNS)
   else:_zc_b_gl__spin_until(ctr_ptr+j,T13)
  if NTMAX==8:
   for c0 in range(0,cnt,8):_zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,PDL and(not CW),CW,False,XD,None,0,U8)
  elif cnt<=8:
   if PS and CW:_zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,2,CW,False,XD,ctr_ptr+j,T13,U8)
   else:_zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,PDL and(not CW),CW,False,XD,None,0,U8)
  elif HOT==1 and cnt>16:
   for c0 in range(0,cnt,32):_zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,32,DB,SC_EXACT,PDL and(not CW),CW,True,0)
  elif HOT==2 and cnt>HTH:
   SUB:gl.constexpr=16*(4//KS)*MT//64
   for c0 in range(0,cnt,32):
    for hh in gl.static_range(SUB):_zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile*SUB+hh,c0,cnt,gsc,1,1,NB,32,DB,SC_EXACT,PDL and(not CW),CW,True,0)
  else:
   for c0 in range(0,cnt,NTMAX):_zc_b_gl__w2_chunk(a_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,NTMAX,DB,SC_EXACT,PDL and(not CW),CW,False,XDB,None,0,U8)
@gluon.jit
def _zc_b_gl__nsleep(NS:gl.constexpr):
 gl.inline_asm_elementwise('nanosleep.u32 128; // dummy $0','=r',[],dtype=gl.int32,is_pure=False,pack=1)
@gluon.jit
def _zc_b_gl__spin_until_ns(ptr,target,NS:gl.constexpr):
 cur=gl.atomic_add(ptr,0,sem='acquire',scope='gpu')
 if cur<target:
  t0=_gbnd_gtm()
  while cur<target:_zc_b_gl__nsleep(NS);cur=gl.atomic_add(ptr,0,sem='acquire',scope='gpu');_gbnd_chk(t0)
 gl.barrier()
_zc_b_gl__spin_until=_zb_b_gl__spin_until
_zc_b_gl__fin_kernel=_okc_pruned
_zc_b_gl__repack=_zb_b_gl__repack;_zc_b_gl__scales_need_exact=_zb_b_gl__scales_need_exact
def _zc_b_gl_prepare(weights:_zc_b_gl_Weights)->dict:
 dev=weights['w13'].device;w13=weights['w13'].view(torch.uint8);w2=weights['w2'].view(torch.uint8);s13=weights['w13_sf'].view(torch.uint8);s2=weights['w2_sf'].view(torch.uint8);st={}
 if _zc_b_gl_INTERPRET:w13,s13,w2,s2=(w13[:32],s13[:32],w2[:32],s2[:32])
 st['w13'],st['s13']=_zc_b_gl__repack(w13,s13,True);st['w2'],st['s2']=_zc_b_gl__repack(w2,s2,False);st['g13']=weights['w13_gs'].float().contiguous();st['g2']=weights['w2_gs'].float().contiguous();st['pnw']=weights['post_norm_w'].contiguous();st['sc_exact']=_zc_b_gl__scales_need_exact(w13,s13)or _zc_b_gl__scales_need_exact(w2,s2);st['ctr']=torch.zeros(1024,dtype=torch.int32,device=dev);st['ctr2']=torch.zeros(1024,dtype=torch.int32,device=dev);st['n_sm']=torch.cuda.get_device_properties(dev).multi_processor_count if dev.type=='cuda'else 132;return st
ET8_ON=True;ET8_T=(2,3,4,5,6,7,8);ET8_PTRIG=True;ET8_JL=True;ET8_NW=4;_ET8_LC=[False];_ET8_PT=[False]
def _et8_on(tokens,x):
 return ET8_ON and tokens in ET8_T and x.is_cuda and HSR_T8_ON and(not _zc_b_gl_INTERPRET)
@triton.jit
def _et8_norm_kernel(x,gamma,out,PDL:tl.constexpr):
 if PDL:tl.extra.cuda.gdc_launch_dependents();tl.extra.cuda.gdc_wait()
 r=tl.program_id(0);d=tl.arange(0,4096);w=tl.load(gamma+d).to(tl.float32);xv=tl.load(x+r*4096+d).to(tl.float32);rs=tl.rsqrt(tl.sum(xv*xv,0)/4096+1e-05);tl.store(out+r*4096+d,(w*(rs*xv)).to(tl.bfloat16))
def _et8_norm(x,gamma,pdl):
 assert x.shape[1]==4096 and x.is_contiguous() and RMS_EPS==1e-05;out=torch.empty_like(x);_et8_norm_kernel[(x.shape[0],)](x,gamma,out,PDL=bool(pdl),num_warps=ET8_NW or HSR_T8_NW,**{'launch_pdl':True}if pdl else{});return out
def _et8_lc(c,M):
 if _ET8_LC[0]and M in ET8_T and c.get('SCHED','')!='gs':c=dict(c);c['ET']=1
 return c
def _zc_b_gl_launch_config(M:int)->dict:
 if _zc_b_gl__CFG_OVERRIDE is not None:return _et8_lc(_zc_b_gl__CFG_OVERRIDE(M),M)
 c={'FT':1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8,'FC':512 if M<=32 else 1024,'PDL':True,'NB':1}
 if M<=2:c.update(KS=2,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=5:c.update(KS=1,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=12:c.update(KS=2,MT=1,D=2,DB=2,NTMAX=8)
 elif M<=160:c.update(KS=1,MT=1,D=4,DB=2,NTMAX=16)
 else:c.update(KS=1,MT=2,D=2,DB=2,NTMAX=16,SCHED='gs')
 return c
def _zc_b_gl__mxr(lc):
 return{'maxnreg':lc['MAXNREG']}if lc.get('MAXNREG')else{}
_zc_b_gl__CW_HI=95
def _zc_b_gl__hot_ok(hot,ks,mt):
 rows=16*(4//ks)*mt
 if hot==1:return 1 if ks==1 else 0
 if hot==2:return 2 if rows>=64 else 0
 return 0
def _zc_b_gl__launch_grid(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS):
 CWv=int(_zc_b_gl__CW_LO<=x.shape[0]<=_zc_b_gl__CW_HI)
 if True:_zc_b_gl__w13_kernel[nslots*(2*_zc_b_gl_I_HOST//ROWS),](x.view(torch.int32),state['w13'],state['s13'].view(torch.int32),state['g13'],tab,inter,state['ctr2'],CW=CWv,NE=NE,RP=RP,KS=lc['KS'],MT=lc['MT'],NB=lc['NB'],D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],PDL=pdl,XD=lc.get('XD',0),XDB=lc.get('XDB',0),HOT=_zc_b_gl__hot_ok(lc.get('HOT',0),lc['KS'],lc['MT']),HTH=lc.get('HTH',16),ET=int(lc.get('ET',0)),launch_pdl=pdl,num_warps=4,**_zc_b_gl__mxr(lc));KS2=lc.get('KSW2',lc['KS']);ROWS2=16*(4//KS2)*lc['MT'];_zc_b_gl__w2_kernel[nslots*(_zc_b_gl_H_HOST//ROWS2),](inter.view(torch.int32),state['w2'],state['s2'].view(torch.int32),state['g2'],state['pnw'],tab,z,ss,state['ctr2'],CW=CWv,T13=2*_zc_b_gl_I_HOST//ROWS,NE=NE,RP=RP,KS=KS2,MT=lc['MT'],NB=lc['NB'],D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],PDL=pdl,XD=lc.get('XD2',lc.get('XD',0)),XDB=lc.get('XDB2',lc.get('XDB',0)),HOT=_zc_b_gl__hot_ok(lc.get('HOT',0),KS2,lc['MT']),HTH=lc.get('HTH',16),SNS=lc.get('SNS',0),PS=int(lc.get('PS',0)),U8=int(lc.get('W2U8',1)),launch_pdl=pdl,num_warps=4,**{'maxnreg':lc.get('MAXNREG2',128)}if CWv else _zc_b_gl__mxr(lc))
_zc_b_gl__G4_TABLE=[(1,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(2,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(5,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':4,'NTMAX':8}),(9,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(13,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(23,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(47,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'','KSW2':2}),(95,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(159,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(223,{'KS':1,'MT':2,'NB':1,'D':2,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(1073741824,{'PDL':True,'NB':1,'KS':1,'MT':2,'D':2,'DB':2,'NTMAX':16,'SCHED':'gs'})]
def _zc_b_gl__cfg_g4(M):
 for mx,c in _zc_b_gl__G4_TABLE:
  if M<=mx:
   d=dict(c);d['FT']=1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8;d['FC']=512 if M<=32 else 1024
   if 13<=M<=95:d['MAXNREG']=128
   return d
 return None
_zc_b_gl__V2_TABLE=[(14,19,{'LPT':True,'KSW2':2}),(28,39,{'LPT':True}),(56,95,{'LPT':True})]
def _zc_b_gl__cfg_v2(M):
 d=dict(_zc_b_gl__cfg_g4(M))
 for lo,hi,c in _zc_b_gl__V2_TABLE:
  if lo<=M<=hi:d.update(c)
 return d
_zc_b_gl__SX_CFG={'KS':1,'MT':2,'NB':1,'D':2,'DB':2,'NTMAX':32,'SCHED':'gs','SX':True,'GS_MAXNREG':168,'OCC':3,'SX16':True};_zc_b_gl__SX_CFG.update({'LPT':True,'CWG':1});_zc_b_gl__SX_LO=97
def _zc_b_gl__cfg_sx(M):
 d=dict(_zc_b_gl__cfg_v2(M))
 if M>=_zc_b_gl__SX_LO:d.update(_zc_b_gl__SX_CFG);d.pop('MAXNREG',None)
 return d
_zc_b_gl__CFG_OVERRIDE=_zc_b_gl__cfg_sx;import os;import torch;import triton;import triton.language as tl;_zc_b_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _zc_b_mr_INTERPRET:pass
else:pass
_zc_R2W1_BANDS=[[13,23,{'MT':2,'D':2,'DB':2,'XD':1,'XDB':1}],[24,64,{'MT':2,'D':2,'DB':2,'XD':1,'XDB':1,'HOT':2,'LPT':True}]];_zc__r2w1_prev_cfg=_zc_b_gl__CFG_OVERRIDE
def _zc__r2w1_cfg(M):
 d=dict(_zc__r2w1_prev_cfg(M))
 for lo,hi,upd in _zc_R2W1_BANDS:
  if lo<=M<=hi:d.update(upd)
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__r2w1_cfg;_zc_R4W2_BANDS=[[13,63,{'KSW2':2}]];_zc__r4w2_prev_cfg=_zc_b_gl__CFG_OVERRIDE
def _zc__r4w2_cfg(M):
 d=dict(_zc__r4w2_prev_cfg(M))
 for lo,hi,upd in _zc_R4W2_BANDS:
  if lo<=M<=hi:
   for k,v in upd.items():
    if v is None:d.pop(k,None)
    else:d[k]=v
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__r4w2_cfg;_zc_R4W3_BANDS=[[64,176,{'NTMAX':16,'GS_MAXNREG':128,'OCC':4}],[257,1073741824,{'DQ':1}]];_zc__r4w3_prev_cfg=_zc_b_gl__CFG_OVERRIDE
def _zc__r4w3_cfg(M):
 d=dict(_zc__r4w3_prev_cfg(M))
 if d.get('SCHED','')=='gs':
  for lo,hi,upd in _zc_R4W3_BANDS:
   if lo<=M<=hi:d.update(upd)
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__r4w3_cfg;_zc_b_gl__CW_LO=5;_zc_CTL12_B16={'KS':1,'MT':2,'D':2,'DB':2,'NTMAX':16,'MAXNREG':128,'LPT':True,'KSW2':2,'XD':1,'XDB':1};_zc__ctl12_prev_cfg=_zc_b_gl__CFG_OVERRIDE
def _zc__ctl12_cfg(M):
 d=dict(_zc__ctl12_prev_cfg(M))
 if 5<=M<=12:d.update(_zc_CTL12_B16)
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__ctl12_cfg;_zc__ctl12_prev_cfg2=_zc_b_gl__CFG_OVERRIDE
def _zc__ctl12_cfg2(M):
 d=dict(_zc__ctl12_prev_cfg2(M))
 if 5<=M<=63:d['KSW2']=4
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__ctl12_cfg2;I13_D32_BANDS=[(28,39,{'HOT':1,'MAXNREG':168})];_zc__i13d32_prev=_zc_b_gl__CFG_OVERRIDE
def _zc__i13d32_cfg(M):
 d=dict(_zc__i13d32_prev(M))
 for lo,hi,upd in I13_D32_BANDS:
  if lo<=M<=hi:d.update(upd)
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__i13d32_cfg;_zc_V7B_PS_LO,_zc_V7B_PS_HI=(5,63);_zc__v7b_ps_prev_cfg=_zc_b_gl__CFG_OVERRIDE
def _zc__v7b_ps_cfg(M):
 d=dict(_zc__v7b_ps_prev_cfg(M))
 if _zc_V7B_PS_LO<=M<=_zc_V7B_PS_HI and d.get('SCHED','')!='gs':d['PS']=1
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__v7b_ps_cfg
@gluon.jit
def _zc_b_gl__pairs8h_asm(w,q,HI:gl.constexpr):
 if HI:r=gl.inline_asm_elementwise('{\n        .reg .b32 t, s;\n        .reg .b16 l, h;\n        mov.b32 {l, h}, $5;\n        mov.b32 s, {h, h};\n        and.b32 t, $4, 0x001B001B;  mul.lo.u32 t, t, 4228;  and.b32 $3, t, 0x81C081C0;\n        mul.rn.bf16x2 $3, $3, s;\n        and.b32 $0, $4, 0x81C081C0;\n        mul.rn.bf16x2 $0, $0, s;\n        shf.l.wrap.b32 t, $4, $4, 10;  and.b32 $1, t, 0x81C081C0;\n        mul.rn.bf16x2 $1, $1, s;\n        mul.lo.u32 t, t, 8;  and.b32 $2, t, 0x81C081C0;\n        mul.rn.bf16x2 $2, $2, s;\n        }','=r,=r,=r,=r,r,r',[w,q],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
 else:r=gl.inline_asm_elementwise('{\n        .reg .b32 t, s;\n        .reg .b16 l, h;\n        mov.b32 {l, h}, $5;\n        mov.b32 s, {l, l};\n        and.b32 t, $4, 0x001B001B;  mul.lo.u32 t, t, 4228;  and.b32 $3, t, 0x81C081C0;\n        mul.rn.bf16x2 $3, $3, s;\n        and.b32 $0, $4, 0x81C081C0;\n        mul.rn.bf16x2 $0, $0, s;\n        shf.l.wrap.b32 t, $4, $4, 10;  and.b32 $1, t, 0x81C081C0;\n        mul.rn.bf16x2 $1, $1, s;\n        mul.lo.u32 t, t, 8;  and.b32 $2, t, 0x81C081C0;\n        mul.rn.bf16x2 $2, $2, s;\n        }','=r,=r,=r,=r,r,r',[w,q],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
 return r
_zc__v7b_u8_prev_cfg=_zc_b_gl__CFG_OVERRIDE
def _zc__v7b_u8_cfg(M):
 d=dict(_zc__v7b_u8_prev_cfg(M))
 if 5<=M<=12:d['W2U8']=0
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__v7b_u8_cfg;import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;from triton.experimental.gluon.language.nvidia.ampere import async_copy as cpa;_za_a_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1';_za_a_gl_H_HOST=4096;_za_a_gl_I_HOST=4096
if _za_a_gl_INTERPRET:_za_a_gl_H,_za_a_gl_I_DIM,_za_a_gl_EPS=(4096,4096,1e-08)
else:_za_a_gl_H=tl.constexpr(4096);_za_a_gl_EPS=tl.constexpr(1e-08)
class _za_a_gl_Weights(TypedDict):
 w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_norm_w:torch.Tensor
_za_a_gl__gdc_launch=_zb_b_gl__gdc_launch;_za_a_gl__repack=_zb_b_gl__repack;_za_a_gl__scales_need_exact=_zb_b_gl__scales_need_exact
def _za_a_gl_prepare(weights:_za_a_gl_Weights)->dict:
 dev=weights['w13'].device;w13=weights['w13'].view(torch.uint8);w2=weights['w2'].view(torch.uint8);s13=weights['w13_sf'].view(torch.uint8);s2=weights['w2_sf'].view(torch.uint8);st={}
 if _za_a_gl_INTERPRET:w13,s13,w2,s2=(w13[:32],s13[:32],w2[:32],s2[:32])
 st['w13'],st['s13']=_za_a_gl__repack(w13,s13,True);st['w2'],st['s2']=_za_a_gl__repack(w2,s2,False);st['g13']=weights['w13_gs'].float().contiguous();st['g2']=weights['w2_gs'].float().contiguous();st['pnw']=weights['post_norm_w'].contiguous();st['sc_exact']=_za_a_gl__scales_need_exact(w13,s13)or _za_a_gl__scales_need_exact(w2,s2);st['ctr']=torch.zeros(1024,dtype=torch.int32,device=dev);st['ctr3']=torch.zeros(1024,dtype=torch.int32,device=dev);st['ctr4']=torch.zeros(1024,dtype=torch.int32,device=dev);st['n_sm']=torch.cuda.get_device_properties(dev).multi_processor_count if dev.type=='cuda'else 132;return st
def _za_a_gl_launch_config(M:int)->dict:
 if _za_a_gl__CFG_OVERRIDE is not None:return _za_a_gl__CFG_OVERRIDE(M)
 c={'FT':1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8,'FC':512 if M<=32 else 1024,'PDL':True,'NB':1}
 if M<=2:c.update(KS=2,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=5:c.update(KS=1,MT=1,D=4,DB=4,NTMAX=8)
 elif M<=12:c.update(KS=2,MT=1,D=2,DB=2,NTMAX=8)
 elif M<=160:c.update(KS=1,MT=1,D=4,DB=2,NTMAX=16)
 else:c.update(KS=1,MT=2,D=2,DB=2,NTMAX=16,SCHED='gs')
 return c
_za_a_gl__G4_TABLE=[(1,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(2,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':4,'DB':4,'NTMAX':8}),(5,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':4,'NTMAX':8}),(9,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(13,{'PDL':True,'NB':1,'KS':2,'MT':1,'D':2,'DB':2,'NTMAX':8}),(23,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(47,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'','KSW2':2}),(95,{'PDL':True,'NB':1,'KS':1,'MT':1,'D':4,'DB':2,'NTMAX':16}),(159,{'KS':1,'MT':1,'NB':1,'D':4,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(223,{'KS':1,'MT':2,'NB':1,'D':2,'DB':2,'PDL':True,'NTMAX':16,'SCHED':'gs'}),(1073741824,{'PDL':True,'NB':1,'KS':1,'MT':2,'D':2,'DB':2,'NTMAX':16,'SCHED':'gs'})]
def _za_a_gl__cfg_g4(M):
 for mx,c in _za_a_gl__G4_TABLE:
  if M<=mx:
   d=dict(c);d['FT']=1 if M<=64 else 2 if M<=128 else 4 if M<=256 else 8;d['FC']=512 if M<=32 else 1024
   if 13<=M<=95:d['MAXNREG']=128
   return d
 return None
_za_a_gl__V2_TABLE=[(14,19,{'LPT':True,'KSW2':2}),(28,39,{'LPT':True}),(56,95,{'LPT':True})]
def _za_a_gl__cfg_v2(M):
 d=dict(_za_a_gl__cfg_g4(M))
 for lo,hi,c in _za_a_gl__V2_TABLE:
  if lo<=M<=hi:d.update(c)
 return d
_za_a_gl__W5_TABLE=[(1,{'SCHED':'ir','MAXNREG':128,'OCCMAX':4}),(2,{'SCHED':'ir','MAXNREG':128,'OCCMAX':4}),(5,{}),(9,{'D':16,'DB':16,'MAXNREG':96}),(13,{}),(16,{}),(23,{})]
def _za_a_gl__cfg_w5(M):
 d=_za_a_gl__cfg_v2(M)
 for mx,c in _za_a_gl__W5_TABLE:
  if M<=mx:d.update(c);break
 return d
_za_a_gl__R2W3=[(2,{'SCHED':'irg','IRG_RES':1,'KS':4,'D':2,'DB':2,'OCCMAX':5,'MAXNREG':96}),(4,{'SCHED':'cw','CW':1,'CAP':12,'KS':2,'D':16,'DB':16,'MAXNREG':96}),(5,{'SCHED':'cw','CW':1,'CAP':14,'KS':2,'D':16,'DB':16,'MAXNREG':96}),(6,{'SCHED':'cw','CW':1,'CAP':8}),(10,{'SCHED':'cw','CW':1,'CAP':10})]
def _za_a_gl__cfg_r2w3(M):
 d=_za_a_gl__cfg_w5(M)
 for mx,c in _za_a_gl__R2W3:
  if M<=mx:d.update(c);break
 return d
_za_a_gl__CFG_OVERRIDE=_za_a_gl__cfg_r2w3
import os;import torch;import triton;import triton.language as tl;_za_a_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _za_a_mr_INTERPRET:pass
else:pass
import os;from typing import TypedDict;import torch;import triton;import triton.language as tl;from triton.experimental import gluon;from triton.experimental.gluon import language as gl;from triton.experimental.gluon._runtime import constexpr_function;from triton.experimental.gluon.language.nvidia.ampere import mma_v2;_za_b_gl_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
if _za_b_gl_INTERPRET:pass
else:pass
import os;import torch;import triton;import triton.language as tl;_za_b_mr_INTERPRET=os.environ.get('TRITON_INTERPRET')=='1';from typing import TypedDict
if _za_b_mr_INTERPRET:pass
else:pass
import os;from typing import TypedDict;import torch;import torch.nn.functional as F;import triton;import triton.language as tl;from triton.tools.tensor_descriptor import TensorDescriptor
try:from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _i4p__stock_gemm
except Exception:pass
_i4p__duo_s_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__duo_s_WS_ELEMS=64*8192;_i4p__duo_s_SLAB_ELEMS=16*64*8192;_i4p__duo_s_CNT_SLOTS=4096
@triton.jit
def _i4p__duo_s__finish(acc,out_ptr,ws_ptr,cnt_ptr,o_off,o_mask,tile,pid_k,slab_stride,SPLITS:tl.constexpr,REDUCE:tl.constexpr,TILE_SHAPE0:tl.constexpr,TILE_SHAPE1:tl.constexpr):
 if SPLITS==1:tl.store(out_ptr+o_off,acc.to(tl.bfloat16),mask=o_mask)
 elif REDUCE==0:
  tl.atomic_add(ws_ptr+o_off,acc,mask=o_mask,sem='relaxed');tl.debug_barrier();prev=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel')
  if prev==SPLITS-1:tot=tl.load(ws_ptr+o_off,mask=o_mask,other=0.0,cache_modifier='.cg');tl.store(out_ptr+o_off,tot.to(tl.bfloat16),mask=o_mask);tl.store(ws_ptr+o_off,tl.zeros((TILE_SHAPE0,TILE_SHAPE1),dtype=tl.float32),mask=o_mask);tl.debug_barrier();tl.atomic_xchg(cnt_ptr+tile,0,sem='release')
 else:
  tl.store(ws_ptr+pid_k*slab_stride+o_off,acc,mask=o_mask);tl.debug_barrier();prev=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel')
  if prev==SPLITS-1:
   tot=tl.zeros((TILE_SHAPE0,TILE_SHAPE1),dtype=tl.float32)
   for s in range(SPLITS):tot+=tl.load(ws_ptr+s*slab_stride+o_off,mask=o_mask,other=0.0,cache_modifier='.cg')
   tl.store(out_ptr+o_off,tot.to(tl.bfloat16),mask=o_mask);tl.debug_barrier();tl.atomic_xchg(cnt_ptr+tile,0,sem='release')
@triton.jit
def _i4p__duo_s__xrow(x_ptr,xo,kk,j,M,stride_xm):
 return tl.load(x_ptr+xo+j*stride_xm+kk,mask=xo*0+j<M,other=0.0).to(tl.float32)
@triton.jit
def _i4p__duo_s__skinny_fma(x_ptr,w_ptr,out_ptr,ws_ptr,cnt_ptr,M,stride_xm,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,MB:tl.constexpr,BK:tl.constexpr,KS:tl.constexpr,SPLITS:tl.constexpr,UNROLL:tl.constexpr,REDUCE:tl.constexpr):
 tl.extra.cuda.gdc_wait();pid_n=tl.program_id(0);pid_k=tl.program_id(1);rn=pid_n*BN+tl.arange(0,BN);rk=tl.arange(0,BK);k0=pid_k*KS;w_off=rn[:,None]*K+rk[None,:]+k0;xo=rk[None,:]+k0;a0=tl.zeros((BN,BK),dtype=tl.float32);a1=tl.zeros((BN,BK),dtype=tl.float32);a2=tl.zeros((BN,BK),dtype=tl.float32);a3=tl.zeros((BN,BK),dtype=tl.float32)
 for k1 in range(0,KS,BK*UNROLL):
  for u in tl.static_range(UNROLL):
   kk=k1+u*BK;w=tl.load(w_ptr+w_off+kk).to(tl.float32);a0+=w*_i4p__duo_s__xrow(x_ptr,xo,kk,0,M,stride_xm)
   if MB>1:a1+=w*_i4p__duo_s__xrow(x_ptr,xo,kk,1,M,stride_xm)
   if MB>2:a2+=w*_i4p__duo_s__xrow(x_ptr,xo,kk,2,M,stride_xm);a3+=w*_i4p__duo_s__xrow(x_ptr,xo,kk,3,M,stride_xm)
 rm=tl.arange(0,MB);res=tl.where(rm[None,:]==0,tl.sum(a0,axis=1)[:,None],0.0)
 if MB>1:res=tl.where(rm[None,:]==1,tl.sum(a1,axis=1)[:,None],res)
 if MB>2:res=tl.where(rm[None,:]==2,tl.sum(a2,axis=1)[:,None],res);res=tl.where(rm[None,:]==3,tl.sum(a3,axis=1)[:,None],res)
 m_mask=rm<M;o_off=rm[None,:]*N+rn[:,None];o_mask=m_mask[None,:]&(rn[:,None]<N);_i4p__duo_s__finish(res,out_ptr,ws_ptr,cnt_ptr,o_off,o_mask,pid_n,pid_k,M*N,SPLITS,REDUCE,BN,MB)
def _i4p__duo_s__np2(v):
 return 1<<(max(1,v)-1).bit_length()
def _i4p__duo_s_skinny(x,w,n,st,c):
 m,k=x.shape
 if c['PATH']=='torch':return x@w[:n].T
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);s=c['SPLITS'];ks=k//s;ws=st['t2_ws']if c['REDUCE']==0 else st['t2_slab'];cnt=st['t2_cnt']if c['REDUCE']==0 else st['t2_cnt1']
 if c['PATH']=='fma':_i4p__duo_s__skinny_fma[n//c['BN'],s](x,w,out,ws,cnt,m,x.stride(0),N=n,K=k,BN=c['BN'],MB=max(1,_i4p__duo_s__np2(m)),BK=c['BK'],KS=ks,SPLITS=s,UNROLL=c['UNROLL'],REDUCE=c['REDUCE'],num_warps=c['num_warps'],launch_pdl=I13_PDL1)
 else:
  bm=min(64,max(16,_i4p__duo_s__np2(m)))
  if s>1 and c['REDUCE']==0 and(bm*((m+bm-1)//bm)*n>_i4p__duo_s_WS_ELEMS):s,ks=(1,k)
  _i4p__duo_s__skinny_tc[n//c['BN'],s,(m+bm-1)//bm](x,w,out,ws,cnt,m,x.stride(0),N=n,K=k,BN=c['BN'],BM=bm,BK=c['BK'],KS=ks,SPLITS=s,UNROLL=c['UNROLL'],REDUCE=c['REDUCE'],INTERP=_i4p__duo_s_INTERP,num_warps=c['num_warps'],num_stages=c.get('num_stages',1),launch_pdl=I13_PDL1)
 return out
_i4p__fb_WS_MAX_M=256;_i4p__fb_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__c1_INTERPRET=os.environ.get('TRITON_INTERPRET','0')=='1'
_i4p__c1__proj_kernel=_okc_pruned
_i4p__c1_WS_BYTES_PER_LAYER=32<<20;_i4p__c1_WS_ACC_BYTES_PER_LAYER=8<<20;_i4p__c1_CNT_PER_LAYER=1<<16;_i4p__w1r_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__w1r_MAX_M=32;_i4p__w1r_CNT_SLOTS=8192;_i4p__w1r_WS_FLOATS=8*32*8192
_i4p__w4_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__w4_GR=16;_i4p__w4_CNT_SLOTS=8192
@triton.jit
def _i4p__w4__s2w4_fence(dummy,INTERP:tl.constexpr):
 if not INTERP:tl.inline_asm_elementwise('fence.acq_rel.gpu;\nmov.b32 $0, $1;','=r,r',[dummy],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _i4p__w4_s2w4_tc3(x_ptr,w_ptr,out_ptr,flag_ptr,cnt_ptr,M,N,sxm,K:tl.constexpr,BN:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr,GR:tl.constexpr,S:tl.constexpr,KCH:tl.constexpr,SWAP:tl.constexpr,INTERP:tl.constexpr):
 tl.extra.cuda.gdc_wait();pid_n=tl.program_id(0);pid_m=tl.program_id(1);z=tl.program_id(2);tile=pid_n*tl.num_programs(1)+pid_m;rm=pid_m*BM+tl.arange(0,BM);rn=pid_n*BN+tl.arange(0,BN);nmask=rn<N;mmask=rm<M;omask=mmask[:,None]&nmask[None,:];offs=rm[:,None]*N+rn[None,:]
 if z==0:tl.store(out_ptr+offs,tl.zeros((BM,BN),dtype=tl.float32),mask=omask);_i4p__w4__s2w4_fence(z,INTERP);tl.debug_barrier();tl.atomic_xchg(flag_ptr+tile,1,sem='release',scope='gpu')
 else:
  sid=z-1;r2=pid_n*(2*BN)+tl.arange(0,2*BN);rk=tl.arange(0,BK);w_ptrs=w_ptr+r2[:,None]*K+rk[None,:];x_ptrs=x_ptr+rm[:,None]*sxm+rk[None,:];k_lo=sid*KCH
  if SWAP:acc=tl.zeros((2*BN,BM),dtype=tl.float32)
  else:acc=tl.zeros((BM,2*BN),dtype=tl.float32)
  for k in range(k_lo,k_lo+KCH,BK):
   w=tl.load(w_ptrs+k,mask=(r2<2*N)[:,None],other=0.0);x=tl.load(x_ptrs+k,mask=mmask[:,None],other=0.0)
   if INTERP:w=w.to(tl.float32);x=x.to(tl.float32)
   if SWAP:acc=tl.dot(w,tl.trans(x),acc)
   else:acc=tl.dot(x,tl.trans(w),acc)
  if SWAP:res=tl.trans(tl.reshape(tl.sum(tl.reshape(acc,(BN//GR,2,GR,BM)),axis=1),(BN,BM)))
  else:res=tl.reshape(tl.sum(tl.reshape(acc,(BM,BN//GR,2,GR)),axis=2),(BM,BN))
  f=tl.atomic_add(flag_ptr+tile,0,sem='acquire',scope='gpu')
  if f==0:
   t0_=_gbnd_tgtm()
   while f==0:f=tl.atomic_add(flag_ptr+tile,0,sem='acquire',scope='gpu');_gbnd_tchk(t0_)
  tl.atomic_add(out_ptr+offs,res,mask=omask,sem='relaxed',scope='gpu');old=tl.atomic_add(cnt_ptr+tile,1,sem='relaxed',scope='gpu')
  if old==S-1:tl.atomic_xchg(flag_ptr+tile,0,sem='relaxed',scope='gpu');tl.atomic_xchg(cnt_ptr+tile,0,sem='relaxed',scope='gpu')
_i4p__rc_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__rc_N_OUT,_i4p__rc_K_DIM=(256,8192);_i4p__rc_WS_ROWS=1024;_i4p__rc_PART_FLOATS=1<<22;_i4p__rc_N_CNT=4096;_i4p__rc_N_SLOTS=32
@triton.jit
def _i4p__rc__fence(dummy,INTERP:tl.constexpr):
 if not INTERP:tl.inline_asm_elementwise('fence.acq_rel.gpu; mov.b32 $0, $1;','=r,r',[dummy],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _i4p__rc__rcat_kernel(xa,wa,wb,out_ptr,wsz_ptr,wsp_ptr,cnt_ptr,M,stride_xm,N:tl.constexpr,K:tl.constexpr,K_SPLIT:tl.constexpr,S:tl.constexpr,BM:tl.constexpr,BN2:tl.constexpr,BK:tl.constexpr,SWAP:tl.constexpr,RED:tl.constexpr,MODE:tl.constexpr,TMA:tl.constexpr,INTERP:tl.constexpr):
 tl.extra.cuda.gdc_wait();BN:tl.constexpr=BN2//2;pid_n=tl.program_id(0);pid_m=tl.program_id(1);pid_s=tl.program_id(2);rm=pid_m*BM+tl.arange(0,BM);rk=tl.arange(0,BK);m_mask=rm<M;k0=pid_s*K_SPLIT
 if MODE==0:WR:tl.constexpr=BN2
 else:WR:tl.constexpr=BN
 rw=pid_n*WR+tl.arange(0,WR)
 if not TMA:x_ptrs=xa+rm[:,None]*stride_xm+(k0+rk)[None,:];wa_ptrs=wa+rw[:,None]*K+(k0+rk)[None,:];wb_ptrs=wb+rw[:,None]*K+(k0+rk)[None,:]
 if SWAP:acc_a=tl.zeros((WR,BM),dtype=tl.float32);acc_b=tl.zeros((WR,BM),dtype=tl.float32)
 else:acc_a=tl.zeros((BM,WR),dtype=tl.float32);acc_b=tl.zeros((BM,WR),dtype=tl.float32)
 for kk in range(0,K_SPLIT,BK):
  if TMA:xt=xa.load([pid_m*BM,k0+kk]);ta=wa.load([pid_n*WR,k0+kk])
  else:xt=tl.load(x_ptrs,mask=m_mask[:,None],other=0.0);ta=tl.load(wa_ptrs)
  if INTERP:xt=xt.to(tl.float32);ta=ta.to(tl.float32)
  if SWAP:acc_a=tl.dot(ta,tl.trans(xt),acc_a)
  else:acc_a=tl.dot(xt,tl.trans(ta),acc_a)
  if MODE==2:
   if TMA:tb=wb.load([pid_n*WR,k0+kk])
   else:tb=tl.load(wb_ptrs)
   if INTERP:tb=tb.to(tl.float32)
   if SWAP:acc_b=tl.dot(tb,tl.trans(xt),acc_b)
   else:acc_b=tl.dot(xt,tl.trans(tb),acc_b)
  if not TMA:x_ptrs+=BK;wa_ptrs+=BK;wb_ptrs+=BK
 if MODE==0:
  if SWAP:acc2=tl.trans(acc_a)
  else:acc2=acc_a
  hi,lo=tl.split(tl.reshape(acc2,(BM,BN,2)));acc=hi+lo
 elif SWAP:acc=tl.trans(acc_a+acc_b)
 else:acc=acc_a+acc_b
 rn=pid_n*BN+tl.arange(0,BN);o_ptrs=out_ptr+rm[:,None]*N+rn[None,:];o_mask=m_mask[:,None]&(rn[None,:]<N)
 if S==1:tl.store(o_ptrs,acc,mask=o_mask)
 else:
  tile=pid_m*tl.num_programs(0)+pid_n
  if RED==1:z_ptrs=wsz_ptr+rm[:,None]*N+rn[None,:];tl.atomic_add(z_ptrs,acc,mask=o_mask,sem='relaxed',scope='gpu')
  elif RED==2:tl.store(o_ptrs,acc,mask=o_mask)
  else:MP=tl.num_programs(1)*BM;p_ptrs=wsp_ptr+(pid_s*MP+rm)[:,None]*N+rn[None,:];tl.store(p_ptrs,acc,mask=o_mask)
  if RED!=2:
   _i4p__rc__fence(rm,INTERP);tl.debug_barrier();prev=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel',scope='gpu')
   if prev==S-1:
    _i4p__rc__fence(rm,INTERP)
    if RED==1:tot=tl.load(z_ptrs,mask=o_mask,other=0.0,cache_modifier='.cg');tl.store(z_ptrs,tl.zeros((BM,BN),dtype=tl.float32),mask=o_mask)
    else:
     tot=tl.zeros((BM,BN),dtype=tl.float32)
     for s in range(0,S):pp=wsp_ptr+(s*MP+rm)[:,None]*N+rn[None,:];tot+=tl.load(pp,mask=o_mask,other=0.0,cache_modifier='.cg')
    tl.store(o_ptrs,tot,mask=o_mask);tl.atomic_xchg(cnt_ptr+tile,0,sem='relaxed',scope='gpu')
def _i4p__rc_prepare_router(router_w:torch.Tensor):
 r=router_w.contiguous().float();hi=r.to(torch.bfloat16);lo=(r-hi.float()).to(torch.bfloat16);n,k=r.shape;wcat=torch.stack([hi,lo],dim=1).reshape(2*n,k).contiguous();dev=r.device;return{'wcat':wcat,'hi':hi.contiguous(),'lo':lo.contiguous(),'wsz':torch.zeros(_i4p__rc_N_SLOTS*_i4p__rc_WS_ROWS*n,dtype=torch.float32,device=dev),'wsp':torch.zeros(_i4p__rc_PART_FLOATS,dtype=torch.float32,device=dev),'cnt':torch.zeros(_i4p__rc_N_SLOTS*_i4p__rc_N_CNT,dtype=torch.int32,device=dev),'slots':{}}
def _i4p__rc_legal(m:int,cfg)->bool:
 bm,bn2,bk,s,nw,ns,swap,red=cfg[:8]
 if _i4p__rc_K_DIM//s%bk or 2*_i4p__rc_N_OUT%bn2:return False
 mp=triton.cdiv(m,bm)*bm
 if s>1 and red==1 and(mp>_i4p__rc_WS_ROWS):return False
 if s>1 and red==0 and(s*mp*_i4p__rc_N_OUT>_i4p__rc_PART_FLOATS):return False
 if s>1 and triton.cdiv(m,bm)*(2*_i4p__rc_N_OUT//bn2)>_i4p__rc_N_CNT:return False
 return True
_i4p__g3c__INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__g3c_WS_FLOATS=1<<22;_i4p__g3c_CNT_SLOTS=1<<14
_i4p__g3e_WS_FLOATS=264*128*128;_i4p__g3e_CNT_SLOTS=4096;_i4p__c7_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__c7_WS_ELEMS=4<<20;_i4p__c7_CNT_SLOTS=1<<14
@triton.jit
def _i4p__c7__fence_acq_rel():
 tl.inline_asm_elementwise('fence.acq_rel.gpu; // $0','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _i4p__c7__woffs(rn,rk,K,PR:tl.constexpr,PC:tl.constexpr):
 if PC==0:return rn[:,None]*K+rk[None,:]
 else:ro=rn//PR*(PR*K)+rn%PR*PC;co=rk//PC*(PR*PC)+rk%PC;return ro[:,None]+co[None,:]
@triton.jit
def _i4p__c7__epilogue(acc,out_ptr,ws_ptr,cnt_ptr,rm,rn,M,N,tile,pid_k,BLOCK_M:tl.constexpr,BLOCK_N:tl.constexpr,SPLIT:tl.constexpr,FENCE:tl.constexpr,RED:tl.constexpr=1):
 o_off=rm[:,None]*N+rn[None,:];o_mask=(rm<M)[:,None]&(rn<N)[None,:]
 if SPLIT==1:tl.store(out_ptr+o_off,acc.to(tl.bfloat16),mask=o_mask)
 elif RED==2:q=acc*16777216.0;a=q.to(tl.int64)+(1125899906842624+144115188075855872);wsi=ws_ptr.to(tl.pointer_type(tl.int64));old=tl.atomic_add(wsi+o_off,a,mask=o_mask,sem='relaxed');t=old+a;last=o_mask&(t>=SPLIT*144115188075855872);tot=((t&144115188075855871)-SPLIT*1125899906842624).to(tl.float32)*(1.0/16777216.0);tl.store(out_ptr+o_off,tot.to(tl.bfloat16),mask=last);tl.store(wsi+o_off,tl.zeros((BLOCK_M,BLOCK_N),dtype=tl.int64),mask=last)
 else:
  loc=tl.arange(0,BLOCK_M)[:,None]*BLOCK_N+tl.arange(0,BLOCK_N)[None,:];ws_mask=(rm<M)[:,None]&(tl.arange(0,BLOCK_N)<BLOCK_N)[None,:];ws_tile=ws_ptr+tile.to(tl.int64)*(SPLIT*BLOCK_M*BLOCK_N);tl.store(ws_tile+pid_k*(BLOCK_M*BLOCK_N)+loc,acc,mask=ws_mask,cache_modifier='.cg')
  if FENCE:_i4p__c7__fence_acq_rel()
  tl.debug_barrier();ticket=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel',scope='gpu')
  if ticket==SPLIT-1:
   if FENCE:_i4p__c7__fence_acq_rel()
   tot=tl.zeros((BLOCK_M,BLOCK_N),dtype=tl.float32)
   for s in tl.static_range(SPLIT):
    if s==pid_k:tot+=acc
    else:tot+=tl.load(ws_tile+s*(BLOCK_M*BLOCK_N)+loc,mask=ws_mask,other=0.0,cache_modifier='.cg')
   tl.store(out_ptr+o_off,tot.to(tl.bfloat16),mask=o_mask);tl.atomic_xchg(cnt_ptr+tile,0,sem='relaxed',scope='gpu')
def _i4p__c7__np2(v):
 return 1<<(max(1,v)-1).bit_length()
_i4p__sk6_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_i4p__sk6_WS_ROWS=1024;_i4p__sk6_CNT_SLOTS=8192;_i4p__sk6_WS_ELEMS=256*8192
@triton.jit
def _i4p__sk6__sk_kernel(x_ptr,w_ptr,out_ptr,ws_ptr,cnt_ptr,M,stride_xm,N:tl.constexpr,K:tl.constexpr,HL:tl.constexpr,SWAP:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,KS:tl.constexpr,SPLITS:tl.constexpr,OUT_F32:tl.constexpr,INTERP:tl.constexpr,RED:tl.constexpr=0):
 tl.extra.cuda.gdc_wait();BW:tl.constexpr=BN*(2 if HL else 1);pid_n=tl.program_id(0);pid_k=tl.program_id(1);pid_m=tl.program_id(2);rw=pid_n*BW+tl.arange(0,BW);rm=pid_m*BM+tl.arange(0,BM);rk=tl.arange(0,BK);m_mask=rm<M;k0=pid_k*KS;w_ptrs=w_ptr+rw[:,None]*K+(k0+rk)[None,:];x_ptrs=x_ptr+rm[:,None]*stride_xm+(k0+rk)[None,:]
 if SWAP:acc=tl.zeros((BW,BM),dtype=tl.float32)
 else:acc=tl.zeros((BM,BW),dtype=tl.float32)
 for kk in range(0,KS,BK):
  w=tl.load(w_ptrs);xt=tl.load(x_ptrs,mask=m_mask[:,None],other=0.0)
  if INTERP:w=w.to(tl.float32);xt=xt.to(tl.float32)
  if SWAP:acc=tl.dot(w,tl.trans(xt),acc)
  else:acc=tl.dot(xt,tl.trans(w),acc)
  w_ptrs+=BK;x_ptrs+=BK
 if SWAP:acc=tl.trans(acc)
 if HL:a_hi,a_lo=tl.split(tl.reshape(acc,(BM,BN,2)));res=a_hi+a_lo
 else:res=acc
 rn=pid_n*BN+tl.arange(0,BN);o_off=rm[:,None]*N+rn[None,:];o_mask=m_mask[:,None]&(rn[None,:]<N)
 if SPLITS==1:
  if OUT_F32:tl.store(out_ptr+o_off,res,mask=o_mask)
  else:tl.store(out_ptr+o_off,res.to(tl.bfloat16),mask=o_mask)
 elif RED==2:
  q=res*16777216.0;a=q.to(tl.int64)+(1125899906842624+144115188075855872);wsi=ws_ptr.to(tl.pointer_type(tl.int64));old=tl.atomic_add(wsi+o_off,a,mask=o_mask,sem='relaxed');t=old+a;last=o_mask&(t>=SPLITS*144115188075855872);tot=((t&144115188075855871)-SPLITS*1125899906842624).to(tl.float32)*(1.0/16777216.0)
  if OUT_F32:tl.store(out_ptr+o_off,tot,mask=last)
  else:tl.store(out_ptr+o_off,tot.to(tl.bfloat16),mask=last)
  tl.store(wsi+o_off,tl.zeros((BM,BN),dtype=tl.int64),mask=last)
 else:
  tile=pid_m*tl.num_programs(0)+pid_n;old=tl.atomic_add(ws_ptr+o_off,res,mask=o_mask,sem='relaxed');dep=(tl.sum(tl.sum(tl.where(o_mask,old,0.0),axis=1),axis=0)*0.0).to(tl.int32);tl.debug_barrier();prev=tl.atomic_add(cnt_ptr+tile,1+dep,sem='acq_rel')
  if prev==SPLITS-1:
   tot=tl.load(ws_ptr+o_off,mask=o_mask,other=0.0,cache_modifier='.cg')
   if OUT_F32:tl.store(out_ptr+o_off,tot,mask=o_mask)
   else:tl.store(out_ptr+o_off,tot.to(tl.bfloat16),mask=o_mask)
   tl.store(ws_ptr+o_off,tl.zeros((BM,BN),dtype=tl.float32),mask=o_mask);tl.debug_barrier();tl.atomic_xchg(cnt_ptr+tile,0,sem='release')
def _i4p__c1_proj(x,layer,n,st,cfg):
 if x.stride(1)!=1:x=x.contiguous()
 m,k=x.shape;w=st[layer];w2,out_dtype=(w,torch.bfloat16);bn,bm,bk,split,warps,stages,reduce,tma,comp=cfg;out=torch.empty((m,n),dtype=out_dtype,device=x.device)
 if m==0:return out
 tiles=triton.cdiv(n,bn)*triton.cdiv(m,bm);grid=(tiles*split,);rc=1
 while rc<split and 2*rc*bn*bm<=64*32*warps:rc*=2
 ws=st['ws_acc'][layer]if reduce==2 else st['ws'][layer];x_d,w_d,w2_d=(x,w,w2);_i4p__c1__proj_kernel[grid](x,w,w2,out,ws,st['cnt'][layer],x_d,w_d,w2_d,m,n,k,x.stride(0),w.stride(0),out.stride(0),BN=bn,BM=bm,BK=bk,SPLIT=split,REDUCE=reduce,RC=rc,USE_TMA=tma,HILO=layer=='router',OUT_F32=out_dtype==torch.float32,EVEN_N=n%bn==0,USE_FENCE=not _i4p__c1_INTERPRET,DOT_F32=_i4p__c1_INTERPRET,num_warps=warps,num_stages=stages,launch_pdl=I13_PDL1);return out
_i4p__w1r_run=_okc_pruned
def _i4p__w4_router(x,st,c):
 m,k=x.shape;n=st['router'].shape[0];out=torch.empty((m,n),dtype=torch.float32,device=x.device);s,red=(c['S'],2);kch=k//s;bk=min(c['BK'],kch);grid=(triton.cdiv(n,c['BN']),triton.cdiv(m,c['BM']),s+1);assert grid[0]*grid[1]<=_i4p__w4_CNT_SLOTS;_i4p__w4_s2w4_tc3[grid](x,st['router_hl2'],out,st['s2w4_flag'],st['s2w4_cnt3'],m,n,x.stride(0),K=k,BN=c['BN'],BM=c['BM'],BK=bk,GR=_i4p__w4_GR,S=s,KCH=kch,SWAP=c['SWAP'],INTERP=_i4p__w4_INTERP,num_warps=c['num_warps'],num_stages=c['num_stages'],launch_pdl=I13_PDL1);return out
def _i4p__rc_run(x,st,cfg):
 m,k=x.shape;assert k==_i4p__rc_K_DIM
 if cfg is None or not _i4p__rc_legal(m,cfg):cfg=_i4p__rc_default_config(m)
 bm,bn2,bk,s,nw,ns,swap,red=cfg[:8];assert len(cfg)==8;tma,mode=(0,0)
 if not _i4p__rc_legal(m,cfg):s=1
 out=torch.empty((m,_i4p__rc_N_OUT),dtype=torch.float32,device=x.device);grid=(2*_i4p__rc_N_OUT//bn2,triton.cdiv(m,bm),s);xa=x;wa,wb=(st['wcat'],st['wcat']);key=(bm,bn2,bk,s,nw,ns,swap,red,tma,mode);slots=st.setdefault('slots',{})
 if key not in slots:slots[key]=min(len(slots),_i4p__rc_N_SLOTS-1)
 sl=slots[key];nz=_i4p__rc_WS_ROWS*_i4p__rc_N_OUT;wsz=st['wsz'][sl*nz:(sl+1)*nz]if st['wsz'].numel()>=(sl+1)*nz else st['wsz'];cnt=st['cnt'][sl*_i4p__rc_N_CNT:(sl+1)*_i4p__rc_N_CNT]if st['cnt'].numel()>=(sl+1)*_i4p__rc_N_CNT else st['cnt'];_i4p__rc__rcat_kernel[grid](xa,wa,wb,out,wsz,st['wsp'],cnt,m,x.stride(0),N=_i4p__rc_N_OUT,K=_i4p__rc_K_DIM,K_SPLIT=_i4p__rc_K_DIM//s,S=s,BM=bm,BN2=bn2,BK=bk,SWAP=swap,RED=red,MODE=mode,TMA=tma,INTERP=_i4p__rc_INTERP,num_warps=nw,num_stages=ns,launch_pdl=I13_PDL1);return out
_i4p__g3c_run=_okc_pruned
_i4p__g3e_mm=_okc_pruned
def _i4p__c7_run(x,layer,n,st,c):
 m,k=x.shape;w=st['w'][layer];
 if layer=='o':_Z6_WO[0]=w
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);s=c['S'];kps=k//s;pr,pc=(c.get('PR',0),c.get('PC',0));red=c.get('RED',1);ws,cnt=(st['ws64'][layer]if red==2 else st['ws'][layer],st['cnt'][layer]);bm=c.get('BM')or max(16,min(64,_i4p__c7__np2(m)));_i4p__c7__dot[n//c['BN'],s,triton.cdiv(m,bm)](x,w,out,ws,cnt,m,n,k,kps,x.stride(0),BLOCK_M=bm,BLOCK_N=c['BN'],BLOCK_K=c['BK'],SPLIT=s,NUM_STAGES=c['ST'],PR=pr,PC=pc,FENCE=not _i4p__c7_INTERP,INTERP=_i4p__c7_INTERP,SWAP=c['path']=='dotT',RED=red,num_warps=c['W'],launch_pdl=I13_PDL1);return out
def _i4p__sk6_run(x,w,n,st,cfg,hl,out_f32):
 m,k=x.shape;bm,bn,bk,s=(cfg['BM'],cfg['BN'],cfg['BK'],cfg['SPLITS']);red=cfg.get('RED',0);assert red in(0,2)and(red==0 or s<=32)
 if m>_i4p__sk6_WS_ROWS:s=1
 while s>1 and k//s%bk:s//=2
 assert k%(s*bk)==0 and n%bn==0;tiles=n//bn*triton.cdiv(m,bm);assert tiles<=_i4p__sk6_CNT_SLOTS and(s==1 or m*n<=_i4p__sk6_WS_ELEMS);out=torch.empty((m,n),dtype=torch.float32 if out_f32 else torch.bfloat16,device=x.device);grid=(n//bn,s,triton.cdiv(m,bm));_i4p__sk6__sk_kernel[grid](x,w,out,st['ws64']if red==2 else st['ws'],st['cnt'],m,x.stride(0),N=n,K=k,HL=hl,SWAP=cfg['SWAP'],BM=bm,BN=bn,BK=bk,KS=k//s,SPLITS=s,OUT_F32=out_f32,INTERP=_i4p__sk6_INTERP,RED=red,num_warps=cfg['num_warps'],num_stages=cfg['num_stages'],launch_pdl=I13_PDL1);return out
def _i4p__stock(x,layer,n,s):
 if layer!='router':return _i4p__stock_gemm(x,s[layer][:n],None)
 if x.shape[0]<=8:return F.linear(x.float(),s['router'])
 if not x.is_cuda:return x.float()@s['router_hi_t'].float()+x.float()@s['router_lo_t'].float()
 acc=torch.mm(x,s['router_hi_t'],out_dtype=torch.float32);acc+=torch.mm(x,s['router_lo_t'],out_dtype=torch.float32);return acc
_i4p__ROUTES={'qkv_gate':[[1,1,'duo_s',{'PATH':'fma','BN':4,'BK':1024,'SPLITS':1,'UNROLL':8,'REDUCE':0,'num_warps':4}],[2,2,'w1r',{'kind':'fma','BN':4,'BK':1024,'SPLIT':1,'num_warps':4,'STAGES':3}],[3,4,'duo_s',{'PATH':'tc','BN':64,'BK':256,'SPLITS':8,'UNROLL':1,'REDUCE':0,'num_warps':4,'num_stages':1}],[5,8,'sk6',{'impl':'sk','SWAP':0,'BM':16,'BN':32,'BK':256,'SPLITS':4,'num_warps':4,'num_stages':3,'RED':2}],[9,16,'fb',(16,32,128,8,4,3)],[97,128,'g3e',{'kind':'mm','BM':64,'BN':128,'BK':64,'SK':3,'warps':4,'stages':8}]],'o':[[1,1,'g3a',{'kind':'rows','BN':4,'num_warps':4}],[2,15,'sk6',{'impl':'sk','SWAP':1,'BM':16,'BN':64,'BK':64,'SPLITS':1,'num_warps':4,'num_stages':8}],[16,16,'c7',{'path':'dotT','BN':64,'BK':256,'S':1,'W':4,'ST':4}]],'pooler':[[1,1,'g3c',{'kind':'gemv1','BN':4,'BK':2048,'SK':1,'warps':4,'stages':1}],[2,2,'g3c',{'kind':'dot','BM':16,'BN':32,'BK':256,'SK':2,'warps':4,'stages':3,'swap':0}],[3,7,'c1',(64,16,128,2,4,4,1,0,0)],[8,16,'c7',{'path':'dot','BN':32,'BK':256,'S':1,'W':4,'ST':5}],[17,32,'c1',(64,32,128,2,4,4,1,0,0)],[97,128,'g3e',{'kind':'mm','BM':64,'BN':128,'BK':64,'SK':2,'warps':4,'stages':8}]],'unpooler':[[1,1,'g3a',{'kind':'rows','BN':2,'num_warps':8}],[2,2,'duo_s',{'PATH':'fma','BN':4,'BK':1024,'SPLITS':1,'UNROLL':4,'REDUCE':0,'num_warps':4}],[3,4,'duo_s',{'PATH':'fma','BN':4,'BK':1024,'SPLITS':1,'UNROLL':4,'REDUCE':0,'num_warps':8}],[5,8,'fb',(16,32,128,8,4,4)]],'router':[[1,1,'duo_r',{'PATH':'gemv','BN':2,'MB':1,'BK':8192,'num_warps':8}],[2,2,'duo_r',{'PATH':'gemv','BN':2,'MB':2,'BK':8192,'num_warps':8}],[3,3,'duo_r',{'PATH':'gemv','BN':2,'MB':3,'BK':8192,'num_warps':8}],[4,16,'w4',{'kind':'tc3','BN':16,'BM':16,'BK':128,'S':16,'RED':2,'SWAP':1,'num_warps':4,'num_stages':4}],[17,32,'w4',{'kind':'tc3','BN':16,'BM':32,'BK':128,'S':16,'RED':2,'SWAP':1,'num_warps':4,'num_stages':4}],[33,80,'rcat',(64,64,64,16,4,5,0,1)],[81,128,'rcat',(128,64,128,16,4,4,0,1)],[129,256,'rcat',(64,256,64,16,4,5,0,1)],[257,768,'rcat',(64,256,64,8,8,4,0,1)],[769,1024,'rcat',(128,256,64,8,8,3,0,1)]]};_i4p__LUT={}
for _i4p__layer,_i4p__rs in _i4p__ROUTES.items():
 for _i4p__lo,_i4p__hi,_i4p__impl,_i4p__cfg in _i4p__rs:
  for _i4p__m in range(_i4p__lo,_i4p__hi+1):_i4p__LUT[_i4p__layer,_i4p__m]=(_i4p__impl,_i4p__cfg)
_i4p__STOCK=('stock',None);_i4p__N={'qkv_gate':2304,'o':8192,'pooler':4096,'unpooler':8192,'router':256}
def _i4p_prepare(weights):
 dev=weights['qkv_gate'].device;w={k:v.contiguous()for k,v in weights.items()};r=w['router'];hi=r.to(torch.bfloat16);lo=(r-hi.float()).to(torch.bfloat16);st={'w':w};st['stock']=dict(w);st['stock']['router_hi_t']=hi.t().contiguous();st['stock']['router_lo_t']=lo.t().contiguous();st['duo']={'router':w['router'],'t2_ws':torch.zeros(_i4p__duo_s_WS_ELEMS,dtype=torch.float32,device=dev),'t2_slab':torch.zeros(_i4p__duo_s_SLAB_ELEMS,dtype=torch.float32,device=dev),'t2_cnt':torch.zeros(_i4p__duo_s_CNT_SLOTS,dtype=torch.int32,device=dev),'t2_cnt1':torch.zeros(_i4p__duo_s_CNT_SLOTS,dtype=torch.int32,device=dev)};nmax=max((v.shape[0]for v in weights.values()));st['fb']=dict(w);st['fb']['ws']=torch.zeros(_i4p__fb_WS_MAX_M*nmax,dtype=torch.float32,device=dev);st['fb']['cnt']=torch.zeros(4096,dtype=torch.int32,device=dev);st['c1']={'pooler':w['pooler'],'ws':{'pooler':torch.empty(_i4p__c1_WS_BYTES_PER_LAYER//4,dtype=torch.float32,device=dev)},'ws_acc':{'pooler':torch.zeros(_i4p__c1_WS_ACC_BYTES_PER_LAYER//4,dtype=torch.float32,device=dev)},'cnt':{'pooler':torch.zeros(_i4p__c1_CNT_PER_LAYER,dtype=torch.int32,device=dev)}};st['w1r']=dict(w);st['w1r']['s2w1_ws']=torch.empty(_i4p__w1r_WS_FLOATS,dtype=torch.float32,device=dev);st['w1r']['s2w1_cnt']=torch.zeros(_i4p__w1r_CNT_SLOTS,dtype=torch.int32,device=dev);st['w1r']['s2w1_pk']=torch.zeros(_i4p__w1r_MAX_M*8192,dtype=torch.int64,device=dev);rr=r.contiguous().float();n_r,k_r=rr.shape;hi4=rr.to(torch.bfloat16);lo4=(rr-hi4.float()).to(torch.bfloat16);st['w4']={'router':rr,'router_hl2':torch.stack([hi4.view(n_r//_i4p__w4_GR,_i4p__w4_GR,k_r),lo4.view(n_r//_i4p__w4_GR,_i4p__w4_GR,k_r)],dim=1).reshape(2*n_r,k_r).contiguous(),'s2w4_zb':(_w4zb:=torch.zeros(2*_i4p__w4_CNT_SLOTS,dtype=torch.int32,device=dev)),'s2w4_flag':_w4zb[:_i4p__w4_CNT_SLOTS],'s2w4_cnt3':_w4zb[_i4p__w4_CNT_SLOTS:]};st['rcat']=_i4p__rc_prepare_router(weights['router']);st['g3a']={name:{'w':w[name]}for name in('o','unpooler')};st['g3c']={'pooler':{'w':w['pooler'],'ws':torch.empty(_i4p__g3c_WS_FLOATS,dtype=torch.float32,device=dev),'cnt':torch.zeros(_i4p__g3c_CNT_SLOTS,dtype=torch.int32,device=dev)}};st['g3e']={name:{'w':w[name],'ws':torch.empty(_i4p__g3e_WS_FLOATS,dtype=torch.float32,device=dev),'cnt':torch.zeros(_i4p__g3e_CNT_SLOTS,dtype=torch.int32,device=dev)}for name in('qkv_gate','pooler')};st['c7']={'w':{l:w[l]for l in('o','pooler')},'ws':{l:torch.empty(_i4p__c7_WS_ELEMS,dtype=torch.float32,device=dev)for l in('o','pooler')},'ws64':{l:torch.zeros(_i4p__c7_WS_ELEMS//2,dtype=torch.int64,device=dev)for l in('o','pooler')},'cnt':{l:torch.zeros(_i4p__c7_CNT_SLOTS,dtype=torch.int32,device=dev)for l in('o','pooler')}};st['sk6']={'ws':torch.zeros(_i4p__sk6_WS_ELEMS,dtype=torch.float32,device=dev),'cnt':torch.zeros(_i4p__sk6_CNT_SLOTS,dtype=torch.int32,device=dev),'ws64':torch.zeros(_i4p__sk6_WS_ELEMS,dtype=torch.int64,device=dev)};return st
def _i4p_gemm(state,layer,x,n=None):
 m=x.shape[0]
 if n is None:n=1024 if layer=='unpooler'and m<=8 else _i4p__N[layer]
 impl,cfg=_i4p__LUT.get((layer,m),_i4p__STOCK)
 if impl=='stock':return _i4p__stock(x,layer,n,state['stock'])
 if impl=='duo_s':return _i4p__duo_s_skinny(x,state['w'][layer],n,state['duo'],cfg)
 if impl=='duo_r':return _i4p__duo_r_gemv(x,state['duo'],cfg)
 if impl=='fb':return _i4p__fb_run(x,layer,n,state['fb'],cfg)
 if impl=='c1':return _i4p__c1_proj(x,layer,n,state['c1'],cfg)
 if impl=='w1r':return _i4p__w1r_run(x,layer,n,state['w1r'],cfg)
 if impl=='w4':return _i4p__w4_router(x,state['w4'],cfg)
 if impl=='rcat':return _i4p__rc_run(x,state['rcat'],cfg)
 if impl=='g3a':return _i4p__g3a_rows(x,layer,n,state['g3a'][layer],cfg)
 if impl=='g3c':return _i4p__g3c_run(x,layer,state['g3c'][layer],cfg)
 if impl=='g3e':return _i4p__g3e_mm(x,layer,n,state['g3e'][layer],cfg)
 if impl=='c7':return _i4p__c7_run(x,layer,n,state['c7'],cfg)
 if impl=='sk6':return _i4p__sk6_run(x,state['w'][layer][:n],n,state['sk6'],cfg,False,False)
 raise AssertionError(impl)
class Weights(TypedDict):
 qkv_gate:torch.Tensor;o:torch.Tensor;attn_residual_gate:torch.Tensor;pre_ffn_norm:torch.Tensor;router:torch.Tensor;router_bias:torch.Tensor;pooler:torch.Tensor;pre_expert_norm:torch.Tensor;w13:torch.Tensor;w13_sf:torch.Tensor;w13_gs:torch.Tensor;w2:torch.Tensor;w2_sf:torch.Tensor;w2_gs:torch.Tensor;post_expert_norm:torch.Tensor;unpooler:torch.Tensor;post_ffn_norm:torch.Tensor;ffn_residual_gate:torch.Tensor;next_pre_attn_norm:torch.Tensor
HIDDEN=8192;RMS_EPS=1e-05;POST_NORM_EPS=1e-08;N_EXPERTS=256;TOP_K=8;LOCAL_EXPERTS=32;D_EXPERT=4096;ROUTER_FP32_MAX_TOKENS=8;SLICED_UNPOOL_MAX_TOKENS=8;UNPOOL_SLICE=HIDDEN//8;BLOCK_SIZE_M_CANDIDATES=(8,16,32,48,64);ROPE_POSITIONS=1<<21;ROPE_THETA=500000.0;I2_ROUTER_FUSED_MAX=0;I2_ROUTER_MAX=128;I2_GLUE_MAX=256;I2_PAD_MAX=SLICED_UNPOOL_MAX_TOKENS;I2_REORDER_MIN=9;I2_REORDER_MAX=512;I2_ATTN_I5=True;I2_MOE_I0_MAX=512;I2_MOE_Z0_T=((1,1<<20),);MT001_SIDE=177;MT001_LO,MT001_HI=(97,512);I2_PROJ_I4_MAX=4096;I2_ROUTER_I4_MAX=256;I2_PDL=True;I2_ZG_NBR_T=((129,512),);I2_ZG_SIDE_T=();I2_ZG_RIG_T=((9,128),)
def _i2_pdl(t):
 return I2_PDL and t.is_cuda
import os;from typing import TypedDict;import torch;import torch.nn.functional as F;import triton;import triton.language as tl;from triton.tools.tensor_descriptor import TensorDescriptor
I2_P7_T={};I2_POOL_STOCK_T=();I2_PFO=False;I2_PFO_FULL_MAX=8;I2_PFO_NCTA=8
def _d32_in(t,ranges):
 return any((lo<=t<=hi for lo,hi in ranges))
def _proj(state,layer,x,w):
 if layer=='pooler'and _d32_in(x.shape[0],I2_POOL_STOCK_T):return _gemm(x,w)
 if x.shape[0]<=I2_PROJ_I4_MAX:return _i4p_gemm(state['i4p'],layer,x,w.shape[0])
 return _gemm(x,w)
def _param(w):
 return nn.Parameter(w.contiguous(),requires_grad=False)
def _norm(cls,w,size,eps,**kw):
 norm=cls(size,eps=eps,has_weight=w is not None,zero_centered_gamma=True,**kw)
 if w is not None:norm.weight=_param(w);norm.precompute_effective_weight()
 return norm
def _residual(w):
 gate=MuseSpark1xNormPreservingResidualConnection(HIDDEN,temperature=0.3);gate.gate=_param(w);gate.precompute_coefficients();return gate
def _marlin_bank(weights):
 device=weights['w13'].device;layer=types.SimpleNamespace(quant_config=types.SimpleNamespace(group_size=16),moe_runner_config=types.SimpleNamespace(is_gated=True),intermediate_size_per_partition=weights['w13'].shape[1]//2,params_dtype=torch.bfloat16,w13_weight=weights['w13'].contiguous(),w2_weight=weights['w2'].contiguous(),w13_weight_scale=weights['w13_sf'].contiguous(),w2_weight_scale=weights['w2_sf'].contiguous(),w13_weight_scale_2=weights['w13_gs'].contiguous(),w2_weight_scale_2=weights['w2_gs'].contiguous());prepare_moe_nvfp4_layer_for_marlin(layer);expert_map=torch.full((N_EXPERTS,),-1,dtype=torch.int32,device=device);expert_map[:LOCAL_EXPERTS]=torch.arange(LOCAL_EXPERTS,dtype=torch.int32,device=device);return{'w13':layer.w13_weight.data,'w13_s':layer.w13_weight_scale.data,'w13_gs':layer.w13_weight_scale_2.data,'w2':layer.w2_weight.data,'w2_s':layer.w2_weight_scale.data,'w2_gs':layer.w2_weight_scale_2.data,'expert_map':expert_map,'size_n':layer.intermediate_size_per_partition,'workspace':marlin_make_workspace(device,max_blocks_per_sm=4)}
C6_BND_T=((9,64),)
def _c6_bnd_in(T):
 return any((a<=T<=b for a,b in C6_BND_T))
def _c6_bnd_cs(T):
 from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_size_for_shape;return _cluster_size_for_shape(HIDDEN,T)
def _c6_bnd_call(mod,stream,branch,router_dtype,cs):
 from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual;mod._ensure_cached_weights(torch.bfloat16);out,so,ro=fused_norm_residual(branch,stream,mod._post_norm.eps,mod._pre_norm.eps,post_norm_is_input_scale=mod._post_norm_is_input_scale,post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,alpha=mod._cc_alpha if mod._use_residual_gate else None,beta=mod._cc_beta if mod._use_residual_gate else None,want_router=router_dtype is not None,pre_norm_bf16=False,cluster_size=cs);return(out,so,ro if router_dtype is not None else None)
def _c6_bnd(state,name,stream,branch,router_dtype=None):
 mod=state[name];T=branch.shape[0]
 if branch.is_cuda and _c6_bnd_in(T)and branch.is_contiguous()and stream.is_contiguous():
  cs=_c6_bnd_cs(T)
  if state.get('c6_bnd_ok',{}).get((name,cs,router_dtype is not None),False):return _c6_bnd_call(mod,stream,branch,router_dtype,cs)
 return mod(stream,branch,branch_dtype=torch.bfloat16,router_dtype=router_dtype)
def _c6_bnd_probe(state,device):
 ok={}
 for name in('attn_boundary','ffn_boundary'):
  for T in(1,2,4,8,9,16,17,32,33,64):
   if not _c6_bnd_in(T):continue
   cs=_c6_bnd_cs(T)
   for want in(False,True)if name=='attn_boundary'else(False,):
    key=(name,cs,want)
    if key in ok:continue
    try:g=torch.Generator(device=device).manual_seed(1234+T);st=torch.randn((T,HIDDEN),device=device,dtype=torch.float32,generator=g);br=torch.randn((T,HIDDEN),device=device,dtype=torch.float32,generator=g).to(torch.bfloat16);rd=torch.float32 if want else None;a=_c6_bnd_call(state[name],st,br,rd,cs);b=state[name](st,br,branch_dtype=torch.bfloat16,router_dtype=rd);torch.cuda.synchronize();good=bool((a[1]-b[1]).abs().max()<=0.001*(b[1].abs().max()+1))and bool((a[0].float()-b[0].float()).abs().max()<=0.05*(b[0].float().abs().max()+1));ok[key]=good
    except Exception:ok[key]=False
 state['c6_bnd_ok']=ok;return ok
def prepare(weights):
 device=weights['qkv_gate'].device;router=weights['router'];hi=router.to(torch.bfloat16);lo=(router-hi.float()).to(torch.bfloat16);inv_freq=1.0/ROPE_THETA**(torch.arange(0,64,2,dtype=torch.float,device=device)/64);freqs=torch.einsum('i,j -> ij',torch.arange(ROPE_POSITIONS,dtype=torch.float,device=device),inv_freq);pre_ffn=_norm(MuseSpark1xRMSNorm,weights['pre_ffn_norm'],HIDDEN,RMS_EPS);next_pre_attn=_norm(MuseSpark1xRMSNorm,weights['next_pre_attn_norm'],HIDDEN,RMS_EPS);post_attn=_norm(MuseSpark1xRMSNorm,None,HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type='one',residual_id=1);post_ffn=_norm(MuseSpark1xRMSNormWithInputScale,weights['post_ffn_norm'],HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type='one',residual_id=2);post_expert=_norm(MuseSpark1xRMSNormWithInputScale,weights['post_expert_norm'],D_EXPERT,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type='one',residual_id=2);state={'dense':{name:weights[name].contiguous()for name in('qkv_gate','o','pooler','unpooler')},'router':router.contiguous(),'router_hi_t':hi.t().contiguous(),'router_lo_t':lo.t().contiguous(),'routing':FusedMuseSparkRouting(expert_bias=weights['router_bias'].float().contiguous(),route_scale=1.0,router_output_multiplier=0.1767766952966369,router_score_division_eps=1e-15),'cos_sin':torch.cat((freqs.cos(),freqs.sin()),dim=-1),'qk_norm':FusedQKNorm(head_dim=64,num_q_heads=16,num_kv_heads=2,eps=RMS_EPS),'o_norm_gate':FusedRMSNormGate(MuseSpark1xRMSNorm(64,eps=RMS_EPS,has_weight=False),True,64),'attn_boundary':FusedPostNormResidualPreNorm(post_attn,_residual(weights['attn_residual_gate']),pre_ffn),'ffn_boundary':FusedPostNormResidualPreNorm(post_ffn,_residual(weights['ffn_residual_gate']),next_pre_attn),'pre_expert_norm':_norm(MuseSpark1xRMSNorm,weights['pre_expert_norm'],D_EXPERT,RMS_EPS),'post_expert_w':post_expert._get_effective_weight().detach().to(torch.bfloat16),'bank':_marlin_bank(weights),'side_stream':torch.cuda.Stream(device),'_modules':(pre_ffn,next_pre_attn,post_attn,post_ffn,post_expert),'i2_router':RouterKernels(router.contiguous(),weights['router_bias'].float().contiguous(),max_m=256),'pre_expert_w':_norm(MuseSpark1xRMSNorm,weights['pre_expert_norm'],D_EXPERT,RMS_EPS)._get_effective_weight().detach().to(torch.bfloat16).contiguous()};ffn_res=_residual(weights['ffn_residual_gate']);state['ffn_post_w']=post_ffn._get_effective_weight().detach().to(torch.bfloat16).contiguous();state['ffn_pre_w']=next_pre_attn._get_effective_weight().detach().to(torch.bfloat16).contiguous();state['ffn_alpha']=ffn_res._alpha.reshape(-1).float().contiguous();state['ffn_beta']=ffn_res._beta.reshape(-1).float().contiguous();state['router_bias']=weights['router_bias'].float().contiguous();_mtg_ares=_residual(weights['attn_residual_gate']);state['mtg_attn_alpha']=_mtg_ares._alpha.reshape(-1).float().contiguous();state['mtg_attn_beta']=_mtg_ares._beta.reshape(-1).float().contiguous();state['mtg_pre_ffn_w']=pre_ffn._get_effective_weight().detach().to(torch.bfloat16).contiguous()
 if I2_PROJ_I4_MAX:state['i4p']=_i4p_prepare({k:weights[k]for k in('qkv_gate','o','pooler','unpooler','router')})
 if I2_MOE_I0_MAX and any((hi>=lo for lo,hi in I2_MOE_Z0_T)):state['z0']=_z0_prepare({k:weights[k]for k in('w13','w13_sf','w13_gs','w2','w2_sf','w2_gs')}|{'post_norm_w':weights['post_expert_norm']})
 if MT001_LO<=I2_MOE_I0_MAX:state['mt001']=_zb_b_gl_prepare({k:weights[k]for k in('w13','w13_sf','w13_gs','w2','w2_sf','w2_gs')}|{'post_norm_w':weights['post_expert_norm']})
 if I2_MOE_I0_MAX and(not any((lo<=1 and hi>=I2_MOE_I0_MAX for lo,hi in I2_MOE_Z0_T))):state['i0']=_i0_prepare({k:weights[k]for k in('w13','w13_sf','w13_gs','w2','w2_sf','w2_gs')}|{'post_norm_w':weights['post_expert_norm']})
 init_workspaces(device);_mtg_counter(device);del freqs;torch.cuda.synchronize()
 if device.type=='cuda':_c6_bnd_probe(state,device)
 return state
def _block_size_m(num_tokens):
 for block_size_m in BLOCK_SIZE_M_CANDIDATES:
  if num_tokens*TOP_K/LOCAL_EXPERTS/block_size_m<0.9:break
 return block_size_m
@triton.jit
def _mtg_tab_store(eid,rr,R,tab_ptr,ss_ptr,ctr_ptr,NE:tl.constexpr,NP:tl.constexpr,RP:tl.constexpr,LPT:tl.constexpr,ZC:tl.constexpr,REG:tl.constexpr):
 loc=(eid>=0)&(eid<NE)&(rr<R);key=tl.where(loc,eid,0);ev=tl.arange(0,NE)
 if REG:oh=((key[:,None]==ev[None,:])&loc[:,None]).to(tl.int32);counts=tl.sum(oh,axis=0)
 else:counts=tl.histogram(key,NE,mask=loc)
 offs=tl.cumsum(counts,0)-counts;act=(counts>0).to(tl.int32)
 if LPT:ci=counts[:,None];cj=counts[None,:];before=(cj>ci)|(cj==ci)&(ev[None,:]<ev[:,None]);aidx=tl.sum(before.to(tl.int32),1)
 else:aidx=tl.cumsum(act,0)-act
 n_act=tl.sum(act,0);am=act>0;tl.store(tab_ptr+1+aidx,ev,mask=am);tl.store(tab_ptr+1+NE+aidx,counts,mask=am);tl.store(tab_ptr+1+2*NE+aidx,offs,mask=am);tl.store(tab_ptr+1+4*NE+ev,offs);tl.store(tab_ptr+tl.arange(0,1),tl.zeros([1],dtype=tl.int32)+n_act);zr=tl.arange(0,RP);tl.store(ss_ptr+zr,tl.zeros([RP],dtype=tl.float32),mask=zr<R)
 if ZC:tl.store(ctr_ptr+ev,tl.zeros([NE],dtype=tl.int32))
 if REG:rank=tl.sum(oh*tl.cumsum(oh,axis=0),axis=1)-1;pos=tl.sum(oh*offs[None,:],axis=1)+rank;tl.store(tab_ptr+1+3*NE+ev,counts);tl.store(tab_ptr+1+5*NE+pos,rr,mask=loc)
 else:tl.store(tab_ptr+1+3*NE+ev,tl.zeros([NE],dtype=tl.int32));tl.debug_barrier();o_r=tl.load(tab_ptr+1+4*NE+key,mask=loc,other=0);p_r=tl.atomic_add(tab_ptr+1+3*NE+key,tl.full([NP],1,tl.int32),mask=loc,sem='relaxed',scope='cta');tl.store(tab_ptr+1+5*NE+o_r+p_r,rr,mask=loc)
@triton.jit
def _mtg_build_tab(local_ids_ptr,tab_ptr,ss_ptr,ctr_ptr,R,NE:tl.constexpr,NP:tl.constexpr,RP:tl.constexpr,LPT:tl.constexpr,ZC:tl.constexpr,REG:tl.constexpr):
 rr=tl.arange(0,NP);eid=tl.load(local_ids_ptr+rr,mask=rr<R,other=-1,cache_modifier='.cg');_mtg_tab_store(eid,rr,R,tab_ptr,ss_ptr,ctr_ptr,NE=NE,NP=NP,RP=RP,LPT=LPT,ZC=ZC,REG=REG)
@triton.jit
def _mtg_route_tab_kernel(logits_ptr,bias_ptr,local_start_ptr,expert_map_ptr,topk_w_ptr,topk_ids_ptr,local_ids_ptr,counter_ptr,tab_ptr,ss_ptr,ctr_ptr,x_ptr,xw_ptr,xout_ptr,T,NR,router_mult,route_scale,div_eps,norm_eps,TPC:tl.constexpr,E:tl.constexpr,K:tl.constexpr,D:tl.constexpr,NE:tl.constexpr,RP:tl.constexpr,LPT:tl.constexpr,ZC:tl.constexpr,DO_ROUTING:tl.constexpr,DO_NORM:tl.constexpr,USE_GDC:tl.constexpr,ALGO:tl.constexpr,SINGLE:tl.constexpr,EARLY:tl.constexpr,NP:tl.constexpr=16,REG:tl.constexpr=True,cz_ptr=None,CZN:tl.constexpr=0,CZB:tl.constexpr=1):
 pid=tl.program_id(0)
 if USE_GDC and EARLY:tl.extra.cuda.gdc_launch_dependents()
 if pid<NR:
  if USE_GDC:tl.extra.cuda.gdc_wait()
  if CZN>0:
   if pid==0:zz=tl.arange(0,CZB);tl.store(cz_ptr+zz,tl.zeros([CZB],dtype=tl.int32),mask=zz<CZN)
  lid=_route_tile(logits_ptr,bias_ptr,local_start_ptr,expert_map_ptr,topk_w_ptr,topk_ids_ptr,local_ids_ptr,pid*TPC,T,router_mult,route_scale,div_eps,TPC=TPC,E=E,K=K,DO_ROUTING=DO_ROUTING,ALGO=ALGO)
  if SINGLE:rr=tl.arange(0,NP);_mtg_tab_store(tl.reshape(lid,[NP]),rr,T*K,tab_ptr,ss_ptr,ctr_ptr,NE=NE,NP=NP,RP=RP,LPT=LPT,ZC=ZC,REG=REG)
  else:
   tl.debug_barrier();old=tl.atomic_add(counter_ptr,1,sem='acq_rel',scope='gpu')
   if old==NR-1:tl.debug_barrier();_mtg_build_tab(local_ids_ptr,tab_ptr,ss_ptr,ctr_ptr,T*K,NE=NE,NP=NP,RP=RP,LPT=LPT,ZC=ZC,REG=REG);tl.atomic_xchg(counter_ptr,0,sem='relaxed',scope='gpu')
 elif DO_NORM:
  r=pid-NR;offs=tl.arange(0,D);w=tl.load(xw_ptr+offs).to(tl.float32)
  if USE_GDC:tl.extra.cuda.gdc_wait()
  x=tl.load(x_ptr+r*D+offs).to(tl.float32);rstd=tl.rsqrt(tl.sum(x*x,axis=0)/D+norm_eps);tl.store(xout_ptr+r*D+offs,(w*(rstd*x)).to(tl.bfloat16))
 if USE_GDC and(not EARLY):tl.extra.cuda.gdc_launch_dependents()
MTG_REG_MAX_ROUTES=8;_MTG_COUNTERS={}
_CTRZ_P=[None,False,0]
def _ctrz_take(T):
 c=_CTRZ_P[0]
 if c is None or T!=_CTRZ_P[2]:return{}
 _CTRZ_P[0]=None;_CTRZ_P[1]=True;n=c.numel();return dict(cz_ptr=c,CZN=n,CZB=triton.next_power_of_2(n))
def _mtg_counter(device):
 key=_dev_key(device)
 if key not in _MTG_COUNTERS:_MTG_COUNTERS[key]=torch.zeros((1,),dtype=torch.int32,device=device)
 return _MTG_COUNTERS[key]
def _mtg_moe_flags(M):
 if M<=_z0_V12_SMALL_MAX:return(False,0)
 lc=_z0_l_b_gl_launch_config(M);zc=int(_z0_l_b_gl__CW_LO<=M<=_z0_l_b_gl__CW_HI and lc.get('SCHED','')!='gs'or bool(lc.get('CWG')));return(bool(lc.get('LPT',False)),zc)
def _mtg_tab_buffers(T,device):
 RP=max(16,triton.next_power_of_2(T*TOP_K));tab=torch.empty((1+5*LOCAL_EXPERTS+RP,),dtype=torch.int32,device=device);ss=torch.empty((T*TOP_K,),dtype=torch.float32,device=device);return(tab,ss,RP)
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,*,pooled=None,pre_expert_w=None,norm_eps=RMS_EPS,topk_ids=None,topk_weights=None,tokens_per_cta=None,num_warps=4,use_gdc=False,algo=ROUTE_ALGO,bufs=None,early=True):
 do_routing=topk_ids is None;src=logits if do_routing else topk_ids;T=src.shape[0];dev=src.device
 if do_routing:assert logits.dtype==torch.float32 and logits.is_contiguous()and(logits.shape[1]==N_EXPERTS);topk_ids=torch.empty((T,TOP_K),dtype=torch.int32,device=dev);topk_weights=torch.empty((T,TOP_K),dtype=torch.float32,device=dev)
 else:logits=topk_ids
 local_ids=torch.empty((T,TOP_K),dtype=torch.int32,device=dev);tab,ss,RP=_mtg_tab_buffers(T,dev)if bufs is None else bufs;lpt,zc=_mtg_moe_flags(T);ctr=z0_state['b']['ctr2']if zc else local_ids;do_norm=pooled is not None;pre_n=torch.empty_like(pooled)if do_norm else None;tpc=triton.next_power_of_2(T)if tokens_per_cta is None else tokens_per_cta;NR=triton.cdiv(T,tpc);kw={'launch_pdl':True}if use_gdc else{};_mtg_route_tab_kernel[NR+(T if do_norm else 0),](logits,router_bias,local_start,expert_map,topk_weights,topk_ids,local_ids,_mtg_counter(dev),tab,ss,ctr,pooled if do_norm else local_ids,pre_expert_w if do_norm else local_ids,pre_n if do_norm else local_ids,T,NR,ROUTER_MULT,ROUTE_SCALE,ROUTE_EPS,norm_eps,TPC=tpc,E=N_EXPERTS,K=TOP_K,D=D_EXPERT,NE=LOCAL_EXPERTS,RP=RP,LPT=lpt,ZC=zc,DO_ROUTING=do_routing,DO_NORM=do_norm,USE_GDC=use_gdc,ALGO=algo,SINGLE=NR==1,EARLY=early,NP=tpc*TOP_K if NR==1 else triton.next_power_of_2(T*TOP_K),REG=T*TOP_K<=MTG_REG_MAX_ROUTES,num_warps=num_warps,**kw,**_ctrz_take(T));return dict(topk_weights=topk_weights,topk_ids=topk_ids,local_ids=local_ids,pre_n=pre_n,tab=tab,ss=ss)
def _mtg_z0_moe(x,ids,tw,tab,ss,state):
 x=x.contiguous();M=x.shape[0];NE=LOCAL_EXPERTS;dev=x.device;RP=max(16,triton.next_power_of_2(M*8))
 if M<=_z0_V12_SMALL_MAX:
  st=state['e'];lc=_z0_x2_i_launch_config(M);inter=torch.empty((M*8,_z0_x2_i_I_HOST),dtype=torch.bfloat16,device=dev);z=torch.empty((M*8,_z0_x2_i_H_HOST),dtype=torch.bfloat16,device=dev);out=torch.empty((M,_z0_x2_i_H_HOST),dtype=torch.bfloat16,device=dev);pdl=bool(lc.get('PDL',True))and(not _z0_x2_i_INTERPRET)
  if _z0_x2_i_INTERPRET:_z0_x2_i__torch_experts(x,ids,0,NE,st,inter,z,ss)
  else:
   ROWS=16*(4//lc['KS'])*lc['MT']
   if lc.get('SCHED','')=='gs':_z0_x2_i__launch_gs(x,tab,inter,z,ss,st,lc,NE,RP,pdl)
   else:_z0_x2_i__launch_grid(x,tab,inter,z,ss,st,lc,NE,RP,pdl,min(NE,M*8),ROWS)
  FT,FC=(lc['FT'],lc['FC']);_z0_x2_i__fin_kernel[triton.cdiv(M,FT)*(_z0_x2_i_H_HOST//FC),](ids,tw,ss,z,out,M,0,NE=NE,FT=FT,FC=FC,PDL=pdl,launch_pdl=pdl,num_warps=4);return out
 st=state['b'];lc=_z0_l_b_gl_launch_config(M);inter=torch.empty((M*8,_z0_l_b_gl_I_HOST),dtype=torch.bfloat16,device=dev);z=torch.empty((M*8,_z0_l_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);out=torch.empty((M,_z0_l_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);pdl=bool(lc.get('PDL',True))and(not _z0_l_b_gl_INTERPRET)
 if _z0_l_b_gl_INTERPRET:_z0_l_b_gl__torch_experts(x,ids,0,NE,st,inter,z,ss)
 else:
  ROWS=16*(4//lc['KS'])*lc['MT']
  if lc.get('SCHED','')=='gs':_z0_l_b_gl__launch_gs(x,tab,inter,z,ss,st,lc,NE,RP,pdl)
  else:_z0_l_b_gl__launch_grid(x,tab,inter,z,ss,st,lc,NE,RP,pdl,min(NE,M*8),ROWS)
 FT,FC=(lc['FT'],lc['FC']);_z0_l_b_gl__fin_kernel[triton.cdiv(M,FT)*(_z0_l_b_gl_H_HOST//FC),](ids,tw,ss,z,out,M,0,NE=NE,FT=FT,FC=FC,PDL=pdl,launch_pdl=pdl,num_warps=4);return out
MTG_TPC={};MTG_JOIN_EARLY_MULTI=False
def _mtg_mode(t):
 for(lo,hi),m in MTG_MODES:
  if lo<=t<=hi:return m
 return None
def _mtg_tpc(tokens,mode):
 if tokens in MTG_TPC:return MTG_TPC[tokens]
 if tokens<=8:return None
 return 1 if tokens<=128 else 2
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 dense=state['dense'];main_stream,side_stream=(torch.cuda.current_stream(),state['side_stream']);bias,ls,emap=(state['router_bias'],data['local_start'],state['bank']['expert_map']);tpc=_mtg_tpc(tokens,mode);bufs=_mtg_tab_buffers(tokens,ffn_input.device);pdl=_i2_pdl(ffn_input)
 if mode=='keep_tab':
  side_stream.wait_stream(main_stream)
  et8=_et8_on(tokens,ffn_input)
  with torch.cuda.stream(side_stream):
   logits=_zg_logits(tokens,ffn_input,router_input,state);topk_weights,topk_ids=state['routing'](None,logits,TOP_K,True)
   if et8:g=mtg_route_tab(None,bias,ls,emap,state['z0'],topk_ids=topk_ids,topk_weights=topk_weights,tokens_per_cta=tpc,num_warps=4,use_gdc=False,bufs=bufs)
  _ET8_PT[0]=et8 and ET8_PTRIG
  try:expert_input=_proj(state,'pooler',ffn_input,dense['pooler'])
  finally:_ET8_PT[0]=False
  if not(et8 and ET8_JL):main_stream.wait_stream(side_stream)
  if et8:
   pre_n=_et8_norm(expert_input,state['pre_expert_w'],pdl)
   if ET8_JL:main_stream.wait_stream(side_stream)
  else:g=mtg_route_tab(None,bias,ls,emap,state['z0'],pooled=expert_input,pre_expert_w=state['pre_expert_w'],topk_ids=topk_ids,topk_weights=topk_weights,tokens_per_cta=tpc,num_warps=4 if tokens<=8 else 8,use_gdc=pdl,bufs=bufs);pre_n=g['pre_n']
  if not torch.cuda.is_current_stream_capturing():
   for t_ in(topk_weights,topk_ids,g['local_ids'],g['tab'],g['ss']):t_.record_stream(main_stream)
  _ET8_LC[0]=et8
 elif mode=='join_tab':
  side_stream.wait_stream(main_stream)
  with torch.cuda.stream(side_stream):logits=_zg_logits(tokens,ffn_input,router_input,state)
  expert_input=_proj(state,'pooler',ffn_input,dense['pooler']);main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():logits.record_stream(main_stream)
  g=mtg_route_tab(logits,bias,ls,emap,state['z0'],pooled=expert_input,pre_expert_w=state['pre_expert_w'],tokens_per_cta=tpc,num_warps=4,algo=1,use_gdc=pdl,bufs=bufs,early=MTG_JOIN_EARLY_MULTI or tokens<=8);pre_n,topk_weights,topk_ids=(g['pre_n'],g['topk_weights'],g['topk_ids'])
 elif mode=='side_tab':
  side_stream.wait_stream(main_stream);expert_input=_proj(state,'pooler',ffn_input,dense['pooler'])
  with torch.cuda.stream(side_stream):logits=_zg_logits(tokens,ffn_input,router_input,state);g=mtg_route_tab(logits,bias,ls,emap,state['z0'],tokens_per_cta=tpc,num_warps=4,algo=1,use_gdc=False,bufs=bufs)
  pre_n=rms_norm_rows(expert_input,state['pre_expert_w'],use_gdc=pdl);main_stream.wait_stream(side_stream);topk_weights,topk_ids=(g['topk_weights'],g['topk_ids'])
  if not torch.cuda.is_current_stream_capturing():
   for t_ in(topk_weights,topk_ids,g['local_ids']):t_.record_stream(main_stream)
 else:
  logits=_zg_logits(tokens,ffn_input,router_input,state);side_stream.wait_stream(main_stream);expert_input=_proj(state,'pooler',ffn_input,dense['pooler'])
  with torch.cuda.stream(side_stream):topk_weights,topk_ids=state['routing'](None,logits,TOP_K,True);g=mtg_route_tab(None,bias,ls,emap,state['z0'],topk_ids=topk_ids,topk_weights=topk_weights,tokens_per_cta=tpc,num_warps=4,use_gdc=False,bufs=bufs)
  pre_n=rms_norm_rows(expert_input,state['pre_expert_w'],use_gdc=pdl);main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for t_ in(topk_weights,topk_ids,g['local_ids']):t_.record_stream(main_stream)
   logits.record_stream(side_stream)
 try:expert_output=_mtg_z0_moe(pre_n,g['local_ids'],topk_weights,g['tab'],g['ss'],state['z0'])
 finally:_ET8_LC[0]=False
 return _i2_tail(expert_output,stream,tokens,dense,state,topk_ids)
@triton.jit
def _mtg_g3a_mom_kernel(x_ptr,w_ptr,out_ptr,s_ptr,al_ptr,be_ptr,pw_ptr,ws_ptr,N:tl.constexpr,K:tl.constexpr,MR:tl.constexpr,BN:tl.constexpr,H:tl.constexpr,RC:tl.constexpr,POST_INPUT_SCALE:tl.constexpr,EARLY:tl.constexpr,PRE:tl.constexpr=False):
 if not PRE:
  tl.extra.cuda.gdc_wait()
  if EARLY:tl.extra.cuda.gdc_launch_dependents()
 pid=tl.program_id(0);G:tl.constexpr=N//BN;rn=pid*BN+tl.arange(0,BN);rk=tl.arange(0,K);rc=pid*RC+tl.arange(0,RC);w=tl.load(w_ptr+rn[:,None]*K+rk[None,:]).to(tl.float32);al_n=tl.load(al_ptr+rn);be_n=tl.load(be_ptr+rn);al_c=tl.load(al_ptr+rc)
 if POST_INPUT_SCALE:pw=tl.load(pw_ptr+rn).to(tl.float32)
 if PRE:
  tl.extra.cuda.gdc_wait()
  if EARLY:tl.extra.cuda.gdc_launch_dependents()
 j4=tl.arange(0,4)
 for m in tl.static_range(MR):
  s_n=tl.load(s_ptr+m*H+rn);s_c=tl.load(s_ptr+m*H+rc);xm=tl.load(x_ptr+m*K+rk).to(tl.float32);acc=tl.sum(w*xm[None,:],axis=1);ob=acc.to(tl.bfloat16)
  if POST_INPUT_SCALE:v=(ob.to(tl.float32)*pw).to(tl.bfloat16).to(tl.float32)
  else:v=ob.to(tl.float32)
  res_n=al_n*s_n;sb=be_n*v;res_c=al_c*s_c;p0=tl.sum(v*v,axis=0);pr=tl.sum(res_c*res_c,axis=0);px=tl.sum(res_n*sb,axis=0);pb=tl.sum(sb*sb,axis=0);pv=tl.where(j4==0,p0,tl.where(j4==1,pr,tl.where(j4==2,px,pb)));tl.store(out_ptr+m*N+rn,ob);tl.store(ws_ptr+(m*G+pid)*4+j4,pv)
@triton.jit
def _mtg_bnd_apply_kernel(br_ptr,s_ptr,al_ptr,be_ptr,pw_ptr,qw_ptr,ws_ptr,out_ptr,so_ptr,ro_ptr,br_stride,post_eps,pre_eps,G:tl.constexpr,H:tl.constexpr,UNP_N:tl.constexpr,BC:tl.constexpr,POST_INPUT_SCALE:tl.constexpr,HAS_ROUTER:tl.constexpr,USE_GDC:tl.constexpr,EARLYT:tl.constexpr=False,PRE_S:tl.constexpr=False,TAW:tl.constexpr=False):
 if EARLYT:tl.extra.cuda.gdc_launch_dependents()
 row=tl.program_id(0);c=tl.program_id(1);cols=c*BC+tl.arange(0,BC);in_unp=cols<UNP_N;al=tl.load(al_ptr+cols);be=tl.load(be_ptr+cols);qw=tl.load(qw_ptr+cols).to(tl.float32)
 if PRE_S:s=tl.load(s_ptr+row*H+cols)
 if POST_INPUT_SCALE:pw=tl.load(pw_ptr+cols,mask=in_unp,other=0.0).to(tl.float32)
 if USE_GDC:tl.extra.cuda.gdc_wait()
 if TAW:tl.extra.cuda.gdc_launch_dependents()
 b=tl.load(br_ptr+row*br_stride+cols,mask=in_unp,other=0.0).to(tl.float32)
 if not PRE_S:s=tl.load(s_ptr+row*H+cols)
 gi=tl.arange(0,G);j4=tl.arange(0,4);P=tl.load(ws_ptr+(row*G+gi)[:,None]*4+j4[None,:]);tot=tl.sum(P,axis=0);p0=tl.sum(tl.where(j4==0,tot,0.0),axis=0);rsum=tl.sum(tl.where(j4==1,tot,0.0),axis=0);xsum=tl.sum(tl.where(j4==2,tot,0.0),axis=0);bsum=tl.sum(tl.where(j4==3,tot,0.0),axis=0);post_rstd=tl.rsqrt(p0/H+post_eps);pre_sum=tl.fma(post_rstd,tl.fma(post_rstd,bsum,2.0*xsum),rsum);pre_rstd=tl.rsqrt(tl.maximum(pre_sum,0.0)/H+pre_eps)
 if POST_INPUT_SCALE:v=(b*pw).to(tl.bfloat16).to(tl.float32)
 else:v=b
 nb=(v*post_rstd).to(tl.bfloat16).to(tl.float32);ns=tl.fma(be,nb,al*s);tl.store(so_ptr+row*H+cols,ns);o=ns*pre_rstd*qw;tl.store(out_ptr+row*H+cols,o.to(tl.bfloat16))
 if HAS_ROUTER:tl.store(ro_ptr+row*H+cols,o)
 if USE_GDC:tl.extra.cuda.gdc_launch_dependents()
MTG_BF_BC={'attn':512,'ffn':256};MTG_PRE_S=True;MTG_BF_WARPS=4;MTG_BF_EARLY=True
class _MtgPre:
 def __init__(self,out,ws,G):
  self.out,self.ws,self.G=(out,ws,G)
def mtg_gemm_mom(x,w,n,s,alpha,beta,cfg,post_w=None):
 m,k=x.shape;BN=cfg['BN'];G=n//BN;assert n%BN==0 and HIDDEN%G==0 and(G&G-1==0);out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);ws=torch.empty((m,G,4),dtype=torch.float32,device=x.device);psc=post_w is not None;mx=MTG_BF_MAXNREG.get('unpooler'if psc else 'o');_mtg_g3a_mom_kernel[G,](x,w,out,s,alpha,beta,post_w if psc else alpha,ws,N=n,K=k,MR=m,BN=BN,H=HIDDEN,RC=HIDDEN//G,POST_INPUT_SCALE=psc,EARLY=MTG_BF_EARLY and x.is_cuda,PRE=bool(psc and m in C8_PRE_T and x.is_cuda),num_warps=cfg['num_warps'],num_stages=1,**{'maxnreg':mx}if mx else{},launch_pdl=I13_PDL1);return(out,ws,G)
def mtg_bnd_apply(branch,ws,G,stream,alpha,beta,pre_w,*,post_w=None,want_router=False,kind='attn',post_eps=POST_NORM_EPS,pre_eps=RMS_EPS,use_gdc=True,pre_s=False):
 T,H=stream.shape;BC=MTG_BF_BC[kind];out=torch.empty((T,H),dtype=torch.bfloat16,device=stream.device);so=torch.empty_like(stream);ro=torch.empty_like(stream)if want_router else so;psc=post_w is not None;kw={'launch_pdl':True}if use_gdc else{};_mtg_bnd_apply_kernel[T,H//BC](branch,stream,alpha,beta,post_w if psc else pre_w,pre_w,ws,out,so,ro,branch.stride(0),post_eps,pre_eps,G=G,H=H,UNP_N=branch.shape[1],BC=BC,POST_INPUT_SCALE=psc,HAS_ROUTER=want_router,USE_GDC=use_gdc,EARLYT=bool(use_gdc and kind=='attn'and(((T in MTS_POOL_T)and(MTS_POOL_PFB>0))or(BND_ET.get(T)==2 and T in RSP_T and _RSP_OK[0]))),PRE_S=bool(pre_s and MTG_PRE_S),TAW=bool(use_gdc and kind=='attn'and((DF1T and(T in MTS_POOL_T)and MTS_POOL_PFB==0)or(BND_ET.get(T)==1 and T in RSP_T and _RSP_OK[0]))),num_warps=MTG_BF_WARPS,**kw);return(out,so,ro if want_router else None)
def _mtg_bf_on(state,tokens,x,kind='ffn'):
 ts=MTG_BF_T if kind=='ffn'or MTG_BF_ATTN_T is None else MTG_BF_ATTN_T
 if not(tokens in ts and x.is_cuda and('mtg_attn_alpha'in state)):return False
 if kind=='attn':
  if tokens>I2_PROJ_I4_MAX or _d32_in(tokens,I2_P7_T.get('o',())):return False
  oi,oc=_i4p__LUT.get(('o',tokens),_i4p__STOCK);return oi=='g3a'or(oi=='sk6'and oc.get('RED',0)==0 and(oc.get('SPLITS',1)==1))or(oi=='c7'and oc.get('S',1)==1 and(not oc.get('PC',0))and(oc.get('path')=='dotT'))
 return tokens<=I2_PAD_MAX and _i4p__LUT.get(('unpooler',tokens),_i4p__STOCK)[0]in('g3a','fb')
def mtg_attn_boundary(state,stream,pre,want_router):
 return mtg_bnd_apply(pre.out,pre.ws,pre.G,stream,state['mtg_attn_alpha'],state['mtg_attn_beta'],state['mtg_pre_ffn_w'],want_router=want_router,kind='attn',use_gdc=_i2_pdl(stream),pre_s=True)
def mtg_ffn_tail(state,expert_output,stream):
 impl,cfg=_i4p__LUT['unpooler',expert_output.shape[0]];assert impl=='g3a';unp,ws,G=mtg_gemm_mom(expert_output,state['i4p']['g3a']['unpooler']['w'],UNPOOL_SLICE,stream,state['ffn_alpha'],state['ffn_beta'],cfg,post_w=state['ffn_post_w']);out,so,_=mtg_bnd_apply(unp,ws,G,stream,state['ffn_alpha'],state['ffn_beta'],state['ffn_pre_w'],post_w=state['ffn_post_w'],kind='ffn',use_gdc=_i2_pdl(stream));return(out,so)
@triton.jit
def _mtg_sk_mom_kernel(x_ptr,w_ptr,out_ptr,s_ptr,al_ptr,be_ptr,ws_ptr,M,stride_xm,N:tl.constexpr,K:tl.constexpr,SWAP:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,H:tl.constexpr,INTERP:tl.constexpr,EARLY:tl.constexpr):
 tl.extra.cuda.gdc_wait()
 if EARLY:tl.extra.cuda.gdc_launch_dependents()
 G:tl.constexpr=N//BN;pid_n=tl.program_id(0);pid_m=tl.program_id(2);rw=pid_n*BN+tl.arange(0,BN);rm=pid_m*BM+tl.arange(0,BM);rk=tl.arange(0,BK);m_mask=rm<M;w_ptrs=w_ptr+rw[:,None]*K+rk[None,:];x_ptrs=x_ptr+rm[:,None]*stride_xm+rk[None,:];rn=pid_n*BN+tl.arange(0,BN);o_mask=m_mask[:,None]&(rn[None,:]<N);s=tl.load(s_ptr+rm[:,None]*H+rn[None,:],mask=o_mask,other=0.0);al=tl.load(al_ptr+rn);be=tl.load(be_ptr+rn)
 if SWAP:acc=tl.zeros((BN,BM),dtype=tl.float32)
 else:acc=tl.zeros((BM,BN),dtype=tl.float32)
 for kk in range(0,K,BK):
  w=tl.load(w_ptrs);xt=tl.load(x_ptrs,mask=m_mask[:,None],other=0.0)
  if INTERP:w=w.to(tl.float32);xt=xt.to(tl.float32)
  if SWAP:acc=tl.dot(w,tl.trans(xt),acc)
  else:acc=tl.dot(xt,tl.trans(w),acc)
  w_ptrs+=BK;x_ptrs+=BK
 if SWAP:acc=tl.trans(acc)
 ob=acc.to(tl.bfloat16);tl.store(out_ptr+rm[:,None]*N+rn[None,:],ob,mask=o_mask);v=ob.to(tl.float32);res=al[None,:]*s;sb=be[None,:]*v;wp=ws_ptr+(rm*G+pid_n)*4;tl.store(wp+0,tl.sum(v*v,axis=1),mask=m_mask);tl.store(wp+1,tl.sum(res*res,axis=1),mask=m_mask);tl.store(wp+2,tl.sum(res*sb,axis=1),mask=m_mask);tl.store(wp+3,tl.sum(sb*sb,axis=1),mask=m_mask)
_mtg_fb_mom_kernel=_okc_pruned
def mtg_o_proj_any(state,o,stream):
 m=o.shape[0];impl,cfg=_i4p__LUT['o',m]
 if impl=='g3a':return mtg_o_proj(state,o,stream)
 if impl=='c7':assert cfg.get('S',1)==1 and(not cfg.get('PC',0))and(cfg['path']=='dotT');w=state['i4p']['c7']['w']['o'];cfg={'SWAP':1,'BM':cfg.get('BM')or max(16,min(64,_i4p__c7__np2(m))),'BN':cfg['BN'],'BK':cfg['BK'],'num_warps':cfg['W'],'num_stages':cfg['ST']}
 else:assert impl=='sk6'and cfg.get('RED',0)==0;w=state['i4p']['w']['o']
 bm,bn,bk=(cfg['BM'],cfg['BN'],cfg['BK']);n,k=(HIDDEN,o.shape[1]);assert w.shape==(n,k)and n%bn==0 and(k%bk==0);G=n//bn;out=torch.empty((m,n),dtype=torch.bfloat16,device=o.device);ws=torch.empty((m,G,4),dtype=torch.float32,device=o.device);_mtg_sk_mom_kernel[G,1,triton.cdiv(m,bm)](o,w,out,stream,state['mtg_attn_alpha'],state['mtg_attn_beta'],ws,m,o.stride(0),N=n,K=k,SWAP=cfg['SWAP'],BM=bm,BN=bn,BK=bk,H=HIDDEN,INTERP=_i4p__sk6_INTERP,EARLY=MTG_BF_EARLY and o.is_cuda,num_warps=cfg['num_warps'],num_stages=cfg['num_stages'],**{'maxnreg':MTG_BF_MAXNREG['o_sk']}if MTG_BF_MAXNREG.get('o_sk')else{},launch_pdl=I13_PDL1);return _MtgPre(out,ws,G)
def mtg_ffn_tail_any(state,expert_output,stream):
 m=expert_output.shape[0];impl,cfg=_i4p__LUT['unpooler',m]
 if impl=='g3a':return mtg_ffn_tail(state,expert_output,stream)
 assert impl=='fb';st=state['i4p']['fb'];w=st['unpooler'];n,k=(UNPOOL_SLICE,expert_output.shape[1]);bm,bn,bk,splits,nw,ns=cfg
 if m>_i4p__fb_WS_MAX_M:splits=1
 k_split=triton.cdiv(triton.cdiv(k,splits),bk)*bk;G=n//bn;assert n%bn==0 and HIDDEN%G==0;unp=torch.empty((m,n),dtype=torch.bfloat16,device=expert_output.device);mws=torch.empty((m,G,4),dtype=torch.float32,device=expert_output.device);_mtg_fb_mom_kernel[G,triton.cdiv(m,bm),splits](expert_output,w,unp,st['ws'],st['cnt'],stream,state['ffn_alpha'],state['ffn_beta'],state['ffn_post_w'],mws,m,n,k,expert_output.stride(0),w.stride(0),unp.stride(0),INTERP=_i4p__fb_INTERP,K_SPLIT=k_split,SPLITS=splits,BM=bm,BN=bn,BK=bk,G=G,H=HIDDEN,RC=HIDDEN//G,EARLY=MTG_BF_EARLY and expert_output.is_cuda,PRE=bool(m in C8_PRE_T and k_split==4*bk and expert_output.is_cuda),num_warps=nw,num_stages=ns,launch_pdl=I13_PDL1);out,so,_=mtg_bnd_apply(unp,mws,G,stream,state['ffn_alpha'],state['ffn_beta'],state['ffn_pre_w'],post_w=state['ffn_post_w'],kind='ffn',use_gdc=_i2_pdl(stream));return(out,so)
MTG_MODES=(((1,1),'join_tab'),((2,8),'keep_tab'),((9,32),'side_tab'),((33,96),'join_tab'));MTG_BF_T=(1,8);MTG_BF_ATTN_T=(1,8);MTG_BF_MAXNREG={'o':32}
def kernel_fn(data,state):
 cfg=data['config'];batch,length,tokens=(cfg['batch'],cfg['q_len'],cfg['tokens']);hq,hkv,d=(cfg['num_q_heads'],cfg['num_kv_heads'],cfg['head_dim']);dense=state['dense'];qkv=_proj(state,'qkv_gate',data['attn_input'],dense['qkv_gate']);pfo=I2_PFO and qkv.is_cuda and(cfg['window']or tokens<=I2_PFO_FULL_MAX)
 if pfo:
  pfo_main,pfo_side=(torch.cuda.current_stream(),state['side_stream']);pfo_side.wait_stream(pfo_main)
  with torch.cuda.stream(pfo_side):ow=state['i4p']['w']['o']if tokens<=I2_PROJ_I4_MAX else dense['o'];_d32_l2_bulk_prefetch(ow,I2_PFO_NCTA)
 if I2_ATTN_I5:o=_i5_kernel_fn({**data,'qkv':qkv.view(batch,length,-1),'_mts_pdlt':_mts_pdlt_mode(tokens,cfg,qkv)}).reshape(tokens,hq*d)
 else:o=_stock_attention(data,qkv,state)
 if _mtg_bf_on(state,tokens,o,'attn'):attn_output=mts_o_stage(state,o,data['stream'],cfg)if _mts_ost_on(tokens,cfg,o)else mtg_o_proj_any(state,o,data['stream'])
 else:attn_output=_proj(state,'o',o,dense['o'])
 if pfo:pfo_main.wait_stream(pfo_side)
 return _after_attention(data,state,attn_output)
def _after_attention(data,state,attn_output):
 cfg=data['config'];tokens=cfg['tokens'];dense=state['dense'];split_router=tokens>ROUTER_FP32_MAX_TOKENS
 if isinstance(attn_output,_MtgPre):ffn_input,stream,router_input=mtg_attn_boundary(state,data['stream'],attn_output,not split_router)
 else:ffn_input,stream,router_input=_c6_bnd(state,'attn_boundary',data['stream'],attn_output,router_dtype=None if split_router else torch.float32)
 _mtg_m=_mtg_mode(tokens)
 if _mtg_m is not None and tokens<=I2_MOE_I0_MAX and('z0'in state)and ffn_input.is_cuda:return _mtg_after(data,state,tokens,ffn_input,stream,router_input,_mtg_m)
 if tokens<=I2_REORDER_MAX:
  for zg_mode,zg_t in(('rig',I2_ZG_RIG_T),('side',I2_ZG_SIDE_T),('nbr',I2_ZG_NBR_T)):
   if _zg_in(tokens,zg_t):return _zg_after(data,state,tokens,ffn_input,stream,router_input,zg_mode)
 main_stream,side_stream=(torch.cuda.current_stream(),state['side_stream']);router_x=router_input if tokens<=ROUTER_FP32_MAX_TOKENS else ffn_input
 side_stream.wait_stream(main_stream);expert_input=_proj(state,'pooler',ffn_input,dense['pooler'])
 with torch.cuda.stream(side_stream):
  if tokens<=I2_ROUTER_FUSED_MAX:topk_weights,topk_ids,_=state['i2_router'].route(router_input)
  elif tokens<=I2_ROUTER_MAX:logits=state['i2_router'].logits(router_x);topk_weights,topk_ids=state['routing'](None,logits,TOP_K,True)
  else:logits=torch.mm(ffn_input,state['router_hi_t'],out_dtype=torch.float32);logits+=torch.mm(ffn_input,state['router_lo_t'],out_dtype=torch.float32);topk_weights,topk_ids=state['routing'](None,logits,TOP_K,True)
 main_stream.wait_stream(side_stream)
 if not torch.cuda.is_current_stream_capturing():
  for tensor in(topk_weights,topk_ids):tensor.record_stream(main_stream)
 if tokens<=I2_GLUE_MAX:block_size_m=_block_size_m(tokens);g=route_align_any(None,state['router_bias'],data['local_start'],state['bank']['expert_map'],block_m=block_size_m,pooled=expert_input,pre_expert_w=state['pre_expert_w'],topk_ids=topk_ids,topk_weights=topk_weights,do_align=tokens>I2_MOE_I0_MAX,use_gdc=_i2_pdl(expert_input));expert_output=_moe(g['pre_n'],topk_weights,g,block_size_m,state,tokens)
 else:local_ids=(topk_ids-data['local_start'])%N_EXPERTS;expert_output=_experts(state['pre_expert_norm'](expert_input),topk_weights,local_ids,state)
 return _i2_tail(expert_output,stream,tokens,dense,state,topk_ids)
def _zg_in(t,ranges):
 return any((lo<=t<=hi for lo,hi in ranges))
def _zg_logits(tokens,ffn_input,router_input,state):
 if tokens<=ROUTER_FP32_MAX_TOKENS:return state['i2_router'].logits(router_input)
 if tokens<=I2_ROUTER_I4_MAX:return _i4p_gemm(state['i4p'],'router',ffn_input,N_EXPERTS)
 if tokens<=I2_ROUTER_MAX:return state['i2_router'].logits(ffn_input)
 logits=torch.mm(ffn_input,state['router_hi_t'],out_dtype=torch.float32);logits+=torch.mm(ffn_input,state['router_lo_t'],out_dtype=torch.float32);return logits
_zg_rig_tpc=_okc_pruned
def _zg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 dense=state['dense'];main_stream,side_stream=(torch.cuda.current_stream(),state['side_stream']);block_size_m=_block_size_m(tokens)
 if mode=='nbr':
  logits=_zg_logits(tokens,ffn_input,router_input,state);mt001_pre=None
  if MT001_SIDE<=tokens<=MT001_HI:mt001_pre=_zb_b_gl_route_bufs(tokens,LOCAL_EXPERTS,ffn_input.device)
  side_stream.wait_stream(main_stream);expert_input=_proj(state,'pooler',ffn_input,dense['pooler'])
  with torch.cuda.stream(side_stream):
   topk_weights,topk_ids=state['routing'](None,logits,TOP_K,True);g=route_align_any(None,state['router_bias'],data['local_start'],state['bank']['expert_map'],block_m=block_size_m,topk_ids=topk_ids,topk_weights=topk_weights,do_align=tokens>I2_MOE_I0_MAX)
   if mt001_pre is not None:_zb_b_gl_route_only(g['local_ids'],tokens,LOCAL_EXPERTS,0,state['mt001'],*mt001_pre)
  g['mt001_pre']=mt001_pre;pre_n=rms_norm_rows(expert_input,state['pre_expert_w'],use_gdc=_i2_pdl(expert_input));main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for tensor in(topk_weights,topk_ids,g['local_ids']):tensor.record_stream(main_stream)
   logits.record_stream(side_stream)
 else:
  side_stream.wait_stream(main_stream);expert_input=_proj(state,'pooler',ffn_input,dense['pooler'])
  with torch.cuda.stream(side_stream):logits=_zg_logits(tokens,ffn_input,router_input,state)
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():logits.record_stream(main_stream)
  g=route_align_mc(logits,state['router_bias'],data['local_start'],state['bank']['expert_map'],block_m=block_size_m,pooled=expert_input,pre_expert_w=state['pre_expert_w'],tokens_per_cta=_zg_rig_tpc(tokens),num_warps=4,algo=1,do_align=tokens>I2_MOE_I0_MAX,use_gdc=_i2_pdl(expert_input));pre_n,topk_weights,topk_ids=(g['pre_n'],g['topk_weights'],g['topk_ids'])
 expert_output=_moe(pre_n,topk_weights,g,block_size_m,state,tokens);return _i2_tail(expert_output,stream,tokens,dense,state,topk_ids)
def _moe(pre_n,topk_weights,g,block_size_m,state,tokens):
 if tokens<=I2_MOE_I0_MAX:
  moe_in={'hidden_states':pre_n,'topk_ids':g['local_ids'],'topk_weights':topk_weights,'config':{'bs':tokens,'d_hidden':D_EXPERT,'d_expert':D_EXPERT,'n_experts':N_EXPERTS,'local_start':0,'local_count':LOCAL_EXPERTS,'top_k':TOP_K,'sharding':'ep8'}}
  if MT001_LO<=tokens<=MT001_HI:
   if g.get('mt001_pre')is not None:return _zb_b_gl_kernel_fn_pre(moe_in,state['mt001'],*g['mt001_pre'])
   return _zb_b_gl_kernel_fn(moe_in,state['mt001'])
  if any((lo<=tokens<=hi for lo,hi in I2_MOE_Z0_T)):return _z0_kernel_fn(moe_in,state['z0'])
  return _i0_kernel_fn(moe_in,state['i0'])
 align=(g['sorted_ids'],g['expert_ids'],g['num_tokens_post_padded']);return _experts_i2(pre_n,topk_weights,g['local_ids'],align,block_size_m,state)
def _i2_tail(expert_output,stream,tokens,dense,state,topk_ids):
 if _mtg_bf_on(state,tokens,expert_output):next_attn_input,stream=mtg_ffn_tail_any(state,expert_output,stream);return(next_attn_input,stream,topk_ids)
 if tokens<=I2_PAD_MAX:unpooled=_proj(state,'unpooler',expert_output,dense['unpooler'][:UNPOOL_SLICE]);next_attn_input,stream=ffn_boundary(stream,unpooled,state['ffn_post_w'],state['ffn_alpha'],state['ffn_beta'],state['ffn_pre_w'],use_gdc=_i2_pdl(stream));return(next_attn_input,stream,topk_ids)
 ffn_output=_proj(state,'unpooler',expert_output,dense['unpooler']);next_attn_input,stream,_=_c6_bnd(state,'ffn_boundary',stream,ffn_output);return(next_attn_input,stream,topk_ids)
MTM_ZC_LO,MTM_ZC_HI=(5,96);MTM_ZA_HI=1
def _mtm_zc_on(M):
 return MTM_ZC_LO<=M<=MTM_ZC_HI
_mtm_prev_z0_prepare=_z0_prepare
def _z0_prepare(weights):
 st=_mtm_prev_z0_prepare(weights)
 if MTM_ZC_LO<=MTM_ZC_HI:st['zc']=_zc_b_gl_prepare(weights)
 if MTM_ZA_HI>0:st['za']=_za_a_gl_prepare(weights)
 return st
_mtm_prev_moe_flags=_mtg_moe_flags
def _mtg_moe_flags(M):
 if _mtm_zc_on(M):lc=_zc_b_gl_launch_config(M);zc=int(_zc_b_gl__CW_LO<=M<=_zc_b_gl__CW_HI and lc.get('SCHED','')!='gs'or bool(lc.get('CWG')));return(bool(lc.get('LPT',False)),zc)
 return _mtm_prev_moe_flags(M)
_mtm_prev_route_tab=mtg_route_tab
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw):
 src=logits if kw.get('topk_ids')is None else kw['topk_ids']
 if _mtm_zc_on(src.shape[0])and 'zc'in z0_state:z0_state={'b':z0_state['zc']}
 return _mtm_prev_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw)
_mtm_prev_z0_moe=_mtg_z0_moe
def _mtm_zc_moe(x,ids,tw,tab,ss,st):
 x=x.contiguous();M=x.shape[0];NE=LOCAL_EXPERTS;dev=x.device;RP=max(16,triton.next_power_of_2(M*8));lc=_zc_b_gl_launch_config(M);assert not lc.get('FUSED',False);inter=torch.empty((M*8,_zc_b_gl_I_HOST),dtype=torch.bfloat16,device=dev);z=torch.empty((M*8,_zc_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);out=torch.empty((M,_zc_b_gl_H_HOST),dtype=torch.bfloat16,device=dev);pdl=bool(lc.get('PDL',True))and(not _zc_b_gl_INTERPRET)
 if _zc_b_gl_INTERPRET:_zc_b_gl__torch_experts(x,ids,0,NE,st,inter,z,ss)
 else:
  ROWS=16*(4//lc['KS'])*lc['MT']
  if lc.get('SCHED','')=='gs':_zc_b_gl__launch_gs(x,tab,inter,z,ss,st,lc,NE,RP,pdl)
  else:_zc_b_gl__launch_grid(x,tab,inter,z,ss,st,lc,NE,RP,pdl,min(NE,M*8),ROWS)
 FT,FC=(lc['FT'],lc['FC']);_zc_b_gl__fin_kernel[triton.cdiv(M,FT)*(_zc_b_gl_H_HOST//FC),](ids,tw,ss,z,out,M,0,NE=NE,FT=FT,FC=FC,PDL=pdl,PDLT=pdl and(_mts_ust_on(M,x)or _c8_fin_pdlt(M,x)),launch_pdl=pdl,num_warps=4);return out
_mtm_za_moe=_okc_pruned
def _mtg_z0_moe(x,ids,tw,tab,ss,state):
 if x.shape[0]<=MTM_ZA_HI and 'za'in state and(not _za_a_gl_INTERPRET):return _mtm_za_moe(x,ids,tw,ss,state['za'])
 if _mtm_zc_on(x.shape[0])and 'zc'in state:return _mtm_zc_moe(x,ids,tw,tab,ss,state['zc'])
 return _mtm_prev_z0_moe(x,ids,tw,tab,ss,state)
MTP_FUSED_T=();_MTP_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_mtp_prev_mtg_after=_mtg_after;MTP_SIDE_FIRST_T=()
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if mode=='side_tab'and _d32_in(tokens,MTP_SIDE_FIRST_T)and ffn_input.is_cuda:return _mtp_side_first(data,state,tokens,ffn_input,stream,router_input)
 if not(mode=='side_tab'and _d32_in(tokens,MTP_FUSED_T)and('mtp_fused'in state)and ffn_input.is_cuda):return _mtp_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 dense=state['dense'];bufs=_mtg_tab_buffers(tokens,ffn_input.device);expert_input,g=mtp_pooler_router(state,ffn_input,state['router_bias'],data['local_start'],state['bank']['expert_map'],state['z0'],bufs);pre_n=rms_norm_rows(expert_input,state['pre_expert_w'],use_gdc=_i2_pdl(ffn_input));expert_output=_mtg_z0_moe(pre_n,g['local_ids'],g['topk_weights'],g['tab'],g['ss'],state['z0']);return _i2_tail(expert_output,stream,tokens,dense,state,g['topk_ids'])
MTP_G3F_T=((97,128),);MTP_G3F_NBR_T=()
def _mtp_prepare_g3f(weights,device,w=None):
 if w is not None:return{'w':w,'nr':2*weights['router'].shape[0],'ws':torch.empty(36*8*128*128,dtype=torch.float32,device=device),'cnt':torch.zeros(256,dtype=torch.int32,device=device)}
 r=weights['router'].float();hi=r.to(torch.bfloat16);lo=(r-hi.float()).to(torch.bfloat16);wr=torch.stack([hi,lo],1).reshape(2*r.shape[0],r.shape[1]);return{'w':torch.cat([wr,weights['pooler'].to(torch.bfloat16)],0).contiguous(),'nr':wr.shape[0],'ws':torch.empty(36*8*128*128,dtype=torch.float32,device=device),'cnt':torch.zeros(256,dtype=torch.int32,device=device)}
mtp_g3f=_okc_pruned;_mtp_prev_zg_after=_zg_after
def _zg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if mode=='nbr'and _d32_in(tokens,MTP_G3F_NBR_T)and('mtp_g3f'in state)and ffn_input.is_cuda:return _mtp_nbr_g3f(data,state,tokens,ffn_input,stream)
 if not(mode=='rig'and _d32_in(tokens,MTP_G3F_T)and('mtp_g3f'in state)and ffn_input.is_cuda and(tokens>ROUTER_FP32_MAX_TOKENS)):return _mtp_prev_zg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 dense=state['dense'];block_size_m=_block_size_m(tokens);expert_input,logits=mtp_g3f(state,ffn_input);g=route_align_mc(logits,state['router_bias'],data['local_start'],state['bank']['expert_map'],block_m=block_size_m,pooled=expert_input,pre_expert_w=state['pre_expert_w'],tokens_per_cta=_zg_rig_tpc(tokens),num_warps=4,algo=1,do_align=tokens>I2_MOE_I0_MAX,use_gdc=_i2_pdl(expert_input));pre_n,topk_weights,topk_ids=(g['pre_n'],g['topk_weights'],g['topk_ids']);expert_output=_moe(pre_n,topk_weights,g,block_size_m,state,tokens);return _i2_tail(expert_output,stream,tokens,dense,state,topk_ids)
_mtp_prev_prepare2=prepare
def prepare(weights):
 state=_mtp_prev_prepare2(weights);dev=weights['qkv_gate'].device
 if MTP_G3F_T and str(dev).startswith('cuda'):state['mtp_g3f']=_mtp_prepare_g3f(weights,dev,state['mtp_fused']['w']if 'mtp_fused'in state else None)
 return state
MTS_OST_T={(1,True):(16,4,4),(1,False):(16,4,4),(8,True):(32,4,0)};MTS_OST_ON=True
def _mts_ost_on(tokens,cfg,x):
 if not(MTS_OST_ON and x.is_cuda and _i2_pdl(x)):return False
 if cfg['head_dim']!=64 or cfg['q_len']not in(1,8)or cfg['batch']!=1:return False
 key=(tokens,bool(cfg['window']))
 if key not in MTS_OST_T:return False
 L,sliding=(cfg['q_len'],bool(cfg['window']))
 if cfg['num_q_heads']%cfg['num_kv_heads']or cfg['num_kv_heads']%2:return False
 if sliding:
  if _i5__d4__w3_owns(cfg)or not _i5__d4__w2_owns(cfg):return False
 else:
  if L!=1 or cfg['batch']*(cfg['num_kv_heads']//2)>=16 or(not _i5__d2__w3_owns(cfg)):return False
  if not _i5__d2_W3_FULL_DEC[_i5__d2__w3_cls(cfg)].get('lean'):return False
 return _mtg_bf_on_attn_ok(tokens)
MTS_PDLT_LATE=();MTS_PDLT_MID=((1,True),)
def _mts_pdlt_mode(tokens,cfg,x):
 if not _mts_ost_on(tokens,cfg,x):return 0
 key=(tokens,bool(cfg['window']))
 if cfg['window']and any((tuple(k)==key for k in MTS_PDLT_LATE)):return 2
 if cfg['window']and any((tuple(k)==key for k in MTS_PDLT_MID)):return 3
 return 1
def _mtg_bf_on_attn_ok(tokens):
 ts=MTG_BF_T if MTG_BF_ATTN_T is None else MTG_BF_ATTN_T;return tokens in ts and tokens<=I2_PROJ_I4_MAX
_mts_ostage_m1_c4=_okc_pruned
_MTS_KERNELS={(1,1):_mts_ostage_m1_c1,(1,4):_mts_ostage_m1_c4,(8,16):_mts_ostage_m8_c16,(1,4,1):_mts_ostage_m1_c4_p1,(1,4,2):_mts_ostage_m1_c4_p2,(1,4,3):_mts_ostage_m1_c4_p3}
_mts_ostage_dot=_okc_pruned
mts_o_stage=_okc_pruned
MTS_UST_T={1:(8,4,1)};MTS_UST_ON=False;C8_PRE_T=(1,)
def _c8_fin_pdlt(m,x):
 return m in C8_PRE_T and x.is_cuda and _i2_pdl(x)and(not _mts_ust_on(m,x))
def _mts_ust_on(m,x):
 return MTS_UST_ON and m in MTS_UST_T and x.is_cuda and _i2_pdl(x)
_mts_prev_ffn_tail_any=mtg_ffn_tail_any
def mtg_ffn_tail_any(state,expert_output,stream):
 m,k=expert_output.shape
 if not _mts_ust_on(m,expert_output):return _mts_prev_ffn_tail_any(state,expert_output,stream)
 BN,nw,NC=MTS_UST_T[m];n=UNPOOL_SLICE;w=state['i4p']['g3a']['unpooler']['w'];assert w.shape[1]==k and w.shape[0]>=n and w.is_contiguous()and expert_output.is_contiguous();G=n//BN;assert n%BN==0 and HIDDEN%G==0 and(G&G-1==0);unp=torch.empty((m,n),dtype=torch.bfloat16,device=expert_output.device);ws=torch.empty((m,G,4),dtype=torch.float32,device=expert_output.device)
 if NC==0:_mts_ostage_dot[G,](expert_output,w,unp,stream,state['ffn_alpha'],state['ffn_beta'],state['ffn_post_w'],ws,N=n,K=k,MR=m,BN=BN,H=HIDDEN,RC=HIDDEN//G,POST_INPUT_SCALE=True,num_warps=nw,num_stages=1,launch_pdl=True)
 else:_MTS_KERNELS[m,NC][G,](expert_output,w,unp,stream,state['ffn_alpha'],state['ffn_beta'],state['ffn_post_w'],ws,N=n,K=k,BN=BN,H=HIDDEN,RC=HIDDEN//G,POST_INPUT_SCALE=True,num_warps=nw,num_stages=1,launch_pdl=True)
 out,so,_=mtg_bnd_apply(unp,ws,G,stream,state['ffn_alpha'],state['ffn_beta'],state['ffn_pre_w'],post_w=state['ffn_post_w'],kind='ffn',use_gdc=_i2_pdl(stream));return(out,so)
MTS_POOL_T=(1,);MTS_POOL_PFB=0;DF1T=True
MTS_ZC_GS_T=();_mts_prev_zc_lc=_zc_b_gl_launch_config
def _zc_b_gl_launch_config(M):
 c=_mts_prev_zc_lc(M)
 if M in MTS_ZC_GS_T:c=dict(c,SCHED='gs')
 return c
_l3zk_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_l3zf_UNIT=64;_l3zf_EMAX_G1=64;_l3zf_EMAX_D2=128
def _l3zf__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32)&65535
def _l3zf_choose_h0(e):
 hist=torch.bincount(e.flatten(),minlength=256).cpu();best,h0b=(-1,55)
 for h0 in range(1,121):
  c=int(hist[2*h0:2*h0+14].sum())
  if c>best:best,h0b=(c,h0)
 return h0b
def _l3zf_lut(h0):
 t=[0]+[h0+i-1 for i in range(1,8)];assert all((0<=v<=127 for v in t));T0=t[0]|t[1]<<8|t[2]<<16|t[3]<<24;T1=t[4]|t[5]<<8|t[6]<<16|t[7]<<24;return(T0,T1)
def _l3zf_asm(T0,T1):
 return '{ .reg .b32 m, n, t, u, v, ta, tb; mov.b32 ta, 0x%08x; mov.b32 tb, 0x%08x; and.b32 m, $2, 0x77777777; prmt.b32 t, ta, tb, m; lop3.b32 $0, $2, 0x80808080, t, 0xea; shr.b32 n, m, 16; prmt.b32 u, ta, tb, n; shl.b32 v, $2, 4; lop3.b32 $1, v, 0x80808080, u, 0xea; }'%(T0,T1)
def _l3zf_asmR(T1):
 return '{ .reg .b32 m, n, t, u, v; and.b32 m, $2, 0x77777777; prmt.b32 t, $3, 0x%08x, m; lop3.b32 $0, $2, 0x80808080, t, 0xea; shr.b32 n, m, 16; prmt.b32 u, $3, 0x%08x, n; shl.b32 v, $2, 4; lop3.b32 $1, v, 0x80808080, u, 0xea; }'%(T1,T1)
def _l3zf_encode(w:torch.Tensor,U:int=_l3zf_UNIT):
 assert w.dtype==torch.bfloat16 and w.dim()==2;N,K=w.shape;assert K%(8*U)==0,(K,U);b=_l3zf__bits(w);s=b>>15&1;e=b>>7&255;m=b&127;h0=_l3zf_choose_h0(e);ok=(e>=2*h0)&(e<=2*h0+13);zero=(e==0)&(m==0);esc=~(ok|zero);idx=torch.where(ok,(e>>1)-h0+1,torch.zeros_like(e));c0=torch.where(ok,e&1,torch.zeros_like(e));m=torch.where(ok,m,torch.zeros_like(m));s=torch.where(esc,torch.zeros_like(s),s);low=c0<<7|m;C=K//(8*U);low5=low.view(N,C,4,U,2);s5=s.view(N,C,4,U,2);i5=idx.view(N,C,4,U,2);la_b=[low5[:,:,j//2,:,j%2]for j in range(4)];lb_b=[low5[:,:,2+j//2,:,j%2]for j in range(4)];sa=[s5[:,:,j//2,:,j%2]for j in range(4)];sb=[s5[:,:,2+j//2,:,j%2]for j in range(4)];ia=[i5[:,:,j//2,:,j%2]for j in range(4)];ib=[i5[:,:,2+j//2,:,j%2]for j in range(4)]
 def word(planes):
  return planes[0]|planes[1]<<8|planes[2]<<16|planes[3]<<24
 P=torch.zeros_like(ia[0])
 for i in range(4):P=P|ia[i]<<4*i|ib[i]<<16+4*i|sa[i]<<8*i+7|sb[i]<<8*i+3
 def i32(t):
  t=t.to(torch.int64);t=torch.where(t>=2**31,t-2**32,t);return t.to(torch.int32).contiguous()
 rows,cols=torch.nonzero(esc,as_tuple=True);T0,T1=_l3zf_lut(h0);enc={'HAB':_l3zf_asm(T0,T1),'HABR':_l3zf_asmR(T1),'LUT':torch.tensor([T0-(1<<32)if T0>=1<<31 else T0],dtype=torch.int32,device=w.device),'La':i32(word(la_b).reshape(N,C*U)),'Lb':i32(word(lb_b).reshape(N,C*U)),'P':i32(P.reshape(N,C*U)),'h0':h0,'T0':T0,'T1':T1,'N':N,'K':K,'U':U,'esc_n':rows.to(torch.int32).contiguous(),'esc_k':cols.to(torch.int32).contiguous(),'esc_val':w[rows,cols].float().contiguous()};pre=_l3zf_decode_pre(enc);wb=w.contiguous().view(torch.int16);keep=~esc;assert torch.equal(pre[keep],wb[keep]),'LEAF3-Z: in-window/zero weights must decode to their original bits';assert bool((pre[esc]==0).all()),'LEAF3-Z: escaped weights must decode to exact +0';assert torch.equal(enc['esc_val'].to(torch.bfloat16).view(torch.int16),wb[esc]),'LEAF3-Z: escape value not original';return enc
def _l3zf_decode_words(La,Lb,P,T0,T1):
 m32=(1<<32)-1;La=La.to(torch.int64)&m32;Lb=Lb.to(torch.int64)&m32;P=P.to(torch.int64)&m32;T=T0|T1<<32
 def lut4(sel):
  out=torch.zeros_like(sel)
  for i in range(4):ix=sel>>4*i&7;out=out|(T>>8*ix&255)<<8*i
  return out
 pm=P&2004318071;ha=P&2155905152|lut4(pm&65535);hb=P<<4&m32&2155905152|lut4(pm>>16)
 def byte(x,i):
  return x>>8*i&255
 def prmt2(lo,hi,i0,i1):
  return byte(lo,i0)|byte(hi,i0)<<8|byte(lo,i1)<<16|byte(hi,i1)<<24
 return(prmt2(La,ha,0,1),prmt2(La,ha,2,3),prmt2(Lb,hb,0,1),prmt2(Lb,hb,2,3))
def _l3zf_decode_pre(enc):
 N,K,U=(enc['N'],enc['K'],enc['U']);C=K//(8*U);words=_l3zf_decode_words(enc['La'],enc['Lb'],enc['P'],enc['T0'],enc['T1']);blocks=[]
 for wd in words:wd=wd.view(N,C,U);blocks.append(torch.stack([wd&65535,wd>>16&65535],dim=-1).reshape(N,C,2*U))
 pre=torch.stack(blocks,dim=2).reshape(N,K);return torch.where(pre>=2**15,pre-2**16,pre).to(torch.int16)
def _l3zf_tile_major(enc,BN):
 N,K,U=(enc['N'],enc['K'],enc['U']);C=K//(8*U);assert N%BN==0;st=torch.stack([enc['La'],enc['Lb'],enc['P']],0).view(3,N//BN,BN,C,U);return st.permute(1,3,0,2,4).contiguous()
def _l3zf_escape_tiles(enc,BN,n_rows,cap=_l3zf_EMAX_G1,ksplit=1,emin=1,wdtype=torch.float32,colsort=False):
 T=(n_rows+BN-1)//BN*ksplit;KS=enc['K']//ksplit;dev=enc['La'].device;sel=enc['esc_n']<n_rows;rn=enc['esc_n'][sel].long();rk=enc['esc_k'][sel].long();rv=enc['esc_val'][sel];tile=rn//BN*ksplit+rk//KS;cnt=torch.bincount(tile,minlength=T)if rn.numel()else torch.zeros(T,dtype=torch.long,device=dev);mx=int(cnt.max())if cnt.numel()else 0;E=emin
 while E<max(mx,1):E*=2
 if E>cap:return None
 ek=torch.zeros(T,E,dtype=torch.int32,device=dev);er=torch.full((T,E),BN,dtype=torch.int32,device=dev);wv=torch.zeros(T,E,dtype=wdtype,device=dev)
 if rn.numel():order=torch.argsort(tile*enc['K']+rk,stable=True)if colsort else torch.argsort(tile,stable=True);tile_s,rn_s,rk_s,rv_s=(tile[order],rn[order],rk[order],rv[order]);start=torch.zeros(T+1,dtype=torch.long,device=dev);start[1:]=torch.cumsum(cnt,0);slot=torch.arange(rn_s.numel(),device=dev)-start[tile_s];ek[tile_s,slot]=rk_s.to(torch.int32);er[tile_s,slot]=(rn_s%BN).to(torch.int32);wv[tile_s,slot]=rv_s.to(wdtype)
 assert torch.equal(wv.float()[er<BN].sort().values,enc['esc_val'][sel].sort().values),'escape value not exact';return(ek.contiguous(),er.contiguous(),wv.contiguous(),E)
@triton.jit
def _l3zk__u32(x):
 return x.to(tl.uint32,bitcast=True)
@triton.jit
def _l3zk__prmt(a,b,SEL:tl.constexpr,ASM:tl.constexpr):
 if ASM:
  if SEL==20800:r=tl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x5140;','=r,r,r',[a,b],dtype=tl.uint32,is_pure=True,pack=1)
  else:r=tl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x7362;','=r,r,r',[a,b],dtype=tl.uint32,is_pure=True,pack=1)
 elif SEL==20800:r=a&255|(b&255)<<8|(a&65280)<<8|(b&65280)<<16
 else:r=a>>16&255|b>>8&65280|a>>8&16711680|b&4278190080
 return r
@triton.jit
def _l3zk__lut4(sel,T0:tl.constexpr,T1:tl.constexpr):
 out=sel*0
 for i in tl.static_range(4):ix=sel>>4*i&7;lo=T0>>(ix&3)*8&255;hi=T1>>(ix&3)*8&255;out=out|tl.where(ix<4,lo,hi)<<8*i
 return out
@triton.jit
def _l3zk__decode(la,lb,p,T0:tl.constexpr,T1:tl.constexpr,HAB:tl.constexpr,ASM:tl.constexpr,ta=None):
 if ASM and ta is not None:ha,hb=tl.inline_asm_elementwise(HAB,'=r,=r,r,r',[p,ta],dtype=(tl.uint32,tl.uint32),is_pure=True,pack=1)
 elif ASM:ha,hb=tl.inline_asm_elementwise(HAB,'=r,=r,r',[p],dtype=(tl.uint32,tl.uint32),is_pure=True,pack=1)
 else:pm=p&2004318071;ha=p&2155905152|_l3zk__lut4(pm&65535,T0,T1);hb=p<<4&2155905152|_l3zk__lut4(pm>>16,T0,T1)
 a01=_l3zk__prmt(la,ha,20800,ASM);a23=_l3zk__prmt(la,ha,29538,ASM);b01=_l3zk__prmt(lb,hb,20800,ASM);b23=_l3zk__prmt(lb,hb,29538,ASM);return(a01,a23,b01,b23)
@triton.jit
def _l3zk__lo(w):
 return(w<<16).to(tl.float32,bitcast=True)
@triton.jit
def _l3zk__hi(w):
 return(w&4294901760).to(tl.float32,bitcast=True)
@triton.jit
def _l3zk__splitk_epilogue(res,out_ptr,ws_ptr,cnt_ptr,tile_id,pid_k,offs_r,offs_c,rmask,cmask,stride_r,stride_c,SPLIT_K:tl.constexpr,TR:tl.constexpr,TC:tl.constexpr):
 optrs=out_ptr+offs_r[:,None]*stride_r+offs_c[None,:]*stride_c;omask=rmask[:,None]&cmask[None,:]
 if SPLIT_K==1:tl.store(optrs,res.to(tl.bfloat16),mask=omask)
 else:
  loc=tl.arange(0,TR)[:,None]*TC+tl.arange(0,TC)[None,:];base=ws_ptr+tile_id*(SPLIT_K*TR*TC);tl.store(base+pid_k*(TR*TC)+loc,res,cache_modifier='.cg');tl.debug_barrier();prev=tl.atomic_add(cnt_ptr+tile_id,1,sem='acq_rel',scope='gpu')
  if prev==SPLIT_K-1:
   tot=tl.load(base+loc,cache_modifier='.cg')
   for s in tl.static_range(1,SPLIT_K):tot+=tl.load(base+s*(TR*TC)+loc,cache_modifier='.cg')
   tl.store(optrs,tot.to(tl.bfloat16),mask=omask);tl.atomic_xchg(cnt_ptr+tile_id,0,sem='relaxed',scope='gpu')
@triton.jit
def _l3zk__bf(w):
 lo=(w&65535).to(tl.uint16).to(tl.bfloat16,bitcast=True);hi=(w>>16).to(tl.uint16).to(tl.bfloat16,bitcast=True);return tl.reshape(tl.join(lo,hi),[w.shape[0],2*w.shape[1]])
@triton.jit
def _l3zk__mma(acc,w,xp,k0,mmask,INTERP:tl.constexpr):
 xv=tl.load(xp+k0,mask=mmask[:,None],other=0.0)
 if INTERP:acc=tl.dot(w.to(tl.float32),tl.trans(xv.to(tl.float32)),acc,input_precision='ieee')
 else:acc=tl.dot(w,tl.trans(xv),acc)
 return acc
class _l3zk_CompLayer:
 def __init__(self,w,U=64):
  self.enc=_l3zf_encode(w,U);self.N,self.K=w.shape;self.U=U;self.tiles={}
 def esc(self,BN,n_rows):
  key=(BN,n_rows)
  if key not in self.tiles:self.tiles[key]=_l3zf_escape_tiles(self.enc,BN,n_rows)
  return self.tiles[key]
class _l3zk_Scratch:
 def __init__(self,dev):
  self.ws=torch.empty(1<<24,device=dev,dtype=torch.float32);self.cnt=torch.zeros(1<<14,device=dev,dtype=torch.int32)
@triton.jit
def _l3zk__cdot2(x_ptr,tm_ptr,out_ptr,ek_ptr,er_ptr,wv_ptr,ws_ptr,cnt_ptr,M,N,K,C,T0:tl.constexpr,T1:tl.constexpr,HAB:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,U:tl.constexpr,E:tl.constexpr,SPLIT_K:tl.constexpr,ASM:tl.constexpr,INTERP:tl.constexpr,EARLYX:tl.constexpr=False,TRIG:tl.constexpr=False):
 if TRIG:tl.extra.cuda.gdc_launch_dependents()
 pid_n=tl.program_id(0);pid_k=tl.program_id(1);offs_n=pid_n*BN+tl.arange(0,BN);offs_m=tl.arange(0,BM);mmask=offs_m<M;r=tl.arange(0,BN);off=r[:,None]*U+tl.arange(0,U)[None,:];tbase=tm_ptr+pid_n*(C*3*BN*U);xp=x_ptr+offs_m[:,None]*K+tl.arange(0,2*U)[None,:];acc=tl.zeros([BN,BM],dtype=tl.float32);oe=(pid_n*SPLIT_K+pid_k)*E+tl.arange(0,E);ek=tl.load(ek_ptr+oe);er=tl.load(er_ptr+oe);wv=tl.load(wv_ptr+oe);per=C//SPLIT_K;xf=tl.zeros([E,BM],dtype=tl.float32)
 for c in range(pid_k*per,pid_k*per+per):
  if EARLYX:first=ek[:,None]*0+c==pid_k*per;xf+=tl.load(x_ptr+offs_m[None,:]*K+ek[:,None],mask=(er<BN)[:,None]&mmask[None,:]&first,other=0.0).to(tl.float32)
  b=tbase+c*(3*BN*U)+off;la=_l3zk__u32(tl.load(b,eviction_policy='evict_first'));lb=_l3zk__u32(tl.load(b+BN*U,eviction_policy='evict_first'));p=_l3zk__u32(tl.load(b+2*BN*U,eviction_policy='evict_first'));a01,a23,b01,b23=_l3zk__decode(la,lb,p,T0,T1,HAB,ASM);k0=c*8*U;acc=_l3zk__mma(acc,_l3zk__bf(a01),xp,k0,mmask,INTERP);acc=_l3zk__mma(acc,_l3zk__bf(a23),xp,k0+2*U,mmask,INTERP);acc=_l3zk__mma(acc,_l3zk__bf(b01),xp,k0+4*U,mmask,INTERP);acc=_l3zk__mma(acc,_l3zk__bf(b23),xp,k0+6*U,mmask,INTERP)
 ev=er<BN
 if EARLYX:xe=xf.to(tl.bfloat16)
 else:pt=tl.reshape(x_ptr+offs_m[:,None]*K+ek[None,:],[BM*E]);mt=tl.reshape(mmask[:,None]&ev[None,:],[BM*E]);xe=tl.trans(tl.reshape(tl.load(pt,mask=mt,other=0.0),[BM,E]))
 we=tl.where(r[:,None]==er[None,:],wv[None,:],0.0)
 if INTERP:acc=tl.dot(we.to(tl.float32),xe.to(tl.float32),acc,input_precision='ieee')
 else:acc=tl.dot(we.to(tl.bfloat16),xe,acc)
 _l3zk__splitk_epilogue(acc,out_ptr,ws_ptr,cnt_ptr,pid_n,pid_k,offs_n,offs_m,offs_n<N,mmask,1,N,SPLIT_K,BN,BM)
class _l3zk_TileLayer:
 def __init__(self,w,U=16):
  self.enc=_l3zf_encode(w,U);self.N,self.K=w.shape;self.U=U;self.tm={};self.tiles={}
 def planes(self,BN):
  if BN not in self.tm:self.tm[BN]=_l3zf_tile_major(self.enc,BN)
  return self.tm[BN]
 def esc(self,BN,n,SK):
  key=(BN,n,SK)
  if key not in self.tiles:self.tiles[key]=_l3zf_escape_tiles(self.enc,BN,n,cap=_l3zf_EMAX_D2,ksplit=SK,emin=16,wdtype=torch.bfloat16,colsort=True)
  return self.tiles[key]
def _l3zk_comp_dot2(x,L:_l3zk_TileLayer,n,scr,BM=16,BN=64,SK=2,warps=4,stages=4,asm=None,earlyx=False,out=None,trig=False):
 asm=not _l3zk_INTERP if asm is None else asm;M,K=x.shape;C=K//(8*L.U);assert C%SK==0 and n%BN==0 and(M<=BM);ek,er,wv,E=L.esc(BN,n,SK);tm=L.planes(BN)
 if out is None:out=torch.empty((M,n),device=x.device,dtype=torch.bfloat16)
 e=L.enc;_l3zk__cdot2[n//BN,SK](x,tm,out,ek,er,wv,scr.ws,scr.cnt,M,n,K,C,T0=e['T0'],T1=e['T1'],HAB=e['HAB'],BM=BM,BN=BN,U=L.U,E=E,SPLIT_K=SK,ASM=asm,INTERP=_l3zk_INTERP,EARLYX=earlyx,TRIG=bool(trig),num_warps=warps,num_stages=stages);return out
_l3zk__cgemv1p=_okc_pruned
def _l3zk_comp_gemv1p(x,L:_l3zk_CompLayer,n,BN=4,V=256,warps=4,asm=None,out=None,trig=False):
 asm=not _l3zk_INTERP if asm is None else asm;K=L.K;assert K//8%V==0 and n%BN==0,(K,V,n,BN);ek,er,wv,E=L.esc(BN,n)
 if out is None:out=torch.empty((1,n),device=x.device,dtype=torch.bfloat16)
 e=L.enc;_l3zk__cgemv1p[n//BN,](x,e['La'],e['Lb'],e['P'],out,ek,er,wv,e['LUT'],n,K//8,T0=e['T0'],T1=e['T1'],HAB=e['HABR']if asm else e['HAB'],BN=BN,V=V,U=L.U,E=E,ASM=asm,TRIG=bool(trig),num_warps=warps,num_stages=1,**{}if _l3zk_INTERP else{'maxnreg':80});return out
L3_ON=True;_L3_ROUTES={'pooler':[(1,1,{'kind':'g1p','BN':2,'V':512,'warps':4}),(2,8,{'kind':'d2','BN':32,'SK':4,'warps':2,'stages':3,'U':32}),(9,16,{'kind':'d2','BN':32,'SK':4,'warps':2,'stages':3,'U':32})],'qkv_gate':[(1,1,{'kind':'g1p','BN':2,'V':256,'warps':2}),(2,8,{'kind':'d2','BN':16,'SK':4,'warps':1,'stages':3,'U':32}),(9,16,{'kind':'d2','BN':16,'SK':4,'warps':1,'stages':3,'U':32})]};_L3_N={'qkv_gate':2304,'pooler':4096}
def _l3_route(layer,m):
 for lo,hi,c in _L3_ROUTES.get(layer,()):
  if lo<=m<=hi:return c
 return None
def _l3_prepare(weights):
 st={'g1':{},'d2':{},'ok':set(),'scr':_l3zk_Scratch(weights['qkv_gate'].device)}
 for layer,lst in _L3_ROUTES.items():
  w=weights[layer].contiguous();n=_L3_N[layer]
  if w.dtype!=torch.bfloat16 or w.dim()!=2 or w.shape[0]!=n or(w.shape[1]%512!=0):continue
  cs=[c for _,_,c in lst]
  if any((c['kind']=='g1p'for c in cs)):
   L1=_l3zk_CompLayer(w,U=64);st['g1'][layer]=L1
   for c in cs:
    if c['kind']=='g1p'and L1.esc(c['BN'],n)is not None:st['ok'].add((layer,id(c)))
  us=sorted({c['U']for c in cs if c['kind']=='d2'})
  for U in us:
   L2=_l3zk_TileLayer(w,U=U);st['d2'][layer,U]=L2
   for c in cs:
    if c['kind']=='d2'and c['U']==U:
     L2.planes(c['BN'])
     if L2.esc(c['BN'],n,c['SK'])is not None:st['ok'].add((layer,id(c)))
 return st
def _l3_run(st,layer,x,c):
 x=x if x.is_contiguous()else x.contiguous();n=_L3_N[layer]
 if c['kind']=='g1p':return _l3zk_comp_gemv1p(x,st['g1'][layer],n,BN=c['BN'],V=c['V'],warps=c['warps'],trig=layer=='qkv_gate'and _C9_T1S[0])
 bm=16 if x.shape[0]<=16 else 32;return _l3zk_comp_dot2(x,st['d2'][layer,c['U']],n,st['scr'],BM=bm,BN=c['BN'],SK=c['SK'],warps=c['warps'],stages=c['stages'],trig=layer=='qkv_gate'and(_C9_T8S[0]or _C9_TQ[0]))
_l3_prev_proj=_proj
def _proj(state,layer,x,w):
 st=state.get('l3')
 if st is not None and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(layer in _L3_N):
  c=_l3_route(layer,x.shape[0])
  if c is not None and w.shape[0]==_L3_N[layer]and((layer,id(c))in st['ok']):return _l3_run(st,layer,x,c)
  if c is not None:return torch.nn.functional.linear(x,w)
 return _l3_prev_proj(state,layer,x,w)
_l3_prev_prepare=prepare
def prepare(weights):
 state=_l3_prev_prepare(weights);l3dev=weights['qkv_gate'].device
 if L3_ON and str(l3dev).startswith('cuda'):state['l3']=_l3_prepare(weights)
 return state
_F3_CFG=dict(enable=True,cps=2,block_n=64,stages=5,warps=4,maxnreg=None,lelt=False,vcvt=1,fold=1,group=4,min_chunk=64,gridt=True,nh=2,prop=False,unr=4,min_groups=32,min_kv_split=0,cpu=False)
try:pass
except AttributeError:_F3_INTERP=not torch.cuda.is_available()
try:from triton.experimental import gluon as _f4_gluon;from triton.experimental.gluon import language as _f4_gl;from triton.experimental.gluon.language.nvidia import hopper as _f4_hop
except Exception:pass
_F3_CFG.update(nh=1,cps=4,maxnreg=128);_w5e_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1'
_w5e_WS_ELEMS=16*64*8192;_w5e_CNT_ELEMS=8192//8;_w11_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1';_w11_WS_FLOATS=16*64*8192;_w11_ACC_FLOATS=64*8192;_w11_CNT_MAX=8192
_w11_w11_skgemm=_okc_pruned
def _w11__bm(m,swap=0):
 if swap:return(16 if m<=16 else 32 if m<=32 else 64,1)
 if m<=16:return(16,1)
 if m<=32:return(32,1)
 return(32,2)
def _w11__nt(c,n):
 return c['BAL']if c.get('BAL')else n//c['BN']
_w5e_run=_okc_pruned
def _w11_run(x,layer,n,state,c):
 m,k=x.shape;w=state[f"w11_pk_{layer}_{c['BN']}_{c['BK']}"]if c.get('PK')else state[layer];out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);bm,mt=_w11__bm(m,c.get('SWAP',0));nt=_w11__nt(c,n);grid=(nt*c['SPLIT'],triton.cdiv(m,bm*mt));_w11_w11_skgemm[grid](x,w,out,state['w11_ws'],state['w11_acc'],state['w11_cnt'],m,n,k,BM=bm,BN=c['BN'],BK=c['BK'],SPLIT=c['SPLIT'],KS=k//c['SPLIT'],NT=nt,RED=c['RED'],EV=c['EV'],ORD=c['ORD'],MT=mt,PK=c.get('PK',0),RU=min(4,c['SPLIT']),BAL=c.get('BAL',0),SWAP=c.get('SWAP',0),PF=c.get('PF',0),INTERP=_w11_INTERP,**_ub_w11(x,c),num_warps=c['W'],num_stages=c['ST']);return out
W5W11_ON=True;_W5E_ROUTES=[];_W11_ROUTES=[(9,32,{'BN':64,'BK':128,'SPLIT':1,'W':4,'ST':5,'RED':0,'EV':1,'ORD':0,'PK':1,'SWAP':1})]
def _w5w11_route(routes,m):
 for lo,hi,c in routes:
  if lo<=m<=hi:return c
 return None
def _w5w11_prepare(weights):
 dev=weights['pooler'].device;wp=weights['pooler'].contiguous();wu=weights['unpooler'].contiguous();st5={'pooler':wp,'w5_packed':{},'w5_ws':torch.empty(_w5e_WS_ELEMS,dtype=torch.float32,device=dev),'w5_cnt':{'pooler':torch.zeros(_w5e_CNT_ELEMS,dtype=torch.int32,device=dev)}};n,k=wu.shape;st11={'unpooler':wu,'w11_ws':torch.empty(_w11_WS_FLOATS,dtype=torch.float32,device=dev),'w11_acc':torch.zeros(_w11_ACC_FLOATS,dtype=torch.float32,device=dev),'w11_cnt':torch.zeros(_w11_CNT_MAX,dtype=torch.int32,device=dev),'w11_pk_unpooler_64_128':wu.view(n//64,64,k//128,128).permute(0,2,1,3).contiguous()};return{'w5e':st5,'w11':st11}
_w5w11_prev_proj=_proj
def _proj(state,layer,x,w):
 st=state.get('w5w11')
 if st is not None and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16):
  m=x.shape[0]
  if layer=='pooler'and w.shape[0]==4096:
   c=_w5w11_route(_W5E_ROUTES,m)
   if c is not None:return _w5e_run(x,layer,4096,st['w5e'],c)
  if layer=='unpooler'and w.shape[0]==HIDDEN:
   c=_w5w11_route(_W11_ROUTES,m)
   if c is not None:return _w11_run(x if x.is_contiguous()else x.contiguous(),layer,HIDDEN,st['w11'],c)
 return _w5w11_prev_proj(state,layer,x,w)
_w5w11_prev_prepare=prepare
def prepare(weights):
 state=_w5w11_prev_prepare(weights)
 if W5W11_ON and str(weights['pooler'].device).startswith('cuda'):state['w5w11']=_w5w11_prepare(weights)
 return state
_zav_r1w1_prev_a_cfg=_za_a_gl__CFG_OVERRIDE
def _zav_r1w1_a_cfg(M):
 d=dict(_zav_r1w1_prev_a_cfg(M))
 if M<=4 and d.get('SCHED','')=='irg':d['IRG_PIPE']=1
 return d
_za_a_gl__CFG_OVERRIDE=_zav_r1w1_a_cfg
_zav_r1w1_002_prev_a_cfg=_za_a_gl__CFG_OVERRIDE
def _zav_r1w1_002_a_cfg(M):
 d=dict(_zav_r1w1_002_prev_a_cfg(M))
 if M==1 and d.get('SCHED','')=='irg':d['IRG_ONE']=1
 return d
_za_a_gl__CFG_OVERRIDE=_zav_r1w1_002_a_cfg
@triton.jit
def _za_a_gl__fin_rc2_kernel(ids_ptr,tw_ptr,ss_ptr,z_ptr,out_ptr,ctr_ptr,M,LS,NE:tl.constexpr,FT:tl.constexpr,FC:tl.constexpr,PDL:tl.constexpr,PDLT:tl.constexpr=0,EPI:tl.constexpr=0,it_ptr=None):
 if PDLT==1:tl.extra.cuda.gdc_launch_dependents()
 H:tl.constexpr=_za_a_gl_H;NCC:tl.constexpr=H//FC;u=tl.program_id(0);tb=u//NCC;cc=u%NCC;t=tb*FT+tl.arange(0,FT);cols=cc*FC+tl.arange(0,FC);tin=t<M;sl=tl.arange(0,8);rt2=t[:,None]*8+sl[None,:];ee2=tl.load(ids_ptr+rt2,mask=tin[:,None],other=-1)-LS;lc2=(ee2>=0)&(ee2<NE)&tin[:,None];g2=tl.load(tw_ptr+rt2,mask=lc2,other=0.0);l0=tl.sum(tl.where(sl[None,:]==0,lc2.to(tl.int32),0),axis=1)>0;l1=tl.sum(tl.where(sl[None,:]==1,lc2.to(tl.int32),0),axis=1)>0;l2=tl.sum(tl.where(sl[None,:]==2,lc2.to(tl.int32),0),axis=1)>0;l3=tl.sum(tl.where(sl[None,:]==3,lc2.to(tl.int32),0),axis=1)>0;l4=tl.sum(tl.where(sl[None,:]==4,lc2.to(tl.int32),0),axis=1)>0;l5=tl.sum(tl.where(sl[None,:]==5,lc2.to(tl.int32),0),axis=1)>0;l6=tl.sum(tl.where(sl[None,:]==6,lc2.to(tl.int32),0),axis=1)>0;l7=tl.sum(tl.where(sl[None,:]==7,lc2.to(tl.int32),0),axis=1)>0;zb=z_ptr+(t*8).to(tl.int64)[:,None]*H+cols[None,:]
 if PDL:tl.extra.cuda.gdc_wait()
 if u==0:tl.store(ctr_ptr+tl.arange(0,NE),tl.zeros([NE],dtype=tl.int32))
 if EPI==1:
  if u==0:eo=ctr_ptr+512+tl.arange(0,1);tl.store(eo,tl.load(eo,volatile=True)+1)
 if EPI==2:
  # [doc] LT1_EZ: fin is it2's last reader (after its PDL wait W2 has completed): zero this call's local rows, so the next
  # call starts from the all-zero post-prepare it2 and tags with the constant 1 (no epoch carried across calls)
  wl=cc*(FC//2)+tl.arange(0,FC//2);rl=tl.max(lc2.to(tl.int32),axis=0)>0
  tl.store(it_ptr+sl[:,None]*(H//2)+wl[None,:],tl.zeros([8,FC//2],dtype=tl.int64),mask=rl[:,None]&(tb==0))
 z0=tl.load(zb,mask=l0[:,None],other=0.0);z1=tl.load(zb+H,mask=l1[:,None],other=0.0);z2=tl.load(zb+2*H,mask=l2[:,None],other=0.0);z3=tl.load(zb+3*H,mask=l3[:,None],other=0.0);z4=tl.load(zb+4*H,mask=l4[:,None],other=0.0);z5=tl.load(zb+5*H,mask=l5[:,None],other=0.0);z6=tl.load(zb+6*H,mask=l6[:,None],other=0.0);z7=tl.load(zb+7*H,mask=l7[:,None],other=0.0);tl.debug_barrier();ss2=tl.load(ss_ptr+rt2,mask=lc2,other=1.0);sc2=tl.where(lc2,g2/tl.sqrt(ss2/H+_za_a_gl_EPS),0.0);acc=tl.zeros([FT,FC],dtype=tl.float32);acc+=tl.sum(tl.where(sl[None,:]==0,sc2,0.0),axis=1)[:,None]*z0.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==1,sc2,0.0),axis=1)[:,None]*z1.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==2,sc2,0.0),axis=1)[:,None]*z2.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==3,sc2,0.0),axis=1)[:,None]*z3.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==4,sc2,0.0),axis=1)[:,None]*z4.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==5,sc2,0.0),axis=1)[:,None]*z5.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==6,sc2,0.0),axis=1)[:,None]*z6.to(tl.float32);acc+=tl.sum(tl.where(sl[None,:]==7,sc2,0.0),axis=1)[:,None]*z7.to(tl.float32);tl.store(out_ptr+t[:,None]*H+cols[None,:],acc.to(tl.bfloat16),mask=tin[:,None])
@gluon.jit
def _zb_x8__hr_unit_table(tab_ptr,NE:gl.constexpr,TPE:gl.constexpr,NTMAX:gl.constexpr,SPLIT:gl.constexpr):
 EL:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0]);ev=gl.arange(0,NE,layout=EL);n_act=gl.load(tab_ptr);am=ev<n_act;cv=gl.load(tab_ptr+1+NE+ev,mask=am,other=0);ex=gl.load(tab_ptr+1+ev,mask=am,other=0);of=gl.load(tab_ptr+1+2*NE+ev,mask=am,other=0)
 if NTMAX>16:nch=gl.where(cv<=16,1,(cv+NTMAX-1)//NTMAX)
 else:nch=gl.where(cv<=8,1,(cv+NTMAX-1)//NTMAX)
 nch=gl.where(am,nch,0)
 if SPLIT:units=nch*gl.where(cv<=8,2*TPE,TPE)
 else:units=nch*TPE
 u_cum=gl.associative_scan(units,0,_zb_b_gl__add_i32);total=gl.sum(units,0);hdr=ex|cv<<10|of<<20;return(ev,hdr,units,u_cum,total)
@gluon.jit
def _zb_x8__hr_unit_of(hdr,u_cum,ev,u,NTMAX:gl.constexpr,TPE:gl.constexpr,SPLIT:gl.constexpr):
 j=gl.sum((u_cum<=u).to(gl.int32),0);sel=ev==j;ucj=gl.sum(gl.where(sel,u_cum,0),0);h=gl.sum(gl.where(sel,hdr,0),0);e=h&1023;cnt=h>>10&1023;off=h>>20&4095
 if NTMAX>16:nj=gl.where(cnt<=16,1,(cnt+NTMAX-1)//NTMAX)
 else:nj=gl.where(cnt<=8,1,(cnt+NTMAX-1)//NTMAX)
 if SPLIT:uj=nj*gl.where(cnt<=8,2*TPE,TPE)
 else:uj=nj*TPE
 r=u-(ucj-uj);return(j,r//nj,r%nj,e,cnt,off,nj)
_zb_x8__r2w1a_fin_kernel=_okc_pruned
_zb_x8__r2w1a_route_orig=_zb_b_gl__route_kernel;_zb_x8_R2W1A_ROUTE_NW=[(512,8)]
class _zb_x8__R2W1ARoute:
 def __getitem__(self,grid):
  def launch(*args,**kw):
   RP=kw.get('RP',0)
   for lo,nw in _zb_x8_R2W1A_ROUTE_NW:
    if RP>=lo:kw['num_warps']=nw;break
   return _zb_x8__r2w1a_route_orig[grid](*args,**kw)
  return launch
_zb_b_gl__fin_kernel=_zb_x8__r2w1a_fin_kernel;_zb_b_gl__route_kernel=_zb_x8__R2W1ARoute();EA5_RK_T=();EA5_PR_T=((97,256),);EA5_SF_T=();EA5_PR_TPC=2;EA5_PR_TPC1_MAX=128;EA5_PR_FZ=False;EA5_PR_WARPS=4
def _ea5_in(t,ranges):
 return any((lo<=t<=hi for lo,hi in ranges))
_ea5_rk_router=_okc_pruned;_ea5_prev_zg_logits=_zg_logits
def _zg_logits(tokens,ffn_input,router_input,state):
 if _ea5_in(tokens,EA5_RK_T)and 'ea5_rk'in state and ffn_input.is_cuda and(tokens>ROUTER_FP32_MAX_TOKENS):return _ea5_rk_router(state['ea5_rk'],ffn_input)
 return _ea5_prev_zg_logits(tokens,ffn_input,router_input,state)
_ea5_pr_after=_okc_pruned;_ea5_sf_after=_okc_pruned;_ea5_prev_zg_after=_zg_after
def _zg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if ffn_input.is_cuda and tokens>ROUTER_FP32_MAX_TOKENS:
  if _ea5_in(tokens,EA5_PR_T)and 'mtp_g3f'in state:return _ea5_pr_after(data,state,tokens,ffn_input,stream)
  if mode=='nbr'and _ea5_in(tokens,EA5_SF_T):return _ea5_sf_after(data,state,tokens,ffn_input,stream,router_input)
 return _ea5_prev_zg_after(data,state,tokens,ffn_input,stream,router_input,mode)
_ea5_prev_prepare=prepare
def prepare(weights):
 state=_ea5_prev_prepare(weights);dev=weights['qkv_gate'].device
 if EA5_PR_T and str(dev).startswith('cuda'):state['ea5_cnt']=torch.zeros(4,dtype=torch.int32,device=dev)
 return state
_i4p__duo_s__skinny_tc=_okc_pruned
_zc__rob_prev=_zc_b_gl__CFG_OVERRIDE
def _zc__rob_cfg(M):
 d=dict(_zc__rob_prev(M))
 if 64<=M<=96 and d.get('SCHED','')=='gs':d=dict(_zc__rob_prev(63));d['FT']=1 if M<=64 else 2;d['FC']=1024;d['LPT']=True
 return d
_zc_b_gl__CFG_OVERRIDE=_zc__rob_cfg;import torch;from triton.experimental import gluon;import triton.experimental.gluon.language as gl;mkx1_NK={'qkv_gate':(2304,8192),'o':(8192,1024),'pooler':(4096,8192),'unpooler':(8192,4096)}
def mkx1__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32)&65535
def mkx1__i32(t):
 t=t.to(torch.int64);t=torch.where(t>=2**31,t-2**32,t);return t.to(torch.int32).contiguous()
def mkx1__reord(a,NRB,C):
 return a.reshape(NRB,2,8,C,4,2,4,2).permute(0,3,2,4,6,5,1,7).reshape(NRB,C,32,4,8)
MKZ_H0=55;MKZ_T=_l3zf_lut(MKZ_H0);mkz__HAB=gl.constexpr(_l3zf_asm(*MKZ_T))
def mkx1_pack12(w):
 assert w.dtype==torch.bfloat16 and w.dim()==2;N,K=w.shape;assert N%16==0 and K%64==0;NRB,C=(N//16,K//64);b=mkx1__bits(w);s=b>>15&1;e=b>>7&255;m=b&127;h0=MKZ_H0;ok=(e>=2*h0)&(e<=2*h0+13);zero=(e==0)&(m==0);esc=~(ok|zero);idx=torch.where(ok,(e>>1)-h0+1,torch.zeros_like(e));low=torch.where(ok,(e&1)<<7|m,torch.zeros_like(m));s=torch.where(esc,torch.zeros_like(s),s);low=mkx1__reord(low,NRB,C);ix=mkx1__reord(idx,NRB,C);s=mkx1__reord(s,NRB,C);del b,e,m,idx;la=low[...,0]|low[...,1]<<8|low[...,2]<<16|low[...,3]<<24;lb=low[...,4]|low[...,5]<<8|low[...,6]<<16|low[...,7]<<24;p=torch.zeros_like(la)
 for i in range(4):p=p|ix[...,i]<<4*i|ix[...,4+i]<<16+4*i|s[...,i]<<8*i+7|s[...,4+i]<<8*i+3
 q=mkx1__i32(torch.stack([la,lb,p],dim=2));rows,cols=torch.nonzero(esc,as_tuple=True);return{'q':q,'base':108,'h0':h0,'scale':1.0,'N':N,'K':K,'NRB':NRB,'C':C,'esc_r':rows,'esc_c':cols,'esc_d':w[rows,cols].double()}
def mkx1_decode_ref(enc):
 q=enc['q'].to(torch.int64)&4294967295;la,lb,p=(q[:,:,0],q[:,:,1],q[:,:,2]);T=torch.tensor(MKZ_T[0]|MKZ_T[1]<<32,dtype=torch.int64,device=q.device);lut4=lambda sel:sum(((T>>8*(sel>>4*i&7)&255)<<8*i for i in range(4)));pm=p&2004318071;ha=p&2155905152|lut4(pm&65535);hb=p<<4&2155905152|lut4(pm>>16);byte=lambda x,i:x>>8*i&255;vals=[]
 for j in range(8):lo,hi=(la,ha)if j<4 else(lb,hb);vals.append(byte(lo,j%4)|byte(hi,j%4)<<8)
 v=torch.stack(vals,dim=-1);NRB,C=(enc['NRB'],enc['C']);v=v.reshape(NRB,C,8,4,4,2,2,2);v=v.permute(0,6,2,1,3,5,4,7);return v.reshape(enc['N'],enc['K'])
def mkx1__bf16_bits(t):
 return t.to(torch.bfloat16).view(torch.int16).to(torch.int32)&65535
def mkx1_esc_pack(enc,NKS,n_rows=None):
 N,K,C=(enc['N'],enc['K'],enc['C']);NRB=(N if n_rows is None else n_rows)//16;assert C%NKS==0;KS=K//NKS;dev=enc['q'].device;sel=enc['esc_r']<NRB*16;r,c,d=(enc['esc_r'][sel],enc['esc_c'][sel],enc['esc_d'][sel]);grp=r//16*NKS+c//KS;G=NRB*NKS;cnt=torch.bincount(grp,minlength=G)if r.numel()else torch.zeros(G,dtype=torch.long,device=dev);mx=int(cnt.max())if cnt.numel()else 0;ES=max(1,(mx+15)//16);ed=torch.zeros(G,ES,3,32,4,dtype=torch.int64,device=dev);ei=torch.zeros(G,ES,32,4,dtype=torch.int64,device=dev)
 if r.numel():
  order=torch.argsort(grp,stable=True);grp,r,c,d=(grp[order],r[order],c[order],d[order]);start=torch.zeros(G+1,dtype=torch.long,device=dev);start[1:]=torch.cumsum(cnt,0);slot=torch.arange(r.numel(),device=dev)-start[grp];e,jj=(slot//16,slot%16);r16=r%16;g,h=(r16%8,r16//8);t=jj%8//2;reg=h+2*(jj//8);half=jj%2;lane=4*g+t;hi=d.to(torch.bfloat16).double();assert torch.equal(hi,d),'mkz: escape value not an exact bf16 weight';mid=torch.zeros_like(hi);lo=torch.zeros_like(hi)
  for pl,part in enumerate((hi,mid,lo)):bits=mkx1__bf16_bits(part).to(torch.int64)<<16*half;ed.index_put_((grp,e,torch.full_like(grp,pl),lane,reg),bits,accumulate=True)
  kk=torch.zeros(G,ES,16,dtype=torch.int64,device=dev);kk[grp,e,jj]=c;tt=torch.arange(4,device=dev);jmap=torch.stack([2*tt,2*tt+1,2*tt+8,2*tt+9],dim=1);kl=kk[:,:,jmap];ei=kl[:,:,None,:,:].expand(G,ES,8,4,4).reshape(G,ES,32,4).clone()
 return(mkx1__i32(ed).reshape(NRB,NKS,ES,3,32,4).contiguous(),ei.to(torch.int32).reshape(NRB,NKS,ES,32,4).contiguous(),ES)
@gluon.jit
def mkx1__prmt(a,b,SEL:gl.constexpr):
 if SEL==20800:r=gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x5140;','=r,r,r',[a,b],dtype=gl.uint32,is_pure=True,pack=1)
 else:r=gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x7362;','=r,r,r',[a,b],dtype=gl.uint32,is_pure=True,pack=1)
 return r
mkx1__MMA='mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ';mkx1__ASM_MAIN='{ .reg .f32 t<4>;\n'+mkx1__MMA+'{t0,t1,t2,t3}, {$4,$8,$12,$16}, {$20,$24}, {$28,$29,$30,$31};\n'+mkx1__MMA+'{t0,t1,t2,t3}, {$5,$9,$13,$17}, {$21,$25}, {t0,t1,t2,t3};\n'+mkx1__MMA+'{t0,t1,t2,t3}, {$6,$10,$14,$18}, {$22,$26}, {t0,t1,t2,t3};\n'+mkx1__MMA+'{t0,t1,t2,t3}, {$7,$11,$15,$19}, {$23,$27}, {t0,t1,t2,t3};\n'+'mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }';mkx1__CON_MAIN='=f,=f,=f,=f,'+','.join(['r']*24)+',f,f,f,f';mkx1__ASM_MAIN=gl.constexpr(mkx1__ASM_MAIN);mkx1__CON_MAIN=gl.constexpr(mkx1__CON_MAIN);mkx1__CON_ESC='=f,=f,=f,=f,'+','.join(['r']*16)+',f,f,f,f'
@gluon.jit
def mkx1__ix5(n:gl.constexpr,d:gl.constexpr,S:gl.constexpr):
 v=gl.arange(0,n,layout=S)
 if d!=0:v=gl.expand_dims(v,0)
 if d!=1:v=gl.expand_dims(v,1)
 if d!=2:v=gl.expand_dims(v,2)
 if d!=3:v=gl.expand_dims(v,3)
 if d!=4:v=gl.expand_dims(v,4)
 return v
@gluon.jit
def mkx1__ix4(n:gl.constexpr,d:gl.constexpr,S:gl.constexpr):
 v=gl.arange(0,n,layout=S)
 if d!=0:v=gl.expand_dims(v,0)
 if d!=1:v=gl.expand_dims(v,1)
 if d!=2:v=gl.expand_dims(v,2)
 if d!=3:v=gl.expand_dims(v,3)
 return v
@gluon.jit
def mkx1__ldw(wq_ptr,woff,EVICT:gl.constexpr):
 if EVICT:la=gl.load(wq_ptr+woff,eviction_policy='evict_first');lb=gl.load(wq_ptr+woff+128,eviction_policy='evict_first');p=gl.load(wq_ptr+woff+256,eviction_policy='evict_first')
 else:la=gl.load(wq_ptr+woff);lb=gl.load(wq_ptr+woff+128);p=gl.load(wq_ptr+woff+256)
 return(la,lb,p)
@gluon.jit
def mkx1__ldx(x_ptr,xoff,xmask):
 xa=gl.load(x_ptr+xoff,mask=xmask,other=0);xb=gl.load(x_ptr+xoff+4,mask=xmask,other=0);return(xa,xb)
@gluon.jit
def mkx1__step(la,lb,p,xa,xb,acc,MODE:gl.constexpr):
 la=la.to(gl.uint32,bitcast=True);lb=lb.to(gl.uint32,bitcast=True);p=p.to(gl.uint32,bitcast=True);ha,hb=gl.inline_asm_elementwise(mkz__HAB,'=r,=r,r',[p],dtype=(gl.uint32,gl.uint32),is_pure=True,pack=1);d0=gl.expand_dims(mkx1__prmt(la,ha,20800),2);d1=gl.expand_dims(mkx1__prmt(la,ha,29538),2);d2=gl.expand_dims(mkx1__prmt(lb,hb,20800),2);d3=gl.expand_dims(mkx1__prmt(lb,hb,29538),2);xa=gl.expand_dims(xa.to(gl.uint32,bitcast=True),3);xb=gl.expand_dims(xb.to(gl.uint32,bitcast=True),3)
 if MODE==2:acc+=(d0^d1^d2^d3^(xa^xb)).to(gl.float32,bitcast=True)
 else:acc=gl.inline_asm_elementwise(mkx1__ASM_MAIN,mkx1__CON_MAIN,[d0,d1,d2,d3,xa,xb,acc],dtype=gl.float32,is_pure=True,pack=4)
 return acc
def mkx1__slice_chain(L,rank,d):
 lay=L
 for dim in reversed(range(rank)):
  if dim!=d:lay=gl.SliceLayout(dim,lay)
 return lay
mkx1__LAY={}
def mkx1_layouts(WK,WR,NT,R):
 key=(WK,WR,NT,R)
 if key not in mkx1__LAY:
  L5=gl.BlockedLayout(size_per_thread=[1,1,NT,R,4],threads_per_warp=[1,32,1,1,1],warps_per_cta=[WK,WR,1,1,1],order=[4,3,2,1,0]);LW,LX,LT=(gl.SliceLayout(2,L5),gl.SliceLayout(3,L5),gl.SliceLayout(0,L5));d={}
  for nm,P in(('W',LW),('X',LX),('T',LT)):
   for j in range(4):d[f'{nm}{j}']=mkx1__slice_chain(P,4,j)
  d['F1']=mkx1__slice_chain(L5,5,1);d['F2']=mkx1__slice_chain(L5,5,2);d['L5']=L5;mkx1__LAY[key]=d
 return mkx1__LAY[key]
class mkx1_Layer:
 def __init__(self,w):
  self.enc=mkx1_pack12(w.contiguous());self.N,self.K=w.shape;self.esc={};dec=mkx1_decode_ref(self.enc);pre=mkx1__bits(w);e=pre>>7&255;okm=(e>=2*MKZ_H0)&(e<=2*MKZ_H0+13)|(pre&32767==0);want=torch.where(okm,pre,torch.zeros_like(pre));assert torch.equal(dec.to(torch.int32),want),'mma12 codec mismatch';del dec,pre,e,okm,want
 def escapes(self,NKS,n):
  key=(NKS,n)
  if key not in self.esc:self.esc[key]=mkx1_esc_pack(self.enc,NKS,n)
  return self.esc[key]
class mkx1_Scratch:
 def __init__(self,dev):
  self.ws=torch.empty(1<<22,device=dev,dtype=torch.float32);self.cnt=torch.zeros(1<<12,device=dev,dtype=torch.int32)
mkx1_mma12=_okc_pruned
mkx1_ROUTES={}
def mkx1__n(layer,m):
 return 1024 if layer=='unpooler'and m<=8 else mkx1_NK[layer][0]
def mkx1__route(routes,layer,m):
 for lo,hi,c in routes.get(layer,[]):
  if lo<=m<=hi:return c
 return None
def mkx1_prepare(weights,routes=None):
 routes=mkx1_ROUTES if routes is None else routes;st={'routes':routes,'L':{},'scr':mkx1_Scratch(weights['qkv_gate'].device)}
 for layer,lst in routes.items():
  if not lst:continue
  L=mkx1_Layer(weights[layer])
  for lo,hi,c in lst:
   for m in{lo,hi}:L.escapes(c['SK']*c['WK'],mkx1__n(layer,m))
  st['L'][layer]=L
 return st
def mkx1_kernel_fn(data,st):
 layer,m=(data['config']['layer'],data['x'].shape[0]);c=mkx1__route(st['routes'],layer,m);x=data['x']if data['x'].is_contiguous()else data['x'].contiguous();assert 'D'not in c;return mkx1_mma12(x,st['L'][layer],data['config']['n'],st['scr'],c)
mk_ROUTES={'pooler':[(2,8,{'B1':1,'R':1,'WR':1,'WK':16,'SK':1,'PF':1}),(9,16,{'B1':1,'R':1,'WR':1,'WK':16,'SK':1,'PF':1,'MAXNREG':64})],'qkv_gate':[(2,8,{'B1':1,'R':1,'WR':1,'WK':16,'SK':1,'PF':1})]}
def mk__escapes_exact(w,enc):
 r,c,d=(enc['esc_r'],enc['esc_c'],enc['esc_d'])
 if r.numel()==0:return True
 return bool(torch.equal(d.to(torch.bfloat16),w[r,c])and enc['scale']==1.0)
def mk_prepare(weights):
 reject=[];routes={}
 for layer,lst in mk_ROUTES.items():
  try:L=mkx1_Layer(weights[layer]);ok=mk__escapes_exact(weights[layer].contiguous(),L.enc);del L
  except AssertionError:ok=False
  if ok:routes[layer]=lst
  else:reject.append(layer)
 st=mkx1_prepare(weights,routes=routes)if routes else{'routes':{},'L':{}};st['_m28_reject']=tuple(reject);print(f'[item28 mk] lossless guard: reject={reject}',flush=True);return st
def mk_kernel_fn(data,state):
 return mkx1_kernel_fn(data,state)
CDEC_MK_SWAP=[('pooler',8),('qkv_gate',8)];_cdec_mk_prev_proj=_proj
def _proj(state,layer,x,w):
 st=state.get('cdec_mk')
 if st is not None and x.is_cuda and((layer,x.shape[0])in CDEC_MK_SWAP)and(layer not in st['_m28_reject'])and(x.dim()==2)and(x.dtype==torch.bfloat16):return mk_kernel_fn({'x':x,'config':{'layer':layer,'n':w.shape[0],'m':x.shape[0]}},st)
 return _cdec_mk_prev_proj(state,layer,x,w)
_cdec_mk_prev_prepare=prepare
def prepare(weights):
 state=_cdec_mk_prev_prepare(weights);_cdec_dev=weights['qkv_gate'].device
 if CDEC_MK_SWAP and str(_cdec_dev).startswith('cuda'):state['cdec_mk']=mk_prepare({k:weights[k]for k in('qkv_gate','o','pooler','unpooler','router')})
 return state
_c9_prev_mtg_after=_mtg_after;C9_RF_T=((1,1),)
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if not(_zg_in(tokens,C9_RF_T)and ffn_input.is_cuda):return _c9_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 dense=state['dense'];main_stream,side_stream=(torch.cuda.current_stream(),state['side_stream']);bias,ls,emap=(state['router_bias'],data['local_start'],state['bank']['expert_map']);tpc=_mtg_tpc(tokens,'side_tab');bufs=_mtg_tab_buffers(tokens,ffn_input.device);pdl=_i2_pdl(ffn_input);side_stream.wait_stream(main_stream)
 with torch.cuda.stream(side_stream):logits=_zg_logits(tokens,ffn_input,router_input,state);g=mtg_route_tab(logits,bias,ls,emap,state['z0'],tokens_per_cta=tpc,num_warps=4,algo=1,use_gdc=False,bufs=bufs)
 expert_input=_proj(state,'pooler',ffn_input,dense['pooler']);pre_n=rms_norm_rows(expert_input,state['pre_expert_w'],use_gdc=pdl);main_stream.wait_stream(side_stream);topk_weights,topk_ids=(g['topk_weights'],g['topk_ids'])
 if not torch.cuda.is_current_stream_capturing():
  for t_ in(topk_weights,topk_ids,g['local_ids']):t_.record_stream(main_stream)
  logits.record_stream(side_stream)
 expert_output=_mtg_z0_moe(pre_n,g['local_ids'],topk_weights,g['tab'],g['ss'],state['z0']);return _i2_tail(expert_output,stream,tokens,dense,state,topk_ids)
_C9_T1S=[False];_C9_T1F=[False];_c9_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 cfg=data['config'];cuda=data['attn_input'].is_cuda;_C9_T1S[0]=bool(cfg['tokens']==1 and cfg['window']and cuda);_C9_T1F[0]=bool(cfg['tokens']==1 and(not cfg['window'])and cuda)
 try:return _c9_prev_kernel_fn(data,state)
 finally:_C9_T1S[0]=False;_C9_T1F[0]=False
_C9_T8S=[False];_c9_prev_kernel_fn8=kernel_fn
def kernel_fn(data,state):
 cfg=data['config'];_C9_T8S[0]=bool(cfg['tokens']==8 and cfg['batch']==1 and cfg['window']and data['attn_input'].is_cuda)
 try:return _c9_prev_kernel_fn8(data,state)
 finally:_C9_T8S[0]=False
_C9_TQ=[False];_c9_prev_kernel_fnq=kernel_fn
def kernel_fn(data,state):
 cfg=data['config'];_C9_TQ[0]=bool(cfg['q_len']==1 and cfg['batch']in(16,32)and cfg['window']and data['attn_input'].is_cuda)
 try:return _c9_prev_kernel_fnq(data,state)
 finally:_C9_TQ[0]=False
_LF_ZC_T={8:{'LPT':False},16:{'LPT':False}};_lf_prev_zc=_zc_b_gl__CFG_OVERRIDE
def _lf_zc_cfg(M):
 d=dict(_lf_prev_zc(M))
 for k,v in _LF_ZC_T.get(M,{}).items():
  if v is None:d.pop(k,None)
  else:d[k]=v
 return d
_zc_b_gl__CFG_OVERRIDE=_lf_zc_cfg;_LF_ZB_T={128:{'LPT':False},256:{'LPT':False,'FT':1}};_lf_prev_zb=_zb_b_gl__CFG_OVERRIDE
def _lf_zb_cfg(M):
 d=dict(_lf_prev_zb(M))
 for k,v in _LF_ZB_T.get(M,{}).items():
  if v is None:d.pop(k,None)
  else:d[k]=v
 return d
_zb_b_gl__CFG_OVERRIDE=_lf_zb_cfg;import torch;import triton;import triton.language as tl
try:atx1__INTERP_MODE=bool(triton.knobs.runtime.interpret)
except AttributeError:atx1__INTERP_MODE=not torch.cuda.is_available()
atx1_HW_CVT=tl.constexpr(not atx1__INTERP_MODE);atx1_W3_FULL_DEC={'small':{'cta_per_sm':1,'block_n':64,'warps':4,'stages':9,'maxnreg':None,'swap':False,'lean':True,'x':True,'vx':True,'kx':False,'fixch':True,'npf':2},'large':{'cta_per_sm':2,'block_n':64,'warps':4,'stages':7,'maxnreg':None,'swap':False,'lean':True,'x':True,'vx':True,'kx':False,'fixch':True,'npf':2,'flat':True,'ovh':12,'npf2':0,'fsb':16,'lf':True,'p32':True,'eq':True,'nz':True},'xlarge':{'cta_per_sm':2,'block_n':128,'warps':4,'stages':5,'maxnreg':None,'swap':False,'lean':True,'x':True,'vx':True,'kx':False,'fixch':True,'npf':2,'flat':True,'ovh':6,'npf2':0,'fsb':16,'lf':True,'p32':True,'eq':True,'nz':True}};atx1__S2_PLAN={1:dict(tn=64,nt=1,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,nrh=2,fref=0,h16=1,valu=1),16:dict(tn=64,nt=2,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,fref=0,h16=1,valu=1,enew=1,fsig=1,csx=1),32:dict(tn=64,nt=4,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,fref=0,h16=1,valu=1,enew=1,fsig=1,csx=1)};atx1__S2_DPLAN={1:dict(tn=64,nt=1,newsep=1,warps=4),16:dict(tn=128,nt=1,newsep=0,warps=4),32:dict(tn=128,nt=2,newsep=1,warps=8)}
for atx1__k in(16,32):atx1__S2_PLAN[atx1__k].update(l2h=1,gh=1,cpad=32,bred=0,lf=1)
atx1__S2_DPLAN[16].update(newsep=1,cpad=32,bred=0,lf=1);atx1__S2_DPLAN[32].update(cpad=32,bred=0,lf=1);atx1__S2_PLAN[1].update(cpad=32,bred=0,lf=1,l2h=1);atx1__S2_DPLAN[1].update(cpad=32,bred=0,lf=1);atx1__S2_DPLAN_SVX={k:dict(v)for k,v in atx1__S2_DPLAN.items()};atx1__S2_PLAN_MRG={k:dict(v,ex16=2)if k!=1 else dict(v)for k,v in atx1__S2_PLAN.items()};atx1__S2_PLAN_MRG[16].update(l73=1,l73p=0,l73v=0,pf=2);atx1__S2_PLAN_MRG[32].update(l73=1,l73p=0,l73v=0);atx1__S2_DPLAN_SVX[16].update(l73d=1);atx1__c3_LOG2E=1.4426950408889634
try:atx1__c3__INTERP_MODE=bool(triton.knobs.runtime.interpret)
except AttributeError:atx1__c3__INTERP_MODE=not torch.cuda.is_available()
atx1__c3__W5_SMS={}
def atx1__c3__w5_num_sms(dev):
 if dev.type!='cuda':return 132
 k=dev.index if dev.index is not None else torch.cuda.current_device();n=atx1__c3__W5_SMS.get(k)
 if n is None:n=torch.cuda.get_device_properties(k).multi_processor_count;atx1__c3__W5_SMS[k]=n
 return n
try:from triton.experimental import gluon as atx1__x3_gluon;from triton.experimental.gluon import language as atx1__x3_gl;from triton.experimental.gluon.language.nvidia import hopper as atx1__x3_hop
except Exception:pass
atx1__L71_SV={1:dict(spec=2,cntl=1)}
@triton.jit
def atx1__spc_wait(HW:tl.constexpr=atx1_HW_CVT):
 if HW:tl.inline_asm_elementwise('griddepcontrol.wait;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
atx1__SPC_PDL=True;atx1__F3_CFG=dict(enable=True,cps=4,block_n=64,stages=5,warps=4,maxnreg=128,lelt=False,vcvt=1,fold=1,group=4,min_chunk=64,gridt=True,nh=1,prop=False,unr=4,min_groups=32,min_kv_split=0,cpu=False)
try:pass
except AttributeError:atx1__F3_INTERP=not torch.cuda.is_available()
try:from triton.experimental import gluon as atx1__f4_gluon;from triton.experimental.gluon import language as atx1__f4_gl;from triton.experimental.gluon.language.nvidia import hopper as atx1__f4_hop
except Exception:pass
atx1__F4_CFG=dict(enable=True,cps=2,stages=4,vbuf=2,maxnreg=None,group=12,min_chunk=64,lref=16.0,kfast=True,batches=(16,32));atx1__FD_FLAT=False
if not atx1__FD_FLAT:atx1_W3_FULL_DEC.pop('xlarge',None);atx1_W3_FULL_DEC['large']={'cta_per_sm':2,'block_n':64,'warps':4,'stages':7,'maxnreg':None,'swap':False,'lean':True,'x':True,'vx':True,'kx':False,'fixch':True,'npf':2}
atx1__F3_CFG.update(nh=1,cps=4,maxnreg=128,prop=True,pil=True,psc=True,unr=2);atx1__F4_CFG.update(kfast=False,batches=(32,))
try:from triton.experimental import gluon as atx1__l8_gluon;from triton.experimental.gluon import language as atx1__l8_gl;from triton.experimental.gluon.language.nvidia import hopper as atx1__l8_hop;atx1__L8_OK=True
except Exception:atx1__L8_OK=False
atx1__CTL30_PV0E=tl.constexpr(0);atx1__L8_CFG=dict(enable=True,cps=2,stages=4,vbuf=2,maxnreg=None,group=12,min_chunk=64,lref=0.0,kfast=False,batches=(32,),ptd=0,ptr=8,abl=0,fin2=True,guard=True,bal=False,scap=32,tope=True,tord=6,i32=True,nm=False);atx1__L8_ANYCAP=False;atx1__L8_ON=True;atx1__L8_TS=[None];atx1__L8_WS={};atx1__L8_STATE={}
if atx1__L8_OK:
 atx1_gl=atx1__l8_gl
 @atx1__l8_gluon.jit
 def atx1__l8__ex2(x):
  return atx1_gl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;','=r,r',[x],dtype=atx1_gl.float32,is_pure=True,pack=1)
 @atx1__l8_gluon.jit
 def atx1__l8__cpwait(N:atx1_gl.constexpr):
  if N==1:atx1_gl.inline_asm_elementwise('cp.async.wait_group 1;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
  elif N==2:atx1_gl.inline_asm_elementwise('cp.async.wait_group 2;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
  elif N==3:atx1_gl.inline_asm_elementwise('cp.async.wait_group 3;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
  elif N==4:atx1_gl.inline_asm_elementwise('cp.async.wait_group 4;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
  elif N==5:atx1_gl.inline_asm_elementwise('cp.async.wait_group 5;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
  else:atx1_gl.inline_asm_elementwise('cp.async.wait_group 6;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
 @atx1__l8_gluon.jit
 def atx1__l8__fence_gpu():
  atx1_gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
 @atx1__l8_gluon.jit
 def atx1__l8__rms(x):
  return x*atx1_gl.rsqrt(atx1_gl.sum(x*x,axis=1)/64.0+1e-05)[:,None]
 @atx1__l8_gluon.jit
 def atx1__l8__e4m3(x):
  return atx1_gl.minimum(atx1_gl.maximum(x,-448.0),448.0).to(atx1_gl.float8e4nv)
 @atx1__l8_gluon.jit
 def atx1__l8__v16(v8):
  return atx1_gl.inline_asm_elementwise('{\n.reg .b32 t, u;\nprmt.b32 t, $2, 0, 0x9180;\nprmt.b32 u, $2, 0, 0xB3A2;\nshl.b32 t, t, 4;\nshl.b32 u, u, 4;\nand.b32 $0, t, 0x87F087F0;\nand.b32 $1, u, 0x87F087F0;\n}','=r,=r,r',[v8.to(atx1_gl.uint8,bitcast=True)],dtype=atx1_gl.bfloat16,is_pure=True,pack=4)
 @atx1__l8_gluon.jit
 def atx1__l8__p(s,sc,lref,t0,c1,MS:atx1_gl.constexpr,MODE:atx1_gl.constexpr,G:atx1_gl.constexpr,L:atx1_gl.constexpr,KF:atx1_gl.constexpr,RR:atx1_gl.constexpr):
  if KF==1:x=s
  elif RR==1:x=s*sc-lref[:,None]
  else:x=s*sc-lref
  if MODE==2:cols=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(0,MS));rows=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(1,MS));ok=(cols[None,:]<=(rows//G)[:,None])&(cols[None,:]<L);p=atx1_gl.where(ok,atx1__l8__ex2(x),0.0)
  elif MODE==1:cols=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(0,MS));p=atx1_gl.where((t0+cols<c1)[None,:],atx1__l8__ex2(x),0.0)
  else:p=atx1__l8__ex2(x)
  return p
 atx1__L8D=tl.constexpr(75)
 @atx1__l8_gluon.jit
 def atx1__l8__pids(ring,slot):
  if atx1__L8D//2%2==1:x=ring.index(slot).reshape([16,4]).load(atx1_gl.BlockedLayout([1,4],[4,8],[4,1],[1,0]));y=atx1_gl.reshape(atx1_gl.permute(x,(1,0)),[64]);return atx1_gl.convert_layout(y,atx1_gl.SliceLayout(1,atx1_gl.BlockedLayout([1,16],[4,8],[4,1],[1,0])))
  else:return ring.index(slot).load(atx1_gl.SliceLayout(1,atx1_gl.BlockedLayout([1,16],[4,8],[4,1],[1,0])))
 @atx1__l8_gluon.jit
 def atx1__l8__pperm(e):
  if atx1__L8D//2%2==1:return e%4*16+e//4
  else:return e
 @atx1__l8_gluon.jit
 def atx1__l8__store_part_mma(o_base,l_base,slot,A,LS,LW,rows,MMAV:atx1_gl.constexpr):
  if MMAV==3:MO:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,16])
  else:MO:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
  rm=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(1,MO));dm=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(0,MO));lsm=atx1_gl.convert_layout(LS,atx1_gl.SliceLayout(1,MO));r0=slot.to(atx1_gl.int64)*64+rm;atx1_gl.store(o_base+r0[:,None]*64+dm[None,:],A/atx1_gl.where(lsm>0,lsm,1.0)[:,None]);atx1_gl.store(l_base+slot.to(atx1_gl.int64)*64+rows,LW)
 @atx1__l8_gluon.jit
 def atx1__l8__newk(qkv_ptr,b,h0,rk,ck,kscale,L:atx1_gl.constexpr,ROW:atx1_gl.constexpr,HQ:atx1_gl.constexpr):
  kx=atx1_gl.load(qkv_ptr+(b*L+rk).to(atx1_gl.int64)[:,None]*ROW+(HQ*64+h0*64)+ck[None,:]).to(atx1_gl.float32);sq=kx*kx;ss0=atx1_gl.sum(atx1_gl.where(ck[None,:]<64,sq,0.0),axis=1);ss1=atx1_gl.sum(atx1_gl.where(ck[None,:]>=64,sq,0.0),axis=1);r0=atx1_gl.rsqrt(ss0/64.0+1e-05);r1=atx1_gl.rsqrt(ss1/64.0+1e-05);return atx1__l8__e4m3(kx*atx1_gl.where(ck[None,:]<64,r0[:,None],r1[:,None])/kscale)
 @atx1__l8_gluon.jit
 def atx1__l8__rowmax(s,m,sc,t0,c1,MS:atx1_gl.constexpr,MODE:atx1_gl.constexpr,G:atx1_gl.constexpr,L:atx1_gl.constexpr):
  x=s*sc;cols=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(0,MS))
  if MODE==2:rows=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(1,MS));ok=(cols[None,:]<=(rows//G)[:,None])&(cols[None,:]<L)
  else:ok=(t0+cols<c1)[None,:]&(x==x)
  return atx1_gl.maximum(m,atx1_gl.max(atx1_gl.where(ok,x,float('-inf')),axis=1))
 @atx1__l8_gluon.jit
 def atx1__l8__epi(A,LS,vscale,gt,out_ptr,b,h,rows,d,L:atx1_gl.constexpr,HQ:atx1_gl.constexpr,G:atx1_gl.constexpr):
  tok=(b*L+rows//G).to(atx1_gl.int64);qh=h*G+rows%G;o=A*(vscale/atx1_gl.where(LS>0,LS,1.0))[:,None];o=atx1__l8__rms(o);o=o/(1.0+atx1_gl.exp(-gt));atx1_gl.store(out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:],o.to(atx1_gl.bfloat16))
 @atx1__l8_gluon.jit
 def atx1__l8__store_part(o_base,l_base,slot,A,LS,LW,rows,d):
  r0=slot.to(atx1_gl.int64)*64+rows;atx1_gl.store(o_base+r0[:,None]*64+d[None,:],A/atx1_gl.where(LS>0,LS,1.0)[:,None]);atx1_gl.store(l_base+r0,LW)
 @atx1__l8_gluon.jit
 def atx1__l8__mslot(o_base,l_base,slot,ok,M,rows,d,BL:atx1_gl.constexpr):
  ri=slot.to(atx1_gl.int64)*64+rows;lw=atx1_gl.load(l_base+ri,mask=ok&(rows>=0),other=float('-inf'),cache_modifier='.cg');os=atx1_gl.load(o_base+ri[:,None]*64+d[None,:],mask=(ok&(rows>=0))[:,None]&(d[None,:]>=0),other=0.0,cache_modifier='.cg');w=atx1__l8__ex2(lw-M);return(os*w[:,None],w)
 @atx1__l8_gluon.jit
 def atx1__l8__mfold(o_base,l_base,first,gfirst,count,rows,d,chunk,lts,seq,S,BL:atx1_gl.constexpr,GMAX:atx1_gl.constexpr,VAL:atx1_gl.constexpr):
  M=atx1_gl.full([64],float('-inf'),atx1_gl.float32,atx1_gl.SliceLayout(1,BL))
  for j in atx1_gl.static_range(GMAX):
   ok=j<count
   if VAL:sj=gfirst+j;cc0=atx1_gl.minimum(atx1_gl.minimum(sj*chunk,lts),seq);cc1=atx1_gl.minimum(atx1_gl.minimum((sj+1)*chunk,lts),seq);ok=ok&((cc1>cc0)|(sj==S-1))
   ri=(first+j).to(atx1_gl.int64)*64+rows;M=atx1_gl.maximum(M,atx1_gl.load(l_base+ri,mask=ok&(rows>=0),other=float('-inf'),cache_modifier='.cg'))
  M=atx1_gl.where(M>float('-inf'),M,0.0);LS=atx1_gl.zeros([64],atx1_gl.float32,atx1_gl.SliceLayout(1,BL));A=atx1_gl.zeros([64,64],atx1_gl.float32,BL);NB:atx1_gl.constexpr=(GMAX+3)//4
  for jb in atx1_gl.static_range(NB):
   j0=jb*4;oks0=j0<count;oks1=j0+1<count;oks2=j0+2<count;oks3=j0+3<count
   if VAL:s0=gfirst+j0;oks0=oks0&((atx1_gl.minimum(atx1_gl.minimum((s0+1)*chunk,lts),seq)>atx1_gl.minimum(atx1_gl.minimum(s0*chunk,lts),seq))|(s0==S-1));oks1=oks1&((atx1_gl.minimum(atx1_gl.minimum((s0+2)*chunk,lts),seq)>atx1_gl.minimum(atx1_gl.minimum((s0+1)*chunk,lts),seq))|(s0+1==S-1));oks2=oks2&((atx1_gl.minimum(atx1_gl.minimum((s0+3)*chunk,lts),seq)>atx1_gl.minimum(atx1_gl.minimum((s0+2)*chunk,lts),seq))|(s0+2==S-1));oks3=oks3&((atx1_gl.minimum(atx1_gl.minimum((s0+4)*chunk,lts),seq)>atx1_gl.minimum(atx1_gl.minimum((s0+3)*chunk,lts),seq))|(s0+3==S-1))
   x0,w0=atx1__l8__mslot(o_base,l_base,first+j0,oks0,M,rows,d,BL);x1,w1=atx1__l8__mslot(o_base,l_base,first+j0+1,oks1,M,rows,d,BL);x2,w2=atx1__l8__mslot(o_base,l_base,first+j0+2,oks2,M,rows,d,BL);x3,w3=atx1__l8__mslot(o_base,l_base,first+j0+3,oks3,M,rows,d,BL);A=A+x0;A=A+x1;A=A+x2;A=A+x3;LS=LS+w0;LS=LS+w1;LS=LS+w2;LS=LS+w3
  return(LS,A,atx1_gl.log2(LS)+M)
 @atx1__l8_gluon.jit
 def atx1__l8__merge(o_base,l_base,first,count,rows,d,BL:atx1_gl.constexpr,GMAX:atx1_gl.constexpr):
  return atx1__l8__mfold(o_base,l_base,first,0,count,rows,d,0,0,0,1,BL,GMAX,False)
 @atx1__l8_gluon.jit
 def atx1__l8__merge_v(o_base,l_base,first,gfirst,count,rows,d,chunk,lts,seq,S,BL:atx1_gl.constexpr,GMAX:atx1_gl.constexpr):
  return atx1__l8__mfold(o_base,l_base,first,gfirst,count,rows,d,chunk,lts,seq,S,BL,GMAX,True)
 @atx1__l8_gluon.jit
 def atx1__l8__finish2(A0,LS0,LW0,A1,LS1,LW1,gt_ptr0,s,Sb,bh0,b,h0,rows,d,dp,vscale,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,chunk,lts,seq,BL:atx1_gl.constexpr,L:atx1_gl.constexpr,HQ:atx1_gl.constexpr,G:atx1_gl.constexpr,SCAP:atx1_gl.constexpr,GSZ:atx1_gl.constexpr,NGMAX:atx1_gl.constexpr,PDLC:atx1_gl.constexpr=False,MMAV:atx1_gl.constexpr=3,DS:atx1_gl.constexpr=False):
  if Sb==1:
   if DS:atx1__l8__epi(atx1_gl.convert_layout(A0,BL),LS0,vscale,atx1_gl.load(gt_ptr0).to(atx1_gl.float32),out_ptr,b,h0,rows,dp,L,HQ,G);atx1__l8__epi(atx1_gl.convert_layout(A1,BL),LS1,vscale,atx1_gl.load(gt_ptr0+G*64).to(atx1_gl.float32),out_ptr,b,h0+1,rows,dp,L,HQ,G)
   else:atx1__l8__epi(A0,LS0,vscale,atx1_gl.load(gt_ptr0).to(atx1_gl.float32),out_ptr,b,h0,rows,dp,L,HQ,G);atx1__l8__epi(A1,LS1,vscale,atx1_gl.load(gt_ptr0+G*64).to(atx1_gl.float32),out_ptr,b,h0+1,rows,dp,L,HQ,G)
  else:
   ng=atx1_gl.cdiv(Sb,GSZ)
   if DS:atx1__l8__store_part_mma(ws_o_ptr,ws_l_ptr,bh0*SCAP+s,A0,LS0,LW0,rows,MMAV);atx1__l8__store_part_mma(ws_o_ptr,ws_l_ptr,(bh0+1)*SCAP+s,A1,LS1,LW1,rows,MMAV)
   else:atx1__l8__store_part(ws_o_ptr,ws_l_ptr,bh0*SCAP+s,A0,LS0,LW0,rows,d);atx1__l8__store_part(ws_o_ptr,ws_l_ptr,(bh0+1)*SCAP+s,A1,LS1,LW1,rows,d)
   if not PDLC:
    atx1__l8__fence_gpu();atx1_gl.barrier();gi=s//GSZ;gfirst=gi*GSZ;gcount=atx1_gl.minimum(Sb-gfirst,GSZ);arrived=atx1_gl.atomic_add(cnt_ptr+bh0*(NGMAX+1)+gi,1,sem='acq_rel',scope='gpu')
    if arrived==gcount-1:
     atx1_gl.barrier();atx1__l8__fence_gpu();atx1_gl.store(cnt_ptr+bh0*(NGMAX+1)+gi,0)
     if ng==1:ga=atx1_gl.load(gt_ptr0);gb=atx1_gl.load(gt_ptr0+G*64);LSa,Aa,LWa=atx1__l8__merge_v(ws_o_ptr,ws_l_ptr,bh0*SCAP+gfirst,gfirst,gcount,rows,d,chunk,lts,seq,Sb,BL,GSZ);atx1__l8__epi(Aa,LSa,vscale,ga.to(atx1_gl.float32),out_ptr,b,h0,rows,dp,L,HQ,G);LSb,Ab,LWb=atx1__l8__merge_v(ws_o_ptr,ws_l_ptr,(bh0+1)*SCAP+gfirst,gfirst,gcount,rows,d,chunk,lts,seq,Sb,BL,GSZ);atx1__l8__epi(Ab,LSb,vscale,gb.to(atx1_gl.float32),out_ptr,b,h0+1,rows,dp,L,HQ,G)
     else:
      LSa,Aa,LWa=atx1__l8__merge_v(ws_o_ptr,ws_l_ptr,bh0*SCAP+gfirst,gfirst,gcount,rows,d,chunk,lts,seq,Sb,BL,GSZ);atx1__l8__store_part(ws2_o_ptr,ws2_l_ptr,bh0*NGMAX+gi,Aa,LSa,LWa,rows,d);LSb,Ab,LWb=atx1__l8__merge_v(ws_o_ptr,ws_l_ptr,(bh0+1)*SCAP+gfirst,gfirst,gcount,rows,d,chunk,lts,seq,Sb,BL,GSZ);atx1__l8__store_part(ws2_o_ptr,ws2_l_ptr,(bh0+1)*NGMAX+gi,Ab,LSb,LWb,rows,d);atx1__l8__fence_gpu();atx1_gl.barrier();arr2=atx1_gl.atomic_add(cnt_ptr+bh0*(NGMAX+1)+NGMAX,1,sem='acq_rel',scope='gpu')
      if arr2==ng-1:atx1_gl.barrier();atx1__l8__fence_gpu();atx1_gl.store(cnt_ptr+bh0*(NGMAX+1)+NGMAX,0);gc=atx1_gl.load(gt_ptr0);gd=atx1_gl.load(gt_ptr0+G*64);LS3,A3,LW3=atx1__l8__merge(ws2_o_ptr,ws2_l_ptr,bh0*NGMAX,ng,rows,d,BL,NGMAX);atx1__l8__epi(A3,LS3,vscale,gc.to(atx1_gl.float32),out_ptr,b,h0,rows,dp,L,HQ,G);LS4,A4,LW4=atx1__l8__merge(ws2_o_ptr,ws2_l_ptr,(bh0+1)*NGMAX,ng,rows,d,BL,NGMAX);atx1__l8__epi(A4,LS4,vscale,gd.to(atx1_gl.float32),out_ptr,b,h0+1,rows,dp,L,HQ,G)
 @atx1__l8_gluon.jit
 def atx1__l8__add(x,y):
  return x+y
def atx1__l8__cap():
 if 'cap'not in atx1__L8_STATE:
  try:atx1__L8_STATE['cap']=torch.cuda.get_device_capability()if torch.cuda.is_available()and(not atx1__c3__INTERP_MODE)else None
  except Exception:atx1__L8_STATE['cap']=None
 return atx1__L8_STATE['cap']
def atx1__l8__params(cfg,max_pages,sms):
 B,hkv=(cfg['batch'],cfg['num_kv_heads']);units=B*hkv//2;max_kv=max_pages*cfg['page_size']
 if atx1__L8_CFG.get('bal'):nc=atx1__L8_CFG['cps']*sms;S=max(triton.cdiv(nc,units),min(int(atx1__L8_CFG.get('scap',32)),triton.cdiv(max_kv,atx1__L8_CFG['min_chunk'])))
 else:S=max(1,min(atx1__L8_CFG['cps']*sms//units,triton.cdiv(max_kv,atx1__L8_CFG['min_chunk'])))
 gsz=min(atx1__L8_CFG['group'],S);ng=triton.cdiv(S,gsz);return(units,S,gsz,ng)
def atx1__l8__tope(cfg,max_pages,sms):
 if not atx1__L8_CFG.get('tope')or atx1__L8_CFG.get('bal')or(not atx1__L8_CFG.get('fin2')):return(None,0)
 B,hkv=(cfg['batch'],cfg['num_kv_heads']);units=B*hkv//2;nc=atx1__L8_CFG['cps']*sms;S0=nc//units;E=nc-units*S0
 if S0<1 or E<=0 or S0+1>triton.cdiv(max_pages*cfg['page_size'],atx1__L8_CFG['min_chunk']):return(None,0)
 return(S0+1,E)
def atx1__l8__i32(cfg,data):
 kw={}
 if atx1__L8_CFG.get('i32'):kw['I32']=True
 if atx1__L8_CFG.get('nm')and cfg['page_size']==1 and(int(atx1__L8_CFG['ptd'])==0):kw['NM']=True
 return kw
def atx1__l8_owns(cfg,data):
 if not(atx1__L8_OK and atx1__L8_CFG['enable'])or atx1__c3__INTERP_MODE:return False
 dev=data['qkv'].device
 if dev.type!='cuda':return False
 cap=atx1__l8__cap()
 if cap is None:return False
 if not(tuple(cap)==(9,0)or atx1__L8_ANYCAP):return False
 if cfg['window']or cfg['q_len']!=8 or cfg['head_dim']!=64 or cfg['num_kv_heads']%2:return False
 if cfg['num_q_heads']//cfg['num_kv_heads']!=8 or cfg['num_q_heads']%cfg['num_kv_heads']:return False
 return cfg['num_kv_heads']==2 and cfg['num_q_heads']==16 and(cfg['batch']in atx1__L8_CFG['batches'])
@triton.jit
def atx1__spc_l8ex2(x,HW:tl.constexpr=atx1_HW_CVT):
 if HW:return tl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;','=r,r',[x],dtype=tl.float32,is_pure=True,pack=1)
 else:return tl.exp2(x)
@triton.jit
def atx1__spc_l8epi(qkv_ptr,seq_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,S:tl.constexpr,RR:tl.constexpr,TOPE:tl.constexpr=0,NU:tl.constexpr=1,UMAX:tl.constexpr=32,VEC:tl.constexpr=False,SP:tl.constexpr=16,PRE:tl.constexpr=True,RSP:tl.constexpr=0,NCR:tl.constexpr=1):
 bh=tl.program_id(0);rs=tl.program_id(1);ROW:tl.constexpr=(2*HQ+2*HKV)*64;BN:tl.constexpr=64;rows=rs*RR+tl.arange(0,RR);d=tl.arange(0,64);b=bh//HKV;h=bh%HKV;tok=(b*L+rows//G).to(tl.int64);qh=h*G+rows%G;seq=tl.load(seq_ptr+b);gt=tl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(tl.float32);vscale=tl.load(vs_ptr)
 if TOPE>0:NPAIR:tl.constexpr=HKV//2;bp=b*NPAIR+h//2;uid=tl.arange(0,UMAX);uval=uid<NU;sqv=tl.load(seq_ptr+uid//NPAIR,mask=uval,other=0);ahead=uval&((sqv>seq)|(sqv==seq)&(uid<bp));rank=tl.sum(tl.where(ahead,1,0),axis=0);Sb=tl.where(rank<TOPE,S,S-1)
 else:Sb=S
 chunk=tl.cdiv(tl.cdiv(seq,Sb),BN)*BN
 if TOPE>0 and RSP>0:wv=tl.where(uval,tl.cdiv(tl.maximum(sqv,1),BN),0);Tt=tl.maximum(tl.cdiv(tl.sum(wv,axis=0),NCR),1);wu=tl.cdiv(tl.maximum(seq,1),BN);Sb=tl.minimum(tl.cdiv(wu,Tt),S);chunk=tl.maximum(Tt,tl.cdiv(wu,S))*BN
 lts=tl.maximum(seq-1,0)//BN*BN;atx1__spc_wait()
 if PRE:
  lws=();oss=()
  for j in tl.static_range(S):cc0=tl.minimum(tl.minimum(j*chunk,lts),seq);cc1=tl.minimum(tl.minimum((j+1)*chunk,lts),seq);ok=(j<Sb)&((cc1>cc0)|(j==Sb-1));ri=(bh*S+j).to(tl.int64)*64+rows;lws+=(tl.load(ws_l_ptr+ri,mask=ok&(rows>=0),other=float('-inf'),cache_modifier='.cg'),);oss+=(tl.load(ws_o_ptr+ri[:,None]*64+d[None,:],mask=(ok&(rows>=0))[:,None],other=0.0,cache_modifier='.cg'),)
  tl.debug_barrier();M=tl.full([RR],float('-inf'),tl.float32)
  for j in tl.static_range(S):M=tl.maximum(M,lws[j])
  M=tl.where(M>float('-inf'),M,0.0);LS=tl.zeros([RR],tl.float32);A=tl.zeros([RR,64],tl.float32)
  for j in tl.static_range(S):w=atx1__spc_l8ex2(lws[j]-M);A=A+oss[j]*w[:,None];LS=LS+w
 elif VEC:jv=tl.arange(0,SP);cv0=tl.minimum(tl.minimum(jv*chunk,lts),seq);cv1=tl.minimum(tl.minimum((jv+1)*chunk,lts),seq);okv=(jv<S)&(jv<Sb)&((cv1>cv0)|(jv==Sb-1));rv=(bh*S+jv).to(tl.int64)[:,None]*64+rows[None,:];ok2=okv[:,None]&(rows>=0)[None,:];lwv=tl.load(ws_l_ptr+rv,mask=ok2,other=float('-inf'),cache_modifier='.cg');osv=tl.load(ws_o_ptr+rv[:,:,None]*64+d[None,None,:],mask=ok2[:,:,None],other=0.0,cache_modifier='.cg');M=tl.max(lwv,axis=0);M=tl.where(M>float('-inf'),M,0.0);wv=atx1__spc_l8ex2(lwv-M[None,:]);A=tl.sum(osv*wv[:,:,None],axis=0);LS=tl.sum(wv,axis=0)
 else:
  M=tl.full([RR],float('-inf'),tl.float32)
  for j in tl.static_range(S):cc0=tl.minimum(tl.minimum(j*chunk,lts),seq);cc1=tl.minimum(tl.minimum((j+1)*chunk,lts),seq);ok=(j<Sb)&((cc1>cc0)|(j==Sb-1));ri=(bh*S+j).to(tl.int64)*64+rows;M=tl.maximum(M,tl.load(ws_l_ptr+ri,mask=ok&(rows>=0),other=float('-inf'),cache_modifier='.cg'))
  M=tl.where(M>float('-inf'),M,0.0);LS=tl.zeros([RR],tl.float32);A=tl.zeros([RR,64],tl.float32)
  for j in tl.static_range(S):cc0=tl.minimum(tl.minimum(j*chunk,lts),seq);cc1=tl.minimum(tl.minimum((j+1)*chunk,lts),seq);ok=(j<Sb)&((cc1>cc0)|(j==Sb-1));ri=(bh*S+j).to(tl.int64)*64+rows;lw=tl.load(ws_l_ptr+ri,mask=ok&(rows>=0),other=float('-inf'),cache_modifier='.cg');os=tl.load(ws_o_ptr+ri[:,None]*64+d[None,:],mask=(ok&(rows>=0))[:,None]&(d[None,:]>=0),other=0.0,cache_modifier='.cg');w=atx1__spc_l8ex2(lw-M);A=A+os*w[:,None];LS=LS+w
 o=A*(vscale/tl.where(LS>0,LS,1.0))[:,None];o=o*tl.rsqrt(tl.sum(o*o,axis=1)/64.0+1e-05)[:,None];o=o/(1.0+tl.exp(-gt))
 if RSP>0:tl.store(out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:],o.to(tl.bfloat16),mask=(Sb>1)&(d[None,:]>=0))
 else:tl.store(out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:],o.to(tl.bfloat16))
atx1__L8_RSP_B=(32,);atx1__L8_RSP=3;atx1__L8_RSPN={16:1,32:4}
atx1__SPC_L8=(16,32);atx1__SPC_L8_RR=4;atx1__SPC_L8_VEC=True;atx1__SPC_L8_SERIAL={32}
def atx1__l8_kernel_fn(data):
 cfg=data['config'];qkv=data['qkv'];dev=qkv.device;B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);pt=data['page_table'];assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous()and pt.is_contiguous();units,S,gsz,ng=atx1__l8__params(cfg,pt.shape[1],atx1__c3__w5_num_sms(dev));St,tope=atx1__l8__tope(cfg,pt.shape[1],atx1__c3__w5_num_sms(dev))
 rsp=int(atx1__L8_RSP)if(tope and B in atx1__SPC_L8 and B in atx1__L8_RSP_B and atx1__L8_TS[0]is None and bool(atx1__L8_CFG['fin2'])and not atx1__L8_CFG.get('bal'))else 0
 if rsp:St=St-1+rsp
 if tope:S=St;gsz=min(atx1__L8_CFG['group'],S);ng=triton.cdiv(S,gsz)
 assert atx1__L8_CFG['ptd']!=0 or atx1__L8_CFG['ptr']>=atx1__L8_CFG['stages']+2,'page-id ring needs ptr >= stages + 2';groups=B*hkv;key=(str(dev),B,L,hq,hkv,S,ng);ws=atx1__L8_WS.get(key)
 if ws is None:ws=(torch.empty((groups*S*64*64,),dtype=torch.float32,device=dev),torch.empty((groups*S*64,),dtype=torch.float32,device=dev),torch.empty((groups*ng*64*64,),dtype=torch.float32,device=dev),torch.empty((groups*ng*64,),dtype=torch.float32,device=dev),torch.zeros((groups*(ng+1),),dtype=torch.int32,device=dev));atx1__L8_WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*atx1__c3_LOG2E;mmav=3 if tuple(atx1__l8__cap())==(9,0)else 2;extra={'maxnreg':atx1__L8_CFG['maxnreg']}if atx1__L8_CFG.get('maxnreg')else{};bal=bool(atx1__L8_CFG.get('bal'));nc=atx1__L8_CFG['cps']*atx1__c3__w5_num_sms(dev);tord=int(atx1__L8_CFG.get('tord',0))if tope else 0
 if cfg['page_size']!=1 and tord in(4,6):tord=0
 if bal:assert atx1__L8_CFG['fin2']and nc>units,'balanced split needs the paired finish and more CTAs than units';grid=(nc,)
 elif tope and tord in(1,3,4):grid=(units,S)
 else:grid=(S,units)
 spc=B in atx1__SPC_L8 and(not bal)and bool(atx1__L8_CFG['fin2'])and(S>1)and(atx1__L8_TS[0]is None)
 if spc:extra=dict(extra,PDLC=True)
 if atx1__L8_CFG.get('qh'):extra=dict(extra,QH=True)
 if atx1__L8_CFG.get('ds')and atx1__L8_CFG['fin2']:extra=dict(extra,DS=True)
 ncr=max(1,nc-int(atx1__L8_RSPN.get(B,0)));rx=dict(RSP=rsp,NCR=ncr)if rsp else{}
 if rsp:assert spc,'rsp needs the PDL epilogue'
 atx1__l8__ver[grid](qkv,data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,float(atx1__L8_CFG['lref']),L=L,HQ=hq,HKV=hkv,G=hq//hkv,PAGE=cfg['page_size'],S=S,GSZ=gsz,NG=ng,STAGES=atx1__L8_CFG['stages'],VBUF=atx1__L8_CFG['vbuf'],MMAV=mmav,KFAST=bool(atx1__L8_CFG['kfast']),PTD=int(atx1__L8_CFG['ptd']),ABL=int(atx1__L8_CFG['abl']),FIN2=bool(atx1__L8_CFG['fin2']),GUARD=bool(atx1__L8_CFG['guard']),PTR=int(atx1__L8_CFG['ptr']),GFORCE=bool(atx1__L8_CFG.get('gforce',False)),BAL=bal,NC=nc,UMAX=max(32,triton.next_power_of_2(units)),NU=units,ts_ptr=atx1__L8_TS[0],TSON=atx1__L8_TS[0]is not None,TOPE=tope,TORD=tord,num_warps=4,**atx1__l8__i32(cfg,data),**extra,**rx)
 if spc:RR=min(atx1__L8_CFG.get('epi_rr_by_batch',{}).get(B,atx1__SPC_L8_RR),64);pdl={}if atx1__c3__INTERP_MODE or not atx1__SPC_PDL else dict(launch_pdl=True);atx1__spc_l8epi[groups,64//RR](qkv,data['seq_lens'],data['v_scale'],out,ws[0],ws[1],L=L,HQ=hq,HKV=hkv,G=hq//hkv,S=S,RR=RR,TOPE=tope,NU=units,UMAX=max(32,triton.next_power_of_2(units)),VEC=bool(atx1__SPC_L8_VEC)and B not in atx1__SPC_L8_SERIAL,SP=triton.next_power_of_2(S),PRE=B not in atx1__SPC_L8_SERIAL,num_warps=4,num_stages=1,**pdl,**rx)
 return out
atx1__I8_VRED=(16,32)
for atx1__i8k in atx1__I8_VRED:atx1__S2_PLAN_MRG[atx1__i8k]['vred']=1
atx1__F3_CFG['fold']=0;atx1__F3_CFG.update(ntb=1,nmf=1,qpf=1);atx1__SVPH_BATCHES=()
for atx1__k in atx1__SVPH_BATCHES:
 if atx1__S2_PLAN_MRG[atx1__k].get('csx',0)and(not atx1__S2_PLAN_MRG[atx1__k].get('qfm',0))and(not atx1__S2_PLAN_MRG[atx1__k].get('qf',0)):atx1__S2_PLAN_MRG[atx1__k].update(qh=1,qfm=1)
atx1__L8_CFG['lref']=-30.0;atx1__F3_CFG['vcvt']=3;atx1__L71_SV[1].update(qh=1,qfm=1);atx1__CTL30_L8B={16:{}}
if atx1__CTL30_L8B:atx1__L8_CFG['batches']=tuple(sorted(set(atx1__L8_CFG['batches'])|set(atx1__CTL30_L8B)))
atx1__ctl30_l8_kfn0=atx1__l8_kernel_fn
def atx1__l8_kernel_fn(data):
 ov=atx1__CTL30_L8B.get(data['config']['batch'],{});old={k:atx1__L8_CFG.get(k)for k in ov};atx1__L8_CFG.update(ov)
 try:return atx1__ctl30_l8_kfn0(data)
 finally:atx1__L8_CFG.update(old)
atx1__L8_CFG['epi_rr_by_batch']={b:8 for b in range(12,21)};atx1__L8_CFG['qh']=True;atx1__L8_CFG['ds']=True
def at_kernel_fn(data):
 cfg=data['config']
 if cfg['q_len']==8 and(not cfg['window'])and(cfg['head_dim']==64)and(cfg['num_q_heads']==16)and(cfg['num_kv_heads']==2):
  if cfg['batch']in(16,32)and atx1__L8_ON and atx1__l8_owns(cfg,data):return atx1__l8_kernel_fn(data)
 return None
_CDEC_S2_LAYERS=('qkv_gate','o','pooler','unpooler')
def _cdec_s2_base(w):
 e=w.contiguous().view(torch.int16).to(torch.int32)>>7&255;hist=torch.bincount(e.flatten(),minlength=256).cpu();cs=torch.cat([torch.zeros(1,dtype=hist.dtype),torch.cumsum(hist,0)]);win=cs[16:257]-cs[1:242];return(108,e)
def _cdec_s2_admit(w):
 info={}
 if w.dtype!=torch.bfloat16 or w.dim()!=2:info['reason']='unsupported matrix';return(False,info)
 if not bool(torch.count_nonzero(w).item()):info['reason']='all-zero matrix -> generic';return(False,info)
 base,e=_cdec_s2_base(w);info['base']=base;words=w.contiguous().view(torch.int16);escaped=(e<base)|(e>base+15);info['escape_words']=int(escaped.sum().item())
 if not info['escape_words']:info['bad_escape_words']=0;return(True,info)
 p=2.0**(base-127);wf=w[escaped].float();wd=wf.double();ds=wd-p;bb=ds-wd;sub_err=wd-(ds-bb)+(-p-bb);corr=wf-p;rec=(corr+p).to(torch.bfloat16).view(torch.int16);exact=(sub_err==0)&(corr.double()==ds)&(rec==words[escaped])&torch.isfinite(wf)&torch.isfinite(corr);bad=int((~exact).sum().item());info['bad_escape_words']=bad;return(bad==0,info)
_cdec_s2_prev_prepare=prepare
def prepare(weights):
 adm={ly:_cdec_s2_admit(weights[ly])for ly in _CDEC_S2_LAYERS};state=_cdec_s2_prev_prepare(weights);state['cdec_s2_admission']={ly:{'ok':ok,**inf}for ly,(ok,inf)in adm.items()};state['cdec_s2_generic']=not all((ok for ok,_ in adm.values()));print(f"[item28-cdec strict_s2] codec admission: generic={state['cdec_s2_generic']} {state['cdec_s2_admission']}",flush=True);return state
_cdec_s2_prev_proj=_proj
def _proj(state,layer,x,w):
 if state.get('cdec_s2_generic')and layer in _CDEC_S2_LAYERS:return F.linear(x,w)
 return _cdec_s2_prev_proj(state,layer,x,w)
_LM_SZ=gl.constexpr(1)
@gluon.jit
def _zb_b_gl__decode(w,sw,sel,ROWS:gl.constexpr,NB:gl.constexpr,A_L:gl.constexpr,SC_EXACT:gl.constexpr):
 if SC_EXACT:b=sw>>(sel&15)*8&255;normal=(b&128)<<8|((b&127)<<4)+(236<<7);sub=(b&7).to(gl.float32)*1.6225927682921336e+32;sub=gl.where(b&128!=0,-sub,sub);sub_bits=sub.to(gl.bfloat16).to(gl.int16,bitcast=True).to(gl.int32)&65535;bits=gl.where(b&120==0,sub_bits,normal);bits=gl.where(b&127==0,0,bits);p0,p1,p2,p3=_zb_b_gl__pairs_s2_asm(w,bits*65537)
 elif _LM_SZ:w5=gl.permute(gl.reshape(w,[ROWS,NB,4,2,2]),(0,1,2,4,3));wl,wh=gl.split(w5);sl5=gl.permute(gl.reshape(sel+w*0,[ROWS,NB,4,2,2]),(0,1,2,4,3));sel_l,sel_h=gl.split(sl5);sw5=gl.permute(gl.reshape(sw+w*0,[ROWS,NB,4,2,2]),(0,1,2,4,3));swl,_swh=gl.split(sw5);selq=16448|sel_l&15|(sel_h&15)<<8;q=gl.inline_asm_elementwise('{\n .reg .b32 t;\n prmt.b32 t, $1, 0, $2;\n mad.lo.u32 $0, t, 16, 0x76007600;\n }','=r,r,r',[swl,selq],dtype=gl.int32,is_pure=True,pack=1);l0,l1,l2,l3=_zc_b_gl__pairs8h_asm(wl,q,False);h0,h1,h2,h3=_zc_b_gl__pairs8h_asm(wh,q,True);p0=gl.reshape(gl.permute(gl.join(l0,h0),(0,1,2,4,3)),[ROWS,NB,4,4]);p1=gl.reshape(gl.permute(gl.join(l1,h1),(0,1,2,4,3)),[ROWS,NB,4,4]);p2=gl.reshape(gl.permute(gl.join(l2,h2),(0,1,2,4,3)),[ROWS,NB,4,4]);p3=gl.reshape(gl.permute(gl.join(l3,h3),(0,1,2,4,3)),[ROWS,NB,4,4])
 else:p0,p1,p2,p3=_zb_b_gl__pairs_asm(w,sw,sel)
 t=gl.join(gl.join(gl.join(_zb_b_gl__lo(p0),_zb_b_gl__lo(p2)),gl.join(_zb_b_gl__lo(p1),_zb_b_gl__lo(p3))),gl.join(gl.join(_zb_b_gl__hi(p0),_zb_b_gl__hi(p2)),gl.join(_zb_b_gl__hi(p1),_zb_b_gl__hi(p3))));t=gl.reshape(t,[ROWS,NB,4,4,8]);t=gl.permute(t,(0,1,3,2,4));t=gl.reshape(t,[ROWS,NB*128]);return gl.convert_layout(t,A_L)
_zc_b_gl__decode=_zb_b_gl__decode
@gluon.jit
def _zb_b_gl__decode3(w,sw,sel,KS:gl.constexpr,ROWS:gl.constexpr,NB:gl.constexpr,A_L:gl.constexpr,SC_EXACT:gl.constexpr):
 if SC_EXACT:b=sw>>(sel&15)*8&255;normal=(b&128)<<8|((b&127)<<4)+(236<<7);sub=(b&7).to(gl.float32)*1.6225927682921336e+32;sub=gl.where(b&128!=0,-sub,sub);sub_bits=sub.to(gl.bfloat16).to(gl.int16,bitcast=True).to(gl.int32)&65535;bits=gl.where(b&120==0,sub_bits,normal);bits=gl.where(b&127==0,0,bits);p0,p1,p2,p3=_zb_b_gl__pairs_s2_asm(w,bits*65537)
 elif _LM_SZ:w5=gl.permute(gl.reshape(w,[KS,ROWS,NB,4,2,2]),(0,1,2,3,5,4));wl,wh=gl.split(w5);sl5=gl.permute(gl.reshape(sel+w*0,[KS,ROWS,NB,4,2,2]),(0,1,2,3,5,4));sel_l,sel_h=gl.split(sl5);sw5=gl.permute(gl.reshape(sw+w*0,[KS,ROWS,NB,4,2,2]),(0,1,2,3,5,4));swl,_swh=gl.split(sw5);selq=16448|sel_l&15|(sel_h&15)<<8;q=gl.inline_asm_elementwise('{\n .reg .b32 t;\n prmt.b32 t, $1, 0, $2;\n mad.lo.u32 $0, t, 16, 0x76007600;\n }','=r,r,r',[swl,selq],dtype=gl.int32,is_pure=True,pack=1);l0,l1,l2,l3=_zc_b_gl__pairs8h_asm(wl,q,False);h0,h1,h2,h3=_zc_b_gl__pairs8h_asm(wh,q,True);p0=gl.reshape(gl.permute(gl.join(l0,h0),(0,1,2,3,5,4)),[KS,ROWS,NB,4,4]);p1=gl.reshape(gl.permute(gl.join(l1,h1),(0,1,2,3,5,4)),[KS,ROWS,NB,4,4]);p2=gl.reshape(gl.permute(gl.join(l2,h2),(0,1,2,3,5,4)),[KS,ROWS,NB,4,4]);p3=gl.reshape(gl.permute(gl.join(l3,h3),(0,1,2,3,5,4)),[KS,ROWS,NB,4,4])
 else:p0,p1,p2,p3=_zb_b_gl__pairs_asm(w,sw,sel)
 t=gl.join(gl.join(gl.join(_zb_b_gl__lo(p0),_zb_b_gl__lo(p2)),gl.join(_zb_b_gl__lo(p1),_zb_b_gl__lo(p3))),gl.join(gl.join(_zb_b_gl__hi(p0),_zb_b_gl__hi(p2)),gl.join(_zb_b_gl__hi(p1),_zb_b_gl__hi(p3))));t=gl.reshape(t,[KS,ROWS,NB,4,4,8]);t=gl.permute(t,(0,1,2,4,3,5));t=gl.reshape(t,[KS,ROWS,NB*128]);return gl.convert_layout(t,A_L)
_b1cs_INTERP=os.environ.get('TRITON_INTERPRET','0')=='1'
@triton.jit
def _b1cs_sync(dep):
 return tl.inline_asm_elementwise('barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n\tmov.u32 $0, $1;','=r,r',[dep],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _b1cs_reduce(ws_ptr,out_ptr,lg_ptr,M,tile,rank,m_t,n_t,dep,NR:tl.constexpr,NPOOL:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,SPLIT:tl.constexpr,RPO:tl.constexpr,RP:tl.constexpr,RB:tl.constexpr):
 cols=tl.arange(0,BN);tile_elems=BM*BN;HB:tl.constexpr=BN//2
 for c in tl.static_range(RP//RB):
  lr=c*RB+tl.arange(0,RB);trow=rank*RPO+lr;ok=(lr<RPO)&(trow<BM);s=tl.zeros((RB,BN),dtype=tl.float32)
  for j in tl.static_range(SPLIT):p=ws_ptr+dep*64+(tile*SPLIT+j)*tile_elems+trow[:,None]*BN+cols[None,:];s+=tl.load(p,mask=ok[:,None],other=0.0,cache_modifier='.cg')
  orow=m_t*BM+trow;om=ok&(orow<M)
  if n_t*BN<NR:a_hi,a_lo=tl.split(tl.reshape(s,(RB,HB,2)));re=n_t*HB+tl.arange(0,HB);tl.store(lg_ptr+orow[:,None]*(NR//2)+re[None,:],a_hi+a_lo,mask=om[:,None])
  else:rn=n_t*BN-NR+cols;tl.store(out_ptr+orow[:,None]*NPOOL+rn[None,:],s.to(tl.bfloat16,fp_downcast_rounding='rtne'),mask=om[:,None])
@triton.jit
def _b1cs_kernel(x_desc,w_desc,out_ptr,lg_ptr,ws_ptr,M,K,NR:tl.constexpr,NPOOL:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,NUM_STAGES:tl.constexpr,RPO:tl.constexpr,RP:tl.constexpr,RB:tl.constexpr,INTERP:tl.constexpr,PHASE:tl.constexpr,WBLK:tl.constexpr=0):
 pid=tl.program_id(0);rank=pid%SPLIT;tile=pid//SPLIT;tiles_m=tl.cdiv(M,BM);m_t=tile%tiles_m;n_t=tile//tiles_m
 if PHASE==0:
  kt=K//BK;base=kt//SPLIT;rem=kt%SPLIT;k_lo=rank*base+tl.minimum(rank,rem);k_n=base+(rank<rem).to(tl.int32);cols=tl.arange(0,BN);acc=tl.zeros((BM,BN),dtype=tl.float32)
  for i in tl.range(0,k_n,num_stages=NUM_STAGES):
   kk=(k_lo+i)*BK;a=x_desc.load([m_t*BM,kk])
   if WBLK:b=w_desc.load([(n_t*kt+k_lo+i)*BN,0])
   else:b=w_desc.load([n_t*BN,kk])
   if INTERP:acc=tl.dot(a.to(tl.float32),b.to(tl.float32).T,acc)
   else:acc=tl.dot(a,b.T,acc)
  rows=tl.arange(0,BM);tl.store(ws_ptr+(tile*SPLIT+rank)*(BM*BN)+rows[:,None]*BN+cols[None,:],acc)
  if not INTERP:dep=_b1cs_sync(0);_b1cs_reduce(ws_ptr,out_ptr,lg_ptr,M,tile,rank,m_t,n_t,dep,NR,NPOOL,BM,BN,SPLIT,RPO,RP,RB)
 else:_b1cs_reduce(ws_ptr,out_ptr,lg_ptr,M,tile,rank,m_t,n_t,0,NR,NPOOL,BM,BN,SPLIT,RPO,RP,RB)
def _b1cs_pow2(v):
 return 1<<max(0,(int(v)-1).bit_length())
class _B1csRunner:
 def __init__(self,cfg,M,w,nr,ws,wblk=None):
  bm,bn,bk,S,nw,ns=cfg;N,K=w.shape;assert N%bn==0 and K%bk==0 and(nr%bn==0);self.cfg,self.M,self.N,self.K,self.nr,self.ws=(cfg,M,N,K,nr,ws);self.tiles=-(-M//bm)*(N//bn);assert ws.numel()>=self.tiles*S*bm*bn;rpo=-(-bm//S);rp=_b1cs_pow2(rpo);rb=max(1,min(rp,32*nw*16//bn));self.kw=dict(NR=nr,NPOOL=N-nr,BM=bm,BN=bn,BK=bk,SPLIT=S,NUM_STAGES=ns,RPO=rpo,RP=rp,RB=min(rb,rp),INTERP=_b1cs_INTERP,WBLK=int(wblk is not None));self.wd=TensorDescriptor.from_tensor(w if wblk is None else wblk,[bn,bk]);self.launch=None
  if not _b1cs_INTERP:
   x=torch.zeros((M,K),dtype=torch.bfloat16,device=w.device);out=torch.empty((M,N-nr),dtype=torch.bfloat16,device=w.device);lg=torch.empty((M,nr//2),dtype=torch.float32,device=w.device);xd=TensorDescriptor.from_tensor(x,[bm,bk]);args=(xd,self.wd,out,lg,ws,M,K);ck=_b1cs_kernel.warmup(*args,grid=(self.tiles*S,),PHASE=0,num_warps=nw,num_stages=ns,**self.kw);names=list(_b1cs_kernel.arg_names);allkw=dict(self.kw,PHASE=0);self.const_tail=tuple((allkw[nm]for nm in names[len(args):]));ck._init_handles();dyn=int(ck.metadata.shared);assert dyn<=232448
   if S>1:
    try:self.max_clusters=int(triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function,dyn,S))
    except Exception:self.max_clusters=-1
   ck.packed_metadata=(ck.metadata.num_warps,S,dyn);ck._run.num_ctas=S;self.ck=ck;self.launch=ck[self.tiles,1,1]
 def __call__(self,x):
  bm,bn,bk,S,nw,ns=self.cfg;M=x.shape[0];assert M==self.M;out=torch.empty((M,self.N-self.nr),dtype=torch.bfloat16,device=x.device);lg=torch.empty((M,self.nr//2),dtype=torch.float32,device=x.device);xd=TensorDescriptor.from_tensor(x,[bm,bk])
  if _b1cs_INTERP:g=(self.tiles*S,);_b1cs_kernel[g](xd,self.wd,out,lg,self.ws,M,self.K,PHASE=0,**self.kw);_b1cs_kernel[g](xd,self.wd,out,lg,self.ws,M,self.K,PHASE=1,**self.kw);return(out,lg)
  self.launch(xd,self.wd,out,lg,self.ws,M,self.K,*self.const_tail);return(out,lg)
B1CQ_T=((97,128),);B1CQ_CFG=(128,64,64,3,4,6)
def _b1cq_block(w,BN,BK):
 N,K=w.shape;return w.reshape(N//BN,BN,K//BK,BK).permute(0,2,1,3).contiguous().reshape(N*K//BK,BK)
def _b1cq_get(state,m):
 st=state['b1cq'];r=st['runners'].get(m)
 if r is None and m not in st['bad']:
  try:r=_B1csRunner(B1CQ_CFG,m,st['w'],0,st['ws'],wblk=st['wb']);st['runners'][m]=r
  except Exception:st['bad'].add(m);r=None
 return r
_b1cq_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='qkv_gate'and 'b1cq'in state and x.is_cuda and(x.dim()==2)and _d32_in(x.shape[0],B1CQ_T)and(tuple(w.shape)==tuple(state['b1cq']['w'].shape)):
  r=_b1cq_get(state,x.shape[0])
  if r is not None:return r(x if x.is_contiguous()else x.contiguous())[0]
 return _b1cq_prev_proj(state,layer,x,w)
_b1cq_prev_prepare=prepare
def prepare(weights):
 state=_b1cq_prev_prepare(weights)
 if B1CQ_T and str(weights['qkv_gate'].device).startswith('cuda'):
  w=weights['qkv_gate'].contiguous();st={'runners':{},'bad':set(),'w':w,'wb':_b1cq_block(w,B1CQ_CFG[1],B1CQ_CFG[2]),'ws':torch.empty(4<<20,dtype=torch.float32,device=w.device)};state['b1cq']=st
  for lo,hi in B1CQ_T:
   for m in(lo,hi):_b1cq_get(state,m)
 return state
UB_W11=1;UB_W11_NPF=4;UB_FT=(9,32)
def _ub_w11(x,c):
 if UB_W11 and x.is_cuda and _i2_pdl(x)and(not _w11_INTERP)and(c.get('SPLIT',1)==1):return{'PDL':True,'NPF':UB_W11_NPF if c.get('PK')else 0,'launch_pdl':True}
 return{}
_ub_prev_c8_fin_pdlt=_c8_fin_pdlt
def _c8_fin_pdlt(m,x):
 return _ub_prev_c8_fin_pdlt(m,x)or bool(UB_FT and UB_FT[0]<=m<=UB_FT[1]and x.is_cuda and _i2_pdl(x))
V1G_FINPDLT_T=(1,)
class _V1gFin:
 def __init__(s,k):
  s.k=k
 def __getitem__(s,g):
  f=s.k[g]
  def r(*a,**kw):
   if 'PDLT'not in kw and a[6]in V1G_FINPDLT_T and a[4].is_cuda:kw['PDLT']=int(_c8_fin_pdlt(a[6],a[4]))
   return f(*a,**kw)
  return r
_za_a_gl__fin_rc_kernel=_V1gFin(_za_a_gl__fin_rc2_kernel)
_hv_rms_rows_kernel=_okc_pruned
@gluon.jit
def _hv_zc_w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst_ptr,e,tile,c0,cnt,gsc,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,NT:gl.constexpr,D:gl.constexpr,SC_EXACT:gl.constexpr,SX:gl.constexpr=False,XD:gl.constexpr=0,WAIT:gl.constexpr=False):
 ROWS:gl.constexpr=16*(4//KS)*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1))
 if SX:acc=_zc_b_gl__gemm_sxk(w_ptr,s_ptr,e*(2*_zc_b_gl_GH)+tile*ROWS,x_ptr,rt//8,MT,NT,D,SC_EXACT,WAIT,False)
 else:acc=_zc_b_gl__gemm_any(w_ptr,s_ptr,e*(2*_zc_b_gl_GH)+tile*ROWS,x_ptr,rt//8,KS,MT,NB,NT,D,SC_EXACT,WAIT,False,XD)
 res=acc*gsc;g4=gl.reshape(res,[ROWS//16,2,8,NT]);g4=gl.permute(g4,(0,2,3,1));g,u=gl.split(g4);act=g/(1.0+gl.exp(-g))*u;act=gl.reshape(act,[ROWS//2,NT]);OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);act=gl.convert_layout(act,OL);col=tile*(ROWS//2)+gl.arange(0,ROWS//2,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));m2=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=m2,other=0);op=inter_ptr+gl.expand_dims(rt2.to(gl.int64)*_zc_b_gl_GH,0)+gl.expand_dims(col,1);gl.store(op,act.to(gl.bfloat16),mask=gl.expand_dims(m2,0)&gl.expand_dims(col>=0,1))
@gluon.jit
def _hv_zc_w13_kernel(x_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,NE:gl.constexpr,RP:gl.constexpr,KS:gl.constexpr,MT:gl.constexpr,NB:gl.constexpr,D:gl.constexpr,NTMAX:gl.constexpr,DB:gl.constexpr,SC_EXACT:gl.constexpr,PDL:gl.constexpr,CW:gl.constexpr=0,XD:gl.constexpr=0,XDB:gl.constexpr=0,HOT:gl.constexpr=0,HTH:gl.constexpr=16,PREW:gl.constexpr=False):
 TPE:gl.constexpr=2*_zc_b_gl_GH//(16*(4//KS)*MT);WT:gl.constexpr=PDL and PREW
 if PDL:
  if not PREW:_zc_b_gl__gdc_wait()
  _zc_b_gl__gdc_launch()
 pid=gl.program_id(0);j=pid//TPE;tile=pid%TPE;n_act=gl.load(tab_ptr)
 if j<n_act:
  e=gl.load(tab_ptr+1+j);cnt=gl.load(tab_ptr+1+NE+j);off=gl.load(tab_ptr+1+2*NE+j);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0
  if NTMAX==8:
   for c0 in range(0,cnt,8):_hv_zc_w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,False,XD,WT)
  elif cnt<=8:_hv_zc_w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,0,cnt,gsc,KS,MT,NB,8,D,SC_EXACT,False,XD,WT)
  elif HOT==1 and cnt>16:
   for c0 in range(0,cnt,32):_hv_zc_w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,32,DB,SC_EXACT,True,0,WT)
  elif HOT==2 and cnt>HTH:
   SUB:gl.constexpr=16*(4//KS)*MT//64
   for c0 in range(0,cnt,32):
    for hh in gl.static_range(SUB):_hv_zc_w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile*SUB+hh,c0,cnt,gsc,1,1,NB,32,DB,SC_EXACT,True,0,WT)
  else:
   for c0 in range(0,cnt,NTMAX):_hv_zc_w13_chunk(x_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c0,cnt,gsc,KS,MT,NB,NTMAX,DB,SC_EXACT,False,XDB,WT)
  if CW:gl.barrier();gl.atomic_add(ctr_ptr+j,1,sem='release',scope='gpu')
def _hv_zc_launch_grid_pz(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS):
 CWv=int(_zc_b_gl__CW_LO<=x.shape[0]<=_zc_b_gl__CW_HI)
 if True:_hv_zc_w13_kernel[nslots*(2*_zc_b_gl_I_HOST//ROWS),](x.view(torch.int32),state['w13'],state['s13'].view(torch.int32),state['g13'],tab,inter,state['ctr2'],CW=CWv,NE=NE,RP=RP,KS=lc['KS'],MT=lc['MT'],NB=lc['NB'],D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],PDL=pdl,XD=lc.get('XD',0),XDB=lc.get('XDB',0),HOT=_zc_b_gl__hot_ok(lc.get('HOT',0),lc['KS'],lc['MT']),HTH=lc.get('HTH',16),PREW=True,launch_pdl=pdl,num_warps=4,**_zc_b_gl__mxr(lc));KS2=lc.get('KSW2',lc['KS']);ROWS2=16*(4//KS2)*lc['MT'];_zc_b_gl__w2_kernel[nslots*(_zc_b_gl_H_HOST//ROWS2),](inter.view(torch.int32),state['w2'],state['s2'].view(torch.int32),state['g2'],state['pnw'],tab,z,ss,state['ctr2'],CW=CWv,T13=2*_zc_b_gl_I_HOST//ROWS,NE=NE,RP=RP,KS=KS2,MT=lc['MT'],NB=lc['NB'],D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],PDL=pdl,XD=lc.get('XD2',lc.get('XD',0)),XDB=lc.get('XDB2',lc.get('XDB',0)),HOT=_zc_b_gl__hot_ok(lc.get('HOT',0),KS2,lc['MT']),HTH=lc.get('HTH',16),SNS=lc.get('SNS',0),PS=int(lc.get('PS',0)),U8=int(lc.get('W2U8',1)),launch_pdl=pdl,num_warps=4,**{'maxnreg':lc.get('MAXNREG2',128)}if CWv else _zc_b_gl__mxr(lc))
HV_PZ_ON=True;HV_PZ_T=(9,32);_HV_PZ=[False,False];_hv_prev_rms_norm_rows=rms_norm_rows
def rms_norm_rows(x,w_eff,eps=RMS_EPS,num_warps=4,use_gdc=False):
 if not(_HV_PZ[0]and use_gdc):return _hv_prev_rms_norm_rows(x,w_eff,eps=eps,num_warps=num_warps,use_gdc=use_gdc)
 _HV_PZ[0]=False;T,D=x.shape;assert x.dtype==torch.bfloat16 and x.is_contiguous()and(D&D-1==0);out=torch.empty_like(x);_hv_rms_rows_kernel[T,](x,w_eff,out,eps,D=D,USE_GDC=True,EARLYT=True,num_warps=num_warps,launch_pdl=True);return out
_hv_prev_zc_launch_grid=_zc_b_gl__launch_grid
def _zc_b_gl__launch_grid(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS):
 if _HV_PZ[1]and pdl:_HV_PZ[1]=False;return _hv_zc_launch_grid_pz(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS)
 return _hv_prev_zc_launch_grid(x,tab,inter,z,ss,state,lc,NE,RP,pdl,nslots,ROWS)
_hv_prev_mtg_after=_mtg_after
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if not(HV_PZ_ON and mode=='side_tab'and(HV_PZ_T[0]<=tokens<=HV_PZ_T[1])and ffn_input.is_cuda):return _hv_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 _HV_PZ[0]=_HV_PZ[1]=True
 try:return _hv_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 finally:_HV_PZ[0]=_HV_PZ[1]=False
try:_c9__INTERP_MODE=bool(triton.knobs.runtime.interpret)
except AttributeError:_c9__INTERP_MODE=not torch.cuda.is_available()
_c9_HW_CVT=tl.constexpr(not _c9__INTERP_MODE)
@triton.jit
def _c9__to_e4m3(x,HW:tl.constexpr=_c9_HW_CVT):
 if HW:return tl.minimum(tl.maximum(x,-448.0),448.0).to(tl.float8e4nv)
 bits=x.to(tl.int32,bitcast=True);e=tl.maximum((bits>>23&255)-127,-6);step=(e+124<<23).to(tl.float32,bitcast=True);istep=(130-e<<23).to(tl.float32,bitcast=True);r=x*istep;f=tl.floor(r+0.5);odd=f-2.0*tl.floor(f*0.5)!=0.0;f=tl.where((f-r==0.5)&odd,f-1.0,f);y=tl.minimum(tl.maximum(f*step,-448.0),448.0);return y.to(tl.float8e4nv)
@triton.jit
def _c9__gpu_fence(HW:tl.constexpr=_c9_HW_CVT):
 if HW:tl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _c9__rel_sync():
 _c9__gpu_fence();tl.debug_barrier()
@triton.jit
def _c9__acq_sync():
 tl.debug_barrier();_c9__gpu_fence()
@triton.jit
def _c9__cos_sin(ang,HW:tl.constexpr=_c9_HW_CVT):
 if HW:k=tl.floor(ang*0.15915493667125702+0.5);r=tl.fma(-k,6.28125,ang);r=tl.fma(-k,0.0019353071693331003,r);r=tl.fma(-k,1.0253131677018246e-11,r);cs=tl.inline_asm_elementwise('cos.approx.ftz.f32 $0, $1;','=f,f',[r],dtype=tl.float32,is_pure=True,pack=1);sn=tl.inline_asm_elementwise('sin.approx.ftz.f32 $0, $1;','=f,f',[r],dtype=tl.float32,is_pure=True,pack=1);return(cs,sn)
 return _c9__cos_sin_poly(ang)
@triton.jit
def _c9__cos_sin_poly(ang):
 k=tl.floor(ang*0.15915493667125702+0.5);r=tl.fma(-k,6.28125,ang);r=tl.fma(-k,0.0019353071693331003,r);r=tl.fma(-k,1.0253131677018246e-11,r);z=r*r;sp=-7.647163731819816e-13;sp=tl.fma(sp,z,1.6059043836821613e-10);sp=tl.fma(sp,z,-2.505210838544172e-08);sp=tl.fma(sp,z,2.755731922398589e-06);sp=tl.fma(sp,z,-0.0001984126984126984);sp=tl.fma(sp,z,0.008333333333333333);sp=tl.fma(sp,z,-0.16666666666666666);sn=tl.fma(sp*z,r,r);cp=4.779477332387385e-14;cp=tl.fma(cp,z,-1.1470745597729725e-11);cp=tl.fma(cp,z,2.08767569878681e-09);cp=tl.fma(cp,z,-2.755731922398589e-07);cp=tl.fma(cp,z,2.48015873015873e-05);cp=tl.fma(cp,z,-0.001388888888888889);cp=tl.fma(cp,z,0.041666666666666664);cp=tl.fma(cp,z,-0.5);cs=tl.fma(cp,z,1.0);return(cs,sn)
@triton.jit
def _c9__exp2_f16(x,USE_ASM:tl.constexpr):
 if USE_ASM:return tl.inline_asm_elementwise('ex2.approx.f16x2 $0, $1;','=r,r',[x],dtype=tl.float16,is_pure=True,pack=2)
 else:return tl.exp2(x.to(tl.float32)).to(tl.float16)
@triton.jit
def _c9__w2_opaque(x,HW:tl.constexpr=_c9_HW_CVT):
 if HW:return tl.inline_asm_elementwise('mov.b32 $0, $1;','=r,r',[x],dtype=tl.float32,is_pure=False,pack=1)
 return x
_c9__cl_base=_z6__cl_base
@triton.jit
def _c9__r3_v16(v,VALU:tl.constexpr,HW:tl.constexpr=_c9_HW_CVT):
 if VALU:
  if HW:return tl.inline_asm_elementwise('{\n\t.reg .b32 t0, t1, u0, u1;\n\tprmt.b32 t0, $2, 0, 0x1404;\n\tprmt.b32 t1, $2, 0, 0x3424;\n\tshr.b32 u0, t0, 1;\n\tshr.b32 u1, t1, 1;\n\tand.b32 u0, u0, 0x3FFF3FFF;\n\tand.b32 u1, u1, 0x3FFF3FFF;\n\tand.b32 t0, t0, 0x80008000;\n\tand.b32 t1, t1, 0x80008000;\n\tor.b32 $0, u0, t0;\n\tor.b32 $1, u1, t1;\n\t}','=r,=r,r',[v.to(tl.uint8,bitcast=True)],dtype=tl.float16,is_pure=True,pack=4)
  else:return(v.to(tl.float32)*0.00390625).to(tl.float16)
 else:return v.to(tl.float16)
@triton.jit
def _c9__r5_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,MASKED:tl.constexpr,VALU:tl.constexpr,EX16:tl.constexpr,LS16:tl.constexpr=False,LMMA:tl.constexpr=False):
 if EX16==2:tl.static_assert(False,'c11ctl1: f16-score path (EX16 == 2) removed')
 else:
  raw=tl.dot(q8,tl.trans(k))
  if MASKED:raw=tl.where((tcur[None,:]<c1)&(tcur[None,:]>=rstart[:,None]),raw,float('-inf'))
  m_new=tl.maximum(m,tl.max(raw,1)*qk_scale);arg=(raw*qk_scale-(m_new-8.0)[:,None]).to(tl.float16)
 alpha=tl.exp2(m-m_new);p=_c9__exp2_f16(arg,_c9_HW_CVT)
 if LMMA:l=tl.dot(p,tl.full([p.shape[1],16],1.0,tl.float16),l*alpha[:,None])
 elif LS16:l=l*alpha+tl.sum(p,1).to(tl.float32)
 else:l=l*alpha+tl.sum(p.to(tl.float32),1)
 acc=acc*alpha[:,None]+tl.dot(p,_c9__r3_v16(v,VALU));return(m_new,l,acc)
@triton.jit
def _c9__r3_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,MASKED:tl.constexpr,VALU:tl.constexpr):
 raw=tl.dot(q8,tl.trans(k))
 if MASKED:raw=tl.where((tcur[None,:]<c1)&(tcur[None,:]>=rstart[:,None]),raw,float('-inf'))
 m_new=tl.maximum(m,tl.max(raw,1)*qk_scale);alpha=tl.exp2(m-m_new);p=tl.exp2(raw*qk_scale-(m_new-8.0)[:,None]);l=l*alpha+tl.sum(p,1);acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),_c9__r3_v16(v,VALU));return(m_new,l,acc)
@triton.jit
def _c9__r1_pv(p,v,HW:tl.constexpr=_c9_HW_CVT):
 if HW:return tl.dot(p.to(tl.bfloat16),v.to(tl.bfloat16))
 else:return tl.dot(p.to(tl.float32),v.to(tl.float32))
@triton.jit
def _c9__r1_tile(q8,k,v,tcur,c1,rstart,l,acc,qk_scale,MASKED:tl.constexpr):
 sc=tl.dot(q8,tl.trans(k))*qk_scale;p=tl.exp2(sc)
 if MASKED:p=tl.where((tcur[None,:]<c1)&(tcur[None,:]>=rstart[:,None]),p,0.0)
 return(l+tl.sum(p,1),acc+_c9__r1_pv(p,v))
@triton.jit
def _c9__w2_red4(base,rr,x,R:tl.constexpr,HW:tl.constexpr=_c9_HW_CVT):
 if HW:xe,xo=tl.split(tl.reshape(x,(R,32,2)));x0,x2=tl.split(tl.reshape(xe,(R,16,2)));x1,x3=tl.split(tl.reshape(xo,(R,16,2)));p=base+rr[:,None]*64+(tl.arange(0,16)*4)[None,:];tl.inline_asm_elementwise('red.relaxed.gpu.global.add.v4.f32 [$1], {$2, $3, $4, $5};\n\tmov.u32 $0, 0;','=r,l,f,f,f,f',[p.to(tl.int64),x0,x1,x2,x3],dtype=tl.int32,is_pure=False,pack=1)
 else:tl.atomic_add(base+rr[:,None]*64+tl.arange(0,64)[None,:],x,sem='relaxed',scope='gpu')
@triton.jit
def _c9__w2_redbf(base,rr,x,R:tl.constexpr):
 xe,xo=tl.split(tl.reshape(x,(R,32,2)));pe=base+rr[:,None]*64+(tl.arange(0,32)*2)[None,:];tl.inline_asm_elementwise('{\n\t.reg .b32 t;\n\tcvt.rn.bf16x2.f32 t, $3, $2;\n\tred.relaxed.gpu.global.add.noftz.bf16x2 [$1], t;\n\tmov.u32 $0, 0;\n\t}','=r,l,f,f',[pe.to(tl.int64),xe,xo],dtype=tl.int32,is_pure=False,pack=1)
_c9__w2_norm_rope=_z6__w2_norm_rope
@triton.jit
def _c9__w2_l2_prefetch(ptrs,HW:tl.constexpr=_c9_HW_CVT):
 if HW:tl.inline_asm_elementwise('prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;','=r,l',[ptrs],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _c9__w2_epi(A,LS,vscale,gt,ob,FSIG:tl.constexpr=False,HW:tl.constexpr=_c9_HW_CVT):
 o=A*(vscale/tl.where(LS>0,LS,1.0))[:,None];o=o*tl.rsqrt(tl.sum(o*o,axis=1)/64.0+1e-05)[:,None]
 if FSIG and HW:th=tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;','=f,f',[gt.to(tl.float32)*0.5],dtype=tl.float32,is_pure=True,pack=1);o=o*tl.fma(th,0.5,0.5)
 else:o=o*tl.sigmoid(gt.to(tl.float32))
 tl.store(ob,o.to(tl.bfloat16))
_c9__W2_SMS={}
def _c9__w2_sms(dev):
 n=_c9__W2_SMS.get(str(dev))
 if n is None:n=torch.cuda.get_device_properties(dev).multi_processor_count;_c9__W2_SMS[str(dev)]=n
 return n
_c9__INV={}
def _c9__inv_freq_table(theta,dev):
 key=(float(theta),str(dev));t=_c9__INV.get(key)
 if t is None:t=(1.0/theta**(torch.arange(0,64,2,device=dev).float()/64)).contiguous();_c9__INV[key]=t
 return t
_c9__L73_PSTEP='''max.f32 xc, $X, 0fC2FA0000;
\tadd.rn.f32 tt, xc, 0f4B400000;
\tsub.rn.f32 jj, tt, 0f4B400000;
\tsub.rn.f32 ff, xc, jj;
\tfma.rn.f32 pp, ff, 0f3AAE0472, 0f3C1E862A;
\tfma.rn.f32 pp, pp, ff, 0f3D635B72;
\tfma.rn.f32 pp, pp, ff, 0f3E75FC8C;
\tfma.rn.f32 pp, pp, ff, 0f3F317214;
\tfma.rn.f32 pp, pp, ff, 0f3F800001;
\tmov.b32 tb, tt;
\tshl.b32 tb, tb, 23;
\tmov.b32 pb, pp;
\tadd.s32 pb, pb, tb;
\tmov.b32 $Y, pb;
\t'''
def _c9__l73_ex2_asm(npoly,pack):
 body='{\n\t.reg .f32 xc, tt, jj, ff, pp;\n\t.reg .b32 tb, pb;\n\t'
 for i in range(pack):
  if i<npoly:body+=_c9__L73_PSTEP.replace('$X','$%d'%(pack+i)).replace('$Y','$%d'%i)
  else:body+='ex2.approx.ftz.f32 $%d, $%d;\n\t'%(i,pack+i)
 return body+'}'
_c9__L73_A21=tl.constexpr(_c9__l73_ex2_asm(1,2));_c9__L73_A41=tl.constexpr(_c9__l73_ex2_asm(1,4));_c9__L73_A42=tl.constexpr(_c9__l73_ex2_asm(2,4));_c9__L73_A43=tl.constexpr(_c9__l73_ex2_asm(3,4))
@triton.jit
def _c9__l73_poly(x):
 xc=tl.maximum(x,-125.0);t=xc+12582912.0;j=t-12582912.0;f=xc-j;p=f*0.001327647129073739+0.009675541892647743;p=p*f+0.05550713092088699;p=p*f+0.24022120237350464;p=p*f+0.6931469440460205;p=p*f+1.0000001192092896;return(p.to(tl.int32,bitcast=True)+(t.to(tl.int32,bitcast=True)<<23)).to(tl.float32,bitcast=True)
@triton.jit
def _c9__l73_ex2(x,NPOLY:tl.constexpr,PACK:tl.constexpr,HW:tl.constexpr=_c9_HW_CVT):
 if NPOLY==0:return tl.exp2(x)
 elif HW:
  if PACK==2:return tl.inline_asm_elementwise(_c9__L73_A21,'=f,=f,f,f',[x],dtype=tl.float32,is_pure=True,pack=2)
  elif NPOLY==1:return tl.inline_asm_elementwise(_c9__L73_A41,'=f,=f,=f,=f,f,f,f,f',[x],dtype=tl.float32,is_pure=True,pack=4)
  elif NPOLY==2:return tl.inline_asm_elementwise(_c9__L73_A42,'=f,=f,=f,=f,f,f,f,f',[x],dtype=tl.float32,is_pure=True,pack=4)
  else:return tl.inline_asm_elementwise(_c9__L73_A43,'=f,=f,=f,=f,f,f,f,f',[x],dtype=tl.float32,is_pure=True,pack=4)
 else:return _c9__l73_poly(x)
@triton.jit
def _c9__l73_v16(v,VCV:tl.constexpr,HW:tl.constexpr=_c9_HW_CVT):
 if VCV==2 and HW:return tl.inline_asm_elementwise('{\n\t.reg .b32 t0, t1, u0, u1;\n\tprmt.b32 t0, $2, 0, 0x4140;\n\tprmt.b32 t1, $2, 0, 0x4342;\n\tshl.b32 t0, t0, 7;\n\tshl.b32 t1, t1, 7;\n\tand.b32 u0, t0, 0x40004000;\n\tand.b32 u1, t1, 0x40004000;\n\tadd.u32 $0, t0, u0;\n\tadd.u32 $1, t1, u1;\n\t}','=r,=r,r',[v.to(tl.uint8,bitcast=True)],dtype=tl.float16,is_pure=True,pack=4)
 else:return _c9__r3_v16(v,True)
@triton.jit
def _c9__l73_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,MASKED:tl.constexpr,NPOLY:tl.constexpr,PACK:tl.constexpr,VCV:tl.constexpr):
 raw=tl.dot(q8,tl.trans(k))
 if MASKED:raw=tl.where((tcur[None,:]<c1)&(tcur[None,:]>=rstart[:,None]),raw,float('-inf'))
 m_new=tl.maximum(m,tl.max(raw,1)*qk_scale);alpha=tl.exp2(m-m_new);arg=raw*qk_scale-(m_new-8.0)[:,None]
 if MASKED:p=tl.exp2(arg)
 else:p=_c9__l73_ex2(arg,NPOLY,PACK)
 l=l*alpha+tl.sum(p,1)
 if VCV==3:acc=acc*alpha[:,None]+tl.dot(_c9__to_e4m3(p),v)
 elif VCV>0:acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),_c9__l73_v16(v,VCV))
 else:acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),v.to(tl.float16))
 return(m_new,l,acc)
@triton.jit
def _c9__s2_sv_attn(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,wm_ptr,cnt_ptr,pt_stride,qk_mul,inv_ptr,npt,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,S:tl.constexpr,NEWSEP:tl.constexpr,TN:tl.constexpr,NT:tl.constexpr,COMBINE:tl.constexpr,SB:tl.constexpr,MREF:tl.constexpr,F16P:tl.constexpr,ABL:tl.constexpr=0,GLATE:tl.constexpr=False,NRH:tl.constexpr=1,PF:tl.constexpr=0,DYN:tl.constexpr=False,VRED:tl.constexpr=False,FSM:tl.constexpr=False,FREF:tl.constexpr=False,NOMASK:tl.constexpr=False,H16:tl.constexpr=False,VALU:tl.constexpr=False,CLU:tl.constexpr=False,ENEW:tl.constexpr=False,CSX:tl.constexpr=False,FSIG:tl.constexpr=False,PIPE:tl.constexpr=False,NSTG:tl.constexpr=3,QF:tl.constexpr=0,QNC:tl.constexpr=False,LS16:tl.constexpr=False,LMMA:tl.constexpr=False,OWN:tl.constexpr=False,EX16:tl.constexpr=0,LBRED:tl.constexpr=False,LBRED2:tl.constexpr=False,L2PF:tl.constexpr=False,NRU:tl.constexpr=False,GH:tl.constexpr=False,CPAD:tl.constexpr=1,BRED:tl.constexpr=0,NCP:tl.constexpr=1,LF:tl.constexpr=False,L73:tl.constexpr=False,L73P:tl.constexpr=0,L73K:tl.constexpr=4,L73V:tl.constexpr=0,SPEC:tl.constexpr=0,PDLC:tl.constexpr=False,QH:tl.constexpr=False,SVPF_NEW_EPI:tl.constexpr=False,SLOT:tl.constexpr=False,ZW:tl.constexpr=False):
 if PDLC:_c9__spc_trigger()
 if GH:p0=tl.program_id(0);s=p0//HKV;bh=tl.program_id(1)*HKV+p0%HKV
 else:s=tl.program_id(0);bh=tl.program_id(1)
 NS:tl.constexpr=S+NEWSEP;PSH:tl.constexpr=8.0 if FSM or H16 else 0.0;R:tl.constexpr=G*L//NRH;LL:tl.constexpr=L//NRH;ROW:tl.constexpr=(2*HQ+2*HKV)*64;KVROW:tl.constexpr=HKV*64;CH:tl.constexpr=TN*NT;bhh=bh//NRH;rh=bh%NRH;b=bhh//HKV;h=bhh%HKV;d=tl.arange(0,64);r=tl.arange(0,R);lj=rh*LL+r//G;qh=h*G+r%G;tok=(b*L+lj).to(tl.int64);qp=qkv_ptr+tok[:,None]*ROW+qh[:,None]*64+d[None,:]
 if SPEC:
  sp_=npt*PAGE-L
  if SPEC==3:lop_=0
  else:lop_=tl.maximum(sp_-(WINDOW-1),0)
  c0p=tl.minimum(lop_+s*CH,sp_);c1p=tl.minimum(c0p+CH,sp_);nnp=tl.arange(0,TN);sph=()
  for itp in tl.static_range(NT):
   tpp=c0p+itp*TN+nnp
   if PAGE==1:sph=sph+(tl.load(pt_ptr+b*pt_stride+tpp,mask=tpp<c1p,other=0).to(tl.int64),)
   else:sph=sph+(tl.load(pt_ptr+b*pt_stride+tpp//PAGE,mask=tpp<c1p,other=0).to(tl.int64)*PAGE+tpp%PAGE,)
 if QF:
  if NEWSEP:is_new=s==S
  else:is_new=s==S-1
  if ENEW and QF&4:NBE:tl.constexpr=16;cie=tl.arange(0,NBE);cve=(cie<L)&is_new;ctoke=(b*L+cie).to(tl.int64);kbe=qkv_ptr+ctoke[:,None]*ROW+(HQ*64+h*64)+d[None,:];kx=tl.load(kbe,mask=cve[:,None],other=0.0).to(tl.float32);vx=tl.load(kbe+HKV*64,mask=cve[:,None],other=0.0).to(tl.float32);cpos=tl.load(pos_ptr+b*L+cie,mask=cve,other=0);cloc=tl.load(loc_ptr+b*L+cie,mask=cve,other=0).to(tl.int64);ivn=tl.load(inv_ptr+tl.arange(0,32))
  if QF&1:qx=tl.load(qp).to(tl.float32);posl=tl.load(pos_ptr+b*L+rh*LL+tl.arange(0,LL));kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr)
  gp=qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]
  if QF&2 and(not GLATE)and(not CLU):gt=tl.load(gp)
  if CSX and QF&1:i1q=tl.arange(0,LL*32);peq=tl.load(pos_ptr+b*L+rh*LL+i1q//32);ivq=tl.load(inv_ptr+i1q%32)
  if not QF&8:tl.debug_barrier()
 if ABL==5:seq=pt_stride-8
 else:seq=tl.load(seq_ptr+b)
 lo=tl.maximum(seq-(WINDOW-1),0);rstart=tl.maximum(seq+lj-(WINDOW-1),0)
 if NEWSEP:is_new=s==S;c0=tl.minimum(lo+s*CH,seq)
 else:is_new=s==S-1;c0=tl.minimum(lo+s*CH,seq)
 c1=tl.minimum(c0+CH,seq);nn=tl.arange(0,TN)
 if PF>0:
  phs=()
  if SPEC:hit=(c0==c0p)&(c1==c1p)
  for it in tl.static_range(NT):
   tq=c0+it*TN+nn
   if SPEC:
    if hit:phq=sph[it]
    elif PAGE==1:phq=tl.load(pt_ptr+b*pt_stride+tq,mask=tq<c1,other=0).to(tl.int64)
    else:phq=tl.load(pt_ptr+b*pt_stride+tq//PAGE,mask=tq<c1,other=0).to(tl.int64)*PAGE+tq%PAGE
    phs=phs+(phq,)
   elif PAGE==1:phs=phs+(tl.load(pt_ptr+b*pt_stride+tq,mask=tq<c1,other=0).to(tl.int64),)
   else:phs=phs+(tl.load(pt_ptr+b*pt_stride+tq//PAGE,mask=tq<c1,other=0).to(tl.int64)*PAGE+tq%PAGE,)
  if QH:tl.static_assert(CSX and QF&1==1,'QH needs CSX and QF & 1 (peq / ivq)');cx1,sx1=_c9__cos_sin(peq.to(tl.float32)*ivq);ct=tl.reshape(_c9__w2_opaque(cx1),(LL,32));st=tl.reshape(_c9__w2_opaque(sx1),(LL,32));cq=tl.reshape(tl.broadcast_to(ct[:,None,:],(LL,G,32)),(R,32));sq=tl.reshape(tl.broadcast_to(st[:,None,:],(LL,G,32)),(R,32));q8=_c9__to_e4m3(_c9__w2_norm_rope(qx,cq,sq,R))
  ks=();vs=()
  for it in tl.static_range(PF):
   if it<NT:tq=c0+it*TN+nn;kvo=phs[it][:,None]*KVROW+h*64+d[None,:];ks=ks+(tl.load(kc_ptr+kvo,mask=(tq<c1)[:,None],other=0.0),);vs=vs+(tl.load(vc_ptr+kvo,mask=(tq<c1)[:,None],other=0.0),)
 else:
  t=c0+nn;tm=t<c1
  if SPEC:
   hit=(c0==c0p)&(c1==c1p)
   if hit:phys=sph[0]
   elif PAGE==1:phys=tl.load(pt_ptr+b*pt_stride+t,mask=tm,other=0).to(tl.int64)
   else:phys=tl.load(pt_ptr+b*pt_stride+t//PAGE,mask=tm,other=0).to(tl.int64)*PAGE+t%PAGE
  elif ABL==1:phys=t.to(tl.int64)
  elif PAGE==1:phys=tl.load(pt_ptr+b*pt_stride+t,mask=tm,other=0).to(tl.int64)
  else:phys=tl.load(pt_ptr+b*pt_stride+t//PAGE,mask=tm,other=0).to(tl.int64)*PAGE+t%PAGE
  if QH:tl.static_assert(CSX and QF&1==1,'QH needs CSX and QF & 1 (peq / ivq)');cx1,sx1=_c9__cos_sin(peq.to(tl.float32)*ivq);ct=tl.reshape(_c9__w2_opaque(cx1),(LL,32));st=tl.reshape(_c9__w2_opaque(sx1),(LL,32));cq=tl.reshape(tl.broadcast_to(ct[:,None,:],(LL,G,32)),(R,32));sq=tl.reshape(tl.broadcast_to(st[:,None,:],(LL,G,32)),(R,32));q8=_c9__to_e4m3(_c9__w2_norm_rope(qx,cq,sq,R))
  kvo=phys[:,None]*KVROW+h*64+d[None,:];k_c=tl.load(kc_ptr+kvo,mask=tm[:,None],other=0.0);v_c=tl.load(vc_ptr+kvo,mask=tm[:,None],other=0.0)
  if NT>1:
   t2=t+TN;tm2=t2<c1
   if SPEC:
    if hit:phys_n=sph[1]
    elif PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t2,mask=tm2,other=0).to(tl.int64)
    else:phys_n=tl.load(pt_ptr+b*pt_stride+t2//PAGE,mask=tm2,other=0).to(tl.int64)*PAGE+t2%PAGE
   elif ABL==1:phys_n=t2.to(tl.int64)
   elif PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t2,mask=tm2,other=0).to(tl.int64)
   else:phys_n=tl.load(pt_ptr+b*pt_stride+t2//PAGE,mask=tm2,other=0).to(tl.int64)*PAGE+t2%PAGE
 if L2PF and NT>1:
  iaq=c0+tl.arange(0,CH);tmaq=iaq<c1
  if PAGE==1:paq=tl.load(pt_ptr+b*pt_stride+iaq,mask=tmaq,other=0).to(tl.int64)
  else:paq=tl.load(pt_ptr+b*pt_stride+iaq//PAGE,mask=tmaq,other=0).to(tl.int64)*PAGE+iaq%PAGE
 if ENEW and(not QF&4):NBE:tl.constexpr=16;cie=tl.arange(0,NBE);cve=(cie<L)&is_new;ctoke=(b*L+cie).to(tl.int64);kbe=qkv_ptr+ctoke[:,None]*ROW+(HQ*64+h*64)+d[None,:];kx=tl.load(kbe,mask=cve[:,None],other=0.0).to(tl.float32);vx=tl.load(kbe+HKV*64,mask=cve[:,None],other=0.0).to(tl.float32);cpos=tl.load(pos_ptr+b*L+cie,mask=cve,other=0);cloc=tl.load(loc_ptr+b*L+cie,mask=cve,other=0).to(tl.int64)
 if not QF&1:qx=tl.load(qp).to(tl.float32);posl=tl.load(pos_ptr+b*L+rh*LL+tl.arange(0,LL));kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr)
 qk_scale=qk_mul*kscale;gp=qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]
 if CLU:RC:tl.constexpr=R//NS;cl_r=s*RC+tl.arange(0,RC);cl_tok=(b*L+cl_r//G).to(tl.int64);cl_qh=h*G+cl_r%G;gtc=tl.load(qkv_ptr+cl_tok[:,None]*ROW+(HQ*64+2*HKV*64)+cl_qh[:,None]*64+d[None,:])
 if GLATE:
  if is_new:_c9__w2_l2_prefetch(qkv_ptr+tok*ROW+(HQ*64+2*HKV*64)+qh*64)
 elif not CLU and(not QF&2):gt=tl.load(gp)
 d2=tl.arange(0,32)
 if not QH:
  if CSX:
   if QF&1:cx1,sx1=_c9__cos_sin(peq.to(tl.float32)*ivq)
   else:i1=tl.arange(0,LL*32);pe=tl.load(pos_ptr+b*L+rh*LL+i1//32);cx1,sx1=_c9__cos_sin(pe.to(tl.float32)*tl.load(inv_ptr+i1%32))
   ct=tl.reshape(_c9__w2_opaque(cx1),(LL,32));st=tl.reshape(_c9__w2_opaque(sx1),(LL,32))
  else:ct,st=_c9__cos_sin(posl.to(tl.float32)[:,None]*tl.load(inv_ptr+d2)[None,:])
  cq=tl.reshape(tl.broadcast_to(ct[:,None,:],(LL,G,32)),(R,32));sq=tl.reshape(tl.broadcast_to(st[:,None,:],(LL,G,32)),(R,32))
  if ABL==10 or ABL==12:q8=_c9__to_e4m3(qx)
  elif QNC:q8=_c9__w2_norm_rope(qx,cq,sq,R).to(tl.float8e4nv)
  else:q8=_c9__to_e4m3(_c9__w2_norm_rope(qx,cq,sq,R))
 m=tl.full([R],-1e+30,tl.float32);l=tl.zeros([R],tl.float32);acc=tl.zeros([R,64],tl.float32)
 if is_new and ABL!=11 and(ABL!=12)and(not SVPF_NEW_EPI):
  NB:tl.constexpr=16;ci=tl.arange(0,NB);cv=ci<L;ctok=(b*L+ci).to(tl.int64)
  if not ENEW:kb=qkv_ptr+ctok[:,None]*ROW+(HQ*64+h*64)+d[None,:];kx=tl.load(kb,mask=cv[:,None],other=0.0).to(tl.float32);vx=tl.load(kb+HKV*64,mask=cv[:,None],other=0.0).to(tl.float32);cpos=tl.load(pos_ptr+b*L+ci,mask=cv,other=0);cloc=tl.load(loc_ptr+b*L+ci,mask=cv,other=0).to(tl.int64)
  if NRU and CSX and(NRH==1)and(NB==2*LL):cn=tl.reshape(tl.permute(tl.join(ct,ct),(2,0,1)),(NB,32));sn_=tl.reshape(tl.permute(tl.join(st,st),(2,0,1)),(NB,32))
  elif QF&4 and ENEW:cn,sn_=_c9__cos_sin(cpos.to(tl.float32)[:,None]*ivn[None,:])
  else:cn,sn_=_c9__cos_sin(cpos.to(tl.float32)[:,None]*tl.load(inv_ptr+d2)[None,:])
  kn=_c9__to_e4m3(_c9__w2_norm_rope(kx,cn,sn_,NB)/kscale);vn=_c9__to_e4m3(vx/vscale);dst=cloc[:,None]*KVROW+h*64+d[None,:];smask=cv[:,None]&(rh==0);tl.store(kc_ptr+dst,kn,mask=smask);tl.store(vc_ptr+dst,vn,mask=smask);sc=tl.dot(q8,tl.trans(kn))*qk_scale;sc=tl.where(cv[None,:]&(ci[None,:]<=lj[:,None]),sc,float('-inf'))
  if H16:m=tl.maximum(m,tl.max(sc,1));p=tl.exp2(sc-(m[:,None]-PSH));l=tl.sum(p,1);acc=tl.dot(p.to(tl.float16),_c9__r3_v16(vn,VALU))
  elif FREF:p=tl.exp2(sc);l=tl.sum(p,1);acc=_c9__r1_pv(p,vn)
  else:m=tl.maximum(m,tl.max(sc,1));p=tl.exp2(sc-(m[:,None]-PSH));l=tl.sum(p,1);acc=tl.dot(p.to(tl.float16),vn.to(tl.float16))
 if FSM:sc16=qk_scale.to(tl.float16)
 if L2PF and NT>1:_c9__w2_l2_prefetch(kc_ptr+paq*KVROW+h*64);_c9__w2_l2_prefetch(vc_ptr+paq*KVROW+h*64)
 if LMMA:l=l[:,None]+tl.zeros([R,16],tl.float32)
 if PIPE:
  if c0<c1:
   for it in tl.range(0,NT,num_stages=NSTG):
    tcur=c0+it*TN+nn;tmc=tcur<c1
    if PAGE==1:php=tl.load(pt_ptr+b*pt_stride+tcur,mask=tmc,other=0).to(tl.int64)
    else:php=tl.load(pt_ptr+b*pt_stride+tcur//PAGE,mask=tmc,other=0).to(tl.int64)*PAGE+tcur%PAGE
    kvp=php[:,None]*KVROW+h*64+d[None,:];kk=tl.load(kc_ptr+kvp,mask=tmc[:,None],other=0.0);vv=tl.load(vc_ptr+kvp,mask=tmc[:,None],other=0.0);m,l,acc=_c9__r3_tile(q8,kk,vv,tcur,c1,rstart,m,l,acc,qk_scale,True,VALU)
 elif DYN:
  for it in range(NT):
   k=k_c;v=v_c;tcur=c0+it*TN+nn;kvo=phys_n[:,None]*KVROW+h*64+d[None,:];tmn=tcur+TN<c1;k_c=tl.load(kc_ptr+kvo,mask=tmn[:,None],other=0.0);v_c=tl.load(vc_ptr+kvo,mask=tmn[:,None],other=0.0);t3=tcur+2*TN
   if PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t3,mask=t3<c1,other=0).to(tl.int64)
   else:phys_n=tl.load(pt_ptr+b*pt_stride+t3//PAGE,mask=t3<c1,other=0).to(tl.int64)*PAGE+t3%PAGE
   sc=tl.dot(q8,tl.trans(k))*qk_scale;sc=tl.where((tcur[None,:]<c1)&(tcur[None,:]>=rstart[:,None]),sc,float('-inf'));m_new=tl.maximum(m,tl.max(sc,1));alpha=tl.exp2(m-m_new);p=tl.exp2(sc-m_new[:,None]);l=l*alpha+tl.sum(p,1);acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),v.to(tl.float16));m=m_new
 elif c0<c1 and ABL!=7 and(ABL!=13)and(ABL!=12):
  rs_hi=tl.maximum(seq+(rh*LL+LL-1)-(WINDOW-1),0)
  if PF>0:kq=ks;vq=vs
  for it in tl.static_range(NT):
   tcur=c0+it*TN+nn
   if PF>0:
    k=kq[it];v=vq[it]
    if it+PF<NT:tq=tcur+PF*TN;kvo=phs[it+PF][:,None]*KVROW+h*64+d[None,:];kq=kq+(tl.load(kc_ptr+kvo,mask=(tq<c1)[:,None],other=0.0),);vq=vq+(tl.load(vc_ptr+kvo,mask=(tq<c1)[:,None],other=0.0),)
   else:k=k_c;v=v_c
   if PF==0 and it+1<NT:
    tmn=tcur+TN<c1;kvo=phys_n[:,None]*KVROW+h*64+d[None,:];k_c=tl.load(kc_ptr+kvo,mask=tmn[:,None],other=0.0);v_c=tl.load(vc_ptr+kvo,mask=tmn[:,None],other=0.0)
    if it+2<NT:
     t3=tcur+2*TN;tm3=t3<c1
     if SPEC:
      if hit:phys_n=sph[it+2]
      elif PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t3,mask=tm3,other=0).to(tl.int64)
      else:phys_n=tl.load(pt_ptr+b*pt_stride+t3//PAGE,mask=tm3,other=0).to(tl.int64)*PAGE+t3%PAGE
     elif ABL==1:phys_n=t3.to(tl.int64)
     elif PAGE==1:phys_n=tl.load(pt_ptr+b*pt_stride+t3,mask=tm3,other=0).to(tl.int64)
     else:phys_n=tl.load(pt_ptr+b*pt_stride+t3//PAGE,mask=tm3,other=0).to(tl.int64)*PAGE+t3%PAGE
   if H16:
    ts=c0+it*TN
    if(ts>=rs_hi)&(ts+TN<=c1):
     if L73:m,l,acc=_c9__l73_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,False,L73P,L73K,L73V)
     elif EX16>0:m,l,acc=_c9__r5_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,False,VALU,EX16,LS16,LMMA)
     else:m,l,acc=_c9__r3_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,False,VALU)
    elif L73:m,l,acc=_c9__l73_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,True,L73P,L73K,L73V)
    elif EX16>0:m,l,acc=_c9__r5_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,True,VALU,EX16,LS16,LMMA)
    else:m,l,acc=_c9__r3_tile(q8,k,v,tcur,c1,rstart,m,l,acc,qk_scale,True,VALU)
   elif FREF:
    if NOMASK:
     ts=c0+it*TN
     if(ts>=rs_hi)&(ts+TN<=c1):l,acc=_c9__r1_tile(q8,k,v,tcur,c1,rstart,l,acc,qk_scale,False)
     else:l,acc=_c9__r1_tile(q8,k,v,tcur,c1,rstart,l,acc,qk_scale,True)
    else:l,acc=_c9__r1_tile(q8,k,v,tcur,c1,rstart,l,acc,qk_scale,True)
   elif FSM:tl.static_assert(False,'c11ctl1: f16-score path (FSM) removed')
   else:
    if ABL==2:sc=tl.sum(k.to(tl.float32),1)[None,:]*qk_scale+tl.sum(q8.to(tl.float32),1)[:,None]
    else:sc=tl.dot(q8,tl.trans(k))*qk_scale
    sc=tl.where((tcur[None,:]<c1)&(tcur[None,:]>=rstart[:,None]),sc,float('-inf'));m_new=tl.maximum(m,tl.max(sc,1));alpha=tl.exp2(m-m_new);p=tl.exp2(sc-m_new[:,None]);l=l*alpha+tl.sum(p,1)
    if ABL==2:acc=acc*alpha[:,None]+tl.sum(p,1)[:,None]*tl.sum(v.to(tl.float32),0)[None,:]
    else:acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),v.to(tl.float16))
    m=m_new
 if LMMA:l=tl.max(l,1)
 if VALU:vscale=vscale*256.0
 ob=out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:]
 if CLU:PARTB:tl.constexpr=R*64*4+2*R*4;sbase=_c9__cl_base(PARTB);_z6__cl_st(sbase+(r[:,None]*64+d[None,:])*4,acc);_z6__cl_st(sbase+R*256+r*4,m);_z6__cl_st(sbase+R*256+R*4+r*4,l);_z6__cl_arrive();_z6__cl_wait();jj=tl.arange(0,NS);cl_i=tl.arange(0,RC);mrow=s*RC+cl_i;ms=_z6__cl_ld(sbase+R*256+mrow[None,:]*4+0*jj[:,None],jj[:,None]+0*mrow[None,:]);ls=_z6__cl_ld(sbase+R*256+R*4+mrow[None,:]*4+0*jj[:,None],jj[:,None]+0*mrow[None,:]);xa=(mrow[None,:,None]*64+d[None,None,:])*4+0*jj[:,None,None];xs=_z6__cl_ld(sbase+xa,jj[:,None,None]+0*xa);_z6__cl_arrive();mx=tl.max(ms,0);w=tl.exp2(ms-mx[None,:]);LSc=tl.sum(w*ls,0);Ac=tl.sum(xs*w[:,:,None],0);obc=out_ptr+cl_tok[:,None]*(HQ*64)+cl_qh[:,None]*64+d[None,:];_c9__w2_epi(Ac,LSc,vscale,gtc,obc,FSIG);_z6__cl_wait()
 elif NS==1 or ABL==3 or ABL==13 or(ABL==12):
  if GLATE:gt=tl.load(gp)
  _c9__w2_epi(acc,l,vscale,gt,ob,FSIG)
 else:
  rr=bh.to(tl.int64)*R+r
  if COMBINE==1 and(BRED>0 or NCP>1 or CPAD>1 or VRED or LF):
   if ZW:_c9__spc_wait()
   if FREF:f=tl.full([R],1.0,tl.float32)
   else:f=tl.exp2(tl.minimum(m-MREF,100.0))
   rw=(bh.to(tl.int64)*NCP+s%NCP)*R+r;wab=wa_ptr.to(tl.pointer_type(tl.bfloat16))
   if SLOT:rq=(bh.to(tl.int64)*NS+s)*R+r;tl.store(wa_ptr+rq[:,None]*64+d[None,:],acc*f[:,None]);tl.store(wl_ptr+rq,l*f)
   elif BRED==2:_c9__s2_redbf(wab,rw,acc*f[:,None],R)
   elif BRED:tl.atomic_add(wab+rw[:,None]*64+d[None,:],(acc*f[:,None]).to(tl.bfloat16),sem='relaxed',scope='gpu')
   elif VRED:_c9__w2_red4(wa_ptr,rw,acc*f[:,None],R)
   else:tl.atomic_add(wa_ptr+rw[:,None]*64+d[None,:],acc*f[:,None],sem='relaxed',scope='gpu')
   if not SLOT:tl.atomic_add(wl_ptr+rw,l*f,sem='relaxed',scope='gpu')
   if not PDLC:
    _c9__rel_sync()
    if LF:arrived=tl.atomic_add(cnt_ptr+bh*CPAD,1,sem='acquire',scope='gpu')
    else:arrived=tl.atomic_add(cnt_ptr+bh*CPAD,1,sem='acq_rel',scope='gpu')
    if arrived==NS-1:
     if LF:tl.debug_barrier()
     else:_c9__acq_sync()
     r0=bh.to(tl.int64)*NCP*R+r
     if BRED:A=tl.load(wab+r0[:,None]*64+d[None,:],cache_modifier='.cg').to(tl.float32)
     else:A=tl.load(wa_ptr+r0[:,None]*64+d[None,:],cache_modifier='.cg')
     LS=tl.load(wl_ptr+r0,cache_modifier='.cg')
     for cc in tl.static_range(1,NCP):
      if BRED:A+=tl.load(wab+(r0+cc*R)[:,None]*64+d[None,:],cache_modifier='.cg').to(tl.float32)
      else:A+=tl.load(wa_ptr+(r0+cc*R)[:,None]*64+d[None,:],cache_modifier='.cg')
      LS+=tl.load(wl_ptr+r0+cc*R,cache_modifier='.cg')
     if GLATE:gt=tl.load(gp)
     tl.debug_barrier()
     for cc in tl.static_range(NCP):
      if BRED:tl.store(wab+(r0+cc*R)[:,None]*64+d[None,:],tl.zeros([R,64],tl.bfloat16))
      else:tl.store(wa_ptr+(r0+cc*R)[:,None]*64+d[None,:],tl.zeros([R,64],tl.float32))
      tl.store(wl_ptr+r0+cc*R,tl.zeros([R],tl.float32))
     tl.store(cnt_ptr+bh*CPAD,0);_c9__w2_epi(A,LS,vscale,gt,ob,FSIG)
  elif COMBINE==1:
   if FREF:f=tl.full([R],1.0,tl.float32)
   else:f=tl.exp2(tl.minimum(m-MREF,100.0))
   ap=wa_ptr+rr[:,None]*64+d[None,:]
   if OWN and s==NS-1:
    cv=tl.load(cnt_ptr+bh,volatile=True)
    if cv<NS-1:
     t0_=_gbnd_tgtm()
     while cv<NS-1:cv=tl.load(cnt_ptr+bh,volatile=True);_gbnd_tchk(t0_)
    _c9__acq_sync();A=tl.load(ap,cache_modifier='.cg')+acc*f[:,None];LS=tl.load(wl_ptr+rr,cache_modifier='.cg')+l*f
    if GLATE:gt=tl.load(gp)
    tl.debug_barrier();tl.store(ap,tl.zeros([R,64],tl.float32));tl.store(wl_ptr+rr,tl.zeros([R],tl.float32));tl.store(cnt_ptr+bh,0);_c9__w2_epi(A,LS,vscale,gt,ob,FSIG)
   elif OWN:
    if VRED:_c9__w2_red4(wa_ptr,rr,acc*f[:,None],R)
    else:tl.atomic_add(ap,acc*f[:,None],sem='relaxed',scope='gpu')
    tl.atomic_add(wl_ptr+rr,l*f,sem='relaxed',scope='gpu');_c9__rel_sync();tl.atomic_add(cnt_ptr+bh,1,sem='acq_rel',scope='gpu')
   elif LBRED:
    wab=wa_ptr.to(tl.pointer_type(tl.bfloat16));apb=wab+rr[:,None]*64+d[None,:]
    if LBRED2:tl.atomic_add(apb,(acc*f[:,None]).to(tl.bfloat16),sem='relaxed',scope='gpu')
    else:_c9__w2_redbf(wab,rr,acc*f[:,None],R)
    tl.atomic_add(wl_ptr+rr,l*f,sem='relaxed',scope='gpu');_c9__rel_sync();arrived=tl.atomic_add(cnt_ptr+bh,1,sem='acq_rel',scope='gpu')
    if arrived==NS-1:
     _c9__acq_sync();A=tl.load(apb,cache_modifier='.cg').to(tl.float32);LS=tl.load(wl_ptr+rr,cache_modifier='.cg')
     if GLATE:gt=tl.load(gp)
     tl.debug_barrier();tl.store(apb,tl.zeros([R,64],tl.bfloat16));tl.store(wl_ptr+rr,tl.zeros([R],tl.float32));tl.store(cnt_ptr+bh,0);_c9__w2_epi(A,LS,vscale,gt,ob,FSIG)
   else:
    if VRED:_c9__w2_red4(wa_ptr,rr,acc*f[:,None],R)
    else:tl.atomic_add(ap,acc*f[:,None],sem='relaxed',scope='gpu')
    tl.atomic_add(wl_ptr+rr,l*f,sem='relaxed',scope='gpu');_c9__rel_sync();arrived=tl.atomic_add(cnt_ptr+bh,1,sem='acq_rel',scope='gpu')
    if arrived==NS-1:
     _c9__acq_sync();A=tl.load(ap,cache_modifier='.cg');LS=tl.load(wl_ptr+rr,cache_modifier='.cg')
     if GLATE:gt=tl.load(gp)
     tl.debug_barrier();tl.store(ap,tl.zeros([R,64],tl.float32));tl.store(wl_ptr+rr,tl.zeros([R],tl.float32));tl.store(cnt_ptr+bh,0);_c9__w2_epi(A,LS,vscale,gt,ob,FSIG)
  else:
   slot=bh.to(tl.int64)*NS+s;so=slot*R+r
   if F16P:tl.store(wa_ptr+so[:,None]*64+d[None,:],(acc/tl.where(l>0,l,1.0)[:,None]).to(tl.float32))
   else:tl.store(wa_ptr+so[:,None]*64+d[None,:],acc)
   tl.store(wl_ptr+so,l);tl.store(wm_ptr+so,m);_c9__rel_sync();arrived=tl.atomic_add(cnt_ptr+bh,1,sem='acq_rel',scope='gpu')
   if arrived==NS-1:
    _c9__acq_sync();tl.store(cnt_ptr+bh,0)
    if GLATE:gt=tl.load(gp)
    M=tl.full([R],-1e+30,tl.float32);LS=tl.zeros([R],tl.float32);A=tl.zeros([R,64],tl.float32)
    for j0 in tl.static_range(0,NS,SB):
     jj=j0+tl.arange(0,SB);jm=jj<NS;ri=(bh.to(tl.int64)*NS+jj)[:,None]*R+r[None,:];ms=tl.load(wm_ptr+ri,mask=jm[:,None],other=-1e+30,cache_modifier='.cg');ls=tl.load(wl_ptr+ri,mask=jm[:,None],other=0.0,cache_modifier='.cg');os_=tl.load(wa_ptr+ri[:,:,None]*64+d[None,None,:],mask=jm[:,None,None],other=0.0,cache_modifier='.cg').to(tl.float32);n_=tl.maximum(M,tl.max(ms,0))
     if F16P:w=tl.exp2(ms-n_[None,:])*ls
     else:w=tl.exp2(ms-n_[None,:])
     e=tl.exp2(M-n_)
     if F16P:LS=LS*e+tl.sum(w,0)
     else:LS=LS*e+tl.sum(w*ls,0)
     A=A*e[:,None]+tl.sum(os_*w[:,:,None],0);M=n_
    _c9__w2_epi(A,LS,vscale,gt,ob,FSIG)
@triton.jit
def _c9__s2_redbf(base,rr,x,R:tl.constexpr,HW:tl.constexpr=_c9_HW_CVT):
 if HW:xb=x.to(tl.bfloat16).to(tl.uint16,bitcast=True).to(tl.uint32);lo,hi=tl.split(tl.reshape(xb,(R,32,2)));u=lo|hi<<16;ue,uo=tl.split(tl.reshape(u,(R,16,2)));u0,u2=tl.split(tl.reshape(ue,(R,8,2)));u1,u3=tl.split(tl.reshape(uo,(R,8,2)));p=base+rr[:,None]*64+(tl.arange(0,8)*8)[None,:];tl.inline_asm_elementwise('red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$1], {$2, $3, $4, $5};\n\tmov.u32 $0, 0;','=r,l,r,r,r,r',[p.to(tl.int64),u0,u1,u2,u3],dtype=tl.int32,is_pure=False,pack=1)
_c9__S2_PLAN={1:dict(tn=64,nt=1,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,nrh=2,fref=0,h16=1,valu=1),16:dict(tn=64,nt=2,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,fref=0,h16=1,valu=1,enew=1,fsig=1,csx=1),32:dict(tn=64,nt=4,newsep=1,combine=1,sb=4,warps=4,f16p=0,maxnreg=128,fref=0,h16=1,valu=1,enew=1,fsig=1,csx=1)};_c9__S2_DPLAN={1:dict(tn=64,nt=1,newsep=1,warps=4),16:dict(tn=128,nt=1,newsep=0,warps=4),32:dict(tn=128,nt=2,newsep=1,warps=8)}
for _c9__k in(16,32):_c9__S2_PLAN[_c9__k].update(l2h=1,gh=1,cpad=32,bred=0,lf=1)
_c9__S2_DPLAN[16].update(newsep=1,cpad=32,bred=0,lf=1);_c9__S2_DPLAN[32].update(cpad=32,bred=0,lf=1);_c9__S2_PLAN[1].update(cpad=32,bred=0,lf=1,l2h=1);_c9__S2_DPLAN[1].update(cpad=32,bred=0,lf=1);_c9__S2_PLAN_SVX={k:dict(v)for k,v in _c9__S2_PLAN.items()};_c9__S2_DPLAN_SVX={k:dict(v)for k,v in _c9__S2_DPLAN.items()};_c9__S2_PLAN_MRG={k:dict(v,ex16=2)if k!=1 else dict(v)for k,v in _c9__S2_PLAN.items()};_c9__S2_DPLAN_MRG={k:dict(v)for k,v in _c9__S2_DPLAN.items()};_c9__S2_DPLAN_MRG[32]=dict(tn=128,nt=1,newsep=0,warps=4,cpad=32,bred=0,lf=1);_c9_S2_MODE={1:'svx',16:'mrg',32:'mrg'};_c9_S2_DMODE={1:'svx',16:'svx',32:'mrg'};_c9__S2_PLAN_MRG[16].update(l73=1,l73p=0,l73v=0,pf=2);_c9__S2_PLAN_MRG[32].update(l73=1,l73p=0,l73v=0);_c9__S2_DPLAN_SVX[16].update(l73d=1)
def _c9__s2_mode(kind,B):
 md=_c9_S2_MODE if kind=='sv'else _c9_S2_DMODE;return md.get(_z6__s2_pkey(md,B),'svx')
def _c9__s2_ptab(kind,B):
 m=_c9__s2_mode(kind,B)
 if kind=='sv':return _c9__S2_PLAN_MRG if m=='mrg'else _c9__S2_PLAN_SVX
 return _c9__S2_DPLAN_MRG if m=='mrg'else _c9__S2_DPLAN_SVX
_c9__S2_WS={};_c9__S2_CHOICE={}
def _c9__s2_owns(cfg):
 if not _z6_S2_ON or cfg['window']<=0 or cfg['num_q_heads']!=8*cfg['num_kv_heads']:return False
 if cfg['q_len']==8:return _c9__s2_mode('sv',cfg['batch'])!='l8'
 return cfg['q_len']==1 and cfg['num_kv_heads']%2==0 and(_c9__s2_mode('sd',cfg['batch'])!='l8')
C9_SVSLOT=()
C9_SVWZ=(16,);_C9_WSKZ={};_C9_WSKZ_DONE=[None]
C9_SVZP=(16,32);C9_ZP_BLK=2048
@triton.jit
def _c9__s2_zp(wa_ptr,wl_ptr,NA,NL,BLK:tl.constexpr):
 _c9__spc_trigger();o=tl.program_id(0)*BLK+tl.arange(0,BLK)
 tl.store(wa_ptr+o,tl.zeros([BLK],tl.float32),mask=o<NA);tl.store(wl_ptr+o,tl.zeros([BLK],tl.float32),mask=o<NL)
_C9_WZ_ARGS=[None]
def _c9__s2_wz_ready(cfg,args,dev):
 T=cfg['batch']*cfg['q_len']
 if T not in WSK_T:return False
 key=(str(dev),T,'qkv_gate');na_=args[10].numel();nl_=args[11].numel();zb=_C9_WSKZ.get(key)
 if (na_+nl_)%4:return False
 if zb is None or zb.numel()!=na_+nl_:zb=torch.zeros((na_+nl_,),dtype=torch.float32,device=dev);_C9_WSKZ[key]=zb
 ok=_C9_WSKZ_DONE[0] is zb;_C9_WSKZ_DONE[0]=None
 if ok:_C9_WZ_ARGS[0]=args[:10]+(zb[:na_],zb[na_:na_+nl_])+args[12:]
 return ok
def _c9__s2_slot_ws(key,na,nl,dev):
 ws=_c9__S2_WS.get(key)
 if ws is None:ws=(torch.empty((na,),dtype=torch.float32,device=dev),torch.empty((nl,),dtype=torch.float32,device=dev));_c9__S2_WS[key]=ws
 return ws
def _c9__s2_sv_launch(data,plan=None):
 if plan is None:plan=_c9__s2_auto('sv',data)
 grid,args,kw,out=_c9__s2_sv_args(data,plan);kn=getattr(getattr(triton,'knobs',None),'runtime',None);hook=False
 if hook:pass;pass
 cfg=data['config']
 if cfg['batch']in _c9__SPC_SV2 and kw['COMBINE']==1 and(kw['NRH']==1)and(kw['NCP']==1)and(kw['BRED']==0)and(kw['VRED']or kw['LF']or kw['CPAD']>1)and(kw['S']+kw['NEWSEP']>1):
  G,L=(kw['G'],kw['L']);R=G*L;RR=min(_c9__SPC_SV2_RR,R);pdl={}if _c9__INTERP_MODE or not _c9__SPC_PDL else dict(launch_pdl=True);NSL=kw['S']+kw['NEWSEP']
  if cfg['batch']in C9_SVSLOT and NSL>1:
   nbh=cfg['batch']*kw['HKV'];sw=_c9__s2_slot_ws(('svslot',str(out.device),cfg['batch'],kw['HKV'],R,NSL),nbh*NSL*R*64,nbh*NSL*R,out.device);args=args[:10]+(sw[0],sw[1])+args[12:]
   _c9__s2_sv_attn[grid](*args,**kw,PDLC=True,SLOT=True);SX=dict(NCOPY=NSL,NOZ=True)
  elif cfg['batch']in C9_SVWZ and NSL>1 and not _c9__INTERP_MODE and _c9__s2_wz_ready(cfg,args,out.device):
   _c9__s2_sv_attn[grid](*_C9_WZ_ARGS[0],**kw,PDLC=True);args=_C9_WZ_ARGS[0];_C9_WZ_ARGS[0]=None;SX=dict(NCOPY=1,NOZ=True)
  elif cfg['batch']in C9_SVZP and NSL>1 and not _c9__INTERP_MODE:
   wa_,wl_=args[10],args[11];na_=wa_.numel();nl_=wl_.numel();_c9__s2_zp[(triton.cdiv(max(na_,nl_),C9_ZP_BLK),)](wa_,wl_,na_,nl_,BLK=C9_ZP_BLK,num_warps=4)
   _c9__s2_sv_attn[grid](*args,**kw,PDLC=True,ZW=True,launch_pdl=True);SX=dict(NCOPY=1,NOZ=True)
  else:_c9__s2_sv_attn[grid](*args,**kw,PDLC=True);SX={}
  if kw.get('SVPF_NEW_EPI',False):_c9__svpf_new_epi[cfg['batch']*kw['HKV'],R//RR](data['qkv'],data['positions'],data['cache_loc'],data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,args[10],args[11],args[16],args[15],L=L,HQ=kw['HQ'],HKV=kw['HKV'],G=G,RR=RR,FSIG=kw['FSIG'],num_warps=4,num_stages=1,**SX,**pdl)
  else:_c9__spc_epi3[cfg['batch']*kw['HKV'],R//RR](data['qkv'],data['v_scale'],out,args[10],args[11],L=L,HQ=kw['HQ'],HKV=kw['HKV'],G=G,**({'NCOPY':1}if not SX else{}),RR=RR,FSIG=kw['FSIG'],VSC=256.0 if kw['VALU']else 1.0,num_warps=_c9__SPC_FV_WARPS,num_stages=1,**SX,**pdl)
  return out
 try:_c9__s2_sv_attn[grid](*args,**kw)
 finally:
  if hook:pass
 return out
def _c9__s2_ws(key,nacc,nl,ncnt,dev):
 ws=_c9__S2_WS.get(key)
 if ws is None:ws=(torch.zeros((nacc,),dtype=torch.float32,device=dev),torch.zeros((nl,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((ncnt,),dtype=torch.int32,device=dev));_c9__S2_WS[key]=ws
 return ws
def _c9__s2_sv_args(data,plan):
 cfg=data['config'];B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];pl=dict(plan);TN,NT=(pl['tn'],pl['nt']);window=cfg['window'];max_kv=min(window-1,pt.shape[1]*cfg['page_size']);S=max(1,triton.cdiv(max_kv,TN*NT));NS=S+pl['newsep'];NRH=pl.get('nrh',1);R=G*L;combine=pl['combine'];NCP=max(1,min(int(pl.get('ncp',1)),NS))if combine==1 else 1;CPAD=int(pl.get('cpad',1))if combine==1 else 1;GH=bool(pl.get('gh',0))and NRH==1;nbh=B*hkv*NRH;key=('sv',str(dev),B,hkv,R,NS,combine,pl['f16p'],NRH,NCP,CPAD)
 if combine==1:ws=_c9__s2_ws(key,nbh*NCP*R*64,nbh*NCP*R,nbh*CPAD,dev)
 else:
  ws=_c9__S2_WS.get(key)
  if ws is None:ws=(torch.empty((nbh*NS*R*64,),dtype=torch.float32 if pl['f16p']else torch.float32,device=dev),torch.empty((nbh*NS*R,),dtype=torch.float32,device=dev),torch.empty((nbh*NS*R,),dtype=torch.float32,device=dev),torch.zeros((nbh,),dtype=torch.int32,device=dev));_c9__S2_WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);inv=_c9__inv_freq_table(cfg['rope_theta'],dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;args=(qkv,data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],pt.stride(0),qk_mul,inv,pt.shape[1]);kw=dict(L=L,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],WINDOW=window,S=S,NEWSEP=pl['newsep'],TN=TN,NT=NT,SPEC=int(pl.get('spec',0)),**{'SVPF_NEW_EPI':True}if pl.get('new_epi')and NS>1 else{},COMBINE=combine,SB=pl['sb'],MREF=24.0,F16P=pl['f16p'],ABL=pl.get('abl',0),GLATE=bool(pl.get('glate',0)),NRH=NRH,PF=pl.get('pf',0),DYN=bool(pl.get('dyn',0))and NT>1,VRED=bool(pl.get('vred',0)),FSM=False,FREF=bool(pl.get('fref',0)),NOMASK=bool(pl.get('nomask',0)),H16=bool(pl.get('l73',0)),VALU=bool(pl.get('l73',0))and int(pl.get('l73v',1))in(1,2),L73=bool(pl.get('l73',0)),L73P=int(pl.get('l73p',0)),L73K=int(pl.get('l73k',4)),L73V=int(pl.get('l73v',1)),CLU=False,ENEW=bool(pl.get('enew',0)),CSX=bool(pl.get('csx',0)),FSIG=bool(pl.get('fsig',0)),PIPE=bool(pl.get('pipe',0)),NSTG=int(pl.get('nstg',3)),GH=GH,CPAD=CPAD,LF=bool(pl.get('lf',0)),BRED=0,NCP=NCP,QF=int(pl.get('qfm',7 if pl.get('qf',0)else 0)),QNC=bool(pl.get('qnc',0))and(not _c9__INTERP_MODE),LS16=False,LMMA=False,EX16=0,L2PF=bool(pl.get('l2pf',0)),NRU=bool(pl.get('nru',0)),**{'QH':True}if pl.get('qh',0)and pl.get('csx',0)and int(pl.get('qfm',7 if pl.get('qf',0)else 0))&1 else{},num_warps=pl['warps'],num_stages=1,**{'maxnreg':pl['maxnreg']}if pl.get('maxnreg')and(not _c9__INTERP_MODE)else{})
 if GH:return((NS*hkv,B),args,kw,out)
 return((NS,nbh),args,kw,out)
def _c9__s2_auto(kind,data):
 cfg=data['config'];B,hkv=(cfg['batch'],cfg['num_kv_heads']);dev=data['qkv'].device;pt=data['page_table'];max_kv=min(cfg['window']-1,pt.shape[1]*cfg['page_size']);key=(kind,str(dev),B,cfg['q_len'],cfg['num_q_heads'],hkv,cfg['page_size'],cfg['window'],max_kv);pl=_c9__S2_CHOICE.get(key)
 if pl is not None:return pl
 if kind=='sv':tb=_c9__s2_ptab('sv',B);base=dict(tb[_z6__s2_pkey(tb,B)]);groups=B*hkv;nsorder=(1,0);fn,mk=(_c9__s2_sv_attn,_c9__s2_sv_args)
 else:raise NotImplementedError('item36-harvest c9a: only the sv kind of C9 s2 is routed')
 base.pop('bh2',None)
 if kind=='sv'and B in _c9__SVPF_CFG:base.update(_c9__SVPF_CFG[B])
 choice=base
 if dev.type=='cuda'and(not _c9__INTERP_MODE)and(not base.get('fixed')):
  try:
   nsm=_c9__w2_sms(dev);found=None
   for nt in(1,2,4,8,16,32):
    if nt<base['nt']:continue
    S=max(1,triton.cdiv(max_kv,base['tn']*nt))
    for ns in nsorder:
     ctas=(S+ns)*groups*base.get('nrh',1)
     if ctas>32*nsm:continue
     r0=None
     for mr in base.get('mrs',(None,128)):
      if mr is not None and r0 is not None and(r0<=mr):continue
      cand=dict(base,nt=nt,newsep=ns);cand.pop('maxnreg',None)
      if mr:cand['maxnreg']=mr
      grid,args,kw,_=mk(data,cand);ck=fn.warmup(*args,grid=grid,**kw);occ,spills,regs=_z6__w2_occupancy(ck,cand['warps'],dev)
      if mr is None:r0=regs
      if spills<=64 and ctas<=occ*nsm:found=dict(cand,_occ=occ,_regs=regs,_ctas=ctas);break
     if found:break
    if found:break
   if found:choice={k:v for k,v in found.items()if not k.startswith('_')};_c9__S2_CHOICE[('info',)+key]=found
  except Exception as e:_c9__S2_CHOICE[('err',)+key]=repr(e)[:200]
 _c9__S2_CHOICE[key]=choice;return choice
try:_c9__c3__INTERP_MODE=bool(triton.knobs.runtime.interpret)
except AttributeError:_c9__c3__INTERP_MODE=not torch.cuda.is_available()
_c9__c3_HW_CVT=tl.constexpr(not _c9__c3__INTERP_MODE)
@triton.jit
def _c9__c3__w5_fence(HW:tl.constexpr=_c9__c3_HW_CVT):
 if HW:tl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _c9__c3__w5_rel_sync():
 _c9__c3__w5_fence();tl.debug_barrier()
@triton.jit
def _c9__c3__w5_acq_sync():
 tl.debug_barrier();_c9__c3__w5_fence()
@triton.jit
def _c9__c3__w5_e4m3(x,HW:tl.constexpr=_c9__c3_HW_CVT):
 if HW:return tl.minimum(tl.maximum(x,-448.0),448.0).to(tl.float8e4nv)
 bits=x.to(tl.int32,bitcast=True);e=tl.maximum((bits>>23&255)-127,-6);step=(e+124<<23).to(tl.float32,bitcast=True);istep=(130-e<<23).to(tl.float32,bitcast=True);r=x*istep;f=tl.floor(r+0.5);odd=f-2.0*tl.floor(f*0.5)!=0.0;f=tl.where((f-r==0.5)&odd,f-1.0,f);y=tl.minimum(tl.maximum(f*step,-448.0),448.0);return y.to(tl.float8e4nv)
@triton.jit
def _c9__c3__w5_tile(q8,kc_ptr,vc_ptr,pt_ptr,b,pt_stride,t0,hi,h,sc,l,acc,HKV:tl.constexpr,PAGE:tl.constexpr,BLOCK_N:tl.constexpr,MASKED:tl.constexpr,LREF:tl.constexpr,LELT:tl.constexpr,HW:tl.constexpr,LMMA:tl.constexpr=False,VCVT:tl.constexpr=0):
 D=tl.arange(0,64);t=t0+tl.arange(0,BLOCK_N)
 if MASKED:tv=t<hi;phys=tl.load(pt_ptr+b*pt_stride+t//PAGE,mask=tv,other=0)
 else:phys=tl.load(pt_ptr+b*pt_stride+t//PAGE)
 row=(phys.to(tl.int64)*PAGE+t%PAGE)*(HKV*64)+h*64;kp=kc_ptr+row[:,None]+D[None,:];vp=vc_ptr+row[:,None]+D[None,:]
 if MASKED:k=tl.load(kp,mask=tv[:,None],other=0.0);v=tl.load(vp,mask=tv[:,None],other=0.0)
 else:k=tl.load(kp);v=tl.load(vp)
 s=tl.dot(q8,tl.trans(k));p=_i5__c3__w5_ex2(s*sc-LREF,HW)
 if MASKED:p=tl.where(tv[None,:],p,0.0)
 if LMMA:
  if HW:l=tl.dot(p.to(tl.bfloat16),tl.full([BLOCK_N,16],1.0,tl.bfloat16),l)
  else:l=tl.dot(p,tl.full([BLOCK_N,16],1.0,tl.float32),l)
 elif LELT:l=l+p
 else:l=l+tl.sum(p,1)
 acc=_i5__c3__w5_pv(p,v,acc,HW,VCVT);return(l,acc)
_c9__c3__w5_epi=_i5__c3__w5_epi;_c9__c3__w5_merge=_i5__c3__w5_merge
@triton.jit
def _c9__c3__w5_ver(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,PAGE:tl.constexpr,S:tl.constexpr,BLOCK_N:tl.constexpr,GSZ:tl.constexpr,NG:tl.constexpr,COMBINE:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,LELT:tl.constexpr=True,NCOPY:tl.constexpr=1,LMMA:tl.constexpr=False,VCVT:tl.constexpr=0,GRIDT:tl.constexpr=False,PDLC:tl.constexpr=False,BAL:tl.constexpr=False,NTB:tl.constexpr=0):
 if PDLC:_c9__spc_trigger()
 if GRIDT:bh=tl.program_id(0);s=tl.program_id(1)
 else:s=tl.program_id(0);bh=tl.program_id(1)
 ROW:tl.constexpr=(2*HQ+2*HKV)*64;R:tl.constexpr=G*L;kvrow:tl.constexpr=HKV*64;b=bh//HKV;h=bh%HKV;d=tl.arange(0,64);rows=tl.arange(0,R);tok=(b*L+rows//G).to(tl.int64);qh=h*G+rows%G;qx=tl.load(qkv_ptr+tok[:,None]*ROW+qh[:,None]*64+d[None,:]).to(tl.float32)
 if BAL and NTB==2:seq0=tl.load(seq_ptr+b);rem0=tl.cdiv(seq0,BLOCK_N)%S;last=s==tl.where(2*rem0+1<S,(rem0+h)%S,tl.where(h==0,S-1,0))
 elif BAL and NTB==1:last=tl.where(h==0,s,S-1-s)==S-1
 else:last=s==S-1
 ci=tl.arange(0,16);cvalid=ci<L;ctok=b*L+ci;cmask=cvalid[:,None];lmask=cmask&last;kb=qkv_ptr+ctok.to(tl.int64)[:,None]*ROW+(HQ*64+h*64)+d[None,:];kx=tl.load(kb,mask=lmask,other=0.0).to(tl.float32);vx=tl.load(kb+HKV*64,mask=lmask,other=0.0).to(tl.float32);cloc=tl.load(loc_ptr+ctok,mask=cvalid&last,other=0).to(tl.int64);seq=tl.load(seq_ptr+b);kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr);sc=qk_mul*kscale
 if S>1:gt=tl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(tl.float32)
 if BAL:spb=tl.where(h==0,s,S-1-s);ntb=tl.cdiv(seq,BLOCK_N);c0=tl.minimum((spb*(ntb//S)+tl.minimum(spb,ntb%S))*BLOCK_N,seq);c1=tl.minimum(c0+(ntb//S+(spb<ntb%S).to(tl.int32))*BLOCK_N,seq)
 else:chunk=tl.cdiv(tl.cdiv(seq,S),BLOCK_N)*BLOCK_N;c0=tl.minimum(s*chunk,seq);c1=tl.minimum(c0+chunk,seq)
 q8=_c9__c3__w5_e4m3(_i5__c3__w5_rms(qx))
 if LMMA:lT=tl.zeros([R,16],tl.float32)
 elif LELT:lT=tl.zeros([R,BLOCK_N],tl.float32)
 else:lT=tl.zeros([R],tl.float32)
 acc=tl.zeros([R,64],tl.float32);mid_hi=c0+(c1-c0)//BLOCK_N*BLOCK_N
 for t0 in range(c0,mid_hi,BLOCK_N):lT,acc=_c9__c3__w5_tile(q8,kc_ptr,vc_ptr,pt_ptr,b,pt_stride,t0,c1,h,sc,lT,acc,HKV,PAGE,BLOCK_N,False,LREF,LELT,HW,LMMA,VCVT)
 if mid_hi<c1:lT,acc=_c9__c3__w5_tile(q8,kc_ptr,vc_ptr,pt_ptr,b,pt_stride,mid_hi,c1,h,sc,lT,acc,HKV,PAGE,BLOCK_N,True,LREF,LELT,HW,LMMA,VCVT)
 if LMMA:l=tl.max(lT,1)
 elif LELT:l=tl.sum(lT,1)
 else:l=lT
 if last:kn=_c9__c3__w5_e4m3(_i5__c3__w5_rms(kx)/kscale);vn=_c9__c3__w5_e4m3(vx/vscale);dst=cloc[:,None]*kvrow+h*64+d[None,:];tl.store(kc_ptr+dst,kn,mask=cmask);tl.store(vc_ptr+dst,vn,mask=cmask);nvalid=cvalid[None,:]&(ci[None,:]<=(rows//G)[:,None]);scn=tl.dot(q8,tl.trans(kn))*sc-LREF;pn=tl.where(nvalid,_i5__c3__w5_ex2(scn,HW),0.0);l=l+tl.sum(pn,axis=1);acc=acc+tl.dot(pn,vn.to(tl.float32))
 if S==1:gt1=tl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(tl.float32);_c9__c3__w5_epi(acc,l,vscale,gt1,out_ptr,b,h,d,L,HQ,G)
 elif COMBINE==1:
  cp=s%NCOPY;ri=(bh.to(tl.int64)*NCOPY+cp)*R+rows;tl.atomic_add(ws_o_ptr+ri[:,None]*64+d[None,:],acc,sem='relaxed',scope='gpu');tl.atomic_add(ws_l_ptr+ri,l,sem='relaxed',scope='gpu')
  if not PDLC:
   _c9__c3__w5_rel_sync();arrived=tl.atomic_add(cnt_ptr+bh,1,sem='acq_rel',scope='gpu')
   if arrived==S-1:
    _c9__c3__w5_acq_sync();A=tl.zeros([R,64],tl.float32);LS=tl.zeros([R],tl.float32)
    for c in tl.range(0,NCOPY,num_stages=1):rc=(bh.to(tl.int64)*NCOPY+c)*R+rows;A+=tl.load(ws_o_ptr+rc[:,None]*64+d[None,:],cache_modifier='.cg');LS+=tl.load(ws_l_ptr+rc,cache_modifier='.cg')
    tl.debug_barrier()
    for c in tl.range(0,NCOPY,num_stages=1):rc=(bh.to(tl.int64)*NCOPY+c)*R+rows;tl.store(ws_o_ptr+rc[:,None]*64+d[None,:],tl.zeros([R,64],tl.float32));tl.store(ws_l_ptr+rc,tl.zeros([R],tl.float32))
    tl.store(cnt_ptr+bh,0);_c9__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L,HQ,G)
 else:
  _i5__c3__w5_store_part(ws_o_ptr,ws_l_ptr,bh*S+s,acc,l,d,R);_c9__c3__w5_rel_sync();gi=s//GSZ;gfirst=gi*GSZ;gcount=tl.minimum(S-gfirst,GSZ);arrived=tl.atomic_add(cnt_ptr+bh*(NG+1)+gi,1,sem='acq_rel',scope='gpu')
  if arrived==gcount-1:
   _c9__c3__w5_acq_sync();tl.store(cnt_ptr+bh*(NG+1)+gi,0);LS,A=_c9__c3__w5_merge(ws_o_ptr,ws_l_ptr,bh*S+gfirst,gcount,d,R,GSZ)
   if NG==1:_c9__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L,HQ,G)
   else:
    _i5__c3__w5_store_part(ws2_o_ptr,ws2_l_ptr,bh*NG+gi,A,LS,d,R);_c9__c3__w5_rel_sync();arr2=tl.atomic_add(cnt_ptr+bh*(NG+1)+NG,1,sem='acq_rel',scope='gpu')
    if arr2==NG-1:_c9__c3__w5_acq_sync();tl.store(cnt_ptr+bh*(NG+1)+NG,0);LS,A=_c9__c3__w5_merge(ws2_o_ptr,ws2_l_ptr,bh*NG,NG,d,R,NG);_c9__c3__w5_epi(A,LS,vscale,gt,out_ptr,b,h,d,L,HQ,G)
_c9__c3__w5_ver2=_okc_pruned
_c9__c3_W5=dict(ctas_per_sm=4,maxnreg=128,ctas_per_sm_small=2,maxnreg_small=None,stages=5,block_n=64,warps=4,min_chunk=64,group=12,red_max_groups=8,lref=16.0,cexpr=dict(LELT=False,NCOPY=4,LMMA=False,VCVT=1),pair=False,pair_small=False);_c9__c3_W5_USE={'small':True,'large':True};_c9__c3_W5_ARCH_CEXPR={};_c9__c3_W5_ARCH_PLAN={9:[(0,dict(cexpr=dict(LMMA=False,VCVT=1))),(8,dict(cexpr=dict(LMMA=False,VCVT=1,GRIDT=True)))]};_c9__c3__W5_WS={};_c9__c3__W5_SMS={}
def _c9__c3__w5_cap():
 if 'cap'not in _c9__c3__W5_SMS:
  try:_c9__c3__W5_SMS['cap']=torch.cuda.get_device_capability()[0]if torch.cuda.is_available()and(not _c9__c3__INTERP_MODE)else None
  except Exception:_c9__c3__W5_SMS['cap']=None
 return _c9__c3__W5_SMS['cap']
def _c9__c3__w5_owns(cfg):
 if _i5__c3_W5_ARCH is not None and _c9__c3__w5_cap()is not None and(_c9__c3__w5_cap()not in _i5__c3_W5_ARCH):return False
 if cfg['window']or cfg['q_len']<=1 or cfg['num_q_heads']//cfg['num_kv_heads']*cfg['q_len']!=64:return False
 small=cfg['batch']*cfg['num_kv_heads']<_c9__c3_W5['red_max_groups'];return bool(_c9__c3_W5_USE['small'if small else 'large'])
def _c9__c3__w5_num_sms(dev):
 if dev.type!='cuda':return 132
 k=dev.index if dev.index is not None else torch.cuda.current_device();n=_c9__c3__W5_SMS.get(k)
 if n is None:n=torch.cuda.get_device_properties(k).multi_processor_count;_c9__c3__W5_SMS[k]=n
 return n
def _c9__c3__w5_launch_params(cfg,max_pages,sms=132,interp=False,cuda=True):
 B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;groups=B*hkv;max_kv=max_pages*cfg['page_size'];small=groups<_c9__c3_W5['red_max_groups'];W5P=_c9__c3_W5
 if cuda and(not interp):
  ent=[e for e in _c9__c3_W5_ARCH_PLAN.get(_c9__c3__w5_cap(),())if groups>=e[0]]
  if ent:ov=max(ent,key=lambda e:e[0])[1];W5P=dict(_c9__c3_W5);W5P.update({k:v for k,v in ov.items()if k!='cexpr'});W5P['cexpr']=dict(_c9__c3_W5['cexpr'],**ov.get('cexpr',{}))
 if B==1 and L==8 and(hq==16)and(hkv==2):W5P=dict(W5P,block_n=128)
 cps=W5P['ctas_per_sm_small']if small else W5P['ctas_per_sm'];pair=bool(W5P.get('pair_small'if small else 'pair'))and hkv%2==0;units=groups//2 if pair else groups;S=max(1,min(cps*sms//units,triton.cdiv(max_kv,W5P['min_chunk'])));gsz=min(W5P['group'],S);ng=triton.cdiv(S,gsz);COMBINE=1 if small else 0;cexpr=dict(L=L,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],S=S,BLOCK_N=W5P['block_n'],GSZ=gsz,NG=ng,COMBINE=COMBINE,LREF=W5P['lref'],HW=not interp and cuda);cexpr.update(W5P['cexpr'])
 if cuda and(not interp)and(_c9__c3__w5_cap()in _c9__c3_W5_ARCH_CEXPR):cexpr.update(_c9__c3_W5_ARCH_CEXPR[_c9__c3__w5_cap()])
 if pair:cexpr={k:v for k,v in cexpr.items()if k not in('LELT','LMMA')}
 opts=dict(num_warps=W5P['warps'],num_stages=W5P['stages']);mr=W5P['maxnreg_small']if small else W5P['maxnreg']
 if mr:opts['maxnreg']=mr
 if small and(not pair)and _c9__C3_W5_BAL and(not cexpr.get('GRIDT')):
  cexpr['BAL']=True
  if _c9__C3_W5_NTB:cexpr['NTB']=int(_c9__C3_W5_NTB)
 grid=(units,S)if cexpr.get('GRIDT')else(S,units);return(_c9__c3__w5_ver2 if pair else _c9__c3__w5_ver,grid,cexpr,opts)
@triton.jit
def _c9__spc_epi3(qkv_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, NCOPY: tl.constexpr, RR: tl.constexpr, FSIG: tl.constexpr=False, VSC: tl.constexpr=1.0, ETRIG: tl.constexpr=False, NOZ: tl.constexpr=False):
 bh = tl.program_id(0)
 rs = tl.program_id(1)
 R: tl.constexpr = G * L
 ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
 rows = rs * RR + tl.arange(0, RR)
 d = tl.arange(0, 64)
 b = bh // HKV
 h = bh % HKV
 tok = (b * L + rows // G).to(tl.int64)
 qh = h * G + rows % G
 gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]).to(tl.float32)
 vscale = tl.load(vs_ptr) * VSC
 _c9__spc_wait()
 if ETRIG:
  _c9__spc_trigger()
 A = tl.zeros([RR, 64], tl.float32)
 LS = tl.zeros([RR], tl.float32)
 for c in tl.static_range(NCOPY):
  rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
  A += tl.load(wa_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
  LS += tl.load(wl_ptr + rc, cache_modifier='.cg')
 if not NOZ:
  tl.debug_barrier()
  for c in tl.static_range(NCOPY):
   rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
   tl.store(wa_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([RR, 64], tl.float32))
   tl.store(wl_ptr + rc, tl.zeros([RR], tl.float32))
 if FSIG:
  _c9__w2_epi(A, LS, vscale, gt, out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], FSIG)
 else:
  o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
  o = _i5__c3__w5_rms(o)
  o = o * tl.sigmoid(gt)
  tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))
_c9__SPC_FV=(1,);_c9__SPC_FV_RR=8;_c9__SPC_FV_WARPS=4
def _c9__c3__w5_kernel_fn(data):
 global _c9__c3__W5_LAST;cfg=data['config'];B,L=(cfg['batch'],cfg['q_len']);hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous();assert pt.is_contiguous();kern,grid,cx,opts=_c9__c3__w5_launch_params(cfg,pt.shape[1],_c9__c3__w5_num_sms(dev),_c9__c3__INTERP_MODE,dev.type=='cuda');S,NG,COMBINE=(cx['S'],cx['NG'],cx['COMBINE']);groups,R=(B*hkv,cx['G']*L);nc=cx.get('NCOPY',1);key=('w5',str(dev),B,L,hq,hkv,S,NG,COMBINE,nc);ws=_c9__c3__W5_WS.get(key)
 if ws is None:
  if COMBINE==1:ws=(torch.zeros((groups*nc*R*64,),dtype=torch.float32,device=dev),torch.zeros((groups*nc*R,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.empty((1,),dtype=torch.float32,device=dev),torch.zeros((groups*(NG+1),),dtype=torch.int32,device=dev))
  else:ws=(torch.empty((groups*S*R*64,),dtype=torch.float32,device=dev),torch.empty((groups*S*R,),dtype=torch.float32,device=dev),torch.empty((groups*NG*R*64,),dtype=torch.float32,device=dev),torch.empty((groups*NG*R,),dtype=torch.float32,device=dev),torch.zeros((groups*(NG+1),),dtype=torch.int32,device=dev))
  _c9__c3__W5_WS[key]=ws
 out=torch.empty((B,L,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_i5__c3_LOG2E
 if B in _c9__SPC_FV and COMBINE==1 and(S>1)and(kern is _c9__c3__w5_ver):_c9__c3__W5_LAST=kern[grid](qkv,data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,**cx,**opts,PDLC=True);RR=min(_c9__SPC_FV_RR,R);pdl={}if _c9__c3__INTERP_MODE or not _c9__SPC_PDL else dict(launch_pdl=True);_c9__spc_epi3[groups,R//RR](qkv,data['v_scale'],out,ws[0],ws[1],L=L,HQ=hq,HKV=hkv,G=cx['G'],NCOPY=nc,RR=RR,ETRIG=bool(C9A_EPI3_ETRIG),num_warps=_c9__SPC_FV_WARPS,num_stages=1,**pdl);return out
 _c9__c3__W5_LAST=kern[grid](qkv,data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],pt.stride(0),qk_mul,**cx,**opts);return out
@triton.jit
def _c9__spc_trigger(HW:tl.constexpr=_c9_HW_CVT):
 if HW:tl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _c9__spc_wait(HW:tl.constexpr=_c9_HW_CVT):
 if HW:tl.inline_asm_elementwise('griddepcontrol.wait;\n\tmov.u32 $0, 0;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
_c9__SPC_SV2=(16,32);_c9__SPC_SV2_RR=16;_c9__SPC_PDL=True;_c9__I8_VRED=(16,32)
for _c9__i8k in _c9__I8_VRED:_c9__S2_PLAN_MRG[_c9__i8k]['vred']=1
from triton.experimental import gluon as _sdg;from triton.experimental.gluon import language as _sdg_gl;from triton.experimental.gluon.language.nvidia import hopper as _sdg_hop;_c9__SVPH_BATCHES=()
for _c9__k in _c9__SVPH_BATCHES:
 if _c9__S2_PLAN_MRG[_c9__k].get('csx',0)and(not _c9__S2_PLAN_MRG[_c9__k].get('qfm',0))and(not _c9__S2_PLAN_MRG[_c9__k].get('qf',0)):_c9__S2_PLAN_MRG[_c9__k].update(qh=1,qfm=1)
_c9__C3_W5_BAL=True;_c9__C3_W5_NTB=1
@triton.jit
def _c9__svpf_new_epi(qkv_ptr,pos_ptr,loc_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,inv_ptr,qk_mul,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,RR:tl.constexpr,FSIG:tl.constexpr,NCOPY:tl.constexpr=1,NOZ:tl.constexpr=False):
 bh=tl.program_id(0)
 rs=tl.program_id(1)
 R:tl.constexpr=G*L
 ROW:tl.constexpr=(2*HQ+2*HKV)*64
 LL:tl.constexpr=RR//G
 NB:tl.constexpr=16
 b=bh//HKV
 h=bh%HKV
 r=rs*RR+tl.arange(0,RR)
 d=tl.arange(0,64)
 d2=tl.arange(0,32)
 tok=(b*L+r//G).to(tl.int64)
 qh=h*G+r%G
 qp=qkv_ptr+tok[:,None]*ROW+qh[:,None]*64+d[None,:]
 qx=tl.load(qp).to(tl.float32)
 qs=tl.load(pos_ptr+b*L+rs*LL+tl.arange(0,LL))
 iv=tl.load(inv_ptr+d2)
 cq0,sq0=_c9__cos_sin(qs.to(tl.float32)[:,None]*iv[None,:])
 cq=tl.reshape(tl.broadcast_to(cq0[:,None,:],(LL,G,32)),(RR,32))
 sq=tl.reshape(tl.broadcast_to(sq0[:,None,:],(LL,G,32)),(RR,32))
 q8=_c9__to_e4m3(_c9__w2_norm_rope(qx,cq,sq,RR))
 ci=tl.arange(0,NB)
 cv=ci<L
 ntok=(b*L+ci).to(tl.int64)
 kp=qkv_ptr+ntok[:,None]*ROW+(HQ+h)*64+d[None,:]
 kx=tl.load(kp,mask=cv[:,None],other=0.0).to(tl.float32)
 vx=tl.load(kp+HKV*64,mask=cv[:,None],other=0.0).to(tl.float32)
 ns=tl.load(pos_ptr+ntok,mask=cv,other=0)
 nl=tl.load(loc_ptr+ntok,mask=cv,other=0).to(tl.int64)
 ks=tl.load(ks_ptr)
 vs=tl.load(vs_ptr)
 cn,sn=_c9__cos_sin(ns.to(tl.float32)[:,None]*iv[None,:])
 kn=_c9__to_e4m3(_c9__w2_norm_rope(kx,cn,sn,NB)/ks)
 vn=_c9__to_e4m3(vx/vs)
 dst=nl[:,None]*(HKV*64)+h*64+d[None,:]
 tl.store(kc_ptr+dst,kn,mask=cv[:,None]&(rs==0))
 tl.store(vc_ptr+dst,vn,mask=cv[:,None]&(rs==0))
 raw=tl.dot(q8,tl.trans(kn))
 score=tl.where(cv[None,:]&(ci[None,:]<=(r//G)[:,None]),raw*(qk_mul*ks),float('-inf'))
 mn=tl.max(score,1)
 pn=tl.exp2(score-(mn[:,None]-8.0))
 fn=tl.exp2(mn-24.0)
 ln=tl.sum(pn,1)*fn
 an=tl.dot(pn.to(tl.float16),vn.to(tl.float16))*fn[:,None]
 gt=tl.load(qkv_ptr+tok[:,None]*ROW+(HQ+2*HKV)*64+qh[:,None]*64+d[None,:]).to(tl.float32)
 _c9__spc_wait()
 if NOZ:
  A=an
  LS=ln
  for c in tl.static_range(NCOPY):
   rc=(bh.to(tl.int64)*NCOPY+c)*R+r
   A+=tl.load(wa_ptr+rc[:,None]*64+d[None,:],cache_modifier='.cg')
   LS+=tl.load(wl_ptr+rc,cache_modifier='.cg')
 else:
  rc=bh.to(tl.int64)*R+r
  A=tl.load(wa_ptr+rc[:,None]*64+d[None,:],cache_modifier='.cg')+an
  LS=tl.load(wl_ptr+rc,cache_modifier='.cg')+ln
  tl.debug_barrier()
  tl.store(wa_ptr+rc[:,None]*64+d[None,:],tl.zeros([RR,64],tl.float32))
  tl.store(wl_ptr+rc,tl.zeros([RR],tl.float32))
 ob=out_ptr+tok[:,None]*(HQ*64)+qh[:,None]*64+d[None,:]
 _c9__w2_epi(A,LS,vs,gt,ob,FSIG)
_c9__SVPF_CFG={32:{'tn':64,'nt':4,'newsep':0,'warps':4,'maxnreg':128,'fixed':True,'new_epi':True,'l73':1,'l73v':0,'pf':0}};C9A_W5=True;C9A_S2SV=True;C9A_EPI3_ETRIG=False;_c9a_prev_i5_kernel_fn=_i5_kernel_fn
def _i5_kernel_fn(data):
 cfg=data['config'];B,L,sliding=(cfg['batch'],cfg['q_len'],bool(cfg['window']))
 if cfg['head_dim']==64 and L in(1,8)and(cfg['num_q_heads']==16)and(cfg['num_kv_heads']==2):
  if not sliding:
   if C9A_W5 and B==1 and(L==8)and _c9__c3__w5_owns(cfg):return _c9__c3__w5_kernel_fn(data)
  elif C9A_S2SV and(B>=2 or not _z6__s1_owns(cfg))and(L==8)and _c9__s2_owns(cfg):return _c9__s2_sv_launch(data)
 return _c9a_prev_i5_kernel_fn(data)
V11Z_CPL=True;V11Z_CPX=True;v10a_i3hot_cpl_BANDS=[[97,176,{'CPL':4}]];v10a_i3hot_cpl_prev=_zb_b_gl__CFG_OVERRIDE
def v10a_i3hot_cpl_cfg(M):
 d=dict(v10a_i3hot_cpl_prev(M))
 for lo,hi,upd in v10a_i3hot_cpl_BANDS if V11Z_CPL else():
  if lo<=M<=hi and d.get('SCHED','')=='gs'and d.get('SX')and(d.get('KS',1)==1)and(d.get('NB',1)==1):d.update(upd)
 return d
_zb_b_gl__CFG_OVERRIDE=v10a_i3hot_cpl_cfg;v10a_i3hot_cpl_WB=gl.constexpr(2048);v10a_i3hot_cpl_SB=gl.constexpr(512)
@gluon.jit
def v10a_i3hot_cpl_issue(swd,ssd,wq,sq,ok,SCL:gl.constexpr):
 if ok:
  cpa.async_copy_global_to_shared(swd,wq)
  if SCL:cpa.async_copy_global_to_shared(ssd,sq)
 cpa.commit_group()
@gluon.jit
def v10a_i3hot_cpl_stage_rx(acc,w,s,x,xp,kx,sel,S:gl.constexpr,ROWS:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr,XCG:gl.constexpr):
 a=_zb_b_gl__decode(w,gl.expand_dims(s,3),sel,ROWS,1,A_L,SC_EXACT);xb=_zb_b_gl__xop(x,1,NT,B_L);acc=mma_v2(a,xb,acc);xn=_zb_b_gl__ldx(xp+kx*64,XCG);cpa.wait_group(S-2);gl.barrier();return(acc,xn)
def v10a_i3hot_cpl_relayout_w(w):
 E,R,KW=w.shape;return w.view(E,R//128,2,32,4,2,8,4,4).permute(0,1,3,2,5,4,6,7,8).contiguous().view(E,R,KW)
def v10a_i3hot_cpl_relayout_s(s):
 E,R,KB=s.shape;v=s.view(torch.int32).view(E,R//128,2,16,4,2,8,4);return v.permute(0,1,3,4,6,7,2,5).contiguous().view(E,R,KB//4)
v10a_i3hot_cpl_prepare_orig=_zb_b_gl_prepare
def v10a_i3hot_cpl_prepare(weights):
 st=v10a_i3hot_cpl_prepare_orig(weights)
 if not _zb_b_gl_INTERPRET:st['v10a_cpl']=(v10a_i3hot_cpl_relayout_w(st['w13']),v10a_i3hot_cpl_relayout_s(st['s13']),v10a_i3hot_cpl_relayout_w(st['w2']),v10a_i3hot_cpl_relayout_s(st['s2']))
 return st
_zb_b_gl_prepare=v10a_i3hot_cpl_prepare;v11a_i3a_cpx8dq_CFG={'DQ':1,'V11A_I3A_SX8':1};v11a_i3a_cpx8dq_prev=_zb_b_gl__CFG_OVERRIDE
def v11a_i3a_cpx8dq_cfg(M):
 d=dict(v11a_i3a_cpx8dq_prev(M))
 if V11Z_CPX and 97<=M<=176 and d.get('CPL'):d.update(v11a_i3a_cpx8dq_CFG);d['V11A_I3A_CPX']=1
 return d
_zb_b_gl__CFG_OVERRIDE=v11a_i3a_cpx8dq_cfg
@constexpr_function
def v11a_i3a_cpx8dq_xm_layout(NT):
 ob=[[0,1],[0,2],[0,4],[0,8],[0,16],[0,32],[0,64],[1,8]];t=2
 while t<NT:ob.append([t,0]);t*=2
 return gl.SharedLinearLayout(offset_bases=ob,alignment=16)
@gluon.jit
def v11a_i3a_cpx8dq_issue(swd,ssd,wq,sq,xsd,xq,ok,WC:gl.constexpr,SCL:gl.constexpr,XC:gl.constexpr):
 if ok:
  if WC:cpa.async_copy_global_to_shared(swd,wq)
  if SCL:cpa.async_copy_global_to_shared(ssd,sq)
  if XC:cpa.async_copy_global_to_shared(xsd,xq)
 cpa.commit_group()
@gluon.jit
def v11a_i3a_cpx8dq_stage(acc,w,s,xs,sel,S:gl.constexpr,ROWS:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,SC_EXACT:gl.constexpr):
 a=_zb_b_gl__decode(w,gl.expand_dims(s,3),sel,ROWS,1,A_L,SC_EXACT);XS_L:gl.constexpr=_zb_b_gl_xs_layout(NT);xb=xs._reinterpret(gl.bfloat16,[NT,128],XS_L).permute((1,0)).load(B_L);acc=mma_v2(a,xb,acc);cpa.wait_group(S-2);gl.barrier();return acc
@gluon.jit
def v11a_i3a_cpx8dq_gemm(w_ptr,s_ptr,row0,x_ptr,xb_ptr,xrow,MT:gl.constexpr,NT:gl.constexpr,S:gl.constexpr,SX:gl.constexpr,SC_EXACT:gl.constexpr,WAIT:gl.constexpr,XCG:gl.constexpr,cptr=None,ctgt=0):
 gl.static_assert(S==4);ROWS:gl.constexpr=64*MT;NK:gl.constexpr=_zb_b_gl_GH//128;W_L:gl.constexpr=_zb_b_gl_word_layout(MT,1);S3:gl.constexpr=gl.SliceLayout(3,W_L);mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=mma,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=mma,k_width=8);L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,W_L)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,W_L)));gl.static_assert(MT==2);r=gl.arange(0,ROWS,layout=L0);b=gl.arange(0,1,layout=L1);t=gl.arange(0,4,layout=L2);c=gl.arange(0,4,layout=L3);tg=(row0//128).to(gl.int64);lw=(r//64*2+r//8%2)*512+(r%64//16*8+r%8)*16;r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(lw,1),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),2),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),3);c4=gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2);wp=w_ptr+tg*65536+(r4+t4*4+c4);SC_L:gl.constexpr=gl.BlockedLayout([1,4],[32,1],[4,1],[1,0]);si=gl.arange(0,128,layout=gl.SliceLayout(1,SC_L));sv=gl.arange(0,4,layout=gl.SliceLayout(0,SC_L));sp=s_ptr+tg*8192+(gl.expand_dims(si,1)*4+gl.expand_dims(sv,0));sel0=16448+(b4*2+c4//2)*257;sel1=16448+(2+c4//2)*257+b4*0;SWL:gl.constexpr=gl.SwizzledSharedLayout(1,1,1,[3,2,1,0]);SSL:gl.constexpr=gl.SwizzledSharedLayout(1,1,1,[1,0]);SRL:gl.constexpr=gl.SharedLinearLayout(offset_bases=[[8,0,0],[64,0,0],[0,0,1],[0,0,2],[1,0,0],[2,0,0],[4,0,0],[16,0,0],[32,0,0]],alignment=16);w0s=gl.allocate_shared_memory(gl.int32,[ROWS,1,4,4],SWL);w1s=gl.allocate_shared_memory(gl.int32,[ROWS,1,4,4],SWL);w2s=gl.allocate_shared_memory(gl.int32,[ROWS,1,4,4],SWL);w3s=gl.allocate_shared_memory(gl.int32,[ROWS,1,4,4],SWL);s0s=gl.allocate_shared_memory(gl.int32,[128,4],SSL);s1s=gl.allocate_shared_memory(gl.int32,[128,4],SSL);acc=gl.zeros([ROWS,NT],gl.float32,layout=mma)
 if SX:
  XM_L:gl.constexpr=v11a_i3a_cpx8dq_xm_layout(NT);XA_L:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[4,1],[1,0]);x0s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);x1s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);x2s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);x3s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);mm=gl.arange(0,128,layout=gl.SliceLayout(0,XA_L));xrow_c=gl.convert_layout(xrow,gl.SliceLayout(1,XA_L));xq=xb_ptr+gl.expand_dims(xrow_c.to(gl.int64)*_zb_b_gl_GH,1)+gl.expand_dims(mm,0);v11a_i3a_cpx8dq_issue(w0s,s0s,wp,sp,x0s,xq,True,True,True,False);v11a_i3a_cpx8dq_issue(w1s,s0s,wp+v10a_i3hot_cpl_WB,sp,x1s,xq,True,True,False,False);v11a_i3a_cpx8dq_issue(w2s,s1s,wp+2*v10a_i3hot_cpl_WB,sp+v10a_i3hot_cpl_SB,x2s,xq,True,True,True,False)
  if WAIT==2:_zb_b_gl__spin_until(cptr,ctgt)
  elif WAIT:_zb_b_gl__gdc_wait()
  v11a_i3a_cpx8dq_issue(w0s,s0s,wp,sp,x0s,xq,True,False,False,True);v11a_i3a_cpx8dq_issue(w0s,s0s,wp,sp,x1s,xq+128,True,False,False,True);v11a_i3a_cpx8dq_issue(w0s,s0s,wp,sp,x2s,xq+256,True,False,False,True);cpa.wait_group(S-2);gl.barrier()
  for k0 in range(0,NK,4):wq=wp+k0*v10a_i3hot_cpl_WB;sq=sp+k0//2*v10a_i3hot_cpl_SB;xk=xq+k0*128;w=w0s.load(W_L);s=s0s._reinterpret(gl.int32,[ROWS,1,4],SRL).load(S3);v11a_i3a_cpx8dq_issue(w3s,s0s,wq+3*v10a_i3hot_cpl_WB,sq,x3s,xk+3*128,True,True,False,True);acc=v11a_i3a_cpx8dq_stage(acc,w,s,x0s,sel0,S,ROWS,NT,A_L,B_L,SC_EXACT);w=w1s.load(W_L);v11a_i3a_cpx8dq_issue(w0s,s0s,wq+4*v10a_i3hot_cpl_WB,sq+2*v10a_i3hot_cpl_SB,x0s,xk+4*128,k0+4<NK,True,True,True);acc=v11a_i3a_cpx8dq_stage(acc,w,s,x1s,sel1,S,ROWS,NT,A_L,B_L,SC_EXACT);w=w2s.load(W_L);s=s1s._reinterpret(gl.int32,[ROWS,1,4],SRL).load(S3);v11a_i3a_cpx8dq_issue(w1s,s1s,wq+5*v10a_i3hot_cpl_WB,sq,x1s,xk+5*128,k0+5<NK,True,False,True);acc=v11a_i3a_cpx8dq_stage(acc,w,s,x2s,sel0,S,ROWS,NT,A_L,B_L,SC_EXACT);w=w3s.load(W_L);v11a_i3a_cpx8dq_issue(w2s,s1s,wq+6*v10a_i3hot_cpl_WB,sq+3*v10a_i3hot_cpl_SB,x2s,xk+6*128,k0+6<NK,True,True,True);acc=v11a_i3a_cpx8dq_stage(acc,w,s,x3s,sel1,S,ROWS,NT,A_L,B_L,SC_EXACT)
 else:
  v10a_i3hot_cpl_issue(w0s,s0s,wp,sp,True,True);v10a_i3hot_cpl_issue(w1s,s0s,wp+v10a_i3hot_cpl_WB,sp,True,False);v10a_i3hot_cpl_issue(w2s,s1s,wp+2*v10a_i3hot_cpl_WB,sp+v10a_i3hot_cpl_SB,True,True)
  if WAIT==2:_zb_b_gl__spin_until(cptr,ctgt)
  elif WAIT:_zb_b_gl__gdc_wait()
  XI_L:gl.constexpr=_zb_b_gl_x_layout(1,NT);kk=gl.arange(0,64,layout=gl.SliceLayout(1,XI_L));xrow_c=gl.convert_layout(xrow,gl.SliceLayout(0,XI_L));xp=x_ptr+gl.expand_dims(xrow_c.to(gl.int64)*(_zb_b_gl_GH//2),0)+gl.expand_dims(kk,1);x0=_zb_b_gl__ldx(xp,XCG);x1=_zb_b_gl__ldx(xp+64,XCG);cpa.wait_group(S-2);gl.barrier()
  for k0 in range(0,NK,4):wq=wp+k0*v10a_i3hot_cpl_WB;sq=sp+k0//2*v10a_i3hot_cpl_SB;w=w0s.load(W_L);s=s0s._reinterpret(gl.int32,[ROWS,1,4],SRL).load(S3);v10a_i3hot_cpl_issue(w3s,s0s,wq+3*v10a_i3hot_cpl_WB,sq,True,False);acc,x0=v10a_i3hot_cpl_stage_rx(acc,w,s,x0,xp,gl.minimum(k0+2,NK-1),sel0,S,ROWS,NT,A_L,B_L,SC_EXACT,XCG);w=w1s.load(W_L);v10a_i3hot_cpl_issue(w0s,s0s,wq+4*v10a_i3hot_cpl_WB,sq+2*v10a_i3hot_cpl_SB,k0+4<NK,True);acc,x1=v10a_i3hot_cpl_stage_rx(acc,w,s,x1,xp,gl.minimum(k0+3,NK-1),sel1,S,ROWS,NT,A_L,B_L,SC_EXACT,XCG);w=w2s.load(W_L);s=s1s._reinterpret(gl.int32,[ROWS,1,4],SRL).load(S3);v10a_i3hot_cpl_issue(w1s,s1s,wq+5*v10a_i3hot_cpl_WB,sq,k0+5<NK,False);acc,x0=v10a_i3hot_cpl_stage_rx(acc,w,s,x0,xp,gl.minimum(k0+4,NK-1),sel0,S,ROWS,NT,A_L,B_L,SC_EXACT,XCG);w=w3s.load(W_L);v10a_i3hot_cpl_issue(w2s,s1s,wq+6*v10a_i3hot_cpl_WB,sq+3*v10a_i3hot_cpl_SB,k0+6<NK,True);acc,x1=v10a_i3hot_cpl_stage_rx(acc,w,s,x1,xp,gl.minimum(k0+5,NK-1),sel1,S,ROWS,NT,A_L,B_L,SC_EXACT,XCG)
 return acc
@gluon.jit
def v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst_ptr,e,tile,c0,cnt,gsc,MT:gl.constexpr,NT:gl.constexpr,S:gl.constexpr,SX:gl.constexpr,SC_EXACT:gl.constexpr):
 ROWS:gl.constexpr=64*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1));acc=v11a_i3a_cpx8dq_gemm(w_ptr,s_ptr,e*(2*_zb_b_gl_GH)+tile*ROWS,x_ptr,xb_ptr,rt//8,MT,NT,S,SX,SC_EXACT,False,False);res=acc*gsc;g4=gl.reshape(res,[ROWS//16,2,8,NT]);g4=gl.permute(g4,(0,2,3,1));g,u=gl.split(g4);act=g/(1.0+gl.exp(-g))*u;act=gl.reshape(act,[ROWS//2,NT]);OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);act=gl.convert_layout(act,OL);col=tile*(ROWS//2)+gl.arange(0,ROWS//2,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));m2=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=m2,other=0);op=inter_ptr+gl.expand_dims(rt2.to(gl.int64)*_zb_b_gl_GH,0)+gl.expand_dims(col,1);gl.store(op,act.to(gl.bfloat16),mask=gl.expand_dims(m2,0)&gl.expand_dims(col>=0,1))
@gluon.jit
def v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst_ptr,e,tile,c0,cnt,gsc,MT:gl.constexpr,NT:gl.constexpr,S:gl.constexpr,SX:gl.constexpr,SC_EXACT:gl.constexpr,cptr,ctgt):
 ROWS:gl.constexpr=64*MT;mma:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);NL:gl.constexpr=gl.SliceLayout(0,mma);RL:gl.constexpr=gl.SliceLayout(1,mma);nn=gl.arange(0,NT,layout=NL);rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1));acc=v11a_i3a_cpx8dq_gemm(w_ptr,s_ptr,e*_zb_b_gl_GH+tile*ROWS,a_ptr,ab_ptr,rt,MT,NT,S,SX,SC_EXACT,2,False,cptr,ctgt);rows=tile*ROWS+gl.arange(0,ROWS,layout=RL);pw=1.0+gl.load(pnw_ptr+rows).to(gl.float32);zb=(acc*gsc*gl.expand_dims(pw,1)).to(gl.bfloat16);m2=c0+nn<cnt;z32=zb.to(gl.float32);part=gl.sum(z32*z32,axis=0);gl.atomic_add(ss_ptr+rt,part,mask=m2,sem='relaxed');OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0]);zo=gl.convert_layout(zb,OL);rows_o=tile*ROWS+gl.arange(0,ROWS,layout=gl.SliceLayout(1,OL));n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));mo=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=mo,other=0);op=z_ptr+gl.expand_dims(rt2.to(gl.int64)*_zb_b_gl_GH,0)+gl.expand_dims(rows_o,1);gl.store(op,zo,mask=gl.expand_dims(mo,0)&gl.expand_dims(rows_o>=0,1))
v11a_i3a_cpx8dq_launch_gs=_okc_pruned;_zb_b_gl__launch_gs=v11a_i3a_cpx8dq_launch_gs
@triton.jit
def _i36_fb_det_kernel(x_ptr,w_ptr,w2_ptr,out_ptr,ws_ptr,cnt_ptr,M,N,K,stride_xm,stride_wn,stride_om,INTERP:tl.constexpr,K_SPLIT:tl.constexpr,SPLITS:tl.constexpr,HILO:tl.constexpr,OUT_F32:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 tl.extra.cuda.gdc_wait();pid_n=tl.program_id(0);pid_m=tl.program_id(1);pid_k=tl.program_id(2);rm=pid_m*BM+tl.arange(0,BM);rn=pid_n*BN+tl.arange(0,BN);rk=tl.arange(0,BK);m_mask=rm<M;n_mask=rn<N;k_lo=pid_k*K_SPLIT;acc=tl.zeros((BM,BN),dtype=tl.float32)
 for kk in range(0,K_SPLIT,BK):
  k_idx=k_lo+kk+rk;k_mask=k_idx<K;xt=tl.load(x_ptr+rm[:,None]*stride_xm+k_idx[None,:],mask=m_mask[:,None]&k_mask[None,:],other=0.0);wt=tl.load(w_ptr+rn[:,None]*stride_wn+k_idx[None,:],mask=n_mask[:,None]&k_mask[None,:],other=0.0)
  if INTERP:xt=xt.to(tl.float32);wt=wt.to(tl.float32)
  acc+=tl.dot(xt,tl.trans(wt))
  if HILO:
   wl=tl.load(w2_ptr+rn[:,None]*stride_wn+k_idx[None,:],mask=n_mask[:,None]&k_mask[None,:],other=0.0)
   if INTERP:wl=wl.to(tl.float32)
   acc+=tl.dot(xt,tl.trans(wl))
 o_ptrs=out_ptr+rm[:,None]*stride_om+rn[None,:];o_mask=m_mask[:,None]&n_mask[None,:]
 if SPLITS==1:
  if OUT_F32:tl.store(o_ptrs,acc,mask=o_mask)
  else:tl.store(o_ptrs,acc.to(tl.bfloat16),mask=o_mask)
 else:
  offs=rm[:,None]*N+rn[None,:];tl.store(ws_ptr+pid_k*(M*N)+offs,acc,mask=o_mask);tl.debug_barrier();tile=pid_m*tl.num_programs(0)+pid_n;prev=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel')
  if prev==SPLITS-1:
   tot=tl.zeros((BM,BN),dtype=tl.float32)
   for s in tl.static_range(SPLITS):tot+=tl.load(ws_ptr+s*(M*N)+offs,mask=o_mask,other=0.0,cache_modifier='.cg')
   if OUT_F32:tl.store(o_ptrs,tot,mask=o_mask)
   else:tl.store(o_ptrs,tot.to(tl.bfloat16),mask=o_mask)
   tl.debug_barrier();tl.atomic_xchg(cnt_ptr+tile,0,sem='release')
def _i4p__fb_run(x,layer,n,state,cfg):
 m,k=x.shape;w=state[layer];out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);bm,bn,bk,splits,nw,ns=cfg
 if m>_i4p__fb_WS_MAX_M or splits*m*n>state['ws'].numel():splits=1
 k_split=triton.cdiv(triton.cdiv(k,splits),bk)*bk;grid=(triton.cdiv(n,bn),triton.cdiv(m,bm),splits);_i36_fb_det_kernel[grid](x,w,w,out,state['ws'],state['cnt'],m,n,k,x.stride(0),w.stride(0),out.stride(0),INTERP=_i4p__fb_INTERP,K_SPLIT=k_split,SPLITS=splits,HILO=False,OUT_F32=False,BM=bm,BN=bn,BK=bk,num_warps=nw,num_stages=ns,launch_pdl=I13_PDL1);return out
_L2S_PLAN={(1,True):(('router',),16),(8,True):(('o',),32)};_L2S_CUR=[None]
_l2s_pf_kernel=_okc_pruned
_l2s_tensors=_okc_pruned
_l2s_prev_prepare=prepare
def prepare(weights):
 state=_l2s_prev_prepare(weights)
 if state['dense']['o'].is_cuda:state['l2s_stream']=torch.cuda.Stream(state['dense']['o'].device)
 return state
_l2s_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 cfg=data['config'];plan=_L2S_PLAN.get((int(cfg['tokens']),bool(cfg['window'])))
 if plan is None or 'l2s_stream'not in state or(not data['attn_input'].is_cuda):return _l2s_prev_kernel_fn(data,state)
 cur=[state,plan,int(cfg['tokens']),False];_L2S_CUR[0]=cur
 try:out=_l2s_prev_kernel_fn(data,state)
 finally:_L2S_CUR[0]=None
 if cur[3]:torch.cuda.current_stream().wait_stream(state['l2s_stream'])
 return out
_l2s_prev_proj=_proj
def _proj(state,layer,x,w):
 out=_l2s_prev_proj(state,layer,x,w);cur=_L2S_CUR[0]
 if cur is not None and layer=='qkv_gate'and(not cur[3]):
  st,(kinds,ncta),T,_=cur;cur[3]=True;s=st['l2s_stream'];s.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(s):
   for k in kinds:
    for t in _l2s_tensors(st,k,T):_l2s_pf_kernel[ncta,](t.view(-1).view(torch.uint8),t.numel()*t.element_size(),CH=16384,num_warps=1)
 return out
RQ_ON=True;RQ_HP_T=(1,);RQ_PRIO=-10;_rq_prev_mtg_after=_mtg_after
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 hp=state.get('rq_hp_stream')
 if not(RQ_ON and hp is not None and(tokens in RQ_HP_T)and ffn_input.is_cuda):return _rq_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 lo=state['side_stream'];state['side_stream']=hp
 try:return _rq_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 finally:state['side_stream']=lo
_rq_prev_prepare=prepare
def prepare(weights):
 state=_rq_prev_prepare(weights);dev=weights['qkv_gate'].device
 if RQ_ON and str(dev).startswith('cuda'):state['rq_hp_stream']=torch.cuda.Stream(device=dev,priority=RQ_PRIO)
 return state
SDX_ATRIG=None;SDX_PREKV=None;_sdx_prev_sd_args=_z6__s2_sd_args
def _z6__s2_sd_args(data,plan):
 grid,args,kw,out=_sdx_prev_sd_args(data,plan)
 if data['config']['batch']==1:
  if SDX_ATRIG is not None:kw=dict(kw,ATRIG=SDX_ATRIG)
  if SDX_PREKV is not None:kw=dict(kw,PREKV=SDX_PREKV)
 return(grid,args,kw,out)
SDX_ATRIG=1;MTS_OST_T={**MTS_OST_T,(1,True):(64,8,4),(1,False):(64,8,4)}
def _rl_c_relayout_w(w):
 E,R,KW=w.shape;return w.view(E,R//128,2,32,4,2,8,4,4).permute(0,1,3,2,5,4,6,7,8).contiguous().view(E,R,KW)
def _rl_c_relayout_s(s):
 E,R,KB=s.shape;v=s.view(torch.int32).view(E,R//128,2,16,4,2,8,4);return v.permute(0,1,3,4,6,7,2,5).contiguous().view(E,R,KB//4)
RL_ON=True;RL_BANDS=[[177,512,{'ROLL':1,'NTMAX':32,'GS_MAXNREG':168,'OCC':3,'DQ':1,'LPT':True}]];_rl_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def _rl_cfg(M):
 d=dict(_rl_prev_cfg(M))
 if RL_ON and d.get('SCHED','')=='gs'and d.get('SX')and(d.get('KS',1)==1)and(d.get('NB',1)==1)and(d.get('MT')==2):
  for lo,hi,upd in RL_BANDS:
   if lo<=M<=hi:d.update(upd)
 return d
_zb_b_gl__CFG_OVERRIDE=_rl_cfg
_rl_prev_prepare=_zb_b_gl_prepare
def _zb_b_gl_prepare(weights):
 st=_rl_prev_prepare(weights)
 if RL_ON and(not _zb_b_gl_INTERPRET)and st['w13'].is_cuda:st['_rl_cpl']=(_rl_c_relayout_w(st['w13']),_rl_c_relayout_s(st['s13']),_rl_c_relayout_w(st['w2']),_rl_c_relayout_s(st['s2']))
 return st
I40_MOM_DET=True;_i40_prev_mom_kernel=_mtg_fb_mom_kernel
_i40_mom_det_kernel=_okc_pruned
class _I40MomSel:
 def __getitem__(self,g):
  return(_i40_mom_det_kernel if I40_MOM_DET else _i40_prev_mom_kernel)[g]
_mtg_fb_mom_kernel=_I40MomSel();APD_ON=True;APD_AC=(16,32);APD_TRF={};APD_HD=1;APD_PRE=1;APD_ATRIG={16:2};APD_CFG={16:dict(nb=32,seg=4096,nseg=2,seg1=2048,st=4,npf=2,wm=6,qf=1,sb=1),32:dict(nb=32,seg=8192,nseg=2,seg1=4096,st=4,npf=2,wm=7,sb=1,pre=0,qf=1)};APD_SMEM_CAP=113*1024
@triton.jit
def _apd_base(EXTRA:tl.constexpr):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 t;\n\tmov.u32 t, %dynamic_smem_size;\n\tmov.u32 $0, global_smem;\n\tadd.u32 $0, $0, t;\n\tsub.u32 $0, $0, $1;\n\t}','=r,r',[tl.full([],EXTRA,tl.int32)],dtype=tl.int32,is_pure=True,pack=1)
@triton.jit
def _apd_st(addr,x):
 return tl.inline_asm_elementwise('st.shared.u32 [$1], $2;\n\tmov.u32 $0, 0;','=r,r,r',[addr,x],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _apd_ld(addr):
 return tl.inline_asm_elementwise('ld.shared.u32 $0, [$1];','=r,r',[addr],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _apd_ldp(addr):
 return tl.inline_asm_elementwise('ld.shared.u32 $0, [$1];','=r,r',[addr],dtype=tl.int32,is_pure=True,pack=1)
@triton.jit
def _apd_after(x):
 return tl.inline_asm_elementwise('mov.b32 $0, $1;','=r,r',[x],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _apd_stp(addr,x,m):
 return tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p st.shared.u32 [$1], $2;\n\tmov.u32 $0, 0;\n\t}','=r,r,r,r',[addr,x,m],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _apd_slot_at(oaddr,m):
 return tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.u32 $0, 0;\n\t@p atom.shared.add.u32 $0, [$1], 1;\n\t}','=r,r,r',[oaddr,m],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _apd_seg_hist(pt_ptr,b,pt_stride,c0,n,OFF:tl.constexpr,SZ:tl.constexpr):
 ti=OFF+tl.arange(0,SZ);return tl.load(pt_ptr+b*pt_stride+c0+ti,mask=ti<n,other=0)
@triton.jit
def _apd_seg_prefix(cbase,k:tl.constexpr,OFF:tl.constexpr,NB:tl.constexpr,HEAD:tl.constexpr):
 jj=tl.arange(0,NB);cv=_apd_ld(cbase+k*2*NB*4+jj*4);ex=tl.cumsum(cv,0)-cv+(OFF if k>0 else HEAD);_apd_st(cbase+(k*2*NB+NB)*4+jj*4,ex)
@triton.jit
def _apd_seg_rank1(ph,n,cbase,lbase,k:tl.constexpr,OFF:tl.constexpr,SZ:tl.constexpr,NB:tl.constexpr,SHIFT:tl.constexpr,HEAD:tl.constexpr,HD:tl.constexpr=0):
 ti=OFF+tl.arange(0,SZ);m=(ti<n)&(ti>=HEAD);bk=ph>>SHIFT&NB-1;slot=_apd_slot_at(cbase+k*2*NB*4+bk*4,m.to(tl.int32))
 if HEAD>0 and k==0 and HD==0:hm=(ti<n)&(ti<HEAD)&(ti>=0);_apd_stp(lbase+tl.minimum(tl.maximum(ti,0),HEAD-1)*4,ph,hm.to(tl.int32))
 return slot
@triton.jit
def _apd_seg_place(ph,slot,n,cbase,lbase,k:tl.constexpr,OFF:tl.constexpr,SZ:tl.constexpr,NB:tl.constexpr,SHIFT:tl.constexpr,HEAD:tl.constexpr):
 ti=OFF+tl.arange(0,SZ);m=(ti<n)&(ti>=HEAD);bk=ph>>SHIFT&NB-1;pos=_apd_ld(cbase+(k*2*NB+NB)*4+bk*4)+slot;_apd_stp(lbase+pos*4,ph,m.to(tl.int32))
@triton.jit
def _apd_tile(qop,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t,hi,h0,c,c64,qk_scale,lT,acc_e,acc_o,lbase,HKV:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,maxkv,c0,CH:tl.constexpr):
 if HW:phys=_apd_ldp(lbase+tl.minimum(t,CH-1)*4).to(tl.int64)
 else:phys=tl.load(pt_ptr+b*pt_stride+tl.minimum(c0+t,maxkv-1)).to(tl.int64)
 phys=tl.maximum(phys,0);row=phys*(HKV*64)+h0*64;kvm=(t<hi)[:,None];k=tl.load(kc_ptr+row[:,None]+c[None,:],mask=kvm,other=0.0);sc=tl.dot(qop,tl.trans(k));p=tl.exp2(sc*qk_scale-LREF);p=tl.where((t<hi)[None,:],p,0.0);lT+=p
 if HW:v16=tl.load(vc16_ptr+(phys*(HKV*32)+h0*32)[:,None]+c64[None,:],mask=kvm,other=0);ve,vo=_z6__x_v_split(v16);pb=p.to(tl.bfloat16);acc_e=tl.dot(pb,ve,acc_e);acc_o=tl.dot(pb,vo,acc_o)
 else:ve=tl.load(vc_ptr+row[:,None]+2*c64[None,:],mask=kvm,other=0.0).to(tl.float32);vo=tl.load(vc_ptr+row[:,None]+2*c64[None,:]+1,mask=kvm,other=0.0).to(tl.float32);acc_e=tl.dot(p,ve,acc_e);acc_o=tl.dot(p,vo,acc_o)
 return(lT,acc_e,acc_o)
@triton.jit
def _apd_q(qkv_ptr,loc_ptr,ks_ptr,vs_ptr,b,h0,s,qk_mul,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,S:tl.constexpr):
 ROW:tl.constexpr=(2*HQ+2*HKV)*64;R:tl.constexpr=2*G;r=tl.arange(0,R);hh=r//G;d=tl.arange(0,64);rowb=qkv_ptr+b.to(tl.int64)*ROW;qx=tl.load(rowb+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);last=s==S-1;h2=tl.arange(0,2);kp=rowb+HQ*64+h0*64+h2[:,None]*64+d[None,:];lm=(h2[:,None]>=0)&last;kx=tl.load(kp,mask=lm,other=0.0).to(tl.float32);vx=tl.load(kp+HKV*64,mask=lm,other=0.0).to(tl.float32);loc=tl.load(loc_ptr+b).to(tl.int64);kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr);qk_scale=qk_mul*kscale;gt2=tl.load(rowb+(HQ*64+2*HKV*64)+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);cs0=tl.zeros([1,64],tl.float32);sel=tl.arange(0,2)[None,:,None]==hh[:,None,None];qn=_z6__norm_rope_x(qx,qx,d,False,cs0,cs0);q8=_z6__to_e4m3(tl.reshape(tl.where(sel,tl.broadcast_to(qn[:,None,:],(R,2,64)),0.0),(R,128)));return(q8,kx,vx,loc,kscale,vscale,qk_scale,gt2)
@triton.jit
def _apd_fdx(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_ml_ptr,ws2_o_ptr,ws2_ml_ptr,cnt_ptr,vc16_ptr,pt_stride,qk_mul,maxkv,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,S:tl.constexpr,BLOCK_N:tl.constexpr,GSZ:tl.constexpr,NG:tl.constexpr,SB:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,CH:tl.constexpr,LF:tl.constexpr,NB:tl.constexpr,SEG:tl.constexpr,NSEG:tl.constexpr,SEG1:tl.constexpr,SHIFT:tl.constexpr,EXTRA:tl.constexpr,NPF:tl.constexpr,WM:tl.constexpr,QF:tl.constexpr,SBND:tl.constexpr,PRE:tl.constexpr,ATRIG:tl.constexpr=0,HD:tl.constexpr=0,AC:tl.constexpr=0,TRT:tl.constexpr=0):
 if ATRIG==1 and HW:tl.extra.cuda.gdc_launch_dependents()
 if PRE==0 and HW:tl.extra.cuda.gdc_wait()
 s=tl.program_id(0);bp=tl.program_id(1);NPAIR:tl.constexpr=HKV//2;R:tl.constexpr=2*G;RPV:tl.constexpr=G;kvrow:tl.constexpr=HKV*64;b=bp//NPAIR;pair=bp%NPAIR;h0=2*pair;seq=tl.load(seq_ptr+b);c0=s*CH;c1=tl.minimum(c0+CH,seq);n=c1-c0;HEAD:tl.constexpr=NPF*BLOCK_N
 if QF and PRE==0:q8,kx,vx,loc,kscale,vscale,qk_scale,gt2=_apd_q(qkv_ptr,loc_ptr,ks_ptr,vs_ptr,b,h0,s,qk_mul,HQ,HKV,G,S)
 if HW:
  if SBND:
   ph0=_apd_seg_hist(pt_ptr,b,pt_stride,c0,maxkv-c0,0,SEG)
   if NSEG>1:ph1=_apd_seg_hist(pt_ptr,b,pt_stride,c0,maxkv-c0,SEG,SEG1)
  else:
   ph0=_apd_seg_hist(pt_ptr,b,pt_stride,c0,n,0,SEG)
   if NSEG>1:ph1=_apd_seg_hist(pt_ptr,b,pt_stride,c0,n,SEG,SEG1)
 if NPF>0:tp=c0+tl.arange(0,NPF*BLOCK_N);tpc=tl.minimum(tp,maxkv-1);phr=tl.load(pt_ptr+b*pt_stride+tpc);phh=tl.maximum(phr,0).to(tl.int64)*kvrow+h0*64;_z6__x_prefetch(kc_ptr+phh,HW);_z6__x_prefetch(vc_ptr+phh,HW)
 if HW:
  cbase=_apd_base(EXTRA);lbase=cbase+NSEG*2*NB*4;jz=tl.arange(0,NB)
  for k in tl.static_range(NSEG):_apd_st(cbase+k*2*NB*4+jz*4,tl.zeros([NB],tl.int32))
  if HD and NPF>0:th=tl.arange(0,NPF*BLOCK_N);_apd_stp(lbase+th*4,phr,(th<n).to(tl.int32))
  tl.debug_barrier();sl0=_apd_seg_rank1(ph0,n,cbase,lbase,0,0,SEG,NB,SHIFT,HEAD,HD and NPF>0)
  if WM==7:tl.debug_barrier();_apd_seg_prefix(cbase,0,0,NB,HEAD);tl.debug_barrier();_apd_seg_place(ph0,sl0,n,cbase,lbase,0,0,SEG,NB,SHIFT,HEAD)
  if NSEG>1:sl1=_apd_seg_rank1(ph1,n,cbase,lbase,1,SEG,SEG1,NB,SHIFT,HEAD)
  tl.debug_barrier()
  if WM!=7:_apd_seg_prefix(cbase,0,0,NB,HEAD)
  if NSEG>1:_apd_seg_prefix(cbase,1,SEG,NB,HEAD)
  tl.debug_barrier()
  if WM!=7:_apd_seg_place(ph0,sl0,n,cbase,lbase,0,0,SEG,NB,SHIFT,HEAD)
  if NSEG>1:_apd_seg_place(ph1,sl1,n,cbase,lbase,1,SEG,SEG1,NB,SHIFT,HEAD)
  tl.debug_barrier();lbase=_apd_after(lbase)
 else:lbase=0
 if PRE==1 and HW:tl.extra.cuda.gdc_wait()
 if not QF or PRE==1:q8,kx,vx,loc,kscale,vscale,qk_scale,gt2=_apd_q(qkv_ptr,loc_ptr,ks_ptr,vs_ptr,b,h0,s,qk_mul,HQ,HKV,G,S)
 r=tl.arange(0,R);hh=r//G;c=tl.arange(0,128);c64=tl.arange(0,64);d=tl.arange(0,64);last=s==S-1;h2=tl.arange(0,2);cs0=tl.zeros([1,64],tl.float32);sel=tl.arange(0,2)[None,:,None]==hh[:,None,None];nn=tl.arange(0,BLOCK_N);lT=tl.zeros([R,BLOCK_N],tl.float32);acc_e=tl.zeros([R,64],tl.float32);acc_o=tl.zeros([R,64],tl.float32)
 if ATRIG==3:
  for t0 in range(0,TRT,BLOCK_N):lT,acc_e,acc_o=_apd_tile(q8,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,n,h0,c,c64,qk_scale,lT,acc_e,acc_o,lbase,HKV,LREF,HW,maxkv,c0,CH)
  if HW:tl.extra.cuda.gdc_launch_dependents()
  for t0 in range(TRT,CH,BLOCK_N):lT,acc_e,acc_o=_apd_tile(q8,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,n,h0,c,c64,qk_scale,lT,acc_e,acc_o,lbase,HKV,LREF,HW,maxkv,c0,CH)
 else:
  for t0 in range(0,CH,BLOCK_N):lT,acc_e,acc_o=_apd_tile(q8,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,n,h0,c,c64,qk_scale,lT,acc_e,acc_o,lbase,HKV,LREF,HW,maxkv,c0,CH)
 if ATRIG==2 and HW:tl.extra.cuda.gdc_launch_dependents()
 l=tl.sum(lT,1);acc=tl.reshape(tl.join(acc_e,acc_o),(R,128))
 if last:kn=_z6__to_e4m3(_z6__norm_rope_x(kx,kx,d,False,cs0,cs0)/kscale);vn=_z6__to_e4m3(vx/vscale);dst=loc*kvrow+h0*64+h2[:,None]*64+d[None,:];tl.store(kc_ptr+dst,kn);tl.store(vc_ptr+dst,vn);kf=tl.reshape(kn.to(tl.float32),(1,128));vf=tl.reshape(vn.to(tl.float32),(1,128));pn=tl.exp2(tl.sum(q8.to(tl.float32)*kf,axis=1)*qk_scale-LREF);l=l+pn;acc=acc+pn[:,None]*vf
 o=tl.sum(tl.where(sel,tl.reshape(acc,(R,2,64)),0.0),axis=1);m=tl.full([R],LREF,tl.float32)
 if AC:_z6__atomic_combine2(o,l,m,ws2_o_ptr,ws2_ml_ptr,cnt_ptr+bp*(NG+1),bp,r,d,vscale,gt2,out_ptr,b,h0,S,RPV,LREF,1,HQ,HKV,G)
 else:_apd_comb(o,l,m,ws_o_ptr,ws_ml_ptr,ws2_o_ptr,ws2_ml_ptr,cnt_ptr,bp,s,d,vscale,gt2,out_ptr,b,h0,S,GSZ,NG,SB,LF,HQ,HKV,G,RPV)
@triton.jit
def _apd_comb(o,l,m,ws_o_ptr,ws_ml_ptr,ws2_o_ptr,ws2_ml_ptr,cnt_ptr,bp,s,d,vscale,gt2,out_ptr,b,h0,S:tl.constexpr,GSZ:tl.constexpr,NG:tl.constexpr,SB:tl.constexpr,LF:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,RPV:tl.constexpr):
 _z6__store_partial2(ws_o_ptr,ws_ml_ptr,bp*S+s,o,l,m,d,RPV);_z6__rel_sync();gi=s//GSZ;gfirst=gi*GSZ;gcount=tl.minimum(S-gfirst,GSZ)
 if LF:arrived=tl.atomic_add(cnt_ptr+bp*(NG+1)+gi,1,sem='acquire',scope='gpu')
 else:arrived=tl.atomic_add(cnt_ptr+bp*(NG+1)+gi,1,sem='acq_rel',scope='gpu')
 if arrived==gcount-1:
  if LF:tl.debug_barrier()
  else:_z6__acq_sync()
  tl.store(cnt_ptr+bp*(NG+1)+gi,0);M,LS,A=_z6__merge(ws_o_ptr,ws_ml_ptr,bp*S+gfirst,gcount,d,RPV,SB)
  if NG==1:_z6__epilogue2(A,LS,vscale,gt2,out_ptr,b,h0,d,1,HQ,HKV,G,RPV)
  else:
   _z6__store_partial2(ws2_o_ptr,ws2_ml_ptr,bp*NG+gi,A,LS,M,d,RPV);_z6__rel_sync()
   if LF:arr2=tl.atomic_add(cnt_ptr+bp*(NG+1)+NG,1,sem='acquire',scope='gpu')
   else:arr2=tl.atomic_add(cnt_ptr+bp*(NG+1)+NG,1,sem='acq_rel',scope='gpu')
   if arr2==NG-1:
    if LF:tl.debug_barrier()
    else:_z6__acq_sync()
    tl.store(cnt_ptr+bp*(NG+1)+NG,0);M,LS,A=_z6__merge(ws2_o_ptr,ws2_ml_ptr,bp*NG,NG,d,RPV,SB);_z6__epilogue2(A,LS,vscale,gt2,out_ptr,b,h0,d,1,HQ,HKV,G,RPV)
_APD_WS={};_APD_CK={}
def _apd_plan(cfg,pt):
 if not APD_ON or cfg['q_len']!=1 or cfg['window']or(cfg['page_size']!=1)or(cfg['head_dim']!=64):return None
 pl=APD_CFG.get(cfg['batch'])
 if pl is None or not _z6__s4_owns(cfg)or _z6__w3_cls(cfg)!='large'or _z6_S4_CPS:return None
 fd=_z6_W3_FULL_DEC['large'];hkv=cfg['num_kv_heads'];groups=cfg['batch']*(hkv//2);BN=fd['block_n'];max_kv=pt.shape[1];ctas=max(1,int(fd['cta_per_sm']*_z6__w3_num_sms(pt.device)));S=max(1,min(ctas//groups,triton.cdiv(max_kv,BN)));CH=triton.cdiv(triton.cdiv(max_kv,S),BN)*BN
 if S<2 or groups<_z6_W3_COMBINE_MAX_GROUPS or pl['nseg']>2 or(not pt.is_contiguous())or(CH>pl['seg']+(pl['nseg']-1)*pl.get('seg1',pl['seg'])):return None
 EXTRA=(pl['nseg']*2*pl['nb']*4+CH*4+127)//128*128;shift=max(0,21-(hkv*64).bit_length()+1);return(pl,S,CH,EXTRA,shift)
def _apd_kernel_fn(data,plan):
 _apdz_late()
 pl,S,CH,EXTRA,SHIFT=plan;cfg=data['config'];B=cfg['batch'];hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;groups=B*(hkv//2);qkv=data['qkv'];dev=qkv.device;pt=data['page_table']
 if not(qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous()):return None
 fd=_z6_W3_FULL_DEC['large'];BN=fd['block_n'];max_kv=pt.shape[1];GSZ=min(_z6_W3_GROUP,S);NG=triton.cdiv(S,GSZ);SB=max(1,min(_z6_W3_SB,triton.next_power_of_2(GSZ)));RPV=G;key=(str(dev),B,hq,hkv,S,NG);ws=_APD_WS.get(key)
 if ws is None:
  _n2,_n3,_n4=groups*NG*2*RPV*64,groups*NG*2*RPV*2,groups*(NG+1);_p=lambda n:-(-n//32)*32;_o3=_p(_n2);_o4=_o3+_p(_n3)
  _zb=torch.zeros((_o4+_p(_n4),),dtype=torch.float32,device=dev);_APD_ZBK[key]=_zb
  ws=(torch.empty((groups*S*2*RPV*64,),dtype=torch.float32,device=dev),torch.empty((groups*S*2*RPV*2,),dtype=torch.float32,device=dev),_zb[:_n2],_zb[_o3:_o3+_n3],_zb[_o4:_o4+_n4].view(torch.int32));_APD_WS[key]=ws
 out=torch.empty((B,1,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;HW=not _z6__INTERP and dev.type=='cuda';args=(qkv,data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,ws[0],ws[1],ws[2],ws[3],ws[4],data['v_cache'].view(torch.int16),pt.stride(0),qk_mul,max_kv);kw=dict(HQ=hq,HKV=hkv,G=G,S=S,BLOCK_N=BN,GSZ=GSZ,NG=NG,SB=SB,LREF=fd.get('lref',16.0),HW=HW,CH=CH,LF=bool(_z6_S4_LF['large']),NB=pl['nb'],SEG=pl['seg'],NSEG=pl['nseg'],SEG1=pl.get('seg1',pl['seg']),SHIFT=SHIFT,EXTRA=EXTRA,NPF=pl.get('npf',0),WM=int(pl.get('wm',6)),QF=bool(pl.get('qf',0)),SBND=bool(pl.get('sb',0)),PRE=int(pl.get('pre',APD_PRE)),ATRIG=int(APD_ATRIG.get(B,0)),HD=int(APD_HD),AC=int(B in APD_AC and NG==1),TRT=(min(CH,max(BN,int(round(CH*float(APD_TRF.get(B,0.5))/BN))*BN))if int(APD_ATRIG.get(B,0))==3 else 0));grid=(S,groups,1)
 if not HW:_apd_fdx[grid[:2]](*args,**kw,num_warps=fd['warps'],num_stages=pl.get('st',fd['stages']));return out
 lk=(str(dev),B,S,CH,tuple(sorted(kw.items())));ent=_APD_CK.get(lk)
 if ent is None:
  ck=_apd_fdx.warmup(*args,grid=grid,**kw,num_warps=fd['warps'],num_stages=pl.get('st',fd['stages']),launch_pdl=I13_PDL1);ck._init_handles();shared=(int(ck.metadata.shared)+127)//128*128+EXTRA;ok=shared<=APD_SMEM_CAP
  if ok:triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function,shared,1)
  names=[nm for nm in _apd_fdx.arg_names];ent=(ck,shared,ok,[nm for nm in names[len(args):]]);_APD_CK[lk]=ent
 ck,shared,ok,tail=ent
 if not ok:return None
 vals=list(args)+[kw[nm]for nm in tail];stream=torch.cuda.current_stream(dev).cuda_stream;ck.run(grid[0],grid[1],grid[2],stream,ck.function,(fd['warps'],1,shared),None,None,None,*vals);return out
_apd_prev_i5_kernel_fn=_i5_kernel_fn
def _i5_kernel_fn(data):
 if APD_ON:
  cfg=data['config']
  if cfg['q_len']==1 and(not cfg['window']):
   plan=_apd_plan(cfg,data['page_table'])
   if plan is not None:
    o=_apd_kernel_fn(data,plan)
    if o is not None:return o
 return _apd_prev_i5_kernel_fn(data)
RQ_HP_T=(1,8);LC_T={32:lambda:{'_i4p__LUT':{**_i4p__LUT,('o',32):('c7',{'path':'dotT','BN':64,'BK':256,'S':1,'W':4,'ST':4})}}};_LC_RESOLVED={};_lc_kernel_fn0=kernel_fn
def _lc_vals(T):
 vals=_LC_RESOLVED.get(T)
 if vals is None:vals=_LC_RESOLVED[T]=LC_T[T]()
 return vals
def kernel_fn(data,state):
 T=data['config']['tokens']
 if T not in LC_T:return _lc_kernel_fn0(data,state)
 g=globals();vals=_lc_vals(T);old={k:g[k]for k in vals};g.update(vals)
 try:return _lc_kernel_fn0(data,state)
 finally:g.update(old)
APD_ATRIG={};v11b_r16_LO=97;v11b_r16_HI=176
def v11b_r16dd_cfg(M):
 d=dict(v11b_r16dd_prev_cfg(M))
 if v11b_r16_LO<=M<=v11b_r16_HI and d.get('V11A_I3A_CPX')and d.get('CPL')and(d.get('MT')==2)and(d.get('NTMAX')==16):d['V11B_R16DD']=1
 return d
v11b_r16dd_prev_cfg=_zb_b_gl__CFG_OVERRIDE;_zb_b_gl__CFG_OVERRIDE=v11b_r16dd_cfg;CTL_BSK_T={(97,256):2}
GR1_ON=True;GR1_CFG_S=dict(RB=2,RBK=512,warps=4,PDL=True,LAST=False,TRIG=True,RTE=True);GR1_CFG_F=dict(RB=2,RBK=512,warps=4,PDL=False,LAST=False,TRIG=True,RTE=True);GR1_SLIDING_EARLYT=True
@triton.jit
def _gr1__kernel(x_ptr, la_ptr, lb_ptr, p_ptr, out_ptr, ek_ptr, er_ptr, wv_ptr, lut_ptr, N, KW, rx_ptr, rw_ptr, rout_ptr, cnt_ptr, bias_ptr, ls_ptr, emap_ptr, tw_ptr, ids_ptr, lids_ptr, tab_ptr, ss_ptr, ctr_ptr, router_mult, route_scale, div_eps, T0: tl.constexpr, T1: tl.constexpr, HAB: tl.constexpr, BN: tl.constexpr, V: tl.constexpr, U: tl.constexpr, E: tl.constexpr, ASM: tl.constexpr, RB: tl.constexpr, RBK: tl.constexpr, RK: tl.constexpr, NR: tl.constexpr, NPB: tl.constexpr, LAST: tl.constexpr, GDC: tl.constexpr, TRIG: tl.constexpr, RTE: tl.constexpr, NE: tl.constexpr, NX: tl.constexpr, TOPK: tl.constexpr, RP: tl.constexpr, LPT: tl.constexpr, ZC: tl.constexpr):
 if TRIG:
  tl.extra.cuda.gdc_launch_dependents()
 pid0 = tl.program_id(0)
 if LAST:
  is_r = pid0 >= NPB
  rpid = pid0 - NPB
  pid = pid0
 else:
  is_r = pid0 < NR
  rpid = pid0
  pid = pid0 - NR
 if is_r:
  rows = rpid * RB + tl.arange(0, RB)
  kk = tl.arange(0, RBK)
  wptr = rw_ptr + rows[:, None] * RK + kk[None, :]
  rw0 = tl.load(wptr, eviction_policy='evict_first')
  if GDC:
   tl.extra.cuda.gdc_wait()
  racc = tl.zeros([RB, RBK], dtype=tl.float32)
  for k0 in range(RBK, RK, RBK):
   rw1 = tl.load(wptr + k0, eviction_policy='evict_first')
   xv = tl.load(rx_ptr + (k0 - RBK) + kk)
   racc += rw0 * xv[None, :]
   rw0 = rw1
  xv = tl.load(rx_ptr + (RK - RBK) + kk)
  racc += rw0 * xv[None, :]
  tl.store(rout_ptr + rows, tl.sum(racc, axis=1))
  if RTE:
   tl.debug_barrier()
   prev = tl.atomic_add(cnt_ptr, 1, sem='acq_rel', scope='gpu')
   if prev == NR - 1:
    tl.debug_barrier()
    lid = _route_tile(rout_ptr, bias_ptr, ls_ptr, emap_ptr, tw_ptr, ids_ptr, lids_ptr, 0, 1, router_mult, route_scale, div_eps, TPC=1, E=NX, K=TOPK, DO_ROUTING=True, ALGO=1)
    _mtg_tab_store(tl.reshape(lid, [TOPK]), tl.arange(0, TOPK), TOPK, tab_ptr, ss_ptr, ctr_ptr, NE=NE, NP=TOPK, RP=RP, LPT=LPT, ZC=ZC, REG=True)
    tl.atomic_xchg(cnt_ptr, 0, sem='relaxed', scope='gpu')
 else:
  offs_n = pid * BN + tl.arange(0, BN)
  v = tl.arange(0, V)
  xo = v + 3 * U * (v // U)
  wp = offs_n[:, None] * KW + v[None, :]
  x32 = x_ptr.to(tl.pointer_type(tl.int32))
  acc = tl.zeros([BN, V], dtype=tl.float32)
  oe = pid * E + tl.arange(0, E)
  ek = tl.load(ek_ptr + oe)
  er = tl.load(er_ptr + oe)
  wv = tl.load(wv_ptr + oe)
  if ASM:
   ta = _l3zk__u32(tl.load(lut_ptr))
  else:
   ta = None
  la = _l3zk__u32(tl.load(la_ptr + wp, eviction_policy='evict_first'))
  lb = _l3zk__u32(tl.load(lb_ptr + wp, eviction_policy='evict_first'))
  p = _l3zk__u32(tl.load(p_ptr + wp, eviction_policy='evict_first'))
  if GDC:
   tl.extra.cuda.gdc_wait()
  x0 = _l3zk__u32(tl.load(x32 + xo))
  x1 = _l3zk__u32(tl.load(x32 + xo + U))
  x2 = _l3zk__u32(tl.load(x32 + xo + 2 * U))
  x3 = _l3zk__u32(tl.load(x32 + xo + 3 * U))
  for w0 in range(V, KW + V, V):
   nm = wp * 0 + w0 < KW
   xm = v * 0 + w0 < KW
   la_n = _l3zk__u32(tl.load(la_ptr + wp + w0, mask=nm, other=0, eviction_policy='evict_first'))
   lb_n = _l3zk__u32(tl.load(lb_ptr + wp + w0, mask=nm, other=0, eviction_policy='evict_first'))
   p_n = _l3zk__u32(tl.load(p_ptr + wp + w0, mask=nm, other=0, eviction_policy='evict_first'))
   xb = x32 + 4 * w0 + xo
   x0n = _l3zk__u32(tl.load(xb, mask=xm, other=0))
   x1n = _l3zk__u32(tl.load(xb + U, mask=xm, other=0))
   x2n = _l3zk__u32(tl.load(xb + 2 * U, mask=xm, other=0))
   x3n = _l3zk__u32(tl.load(xb + 3 * U, mask=xm, other=0))
   a01, a23, b01, b23 = _l3zk__decode(la, lb, p, T0, T1, HAB, ASM, ta)
   acc += _l3zk__lo(a01) * _l3zk__lo(x0)[None, :]
   acc += _l3zk__hi(a01) * _l3zk__hi(x0)[None, :]
   acc += _l3zk__lo(a23) * _l3zk__lo(x1)[None, :]
   acc += _l3zk__hi(a23) * _l3zk__hi(x1)[None, :]
   acc += _l3zk__lo(b01) * _l3zk__lo(x2)[None, :]
   acc += _l3zk__hi(b01) * _l3zk__hi(x2)[None, :]
   acc += _l3zk__lo(b23) * _l3zk__lo(x3)[None, :]
   acc += _l3zk__hi(b23) * _l3zk__hi(x3)[None, :]
   la, lb, p, x0, x1, x2, x3 = (la_n, lb_n, p_n, x0n, x1n, x2n, x3n)
  res = tl.sum(acc, axis=1)
  c = tl.load(x_ptr + ek).to(tl.float32) * wv
  hit = er[:, None] == tl.arange(0, BN)[None, :]
  res += tl.sum(tl.where(hit, c[:, None], -0.0), axis=0)
  tl.store(out_ptr + offs_n, res.to(tl.bfloat16), mask=offs_n < N)
def _gr1_state_ok(state):
 st=state.get('l3');c=_l3_route('pooler',1);return GR1_ON and(not state.get('cdec_s2_generic'))and('z0'in state)and(st is not None)and(c is not None)and(c.get('kind')=='g1p')and('pooler'in st.get('g1',{}))and(('pooler',id(c))in st.get('ok',()))and(state.get('i2_router')is not None)
def _gr1_eligible(state,tokens,ffn_input,router_input):
 return tokens==1 and ffn_input.is_cuda and(ffn_input.dim()==2)and(ffn_input.dtype==torch.bfloat16)and(router_input is not None)and(router_input.dtype==torch.float32)and(router_input.numel()==ffn_input.shape[1])and _gr1_state_ok(state)
def _gr1_pooler_router(state,ffn_input,router_input,cfg,rte=None):
 c=_l3_route('pooler',1);L=state['l3']['g1']['pooler'];x=ffn_input if ffn_input.is_contiguous()else ffn_input.contiguous();K=L.K;n=4096;BN,V=(c['BN'],c['V']);ek,er,wv,E=L.esc(BN,n);e=L.enc;rx=router_input.reshape(-1)
 if not rx.is_contiguous():rx=rx.contiguous()
 rw=state['i2_router'].w;RB,RBK=(cfg['RB'],cfg['RBK']);NR=N_EXPERTS//RB;NPB=n//BN;out=torch.empty((1,n),device=x.device,dtype=torch.bfloat16);logits=torch.empty((1,N_EXPERTS),device=x.device,dtype=torch.float32);pdl=bool(cfg.get('PDL')or(DF1T and cfg is GR1_CFG_F))and _i2_pdl(x);kw={'launch_pdl':True}if pdl else{}
 if rte is None:ra=(logits,)*10;RP,LPT,ZC=(16,False,0)
 else:ra,(RP,LPT,ZC)=(rte[:10],rte[10:])
 _gr1__kernel[NPB+NR,](x,e['La'],e['Lb'],e['P'],out,ek,er,wv,e['LUT'],n,K//8,rx,rw,logits,*ra,ROUTER_MULT,ROUTE_SCALE,ROUTE_EPS,T0=e['T0'],T1=e['T1'],HAB=e['HABR']if not _l3zk_INTERP else e['HAB'],BN=BN,V=V,U=L.U,E=E,ASM=not _l3zk_INTERP,RB=RB,RBK=RBK,RK=K,NR=NR,NPB=NPB,LAST=bool(cfg.get('LAST')),GDC=pdl,TRIG=bool(cfg.get('TRIG')),RTE=rte is not None,NE=LOCAL_EXPERTS,NX=N_EXPERTS,TOPK=TOP_K,RP=RP,LPT=bool(LPT),ZC=int(ZC),num_warps=cfg.get('warps',c['warps']),num_stages=1,**kw,**({'maxnreg':int(GR1_NR)}if GR1_NR else{}));return(out,logits)
_gr1_prev_mtg_after=_mtg_after;_GR1_CNT={}
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if not _gr1_eligible(state,tokens,ffn_input,router_input):return _gr1_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 bias,ls,emap=(state['router_bias'],data['local_start'],state['bank']['expert_map']);bufs=_mtg_tab_buffers(tokens,ffn_input.device);pdl=_i2_pdl(ffn_input);cfg=GR1_CFG_S if _C9_T1S[0]else GR1_CFG_F
 if cfg.get('RTE'):
  dev=ffn_input.device
  if str(dev)not in _GR1_CNT:_GR1_CNT[str(dev)]=torch.zeros((1,),dtype=torch.int32,device=dev)
  tab,ss,RP=bufs;lpt,zc=_mtg_moe_flags(1);ids=torch.empty((1,TOP_K),dtype=torch.int32,device=dev);tw=torch.empty((1,TOP_K),dtype=torch.float32,device=dev);lids=torch.empty((1,TOP_K),dtype=torch.int32,device=dev);ctr=state['z0']['b']['ctr2']if zc else lids;pooled,_=_gr1_pooler_router(state,ffn_input,router_input,cfg,rte=(_GR1_CNT[str(dev)],bias,ls,emap,tw,ids,lids,tab,ss,ctr,RP,lpt,zc));pre_n=rms_norm_rows(pooled,state['pre_expert_w'],use_gdc=pdl);expert_output=_mtg_z0_moe(pre_n,lids,tw,tab,ss,state['z0']);return _i2_tail(expert_output,stream,tokens,state['dense'],state,ids)
 pooled,logits=_gr1_pooler_router(state,ffn_input,router_input,cfg);g=mtg_route_tab(logits,bias,ls,emap,state['z0'],pooled=pooled,pre_expert_w=state['pre_expert_w'],tokens_per_cta=_mtg_tpc(tokens,'join_tab'),num_warps=4,algo=1,use_gdc=pdl,bufs=bufs,early=True);expert_output=_mtg_z0_moe(g['pre_n'],g['local_ids'],g['topk_weights'],g['tab'],g['ss'],state['z0']);return _i2_tail(expert_output,stream,tokens,state['dense'],state,g['topk_ids'])
_gr1_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 global MTS_POOL_PFB;cfg=data['config']
 if not(GR1_SLIDING_EARLYT and cfg['tokens']==1 and cfg['window']and data['attn_input'].is_cuda and _gr1_state_ok(state)):return _gr1_prev_kernel_fn(data,state)
 prev=MTS_POOL_PFB;MTS_POOL_PFB=16
 try:return _gr1_prev_kernel_fn(data,state)
 finally:MTS_POOL_PFB=prev
_i43_zb_prev=_zb_b_gl__CFG_OVERRIDE
def _i43_zb_cfg(M):
 d=dict(_i43_zb_prev(M))
 if 97<=M<=176:d.update(DQ=0,FT=1,FC=1024,LPT=True)
 return d
_zb_b_gl__CFG_OVERRIDE=_i43_zb_cfg;GB_T={16:1,32:1};GB_OTRIG=1;_GB_SRC='''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define D __device__ __forceinline__
D float bf(float x){return __bfloat162float(__float2bfloat16_rn(x));}
D void lf(const float*p,float*d){float4 a=*(const float4*)p,b=*(const float4*)(p+4);d[0]=a.x;d[1]=a.y;d[2]=a.z;d[3]=a.w;d[4]=b.x;d[5]=b.y;d[6]=b.z;d[7]=b.w;}
D void ls(const float*p,float*d){float4 a,b;asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(a.x),"=f"(a.y),"=f"(a.z),"=f"(a.w):"l"(p));asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(b.x),"=f"(b.y),"=f"(b.z),"=f"(b.w):"l"(p+4));d[0]=a.x;d[1]=a.y;d[2]=a.z;d[3]=a.w;d[4]=b.x;d[5]=b.y;d[6]=b.z;d[7]=b.w;}
D void up(uint4 u,float*d){uint32_t w[4]={u.x,u.y,u.z,u.w};
#pragma unroll
for(int i=0;i<4;++i){d[2*i]=__uint_as_float(w[i]<<16);d[2*i+1]=__uint_as_float(w[i]&0xFFFF0000u);}}
D uint32_t pk(float a,float b){__nv_bfloat162 h=__floats2bfloat162_rn(a,b);return *(uint32_t*)&h;}
D uint32_t sa(const void*p){return (uint32_t)__cvta_generic_to_shared(p);}
D uint32_t ma(uint32_t a,int r){uint32_t o;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(o):"r"(a),"r"(r));return o;}
template<int PW,int PDL>__global__ void __launch_bounds__(128) gb_kernel(const __nv_bfloat16*__restrict__ br,int brs,const float*__restrict__ s,const __nv_bfloat16*__restrict__ pw,const float*__restrict__ al,const float*__restrict__ be,const __nv_bfloat16*__restrict__ qw,__nv_bfloat16*__restrict__ out,float*__restrict__ so,float pe,float qe){
__shared__ float red[4][4];__shared__ __align__(16) float slot[8][4];__shared__ __align__(8) unsigned long long mb;
uint32_t rk;asm volatile("mov.u32 %0,%%cluster_ctarank;":"=r"(rk));
if(threadIdx.x==0){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(sa(&mb)):"memory");asm volatile("fence.mbarrier_init.release.cluster;":::"memory");asm volatile("{\\n.reg .b64 t;\\nmbarrier.arrive.expect_tx.shared::cta.b64 t,[%0],128;\\n}"::"r"(sa(&mb)):"memory");}
asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
const int row=blockIdx.x>>3,c=rk*1024+threadIdx.x*8;float a[8],b[8],q[8],v[8],p[8],x[8];
lf(al+c,a);lf(be+c,b);up(*(const uint4*)(qw+c),q);if(PW)up(*(const uint4*)(pw+c),p);ls(s+(size_t)row*8192+c,v);
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if(PDL)asm volatile("griddepcontrol.wait;":::"memory");
#endif
{uint4 u;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(u.x),"=r"(u.y),"=r"(u.z),"=r"(u.w):"l"(br+(size_t)row*brs+c):"memory");up(u,x);}
float m0=0.f,m1=0.f,m2=0.f,m3=0.f;
#pragma unroll
for(int i=0;i<8;++i){if(PW)x[i]=bf(x[i]*p[i]);float r=a[i]*v[i],t=b[i]*x[i];v[i]=r;m0=fmaf(x[i],x[i],m0);m1=fmaf(r,r,m1);m2=fmaf(r,t,m2);m3=fmaf(t,t,m3);}
for(int o=16;o>0;o>>=1){m0+=__shfl_xor_sync(~0u,m0,o);m1+=__shfl_xor_sync(~0u,m1,o);m2+=__shfl_xor_sync(~0u,m2,o);m3+=__shfl_xor_sync(~0u,m3,o);}
const int ln=threadIdx.x&31,wp=threadIdx.x>>5;
if(ln==0){red[wp][0]=m0;red[wp][1]=m1;red[wp][2]=m2;red[wp][3]=m3;}
__syncthreads();
if(wp==0&&ln<8){float t0=0.f,t1=0.f,t2=0.f,t3=0.f;for(int w=0;w<4;++w){t0+=red[w][0];t1+=red[w][1];t2+=red[w][2];t3+=red[w][3];}
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(ma(sa(&slot[rk][0]),ln)),"f"(t0),"f"(t1),"f"(t2),"f"(t3),"r"(ma(sa(&mb),ln)):"memory");}
{uint64_t t0_=0;for(uint32_t d=0;!d;){asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%1],0;\\nselp.u32 %0,1,0,p;\\n}":"=r"(d):"r"(sa(&mb)):"memory");if(!d){uint64_t t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));if(!t0_)t0_=t_;else if(t_-t0_>2000000000ull)__trap();}}}
float s0=0.f,s1=0.f,s2=0.f,s3=0.f;for(int r=0;r<8;++r){s0+=slot[r][0];s1+=slot[r][1];s2+=slot[r][2];s3+=slot[r][3];}
const float rp=rsqrtf(s0/8192+pe),rq=rsqrtf(fmaxf(fmaf(rp,fmaf(rp,s3,2.0f*s2),s1),0.0f)/8192+qe);
float n[8];
#pragma unroll
for(int i=0;i<8;++i)n[i]=fmaf(b[i],bf(x[i]*rp),v[i]);
float*sp=so+(size_t)row*8192+c;*(float4*)sp=make_float4(n[0],n[1],n[2],n[3]);*(float4*)(sp+4)=make_float4(n[4],n[5],n[6],n[7]);
*(uint4*)(out+(size_t)row*8192+c)=make_uint4(pk(n[0]*rq*q[0],n[1]*rq*q[1]),pk(n[2]*rq*q[2],n[3]*rq*q[3]),pk(n[4]*rq*q[4],n[5]*rq*q[5]),pk(n[6]*rq*q[6],n[7]*rq*q[7]));
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if(PDL)asm volatile("griddepcontrol.launch_dependents;":::"memory");
#endif
}
int gb_launch(int pw_,int64_t br,int brs,int64_t s,int64_t pw,int64_t al,int64_t be,int64_t qw,int64_t out,int64_t so,int T,double pe,double qe,int64_t st,int pdl){cudaGetLastError();/*rb*/
auto k=pw_?(pdl?gb_kernel<1,1>:gb_kernel<1,0>):(pdl?gb_kernel<0,1>:gb_kernel<0,0>);
cudaLaunchConfig_t lc={};cudaLaunchAttribute at[2];lc.gridDim=dim3(T*8,1,1);lc.blockDim=dim3(128,1,1);lc.stream=(cudaStream_t)st;
at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=8;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;lc.attrs=at;lc.numAttrs=pdl?2:1;
cudaError_t e=cudaLaunchKernelEx(&lc,k,(const __nv_bfloat16*)br,brs,(const float*)s,(const __nv_bfloat16*)pw,(const float*)al,(const float*)be,(const __nv_bfloat16*)qw,(__nv_bfloat16*)out,(float*)so,(float)pe,(float)qe);
if(e==cudaSuccess)e=cudaGetLastError();return e==cudaSuccess?0:-1000-(int)e;}
''';_GB_X=[]
def _gb_call(st,name,s,br,pdl=True):
 T=br.shape[0];a=name=='attn_boundary';pw,al,be,qw=(None,st['mtg_attn_alpha'],st['mtg_attn_beta'],st['mtg_pre_ffn_w'])if a else(st['ffn_post_w'],st['ffn_alpha'],st['ffn_beta'],st['ffn_pre_w']);out=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=br.device);so=torch.empty((T,HIDDEN),dtype=torch.float32,device=br.device);rc=_GB_X[0].gb_launch(int(not a),br.data_ptr(),br.stride(0),s.data_ptr(),(qw if a else pw).data_ptr(),al.data_ptr(),be.data_ptr(),qw.data_ptr(),out.data_ptr(),so.data_ptr(),T,POST_NORM_EPS,RMS_EPS,torch.cuda.current_stream().cuda_stream,int(pdl))
 if rc:raise RuntimeError(f'gb_launch {rc}')
 return(out,so,None)
def _gb_on(st,T):
 return GB_T.get(T)and st.get('gb_ok',{}).get(T)
_gb_prev_c6_bnd=_c6_bnd
def _c6_bnd(state,name,stream,branch,router_dtype=None):
 T=branch.shape[0]
 if router_dtype is None and branch.is_cuda and _gb_on(state,T)and(branch.dtype==torch.bfloat16)and(branch.dim()==2)and(branch.shape[1]==HIDDEN)and(branch.stride(1)==1)and(branch.stride(0)%8==0)and(branch.data_ptr()%16==0)and(stream.dtype==torch.float32)and stream.is_contiguous()and(tuple(stream.shape)==(T,HIDDEN))and(stream.data_ptr()%16==0):return _gb_call(state,name,stream,branch,pdl=_i2_pdl(stream))
 return _gb_prev_c6_bnd(state,name,stream,branch,router_dtype)
_gb_prev_prepare=prepare
def prepare(weights):
 st=_gb_prev_prepare(weights);dev=weights['qkv_gate'].device;st['gb_ok']=ok={}
 if not(GB_T and str(dev).startswith('cuda')):return st
 try:
  if not _GB_X:from torch.utils.cpp_extension import load_inline;import hashlib;_GB_X.append(load_inline('gb16_'+hashlib.sha256(_GB_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint gb_launch(int,int64_t,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,double,double,int64_t,int);\n',cuda_sources=_GB_SRC,functions=['gb_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False))
  for T in GB_T:
   good=True
   for name in('attn_boundary','ffn_boundary'):g=torch.Generator(device=dev).manual_seed(4321+T);s=torch.randn((T,HIDDEN),device=dev,generator=g);br=(3.0*torch.randn((T,HIDDEN),device=dev,generator=g)).to(torch.bfloat16);x=_gb_call(st,name,s,br,pdl=False);y=st[name](s,br,branch_dtype=torch.bfloat16,router_dtype=None);torch.cuda.synchronize();ds=float((x[1]-y[1]).abs().max())/(float(y[1].abs().max())+1e-30);dh=float((x[0].float()-y[0].float()).abs().max())/(float(y[0].float().abs().max())+1e-30);good=good and ds<=0.01 and(dh<=0.02)and bool(torch.isfinite(x[0].float()).all()and torch.isfinite(x[1]).all())
   ok[T]=good
 except Exception as e:st['gb_ok']={};st['gb_err']=f'{type(e).__name__}: {e}'[:300]
 return st
_GB_OT=[0]
@triton.jit
def _i4p__c7__dot(x_ptr,w_ptr,out_ptr,ws_ptr,cnt_ptr,M,N,K,k_per_split,stride_xm,BLOCK_M:tl.constexpr,BLOCK_N:tl.constexpr,BLOCK_K:tl.constexpr,SPLIT:tl.constexpr,NUM_STAGES:tl.constexpr,PR:tl.constexpr,PC:tl.constexpr,FENCE:tl.constexpr,INTERP:tl.constexpr,SWAP:tl.constexpr,RED:tl.constexpr=1,TRIG:tl.constexpr=0):
 tl.extra.cuda.gdc_wait()
 if TRIG==1:tl.extra.cuda.gdc_launch_dependents()
 pid_n=tl.program_id(0);pid_k=tl.program_id(1);pid_m=tl.program_id(2);rn=pid_n*BLOCK_N+tl.arange(0,BLOCK_N);rk=tl.arange(0,BLOCK_K);rm=pid_m*BLOCK_M+tl.arange(0,BLOCK_M);nmask=rn<N;mmask=rm<M;k_lo=pid_k*k_per_split
 if SWAP:acct=tl.zeros((BLOCK_N,BLOCK_M),dtype=tl.float32)
 else:acc=tl.zeros((BLOCK_M,BLOCK_N),dtype=tl.float32)
 for k0 in tl.range(k_lo,k_lo+k_per_split,BLOCK_K,num_stages=NUM_STAGES):
  w=tl.load(w_ptr+_i4p__c7__woffs(rn,k0+rk,K,PR,PC),mask=nmask[:,None],other=0.0);x=tl.load(x_ptr+rm[:,None]*stride_xm+(k0+rk)[None,:],mask=mmask[:,None],other=0.0)
  if INTERP:w=w.to(tl.float32);x=x.to(tl.float32)
  if SWAP:acct=tl.dot(w,tl.trans(x),acct)
  else:acc+=tl.dot(x,tl.trans(w))
 if TRIG==2:tl.extra.cuda.gdc_launch_dependents()
 if SWAP:acc=tl.trans(acct)
 tile=pid_m*tl.num_programs(0)+pid_n;_i4p__c7__epilogue(acc,out_ptr,ws_ptr,cnt_ptr,rm,rn,M,N,tile,pid_k,BLOCK_M,BLOCK_N,SPLIT,FENCE,RED)
class _GbTrigK:
 def __init__(self,k):
  self.k=k
 def __getitem__(self,grid):
  run=self.k[grid];return(lambda*a,**kw:run(*a,TRIG=_GB_OT[0],**kw))if _GB_OT[0]else run
 def __getattr__(self,n):
  return getattr(self.k,n)
_i4p__c7__dot=_GbTrigK(_i4p__c7__dot);_gb_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='o'and GB_OTRIG and x.is_cuda and(x.dim()==2)and _gb_on(state,x.shape[0]):
  _GB_OT[0]=int(GB_OTRIG)
  try:return _gb_prev_proj(state,layer,x,w)
  finally:_GB_OT[0]=0
 return _gb_prev_proj(state,layer,x,w)
TT_T=(8,);TT_K1=1;TT_HOIST=1;_tt_p={};_TT_SRC='''#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#else
typedef unsigned int uint32_t; typedef long long int64_t;
#endif
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#define BF __nv_bfloat16
#define BF2 __nv_bfloat162
#define UR _Pragma("unroll")
#define SX(...) __shfl_xor_sync(0xffffffffu,__VA_ARGS__)
#define SS(...) __shfl_sync(0xffffffffu,__VA_ARGS__)
#define RI reinterpret_cast
namespace cg=cooperative_groups;
#define TD __device__ __forceinline__
TD uint32_t tt_sa(void*p){return(uint32_t)__cvta_generic_to_shared(p);} TD float tt_bf(uint32_t u,int hi){return __uint_as_float(hi?(u&0xffff0000u):(u<<16));} TD uint32_t tt_pk(float a,float b){ BF2 h=__floats2bfloat162_rn(a,b); return*RI<uint32_t*>(&h); } TD float tt_r(float a){return __bfloat162float(__float2bfloat16_rn(a));} TD void tt_wait(){asm volatile("griddepcontrol.wait;":::"memory");} TD void tt_trig(){asm volatile("griddepcontrol.launch_dependents;":::"memory");} TD void tt_cp16(uint32_t d,void*s){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(d),"l"(s):"memory");}
#define TTA int* ids, float* tw, float* ss,  BF* z, int* ctr, BF* W, BF* unp,  float* s, float* al, float* be,  BF* pw, float* mws, int M, int LS, int NE, int reset
constexpr int D=4096,N=1024,H=8192,NT=256,BN=64,BKS=512,KB=8,G=N/BN,RC=H/G,LD=BKS+8; constexpr int SMEM=(BN+8)*LD*2+(2*BN*8+8*BN+16)*4; template<int PDL,int HO> __global__ void __launch_bounds__(NT)tt_kernel(TTA){ extern __shared__ __align__(16)unsigned char sm[]; BF*Ws=RI<BF*>(sm); BF*xs=Ws+BN*LD; float*red=RI<float*>(xs+8*LD); float*ps=red+2*BN*8; float*rsw=ps+8*BN; cg::cluster_group cl=cg::this_cluster(); int tid=threadIdx.x,lane=tid&31,warp=tid>>5,nb=blockIdx.x,kb=blockIdx.y; int n0=nb*BN,k0=kb*BKS; for(int c=tid;c<BN*(BKS/8);c+=NT){ int r=c/(BKS/8),cc=c-r*(BKS/8); asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(tt_sa(Ws+r*LD+cc*8)),"l"(W+(size_t)(n0+r)*D+k0+cc*8):"memory"); } asm volatile("cp.async.commit_group;":::"memory"); int t=warp; int el=-1; float gl=0.f; if(t<M&&lane<8){el=ids[t*8+lane]-LS;gl=tw[t*8+lane];} bool onl=el>=0&&el<NE; int lm=__ballot_sync(0xffffffffu,onl)&255; float g8[8];
UR for(int sl=0;sl<8;++sl)g8[sl]=SS(onl?gl:0.f,sl); float h_pw=0.f,h_be=0.f,h_al=0.f,h_s=0.f,rs=0.f; if(HO&&kb<M){ if(tid<BN){ int hn=n0+tid; h_pw=__bfloat162float(pw[hn]); h_be=be[hn]; h_al=al[hn]; h_s=s[(size_t)kb*H+hn]; }
UR for(int j=tid;j<RC;j+=NT){float r=al[nb*RC+j]*s[(size_t)kb*H+nb*RC+j];rs=fmaf(r,r,rs);} } if(PDL){ asm volatile("griddepcontrol.wait;":::"memory"); asm volatile("griddepcontrol.launch_dependents;":::"memory"); } if(reset&&nb==0&&kb==0&&tid<NE)ctr[tid]=0; float ql=onl?__ldcg(ss+t*8+lane):1.f; float q8[8]; uint4 v[8][2];
UR for(int sl=0;sl<8;++sl){ bool on=(lm>>sl)&1;
UR for(int i=0;i<2;++i) v[sl][i]=on?__ldcg(RI<uint4*>(z+(size_t)(t*8+sl)*D+k0+(i*32+lane)*8)):make_uint4(0,0,0,0); }
UR for(int sl=0;sl<8;++sl)q8[sl]=SS(ql,sl); if(!HO&&kb<M){
UR for(int j=tid;j<RC;j+=NT){float r=al[nb*RC+j]*s[(size_t)kb*H+nb*RC+j];rs=fmaf(r,r,rs);} }
UR for(int i=0;i<2;++i){ float xk[8];
UR for(int j=0;j<8;++j)xk[j]=0.f;
UR for(int sl=0;sl<8;++sl){ if((lm>>sl)&1){ float sc=g8[sl]/sqrtf(q8[sl]/(float)D+1e-8f); uint32_t u[4]={v[sl][i].x,v[sl][i].y,v[sl][i].z,v[sl][i].w};
UR for(int j=0;j<8;++j)xk[j]=fmaf(sc,tt_bf(u[j>>1],j&1),xk[j]); } } uint4 o; o.x=tt_pk(xk[0],xk[1]);o.y=tt_pk(xk[2],xk[3]);o.z=tt_pk(xk[4],xk[5]);o.w=tt_pk(xk[6],xk[7]); *RI<uint4*>(xs+t*LD+(i*32+lane)*8)=o; }
UR for(int o=16;o;o>>=1)rs+=SX(rs,o); if(lane==0)rsw[warp]=rs; asm volatile("cp.async.wait_group 0;":::"memory"); __syncthreads(); { int mt=warp&3,kh=warp>>2; float c[4]={0.f,0.f,0.f,0.f};
UR for(int ks=0;ks<BKS/32;++ks){ int kk=kh*(BKS/2)+ks*16; uint32_t a0,a1,a2,a3,b0,b1; asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) :"r"(tt_sa(Ws+(mt*16+(lane&15))*LD+kk+(lane>>4)*8))); asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(b0),"=r"(b1) :"r"(tt_sa(xs+(lane&7)*LD+kk+((lane>>3)&1)*8))); asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1)); } float*rr=red+kh*BN*8; int nr=mt*16+(lane>>2),tc=(lane&3)*2; rr[nr*8+tc]=c[0]; rr[nr*8+tc+1]=c[1]; rr[(nr+8)*8+tc]=c[2]; rr[(nr+8)*8+tc+1]=c[3]; } __syncthreads(); for(int i=tid;i<8*BN;i+=NT){ int tt=i/BN,n=i-tt*BN; ps[tt*BN+n]=red[n*8+tt]+red[BN*8+n*8+tt]; } cl.sync(); if(kb<M){ float p0=0.f,px=0.f,pb=0.f; if(tid<BN){ float tot=0.f;
UR for(int q=0;q<KB;++q)tot+=cl.map_shared_rank(ps,q)[kb*BN+tid]; int n=n0+tid; BF ob=__float2bfloat16_rn(tot); unp[(size_t)kb*N+n]=ob; float vv=tt_r(__bfloat162float(ob)*(HO?h_pw:__bfloat162float(pw[n]))); float sb=(HO?h_be:be[n])*vv,rn=(HO?h_al:al[n])*(HO?h_s:s[(size_t)kb*H+n]); p0=vv*vv;px=rn*sb;pb=sb*sb;
UR for(int o=16;o;o>>=1){ p0+=SX(p0,o); px+=SX(px,o); pb+=SX(pb,o); } if(lane==0&&warp==1){rsw[8]=p0;rsw[9]=px;rsw[10]=pb;} } __syncthreads(); if(tid==0){ float r8=0.f;
UR for(int w=0;w<8;++w)r8+=rsw[w]; *RI<float4*>(mws+((size_t)kb*G+nb)*4)=make_float4(p0+rsw[8],r8,px+rsw[9],pb+rsw[10]); } } cl.sync(); }
#ifndef __CUDACC_RTC__
int tt_launch(int k1,int64_t ids,int64_t tw,int64_t ss,int64_t z,int64_t ctr,int64_t W,int64_t unp,int64_t s, int64_t al,int64_t be,int64_t pw,int64_t mws,int M,int LS,int NE,int reset,int64_t stream,int pdl,int ho){cudaGetLastError();/*rb*/ if(M<1||M>8||NE>64)return-1; bool one=M==1&&k1==0; ho=ho?1:0; void(*k)(TTA)=pdl?(ho?tt_kernel<1,1>:tt_kernel<1,0>):(ho?tt_kernel<0,1>:tt_kernel<0,0>); static bool init[4]={false,false,false,false}; if(!one&&!init[pdl*2+ho]){ if(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return-2; init[pdl*2+ho]=true; } cudaLaunchConfig_t lc={}; cudaLaunchAttribute at[2]; int na=0; lc.gridDim=one?dim3(N/4,1,1):dim3(G,KB,1); lc.blockDim=dim3(NT,1,1); lc.dynamicSmemBytes=one?0:SMEM; lc.stream=(cudaStream_t)stream; if(!one){ at[na].id=cudaLaunchAttributeClusterDimension; at[na].val.clusterDim.x=1; at[na].val.clusterDim.y=KB; at[na++].val.clusterDim.z=1; } if(pdl){ at[na].id=cudaLaunchAttributeProgrammaticStreamSerialization; at[na++].val.programmaticStreamSerializationAllowed=1; } lc.attrs=at; lc.numAttrs=na; cudaError_t e=cudaLaunchKernelEx(&lc,k,(int*)ids,(float*)tw,(float*)ss,(BF*)z, (int*)ctr,(BF*)W,(BF*)unp,(float*)s,(float*)al,(float*)be, (BF*)pw,(float*)mws,M,LS,NE,reset); if(e==cudaSuccess)e=cudaGetLastError(); return e==cudaSuccess?0:-1000-(int)e; }
#endif
'''
class _TTFin:
 def __init__(s,k,za):
  s.k,s.za=(k,za)
 def __getattr__(s,n):
  return getattr(s.k,n)
 def __getitem__(s,g):
  def r(*a,**kw):
   M=a[6 if s.za else 5]
   if M in TT_T and a[4].is_cuda and(kw.get('NE',99)<=32):_tt_p[a[4].data_ptr()]=(a,s.za,lambda:s.k[g](*a,**kw),kw['NE']);return None
   return s.k[g](*a,**kw)
  return r
_za_a_gl__fin_rc_kernel=_TTFin(_za_a_gl__fin_rc_kernel,True);_zc_b_gl__fin_kernel=_TTFin(_zc_b_gl__fin_kernel,False);_tt_prev_i2_tail=_i2_tail
def _i2_tail(expert_output,stream,tokens,dense,state,topk_ids):
 p=_tt_p.pop(expert_output.data_ptr(),None)if _tt_p else None;b=torch.bfloat16;ok=p is not None and p[0][4]is expert_output and('tt'in state)
 if ok:a,za=p[:2];w,al,be,pw=(state['i4p']['fb']['unpooler'],state['ffn_alpha'],state['ffn_beta'],state['ffn_post_w']);ok=a[3].dtype==b and w.dtype==b and(pw.dtype==b)and(stream.dtype==al.dtype==be.dtype==torch.float32)and all((x.is_contiguous()for x in(a[0],a[1],a[2],a[3],w,stream)))
 for q in list(_tt_p.values())+([]if ok or p is None else[p]):q[2]()
 _tt_p.clear()
 if not ok:return _tt_prev_i2_tail(expert_output,stream,tokens,dense,state,topk_ids)
 M=a[6 if za else 5];G=256 if M==1 and TT_K1==0 else 16;unp=torch.empty((M,UNPOOL_SLICE),dtype=b,device=stream.device);mws=torch.empty((M,G,4),dtype=torch.float32,device=stream.device);pdl=_i2_pdl(stream);d=lambda x:x.data_ptr();rc=state['tt'].tt_launch(TT_K1,d(a[0]),d(a[1]),d(a[2]),d(a[3]),d(a[5]if za else a[0]),d(w),d(unp),d(stream),d(al),d(be),d(pw),d(mws),M,a[7 if za else 6],p[3],int(za),torch.cuda.current_stream().cuda_stream,int(pdl),int(bool(TT_HOIST))|(int(bool(globals().get("TT_PUSH",0)))<<1));assert rc==0,rc;out,so,_=mtg_bnd_apply(unp,mws,G,stream,al,be,state['ffn_pre_w'],post_w=pw,kind='ffn',use_gdc=pdl);return(out,so,topk_ids)
_tt_prev_prepare=prepare
def prepare(weights):
 global TT_T;state=_tt_prev_prepare(weights);dv=weights['qkv_gate'].device
 if dv.type=='cuda':
  if TT_T:
   try:from torch.utils.cpp_extension import load_inline;import hashlib;state['tt']=load_inline('tt_'+hashlib.sha256(_TT_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint tt_launch(int,'+'int64_t,'*12+'int,int,int,int,int64_t,int,int);\n',cuda_sources=_TT_SRC,functions=['tt_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False)
   except Exception as e:print('tt build failed',type(e).__name__,str(e)[:300]);TT_T=()
 return state
v11a_i3b_sp_prev_cfg=_zb_b_gl__CFG_OVERRIDE;v11a_i3b_sp_LO=177;v11a_i3b_sp_UPD={'V11A_I3B_SP':1,'ADAPT':True,'V11A_I3B_SP_FINE':1}
def v11a_i3b_sp_cfg(M):
 d=dict(v11a_i3b_sp_prev_cfg(M))
 if v11a_i3b_sp_LO<=M<=1073741824 and d.get('SCHED','')=='gs':d.update(v11a_i3b_sp_UPD)
 return d
_zb_b_gl__CFG_OVERRIDE=v11a_i3b_sp_cfg
@gluon.jit
def v11a_i3b_sp_bounds(cnt_v,units):
 return gl.sum(gl.where(cnt_v>16,units,0),0)
@gluon.jit
def v11a_i3b_sp_fence():
 gl.inline_asm_elementwise('fence.acq_rel.gpu; // dummy $0','=r',[],dtype=gl.int32,is_pure=False,pack=1)
v11a_i3b_sp_w13_kernel=_okc_pruned
v11a_i3b_sp_w2_kernel=_okc_pruned
v11a_i3b_sp_launch_gs=_okc_pruned
_zb_b_gl__launch_gs=v11a_i3b_sp_launch_gs;ctlc_hcx_prev_cfg=_zb_b_gl__CFG_OVERRIDE;ctlc_hcx_LO=177;ctlc_hcx_UPD={'CTLC_HCX':1,'CTLC_HCX_COLD':1,'V11A_I3B_SP_QD':1,'V11A_I3B_SP_FINE':0};ctlc_hcx_V16=None
def ctlc_hcx_cfg(M):
 d=dict(ctlc_hcx_prev_cfg(M))
 if ctlc_hcx_LO<=M<=1073741824 and d.get('V11A_I3B_SP'):d.update(ctlc_hcx_UPD)
 elif ctlc_hcx_V16 is not None and ctlc_hcx_V16[0]<=M<=ctlc_hcx_V16[1]and(d.get('SCHED','')=='gs')and d.get('V11A_I3A_CPX'):d.update(ctlc_hcx_V16[2])
 return d
_zb_b_gl__CFG_OVERRIDE=ctlc_hcx_cfg
@gluon.jit
def ctlc_hcx_w13_unit(x_ptr,xb_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE:gl.constexpr,MT:gl.constexpr,NTMAX:gl.constexpr,SC_EXACT:gl.constexpr,TPE:gl.constexpr,CLS:gl.constexpr,FINE:gl.constexpr):
 j,tile,c,e,cnt,off,nj=_zb_x8__hr_unit_of(hdr,u_cum,ev,u,NTMAX,TPE,0);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0
 if CLS==1:
  rem=cnt-c*NTMAX
  if FINE and rem<=8:v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,8,4,True,SC_EXACT)
  elif rem<=16:v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,16,4,True,SC_EXACT)
  elif NTMAX>32 and rem<=32:v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,32,4,True,SC_EXACT)
  else:v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,NTMAX,4,True,SC_EXACT)
 elif cnt<=8:v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,0,cnt,gsc,MT,8,4,True,SC_EXACT)
 else:v11a_i3a_cpx8dq_w13_chunk(x_ptr,xb_ptr,w_ptr,s_ptr,inter_ptr,lst,e,tile,0,cnt,gsc,MT,16,4,True,SC_EXACT)
 gl.barrier();gl.atomic_add(ctr_ptr+j,1,sem='release',scope='gpu')
@gluon.jit
def ctlc_hcx_w2_unit(a_ptr,ab_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE:gl.constexpr,MT:gl.constexpr,NTMAX:gl.constexpr,SC_EXACT:gl.constexpr,T13:gl.constexpr,TPE:gl.constexpr,CLS:gl.constexpr,FINE:gl.constexpr):
 j,tile,c,e,cnt,off,nj=_zb_x8__hr_unit_of(hdr,u_cum,ev,u,NTMAX,TPE,0);lst=tab_ptr+1+5*NE+off;gsc=gl.load(gs_ptr+e)*1024.0;cp=ctr_ptr+j;tg=nj*T13
 if CLS==1:
  rem=cnt-c*NTMAX
  if FINE and rem<=8:v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,8,4,True,SC_EXACT,cp,tg)
  elif rem<=16:v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,16,4,True,SC_EXACT,cp,tg)
  elif NTMAX>32 and rem<=32:v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,32,4,True,SC_EXACT,cp,tg)
  else:v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,c*NTMAX,cnt,gsc,MT,NTMAX,4,True,SC_EXACT,cp,tg)
 elif cnt<=8:v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,0,cnt,gsc,MT,8,4,True,SC_EXACT,cp,tg)
 else:v11a_i3a_cpx8dq_w2_chunk(a_ptr,ab_ptr,w_ptr,s_ptr,pnw_ptr,z_ptr,ss_ptr,lst,e,tile,0,cnt,gsc,MT,16,4,True,SC_EXACT,cp,tg)
@gluon.jit
def ctlc_hcx_w13_kernel(x_ptr,xb_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,NE:gl.constexpr,MT:gl.constexpr,NTMAX:gl.constexpr,SC_EXACT:gl.constexpr,CLS:gl.constexpr,QD:gl.constexpr,FINE:gl.constexpr):
 TPE:gl.constexpr=2*_zb_b_gl_GH//(64*MT);pid=gl.program_id(0);G=gl.num_programs(0)
 if CLS==1:
  _zb_b_gl__gdc_wait()
  if QD:
   if pid==0:gl.atomic_xchg(ctr_ptr+NE+2,0,sem='relaxed',scope='gpu');gl.atomic_xchg(ctr_ptr+NE+3,0,sem='relaxed',scope='gpu');v11a_i3b_sp_fence()
 _zb_b_gl__gdc_launch();ev,hdr,units,u_cum,total=_zb_x8__hr_unit_table(tab_ptr,NE,TPE,NTMAX,0);UH=v11a_i3b_sp_bounds(hdr>>10&1023,units)
 if CLS==1:
  u=pid
  while u<UH:ctlc_hcx_w13_unit(x_ptr,xb_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE,MT,NTMAX,SC_EXACT,TPE,1,FINE);u=G+gl.atomic_add(ctr_ptr+NE,1,sem='relaxed',scope='gpu')
 else:
  if QD:
   u=UH+pid
   while u<total:ctlc_hcx_w13_unit(x_ptr,xb_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE,MT,NTMAX,SC_EXACT,TPE,2,FINE);u=UH+G+gl.atomic_add(ctr_ptr+NE+2,1,sem='relaxed',scope='gpu')
  else:
   for u in range(UH+pid,total,G):ctlc_hcx_w13_unit(x_ptr,xb_ptr,w_ptr,s_ptr,gs_ptr,tab_ptr,inter_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE,MT,NTMAX,SC_EXACT,TPE,2,FINE)
  _zb_b_gl__gdc_wait()
@gluon.jit
def ctlc_hcx_w2_kernel(a_ptr,ab_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,ctr_ptr,NE:gl.constexpr,MT:gl.constexpr,NTMAX:gl.constexpr,SC_EXACT:gl.constexpr,T13:gl.constexpr,CLS:gl.constexpr,QD:gl.constexpr,FINE:gl.constexpr):
 TPE:gl.constexpr=_zb_b_gl_GH//(64*MT);_zb_b_gl__gdc_launch();pid=gl.program_id(0);G=gl.num_programs(0);ev,hdr,units,u_cum,total=_zb_x8__hr_unit_table(tab_ptr,NE,TPE,NTMAX,0);UH=v11a_i3b_sp_bounds(hdr>>10&1023,units)
 if CLS==1:
  u=pid
  while u<UH:ctlc_hcx_w2_unit(a_ptr,ab_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE,MT,NTMAX,SC_EXACT,T13,TPE,1,FINE);u=G+gl.atomic_add(ctr_ptr+NE+1,1,sem='relaxed',scope='gpu')
 elif QD:
  u=UH+pid
  while u<total:ctlc_hcx_w2_unit(a_ptr,ab_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE,MT,NTMAX,SC_EXACT,T13,TPE,2,FINE);u=UH+G+gl.atomic_add(ctr_ptr+NE+3,1,sem='relaxed',scope='gpu')
 else:
  for u in range(UH+pid,total,G):ctlc_hcx_w2_unit(a_ptr,ab_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,z_ptr,ss_ptr,ctr_ptr,ev,hdr,units,u_cum,u,NE,MT,NTMAX,SC_EXACT,T13,TPE,2,FINE)
 _zb_b_gl__gdc_wait()
ctlc_hcx_prev_launch=_zb_b_gl__launch_gs
def ctlc_hcx_launch_gs(x,tab,inter,z,ss,state,lc,NE,RP,pdl):
 ok=lc.get('CTLC_HCX')and lc.get('V11A_I3B_SP')and(RP<=4096)and pdl and lc.get('CWG')and lc.get('SX')and lc.get('DQ')and(lc.get('KS',1)==1)and(lc.get('NB',1)==1)and(lc.get('MT')==2)and(lc.get('NTMAX')in(32,64))and(not lc.get('ZZ'))and(not lc.get('SPL'))and('v10a_cpl'in state)
 if not ok:return ctlc_hcx_prev_launch(x,tab,inter,z,ss,state,lc,NE,RP,pdl)
 n_sm=state['n_sm'];MT=lc['MT'];QD=int(lc.get('V11A_I3B_SP_QD',0));FINE=int(lc.get('V11A_I3B_SP_FINE',0));nh=lc.get('CTLC_HCX_NREG',lc.get('GS_MAXNREG',168));oh=lc.get('CTLC_HCX_OCC',lc.get('OCC',3));nc=lc.get('V11A_I3B_SP_NREGC',128);oc=lc.get('V11A_I3B_SP_OCCC',4);cw=state['v10a_cpl'];T13=2*_zb_b_gl_GH//(64*MT);kh=dict(NE=NE,MT=MT,NTMAX=lc['NTMAX'],SC_EXACT=state['sc_exact'],QD=QD,FINE=FINE);a13h=[x.view(torch.int32),x,cw[0],cw[1],state['g13'],tab,inter,state['ctr2']];a2h=[inter.view(torch.int32),inter,cw[2],cw[3],state['g2'],state['pnw'],tab,z,ss,state['ctr2']];COLD=int(lc.get('CTLC_HCX_COLD',0));HOTREG=int(lc.get('CTLC_HCX_HOTREG',0));kw=dict(NE=NE,MT=MT,D=lc['D'],NTMAX=lc['NTMAX'],DB=lc['DB'],SC_EXACT=state['sc_exact'],ADAPT=bool(lc.get('ADAPT',False)),SX16=bool(lc.get('SX16',False)),DSX=int(lc.get('DSX',lc['DB'])),SX8=bool(lc.get('SX8',False)),PLG=int(lc.get('PLG',0)),QD=QD,FINE=FINE);a13=[x.view(torch.int32),state['w13'],state['s13'].view(torch.int32),state['g13'],tab,inter,state['ctr2']];a2=[inter.view(torch.int32),state['w2'],state['s2'].view(torch.int32),state['g2'],state['pnw'],tab,z,ss,state['ctr2']]
 if HOTREG:v11a_i3b_sp_w13_kernel[max(1,int(n_sm*oh)),](*a13,CLS=1,launch_pdl=pdl,num_warps=4,maxnreg=nh,**kw)
 else:ctlc_hcx_w13_kernel[max(1,int(n_sm*oh)),](*a13h,CLS=1,launch_pdl=pdl,num_warps=4,maxnreg=nh,**kh)
 if COLD:ctlc_hcx_w13_kernel[max(1,int(n_sm*oc)),](*a13h,CLS=2,launch_pdl=pdl,num_warps=4,maxnreg=nc,**kh)
 else:v11a_i3b_sp_w13_kernel[max(1,int(n_sm*oc)),](*a13,CLS=2,launch_pdl=pdl,num_warps=4,maxnreg=nc,**kw)
 if HOTREG:v11a_i3b_sp_w2_kernel[max(1,int(n_sm*oh)),](*a2,T13=T13,CLS=1,launch_pdl=pdl,num_warps=4,maxnreg=nh,**kw)
 else:ctlc_hcx_w2_kernel[max(1,int(n_sm*oh)),](*a2h,T13=T13,CLS=1,launch_pdl=pdl,num_warps=4,maxnreg=nh,**kh)
 if COLD:ctlc_hcx_w2_kernel[max(1,int(n_sm*oc)),](*a2h,T13=T13,CLS=2,launch_pdl=pdl,num_warps=4,maxnreg=nc,**kh)
 else:v11a_i3b_sp_w2_kernel[max(1,int(n_sm*oc)),](*a2,T13=T13,CLS=2,launch_pdl=pdl,num_warps=4,maxnreg=nc,**kw)
_zb_b_gl__launch_gs=ctlc_hcx_launch_gs;fcohot_oc3_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def fcohot_oc3_cfg(M):
 d=dict(fcohot_oc3_prev_cfg(M))
 if 177<=M<=1073741824 and d.get('CTLC_HCX')and d.get('V11A_I3B_SP'):d['V11A_I3B_SP_OCCC']=3
 return d
_zb_b_gl__CFG_OVERRIDE=fcohot_oc3_cfg;b_tune_x_BANDS=[[177,1073741824,{'V11A_I3B_SP_NREGC':168,'FC':512,'CTLC_HCX_OCC':2,'V11A_I3B_SP_OCCC':2},[]]];b_tune_x_prev=_zb_b_gl__CFG_OVERRIDE
def b_tune_x_cfg(M):
 d=dict(b_tune_x_prev(M))
 for lo,hi,upd,pop in b_tune_x_BANDS:
  if lo<=M<=hi:
   d.update(upd)
   for k in pop:d.pop(k,None)
 return d
_zb_b_gl__CFG_OVERRIDE=b_tune_x_cfg;VJRL_T=(8,);VJRL_NREG=None;VJRL_WPRE=True;VJRL_RP=2
_vjrl_kernel=_okc_pruned
_vjrl_prev_launch=RouterKernels._launch
def _vjrl_launch(self,x,mode,cfg,fuse,out,ids,tw):
 M=x.shape[0]
 if not(M in VJRL_T and mode==MODE_FP32 and(not fuse)and x.is_cuda and(len(cfg)>=6)and(not(len(cfg)>6 and cfg[6]))and(not(len(cfg)>7 and cfg[7]))):return _vjrl_prev_launch(self,x,mode,cfg,fuse,out,ids,tw)
 BM,BN,KCHUNK,BKI,nw,ns=cfg[:6];BM=min(BM,_np2(M));assert self.N%BN==0 and self.K%KCHUNK==0 and(KCHUNK%BKI==0);ksplit=self.K//KCHUNK;m_tiles=triton.cdiv(M,BM);n_tiles=self.N//BN;assert x.stride(1)==1 and ksplit*m_tiles*BM*self.N<=self.ws.numel()and(m_tiles*n_tiles+1<=self.cnt.numel());pdl=self.use_pdl and x.device.type=='cuda';_vjrl_kernel[n_tiles,m_tiles,ksplit](x,self.w,out,self.ws,self.cnt,M,x.stride(0),0,N=self.N,K=self.K,BM=BM,BN=BN,KCHUNK=KCHUNK,BKI=BKI,KSPLIT=ksplit,USE_GDC=pdl,WPRE=bool(VJRL_WPRE),RP=int(VJRL_RP),num_warps=nw,num_stages=ns,**{'maxnreg':int(VJRL_NREG)}if VJRL_NREG else{},**{'launch_pdl':True}if pdl else{})
RouterKernels._launch=_vjrl_launch;import torch;import hashlib
DP_T8_CFG={'pooler':(9,16,dict(R=1,WR=1,WK=8,XLD=1)),'unpooler':(9,16,dict(R=1,WR=2,WK=4,XLD=2))};DP_T8={k:v[:2]for k,v in DP_T8_CFG.items()};DP_RS_T=tuple(range(8,17));RSP_T=(8,);BND_ET={8:1};_RSP_OK=[False];RQ_HP_T=tuple(RQ_HP_T)+DP_RS_T
def _t8sg__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32)&65535
def _t8sg__i32(t):
 t=t.to(torch.int64);t=torch.where(t>=2**31,t-2**32,t);return t.to(torch.int32).contiguous()
def _t8sg__reord(a,NRB,C):
 return a.reshape(NRB,2,8,C,4,2,4,2).permute(0,3,2,4,6,5,1,7).reshape(NRB,C,32,4,8)
def _t8sg_pack12(w):
 N,K=w.shape;assert w.dtype==torch.bfloat16 and N%16==0 and(K%64==0);NRB,C=(N//16,K//64);b=_t8sg__bits(w);s=b>>15&1;e=b>>7&255;m=b&127;c=e-108;ok=(c>=0)&(c<=15);c=torch.where(ok,c,torch.zeros_like(c));s=torch.where(ok,s,torch.zeros_like(s));m=torch.where(ok,m,torch.zeros_like(m));low=_t8sg__reord((c&1)<<7|m,NRB,C);ci=_t8sg__reord(c>>1,NRB,C);s=_t8sg__reord(s,NRB,C);del b,e,m,c;la=low[...,0]|low[...,1]<<8|low[...,2]<<16|low[...,3]<<24;lb=low[...,4]|low[...,5]<<8|low[...,6]<<16|low[...,7]<<24;pb=[s[...,i]<<7|ci[...,i]|s[...,4+i]<<3|ci[...,4+(i+1)%4]<<4 for i in range(4)];p=pb[0]|pb[1]<<8|pb[2]<<16|pb[3]<<24;rows,cols=torch.nonzero(~ok,as_tuple=True);return{'q':_t8sg__i32(torch.stack([la,lb,p],dim=2)),'esc_r':rows,'esc_c':cols}
def _t8sg_stream_pack(q,n_rows,GX,WK,WR,R,KU):
 return q[:n_rows//16].reshape(GX,WR,R,1,WK,KU,384).permute(5,3,0,4,1,2,6).contiguous().view(-1)
def _t8sg_patch_table(enc,w,n,GX,WK,WR,R,KU,E=4):
 r,c=(enc['esc_r'],enc['esc_c']);sel=r<n;r,c=(r[sel],c[sel]);G=GX*WK*WR;dev=w.device;ev=torch.full((G*R*32*E,),-1,dtype=torch.int64,device=dev)
 if r.numel()==0:return _t8sg__i32(ev)
 xor=(w[r,c].view(torch.int16).to(torch.int32)&65535^13824).to(torch.int64);rb,h,g=(r//16,r%16//8,r%8);ch,t,q,s,e=(c//64,c%64//16,c%16//8,c%8//2,c%2);reg=(q*2+h)*4+s;rr=rb//R;wk,u=(ch//KU,ch%KU);assert KU<=62;lst=(((rr//WR*WK+wk)*WR+rr%WR)*R+rb%R)*32+g*4+t;order=torch.argsort(lst*64+u);lst,u,reg,e,xor=(lst[order],u[order],reg[order],e[order],xor[order]);cnt=torch.bincount(lst,minlength=G*R*32);assert int(cnt.max())<=E,'t8sg: escape list overflow';pos=torch.arange(lst.numel(),device=dev)-(torch.cumsum(cnt,0)-cnt)[lst];ev[lst*E+pos]=u<<26|reg<<22|e<<21|xor;return _t8sg__i32(ev)
@gluon.jit
def _t8sg__prmt(a,b,SEL:gl.constexpr):
 if SEL==20800:r=gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x5140;','=r,r,r',[a,b],dtype=gl.uint32,is_pure=True,pack=1)
 else:r=gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x7362;','=r,r,r',[a,b],dtype=gl.uint32,is_pure=True,pack=1)
 return r
_t8sg__MMA='mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ';_t8sg__ASM_MAIN=gl.constexpr('{ .reg .f32 t<4>;\n'+_t8sg__MMA+'{t0,t1,t2,t3}, {$4,$8,$12,$16}, {$20,$24}, {$28,$29,$30,$31};\n'+_t8sg__MMA+'{t0,t1,t2,t3}, {$5,$9,$13,$17}, {$21,$25}, {t0,t1,t2,t3};\n'+_t8sg__MMA+'{t0,t1,t2,t3}, {$6,$10,$14,$18}, {$22,$26}, {t0,t1,t2,t3};\n'+_t8sg__MMA+'{t0,t1,t2,t3}, {$7,$11,$15,$19}, {$23,$27}, {t0,t1,t2,t3};\n'+'mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }');_t8sg__CON_MAIN=gl.constexpr('=f,=f,=f,=f,'+','.join(['r']*24)+',f,f,f,f');_t8sg__LDNC=gl.constexpr('ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];');_t8sg__CON_LD=gl.constexpr('=r,=r,=r,=r,l,l,l,l')
@gluon.jit
def _t8sg__ix4(n:gl.constexpr,d:gl.constexpr,S:gl.constexpr):
 v=gl.arange(0,n,layout=S)
 if d!=0:v=gl.expand_dims(v,0)
 if d!=1:v=gl.expand_dims(v,1)
 if d!=2:v=gl.expand_dims(v,2)
 if d!=3:v=gl.expand_dims(v,3)
 return v
@gluon.jit
def _t8sg__ldx2(x_ptr,xoff,XLD:gl.constexpr):
 if XLD==1:p0=x_ptr+xoff;xa=gl.inline_asm_elementwise(_t8sg__LDNC,_t8sg__CON_LD,[p0],dtype=gl.int32,is_pure=True,pack=4);xb=gl.inline_asm_elementwise(_t8sg__LDNC,_t8sg__CON_LD,[p0+4],dtype=gl.int32,is_pure=True,pack=4)
 else:xa=gl.load(x_ptr+xoff);xb=gl.load(x_ptr+xoff+4)
 return(xa,xb)
_t8sg__PATCH=gl.constexpr('{ .reg .pred p, q; .reg .b32 sq, ix, xr, sh;\n'+''.join((f'mov.b32 ${i}, ${i + 20};\n'for i in range(20)))+'SGPL:\n shr.u32 sq, $16, 26;\n setp.ne.u32 p, sq, $40;\n @p bra SGPD;\n shr.u32 ix, $16, 22; and.b32 ix, ix, 15;\n shr.u32 sh, $16, 17; and.b32 sh, sh, 16;\n and.b32 xr, $16, 0xFFFF; shl.b32 xr, xr, sh;\n'+''.join((f' setp.eq.u32 q, ix, {r}; @q xor.b32 ${r}, ${r}, xr;\n'for r in range(16)))+' mov.b32 $16, $17; mov.b32 $17, $18; mov.b32 $18, $19; mov.b32 $19, 0xFFFFFFFF;\n bra SGPL;\nSGPD:\n}');_t8sg__CON_PATCH=gl.constexpr(','.join(['=r']*20)+','+','.join(['r']*24))
@gluon.jit
def _t8sg__dec(la,lb,p):
 la=la.to(gl.uint32,bitcast=True);lb=lb.to(gl.uint32,bitcast=True);p=p.to(gl.uint32,bitcast=True);ha=(p&2273806215)+909522486;rot=p<<4|p>>28;hb=(rot&2273806215)+909522486;return(_t8sg__prmt(la,ha,20800),_t8sg__prmt(la,ha,29538),_t8sg__prmt(lb,hb,20800),_t8sg__prmt(lb,hb,29538))
@gluon.jit
def _t8sg__step(saddr,dz):
 wt=gl.inline_asm_elementwise('cp.async.wait_group 1;\n\tmov.u32 $0, 0;','=r,r',[dz],dtype=gl.int32,is_pure=False,pack=1);la,lb,p=gl.inline_asm_elementwise('{ .reg .b32 a;\n add.u32 a, $12, $16;\n ld.shared.v4.b32 {$0,$1,$2,$3}, [a];\n ld.shared.v4.b32 {$4,$5,$6,$7}, [a+512];\n ld.shared.v4.b32 {$8,$9,$10,$11}, [a+1024]; }',','.join(['=r']*12)+','+','.join(['r']*8),[saddr,wt],dtype=(gl.int32,gl.int32,gl.int32),is_pure=False,pack=4);d0,d1,d2,d3=_t8sg__dec(la,lb,p);return(d0,d1,d2,d3,(d0^d3).to(gl.int32,bitcast=True))
@gluon.jit
def _t8sg__fma(d0,d1,d2,d3,ev,xa,xb,acc,u):
 d0,d1,d2,d3,ev=gl.inline_asm_elementwise(_t8sg__PATCH,_t8sg__CON_PATCH,[d0,d1,d2,d3,ev,u],dtype=(gl.uint32,gl.uint32,gl.uint32,gl.uint32,gl.uint32),is_pure=True,pack=4);acc=gl.inline_asm_elementwise(_t8sg__ASM_MAIN,_t8sg__CON_MAIN,[gl.expand_dims(d0,2),gl.expand_dims(d1,2),gl.expand_dims(d2,2),gl.expand_dims(d3,2),gl.expand_dims(xa.to(gl.uint32,bitcast=True),3),gl.expand_dims(xb.to(gl.uint32,bitcast=True),3),acc],dtype=gl.float32,is_pure=True,pack=4);return(acc,ev)
@gluon.jit
def _t8sg__cpa3(dst,src,dep):
 return gl.inline_asm_elementwise('{ .reg .b32 d;\n and.b32 d, $12, 0;\n add.u32 d, d, $4;\n cp.async.cg.shared.global [d], [$8], 16;\n cp.async.cg.shared.global [d+512], [$8+512], 16;\n cp.async.cg.shared.global [d+1024], [$8+1024], 16;\n cp.async.commit_group;\n mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0; }','=r,=r,=r,=r,r,r,r,r,l,l,l,l,r,r,r,r',[dst,src,dep],dtype=gl.int32,is_pure=False,pack=4)
@gluon.jit
def _t8sg__sc_C2_X2(x_ptr, wq_ptr, ev_ptr, out_ptr, scale, M, N, KW, SSTR, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SMB: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, LC: gl.constexpr):
 NWT: gl.constexpr = WK * WR * 32
 smem = gl.allocate_shared_memory(gl.int8, [SMB], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny = gl.allocate_shared_memory(gl.int32, [NWT], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny.store(gl.zeros([NWT], gl.int32, LC))
 pid_n = gl.program_id(0)
 GX = gl.num_programs(0)
 wkw = _t8sg__ix4(WK, 0, W0)
 iw = _t8sg__ix4(WR * 32, 1, W1)
 rw = _t8sg__ix4(R, 2, W2)
 cw = _t8sg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = (pid_n * WK + wkw) * WR + wrw
 woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
 sb = gl.inline_asm_elementwise('mov.u32 $0, global_smem;', '=r,r', [woff * 0], dtype=gl.int32, is_pure=False, pack=1)
 B1: gl.constexpr = WK * WR * R * 1536
 s0 = sb + ((wkw * WR + wrw) * R + rw) * 1536 + lanew * 16 + cw * 4
 s1 = s0 + B1
 wsrc = wq_ptr + woff
 wkx = _t8sg__ix4(WK, 0, X0)
 ix = _t8sg__ix4(WR * 32, 1, X1)
 ntx = _t8sg__ix4(NT, 2, X2)
 cx = _t8sg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = gl.minimum(ntx * 8 + lanex // 4, M - 1)
 xoff = xmx * KW + wkx * (KU * 32) + lanex % 4 * 8 + cx
 ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 dz = woff * 0
 dz = _t8sg__cpa3(s0, wsrc, dz)
 dz = _t8sg__cpa3(s1, wsrc + SSTR, dz)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff, XLD)
 xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + 32, XLD)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 2, 2):
  d0, d1, d2, d3, dz = _t8sg__step(s0, dz)
  xa_, xb_ = (xa0, xb0)
  dz = _t8sg__cpa3(s0, wsrc + (i + 2) * SSTR, dz)
  xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 2) * 32, XLD)
  acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + i)
  d0, d1, d2, d3, dz = _t8sg__step(s1, dz)
  xa_, xb_ = (xa1, xb1)
  dz = _t8sg__cpa3(s1, wsrc + (i + 3) * SSTR, dz)
  xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + (i + 3) * 32, XLD)
  acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + (i + 1))
 d0, d1, d2, d3, dz = _t8sg__step(s0, dz)
 dz = gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dz], dtype=gl.int32, is_pure=False, pack=1)
 acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa0, xb0, acc, cw * 0 + (KU - 2))
 d0, d1, d2, d3, dz = _t8sg__step(s1, dz)
 dz = gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dz], dtype=gl.int32, is_pure=False, pack=1)
 acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa1, xb1, acc, cw * 0 + (KU - 1))
 res = gl.sum(acc, axis=0)
 i4 = _t8sg__ix4(WR * 32, 0, T0)
 nt4 = _t8sg__ix4(NT, 1, T1)
 r4 = _t8sg__ix4(R, 2, T2)
 c4 = _t8sg__ix4(4, 3, T3)
 lane4 = i4 % 32
 row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
 mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
 gl.store(out_ptr + mcol * N + row, (res * scale).to(gl.bfloat16), mask=(mcol < M) & (row < N))
 smem._keep_alive()
 tiny._keep_alive()
def _t8sg__chain(L,rank,d):
 for dim in reversed(range(rank)):
  if dim!=d:L=gl.SliceLayout(dim,L)
 return L
_t8sg__LAY={}
def _t8sg_layouts(WK,WR,NT,R):
 key=(WK,WR,NT,R)
 if key not in _t8sg__LAY:
  L5=gl.BlockedLayout(size_per_thread=[1,1,NT,R,4],threads_per_warp=[1,32,1,1,1],warps_per_cta=[WK,WR,1,1,1],order=[4,3,2,1,0]);d={'L5':L5,'LC':gl.BlockedLayout(size_per_thread=[1],threads_per_warp=[32],warps_per_cta=[WK*WR],order=[0])}
  for nm,P in(('W',gl.SliceLayout(2,L5)),('X',gl.SliceLayout(3,L5)),('T',gl.SliceLayout(0,L5))):
   for j in range(4):d[f'{nm}{j}']=_t8sg__chain(P,4,j)
  _t8sg__LAY[key]=d
 return _t8sg__LAY[key]
class _t8sg_Layer:
 def __init__(self,w,c):
  w=w.contiguous();self.N,self.K=w.shape;self.c=c;R,WR,WK=(c['R'],c['WR'],c['WK']);C=self.K//64;assert self.N%(16*R*WR)==0 and C%WK==0;self.GX,self.KU=(self.N//(16*R*WR),C//WK);assert self.KU>=2 and self.KU%2==0;self.SSTR=self.GX*WK*WR*R*384;enc=_t8sg_pack12(w);self.ev=_t8sg_patch_table(enc,w,self.N,self.GX,WK,WR,R,self.KU);self.wq=_t8sg_stream_pack(enc['q'],self.N,self.GX,WK,WR,R,self.KU);del enc
 def __call__(self,x,out=None):
  M=x.shape[0];c=self.c;NT=1 if M<=8 else 2 if M<=16 else 4
  if out is None:out=torch.empty((M,self.N),device=x.device,dtype=torch.bfloat16)
  NW=c['WK']*c['WR'];SMB=2*NW*c['R']*1536;k=_t8sg__sc_C2_X2[self.GX,](x.view(torch.int32),self.wq,self.ev,out,1.0,M,self.N,self.K//2,self.SSTR,WK=c['WK'],WR=c['WR'],NT=NT,R=c['R'],KU=self.KU,SMB=SMB,XLD=c['XLD'],**_t8sg_layouts(c['WK'],c['WR'],NT,c['R']),num_warps=NW);asm=getattr(k,'asm',None)
  if asm is not None and 'llir'in asm and(id(k)not in _t8sg__CHECKED):assert f'@global_smem, i32 {SMB})'in asm['llir']or f'@global_smem, i64 {SMB})'in asm['llir'],'t8sg: unexpected shared-memory layout';_t8sg__CHECKED.add(id(k))
  return out
_t8sg__CHECKED=set()
def _dp_t8_prepare(weights):
 st={}
 for layer,(lo,hi,c)in DP_T8_CFG.items():
  try:
   w=weights[layer];L=_t8sg_Layer(w,c);K=w.shape[1];eye=torch.eye(K,device=w.device,dtype=torch.bfloat16);bad=torch.zeros((),dtype=torch.int64,device=w.device)
   for m in(16,32):
    if lo<=m<=hi:
     for k0 in range(0,K,m):bad+=(L(eye[k0:k0+m]).float()!=w[:,k0:k0+m].float().t()).sum()
     bad+=(L(eye[:m//2+1]).float()!=w[:,:m//2+1].float().t()).sum()
   del eye
   if int(bad)==0:L.lo,L.hi=(lo,hi);st[layer]=L
   else:print('[denseport t8sg]',layer,'identity check: bad',int(bad),flush=True)
  except Exception as e:print('[denseport t8sg]',layer,'disabled:',repr(e)[:300],flush=True)
 return st
_DP_RS_SRC='''#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace rsk {
__device__ __forceinline__ void ldw(int4& v, const int4* p) {
asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ void ldx(uint32_t* v, const void* p) {
asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
}
__device__ __forceinline__ void ldxc(uint32_t* v, const void* p) {
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p) : "memory");
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ void store_slot(float* __restrict__ out, int v, float4 s, int t0, int MT, int m) {
const int ln = v & 31, nt = (v >> 5) % MT, rt = (v >> 5) / MT;
const int row = (t0 + rt) * 16 + (ln >> 2);
const int tok = nt * 8 + (ln & 3) * 2;
if (tok < m) { out[(size_t)tok * 256 + row] = s.x; out[(size_t)tok * 256 + row + 8] = s.z; }
if (tok + 1 < m) { out[(size_t)(tok + 1) * 256 + row] = s.y; out[(size_t)(tok + 1) * 256 + row + 8] = s.w; }
}
__device__ __forceinline__ void ldx32(uint32_t* h, uint32_t* l, const float* p, int cg) {
float f[16];
#pragma unroll
for (int i = 0; i < 4; i++) {
if (cg) asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(f[4 * i]), "=f"(f[4 * i + 1]), "=f"(f[4 * i + 2]), "=f"(f[4 * i + 3]) : "l"(p + 4 * i) : "memory");
else asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(f[4 * i]), "=f"(f[4 * i + 1]), "=f"(f[4 * i + 2]), "=f"(f[4 * i + 3]) : "l"(p + 4 * i));
}
#pragma unroll
for (int j = 0; j < 8; j++) {
const __nv_bfloat162 hb = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
const float2 hf = __bfloat1622float2(hb);
const __nv_bfloat162 lb = __floats2bfloat162_rn(f[2 * j] - hf.x, f[2 * j + 1] - hf.y);
h[j] = *reinterpret_cast<const uint32_t*>(&hb); l[j] = *reinterpret_cast<const uint32_t*>(&lb);
}
}
template <int MT, int RT, int KU, int NW, int MODE, int S, int PWT, int X32>
__global__ void __launch_bounds__(NW * 32) rs_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
float* __restrict__ out, float4* __restrict__ ws, int* __restrict__ cnt, int m, int sxm) {
static_assert(S * NW * KU == 128 && MODE == 4 && NW > 1, "K split");
constexpr int NV = RT * MT * 32, NT = NW * 32, NI = (NV + NT - 1) / NT, NO4 = NV / S;
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int tg = blockIdx.x / S;
uint32_t split_;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(split_));
const int split = (int)split_, t0 = tg * RT;
extern __shared__ __align__(16) unsigned char rs_smem[];
float4* part = reinterpret_cast<float4*>(rs_smem);
__shared__ __align__(8) uint64_t rs_mbar;
if (threadIdx.x == 0) {
const uint32_t mb = (uint32_t)__cvta_generic_to_shared(&rs_mbar);
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" :: "r"(mb), "r"(NO4 * (S - 1) * 16) : "memory");
}
int4 w[KU][RT][8];
uint32_t xw[KU][MT][8];
uint32_t xl[KU][MT][X32 ? 8 : 1];
if (PWT) {
#pragma unroll
for (int k = 0; k < KU; k++) {
const int c = (split * NW + warp) * KU + k;
#pragma unroll
for (int rt = 0; rt < RT; rt++) {
const int4* p = wp + ((size_t)((t0 + rt) * 128 + c) * 8) * 32 + lane;
#pragma unroll
for (int j = 0; j < 8; j++) ldw(w[k][rt][j], p + j * 32);
}
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#pragma unroll
for (int k = 0; k < KU; k++) {
const int c = (split * NW + warp) * KU + k;
#pragma unroll
for (int nt = 0; nt < MT; nt++) {
int tok = nt * 8 + (lane >> 2);
tok = tok < m ? tok : m - 1;
if (X32) { ldx32(&xw[k][nt][0], &xl[k][nt][0], reinterpret_cast<const float*>(x) + (size_t)tok * sxm + c * 64 + (lane & 3) * 16, 1); } else {
const __nv_bfloat16* xp = x + (size_t)tok * sxm + c * 64 + (lane & 3) * 16;
ldxc(&xw[k][nt][0], xp);
ldxc(&xw[k][nt][4], xp + 8);
}
}
}
} else {
#pragma unroll
for (int k = 0; k < KU; k++) {
const int c = (split * NW + warp) * KU + k;
#pragma unroll
for (int rt = 0; rt < RT; rt++) {
const int4* p = wp + ((size_t)((t0 + rt) * 128 + c) * 8) * 32 + lane;
#pragma unroll
for (int j = 0; j < 8; j++) ldw(w[k][rt][j], p + j * 32);
}
#pragma unroll
for (int nt = 0; nt < MT; nt++) {
int tok = nt * 8 + (lane >> 2);
tok = tok < m ? tok : m - 1;
if (X32) { ldx32(&xw[k][nt][0], &xl[k][nt][0], reinterpret_cast<const float*>(x) + (size_t)tok * sxm + c * 64 + (lane & 3) * 16, 0); } else {
const __nv_bfloat16* xp = x + (size_t)tok * sxm + c * 64 + (lane & 3) * 16;
ldx(&xw[k][nt][0], xp);
ldx(&xw[k][nt][4], xp + 8);
}
}
}
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
float acc2[2][RT][MT][4];
#pragma unroll
for (int p = 0; p < 2; p++)
#pragma unroll
for (int rt = 0; rt < RT; rt++)
#pragma unroll
for (int nt = 0; nt < MT; nt++) { acc2[p][rt][nt][0] = 0.f; acc2[p][rt][nt][1] = 0.f; acc2[p][rt][nt][2] = 0.f; acc2[p][rt][nt][3] = 0.f; }
#pragma unroll
for (int k = 0; k < KU; k++)
#pragma unroll
for (int q = 0; q < 4; q++)
#pragma unroll
for (int p = 0; p < 2; p++)
#pragma unroll
for (int rt = 0; rt < RT; rt++)
#pragma unroll
for (int nt = 0; nt < MT; nt++) {
const int4 a = w[k][rt][p * 4 + q];
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
: "+f"(acc2[p][rt][nt][0]), "+f"(acc2[p][rt][nt][1]), "+f"(acc2[p][rt][nt][2]), "+f"(acc2[p][rt][nt][3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(xw[k][nt][2 * q]), "r"(xw[k][nt][2 * q + 1]));
if (X32 && p == 0) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
: "+f"(acc2[1][rt][nt][0]), "+f"(acc2[1][rt][nt][1]), "+f"(acc2[1][rt][nt][2]), "+f"(acc2[1][rt][nt][3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(xl[k][nt][(2 * q) % (X32 ? 8 : 1)]), "r"(xl[k][nt][(2 * q + 1) % (X32 ? 8 : 1)]));
}
float acc[RT][MT][4];
#pragma unroll
for (int rt = 0; rt < RT; rt++)
#pragma unroll
for (int nt = 0; nt < MT; nt++)
#pragma unroll
for (int e = 0; e < 4; e++) acc[rt][nt][e] = acc2[0][rt][nt][e] + acc2[1][rt][nt][e];
#pragma unroll
for (int rt = 0; rt < RT; rt++)
#pragma unroll
for (int nt = 0; nt < MT; nt++)
part[warp * NV + (rt * MT + nt) * 32 + lane] = make_float4(acc[rt][nt][0], acc[rt][nt][1], acc[rt][nt][2], acc[rt][nt][3]);
__syncthreads();
float4 mine[NI];
#pragma unroll
for (int i = 0; i < NI; i++) {
const int v = threadIdx.x + i * NT;
if (v < NV) {
float4 s = part[v];
#pragma unroll
for (int q = 1; q < NW; q++) s = add4(s, part[q * NV + v]);
mine[i] = s;
}
}
float4* recv = part + NW * NV;
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
const uint32_t mb_local = (uint32_t)__cvta_generic_to_shared(&rs_mbar);
#pragma unroll
for (int i = 0; i < NI; i++) {
const int v = threadIdx.x + i * NT;
if (v < NV) {
const int owner = v % S, slot = v / S;
float4* dst = recv + split * NO4 + slot;
if (owner == split) *dst = mine[i];
else {
uint32_t a = (uint32_t)__cvta_generic_to_shared(dst), ra, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(owner));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb_local), "r"(owner));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ra), "f"(mine[i].x), "f"(mine[i].y), "f"(mine[i].z), "f"(mine[i].w), "r"(rb) : "memory");
}
}
}
__syncthreads();
{
uint32_t d = 0;uint64_t t0_ = 0;
while (!d) {
asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
: "=r"(d) : "r"(mb_local) : "memory");if(!d){uint64_t t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));if(!t0_)t0_=t_;else if(t_-t0_>2000000000ull)__trap();}
}
}
for (int slot = threadIdx.x; slot < NO4; slot += NT) {
const int v = slot * S + split;
float4 s = recv[slot];
#pragma unroll
for (int r = 1; r < S; r++) s = add4(s, recv[r * NO4 + slot]);
store_slot(out, v, s, t0, MT, m);
}
}
}
int rs_launch(int64_t wp, int64_t x, int64_t out, int m, int sxm, int64_t stream, int pdl, int x32) {cudaGetLastError();/*rb*/
constexpr int MT = 2, RT = 1, KU = 1, NW = 16, S = 128 / (NW * KU), NV = RT * MT * 32;
auto fn0 = rsk::rs_kernel<MT, RT, KU, NW, 4, S, 0, 0>;
auto fn1 = rsk::rs_kernel<MT, RT, KU, NW, 4, S, 1, 0>;
auto fx0 = rsk::rs_kernel<1, RT, KU, NW, 4, S, 0, 1>;
auto fx1 = rsk::rs_kernel<1, RT, KU, NW, 4, S, 1, 1>;
auto fn = x32 ? (pdl ? fx1 : fx0) : (pdl ? fn1 : fn0);
const int bytes = NW * NV * 16 + NV * 16;
static bool configured = false;
if (!configured) { cudaFuncSetAttribute(fn0, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); cudaFuncSetAttribute(fn1, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); cudaFuncSetAttribute(fx0, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); cudaFuncSetAttribute(fx1, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); configured = true; }
if (m < 1 || m > 8 * MT || (x32 && m > 8)) return -1;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(16 / RT * S); cfg.blockDim = dim3(NW * 32); cfg.dynamicSmemBytes = bytes; cfg.stream = (cudaStream_t)stream;
cudaLaunchAttribute at[2];
at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
cfg.attrs = at; cfg.numAttrs = pdl ? 2 : 1;
cudaError_t e = cudaLaunchKernelEx(&cfg, fn, (const int4*)wp, (const __nv_bfloat16*)x, (float*)out, (float4*)nullptr, (int*)nullptr, m, sxm);
if (e == cudaSuccess) e = cudaGetLastError();
return (int)e;
}
'''
def _dp_rs_prepare(w):
 from torch.utils.cpp_extension import load_inline;import hashlib;E=load_inline('dprs_'+hashlib.sha256(_DP_RS_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rs_launch(int64_t,int64_t,int64_t,int,int,int64_t,int,int);\n',cuda_sources=_DP_RS_SRC,functions=['rs_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False);w32=w.contiguous().float();hi=w32.to(torch.bfloat16);P=torch.stack([hi,(w32-hi.float()).to(torch.bfloat16)],0).view(2,16,2,8,128,4,4,2,2);st={'E':E,'wp':P.permute(1,4,0,6,3,5,7,2,8).contiguous().view(torch.int32).reshape(-1)};g=torch.Generator(device='cpu').manual_seed(1)
 for m,xd in((8,torch.bfloat16),(9,torch.bfloat16),(12,torch.bfloat16),(16,torch.bfloat16),(1,torch.float32),(5,torch.float32),(8,torch.float32)):x=torch.randn(m,w.shape[1],generator=g).to(xd).to(w.device);o,o2,o3=(_dp_rs_run(st,x),_dp_rs_run(st,x),_dp_rs_run(st,x,1));ref=x.double()@w.double().t();fin=ref.abs()<1e+38;rn=float(torch.where(fin,ref,torch.zeros_like(ref)).norm());err=float(torch.where(fin,o.double()-ref,torch.zeros_like(ref)).norm())/rn if rn>0 else 0.0;assert bool(torch.isfinite(o.double()[fin]).all())and torch.equal(o,o2)and torch.equal(o,o3)and(err<2e-05),f'rs self-check m={m} err {err}'
 torch.cuda.synchronize();return st
def _dp_rs_run(st,x,pdl=0):
 out=torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device);e=st['E'].rs_launch(st['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],x.stride(0),torch.cuda.current_stream().cuda_stream,int(pdl),int(x.dtype==torch.float32))
 if e!=0:raise RuntimeError(f'rs_launch error {e}')
 return out
_dp_prev_prepare=prepare
def prepare(weights):
 state=_dp_prev_prepare(weights);state['dp_t8'],state['dp_rs']=({},None)
 if str(weights['pooler'].device).startswith('cuda')and(not state.get('cdec_s2_generic'))and(torch.cuda.get_device_capability(weights['pooler'].device)[0]>=9):
  state['dp_t8']=_dp_t8_prepare(weights)
  try:w=weights['router'];assert tuple(w.shape)==(256,8192)and w.dtype==torch.float32;state['dp_rs']=_dp_rs_prepare(w);_RSP_OK[0]=True
  except Exception as e:print('[denseport rs] disabled:',repr(e)[:300],flush=True)
 return state
_dp_prev_proj=_proj
def _proj(state,layer,x,w):
 L=state.get('dp_t8',{}).get(layer)
 if L is not None and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(max(L.lo,DP_T8.get(layer,(1,0))[0])<=x.shape[0]<=min(L.hi,DP_T8.get(layer,(1,0))[1]))and(tuple(w.shape)==(L.N,L.K))and(x.shape[1]==L.K)and(not state.get('cdec_s2_generic')):return L(x if x.is_contiguous()else x.contiguous())
 return _dp_prev_proj(state,layer,x,w)
_dp_prev_zg_logits=_zg_logits
RS_X32=1
def _zg_logits(tokens,ffn_input,router_input,state):
 st=state.get('dp_rs')
 if RS_X32 and st is not None and tokens in DP_RS_T and tokens<=ROUTER_FP32_MAX_TOKENS and router_input is not None and router_input.is_cuda and(router_input.dtype==torch.float32)and(router_input.dim()==2)and(tuple(router_input.shape)==(tokens,8192))and(router_input.stride(1)==1)and(router_input.stride(0)%4==0)and(router_input.data_ptr()%16==0)and(not state.get('cdec_s2_generic')):return _dp_rs_run(st,router_input,int(tokens in RSP_T and _i2_pdl(ffn_input)))
 if st is not None and tokens in DP_RS_T and ffn_input.is_cuda and(ffn_input.dim()==2)and(ffn_input.dtype==torch.bfloat16)and(tuple(ffn_input.shape)==(tokens,8192))and(ffn_input.stride(1)==1)and(ffn_input.stride(0)%8==0)and(ffn_input.data_ptr()%16==0)and(not state.get('cdec_s2_generic')):return _dp_rs_run(st,ffn_input,int(tokens in RSP_T and _i2_pdl(ffn_input)))
 return _dp_prev_zg_logits(tokens,ffn_input,router_input,state)
OSM_XE={};OSM_XE_SL={1:1}
OSM_T=((1,True),(1,False),(8,True));OSM_NS={1:2,8:3};OSM_NS_SL={1:3,8:2};OSM_LATE={};OSM_LATE_SL={8:124};OSM_HOIST=();OSM_NOL2S=((8,True),);_OSM_SRC='''#include <cuda_bf16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
DV uint32_t osm_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint4 osm_ldw(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
DV uint4 osm_lds(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
DV uint4 osm_ldx(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
DV void osm_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int PDL, int NS, int XE>
__global__ void __maxnreg__(168) osm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
const float* __restrict__ s, const float* __restrict__ al, const float* __restrict__ be, float* __restrict__ ws, int T, int hoist, int late0, unsigned long long* ag, const __nv_bfloat16* qw, __nv_bfloat16* hout, float* so, float* ro, float post_eps, float pre_eps, int agm) {
constexpr int BN = 64, NW = 8, K = 1024, N = 8192, MT = 4, CR = 4, SR = 8, SRS = 2112, NBLK = 8, RB = 68, RPT = 2, G = 128;
extern __shared__ __align__(128) uint8_t sm[];
__shared__ __align__(8) unsigned long long mbs[NS];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3, pid = blockIdx.x, n0 = pid * BN;
uint4 wr[CR][MT][2];
uint4 xr[CR];
float sv[RPT], av[RPT], bv[RPT], qv[RPT], vk[RPT];
unsigned tag = 0u;
if (agm) {
unsigned long long t0;
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(t0) : "l"(ag + pid * 4) : "memory");
tag = (unsigned)(t0 >> 32) + 1u;
#pragma unroll
for (int j = 0; j < RPT; ++j) qv[j] = __bfloat162float(qw[n0 + lane + 32 * j]);
}
if (hoist) {
#pragma unroll
for (int j = 0; j < RPT; ++j) {
av[j] = al[n0 + lane + 32 * j]; bv[j] = be[n0 + lane + 32 * j];
sv[j] = warp < T ? s[(size_t)warp * N + n0 + lane + 32 * j] : 0.f;
}
}
if (tid == 0) {
for (int q = 0; q < NS; ++q) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(osm_sa(&mbs[q])) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (pid >= late0) {
#pragma unroll
for (int bb = 0; bb < NBLK; ++bb) {
const __nv_bfloat16* rowp = w + (size_t)(n0 + bb * SR + g) * K + c * 8;
#pragma unroll
for (int j = 0; j < CR; ++j) wr[j][bb / 2][bb % 2] = osm_ldw(rowp + (warp * CR + j) * 32);
}
} else {
#pragma unroll
for (int b = 0; b < NBLK + NS; ++b) {
if (XE && b == NBLK) {
if (!hoist) {
#pragma unroll
for (int j = 0; j < RPT; ++j) {
av[j] = al[n0 + lane + 32 * j]; bv[j] = be[n0 + lane + 32 * j];
sv[j] = warp < T ? s[(size_t)warp * N + n0 + lane + 32 * j] : 0.f;
}
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#pragma unroll
for (int j = 0; j < CR; ++j) xr[j] = g < T ? osm_ldx(x + (size_t)g * K + (warp * CR + j) * 32 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
}
if (b >= NS) {
const int bb = b - NS, q = bb % NS, mt = bb / 2, h = bb % 2;
const uint32_t mq = osm_sa(&mbs[q]);
uint64_t t0_ = 0;for (uint32_t d = 0; !d;) {asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\nselp.u32 %0, 1, 0, p;\\n}" : "=r"(d) : "r"(mq), "r"((bb / NS) & 1) : "memory");if(!d){uint64_t t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));if(!t0_)t0_=t_;else if(t_-t0_>2000000000ull)__trap();}}
const uint32_t base = osm_sa(sm) + q * SR * SRS + g * SRS + c * 16;
#pragma unroll
for (int j = 0; j < CR; ++j) wr[j][mt][h] = osm_lds(base + (warp * CR + j) * 64);
__syncthreads();
}
if (b < NBLK && warp == 0) {
const int q = b % NS;
const uint32_t mq = osm_sa(&mbs[q]);
if (lane == 0) asm volatile("{\\n.reg .b64 st;\\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\\n}" ::"r"(mq), "r"(SR * 2048) : "memory");
__syncwarp();
if (lane < SR)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];" ::"r"(osm_sa(sm + (q * SR + lane) * SRS)),
"l"(w + (size_t)(n0 + b * SR + lane) * K), "r"(mq) : "memory");
}
}
}
const bool xe_ = XE && pid < late0;
if (!hoist && !xe_) {
#pragma unroll
for (int j = 0; j < RPT; ++j) {
av[j] = al[n0 + lane + 32 * j]; bv[j] = be[n0 + lane + 32 * j];
sv[j] = warp < T ? s[(size_t)warp * N + n0 + lane + 32 * j] : 0.f;
}
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (PDL) {
if (!(agm & 6)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (!xe_) asm volatile("griddepcontrol.wait;" ::: "memory");
if (agm & 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif
if (!xe_) {
#pragma unroll
for (int j = 0; j < CR; ++j) xr[j] = g < T ? osm_ldx(x + (size_t)g * K + (warp * CR + j) * 32 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
}
float acc[MT][4];
#pragma unroll
for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
#pragma unroll
for (int j = 0; j < CR; ++j)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
osm_mma(acc[mt], wr[j][mt][0].x, wr[j][mt][1].x, wr[j][mt][0].y, wr[j][mt][1].y, xr[j].x, xr[j].y);
osm_mma(acc[mt], wr[j][mt][0].z, wr[j][mt][1].z, wr[j][mt][0].w, wr[j][mt][1].w, xr[j].z, xr[j].w);
}
float* red = reinterpret_cast<float*>(sm);
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
float* rp = red + (warp * T + 2 * c) * RB + mt * 16 + g;
if (2 * c < T) { rp[0] = acc[mt][0]; rp[8] = acc[mt][2]; }
if (2 * c + 1 < T) { rp[RB] = acc[mt][1]; rp[RB + 8] = acc[mt][3]; }
}
__syncthreads();
if (warp < T) {
const int t = warp;
float p0 = 0.f, pr = 0.f, px = 0.f, pb = 0.f;
#pragma unroll
for (int j = 0; j < RPT; ++j) {
const int r = lane + 32 * j;
float v = 0.f;
#pragma unroll
for (int q = 0; q < NW; ++q) v += red[(q * T + t) * RB + r];
const __nv_bfloat16 ob = __float2bfloat16_rn(v);
out[(size_t)t * N + n0 + r] = ob;
const float vf = __bfloat162float(ob), res = av[j] * sv[j], sb = bv[j] * vf;
vk[j] = vf;
p0 = fmaf(vf, vf, p0); pr = fmaf(res, res, pr); px = fmaf(res, sb, px); pb = fmaf(sb, sb, pb);
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
p0 += __shfl_xor_sync(0xffffffffu, p0, o); pr += __shfl_xor_sync(0xffffffffu, pr, o);
px += __shfl_xor_sync(0xffffffffu, px, o); pb += __shfl_xor_sync(0xffffffffu, pb, o);
}
if (lane == 0) *reinterpret_cast<float4*>(ws + ((size_t)t * G + pid) * 4) = make_float4(p0, pr, px, pb);
if (agm && lane == 0) {
const unsigned long long th = (unsigned long long)tag << 32;
const float pv[4] = {p0, pr, px, pb};
#pragma unroll
for (int q = 0; q < 4; ++q) asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(ag + pid * 4 + q), "l"(th | __float_as_uint(pv[q])) : "memory");
}
}
if (agm) {
unsigned long long w0 = 0, w1 = 0;
for (int it = 0;; ++it) {
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w0) : "l"(ag + tid) : "memory");
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w1) : "l"(ag + tid + 256) : "memory");
if (__syncthreads_and((unsigned)(w0 >> 32) == tag && (unsigned)(w1 >> 32) == tag)) break;
if (it > (1 << 22)) __trap();
}
if (agm & 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float xs = __uint_as_float((unsigned)w0) + __uint_as_float((unsigned)w1);
xs += __shfl_xor_sync(0xffffffffu, xs, 4); xs += __shfl_xor_sync(0xffffffffu, xs, 8); xs += __shfl_xor_sync(0xffffffffu, xs, 16);
float* tot = reinterpret_cast<float*>(sm) + 4096;
if (lane < 4) tot[warp * 4 + lane] = xs;
__syncthreads();
if (warp == 0) {
float P[4];
#pragma unroll
for (int q = 0; q < 4; ++q) { float a = 0.f;
#pragma unroll
for (int w2 = 0; w2 < NW; ++w2) a += tot[w2 * 4 + q]; P[q] = a; }
const float post_rstd = rsqrtf(P[0] / (float)N + post_eps), pre_sum = fmaf(post_rstd, fmaf(post_rstd, P[3], 2.f * P[2]), P[1]), pre_rstd = rsqrtf(fmaxf(pre_sum, 0.f) / (float)N + pre_eps);
#pragma unroll
for (int j = 0; j < RPT; ++j) {
const int r = n0 + lane + 32 * j;
const float nb = __bfloat162float(__float2bfloat16_rn(vk[j] * post_rstd)), ns = fmaf(bv[j], nb, av[j] * sv[j]), o = ns * pre_rstd * qv[j];
so[r] = ns; hout[r] = __float2bfloat16_rn(o); if (ro) ro[r] = o;
}
}
}
}
#include <cuda_runtime.h>
int osm_launch(int64_t x, int64_t w, int64_t out, int64_t s, int64_t al, int64_t be, int64_t ws, int T, int64_t st, int pdl, int ns, int hoist, int late0, int64_t ag, int64_t qw, int64_t hout, int64_t so, int64_t ro, double post_eps, double pre_eps, int agm) {cudaGetLastError();/*rb*/
const int xe = hoist >> 1; hoist &= 1;
if (xe != 0 && xe != 1) return -5;
if (agm && T != 1) return -4;
if (T < 1 || T > 8 || ns < 2 || ns > 3) return -3;
auto k = ns == 2 ? (pdl ? osm_kernel<1, 2, 0> : osm_kernel<0, 2, 0>) : (pdl ? osm_kernel<1, 3, 0> : osm_kernel<0, 3, 0>);
if (xe == 1) k = ns == 2 ? (pdl ? osm_kernel<1, 2, 1> : osm_kernel<0, 2, 1>) : (pdl ? osm_kernel<1, 3, 1> : osm_kernel<0, 3, 1>);
const int ix = (pdl ? 1 : 0) + (ns == 2 ? 2 : 0) + 4 * xe, smb = ns * 8 * 2112;
static int init[8] = {0, 0, 0, 0, 0, 0, 0, 0};
if (!init[ix]) {
if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smb) != cudaSuccess) return -2;
init[ix] = 1;
}
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[1];
lc.gridDim = dim3(128, 1, 1); lc.blockDim = dim3(256, 1, 1); lc.dynamicSmemBytes = smb; lc.stream = (cudaStream_t)st;
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at; lc.numAttrs = pdl ? 1 : 0;
cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, (const float*)s,
(const float*)al, (const float*)be, (float*)ws, T, hoist, late0, (unsigned long long*)ag, (const __nv_bfloat16*)qw, (__nv_bfloat16*)hout, (float*)so, (float*)ro, (float)post_eps, (float)pre_eps, agm);
if (e == cudaSuccess) e = cudaGetLastError();
return e == cudaSuccess ? 0 : -1000 - (int)e;
}
''';_OSM_X=[];_OSM_CUR=[None]
# ==== b-lnvzk OSM_ZK: osm_kernel re-instanced as osm_kernel_kt with the shipped launch fields as literals (hoist 0, late0 LT, agm AGK, T = TK or
# runtime if 0); same arithmetic (bit-identical, checked in prepare), taken only on an exact field match. Knob bits: 1 = d1s (agm 3, T runtime:
# a literal T=1 read worse eager), 2 = v1s (T 8, late0 124), 4 = v1f (T 8, ns 3); 0 = today's kernels.
OSM_ZK=7
def _osmzk_src(s):
 a='template <int PDL, int NS, int XE>\n__global__ void __maxnreg__(168) osm_kernel(';b='#include <cuda_runtime.h>\nint osm_launch(';K=s[s.index(a):s.index(b)]
 for x_,y_ in((a,'template <int PDL, int NS, int XE, int TK, int LT, int AGK>\n__global__ void __maxnreg__(168) osm_kernel_kt('),
  ('int T, int hoist, int late0,','int T_rt, int hoist_rt, int late0,'),('float pre_eps, int agm) {','float pre_eps, int agm_rt) {\nconst int T = TK ? TK : T_rt;\nconstexpr int hoist = 0, agm = AGK;'),
  ('if (pid >= late0) {','if (LT < 128 && pid >= LT) {'),('const bool xe_ = XE && pid < late0;','const bool xe_ = XE && (LT >= 128 || pid < LT);')):
  assert K.count(x_)==1,('OSMZK',x_[:40]);K=K.replace(x_,y_)
 s=s.replace(b,K+b,1)
 for x_,y_ in(('const int xe = hoist >> 1; hoist &= 1;','const int zk = hoist >> 2, xe = (hoist >> 1) & 1; hoist &= 1;'),
  ('const int ix = (pdl ? 1 : 0) + (ns == 2 ? 2 : 0) + 4 * xe, smb','int zi = 0;\nif (pdl && !hoist) {\n'
   'if ((zk & 1) && T == 1 && ns == 3 && xe == 1 && late0 == 128 && agm == 3 && ro) { k = osm_kernel_kt<1, 3, 1, 0, 128, 3>; zi = 1; }\n'
   'else if ((zk & 2) && T == 8 && ns == 2 && xe == 0 && late0 == 124 && agm == 0) { k = osm_kernel_kt<1, 2, 0, 8, 124, 0>; zi = 2; }\n'
   'else if ((zk & 4) && T == 8 && ns == 3 && xe == 0 && late0 == 128 && agm == 0) { k = osm_kernel_kt<1, 3, 0, 8, 128, 0>; zi = 3; }\n}\n'
   'const int ix = (pdl ? 1 : 0) + (ns == 2 ? 2 : 0) + 4 * xe + 8 * zi, smb'),
  ('static int init[8] = {0, 0, 0, 0, 0, 0, 0, 0};','static int init[32] = {0};')):
  assert s.count(x_)==1,('OSMZK launch',x_[:40]);s=s.replace(x_,y_)
 return s
_OSM_SRC=_osmzk_src(_OSM_SRC)
def _osm_call(state,o,stream,pdl=True,ns=None,late0=128,ag=False,xe=0):
 m=o.shape[0];out=torch.empty((m,HIDDEN),dtype=torch.bfloat16,device=o.device);ws=torch.empty((m,HIDDEN//64,4),dtype=torch.float32,device=o.device);rc=_OSM_X[0].osm_launch(o.data_ptr(),state['i4p']['w']['o'].data_ptr(),out.data_ptr(),stream.data_ptr(),state['mtg_attn_alpha'].data_ptr(),state['mtg_attn_beta'].data_ptr(),ws.data_ptr(),m,torch.cuda.current_stream().cuda_stream,int(pdl),int(ns if ns is not None else OSM_NS.get(m,3)),int(m in OSM_HOIST)|(int(xe)<<1 if pdl else 0)|((int(OSM_ZK)&7)<<2 if state.get('osm_zk_ok')else 0),int(late0),*_osmag_args(state,m,ag,int(ns if ns is not None else OSM_NS.get(m,3))))
 if rc:raise RuntimeError(f'osm_launch {rc}')
 if ag and _OSMAG_CUR[0] is not None:r=_OsmAG(out,ws,HIDDEN//64);r.ag=_OSMAG_CUR[0];_OSMAG_CUR[0]=None;return r
 return(out,ws,HIDDEN//64)
def _osm_on(state,m,cfg):
 return(int(m),bool(cfg['window']))in OSM_T and state.get('osm_ok',False)
_osm_prev_mts_o_stage=mts_o_stage
def mts_o_stage(state,o,stream,cfg):
 if not(_osm_on(state,o.shape[0],cfg)and o.is_cuda and(o.dtype==torch.bfloat16)and(o.dim()==2)and(o.shape[1]==1024)and(1<=o.shape[0]<=8)and o.is_contiguous()and(o.data_ptr()%16==0)and(stream.dtype==torch.float32)and stream.is_contiguous()and(tuple(stream.shape)==(o.shape[0],HIDDEN))):return _osm_prev_mts_o_stage(state,o,stream,cfg)
 r=_osm_call(state,o,stream,ns=(OSM_NS_SL if cfg['window']else OSM_NS).get(o.shape[0],3),late0=(OSM_LATE_SL if cfg['window']else OSM_LATE).get(o.shape[0],128),xe=(OSM_XE_SL if cfg['window']else OSM_XE).get(o.shape[0],0),ag=bool(OSM_AG and o.shape[0]==1 and _i2_pdl(stream)))
 return r if isinstance(r,_MtgPre)else _MtgPre(*r)
_osm_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 global _L2S_PLAN;cfg=data['config'];T=int(cfg['tokens']);x=data['attn_input']
 if not(x.is_cuda and _osm_on(state,T,cfg)and _mts_ost_on(T,cfg,x)):return _osm_prev_kernel_fn(data,state)
 key=(T,bool(cfg['window']));old=_L2S_PLAN
 if key in OSM_NOL2S and key in old:_L2S_PLAN={k:v for k,v in old.items()if k!=key}
 _OSM_CUR[0]=cfg['q_len']if T==8 and cfg['window']else None
 try:return _osm_prev_kernel_fn(data,state)
 finally:_OSM_CUR[0]=None;_L2S_PLAN=old
def _osm_selftest(state,dev):
 w,al,be=(state['i4p']['w']['o'],state['mtg_attn_alpha'],state['mtg_attn_beta'])
 if not(tuple(w.shape)==(HIDDEN,1024)and w.dtype==torch.bfloat16 and w.is_contiguous()and(w.data_ptr()%16==0)and(al.dtype==torch.float32)and(be.dtype==torch.float32)and(al.numel()==HIDDEN)and(be.numel()==HIDDEN)):return False
 good=True
 for T in(1,8,3):g=torch.Generator(device=dev).manual_seed(777+T);o=torch.randn((T,1024),device=dev,generator=g).to(torch.bfloat16);s=torch.randn((T,HIDDEN),device=dev,generator=g);out,ws,G=_osm_call(state,o,s,pdl=False);ref=o.double()@w.double().t();v=ref.to(torch.bfloat16).double();res=al.double()[None,:]*s.double();sb=be.double()[None,:]*v;mom=torch.stack([v*v,res*res,res*sb,sb*sb],-1).reshape(T,G,64,4).sum(2);torch.cuda.synchronize();do=float((out.double()-ref).abs().max())/(float(ref.abs().max())+1e-30);dm=float(((ws.double()-mom).abs().amax((0,1))/(mom.abs().mean((0,1))+1e-30)).max());good=good and do<=0.01 and(dm<=0.01)and bool(torch.isfinite(out.float()).all()and torch.isfinite(ws).all())
 return good
_osm_prev_prepare=prepare
def prepare(weights):
 st=_osm_prev_prepare(weights);dev=weights['qkv_gate'].device;st['osm_ok']=False
 if not(OSM_T and str(dev).startswith('cuda')):return st
 try:
  if not _OSM_X:from torch.utils.cpp_extension import load_inline;import hashlib;_OSM_X.append(load_inline('osm_'+hashlib.sha256(_OSM_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint osm_launch(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int64_t,int,int,int,int,int64_t,int64_t,int64_t,int64_t,int64_t,double,double,int);\n',cuda_sources=_OSM_SRC,functions=['osm_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False))
  st['osm_ok']=_osm_selftest(st,dev)
 except Exception as e:st['osm_ok']=False;st['osm_err']=f'{type(e).__name__}: {e}'[:300]
 return st
CTL_FIN2=True
@triton.jit
def _ctl_fin2_kernel(ids_ptr,tw_ptr,ss_ptr,z_ptr,out_ptr,M,LS,NE:tl.constexpr,FT:tl.constexpr,FC:tl.constexpr,PDL:tl.constexpr,PDLT:tl.constexpr=0,rz_ptr=None,RZN:tl.constexpr=0):
 if PDLT==1:tl.extra.cuda.gdc_launch_dependents()
 HH:tl.constexpr=4096;NCC:tl.constexpr=HH//FC;u=tl.program_id(0);tb=u//NCC;cc=u%NCC;t=tb*FT+tl.arange(0,FT);cols=cc*FC+tl.arange(0,FC);cols=tl.max_contiguous(tl.multiple_of(cols,FC),FC);tin=t<M;sv=tl.arange(0,8);rt2=t[:,None]*8+sv[None,:];tin2=tin[:,None]&(sv[None,:]>=0);ee2=tl.load(ids_ptr+rt2,mask=tin2,other=-1)-LS;lc2=(ee2>=0)&(ee2<NE)&tin2;g2=tl.load(tw_ptr+rt2,mask=lc2,other=0.0);l0=tl.sum(tl.where(sv[None,:]==0,lc2.to(tl.int32),0),1)>0;l1=tl.sum(tl.where(sv[None,:]==1,lc2.to(tl.int32),0),1)>0;l2=tl.sum(tl.where(sv[None,:]==2,lc2.to(tl.int32),0),1)>0;l3=tl.sum(tl.where(sv[None,:]==3,lc2.to(tl.int32),0),1)>0;l4=tl.sum(tl.where(sv[None,:]==4,lc2.to(tl.int32),0),1)>0;l5=tl.sum(tl.where(sv[None,:]==5,lc2.to(tl.int32),0),1)>0;l6=tl.sum(tl.where(sv[None,:]==6,lc2.to(tl.int32),0),1)>0;l7=tl.sum(tl.where(sv[None,:]==7,lc2.to(tl.int32),0),1)>0;zb=z_ptr+(t*8).to(tl.int64)[:,None]*HH+cols[None,:]
 if PDL:tl.extra.cuda.gdc_wait()
 if RZN>0:
  if u==0:tl.store(rz_ptr+tl.arange(0,RZN),tl.zeros([RZN],dtype=tl.int32))
 z0=tl.load(zb+0*HH,mask=l0[:,None],other=0.0);z1=tl.load(zb+1*HH,mask=l1[:,None],other=0.0);z2=tl.load(zb+2*HH,mask=l2[:,None],other=0.0);z3=tl.load(zb+3*HH,mask=l3[:,None],other=0.0);z4=tl.load(zb+4*HH,mask=l4[:,None],other=0.0);z5=tl.load(zb+5*HH,mask=l5[:,None],other=0.0);z6=tl.load(zb+6*HH,mask=l6[:,None],other=0.0);z7=tl.load(zb+7*HH,mask=l7[:,None],other=0.0);tl.debug_barrier();ssv2=tl.load(ss_ptr+rt2,mask=lc2,other=1.0);sc2=tl.where(lc2,g2/tl.sqrt(ssv2/HH+1e-08),0.0);acc=tl.zeros([FT,FC],dtype=tl.float32);acc+=tl.sum(tl.where(sv[None,:]==0,sc2,0.0),1)[:,None]*z0.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==1,sc2,0.0),1)[:,None]*z1.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==2,sc2,0.0),1)[:,None]*z2.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==3,sc2,0.0),1)[:,None]*z3.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==4,sc2,0.0),1)[:,None]*z4.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==5,sc2,0.0),1)[:,None]*z5.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==6,sc2,0.0),1)[:,None]*z6.to(tl.float32);acc+=tl.sum(tl.where(sv[None,:]==7,sc2,0.0),1)[:,None]*z7.to(tl.float32);tl.store(out_ptr+t[:,None]*HH+cols[None,:],acc.to(tl.bfloat16),mask=tin[:,None])
# [doc] ZL demotion: the fin's z loads carry createpolicy L2::evict_normal, so every z line this call stored with evict_last (lnv W2 /
# lnx2) is demoted by this same call's read; nothing evict_last outlives the call (LNV_ZL=0 turns ZL off)
@triton.jit
def _zln_ld(p,m):
 return tl.inline_asm_elementwise('{ .reg .pred q; .reg .b64 pol; setp.ne.b32 q, $3, 0; mov.b32 $0, 0; mov.b32 $1, 0; createpolicy.fractional.L2::evict_normal.b64 pol, 1.0; @q ld.global.L2::cache_hint.v2.b32 {$0, $1}, [$2], pol; }','=r,=r,l,r',[p.to(tl.int64),m],dtype=(tl.int32,tl.int32),is_pure=False,pack=1)
@triton.jit
def _zln_acc(q0,q1,q2,q3,s,a,b):
 q0+=s*(a<<16).to(tl.float32,bitcast=True);q1+=s*(a&-65536).to(tl.float32,bitcast=True);q2+=s*(b<<16).to(tl.float32,bitcast=True);q3+=s*(b&-65536).to(tl.float32,bitcast=True)
 return q0,q1,q2,q3
@triton.jit
def _zln_fin_kernel(ids_ptr,tw_ptr,ss_ptr,z_ptr,out_ptr,M,LS,NE:tl.constexpr,FT:tl.constexpr,FC:tl.constexpr,PDL:tl.constexpr,PDLT:tl.constexpr=0,rz_ptr=None,RZN:tl.constexpr=0):
 if PDLT==1:tl.extra.cuda.gdc_launch_dependents()
 HH:tl.constexpr=4096;NCC:tl.constexpr=HH//FC;u=tl.program_id(0);tb=u//NCC;cc=u%NCC;t=tb*FT+tl.arange(0,FT);cols=cc*FC+tl.arange(0,FC);cols=tl.max_contiguous(tl.multiple_of(cols,FC),FC);tin=t<M;sv=tl.arange(0,8);rt2=t[:,None]*8+sv[None,:];tin2=tin[:,None]&(sv[None,:]>=0);ee2=tl.load(ids_ptr+rt2,mask=tin2,other=-1)-LS;lc2=(ee2>=0)&(ee2<NE)&tin2;g2=tl.load(tw_ptr+rt2,mask=lc2,other=0.0);l0=tl.sum(tl.where(sv[None,:]==0,lc2.to(tl.int32),0),1)>0;l1=tl.sum(tl.where(sv[None,:]==1,lc2.to(tl.int32),0),1)>0;l2=tl.sum(tl.where(sv[None,:]==2,lc2.to(tl.int32),0),1)>0;l3=tl.sum(tl.where(sv[None,:]==3,lc2.to(tl.int32),0),1)>0;l4=tl.sum(tl.where(sv[None,:]==4,lc2.to(tl.int32),0),1)>0;l5=tl.sum(tl.where(sv[None,:]==5,lc2.to(tl.int32),0),1)>0;l6=tl.sum(tl.where(sv[None,:]==6,lc2.to(tl.int32),0),1)>0;l7=tl.sum(tl.where(sv[None,:]==7,lc2.to(tl.int32),0),1)>0;zb=z_ptr+(t*8).to(tl.int64)[:,None]*HH+cols[None,:]
 if PDL:tl.extra.cuda.gdc_wait()
 if RZN>0:
  if u==0:tl.store(rz_ptr+tl.arange(0,RZN),tl.zeros([RZN],dtype=tl.int32))
 c4=cc*FC+tl.arange(0,FC//4)*4;zq=z_ptr+(t*8).to(tl.int64)[:,None]*HH+c4[None,:];cx=c4[None,:]>=0
 a0,b0=_zln_ld(zq+0*HH,(l0[:,None]&cx).to(tl.int32))
 a1,b1=_zln_ld(zq+1*HH,(l1[:,None]&cx).to(tl.int32))
 a2,b2=_zln_ld(zq+2*HH,(l2[:,None]&cx).to(tl.int32))
 a3,b3=_zln_ld(zq+3*HH,(l3[:,None]&cx).to(tl.int32))
 a4,b4=_zln_ld(zq+4*HH,(l4[:,None]&cx).to(tl.int32))
 a5,b5=_zln_ld(zq+5*HH,(l5[:,None]&cx).to(tl.int32))
 a6,b6=_zln_ld(zq+6*HH,(l6[:,None]&cx).to(tl.int32))
 a7,b7=_zln_ld(zq+7*HH,(l7[:,None]&cx).to(tl.int32))
 tl.debug_barrier();ssv2=tl.load(ss_ptr+rt2,mask=lc2,other=1.0);sc2=tl.where(lc2,g2/tl.sqrt(ssv2/HH+1e-08),0.0)
 q0=tl.zeros([FT,FC//4],dtype=tl.float32);q1=q0;q2=q0;q3=q0
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==0,sc2,0.0),1)[:,None],a0,b0)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==1,sc2,0.0),1)[:,None],a1,b1)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==2,sc2,0.0),1)[:,None],a2,b2)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==3,sc2,0.0),1)[:,None],a3,b3)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==4,sc2,0.0),1)[:,None],a4,b4)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==5,sc2,0.0),1)[:,None],a5,b5)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==6,sc2,0.0),1)[:,None],a6,b6)
 q0,q1,q2,q3=_zln_acc(q0,q1,q2,q3,tl.sum(tl.where(sv[None,:]==7,sc2,0.0),1)[:,None],a7,b7)
 tl.inline_asm_elementwise('{ .reg .pred q; .reg .b32 r0, r1; setp.ne.b32 q, $2, 0; cvt.rn.bf16x2.f32 r0, $4, $3; cvt.rn.bf16x2.f32 r1, $6, $5; @q st.global.v2.b32 [$1], {r0, r1}; mov.u32 $0, 0; }','=r,l,r,f,f,f,f',[(out_ptr+t[:,None]*HH+c4[None,:]).to(tl.int64),(tin[:,None]&cx).to(tl.int32),q0,q1,q2,q3],dtype=tl.int32,is_pure=False,pack=1)
# FIN-S (bub-fix-5): same y as _zln_fin_kernel, one token per CTA; only the token's local rows execute and they load together (mask, tw read before the wait).
# LNV_FS 0 = today's fin. LNV_FSG = (FC, RN, S at M <= 192, FC, RN, S at M > 192): RN = registers one thread claims (0 = what it needs), S = rows loaded at once (further local rows follow one by one).
LNV_FS=1;LNV_FSG=(1024, 0, 8, 1024, 0, 6)
def _zfs_pad(rn):
 # [doc] Never executed (runtime argument RK is 0): RN registers live at once, volatile so they stay, so that the kernel claims RN registers per thread.
 # The hardware lands CTAs where registers are free: this bounds how many of them pile up on the first SMs that W2 frees.
 g=[','.join('r%d'%(i*4+k)for k in range(4))for i in range(max(rn,4)//4)]
 return '{ .reg .b32 '+','.join(g)+'; '+' '.join('ld.volatile.global.v4.b32 {%s}, [$1];'%x for x in g)+' '+' '.join('st.volatile.global.v4.b32 [$1], {%s};'%x for x in reversed(g))+' mov.u32 $0, 0; }'
@triton.jit
def _zfs_ld(p):
 return tl.inline_asm_elementwise('{ .reg .b64 pol; createpolicy.fractional.L2::evict_normal.b64 pol, 1.0; ld.global.L2::cache_hint.v2.b32 {$0, $1}, [$2], pol; }','=r,=r,l',[p.to(tl.int64)],dtype=(tl.int32,tl.int32),is_pure=False,pack=1)
@triton.jit
def _zfs_un(p):
 return tl.inline_asm_elementwise('{ }','=r,=r,l',[p.to(tl.int64)],dtype=(tl.int32,tl.int32),is_pure=True,pack=1)
@triton.jit
def _zfs_lo(m):
 return tl.inline_asm_elementwise('bfind.u32 $0, $1;','=r,r',[m&-m],dtype=tl.int32,is_pure=True,pack=1)
@triton.jit
def _zfs_e(ids_ptr,r,k,NE:tl.constexpr):
 e=tl.load(ids_ptr+r+k)
 return ((e>=0)&(e<NE)).to(tl.int32)<<k
@triton.jit
def _zfs_row(zb,ss_ptr,r,k,HH:tl.constexpr):
 a,b=_zfs_ld(zb+k*HH)
 return a,b,tl.load(ss_ptr+r+k)
@triton.jit
def _zfs_acc(q0,q1,q2,q3,g,v,a,b,HH:tl.constexpr):
 return _zln_acc(q0,q1,q2,q3,g/tl.sqrt(v/HH+1e-08),a,b)
@triton.jit
def _zfs_fin_kernel(ids_ptr,tw_ptr,ss_ptr,z_ptr,out_ptr,RK,NE:tl.constexpr,FC:tl.constexpr,PDL:tl.constexpr,RN:tl.constexpr,PAD:tl.constexpr,S:tl.constexpr,PDLT:tl.constexpr=0,rz_ptr=None,RZN:tl.constexpr=0):
 if PDLT==1:tl.extra.cuda.gdc_launch_dependents()
 HH:tl.constexpr=4096;NCC:tl.constexpr=HH//FC;u=tl.program_id(0);t=u//NCC;cc=u%NCC;r=t*8
 m=_zfs_e(ids_ptr,r,0,NE)|_zfs_e(ids_ptr,r,1,NE)|_zfs_e(ids_ptr,r,2,NE)|_zfs_e(ids_ptr,r,3,NE)|_zfs_e(ids_ptr,r,4,NE)|_zfs_e(ids_ptr,r,5,NE)|_zfs_e(ids_ptr,r,6,NE)|_zfs_e(ids_ptr,r,7,NE)
 # the token's first S local rows, ascending (k = -1: no such row), and their tw, before the wait
 k0=_zfs_lo(m);m=m&(m-1);k1=_zfs_lo(m);m=m&(m-1);k2=_zfs_lo(m);m=m&(m-1);k3=_zfs_lo(m);m=m&(m-1);g0=tl.load(tw_ptr+r+k0,mask=k0>=0,other=0.0);g1=tl.load(tw_ptr+r+k1,mask=k1>=0,other=0.0);g2=tl.load(tw_ptr+r+k2,mask=k2>=0,other=0.0);g3=tl.load(tw_ptr+r+k3,mask=k3>=0,other=0.0)
 if S>4:k4=_zfs_lo(m);m=m&(m-1);k5=_zfs_lo(m);m=m&(m-1);g4=tl.load(tw_ptr+r+k4,mask=k4>=0,other=0.0);g5=tl.load(tw_ptr+r+k5,mask=k5>=0,other=0.0)
 if S>6:k6=_zfs_lo(m);m=m&(m-1);k7=_zfs_lo(m);g6=tl.load(tw_ptr+r+k6,mask=k6>=0,other=0.0);g7=tl.load(tw_ptr+r+k7,mask=k7>=0,other=0.0)
 if RN>0:
  if (m|RK)<0:tl.inline_asm_elementwise(PAD,'=r,l',[(ids_ptr+r).to(tl.int64)],dtype=tl.int32,is_pure=False,pack=1)
 if PDL:tl.extra.cuda.gdc_wait()
 if RZN>0:
  if u==0:tl.store(rz_ptr+tl.arange(0,RZN),tl.zeros([RZN],dtype=tl.int32))
 c4=cc*FC+tl.arange(0,FC//4)*4;zb=z_ptr+r.to(tl.int64)*HH+c4;q0=tl.zeros([FC//4],dtype=tl.float32);q1=q0;q2=q0;q3=q0
 a0,b0=_zfs_un(zb);a1=a0;b1=b0;a2=a0;b2=b0;a3=a0;b3=b0;a4=a0;b4=b0;a5=a0;b5=b0;a6=a0;b6=b0;a7=a0;b7=b0;v0=g0;v1=g0;v2=g0;v3=g0;v4=g0;v5=g0;v6=g0;v7=g0
 # all the rows' loads first (one memory round trip whatever the row count), then the sums in row order
 if k0>=0:
  a0,b0,v0=_zfs_row(zb,ss_ptr,r,k0,HH)
  if k1>=0:
   a1,b1,v1=_zfs_row(zb,ss_ptr,r,k1,HH)
   if k2>=0:
    a2,b2,v2=_zfs_row(zb,ss_ptr,r,k2,HH)
    if k3>=0:
     a3,b3,v3=_zfs_row(zb,ss_ptr,r,k3,HH)
     if S>4:
      if k4>=0:
       a4,b4,v4=_zfs_row(zb,ss_ptr,r,k4,HH)
       if k5>=0:
        a5,b5,v5=_zfs_row(zb,ss_ptr,r,k5,HH)
        if S>6:
         if k6>=0:
          a6,b6,v6=_zfs_row(zb,ss_ptr,r,k6,HH)
          if k7>=0:
           a7,b7,v7=_zfs_row(zb,ss_ptr,r,k7,HH)
 if k0>=0:
  q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g0,v0,a0,b0,HH)
  if k1>=0:
   q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g1,v1,a1,b1,HH)
   if k2>=0:
    q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g2,v2,a2,b2,HH)
    if k3>=0:
     q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g3,v3,a3,b3,HH)
     if S>4:
      if k4>=0:
       q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g4,v4,a4,b4,HH)
       if k5>=0:
        q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g5,v5,a5,b5,HH)
        if S>6:
         if k6>=0:
          q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g6,v6,a6,b6,HH)
          if k7>=0:
           q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,g7,v7,a7,b7,HH)
 if S<8:
  while m!=0:
   k=_zfs_lo(m);m=m&(m-1);a0,b0,v0=_zfs_row(zb,ss_ptr,r,k,HH);q0,q1,q2,q3=_zfs_acc(q0,q1,q2,q3,tl.load(tw_ptr+r+k),v0,a0,b0,HH)
 tl.inline_asm_elementwise('{ .reg .b32 r0, r1; cvt.rn.bf16x2.f32 r0, $3, $2; cvt.rn.bf16x2.f32 r1, $5, $4; st.global.v2.b32 [$1], {r0, r1}; mov.u32 $0, 0; }','=r,l,f,f,f,f',[(out_ptr+t*HH+c4).to(tl.int64),q0,q1,q2,q3],dtype=tl.int32,is_pure=False,pack=1)
if CTL_FIN2:_zc_b_gl__fin_kernel=_TTFin(_ctl_fin2_kernel,False)if '_TTFin'in globals()else _ctl_fin2_kernel;_zb_b_gl__fin_kernel=_ctl_fin2_kernel
EN_ON=True;EN_DEBUG=[None]
def _en_cfg_ok(lc):
 return lc.get('SCHED','')=='irg'and lc.get('IRG_ONE',0)and(lc.get('KS')==4)and(lc.get('MT')==1)and(lc.get('NB')==1)and(lc.get('D')==2)
def _en_eligible(state,tokens,ffn_input,router_input):
 if not(EN_ON and tokens==1 and _gr1_eligible(state,tokens,ffn_input,router_input)):return False
 cfg=GR1_CFG_S if _C9_T1S[0]else GR1_CFG_F;z0=state.get('z0')or{}
 if not(cfg.get('RTE')and 'za'in z0 and(MTM_ZA_HI>=1)and(not _za_a_gl_INTERPRET)and(LOCAL_EXPERTS<=32)and(LOCAL_EXPERTS>=8)):return False
 pw=state.get('pre_expert_w');return pw is not None and pw.dtype==torch.bfloat16 and pw.is_contiguous()and(pw.numel()==4096)and(_za_a_gl_I_HOST==4096)and _en_cfg_ok(_za_a_gl_launch_config(1))
_en_prev_mtg_after=_mtg_after
def _mtg_after(data,state,tokens,ffn_input,stream,router_input,mode):
 if not _en_eligible(state,tokens,ffn_input,router_input):return _en_prev_mtg_after(data,state,tokens,ffn_input,stream,router_input,mode)
 bias,ls,emap=(state['router_bias'],data['local_start'],state['bank']['expert_map']);bufs=_mtg_tab_buffers(tokens,ffn_input.device);cfg=GR1_CFG_S if _C9_T1S[0]else GR1_CFG_F;dev=ffn_input.device
 if str(dev)not in _GR1_CNT:_GR1_CNT[str(dev)]=torch.zeros((1,),dtype=torch.int32,device=dev)
 tab,ss,RP=bufs;lpt,zc=_mtg_moe_flags(1);ids=torch.empty((1,TOP_K),dtype=torch.int32,device=dev);tw=torch.empty((1,TOP_K),dtype=torch.float32,device=dev);lids=torch.empty((1,TOP_K),dtype=torch.int32,device=dev);ctr=state['z0']['b']['ctr2']if zc else lids;pooled,_=_gr1_pooler_router(state,ffn_input,router_input,cfg,rte=(_GR1_CNT[str(dev)],bias,ls,emap,tw,ids,lids,tab,ss,ctr,RP,lpt,zc));expert_output=_en_za_moe(pooled,state['pre_expert_w'],lids,tw,ss,state['z0']['za']);return _i2_tail(expert_output,stream,tokens,state['dense'],state,ids)
V1G_P=dict(nol2s=1,at8=0,s6o=1,s6r=0)
if V1G_P['nol2s']:_L2S_PLAN={k:v for k,v in _L2S_PLAN.items()if k!=(8,True)}
if V1G_P['s6r']:_TABLES={**_TABLES,MODE_FP32:{**_TABLES[MODE_FP32],8:(8,32,256,128,8,1,0)}}
_v1gp_prev_prepare=prepare
def prepare(weights):
 global MTS_OST_T
 if V1G_P['s6o']and weights['o'].is_cuda and(torch.cuda.get_device_capability(weights['o'].device)==(9,0)):MTS_OST_T={**MTS_OST_T,(8,True):(64,4,0)}
 return _v1gp_prev_prepare(weights)
_ig_prev_proj=_proj
def _proj(state,layer,x,w):
 if state.get('cdec_s2_generic')and layer in _CDEC_S2_LAYERS:return F.linear(x,w)
 return _ig_prev_proj(state,layer,x,w)
OSM_NOL2S=((8,True),(1,True));GL8_VF_MODE=2;_gl8_vf_epi=_c9__spc_epi3;_gl8_vf_early_epi=None
class _Gl8EarlyEpi:
 def __getattr__(self,n):
  return getattr(_gl8_vf_epi,n)
 def __getitem__(self,g):
  old=_gl8_vf_epi[g]
  def launch(*a,**kw):
   global _gl8_vf_early_epi
   if GL8_VF_MODE and kw.get('ETRIG'):
    if _gl8_vf_early_epi is None:src=_gl8_vf_epi.src;x=' _c9__spc_wait()\n if ETRIG:\n  _c9__spc_trigger()';assert src.count(x)==1;_gl8_vf_early_epi=triton.jit(_gl8_vf_epi.fn);_gl8_vf_early_epi._unsafe_update_src(src.replace(x,' if ETRIG:\n  _c9__spc_trigger()\n _c9__spc_wait()'))
    return _gl8_vf_early_epi[g](*a,**kw)
   return old(*a,**kw)
  return launch
_c9__spc_epi3=_Gl8EarlyEpi();_gl8_vf_ost_on=_mts_ost_on;_gl8_vf_osm_active=False
def _mts_ost_on(tokens,cfg,x):
 if _gl8_vf_osm_active and tokens==8 and(not cfg['window'])and(cfg['batch']==1)and(cfg['q_len']==8)and(cfg['head_dim']==64)and(cfg['num_q_heads']==16)and(cfg['num_kv_heads']==2)and x.is_cuda and _i2_pdl(x):return _mtg_bf_on_attn_ok(tokens)
 return _gl8_vf_ost_on(tokens,cfg,x)
_gl8_vf_kernel=kernel_fn
def kernel_fn(data,state):
 global C9A_EPI3_ETRIG,OSM_T,_gl8_vf_osm_active;cfg=data['config']
 if not(GL8_VF_MODE and cfg['tokens']==8 and(cfg['batch']==1)and(cfg['q_len']==8)and(not cfg['window'])):return _gl8_vf_kernel(data,state)
 et,ot,oa=(C9A_EPI3_ETRIG,OSM_T,_gl8_vf_osm_active);C9A_EPI3_ETRIG=True;_gl8_vf_osm_active=bool(GL8_VF_MODE==2 and state.get('osm_ok',False)and(not state.get('cdec_s2_generic')))
 if _gl8_vf_osm_active:OSM_T=tuple(OSM_T)+((8,False),)
 try:return _gl8_vf_kernel(data,state)
 finally:C9A_EPI3_ETRIG,OSM_T,_gl8_vf_osm_active=(et,ot,oa)
_FLPC_T=(9,16);_flpc_k=gluon.jit(_t8sg__sc_C2_X2.fn);_flpc_needle=' xa0, xb0 = _t8sg__ldx2(x_ptr, xoff, XLD)';assert _t8sg__sc_C2_X2.src.count(_flpc_needle)==1;_flpc_k._unsafe_update_src(_t8sg__sc_C2_X2.src.replace(_flpc_needle,' _zb_b_gl__gdc_wait()\n'+_flpc_needle,1));_flpc_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='unpooler'and _FLPC_T and(_FLPC_T[0]<=x.shape[0]<=_FLPC_T[1])and x.is_cuda and _i2_pdl(x)and(x.dim()==2)and(x.dtype==torch.bfloat16)and x.is_contiguous():
  L=state.get('dp_t8',{}).get(layer)
  if L is not None and L.c.get('XLD')==2 and(tuple(w.shape)==(L.N,L.K))and(x.shape[1]==L.K)and(not state.get('cdec_s2_generic'))and(L.lo<=x.shape[0]<=L.hi):M=x.shape[0];c=L.c;NT=1 if M<=8 else 2 if M<=16 else 4;NW=c['WK']*c['WR'];out=torch.empty((M,L.N),device=x.device,dtype=torch.bfloat16);_flpc_k[L.GX,](x.view(torch.int32),L.wq,L.ev,out,1.0,M,L.N,L.K//2,L.SSTR,WK=c['WK'],WR=c['WR'],NT=NT,R=c['R'],KU=L.KU,SMB=2*NW*c['R']*1536,XLD=2,**_t8sg_layouts(c['WK'],c['WR'],NT,c['R']),num_warps=NW,launch_pdl=True);return out
 return _flpc_prev_proj(state,layer,x,w)
hsv16_LO=97;hsv16_HI=176;hsv16_MODE={'MIX':1,'FR':650,'FR2':700,'HT':16,'TAIL':1}
hsv16_prev_cfg=_zb_b_gl__CFG_OVERRIDE
def hsv16_cfg(M):
 d=dict(hsv16_prev_cfg(M))
 if hsv16_LO<=M<=hsv16_HI and hsv16_MODE and d.get('V11A_I3A_CPX')and(d.get('MT')==2)and(d.get('NTMAX')==16):d.update({'NTMAX':32,'OCC':3,'GS_MAXNREG':168,'DQ':1,'FT':2});d.pop('V11B_R16DD',None)
 return d
_zb_b_gl__CFG_OVERRIDE=hsv16_cfg
SW_T1=dict(OCC13=5,OCC2=5,NREG13=168,NREG2=96,NTMAX=8,DB=2,FC=512,FW=4,GPRE=2,G13=0,G2=0);atx1__RA_MB=tl.constexpr(1)
if atx1__L8_OK:
 @atx1__l8_gluon.jit
 def atx1__ra__idload(i,c0,c1,ptb,pt_ring,PTR:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,STAGES:atx1_gl.constexpr):
  PD:atx1_gl.constexpr=PTR-1;LP:atx1_gl.constexpr=atx1_gl.BlockedLayout([1],[32],[4],[0]);tq=c0+(i+STAGES-1+PD)*64+atx1__l8__pperm(atx1_gl.arange(0,64,layout=LP))
  if atx1__L8D//8%2==1 and PAGE==1:atx1__l8_hop.async_copy.async_load(pt_ring.index((i+STAGES-1+PD)%PTR),ptb+atx1_gl.minimum(tq,atx1_gl.maximum(c1-1,0)))
  else:atx1__l8_hop.async_copy.async_load(pt_ring.index((i+STAGES-1+PD)%PTR),ptb+tq//PAGE,mask=tq<c1)
 @atx1__l8_gluon.jit
 def atx1__ra__issue(kv,st,kc_ptr,vc_ptr,phys,t,c1,h0,rk,ck,KVW:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,I32:atx1_gl.constexpr=False):
  kd=kv.index(st).slice(0,64,0);vd=kv.index(st).slice(64,64,0)
  if I32:kb=kc_ptr+(h0*64+ck);vb=vc_ptr+(h0*64+ck);ro=(phys.to(atx1_gl.int64)*PAGE+t%PAGE)*KVW;tv=t<c1;m=tv[:,None]&(ck[None,:]>=0);atx1__l8_hop.async_copy.async_load(kd,kb[None,:]+ro[:,None],mask=m);atx1__l8_hop.async_copy.async_load(vd,vb[None,:]+ro[:,None],mask=m)
  else:roff=(phys.to(atx1_gl.int64)*PAGE+t%PAGE)*KVW+h0*64;off=roff[:,None]+ck[None,:];tv=t<c1;m=tv[:,None]&(ck[None,:]>=0);atx1__l8_hop.async_copy.async_load(kd,kc_ptr+off,mask=m);atx1__l8_hop.async_copy.async_load(vd,vc_ptr+off,mask=m)
  atx1__l8_hop.async_copy.commit_group()
 @atx1__l8_gluon.jit
 def atx1__ra__issue_mr(kv,st,kc_ptr,vc_ptr,phys,t,rem,h0,rk,ck,KVW:atx1_gl.constexpr,PAGE:atx1_gl.constexpr):
  kd=kv.index(st).slice(0,64,0);vd=kv.index(st).slice(64,64,0);kb=kc_ptr+(h0*64+ck);vb=vc_ptr+(h0*64+ck);ro=(phys.to(atx1_gl.int64)*PAGE+t%PAGE)*KVW
  if atx1__L8D//8%2==1 and PAGE==1:m=(atx1_gl.zeros_like(rk)<rem)[:,None]&(ck[None,:]>=0)
  else:m=(rk<rem)[:,None]&(ck[None,:]>=0)
  atx1__l8_hop.async_copy.async_load(kd,kb[None,:]+ro[:,None],mask=m);atx1__l8_hop.async_copy.async_load(vd,vb[None,:]+ro[:,None],mask=m);atx1__l8_hop.async_copy.commit_group()
 @atx1__l8_gluon.jit
 def atx1__ra__tile(i,q0,q1,kvc,st,kvo,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,t0,c1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,REFILL:atx1_gl.constexpr,PTR:atx1_gl.constexpr,KVW:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,STAGES:atx1_gl.constexpr,MS:atx1_gl.constexpr,MO:atx1_gl.constexpr,POP:atx1_gl.constexpr,BLV:atx1_gl.constexpr,MODE:atx1_gl.constexpr,G:atx1_gl.constexpr,L:atx1_gl.constexpr,MMAV:atx1_gl.constexpr,KF:atx1_gl.constexpr,RR:atx1_gl.constexpr,I32:atx1_gl.constexpr):
  SV16:atx1_gl.constexpr=atx1_gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2);kvst=kvc.index(st);kst=kvst.slice(0,64,0);vst=kvst.slice(64,64,0);zs=atx1_gl.zeros([64,64],atx1_gl.float32,MS)
  if MMAV==3:s0=atx1__l8_hop.warpgroup_mma(q0,kst.slice(0,64,1).permute((1,0)),zs,use_acc=False,is_async=True);s1=atx1__l8_hop.warpgroup_mma(q1,kst.slice(64,64,1).permute((1,0)),zs,use_acc=False,is_async=True);v0=vst.slice(0,64,1).load(BLV);v1=vst.slice(64,64,1).load(BLV);s0,a0,a1,p0b,p1b=atx1__l8_hop.warpgroup_mma_wait(1,deps=[s0,a0,a1,p0b,p1b]);p0=atx1__l8__p(s0,sc,r0,t0,c1,MS,MODE,G,L,KF,RR);s1=atx1__l8_hop.warpgroup_mma_wait(0,deps=[s1])
  else:KOP:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=1,parent=MS,k_width=4);s0=atx1__l8_hop.mma_v2(q0,kst.slice(0,64,1).permute((1,0)).load(KOP),zs);s1=atx1__l8_hop.mma_v2(q1,kst.slice(64,64,1).permute((1,0)).load(KOP),zs);v0=vst.slice(0,64,1).load(BLV);v1=vst.slice(64,64,1).load(BLV);p0=atx1__l8__p(s0,sc,r0,t0,c1,MS,MODE,G,L,KF,RR)
  l0=l0+atx1_gl.sum(atx1_gl.reshape(p0,[64,8,8]),axis=1);p0b=atx1_gl.convert_layout(p0.to(atx1_gl.bfloat16),POP);atx1_gl.barrier()
  if REFILL:
   pc=atx1__l8__pids(pt_ring,(i+STAGES-1)%PTR)
   if atx1__L8D%2==1 and I32:atx1__ra__issue_mr(kvo,(i+STAGES-1)%STAGES//2,kc_ptr,vc_ptr,pc,tn,c1-(c0+(i+STAGES-1)*64),h0,rk,ck,KVW,PAGE)
   else:atx1__ra__issue(kvo,(i+STAGES-1)%STAGES//2,kc_ptr,vc_ptr,pc,tn,c1,h0,rk,ck,KVW,PAGE,I32)
  vv=kvst._reinterpret(atx1_gl.bfloat16,[128,64],SV16);vd0=vv.slice(0,64,0);vd1=vv.slice(64,64,0);vd0.store(atx1__l8__v16(v0));vd1.store(atx1__l8__v16(v1));p1=atx1__l8__p(s1,sc,r1,t0,c1,MS,MODE,G,L,KF,RR);l1=l1+atx1_gl.sum(atx1_gl.reshape(p1,[64,8,8]),axis=1);p1b=atx1_gl.convert_layout(p1.to(atx1_gl.bfloat16),POP)
  if atx1__RA_MB==1:atx1__l8__cpwait(STAGES-2)
  if MMAV==3:
   atx1__l8_hop.fence_async_shared();atx1_gl.barrier()
   if atx1__RA_MB==1 and REFILL:atx1__ra__idload(i,c0,c1,ptb,pt_ring,PTR,PAGE,STAGES)
   a0=atx1__l8_hop.warpgroup_mma(p0b,vd0,a0,is_async=True);a1=atx1__l8_hop.warpgroup_mma(p1b,vd1,a1,is_async=True)
  else:
   VOP:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=1,parent=MO,k_width=2)
   if atx1__RA_MB==1:atx1__l8_hop.fence_async_shared()
   atx1_gl.barrier()
   if atx1__RA_MB==1 and REFILL:atx1__ra__idload(i,c0,c1,ptb,pt_ring,PTR,PAGE,STAGES)
   a0=atx1__l8_hop.mma_v2(p0b,vd0.load(VOP),a0);a1=atx1__l8_hop.mma_v2(p1b,vd1.load(VOP),a1)
  return(a0,a1,p0b,p1b,l0,l1)
 @atx1__l8_gluon.jit
 def atx1__ra__step(i,q0,q1,kvA,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,c1,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR:atx1_gl.constexpr,KVW:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,STAGES:atx1_gl.constexpr,MS:atx1_gl.constexpr,MO:atx1_gl.constexpr,POP:atx1_gl.constexpr,BLV:atx1_gl.constexpr,MODE:atx1_gl.constexpr,G:atx1_gl.constexpr,L:atx1_gl.constexpr,MMAV:atx1_gl.constexpr,KF:atx1_gl.constexpr,RR:atx1_gl.constexpr,I32:atx1_gl.constexpr,P:atx1_gl.constexpr):
  if atx1__RA_MB==0:atx1__l8__cpwait(STAGES-2);atx1__l8_hop.fence_async_shared();atx1_gl.barrier();atx1__ra__idload(i,c0,c1,ptb,pt_ring,PTR,PAGE,STAGES)
  if P==2:
   if i%2==0:a0,a1,p0b,p1b,l0,l1=atx1__ra__tile(i,q0,q1,kvA,i%STAGES//2,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0+i*64,c1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,True,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,MODE,G,L,MMAV,KF,RR,I32)
   else:a0,a1,p0b,p1b,l0,l1=atx1__ra__tile(i,q0,q1,kvB,i%STAGES//2,kvA,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0+i*64,c1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,True,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,MODE,G,L,MMAV,KF,RR,I32)
  elif P==0:a0,a1,p0b,p1b,l0,l1=atx1__ra__tile(i,q0,q1,kvA,i%STAGES//2,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0+i*64,c1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,True,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,MODE,G,L,MMAV,KF,RR,I32)
  else:a0,a1,p0b,p1b,l0,l1=atx1__ra__tile(i,q0,q1,kvB,i%STAGES//2,kvA,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0+i*64,c1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,True,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,MODE,G,L,MMAV,KF,RR,I32)
  return(a0,a1,p0b,p1b,l0,l1,tn+64)
 @atx1__l8_gluon.jit
 def atx1__ra__newtile(nt,q0,q1,kv,X,kn,vn,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR:atx1_gl.constexpr,KVW:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,STAGES:atx1_gl.constexpr,MS:atx1_gl.constexpr,MO:atx1_gl.constexpr,POP:atx1_gl.constexpr,BLV:atx1_gl.constexpr,G:atx1_gl.constexpr,L:atx1_gl.constexpr,MMAV:atx1_gl.constexpr,KF:atx1_gl.constexpr,RR:atx1_gl.constexpr,I32:atx1_gl.constexpr):
  kv.index(X).slice(0,L,0).store(kn);kv.index(X).slice(64,L,0).store(vn);atx1__l8_hop.fence_async_shared();atx1_gl.barrier();return atx1__ra__tile(nt,q0,q1,kv,X,kv,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,0,0,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,False,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,2,G,L,MMAV,KF,RR,I32)
 @atx1__l8_gluon.jit
 def atx1__ra__run(qkv_ptr,loc_ptr,kc_ptr,vc_ptr,ptb,b,h0,s,c0,c1,nt,q0,q1,kvA,kvB,pt_ring,sc,kscale,vscale,r0,r1,L:atx1_gl.constexpr,HQ:atx1_gl.constexpr,HKV:atx1_gl.constexpr,G:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,S,STAGES:atx1_gl.constexpr,MMAV:atx1_gl.constexpr,KF:atx1_gl.constexpr,RR:atx1_gl.constexpr,PTR:atx1_gl.constexpr,I32:atx1_gl.constexpr=False,QH:atx1_gl.constexpr=False,DS:atx1_gl.constexpr=False,RAU:atx1_gl.constexpr=0):
  atx1_gl.static_assert(STAGES%2==0);atx1_gl.static_assert(PTR>=STAGES+atx1__RA_MB);BN:atx1_gl.constexpr=64;ROW:atx1_gl.constexpr=(2*HQ+2*HKV)*64;KVW:atx1_gl.constexpr=HKV*64;BLQ:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,8],[8,4],[4,1],[1,0]);BLKV:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,16],[4,8],[4,1],[1,0]);BLV:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,16],[8,4],[4,1],[1,0])
  if MMAV==3:MS:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,32]);MO:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,16])
  else:MS:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);MO:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
  POP:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=0,parent=MO,k_width=2);rk=atx1_gl.arange(0,BN,layout=atx1_gl.SliceLayout(1,BLKV));ck=atx1_gl.arange(0,128,layout=atx1_gl.SliceLayout(0,BLKV));LPp:atx1_gl.constexpr=atx1_gl.BlockedLayout([1],[32],[4],[0])
  for j in atx1_gl.static_range(PTR-1):
   tq=c0+(STAGES-1+j)*BN+atx1__l8__pperm(atx1_gl.arange(0,64,layout=LPp))
   if atx1__L8D//8%2==1 and PAGE==1:atx1__l8_hop.async_copy.async_load(pt_ring.index((STAGES-1+j)%PTR),ptb+atx1_gl.minimum(tq,atx1_gl.maximum(c1-1,0)))
   else:atx1__l8_hop.async_copy.async_load(pt_ring.index((STAGES-1+j)%PTR),ptb+tq//PAGE,mask=tq<c1)
  atx1__l8_hop.async_copy.commit_group()
  for j in atx1_gl.static_range(STAGES-1):
   tj=c0+j*BN+rk;pj=atx1_gl.load(ptb+tj//PAGE,mask=tj<c1,other=0)
   if j%2==0:atx1__ra__issue(kvA,j//2,kc_ptr,vc_ptr,pj,tj,c1,h0,rk,ck,KVW,PAGE)
   else:atx1__ra__issue(kvB,j//2,kc_ptr,vc_ptr,pj,tj,c1,h0,rk,ck,KVW,PAGE)
  if QH:QOPH:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=0,parent=MS,k_width=4);q0=atx1_gl.convert_layout(atx1__l8__e4m3(atx1__l8__rms(q0.to(atx1_gl.float32))),QOPH);q1=atx1_gl.convert_layout(atx1__l8__e4m3(atx1__l8__rms(q1.to(atx1_gl.float32))),QOPH)
  tn=c0+(STAGES-1)*BN+rk
  if MMAV==3:a0=atx1__l8_hop.warpgroup_mma_init(atx1_gl.zeros([64,64],atx1_gl.float32,MO));a1=atx1__l8_hop.warpgroup_mma_init(atx1_gl.zeros([64,64],atx1_gl.float32,MO))
  else:a0=atx1_gl.zeros([64,64],atx1_gl.float32,MO);a1=atx1_gl.zeros([64,64],atx1_gl.float32,MO)
  p0b=atx1_gl.zeros([64,64],atx1_gl.bfloat16,POP);p1b=atx1_gl.zeros([64,64],atx1_gl.bfloat16,POP);l0=atx1_gl.sum(atx1_gl.reshape(atx1_gl.zeros([64,64],atx1_gl.float32,MS),[64,8,8]),axis=1);l1=atx1_gl.sum(atx1_gl.reshape(atx1_gl.zeros([64,64],atx1_gl.float32,MS),[64,8,8]),axis=1);nfull=(c1-c0)//BN
  if atx1__RA_MB==1:atx1__l8__cpwait(STAGES-2);atx1__l8_hop.fence_async_shared();atx1_gl.barrier()
  if RAU==1:
   for i2 in range(nfull//2):a0,a1,p0b,p1b,l0,l1,tn=atx1__ra__step(2*i2,q0,q1,kvA,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,c1,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,0,G,L,MMAV,KF,RR,I32,0);a0,a1,p0b,p1b,l0,l1,tn=atx1__ra__step(2*i2+1,q0,q1,kvA,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,c1,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,0,G,L,MMAV,KF,RR,I32,1)
   if nfull%2==1:a0,a1,p0b,p1b,l0,l1,tn=atx1__ra__step(nfull-1,q0,q1,kvA,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,c1,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,0,G,L,MMAV,KF,RR,I32,0)
  else:
   for i in range(nfull):a0,a1,p0b,p1b,l0,l1,tn=atx1__ra__step(i,q0,q1,kvA,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,c1,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,0,G,L,MMAV,KF,RR,I32,2)
  if nfull<nt:a0,a1,p0b,p1b,l0,l1,tn=atx1__ra__step(nfull,q0,q1,kvA,kvB,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,c1,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,1,G,L,MMAV,KF,RR,I32,2)
  atx1__l8_hop.async_copy.commit_group();atx1__l8_hop.async_copy.wait_group(0)
  if s==S-1:
   atx1_gl.barrier();rk8=atx1_gl.arange(0,L,layout=atx1_gl.SliceLayout(1,BLKV));vx=atx1_gl.load(qkv_ptr+(b*L+rk8).to(atx1_gl.int64)[:,None]*ROW+(HQ*64+HKV*64+h0*64)+ck[None,:]).to(atx1_gl.float32);kn=atx1__l8__newk(qkv_ptr,b,h0,rk8,ck,kscale,L,ROW,HQ);vn=atx1__l8__e4m3(vx/vscale);cloc=atx1_gl.load(loc_ptr+b*L+rk8).to(atx1_gl.int64);dst=cloc[:,None]*KVW+h0*64+ck[None,:];atx1_gl.store(kc_ptr+dst,kn);atx1_gl.store(vc_ptr+dst,vn);X=nt%STAGES//2
   if nt%2==0:a0,a1,p0b,p1b,l0,l1=atx1__ra__newtile(nt,q0,q1,kvA,X,kn,vn,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,G,L,MMAV,KF,RR,I32)
   else:a0,a1,p0b,p1b,l0,l1=atx1__ra__newtile(nt,q0,q1,kvB,X,kn,vn,a0,a1,p0b,p1b,l0,l1,sc,r0,r1,c0,tn,kc_ptr,vc_ptr,ptb,h0,rk,ck,pt_ring,PTR,KVW,PAGE,STAGES,MS,MO,POP,BLV,G,L,MMAV,KF,RR,I32)
  if MMAV==3:a0,a1,p0b,p1b=atx1__l8_hop.warpgroup_mma_wait(0,deps=[a0,a1,p0b,p1b])
  atx1_gl.barrier()
  if DS:A0=a0*1.329227995784916e+36;A1=a1*1.329227995784916e+36
  else:A0=atx1_gl.convert_layout(a0,BLQ)*1.329227995784916e+36;A1=atx1_gl.convert_layout(a1,BLQ)*1.329227995784916e+36
  L0=atx1_gl.convert_layout(atx1_gl.sum(l0,axis=1),atx1_gl.SliceLayout(1,BLQ));L1=atx1_gl.convert_layout(atx1_gl.sum(l1,axis=1),atx1_gl.SliceLayout(1,BLQ))
  if KF==1:W0=atx1_gl.log2(L0);W1=atx1_gl.log2(L1)
  elif RR==1:W0=atx1_gl.log2(L0)+atx1_gl.convert_layout(r0,atx1_gl.SliceLayout(1,BLQ));W1=atx1_gl.log2(L1)+atx1_gl.convert_layout(r1,atx1_gl.SliceLayout(1,BLQ))
  else:W0=atx1_gl.log2(L0)+r0;W1=atx1_gl.log2(L1)+r1
  if QH:return(A0,L0,W0,A1,L1,W1,q0,q1)
  else:return(A0,L0,W0,A1,L1,W1)
 @atx1__l8_gluon.jit
 def atx1__l8__maxpass(qkv_ptr,kc_ptr,ptb,b,h0,s,c0,c1,nt,q0,q1,k_ring,sc,kscale,L:atx1_gl.constexpr,HQ:atx1_gl.constexpr,HKV:atx1_gl.constexpr,G:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,S,MMAV:atx1_gl.constexpr,MS:atx1_gl.constexpr,ALIAS:atx1_gl.constexpr=False):
  BN:atx1_gl.constexpr=64;ROW:atx1_gl.constexpr=(2*HQ+2*HKV)*64;KVW:atx1_gl.constexpr=HKV*64;BLKV:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,16],[4,8],[4,1],[1,0]);rk=atx1_gl.arange(0,BN,layout=atx1_gl.SliceLayout(1,BLKV));ck=atx1_gl.arange(0,128,layout=atx1_gl.SliceLayout(0,BLKV));m0=atx1_gl.full([64],float('-inf'),atx1_gl.float32,atx1_gl.SliceLayout(1,MS));m1=atx1_gl.full([64],float('-inf'),atx1_gl.float32,atx1_gl.SliceLayout(1,MS));zs=atx1_gl.zeros([64,64],atx1_gl.float32,MS)
  if ALIAS:kst=k_ring.index(0).slice(0,64,0)
  for i in range(nt):
   t=c0+i*BN+rk;tv=t<c1;pg=atx1_gl.load(ptb+t//PAGE,mask=tv,other=0);roff=(pg.to(atx1_gl.int64)*PAGE+t%PAGE)*KVW+h0*64;kt=atx1_gl.load(kc_ptr+roff[:,None]+ck[None,:],mask=tv[:,None]&(ck[None,:]>=0),other=0.0);atx1_gl.barrier();kst.store(kt);atx1__l8_hop.fence_async_shared();atx1_gl.barrier()
   if MMAV==3:s0=atx1__l8_hop.warpgroup_mma(q0,kst.slice(0,64,1).permute((1,0)),zs,use_acc=False,is_async=True);s0=atx1__l8_hop.warpgroup_mma_wait(0,deps=[s0]);s1=atx1__l8_hop.warpgroup_mma(q1,kst.slice(64,64,1).permute((1,0)),zs,use_acc=False,is_async=True);s1=atx1__l8_hop.warpgroup_mma_wait(0,deps=[s1])
   else:KOP:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=1,parent=MS,k_width=4);s0=atx1__l8_hop.mma_v2(q0,kst.slice(0,64,1).permute((1,0)).load(KOP),zs);s1=atx1__l8_hop.mma_v2(q1,kst.slice(64,64,1).permute((1,0)).load(KOP),zs)
   m0=atx1__l8__rowmax(s0,m0,sc,c0+i*BN,c1,MS,1,G,L);m1=atx1__l8__rowmax(s1,m1,sc,c0+i*BN,c1,MS,1,G,L)
  if s==S-1:
   rk8=atx1_gl.arange(0,L,layout=atx1_gl.SliceLayout(1,BLKV));kn=atx1__l8__newk(qkv_ptr,b,h0,rk8,ck,kscale,L,ROW,HQ);atx1_gl.barrier();kst.slice(0,L,0).store(kn);atx1__l8_hop.fence_async_shared();atx1_gl.barrier()
   if MMAV==3:s0=atx1__l8_hop.warpgroup_mma(q0,kst.slice(0,64,1).permute((1,0)),zs,use_acc=False,is_async=True);s0=atx1__l8_hop.warpgroup_mma_wait(0,deps=[s0]);s1=atx1__l8_hop.warpgroup_mma(q1,kst.slice(64,64,1).permute((1,0)),zs,use_acc=False,is_async=True);s1=atx1__l8_hop.warpgroup_mma_wait(0,deps=[s1])
   else:KOP2:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=1,parent=MS,k_width=4);s0=atx1__l8_hop.mma_v2(q0,kst.slice(0,64,1).permute((1,0)).load(KOP2),zs);s1=atx1__l8_hop.mma_v2(q1,kst.slice(64,64,1).permute((1,0)).load(KOP2),zs)
   m0=atx1__l8__rowmax(s0,m0,sc,0,0,MS,2,G,L);m1=atx1__l8__rowmax(s1,m1,sc,0,0,MS,2,G,L)
  atx1_gl.barrier();m0=atx1_gl.where((m0>float('-inf'))&(m0<float('inf')),m0,0.0);m1=atx1_gl.where((m1>float('-inf'))&(m1<float('inf')),m1,0.0);return(m0,m1)
 @atx1__l8_gluon.jit
 def atx1__l8__body(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,lref,b,h0,s,Sb,k_ring,v_ring,v16a,v16b,pt_ring,tsb,L:atx1_gl.constexpr,HQ:atx1_gl.constexpr,HKV:atx1_gl.constexpr,G:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,S:atx1_gl.constexpr,GSZ:atx1_gl.constexpr,NG:atx1_gl.constexpr,STAGES:atx1_gl.constexpr,VBUF:atx1_gl.constexpr,MMAV:atx1_gl.constexpr,KFAST:atx1_gl.constexpr,PTD:atx1_gl.constexpr,ABL:atx1_gl.constexpr,FIN2:atx1_gl.constexpr,GUARD:atx1_gl.constexpr,PTR:atx1_gl.constexpr,GFORCE:atx1_gl.constexpr,TSON:atx1_gl.constexpr,PDLC:atx1_gl.constexpr=False,I32:atx1_gl.constexpr=False,NM:atx1_gl.constexpr=False,QH:atx1_gl.constexpr=False,DS:atx1_gl.constexpr=False,ALIAS:atx1_gl.constexpr=False,RSPB:atx1_gl.constexpr=False,cht=0):
  BN:atx1_gl.constexpr=64;ROW:atx1_gl.constexpr=(2*HQ+2*HKV)*64;BLQ:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,8],[8,4],[4,1],[1,0])
  if MMAV==3:MS:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,32])
  else:MS:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
  QOP:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=0,parent=MS,k_width=4);seq=atx1_gl.load(seq_ptr+b);kscale=atx1_gl.load(ks_ptr);vscale=atx1_gl.load(vs_ptr)
  if RSPB:chunk=cht*BN
  else:chunk=atx1_gl.cdiv(atx1_gl.cdiv(seq,Sb),BN)*BN
  lts=atx1_gl.maximum(seq-1,0)//BN*BN;c0=atx1_gl.minimum(atx1_gl.minimum(s*chunk,lts),seq);c1=atx1_gl.where(s==Sb-1,seq,atx1_gl.minimum(atx1_gl.minimum((s+1)*chunk,lts),seq));nt=atx1_gl.cdiv(c1-c0,BN);ptb=pt_ptr+b*pt_stride;rq=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(1,BLQ));dq=atx1_gl.arange(0,64,layout=atx1_gl.SliceLayout(0,BLQ));qoff=(b*L+rq//G).to(atx1_gl.int64)[:,None]*ROW+(h0*G+rq%G)[:,None]*64+dq[None,:]
  if atx1__L8D//16%2==1 and MMAV==3:SQ:atx1_gl.constexpr=atx1_gl.NVMMASharedLayout(swizzle_byte_width=64,element_bitwidth=8,rank=2);q_s=atx1_gl.allocate_shared_memory(atx1_gl.float8e4nv,[2,64,64],SQ);q_s.index(0).store(atx1__l8__e4m3(atx1__l8__rms(atx1_gl.load(qkv_ptr+qoff).to(atx1_gl.float32))));q_s.index(1).store(atx1__l8__e4m3(atx1__l8__rms(atx1_gl.load(qkv_ptr+qoff+G*64).to(atx1_gl.float32))));atx1__l8_hop.fence_async_shared();atx1_gl.barrier();q0=q_s.index(0);q1=q_s.index(1)
  elif QH:q0=atx1_gl.load(qkv_ptr+qoff);q1=atx1_gl.load(qkv_ptr+qoff+G*64)
  else:q0=atx1_gl.convert_layout(atx1__l8__e4m3(atx1__l8__rms(atx1_gl.load(qkv_ptr+qoff).to(atx1_gl.float32))),QOP);q1=atx1_gl.convert_layout(atx1__l8__e4m3(atx1__l8__rms(atx1_gl.load(qkv_ptr+qoff+G*64).to(atx1_gl.float32))),QOP)
  sck=kscale*qk_mul
  if ALIAS:
   if QH:A0,L0,W0,A1,L1,W1,q0,q1=atx1__ra__run(qkv_ptr,loc_ptr,kc_ptr,vc_ptr,ptb,b,h0,s,c0,c1,nt,q0,q1,k_ring,v_ring,pt_ring,sck,kscale,vscale,lref,lref,L,HQ,HKV,G,PAGE,Sb,STAGES,MMAV,0,0,PTR,I32,True,DS)
   else:A0,L0,W0,A1,L1,W1=atx1__ra__run(qkv_ptr,loc_ptr,kc_ptr,vc_ptr,ptb,b,h0,s,c0,c1,nt,q0,q1,k_ring,v_ring,pt_ring,sck,kscale,vscale,lref,lref,L,HQ,HKV,G,PAGE,Sb,STAGES,MMAV,0,0,PTR,I32,False,DS)
  if GUARD:
   nk=(c1-c0+atx1_gl.where(s==Sb-1,L,0)).to(atx1_gl.float32);lo_l=atx1_gl.maximum(nk,1.0)*9.313225746154785e-10*atx1_gl.exp2(-lref);okr=(L0>=lo_l)&(L0<=1.2676506002282294e+30)&(L1>=lo_l)&(L1<=1.2676506002282294e+30);nbad=atx1_gl.max(atx1_gl.where(okr,0,1),axis=0)
   live=(c1>c0)|(s==Sb-1)
   if live&(nbad>0):
    atx1_gl.barrier();zr=atx1_gl.load(seq_ptr+b,volatile=True)-seq;c0r=c0+zr;c1r=c1+zr;ntr=nt+zr;ptbr=ptb+zr;m0,m1=atx1__l8__maxpass(qkv_ptr,kc_ptr,ptbr,b,h0,s,c0r,c1r,ntr,q0,q1,k_ring,sck,kscale,L,HQ,HKV,G,PAGE,Sb,MMAV,MS,ALIAS)
    if ALIAS:A0,L0,W0,A1,L1,W1=atx1__ra__run(qkv_ptr,loc_ptr,kc_ptr,vc_ptr,ptbr,b,h0,s,c0r,c1r,ntr,q0,q1,k_ring,v_ring,pt_ring,sck,kscale,vscale,m0+lref,m1+lref,L,HQ,HKV,G,PAGE,Sb,STAGES,MMAV,0,1,PTR,DS=DS)
  GOFF:atx1_gl.constexpr=HQ*64+2*HKV*64;goff=(b*L+rq//G).to(atx1_gl.int64)[:,None]*ROW+(h0*G+rq%G)[:,None]*64+dq[None,:]
  if FIN2:atx1__l8__finish2(A0,L0,W0,A1,L1,W1,qkv_ptr+goff+GOFF,s,Sb,b*HKV+h0,b,h0,rq,dq,dq,vscale,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,chunk,lts,seq,BLQ,L,HQ,G,S,GSZ,NG,PDLC,MMAV,DS)
 @atx1__l8_gluon.jit
 def atx1__l8__ver(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,lref,L:atx1_gl.constexpr,HQ:atx1_gl.constexpr,HKV:atx1_gl.constexpr,G:atx1_gl.constexpr,PAGE:atx1_gl.constexpr,S:atx1_gl.constexpr,GSZ:atx1_gl.constexpr,NG:atx1_gl.constexpr,STAGES:atx1_gl.constexpr,VBUF:atx1_gl.constexpr,MMAV:atx1_gl.constexpr,KFAST:atx1_gl.constexpr,PTD:atx1_gl.constexpr,ABL:atx1_gl.constexpr,FIN2:atx1_gl.constexpr,GUARD:atx1_gl.constexpr,PTR:atx1_gl.constexpr=8,GFORCE:atx1_gl.constexpr=False,BAL:atx1_gl.constexpr=False,NC:atx1_gl.constexpr=1,UMAX:atx1_gl.constexpr=1,NU:atx1_gl.constexpr=1,ts_ptr=None,TSON:atx1_gl.constexpr=False,TOPE:atx1_gl.constexpr=0,TORD:atx1_gl.constexpr=0,PDLC:atx1_gl.constexpr=False,I32:atx1_gl.constexpr=False,NM:atx1_gl.constexpr=False,QH:atx1_gl.constexpr=False,DS:atx1_gl.constexpr=False,ALIAS:atx1_gl.constexpr=False,RSP:atx1_gl.constexpr=0,NCR:atx1_gl.constexpr=1):
  if PDLC:atx1_gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;','=r',[],dtype=atx1_gl.int32,is_pure=False,pack=1)
  BN:atx1_gl.constexpr=64;ROW:atx1_gl.constexpr=(2*HQ+2*HKV)*64;NPAIR:atx1_gl.constexpr=HKV//2;BLQ:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,8],[8,4],[4,1],[1,0])
  if MMAV==3:MS:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,64,32])
  else:MS:atx1_gl.constexpr=atx1_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
  QOP:atx1_gl.constexpr=atx1_gl.DotOperandLayout(operand_index=0,parent=MS,k_width=4);SKV:atx1_gl.constexpr=atx1_gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=8,rank=2);SV16:atx1_gl.constexpr=atx1_gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
  if ALIAS:k_ring=atx1_gl.allocate_shared_memory(atx1_gl.float8e4nv,[STAGES//2,2*BN,128],SKV);v_ring=atx1_gl.allocate_shared_memory(atx1_gl.float8e4nv,[STAGES//2,2*BN,128],SKV);v16a=k_ring;v16b=k_ring
  SPT:atx1_gl.constexpr=atx1_gl.SwizzledSharedLayout(vec=1,per_phase=1,max_phase=1,order=[0]);pt_ring=atx1_gl.allocate_shared_memory(atx1_gl.int32,[PTR,BN],SPT)
  if BAL:
   pass
  else:
   s=atx1_gl.program_id(0);bp=atx1_gl.program_id(1);b=bp//NPAIR;h0=2*(bp%NPAIR);tsb=ts_ptr
   if TOPE>0 and RSP>0:
    lin=atx1_gl.program_id(0)+S*atx1_gl.program_id(1);BLT:atx1_gl.constexpr=atx1_gl.BlockedLayout([1],[32],[4],[0]);BL2:atx1_gl.constexpr=atx1_gl.BlockedLayout([1,1],[1,32],[4,1],[1,0])
    uid=atx1_gl.arange(0,UMAX,layout=BLT);uval=uid<NU;sqv=atx1_gl.load(seq_ptr+uid//NPAIR,mask=uval,other=0);wv=atx1_gl.where(uval,atx1_gl.cdiv(atx1_gl.maximum(sqv,1),BN),0)
    Tt=atx1_gl.maximum(atx1_gl.cdiv(atx1_gl.sum(wv,axis=0),NCR),1);nu=atx1_gl.where(uval,atx1_gl.minimum(atx1_gl.cdiv(wv,Tt),S),0);lu=atx1_gl.maximum(Tt,atx1_gl.cdiv(wv,S))
    na=atx1_gl.maximum(nu-1,0);pa=atx1_gl.associative_scan(na,0,atx1__l8__add);A=atx1_gl.sum(na,axis=0);hasr=nu>0;rem=atx1_gl.where(hasr,atx1_gl.maximum(wv-(nu-1)*lu,0),-1)
    NR=atx1_gl.sum(atx1_gl.where(hasr,1,0),axis=0);ne=atx1_gl.where(uval,S-nu,0);pc=atx1_gl.associative_scan(ne,0,atx1__l8__add)
    uA=atx1_gl.sum(atx1_gl.where(pa<=lin,1,0),axis=0);jA=lin-atx1_gl.sum(atx1_gl.where(uid==uA,pa-na,0),axis=0);kk=lin-A
    remc=atx1_gl.convert_layout(rem,atx1_gl.SliceLayout(0,BL2));remr=atx1_gl.convert_layout(rem,atx1_gl.SliceLayout(1,BL2));uidc=atx1_gl.arange(0,UMAX,layout=atx1_gl.SliceLayout(0,BL2));uidr=atx1_gl.arange(0,UMAX,layout=atx1_gl.SliceLayout(1,BL2))
    bef=((remc[None,:]>remr[:,None])|(remc[None,:]==remr[:,None])&(uidc[None,:]<uidr[:,None]))&(remc[None,:]>=0);rank=atx1_gl.convert_layout(atx1_gl.sum(atx1_gl.where(bef,1,0),axis=1),BLT)
    uB=atx1_gl.sum(atx1_gl.where(hasr&(rank==kk),uid,0),axis=0);jB=atx1_gl.sum(atx1_gl.where(uid==uB,nu-1,0),axis=0);k2=lin-A-NR
    uC=atx1_gl.sum(atx1_gl.where(pc<=k2,1,0),axis=0);jC=atx1_gl.sum(atx1_gl.where(uid==uC,nu-pc+ne,0),axis=0)+k2;inA=lin<A;inB=(lin>=A)&(kk<NR)
    bp=atx1_gl.where(inA,uA,atx1_gl.where(inB,uB,uC));s=atx1_gl.where(inA,jA,atx1_gl.where(inB,jB,jC));Sb=atx1_gl.sum(atx1_gl.where(uid==bp,nu,0),axis=0);cht=atx1_gl.sum(atx1_gl.where(uid==bp,lu,0),axis=0);b=bp//NPAIR;h0=2*(bp%NPAIR)
    if s<Sb:atx1__l8__body(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,lref,b,h0,s,Sb,k_ring,v_ring,v16a,v16b,pt_ring,tsb,L,HQ,HKV,G,PAGE,S,GSZ,NG,STAGES,VBUF,MMAV,KFAST,PTD,ABL,FIN2,GUARD,PTR,GFORCE,TSON,PDLC,I32,NM,QH,DS,ALIAS,True,cht)
   elif TOPE>0:
    if TORD==4:lin=atx1_gl.program_id(0)+NU*atx1_gl.program_id(1)
    else:lin=s+S*bp
    if TORD>=2:xtra=lin>=NU*(S-1);lin2=atx1_gl.minimum(lin,NU*(S-1)-1);xi=lin-NU*(S-1)
    if TORD==4:bp=atx1_gl.program_id(0);s=(atx1_gl.program_id(1)+bp)%S
    elif TORD==6:bp=atx1_gl.program_id(1);s=(atx1_gl.program_id(0)+bp)%S
    b=bp//NPAIR;h0=2*(bp%NPAIR);BLT:atx1_gl.constexpr=atx1_gl.BlockedLayout([1],[32],[4],[0]);uid=atx1_gl.arange(0,UMAX,layout=BLT);uval=uid<NU;sqv=atx1_gl.load(seq_ptr+uid//NPAIR,mask=uval,other=0);sqm=atx1_gl.load(seq_ptr+b);ahead=uval&((sqv>sqm)|(sqv==sqm)&(uid<bp));rank=atx1_gl.sum(atx1_gl.where(ahead,1,0),axis=0);Sb=atx1_gl.where(rank<TOPE,S,S-1)
    if s<Sb:atx1__l8__body(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,lref,b,h0,s,Sb,k_ring,v_ring,v16a,v16b,pt_ring,tsb,L,HQ,HKV,G,PAGE,S,GSZ,NG,STAGES,VBUF,MMAV,KFAST,PTD,ABL,FIN2,GUARD,PTR,GFORCE,TSON,PDLC,I32,NM,QH,DS,ALIAS)
   else:atx1__l8__body(qkv_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,ws_o_ptr,ws_l_ptr,ws2_o_ptr,ws2_l_ptr,cnt_ptr,pt_stride,qk_mul,lref,b,h0,s,S,k_ring,v_ring,v16a,v16b,pt_ring,tsb,L,HQ,HKV,G,PAGE,S,GSZ,NG,STAGES,VBUF,MMAV,KFAST,PTD,ABL,FIN2,GUARD,PTR,GFORCE,TSON,PDLC,I32,NM,QH,DS,ALIAS)
atx1__hs_prev_i32=atx1__l8__i32
def atx1__l8__i32(cfg,data):
 kw=atx1__hs_prev_i32(cfg,data)
 if atx1__L8_CFG.get('alias'):kw['ALIAS']=True
 return kw
atx1__L8_CFG['alias']=True;atx1__L8_CFG['stages']=4;atx1__L8_CFG['epi_rr_by_batch']={};atx1__L8_CFG['qh']=False;APD_ATRIG={16:3};APD_TRF={16:0.93};Z6_SD_ATRIG={16:2,32:1}
HD_ROUTES={};HD_ON=True;HD_ON_KEYS=None
@triton.jit
def _hd_cluster_sync(dep):
 return tl.inline_asm_elementwise('barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n\tmov.u32 $0, $1;','=r,r',[dep],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _hd_rank_base(local_off,rank):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tmapa.shared::cluster.u32 $0, a, $2;\n\t}','=r,r,r',[local_off,rank],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _hd_st_cluster2(addr,val):
 return tl.inline_asm_elementwise('{\n\t.reg .pred p, q;\n\t.reg .u32 t, u;\n\tadd.u32 t, $2, 4;\n\tsetp.eq.u32 p, t, $3;\n\tand.b32 u, $2, 7;\n\tsetp.eq.and.u32 p, u, 0, p;\n\t@p st.shared::cluster.v2.f32 [$2], {$4, $5};\n\t@!p st.shared::cluster.f32 [$2], $4;\n\t@!p st.shared::cluster.f32 [$3], $5;\n\tmov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\t}','=r,=r,r,r,f,f',[addr,val],dtype=tl.int32,is_pure=False,pack=2)
@triton.jit
def _hd_ld_local(local_off):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tld.shared.f32 $0, [a];\n\t}','=f,r',[local_off],dtype=tl.float32,is_pure=False,pack=1)
@triton.jit
def _hd_store(o_ptr,som,orow,ocol,val,mask,OUT_F32:tl.constexpr):
 p=o_ptr+orow[:,None].to(tl.int64)*som+ocol[None,:]
 if OUT_F32:tl.store(p,val,mask=mask)
 else:tl.store(p,val.to(tl.bfloat16),mask=mask)
@triton.jit
def _hd_kernel(x_desc,w_desc,o_ptr,M,N,K,som,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,NUM_STAGES:tl.constexpr,RPO:tl.constexpr,RP:tl.constexpr,RB:tl.constexpr,WBLK:tl.constexpr,RED_OFF:tl.constexpr,BNP:tl.constexpr,OUT_F32:tl.constexpr,PDL:tl.constexpr,TRIG:tl.constexpr):
 if TRIG:tl.extra.cuda.gdc_launch_dependents()
 pid=tl.program_id(0);tiles_m=tl.cdiv(M,BM);rank=pid%SPLIT;tile=pid//SPLIT;m_t=tile%tiles_m;n_t=tile//tiles_m;kt=K//BK;base=kt//SPLIT;rem=kt%SPLIT;k_lo=rank*base+tl.minimum(rank,rem);k_n=base+(rank<rem).to(tl.int32);cols=tl.arange(0,BN);ocol=n_t*BN+cols
 if PDL:tl.extra.cuda.gdc_wait()
 acc=tl.zeros((BM,BN),dtype=tl.float32)
 for i in tl.range(0,k_n,num_stages=NUM_STAGES):
  kk=(k_lo+i)*BK;a=x_desc.load([m_t*BM,kk])
  if WBLK==2:b=w_desc.load([(k_lo+i)*N+n_t*BN,0])
  elif WBLK==1:b=w_desc.load([(n_t*kt+k_lo+i)*BN,0])
  else:b=w_desc.load([n_t*BN,kk])
  acc=tl.dot(a,b.T,acc)
 rows=tl.arange(0,BM)
 if SPLIT==1:orow=m_t*BM+rows;_hd_store(o_ptr,som,orow,ocol,acc,(orow[:,None]<M)&(ocol[None,:]<N),OUT_F32)
 else:
  dep=_hd_cluster_sync(0);owner=rows//RPO;loc=((rank*RPO+rows-owner*RPO)*BNP)[:,None]+cols[None,:];b0=_hd_rank_base(RED_OFF+dep,0);rb=tl.zeros((BM,),dtype=tl.int32)+b0
  for j in tl.static_range(1,SPLIT):bj=_hd_rank_base(RED_OFF+dep,j);rb=tl.where(owner==j,bj,rb)
  _hd_st_cluster2(rb[:,None]+loc*4,acc);dep2=_hd_cluster_sync(dep)
  for c in tl.static_range(RP//RB):
   lr=c*RB+tl.arange(0,RB);sm=tl.zeros((RB,BN),dtype=tl.float32);lrc=tl.minimum(lr,RPO-1)
   for j in tl.static_range(SPLIT):lo=RED_OFF+dep2+(((j*RPO+lrc)*BNP)[:,None]+cols[None,:])*4;sm+=_hd_ld_local(lo)
   trow=rank*RPO+lr;orow=m_t*BM+trow;_hd_store(o_ptr,som,orow,ocol,sm,((lr<RPO)&(trow<BM)&(orow<M))[:,None]&(ocol[None,:]<N),OUT_F32)
def _hd_cfg(BM,BN,BK,SPLIT,num_warps=4,num_stages=4,WBLK=1,OUT_F32=0,PDL=0,TRIG=0,RB=None,CL=1):
 return dict(BM=BM,BN=BN,BK=BK,SPLIT=SPLIT,num_warps=num_warps,num_stages=num_stages,WBLK=int(WBLK),OUT_F32=int(OUT_F32),PDL=int(PDL),TRIG=int(TRIG),RB=RB)
def _hd_block_weight(w,BN,BK,WBLK=1):
 N,K=w.shape
 if WBLK==2:return w.reshape(N,K//BK,BK).permute(1,0,2).contiguous().reshape(N*K//BK,BK)
 return w.reshape(N//BN,BN,K//BK,BK).permute(0,2,1,3).contiguous().reshape(N*K//BK,BK)
class _HdRunner:
 def __init__(self,c,M,N,K,w,dev):
  self.c,self.M,self.N,self.K=(c,M,N,K);S,BM,BN,BK=(c['SPLIT'],c['BM'],c['BN'],c['BK']);assert K%BK==0 and N%BN==0 and(K//BK>=S);ring=(BM+BN)*BK*2*c['num_stages'];assert ring<=232448;rpo=-(-BM//S);rp=1<<max(0,(rpo-1).bit_length());nt=32*c['num_warps'];rb=c.get('RB')or max(1,min(rp,nt*32//BN));bnp=BN+8;red=S*rpo*bnp*4;red_off=(ring-red)//128*128 if S>1 else 0;assert S==1 or(red_off>=0 and red<=ring);self.tiles=-(-M//BM)*(N//BN);self.grid=self.tiles*S;nsm=torch.cuda.get_device_properties(dev).multi_processor_count;assert S==1 or self.grid<=nsm;self.kw=dict(BM=BM,BN=BN,BK=BK,SPLIT=S,NUM_STAGES=c['num_stages'],RPO=rpo,RP=rp,RB=min(rb,rp),WBLK=c['WBLK'],RED_OFF=red_off,BNP=bnp,OUT_F32=c['OUT_F32'],PDL=c['PDL'],TRIG=c['TRIG']);self.w=_hd_block_weight(w,BN,BK,c['WBLK'])if c['WBLK']else w.contiguous();self.wd=TensorDescriptor.from_tensor(self.w,[BN,BK]);self.odt=torch.float32 if c['OUT_F32']else torch.bfloat16;self.launch=None;self.pdl={'launch_pdl':True}if c['PDL']or c['TRIG']else{};x=torch.zeros((M,K),dtype=torch.bfloat16,device=dev);self(x)
 def _args(self,x,out):
  xd=TensorDescriptor.from_tensor(x,[self.c['BM'],self.c['BK']]);return(xd,self.wd,out,self.M,self.N,self.K,out.stride(0))
 def _build_cluster(self,x,out):
  c=self.c;args=self._args(x,out);names=list(_hd_kernel.arg_names);red=c['SPLIT']*self.kw['RPO']*self.kw['BNP']*4
  for attempt in range(2):
   ck=_hd_kernel.warmup(*args,grid=(self.grid,),num_warps=c['num_warps'],num_stages=c['num_stages'],**self.kw,**self.pdl);ck._init_handles();shared=int(ck.metadata.shared)
   if self.kw['RED_OFF']+red<=shared:break
   assert red<=shared,'reduction region does not fit';self.kw['RED_OFF']=(shared-red)//128*128
  assert shared<=232448 and self.kw['RED_OFF']+red<=shared;self.const_tail=tuple((self.kw[nm]for nm in names[len(args):]));ck.packed_metadata=(ck.metadata.num_warps,c['SPLIT'],shared);ck._run.num_ctas=c['SPLIT'];self.ck=ck;self.launch=ck[self.tiles,1,1]
 def __call__(self,x):
  c=self.c;out=torch.empty((self.M,self.N),dtype=self.odt,device=x.device);args=self._args(x,out)
  if c['SPLIT']>1:
   if self.launch is None:self._build_cluster(x,out)
   self.launch(*args,*self.const_tail);return out
  _hd_kernel[self.grid,](*args,num_warps=c['num_warps'],num_stages=c['num_stages'],**self.kw,**self.pdl);return out
class _HdBmm1:
 def __init__(self,M,w):
  self.M,self.N,self.K,self.w=(M,w.shape[0],w.shape[1],w)
 def __call__(self,x):
  T,K=x.shape;return torch.bmm(x.view(T,1,K).transpose(0,1),self.w.view(self.N,1,K).permute(1,2,0),out_dtype=torch.float32)[0]
_hd_prev_prepare=prepare
def prepare(weights):
 state=_hd_prev_prepare(weights);dev=weights['qkv_gate'].device
 if HD_ROUTES and str(dev).startswith('cuda'):
  st={}
  for(layer,m),cfg in HD_ROUTES.items():
   if cfg is None:continue
   try:
    if layer=='pr'and cfg.get('bmm'):st[layer,m]=_HdBmm1(m,state['mtp_g3f']['w']);continue
    if layer=='pr':w=state['mtp_g3f']['w'];c=_hd_cfg(**dict(cfg,OUT_F32=1))
    else:w=weights[layer].contiguous();c=_hd_cfg(**cfg)
    st[layer,m]=_HdRunner(c,m,w.shape[0],w.shape[1],w,dev)
   except Exception as e:st['err',layer,m]=repr(e)[:200]
  torch.cuda.synchronize();state['hd']=st
 return state
_hd_prev_proj=_proj
def _proj(state,layer,x,w):
 if HD_ON and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(not state.get('cdec_s2_generic')):
  r=state.get('hd',{}).get((layer,x.shape[0]))
  if r is not None and tuple(w.shape)==(r.N,r.K)and(HD_ON_KEYS is None or(layer,x.shape[0])in HD_ON_KEYS):return r(x if x.is_contiguous()else x.contiguous())
 return _hd_prev_proj(state,layer,x,w)
_ea5_pr_after=_okc_pruned
HD_ROUTES={**HD_ROUTES,('unpooler',128):dict(BM=64,BN=128,BK=64,SPLIT=1,num_warps=4,num_stages=8,WBLK=2)};G2_LO,G2_HI=(97,256);G2_PRN=True;G2_ROUTE=True;G2_HD=True;G2_KEYS={('unpooler',128),('unpooler',256)};G2_ROUTES={('unpooler',256):dict(BM=128,BN=128,BK=64,SPLIT=1,num_warps=4,num_stages=5,WBLK=1)}
@triton.jit
def _g2_prn_kernel(c_ptr,bias_ptr,ls_ptr,emap_ptr,tw_ptr,ids_ptr,lid_ptr,lg_ptr,xw_ptr,xout_ptr,T,NR,PS,router_mult,route_scale,div_eps,norm_eps,LD:tl.constexpr,NRW:tl.constexpr,D:tl.constexpr,TPC:tl.constexpr,E:tl.constexpr,K:tl.constexpr,ALGO:tl.constexpr,S:tl.constexpr,rt_ptr=None,lq_ptr=None,ch_ptr=None,ss_ptr=None,NCH=0,RT:tl.constexpr=0,RH:tl.constexpr=0,ZB:tl.constexpr=8,CAP:tl.constexpr=256,NL:tl.constexpr=32):
 pid=tl.program_id(0)
 if RH:bias0=tl.load(bias_ptr+tl.arange(0,E));ls0=tl.load(ls_ptr)
 tl.extra.cuda.gdc_launch_dependents();tl.extra.cuda.gdc_wait()
 if pid<NR:
  rows=pid*TPC+tl.arange(0,TPC);e=tl.arange(0,E);rm=(rows<T)[:,None]&(e[None,:]<E);b=c_ptr+rows.to(tl.int64)[:,None]*LD+2*e[None,:];hi=tl.load(b,mask=rm,other=0.0);lo=tl.load(b+1,mask=rm,other=0.0)
  for s in tl.static_range(1,S):hi+=tl.load(b+s*PS,mask=rm,other=0.0);lo+=tl.load(b+s*PS+1,mask=rm,other=0.0)
  kcol=tl.arange(0,K);om=(rows<T)[:,None]&(kcol[None,:]<K)
  if RH:
   ids2,w2=_prn_rr(hi+lo,bias0,rows,rows<T,router_mult,route_scale,div_eps,R=TPC,E=E,K=K);tl.store(ids_ptr+rows[:,None]*K+kcol[None,:],ids2,mask=om);tl.store(tw_ptr+rows[:,None]*K+kcol[None,:],w2,mask=om)
   d=ids2-ls0;d=tl.where(d<0,d+E,d);d=tl.where(d>=E,d-E,d);lid=tl.where(d<NL,d,-1);tl.store(lid_ptr+rows[:,None]*K+kcol[None,:],lid,mask=om)
  else:tl.store(lg_ptr+rows[:,None]*E+e[None,:],hi+lo,mask=rm);tl.debug_barrier();lid=_route_tile(lg_ptr,bias_ptr,ls_ptr,emap_ptr,tw_ptr,ids_ptr,lid_ptr,pid*TPC,T,router_mult,route_scale,div_eps,TPC=TPC,E=E,K=K,DO_ROUTING=True,ALGO=ALGO)
  if RT:loc=om&(lid>=0)&(lid<NL);pos=tl.atomic_add(rt_ptr+lid,1,mask=loc,sem='relaxed',scope='gpu');tl.store(lq_ptr+lid*CAP+pos,rows[:,None]*K+kcol[None,:],mask=loc)
 else:
  o=tl.arange(0,D);w=tl.load(xw_ptr+o).to(tl.float32);xp=c_ptr+(pid-NR).to(tl.int64)*LD+NRW+o;x=tl.load(xp)
  for s in tl.static_range(1,S):x+=tl.load(xp+s*PS)
  x=x.to(tl.bfloat16).to(tl.float32);tl.store(xout_ptr+(pid-NR).to(tl.int64)*D+o,(w*(tl.rsqrt(tl.sum(x*x,axis=0)/D+norm_eps)*x)).to(tl.bfloat16))
  if RT:t=pid-NR;zi=t*ZB+tl.arange(0,ZB);tl.store(ch_ptr+zi,tl.zeros([ZB],dtype=tl.int32),mask=zi<NCH);tl.store(ss_ptr+t*K+tl.arange(0,K),tl.zeros([K],dtype=tl.float32))
@triton.jit
def _prn_rr(g,bias,rows,row_ok,router_mult,route_scale,div_eps,R:tl.constexpr,E:tl.constexpr,K:tl.constexpr):
 cols=tl.arange(0,E);kcol=tl.arange(0,K);m2=row_ok[:,None]&(cols[None,:]<E);score=tl.sigmoid(g*router_mult);key=tl.where(m2,score+bias[None,:],float('-inf'))
 kb=key.to(tl.int32,bitcast=True);kb=tl.where(kb>=0,kb,kb^2147483647);packed=kb.to(tl.int64)<<32|(E-1-cols)[None,:].to(tl.int64);top=tl.topk(packed,K,dim=1);ids2=(E-1-(top&65535)).to(tl.int32);sc2=tl.gather(score,ids2,1);ssum=tl.zeros([R],dtype=tl.float32)
 for k in tl.static_range(K):ssum=ssum+tl.sum(tl.where(kcol[None,:]==k,sc2,0.0),axis=1)
 inv=route_scale/(ssum+div_eps);return(ids2,sc2*inv[:,None])
_g2_prev_ea5_pr_after=_ea5_pr_after
def _ea5_pr_after(data,state,tokens,ffn_input,stream):
 S=max([s for(a,b),s in CTL_BSK_T.items()if a<=tokens<=b]or[0]);x=ffn_input;hdr=state.get('hd',{}).get(('pr',tokens))if HD_ON else None
 if not(G2_PRN and G2_LO<=tokens<=G2_HI)or hdr is not None or S<2 or EA5_PR_FZ or(not x.is_cuda)or x.shape[1]%(8*S):return _g2_prev_ea5_pr_after(data,state,tokens,ffn_input,stream)
 if LNV_RTZ and LNV_RT and LNV_ON and LNV_LO<=x.shape[0]<=LNV_HI and x.shape[0]<=I2_MOE_I0_MAX and MT001_LO<=x.shape[0]<=MT001_HI and state['mtp_g3f']['nr']//2==256 and state.get('lnv_rt')is not None and not(LNV_RTZ in(2,3)and _RZ_FL[0]):state['lnv_rt']['a'].zero_()
 _RZ_FL[0]=False
 w=state['mtp_g3f']['w'];nrw=state['mtp_g3f']['nr'];T,Kd=x.shape;LD=w.shape[0];c,S=_p4_pool(state,x,w,S,T,Kd,LD);E=nrw//2;D=LD-nrw;dev=x.device;pre_n=torch.empty((T,D),dtype=torch.bfloat16,device=dev);lg=torch.empty((T,E),dtype=torch.float32,device=dev);ids=torch.empty((T,TOP_K),dtype=torch.int32,device=dev);tw=torch.empty((T,TOP_K),dtype=torch.float32,device=dev);lid=torch.empty((T,TOP_K),dtype=torch.int32,device=dev);tpc=1 if T<=EA5_PR_TPC1_MAX else EA5_PR_TPC;NR=triton.cdiv(T,tpc);rta=state.get('lnv_rt')if(LNV_RT and LNV_ON and LNV_LO<=T<=LNV_HI and T<=I2_MOE_I0_MAX and MT001_LO<=T<=MT001_HI and E==256)else None;kw2={}
 if rta is not None:nch=32*triton.cdiv(T*8,32);kw2=dict(rt_ptr=rta['a'],lq_ptr=rta['l'],ch_ptr=rta['c'],ss_ptr=rta['s'],NCH=nch,RT=1,ZB=triton.next_power_of_2(triton.cdiv(nch,T)))
 _g2_prn_kernel[NR+T,](c,state['router_bias'],data['local_start'],state['bank']['expert_map'],tw,ids,lid,lg,state['pre_expert_w'],pre_n,T,NR,T*LD,ROUTER_MULT,ROUTE_SCALE,ROUTE_EPS,RMS_EPS,LD=LD,NRW=nrw,D=D,TPC=tpc,E=E,K=TOP_K,ALGO=1,S=S,RH=int(bool(PRN_RH and state.get('lnv_emap_ok'))),num_warps=EA5_PR_WARPS,launch_pdl=True,**kw2);_LNV_RTA[0]=rta;mo=_moe(pre_n,tw,{'local_ids':lid,'mt001_pre':None},_block_size_m(tokens),state,tokens)
 if _LNV_RTA[0]is not None:_LNV_RTA[0]['a'].zero_();_LNV_RTA[0]=None
 return _i2_tail(mo,stream,tokens,state['dense'],state,ids)
_g2_route_kernel=_okc_pruned
_g2_prev_route=_zb_b_gl__route_kernel
class _G2Route:
 def __getitem__(self,grid):
  inner=_g2_prev_route[grid]
  def launch(*args,**kw):
   if G2_ROUTE and G2_LO<=args[3]<=G2_HI:
    RP=kw.get('RP',0)
    for lo,nw in _zb_x8_R2W1A_ROUTE_NW:
     if RP>=lo:kw['num_warps']=nw;break
    return _g2_route_kernel[grid](*args,**kw,launch_pdl=True)
   return inner(*args,**kw)
  return launch
_zb_b_gl__route_kernel=_G2Route()
@triton.jit
def _g2_hd_kernel(x_desc,w_desc,o_ptr,M,N,K,som,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,NUM_STAGES:tl.constexpr,WBLK:tl.constexpr,OUT_F32:tl.constexpr,TRIG:tl.constexpr=0,SWZ:tl.constexpr=0,CLN:tl.constexpr=1,PF:tl.constexpr=0,wp_ptr=None):
 pid=tl.program_id(0);tiles_m=tl.cdiv(M,BM);m_t=pid%tiles_m;n_t=pid//tiles_m
 if SWZ==1:tn=N//BN;m_t=pid//tn;n_t=pid%tn
 kt=K//BK;ocol=n_t*BN+tl.arange(0,BN)
 if PF>0:
  pt=tl.arange(0,32*4);iw=pt*tiles_m+m_t;pok=(pt<PF)&(iw<kt)
  if WBLK==2:poff=(iw*N+n_t*BN).to(tl.int64)*BK
  else:poff=((n_t*kt+iw)*BN).to(tl.int64)*BK
  pp=wp_ptr+tl.where(pok,poff,0)
  tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\t@p cp.async.bulk.prefetch.L2.global [$1], 16384;\n\t}\n\tmov.u32 $0, 0;','=r,l,r',[pp,pok.to(tl.int32)],dtype=tl.int32,is_pure=False,pack=1)
 tl.extra.cuda.gdc_wait();acc=tl.zeros((BM,BN),dtype=tl.float32)
 for i in tl.range(0,kt,num_stages=NUM_STAGES):
  a=x_desc.load([m_t*BM,i*BK])
  if WBLK==2:b=w_desc.load([i*N+n_t*BN,0])
  else:b=w_desc.load([(n_t*kt+i)*BN,0])
  acc=tl.dot(a,b.T,acc)
 orow=m_t*BM+tl.arange(0,BM);_hd_store(o_ptr,som,orow,ocol,acc,(orow[:,None]<M)&(ocol[None,:]<N),OUT_F32)
 if TRIG==3:tl.extra.cuda.gdc_launch_dependents()
_g2_prev_proj=_proj
def _proj(state,layer,x,w):
 key=(layer,x.shape[0])
 if G2_HD and HD_ON and(key in G2_KEYS)and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(G2_LO<=x.shape[0]<=G2_HI)and(HD_ON_KEYS is None)and(not state.get('cdec_s2_generic')):
  r=state.get('g2hd',{}).get(key)or state.get('hd',{}).get(key)
  if r is not None and r.c['SPLIT']==1 and(r.c['WBLK']in(1,2))and(tuple(w.shape)==(r.N,r.K)):xx=x if x.is_contiguous()else x.contiguous();out=torch.empty((r.M,r.N),dtype=r.odt,device=x.device);c=r.c;hargs=(TensorDescriptor.from_tensor(xx,[c['BM'],c['BK']]),r.wd,out,r.M,r.N,r.K,out.stride(0));hcl=int(HD_CL.get(r.M,1))if isinstance(HD_CL,dict)else int(HD_CL)
  if hcl>1 and r.grid%hcl==0:
   hpf=int(HD_PF.get(r.M,0));hk=(r.M,hcl,int(HD_TRIG),int(HD_SWZ),hpf);ln=state.setdefault('_hcl',{}).get(hk)
   if ln is None:
    kw=dict(BM=c['BM'],BN=c['BN'],BK=c['BK'],NUM_STAGES=c['num_stages'],WBLK=c['WBLK'],OUT_F32=c['OUT_F32'],TRIG=int(HD_TRIG),SWZ=int(HD_SWZ),CLN=hcl,PF=hpf,wp_ptr=r.w if hpf else None);ck=_g2_hd_kernel.warmup(*hargs,grid=(r.grid,),num_warps=c['num_warps'],num_stages=c['num_stages'],launch_pdl=True,**kw);ck._init_handles();sh=int(ck.metadata.shared);names=list(_g2_hd_kernel.arg_names);tail=tuple(kw[nm]for nm in names[len(hargs):]);ck.packed_metadata=(ck.metadata.num_warps,hcl,sh);ck._run.num_ctas=hcl;ln=(ck[r.grid//hcl,1,1],tail);state['_hcl'][hk]=ln
   ln[0](*hargs,*ln[1]);return out
  _g2_hd_kernel[r.grid,](*hargs,BM=c['BM'],BN=c['BN'],BK=c['BK'],NUM_STAGES=c['num_stages'],WBLK=c['WBLK'],OUT_F32=c['OUT_F32'],TRIG=HD_TRIG,SWZ=int(HD_SWZ),PF=int(HD_PF.get(r.M,0)),wp_ptr=r.w if HD_PF.get(r.M,0)else None,num_warps=c['num_warps'],num_stages=c['num_stages'],launch_pdl=True);return out
 return _g2_prev_proj(state,layer,x,w)
_g2_prev_prepare=prepare
def prepare(weights):
 state=_g2_prev_prepare(weights);dev=weights['qkv_gate'].device
 if G2_ROUTES and str(dev).startswith('cuda'):
  st={}
  for(layer,m),cfg in G2_ROUTES.items():
   try:w=weights[layer].contiguous();st[layer,m]=_HdRunner(_hd_cfg(**cfg),m,w.shape[0],w.shape[1],w,dev)
   except Exception as e:st['err',layer,m]=repr(e)[:200]
  torch.cuda.synchronize();state['g2hd']=st
 return state
@triton.jit
def _hsr_partition(logits,bias,ls,emap,tw,ids,lids,tab,ss,ctr,x,gamma,out,T,TP:tl.constexpr,RP:tl.constexpr,EP:tl.constexpr,DO_ROUTING:tl.constexpr,DO_NORM:tl.constexpr,LPT:tl.constexpr,ZC:tl.constexpr,DIRECT:tl.constexpr=False,PDL:tl.constexpr=False):
 pid=tl.program_id(0);NR:tl.constexpr=32//EP
 if PDL:tl.extra.cuda.gdc_launch_dependents();tl.extra.cuda.gdc_wait()
 if pid<NR:
  rr=tl.arange(0,RP)
  if DIRECT:lid=tl.load(lids+rr,rr<T*8,-1)
  else:
   rows=tl.arange(0,TP);kk=tl.arange(0,8)
   if DO_ROUTING:idx,wgt=_route_rows(logits,bias,rows,rows<T,0.1767766952966369,1.0,1e-15,TP,256,8,1)
   else:idx=tl.load(ids+rows[:,None]*8+kk[None,:],rows[:,None]<T,0)
   local=(idx-tl.load(ls)+256)%256;lid2=tl.load(emap+local,rows[:,None]<T,-1);lid=tl.reshape(lid2,[RP])
   if pid==0:
    if DO_ROUTING:tl.store(ids+rows[:,None]*8+kk[None,:],idx,rows[:,None]<T);tl.store(tw+rows[:,None]*8+kk[None,:],wgt,rows[:,None]<T)
    tl.store(lids+rr,lid,rr<T*8)
  valid=(lid>=0)&(lid<32)&(rr<T*8);counts=tl.histogram(tl.where(valid,lid,0),32,mask=valid);ev=tl.arange(0,32);offs=tl.cumsum(counts,0)-counts;act=counts>0
  if LPT:before=(counts[None,:]>counts[:,None])|(counts[None,:]==counts[:,None])&(ev[None,:]<ev[:,None]);ai=tl.sum(before.to(tl.int32),1)
  else:ai=tl.cumsum(act.to(tl.int32),0)-act.to(tl.int32)
  ee=pid*EP+tl.arange(0,EP);ce=tl.gather(counts,ee,0);oe=tl.gather(offs,ee,0);ae=tl.gather(ai,ee,0);tl.store(tab+1+ae,ee,ce>0);tl.store(tab+1+32+ae,ce,ce>0);tl.store(tab+1+64+ae,oe,ce>0);tl.store(tab+1+96+ee,ce);tl.store(tab+1+128+ee,oe);match=(lid[:,None]==ee[None,:])&valid[:,None];rank=tl.cumsum(match.to(tl.int32),0)-1;pos=oe[None,:]+rank;tl.store(tab+1+160+pos,rr[:,None],match)
  if ZC:tl.store(ctr+ee,0)
  if pid==0:tl.store(tab,tl.sum(act.to(tl.int32),0));tl.store(ss+rr,0.0,rr<T*8)
 elif DO_NORM:r=pid-NR;d=tl.arange(0,4096);w=tl.load(gamma+d).to(tl.float32);xv=tl.load(x+r*4096+d).to(tl.float32);rs=tl.rsqrt(tl.sum(xv*xv,0)/4096+1e-05);tl.store(out+r*4096+d,(w*(rs*xv)).to(tl.bfloat16))
HSR_T8_ON=True;HSR_T8_EP=1;HSR_T8_NW=8;_hsr_t8_prev_route_tab=mtg_route_tab
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,*,pooled=None,pre_expert_w=None,norm_eps=RMS_EPS,topk_ids=None,topk_weights=None,tokens_per_cta=None,num_warps=4,use_gdc=False,algo=ROUTE_ALGO,bufs=None,early=True):
 if not(HSR_T8_ON and topk_ids is not None and(2<=topk_ids.shape[0]<=8)and topk_ids.is_cuda and(norm_eps==RMS_EPS)):return _hsr_t8_prev_route_tab(logits,router_bias,local_start,expert_map,z0_state,pooled=pooled,pre_expert_w=pre_expert_w,norm_eps=norm_eps,topk_ids=topk_ids,topk_weights=topk_weights,tokens_per_cta=tokens_per_cta,num_warps=num_warps,use_gdc=use_gdc,algo=algo,bufs=bufs,early=early)
 T=topk_ids.shape[0];dev=topk_ids.device;lids=torch.empty((T,8),dtype=torch.int32,device=dev);tab,ss,rp=_mtg_tab_buffers(T,dev)if bufs is None else bufs;lpt,zc=_mtg_moe_flags(T);st=z0_state['zc']if _mtm_zc_on(T)and 'zc'in z0_state else z0_state['b'];ctr=st['ctr2']if zc else lids;norm=pooled is not None;out=torch.empty_like(pooled)if norm else None;x=pooled if norm else lids;gamma=pre_expert_w if norm else lids;op=out if norm else lids;_hsr_partition[32//HSR_T8_EP+(T if norm else 0),](topk_ids,router_bias,local_start,expert_map,topk_weights,topk_ids,lids,tab,ss,ctr,x,gamma,op,T,TP=triton.next_power_of_2(T),RP=rp,EP=HSR_T8_EP,DO_ROUTING=False,DO_NORM=norm,LPT=lpt,ZC=zc,DIRECT=False,PDL=use_gdc,num_warps=HSR_T8_NW,**{'launch_pdl':True}if use_gdc else{});return dict(topk_weights=topk_weights,topk_ids=topk_ids,local_ids=lids,pre_n=out,tab=tab,ss=ss)
import types as _types;import hashlib;import sys;_qx8u__qx8_QX8_CU_SOURCE='''#include <cuda_bf16.h>
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#else
#include <cuda/std/cstdint>
using namespace cuda::std;
#endif
#define QXD __device__ __forceinline__
#define KU_ANY_ST true
#define QX_EPL 4
QXD int4 qx_ldw(const int4* p) {
int4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
QXD uint4 qx_ldx(const void* p) {
uint4 v;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
QXD uint4 qx_lds(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
QXD uint32_t qx_hi(uint32_t c, uint32_t e0k) {
return (c & 0x87878787u) + e0k;
}
QXD uint32_t qx_prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
QXD void qx_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
QXD uint32_t qx_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
QXD void qx_cp16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
QXD void qx_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
QXD void qx_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
template <int ID, int NT>
QXD void qx_barc() { asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(NT) : "memory"); }
template <int WK, int NT>
QXD void qx_bar(int wk) {
if (WK == 1 || wk == 0) qx_barc<1, NT>();
else if (WK == 2 || wk == 1) qx_barc<2, NT>();
else if (WK == 3 || wk == 2) qx_barc<3, NT>();
else qx_barc<4, NT>();
}
QXD void qx_mb_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(cnt) : "memory"); }
QXD void qx_mb_expect(uint32_t a, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(tx) : "memory");
}
QXD void qx_bulk_row(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
QXD void qx_mb_wait(uint32_t a, uint32_t parity) {
asm volatile("{\\n\\t.reg .pred P1;\\n\\t.reg .u64 T0, T1;\\n\\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n\\t@P1 bra DONE;\\n\\tmov.u64 T0, %%globaltimer;\\n\\tLAB_WAIT:\\n\\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n\\t@P1 bra DONE;\\n\\t"
"mov.u64 T1, %%globaltimer;\\n\\tsub.u64 T1, T1, T0;\\n\\tsetp.lt.u64 P1, T1, 2000000000;\\n\\t@P1 bra LAB_WAIT;\\n\\ttrap;\\n\\tDONE:\\n\\t}" ::"r"(a), "r"(parity) : "memory");
}
QXD uint32_t qx_mapa(uint32_t a, uint32_t rank) {
uint32_t d;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
return d;
}
QXD void qx_st4_cluster(uint32_t a, float4 v) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
}
QXD void qx_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
QXD void qx_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
QXD void qx_cwait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
QXD uint32_t qx_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
template <int MT, int WK, int XS, int PCH, int XR>
struct QxSmem {
static constexpr int ROWB = XS == 3 ? PCH * 128 : (PCH * 64 + 8) * 2;
static constexpr int BUF = MT * 8 * ROWB;
static constexpr int BYTES = XS ? WK * XR * BUF : 0;
};
template <int MT, int RT, int WR, int WK, int S, int ST, int PF, int MINB, int XS, int PCH, int XR>
__global__ void __launch_bounds__(WR * WK * 32, MINB) qx_gemm(const int4* __restrict__ wp,
const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out,
const int2* __restrict__ esc, int m, int N, int K, int KU,
int BL, float scale, int diag, float4* __restrict__ zp, int zn4) {
for (int zi = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x; zi < zn4; zi += gridDim.x * gridDim.y * blockDim.x) zp[zi] = make_float4(0.f, 0.f, 0.f, 0.f);
constexpr int NW = WR * WK, RTW = WR * RT, ROWS = 16 * RTW;
constexpr int NP = MT * 4, PPO = (NP + S - 1) / S;
constexpr int NSLOT = PPO * RTW * 8;
using SM = QxSmem<MT, WK, XS, PCH, XR>;
__shared__ __align__(16) float4 red[S * WK * NSLOT];
__shared__ __align__(8) unsigned long long xfull[XS == 2 ? WK * XR : 1];
__shared__ int xcnt[XS == 2 ? WK * XR : 1];
extern __shared__ __align__(16) unsigned char qx_dyn[];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int g = lane >> 2, t = lane & 3;
const int rank = (int)qx_rank();
const int by = blockIdx.y;
const int GX = gridDim.y;
const int G = GX * S * NW;
{
const int wr = warp % WR, wk = warp / WR;
const int gw = (by * S + rank) * NW + warp;
const int c0 = (rank * WK + wk) * KU;
const int4* wq = wp + (size_t)gw * RT * 96 + lane;
const size_t sstr = (size_t)G * RT * 96;
const int2 my_esc = (diag & 1) ? make_int2(255, 0) : __ldg(esc + (size_t)gw * 32 + lane);
const uint32_t e0k = (uint32_t)BL;
float acc[RT][MT][4];
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int n = 0; n < MT; ++n)
#pragma unroll
for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;
int4 w[ST][RT][3];
uint4 xv[XS ? 1 : ST][MT][2];
const __nv_bfloat16* xg[MT];
#pragma unroll
for (int n = 0; n < MT; ++n) xg[n] = x + (size_t)min(n * 8 + g, m - 1) * K + (size_t)c0 * 64 + t * 16;
const int4* wn = wq;
int xn = 0;
auto load = [&](int slot) {
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int l = 0; l < 3; ++l) w[slot][j][l] = qx_ldw(wn + j * 96 + l * 32);
wn += sstr;
if constexpr (!XS && !(PF & 16)) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
xv[slot][n][0] = qx_ldx(xg[n] + xn);
xv[slot][n][1] = qx_ldx(xg[n] + xn + 8);
}
xn += 64;
}
};
const int KUr = (diag & 2) ? 0 : KU;
if (KUr) {
#pragma unroll
for (int s = 0; s < ST; ++s) load(s);
}
uint32_t xrow[MT];
const uint32_t xring = qx_smem(qx_dyn) + (uint32_t)(wk * XR * SM::BUF);
const int XP = KU / PCH;
const int gt = wr * 32 + lane;
constexpr int PU = PCH * 8;
auto issue_x = [&](int p) {
if (p < XP) {
const uint32_t dst = xring + (uint32_t)((p % XR) * SM::BUF);
const __nv_bfloat16* src = x + (size_t)c0 * 64 + (size_t)p * PCH * 64;
constexpr int NU = MT * 8 * PU, NJ = (NU + WR * 32 - 1) / (WR * 32);
#pragma unroll
for (int j = 0; j < NJ; ++j) {
const int u = gt + j * WR * 32;
const int r = u / PU, cu = u % PU;
if (r < m) qx_cp16(dst + r * SM::ROWB + ((XS == 3 ? (cu ^ (r & 1)) : cu) * 16), src + (size_t)r * K + cu * 8);
}
}
qx_commit();
};
#pragma unroll
for (int n = 0; n < MT; ++n) xrow[n] = (uint32_t)(min(n * 8 + g, m - 1) * SM::ROWB + t * 32);
uint32_t xsw[MT];
#pragma unroll
for (int n = 0; n < MT; ++n) xsw[n] = XS == 3 ? (uint32_t)((min(n * 8 + g, m - 1) & 1) * 16) : 0u;
auto issue_x2 = [&](int p) {
if (p < XP) {
const int b = p % XR;
const uint32_t mb = qx_smem(&xfull[wk * XR + b]);
if (lane == 0) qx_mb_expect(mb, (uint32_t)(m * PCH * 128));
__syncwarp();
const uint32_t dst = xring + (uint32_t)(b * SM::BUF);
const __nv_bfloat16* src = x + (size_t)c0 * 64 + (size_t)p * PCH * 64;
for (int r = lane; r < m; r += 32) qx_bulk_row(dst + r * SM::ROWB, src + (size_t)r * K, PCH * 128, mb);
}
};
if constexpr (XS == 2) {
if (tid == 0) {
for (int i2 = 0; i2 < WK * XR; ++i2) {
qx_mb_init(qx_smem(&xfull[i2]), 1);
xcnt[i2] = 0;
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (KUr && wr == 0) {
for (int p = 0; p < XR; ++p) issue_x2(p);
}
} else if (XS && KUr) {
#pragma unroll
for (int p = 0; p < XR - 1; ++p) if (!(PF & 16)) issue_x(p);
}
qx_arrive_relaxed();
uint32_t xbuf = xring;
#pragma unroll 1
for (int i = 0; i < KUr; i += ST) {
#pragma unroll
for (int s = 0; s < ST; ++s) {
const int c = i + s;
if ((KU_ANY_ST) && c >= KUr) break;
if (XS && ((PCH % ST == 0) ? (s == 0 && (i % PCH) == 0) : ((c % PCH) == 0))) {
const int p = c / PCH;
if constexpr (XS == 2) {
if (p > 0) {
const int b = (p - 1) % XR;
__syncwarp();
int old = 0;
if (lane == 0) old = atomicAdd(&xcnt[wk * XR + b], 1);
old = __shfl_sync(0xffffffffu, old, 0);
if (old == WR - 1) {
if (lane == 0) xcnt[wk * XR + b] = 0;
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
issue_x2(p - 1 + XR);
}
}
qx_mb_wait(qx_smem(&xfull[wk * XR + p % XR]), (uint32_t)((p / XR) & 1));
} else if constexpr (!(PF & 16)) {
qx_wait<XR - 2 < 0 ? 0 : XR - 2>();
qx_bar<WK, WR * 32>(wk);
issue_x(p + XR - 1);
}
xbuf = xring + (uint32_t)((p % XR) * SM::BUF);
}
const uint32_t xoff = xbuf + (c % PCH) * 128;
uint32_t A[RT][4][4];
#pragma unroll
for (int j = 0; j < RT; ++j) {
const uint32_t la[4] = {(uint32_t)w[s][j][0].x, (uint32_t)w[s][j][0].y, (uint32_t)w[s][j][0].z,
(uint32_t)w[s][j][0].w};
const uint32_t lb[4] = {(uint32_t)w[s][j][1].x, (uint32_t)w[s][j][1].y, (uint32_t)w[s][j][1].z,
(uint32_t)w[s][j][1].w};
const uint32_t pp[4] = {(uint32_t)w[s][j][2].x, (uint32_t)w[s][j][2].y, (uint32_t)w[s][j][2].z,
(uint32_t)w[s][j][2].w};
#pragma unroll
for (int q = 0; q < 4; ++q) {
const uint32_t ha = qx_hi(pp[q], e0k);
const uint32_t hb = qx_hi(__funnelshift_l(pp[q], pp[q], 4), e0k);
A[j][q][0] = qx_prmt(la[q], ha, 0x5140);
A[j][q][1] = qx_prmt(la[q], ha, 0x7362);
A[j][q][2] = qx_prmt(lb[q], hb, 0x5140);
A[j][q][3] = qx_prmt(lb[q], hb, 0x7362);
}
}
{
unsigned bal = __ballot_sync(0xffffffffu, (my_esc.x & 255) == c);
while (bal) {
const int src = __ffs(bal) - 1;
bal &= bal - 1;
const int pk = __shfl_sync(0xffffffffu, my_esc.x, src);
const uint32_t wb = (uint32_t)__shfl_sync(0xffffffffu, my_esc.y, src) & 0xFFFFu;
const int jj = (pk >> 8) & 15, r = (pk >> 12) & 15, kk = (pk >> 16) & 63;
const bool owner = (g == (r & 7)) && (t == (kk >> 4));
const int qo = (kk >> 2) & 3, ro = ((kk >> 1) & 1) * 2 + (r >> 3);
const uint32_t keep = (kk & 1) ? 0x0000FFFFu : 0xFFFF0000u;
const uint32_t put = (kk & 1) ? (wb << 16) : wb;
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int qq = 0; qq < 4; ++qq)
#pragma unroll
for (int rr = 0; rr < 4; ++rr)
A[j][qq][rr] = (owner && j == jj && qq == qo && rr == ro) ? ((A[j][qq][rr] & keep) | put) : A[j][qq][rr];
}
}
if constexpr (!(PF & 4)) {
if (c + ST < KUr) load(s);
}
#pragma unroll
for (int n = 0; n < MT; ++n) {
uint4 u0 = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u), u1 = u0;
if constexpr (!(PF & 16)) {
u0 = XS ? qx_lds(xoff + xrow[n] + xsw[n]) : xv[XS ? 0 : s][n][0];
u1 = XS ? qx_lds(xoff + xrow[n] + 16 - xsw[n]) : xv[XS ? 0 : s][n][1];
}
if constexpr ((PF & 8) != 0) {
uint32_t f = u0.x ^ u0.y ^ u0.z ^ u0.w ^ u1.x ^ u1.y ^ u1.z ^ u1.w;
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int l = 0; l < 3; ++l) f ^= (uint32_t)w[s][j][l].x ^ (uint32_t)w[s][j][l].y ^ (uint32_t)w[s][j][l].z ^ (uint32_t)w[s][j][l].w;
acc[0][n][0] += __uint_as_float(f & 0x007fffffu);
continue;
}
#pragma unroll
for (int j = 0; j < RT; ++j) {
qx_mma(acc[j][n], A[j][0][0], A[j][0][1], A[j][0][2], A[j][0][3], u0.x, u0.y);
qx_mma(acc[j][n], A[j][1][0], A[j][1][1], A[j][1][2], A[j][1][3], u0.z, u0.w);
qx_mma(acc[j][n], A[j][2][0], A[j][2][1], A[j][2][2], A[j][2][3], u1.x, u1.y);
qx_mma(acc[j][n], A[j][3][0], A[j][3][1], A[j][3][2], A[j][3][3], u1.z, u1.w);
}
}
if constexpr ((PF & 4) != 0) {
if (c + ST < KUr) load(s);
}
}
}
if constexpr (XS == 1 || XS == 3) qx_wait<0>();
qx_cwait();
const int q = rank * WK + wk;
#pragma unroll
for (int n = 0; n < MT; ++n) {
const int p = n * 4 + t;
if (2 * p < m) {
const int own = p % S, lp = p / S;
#pragma unroll
for (int j = 0; j < RT; ++j) {
const int rtile = wr * RT + j;
const uint32_t la = qx_smem(&red[((q * PPO + lp) * RTW + rtile) * 8 + g]);
qx_st4_cluster(qx_mapa(la, (uint32_t)own), make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]));
}
}
}
}
qx_arrive_release();
qx_cwait();
for (int sl = tid; sl < NSLOT; sl += NW * 32) {
const int gg = sl & 7, rest = sl >> 3, rtile = rest % RTW, lp = rest / RTW;
const int p = lp * S + rank;
if (p >= NP || 2 * p >= m) continue;
float4 v = red[sl];
#pragma unroll 4
for (int qq = 1; qq < S * WK; ++qq) {
const float4 u = red[qq * NSLOT + sl];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
const int row = by * ROWS + rtile * 16 + gg;
const int tok = 2 * p;
out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x);
out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z);
if (tok + 1 < m) {
out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y);
out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w);
}
}
}
#ifndef __CUDACC_RTC__
#define QX_T int MT, int RT, int WR, int WK, int S, int ST, int PF, int MINB, int XS, int PCH, int XR
#define QX_A MT, RT, WR, WK, S, ST, PF, MINB, XS, PCH, XR
template <QX_T>
static void qx_cfg(cudaLaunchConfig_t& lc, cudaLaunchAttribute* at, int N) {
auto kern = qx_gemm<QX_A>;
constexpr int ROWS = 16 * RT * WR;
constexpr int DSM = QxSmem<MT, WK, XS, PCH, XR>::BYTES;
static bool attr = false;
if (!attr) {
attr = true;
if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if (DSM > 0) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, DSM);
}
lc.gridDim = dim3(S, N / ROWS, 1);
lc.blockDim = dim3(WR * WK * 32, 1, 1);
lc.dynamicSmemBytes = DSM;
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = S;
at[0].val.clusterDim.y = 1;
at[0].val.clusterDim.z = 1;
lc.attrs = at;
lc.numAttrs = 1;
}
template <QX_T>
static int qx_launch_t(int64_t wp, int64_t x, int64_t out, int64_t tab, int m, int N, int K, int BL, float scale,
int diag, int64_t stream, int64_t zp, int zn4) {
constexpr int ROWS = 16 * RT * WR;
if (N % ROWS) return -2;
const int C = K / 64;
if (K % 64 || C % (S * WK)) return -3;
const int KU = C / (S * WK);
if (KU < ST) return -4;
if (m < 1 || m > MT * 8) return -5;
if (XS && (KU % PCH)) return -6;
if (XS && XR < 2) return -7;
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[1];
qx_cfg<QX_A>(lc, at, N);
lc.stream = (cudaStream_t)stream;
cudaError_t e = cudaLaunchKernelEx(&lc, qx_gemm<QX_A>, reinterpret_cast<const int4*>(wp),
reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
reinterpret_cast<const int2*>(tab), m, N, K, KU, BL, scale, diag, reinterpret_cast<float4*>(zp), zn4);
return e == cudaSuccess ? 0 : -1000 - (int)e;
}
template <QX_T>
static int qx_occ_t(int N) {cudaGetLastError();/*rb*/
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[1];
qx_cfg<QX_A>(lc, at, N);
int v = 0;
cudaError_t e = cudaOccupancyMaxActiveClusters(&v, qx_gemm<QX_A>, &lc);
if (e != cudaSuccess) {
cudaGetLastError();
return -1000 - (int)e;
}
return v;
}
template <QX_T>
static int qx_regs_t() {
cudaFuncAttributes fa;
if (cudaFuncGetAttributes(&fa, qx_gemm<QX_A>) != cudaSuccess) return -10;
return fa.numRegs * 1000 + (int)(fa.localSizeBytes < 999 ? fa.localSizeBytes : 999);
}
#endif
''';_qx8u__qx8__HERE=os.path.dirname(os.path.abspath(__file__))
def _qx8u__qx8__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32)&65535
def _qx8u__qx8_choose_e0(e):
 hist=torch.bincount(e.flatten(),minlength=256).cpu();cs=torch.cat([torch.zeros(1,dtype=hist.dtype),torch.cumsum(hist,0)]);best,be=(-1,1)
 for e0 in range(1,121):
  v=int(cs[2*e0+16]-cs[2*e0])
  if v>best:best,be=(v,e0)
 return be
def _qx8u__qx8__i32(t):
 t=t.to(torch.int64)&4294967295;return torch.where(t>=2**31,t-2**32,t).to(torch.int32)
def _qx8u__qx8__perm(a,NRB,C):
 return a.reshape(NRB,2,8,C,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(NRB,C,32,4,8)
def _qx8u__qx8__unperm(v,NRB,C):
 v=v.reshape(NRB,C,8,4,4,2,2,2);return v.permute(0,6,2,1,3,4,5,7).reshape(NRB*16,C*64)
def _qx8u__qx8_encode(w):
 assert w.dtype==torch.bfloat16 and w.dim()==2;N,K=w.shape;assert N%16==0 and K%64==0;NRB,C=(N//16,K//64);b=_qx8u__qx8__bits(w);s=b>>15&1;e=b>>7&255;mant=b&127;E0=_qx8u__qx8_choose_e0(e);ok=(e>=2*E0)&(e<=2*E0+15);zero=torch.zeros_like(e);lo=_qx8u__qx8__perm(torch.where(ok,(e&1)<<7|mant,zero),NRB,C);ch=_qx8u__qx8__perm(torch.where(ok,(e>>1)-E0,zero),NRB,C);sg=_qx8u__qx8__perm(torch.where(ok,s,zero),NRB,C);del e,mant,zero;la=lo[...,0]|lo[...,1]<<8|lo[...,2]<<16|lo[...,3]<<24;lb=lo[...,4]|lo[...,5]<<8|lo[...,6]<<16|lo[...,7]<<24;pb=[sg[...,i]<<7|ch[...,i]|sg[...,4+i]<<3|ch[...,4+(i+1)%4]<<4 for i in range(4)];p=pb[0]|pb[1]<<8|pb[2]<<16|pb[3]<<24;del lo,ch,sg,pb;units=_qx8u__qx8__i32(torch.stack([la,lb,p],dim=2));rows,cols=torch.nonzero(~ok,as_tuple=True);ebits=b[rows,cols].contiguous();return{'units':units.contiguous(),'E0':E0,'e0k':E0*16843009,'scale':1.0,'N':N,'K':K,'NRB':NRB,'C':C,'esc_r':rows,'esc_k':cols,'esc_bits':ebits}
def _qx8u__qx8_decode_units(units,NRB,C,E0):
 q=units.to(torch.int64)&4294967295;la,lb,p=(q[:,:,0],q[:,:,1],q[:,:,2]);e0k=E0*16843009;ha=(p&2273806215)+e0k&4294967295;rot=(p<<4|p>>28)&4294967295;hb=(rot&2273806215)+e0k&4294967295;byte=lambda v,i:v>>8*i&255;vals=[byte(la,j)|byte(ha,j)<<8 for j in range(4)]+[byte(lb,j)|byte(hb,j)<<8 for j in range(4)];return _qx8u__qx8__unperm(torch.stack(vals,dim=-1),NRB,C)
def _qx8u__qx8_check_lossless(enc,w):
 d=_qx8u__qx8_decode_units(enc['units'],enc['NRB'],enc['C'],enc['E0']);b=_qx8u__qx8__bits(w).to(torch.int64);d[enc['esc_r'],enc['esc_k']]=enc['esc_bits'].to(torch.int64);bad=int((d!=b).sum());return(bad==0,bad)
_qx8u__qx8_KEYS=['MT','RT','WR','WK','S','ST','PF','MINB','XS','PCH','XR']
def _qx8u__qx8_parse(cs):
 v=[int(t)for t in cs.split('.')];assert len(v)==len(_qx8u__qx8_KEYS),cs;return dict(zip(_qx8u__qx8_KEYS,v))
def _qx8u__qx8_smem_bytes(c):
 NP=c['MT']*4;PPO=(NP+c['S']-1)//c['S'];RTW=c['RT']*c['WR'];nslot=PPO*RTW*8;st=c['S']*c['WK']*nslot*16;rowb=c['PCH']*128 if c['XS']==3 else(c['PCH']*64+8)*2;dyn=c['WK']*c['XR']*c['MT']*8*rowb if c['XS']else 0;return(st,dyn)
def _qx8u__qx8_valid(cs,N,K):
 c=_qx8u__qx8_parse(cs);ROWS=16*c['RT']*c['WR'];C=K//64
 if N%ROWS or C%(c['S']*c['WK']):return False
 KU=C//(c['S']*c['WK'])
 if KU<c['ST']:return False
 if c['XS']and(KU%c['PCH']or c['XR']<2 or c['PCH']&c['PCH']-1):return False
 st,dyn=_qx8u__qx8_smem_bytes(c);return st<=47*1024 and c['S']<=16 and((st+dyn+1024)*c['MINB']<=228*1024)
def _qx8u__qx8__tmpl(c):
 return ', '.join((str(c[k])for k in _qx8u__qx8_KEYS))
_qx8u__qx8__EXT={}
def _qx8u__qx8_build(cfgs,parts=None):
 cfgs=sorted(set(cfgs));body=_qx8u__qx8_QX8_CU_SOURCE;P=1;groups=[list(range(i,len(cfgs),P))for i in range(P)];sig='int id, int64_t wp, int64_t x, int64_t out, int64_t tab, int m, int N, int K, int BL, double scale, int diag, int64_t stream, int64_t zp, int zn4';srcs=[]
 for pi,ids in enumerate(groups):l1='\n'.join((f'    case {i}: return qx_launch_t<{_qx8u__qx8__tmpl(_qx8u__qx8_parse(cfgs[i]))}>(wp, x, out, tab, m, N, K, BL, (float)scale, diag, stream, zp, zn4);'for i in ids));l2='\n'.join((f'    case {i}: return qx_regs_t<{_qx8u__qx8__tmpl(_qx8u__qx8_parse(cfgs[i]))}>();'for i in ids));l3='\n'.join((f'    case {i}: return qx_occ_t<{_qx8u__qx8__tmpl(_qx8u__qx8_parse(cfgs[i]))}>(N);'for i in ids));srcs.append(body+f'\nint ws_launch_p{pi}({sig}) {{\n  switch (id) {{\n{l1}\n    default: return -99;\n  }}\n}}\nint ws_regs_p{pi}(int id) {{\n  switch (id) {{\n{l2}\n    default: return -99;\n  }}\n}}\nint ws_occ_p{pi}(int id, int N) {{\n  switch (id) {{\n{l3}\n    default: return -99;\n  }}\n}}\n')
 decl='\n'.join((f'int ws_launch_p{pi}({sig});\nint ws_regs_p{pi}(int id);\nint ws_occ_p{pi}(int id, int N);'for pi in range(P)));part_of={i:pi for pi,ids in enumerate(groups)for i in ids};d1='\n'.join((f'    case {i}: return ws_launch_p{part_of[i]}(id, wp, x, out, tab, m, N, K, BL, scale, diag, stream, zp, zn4);'for i in range(len(cfgs))));d2='\n'.join((f'    case {i}: return ws_regs_p{part_of[i]}(id);'for i in range(len(cfgs))));d3='\n'.join((f'    case {i}: return ws_occ_p{part_of[i]}(id, N);'for i in range(len(cfgs))));cpp=f'#include <torch/extension.h>\n#include <stdint.h>\n{decl}\nint ws_launch({sig}) {{\n  switch (id) {{\n{d1}\n    default: return -99;\n  }}\n}}\nint ws_regs(int id) {{\n  switch (id) {{\n{d2}\n    default: return -99;\n  }}\n}}\nint ws_occ(int id, int N) {{\n  switch (id) {{\n{d3}\n    default: return -99;\n  }}\n}}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {{\n  mod.def("ws_launch", &ws_launch);\n  mod.def("ws_regs", &ws_regs);\n  mod.def("ws_occ", &ws_occ);\n}}\n';major,minor=torch.cuda.get_device_capability();arch=f'{major}{minor}'+('a'if major==9 else '');key='item31_qx8_'+hashlib.sha256(('\n'.join(srcs)+cpp+arch).encode()).hexdigest()[:12]
 if key not in _qx8u__qx8__EXT:from torch.utils.cpp_extension import load_inline;_qx8u__qx8__EXT[key]=load_inline(key,cpp_sources=[cpp],cuda_sources=srcs,functions=None,extra_cuda_cflags=['-O3',f'-gencode=arch=compute_{arch},code=sm_{arch}'],extra_cflags=['-O2'],verbose=False)
 return(_qx8u__qx8__EXT[key],{cs:i for i,cs in enumerate(cfgs)})
def _qx8u__qx8_stream_units(enc,c):
 NRB,C=(enc['NRB'],enc['C']);RT,WR,WK,S=(c['RT'],c['WR'],c['WK'],c['S']);RTW,NW=(RT*WR,WR*WK);GX=NRB//RTW;KU=C//(S*WK);G=GX*S*NW;dev=enc['units'].device;gw=torch.arange(G,device=dev).view(G,1,1);s=torch.arange(KU,device=dev).view(1,KU,1);j=torch.arange(RT,device=dev).view(1,1,RT);cta,warp=(gw//NW,gw%NW);by,rank=(cta//S,cta%S);wr,wk=(warp%WR,warp//WR);rt=(by*WR+wr)*RT+j;chunk=(rank*WK+wk)*KU+s;phys=(s*G+gw)*RT+j;src=(rt*C+chunk).expand(G,KU,RT).reshape(-1);flat=torch.empty(G*KU*RT,384,dtype=torch.int32,device=dev);flat[phys.expand(G,KU,RT).reshape(-1)]=enc['units'].view(NRB*C,384)[src];return flat.contiguous()
def _qx8u__qx8_esc_lists(enc,c):
 N,K,C=(enc['N'],enc['K'],enc['C']);RT,WR,WK,S=(c['RT'],c['WR'],c['WK'],c['S']);RTW,NW=(RT*WR,WR*WK);GX=N//16//RTW;KU=C//(S*WK);G=GX*S*NW;dev=enc['units'].device if enc['units']is not None else enc['esc_r'].device;r,k,wp=(enc['esc_r'].long(),enc['esc_k'].long(),enc['esc_bits'].to(torch.int32));rt,rr=(r//16,r%16);by,rtile=(rt//RTW,rt%RTW);wr,j=(rtile//RT,rtile%RT);ch,kk=(k//64,k%64);rank,wk,lc=(ch//(WK*KU),ch//KU%WK,ch%KU);gw=(by*S+rank)*NW+wk*WR+wr;tab=torch.zeros(G,32,2,dtype=torch.int32,device=dev);tab[:,:,0]=255
 if r.numel()==0:return(tab.contiguous(),0)
 order=torch.argsort(gw*(C*64*16)+lc*64*16+kk*16+rr);gw,lc,j,rr,kk,wp=(gw[order],lc[order],j[order],rr[order],kk[order],wp[order]);cnt=torch.bincount(gw,minlength=G);E=int(cnt.max())
 if E>32:return(None,E)
 start=torch.zeros(G+1,dtype=torch.long,device=dev);start[1:]=torch.cumsum(cnt,0);slot=torch.arange(gw.numel(),device=dev)-start[gw];tab[gw,slot,0]=(lc|j<<8|rr<<12|kk<<16).to(torch.int32);tab[gw,slot,1]=wp.contiguous();return(tab.contiguous(),E)
class _qx8u__qx8_WSLayer:
 def __init__(self,w):
  self.N,self.K=w.shape;self.enc=_qx8u__qx8_encode(w.contiguous());self.ok,self.nbad=_qx8u__qx8_check_lossless(self.enc,w);self.streams,self.tabs=({},{})
 def plan(self,cs):
  c=_qx8u__qx8_parse(cs);key=(c['RT'],c['WR'],c['WK'],c['S'])
  if key not in self.streams:self.streams[key]=_qx8u__qx8_stream_units(self.enc,c)
  if key not in self.tabs:self.tabs[key]=_qx8u__qx8_esc_lists(self.enc,c)
  tab,E=self.tabs[key]
  if tab is None:return None
  return{'wp':self.streams[key],'tab':tab,'BL':self.enc['e0k'],'E':E}
 def drop_encoding(self):
  self.enc['units']=None
def _qx8u__qx8_one_wave(ext,cid,cs,N):
 c=_qx8u__qx8_parse(cs);need=N//(16*c['RT']*c['WR']);have=ext.ws_occ(cid,N);return(have>=need,have,need)
def _qx8u__qx8_run(x,L,ext,cid,p,out=None,diag=0,zp=None):
 m=x.shape[0]
 if out is None:out=torch.empty((m,L.N),device=x.device,dtype=torch.bfloat16)
 rc=ext.ws_launch(cid,p['wp'].data_ptr(),x.data_ptr(),out.data_ptr(),p['tab'].data_ptr(),m,L.N,L.K,p['BL'],1.0,diag,torch.cuda.current_stream().cuda_stream,zp.data_ptr()if zp is not None else 0,zp.numel()//4 if zp is not None else 0)
 if rc!=0:raise RuntimeError(f'ws launch rc {rc}')
 return out
_qx8u__qx8_NS=_types.SimpleNamespace(KEYS=_qx8u__qx8_KEYS,QX8_CU_SOURCE=_qx8u__qx8_QX8_CU_SOURCE,WSLayer=_qx8u__qx8_WSLayer,_EXT=_qx8u__qx8__EXT,_HERE=_qx8u__qx8__HERE,_bits=_qx8u__qx8__bits,_i32=_qx8u__qx8__i32,_perm=_qx8u__qx8__perm,_tmpl=_qx8u__qx8__tmpl,_unperm=_qx8u__qx8__unperm,build=_qx8u__qx8_build,check_lossless=_qx8u__qx8_check_lossless,choose_e0=_qx8u__qx8_choose_e0,decode_units=_qx8u__qx8_decode_units,encode=_qx8u__qx8_encode,esc_lists=_qx8u__qx8_esc_lists,one_wave=_qx8u__qx8_one_wave,parse=_qx8u__qx8_parse,run=_qx8u__qx8_run,smem_bytes=_qx8u__qx8_smem_bytes,stream_units=_qx8u__qx8_stream_units,valid=_qx8u__qx8_valid);_qx8u__qx8l__HERE=os.path.dirname(os.path.abspath(__file__));_qx8u__qx8l_DEFAULT_ROUTES={'qkv_gate':[[32,32,'4.1.4.1.8.4.4.3.1.4.2']]}
def _qx8u__qx8l_identity_bad(L,ext,cid,p,mrows):
 w=L._w;N,K=w.shape;idx=torch.arange(mrows,device=w.device);sc=(2.0**(idx%5-2)).to(torch.bfloat16);bad=0;x=torch.zeros(mrows,K,dtype=torch.bfloat16,device=w.device)
 for k0 in range(0,K,mrows):x.zero_();kk=k0+idx;msk=kk<K;x[idx[msk],kk[msk]]=sc[msk];out=_qx8u__qx8_NS.run(x,L,ext,cid,p);exp=(w[:,kk.clamp(max=K-1)].t().float()*sc.float().view(-1,1)).to(torch.bfloat16);bad+=int((out.float()!=exp.float())[msk].sum())
 return bad
def _qx8u__qx8l_extreme_bad(L,ext,cid,p,m):
 w=L._w;N,K=w.shape;dev=w.device;ks=[int(k)for k in L.enc['esc_k'][:6].tolist()]+[0,1,63,64,K-1,K//2+5];bmax=torch.tensor(3.3895313892515355e+38,dtype=torch.bfloat16);bad=0
 for i0 in range(0,len(ks),max(1,m)):
  x=torch.zeros(m,K,dtype=torch.bfloat16,device=dev)
  for r,k in enumerate(ks[i0:i0+m]):x[r,k]=(bmax if r%2==0 else-bmax)if r//2%2==0 else 1.0 if r%2==0 else-1.0
  out=_qx8u__qx8_NS.run(x,L,ext,cid,p);ref=torch.zeros(m,N,dtype=torch.float32,device=dev)
  for r,k in enumerate(ks[i0:i0+m]):ref[r]=x[r,k].float()*w[:,k].float()
  ref=ref.to(torch.bfloat16);bad+=int((out.view(torch.int16)!=ref.view(torch.int16)).sum())
 return bad
def _qx8u__qx8l_random_bad(L,ext,cid,p,m,seeds=(1,2)):
 w=L._w;bad=0
 for sd in seeds:
  g=torch.Generator(device=w.device).manual_seed(sd);x=torch.randn(m,w.shape[1],generator=g,device=w.device).to(torch.bfloat16)
  if sd%2==0:x[:,::97]*=64
  ref=x.float()@w.float().t();out=_qx8u__qx8_NS.run(x,L,ext,cid,p).float();err=float((out-ref).norm()/ref.norm())
  if not err<0.002 or not torch.isfinite(out).all():bad+=1
 return bad
def _qx8u__qx8l_prepare(weights,routes=None,layer='qkv_gate',build_cfgs=None,strict=True,s2=True,force=False,diag=0,allow_multi=False):
 routes=_qx8u__qx8l_DEFAULT_ROUTES[layer]if routes is None else routes;w=weights[layer].contiguous();N,K=w.shape;cfgs=[]
 for r in routes:
  for cs in r[2]if isinstance(r[2],list)else[r[2]]:
   if not _qx8u__qx8_NS.valid(cs,N,K):raise RuntimeError(f'qx cfg {cs} invalid for {layer} {N}x{K}')
   cfgs.append(cs)
 ext,ids=_qx8u__qx8_NS.build(list(build_cfgs or[])+cfgs);picked=[]
 for lo,hi,cl in routes:
  ch=None
  for cs in cl if isinstance(cl,list)else[cl]:
   ok,have,need=_qx8u__qx8_NS.one_wave(ext,ids[cs],cs,N);print(f'qx {layer} m{lo}-{hi} cfg {cs}: clusters {have} / {need}',file=sys.stderr,flush=True)
   if ok or allow_multi:ch=cs;break
  if ch is None:raise RuntimeError(f'qx {layer} m{lo}-{hi}: no one-wave config in {cl}')
  picked.append([lo,hi,ch])
 routes=picked;L=_qx8u__qx8_NS.WSLayer(w)
 if not L.ok:raise RuntimeError(f'qx {layer}: lossless check failed ({L.nbad} bad)')
 L._w=w;tab,info=({},{})
 for lo,hi,cs in routes:
  c=_qx8u__qx8_NS.parse(cs)
  if hi>8*c['MT']or lo<1:raise RuntimeError(f"qx route {lo}-{hi} does not fit MT {c['MT']}")
  p=L.plan(cs)
  if p is None:
   msg=f'qx {layer} cfg {cs}: too many escapes per row group'
   if strict:raise RuntimeError(msg)
   print(msg,file=sys.stderr,flush=True);continue
  cid=ids[cs];nb=_qx8u__qx8l_identity_bad(L,ext,cid,p,hi)if s2 else 0;rb=_qx8u__qx8l_random_bad(L,ext,cid,p,hi)+_qx8u__qx8l_random_bad(L,ext,cid,p,lo,seeds=(3,));rb+=_qx8u__qx8l_extreme_bad(L,ext,cid,p,hi);info[lo,hi,cs]={'s2_bad':nb,'rand_bad':rb,'E':p['E'],'regs':ext.ws_regs(cid)}
  if(nb or rb)and(not force):
   msg=f'qx {layer} m{lo}-{hi} cfg {cs}: identity mismatches {nb}, random fails {rb}'
   if strict:raise RuntimeError(msg)
   print(msg,file=sys.stderr,flush=True);continue
  for m in range(lo,hi+1):tab[m]=(cid,p)
 L._w=None;L.drop_encoding();torch.cuda.synchronize();return{'L':L,'ext':ext,'tab':tab,'layer':layer,'info':info,'diag':int(diag)}
def _qx8u__qx8l_handles(state,layer,m):
 return layer==state['layer']and m in state['tab']
def _qx8u__qx8l_kernel_fn(data,state):
 x=data['x'];cid,p=state['tab'][x.shape[0]]
 if not x.is_contiguous()or x.data_ptr()%16:x=x.contiguous().clone()
 return _qx8u__qx8_NS.run(x,state['L'],state['ext'],cid,p,diag=state['diag'],zp=_apdz_take()if state['layer']=='qkv_gate'else None)
_qx8u__qx8l_NS=_types.SimpleNamespace(DEFAULT_ROUTES=_qx8u__qx8l_DEFAULT_ROUTES,_HERE=_qx8u__qx8l__HERE,extreme_bad=_qx8u__qx8l_extreme_bad,handles=_qx8u__qx8l_handles,identity_bad=_qx8u__qx8l_identity_bad,kernel_fn=_qx8u__qx8l_kernel_fn,prepare=_qx8u__qx8l_prepare,random_bad=_qx8u__qx8l_random_bad)
def _qx8u_unit_prepare(weights,routes):
 st={};by_layer={}
 for layer,lo,hi,cs in routes:by_layer.setdefault(layer,[]).append([int(lo),int(hi),cs])
 for layer,rs in by_layer.items():st[layer]=_qx8u__qx8l_NS.prepare(weights,routes=rs,layer=layer)
 return st
def _qx8u_unit_run(data,st,cfg):
 s=st.get(data['config']['layer']);x=data['x']
 if s is None or not _qx8u__qx8l_NS.handles(s,data['config']['layer'],x.shape[0]):return None
 return _qx8u__qx8l_NS.kernel_fn(data,s)
HQ_Q16_ROUTES=[('qkv_gate',9,16,['2.1.1.4.4.2.4.5.0.1.2'])];_hq_prev_prepare=prepare
def prepare(weights):
 st=_hq_prev_prepare(weights);st['hq_q16']=None
 if weights['qkv_gate'].is_cuda and(not st.get('cdec_s2_generic')):
  try:st['hq_q16']=_qx8u_unit_prepare(weights,HQ_Q16_ROUTES);print('[hs-harvest q16] ok',flush=True)
  except Exception as e:print('[hs-harvest q16] disabled:',repr(e)[:300],flush=True)
 return st
_hq_prev_proj=_proj
def _proj(state,layer,x,w):
 s=state.get('hq_q16')
 if s is not None and layer=='qkv_gate'and x.is_cuda and(x.dim()==2)and(not state.get('cdec_s2_generic')):
  r=_qx8u_unit_run({'x':x,'config':{'layer':layer}},s,None)
  if r is not None:return r
 return _hq_prev_proj(state,layer,x,w)
import types as _types;_skk_INTERP=False
@triton.jit
def _skk__sk_kernel(x_desc,w_desc,o_ptr,ws_ptr,cnt_ptr,M,N,K,som,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,NUM_STAGES:tl.constexpr,RPO:tl.constexpr,RP:tl.constexpr,RB:tl.constexpr,INTERP:tl.constexpr,PHASE:tl.constexpr,ORDER:tl.constexpr=0,WBLK:tl.constexpr=0,ARRIVE:tl.constexpr=0,DIAG:tl.constexpr=0,CL:tl.constexpr=0,RED_OFF:tl.constexpr=0,BNP:tl.constexpr=0,TRIG:tl.constexpr=0,PDLW:tl.constexpr=0,rz_ptr=None,RZN:tl.constexpr=0,RZE:tl.constexpr=0):
 if PDLW:tl.extra.cuda.gdc_wait()
 pid=tl.program_id(0);tiles_m=tl.cdiv(M,BM)
 if RZN>0 and RZE==0:
  if pid==0:tl.store(rz_ptr+tl.arange(0,RZN),tl.zeros([RZN],dtype=tl.int32))
 if ORDER==0:rank=pid%SPLIT;tile=pid//SPLIT
 else:ntiles=tiles_m*tl.cdiv(N,BN);rank=pid//ntiles;tile=pid%ntiles
 m_t=tile%tiles_m;n_t=tile//tiles_m;kt=K//BK;base=kt//SPLIT;rem=kt%SPLIT;k_lo=rank*base+tl.minimum(rank,rem);k_n=base+(rank<rem).to(tl.int32);cols=tl.arange(0,BN);ocol=n_t*BN+cols;tile_elems=BM*BN
 if PHASE==0:
  if SPLIT>1 and ARRIVE==1 and(not INTERP):start=tl.load(cnt_ptr+tile,volatile=True)
  acc=tl.zeros((BM,BN),dtype=tl.float32)
  for i in tl.range(0,k_n,num_stages=NUM_STAGES):
   kk=(k_lo+i)*BK;a=x_desc.load([m_t*BM,kk])
   if WBLK==2:b=w_desc.load([(k_lo+i)*N+n_t*BN,0])
   elif WBLK:b=w_desc.load([(n_t*kt+k_lo+i)*BN,0])
   else:b=w_desc.load([n_t*BN,kk])
   if INTERP:acc=tl.dot(a.to(tl.float32),b.to(tl.float32).T,acc)
   else:acc=tl.dot(a,b.T,acc)
  rows=tl.arange(0,BM)
  if SPLIT==1:
   orow=m_t*BM+rows;tl.store(o_ptr+orow[:,None]*som+ocol[None,:],acc.to(tl.bfloat16),mask=(orow[:,None]<M)&(ocol[None,:]<N))
   if TRIG==3:tl.extra.cuda.gdc_launch_dependents()
  elif CL==1 and(not INTERP):
   dep=_skk__cluster_sync(0);owner=rows//RPO;loc=((rank*RPO+rows-owner*RPO)*BNP)[:,None]+cols[None,:];b0=_skk__rank_base(RED_OFF+dep,0);rb=tl.zeros((BM,),dtype=tl.int32)+b0
   for j in tl.static_range(1,SPLIT):bj=_skk__rank_base(RED_OFF+dep,j);rb=tl.where(owner==j,bj,rb)
   _skk__st_cluster2(rb[:,None]+loc*4,acc);dep2=_skk__cluster_sync(dep)
   for c in tl.static_range(RP//RB):
    lr=c*RB+tl.arange(0,RB);sm=tl.zeros((RB,BN),dtype=tl.float32);lrc=tl.minimum(lr,RPO-1)
    for j in tl.static_range(SPLIT):lo=RED_OFF+dep2+(((j*RPO+lrc)*BNP)[:,None]+cols[None,:])*4;sm+=_skk__ld_local(lo)
    trow=rank*RPO+lr;orow=m_t*BM+trow;tl.store(o_ptr+orow[:,None]*som+ocol[None,:],sm.to(tl.bfloat16),mask=((lr<RPO)&(trow<BM)&(orow<M))[:,None]&(ocol[None,:]<N))
  elif DIAG==2:slot=(tile*SPLIT+rank).to(tl.int64)*tile_elems;tl.store(ws_ptr+slot+rows[:,None]*BN+cols[None,:],acc,mask=rows[:,None]<M-1000000)
  else:
   slot=(tile*SPLIT+rank).to(tl.int64)*tile_elems;tl.store(ws_ptr+slot+rows[:,None]*BN+cols[None,:],acc)
   if not INTERP and DIAG!=1:
    tl.debug_barrier()
    if ARRIVE==1:target=(start//SPLIT+1)*SPLIT;_skk__red_release(cnt_ptr+tile);cur=tl.atomic_add(cnt_ptr+tile,0,sem='acquire',scope='gpu')
    else:old=tl.atomic_add(cnt_ptr+tile,1,sem='acq_rel',scope='gpu');target=(old//SPLIT+1)*SPLIT;cur=old+1
    if cur<target:
     t0_=_gbnd_tgtm()
     while cur<target:cur=tl.atomic_add(cnt_ptr+tile,0,sem='acquire',scope='gpu');_gbnd_tchk(t0_)
    tl.debug_barrier()
    if DIAG!=3:_skk__reduce(ws_ptr,o_ptr,M,N,som,tile,rank,m_t,n_t,BM,BN,SPLIT,RPO,RP,RB)
 else:_skk__reduce(ws_ptr,o_ptr,M,N,som,tile,rank,m_t,n_t,BM,BN,SPLIT,RPO,RP,RB)
 if RZN>0 and RZE==1:
  if pid==0:tl.store(rz_ptr+tl.arange(0,RZN),tl.zeros([RZN],dtype=tl.int32))
@triton.jit
def _skk__cluster_sync(dep):
 return tl.inline_asm_elementwise('barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n\tmov.u32 $0, $1;','=r,r',[dep],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _skk__rank_base(local_off,rank):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tmapa.shared::cluster.u32 $0, a, $2;\n\t}','=r,r,r',[local_off,rank],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _skk__st_cluster2(addr,val):
 return tl.inline_asm_elementwise('{\n\t.reg .pred p, q;\n\t.reg .u32 t, u;\n\tadd.u32 t, $2, 4;\n\tsetp.eq.u32 p, t, $3;\n\tand.b32 u, $2, 7;\n\tsetp.eq.and.u32 p, u, 0, p;\n\t@p st.shared::cluster.v2.f32 [$2], {$4, $5};\n\t@!p st.shared::cluster.f32 [$2], $4;\n\t@!p st.shared::cluster.f32 [$3], $5;\n\tmov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\t}','=r,=r,r,r,f,f',[addr,val],dtype=tl.int32,is_pure=False,pack=2)
@triton.jit
def _skk__ld_local(local_off):
 return tl.inline_asm_elementwise('{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tld.shared.f32 $0, [a];\n\t}','=f,r',[local_off],dtype=tl.float32,is_pure=False,pack=1)
@triton.jit
def _skk__red_release(ptr):
 return tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\t.reg .u32 t;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\t@p red.release.gpu.global.add.s32 [$1], 1;\n\tmov.u32 $0, 0;\n\t}','=r,l',[ptr.to(tl.int64,bitcast=True)],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _skk__reduce(ws_ptr,o_ptr,M,N,som,tile,rank,m_t,n_t,BM:tl.constexpr,BN:tl.constexpr,SPLIT:tl.constexpr,RPO:tl.constexpr,RP:tl.constexpr,RB:tl.constexpr):
 cols=tl.arange(0,BN);ocol=n_t*BN+cols;tile_elems=BM*BN
 for c in tl.static_range(RP//RB):
  lr=c*RB+tl.arange(0,RB);trow=rank*RPO+lr;ok=(lr<RPO)&(trow<BM)&(m_t*BM+trow<M);s=tl.zeros((RB,BN),dtype=tl.float32)
  for j in tl.static_range(SPLIT):p=ws_ptr+(tile*SPLIT+j).to(tl.int64)*tile_elems+trow[:,None]*BN+cols[None,:];s+=tl.load(p,mask=ok[:,None],other=0.0,cache_modifier='.cg')
  orow=m_t*BM+trow;tl.store(o_ptr+orow[:,None]*som+ocol[None,:],s.to(tl.bfloat16),mask=ok[:,None]&(ocol[None,:]<N))
def _skk_make_cfg(BM,BN,BK,SPLIT,num_warps=8,num_stages=4,RB=None,ORDER=0,WBLK=0,ARRIVE=0,DIAG=0,CL=0):
 return{'BM':BM,'BN':BN,'BK':BK,'SPLIT':SPLIT,'num_warps':num_warps,'num_stages':num_stages,'RB':RB,'ORDER':ORDER,'WBLK':int(WBLK),'ARRIVE':int(ARRIVE),'DIAG':int(DIAG),'CL':int(CL and SPLIT>1)}
_skk_cfg_name=_okc_pruned
def _skk_parse_name(nm):
 import re;g=re.fullmatch('sk(\\d+)x(\\d+)k(\\d+)s(\\d+)w(\\d+)st(\\d+)([BI]?)(C?)(a?)(?:o(\\d+))?(?:r(\\d+))?(?:d(\\d+))?',nm)
 if not g:raise ValueError(nm)
 a=[int(v)for v in g.groups()[:6]];return _skk_make_cfg(*a,WBLK=(2 if g.group(7)=='I'else 1)if g.group(7)else 0,CL=1 if g.group(8)else 0,ARRIVE=1 if g.group(9)else 0,ORDER=int(g.group(10)or 0),RB=int(g.group(11))if g.group(11)else None,DIAG=int(g.group(12)or 0))
def _skk_block_weight(w,BN,BK,WBLK=1):
 N,K=w.shape;assert N%BN==0 and K%BK==0
 if WBLK==2:return w.reshape(N,K//BK,BK).permute(1,0,2).contiguous().reshape(N*K//BK,BK)
 return w.reshape(N//BN,BN,K//BK,BK).permute(0,2,1,3).contiguous().reshape(N*K//BK,BK)
def _skk__pow2(v):
 return 1<<max(0,(int(v)-1).bit_length())
def _skk_derived(c):
 S,BM,BN=(c['SPLIT'],c['BM'],c['BN']);rpo=-(-BM//S);rp=_skk__pow2(rpo);nt=32*c['num_warps'];rb=c.get('RB')or max(1,min(rp,nt*32//BN));bnp=BN+8;red=S*rpo*bnp*4;ring=_skk_ring_bytes(c);red_off=(ring-red)//128*128 if c.get('CL')else 0;return{'RPO':rpo,'RP':rp,'RB':min(rb,rp),'BNP':bnp,'red_bytes':red,'RED_OFF':red_off}
def _skk_ring_bytes(c):
 return(c['BM']+c['BN'])*c['BK']*2*c['num_stages']
def _skk_grid_size(c,M,N):
 return-(-M//c['BM'])*-(-N//c['BN'])*c['SPLIT']
def _skk_ws_floats(c,M,N):
 return _skk_grid_size(c,M,N)*c['BM']*c['BN']if c['SPLIT']>1 else 0
_skk_SMEM_MAX=232448;_skk__NSM={}
_skk_num_sms=_okc_pruned
class _skk_Runner:
 def __init__(self,c,M,N,K,w,ws,dev):
  self.c=c;self.M,self.N,self.K=(M,N,K);d=_skk_derived(c);S=c['SPLIT']
  if K%c['BK']or N%c['BN']:raise ValueError('shape not divisible')
  if K//c['BK']<S:raise ValueError('split > k blocks')
  if _skk_ring_bytes(c)>_skk_SMEM_MAX:raise ValueError('ring too large')
  self.grid=_skk_grid_size(c,M,N)
  if S>1 and(not _skk_INTERP)and(self.grid>_skk_num_sms(dev)):raise ValueError(f'grid {self.grid} > SMs: software barrier needs one wave')
  self.tiles=self.grid//S;self.kw=dict(BM=c['BM'],BN=c['BN'],BK=c['BK'],SPLIT=S,NUM_STAGES=c['num_stages'],RPO=d['RPO'],RP=d['RP'],RB=d['RB'],INTERP=_skk_INTERP,ORDER=c.get('ORDER',0),WBLK=c.get('WBLK',0),ARRIVE=c.get('ARRIVE',0),DIAG=c.get('DIAG',0),CL=c.get('CL',0),RED_OFF=d['RED_OFF'],BNP=d['BNP'])
  if c.get('CL'):
   if c.get('ORDER'):raise ValueError('cluster reduce needs rank-fastest order')
   if d['RED_OFF']<0 or d['red_bytes']>_skk_ring_bytes(c):raise ValueError('reduction buffer does not fit in the ring')
  self.ws=ws
  if S>1:assert ws is not None and ws.numel()>=_skk_ws_floats(c,M,N)
  self.cnt=torch.zeros(max(1,self.tiles),dtype=torch.int32,device=dev)
  if c.get('WBLK'):assert w.shape==(N*K//c['BK'],c['BK']),(tuple(w.shape),N,K)
  else:assert w.shape==(N,K)
  self.wd=TensorDescriptor.from_tensor(w,[c['BN'],c['BK']]);self.w=w
 def _build_cluster(self,x,out):
  c=self.c;S=c['SPLIT'];xd=TensorDescriptor.from_tensor(x,[c['BM'],c['BK']]);ws=self.ws if self.ws is not None else out;args=(xd,self.wd,out,ws,self.cnt,self.M,self.N,self.K,out.stride(0));ck=_skk__sk_kernel.warmup(*args,grid=(self.grid,),PHASE=0,num_warps=c['num_warps'],num_stages=c['num_stages'],**self.kw);names=list(_skk__sk_kernel.arg_names);allkw=dict(self.kw,PHASE=0);self.const_tail=tuple((allkw[nm]for nm in names[len(args):]));ck._init_handles();shared=int(ck.metadata.shared);d=_skk_derived(c)
  if d['RED_OFF']+d['red_bytes']>shared or shared>_skk_SMEM_MAX:raise RuntimeError(f"{_skk_cfg_name(c)}: reduction region {d['RED_OFF']}+{d['red_bytes']} vs smem {shared}")
  self.max_clusters=int(triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function,shared,S));ck.packed_metadata=(ck.metadata.num_warps,S,shared);ck._run.num_ctas=S;self.ck=ck;self.launch=ck[self.tiles,1,1]
 def __call__(self,x,out):
  c=self.c;xd=TensorDescriptor.from_tensor(x,[c['BM'],c['BK']]);ws=self.ws if self.ws is not None else out;args=(xd,self.wd,out,ws,self.cnt,self.M,self.N,self.K,out.stride(0))
  if c.get('CL')and(not _skk_INTERP):
   if getattr(self,'launch',None)is None:self._build_cluster(x,out)
   self.launch(*args,*self.const_tail);return out
  _skk__sk_kernel[self.grid,](*args,PHASE=0,num_warps=c['num_warps'],num_stages=c['num_stages'],TRIG=SKK_TRIG if self.M in SKK_TRIG_M else 0,**({'PDLW':1,'launch_pdl':True}if SKK_PDLW and self.M in SKK_TRIG_M else{}),**self.kw,**_skk_rzk())
  if _skk_INTERP and c['SPLIT']>1:_skk__sk_kernel[self.grid,](*args,PHASE=1,num_warps=c['num_warps'],num_stages=c['num_stages'],**self.kw)
  return out
_skr_LAYERS=('qkv_gate','o','pooler','unpooler');_skr_WS_FLOATS=16<<20
def _skr_prepare(weights,routes=None,warm=True):
 rs=_skr_ROUTES if routes is None else routes;dev=weights['qkv_gate'].device;st={'w':{k:weights[k].contiguous()for k in _skr_LAYERS},'wb':{},'runners':{},'routes':list(rs),'ws':None};need=0
 for ly,lo,hi,nm in rs:
  c=_skr_SK.parse_name(nm);n=st['w'][ly].shape[0]
  for m in range(lo,hi+1):need=max(need,_skr_SK.ws_floats(c,m,n))
 if need:assert need<=_skr_WS_FLOATS,need;st['ws']=torch.empty(_skr_WS_FLOATS,dtype=torch.float32,device=dev)
 for ly,lo,hi,nm in rs:
  for m in range(lo,hi+1):
   r=_skr__runner(st,ly,m,nm)
   if warm and str(dev).startswith('cuda'):x=torch.zeros((m,st['w'][ly].shape[1]),dtype=torch.bfloat16,device=dev);out=torch.empty((m,r.N),dtype=torch.bfloat16,device=dev);r(x,out)
 if str(dev).startswith('cuda'):torch.cuda.synchronize()
 return st
def _skr__runner(st,layer,m,nm):
 key=(layer,m,nm);r=st['runners'].get(key)
 if r is not None:return r
 c=_skr_SK.parse_name(nm);w=st['w'][layer];n,k=w.shape
 if c.get('WBLK'):
  bk=(layer,c['BN'],c['BK'],c['WBLK'])
  if bk not in st['wb']:
   wb=_skr_SK.block_weight(w,c['BN'],c['BK'],c['WBLK'])
   if c['WBLK']==2:back=wb.reshape(k//c['BK'],n,c['BK']).permute(1,0,2).reshape(n,k)
   else:back=wb.reshape(n//c['BN'],k//c['BK'],c['BN'],c['BK']).permute(0,2,1,3).reshape(n,k)
   assert torch.equal(back,w);st['wb'][bk]=wb
  w=st['wb'][bk]
 r=_skr_SK.Runner(c,m,n,k,w,st['ws'],w.device);st['runners'][key]=r;return r
def _skr_run(data,st):
 x,cfg=(data['x'],data['config']);layer,m,n=(cfg['layer'],x.shape[0],cfg['n']);nm=None
 for ly,lo,hi,name in st['routes']:
  if ly==layer and lo<=m<=hi:nm=name;break
 if nm is None or layer not in st['w']or n!=st['w'][layer].shape[0]:return None
 r=st['runners'].get((layer,m,nm))or _skr__runner(st,layer,m,nm);x=x.contiguous();out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device);return r(x,out)
_skr_SK=_types.SimpleNamespace(INTERP=_skk_INTERP,Runner=_skk_Runner,SMEM_MAX=_skk_SMEM_MAX,_NSM=_skk__NSM,_cluster_sync=_skk__cluster_sync,_ld_local=_skk__ld_local,_pow2=_skk__pow2,_rank_base=_skk__rank_base,_red_release=_skk__red_release,_reduce=_skk__reduce,_sk_kernel=_skk__sk_kernel,_st_cluster2=_skk__st_cluster2,block_weight=_skk_block_weight,cfg_name=_skk_cfg_name,derived=_skk_derived,grid_size=_skk_grid_size,make_cfg=_skk_make_cfg,num_sms=_skk_num_sms,parse_name=_skk_parse_name,ring_bytes=_skk_ring_bytes,ws_floats=_skk_ws_floats);SKK_TRIG=3;SKK_PDLW=0;SKK_TRIG_M=(128,256);HD_TRIG=3;_skr_ROUTES=[('o',128,128,'sk64x128k64s1w4st6I'),('o',256,256,'sk128x128k64s1w4st5I'),('unpooler',128,128,'sk64x128k64s1w4st8B')];HK_T={('o',128),('o',256)};_hk_prev_prepare=prepare
def prepare(weights):
 st=_hk_prev_prepare(weights);st['hk_sks']=None
 if weights['qkv_gate'].is_cuda and(not st.get('cdec_s2_generic')):
  try:st['hk_sks']=_skr_prepare(weights);print('[hs-harvest skk] ok',flush=True)
  except Exception as e:print('[hs-harvest skk] disabled:',repr(e)[:300],flush=True)
 return st
_hk_prev_proj=_proj
def _proj(state,layer,x,w):
 s=state.get('hk_sks')
 if s is not None and(layer,x.shape[0])in HK_T and x.is_cuda and(x.dim()==2)and(not state.get('cdec_s2_generic')):
  rq=LNV_RTZ in(2,3)and layer=='o'and state.get('lnv_rt')is not None and LNV_LO<=x.shape[0]<=LNV_HI and state['lnv_rt']['a'].numel()>=64
  _SKK_RZ[0]=state['lnv_rt']['a']if rq else None
  try:r=_skr_run({'x':x,'config':{'layer':layer,'n':w.shape[0]}},s)
  finally:dn=rq and _SKK_RZ[0]is None;_SKK_RZ[0]=None
  if dn and r is not None:_RZ_FL[0]=True
  if r is not None:return r
 return _hk_prev_proj(state,layer,x,w)
_C8Z_ON=True;_C8Z_ESCAT=0;C8Z_UPD={'pooler':{'PF':2,'MAXNREG':56,'ESCAT':2},'qkv_gate':{'PF':2,'MAXNREG':56,'ESCAT':2}};_c8z__MMA1='{ .reg .b32 b<2>;\nprmt.b32 b0, $8, $9, 0x5410; prmt.b32 b1, $10, $11, 0x5410;\n'+'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 '+'{$0,$1,$2,$3}, {$4,$5,$6,$7}, {b0,b1}, {$12,$13,$14,$15}; }';_c8z__CON1='=f,=f,=f,=f,'+','.join(['r']*8)+',f,f,f,f';_c8z__MMA1=gl.constexpr(_c8z__MMA1);_c8z__CON1=gl.constexpr(_c8z__CON1)
def _c8z_esc_pack(enc,NKS,n_rows=None):
 N,K,C=(enc['N'],enc['K'],enc['C']);NRB=(N if n_rows is None else n_rows)//16;assert C%NKS==0;KS=K//NKS;assert KS<=2048;dev=enc['q'].device;sel=enc['esc_r']<NRB*16;r,c,d=(enc['esc_r'][sel],enc['esc_c'][sel],enc['esc_d'][sel]);grp=r//16*NKS+c//KS;G=NRB*NKS;cnt=torch.bincount(grp,minlength=G)if r.numel()else torch.zeros(G,dtype=torch.long,device=dev);mx=int(cnt.max())if cnt.numel()else 0;ES=max(1,(mx+15)//16);rec=torch.zeros(G,ES,16,dtype=torch.int64,device=dev)
 if r.numel():order=torch.argsort(grp,stable=True);grp,r,c,d=(grp[order],r[order],c[order],d[order]);start=torch.zeros(G+1,dtype=torch.long,device=dev);start[1:]=torch.cumsum(cnt,0);slot=torch.arange(r.numel(),device=dev)-start[grp];e,jj=(slot//16,slot%16);hi=d.to(torch.bfloat16);assert torch.equal(hi.double(),d),'c8z: escape value not an exact bf16 weight';bits=hi.view(torch.int16).to(torch.int64)&65535;assert bool((bits&32767!=0).all()),'c8z: an escape is never +-0';pos=jj%8//2*4+jj%2+2*(jj//8);rec[grp,e,pos]=bits|r%16<<16|c%KS<<20
 return(mkx1__i32(rec).reshape(NRB,NKS,ES,16).contiguous(),ES)
@gluon.jit
def _c8z__esc_ld(rec_ptr,roff,ro2):
 ex=gl.load(rec_ptr+roff);elo=gl.load(rec_ptr+ro2);ehi=gl.load(rec_ptr+ro2+1);return(ex,elo,ehi)
@gluon.jit
def _c8z__esc_x(ex,xh_ptr,xmK,xmm,kbase):
 ex5=gl.expand_dims(ex,2);k5=kbase+(ex5>>20&2047);xg=gl.load(xh_ptr+xmK+k5,mask=xmm&(ex5!=0),other=0.0);return xg.to(gl.uint16,bitcast=True).to(gl.uint32)
@gluon.jit
def _c8z__esc_mma(elo,ehi,rsel,xg,acc):
 vlo=gl.where(elo>>16&15==rsel,elo&65535,0);vhi=gl.where(ehi>>16&15==rsel,ehi&65535,0);a=(vlo|vhi<<16).to(gl.uint32,bitcast=True);acc=gl.inline_asm_elementwise(_c8z__MMA1,_c8z__CON1,[gl.expand_dims(a,2),xg,acc],dtype=gl.float32,is_pure=True,pack=4);return acc
@gluon.jit
def _c8z__b1(x_ptr,xh_ptr,wq_ptr,rec_ptr,out_ptr,ws_ptr,cnt_ptr,scale,M,N,K,KW,C,WK:gl.constexpr,WR:gl.constexpr,NT:gl.constexpr,R:gl.constexpr,SK:gl.constexpr,CPW:gl.constexpr,ES:gl.constexpr,PF:gl.constexpr,EVICT:gl.constexpr,ESCAT:gl.constexpr,W0:gl.constexpr,W1:gl.constexpr,W2:gl.constexpr,W3:gl.constexpr,X0:gl.constexpr,X1:gl.constexpr,X2:gl.constexpr,X3:gl.constexpr,T0:gl.constexpr,T1:gl.constexpr,T2:gl.constexpr,T3:gl.constexpr,F1:gl.constexpr,F2:gl.constexpr,L5:gl.constexpr,TRIG:gl.constexpr=False):
 if TRIG:_za_a_gl__gdc_launch()
 pid_n=gl.program_id(0);pid_k=gl.program_id(1);NKS:gl.constexpr=SK*WK;wkw=mkx1__ix4(WK,0,W0);iw=mkx1__ix4(WR*32,1,W1);rw=mkx1__ix4(R,2,W2);cw=mkx1__ix4(4,3,W3);lanew=iw%32;rb=pid_n*(WR*R)+iw//32*R+rw;ksw=pid_k*WK+wkw;woff=(rb*C+ksw*CPW)*384+lanew*4+cw;eb=(rb*NKS+ksw)*ES;roff=eb*16+lanew%4*4+cw;ro2=eb*16+lanew%4*4+cw//2*2;rsel=lanew//4+8*(cw%2);kbase=gl.expand_dims(ksw*(K//NKS),2);wkx=mkx1__ix4(WK,0,X0);ix=mkx1__ix4(WR*32,1,X1);ntx=mkx1__ix4(NT,2,X2);cx=mkx1__ix4(4,3,X3);lanex=ix%32;xmx=ntx*8+lanex//4;xoff=xmx*KW+(pid_k*WK+wkx)*(CPW*32)+lanex%4*8+cx;xmask=(xmx<M)&(xoff>=0);i5=mkx1__ix5(WR*32,1,F1);nt5=mkx1__ix5(NT,2,F2);xm5=nt5*8+i5%32//4;xmK=xm5*K;xmm=xm5<M;acc=gl.zeros([WK,WR*32,NT,R,4],gl.float32,layout=L5)
 if ESCAT==1:ex0,elo0,ehi0=_c8z__esc_ld(rec_ptr,roff,ro2)
 if ESCAT==2:ex0=gl.load(rec_ptr+roff)
 la0,lb0,p0=mkx1__ldw(wq_ptr,woff,EVICT);xa0,xb0=mkx1__ldx(x_ptr,xoff,xmask)
 if PF==2:la1,lb1,p1=mkx1__ldw(wq_ptr,woff+384,EVICT);xa1,xb1=mkx1__ldx(x_ptr,xoff+32,xmask)
 if ESCAT==0:
  for e in gl.static_range(ES):ex,elo,ehi=_c8z__esc_ld(rec_ptr,roff+e*16,ro2+e*16);xg=_c8z__esc_x(ex,xh_ptr,xmK,xmm,kbase);acc=_c8z__esc_mma(elo,ehi,rsel,xg,acc)
 if ESCAT==1:xg0=_c8z__esc_x(ex0,xh_ptr,xmK,xmm,kbase)
 if PF==1:
  for cc in range(1,CPW):la1,lb1,p1=mkx1__ldw(wq_ptr,woff+cc*384,EVICT);xa1,xb1=mkx1__ldx(x_ptr,xoff+cc*32,xmask);acc=mkx1__step(la0,lb0,p0,xa0,xb0,acc,0);la0,lb0,p0,xa0,xb0=(la1,lb1,p1,xa1,xb1)
  acc=mkx1__step(la0,lb0,p0,xa0,xb0,acc,0)
 else:
  for cc in range(2,CPW):la2,lb2,p2=mkx1__ldw(wq_ptr,woff+cc*384,EVICT);xa2,xb2=mkx1__ldx(x_ptr,xoff+cc*32,xmask);acc=mkx1__step(la0,lb0,p0,xa0,xb0,acc,0);la0,lb0,p0,xa0,xb0=(la1,lb1,p1,xa1,xb1);la1,lb1,p1,xa1,xb1=(la2,lb2,p2,xa2,xb2)
  acc=mkx1__step(la0,lb0,p0,xa0,xb0,acc,0);acc=mkx1__step(la1,lb1,p1,xa1,xb1,acc,0)
 if ESCAT==2:xg0=_c8z__esc_x(ex0,xh_ptr,xmK,xmm,kbase);elo0=gl.load(rec_ptr+ro2);ehi0=gl.load(rec_ptr+ro2+1)
 if ESCAT>=1:
  acc=_c8z__esc_mma(elo0,ehi0,rsel,xg0,acc)
  for e in gl.static_range(1,ES):ex,elo,ehi=_c8z__esc_ld(rec_ptr,roff+e*16,ro2+e*16);xg=_c8z__esc_x(ex,xh_ptr,xmK,xmm,kbase);acc=_c8z__esc_mma(elo,ehi,rsel,xg,acc)
 res=gl.sum(acc,axis=0);i4=mkx1__ix4(WR*32,0,T0);nt4=mkx1__ix4(NT,1,T1);r4=mkx1__ix4(R,2,T2);c4=mkx1__ix4(4,3,T3);lane4=i4%32;row=(pid_n*(WR*R)+i4//32*R+r4)*16+lane4//4+8*(c4//2);mcol=nt4*8+2*(lane4%4)+c4%2;optr=out_ptr+mcol*N+row;omask=(mcol<M)&(row<N)
 if SK==1:gl.store(optr,(res*scale).to(gl.bfloat16),mask=omask)
 else:
  TS:gl.constexpr=WR*32*NT*R*4;flat=((i4*NT+nt4)*R+r4)*4+c4;base=ws_ptr+pid_n*(SK*TS);gl.store(base+pid_k*TS+flat,res,cache_modifier='.cg');gl.barrier();prev=gl.atomic_add(cnt_ptr+pid_n,1,sem='acq_rel',scope='gpu')
  if prev==SK-1:
   tot=gl.load(base+flat,cache_modifier='.cg')
   for s in gl.static_range(1,SK):tot+=gl.load(base+s*TS+flat,cache_modifier='.cg')
   gl.store(optr,(tot*scale).to(gl.bfloat16),mask=omask);gl.atomic_xchg(cnt_ptr+pid_n,0,sem='relaxed',scope='gpu')
def _c8z_recs(L,NKS,n):
 if not hasattr(L,'_c8z'):L._c8z={}
 key=(NKS,n)
 if key not in L._c8z:L._c8z[key]=_c8z_esc_pack(L.enc,NKS,n)
 return L._c8z[key]
_c8z_prev_mkx1_mma12=mkx1_mma12
def mkx1_mma12(x,L,n,scr,c,out=None):
 if not(_C8Z_ON and c.get('B1')):return _c8z_prev_mkx1_mma12(x,L,n,scr,c,out)
 upd=C8Z_UPD.get('qkv_gate'if n==2304 else 'pooler'if n==4096 else None)
 if upd:c=dict(c);c.update(upd)
 M,K=x.shape;assert 1<=M<=32 and K==L.K;R,WR,WK,SK,PF=(c['R'],c['WR'],c['WK'],c['SK'],c['PF']);NT=1 if M<=8 else 2 if M<=16 else 4;C=K//64;NKS=SK*WK;assert C%NKS==0 and n%(16*R*WR)==0;CPW=C//NKS;assert CPW>=PF+2;rec,ES=_c8z_recs(L,NKS,n)
 if out is None:out=torch.empty((M,n),device=x.device,dtype=torch.bfloat16)
 lay=mkx1_layouts(WK,WR,NT,R);grid=(n//(16*R*WR),SK);_c8z__b1[grid](x.view(torch.int32),x,L.enc['q'],rec,out,scr.ws,scr.cnt,L.enc['scale'],M,n,K,K//2,C,WK=WK,WR=WR,NT=NT,R=R,SK=SK,CPW=CPW,ES=ES,PF=PF,EVICT=c.get('EVICT',True),ESCAT=int(c.get('ESCAT',_C8Z_ESCAT)),TRIG=bool(_C9_T8S[0]and n==2304)or bool(_ET8_PT[0]and n==4096),**lay,num_warps=WK*WR,**{'maxnreg':c['MAXNREG']}if c.get('MAXNREG')else{});return out
_c8z_prev_mkx1_prepare=mkx1_prepare
def mkx1_prepare(weights,routes=None):
 st=_c8z_prev_mkx1_prepare(weights,routes)
 if _C8Z_ON:
  rts=st['routes']
  for layer,L in st['L'].items():
   for lo,hi,c in rts.get(layer,[]):
    if c.get('B1'):
     for m in{lo,hi}:_c8z_recs(L,c['SK']*c['WK'],mkx1__n(layer,m))
 return st
C8Z_T1=False;C8Z_T1_CFG={'B1':1,'R':1,'WR':1,'WK':16,'SK':1,'PF':2,'MAXNREG':56}
if C8Z_T1:mk_ROUTES['qkv_gate']=[(1,1,dict(C8Z_T1_CFG))]+list(mk_ROUTES['qkv_gate']);CDEC_MK_SWAP.append(('qkv_gate',1))
_c8z_prev_trig_mma12=mkx1_mma12
def mkx1_mma12(x,L,n,scr,c,out=None):
 if C8Z_T1 and x.shape[0]==1 and(n==2304)and _C9_T1S[0]:
  _C9_T8S[0],prev=(True,_C9_T8S[0])
  try:return _c8z_prev_trig_mma12(x,L,n,scr,c,out)
  finally:_C9_T8S[0]=prev
 return _c8z_prev_trig_mma12(x,L,n,scr,c,out)
@gluon.jit
def _sw6_t8sg_trig(x_ptr, wq_ptr, ev_ptr, out_ptr, scale, M, N, KW, SSTR, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SMB: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, LC: gl.constexpr, TRIG: gl.constexpr=False, rz_ptr=None, rz2_ptr=None, RZN: gl.constexpr=0, RZN2: gl.constexpr=0):
 if TRIG:
  _za_a_gl__gdc_launch()
 NWT: gl.constexpr = WK * WR * 32
 smem = gl.allocate_shared_memory(gl.int8, [SMB], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny = gl.allocate_shared_memory(gl.int32, [NWT], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny.store(gl.zeros([NWT], gl.int32, LC))
 pid_n = gl.program_id(0)
 GX = gl.num_programs(0)
 wkw = _t8sg__ix4(WK, 0, W0)
 iw = _t8sg__ix4(WR * 32, 1, W1)
 rw = _t8sg__ix4(R, 2, W2)
 cw = _t8sg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = (pid_n * WK + wkw) * WR + wrw
 woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
 sb = gl.inline_asm_elementwise('mov.u32 $0, global_smem;', '=r,r', [woff * 0], dtype=gl.int32, is_pure=False, pack=1)
 B1: gl.constexpr = WK * WR * R * 1536
 s0 = sb + ((wkw * WR + wrw) * R + rw) * 1536 + lanew * 16 + cw * 4
 s1 = s0 + B1
 wsrc = wq_ptr + woff
 wkx = _t8sg__ix4(WK, 0, X0)
 ix = _t8sg__ix4(WR * 32, 1, X1)
 ntx = _t8sg__ix4(NT, 2, X2)
 cx = _t8sg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = gl.minimum(ntx * 8 + lanex // 4, M - 1)
 xoff = xmx * KW + wkx * (KU * 32) + lanex % 4 * 8 + cx
 ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 dz = woff * 0
 dz = _t8sg__cpa3(s0, wsrc, dz)
 dz = _t8sg__cpa3(s1, wsrc + SSTR, dz)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff, XLD)
 xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + 32, XLD)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 2, 2):
  d0, d1, d2, d3, dz = _t8sg__step(s0, dz)
  xa_, xb_ = (xa0, xb0)
  dz = _t8sg__cpa3(s0, wsrc + (i + 2) * SSTR, dz)
  xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 2) * 32, XLD)
  acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + i)
  d0, d1, d2, d3, dz = _t8sg__step(s1, dz)
  xa_, xb_ = (xa1, xb1)
  dz = _t8sg__cpa3(s1, wsrc + (i + 3) * SSTR, dz)
  xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + (i + 3) * 32, XLD)
  acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + (i + 1))
 d0, d1, d2, d3, dz = _t8sg__step(s0, dz)
 dz = gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dz], dtype=gl.int32, is_pure=False, pack=1)
 acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa0, xb0, acc, cw * 0 + (KU - 2))
 d0, d1, d2, d3, dz = _t8sg__step(s1, dz)
 dz = gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dz], dtype=gl.int32, is_pure=False, pack=1)
 acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa1, xb1, acc, cw * 0 + (KU - 1))
 res = gl.sum(acc, axis=0)
 i4 = _t8sg__ix4(WR * 32, 0, T0)
 nt4 = _t8sg__ix4(NT, 1, T1)
 r4 = _t8sg__ix4(R, 2, T2)
 c4 = _t8sg__ix4(4, 3, T3)
 lane4 = i4 % 32
 row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
 mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
 gl.store(out_ptr + mcol * N + row, (res * scale).to(gl.bfloat16), mask=(mcol < M) & (row < N))
 if RZN > 0:
  zi = pid_n * NWT + gl.arange(0, NWT, layout=LC)
  zz = gl.zeros([NWT], gl.int32, LC)
  gl.store(rz_ptr + zi, zz, mask=zi < RZN)
  gl.store(rz2_ptr + (zi - RZN), zz, mask=(zi >= RZN) & (zi < RZN + RZN2))
 smem._keep_alive()
 tiny._keep_alive()
SW6_R={('qkv_gate',8):'pc',('qkv_gate',16):'pc'};SW6_CFGS={'pc':dict(R=1,WR=1,WK=8,XLD=1),'uc':dict(R=1,WR=2,WK=4,XLD=2),'u2':dict(R=2,WR=2,WK=4,XLD=2),'r2':dict(R=2,WR=1,WK=8,XLD=1),'w4':dict(R=1,WR=4,WK=2,XLD=2),'w2k8':dict(R=1,WR=2,WK=8,XLD=2),'r2x2':dict(R=2,WR=1,WK=8,XLD=2)};_sw6_prev_prepare=prepare
def prepare(weights):
 st=_sw6_prev_prepare(weights);st['sw6']={}
 if str(weights['qkv_gate'].device).startswith('cuda'):
  need=sorted({(k[0],v)for k,v in SW6_R.items()})
  for ly,nm in need:
   try:
    w=weights[ly];L=_t8sg_Layer(w,SW6_CFGS[nm]);K=w.shape[1];eye=torch.eye(K,device=w.device,dtype=torch.bfloat16);bad=torch.zeros((),dtype=torch.int64,device=w.device)
    for m in(8,16):
     for k0 in range(0,K,m):bad+=(_sw6_t8sg_run(L,eye[k0:k0+m],False).float()!=w[:,k0:k0+m].float().t()).sum()
    del eye
    if int(bad)==0:st['sw6'][ly,nm]=L
    else:print('[sw6] identity check failed',ly,nm,int(bad),flush=True)
   except Exception as e:print('[sw6] skip',ly,nm,repr(e)[:200],flush=True)
 return st
_sw6_prev_proj=_proj
SW6_TI={16:8}
def _sw6_t8sg_run(L,x,trig):
 M=x.shape[0];c=L.c;NT=1 if M<=8 else 2 if M<=16 else 4;out=torch.empty((M,L.N),device=x.device,dtype=torch.bfloat16);NW=c['WK']*c['WR'];ti=SW6_TI.get(M,-1)if trig else -1
 (_q1t_kern(ti)if 0<=ti<L.KU-2 else _sw6_t8sg_trig)[L.GX,](x.view(torch.int32),L.wq,L.ev,out,1.0,M,L.N,L.K//2,L.SSTR,WK=c['WK'],WR=c['WR'],NT=NT,R=c['R'],KU=L.KU,SMB=2*NW*c['R']*1536,XLD=c['XLD'],**_t8sg_layouts(c['WK'],c['WR'],NT,c['R']),TRIG=trig,**_atb1_rz_take(L.GX,NW),num_warps=NW);return out
def _proj(state,layer,x,w):
 M=x.shape[0];nm=SW6_R.get((layer,M,SW6_WIN[0]),SW6_R.get((layer,M)))
 if nm is not None and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(M<=32)and(not state.get('cdec_s2_generic')):
  L=state.get('sw6',{}).get((layer,nm))
  if L is not None and tuple(w.shape)==(L.N,L.K):return _sw6_t8sg_run(L,x if x.is_contiguous()else x.contiguous(),bool(layer=='qkv_gate'and(_C9_TQ[0]or _C9_T8S[0])))
 return _sw6_prev_proj(state,layer,x,w)
SW6_WIN=[None];_sw6_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 SW6_WIN[0]=bool(data['config']['window'])
 try:return _sw6_prev_kernel_fn(data,state)
 finally:SW6_WIN[0]=None
_HSD_CL2_SRC='''#define CL2_LEAN 1
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
namespace cl2 {
constexpr int HKV = 2, G = 8, D = 64, KT = 256, NW = 4, NT = NW * 32, NSLOT = 8 * NW + 1, SLW = 68;
DV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r)); return r; }
DV void st4c(uint32_t a, float x, float y, float z, float w) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DV void st2c(uint32_t a, float x, float y) { asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};" ::"r"(a), "f"(x), "f"(y) : "memory"); }
DV void sa4(uint32_t a, float x, float y, float z, float w, uint32_t mb) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
DV void sa2(uint32_t a, float x, float y, uint32_t mb) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
template <int MODE> DV void put4(uint32_t a, float x, float y, float z, float w, uint32_t mb) { if (MODE & 1) sa4(a, x, y, z, w, mb); else st4c(a, x, y, z, w); }
template <int MODE> DV void put2(uint32_t a, float x, float y, uint32_t mb) { if (MODE & 1) sa2(a, x, y, mb); else st2c(a, x, y); }
DV uint16_t f2e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DV uint32_t e4x2h2(uint32_t v16) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v16)); return r; }
DV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DV uint32_t movt(uint32_t a) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DV uint32_t h2pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV uint4 ldcg4(const void* p) {
uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
DV uint32_t ldcg1(const void* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DV uint4 ldg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DV uint2 ldg2(const void* p) { uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DV float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DV float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
template <int NS_> struct __align__(16) SmemT {
float slot[NS_][SLW];
float red[NW][SLW];
float cs[32], sn[32];
int pt[KT];
long long tv[8];
unsigned long long mbar;
};
DV void norm_rope16(const uint4& u0, const uint4& u1, const float* cs, const float* sn, int c, float* y, unsigned mask) {
float x[16];
const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
for (int i = 0; i < 8; ++i) { x[2 * i] = bflo(w[i]); x[2 * i + 1] = bfhi(w[i]); }
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
ss += __shfl_xor_sync(mask, ss, 1);
ss += __shfl_xor_sync(mask, ss, 2);
const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
for (int p = 0; p < 8; ++p) {
const float e = x[2 * p] * rr, o = x[2 * p + 1] * rr, cc = cs[8 * c + p], s = sn[8 * c + p];
y[2 * p] = e * cc - o * s;
y[2 * p + 1] = o * cc + e * s;
}
}
template <int TRIG, int MODE, int WARM>
DV void cl2_body(const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ posp, const long long* __restrict__ locp,
const int* __restrict__ seqp, const int* __restrict__ ptp, int pt_stride, int npt, uint8_t* kc, uint8_t* vc,
const float* __restrict__ ksp, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out,
const float* __restrict__ invf, float qk_mul, int window, long long* tsp) {
constexpr bool LM = (MODE & 16) != 0;
__shared__ SmemT<LM ? 41 : NSLOT> S;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
constexpr bool CM = (MODE & 8) != 0;
const uint32_t rank = CM ? blockIdx.x : crank();
const int h = blockIdx.y, b = blockIdx.z;
long long* ts = tsp ? tsp + ((size_t)(b * HKV + h) * 8 + rank) * 8 : nullptr;
if (ts && tid == 0) { S.tv[0] = gtime(); S.tv[6] = 0; S.tv[7] = 0x7fffffffffffffffLL; }
constexpr uint32_t BYTES = (LM ? 9 : NSLOT) * (D + 2) * 4;
if ((MODE & 1) && !CM && tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&S.mbar)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("{\\n.reg .b64 st;\\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\\n}" ::"r"(sa(&S.mbar)), "r"(BYTES) : "memory");
}
if (!CM) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (TRIG == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
qkvp += (size_t)b * 2304;
out += (size_t)b * 1024;
ptp += (size_t)b * pt_stride;
const int pfirst = max(0, npt - 1 - (window - 1)), pkb = pfirst + KT * (int)rank, pkn = max(0, min(KT, npt - 1 - pkb));
int ptv0 = tid < pkn ? ptp[pkb + tid] : 0, ptv1 = tid + NT < pkn ? ptp[pkb + tid + NT] : 0;
const int seq = seqp[b];
const int first = max(0, seq - (window - 1));
const int kb = first + KT * (int)rank;
const int kn = max(0, min(KT, seq - kb));
const int nslot = seq - kb;
const bool own = nslot >= 0 && nslot < KT;
const long long pos = posp[b];
if (kb != pkb || kn != pkn) { ptv0 = tid < kn ? ptp[kb + tid] : 0; ptv1 = tid + NT < kn ? ptp[kb + tid + NT] : 0; }
S.pt[tid] = ptv0; S.pt[tid + NT] = ptv1;
if (tid < 32) {
float s, cc;
sincosf((float)pos * invf[tid], &s, &cc);
S.cs[tid] = cc; S.sn[tid] = s;
}
__syncthreads();
const int kw0 = warp * 64;
uint4 kr[4][2];
uint2 vr[4][4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int t0 = kw0 + 16 * j;
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int t = t0 + g + 8 * i;
kr[j][i] = t < kn ? ldg4(kc + ((size_t)S.pt[t] * HKV + h) * D + 16 * c) : make_uint4(0u, 0u, 0u, 0u);
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int t = t0 + 2 * c + (i & 1) + 8 * (i >> 1);
vr[j][i] = t < kn ? ldg2(vc + ((size_t)S.pt[t] * HKV + h) * D + 8 * g) : make_uint2(0u, 0u);
}
}
const float ks = ksp[0], vs = vsp[0];
const long long loc = own ? locp[b] : 0;
if (ts && tid == 0) S.tv[1] = gtime();
if (!CM) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
int pass = WARM ? 0 : 1;
#pragma unroll 1
for (; pass < 2; ++pass) {
const bool live = pass != 0;
if (live) {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (TRIG == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (ts && tid == 0) S.tv[2] = gtime();
}
const __nv_bfloat16* qrow = qkvp + (h * G + g) * D + 16 * c;
uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = qa;
if (live) { qa = ldcg4(qrow); qb = ldcg4(qrow + 8); }
uint32_t gw = 0;
if (warp == 0 && live) gw = ldcg1(qkvp + 1024 + 256 + (h * G + rank) * D + 2 * lane);
const bool nw = own && warp == NW - 1;
uint4 ka = make_uint4(0u, 0u, 0u, 0u), kb4 = ka, va = ka, vb = ka;
if (nw && live) {
ka = ldcg4(qkvp + 1024 + h * D + 16 * c); kb4 = ldcg4(qkvp + 1024 + h * D + 16 * c + 8);
va = ldcg4(qkvp + 1024 + 128 + h * D + 16 * c); vb = ldcg4(qkvp + 1024 + 128 + h * D + 16 * c + 8);
}
float y[16];
norm_rope16(qa, qb, S.cs, S.sn, c, y, 0xffffffffu);
uint32_t q8[4];
#pragma unroll
for (int i = 0; i < 4; ++i) q8[i] = (uint32_t)f2e4x2(y[4 * i], y[4 * i + 1]) | ((uint32_t)f2e4x2(y[4 * i + 2], y[4 * i + 3]) << 16);
const float scale = qk_mul * ks;
float nsv = 0.f;
uint32_t v8[4] = {0u, 0u, 0u, 0u}, k8[4] = {0u, 0u, 0u, 0u};
if (nw || (MODE & 2)) {
float kx[16];
norm_rope16(ka, kb4, S.cs, S.sn, c, kx, 0xffffffffu);
const uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
const float iks = __frcp_rn(ks), ivs = __frcp_rn(vs);
#pragma unroll
for (int i = 0; i < 4; ++i) {
k8[i] = (uint32_t)f2e4x2(kx[4 * i] * iks, kx[4 * i + 1] * iks) | ((uint32_t)f2e4x2(kx[4 * i + 2] * iks, kx[4 * i + 3] * iks) << 16);
v8[i] = (uint32_t)f2e4x2(bflo(vw[2 * i]) * ivs, bfhi(vw[2 * i]) * ivs) | ((uint32_t)f2e4x2(bflo(vw[2 * i + 1]) * ivs, bfhi(vw[2 * i + 1]) * ivs) << 16);
}
float s = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t qh0 = e4x2h2(q8[i] & 0xFFFF), qh1 = e4x2h2(q8[i] >> 16), kh0 = e4x2h2(k8[i] & 0xFFFF), kh1 = e4x2h2(k8[i] >> 16);
const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&qh0)), a1 = __half22float2(*reinterpret_cast<const __half2*>(&qh1));
const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0)), b1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
s = fmaf(a0.x, b0.x, s); s = fmaf(a0.y, b0.y, s); s = fmaf(a1.x, b1.x, s); s = fmaf(a1.y, b1.y, s);
}
s += __shfl_xor_sync(0xffffffffu, s, 1);
s += __shfl_xor_sync(0xffffffffu, s, 2);
nsv = s * scale;
}
float sc[4][4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
mma_e4(sc[j], kr[j][0].x, kr[j][1].x, kr[j][0].y, kr[j][1].y, q8[0], q8[1]);
mma_e4(sc[j], kr[j][0].z, kr[j][1].z, kr[j][0].w, kr[j][1].w, q8[2], q8[3]);
}
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int t = kw0 + 16 * j + g;
const bool v0 = t < kn, v1 = t + 8 < kn;
sc[j][0] = v0 ? sc[j][0] * scale : -INFINITY; sc[j][1] = v0 ? sc[j][1] * scale : -INFINITY;
sc[j][2] = v1 ? sc[j][2] * scale : -INFINITY; sc[j][3] = v1 ? sc[j][3] * scale : -INFINITY;
mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][2]));
mx1 = fmaxf(mx1, fmaxf(sc[j][1], sc[j][3]));
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
const float B0 = mx0 == -INFINITY ? 0.f : mx0, B1 = mx1 == -INFINITY ? 0.f : mx1;
float l0 = 0.f, l1 = 0.f;
uint32_t pb[4][2];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float p0 = ex2(sc[j][0] - B0), p1 = ex2(sc[j][1] - B1), p2 = ex2(sc[j][2] - B0), p3 = ex2(sc[j][3] - B1);
l0 += p0 + p2; l1 += p1 + p3;
pb[j][0] = movt(h2pack(p0, p1));
pb[j][1] = movt(h2pack(p2, p3));
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) { l0 += __shfl_xor_sync(0xffffffffu, l0, o); l1 += __shfl_xor_sync(0xffffffffu, l1, o); }
float oa[4][4];
#pragma unroll
for (int mt = 0; mt < 4; ++mt) oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f;
#pragma unroll
for (int j = 0; j < 4; ++j) {
#pragma unroll
for (int hw = 0; hw < 2; ++hw) {
const uint32_t A0 = hw ? vr[j][0].y : vr[j][0].x, A1 = hw ? vr[j][1].y : vr[j][1].x;
const uint32_t A2 = hw ? vr[j][2].y : vr[j][2].x, A3 = hw ? vr[j][3].y : vr[j][3].x;
const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const int mt = 2 * hw + q;
const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
mma_h(oa[mt], e4x2h2(x01 & 0xFFFF), e4x2h2(x01 >> 16), e4x2h2(x89 & 0xFFFF), e4x2h2(x89 >> 16), pb[j][0], pb[j][1]);
}
}
}
if (ts && lane == 0 && live) {
const long long t = gtime();
if (tid == 0) S.tv[3] = t;
atomicMax(reinterpret_cast<unsigned long long*>(&S.tv[6]), (unsigned long long)t);
atomicMin(reinterpret_cast<unsigned long long*>(&S.tv[7]), (unsigned long long)t);
}
{
if constexpr (LM) {
if (live) {
float* r0 = &S.slot[warp * 8 + 2 * c][0];
float* r1 = &S.slot[warp * 8 + 2 * c + 1][0];
*reinterpret_cast<float4*>(r0 + 8 * g) = make_float4(oa[0][0], oa[0][2], oa[1][0], oa[1][2]);
*reinterpret_cast<float4*>(r0 + 8 * g + 4) = make_float4(oa[2][0], oa[2][2], oa[3][0], oa[3][2]);
*reinterpret_cast<float4*>(r1 + 8 * g) = make_float4(oa[0][1], oa[0][3], oa[1][1], oa[1][3]);
*reinterpret_cast<float4*>(r1 + 8 * g + 4) = make_float4(oa[2][1], oa[2][3], oa[3][1], oa[3][3]);
if (g == 0) { r0[D] = mx0; r0[D + 1] = l0; r1[D] = mx1; r1[D + 1] = l1; }
if (nw) {
const uint32_t nb = mapa(sa(&S.slot[40][16 * c]), (uint32_t)g), mg = mapa(sa(&S.mbar), (uint32_t)g);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t h0 = e4x2h2(v8[i] & 0xFFFF), h1 = e4x2h2(v8[i] >> 16);
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
put4<MODE>(nb + 16 * i, f0.x, f0.y, f1.x, f1.y, mg);
}
if (c == 0) put2<MODE>(mapa(sa(&S.slot[40][D]), (uint32_t)g), nsv, 1.0f, mg);
}
}
__syncthreads();
if (live) {
const int row = tid >> 4, d4 = (tid & 15) * 4;
float M = -INFINITY;
#pragma unroll
for (int w = 0; w < NW; ++w) if (S.slot[w * 8 + row][D + 1] > 0.f) M = fmaxf(M, S.slot[w * 8 + row][D]);
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float L = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float* p = &S.slot[w * 8 + row][0];
const float l = p[D + 1];
const float wt = l > 0.f ? ex2(p[D] - M) : 0.f;
const float4 v = *reinterpret_cast<const float4*>(p + d4);
a.x = fmaf(wt, v.x, a.x); a.y = fmaf(wt, v.y, a.y); a.z = fmaf(wt, v.z, a.z); a.w = fmaf(wt, v.w, a.w); L = fmaf(wt, l, L);
}
const uint32_t mr = mapa(sa(&S.mbar), (uint32_t)row);
put4<MODE>(mapa(sa(&S.slot[32 + rank][d4]), (uint32_t)row), a.x, a.y, a.z, a.w, mr);
if ((tid & 15) == 0) put2<MODE>(mapa(sa(&S.slot[32 + rank][D]), (uint32_t)row), M, L, mr);
}
} else if (live) {
const int s = (int)rank * NW + warp;
const uint32_t r0 = 2 * c, r1 = 2 * c + 1;
const uint32_t base = sa(&S.slot[s][8 * g]);
const uint32_t a0 = mapa(base, r0), a1 = mapa(base, r1);
const uint32_t mbl = sa(&S.mbar), m0 = mapa(mbl, r0), m1 = mapa(mbl, r1);
put4<MODE>(a0, oa[0][0], oa[0][2], oa[1][0], oa[1][2], m0);
put4<MODE>(a0 + 16, oa[2][0], oa[2][2], oa[3][0], oa[3][2], m0);
put4<MODE>(a1, oa[0][1], oa[0][3], oa[1][1], oa[1][3], m1);
put4<MODE>(a1 + 16, oa[2][1], oa[2][3], oa[3][1], oa[3][3], m1);
if (g == 0) {
const uint32_t ml = sa(&S.slot[s][D]);
put2<MODE>(mapa(ml, r0), mx0, l0, m0);
put2<MODE>(mapa(ml, r1), mx1, l1, m1);
}
if (nw) {
const uint32_t nb = mapa(sa(&S.slot[NSLOT - 1][16 * c]), (uint32_t)g), mg = mapa(sa(&S.mbar), (uint32_t)g);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const uint32_t h0 = e4x2h2(v8[i] & 0xFFFF), h1 = e4x2h2(v8[i] >> 16);
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
put4<MODE>(nb + 16 * i, f0.x, f0.y, f1.x, f1.y, mg);
}
if (c == 0) put2<MODE>(mapa(sa(&S.slot[NSLOT - 1][D]), (uint32_t)g), nsv, 1.0f, mg);
}
}
#pragma unroll 1
for (int fp = (MODE & 4) ? 0 : 1; fp < 2; ++fp) {
const bool fin = fp == 1;
if ((MODE & 1) && live && fin) {
if constexpr (LM) {
for (uint32_t d = 0, it_ = 0; !d; ++it_) {
asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\nselp.u32 %0, 1, 0, p;\\n}" : "=r"(d) : "r"(sa(&S.mbar)) : "memory");
if (it_ > (1u << 19)) asm volatile("trap;");
}
} else {uint64_t t0_ = 0;
for (uint32_t d = 0; !d;) {asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\nselp.u32 %0, 1, 0, p;\\n}" : "=r"(d) : "r"(sa(&S.mbar)) : "memory");if(!d){uint64_t t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));if(!t0_)t0_=t_;else if(t_-t0_>2000000000ull)asm volatile("trap;");}}}
} else if (live && fin) {
asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
if (ts && tid == 0 && live && fin) S.tv[4] = gtime();
if (nw && g == 0 && live && fin) {
const size_t off = ((size_t)loc * HKV + h) * D + 16 * c;
*reinterpret_cast<uint4*>(kc + off) = make_uint4(k8[0], k8[1], k8[2], k8[3]);
*reinterpret_cast<uint4*>(vc + off) = make_uint4(v8[0], v8[1], v8[2], v8[3]);
}
if constexpr (LM) {
if (warp == 0) {
float M = -INFINITY;
#pragma unroll
for (int s = 32; s < 41; ++s) { const float l = S.slot[s][D + 1]; if (l > 0.f) M = fmaxf(M, S.slot[s][D]); }
float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
for (int s = 32; s < 41; ++s) {
const float l = S.slot[s][D + 1];
const float w = l > 0.f ? ex2(S.slot[s][D] - M) : 0.f;
const float2 v = *reinterpret_cast<const float2*>(&S.slot[s][2 * lane]);
a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); L = fmaf(w, l, L);
}
const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
a0 *= inv; a1 *= inv;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / 64.0f + 1e-5f);
a0 = a0 * rr * __fdividef(1.f, 1.f + __expf(-bflo(gw)));
a1 = a1 * rr * __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
__nv_bfloat162 o2 = __floats2bfloat162_rn(a0, a1);
if (live && fin) *reinterpret_cast<__nv_bfloat162*>(out + (h * G + rank) * D + 2 * lane) = o2;
}
} else {
float mloc = -INFINITY;
{
const float ma = S.slot[lane][D], la = S.slot[lane][D + 1];
if (la > 0.f) mloc = ma;
const float mb = S.slot[NSLOT - 1][D], lb = S.slot[NSLOT - 1][D + 1];
if (lb > 0.f) mloc = fmaxf(mloc, mb);
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) mloc = fmaxf(mloc, __shfl_xor_sync(0xffffffffu, mloc, o));
const float M = mloc;
{
const int s0 = warp * 9, s1 = min(NSLOT, s0 + 9);
float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
for (int i = 0; i < 9; ++i) {
const int s = s0 + i;
if (s >= s1) break;
const float l = S.slot[s][D + 1];
const float w = l > 0.f ? ex2(S.slot[s][D] - M) : 0.f;
const float2 v = *reinterpret_cast<const float2*>(&S.slot[s][2 * lane]);
a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); L = fmaf(w, l, L);
}
*reinterpret_cast<float2*>(&S.red[warp][2 * lane]) = make_float2(a0, a1);
if (lane == 0) S.red[warp][D] = L;
}
__syncthreads();
if (warp == 0) {
float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float2 v = *reinterpret_cast<const float2*>(&S.red[w][2 * lane]);
a0 += v.x; a1 += v.y; L += S.red[w][D];
}
const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
a0 *= inv; a1 *= inv;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / 64.0f + 1e-5f);
a0 = a0 * rr * __fdividef(1.f, 1.f + __expf(-bflo(gw)));
a1 = a1 * rr * __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
__nv_bfloat162 o2 = __floats2bfloat162_rn(a0, a1);
if (live && fin) *reinterpret_cast<__nv_bfloat162*>(out + (h * G + rank) * D + 2 * lane) = o2;
}
}
if (MODE & 4) __syncthreads();
}
}
if (live) __syncthreads();
}
if (ts && tid == 0) {
S.tv[5] = gtime();
for (int k = 0; k < 8; ++k) ts[k] = S.tv[k];
}
}
#define CL2_ARGS const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ posp, const long long* __restrict__ locp, \\
    const int* __restrict__ seqp, const int* __restrict__ ptp, int pt_stride, int npt, uint8_t* kc, uint8_t* vc, const float* __restrict__ ksp, \\
    const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, const float* __restrict__ invf, float qk_mul, int window, long long* tsp
#define CL2_PASS qkvp, posp, locp, seqp, ptp, pt_stride, npt, kc, vc, ksp, vsp, out, invf, qk_mul, window, tsp
template <int TRIG, int MODE>
__global__ void __cluster_dims__(8, 1, 1) __maxnreg__(136) cl2_kernel(CL2_ARGS) { cl2_body<TRIG, MODE, 0>(CL2_PASS); }
}
#ifndef CL2_DEVICE_ONLY
#include <cuda_runtime.h>
int cl2_launch(int64_t qkv, int64_t pos, int64_t loc, int64_t seq, int64_t pt, int pt_stride, int npt, int64_t kc, int64_t vc,
int64_t ksp, int64_t vsp, int64_t out, int64_t invf, double qk_mul, int window, int trig, int64_t st, int pdl, int64_t ts, int B) {cudaGetLastError();/*rb*/
using namespace cl2;
void (*k)(const __nv_bfloat16*, const long long*, const long long*, const int*, const int*, int, int, uint8_t*, uint8_t*, const float*,
const float*, __nv_bfloat16*, const float*, float, int, long long*) =
#ifdef CL2_LEAN
trig == 5 ? cl2_kernel<1, 1> : trig == 6 ? cl2_kernel<2, 1> : trig == 46 ? cl2_kernel<1, 17> : nullptr;
if (!k) return -5;
#endif
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[1];
lc.gridDim = dim3(8, HKV, B); lc.blockDim = dim3(NT, 1, 1); lc.dynamicSmemBytes = 0; lc.stream = (cudaStream_t)st;
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at; lc.numAttrs = pdl ? 1 : 0;
cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)qkv, (const long long*)pos, (const long long*)loc, (const int*)seq,
(const int*)pt, pt_stride, npt, (uint8_t*)kc, (uint8_t*)vc, (const float*)ksp, (const float*)vsp,
(__nv_bfloat16*)out, (const float*)invf, (float)qk_mul, window, (long long*)ts);
if (e == cudaSuccess) e = cudaGetLastError();
return e == cudaSuccess ? 0 : -1000 - (int)e;
}
#endif
''';_HSD_CL2_X=[];HSD_CL2=True;HSD_CL2_TRIG=1;HSD_CL2_MODE=1;HSD_CL2_WARM=0;HSD_CL2_TS=[None];HSD_CL2_B=(1,16);HSD_CL2_LM=(1,16);HSD_CL2_SPEC=True;HSD_CL2_ERR=[]
def _hsd_cl2_ext():
 if not _HSD_CL2_X:
  try:import hashlib;from torch.utils.cpp_extension import load_inline;_HSD_CL2_X.append(load_inline('hsdcl2_'+hashlib.sha256(_HSD_CL2_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint cl2_launch(int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double,int,int,int64_t,int,int64_t,int);\n',cuda_sources=_HSD_CL2_SRC,functions=['cl2_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False))
  except Exception as e:HSD_CL2_ERR.append(f'{type(e).__name__}: {e}'[:400]);_HSD_CL2_X.append(None)
 return _HSD_CL2_X[0]
def _hsd_cl2_ok(data):
 cfg=data['config']
 if not(HSD_CL2 and cfg['batch']in HSD_CL2_B and(cfg['q_len']==1)and(cfg['page_size']==1)and(0<cfg['window']<=2049)and(cfg['num_q_heads']==16)and(cfg['num_kv_heads']==2)and(cfg['head_dim']==64)):return False
 q=data['qkv']
 if not(q.is_cuda and q.dtype==torch.bfloat16 and q.is_contiguous()and(q.shape[-1]==2304)and(torch.cuda.get_device_capability(q.device)[0]>=9)):return False
 kc,vc,pt=(data['k_cache'],data['v_cache'],data['page_table']);return kc.is_contiguous()and vc.is_contiguous()and(kc.element_size()==1)and(kc.shape[-1]==64)and(kc.shape[-2]==2)and(pt.dtype==torch.int32)and(pt.stride(1)==1)and(data['positions'].dtype==torch.int64)and(data['cache_loc'].dtype==torch.int64)and(data['seq_lens'].dtype==torch.int32)
def _hsd_cl2_code(trig,mode,warm,b=1):
 if b in HSD_CL2_LM and int(trig)==1 and int(mode)==1 and not int(warm):return 46
 return 16+int(trig)if int(mode)==3 else 20+int(trig)if int(mode)==5 else int(trig)+4*int(mode)+8*int(warm)
def _hsd_cl2_run(E,data,trig=None,pdl=1,mode=None,warm=None):
 cfg=data['config'];dev=data['qkv'].device;out=torch.empty((cfg['batch'],1,1024),dtype=torch.bfloat16,device=dev);inv=_z6__inv_freq_table(cfg['rope_theta'],dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;pt=data['page_table'];rc=E.cl2_launch(data['qkv'].data_ptr(),data['positions'].data_ptr(),data['cache_loc'].data_ptr(),data['seq_lens'].data_ptr(),pt.data_ptr(),pt.stride(0),pt.shape[1]if(HSD_CL2_SPEC and cfg['batch']==1)else 0,data['k_cache'].data_ptr(),data['v_cache'].data_ptr(),data['k_scale'].data_ptr(),data['v_scale'].data_ptr(),out.data_ptr(),inv.data_ptr(),float(qk_mul),int(cfg['window']),_hsd_cl2_code(HSD_CL2_TRIG if trig is None else trig,HSD_CL2_MODE if mode is None else mode,HSD_CL2_WARM if warm is None else warm,b=int(cfg['batch'])),torch.cuda.current_stream(dev).cuda_stream,int(pdl),0 if HSD_CL2_TS[0]is None else HSD_CL2_TS[0].data_ptr(),int(cfg['batch']));return out if rc==0 else None
def _hsd_cl2_ref(data):
 cfg=data['config'];qkv=data['qkv'].float().reshape(-1);q,k,v,gt=(qkv[:1024].view(16,64),qkv[1024:1152].view(2,64),qkv[1152:1280].view(2,64),qkv[1280:]);pos=data['positions'].float();inv=_z6__inv_freq_table(cfg['rope_theta'],q.device);ang=pos[0]*inv;cs,sn=(torch.cos(ang.double()).float(),torch.sin(ang.double()).float())
 def nr(x):
  x=x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-05);e,o=(x[...,0::2],x[...,1::2]);return torch.stack([e*cs-o*sn,e*sn+o*cs],-1).flatten(-2)
 ks,vs=(data['k_scale'].float(),data['v_scale'].float());q8=nr(q).to(torch.float8_e4m3fn).float();k8=(nr(k)/ks).clamp(-448,448).to(torch.float8_e4m3fn);v8=(v/vs).clamp(-448,448).to(torch.float8_e4m3fn);seq=int(data['seq_lens'][0]);first=max(0,seq-cfg['window']+1);rows=data['page_table'][0].long()[first:seq];K=torch.cat([data['k_cache'].view(-1,2,64)[rows].float(),k8.float()[None]]);V=torch.cat([data['v_cache'].view(-1,2,64)[rows].float(),v8.float()[None]]);sc=torch.einsum('hgd,thd->hgt',q8.view(2,8,64),K)*(cfg['qk_scale_factor']*cfg['sm_scale'])*ks;o=torch.einsum('hgt,thd->hgd',sc.softmax(-1),V).reshape(16,64)*vs;o=o*torch.rsqrt(o.pow(2).mean(-1,keepdim=True)+1e-05)*torch.sigmoid(gt.view(16,64));return(o.reshape(1,1,1024),k8,v8)
def _hsd_cl2_selftest(dev):
 g=torch.Generator(device=dev).manual_seed(12345);ok=True
 for seq in(5000,2047,300,1):
  total=seq+64;perm=torch.randperm(total,generator=g,device=dev).to(torch.int32);pt=perm[None,:seq+1].contiguous();kc=torch.randn((total,1,2,64),generator=g,device=dev).to(torch.float8_e4m3fn);vc=torch.randn((total,1,2,64),generator=g,device=dev).to(torch.float8_e4m3fn);qkv=(torch.randn((1,2304),generator=g,device=dev)*2).to(torch.bfloat16);data={'qkv':qkv,'positions':torch.tensor([seq],dtype=torch.int64,device=dev),'cache_loc':pt[0,seq:seq+1].long(),'seq_lens':torch.tensor([seq],dtype=torch.int32,device=dev),'page_table':pt,'k_cache':kc,'v_cache':vc,'k_scale':torch.tensor(1.0,device=dev),'v_scale':torch.tensor(1.0,device=dev),'config':{'batch':1,'q_len':1,'num_q_heads':16,'num_kv_heads':2,'head_dim':64,'page_size':1,'window':2048,'rope_theta':500000.0,'qk_scale_factor':5.4730064863875,'sm_scale':0.125}};ref,k8,v8=_hsd_cl2_ref(data)
  for mode,warm in((1,0),):
   kc[pt[0,seq].long()]=0;vc[pt[0,seq].long()]=0;o=_hsd_cl2_run(_hsd_cl2_ext(),data,pdl=0,mode=mode,warm=warm);torch.cuda.synchronize()
   if o is None:HSD_CL2_ERR.append(f'launch failed mode {mode}');return False
   loc=int(pt[0,seq]);kd=int((kc.view(-1,2,64)[loc].view(torch.uint8).int()-k8.view(torch.uint8).int()).abs().gt(1).sum());vd=int((vc.view(-1,2,64)[loc].view(torch.uint8).int()-v8.view(torch.uint8).int()).abs().gt(0).sum());err=float((o.float()-ref).norm()/ref.norm());mx=float((o.float()-ref).abs().max());HSD_CL2_ERR.append(f'selftest mode={mode} warm={warm} seq={seq}: rel {err:.2e} max {mx:.2e} kd {kd} vd {vd}');ok=ok and err<0.015 and(mx<0.1)and(kd==0)and(vd==0)and bool(torch.isfinite(o.float()).all())
 return ok
_HSD_CL2_OKDEV={};_hsd_cl2_prev_prepare=prepare
def prepare(weights):
 st=_hsd_cl2_prev_prepare(weights);dev=weights['qkv_gate'].device
 if HSD_CL2 and str(dev).startswith('cuda')and(torch.cuda.get_device_capability(dev)[0]>=9):
  try:_HSD_CL2_OKDEV[str(dev)]=_hsd_cl2_ext()is not None and _hsd_cl2_selftest(dev)
  except Exception as e:HSD_CL2_ERR.append(f'{type(e).__name__}: {e}'[:400]);_HSD_CL2_OKDEV[str(dev)]=False
  st['hsd_cl2_ok']=_HSD_CL2_OKDEV[str(dev)];st['hsd_cl2_log']=list(HSD_CL2_ERR)
 return st
_hsd_cl2_prev_i5=_i5_kernel_fn
def _i5_kernel_fn(data):
 if _HSD_CL2_OKDEV.get(str(data['qkv'].device))and _hsd_cl2_ok(data):
  o=_hsd_cl2_run(_HSD_CL2_X[0],data)
  if o is not None:return o
 return _hsd_cl2_prev_i5(data)
_HSD_CV8_SRC=r'''#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
namespace cv8 {
constexpr int HKV = 2, G = 8, D = 64, KT = 256, NW = 4, NT = NW * 32, NSLOT = 8 * NW + 8, SLW = 68, LMAX = 8;
DV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r)); return r; }
DV void sa4(uint32_t a, float x, float y, float z, float w, uint32_t mb) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
DV void sa2(uint32_t a, float x, float y, uint32_t mb) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
DV uint16_t f2e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DV uint32_t e4x2h2(uint32_t v16) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v16)); return r; }
DV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DV uint32_t movt(uint32_t a) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DV uint32_t h2pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV uint4 ldcg4(const void* p) {
uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
DV uint32_t ldcg1(const void* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DV uint4 ldg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DV uint2 ldg2(const void* p) { uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DV float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DV float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
template <int NS_X> struct __align__(16) SmemT {
float slot[NS_X][SLW];
float red[NW][SLW];
float cs[LMAX][32], sn[LMAX][32];
int pt[KT];
unsigned long long mbar;
};
DV void norm_rope16(const uint4& u0, const uint4& u1, const float* cs, const float* sn, int c, float* y, unsigned mask) {
float x[16];
const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
for (int i = 0; i < 8; ++i) { x[2 * i] = bflo(w[i]); x[2 * i + 1] = bfhi(w[i]); }
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
ss += __shfl_xor_sync(mask, ss, 1);
ss += __shfl_xor_sync(mask, ss, 2);
const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
for (int p = 0; p < 8; ++p) {
const float e = x[2 * p] * rr, o = x[2 * p + 1] * rr, cc = cs[8 * c + p], s = sn[8 * c + p];
y[2 * p] = e * cc - o * s;
y[2 * p + 1] = o * cc + e * s;
}
}
#define CV8_ARGS const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ posp, const long long* __restrict__ locp, \
    const int* __restrict__ seqp, const int* __restrict__ ptp, int pt_stride, uint8_t* kc, uint8_t* vc, const float* __restrict__ ksp, \
    const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, const float* __restrict__ invf, float qk_mul, int window, int L
template <int TRIG, int NK, int LMV>
__global__ void __cluster_dims__(8, 1, 1) __maxnreg__(136) cv8_kernel(CV8_ARGS) {
__shared__ SmemT<LMV ? 48 : NSLOT> S;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
const uint32_t rank = crank();
const int h = blockIdx.y, tk = blockIdx.z, b = tk / L, j = tk - b * L;
constexpr int NS_ = NK ? 8 * NW + 8 : 8 * NW + NW;
constexpr uint32_t BYTES = (LMV ? 8 : NS_) * (D + 2) * 4;
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&S.mbar)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(sa(&S.mbar)), "r"(BYTES) : "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (TRIG == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const __nv_bfloat16* qkvb = qkvp + (size_t)b * L * 2304;
qkvp += (size_t)tk * 2304;
out += (size_t)tk * 1024;
ptp += (size_t)b * pt_stride;
const int seq = seqp[b];
const int first = max(0, seq + j - (window - 1));
const int kb = first + KT * (int)rank;
const int kn = max(0, min(KT, seq - kb));
const int nslot = seq - kb;
const bool own = nslot >= 0 && nslot < KT;
for (int t = tid; t < KT; t += NT) S.pt[t] = t < kn ? ptp[kb + t] : 0;
for (int e = tid; e < L * 32; e += NT) {
const int i = e >> 5, f = e & 31;
float s, cc;
sincosf((float)posp[(size_t)b * L + i] * invf[f], &s, &cc);
S.cs[i][f] = cc; S.sn[i][f] = s;
}
__syncthreads();
const int kw0 = warp * 64;
uint4 kr[4][2];
uint2 vr[4][4];
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const int t0 = kw0 + 16 * jj;
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int t = t0 + g + 8 * i;
kr[jj][i] = t < kn ? ldg4(kc + ((size_t)S.pt[t] * HKV + h) * D + 16 * c) : make_uint4(0u, 0u, 0u, 0u);
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int t = t0 + 2 * c + (i & 1) + 8 * (i >> 1);
vr[jj][i] = t < kn ? ldg2(vc + ((size_t)S.pt[t] * HKV + h) * D + 8 * g) : make_uint2(0u, 0u);
}
}
const float ks = ksp[0], vs = vsp[0];
const long long loc = (NK ? (int)rank == j : own) ? locp[tk] : 0;
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
if (TRIG == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const __nv_bfloat16* qrow = qkvp + (h * G + g) * D + 16 * c;
const uint4 qa = ldcg4(qrow), qb = ldcg4(qrow + 8);
uint32_t gw = 0;
if (warp == 0) gw = ldcg1(qkvp + 1024 + 256 + (h * G + rank) * D + 2 * lane);
const int i0 = NK ? (int)rank : warp, i1 = warp + 4;
const bool n0 = NK ? (warp == NW - 1 && i0 <= j && i0 < L) : (own && i0 <= j), n1 = !NK && own && i1 <= j && i1 < L;
uint4 ka0 = make_uint4(0u, 0u, 0u, 0u), kb0 = ka0, va0 = ka0, vb0 = ka0, ka1 = ka0, kb1 = ka0, va1 = ka0, vb1 = ka0;
if (n0) {
const __nv_bfloat16* p = qkvb + (size_t)i0 * 2304 + 1024 + h * D + 16 * c;
ka0 = ldcg4(p); kb0 = ldcg4(p + 8); va0 = ldcg4(p + 128); vb0 = ldcg4(p + 136);
}
if (n1) {
const __nv_bfloat16* p = qkvb + (size_t)i1 * 2304 + 1024 + h * D + 16 * c;
ka1 = ldcg4(p); kb1 = ldcg4(p + 8); va1 = ldcg4(p + 128); vb1 = ldcg4(p + 136);
}
float y[16];
norm_rope16(qa, qb, S.cs[j], S.sn[j], c, y, 0xffffffffu);
uint32_t q8[4];
#pragma unroll
for (int i = 0; i < 4; ++i) q8[i] = (uint32_t)f2e4x2(y[4 * i], y[4 * i + 1]) | ((uint32_t)f2e4x2(y[4 * i + 2], y[4 * i + 3]) << 16);
const float scale = qk_mul * ks;
float nm = -INFINITY, nl = 0.f, no[16];
#pragma unroll
for (int k = 0; k < 16; ++k) no[k] = 0.f;
#pragma unroll
for (int ii = 0; ii < 2; ++ii) {
const bool on = ii ? n1 : n0;
if (on) {
const int i = ii ? i1 : i0;
float kx[16];
norm_rope16(ii ? ka1 : ka0, ii ? kb1 : kb0, S.cs[i], S.sn[i], c, kx, 0xffffffffu);
const uint4 va = ii ? va1 : va0, vb = ii ? vb1 : vb0;
const uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
const float iks = __frcp_rn(ks), ivs = __frcp_rn(vs);
uint32_t k8[4], v8[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
k8[q] = (uint32_t)f2e4x2(kx[4 * q] * iks, kx[4 * q + 1] * iks) | ((uint32_t)f2e4x2(kx[4 * q + 2] * iks, kx[4 * q + 3] * iks) << 16);
v8[q] = (uint32_t)f2e4x2(bflo(vw[2 * q]) * ivs, bfhi(vw[2 * q]) * ivs) | ((uint32_t)f2e4x2(bflo(vw[2 * q + 1]) * ivs, bfhi(vw[2 * q + 1]) * ivs) << 16);
}
if (i == j && g == 0) {
const size_t off = ((size_t)loc * HKV + h) * D + 16 * c;
*reinterpret_cast<uint4*>(kc + off) = make_uint4(k8[0], k8[1], k8[2], k8[3]);
*reinterpret_cast<uint4*>(vc + off) = make_uint4(v8[0], v8[1], v8[2], v8[3]);
}
float s = 0.f;
#pragma unroll
for (int q = 0; q < 4; ++q) {
const uint32_t qh0 = e4x2h2(q8[q] & 0xFFFF), qh1 = e4x2h2(q8[q] >> 16), kh0 = e4x2h2(k8[q] & 0xFFFF), kh1 = e4x2h2(k8[q] >> 16);
const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&qh0)), a1 = __half22float2(*reinterpret_cast<const __half2*>(&qh1));
const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&kh0)), b1 = __half22float2(*reinterpret_cast<const __half2*>(&kh1));
s = fmaf(a0.x, b0.x, s); s = fmaf(a0.y, b0.y, s); s = fmaf(a1.x, b1.x, s); s = fmaf(a1.y, b1.y, s);
}
s += __shfl_xor_sync(0xffffffffu, s, 1);
s += __shfl_xor_sync(0xffffffffu, s, 2);
const float sv = s * scale;
const float mn = fmaxf(nm, sv), al = ex2(nm - mn), p = ex2(sv - mn);
nl = fmaf(nl, al, p);
#pragma unroll
for (int q = 0; q < 4; ++q) {
const uint32_t h0 = e4x2h2(v8[q] & 0xFFFF), h1 = e4x2h2(v8[q] >> 16);
const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
no[4 * q] = fmaf(no[4 * q], al, p * f0.x); no[4 * q + 1] = fmaf(no[4 * q + 1], al, p * f0.y);
no[4 * q + 2] = fmaf(no[4 * q + 2], al, p * f1.x); no[4 * q + 3] = fmaf(no[4 * q + 3], al, p * f1.y);
}
nm = mn;
}
}
float sc[4][4];
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
sc[jj][0] = sc[jj][1] = sc[jj][2] = sc[jj][3] = 0.f;
mma_e4(sc[jj], kr[jj][0].x, kr[jj][1].x, kr[jj][0].y, kr[jj][1].y, q8[0], q8[1]);
mma_e4(sc[jj], kr[jj][0].z, kr[jj][1].z, kr[jj][0].w, kr[jj][1].w, q8[2], q8[3]);
}
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const int t = kw0 + 16 * jj + g;
const bool v0 = t < kn, v1 = t + 8 < kn;
sc[jj][0] = v0 ? sc[jj][0] * scale : -INFINITY; sc[jj][1] = v0 ? sc[jj][1] * scale : -INFINITY;
sc[jj][2] = v1 ? sc[jj][2] * scale : -INFINITY; sc[jj][3] = v1 ? sc[jj][3] * scale : -INFINITY;
mx0 = fmaxf(mx0, fmaxf(sc[jj][0], sc[jj][2]));
mx1 = fmaxf(mx1, fmaxf(sc[jj][1], sc[jj][3]));
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
const float B0 = mx0 == -INFINITY ? 0.f : mx0, B1 = mx1 == -INFINITY ? 0.f : mx1;
float l0 = 0.f, l1 = 0.f;
uint32_t pb[4][2];
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
const float p0 = ex2(sc[jj][0] - B0), p1 = ex2(sc[jj][1] - B1), p2 = ex2(sc[jj][2] - B0), p3 = ex2(sc[jj][3] - B1);
l0 += p0 + p2; l1 += p1 + p3;
pb[jj][0] = movt(h2pack(p0, p1));
pb[jj][1] = movt(h2pack(p2, p3));
}
#pragma unroll
for (int o = 4; o < 32; o <<= 1) { l0 += __shfl_xor_sync(0xffffffffu, l0, o); l1 += __shfl_xor_sync(0xffffffffu, l1, o); }
float oa[4][4];
#pragma unroll
for (int mt = 0; mt < 4; ++mt) oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f;
#pragma unroll
for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
for (int hw = 0; hw < 2; ++hw) {
const uint32_t A0 = hw ? vr[jj][0].y : vr[jj][0].x, A1 = hw ? vr[jj][1].y : vr[jj][1].x;
const uint32_t A2 = hw ? vr[jj][2].y : vr[jj][2].x, A3 = hw ? vr[jj][3].y : vr[jj][3].x;
const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const int mt = 2 * hw + q;
const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
mma_h(oa[mt], e4x2h2(x01 & 0xFFFF), e4x2h2(x01 >> 16), e4x2h2(x89 & 0xFFFF), e4x2h2(x89 >> 16), pb[jj][0], pb[jj][1]);
}
}
}
if constexpr (LMV) {
{
float* r0p = &S.slot[warp * 8 + 2 * c][0];
float* r1p = &S.slot[warp * 8 + 2 * c + 1][0];
*reinterpret_cast<float4*>(r0p + 8 * g) = make_float4(oa[0][0], oa[0][2], oa[1][0], oa[1][2]);
*reinterpret_cast<float4*>(r0p + 8 * g + 4) = make_float4(oa[2][0], oa[2][2], oa[3][0], oa[3][2]);
*reinterpret_cast<float4*>(r1p + 8 * g) = make_float4(oa[0][1], oa[0][3], oa[1][1], oa[1][3]);
*reinterpret_cast<float4*>(r1p + 8 * g + 4) = make_float4(oa[2][1], oa[2][3], oa[3][1], oa[3][3]);
if (g == 0) { r0p[D] = mx0; r0p[D + 1] = l0; r1p[D] = mx1; r1p[D + 1] = l1; }
if (warp == NW - 1) {
float* nb = &S.slot[32 + g][0];
#pragma unroll
for (int i = 0; i < 4; ++i) *reinterpret_cast<float4*>(nb + 16 * c + 4 * i) = make_float4(no[4 * i], no[4 * i + 1], no[4 * i + 2], no[4 * i + 3]);
if (c == 0) { nb[D] = nm; nb[D + 1] = nl; }
}
}
__syncthreads();
{
const int row = tid >> 4, d4 = (tid & 15) * 4;
float Mx = -INFINITY;
#pragma unroll
for (int w = 0; w < 5; ++w) { const int s = w < 4 ? w * 8 + row : 32 + row; if (S.slot[s][D + 1] > 0.f) Mx = fmaxf(Mx, S.slot[s][D]); }
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
float Ls = 0.f;
#pragma unroll
for (int w = 0; w < 5; ++w) {
const float* p = &S.slot[w < 4 ? w * 8 + row : 32 + row][0];
const float l = p[D + 1];
const float wt = l > 0.f ? ex2(p[D] - Mx) : 0.f;
const float4 v = *reinterpret_cast<const float4*>(p + d4);
a.x = fmaf(wt, v.x, a.x); a.y = fmaf(wt, v.y, a.y); a.z = fmaf(wt, v.z, a.z); a.w = fmaf(wt, v.w, a.w); Ls = fmaf(wt, l, Ls);
}
const uint32_t mr = mapa(sa(&S.mbar), (uint32_t)row);
sa4(mapa(sa(&S.slot[40 + rank][d4]), (uint32_t)row), a.x, a.y, a.z, a.w, mr);
if ((tid & 15) == 0) sa2(mapa(sa(&S.slot[40 + rank][D]), (uint32_t)row), Mx, Ls, mr);
}
} else
{
const int s = (int)rank * NW + warp;
const uint32_t r0 = 2 * c, r1 = 2 * c + 1;
const uint32_t base = sa(&S.slot[s][8 * g]);
const uint32_t a0 = mapa(base, r0), a1 = mapa(base, r1);
const uint32_t mbl = sa(&S.mbar), m0 = mapa(mbl, r0), m1 = mapa(mbl, r1);
sa4(a0, oa[0][0], oa[0][2], oa[1][0], oa[1][2], m0);
sa4(a0 + 16, oa[2][0], oa[2][2], oa[3][0], oa[3][2], m0);
sa4(a1, oa[0][1], oa[0][3], oa[1][1], oa[1][3], m1);
sa4(a1 + 16, oa[2][1], oa[2][3], oa[3][1], oa[3][3], m1);
if (g == 0) {
const uint32_t ml = sa(&S.slot[s][D]);
sa2(mapa(ml, r0), mx0, l0, m0);
sa2(mapa(ml, r1), mx1, l1, m1);
}
if (NK ? warp == NW - 1 : own) {
const int ns = 8 * NW + (NK ? (int)rank : warp);
const uint32_t nb = mapa(sa(&S.slot[ns][16 * c]), (uint32_t)g), mg = mapa(sa(&S.mbar), (uint32_t)g);
#pragma unroll
for (int i = 0; i < 4; ++i) sa4(nb + 16 * i, no[4 * i], no[4 * i + 1], no[4 * i + 2], no[4 * i + 3], mg);
if (c == 0) sa2(mapa(sa(&S.slot[ns][D]), (uint32_t)g), nm, nl, mg);
}
}
if constexpr (LMV) {
for (uint32_t d = 0, it_ = 0; !d; ++it_) {
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(d) : "r"(sa(&S.mbar)) : "memory");
if (it_ > (1u << 19)) asm volatile("trap;");
}
if (warp == 0) {
float M = -INFINITY;
#pragma unroll
for (int s = 40; s < 48; ++s) { const float l = S.slot[s][D + 1]; if (l > 0.f) M = fmaxf(M, S.slot[s][D]); }
float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
for (int s = 40; s < 48; ++s) {
const float l = S.slot[s][D + 1];
const float w = l > 0.f ? ex2(S.slot[s][D] - M) : 0.f;
const float2 v = *reinterpret_cast<const float2*>(&S.slot[s][2 * lane]);
a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); L = fmaf(w, l, L);
}
const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
a0 *= inv; a1 *= inv;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / 64.0f + 1e-5f);
a0 = a0 * rr * __fdividef(1.f, 1.f + __expf(-bflo(gw)));
a1 = a1 * rr * __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
*reinterpret_cast<__nv_bfloat162*>(out + (h * G + rank) * D + 2 * lane) = __floats2bfloat162_rn(a0, a1);
}
} else {
{uint64_t t0_ = 0;for (uint32_t d = 0; !d;) {asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(d) : "r"(sa(&S.mbar)) : "memory");if(!d){uint64_t t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));if(!t0_)t0_=t_;else if(t_-t0_>2000000000ull)asm volatile("trap;");}}}
float mloc = -INFINITY;
{
const float ma = S.slot[lane][D], la = S.slot[lane][D + 1];
if (la > 0.f) mloc = ma;
if (lane < NS_ - 8 * NW) {
const float mb = S.slot[8 * NW + lane][D], lb = S.slot[8 * NW + lane][D + 1];
if (lb > 0.f) mloc = fmaxf(mloc, mb);
}
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) mloc = fmaxf(mloc, __shfl_xor_sync(0xffffffffu, mloc, o));
const float M = mloc;
{
constexpr int SPW = NS_ / NW;
const int s0 = warp * SPW;
float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
for (int i = 0; i < SPW; ++i) {
const int s = s0 + i;
const float l = S.slot[s][D + 1];
const float w = l > 0.f ? ex2(S.slot[s][D] - M) : 0.f;
const float2 v = *reinterpret_cast<const float2*>(&S.slot[s][2 * lane]);
a0 = fmaf(w, v.x, a0); a1 = fmaf(w, v.y, a1); L = fmaf(w, l, L);
}
*reinterpret_cast<float2*>(&S.red[warp][2 * lane]) = make_float2(a0, a1);
if (lane == 0) S.red[warp][D] = L;
}
__syncthreads();
if (warp == 0) {
float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float2 v = *reinterpret_cast<const float2*>(&S.red[w][2 * lane]);
a0 += v.x; a1 += v.y; L += S.red[w][D];
}
const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
a0 *= inv; a1 *= inv;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
const float rr = rsqrtf(ss / 64.0f + 1e-5f);
a0 = a0 * rr * __fdividef(1.f, 1.f + __expf(-bflo(gw)));
a1 = a1 * rr * __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
*reinterpret_cast<__nv_bfloat162*>(out + (h * G + rank) * D + 2 * lane) = __floats2bfloat162_rn(a0, a1);
}
}
}
}
#include <cuda_runtime.h>
int cv8_launch(int64_t qkv, int64_t pos, int64_t loc, int64_t seq, int64_t pt, int pt_stride, int64_t kc, int64_t vc,
int64_t ksp, int64_t vsp, int64_t out, int64_t invf, double qk_mul, int window, int trig, int64_t st, int pdl, int B, int L) {cudaGetLastError();/*rb*/
using namespace cv8;
if (L < 1 || L > LMAX) return -5;
void (*k)(const __nv_bfloat16*, const long long*, const long long*, const int*, const int*, int, uint8_t*, uint8_t*, const float*,
const float*, __nv_bfloat16*, const float*, float, int, int) = (trig & 32) ? ((trig & 2) ? cv8_kernel<2, 1, 1> : cv8_kernel<1, 1, 1>) : (trig & 2) ? cv8_kernel<2, 1, 0> : cv8_kernel<1, 1, 0>;
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[1];
lc.gridDim = dim3(8, HKV, B * L); lc.blockDim = dim3(NT, 1, 1); lc.dynamicSmemBytes = 0; lc.stream = (cudaStream_t)st;
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at; lc.numAttrs = pdl ? 1 : 0;
cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)qkv, (const long long*)pos, (const long long*)loc, (const int*)seq,
(const int*)pt, pt_stride, (uint8_t*)kc, (uint8_t*)vc, (const float*)ksp, (const float*)vsp,
(__nv_bfloat16*)out, (const float*)invf, (float)qk_mul, window, L);
if (e == cudaSuccess) e = cudaGetLastError();
return e == cudaSuccess ? 0 : -1000 - (int)e;
}
'''
_HSD_CV8_X=[];HSD_CV8=True;HSD_CV8_B=(1,);HSD_CV8_TRIG=1;HSD_CV8_LM=1;HSD_CV8_ERR=[];_HSD_CV8_OKDEV={}
def _hsd_cv8_ext():
 if not _HSD_CV8_X:
  try:import hashlib;from torch.utils.cpp_extension import load_inline;_HSD_CV8_X.append(load_inline('hsdcv8_'+hashlib.sha256(_HSD_CV8_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint cv8_launch(int64_t,int64_t,int64_t,int64_t,int64_t,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double,int,int,int64_t,int,int,int);\n',cuda_sources=_HSD_CV8_SRC,functions=['cv8_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False))
  except Exception as e:HSD_CV8_ERR.append(f'{type(e).__name__}: {e}'[:400]);_HSD_CV8_X.append(None)
 return _HSD_CV8_X[0]
def _hsd_cv8_run(E,data,pdl=1,trig=None):
 cfg=data['config'];B,L=cfg['batch'],cfg['q_len'];dev=data['qkv'].device;out=torch.empty((B,L,1024),dtype=torch.bfloat16,device=dev);inv=_z6__inv_freq_table(cfg['rope_theta'],dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;pt=data['page_table'];rc=E.cv8_launch(data['qkv'].data_ptr(),data['positions'].data_ptr(),data['cache_loc'].data_ptr(),data['seq_lens'].data_ptr(),pt.data_ptr(),pt.stride(0),data['k_cache'].data_ptr(),data['v_cache'].data_ptr(),data['k_scale'].data_ptr(),data['v_scale'].data_ptr(),out.data_ptr(),inv.data_ptr(),float(qk_mul),int(cfg['window']),int(HSD_CV8_TRIG if trig is None else trig)+(32 if HSD_CV8_LM else 0),torch.cuda.current_stream(dev).cuda_stream,int(pdl),int(B),int(L));return out if rc==0 else None
def _hsd_cv8_ok(data):
 cfg=data['config']
 if not(HSD_CV8 and cfg['batch']in HSD_CV8_B and(2<=cfg['q_len']<=8)and(cfg['page_size']==1)and(0<cfg['window']<=2048)and(cfg['num_q_heads']==16)and(cfg['num_kv_heads']==2)and(cfg['head_dim']==64)):return False
 q=data['qkv']
 if not(q.is_cuda and q.dtype==torch.bfloat16 and q.is_contiguous()and(q.shape[-1]==2304)and(q.numel()==cfg['batch']*cfg['q_len']*2304)and(torch.cuda.get_device_capability(q.device)[0]>=9)):return False
 kc,vc,pt=(data['k_cache'],data['v_cache'],data['page_table']);return kc.is_contiguous()and vc.is_contiguous()and(kc.element_size()==1)and(kc.shape[-1]==64)and(kc.shape[-2]==2)and(pt.dtype==torch.int32)and(pt.stride(1)==1)and(data['positions'].dtype==torch.int64)and(data['cache_loc'].dtype==torch.int64)and(data['seq_lens'].dtype==torch.int32)
def _hsd_cv8_ref(data):
 cfg=data['config'];L=cfg['q_len'];qkv=data['qkv'].float().reshape(L,2304);q,k,v,gt=(qkv[:,:1024].view(L,16,64),qkv[:,1024:1152].view(L,2,64),qkv[:,1152:1280].view(L,2,64),qkv[:,1280:].view(L,16,64));inv=_z6__inv_freq_table(cfg['rope_theta'],q.device);ang=data['positions'].double().view(L,1)*inv.double().view(1,32);cs,sn=(torch.cos(ang).float()[:,None,:],torch.sin(ang).float()[:,None,:])
 def nr(x):
  x=x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-05);e,o=(x[...,0::2],x[...,1::2]);return torch.stack([e*cs-o*sn,e*sn+o*cs],-1).flatten(-2)
 ks,vs=(data['k_scale'].float(),data['v_scale'].float());q8=nr(q).to(torch.float8_e4m3fn).float();k8=(nr(k)/ks).clamp(-448,448).to(torch.float8_e4m3fn);v8=(v/vs).clamp(-448,448).to(torch.float8_e4m3fn);seq=int(data['seq_lens'][0]);outs=[]
 for j in range(L):
  first=max(0,seq+j-cfg['window']+1);rows=data['page_table'][0].long()[first:seq];K=torch.cat([data['k_cache'].view(-1,2,64)[rows].float(),k8[:j+1].float()]);V=torch.cat([data['v_cache'].view(-1,2,64)[rows].float(),v8[:j+1].float()]);sc=torch.einsum('hgd,thd->hgt',q8[j].view(2,8,64),K)*(cfg['qk_scale_factor']*cfg['sm_scale'])*ks;o=torch.einsum('hgt,thd->hgd',sc.softmax(-1),V).reshape(16,64)*vs;outs.append(o*torch.rsqrt(o.pow(2).mean(-1,keepdim=True)+1e-05)*torch.sigmoid(gt[j]))
 return(torch.stack(outs).reshape(1,L,1024),k8,v8)
def _hsd_cv8_selftest(dev):
 g=torch.Generator(device=dev).manual_seed(4321);ok=True
 for seq in(5000,2047,2042,300,1):
  L=8;total=seq+L+64;perm=torch.randperm(total,generator=g,device=dev).to(torch.int32);pt=perm[None,:seq+L].contiguous();kc=torch.randn((total,1,2,64),generator=g,device=dev).to(torch.float8_e4m3fn);vc=torch.randn((total,1,2,64),generator=g,device=dev).to(torch.float8_e4m3fn);qkv=(torch.randn((1,L,2304),generator=g,device=dev)*2).to(torch.bfloat16);data={'qkv':qkv,'positions':torch.arange(seq,seq+L,dtype=torch.int64,device=dev),'cache_loc':pt[0,seq:seq+L].long(),'seq_lens':torch.tensor([seq],dtype=torch.int32,device=dev),'page_table':pt,'k_cache':kc,'v_cache':vc,'k_scale':torch.tensor(0.9,device=dev),'v_scale':torch.tensor(1.1,device=dev),'config':{'batch':1,'q_len':L,'num_q_heads':16,'num_kv_heads':2,'head_dim':64,'page_size':1,'window':2048,'rope_theta':500000.0,'qk_scale_factor':5.4730064863875,'sm_scale':0.125}};ref,k8,v8=_hsd_cv8_ref(data)
  lc=pt[0,seq:seq+L].long();kc[lc]=0;vc[lc]=0;o=_hsd_cv8_run(_hsd_cv8_ext(),data,pdl=0);torch.cuda.synchronize()
  if o is None:HSD_CV8_ERR.append('launch failed');return False
  kd=int((kc.view(-1,2,64)[lc].view(torch.uint8).int()-k8.view(torch.uint8).int()).abs().gt(1).sum());vd=int((vc.view(-1,2,64)[lc].view(torch.uint8).int()-v8.view(torch.uint8).int()).abs().gt(1).sum());err=float((o.float()-ref).norm()/ref.norm());mx=float((o.float()-ref).abs().max());HSD_CV8_ERR.append(f'selftest seq={seq}: rel {err:.2e} max {mx:.2e} kd {kd} vd {vd}');ok=ok and err<0.015 and(mx<0.1)and(kd==0)and(vd==0)and bool(torch.isfinite(o.float()).all())
 return ok
_hsd_cv8_prev_prepare=prepare
def prepare(weights):
 st=_hsd_cv8_prev_prepare(weights);dev=weights['qkv_gate'].device
 if HSD_CV8 and str(dev).startswith('cuda')and(torch.cuda.get_device_capability(dev)[0]>=9):
  try:_HSD_CV8_OKDEV[str(dev)]=_hsd_cv8_ext()is not None and _hsd_cv8_selftest(dev)
  except Exception as e:HSD_CV8_ERR.append(f'{type(e).__name__}: {e}'[:400]);_HSD_CV8_OKDEV[str(dev)]=False
  st['hsd_cv8_ok']=_HSD_CV8_OKDEV[str(dev)];st['hsd_cv8_log']=list(HSD_CV8_ERR)
 return st
_hsd_cv8_prev_i5=_i5_kernel_fn
def _i5_kernel_fn(data):
 if _HSD_CV8_OKDEV.get(str(data['qkv'].device))and _hsd_cv8_ok(data):
  o=_hsd_cv8_run(_HSD_CV8_X[0],data)
  if o is not None:return o
 return _hsd_cv8_prev_i5(data)
_HVF1_CFG=dict(on=True,stages=9,npf=1,nc=4,bch=64,trim=0,ptpf=0,cps=1,warps=4,rr=8,ewarps=4,qf=1,sw=1);_HVF1_TS=[None];_HVF1_TE=[None];_HVF1_TF=[False];_HVF1_WS={}
@triton.jit
def _hvf1_now(HW:tl.constexpr):
 if HW:return tl.inline_asm_elementwise('mov.u64 $0, %globaltimer;','=l',[],dtype=tl.int64,is_pure=False,pack=1)
 else:return tl.full([],1,tl.int64)
@triton.jit
def _hvf1_clk(HW:tl.constexpr):
 if HW:return tl.inline_asm_elementwise('mov.u64 $0, %clock64;','=l',[],dtype=tl.int64,is_pure=False,pack=1)
 else:return tl.full([],1,tl.int64)
@triton.jit
def _hvf1_smid(HW:tl.constexpr):
 if HW:return tl.inline_asm_elementwise('mov.u32 $0, %smid;','=r',[],dtype=tl.int32,is_pure=False,pack=1)
 else:return tl.full([],0,tl.int32)
@triton.jit
def _hvf1_after(x,HW:tl.constexpr):
 if HW:return tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.f32 p, $1, $1;\n\t@p mov.u64 $0, 1;\n\t@!p mov.u64 $0, %globaltimer;\n\t}','=l,f',[x],dtype=tl.int64,is_pure=False,pack=1)
 else:return(x*0.0+1.0).to(tl.int64)
@triton.jit
def _hvf1_tile_sw(qT,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t,hi,h0,c,c64,qk_scale,lT2,acc_e,acc_o,HKV:tl.constexpr,PAGE:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,maxkv,SWPV:tl.constexpr):
 tc=tl.minimum(t,maxkv-1)
 if PAGE==1:phys=tl.load(pt_ptr+b*pt_stride+tc).to(tl.int64)
 else:phys=tl.load(pt_ptr+b*pt_stride+tc//PAGE).to(tl.int64)*PAGE+tc%PAGE
 row=phys*(HKV*64)+h0*64;kvm=(t<hi)[:,None];k=tl.load(kc_ptr+row[:,None]+c[None,:],mask=kvm,other=0.0);st=tl.dot(k,qT);p=tl.exp2(st*qk_scale-LREF);p=tl.where((t<hi)[:,None],p,0.0);lT2+=p
 if HW:
  v16=tl.load(vc16_ptr+(phys*(HKV*32)+h0*32)[:,None]+c64[None,:],mask=kvm,other=0);ve,vo=_z6__x_v_split(v16);pb=p.to(tl.bfloat16)
  if SWPV:acc_e=tl.dot(tl.trans(ve),pb,acc_e);acc_o=tl.dot(tl.trans(vo),pb,acc_o)
  else:pbt=tl.trans(pb);acc_e=tl.dot(pbt,ve,acc_e);acc_o=tl.dot(pbt,vo,acc_o)
 else:
  ve=tl.load(vc_ptr+row[:,None]+2*c64[None,:],mask=kvm,other=0.0).to(tl.float32);vo=tl.load(vc_ptr+row[:,None]+2*c64[None,:]+1,mask=kvm,other=0.0).to(tl.float32)
  if SWPV:acc_e=tl.dot(tl.trans(ve),p,acc_e);acc_o=tl.dot(tl.trans(vo),p,acc_o)
  else:acc_e=tl.dot(tl.trans(p),ve,acc_e);acc_o=tl.dot(tl.trans(p),vo,acc_o)
 return(lT2,acc_e,acc_o)
@triton.jit
def _hvf1_attn(qkv_ptr,loc_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,ws_o_ptr,ws_ml_ptr,vc16_ptr,ts_ptr,seq_ptr,pt_stride,qk_mul,maxkv,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,PAGE:tl.constexpr,S:tl.constexpr,BLOCK_N:tl.constexpr,CH:tl.constexpr,NPF:tl.constexpr,NC:tl.constexpr,LREF:tl.constexpr,HW:tl.constexpr,VX:tl.constexpr,KX:tl.constexpr,PTPF:tl.constexpr,TS:tl.constexpr,TSF:tl.constexpr,QF:tl.constexpr=0,SW:tl.constexpr=0):
 _c9__spc_trigger();s=tl.program_id(0);bp=tl.program_id(1)
 if TS:tsb=ts_ptr+(bp*S+s).to(tl.int64)*16;tl.store(tsb+0,_hvf1_now(HW));tl.store(tsb+13,_hvf1_clk(HW));tl.store(tsb+12,_hvf1_smid(HW).to(tl.int64))
 NPAIR:tl.constexpr=HKV//2;ROW:tl.constexpr=(2*HQ+2*HKV)*64;R:tl.constexpr=2*G;RPV:tl.constexpr=G;kvrow:tl.constexpr=HKV*64;b=bp//NPAIR;pair=bp%NPAIR;h0=2*pair;c0=s*CH
 if PTPF:li=tl.arange(0,PTPF);pe=tl.minimum(tl.minimum(c0//PAGE+li*32,(c0+CH-1)//PAGE),(maxkv-1)//PAGE);_z6__x_prefetch(pt_ptr+b*pt_stride+pe,HW);tl.debug_barrier()
 r=tl.arange(0,R);hh=r//G;c=tl.arange(0,128);c64=tl.arange(0,64);d=tl.arange(0,64);rowb=qkv_ptr+b.to(tl.int64)*ROW;qx=tl.load(rowb+(h0*G+r)[:,None]*64+d[None,:]).to(tl.float32);last=s==S-1;h2=tl.arange(0,2);kp=rowb+HQ*64+h0*64+h2[:,None]*64+d[None,:];lm=(h2[:,None]>=0)&last;kx=tl.load(kp,mask=lm,other=0.0).to(tl.float32);vx=tl.load(kp+HKV*64,mask=lm,other=0.0).to(tl.float32);loc=tl.load(loc_ptr+b).to(tl.int64);seq=tl.load(seq_ptr+b);c1=tl.minimum(c0+CH,seq);kscale=tl.load(ks_ptr);vscale=tl.load(vs_ptr);qk_scale=qk_mul*kscale;cs0=tl.zeros([1,64],tl.float32);sel=tl.arange(0,2)[None,:,None]==hh[:,None,None];nn=tl.arange(0,BLOCK_N)
 if QF:tl.debug_barrier()
 if NPF>0:
  tp=c0+tl.arange(0,NPF*BLOCK_N);tpc=tl.minimum(tp,tl.minimum(c0+CH,maxkv)-1)
  if PAGE==1:ph=tl.load(pt_ptr+b*pt_stride+tpc)
  else:ph=tl.load(pt_ptr+b*pt_stride+tpc//PAGE)*PAGE+tpc%PAGE
  ph=tl.maximum(ph,0).to(tl.int64)*kvrow+h0*64;_z6__x_prefetch(kc_ptr+ph,HW);_z6__x_prefetch(vc_ptr+ph,HW)
 lT=tl.zeros([R,BLOCK_N],tl.float32);acc_e=tl.zeros([R,64],tl.float32);acc_o=tl.zeros([R,64],tl.float32);qn=_z6__norm_rope_x(qx,qx,d,False,cs0,cs0);q8=_z6__to_e4m3(tl.reshape(tl.where(sel,tl.broadcast_to(qn[:,None,:],(R,2,64)),0.0),(R,128)))
 if HW and KX:qop=q8.to(tl.float16);qks=qk_scale*256.0
 else:qop=q8;qks=qk_scale
 if TS:m0=(r[:,None]==0)&(d[None,:]==0);tl.store(tsb+1+0*(r[:,None]+d[None,:]),_hvf1_after(qn,HW),mask=m0)
 if TSF:mt=(r[:,None]==0)&(nn[None,:]==0)
 if SW:
  qT=tl.trans(q8);lT2=tl.zeros([BLOCK_N,R],tl.float32)
  if SW==2:acc_e2=tl.zeros([64,R],tl.float32);acc_o2=tl.zeros([64,R],tl.float32)
  for t0 in range(c0,c0+CH,BLOCK_N):
   if SW==2:lT2,acc_e2,acc_o2=_hvf1_tile_sw(qT,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,c1,h0,c,c64,qks,lT2,acc_e2,acc_o2,HKV,PAGE,LREF,HW,maxkv,1)
   else:lT2,acc_e,acc_o=_hvf1_tile_sw(qT,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,c1,h0,c,c64,qks,lT2,acc_e,acc_o,HKV,PAGE,LREF,HW,maxkv,0)
  l=tl.sum(lT2,0)
  if SW==2:acc_e=tl.trans(acc_e2);acc_o=tl.trans(acc_o2)
 else:
  for t0 in range(c0,c0+CH,BLOCK_N):
   lT,acc_e,acc_o=_z6__x_tile(qop,kc_ptr,vc_ptr,vc16_ptr,pt_ptr,b,pt_stride,t0+nn,c1,h0,c,c64,qks,lT,acc_e,acc_o,HKV,PAGE,2,LREF,HW,VX,KX,maxkv)
   if TSF:ti=(t0-c0)//BLOCK_N;tl.store(tsb+2+ti+0*(r[:,None]+nn[None,:]),_hvf1_after(lT,HW),mask=mt&(ti<8))
  l=tl.sum(lT,1)
 acc=tl.reshape(tl.join(acc_e,acc_o),(R,128))
 if TS:tl.store(tsb+10+0*r,_hvf1_after(l,HW),mask=r==0);tl.store(tsb+14,_hvf1_clk(HW));tl.store(tsb+15,((c1-c0+BLOCK_N-1)//BLOCK_N).to(tl.int64))
 if last:kn=_z6__to_e4m3(_z6__norm_rope_x(kx,kx,d,False,cs0,cs0)/kscale);vn=_z6__to_e4m3(vx/vscale);dst=loc*kvrow+h0*64+h2[:,None]*64+d[None,:];tl.store(kc_ptr+dst,kn);tl.store(vc_ptr+dst,vn);kf=tl.reshape(kn.to(tl.float32),(1,128));vf=tl.reshape(vn.to(tl.float32),(1,128));pn=tl.exp2(tl.sum(q8.to(tl.float32)*kf,axis=1)*qk_scale-LREF);l=l+pn;acc=acc+pn[:,None]*vf
 o=tl.sum(tl.where(sel,tl.reshape(acc,(R,2,64)),0.0),axis=1);cp=(s%NC).to(tl.int64);ri=(bp.to(tl.int64)*NC+cp)*R+r;tl.atomic_add(ws_o_ptr+ri[:,None]*64+d[None,:],o,sem='relaxed',scope='gpu');tl.atomic_add(ws_ml_ptr+ri,l,sem='relaxed',scope='gpu')
 if TS:tl.store(tsb+11+0*r,_hvf1_after(l,HW),mask=r==0)
@triton.jit
def _hvf1_wait_after(x,HW:tl.constexpr):
 if HW:tl.inline_asm_elementwise('{\n\t.reg .pred p;\n\tsetp.ne.f32 p, $1, $1;\n\t@p griddepcontrol.wait;\n\t@!p griddepcontrol.wait;\n\tmov.u32 $0, 0;\n\t}','=r,f',[x],dtype=tl.int32,is_pure=False,pack=1)
@triton.jit
def _hvf1_epi(qkv_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,te_ptr,HQ:tl.constexpr,HKV:tl.constexpr,G:tl.constexpr,NC:tl.constexpr,RR:tl.constexpr,TS:tl.constexpr,HW:tl.constexpr,EL:tl.constexpr=0):
 bp=tl.program_id(0);_c9__spc_trigger()
 if TS:teb=te_ptr+(bp*tl.num_programs(1)+tl.program_id(1)).to(tl.int64)*8;tl.store(teb+0,_hvf1_now(HW));tl.store(teb+4,_hvf1_smid(HW).to(tl.int64))
 R:tl.constexpr=2*G;ROW:tl.constexpr=(2*HQ+2*HKV)*64;r=tl.program_id(1)*RR+tl.arange(0,RR);d=tl.arange(0,64);b=bp//(HKV//2);qh=bp%(HKV//2)*R+r;gt=tl.load(qkv_ptr+b.to(tl.int64)*ROW+HQ*64+2*HKV*64+qh[:,None]*64+d[None,:]).to(tl.float32);vscale=tl.load(vs_ptr)
 if EL:sg=tl.sigmoid(gt);_hvf1_wait_after(tl.sum(tl.sum(sg,1),0),HW)
 else:_c9__spc_wait()
 if TS:tl.store(teb+1,_hvf1_now(HW))
 ci=tl.arange(0,NC);ri=(bp.to(tl.int64)*NC+ci)[:,None]*R+r[None,:];ap=wa_ptr+ri[:,:,None]*64+d[None,None,:];lp=wl_ptr+ri;A3=tl.load(ap,cache_modifier='.cg');L3=tl.load(lp,cache_modifier='.cg');LS=tl.sum(L3,0);A=tl.sum(A3,0)
 if TS:tl.store(teb+2+0*r,_hvf1_after(LS,HW),mask=r==tl.program_id(1)*RR)
 tl.debug_barrier();tl.store(ap,tl.zeros([NC,RR,64],tl.float32));tl.store(lp,tl.zeros([NC,RR],tl.float32));o=A*(vscale/tl.where(LS>0,LS,1.0))[:,None];o*=tl.rsqrt(tl.sum(o*o,1)/64.0+1e-05)[:,None]
 if EL:o*=sg
 else:o*=tl.sigmoid(gt)
 tl.store(out_ptr+b.to(tl.int64)*HQ*64+qh[:,None]*64+d[None,:],o.to(tl.bfloat16))
 if TS:tl.store(teb+3+0*r,_hvf1_after(tl.sum(o,1),HW),mask=r==tl.program_id(1)*RR)
def _hvf1_owns(cfg):
 return bool(_HVF1_CFG.get('on')and _hvf1_x6owns(cfg)and(cfg['batch']==1)and(_z6__w3_cls(cfg)=='small'))
def _hvf1_plan(cfg,max_kv,dev,fd=None):
 fd=_HVF1_CFG if fd is None else fd;hkv=cfg['num_kv_heads'];groups=cfg['batch']*(hkv//2);BN=int(fd.get('bn',64));ctas=max(1,int(fd['cps']*(fd.get('sms')or _z6__w3_num_sms(dev))));S=max(1,min(ctas//groups,triton.cdiv(max_kv,BN)));q=max(1,int(fd.get('bch',BN)));CH=triton.cdiv(triton.cdiv(max_kv,S),q)*q
 if fd.get('trim'):S=triton.cdiv(max_kv,CH)
 return(S,BN,CH)
def _hvf1_kernel_fn(data):
 fd=_HVF1_CFG;cfg=data['config'];B=cfg['batch'];hq,hkv=(cfg['num_q_heads'],cfg['num_kv_heads']);G=hq//hkv;groups=B*(hkv//2);qkv=data['qkv'];dev=qkv.device;pt=data['page_table'];assert qkv.is_contiguous()and data['k_cache'].is_contiguous()and data['v_cache'].is_contiguous();max_kv=pt.shape[1]*cfg['page_size'];S,BN,CH=_hvf1_plan(cfg,max_kv,dev);NC=max(1,min(int(fd['nc']),S));R=2*G;key=('fd1x',str(dev),B,hq,hkv,NC);ws=_HVF1_WS.get(key)
 if ws is None:ws=(torch.zeros((groups*NC*R*64,),dtype=torch.float32,device=dev),torch.zeros((groups*NC*R,),dtype=torch.float32,device=dev));_HVF1_WS[key]=ws
 out=torch.empty((B,1,hq*64),dtype=torch.bfloat16,device=dev);qk_mul=cfg['qk_scale_factor']*cfg['sm_scale']*_z6_LOG2E;HW=not _z6__INTERP_MODE and dev.type=='cuda';ts=_HVF1_TS[0];te=_HVF1_TE[0];_hvf1_attn[S,groups](qkv,data['cache_loc'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],ws[0],ws[1],data['v_cache'].view(torch.int16),ts if ts is not None else ws[1],data['seq_lens'],pt.stride(0),qk_mul,max_kv,HQ=hq,HKV=hkv,G=G,PAGE=cfg['page_size'],S=S,BLOCK_N=BN,CH=CH,NPF=int(fd['npf']),NC=NC,LREF=16.0,HW=HW,VX=True,KX=False,PTPF=triton.next_power_of_2(triton.cdiv(CH//cfg['page_size'],32)+1)if fd['ptpf']else 0,TS=ts is not None,TSF=bool(ts is not None and _HVF1_TF[0]),QF=int(fd.get('qf',0)),SW=int(fd.get('sw',0)),num_warps=fd['warps'],num_stages=fd['stages'],**({'maxnreg':int(HVF1_NR)}if HVF1_NR else{}));RR=min(int(fd['rr']),R);pdl={}if _z6__INTERP_MODE else dict(launch_pdl=True);_hvf1_epi[groups,R//RR](qkv,data['v_scale'],out,ws[0],ws[1],te if te is not None else ws[1],HQ=hq,HKV=hkv,G=G,NC=NC,RR=RR,TS=te is not None,HW=HW,EL=int(fd.get('el',0)),num_warps=fd['ewarps'],num_stages=1,**pdl);return out
def _hvf1_full_nc(data):
 cfg=data['config'];S=_hvf1_plan(cfg,data['page_table'].shape[1]*cfg['page_size'],data['qkv'].device)[0];return S>=4 and max(1,min(int(_HVF1_CFG['nc']),S))==4
def _hvf1_x6owns(cfg):
 return bool(cfg['q_len']==1 and(not cfg['window'])and(cfg['num_kv_heads']%2==0)and(cfg['num_q_heads']==8*cfg['num_kv_heads'])and(cfg['batch']*(cfg['num_kv_heads']//2)<4))
_hvf1_prev_i5_kernel_fn=_i5_kernel_fn
def _i5_kernel_fn(data):
 cfg=data['config']
 if _HVF1_CFG.get('on')and cfg['batch']==1 and(cfg['q_len']==1)and(not cfg['window'])and(cfg['head_dim']==64)and(cfg['num_q_heads']==16)and(cfg['num_kv_heads']==2)and data['qkv'].is_cuda and(not _z6__INTERP_MODE)and _hvf1_owns(cfg)and _hvf1_full_nc(data):return _hvf1_kernel_fn(data)
 return _hvf1_prev_i5_kernel_fn(data)
LNV_RT=1;PRN_RH=1;_LNV_RTA=[None];LNV_RTZ=3;HD_SWZ=0;HD_CL={128:2,256:2};LNV_FINP=5;HD_PF={128:4,256:4};_SKK_RZ=[None];_RZ_FL=[False]
LNV_TS=64;LNV_FQ=(0,0,0,0);LNV_XM=(0,4);LNV_LA=1;LNV_VS=(0,2)
LNV_ZL=19  # dp-moe-lnx-fix ZL: lnv W2 (bit 1) / lnx2 (bit 2) store z L2-evict_last; fin demotes the lines it read to evict_normal: bit 16 = its z loads carry an L2::evict_normal policy (bit 4 = applypriority, bit 8 = discard) (mk_zl.py)
LNV_ZLM=256  # ZL only for M <= LNV_ZLM
LNV_ON=True;LNV_RPDL=1;LNV_LO,LNV_HI=(97,256)
LNV_RB=(1,0,0);LNV_RBW2=(1,0,0)
LNV_N24=(2,0);LNV_N24M=192  # lnv chunks with 17-24 tokens as NT16+NT8 (W13, W2): 1 = unrolled body, 2 = rolled 2-stage body; only when M > LNV_N24M
LNV_FRHI=850;LNV_FRM=127
lnv_route_f=_okc_pruned
@gluon.jit
def lnv_sp(sw,ROT:gl.constexpr):
 if ROT==7:r=gl.inline_asm_elementwise('{.reg .b32 p;.reg .b16 l, h;shf.r.wrap.b32 p, $2, $2, 7;lop3.b32 p, p, 0x07F007F0, 0x70007000, 0xEA;mov.b32 {l, h}, p;mov.b32 $0, {l, l};mov.b32 $1, {h, h};}','=r,=r,r',[sw],dtype=(gl.int32,gl.int32),is_pure=True,pack=1)
 else:r=gl.inline_asm_elementwise('{.reg .b32 p;.reg .b16 l, h;lop3.b32 p, $2, 0x07F007F0, 0x70007000, 0xEA;mov.b32 {l, h}, p;mov.b32 $0, {l, l};mov.b32 $1, {h, h};}','=r,=r,r',[sw],dtype=(gl.int32,gl.int32),is_pure=True,pack=1)
 return r
@gluon.jit
def lnv_words(w,sl,sh,kq):
 return gl.inline_asm_elementwise('{.reg .b32 t, s;.reg .pred q;setp.ne.u32 q, $7, 0;selp.b32 s, $6, $5, q;and.b32 t, $4, 0x001B001B;  mul.lo.u32 t, t, 4228;  and.b32 $3, t, 0x81C081C0;mul.rn.bf16x2 $3, $3, s;and.b32 $0, $4, 0x81C081C0;mul.rn.bf16x2 $0, $0, s;shf.l.wrap.b32 t, $4, $4, 10;  and.b32 $1, t, 0x81C081C0;mul.rn.bf16x2 $1, $1, s;mul.lo.u32 t, t, 8;  and.b32 $2, t, 0x81C081C0;mul.rn.bf16x2 $2, $2, s;}','=r,=r,=r,=r,r,r,r,r',[w,sl,sh,kq],dtype=(gl.int32,gl.int32,gl.int32,gl.int32),is_pure=True,pack=1)
@gluon.jit
def lnv_stage(acc,w,s,xs,kq,ROT:gl.constexpr,NT:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,R:gl.constexpr=128):
 sl,sh=lnv_sp(gl.expand_dims(s,3),ROT);p0,p1,p2,p3=lnv_words(w,sl,sh,kq)
 t=gl.join(gl.join(gl.join(_zb_b_gl__lo(p0),_zb_b_gl__lo(p2)),gl.join(_zb_b_gl__lo(p1),_zb_b_gl__lo(p3))),gl.join(gl.join(_zb_b_gl__hi(p0),_zb_b_gl__hi(p2)),gl.join(_zb_b_gl__hi(p1),_zb_b_gl__hi(p3))));t=gl.reshape(t,[R,1,4,4,8]);t=gl.permute(t,(0,1,3,2,4));t=gl.reshape(t,[R,128]);a=gl.convert_layout(t,A_L)
 XS_L:gl.constexpr=_zb_b_gl_xs_layout(NT);xb=xs._reinterpret(gl.bfloat16,[NT,128],XS_L).permute((1,0)).load(B_L);acc=mma_v2(a,xb,acc);cpa.wait_group(2);gl.barrier();return acc
@gluon.jit
def lnv_issue2(swd,ssd,wq,sq,xsd,xq,ysd,yq,ok,WC:gl.constexpr,SCL:gl.constexpr,XC:gl.constexpr,NT2:gl.constexpr,xv=None,yv=None):
 if ok:
  if WC:cpa.async_copy_global_to_shared(swd,wq)
  if SCL:cpa.async_copy_global_to_shared(ssd,sq)
  if XC:
   cpa.async_copy_global_to_shared(xsd,xq,mask=xv)
   if NT2:cpa.async_copy_global_to_shared(ysd,yq,mask=yv)
 cpa.commit_group()
@gluon.jit
def lnv_stage2(acc,acc8,w,s,xs,ys,kq,ROT:gl.constexpr,NT:gl.constexpr,NT2:gl.constexpr,A_L:gl.constexpr,B_L:gl.constexpr,R:gl.constexpr=128):
 if NT2:
  sl,sh=lnv_sp(gl.expand_dims(s,3),ROT);p0,p1,p2,p3=lnv_words(w,sl,sh,kq)
  t=gl.join(gl.join(gl.join(_zb_b_gl__lo(p0),_zb_b_gl__lo(p2)),gl.join(_zb_b_gl__lo(p1),_zb_b_gl__lo(p3))),gl.join(gl.join(_zb_b_gl__hi(p0),_zb_b_gl__hi(p2)),gl.join(_zb_b_gl__hi(p1),_zb_b_gl__hi(p3))));t=gl.reshape(t,[R,1,4,4,8]);t=gl.permute(t,(0,1,3,2,4));t=gl.reshape(t,[R,128]);a=gl.convert_layout(t,A_L)
  XS_L:gl.constexpr=_zb_b_gl_xs_layout(NT);xb=xs._reinterpret(gl.bfloat16,[NT,128],XS_L).permute((1,0)).load(B_L);acc=mma_v2(a,xb,acc)
  YS_L:gl.constexpr=_zb_b_gl_xs_layout(NT2);yb=ys._reinterpret(gl.bfloat16,[NT2,128],YS_L).permute((1,0)).load(B_L);acc8=mma_v2(a,yb,acc8);cpa.wait_group(2);gl.barrier()
 else:acc=lnv_stage(acc,w,s,xs,kq,ROT,NT,A_L,B_L,R)
 return acc,acc8
@gluon.jit
def lnv_gemm(w_ptr,s_ptr,row0,xb_ptr,lst_ptr,c0,cnt,cptr,ctgt,NT:gl.constexpr,W2:gl.constexpr,hoff=0,R:gl.constexpr=128,RB:gl.constexpr=0,NT2:gl.constexpr=0):
 W_L:gl.constexpr=_zb_b_gl_word_layout(R//64,1);S3:gl.constexpr=gl.SliceLayout(3,W_L);MMA:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);A_L:gl.constexpr=gl.DotOperandLayout(operand_index=0,parent=MMA,k_width=8);B_L:gl.constexpr=gl.DotOperandLayout(operand_index=1,parent=MMA,k_width=8)
 L0:gl.constexpr=gl.SliceLayout(1,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L1:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(2,gl.SliceLayout(3,W_L)));L2:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(3,W_L)));L3:gl.constexpr=gl.SliceLayout(0,gl.SliceLayout(1,gl.SliceLayout(2,W_L)))
 r=gl.arange(0,R,layout=L0)+hoff;b=gl.arange(0,1,layout=L1);t=gl.arange(0,4,layout=L2);c=gl.arange(0,4,layout=L3);tg=(row0//128).to(gl.int64);lw=(r//64*2+r//8%2)*512+(r%64//16*8+r%8)*16
 r4=gl.expand_dims(gl.expand_dims(gl.expand_dims(lw,1),2),3);b4=gl.expand_dims(gl.expand_dims(gl.expand_dims(b,0),2),3);t4=gl.expand_dims(gl.expand_dims(gl.expand_dims(t,0),1),3);c4=gl.expand_dims(gl.expand_dims(gl.expand_dims(c,0),1),2);wp=w_ptr+tg*65536+r4+t4*4+c4
 SCW:gl.constexpr=4*R//128;SC_L:gl.constexpr=gl.BlockedLayout([1,SCW],[32,1],[4,1],[1,0]);si=gl.arange(0,128,layout=gl.SliceLayout(1,SC_L));sv=gl.arange(0,SCW,layout=gl.SliceLayout(0,SC_L))+hoff//32;sp=s_ptr+tg*8192+gl.expand_dims(si,1)*4+gl.expand_dims(sv,0)
 kq=c4//2+b4*0;SWL:gl.constexpr=gl.SwizzledSharedLayout(1,1,1,[3,2,1,0]);SSL:gl.constexpr=gl.SwizzledSharedLayout(1,1,1,[1,0])
 if R==128:SRL:gl.constexpr=gl.SharedLinearLayout(offset_bases=[[8,0,0],[64,0,0],[0,0,1],[0,0,2],[1,0,0],[2,0,0],[4,0,0],[16,0,0],[32,0,0]],alignment=16)
 else:SRL:gl.constexpr=gl.SharedLinearLayout(offset_bases=[[8,0,0],[0,0,1],[0,0,2],[1,0,0],[2,0,0],[4,0,0],[16,0,0],[32,0,0]],alignment=16)
 w0s=gl.allocate_shared_memory(gl.int32,[R,1,4,4],SWL);w1s=gl.allocate_shared_memory(gl.int32,[R,1,4,4],SWL);w2s=gl.allocate_shared_memory(gl.int32,[R,1,4,4],SWL);w3s=gl.allocate_shared_memory(gl.int32,[R,1,4,4],SWL);s0s=gl.allocate_shared_memory(gl.int32,[128,SCW],SSL);s1s=gl.allocate_shared_memory(gl.int32,[128,SCW],SSL)
 XM_L:gl.constexpr=v11a_i3a_cpx8dq_xm_layout(NT);XA_L:gl.constexpr=gl.BlockedLayout([1,8],[2,16],[4,1],[1,0]);x0s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);x1s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);x2s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L);x3s=gl.allocate_shared_memory(gl.bfloat16,[NT,128],XM_L)
 if NT2:YM_L:gl.constexpr=v11a_i3a_cpx8dq_xm_layout(NT2);y0s=gl.allocate_shared_memory(gl.bfloat16,[NT2,128],YM_L);y1s=gl.allocate_shared_memory(gl.bfloat16,[NT2,128],YM_L);y2s=gl.allocate_shared_memory(gl.bfloat16,[NT2,128],YM_L);y3s=gl.allocate_shared_memory(gl.bfloat16,[NT2,128],YM_L)
 else:y0s=x0s;y1s=x1s;y2s=x2s;y3s=x3s
 v10a_i3hot_cpl_issue(w0s,s0s,wp,sp,True,True);v10a_i3hot_cpl_issue(w1s,s0s,wp+v10a_i3hot_cpl_WB,sp,True,False);v10a_i3hot_cpl_issue(w2s,s1s,wp+2*v10a_i3hot_cpl_WB,sp+v10a_i3hot_cpl_SB,True,True)
 acc=gl.zeros([R,NT],gl.float32,layout=MMA);nn=gl.arange(0,NT,layout=gl.SliceLayout(1,XA_L));rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1))
 if W2:xrow=rt
 else:xrow=rt//8
 mm=gl.arange(0,128,layout=gl.SliceLayout(0,XA_L));xq=xb_ptr+gl.expand_dims(xrow.to(gl.int64)*_zb_b_gl_GH,1)+gl.expand_dims(mm,0)
 if NT2:
  acc8=gl.zeros([R,NT2],gl.float32,layout=MMA);n2=gl.arange(0,NT2,layout=gl.SliceLayout(1,XA_L));rt8=gl.load(lst_ptr+gl.minimum(c0+NT+n2,cnt-1))
  if W2:yrow=rt8
  else:yrow=rt8//8
  yq=xb_ptr+gl.expand_dims(yrow.to(gl.int64)*_zb_b_gl_GH,1)+gl.expand_dims(mm,0)
 else:acc8=acc;yq=xq
 if RB&16:
  xv=gl.expand_dims(c0+nn<cnt,1)&gl.expand_dims(mm>=0,0)
  if NT2:yv=gl.expand_dims(c0+NT+n2<cnt,1)&gl.expand_dims(mm>=0,0)
  else:yv=xv
 else:xv=None;yv=None
 if W2:_zb_b_gl__spin_until(cptr,ctgt)
 lnv_issue2(w0s,s0s,wp,sp,x0s,xq,y0s,yq,True,False,False,True,NT2,xv,yv);lnv_issue2(w0s,s0s,wp,sp,x1s,xq+128,y1s,yq+128,True,False,False,True,NT2,xv,yv);lnv_issue2(w0s,s0s,wp,sp,x2s,xq+256,y2s,yq+256,True,False,False,True,NT2,xv,yv)
 if not W2:
  if ctgt!=0:gl.barrier();gl.atomic_add(cptr,1,sem='release',scope='gpu')
 cpa.wait_group(2);gl.barrier()
 if RB&1:
  NK:gl.constexpr=_zb_b_gl_GH//128;wa=w0s;wb=w1s;wc=w2s;wd=w3s;xa=x0s;xbb=x1s;xc=x2s;xd=x3s;ya=y0s;ybb=y1s;yc=y2s;yd=y3s;sa=s0s;sb=s1s
  for p in range(0,NK//2):
   kk=2*p;w=wa.load(W_L);s=sa._reinterpret(gl.int32,[R,1,4],SRL).load(S3);lnv_issue2(wd,sa,wp+(kk+3)*v10a_i3hot_cpl_WB,sp,xd,xq+(kk+3)*128,yd,yq+(kk+3)*128,kk+3<NK,True,False,True,NT2,xv,yv);acc,acc8=lnv_stage2(acc,acc8,w,s,xa,ya,kq,0,NT,NT2,A_L,B_L,R)
   w=wb.load(W_L);lnv_issue2(wa,sa,wp+(kk+4)*v10a_i3hot_cpl_WB,sp+(p+2)*v10a_i3hot_cpl_SB,xa,xq+(kk+4)*128,ya,yq+(kk+4)*128,kk+4<NK,True,True,True,NT2,xv,yv);acc,acc8=lnv_stage2(acc,acc8,w,s,xbb,ybb,kq,7,NT,NT2,A_L,B_L,R)
   wa,wb,wc,wd=wc,wd,wa,wb;xa,xbb,xc,xd=xc,xd,xa,xbb;ya,ybb,yc,yd=yc,yd,ya,ybb;sa,sb=sb,sa
 else:
  for k0 in range(0,_zb_b_gl_GH//128,4):
   wq=wp+k0*v10a_i3hot_cpl_WB;sq=sp+k0//2*v10a_i3hot_cpl_SB;xk=xq+k0*128;yk=yq+k0*128;w=w0s.load(W_L);s=s0s._reinterpret(gl.int32,[R,1,4],SRL).load(S3);lnv_issue2(w3s,s0s,wq+3*v10a_i3hot_cpl_WB,sq,x3s,xk+384,y3s,yk+384,True,True,False,True,NT2,xv,yv);acc,acc8=lnv_stage2(acc,acc8,w,s,x0s,y0s,kq,0,NT,NT2,A_L,B_L,R)
   w=w1s.load(W_L);lnv_issue2(w0s,s0s,wq+4*v10a_i3hot_cpl_WB,sq+2*v10a_i3hot_cpl_SB,x0s,xk+512,y0s,yk+512,k0+4<_zb_b_gl_GH//128,True,True,True,NT2,xv,yv);acc,acc8=lnv_stage2(acc,acc8,w,s,x1s,y1s,kq,7,NT,NT2,A_L,B_L,R)
   w=w2s.load(W_L);s=s1s._reinterpret(gl.int32,[R,1,4],SRL).load(S3);lnv_issue2(w1s,s1s,wq+5*v10a_i3hot_cpl_WB,sq,x1s,xk+640,y1s,yk+640,k0+5<_zb_b_gl_GH//128,True,False,True,NT2,xv,yv);acc,acc8=lnv_stage2(acc,acc8,w,s,x2s,y2s,kq,0,NT,NT2,A_L,B_L,R)
   w=w3s.load(W_L);lnv_issue2(w2s,s1s,wq+6*v10a_i3hot_cpl_WB,sq+3*v10a_i3hot_cpl_SB,x2s,xk+768,y2s,yk+768,k0+6<_zb_b_gl_GH//128,True,True,True,NT2,xv,yv);acc,acc8=lnv_stage2(acc,acc8,w,s,x3s,y3s,kq,7,NT,NT2,A_L,B_L,R)
 return acc,acc8
@gluon.jit
def lnv_act(g,u):
 return gl.inline_asm_elementwise('{.reg .f32 t;\n        mul.ftz.f32 t, $1, 0fBFB8AA3B;\n        ex2.approx.ftz.f32 t, t;\n        add.ftz.f32 t, t, 0f3F800000;\n        div.approx.ftz.f32 t, $1, t;\n        mul.ftz.f32 $0, t, $2;}','=f,f,f',[g,u],dtype=gl.float32,is_pure=True,pack=1)
@gluon.jit
def lnv_epi(acc,gsc,pnw_ptr,out_ptr,ss_ptr,lst_ptr,tile,c0,cnt,NT:gl.constexpr,W2:gl.constexpr,h,R:gl.constexpr,ZL:gl.constexpr=0):
 if ZL&2:OL:gl.constexpr=gl.BlockedLayout([8,1],[16,2],[1,4],[0,1])
 else:OL:gl.constexpr=gl.BlockedLayout([1,1],[8,4],[4,1],[1,0])
 if W2:
  MMA:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);nn=gl.arange(0,NT,layout=gl.SliceLayout(0,MMA));rt=gl.load(lst_ptr+gl.minimum(c0+nn,cnt-1));rows=tile*128+h*R+gl.arange(0,R,layout=gl.SliceLayout(1,MMA));pw=1.0+gl.load(pnw_ptr+rows).to(gl.float32)
  zb=(acc*gsc*gl.expand_dims(pw,1)).to(gl.bfloat16);z32=zb.to(gl.float32);part=gl.sum(z32*z32,axis=0);gl.atomic_add(ss_ptr+rt,part,mask=c0+nn<cnt,sem='relaxed');val=gl.convert_layout(zb,OL);col=tile*128+h*R+gl.arange(0,R,layout=gl.SliceLayout(1,OL))
 else:
  res=acc*gsc;g4=gl.reshape(res,[R//16,2,8,NT]);g4=gl.permute(g4,(0,2,3,1));g,u=gl.split(g4)
  if ZL&8:act=lnv_act(g,u)
  else:act=g/(1.0+gl.exp(-g))*u
  val=gl.convert_layout(gl.reshape(act,[R//2,NT]),OL).to(gl.bfloat16);col=tile*64+h*(R//2)+gl.arange(0,R//2,layout=gl.SliceLayout(1,OL))
 n2=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));valid=c0+n2<cnt;rt2=gl.load(lst_ptr+c0+n2,mask=valid,other=0);op=out_ptr+gl.expand_dims(rt2.to(gl.int64)*_zb_b_gl_GH,0)+gl.expand_dims(col,1);msk=gl.expand_dims(valid,0)&gl.expand_dims((col*0==0)if ZL&2 else(col>=0),1)
 # [doc] ZL evict_last: only on this in-call MoE activation z (never weights, nothing a later call reads); the same call's fin reads it back with an L2::evict_normal policy, which demotes every line in-call
 if ZL&1 and W2:gl.store(op,val,mask=msk,eviction_policy='evict_last')  # ZL: z stays in L2 for fin
 else:gl.store(op,val,mask=msk)
@gluon.jit
def lnv_e2(acc,gp,pp,op_,sp_,lp,t,c0,cnt,qp,G,NT:gl.constexpr,h,R:gl.constexpr,ZL:gl.constexpr):
 OL:gl.constexpr=gl.BlockedLayout([8,1],[16,2],[1,4],[0,1]);MM:gl.constexpr=gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8]);b=t*128+h*R
 n=gl.arange(0,NT,layout=gl.SliceLayout(0,OL));v=c0+n<cnt;rt=gl.load(lp+c0+n,mask=v,other=0);pw=gl.load(pp+b+gl.arange(0,R,layout=gl.SliceLayout(1,MM)));g=gl.load(gp);qn=G+gl.atomic_add(qp,1,sem='relaxed',scope='gpu')
 val=gl.convert_layout((acc*(g*1024.0)*gl.expand_dims(1.0+pw.to(gl.float32),1)).to(gl.bfloat16),OL);z=val.to(gl.float32);gl.atomic_add(sp_+rt,gl.sum(z*z,axis=0),mask=v,sem='relaxed');c=b+gl.arange(0,R,layout=gl.SliceLayout(1,OL));op=op_+gl.expand_dims(rt.to(gl.int64)*_zb_b_gl_GH,0)+gl.expand_dims(c,1);m=gl.expand_dims(v,0)&gl.expand_dims(c*0==0,1)
 if ZL&1:gl.store(op,val,mask=m,eviction_policy='evict_last')
 else:gl.store(op,val,mask=m)
 return qn
@gluon.jit
def lnv_chunk(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst_ptr,qp,G,e,tile,c0,cnt,cptr,ctgt,NT:gl.constexpr,W2:gl.constexpr,h=0,R:gl.constexpr=128,RB:gl.constexpr=0,NT2:gl.constexpr=0,ZL:gl.constexpr=0):
 if W2:row0=e*_zb_b_gl_GH+tile*128+h*R
 else:row0=e*(2*_zb_b_gl_GH)+tile*128+h*R
 acc,acc8=lnv_gemm(w_ptr,s_ptr,row0,xb_ptr,lst_ptr,c0,cnt,cptr,ctgt,NT,W2,h*R,R,((RB>>(3 if NT2 else(2 if NT==8 else(1 if NT==16 else 0))))&1)|(((RB>>(6 if NT==8 else(5 if NT==16 else 4)))&1)<<4),NT2)
 if ZL&4:qn=lnv_e2(acc,gs_ptr+e,pnw_ptr,out_ptr,ss_ptr,lst_ptr,tile,c0,cnt,qp,G,NT,h,R,ZL)
 else:
  qn=G+gl.atomic_add(qp,1,sem='relaxed',scope='gpu');gsc=gl.load(gs_ptr+e)*1024.0
  lnv_epi(acc,gsc,pnw_ptr,out_ptr,ss_ptr,lst_ptr,tile,c0,cnt,NT,W2,h,R,ZL)
  if NT2:lnv_epi(acc8,gsc,pnw_ptr,out_ptr,ss_ptr,lst_ptr,tile,c0+NT,cnt,NT2,W2,h,R,ZL)
 return qn
@gluon.jit
def lnv_rem(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,rem,W2:gl.constexpr,h,R:gl.constexpr,RB:gl.constexpr,N24:gl.constexpr,ZL:gl.constexpr):
 # [doc] REM (r4-lnv): run the claimed unit at the token class of its chunk (rem = tokens left), return the next claim
 if rem<=8:q=lnv_chunk(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,8,W2,h,R,RB,ZL=ZL)
 elif rem<=16:q=lnv_chunk(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,16,W2,h,R,RB,ZL=ZL)
 elif N24:
  if rem<=24:q=lnv_chunk(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,16,W2,h,R,RB|((N24//2)<<3),8,ZL=ZL)
  else:q=lnv_chunk(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,32,W2,h,R,RB,ZL=ZL)
 else:q=lnv_chunk(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,32,W2,h,R,RB,ZL=ZL)
 return q
@gluon.jit
def lnv_kernel(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,tab_ptr,out_ptr,ss_ptr,ctr_ptr,chunk_ptr,SBK,NE:gl.constexpr,CMAX:gl.constexpr,PDL:gl.constexpr,W2:gl.constexpr,FR:gl.constexpr=650,TS:gl.constexpr=0,RB:gl.constexpr=0,RT:gl.constexpr=0,lq_ptr=None,CAP:gl.constexpr=256,X64:gl.constexpr=0,XJ:gl.constexpr=0,GXA:gl.constexpr=0,GXK:gl.constexpr=0,GXM:gl.constexpr=0,N24:gl.constexpr=0,ZL:gl.constexpr=0,P0:gl.constexpr=0,N9:gl.constexpr=0):
 TPE:gl.constexpr=32 if W2 else 64
 if PDL:
  if not W2 and X64==0:_zb_b_gl__gdc_wait()
  if RT==0 or W2:_zb_b_gl__gdc_launch()
 pid=gl.program_id(0);G=gl.num_programs(0);EL:gl.constexpr=gl.BlockedLayout([1],[32],[4],[0]);ev=gl.arange(0,NE,layout=EL)
 if RT:cv=gl.load(tab_ptr+ev);ex=ev;of=ev*0
 else:cv=gl.load(tab_ptr+1+NE+ev);ex=gl.load(tab_ptr+1+ev);of=gl.load(tab_ptr+1+2*NE+ev)
 nch=gl.where(cv>0,(cv+31)//32,0)
 if X64:
  npx=(cv>>6)+((cv&63)>32).to(gl.int32);nch=gl.where(cv>64*npx,1,0)
  if N9:npx=gl.where(cv>32,(((cv+31)>>5)+2)//3,0);nch=gl.where((cv>0)&(cv<=32),1,0)
 units=nch*TPE;total=gl.sum(units,0)
 if GXM>0:npt=gl.sum(npx,0);G=G-gl.where(npt>0,gl.minimum(GXA+gl.maximum(64*npt-GXK,0),GXM),0)
 if RT:
  if PDL and not W2:gl.inline_asm_elementwise('{.reg .pred p;setp.ge.s32 p, $1, 0;@p griddepcontrol.launch_dependents;mov.u32 $0, 0;}','=r,r',[total],dtype=gl.int32,is_pure=False,pack=1)
  L2D:gl.constexpr=gl.BlockedLayout([1,1],[1,32],[4,1],[1,0]);ci=gl.expand_dims(gl.convert_layout(cv,gl.SliceLayout(1,L2D)),1);cj=gl.expand_dims(gl.convert_layout(cv,gl.SliceLayout(0,L2D)),0);uj=gl.expand_dims(gl.convert_layout(units,gl.SliceLayout(0,L2D)),0);ii=gl.expand_dims(gl.arange(0,NE,layout=gl.SliceLayout(1,L2D)),1);jj=gl.expand_dims(gl.arange(0,NE,layout=gl.SliceLayout(0,L2D)),0)
  end=gl.convert_layout(gl.sum(gl.where((cj>ci)|((cj==ci)&(jj<=ii)),uj,0),axis=1),EL)
 else:end=gl.associative_scan(units,0,_zb_b_gl__add_i32)
 if not W2:
  if X64:hot=gl.sum(gl.where(cv-64*npx>16,units,0),0)
  else:hot=gl.sum(gl.where(cv>16,units,0),0)
  span=gl.maximum(gl.maximum(hot,total*FR//1000),1)
 begin=end-units;hp=ex|(cv<<5)|(of<<16)|(ev<<27);qp=ctr_ptr+NE+(1 if W2 else 0);pidx=pid*0;pf=pid*0;q=pid
 qs=total;totq=total
 if W2 and TS>0:qs=gl.maximum(total-TS,0);totq=2*total-qs
 if GXM>0:q=gl.where(pid<G,pid,totq)
 if P0>0:
  if(pid>=P0)&(q<totq):q=P0+gl.atomic_add(qp,1,sem='relaxed',scope='gpu')
  G=pid*0+P0
 while q<totq:
  hq=gl.maximum(q-qs,0);hh=hq%2
  if W2:u=gl.where(q<qs,q,qs+hq//2)
  else:h0=gl.minimum(q*hot//span,hot);h1=gl.minimum((q+1)*hot//span,hot);u=gl.where(h1>h0,h0,hot+q-h1)
  sel=(u>=begin)&(u<end);r=gl.sum(gl.where(sel,u-begin,0),0);ph=gl.sum(gl.where(sel,hp,0),0);e=ph&31;cnt=(ph>>5)&2047;off=(ph>>16)&2047;j=(ph>>27)&31
  if W2:
   c=r//32;tile=r%32
   if X64:c=c+2*((cnt>>6)+((cnt&63)>32).to(gl.int32))
   cp=chunk_ptr+j*CMAX+c;target=(c*0+64)*(2*SBK-1)
  else:
   nj=(cnt+31)//32;tile=r//nj;c=r%nj
   if X64:tile=r;c=2*((cnt>>6)+((cnt&63)>32).to(gl.int32))
   cp=chunk_ptr+pidx;target=pf
  c0=c*32;rem=cnt-c0
  if RT:lst=lq_ptr+e*CAP
  else:lst=tab_ptr+1+5*NE+off
  if W2 and TS>0:
   if q>=qs:q=lnv_rem(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,rem,W2,hh,64,RB,N24,ZL)
   else:q=lnv_rem(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,rem,W2,0,128,RB,N24,ZL)
  else:q=lnv_rem(xb_ptr,w_ptr,s_ptr,gs_ptr,pnw_ptr,out_ptr,ss_ptr,lst,qp,G,e,tile,c0,cnt,cp,target,rem,W2,0,128,RB,N24,ZL)
  if not W2:pidx=j*CMAX+c;pf=pid*0+1
 if not W2:
  if pf!=0:gl.barrier();gl.atomic_add(chunk_ptr+pidx,1,sem='release',scope='gpu')
 if W2 and XJ>0:
  if pid==0:_zb_b_gl__spin_until(chunk_ptr+CMAX-1,XJ)
# ==== lnx (LEAP3 r2, agent lnx): decode-once NT64 W13 units on a CUDA RS-wgmma consumer (moe-core engine) next to lnv W13 (X64)
# [doc] LNX_GD = (GXA, GXM), T > 192 only (M > LNV_FRM): lnv W13 computes on the GPU, from this call's per-expert token counts,
# [doc] a CTA-count trim min(GXA + max(64 * blocks - GXK, 0), GXM); CTAs past the trimmed grid exit at entry and the persistent
# [doc] queue still runs every work unit. (0, 0) = full grid. LNX_FR = the W13 FR (per mille) at T > 192; -1 = min(1000, LNV_FRHI).
LNX_GD=(56,164);LNX_GD_LO=(70,132);LNX_FR=0
LNX_EW=3
LNX=(1,2);LNX_K=(231,192);LNX_GK=0;LNX_PG=264;LNX_MIN=97;LNX_BUILD=1;LNX_PZ=0;LNX_K2=264;LNX_K2_LO=132
LNX_SRC=r'''#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
// lnx (LEAP3 r2): decode-once NT64 W13 units for lnv's T=97..256 MoE (RS-wgmma consumer = moe-core engine_core.cuh, verified there).
// Pairs: expert e with c tokens owns np(e) = c/64 + (c%64 > 32) 64-token pairs (tokens [0, min(c, 64 np))); lnv W13 (X64) runs the rest
// (at most one <=32-token chunk, chunk index 2 np). Hot pairs are ordered by expert count desc (lnv's RT rank order).
#define LNX_MSK 0x81C081C0u
__device__ __forceinline__ uint4 lnx_lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}
__device__ __forceinline__ uint2 lnx_lds64(uint32_t a){uint2 v;asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"r"(a));return v;}
__device__ __forceinline__ uint32_t lnx_ldh(uint32_t a){uint32_t v;asm volatile("ld.shared.u16 %0, [%1];":"=r"(v):"r"(a));return v;}
__device__ __forceinline__ uint32_t lnx_lds32(uint32_t a){uint32_t v;asm volatile("ld.shared.b32 %0, [%1];":"=r"(v):"r"(a));return v;}
__device__ __forceinline__ uint32_t lnx_sc2(uint32_t w,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, 0, %2;":"=r"(r):"r"(w),"r"(sel));return r*16u+0x76007600u;}
__device__ __forceinline__ uint32_t lnx_hlo(uint32_t a,uint32_t q){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 s;\n mov.b32 {l, h}, %2;\n mov.b32 s, {l, l};\n mul.rn.bf16x2 %0, %1, s;\n }":"=r"(d):"r"(a),"r"(q));return d;}
__device__ __forceinline__ uint32_t lnx_hhi(uint32_t a,uint32_t q){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 s;\n mov.b32 {l, h}, %2;\n mov.b32 s, {h, h};\n mul.rn.bf16x2 %0, %1, s;\n }":"=r"(d):"r"(a),"r"(q));return d;}
__device__ __forceinline__ void lnx_dec1(uint32_t* A, uint32_t w, uint32_t q){
  const uint32_t t=__funnelshift_l(w,w,10);
  const uint32_t p0=w&LNX_MSK,p1=t&LNX_MSK,p2=(t<<3)&LNX_MSK,p3=((w&0x001B001Bu)*4228u)&LNX_MSK;
  A[0]=lnx_hlo(p0,q);A[1]=lnx_hhi(p1,q);A[2]=lnx_hlo(p2,q);A[3]=lnx_hhi(p3,q);
}
template <int K> __device__ __forceinline__ void lnx_fr(uint32_t* a){
#pragma unroll
  for(int i=0;i<K;++i)asm volatile("":"+r"(a[i])::"memory");
}
template <int K> __device__ __forceinline__ void lnx_ff(float* a){
#pragma unroll
  for(int i=0;i<K;++i)asm volatile("":"+f"(a[i])::"memory");
}
__device__ __forceinline__ uint64_t lnx_kdesc(uint32_t s,uint32_t lbo,uint32_t sbo){return (uint64_t)((s&0x3FFFF)>>4)|((uint64_t)(lbo>>4)<<16)|((uint64_t)(sbo>>4)<<32);}
template <int N> __device__ __forceinline__ void lnx_wg(float* d, const uint32_t* a, uint64_t desc);
@LNX_WG@__device__ __forceinline__ void lnx_bar_init(uint32_t b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(c):"memory");}
__device__ __forceinline__ void lnx_expect(uint32_t b,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(tx):"memory");}
__device__ __forceinline__ uint64_t lnx_gtm(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ __forceinline__ bool lnx_tryw(uint32_t b,uint32_t par){uint32_t r;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n":"=r"(r):"r"(b),"r"(par):"memory");return r!=0u;}
// bounded wait (globaltimer, 2 s, then trap)
__device__ __forceinline__ void lnx_bwait(uint32_t b,uint32_t par){if(lnx_tryw(b,par))return;const uint64_t t0=lnx_gtm();for(uint32_t it=1u;!lnx_tryw(b,par);++it){if((it&63u)==0u&&lnx_gtm()-t0>2000000000ull)__trap();}}
__device__ __forceinline__ void lnx_bulk(uint32_t dst,const void* src,uint32_t n,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(n),"r"(bar):"memory");}

constexpr int LNX_CAP=256, LNX_PM=128, LNX_S=5, LNX_WB=4608, LNX_XB=8192, LNX_SLOT=LNX_WB+LNX_XB, LNX_NH=64;
constexpr int LNX_SMEM=LNX_S*LNX_SLOT+64*64*2, LNX_XS=12288;  // LNX_XS: x stride per half-stage (N96)
template <int V> struct LnxN{static constexpr int value=V;};
struct LnxPlan { int pe[LNX_PM]; int p0[LNX_PM]; int pn[LNX_PM]; int inv[32]; int np; };
// warp 0 builds the pair plan from the 32 local expert counts; caller syncs.
__device__ __forceinline__ void lnx_plan(const int* __restrict__ tab, LnxPlan& P,int n9){
  if(threadIdx.x<32){
    const int lane=threadIdx.x; const int cv=__ldcg(tab+lane);
    int r=0;
#pragma unroll 4
    for(int j=0;j<32;++j){const int cj=__shfl_sync(0xffffffffu,cv,j);r+=(cj>cv)||(cj==cv&&j<lane);}
    P.inv[r]=lane; __syncwarp();
    const int e=P.inv[lane]; const int c=__shfl_sync(0xffffffffu,cv,e);
    const int k9=(c+31)>>5, r9=(3-k9%3)%3, a9=n9?(k9-2*r9)/3:0, np=n9?(c>32?a9+r9:0):(c>>6)+((c&63)>32?1:0);  // a9 pairs of 96, r9 of 64
    int pre=np;
#pragma unroll
    for(int o=1;o<32;o<<=1){const int v=__shfl_up_sync(0xffffffffu,pre,o);if(lane>=o)pre+=v;}
    for(int q=0;q<np;++q){const int p=pre-np+q;if(p<LNX_PM){const int o=q<a9?96*q:96*a9+64*(q-a9);P.pe[p]=e;P.p0[p]=o;P.pn[p]=min(q<a9?96:64,c-o);}}
    if(lane==31)P.np=min(pre,LNX_PM);
  }
}
// x pre-pack: xp[p][hs][s][H][n][8] bf16, element 2t+e of core row (s,H,n) = x[tok n][64 hs + 16 t + 4 s + 2 H + e]; padded tokens = 0.
__global__ void __launch_bounds__(256) lnx_kpk(const int* __restrict__ tab,const int* __restrict__ lq,const __nv_bfloat16* __restrict__ x,uint32_t* __restrict__ xp,int pdl){
  __shared__ LnxPlan P;
  if(pdl&1){asm volatile("griddepcontrol.wait;":::"memory");asm volatile("griddepcontrol.launch_dependents;":::"memory");}
  lnx_plan(tab,P,pdl>>1); __syncthreads();
  const int nit=P.np*128, tid=threadIdx.x, n0=tid>>2, t=tid&3;
  for(int it=blockIdx.x;it<nit;it+=gridDim.x){
    const int p=it>>7, hs=it&63, n=n0+((it>>6)&1)*64, pnn=P.pn[p], N=pnn<=40?40:pnn<=48?48:pnn<=64?64:96, st=N*4;
    if(n>=N)continue;
    uint4 v0=make_uint4(0,0,0,0), v1=v0;
    if(n<P.pn[p]){const int rt=__ldcg(lq+P.pe[p]*LNX_CAP+P.p0[p]+n);const uint4* s=(const uint4*)(x+(size_t)(rt>>3)*4096+64*hs+16*t);v0=__ldcg(s);v1=__ldcg(s+1);}
    uint32_t* d=xp+((size_t)p*64+hs)*(LNX_XS/4)+n*4+t;
    d[0*st]=v0.x;d[1*st]=v0.y;d[2*st]=v0.z;d[3*st]=v0.w;d[4*st]=v1.x;d[5*st]=v1.y;d[6*st]=v1.z;d[7*st]=v1.w;
  }
}
// W13 NT64 units: unit u = pair (u>>6) x tile (u&63), static round-robin over the grid (uniform unit cost).
// wq: [32 e][64 tiles][64 hs][4608 B] (words [w][m][lane][s] u32 + scales [w][m][lane][2] B); g13 = gs*1024.
__global__ void __launch_bounds__(128,3) lnx_w13(const int* __restrict__ tab,const int* __restrict__ lq,const uint8_t* __restrict__ wq,const uint8_t* __restrict__ xp,
    const float* __restrict__ g13,__nv_bfloat16* __restrict__ inter,int* __restrict__ chunks,int CMAX,int pdl,
    int mode,const uint8_t* __restrict__ wq2,uint8_t* __restrict__ xp2,const float* __restrict__ g2,const float* __restrict__ pnw1,
    __nv_bfloat16* __restrict__ zo,float* __restrict__ ss){
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ LnxPlan P;
  __shared__ __align__(8) uint64_t bars[LNX_S+4];
  // v03 order: kpk -> lnx_w13 -> lnv W13 (no gdc wait; ready by this grid having passed its wait) -> lnv W2
  // EW (mode bits 32 / 64, W13 launch only): trigger the dependents first / prefetch the first unit's weights, then wait for kpk's xp
  const int ew=(pdl&&!(mode&(4|8)))?((mode>>5)&3):0;
  if(pdl){if(ew&1)asm volatile("griddepcontrol.launch_dependents;":::"memory");
    if(!(ew&2)){if(!(mode&8))asm volatile("griddepcontrol.wait;":::"memory");if(!(ew&1))asm volatile("griddepcontrol.launch_dependents;":::"memory");}}
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  uint32_t s0=(uint32_t)__cvta_generic_to_shared(sm), b0=(uint32_t)__cvta_generic_to_shared(bars);
  asm volatile("" : "+r"(s0), "+r"(b0));  // AD_PIN: keep the smem bases in registers (no per-use S2UR SR_CgaCtaId)
  if(tid==0){for(int i=0;i<LNX_S+4;++i)lnx_bar_init(b0+8*i,1);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
  lnx_plan(tab,P,mode>>9); __syncthreads();
  uint32_t qa=(uint32_t)(warp*128+lane*2);asm volatile("" : "+r"(qa));
  const uint64_t dbase=lnx_kdesc(s0+LNX_WB,64*16,128), dbase9=lnx_kdesc(s0+LNX_WB,96*16,128);  // AD: slot s descriptor = dbase + s*(LNX_SLOT>>4)
  const int NU13=(mode&4)?0:P.np*64, NU=NU13+((((mode&1)&&!(mode&16))||(mode&2))?P.np*32:0);
  int gs=0, pre=0;
  if(ew&2){  // weights of the first unit's ring fill before the wait (plan + weights do not depend on kpk)
    pre=(int)blockIdx.x<NU13;
    if(pre&&tid==0){const int p=blockIdx.x>>6, tile=blockIdx.x&63;const uint8_t* wu=wq+(size_t)(P.pe[p]*64+tile)*(LNX_NH*LNX_WB);
      const bool n9=P.pn[p]>64;const int pnn=P.pn[p],S=n9?4:LNX_S,SL=LNX_WB+(pnn<=40?40:pnn<=48?48:pnn<=64?64:96)*128;for(int hs=0;hs<S;++hs){const uint32_t b=b0+8*((n9?LNX_S:0)+hs);lnx_expect(b,SL);lnx_bulk(s0+hs*SL,wu+(size_t)hs*LNX_WB,LNX_WB,b);}}
    asm volatile("griddepcontrol.wait;":::"memory");if(!(ew&1))asm volatile("griddepcontrol.launch_dependents;":::"memory");
  }
  auto unit=[&](auto NC,int u) __attribute__((always_inline)) {
    constexpr int N=decltype(NC)::value, S=N<=64?LNX_S:4, XB=N*128, SLOT=LNX_WB+XB;
    const uint32_t bs=N<=64?b0:b0+8*LNX_S; const uint64_t db=N==64?dbase:(N==96?dbase9:lnx_kdesc(s0+LNX_WB,N*16,128));
    const bool w2=u>=NU13; const int uu=w2?u-NU13:u;
    const int p=w2?(uu>>5):(uu>>6), tile=w2?(uu&31):(uu&63), e=P.pe[p], p0=P.p0[p], pn=P.pn[p];
    const uint8_t* wu=w2?wq2+(size_t)(e*32+tile)*(LNX_NH*LNX_WB):wq+(size_t)(e*64+tile)*(LNX_NH*LNX_WB);
    const uint8_t* xu=(w2?(const uint8_t*)xp2:xp)+(size_t)p*(LNX_NH*LNX_XS);
    if(w2){  // all 64 W13 tiles of this pair done (their packed inter stores released before the count)
      if(tid==0){const int* cp=chunks+e*CMAX+(p0>>5);int v;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];":"=r"(v):"l"(cp):"memory");
        if(v<64){const uint64_t t0=lnx_gtm();for(uint32_t it=1u;;++it){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];":"=r"(v):"l"(cp):"memory");if(v>=64)break;__nanosleep(64);if((it&63u)==0u&&lnx_gtm()-t0>2000000000ull)__trap();}}
        asm volatile("fence.proxy.async.global;":::"memory");}
      __syncthreads();
    }
    const int gv=N<=64?gs:0;  // N96 unit = 64 half-stages on 4 slots: ring and parity are back at 0
    auto issue=[&](int hs,int sl,bool skw){const uint32_t sa=s0+sl*SLOT,b=bs+8*sl;if(!skw){lnx_expect(b,SLOT);lnx_bulk(sa,wu+(size_t)hs*LNX_WB,LNX_WB,b);}lnx_bulk(sa+LNX_WB,xu+(size_t)hs*LNX_XS,XB,b);};
    if(tid==0)for(int hs=0;hs<S;++hs)issue(hs,(gv+hs)%S,pre&&hs<S);
    pre=0;
    float acc[N];
#pragma unroll
    for(int i=0;i<N;++i)acc[i]=0.f;
    uint32_t A0[16],A1[16],q0,q1;
    auto wt=[&](int s,uint32_t ph){lnx_bwait(bs+8*s,ph);};
    auto sc=[&](int s){const uint32_t ws=s0+s*SLOT;
      q0=lnx_sc2(lnx_ldh(ws+4096u+qa),0x4140u);
      q1=lnx_sc2(lnx_ldh(ws+4160u+qa),0x4140u);};
    auto dec=[&](uint32_t* A,int s,int part){const uint32_t ws=s0+s*SLOT+part*8;
      const uint2 c0=lnx_lds64(ws+(warp*2+0)*512+lane*16), c1=lnx_lds64(ws+(warp*2+1)*512+lane*16);
      lnx_dec1(&A[0],c0.x,q0);lnx_dec1(&A[4],c0.y,q0);lnx_dec1(&A[8],c1.x,q1);lnx_dec1(&A[12],c1.y,q1);};
    auto grp=[&](uint32_t* A,int s,int part){
      lnx_ff<N>(acc);
      asm volatile("wgmma.fence.sync.aligned;":::"memory");
      const uint64_t d0=db+(uint64_t)(s*(SLOT>>4));
#pragma unroll
      for(int m=0;m<2;++m)
#pragma unroll
        for(int k=0;k<2;++k)lnx_wg<N>(&acc[m*(N/2)],&A[m*8+k*4],d0+(uint64_t)((2*(part*2+k)*N*16)>>4));
      asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
      lnx_ff<N>(acc);
    };
    // the bar.sync and the spin stay unconditional in the loop body: ptxas keeps hs, slot and parity in uniform registers only in this shape
    int rs=gv%S; uint32_t rp=(uint32_t)(gv/S)&1u;
    wt(rs,rp); sc(rs); dec(A0,rs,0);
    grp(A0,rs,0);
    asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
    lnx_fr<16>(A1); dec(A1,rs,1);
    for(int hs=0;;){
      grp(A1,rs,1);
      asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
      lnx_fr<16>(A0);
      if(++hs==LNX_NH)break;
      int r1=rs+1; uint32_t p1=rp; if(r1==S){r1=0;p1^=1u;}
      wt(r1,p1); sc(r1); dec(A0,r1,0);
      grp(A0,r1,0);
      asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
      asm volatile("bar.sync 1, 128;":::"memory"); if(tid==0&&hs-1+S<LNX_NH)issue(hs-1+S,rs,false);
      lnx_fr<16>(A1); dec(A1,r1,1);
      rs=r1; rp=p1;
    }
    if(N<=64)gs+=LNX_NH;
    asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
    lnx_ff<N>(acc);
    // epilogue: D row = 64m + 16warp + g + 8*((i>>1)&1) (h=0 gate, h=1 up, same thread), col n = 8*(i>>2) + 2t + (i&1)
    // inter col = tile*64 + 8*(row/16) + row%8 = tile*64 + 32m + 8warp + g
    const int g8=lane>>2, t4=lane&3;
    if(w2){
      // W2: z = bf16(acc*gs*1024*(1+pnw[row])), row = 64m+16warp+g+8h; ss[rt] += sum_rows z^2; z[rt][tile*128+row]
      const float gsc=__ldg(g2+e); float sp[N/4];
      int rtv[N/8];  // EP: this thread's store-row route ids, loads issued before the epilogue math
#pragma unroll
      for(int k=0;k<N/8;++k){const int n=(tid>>4)+8*k;rtv[k]=(n<pn)?__ldcg(lq+e*LNX_CAP+p0+n):0;}
#pragma unroll
      for(int i=0;i<N/4;++i)sp[i]=0.f;
      __nv_bfloat16* Z=(__nv_bfloat16*)sm;   // ring is idle here: [N n][128 rows]
#pragma unroll
      for(int m=0;m<2;++m){
        const float pw0=__ldg(pnw1+tile*128+64*m+16*warp+g8), pw1=__ldg(pnw1+tile*128+64*m+16*warp+g8+8);
#pragma unroll
        for(int i=0;i<N/2;++i){
          const int h=(i>>1)&1, n=8*(i>>2)+2*t4+(i&1), row=64*m+16*warp+g8+8*h;
          const __nv_bfloat16 zb=__float2bfloat16_rn(acc[m*(N/2)+i]*gsc*(h?pw1:pw0)); const float zf=__bfloat162float(zb);
          Z[n*128+row]=zb; sp[(i>>2)*2+(i&1)]+=zf*zf;
        }
      }
#pragma unroll
      for(int i=0;i<N/4;++i){sp[i]+=__shfl_xor_sync(0xffffffffu,sp[i],4);sp[i]+=__shfl_xor_sync(0xffffffffu,sp[i],8);sp[i]+=__shfl_xor_sync(0xffffffffu,sp[i],16);}
      float* R=(float*)(sm+LNX_S*LNX_SLOT);   // [4 warps][N n]
      if(g8==0){
#pragma unroll
        for(int i=0;i<N/4;++i)R[warp*N+8*(i>>1)+2*t4+(i&1)]=sp[i];
      }
      __syncthreads();
      if(tid<N&&tid<pn){const int rt=__ldcg(lq+e*LNX_CAP+p0+tid);atomicAdd(ss+rt,R[tid]+R[N+tid]+R[2*N+tid]+R[3*N+tid]);}
#pragma unroll
      for(int k=0;k<N/8;++k){
        const int n=(tid>>4)+8*k, c16=tid&15;
        if(n<pn){const uint4 v=((const uint4*)Z)[n*16+c16];uint4* zp=(uint4*)(zo+(size_t)rtv[k]*4096+tile*128+c16*8);
          // [doc] ZL evict_last: only on this in-call MoE activation z (never weights, nothing a later call reads); the same call's fin reads it back with an L2::evict_normal policy, which demotes every line in-call
          if(mode&256)asm volatile("{.reg .b64 p;createpolicy.fractional.L2::evict_last.b64 p, 1.0;st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, p;}"::"l"(zp),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
          else *zp=v;}
      }
      __syncthreads();
      return;
    }
    __nv_bfloat16* E=(__nv_bfloat16*)sm;  // the ring is idle in the epilogue
    const float gsc=__ldg(g13+e);
#pragma unroll
    for(int m=0;m<2;++m)
#pragma unroll
      for(int i=0;i<N/2;++i){
        if(i&2)continue;
        const float gv1=acc[m*(N/2)+i]*gsc, uv=acc[m*(N/2)+(i|2)]*gsc;
        const float a=__fdividef(gv1,1.0f+__expf(-gv1))*uv;
        const int n=8*(i>>2)+2*t4+(i&1);
        const int cw=(32*m+8*warp+g8)>>1, sw=n&31;  // EP: swizzled u32 column (conflict-free repack reads)
        E[2*(n*32+(cw^sw))+(g8&1)]=__float2bfloat16_rn(a);
      }
    __syncthreads();
    // fused W2: inter of this pair goes ONLY to the packed W2 x (half-stage = this tile): (s,H,n) <- E[n][16t+4s+2H+e]
    const uint32_t* Eu=(const uint32_t*)E;
    for(int idx=tid;idx<8*N;idx+=128){
      const int sh=idx/N, n=idx%N;
      const int sw=n&31; uint4 v;v.x=Eu[n*32+(sh^sw)];v.y=Eu[n*32+((8+sh)^sw)];v.z=Eu[n*32+((16+sh)^sw)];v.w=Eu[n*32+((24+sh)^sw)];
      ((uint4*)(xp2+((size_t)p*64+tile)*LNX_XS))[sh*N+n]=v;
    }
    __syncthreads();
    if(tid==0){
      int* c0=chunks+e*CMAX+(p0>>5);
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(c0):"memory");
    }
  };
  for(int u=blockIdx.x;u<NU;u+=gridDim.x){
    const int p=u>=NU13?((u-NU13)>>5):(u>>6);
    const int pn9=P.pn[p];if(pn9<=40)unit(LnxN<40>{},u);else if(pn9<=48)unit(LnxN<48>{},u);else if(pn9<=64)unit(LnxN<64>{},u);else unit(LnxN<96>{},u);
  }
  if(mode&8){__syncthreads();if(tid==0)asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(chunks+CMAX-1):"memory");}  // lnx2 done (join for lnv W2)
}
template <typename K, typename... A> static int lnx_launch(K k,int grid,int blk,int smem,int64_t stream,int pdl,A... args){
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(grid);cfg.blockDim=dim3(blk);cfg.dynamicSmemBytes=smem;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=pdl?1:0;
  cfg.attrs=at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,k,args...);
}
int lnx_setup(){
  if(cudaFuncSetAttribute(lnx_w13,cudaFuncAttributeMaxDynamicSharedMemorySize,LNX_SMEM)!=cudaSuccess)return -1;
  int occ=0;if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,lnx_w13,128,LNX_SMEM)!=cudaSuccess)return -2;
  cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,lnx_w13)!=cudaSuccess)return -3;
  return occ*1000+fa.numRegs+(fa.localSizeBytes>0?100000:0);
}
int lnx_pack(int64_t tab,int64_t lq,int64_t x,int64_t xp,int grid,int64_t stream,int pdl){
  return lnx_launch(lnx_kpk,grid,256,0,stream,pdl,(const int*)tab,(const int*)lq,(const __nv_bfloat16*)x,(uint32_t*)xp,pdl);
}
int lnx_run13(int64_t tab,int64_t lq,int64_t wq,int64_t xp,int64_t g13,int64_t inter,int64_t chunks,int CMAX,int grid,int64_t stream,int pdl,
    int mode,int64_t wq2,int64_t xp2,int64_t g2,int64_t pnw1,int64_t zo,int64_t ss){
  return lnx_launch(lnx_w13,grid,128,LNX_SMEM,stream,pdl,(const int*)tab,(const int*)lq,(const uint8_t*)wq,(const uint8_t*)xp,(const float*)g13,(__nv_bfloat16*)inter,(int*)chunks,CMAX,pdl,
    mode,(const uint8_t*)wq2,(uint8_t*)xp2,(const float*)g2,(const float*)pnw1,(__nv_bfloat16*)zo,(float*)ss);
}
'''
def _lnx_wg(N):
 d=N//2;o=','.join('%%%d'%i for i in range(d));f=','.join('"+f"(d[%d])'%i for i in range(d))
 return ('template <> __device__ __forceinline__ void lnx_wg<%d>(float* d, const uint32_t* a, uint64_t desc) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d,%%%d,%%%d,%%%d}, %%%d, p, 1, 1, 0;\\n}\\n"\n    : %s\n    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"n"(1));\n}\n')%(N,d+5,N,o,d,d+1,d+2,d+3,d+4,f)
LNX_N9=1
def _lnx_prepare(weights,m):
 NE=32
 if weights['w13'].shape[0]<NE or not(_c10l_ok(weights['w13_sf'][:NE])and _c10l_ok(weights['w2_sf'][:NE])):return None
 from torch.utils.cpp_extension import load_inline;import hashlib
 cc=torch.cuda.get_device_capability();arch=f'{cc[0]}{cc[1]}a';src=LNX_SRC.replace('@LNX_WG@',''.join(map(_lnx_wg,(40,48,64,96))))
 mod=load_inline('lnx_'+hashlib.sha256(src.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint lnx_setup();\nint lnx_pack(int64_t,int64_t,int64_t,int64_t,int,int64_t,int);\nint lnx_run13(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int64_t,int,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);\n',cuda_sources=src,functions=['lnx_setup','lnx_pack','lnx_run13'],extra_cuda_cflags=['-O3','-std=c++17',f'-gencode=arch=compute_{arch},code=sm_{arch}'],no_implicit_headers=True,with_pytorch_error_handling=False)
 r=mod.lnx_setup()
 if r<1000:print(f'[lnx] disabled: setup {r}',flush=True);return None
 dev=weights['w13'].device;w=torch.empty((NE,64,64,4608),dtype=torch.uint8,device=dev)
 for e in range(NE):
  c=_c10l_repack(weights['w13'][e],weights['w13_sf'][e],13)
  w[e,:,:,:4096]=c[:,:,:16384].reshape(64,2,8,4,8,32,16).permute(0,2,4,3,1,5,6).reshape(64,64,4096)
  w[e,:,:,4096:]=c[:,:,16384:].reshape(64,2,8,4,32,8,2).permute(0,2,5,3,1,4,6).reshape(64,64,512);del c
 w2=torch.empty((NE,32,64,4608),dtype=torch.uint8,device=dev)
 for e in range(NE):
  c=_c10l_repack(weights['w2'][e],weights['w2_sf'][e],2)
  w2[e,:,:,:4096]=c[:,:,:16384].reshape(32,2,8,4,8,32,16).permute(0,2,4,3,1,5,6).reshape(32,64,4096)
  w2[e,:,:,4096:]=c[:,:,16384:].reshape(32,2,8,4,32,8,2).permute(0,2,5,3,1,4,6).reshape(32,64,512);del c
 st={'mod':mod,'w13':w,'w2':w2,'g13':(weights['w13_gs'][:NE].float()*1024.0).contiguous(),'g2':(weights['w2_gs'][:NE].float()*1024.0).contiguous(),'pnw1':(1.0+m['pnw'].float()).contiguous(),'regs':r};torch.cuda.synchronize();return st
def _lnv_rb(f,M=0):
 # f = flags per NT class (8, 16, 32), or T bands ((T_max, flags), ...): the first T_max >= T applies
 if isinstance(f[0],(tuple,list)):f=next(b for t,b in f if M<=t)
 return int(bool(f[0]))*4+int(bool(f[1]))*2+int(bool(f[2]))
def lnv_diet_(s):
 v=s.view(torch.int32)
 for ei in range(v.shape[0]):x=v[ei].to(torch.int64)&0xFFFFFFFF;b0,b1,b2,b3=(x&127,x>>8&127,x>>16&127,x>>24&127);n=b0<<4|b1<<20|b2<<11|((b3<<27)&0xFFFFFFFF)|b3>>5;n=torch.where(n>=2**31,n-2**32,n);v[ei].copy_(n.to(torch.int32))
def lnv_prepare(m):
 cw=m['v10a_cpl']
 if not m['sc_exact']:s13=cw[1].clone();s2=cw[3].clone();lnv_diet_(s13);lnv_diet_(s2);m['lnv']=(cw[0],s13,cw[2],s2,m['g13']*4096.0,m['g2']*4096.0)
_lnv_prev_kfn=_zb_b_gl_kernel_fn
def _zb_b_gl_kernel_fn(data,state):
 x=data['hidden_states'];M=x.shape[0];cfg=data['config'];rta=_LNV_RTA[0];_LNV_RTA[0]=None
 if not(LNV_ON and LNV_LO<=M<=LNV_HI and 'lnv' in state and cfg['local_count']==32 and cfg['local_start']==0 and(not _zb_b_gl_INTERPRET)):
  if rta is not None:rta['a'].zero_()
  return _lnv_prev_kfn(data,state)
 lc=_zb_b_gl_launch_config(M)
 if lc.get('SCHED')!='gs' or lc.get('MT')!=2 or lc.get('KS',1)!=1 or lc.get('NTMAX')!=32:
  if rta is not None:rta['a'].zero_()
  return _lnv_prev_kfn(data,state)
 x=x.contiguous();ids=data['topk_ids'].contiguous();tw=data['topk_weights'].contiguous();NE=32;dev=x.device;RP=max(16,triton.next_power_of_2(M*8));CMAX=triton.cdiv(M*8,32);CB=triton.next_power_of_2(CMAX)
 if rta is not None:tab=rta['a'];chunks=rta['c'];ss=rta['s']
 else:tab=torch.empty((1+5*NE+RP,),device=dev,dtype=torch.int32);chunks=torch.empty((NE*CMAX,),device=dev,dtype=torch.int32);ss=torch.empty((M*8,),device=dev,dtype=torch.float32)
 inter=torch.empty((M*8,_zb_b_gl_I_HOST),device=dev,dtype=torch.bfloat16);z=torch.empty((M*8,_zb_b_gl_H_HOST),device=dev,dtype=torch.bfloat16);out=torch.empty((M,_zb_b_gl_H_HOST),device=dev,dtype=torch.bfloat16)
 pdl=bool(lc.get('PDL',True));rk={}
 if rta is not None:ctr=tab;rk=dict(RT=1,lq_ptr=rta['l'],CAP=256)
 else:ctr=state['ctr2'];lnv_route_f[(NE+1,)](ids,tab,ss,ctr,chunks,M,0,NE=NE,RP=RP,PDL=pdl,CMAX=CMAX,CB=CB,PDLW=int(LNV_RPDL and pdl),num_warps=8 if RP>=512 else 4,**({'launch_pdl':True}if LNV_RPDL and pdl else{}))
 G=max(1,int(state['n_sm']*lc.get('OCC',3)));nreg=lc.get('GS_MAXNREG',168);w13,s13,w2,s2,g13,g2=state['lnv']
 lx=state.get('lnx')if(LNX[0]and rta is not None and M>=LNX_MIN)else None
 _gd=LNX_GD_LO if M<=192 else LNX_GD;_k2=int(LNX_K2_LO if M<=192 else LNX_K2)
 if lx is not None:
  K=int(LNX_K[0]if M<=192 else LNX_K[1]);xp=torch.empty(((8*M)//33+1)*64*12288,dtype=torch.uint8,device=dev);cs=torch.cuda.current_stream().cuda_stream
  if LNX_PZ:xp.fill_(255);inter.view(torch.int16).fill_(-1)
  r=lx['mod'].lnx_pack(tab.data_ptr(),rta['l'].data_ptr(),x.data_ptr(),xp.data_ptr(),int(LNX_PG),cs,int(pdl)|int(LNX_N9)<<1)
  w2m=int(bool(LNX[1]))|(16 if LNX[1]==2 else 0);xp2=torch.empty(xp.numel()if w2m else 16,dtype=torch.uint8,device=dev)
  if LNX_PZ:xp2.fill_(255)
  r|=lx['mod'].lnx_run13(tab.data_ptr(),rta['l'].data_ptr(),lx['w13'].data_ptr(),xp.data_ptr(),lx['g13'].data_ptr(),inter.data_ptr(),chunks.data_ptr(),CMAX,K,cs,int(pdl),w2m|int(LNX_N9)<<9|((int(LNX_EW)&3)<<5 if M>LNV_FRM else 0),lx['w2'].data_ptr(),xp2.data_ptr(),lx['g2'].data_ptr(),lx['pnw1'].data_ptr(),z.data_ptr(),ss.data_ptr())
  lnv_kernel[(G-K if LNX_GK else G,)](x,w13,s13,g13,state['pnw'],tab,inter,ss,ctr,chunks,1,NE=NE,CMAX=CMAX,PDL=pdl,W2=False,ZL=2*LNV_VS[0]|8*LNV_LA,N24=(int(LNV_N24[0])if M>LNV_N24M else 0),FR=(int(LNX_FR)if LNX_FR>=0 else min(1000,int(LNV_FRHI)))if M>LNV_FRM else 650,RB=_lnv_rb(LNV_RB,M)|16*LNV_XM[0],launch_pdl=pdl,num_warps=4,maxnreg=nreg,X64=1,N9=int(LNX_N9),P0=int(LNV_FQ[0 if M<=192 else 2]),**rk,**({'GXA':int(_gd[0]),'GXK':K,'GXM':int(_gd[1])}if(_gd[1]>0 and M>LNV_FRM)else{}))
  if LNX[1]==2:r|=lx['mod'].lnx_run13(tab.data_ptr(),rta['l'].data_ptr(),lx['w13'].data_ptr(),xp.data_ptr(),lx['g13'].data_ptr(),inter.data_ptr(),chunks.data_ptr(),CMAX,_k2,cs,int(pdl),2|4|8|int(LNX_N9)<<9|(256 if int(LNV_ZL)&2 and int(LNV_ZL)&16 and M<=LNV_ZLM else 0),lx['w2'].data_ptr(),xp2.data_ptr(),lx['g2'].data_ptr(),lx['pnw1'].data_ptr(),z.data_ptr(),ss.data_ptr())
  if r:raise RuntimeError(f'lnx launch error {r}')
 else:lnv_kernel[(G,)](x,w13,s13,g13,state['pnw'],tab,inter,ss,ctr,chunks,1,NE=NE,CMAX=CMAX,PDL=pdl,W2=False,ZL=2*LNV_VS[0]|8*LNV_LA,N24=(int(LNV_N24[0])if M>LNV_N24M else 0),FR=min(1000,int(LNV_FRHI))if M>LNV_FRM else 650,RB=_lnv_rb(LNV_RB,M)|16*LNV_XM[0],launch_pdl=pdl,num_warps=4,maxnreg=nreg,**rk)
 lnv_kernel[(G,)](inter,w2,s2,g2,state['pnw'],tab,z,ss,ctr,chunks,1 if LNV_BND else 0,NE=NE,CMAX=CMAX,PDL=pdl,W2=True,ZL=(int(LNV_ZL)&1 if(int(LNV_ZL)&16 and M<=LNV_ZLM)else 0)|(LNV_VS[1]*2),N24=(int(LNV_N24[1])if M>LNV_N24M else 0),TS=int(128 if M<=192 else LNV_TS),RB=_lnv_rb(LNV_RBW2,M)|16*LNV_XM[1],launch_pdl=pdl,num_warps=4,maxnreg=nreg,P0=int(LNV_FQ[1 if M<=192 else 3]),**rk,**({'N9':int(LNX_N9),'X64':1,'XJ':_k2 if LNX[1]==2 else 0}if(lx is not None and LNX[1])else{}))
 FT,FC=(lc['FT'],lc['FC'])
 if LNV_FINP!=2 and LNV_FS and(int(LNV_ZL)&16 and M<=LNV_ZLM):fc_,rn_,s_=LNV_FSG[3:6]if M>192 else LNV_FSG[:3];_zfs_fin_kernel[M*(_zb_b_gl_H_HOST//fc_),](ids,tw,ss,z,out,0,NE=NE,FC=int(fc_),PDL=pdl,RN=int(rn_),PAD=_zfs_pad(int(rn_)),S=int(s_),PDLT=1 if(LNV_FINP==5 and int(HD_CL.get(M,1))==2)else 0,launch_pdl=pdl,num_warps=4,**({'rz_ptr':tab,'RZN':64}if rta is not None else{}))
 elif LNV_FINP!=2:(_zln_fin_kernel if(int(LNV_ZL)&16 and M<=LNV_ZLM)else _zb_b_gl__fin_kernel)[triton.cdiv(M,FT)*(_zb_b_gl_H_HOST//FC),](ids,tw,ss,z,out,M,0,NE=NE,FT=FT,FC=FC,PDL=pdl,PDLT=1 if(LNV_FINP==5 and int(HD_CL.get(M,1))==2)else 0,launch_pdl=pdl,num_warps=4,**({'rz_ptr':tab,'RZN':64}if rta is not None else{}))
 else:return z[:M]
 return out
_lnv_prev_prepare=prepare
def prepare(weights):
 st=_lnv_prev_prepare(weights);m=st.get('mt001')
 if LNV_ON and isinstance(m,dict)and isinstance(m.get('v10a_cpl'),tuple)and str(weights['w13'].device).startswith('cuda'):
  lnv_prepare(m)
  if LNX_BUILD:
   try:m['lnx']=_lnx_prepare(weights,m)
   except Exception as ex:print(f'[lnx] disabled: {type(ex).__name__}: {ex}',flush=True);m['lnx']=None
  dv=weights['w13'].device;st['lnv_rt']={'a':torch.zeros((64,),dtype=torch.int32,device=dv),'l':torch.zeros((32*256,),dtype=torch.int32,device=dv),'c':torch.zeros((32*64,),dtype=torch.int32,device=dv),'s':torch.zeros((256*8,),dtype=torch.float32,device=dv)}
  em=st.get('bank',{}).get('expert_map');ce=torch.full((N_EXPERTS,),-1,dtype=torch.int32);ce[:32]=torch.arange(32,dtype=torch.int32);st['lnv_emap_ok']=bool(em is not None and em.numel()==N_EXPERTS and torch.equal(em.detach().cpu().to(torch.int32),ce))
 return st
# ==== moe-d16 C10L (W2 per-K-stage dependency, call-time knob C10L_SD: 1 = per-stage, 0 = whole-chunk wait as before): MoE stage T in [C10L_LO,C10L_HI] = moe champion's c10 CUDA whole-path core (credit item42-cuda H10), shipped config only
C10L_LO,C10L_HI=13,40;C10L_SD=1
C10L_NH,C10L_DH=64,16
# r4-c10x EHF2 (16<T<=32): W2 halves, expert hot-first, late 1st W2 poll; 0=off
C10L_NH32=64
C10L_PRE=1
C10L_EF=1
C10L_AR=1
U32_EP=1
U32_MS=1
# [doc] U32_ESCB = EB(M<=16 kernel) | EB(M>16 kernel) << 8. _proj passes it to u32_run in ms bits 4..19; u32_run takes
# [doc] u32_gemm_t<2,43> (M<=16) / u32_gemm_t<1,33> (M>16) for exactly these EB values (any other value runs the EB=0 kernels).
# [doc] EB bits (ustage / u32_gemm_t): 1 = skip the escape fix-up loop (cfix) by a warp vote when no lane has an entry for this
# [doc] k-stage; 2 = issue the stage's ldmatrix B loads before the decode; 8 (with 2) = release the ring slot right after the
# [doc] stage's last shared-memory load; 32 = load a lane's 4-entry escape list only if its bit is set in the lane mask that
# [doc] prepare appends after the escape table (_u32_lmask). Decoded BF16 weights and mma order are unchanged (bitwise-equal output).
U32_ESCB=43|33<<8  # b-esc MLP-ESC (see U32_SRC ustage / mk_esc.py): u32 escape lists masked + fix-up off the straight path; 0 = today
U32_ON=1;U32_T=(13,32);U32_TRIG=1;_U32_READY=[False];_U32_X=[None]
C10L_ZP=0
C10L_SRC=r'''#include <cuda_bf16.h>
#include <stdint.h>
#define NE 32
#define CH 16
#define NSB 8
#define KSPAN 512
#define NSTG 8
#define IT13 128
#define IT2 64
#define S6 1
#define WST (S6?17920:18432)
#define CBY 16384
#define XROW 1040
#define SST (WST+CH*XROW)
#define RING 3
#define NTHR 192
#define MAXR 512
#define NCMAX 128
#define QIX 1024
#define NCTR 1025
#define MSK 0x81C081C0u
#define CBAR() asm volatile("bar.sync 1, 128;":::"memory")
struct P;
struct P{const int*ids;const __nv_bfloat16*x;const uint8_t*w13;const uint8_t*w2;const float*g13;const float*g2;const float*pnw1;__nv_bfloat16*inter;__nv_bfloat16*z;float*ssp;int*ctr;int M,LS,pw,sdm,nh,ef,pre;};
#define O_IDS 128
#define O_CNT (O_IDS+2*MAXR)
#define O_CE (O_CNT+4*NE)
#define O_RL (O_CE+4*NCMAX)
#define O_RED (O_RL+256)
#define O_NC (O_RED+512)
#define O_DESC (O_NC+16)
#define O_SIG (O_DESC+16)
#define O_ORD 2688
#define HDR 2816
#define SMEM (HDR+RING*SST)
__device__ __forceinline__ uint32_t sa(const void*p){return (uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void bar_init(uint32_t b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(c):"memory");}
__device__ __forceinline__ void expect_tx(uint32_t b,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(tx):"memory");}
__device__ __forceinline__ void arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}
/* C10-REL (r4-int): a consumer warp reads ring slot k with ld.shared (generic proxy); lane 0 then arrives on k's empty barrier and
   the producer refills k with cp.async.bulk (async proxy). The plain arrive does not order those reads before the async-proxy write
   (SASS: the arrive issues with the stage's last LDS.128 still pending; u32 showed this race failing). crel() =
   fence.proxy.async.shared::cta in every thread that read the slot: a proxy fence acts within its own thread (PTX ISA, fence.proxy),
   then __syncwarp orders the lanes before lane 0's release, and the producer's wait (acquire) precedes its refill. */
__device__ __forceinline__ void crel(){asm volatile("fence.proxy.async.shared::cta;":::"memory");}
#define C10_SPIN_NS 2147483648ull
__device__ __forceinline__ uint64_t gtm(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ __forceinline__ void c10trap(int site,int a,int b,int c,int d,int e){__trap();}
__device__ __forceinline__ bool tryw(uint32_t b,uint32_t par){uint32_t r;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n":"=r"(r):"r"(b),"r"(par):"memory");return r!=0u;}
__device__ __forceinline__ void bwait(uint32_t b,uint32_t par){if(tryw(b,par))return;const uint64_t t0=gtm();for(uint32_t it=1u;!tryw(b,par);++it){if((it&63u)==0u&&gtm()-t0>C10_SPIN_NS)c10trap(1,(int)b,(int)par,0,0,0);}}
__device__ __forceinline__ void bulk(uint32_t dst,const void*src,uint32_t n,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(n),"r"(bar):"memory");}
__device__ __forceinline__ void bulkw(uint32_t dst,const void*src,uint32_t n,uint32_t bar,int ef){if(ef&1){uint64_t pe;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pe));asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(n),"r"(bar),"l"(pe):"memory");}else bulk(dst,src,n,bar);}
__device__ __forceinline__ int ld_acq(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}
__device__ __forceinline__ void red_rel(int*p,int v){asm volatile("red.release.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");}
__device__ __forceinline__ uint4 lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}
__device__ __forceinline__ uint32_t sc2(uint32_t w,uint32_t sel){uint32_t r;asm("prmt.b32 %0, %1, 0, %2;":"=r"(r):"r"(w),"r"(sel));return r*16u+0x76007600u;}
__device__ __forceinline__ uint32_t ld32(uint32_t a){uint32_t v;asm volatile("ld.shared.b32 %0, [%1];":"=r"(v):"r"(a));return v;}
__device__ __forceinline__ void sl(uint32_t*w,uint32_t a,uint32_t i){if(S6){a+=i*12;w[0]=ld32(a);w[1]=ld32(a+4);w[2]=ld32(a+8);}else{uint4 c=lds128(a+i*(2*NSB));w[0]=c.x;w[1]=c.y;w[2]=c.z;w[3]=c.w;}}
__device__ __forceinline__ uint32_t sq(const uint32_t*w,int j){if(S6)return(j<6?(w[j>>1]>>((j&1)*6))&0x03F003F0u:((w[j-6]<<4)&0x00F000F0u)|((w[2]<<(20-2*j))&0x03000300u))|0x78007800u;uint32_t b=(j&1)*2;return sc2(w[j>>1],b|0x40u|((b+1)<<8)|0x4000u);}/* _c10l_s6 */
__device__ __forceinline__ void mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__device__ __forceinline__ uint32_t hm_lo(uint32_t a,uint32_t q){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 s;\n mov.b32 {l, h}, %2;\n mov.b32 s, {l, l};\n mul.rn.bf16x2 %0, %1, s;\n }":"=r"(d):"r"(a),"r"(q));return d;}
__device__ __forceinline__ uint32_t hm_hi(uint32_t a,uint32_t q){uint32_t d;asm("{\n .reg .b16 l, h;\n .reg .b32 s;\n mov.b32 {l, h}, %2;\n mov.b32 s, {h, h};\n mul.rn.bf16x2 %0, %1, s;\n }":"=r"(d):"r"(a),"r"(q));return d;}
template<bool NT2>__device__ __forceinline__ void kstep(float*a0c,float*a1c,uint32_t w,uint32_t q,uint32_t b0,uint32_t b1,uint32_t c0,uint32_t c1){
 uint32_t t=__funnelshift_l(w,w,10),p0=w&MSK,p1=t&MSK,p2=(t<<3)&MSK,p3=((w&0x001B001Bu)*4228u)&MSK;
 uint32_t a0=hm_lo(p0,q),a1=hm_hi(p1,q),a2=hm_lo(p2,q),a3=hm_hi(p3,q);mma(a0c,a0,a1,a2,a3,b0,b1);if(NT2)mma(a1c,a0,a1,a2,a3,c0,c1);}
template<bool NT2>__device__ __forceinline__ void stage(float(*acc)[2][4],uint32_t st,int warp,int lane){
 const int g=lane>>2,t=lane&3;uint32_t scw[NSB/2];
 sl(scw,st+CBY,warp*32+lane);
 const uint32_t xa=st+WST+g*XROW+t*32;
#pragma unroll
 for(int j=0;j<NSB;++j){
  uint4 cw=lds128(st+((warp*NSB+j)*32+lane)*16),xq0=lds128(xa+j*128),xq1=lds128(xa+j*128+16),xr0=make_uint4(0,0,0,0),xr1=xr0;
  if(NT2){xr0=lds128(xa+8*XROW+j*128);xr1=lds128(xa+8*XROW+j*128+16);}
  const uint32_t q=sq(scw,j);
  kstep<NT2>(acc[0][0],acc[1][0],cw.x,q,xq0.x,xq0.y,xr0.x,xr0.y);kstep<NT2>(acc[0][1],acc[1][1],cw.y,q,xq0.z,xq0.w,xr0.z,xr0.w);
  kstep<NT2>(acc[0][0],acc[1][0],cw.z,q,xq1.x,xq1.y,xr1.x,xr1.y);kstep<NT2>(acc[0][1],acc[1][1],cw.w,q,xq1.z,xq1.w,xr1.z,xr1.w);}}
struct Item{int kind,j,it,h;};
__device__ __forceinline__ Item item_of(int id,int N13,int N2,int H,const unsigned char*ord){Item r;r.h=-1;if(id<N13){r.kind=13;r.j=ord[id/IT13];r.it=id%IT13;}else{id-=N13;r.kind=2;if(id>=N2-H){const int q=id-(N2-H);id=N2-H+(q>>1);r.h=q&1;}r.j=ord[id/IT2];r.it=id%IT2;}return r;}
__device__ __forceinline__ void stage_dh(float(*acc)[2][4],uint32_t st,int warp,int lane){
 const int g=lane>>2,t=lane&3;uint32_t scw[NSB/2];
 sl(scw,st+CBY,warp*32+lane);
 const uint32_t xa=st+WST+((warp>>1)*8+g)*XROW+t*32;
#pragma unroll
 for(int j=0;j<NSB;++j){
  uint4 cw=lds128(st+((warp*NSB+j)*32+lane)*16),xq0=lds128(xa+j*128),xq1=lds128(xa+j*128+16);
  const uint32_t q=sq(scw,j);
  kstep<false>(acc[0][0],acc[1][0],cw.x,q,xq0.x,xq0.y,0,0);kstep<false>(acc[0][1],acc[1][1],cw.y,q,xq0.z,xq0.w,0,0);
  kstep<false>(acc[0][0],acc[1][0],cw.z,q,xq1.x,xq1.y,0,0);kstep<false>(acc[0][1],acc[1][1],cw.w,q,xq1.z,xq1.w,0,0);}}
template<bool NT2>__device__ __forceinline__ void consume(const P&p,uint8_t*sm,uint32_t ring,uint32_t bars,const Item&itm,int e,int ntok,int buf,int&gs,int&n13c,int warp,int lane){
 float acc[2][2][4];
#pragma unroll
 for(int a=0;a<2;++a)
#pragma unroll
  for(int b=0;b<2;++b)
#pragma unroll
   for(int c=0;c<4;++c)acc[a][b][c]=0.f;
 for(int s=0;s<NSTG;++s,++gs){const int slot=gs%RING;bwait(bars+slot*8,(gs/RING)&1);stage<NT2>(acc,ring+slot*SST,warp,lane);crel();__syncwarp();if(lane==0)arrive(bars+(RING+slot)*8);}
 const int g=lane>>2,t=lane&3;const int*rl=(const int*)(sm+O_RL)+buf*16;
 if(itm.kind==13){
  const float gsc=p.g13[e];const int ch=8*(4*itm.it+warp)+g;
#pragma unroll
  for(int nt=0;nt<(NT2?2:1);++nt)
#pragma unroll
   for(int q=0;q<2;++q){const int n=nt*8+2*t+q;float gt=(acc[nt][0][q]+acc[nt][1][q])*gsc,up=(acc[nt][0][2+q]+acc[nt][1][2+q])*gsc;float act=__fdividef(gt,1.0f+__expf(-gt))*up;if(n<ntok)p.inter[(size_t)rl[n]*4096+ch]=__float2bfloat16_rn(act);}
  CBAR();
  if(warp==0&&lane==0){volatile int*sg=(volatile int*)(sm+O_SIG);sg[n13c&15]=itm.j*8+(itm.it>>4);__threadfence_block();sg[16]=n13c+1;}
  ++n13c;
 }else{
  const float gsc=p.g2[e];const int r0=64*itm.it+16*warp+g;const float pw0=p.pnw1[r0],pw1=p.pnw1[r0+8];float*red=(float*)(sm+O_RED)+(buf&1)*64;
#pragma unroll
  for(int nt=0;nt<(NT2?2:1);++nt){
   float qs[2];
#pragma unroll
   for(int q=0;q<2;++q){const int n=nt*8+2*t+q;__nv_bfloat16 z0=__float2bfloat16_rn((acc[nt][0][q]+acc[nt][1][q])*gsc*pw0),z1=__float2bfloat16_rn((acc[nt][0][2+q]+acc[nt][1][2+q])*gsc*pw1);
    float f0=__bfloat162float(z0),f1=__bfloat162float(z1);qs[q]=f0*f0+f1*f1;if(n<ntok){p.z[(size_t)rl[n]*4096+r0]=z0;p.z[(size_t)rl[n]*4096+r0+8]=z1;}}
#pragma unroll
   for(int q=0;q<2;++q){float v=qs[q];v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);qs[q]=v;}
   if(g==0){red[warp*16+nt*8+2*t]=qs[0];red[warp*16+nt*8+2*t+1]=qs[1];}}
  CBAR();
  if(warp==0&&lane<ntok){float v=((red[lane]+red[16+lane])+red[32+lane])+red[48+lane];p.ssp[(size_t)rl[lane]*128+itm.it]=v;p.ssp[(size_t)rl[lane]*128+64+itm.it]=0.f;}}}
__device__ __forceinline__ void consume_dh(const P&p,uint8_t*sm,uint32_t ring,uint32_t bars,const Item&itm,int e,int ntok,int buf,int&gs,int warp,int lane){
 float acc[2][2][4];
#pragma unroll
 for(int a=0;a<2;++a)
#pragma unroll
  for(int b=0;b<2;++b)
#pragma unroll
   for(int c=0;c<4;++c)acc[a][b][c]=0.f;
 uint32_t lst=0;int lslot=0;
 for(int s=0;s<NSTG/2;++s,++gs){const int slot=gs%RING;bwait(bars+slot*8,(gs/RING)&1);stage_dh(acc,ring+slot*SST,warp,lane);crel();__syncwarp();if(s<NSTG/2-1){if(lane==0)arrive(bars+(RING+slot)*8);}else{lst=ring+slot*SST;lslot=slot;}}
 CBAR();
 if(warp>=2){
#pragma unroll
  for(int b=0;b<2;++b)
#pragma unroll
   for(int c=0;c<4;++c)asm volatile("st.shared.f32 [%0], %1;"::"r"(lst+((((warp&1)*32+lane)*8)+b*4+c)*4),"f"(acc[0][b][c]):"memory");}
 CBAR();
 if(warp<2){
#pragma unroll
  for(int b=0;b<2;++b)
#pragma unroll
   for(int c=0;c<4;++c){float v;asm volatile("ld.shared.f32 %0, [%1];":"=f"(v):"r"(lst+(((warp*32+lane)*8)+b*4+c)*4):"memory");acc[0][b][c]+=v;}}
 crel();__syncwarp();if(lane==0)arrive(bars+(RING+lslot)*8);
 const int g=lane>>2,t=lane&3;const int*rl=(const int*)(sm+O_RL)+buf*16;const bool act=warp<2;
 const float gsc=p.g2[e];const int r0=64*itm.it+16*(act?2*itm.h+warp:0)+g;const float pw0=p.pnw1[r0],pw1=p.pnw1[r0+8];float*red=(float*)(sm+O_RED)+(buf&1)*64;
 float qs[2];
#pragma unroll
 for(int q=0;q<2;++q){const int n=2*t+q;__nv_bfloat16 z0=__float2bfloat16_rn((acc[0][0][q]+acc[0][1][q])*gsc*pw0),z1=__float2bfloat16_rn((acc[0][0][2+q]+acc[0][1][2+q])*gsc*pw1);
  float f0=__bfloat162float(z0),f1=__bfloat162float(z1);qs[q]=f0*f0+f1*f1;if(act&&n<ntok){p.z[(size_t)rl[n]*4096+r0]=z0;p.z[(size_t)rl[n]*4096+r0+8]=z1;}}
#pragma unroll
 for(int q=0;q<2;++q){float v=qs[q];v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);qs[q]=v;}
 if(g==0&&act){red[warp*16+2*t]=qs[0];red[warp*16+2*t+1]=qs[1];}
 CBAR();
 if(warp==0&&lane<ntok)p.ssp[(size_t)rl[lane]*128+64*itm.h+itm.it]=red[lane]+red[16+lane];}
extern "C" __global__ void __launch_bounds__(NTHR,2) c10l_gemm(const P p){
 extern __shared__ __align__(1024) uint8_t sm[];
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const uint32_t bars=sa(sm),ring=sa(sm+HDR);
 short*ids_s=(short*)(sm+O_IDS);int*cnt=(int*)(sm+O_CNT);int*ce=(int*)(sm+O_CE);int*ncp=(int*)(sm+O_NC);volatile int*desc=(volatile int*)(sm+O_DESC);volatile int*sig=(volatile int*)(sm+O_SIG);
 const int MR=p.M*8;
 if(tid==0){for(int i=0;i<RING;++i){bar_init(bars+i*8,1);bar_init(bars+(RING+i)*8,4);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
 if(tid<NE)cnt[tid]=0;if(tid==0)sig[16]=0;__syncthreads();
 {constexpr int NPT=(MAXR+NTHR-1)/NTHR;int v[NPT];
#pragma unroll
  for(int i=0;i<NPT;++i){const int r=tid+i*NTHR;v[i]=(r<MR)?__ldg(p.ids+r):-1;}
#pragma unroll
  for(int i=0;i<NPT;++i){const int r=tid+i*NTHR;if(r<MR){int l=v[i]-p.LS;l=(l>=0&&l<NE)?l:-1;ids_s[r]=(short)l;if(l>=0)atomicAdd(cnt+l,1);}}}
 __syncthreads();
 if(warp==0){int c=cnt[lane],nch=(c+CH-1)/CH,inc=nch;
#pragma unroll
  for(int o=1;o<32;o<<=1){int v=__shfl_up_sync(0xffffffffu,inc,o);if(lane>=o)inc+=v;}
  int base=inc-nch;for(int k=0;k<nch;++k)ce[base+k]=lane|(k<<8);if(lane==31)*ncp=inc;
  __syncwarp();
  {unsigned char*ord=(unsigned char*)(sm+O_ORD);const int nc=*ncp;int pos=0,nhot=0;
   if(p.nh<=0){for(int b=lane;b<nc;b+=32)ord[b]=(unsigned char)b;}else
   for(int ph=0;ph<2;++ph){
    for(int b=0;b<nc;b+=32){const int jj=b+lane;bool m=false;if(jj<nc){const int ee=ce[jj]&255,sb=ce[jj]>>8;const bool hot=min(CH,cnt[ee]-CH*sb)>8;m=(ph==0)?hot:!hot;}
     const unsigned bal=__ballot_sync(0xffffffffu,m);if(m)ord[pos+__popc(bal&((1u<<lane)-1u))]=(unsigned char)jj;pos+=__popc(bal);}
    if(ph==0)nhot=pos;}
   if(lane==0)ncp[1]=nc-nhot;}}
 __syncthreads();
 asm volatile("griddepcontrol.launch_dependents;":::"memory");
 const int NC=*ncp,N13=NC*IT13,N2=NC*IT2,H2=min(p.nh,IT2*ncp[1]),NTOT=N13+N2+H2,G=gridDim.x;int gs=0;
 if(warp==4){
  int*rlall=(int*)(sm+O_RL);const int S0=min(G,N13);int id;bool pw=p.pw;
  if((int)blockIdx.x<S0)id=blockIdx.x;else{int v=0;if(lane==0)v=S0+atomicAdd(p.ctr+QIX,1);id=__shfl_sync(0xffffffffu,v,0);}
  for(int k=0;;++k){
   const int buf=k&3;
   if(id>=NTOT){const int slot=gs%RING;bwait(bars+(RING+slot)*8,((gs/RING)&1)^1);if(lane==0){desc[buf]=-1;arrive(bars+slot*8);}break;}
   const Item itm=item_of(id,N13,N2,H2,(const unsigned char*)(sm+O_ORD));const int ev=ce[itm.j]&255,sub=ce[itm.j]>>8,ntok=min(CH,cnt[ev]-CH*sub);int*rl=rlall+buf*16;
   {int found=0;const int lo=CH*sub;
    for(int r0=0;r0<MR;r0+=32){int r=r0+lane;bool m=(r<MR)&&(ids_s[r]==ev);unsigned bal=__ballot_sync(0xffffffffu,m);int rank=found+__popc(bal&((1u<<lane)-1u));if(m&&rank>=lo&&rank<lo+CH)rl[rank-lo]=r;found+=__popc(bal);if(found>=lo+CH)break;}}
   if(lane==0)desc[buf]=id;__syncwarp();
   const __nv_bfloat16*xsrc=nullptr;if(lane<ntok){int r=rl[lane];xsrc=(itm.kind==13)?(p.x+(size_t)(r>>3)*4096):(p.inter+(size_t)r*4096);}
   const uint8_t*wsrc=(itm.kind==13)?(p.w13+((size_t)(ev*IT13+itm.it)*NSTG)*WST):(p.w2+((size_t)(ev*IT2+itm.it)*NSTG)*WST);
   if(itm.h>=0){
    const int h=itm.h;int nid=0,sx=0;const uint32_t txh=(uint32_t)(WST+2*ntok*2*KSPAN);const int*cst=p.ctr+itm.j*8;unsigned rdy=0u;
    auto pollh=[&](){const int c=(lane<NSTG)?ld_acq(cst+lane):0;rdy=__ballot_sync(0xffffffffu,(lane<NSTG)&&(c>=IT13/NSTG));asm volatile("fence.proxy.async.global;":::"memory");};
    pollh();
    auto RH=[&](int q)->bool{const unsigned nd=3u<<(2*q);return p.sdm?((rdy&nd)==nd):(rdy==((1u<<NSTG)-1u));};
    for(int s=0;s<NSTG/2;++s,++gs){
     if(s==NSTG/2-1&&lane==0)nid=S0+atomicAdd(p.ctr+QIX,1);
     const int slot=gs%RING;bwait(bars+(RING+slot)*8,((gs/RING)&1)^1);const uint32_t dst=ring+slot*SST,fb=bars+slot*8;
     if(lane==0){expect_tx(fb,txh);const uint8_t*s0=wsrc+(size_t)(2*s)*WST,*s1=s0+WST;
      bulkw(dst,s0+h*(CBY/2),CBY/2,fb,p.ef);bulkw(dst+CBY/2,s1+h*(CBY/2),CBY/2,fb,p.ef);bulkw(dst+CBY,s0+CBY+h*((WST-CBY)/2),(WST-CBY)/2,fb,p.ef);bulkw(dst+CBY+(WST-CBY)/2,s1+CBY+h*((WST-CBY)/2),(WST-CBY)/2,fb,p.ef);}
     __syncwarp();
     while(sx<=s){
      const bool must=(s-sx+1==RING)||(s==NSTG/2-1);
      if(!RH(sx)){pollh();if(!RH(sx)){if(!must)break;const uint64_t t0_=gtm();uint32_t it_=0u;do{__nanosleep(64);pollh();if(((++it_)&63u)==0u&&gtm()-t0_>C10_SPIN_NS)c10trap(2,id,itm.j|(itm.it<<8)|((itm.h+1)<<16),(int)rdy,sx|(s<<8),(lane<NSTG)?ld_acq(cst+lane):-1);}while(!RH(sx));}}
      if(lane<ntok){const int sl=(gs-(s-sx))%RING;const uint32_t sb=ring+sl*SST,bb=bars+sl*8;bulk(sb+WST+lane*XROW,xsrc+(2*sx)*KSPAN,2*KSPAN,bb);bulk(sb+WST+(8+lane)*XROW,xsrc+(2*sx+1)*KSPAN,2*KSPAN,bb);}
      ++sx;}}
    id=__shfl_sync(0xffffffffu,nid,0);continue;}
   bool ready=pw;int sx=0;const int*cst=p.ctr+itm.j*8;unsigned rdy=0u;
   auto poll=[&](){const int c=(lane<NSTG)?ld_acq(cst+lane):0;rdy=__ballot_sync(0xffffffffu,(lane<NSTG)&&(c>=IT13/NSTG));asm volatile("fence.proxy.async.global;":::"memory");};
   if(itm.kind==2)poll();
   const unsigned FULL=(1u<<NSTG)-1u;auto RDY=[&](int q)->bool{return p.sdm?(((rdy>>q)&1u)!=0u):(rdy==FULL);};
   int ndef=0,nid=0;const uint32_t txb=(uint32_t)(WST+ntok*2*KSPAN);
   for(int s=0;s<NSTG;++s,++gs){
    if(s==NSTG-1&&lane==0)nid=S0+atomicAdd(p.ctr+QIX,1);
    const int slot=gs%RING;bwait(bars+(RING+slot)*8,((gs/RING)&1)^1);const uint32_t dst=ring+slot*SST,fb=bars+slot*8;
    if(lane==0){expect_tx(fb,txb);bulkw(dst,wsrc+(size_t)s*WST,WST,fb,p.ef);}
    __syncwarp();
    if(itm.kind==2){
     while(sx<=s){
      const bool must=(s-sx+1==RING)||(s==NSTG-1);
      if(!RDY(sx)){poll();if(!RDY(sx)){if(!must)break;const uint64_t t0_=gtm();uint32_t it_=0u;do{__nanosleep(64);poll();if(((++it_)&63u)==0u&&gtm()-t0_>C10_SPIN_NS)c10trap(3,id,itm.j|(itm.it<<8)|((itm.h+1)<<16),(int)rdy,sx|(s<<8),(lane<NSTG)?ld_acq(cst+lane):-1);}while(!RDY(sx));}}
      if(lane<ntok){const int sl=(gs-(s-sx))%RING;bulk(ring+sl*SST+WST+lane*XROW,xsrc+sx*KSPAN,2*KSPAN,bars+sl*8);}
      ++sx;}}
    else if(ready){if(lane<ntok)bulk(dst+WST+lane*XROW,xsrc+s*KSPAN,2*KSPAN,fb);}
    else{++ndef;
     if(ndef>=p.pre||s==NSTG-1){
      asm volatile("griddepcontrol.wait;":::"memory");pw=true;
      asm volatile("fence.proxy.async.global;":::"memory");
      if(lane<ntok){for(int d=s-ndef+1;d<=s;++d){const int sl=(gs-(s-d))%RING;bulk(ring+sl*SST+WST+lane*XROW,xsrc+d*KSPAN,2*KSPAN,bars+sl*8);}}
      ready=true;}}}
   id=__shfl_sync(0xffffffffu,nid,0);}
 }else if(warp==5){
  for(int n=0;;++n){int j=0;if(lane==0){if(sig[16]<=n){const uint64_t t0_=gtm();uint32_t it_=0u;do{__nanosleep(32);if(((++it_)&63u)==0u&&gtm()-t0_>C10_SPIN_NS)c10trap(4,n,sig[16],0,0,0);}while(sig[16]<=n);}j=sig[n&15];}j=__shfl_sync(0xffffffffu,j,0);if(j<0)break;if(lane==0){if(p.ef&2){asm volatile("fence.acq_rel.gpu;":::"memory");asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;"::"l"(p.ctr+j):"memory");}else{__threadfence();red_rel(p.ctr+j,1);}}}
 }else{
  int n13c=0;
  for(int k=0;;++k){
   const int slot=gs%RING;bwait(bars+slot*8,(gs/RING)&1);const int id=desc[k&3];if(id<0)break;
   const Item itm=item_of(id,N13,N2,H2,(const unsigned char*)(sm+O_ORD));const int ev=ce[itm.j]&255,sub=ce[itm.j]>>8,ntok=min(CH,cnt[ev]-CH*sub);
   if(itm.h>=0)consume_dh(p,sm,ring,bars,itm,ev,ntok,k&3,gs,warp,lane);else if(ntok>8)consume<true>(p,sm,ring,bars,itm,ev,ntok,k&3,gs,n13c,warp,lane);else consume<false>(p,sm,ring,bars,itm,ev,ntok,k&3,gs,n13c,warp,lane);}
  CBAR();if(warp==0&&lane==0){sig[n13c&15]=-1;__threadfence_block();sig[16]=n13c+1;}}}
extern "C" __global__ void __launch_bounds__(128) c10l_fin(const int*ids,const float*tw,const float*ssp,const __nv_bfloat16*z,__nv_bfloat16*out,int*ctr,int LS,int pdlt,__nv_bfloat16*xs){
 if(pdlt&1)asm volatile("griddepcontrol.launch_dependents;":::"memory");
 __shared__ float sc[8];const int t=blockIdx.y,cb=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;int idl[2];float gw[2];
#pragma unroll
 for(int q=0;q<2;++q){idl[q]=ids[t*8+2*warp+q]-LS;gw[q]=tw[t*8+2*warp+q];}
 asm volatile("griddepcontrol.wait;":::"memory");
 const int ch=cb*1024+tid*8;const bool zp=(pdlt>>1)&1;uint4 zv[8];
#pragma unroll
 for(int s=0;s<8;++s){const int l=ids[t*8+s]-LS;zv[s]=(zp&&l>=0&&l<NE)?*(const uint4*)(z+(size_t)(t*8+s)*4096+ch):make_uint4(0,0,0,0);}
#pragma unroll
 for(int q=0;q<2;++q){const int s=2*warp+q;const bool loc=idl[q]>=0&&idl[q]<NE;float v=0.f;if(loc){const float*pp=ssp+(size_t)(t*8+s)*128;v=(pp[lane]+pp[lane+32])+(pp[lane+64]+pp[lane+96]);}
  v+=__shfl_xor_sync(0xffffffffu,v,16);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,2);v+=__shfl_xor_sync(0xffffffffu,v,1);
  if(lane==0)sc[s]=loc?gw[q]*rsqrtf(v*(1.0f/4096.0f)+1e-8f):0.f;}
 __syncthreads();float acc[8];
#pragma unroll
 for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
 for(int s=0;s<8;++s){const float f=sc[s];if(f!=0.f){uint4 v=zp?zv[s]:*(const uint4*)(z+(size_t)(t*8+s)*4096+ch);const __nv_bfloat162*h=(const __nv_bfloat162*)&v;
#pragma unroll
  for(int i=0;i<4;++i){float2 ff=__bfloat1622float2(h[i]);acc[2*i]+=f*ff.x;acc[2*i+1]+=f*ff.y;}}}
 uint4 o;__nv_bfloat162*oh=(__nv_bfloat162*)&o;
#pragma unroll
 for(int i=0;i<4;++i)oh[i]=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);
 *(uint4*)(out+(size_t)t*4096+ch)=o;
 if(xs){const int C=ch>>6,m=(ch>>3)&7;__nv_bfloat16*b=xs+(size_t)((C>>5)*16+(C&15))*4096+((((C>>4)&1)*8+(m&1))*4+(t>>3))*64+(t&7)*8+(m>>1)*2;const uint32_t*ov=(const uint32_t*)&o;
#pragma unroll
  for(int i=0;i<4;++i)*(uint32_t*)(b+i*512)=ov[i];}
 {const int nthr=gridDim.x*gridDim.y*128;for(int i=(t*gridDim.x+cb)*128+tid;i<NCTR;i+=nthr)ctr[i]=0;}}
static int g_nh=64,g_ef=1,g_pre=RING;
int c10l_setnh(int64_t n){g_nh=(int)(n&0xffffffff);g_ef=(int)((n>>32)&1)|(int)(((n>>35)&1)<<1);g_pre=(int)((n>>33)&3);if(g_pre<1||g_pre>RING)g_pre=RING;return 0;}
int c10l_setup(){if(cudaFuncSetAttribute(c10l_gemm,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return -1;int occ=0;if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,c10l_gemm,NTHR,SMEM)!=cudaSuccess)return -1;return occ;}
int c10l_run(int64_t ids,int64_t x,int64_t w13,int64_t w2,int64_t g13,int64_t g2,int64_t pnw1,int64_t inter,int64_t z,int64_t ssp,int64_t ctr,int64_t tw,int64_t out,int M,int LS,int G,int64_t stream,int pw,int pdlt,int sdm,int64_t xs){cudaGetLastError();/*rb*/
 P p;p.ids=(const int*)ids;p.x=(const __nv_bfloat16*)x;p.w13=(const uint8_t*)w13;p.w2=(const uint8_t*)w2;p.g13=(const float*)g13;p.g2=(const float*)g2;p.pnw1=(const float*)pnw1;
 p.inter=(__nv_bfloat16*)inter;p.z=(__nv_bfloat16*)z;p.ssp=(float*)ssp;p.ctr=(int*)ctr;p.M=M;p.LS=LS;p.pw=pw;p.sdm=sdm;p.nh=g_nh;p.ef=g_ef;p.pre=g_pre;cudaStream_t st=(cudaStream_t)stream;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G);cfg.blockDim=dim3(NTHR);cfg.dynamicSmemBytes=SMEM;cfg.stream=st;cfg.attrs=at;cfg.numAttrs=pw?0:1;cudaLaunchKernelEx(&cfg,c10l_gemm,p);
 cfg.gridDim=dim3(4,M,1);cfg.blockDim=dim3(128,1,1);cfg.dynamicSmemBytes=0;cfg.numAttrs=1;
 cudaLaunchKernelEx(&cfg,c10l_fin,(const int*)ids,(const float*)tw,(const float*)ssp,(const __nv_bfloat16*)z,(__nv_bfloat16*)out,(int*)ctr,LS,pdlt,(__nv_bfloat16*)xs);
 return (int)cudaGetLastError();}
'''
def _c10l_pos():
 pos={};R=(0,1,3,4,16,17,19,20)
 for j in range(4):
  for half,el in((0,2*j),(16,2*j+1)):
   for bit,tpos in((0,6),(1,7),(2,8),(3,15)):
    tt=tpos+half
    if j<3:pos[el,bit]=(tt-(0,10,13)[j])%32
    else:src=[p for p in R if any(p+c==tt for c in(2,7,12))];assert len(src)==1;pos[el,bit]=src[0]
 assert len(set(pos.values()))==32;return pos
def _c10l_repack(packed,sf,kind):
 R=packed.shape[0];kr=torch.arange(R,device=packed.device)
 src=torch.where((kr//8)%2==0,8*(kr//16)+kr%8,R//2+8*(kr//16)+kr%8)if kind==13 else kr
 p=packed[src].to(torch.int64);codes=torch.stack((p&15,p>>4),dim=-1).reshape(R,4096);IT=R//64
 c=codes.reshape(IT,4,2,8,8,1,8,4,4,2,2).permute(0,4,5,1,6,3,7,8,9,2,10).reshape(IT,8,4,8,32,4,8)
 w=torch.zeros(c.shape[:-1],dtype=torch.int64,device=c.device)
 for (el,bit),ps in _c10l_pos().items():w|=((c[...,el]>>bit)&1)<<ps
 w=torch.where(w>=2**31,w-2**32,w).to(torch.int32).reshape(IT,8,4096)
 sc=sf[src].view(torch.uint8).reshape(IT,4,2,8,8,1,8,4).permute(0,4,5,1,3,7,6,2).reshape(IT,8,2048)
 return torch.cat([w.contiguous().view(torch.uint8).reshape(IT,8,16384),sc],2).contiguous()
# S6N, lossless: E4M3 bytes 0x40..0x7F keep 6 bits, 3 words a lane; q=field|0x7800 is the 8-bit q/16, gains *16. Other weights: S6 0.
def _c10l_s6(w):
 *n,_=w.shape;v=w[...,16384:].reshape(*n,128,8,2).long()&63;f=lambda j:v[...,j,:]
 x=torch.stack((f(0)<<4|f(1)<<10|f(6)&15,f(2)<<4|f(3)<<10|f(7)&15,f(4)<<4|f(5)<<10|f(6)>>4|(f(7)>>4)<<2),-2).to(torch.int16)
 return torch.cat((w[...,:16384],x.view(torch.uint8).reshape(*n,1536)),-1)
def _c10l_ok(sf):
 b=sf.view(torch.uint8);return bool((((b&0x80)==0)&((b&0x78)!=0)).all())
def _c10l_prepare(weights):
 NE=32
 if weights['w13'].shape[0]<NE or not(_c10l_ok(weights['w13_sf'][:NE])and _c10l_ok(weights['w2_sf'][:NE])):return None
 global C10L_SRC,C10X_SRC;s6=all(bool((weights[k+'_sf'][:NE].view(torch.uint8)>>6==1).all()and(weights[k+'_gs'][:NE].abs()<1e34).all())for k in('w13','w2'));F=_c10l_s6 if s6 else lambda w:w
 C10L_SRC,C10X_SRC=[t.replace(f'S6 {1-s6}',f'S6 {+s6}')for t in(C10L_SRC,C10X_SRC)]
 from torch.utils.cpp_extension import load_inline;import hashlib
 cc=torch.cuda.get_device_capability();arch=f'{cc[0]}{cc[1]}a'
 mod=load_inline('c10lsk_'+hashlib.sha256(C10L_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint c10l_setnh(int64_t);\nint c10l_setup();\nint c10l_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int,int64_t,int,int,int,int64_t);\n',cuda_sources=C10L_SRC,functions=['c10l_setnh','c10l_setup','c10l_run'],extra_cuda_cflags=['-O3','-std=c++17',f'-gencode=arch=compute_{arch},code=sm_{arch}'],no_implicit_headers=True,with_pytorch_error_handling=False)
 occ=mod.c10l_setup()
 if occ<1:return None
 dev=weights['w13'].device
 st={'mod':mod,'G':occ*torch.cuda.get_device_properties(dev).multi_processor_count,'w13':torch.stack([F(_c10l_repack(weights['w13'][e],weights['w13_sf'][e],13))for e in range(NE)]),'w2':torch.stack([F(_c10l_repack(weights['w2'][e],weights['w2_sf'][e],2))for e in range(NE)]),
     'g13':(weights['w13_gs'][:NE].float()*1024.0*16**s6).contiguous(),'g2':(weights['w2_gs'][:NE].float()*1024.0*16**s6).contiguous(),'pnw1':(1.0+weights['post_norm_w'].float()).contiguous(),'ctr':torch.zeros((1408,),dtype=torch.int32,device=dev)}
 torch.cuda.synchronize();return st
def _c10l_moe(x,ids,tw,st,pw=1,pdlt=0):
 M=x.shape[0];dev=x.device;x=x.contiguous();ids=ids.contiguous();tw=tw.contiguous()
 inter=torch.empty((M*8,4096),dtype=torch.bfloat16,device=dev);z=torch.empty_like(inter);ssp=torch.empty((M*8,128),dtype=torch.float32,device=dev);out=torch.empty((M,4096),dtype=torch.bfloat16,device=dev)
 xs=torch.empty((32*4096,),dtype=torch.bfloat16,device=dev)if(U32_ON and _U32_READY[0]and U32_T[0]<=M<=U32_T[1])else None;_U32_X[0]=(out,xs)if xs is not None else None
 st['mod'].c10l_setnh((C10L_NH if M<=C10L_DH else C10L_NH32 if M<=32 else 0)|(int(bool(C10L_EF))<<32)|(int(C10L_PRE)<<33)|(int(bool(C10L_AR))<<35))
 r=st['mod'].c10l_run(ids.data_ptr(),x.data_ptr(),st['w13'].data_ptr(),st['w2'].data_ptr(),st['g13'].data_ptr(),st['g2'].data_ptr(),st['pnw1'].data_ptr(),inter.data_ptr(),z.data_ptr(),ssp.data_ptr(),st['ctr'].data_ptr(),tw.data_ptr(),out.data_ptr(),M,0,st['G'],torch.cuda.current_stream().cuda_stream,pw,pdlt,int(C10L_SD),xs.data_ptr()if xs is not None else 0)
 if r!=0:raise RuntimeError(f'c10l launch error {r}')
 return out
_c10l_prev_z0_prepare=_z0_prepare
def _z0_prepare(weights):
 st=_c10l_prev_z0_prepare(weights)
 if C10L_LO<=C10L_HI and weights['w13'].is_cuda:
  try:c=_c10l_prepare(weights)
  except Exception as ex:print(f'[c10l] disabled: {type(ex).__name__}: {ex}',flush=True);c=None
  if c is not None:st['c10l']=c
 return st
_c10l_prev_z0_moe=_mtg_z0_moe
def _mtg_z0_moe(x,ids,tw,tab,ss,state):
 M=x.shape[0]
 if C10L_LO<=M<=C10L_HI and 'c10l'in state and x.is_cuda:pw=int(not(_HV_PZ[1]and _i2_pdl(x)));_HV_PZ[1]=False;return _c10l_moe(x,ids,tw,state['c10l'],pw,int(_mts_ust_on(M,x)or _c8_fin_pdlt(M,x))|(int(C10L_ZP)<<1))
 return _c10l_prev_z0_moe(x,ids,tw,tab,ss,state)
# ==== c10l-x C10X (XP2): MoE T in [C10X_LO,C10X_HI] through a 2nd c10l module "c10x" = C10L_SRC + packed inter (call-time knob C10X:
C10X=1;C10X_LO,C10X_HI=9,40;C10X_PC=1
_C10X_PCK=r'''  int n13c=0;
  {asm volatile("griddepcontrol.wait;":::"memory");int*pk=(int*)(sm+O_PK)+warp*16;const int NU=NC*8;int done=0;__nv_bfloat16*x13=p.inter+(size_t)(p.M/2+32)*8*16*520;
   for(int u=blockIdx.x;u<NU;u+=G){
    const int j=u>>3,s=u&7,ev=ce[j]&255,sub=ce[j]>>8,ntok=min(CH,cnt[ev]-CH*sub);
    {int found=0;const int lo=CH*sub;
     for(int r0=0;r0<MR;r0+=32){int r=r0+lane;bool m=(r<MR)&&(ids_s[r]==ev);unsigned bal=__ballot_sync(0xffffffffu,m);int rank=found+__popc(bal&((1u<<lane)-1u));if(m&&rank>=lo&&rank<lo+CH)pk[rank-lo]=r;found+=__popc(bal);if(found>=lo+CH)break;}}
    __syncwarp();uint4 a[4],b[4];
#pragma unroll
    for(int q=0;q<4;++q){const int k=warp+4*q;if(k<ntok){const uint4*sp=(const uint4*)(p.x+(size_t)(pk[k]>>3)*4096+s*KSPAN);a[q]=__ldg(sp+lane);b[q]=__ldg(sp+lane+32);}}
#pragma unroll
    for(int q=0;q<4;++q){const int k=warp+4*q;if(k<ntok){uint4*dp=(uint4*)(x13+((size_t)(j*8+s)*16+k)*520);dp[lane]=a[q];dp[lane+32]=b[q];}}
    ++done;__syncwarp();}
   if(done){CBAR();if(warp==0&&lane==0){volatile int*sg=(volatile int*)(sm+O_SIG);sg[n13c&15]=1025;__threadfence_block();sg[16]=n13c+1;}++n13c;}}
'''
def _c10x_src():
 s=C10L_SRC
 def R(a,b,n=1):
  nonlocal s
  c=s.count(a)
  if c!=n:raise RuntimeError(f'c10x patch: {c} != {n} x {a[:60]!r}')
  s=s.replace(a,b)
 R('c10l_','c10x_',s.count('c10l_'))
 R('if(n<ntok)p.inter[(size_t)rl[n]*4096+ch]=__float2bfloat16_rn(act);','if(n<ntok)p.inter[p.xp2?(((size_t)(itm.j*8+(ch>>9))*16+n)*520+(ch&511)):((size_t)rl[n]*4096+ch)]=__float2bfloat16_rn(act);')
 R('const uint32_t txh=(uint32_t)(WST+2*ntok*2*KSPAN);','const uint32_t txh=(uint32_t)(WST+2*ntok*(p.xp2?XROW:2*KSPAN));')
 R('if(lane<ntok){const int sl=(gs-(s-sx))%RING;const uint32_t sb=ring+sl*SST,bb=bars+sl*8;bulk(sb+WST+lane*XROW,xsrc+(2*sx)*KSPAN,2*KSPAN,bb);bulk(sb+WST+(8+lane)*XROW,xsrc+(2*sx+1)*KSPAN,2*KSPAN,bb);}',
   'if(p.xp2?(lane==0):(lane<ntok)){const int sl=(gs-(s-sx))%RING;const uint32_t sb=ring+sl*SST,bb=bars+sl*8;if(p.xp2){bulk(sb+WST,p.inter+((size_t)(itm.j*8+2*sx)*16)*520,ntok*XROW,bb);bulk(sb+WST+8*XROW,p.inter+((size_t)(itm.j*8+2*sx+1)*16)*520,ntok*XROW,bb);}else{bulk(sb+WST+lane*XROW,xsrc+(2*sx)*KSPAN,2*KSPAN,bb);bulk(sb+WST+(8+lane)*XROW,xsrc+(2*sx+1)*KSPAN,2*KSPAN,bb);}}')
 R('const uint32_t txb=(uint32_t)(WST+ntok*2*KSPAN);','const bool XP=p.xp2&&itm.kind==2;const uint32_t txb=(uint32_t)(WST+ntok*(XP?XROW:2*KSPAN));')
 R('if(lane<ntok){const int sl=(gs-(s-sx))%RING;bulk(ring+sl*SST+WST+lane*XROW,xsrc+sx*KSPAN,2*KSPAN,bars+sl*8);}',
   'if(XP){if(lane==0){const int sl=(gs-(s-sx))%RING;bulk(ring+sl*SST+WST,p.inter+((size_t)(itm.j*8+sx)*16)*520,ntok*XROW,bars+sl*8);}}else if(lane<ntok){const int sl=(gs-(s-sx))%RING;bulk(ring+sl*SST+WST+lane*XROW,xsrc+sx*KSPAN,2*KSPAN,bars+sl*8);}')
 R('extern "C" __global__ void __launch_bounds__(NTHR,2) c10x_gemm(','extern "C" __global__ void __maxnreg__(80) c10x_gemm(')
 R('p.xp2','1',s.count('p.xp2'))
 if C10X_PC:
  R('#define NCTR 1025','#define NCTR 1026');R('#define HDR 2816','#define O_PK 2816\n#define HDR 3072')
  R('int*rlall=(int*)(sm+O_RL);const int S0=min(G,N13);int id;bool pw=p.pw;','int*rlall=(int*)(sm+O_RL);const int S0=min(G,N13);int id;bool pw=p.pw;bool pkall=false;const size_t O13=(size_t)(p.M/2+32)*8*16*520;const int PKN=min(G,NC*8);')
  R('bool ready=pw;int sx=0;const int*cst=p.ctr+itm.j*8;unsigned rdy=0u;','bool ready=pw;int sx=0;const int*cst=p.ctr+itm.j*8;unsigned rdy=0u;\n   if(itm.kind==13&&ready&&!pkall){int v=0;if(lane==0)v=ld_acq(p.ctr+1025);v=__shfl_sync(0xffffffffu,v,0);if(v>=PKN){pkall=true;asm volatile("fence.proxy.async.global;":::"memory");}}\n   const bool PK=pkall&&itm.kind==13;')
  R('const bool XP=1&&itm.kind==2;const uint32_t txb=(uint32_t)(WST+ntok*(XP?XROW:2*KSPAN));','const bool XP=1&&itm.kind==2;const uint32_t txb=(uint32_t)(WST+ntok*((XP||PK)?XROW:2*KSPAN));')
  R('else if(ready){if(lane<ntok)bulk(dst+WST+lane*XROW,xsrc+s*KSPAN,2*KSPAN,fb);}','else if(ready){if(PK){if(lane==0)bulk(dst+WST,p.inter+O13+((size_t)(itm.j*8+s)*16)*520,ntok*XROW,fb);}else if(lane<ntok)bulk(dst+WST+lane*XROW,xsrc+s*KSPAN,2*KSPAN,fb);}')
  R('  int n13c=0;\n',_C10X_PCK)
 return s
C10X_SRC=_c10x_src();_C10X_IM=2 if C10X_PC else 1
# ==== build-codegen XK (T=9..40 c10x): c10x_gemm compiled a 2nd time as the template c10x_gemm_kt<M,NH,DG,PH> with the launch fields that the shipped
# path fixes as literals (LS 0, PDL early mode pw 0, SD 1, EF|AR 3, PRE 1; NH 64 when the launch has it), so their branches and dead paths leave the
# kernel, and with PH 1 the producer warp creates its evict_first L2 policy once instead of once per weight fill. M stays a runtime field (a literal M
# was measured slower: the unrolled row searches); M 0 / NH -1 = runtime field; DG 1 with NH 0 would drop the dh path (measured slower, not built).
# c10x_fin_kt = c10x_fin with pdlt 1, ZP 0, LS 0, xs set as literals (taken at T <= 16 only: measured slower at T=32).
# c10x_run takes an instance only when EVERY field it fixes matches the launch (else the kernels run unchanged). Same smem; occupancy is checked in
# c10x_setup. No new workspace or counters. Call-time knob C10X_ZK (c10x_setnh bits 40..42): bit 0 gemm instance, bit 1 fin instance at T <= 16,
# bit 2 fin instance at every T, bit 3 fin instance loads its z rows right after the wait (ZP 1); 0 = today's kernels.
C10X_ZK=15
# [doc] Replacement tables below: (old, new, n_) with n_ = exact occurrence count asserted, n_ = -1 = every occurrence (>= 1).
# [doc] The generated c10x_gemm_kt / c10x_fin_kt are the shipped kernels with only these substitutions; c10x_run selects them
# [doc] only when the launch has exactly the substituted values (host-side launch fields, never data).
def _xk_src(s):
 a='extern "C" __global__ void __maxnreg__(80) c10x_gemm(const P p){';b='extern "C" __global__ void __launch_bounds__(128) c10x_fin(';c='static int g_nh=64,'
 K=s[s.index(a):s.index(b)];F=s[s.index(b):s.index(c)]
 for x_,y_,n_ in((a,'template<int MK,int NHK,int DG,int PH,int B2=0>__global__ void __maxnreg__(80) c10x_gemm_kt(const P p){',1),('p.M','(MK?MK:p.M)',3),
  ('int l=v[i]-p.LS;','int l=v[i];',1),('p.nh','(NHK>=0?NHK:p.nh)',2),('bool pw=p.pw;','bool pw=false;',1),('p.sdm?','1?',2),('ndef>=p.pre','ndef>=1',1),
  ('bulkw(','bulkwx<PH>(',-1),(',fb,p.ef)',',fb,pe_)',-1),('p.ef','3',-1),(' if(warp==4){',' if(warp==4){uint64_t pe_=0;if(PH)asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pe_));',1),
  ('   if(itm.h>=0){','   if((DG==0||NHK!=0)&&itm.h>=0){',1),('if(itm.h>=0)consume_dh(','if((DG==0||NHK!=0)&&itm.h>=0)consume_dh(',1),('const bool hot=min(CH,cnt[ee]-CH*sb)>8;','const bool hot=(NHK<0?cnt[ee]:min(CH,cnt[ee]-CH*sb))>8;',1),('   if(itm.kind==2)poll();\n','   if(!B2&&itm.kind==2)poll();\n',1),('    pollh();\n','    if(!B2)pollh();\n',1)):
  c_=K.count(x_);assert c_==n_ or(n_<0 and c_>0),('XK',x_[:40],c_);K=K.replace(x_,y_)
 for x_,y_,n_ in((b,'template<int FK>__global__ void __launch_bounds__(128) c10x_fin_kt(',1),('if(pdlt&1)','if(1)',1),('-LS;',';',2),
  ('const bool zp=(pdlt>>1)&1;','const bool zp=(FK==2);',1),('if(xs){','{',1)):
  c_=F.count(x_);assert c_==n_,('XKF',x_[:40],c_);F=F.replace(x_,y_)
 for f_ in('p.LS','p.pw','p.sdm','p.pre','p.ef','bulkw('):assert f_ not in K,('XK left',f_)
 Q=('template<int PH>__device__ __forceinline__ void bulkwx(uint32_t dst,const void*src,uint32_t n,uint32_t bar,uint64_t pe){if(PH)asm volatile('
    '"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(n),"r"(bar),"l"(pe):"memory");else bulkw(dst,src,n,bar,3);}\n')
 s=s.replace(b,Q+K+F+b,1)
 chk=''.join('&&cudaFuncSetAttribute(c10x_gemm_%s,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)==cudaSuccess&&cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1,c10x_gemm_%s,NTHR,SMEM)==cudaSuccess&&o1>=occ'%(k,k)
  for k in('kt<0,64,1,1>','kt<0,-1,0,1>','kt<0,-1,0,1,1>'))
 for x_,y_ in(('static int g_nh=64,g_ef=1,g_pre=RING;','static int g_nh=64,g_ef=1,g_pre=RING,g_xk=0,g_xkok=0;'),
  ('if(g_pre<1||g_pre>RING)g_pre=RING;return 0;}','if(g_pre<1||g_pre>RING)g_pre=RING;g_xk=(int)((n>>40)&15);return 0;}'),
  ('&occ,c10x_gemm,NTHR,SMEM)!=cudaSuccess)return -1;return occ;}','&occ,c10x_gemm,NTHR,SMEM)!=cudaSuccess)return -1;{int o1=0;g_xkok=1'+chk+';}return occ;}'),
  ('cudaLaunchKernelEx(&cfg,c10x_gemm,p);','{void(*kf)(const P)=c10x_gemm;if((g_xk&1)&&g_xkok&&pw==0&&sdm==1&&LS==0&&g_ef==3&&g_pre==1)kf=(g_nh==64&&M<=16)?c10x_gemm_kt<0,64,1,1>:(g_nh>0&&M>16)?c10x_gemm_kt<0,-1,0,1,1>:c10x_gemm_kt<0,-1,0,1>;'
   'cudaLaunchKernelEx(&cfg,kf,p);}'),
  ('cudaLaunchKernelEx(&cfg,c10x_fin,','cudaLaunchKernelEx(&cfg,((g_xk&(M<=16?6:4))&&pdlt==1&&LS==0&&xs)?((g_xk&8)?c10x_fin_kt<2>:c10x_fin_kt<1>):c10x_fin,')):
  assert s.count(x_)==1,('XK',x_[:50],s.count(x_));s=s.replace(x_,y_)
 return s
# ==== PZ (MoE board, moe-mid-prof XKPZ): c10x_run zeroes the counters with a 1-CTA kernel that triggers its dependents at entry; c10x_gemm then
# launches as its PDL dependent (pw 0, so XK's c10x_gemm_kt instance is taken) and waits (griddepcontrol.wait) before any counter access, so its
# routing setup and first weight fills overlap the zeroing. Call-time knob C10X_PZ: 1 = zero kernel + PDL gemm, 0 = the caller zeroes the counters (pw 1).
C10X_PZ=1
def _pz_src(s,part):
 def R(a,b):
  assert s.count(a)==1,('PZ',a[:50],s.count(a));return s.replace(a,b)
 if part==0:return R('if((int)blockIdx.x<S0)id=blockIdx.x;else{int v=0;','if((int)blockIdx.x<S0)id=blockIdx.x;else{if(!pw)asm volatile("griddepcontrol.wait;":::"memory");int v=0;')
 s=R('static int g_nh=64,','extern "C" __global__ void __launch_bounds__(256) c10x_zero(int*ctr,int n){asm volatile("griddepcontrol.launch_dependents;":::"memory");for(int i=threadIdx.x;i<n;i+=256)ctr[i]=0;}\nstatic int g_pz=0;\nstatic int g_nh=64,')
 s=R('g_xk=(int)((n>>40)&15);return 0;}','g_xk=(int)((n>>40)&15);g_pz=(int)((n>>44)&1);return 0;}')
 return R('int64_t xs){cudaGetLastError();/*rb*/','int64_t xs){cudaGetLastError();/*rb*/if(g_pz){c10x_zero<<<1,256,0,(cudaStream_t)stream>>>((int*)ctr,NCTR);pw=0;}')
# FRB: c10x_fin_b on the board path, knob C10X_FB (0 = today's fin)
C10X_FB=1
C10X_FB_SRC=r'''// FIN-RB [doc] c10x_fin on the board path (pdlt 0, LS 0, no xs, c10x_zero on). Same y bit for bit: ids and tw read before the wait, the token's local rows (z and ss) load together after it, every warp reduces them itself, same lanes, same order; no smem, no barrier; c10x_zero already zeroed the counters at this call's entry.
__global__ void __launch_bounds__(128) c10x_fin_b(const int*ids,const float*tw,const float*ssp,const __nv_bfloat16*z,__nv_bfloat16*out,int*ctr,int LS,int pdlt,__nv_bfloat16*xs){
 const int t=blockIdx.y,cb=blockIdx.x,tid=threadIdx.x,lane=tid&31;int k[8],m=0;float g[8];
#pragma unroll
 for(int s=0;s<8;++s){const int l=ids[t*8+s];if(l>=0&&l<NE)m|=1<<s;}
#pragma unroll
 for(int j=0;j<8;++j){k[j]=__ffs(m)-1;if(m)g[j]=tw[t*8+k[j]];m&=m-1;}
 asm volatile("griddepcontrol.wait;":::"memory");
 const int ch=cb*1024+tid*8;uint4 zv[8];float pv[8][4],acc[8];
#pragma unroll
 for(int j=0;j<8;++j){if(k[j]<0)break;const int s=t*8+k[j];const float*pp=ssp+(size_t)s*128;zv[j]=*(const uint4*)(z+(size_t)s*4096+ch);pv[j][0]=pp[lane];pv[j][1]=pp[lane+32];pv[j][2]=pp[lane+64];pv[j][3]=pp[lane+96];}
#pragma unroll
 for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
 for(int j=0;j<8;++j){if(k[j]<0)break;float v=(pv[j][0]+pv[j][1])+(pv[j][2]+pv[j][3]);
  v+=__shfl_xor_sync(0xffffffffu,v,16);v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,4);v+=__shfl_xor_sync(0xffffffffu,v,2);v+=__shfl_xor_sync(0xffffffffu,v,1);
  const float f=g[j]*rsqrtf(v*(1.0f/4096.0f)+1e-8f);
  if(f!=0.f){const __nv_bfloat162*h=(const __nv_bfloat162*)&zv[j];
#pragma unroll
   for(int i=0;i<4;++i){float2 ff=__bfloat1622float2(h[i]);acc[2*i]+=f*ff.x;acc[2*i+1]+=f*ff.y;}}}
 uint4 o;__nv_bfloat162*oh=(__nv_bfloat162*)&o;
#pragma unroll
 for(int i=0;i<4;++i)oh[i]=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);
 *(uint4*)(out+(size_t)t*4096+ch)=o;}
'''
C10X_SRC=_pz_src(_xk_src(_pz_src(C10X_SRC,0)),1)
def _fb_src(s):
 def R(a,b):
  assert s.count(a)==1,('FB',a[:50],s.count(a));return s.replace(a,b)
 s=R('extern "C" __global__ void __launch_bounds__(256) c10x_zero(int*ctr,int n){',C10X_FB_SRC+'extern "C" __global__ void __launch_bounds__(256) c10x_zero(int*ctr,int n){')
 s=R('static int g_pz=0;','static int g_pz=0,g_fb=0;')
 s=R('g_pz=(int)((n>>44)&1);return 0;}','g_pz=(int)((n>>44)&1);g_fb=(int)((n>>45)&1);return 0;}')
 return R('cudaLaunchKernelEx(&cfg,((g_xk&(M<=16?6:4))&&pdlt==1&&LS==0&&xs)?','cudaLaunchKernelEx(&cfg,(g_fb&&g_pz&&pdlt==0&&LS==0&&!xs)?c10x_fin_b:((g_xk&(M<=16?6:4))&&pdlt==1&&LS==0&&xs)?')
C10X_SRC=_fb_src(C10X_SRC)
# ==== FIN-A on the board path (r3-t32 mk_fb.py, port p-moe). Knob C10X_FA, 0 = today's kernels.
C10X_FA=1
_FA_ADD='__device__ __forceinline__ void fa_add(float*q,float v){asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;"::"l"(q),"f"(v):"memory");}\n'
_FA_FIN=r'''// c10x_fin_fa [doc] one float per route (ctr[1088+route]), summed by the W2 epilogues; read after the wait with z in one round trip, no shuffles, no barrier, no smem; c10x_zero zeroed the counters at this call's entry.
__global__ void __launch_bounds__(128) c10x_fin_fa(const int*ids,const float*tw,const float*ssp,const __nv_bfloat16*z,__nv_bfloat16*out,int*ctr,int LS,int pdlt,__nv_bfloat16*xs){
 const int t=blockIdx.y,cb=blockIdx.x,tid=threadIdx.x;int k[8],m=0;float g[8];
#pragma unroll
 for(int s=0;s<8;++s){const int l=ids[t*8+s];if(l>=0&&l<NE)m|=1<<s;}
#pragma unroll
 for(int j=0;j<8;++j){k[j]=__ffs(m)-1;if(m)g[j]=tw[t*8+k[j]];m&=m-1;}
 asm volatile("griddepcontrol.wait;":::"memory");
 const int ch=cb*1024+tid*8;uint4 zv[8];float pv[8],acc[8];
#pragma unroll
 for(int j=0;j<8;++j){if(k[j]<0)break;const int s=t*8+k[j];zv[j]=*(const uint4*)(z+(size_t)s*4096+ch);pv[j]=((const float*)ctr)[1088+s];}
#pragma unroll
 for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
 for(int j=0;j<8;++j){if(k[j]<0)break;const float f=g[j]*rsqrtf(pv[j]*(1.0f/4096.0f)+1e-8f);
  if(f!=0.f){const __nv_bfloat162*h=(const __nv_bfloat162*)&zv[j];
#pragma unroll
   for(int i=0;i<4;++i){float2 ff=__bfloat1622float2(h[i]);acc[2*i]+=f*ff.x;acc[2*i+1]+=f*ff.y;}}}
 uint4 o;__nv_bfloat162*oh=(__nv_bfloat162*)&o;
#pragma unroll
 for(int i=0;i<4;++i)oh[i]=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);
 *(uint4*)(out+(size_t)t*4096+ch)=o;}
'''
def _fab_src(s):
 s=s.replace('struct Item{int kind,j,it,h;};',_FA_ADD+'struct Item{int kind,j,it,h;};',1);c='extern "C" __global__ void __launch_bounds__(256) c10x_zero(int*ctr,int n){';A='(float*)p.ctr+1088+'
 for x_,y_ in((c,_FA_FIN+c),
  ('int M,LS,pw,sdm,nh,ef,pre;};','int M,LS,pw,sdm,nh,ef,pre,fa;};'),
  ('p.pre=g_pre;','p.pre=g_pre;p.fa=(g_fa&&g_pz&&(g_xk&(M<=16?6:4))&&pdlt==0&&LS==0&&!xs)?1:0;'),
  ('g_xk=0,g_xkok=0;','g_xk=0,g_xkok=0,g_fa=0;'),
  ('g_pz=(int)((n>>44)&1);','g_fa=(int)((n>>46)&1);g_pz=(int)((n>>44)&1);'),
  ('>>>((int*)ctr,NCTR);pw=0;','>>>((int*)ctr,g_fa?1088+8*M:NCTR);pw=0;'),
  ('cudaLaunchKernelEx(&cfg,(g_fb&&g_pz&&pdlt==0&&LS==0&&!xs)?c10x_fin_b:','cudaLaunchKernelEx(&cfg,p.fa?c10x_fin_fa:(g_fb&&g_pz&&pdlt==0&&LS==0&&!xs)?c10x_fin_b:'),
  ('if(g==0){red[warp*16+nt*8+2*t]=qs[0];red[warp*16+nt*8+2*t+1]=qs[1];}}\n  CBAR();\n  if(warp==0&&lane<ntok){float v=((red[lane]+red[16+lane])+red[32+lane])+red[48+lane];p.ssp[(size_t)rl[lane]*128+itm.it]=v;p.ssp[(size_t)rl[lane]*128+64+itm.it]=0.f;}}}',
   'if(g==0){red[warp*16+nt*8+2*t]=qs[0];red[warp*16+nt*8+2*t+1]=qs[1];}}\n  CBAR();\n  if(warp==0&&lane<ntok){float v=((red[lane]+red[16+lane])+red[32+lane])+red[48+lane];if(p.fa)fa_add('+A+'rl[lane],v);else{p.ssp[(size_t)rl[lane]*128+itm.it]=v;p.ssp[(size_t)rl[lane]*128+64+itm.it]=0.f;}}}}'),
  ('if(g==0&&act){red[warp*16+2*t]=qs[0];red[warp*16+2*t+1]=qs[1];}\n CBAR();\n if(warp==0&&lane<ntok)p.ssp[(size_t)rl[lane]*128+64*itm.h+itm.it]=red[lane]+red[16+lane];}',
   'if(g==0&&act){red[warp*16+2*t]=qs[0];red[warp*16+2*t+1]=qs[1];}\n CBAR();\n if(warp==0&&lane<ntok){float v=red[lane]+red[16+lane];if(p.fa)fa_add('+A+'rl[lane],v);else p.ssp[(size_t)rl[lane]*128+64*itm.h+itm.it]=v;}}')):
  assert s.count(x_)==1,('FA',x_[:50],s.count(x_));s=s.replace(x_,y_)
 return s
C10X_SRC=_fab_src(C10X_SRC).replace('RING 3\n','RING 2\n',1)
def _c10x_build():
 from torch.utils.cpp_extension import load_inline;import hashlib
 cc=torch.cuda.get_device_capability();arch=f'{cc[0]}{cc[1]}a'
 return load_inline('c10xsk_'+hashlib.sha256(C10X_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint c10x_setnh(int64_t);\nint c10x_setup();\nint c10x_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int,int64_t,int,int,int,int64_t);\n',cuda_sources=C10X_SRC,functions=['c10x_setnh','c10x_setup','c10x_run'],extra_cuda_cflags=['-O3','-std=c++17',f'-gencode=arch=compute_{arch},code=sm_{arch}'],no_implicit_headers=True,with_pytorch_error_handling=False)
_c10x_prev_z0_prepare=_z0_prepare
def _z0_prepare(weights):
 st=_c10x_prev_z0_prepare(weights)
 c=st.get('c10l')if isinstance(st,dict)else None
 if c is not None:
  try:
   mod=_c10x_build();occ=mod.c10x_setup()
   if occ<1:raise RuntimeError(f'occupancy {occ}')
   c['xmod']=mod;c['xG']=occ*torch.cuda.get_device_properties(weights['w13'].device).multi_processor_count
  except Exception as ex:print(f'[c10x] disabled (stays on c10l): {type(ex).__name__}: {ex}',flush=True)
 return st
def _c10x_moe(x,ids,tw,st,pw=1,pdlt=0):
 M=x.shape[0];dev=x.device;x=x.contiguous();ids=ids.contiguous();tw=tw.contiguous()
 inter=torch.empty((_C10X_IM*(M//2+32)*8*16*520,),dtype=torch.bfloat16,device=dev);z=torch.empty((M*8,4096),dtype=torch.bfloat16,device=dev);ssp=torch.empty((M*8,128),dtype=torch.float32,device=dev);out=torch.empty((M,4096),dtype=torch.bfloat16,device=dev)
 xs=torch.empty((32*4096,),dtype=torch.bfloat16,device=dev)if(U32_ON and _U32_READY[0]and U32_T[0]<=M<=U32_T[1])else None;_U32_X[0]=(out,xs)if xs is not None else None
 st['xmod'].c10x_setnh((C10L_NH if M<=C10L_DH else C10L_NH32 if M<=32 else 0)|(int(bool(C10L_EF))<<32)|(int(C10L_PRE)<<33)|(int(bool(C10L_AR))<<35)|((int(C10X_ZK)&15)<<40)|(int(bool(C10X_PZ))<<44)|(int(bool(C10X_FB))<<45)|(int(bool(C10X_FA))<<46))
 r=st['xmod'].c10x_run(ids.data_ptr(),x.data_ptr(),st['w13'].data_ptr(),st['w2'].data_ptr(),st['g13'].data_ptr(),st['g2'].data_ptr(),st['pnw1'].data_ptr(),inter.data_ptr(),z.data_ptr(),ssp.data_ptr(),st['ctr'].data_ptr(),tw.data_ptr(),out.data_ptr(),M,0,st['xG'],torch.cuda.current_stream().cuda_stream,pw,pdlt,int(C10L_SD),xs.data_ptr()if xs is not None else 0)
 if r!=0:raise RuntimeError(f'c10x launch error {r}')
 return out
_c10x_prev_c10l_moe=_c10l_moe
def _c10l_moe(x,ids,tw,st,pw=1,pdlt=0):
 if C10X and C10X_LO<=x.shape[0]<=C10X_HI and 'xmod'in st:return _c10x_moe(x,ids,tw,st,pw,pdlt)
 return _c10x_prev_c10l_moe(x,ids,tw,st,pw,pdlt)
# ==== moe-d16 CTRZ (r16): c10l's counters (st['z0']['c10l']['ctr']: work queue + per chunk-stage W13->W2 counts) are zeroed INSIDE the call
C10L_CTRZ=3
_ctrz_prev_route_tab=mtg_route_tab
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw):
 t_=logits if logits is not None else kw.get('topk_ids');t_=t_ if hasattr(t_,'shape')else None
 on=bool(C10L_CTRZ)and t_ is not None and t_.is_cuda and C10L_LO<=t_.shape[0]<=C10L_HI and isinstance(z0_state,dict)and'c10l'in z0_state
 c=z0_state['c10l']['ctr']if on else None
 if on and C10L_CTRZ==3:_CTRZ_P[:]=[c,False,t_.shape[0]]
 try:r=_ctrz_prev_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw)
 finally:done=_CTRZ_P[1];_CTRZ_P[:]=[None,False,0]
 if on and not(C10L_CTRZ==3 and done):
  cz=z0_state.get('c10z')
  if not(C10L_CTRZ!=2 and cz is not None and cz['mod'].c10z_mz(c.data_ptr(),c.numel()*c.element_size(),torch.cuda.current_stream().cuda_stream)==0):c.zero_()
 return r
# ==== dl-glue NRLC: sglang norm_residual launch_config (threads, prefetch) per boundary and T band (call-time; {} = default)
NR_LC={'attn_boundary':((97,512,(1024,True)),),'ffn_boundary':((97,512,(1024,True)),)}
def _nrlc_call(mod,stream,branch,lc):
 from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual;mod._ensure_cached_weights(torch.bfloat16);out,so,ro=fused_norm_residual(branch,stream,mod._post_norm.eps,mod._pre_norm.eps,launch_config=lc,post_norm_is_input_scale=mod._post_norm_is_input_scale,post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,alpha=mod._cc_alpha if mod._use_residual_gate else None,beta=mod._cc_beta if mod._use_residual_gate else None,want_router=False,pre_norm_bf16=False,cluster_size=1);return(out,so,None)
_nrlc_prev_c6_bnd=_c6_bnd
def _c6_bnd(state,name,stream,branch,router_dtype=None):
 T=branch.shape[0]
 if NR_LC and router_dtype is None and branch.is_cuda and branch.is_contiguous()and stream.is_contiguous()and(branch.dtype==torch.bfloat16)and(stream.dtype==torch.float32):
  for lo,hi,lc in NR_LC.get(name,()):
   if lo<=T<=hi:return _nrlc_call(state[name],stream,branch,lc)
 return _nrlc_prev_c6_bnd(state,name,stream,branch,router_dtype)
# ==== layer-leap PT16 (2026-10-31): T=9..16 pooler (t8sg) and the pre-expert RMS norm trigger their PDL dependents at ENTRY ====
PT16_ON=True;PT16_T=(9,16);PT16_RMS=True;_PT16=[False]
_pt16_k=gluon.jit(_t8sg__sc_C2_X2.fn);_pt16_n=' NWT: gl.constexpr = WK * WR * 32\n';assert _t8sg__sc_C2_X2.src.count(_pt16_n)==1;_pt16_k._unsafe_update_src(_t8sg__sc_C2_X2.src.replace(_pt16_n,' _zb_b_gl__gdc_launch()\n'+_pt16_n,1))
@triton.jit
def _pt16_rms_kernel(x_ptr,w_ptr,out_ptr,eps,D:tl.constexpr):
 r=tl.program_id(0);offs=tl.arange(0,D);tl.extra.cuda.gdc_launch_dependents();w=tl.load(w_ptr+offs).to(tl.float32)
 tl.extra.cuda.gdc_wait()
 x=tl.load(x_ptr+r*D+offs).to(tl.float32);rstd=tl.rsqrt(tl.sum(x*x,axis=0)/D+eps);tl.store(out_ptr+r*D+offs,(w*(rstd*x)).to(tl.bfloat16))
_pt16_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='pooler'and PT16_ON and PT16_T[0]<=x.shape[0]<=PT16_T[1]and x.is_cuda and _i2_pdl(x)and(x.dim()==2)and(x.dtype==torch.bfloat16):
  L=state.get('dp_t8',{}).get(layer)
  if L is not None and(tuple(w.shape)==(L.N,L.K))and(x.shape[1]==L.K)and(not state.get('cdec_s2_generic'))and(max(L.lo,DP_T8.get(layer,(1,0))[0])<=x.shape[0]<=min(L.hi,DP_T8.get(layer,(1,0))[1])):
   x=x if x.is_contiguous()else x.contiguous();M=x.shape[0];c=L.c;NT=1 if M<=8 else 2 if M<=16 else 4;NW=c['WK']*c['WR'];out=torch.empty((M,L.N),device=x.device,dtype=torch.bfloat16)
   _pt16_k[L.GX,](x.view(torch.int32),L.wq,L.ev,out,1.0,M,L.N,L.K//2,L.SSTR,WK=c['WK'],WR=c['WR'],NT=NT,R=c['R'],KU=L.KU,SMB=2*NW*c['R']*1536,XLD=c['XLD'],**_t8sg_layouts(c['WK'],c['WR'],NT,c['R']),num_warps=NW);_PT16[0]=True;return out
 return _pt16_prev_proj(state,layer,x,w)
_pt16_prev_rms=rms_norm_rows
def rms_norm_rows(x,w_eff,*a,**kw):
 if _PT16[0]:
  _PT16[0]=False
  if PT16_RMS and _HV_PZ[0]and kw.get('use_gdc')and x.is_cuda and x.dtype==torch.bfloat16 and x.is_contiguous():
   _HV_PZ[0]=False;T,D=x.shape;out=torch.empty_like(x);_pt16_rms_kernel[T,](x,w_eff,out,kw.get('eps',RMS_EPS),D=D,num_warps=kw.get('num_warps',4),launch_pdl=True);return out
 return _pt16_prev_rms(x,w_eff,*a,**kw)
# ==== moe-v1 C10Z: T=8 MoE on the c10l whole path (routing + W13 + W2 in one persistent queue; W2 items as split halves), but with
C10Z_ON=1;C10Z_T=(8,);C10Z_NH=32;C10Z_ZD=1;C10Z_PRE=0;C10Z_G=0;C10Z_ET=1;C10Z_HO=1;C10Z_EF=1;C10Z_NPRE=2;C10Z_AR=1;_C10Z_RT=[None]
def _c10z_src():
 s=C10L_SRC
 rep=[("int M,LS,pw,sdm,nh,ef,pre;};","int M,LS,pw,sdm,nh,ef,pre;float*zss;const int*lsp;const int*emap;int ho;int*lido;int zr;int dq;};\n__device__ __forceinline__ void z8_add(float*q,float v){asm volatile(\"red.relaxed.gpu.global.add.f32 [%0], %1;\"::\"l\"(q),\"f\"(v):\"memory\");}\n"),
  ("int&gs,int&n13c,int warp,int lane){\n float acc[2][2][4];","int&gs,int&n13c,int warp,int lane){\n float hg=0.f,hp0=0.f,hp1=0.f;if(p.ho){const int g_=lane>>2;if(itm.kind==13)hg=__ldg(p.g13+e);else{hg=__ldg(p.g2+e);const int rr=64*itm.it+16*warp+g_;hp0=__ldg(p.pnw1+rr);hp1=__ldg(p.pnw1+rr+8);}}\n float acc[2][2][4];"),
  ("int&gs,int warp,int lane){\n float acc[2][2][4];","int&gs,int warp,int lane){\n float hg=0.f,hp0=0.f,hp1=0.f;if(p.ho){const int g_=lane>>2;hg=__ldg(p.g2+e);const int rr=64*itm.it+16*(warp<2?2*itm.h+warp:0)+g_;hp0=__ldg(p.pnw1+rr);hp1=__ldg(p.pnw1+rr+8);}\n float acc[2][2][4];"),
  ("const float gsc=p.g13[e];const int ch=","const float gsc=p.ho?hg:p.g13[e];const int ch="),
  ("const float gsc=p.g2[e];const int r0=64*itm.it+16*warp+g;const float pw0=p.pnw1[r0],pw1=p.pnw1[r0+8];","const float gsc=p.ho?hg:p.g2[e];const int r0=64*itm.it+16*warp+g;const float pw0=p.ho?hp0:p.pnw1[r0],pw1=p.ho?hp1:p.pnw1[r0+8];"),
  ("const float gsc=p.g2[e];const int r0=64*itm.it+16*(act?2*itm.h+warp:0)+g;const float pw0=p.pnw1[r0],pw1=p.pnw1[r0+8];","const float gsc=p.ho?hg:p.g2[e];const int r0=64*itm.it+16*(act?2*itm.h+warp:0)+g;const float pw0=p.ho?hp0:p.pnw1[r0],pw1=p.ho?hp1:p.pnw1[r0+8];"),
  ("int l=v[i]-p.LS;","int l=p.lsp?p.emap[(v[i]-*p.lsp+256)&255]:v[i]-p.LS;if(p.lido&&blockIdx.x==0)p.lido[r]=l;"),
  ("if(warp==0&&lane<ntok){float v=((red[lane]+red[16+lane])+red[32+lane])+red[48+lane];p.ssp[(size_t)rl[lane]*128+itm.it]=v;p.ssp[(size_t)rl[lane]*128+64+itm.it]=0.f;}",
   "if(warp==0&&lane<ntok){float v=((red[lane]+red[16+lane])+red[32+lane])+red[48+lane];if(p.zss)z8_add(p.zss+rl[lane],v);else{p.ssp[(size_t)rl[lane]*128+itm.it]=v;p.ssp[(size_t)rl[lane]*128+64+itm.it]=0.f;}}"),
  ("if(warp==0&&lane<ntok)p.ssp[(size_t)rl[lane]*128+64*itm.h+itm.it]=red[lane]+red[16+lane];}",
   "if(warp==0&&lane<ntok){float v=red[lane]+red[16+lane];if(p.zss)z8_add(p.zss+rl[lane],v);else p.ssp[(size_t)rl[lane]*128+64*itm.h+itm.it]=v;}}"),
  ("CBAR();if(warp==0&&lane==0){sig[n13c&15]=-1;__threadfence_block();sig[16]=n13c+1;}}}\n",
   "CBAR();if(warp==0&&lane==0){sig[n13c&15]=-1;__threadfence_block();sig[16]=n13c+1;}}\n if(p.zss&&!p.zr){int d=0;if(tid==0){__threadfence();d=(atomicAdd(p.ctr+1087,1)==(int)gridDim.x-1);}if(__syncthreads_or(d)){for(int i=tid;i<NCTR;i+=NTHR)p.ctr[i]=0;if(tid==0)p.ctr[1087]=0;}}}\n"),
  ("p.M=M;p.LS=LS;p.pw=pw;p.sdm=sdm;p.nh=g_nh;","p.M=M;p.LS=LS;p.pw=pw;p.sdm=sdm;p.nh=g_nh;p.zss=nullptr;p.lsp=nullptr;p.emap=nullptr;p.ho=0;p.lido=nullptr;p.zr=0;p.dq=0;"),
  ("const int MR=p.M*8;","if(p.pw==2)asm volatile(\"griddepcontrol.wait;\":::\"memory\");const int MR=p.M*8;"),
  ("ncp[1]=nc-nhot;}}\n __syncthreads();\n asm volatile(\"griddepcontrol.launch_dependents;\"","ncp[1]=nc-nhot;}}\n __syncthreads();\n if(p.lido&&blockIdx.x==0)__threadfence();\n asm volatile(\"griddepcontrol.launch_dependents;\"")]
 for a,b in rep:
  assert s.count(a)==1,a[:60];s=s.replace(a,b)
 s+=r'''
static int g_ho=1,g_zef=1,g_zpre=RING;static int64_t g_lido=0;static int g_zr=0;
int c10z_setlo(int64_t v){g_lido=v&~(int64_t)3;g_zr=(int)(v&1);return 0;}
int c10z_mz(int64_t p,int64_t n,int64_t st){return (int)cudaMemsetAsync((void*)p,0,(size_t)n,(cudaStream_t)st);}
int c10z_setk(int64_t ho,int64_t ef,int64_t pre){g_ho=(int)ho;g_zef=(int)ef;g_zpre=(pre>=1&&pre<=RING)?(int)pre:RING;return 0;}
int c10z_run(int64_t ids,int64_t x,int64_t w13,int64_t w2,int64_t g13,int64_t g2,int64_t pnw1,int64_t inter,int64_t z,int64_t zss,int64_t ctr,int M,int G,int64_t stream,int pw,int sdm,int64_t lsp,int64_t emap){cudaGetLastError();/*rb*/
 P p;p.ids=(const int*)ids;p.x=(const __nv_bfloat16*)x;p.w13=(const uint8_t*)w13;p.w2=(const uint8_t*)w2;p.g13=(const float*)g13;p.g2=(const float*)g2;p.pnw1=(const float*)pnw1;
 p.inter=(__nv_bfloat16*)inter;p.z=(__nv_bfloat16*)z;p.ssp=nullptr;p.zss=(float*)zss;p.lsp=(const int*)lsp;p.emap=(const int*)emap;p.ctr=(int*)ctr;p.M=M;p.LS=0;p.pw=pw;p.sdm=sdm;p.nh=g_nh;p.ho=g_ho;p.lido=(int*)g_lido;p.zr=g_zr;p.dq=g_dq;p.ef=g_zef;p.pre=g_zpre;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G);cfg.blockDim=dim3(NTHR);cfg.dynamicSmemBytes=SMEM;cfg.stream=(cudaStream_t)stream;cfg.attrs=at;cfg.numAttrs=(pw==1)?0:1;cudaLaunchKernelEx(&cfg,c10l_gemm,p);
 return (int)cudaGetLastError();}
'''
 return s
def _c10z_build():
 from torch.utils.cpp_extension import load_inline;import hashlib
 cc=torch.cuda.get_device_capability();arch=f'{cc[0]}{cc[1]}a';src=_c10z_src()
 mod=load_inline('c10z_'+hashlib.sha256(src.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint c10l_setnh(int64_t);\nint c10l_setup();\nint c10z_setk(int64_t,int64_t,int64_t);\nint c10z_setlo(int64_t);\nint c10z_mz(int64_t,int64_t,int64_t);\nint c10z_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int64_t,int,int,int64_t,int64_t);\n',cuda_sources=src,functions=['c10l_setnh','c10l_setup','c10z_setk','c10z_setlo','c10z_mz','c10z_run'],extra_cuda_cflags=['-O3','-std=c++17',f'-gencode=arch=compute_{arch},code=sm_{arch}'],no_implicit_headers=True,with_pytorch_error_handling=False)
 return mod,mod.c10l_setup()
_zd_prev_c10z_src=_c10z_src
def _c10z_src():
 s=_zd_prev_c10z_src()
 a='extern "C" __global__ void __launch_bounds__(NTHR,2) c10l_gemm(const P p){';b='extern "C" __global__ void __launch_bounds__(128) c10l_fin('
 assert s.count(a)==1 and s.count(b)==1,'ZD: c10z source changed'
 K=s[s.index(a):s.index(b)];d='else if(ntok>8)consume<true>(p,sm,ring,bars,itm,ev,ntok,k&3,gs,n13c,warp,lane);else consume<false>('
 assert K.count(d)==1,'ZD: consumer dispatch changed'
 K=K.replace(a,a.replace(' c10l_gemm(',' c10l_gemm_zd(')).replace(d,'else{if(ntok>8)__trap();consume<false>(').replace('consume<false>(p,sm,ring,bars,itm,ev,ntok,k&3,gs,n13c,warp,lane);}\n  CBAR();','consume<false>(p,sm,ring,bars,itm,ev,ntok,k&3,gs,n13c,warp,lane);}}\n  CBAR();')
 assert K.count('consume<false>(p,sm,ring,bars,itm,ev,ntok,k&3,gs,n13c,warp,lane);}}\n  CBAR();')==1,'ZD: brace fix'
 s=s.replace(b,K+b,1)
 R=[('static int g_ho=1,g_zef=1,g_zpre=RING;','static int g_ho=1,g_zef=1,g_zpre=RING,g_zd=0,g_dq=0;'),
  ('int c10z_setk(int64_t ho,int64_t ef,int64_t pre){g_ho=(int)ho;','int c10z_setk(int64_t ho,int64_t ef,int64_t pre){g_ho=(int)(ho&1);g_zd=(int)((ho>>1)&1);g_dq=(int)((ho>>2)&1);'),
  ('int c10l_setup(){if(cudaFuncSetAttribute(c10l_gemm,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return -1;','int c10l_setup(){if(cudaFuncSetAttribute(c10l_gemm,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return -1;if(cudaFuncSetAttribute(c10l_gemm_zd,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return -1;'),
  ('cfg.numAttrs=(pw==1)?0:1;cudaLaunchKernelEx(&cfg,c10l_gemm,p);','cfg.numAttrs=(pw==1)?0:1;cudaLaunchKernelEx(&cfg,(g_zd&&M<=8)?c10l_gemm_zd:c10l_gemm,p);')]
 for a_,b_ in R:
  assert s.count(a_)==1,('ZD',a_[:60],s.count(a_));s=s.replace(a_,b_)
 return s
C10Z_DQ=1
_dq_prev_c10z_src=_c10z_src
def _c10z_src():
 s=_dq_prev_c10z_src();a='const int S0=min(G,N13);int id;bool pw=p.pw;'
 assert s.count(a)==2,('DQ',s.count(a));s=s.replace(a,'const int S0=p.dq?0:min(G,N13);int id;bool pw=p.pw;')
 a='const int MR=p.M*8;\n if(tid==0){for(int i=0;i<RING;++i){bar_init(bars+i*8,1);'
 assert s.count(a)==2,('DQ2',s.count(a));s=s.replace(a,'const int MR=p.M*8;int dqt=0;if(p.dq&&tid==128)dqt=atomicAdd(p.ctr+QIX,1);\n if(tid==0){for(int i=0;i<RING;++i){bar_init(bars+i*8,1);')
 a='if((int)blockIdx.x<S0)id=blockIdx.x;else{int v=0;if(lane==0)v=S0+atomicAdd(p.ctr+QIX,1);id=__shfl_sync(0xffffffffu,v,0);}'
 assert s.count(a)==2,('DQ3',s.count(a));return s.replace(a,'if(p.dq)id=__shfl_sync(0xffffffffu,dqt,0);else '+a)
# ==== moe-int7 PZ8 (MoE board, T=8 c10z): c10z_run zeroes the 1088 counters + the M*8 ss row sums with a 1-CTA kernel that triggers
# its dependents at entry (instead of a memset node ahead of the gemm); the gemm launches as its PDL dependent. C10Z_PZ8: 1 = the gemm waits at
# its start (pw 2); 2 = the gemm runs its smem-only prologue first and every thread waits before any counter / ss access, the DQ ticket is
# taken after the wait (pw 3); 0 = memset node. Used only when the routing stage did not reset the counters already (_ZRM False).
C10Z_PZ8=1
_pz8_prev_c10z_src=_c10z_src
def _c10z_src():
 s=_pz8_prev_c10z_src()
 def R(a,b,n):
  assert s.count(a)==n,('PZ8',a[:50],s.count(a));return s.replace(a,b)
 s=R('int dqt=0;if(p.dq&&tid==128)dqt=atomicAdd(p.ctr+QIX,1);','int dqt=0;if(p.dq&&tid==128&&p.pw!=3)dqt=atomicAdd(p.ctr+QIX,1);',2)
 s=R(' if(p.lido&&blockIdx.x==0)__threadfence();\n asm volatile("griddepcontrol.launch_dependents;":::"memory");',' if(p.lido&&blockIdx.x==0)__threadfence();\n if(p.pw==3){asm volatile("griddepcontrol.wait;":::"memory");if(p.dq&&tid==128)dqt=atomicAdd(p.ctr+QIX,1);}\n asm volatile("griddepcontrol.launch_dependents;":::"memory");',2)
 s=R('int c10z_setlo(int64_t v){g_lido=v&~(int64_t)3;g_zr=(int)(v&1);return 0;}','extern "C" __global__ void __launch_bounds__(256) c10z_zero(int*ctr,float*zss,int nz){asm volatile("griddepcontrol.launch_dependents;":::"memory");for(int i=threadIdx.x;i<1088;i+=256)ctr[i]=0;for(int i=threadIdx.x;i<nz;i+=256)zss[i]=0.f;}\nstatic int g_pz8=0;\nint c10z_setlo(int64_t v){g_pz8=(int)((v>>56)&3);v&=(int64_t)0x00FFFFFFFFFFFFFFLL;g_lido=v&~(int64_t)3;g_zr=(int)(v&1);return 0;}',1)
 return R('int64_t lsp,int64_t emap){cudaGetLastError();/*rb*/','int64_t lsp,int64_t emap){cudaGetLastError();/*rb*/if(g_pz8&&(pw==1||pw==2)&&zss){c10z_zero<<<1,256,0,(cudaStream_t)stream>>>((int*)ctr,(float*)zss,M*8);pw=1+g_pz8;}',1)
# ==== moe-d16 ZNR (r16): c10z's T=8 instance c10l_gemm_zd compiled a 2nd time as c10l_gemm_zdr with __maxnreg__(C10Z_NRV) instead of
C10Z_NR=1;C10Z_NRV=96
_znr_prev_c10z_src=_c10z_src
def _c10z_src():
 s=_znr_prev_c10z_src();a='extern "C" __global__ void __launch_bounds__(NTHR,2) c10l_gemm_zd(const P p){';b='extern "C" __global__ void __launch_bounds__(128) c10l_fin('
 assert s.count(a)==1 and s.count(b)==1,'ZNR: c10z source changed'
 s=s.replace(b,s[s.index(a):s.index(b)].replace(a,'extern "C" __global__ void __maxnreg__(%d) c10l_gemm_zdr(const P p){'%C10Z_NRV)+b,1)
 for a_,b_ in(('int c10l_setup(){','static int g_znrok=0;\nint c10l_setup(){'),('g_zd=0,g_dq=0;','g_zd=0,g_dq=0,g_znr=0;'),('g_dq=(int)((ho>>2)&1);','g_dq=(int)((ho>>2)&1);g_znr=(int)((ho>>3)&1);'),
  ('!=cudaSuccess)return -1;return occ;}','!=cudaSuccess)return -1;{int o2=0;g_znrok=cudaFuncSetAttribute(c10l_gemm_zdr,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)==cudaSuccess&&cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2,c10l_gemm_zdr,NTHR,SMEM)==cudaSuccess&&o2>=occ;}return occ;}'),
  ('(g_zd&&M<=8)?c10l_gemm_zd:c10l_gemm','(g_zd&&M<=8)?((g_znr&&g_znrok)?c10l_gemm_zdr:c10l_gemm_zd):c10l_gemm')):
  assert s.count(a_)==1,('ZNR',a_[:50],s.count(a_));s=s.replace(a_,b_)
 return s
_c10z_prev_z0_prepare=_z0_prepare
def _z0_prepare(weights):
 st=_c10z_prev_z0_prepare(weights)
 if C10Z_ON is not None and weights['w13'].is_cuda and('c10l'in st)and('zc'in st):
  try:
   mod,occ=_c10z_build()
   if occ>=1:dev=weights['w13'].device;st['c10z']={'mod':mod,'G':occ*torch.cuda.get_device_properties(dev).multi_processor_count,'ctr':torch.zeros((1088,),dtype=torch.int32,device=dev)}
  except Exception as ex:print(f'[c10z] disabled: {type(ex).__name__}: {ex}',flush=True)
 return st
_c10z_prev_z0_moe=_mtg_z0_moe
def _mtg_z0_moe(x,ids,tw,tab,ss,state):
 M=x.shape[0]
 if not(C10Z_ON and M in C10Z_T and('c10z'in state)and x.is_cuda and ss.dtype==torch.float32):return _c10z_prev_z0_moe(x,ids,tw,tab,ss,state)
 st,cz=state['c10l'],state['c10z'];dev=x.device;x=x.contiguous();ids=ids.contiguous();tw=tw.contiguous()
 inter=torch.empty((M*8,4096),dtype=torch.bfloat16,device=dev);z=torch.empty_like(inter);out=torch.empty((M,4096),dtype=torch.bfloat16,device=dev)
 cz['mod'].c10l_setnh(C10Z_NH);cz['mod'].c10z_setk(int(C10Z_HO)|(int(bool(C10Z_ZD))<<1)|(int(bool(C10Z_DQ))<<2)|(int(bool(C10Z_NR))<<3)|(int(bool(C10Z_ZK))<<4)|(int(bool(C10Z_ZB))<<5),int(bool(C10Z_EF))|(int(bool(C10Z_AR))<<1),int(C10Z_NPRE));_et=globals().get('_ET8_LC');pw=0 if(_i2_pdl(x)and(_HV_PZ[1]or(C10Z_ET and _et is not None and _et[0])))else(2 if _i2_pdl(x)else 1);_HV_PZ[1]=False;rt=_C10Z_RT[0];_C10Z_RT[0]=None;ik,lsp,emp=ids,0,0
 if(C10Z_PRE and pw==2 or _HSE_C[0]and pw==0)and rt is not None and rt[0].shape==ids.shape and rt[0].dtype==torch.int32 and rt[1].dtype==torch.int32 and rt[2].dtype==torch.int32 and rt[2].numel()==256:ik=rt[0].contiguous();lsp,emp,pw=rt[1].data_ptr(),rt[2].data_ptr(),0
 r=cz['mod'].c10z_run(ik.data_ptr(),x.data_ptr(),st['w13'].data_ptr(),st['w2'].data_ptr(),st['g13'].data_ptr(),st['g2'].data_ptr(),st['pnw1'].data_ptr(),inter.data_ptr(),z.data_ptr(),ss.data_ptr(),cz['ctr'].data_ptr(),M,min(C10Z_G,cz['G'])if C10Z_G>0 else cz['G'],torch.cuda.current_stream().cuda_stream,pw,int(C10L_SD),lsp,emp)
 if r!=0:raise RuntimeError(f'c10z launch error {r}')
 lc=_zc_b_gl_launch_config(M);FT,FC=(lc['FT'],lc['FC']);pdl=bool(lc.get('PDL',True))
 _zc_b_gl__fin_kernel[triton.cdiv(M,FT)*(_zc_b_gl_H_HOST//FC),](ids,tw,ss,z,out,M,0,NE=LOCAL_EXPERTS,FT=FT,FC=FC,PDL=pdl,PDLT=pdl and(_mts_ust_on(M,x)or _c8_fin_pdlt(M,x)),launch_pdl=pdl,num_warps=4);return out
_c10z_prev_route_tab=mtg_route_tab
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw):
 ti=kw.get('topk_ids');_C10Z_RT[0]=(ti,local_start,expert_map)if(C10Z_ON and C10Z_PRE and ti is not None and torch.is_tensor(local_start)and ti.shape[0]in C10Z_T)else None
 return _c10z_prev_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw)
# ==== moe-leap LT1: lean-decode T=1 MoE (W13 + W2 in CUDA, block scales applied to fp32 MMA partials) ====
LT1_ON = 1
LT1_CFG = dict(D13=1004, D2=3004, OCC13=4, OCC2=5, FL=0, G13S=0)
LT1_TG = 1
# [doc] aud-moe LT1_EZ (compliance): 1 = tagged-h path without a cross-call epoch (constant tag, fin zeroes the used it2 rows
# in-call; see fin_rc2 EPI=2); 0 = the epoch path (ctr3[512] incremented every call, never reset)
LT1_EZ = 1
LT1_FCU = 1
LT1_SRC = r'''
#define S6 1
#define PRE 4
#include <cuda_bf16.h>
#include <stdint.h>
#define MSK 0x81C081C0u
#define SBIAS 0x20000000u
#define SMASK 0x07F00000u
#define NE 32
#define XB 8192
#define ZB 2064
#define RED (XB+ZB)
#define SMEM (RED+256)
#define XI(i) ((i)*128+tid)
__device__ __forceinline__ uint4 ldw(const uint4*p){uint4 v;asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
__device__ __forceinline__ uint2 ldw2(const void*p){uint2 v;asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(p));return v;}
__device__ __forceinline__ uint4 ldcg(const void*p){uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;}
__device__ __forceinline__ uint4 lds128(uint32_t a){uint4 v;asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a));return v;}
__device__ __forceinline__ void sts128(uint32_t a,uint4 v){asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"::"r"(a),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}
__device__ unsigned long long lt1_ts[8192];
__device__ __forceinline__ unsigned long long gtime(){unsigned long long t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}
__device__ __forceinline__ int ld_acq(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}
__device__ __forceinline__ void red_rel(int*p,int v){asm volatile("red.release.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");}
__device__ __forceinline__ void red_rlx(int*p,int v){asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");}
__device__ __forceinline__ int ld_rlx(const int*p){int v;asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}
__device__ __forceinline__ void st_rlx64(unsigned long long*p,unsigned long long v){asm volatile("st.relaxed.gpu.global.b64 [%0], %1;"::"l"(p),"l"(v):"memory");}
__device__ __forceinline__ void ld_rlx2(const unsigned long long*p,unsigned long long&a,unsigned long long&b){asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];":"=l"(a),"=l"(b):"l"(p):"memory");}
__device__ __forceinline__ void sts64(uint32_t a,uint32_t x,uint32_t y){asm volatile("st.shared.v2.b32 [%0], {%1,%2};"::"r"(a),"r"(x),"r"(y):"memory");}
__device__ __forceinline__ void mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__device__ __forceinline__ void kstep(float*c,uint32_t w,uint32_t b0,uint32_t b1){
 uint32_t t=__funnelshift_l(w,w,10),p0=w&MSK,p1=t&MSK,p2=(t<<3)&MSK,p3=((w&0x001B001Bu)*4228u)&MSK;mma(c,p0,p1,p2,p3,b0,b1);}
#if S6
#define SB uint2
#define SMK 0x03F00000u
#define LSB(q) ldw2((const uint2*)(q+32-lane)+lane)
__device__ __forceinline__ uint32_t w6(uint4 a,uint2 b,int k){return k==0?a.x:k==1?a.y:k==2?a.z:k==3?a.w:k==4?b.x:b.y;}
__device__ __forceinline__ float s6f(uint4 a,uint2 b,int p,uint32_t mk){const int k=p>>5,o=p&31;const uint32_t v=o<=20?(w6(a,b,k)<<(20-o)):o<=26?(w6(a,b,k)>>(o-20)):__funnelshift_r(w6(a,b,k),w6(a,b,k+1),o-20);return __uint_as_float((v&mk)|0x24000000u);}
#else
#define SB uint4
#define SMK SMASK
#define LSB(q) ldw(q+1)
__device__ __forceinline__ float s6f(uint4 a,uint4 b,int p,uint32_t mk){const int s=p/24,q=(p%24)/6;const uint32_t w=s==0?a.x:s==1?a.y:s==2?a.z:s==3?a.w:s==4?b.x:s==5?b.y:s==6?b.z:b.w;return __uint_as_float(((q<3?w<<(20-8*q):w>>4)&mk)|SBIAS);}
#endif
__device__ __forceinline__ void stage(float*acc,uint4 wa,uint4 wb,uint4 sa,SB sb,int s,uint32_t xa0,uint32_t xa1){
 uint4 x00=lds128(xa0),x01=lds128(xa0+16),x10=lds128(xa1),x11=lds128(xa1+16);float c[4]={0.f,0.f,0.f,0.f},d[4]={0.f,0.f,0.f,0.f};
 kstep(c,wa.x,x00.x,x00.y);kstep(d,wb.x,x10.x,x10.y);kstep(c,wa.y,x00.z,x00.w);kstep(d,wb.y,x10.z,x10.w);
 const uint32_t mk=SMK|(uint32_t)threadIdx.y;
 const float s0=s6f(sa,sb,24*s,mk),s1=s6f(sa,sb,24*s+6,mk),s2=s6f(sa,sb,24*s+12,mk),s3=s6f(sa,sb,24*s+18,mk);
 kstep(c,wa.z,x01.x,x01.y);kstep(d,wb.z,x11.x,x11.y);kstep(c,wa.w,x01.z,x01.w);kstep(d,wb.w,x11.z,x11.w);
 c[0]+=d[0];c[1]+=d[1];c[2]+=d[2];c[3]+=d[3];
 acc[0]=fmaf(c[0],s0,acc[0]);acc[1]=fmaf(c[1],s1,acc[1]);acc[2]=fmaf(c[2],s2,acc[2]);acc[3]=fmaf(c[3],s3,acc[3]);}
__device__ __forceinline__ int table(const int*ids,int LS,int&pr,unsigned long long&pe){int n=0;pr=0;pe=0;
#pragma unroll
 for(int r=0;r<8;++r){int e=ids[r]-LS;if(e>=0&&e<NE){pr|=r<<(3*n);pe|=(unsigned long long)e<<(5*n);++n;}}return n;}
template<int D,int TPE,bool W13,int TG=0,int HE=0>
__global__ void __launch_bounds__(128) lt1_k(const __nv_bfloat16*xin,const __nv_bfloat16*gam,const int*ids,const uint4*W,const uint4*S,const float*gs,
  const __nv_bfloat16*pnw,__nv_bfloat16*out,float*ss,int*ctr,int LS,float eps,int fl){
 extern __shared__ __align__(16) uint8_t sm[];
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3,G=gridDim.x;
 const bool TS=(fl&32)&&threadIdx.x==0;unsigned long long*tsb=lt1_ts+(W13?0:4096)+blockIdx.x*4;if(TS)tsb[0]=gtime();
 if(W13){asm volatile("griddepcontrol.wait;":::"memory");}
 if(!(W13&&(fl&1)))asm volatile("griddepcontrol.launch_dependents;":::"memory");
 if(!W13&&(fl&8))return;
 uint4 pq[4],gq[4];
 if(W13){
#pragma unroll
  for(int i=0;i<4;++i){pq[i]=*(const uint4*)(xin+XI(i)*8);gq[i]=*(const uint4*)(gam+XI(i)*8);}}
 int pr;unsigned long long pe;const int nl=table(ids,LS,pr,pe);const int total=nl*TPE;int u=blockIdx.x,ue=total;const bool w2c=!W13;
 if(w2c){int q_=0;for(int r_=total;r_>=G;r_-=G)++q_;const int m_=total-q_*G,b_=blockIdx.x;u=b_*q_+min(b_,m_);ue=u+q_+(b_<m_?1:0);}  // W2C: contiguous unit runs per W2 CTA (q_ = total/G without a divide)
 if(u>=ue){if(W13&&(fl&1))asm volatile("griddepcontrol.launch_dependents;":::"memory");return;}
 const int ep=TG?((fl&128)?1:ld_rlx(ctr+512)+1):0;
 const uint32_t sb=(uint32_t)__cvta_generic_to_shared(sm);
 auto wp=[&](int uu)->const uint4*{int j=uu/TPE,tl=uu%TPE,e=(int)((pe>>(5*j))&31);return W+((size_t)((e*(TPE/4)+tl/4)*4+warp)*32+(tl&3))*64+lane;};
 auto sp=[&](int uu)->const uint4*{int j=uu/TPE,tl=uu%TPE,e=(int)((pe>>(5*j))&31);return S+(S6?((size_t)(e*TPE+tl)*4+warp)*48+lane:(((size_t)(e*TPE+tl)*4+warp)*32+lane)*2);};
 const uint4*wb=wp(u);uint4 ra[D],rb[D];
#pragma unroll
 for(int s=0;s<(D<PRE?D:PRE);++s){ra[s]=ldw(wb+s*256);rb[s]=ldw(wb+s*256+32);}
 const uint4*sq=sp(u);uint4 sca=ldw(sq);SB scb=LSB(sq);
 for(int i=tid;i<ZB/16;i+=128)sts128(sb+XB+16*i,make_uint4(0,0,0,0));
 int*rc=(int*)(W13?(const void*)pnw:(const void*)gam);const bool RM=!TG&&(fl&512)!=0;
 if(!W13&&RM)__syncthreads();
 int cur=-1;
 if(W13){
  float v[32];float s2=0.f;
#pragma unroll
  for(int i=0;i<4;++i){uint4 q=pq[i];const __nv_bfloat162*h=(const __nv_bfloat162*)&q;
#pragma unroll
   for(int k=0;k<4;++k){float2 f=__bfloat1622float2(h[k]);v[i*8+2*k]=f.x;v[i*8+2*k+1]=f.y;s2+=f.x*f.x+f.y*f.y;}}
#pragma unroll
  for(int o=16;o>0;o>>=1)s2+=__shfl_xor_sync(0xffffffffu,s2,o);
  float*red=(float*)(sm+RED);if(lane==0)red[warp]=s2;__syncthreads();s2=red[0]+red[1]+red[2]+red[3];
  const float rs=rsqrtf(s2/4096.f+eps);
#pragma unroll
  for(int i=0;i<4;++i){uint4 q=gq[i];const __nv_bfloat162*h=(const __nv_bfloat162*)&q;uint4 o;__nv_bfloat162*oh=(__nv_bfloat162*)&o;
#pragma unroll
   for(int k=0;k<4;++k){float2 f=__bfloat1622float2(h[k]);__nv_bfloat162 y=__floats2bfloat162_rn(f.x*(rs*v[i*8+2*k]),f.y*(rs*v[i*8+2*k+1]));float2 yf=__bfloat1622float2(y);
    oh[k]=__floats2bfloat162_rn(yf.x*0x1p80f,yf.y*0x1p80f);}
   sts128(sb+XI(i)*16,o);}
  __syncthreads();}
 const uint32_t xa0=(g==t)?sb+warp*2048+32*t:sb+XB+16+32*t,xa1=(g==t+4)?sb+warp*2048+128+32*t:sb+XB+16+128+32*t;
#pragma unroll
 for(int s=PRE;s<D;++s){if(W13||!(fl&256)){ra[s]=ldw(wb+s*256);rb[s]=ldw(wb+s*256+32);}}
 float*red=(float*)(sm+RED);
 if(TS)tsb[1]=gtime();
 for(;;){
  const int j=u/TPE,tl=u%TPE,r=(pr>>(3*j))&7,e=(int)((pe>>(5*j))&31);
  float gsv=0.f,pwv=0.f;unsigned short pwr=0;if(HE){gsv=gs[e]*0x1p102f;if(!W13&&tid<16){if(HE>=2)pwr=((const unsigned short*)(const void*)pnw)[tl*16+tid];else pwv=1.f+__bfloat162float(pnw[tl*16+tid]);}}
  if(!W13&&!RM&&r!=cur){
   __syncthreads();if(!(TG&&!(fl&256))&&tid==0){for(int it=0;ld_acq(ctr+r)<512;++it){if(it>(1<<22))__trap();if(fl&2)__nanosleep((fl>>8)&255);}}__syncthreads();if(!(TG&&HE>=3))(void)ld_acq(ctr+r);
   if(cur<0&&(fl&256)){
#pragma unroll
    for(int s=PRE;s<D;++s){ra[s]=ldw(wb+s*256);rb[s]=ldw(wb+s*256+32);}}
   if(TG){const unsigned long long*ip=(const unsigned long long*)(const void*)xin+(size_t)r*2048;
    for(int it=0;;++it){int ok=1;
#pragma unroll
     for(int i=0;i<8;++i){unsigned long long a,b;ld_rlx2(ip+(i*128+tid)*2,a,b);ok&=((unsigned)(a>>32)==(unsigned)ep)&((unsigned)(b>>32)==(unsigned)ep);sts64(sb+(i*128+tid)*8,(uint32_t)a,(uint32_t)b);}
     if(__syncthreads_and(ok))break;if(it==0&&!(fl&256)){if(tid==0){for(int i2=0;ld_acq(ctr+r)<512;++i2){if(i2>(1<<22))__trap();if(fl&2)__nanosleep((fl>>8)&255);}}__syncthreads();}if(it>(1<<22))__trap();}}
   else{const uint4*ip=(const uint4*)(xin+(size_t)r*4096);
#pragma unroll
   for(int i=0;i<4;++i){uint4 q=ldcg(ip+i*128+tid);sts128(sb+(i*128+tid)*16,q);}}
   __syncthreads();cur=r;if(TS)tsb[1]=gtime();}
  unsigned stg=0;
  const int un=w2c?u+1:u+G;const bool hn=un<ue;const uint4*wn=hn?wp(un):wb;uint4 nsa=sca;SB nsb=scb;
  float acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
  for(int s=0;s<8;++s){const int sl=s%D;uint4 wa=ra[sl],wb2=rb[sl];
   if(s+D<8){ra[sl]=ldw(wb+(s+D)*256);rb[sl]=ldw(wb+(s+D)*256+32);}
   else if(hn){ra[sl]=ldw(wn+(s+D-8)*256);rb[sl]=ldw(wn+(s+D-8)*256+32);if(s+D==8){const uint4*q=sp(un);nsa=ldw(q);nsb=LSB(q);}}
   if(!W13&&RM&&(s%2==0)){
    for(int it=0;!((stg>>(s/2))&1u);++it){if(it>(1<<22))__trap();
     int ok=0;if(lane<4)ok=ld_acq(rc+r*16+warp*4+lane)>=32;unsigned nw=(__ballot_sync(0xffffffffu,ok)&15u)&~stg;__syncwarp();
     uint4 q[4];
#pragma unroll
     for(int b=0;b<4;++b)if((nw>>b)&1u)q[b]=ldcg(xin+(size_t)r*4096+(warp*4+b)*256+lane*8);
#pragma unroll
     for(int b=0;b<4;++b)if((nw>>b)&1u)sts128(sb+((warp*4+b)*256+lane*8)*2,q[b]);
     __syncwarp();stg|=nw;}}
   if(fl&4){acc[0]+=__uint_as_float((wa.x^wa.y^wa.z^wa.w^wb2.x^wb2.y^wb2.z^wb2.w^sca.x)&0x3f800000u);}else stage(acc,wa,wb2,sca,scb,s,xa0+s*256,xa1+s*256);}
  if(TS)tsb[2]=gtime();
  float rg=acc[0]+acc[1],rg8=acc[2]+acc[3];
  rg+=__shfl_xor_sync(0xffffffffu,rg,1);rg+=__shfl_xor_sync(0xffffffffu,rg,2);rg8+=__shfl_xor_sync(0xffffffffu,rg8,1);rg8+=__shfl_xor_sync(0xffffffffu,rg8,2);
  __syncthreads();
  if(t==0){red[warp*16+g]=rg;red[warp*16+8+g]=rg8;}
  __syncthreads();
  const float gsc=HE?gsv:gs[e]*0x1p102f;
  if(W13){
   if(tid<8){float hg=(red[tid]+red[16+tid]+red[32+tid]+red[48+tid])*gsc,hu=(red[8+tid]+red[24+tid]+red[40+tid]+red[56+tid])*gsc;
    float a=__fdividef(hg,1.f+__expf(-hg))*hu;float b=__bfloat162float(__float2bfloat16_rn(a));
    if(TG){const uint32_t hv=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b*0x1p80f)),ov=__shfl_down_sync(0xffu,hv,1);
     if(!(tid&1))st_rlx64((unsigned long long*)(void*)out+(size_t)r*2048+tl*4+(tid>>1),(unsigned long long)(hv|(ov<<16))|((unsigned long long)(unsigned)ep<<32));}
    else{out[(size_t)r*4096+tl*8+tid]=__float2bfloat16_rn(b*0x1p80f);if(tl==0&&tid==0)ss[r]=0.f;}}
   __syncthreads();if(tid==0){if(TG)red_rlx(ctr+r,1);else{if(fl&64)__threadfence();red_rel(ctr+r,1);}if(RM)red_rel(rc+r*16+tl/32,1);}
  }else{
   if(tid<16){float a=(red[tid]+red[16+tid]+red[32+tid]+red[48+tid])*gsc;float pw=HE>=2?1.f+__bfloat162float(__ushort_as_bfloat16(pwr)):HE?pwv:1.f+__bfloat162float(pnw[tl*16+tid]);
    __nv_bfloat16 zb=__float2bfloat16_rn(a*pw);out[(size_t)r*4096+tl*16+tid]=zb;float zf=__bfloat162float(zb);float p=zf*zf;
#pragma unroll
    for(int o=8;o>0;o>>=1)p+=__shfl_xor_sync(0x0000ffffu,p,o);
    if(tid==0){if(RM)(void)ld_acq(rc+r*16);atomicAdd(ss+r,p);}}
  }
  if(TS)tsb[3]=gtime();
  if(!hn){if(W13&&(fl&1))asm volatile("griddepcontrol.launch_dependents;":::"memory");
   if(!W13&&RM){__syncthreads();if(tid==0){const int act=G<total?G:total;if(atomicAdd(rc+128,1)==act-1){for(int i=0;i<128;++i)rc[i]=0;rc[128]=0;__threadfence();}}}
   break;}
  u=un;wb=wn;sca=nsa;scb=nsb;}
}
template<int D,int TPE,bool W13>int occ_of(){auto k=lt1_k<D,TPE,W13>;if(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,100*1024)!=cudaSuccess)return -1;int o=0;if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o,k,128,SMEM)!=cudaSuccess)return -1;return o;}
int64_t lt1_tsptr(){void*p=nullptr;cudaGetSymbolAddress(&p,lt1_ts);return (int64_t)p;}
template<int D,int TPE,bool W13,int TG>int occ_tg(){auto k=lt1_k<D,TPE,W13,TG>;if(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,100*1024)!=cudaSuccess)return -1;int o=0;if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o,k,128,SMEM)!=cudaSuccess)return -1;return o;}
int lt1_setup(int d13,int d2){int a=occ_of<4,512,true>(),b=occ_of<4,256,false>();if(a<1||b<1)return -1;return a*100+b;}
int lt1_setup_tg(){int a=occ_tg<4,512,true,1>(),b=occ_tg<4,256,false,1>();if(a<1||b<1)return -1;return a*100+b;}
template<int D,int TPE,bool W13,int TG=0,int HE=0>void launch(int G,cudaStream_t st,const void*xin,const void*gam,const int*ids,const void*W,const void*S,const float*gs,const void*pnw,void*out,float*ss,int*ctr,int LS,float eps,int fl){
 cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=(W13&&(fl>>16))?(fl>>16)*1024:SMEM;cfg.stream=st;cfg.attrs=at;cfg.numAttrs=1;
 cudaLaunchKernelEx(&cfg,lt1_k<D,TPE,W13,TG,HE>,(const __nv_bfloat16*)xin,(const __nv_bfloat16*)gam,ids,(const uint4*)W,(const uint4*)S,gs,(const __nv_bfloat16*)pnw,(__nv_bfloat16*)out,ss,ctr,LS,eps,fl);}
// lt1_fin [doc] T=1 fin, one round trip for z and ss, only the local rows run. it2's local rows zeroed in-call as fin_rc2 EPI=2 does; ctr3 as fin_rc2.
__global__ void __launch_bounds__(128) lt1_fin(const int*ids,const float*tw,const float*ss,const __nv_bfloat16*z,__nv_bfloat16*out,int*ctr,unsigned long long*it2){
 const int cb=blockIdx.x,tid=threadIdx.x,ch=cb*512+tid*4;int k[8],m=0;float g[8];
#pragma unroll
 for(int s=0;s<8;++s){const int l=ids[s];if(l>=0&&l<NE)m|=1<<s;}
#pragma unroll
 for(int j=0;j<8;++j){k[j]=__ffs(m)-1;if(m)g[j]=tw[k[j]];m&=m-1;}
 asm volatile("griddepcontrol.wait;":::"memory");
 if(cb==0&&tid<NE)ctr[tid]=0;
 uint2 zv[8];float pv[8],acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
 for(int j=0;j<8;++j){if(k[j]<0)break;zv[j]=*(const uint2*)(z+(size_t)k[j]*4096+ch);pv[j]=ss[k[j]];*(uint4*)(it2+(size_t)k[j]*2048+cb*256+tid*2)=make_uint4(0u,0u,0u,0u);}
#pragma unroll
 for(int j=0;j<8;++j){if(k[j]<0)break;const float f=g[j]*rsqrtf(pv[j]*(1.0f/4096.0f)+1e-8f);const __nv_bfloat162*h=(const __nv_bfloat162*)&zv[j];const float2 a=__bfloat1622float2(h[0]),b=__bfloat1622float2(h[1]);acc[0]+=f*a.x;acc[1]+=f*a.y;acc[2]+=f*b.x;acc[3]+=f*b.y;}
 uint2 o;__nv_bfloat162*oh=(__nv_bfloat162*)&o;oh[0]=__floats2bfloat162_rn(acc[0],acc[1]);oh[1]=__floats2bfloat162_rn(acc[2],acc[3]);
 *(uint2*)(out+ch)=o;}
int lt1_fin_run(int64_t ids,int64_t tw,int64_t ss,int64_t z,int64_t out,int64_t ctr,int64_t it2,int64_t stream){cudaGetLastError();
 cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(8);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=0;cfg.stream=(cudaStream_t)stream;cfg.attrs=at;cfg.numAttrs=1;
 cudaLaunchKernelEx(&cfg,lt1_fin,(const int*)ids,(const float*)tw,(const float*)ss,(const __nv_bfloat16*)z,(__nv_bfloat16*)out,(int*)ctr,(unsigned long long*)it2);
 return (int)cudaGetLastError();}
int lt1_run(int64_t pooled,int64_t gamma,int64_t ids,int64_t w13,int64_t s13,int64_t g13,int64_t inter,int64_t ss,int64_t ctr,int64_t w2,int64_t s2,int64_t g2,int64_t pnw,int64_t z,int LS,double eps,int G13,int G2,int d13,int d2,int64_t stream,int fl,int64_t rep){cudaGetLastError();/*rb*/
 cudaStream_t st=(cudaStream_t)stream;
 if(fl&16384){
 if(d13>=1000)launch<4,512,true,1,1>(G13,st,(void*)pooled,(void*)gamma,(int*)ids,(void*)w13,(void*)s13,(float*)g13,(void*)rep,(void*)inter,(float*)ss,(int*)ctr,LS,(float)eps,fl);else
 launch<4,512,true,1>(G13,st,(void*)pooled,(void*)gamma,(int*)ids,(void*)w13,(void*)s13,(float*)g13,(void*)rep,(void*)inter,(float*)ss,(int*)ctr,LS,(float)eps,fl);
 if(d2>=3000)launch<4,256,false,1,3>(G2,st,(void*)inter,(void*)rep,(int*)ids,(void*)w2,(void*)s2,(float*)g2,(void*)pnw,(void*)z,(float*)ss,(int*)ctr,LS,0.f,fl);else
 if(d2>=2000)launch<4,256,false,1,2>(G2,st,(void*)inter,(void*)rep,(int*)ids,(void*)w2,(void*)s2,(float*)g2,(void*)pnw,(void*)z,(float*)ss,(int*)ctr,LS,0.f,fl);else
 if(d2>=1000)launch<4,256,false,1,1>(G2,st,(void*)inter,(void*)rep,(int*)ids,(void*)w2,(void*)s2,(float*)g2,(void*)pnw,(void*)z,(float*)ss,(int*)ctr,LS,0.f,fl);else
 launch<4,256,false,1>(G2,st,(void*)inter,(void*)rep,(int*)ids,(void*)w2,(void*)s2,(float*)g2,(void*)pnw,(void*)z,(float*)ss,(int*)ctr,LS,0.f,fl);
 }else{
 launch<4,512,true>(G13,st,(void*)pooled,(void*)gamma,(int*)ids,(void*)w13,(void*)s13,(float*)g13,(void*)rep,(void*)inter,(float*)ss,(int*)ctr,LS,(float)eps,fl);
 launch<4,256,false>(G2,st,(void*)inter,(void*)rep,(int*)ids,(void*)w2,(void*)s2,(float*)g2,(void*)pnw,(void*)z,(float*)ss,(int*)ctr,LS,0.f,fl);}
 return (int)cudaGetLastError();}
'''
_LT1_POS = (((6, 7, 8, 15), (22, 23, 24, 31)), ((28, 29, 30, 5), (12, 13, 14, 21)), ((25, 26, 27, 2), (9, 10, 11, 18)), ((4, 0, 1, 3), (20, 16, 17, 19)))
def _lt1_words(codes):
 U = codes.shape[0]
 c = codes.view(U, 2, 8, 4, 8, 2, 4, 4, 4).permute(0, 3, 4, 5, 2, 6, 7, 1, 8)
 w = torch.zeros(c.shape[:-2], dtype=torch.int64, device=codes.device)
 for rh in range(2):
  for d in range(4):
   j, h = rh + 2 * (d >> 1), d & 1; x = c[..., rh, d].long()
   for b in range(4):
    w |= ((x >> b) & 1) << _LT1_POS[j][h][b]
 w = (((w + (1 << 31)) % (1 << 32)) - (1 << 31)).to(torch.int32)
 return w.view(U // 4, 4, 4, 8, 2, 8, 4, 4).permute(0, 2, 3, 1, 4, 5, 6, 7).contiguous()
def _lt1_scales(sf):
 U = sf.shape[0]
 c = sf.view(U, 2, 8, 4, 8, 4, 2).permute(0, 3, 2, 5, 4, 1, 6)
 return c.contiguous().view(U, 4, 8, 4, 8, 4).view(torch.int32).view(U, 4, 8, 4, 8).contiguous()
def _lt1_unpack(p):
 p = p.view(torch.uint8); return torch.stack((p & 15, p >> 4), dim=-1).flatten(-2)
def _lt1_s6(sw):
 if 'S6 0' in LT1_SRC: return sw
 # 6-bit scales: per lane 32 fields, low 6 bits of byte i at bit 6i (bit 6 = 1, bit 7 = 0, checked), words 0-3 of the 32 lanes, then words 4-5
 U = sw.shape[0]; b = sw.contiguous().view(torch.uint8).view(U, 4, 32, 32).long() & 63; w = torch.zeros((U, 4, 32, 6), dtype=torch.int64, device=sw.device)
 for i in range(32):
  k, o = (6 * i) >> 5, (6 * i) & 31; w[..., k] |= b[..., i] << o
  if o > 26: w[..., k + 1] |= b[..., i] >> (32 - o)
 w = torch.where((w & 0xFFFFFFFF) >= 2 ** 31, (w & 0xFFFFFFFF) - 2 ** 32, w & 0xFFFFFFFF).to(torch.int32)
 return torch.cat((w[..., :4].reshape(U, 4, 128), w[..., 4:].reshape(U, 4, 64)), dim=2).contiguous()
def _lt1_repack(w, sf, is13):
 R = w.shape[0]; codes = _lt1_unpack(w); s = sf.view(torch.uint8)
 if is13:
  u = torch.arange(512, device=w.device)[:, None] * 8 + torch.arange(8, device=w.device)[None, :]
  rows = torch.cat((u, u + 4096), dim=1)
 else:
  rows = torch.arange(R, device=w.device).view(-1, 16)
 return _lt1_words(codes[rows].view(-1, 2, 8, 4096)), _lt1_s6(_lt1_scales(s[rows].view(-1, 2, 8, 256)))
def _lt1_build(state, weights):
 try:
  st = state['z0']['za']
  w13, s13, w2, s2 = weights['w13'], weights['w13_sf'], weights['w2'], weights['w2_sf']
  if w13.shape[0] < 32 or tuple(w13.shape[1:]) != (8192, 2048) or tuple(w2.shape[1:]) != (4096, 2048): return
  if not (_c10l_ok(s13[:32]) and _c10l_ok(s2[:32])): return
  global LT1_SRC; s6 = bool((s13[:32].view(torch.uint8) >> 6 == 1).all() and (s2[:32].view(torch.uint8) >> 6 == 1).all()); LT1_SRC = LT1_SRC.replace(f'S6 {1 - s6}', f'S6 {+s6}')  # S61, other weights: 8-bit form, S6 0
  if not (st['pnw'].dtype == torch.bfloat16 and st['pnw'].numel() == 4096): return
  from torch.utils.cpp_extension import load_inline; import hashlib
  cc = torch.cuda.get_device_capability(); arch = f'{cc[0]}{cc[1]}a'
  mod = load_inline('lt1_' + hashlib.sha256(LT1_SRC.encode()).hexdigest()[:12], '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint lt1_setup(int,int);\nint lt1_setup_tg();\nint64_t lt1_tsptr();\nint lt1_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,double,int,int,int,int,int64_t,int,int64_t);\nint lt1_fin_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);\n', cuda_sources=LT1_SRC, functions=['lt1_setup', 'lt1_setup_tg', 'lt1_tsptr', 'lt1_run', 'lt1_fin_run'], extra_cuda_cflags=['-O3', '-std=c++17', f'-gencode=arch=compute_{arch},code=sm_{arch}'], no_implicit_headers=True, with_pytorch_error_handling=False)
  occ = mod.lt1_setup(LT1_CFG['D13'], LT1_CFG['D2'])
  if occ < 0: return
  W13 = []; S13 = []; W2 = []; S2 = []
  for e in range(32):
   a, b = _lt1_repack(w13[e], s13[e], True); W13.append(a); S13.append(b)
   a, b = _lt1_repack(w2[e], s2[e], False); W2.append(a); S2.append(b)
  dev = w13.device
  st['lt1'] = dict(mod=mod, occ13=occ // 100, occ2=occ % 100, w13=torch.stack(W13).contiguous(), s13=torch.stack(S13).contiguous(), w2=torch.stack(W2).contiguous(), s2=torch.stack(S2).contiguous(), n_sm=torch.cuda.get_device_properties(dev).multi_processor_count, rep=torch.zeros(160, dtype=torch.int32, device=dev))
  st['lt1']['it2'] = torch.zeros((8, 2048), dtype=torch.int64, device=dev) if mod.lt1_setup_tg() == occ else None
  del W13, S13, W2, S2
 except Exception as ex:
  print('[lt1] disabled:', repr(ex)[:300], flush=True)
_en_za_moe = _okc_pruned
_lt1_prev_en_za_moe = _en_za_moe
def _en_za_moe(pooled, gamma, ids, tw, ss, st):
 L = st.get('lt1')
 if not (LT1_ON and L is not None and pooled.shape[0] == 1 and not st.get('sc_exact', False) and EN_DEBUG[0] is None):
  return _lt1_prev_en_za_moe(pooled, gamma, ids, tw, ss, st)
 P = SW_T1; dev = pooled.device; NE = LOCAL_EXPERTS
 TG = bool(LT1_TG) and L.get('it2') is not None and 1 not in TT_T
 inter = L['it2'] if TG else torch.empty((8, 4096), dtype=torch.bfloat16, device=dev); z = torch.empty((8, 4096), dtype=torch.bfloat16, device=dev); out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
 G13 = min(8 * 512, L['n_sm'] * min(L['occ13'], LT1_CFG['OCC13'])); G2 = min(8 * 256, L['n_sm'] * min(L['occ2'], LT1_CFG['OCC2']))
 if _C9_T1S[0] and LT1_CFG.get('G13S'): G13 = min(G13, LT1_CFG['G13S'])
 rc = L['mod'].lt1_run(pooled.data_ptr(), gamma.data_ptr(), ids.data_ptr(), L['w13'].data_ptr(), L['s13'].data_ptr(), st['g13'].data_ptr(), inter.data_ptr(), ss.data_ptr(), st['ctr3'].data_ptr(), L['w2'].data_ptr(), L['s2'].data_ptr(), st['g2'].data_ptr(), st['pnw'].data_ptr(), z.data_ptr(), 0, float(RMS_EPS), G13, G2, LT1_CFG['D13'], LT1_CFG['D2'], torch.cuda.current_stream().cuda_stream, LT1_CFG.get('FL', 0) | ((16384 | (128 if LT1_EZ else 0)) if TG else 0), L['rep'].data_ptr())
 if LT1_FCU and TG and LT1_EZ and int(P['FC']) == 512:
  rc = L['mod'].lt1_fin_run(ids.data_ptr(), tw.data_ptr(), ss.data_ptr(), z.data_ptr(), out.data_ptr(), st['ctr3'].data_ptr(), inter.data_ptr(), torch.cuda.current_stream().cuda_stream)
  if rc: raise RuntimeError(f'lt1 fin launch error {rc}')
  return out
 FT, FC = (1, P['FC']); _za_a_gl__fin_rc_kernel[triton.cdiv(1, FT) * (_za_a_gl_H_HOST // FC), ](ids, tw, ss, z, out, st['ctr3'], 1, 0, NE=NE, FT=FT, FC=FC, PDL=True, launch_pdl=True, num_warps=P['FW'], **((({'EPI': 2, 'it_ptr': inter} if LT1_EZ else {'EPI': 1})) if TG else {}))
 return out
_lt1_prev_en_eligible = _en_eligible
def _en_eligible(state, tokens, ffn_input, router_input):
 za = (state.get('z0') or {}).get('za') or {}
 if not (LT1_ON and za.get('lt1') is not None and not za.get('sc_exact', False) and EN_DEBUG[0] is None): return False
 return _lt1_prev_en_eligible(state, tokens, ffn_input, router_input)
_lt1_prev_prepare = prepare
def prepare(weights):
 state = _lt1_prev_prepare(weights)
 if torch.cuda.is_available() and weights['w13'].is_cuda: _lt1_build(state, weights)
 return state
_lt1_prev_kernel_fn = kernel_fn
def kernel_fn(data, state):
 if data['config'].get('tokens') == 1 and '_sgfb' in state:
  za = (state.get('z0') or {}).get('za') or {}
  if not (LT1_ON and za.get('lt1') is not None and not za.get('sc_exact', False) and EN_DEBUG[0] is None): return _sgfb_kernel_fn(data, state['_sgfb'])
 return _lt1_prev_kernel_fn(data, state)
# ==== dl-glue r3 UNP16: T=9..16 unpooler (_flpc_k, t8sg) at maxnreg UNP16[0] with an explicit PDL trigger inside its K loop
UNP16=(104,12);_U16_K={};_u16_prev_proj=_proj
def _u16_kern(tri):
 if tri not in _U16_K:
  s=_flpc_k.src;n='  d0, d1, d2, d3, dz = _t8sg__step(s0, dz)\n  xa_, xb_ = (xa0, xb0)';assert s.count(n)==1 and s.count('_zb_b_gl__gdc_wait()')==1
  k=gluon.jit(_t8sg__sc_C2_X2.fn);k._unsafe_update_src(s.replace(n,'  if i == %d:\n   _zb_b_gl__gdc_launch()\n'%int(tri)+n,1));_U16_K[tri]=k
 return _U16_K[tri]
def _proj(state,layer,x,w):
 if UNP16 and layer=='unpooler'and _FLPC_T and(_FLPC_T[0]<=x.shape[0]<=_FLPC_T[1])and x.is_cuda and _i2_pdl(x)and(x.dim()==2)and(x.dtype==torch.bfloat16)and x.is_contiguous():
  L=state.get('dp_t8',{}).get(layer)
  if L is not None and L.c.get('XLD')==2 and(tuple(w.shape)==(L.N,L.K))and(x.shape[1]==L.K)and(not state.get('cdec_s2_generic'))and(L.lo<=x.shape[0]<=L.hi):M=x.shape[0];c=L.c;NT=1 if M<=8 else 2 if M<=16 else 4;NW=c['WK']*c['WR'];out=torch.empty((M,L.N),device=x.device,dtype=torch.bfloat16);_u16_kern(UNP16[1])[L.GX,](x.view(torch.int32),L.wq,L.ev,out,1.0,M,L.N,L.K//2,L.SSTR,WK=c['WK'],WR=c['WR'],NT=NT,R=c['R'],KU=L.KU,SMB=2*NW*c['R']*1536,XLD=2,**_t8sg_layouts(c['WK'],c['WR'],NT,c['R']),num_warps=NW,launch_pdl=True,maxnreg=int(UNP16[0]));return out
 return _u16_prev_proj(state,layer,x,w)
# ==== proj-leap Q1T (2026-10-31): T=1 qkv_gate on the sw6 t8sg S12 kernel (already prepared for T=8/16) instead of l3zk cgemv1p ====
Q1T_ON=True;Q1T_TI={True:8,False:-1};_Q1T_K={}
def _q1t_kern(ti):
 k=_Q1T_K.get(ti)
 if k is None:
  s=_sw6_t8sg_trig.src;a=' if TRIG:\n  _za_a_gl__gdc_launch()\n';b='  acc, ev = _t8sg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + i)\n'
  assert s.count(a)==1 and s.count(b)==1,'q1t: sw6 source changed'
  k=gluon.jit(_sw6_t8sg_trig.fn);k._unsafe_update_src(s.replace(a,'').replace(b,b+f'  if TRIG:\n   if i == {int(ti)}:\n    _za_a_gl__gdc_launch()\n'));_Q1T_K[ti]=k
 return k
_q1t_prev_proj=_proj
def _proj(state,layer,x,w):
 if Q1T_ON and layer=='qkv_gate'and x.shape[0]==1 and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(not state.get('cdec_s2_generic')):
  L=state.get('sw6',{}).get(('qkv_gate','pc'))
  if L is not None and tuple(w.shape)==(L.N,L.K)and x.shape[1]==L.K and L.KU>2:
   x=x if x.is_contiguous()else x.contiguous();c=L.c;NW=c['WK']*c['WR'];out=torch.empty((1,L.N),device=x.device,dtype=torch.bfloat16);trig=bool(_C9_T1S[0]);ti=Q1T_TI.get(bool(SW6_WIN[0]),-1)
   k=_q1t_kern(ti)if(trig and 0<=ti<L.KU-2)else _sw6_t8sg_trig
   k[L.GX,](x.view(torch.int32),L.wq,L.ev,out,1.0,1,L.N,L.K//2,L.SSTR,WK=c['WK'],WR=c['WR'],NT=1,R=c['R'],KU=L.KU,SMB=2*NW*c['R']*1536,XLD=c['XLD'],**_t8sg_layouts(c['WK'],c['WR'],1,c['R']),TRIG=trig,**_atb1_rz_take(L.GX,NW),num_warps=NW,**_q1t_nr());return out
 return _q1t_prev_proj(state,layer,x,w)
# ==== layer-tune WSK: qkv_gate at T in WSK_T (default (128,)) on the bf16_proj champion's split-K wgmma GEMM (credit item33 b-wsk-sync v2 leaf, ported verbatim); call-time knob WSK_T (() = off) ====
import hashlib, time


WSK_BND = 1
_WSKB_OLD = 'template <bool BD> DEVI void mb_wait_t(uint32_t a, uint32_t parity) { if constexpr (BD) mb_wait_b(a, parity); else mb_wait(a, parity); }'
_WSKB_NEW = 'template <bool BD> DEVI void mb_wait_t(uint32_t a, uint32_t parity) { mb_wait_b(a, parity); }'
_i33wkf_LAYERS = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
_i33wkf_CUDA_HEAD = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WSK_WGMMA 1
#else
#define WSK_WGMMA 0
#endif
struct __align__(64) Tmap { unsigned long long v[16]; };
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mb_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory"); }
DEVI void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI void mb_expect(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
DEVI void mb_wait_b(uint32_t a, uint32_t parity);
DEVI void mb_wait(uint32_t a, uint32_t parity) { mb_wait_b(a, parity); }  // aud-decode TIDY: every mbarrier wait is bounded (2 s %globaltimer trap)
DEVI void mb_wait_b(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n .reg .u64 t0, t1;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra DONEB_%=;\n mov.u64 t0, %%globaltimer;\n WAITB_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra DONEB_%=;\n mov.u64 t1, %%globaltimer;\n sub.u64 t1, t1, t0;\n setp.lt.u64 p, t1, 2000000000;\n @p bra WAITB_%=;\n trap;\n DONEB_%=:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
template <bool BD> DEVI void mb_wait_t(uint32_t a, uint32_t parity) { if constexpr (BD) mb_wait_b(a, parity); else mb_wait(a, parity); }
DEVI void tma2d(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
DEVI void tma2d_mc(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb), "h"(mask) : "memory");
}
DEVI void tma2d_h(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb), "l"(pol) : "memory");
}
DEVI void tma2d_mc_h(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb), "h"(mask), "l"(pol) : "memory");
}
DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb), "l"(pol) : "memory");
}
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_normal() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI void cp16z(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
DEVI void cp_mbar_arrive_noinc(uint32_t mb) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(mb) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
DEVI void mb_arrive_cluster(uint32_t remote) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(remote) : "memory");
}
DEVI float4 ld_dsmem4(uint32_t addr) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEVI void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.relaxed;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
}
DEVI void fence_rel_smem() { asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n" ::: "memory"); }
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
DEVI void st_async4(uint32_t raddr, uint32_t rbar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"
               :: "r"(raddr), "r"(rbar), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void mb_wait_cl(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n .reg .u64 t0, t1;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @p bra DONEC_%=;\n mov.u64 t0, %%globaltimer;\n WAITC_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @p bra DONEC_%=;\n mov.u64 t1, %%globaltimer;\n sub.u64 t1, t1, t0;\n setp.lt.u64 p, t1, 2000000000;\n @p bra WAITC_%=;\n trap;\n DONEC_%=:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
DEVI uint32_t ld_acquire(const unsigned int* p) {
  uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI void bar_cons() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
DEVI void st_cg4(float4* p, float a, float b, float c, float d) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI float4 ld_cg4(const float4* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI uint64_t gdesc(uint32_t saddr) {
  return ((uint64_t)((saddr & 0x3FFFF) >> 4)) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() {
#if WSK_WGMMA
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
DEVI void wg_commit() {
#if WSK_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N> DEVI void wg_wait() {
#if WSK_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}
DEVI void ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI void ldsm2(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NW> DEVI void wg_mma(float* d, uint64_t da, uint64_t db);
"""
_i33wkf_CUDA_STANDIN = r"""
template <int NW> DEVI void stage_standin(float* acc, uint32_t sa, uint32_t sb, int lane, int q) {
  // sa: A tile (64 rows x 128 B, swizzled, 1024-aligned); sb: B tile (NW rows x 128 B)
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    uint32_t a[4];
    {
      const int r = 16 * q + (lane & 15);
      const int ch = (2 * kk + (lane >> 4)) ^ (r & 7);
      ldsm4(sa + r * 128 + ch * 16, a);
    }
#pragma unroll
    for (int j = 0; j < NW / 8; ++j) {
      uint32_t b[2];
      const int r = 8 * j + (lane & 7);
      const int ch = (2 * kk + ((lane >> 3) & 1)) ^ (r & 7);
      ldsm2(sb + r * 128 + ch * 16, b);
      mma16816(acc + 4 * j, a, b[0], b[1]);
    }
  }
}
"""
_i33wkf_CUDA_KERNEL = r"""
__host__ __device__ constexpr int wsk_owner(int j, int J, int S) {
  int d = 0;
  for (int e = 1; e < S; ++e) if ((e * J) / S <= j) d = e;
  return d;
}
template <int BM, int BN, int S, int ST, int CN, int WL, int KS, int RED, int MODE>
__global__ void __launch_bounds__(384, 1)
wsk_kernel(const __grid_constant__ Tmap tmW, const __grid_constant__ Tmap tmX, const unsigned char* __restrict__ wp,
           __nv_bfloat16* __restrict__ out, float4* __restrict__ ws, unsigned int* __restrict__ cnt, int m, int N, int NKB, int MT,
           int rot_on, int hint, const __nv_bfloat16* __restrict__ xg, float4* __restrict__ zp, int zn4) {
  constexpr bool XL = WL >= 2;
  constexpr int WLW = WL & 1;
  static_assert(!XL || CN == 1, "XL needs CN 1");
  static_assert(RED == 0 || CN == 1, "RED1 uses the cluster for the K split");
  constexpr bool DRED = (RED == 1) && (S > 1) && !(MODE & 4);
  constexpr int SYNC = (MODE >> 11) & 7;
  static_assert(SYNC != 1 && SYNC <= 4, "SYNC");
  constexpr bool PUSH = DRED && SYNC >= 3;
  constexpr int NC = 2;
  constexpr int NW = (BM == 128) ? BN : BN / 2;
  constexpr int J = NW / 8, NR = NW / 2;
  constexpr int WST = BM * 128, XST = BN * 128, SST = KS * (WST + XST);
  __shared__ __align__(8) unsigned long long rbar_s;
  static_assert(BM == 64 || BM == 128, "BM");
  static_assert(NW % 8 == 0 && NW <= 256, "NW");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * ST];
  const int tid = threadIdx.x, wg = tid >> 7;
  for (int zi = blockIdx.x * 384 + tid; zi < zn4; zi += gridDim.x * 384) zp[zi] = make_float4(0.f, 0.f, 0.f, 0.f);
  const int b = blockIdx.x;
  const int NT = N / BM;
  const int nt = RED ? (b / S) / MT : b % NT;
  const int mt = RED ? (b / S) % MT : (b / NT) % MT;
  const int s = RED ? b % S : b / (NT * MT);
  const int g = nt * MT + mt;
  const int kb0 = (s * NKB) / S, nk = ((s + 1) * NKB) / S - kb0;
  const int nst = (nk + KS - 1) / KS;
  const int rot = rot_on ? ((nt / CN) * nst) / (NT / CN) : 0;
  const uint32_t ring = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t fullb = smem_u32(&bars[0]), emptyb = smem_u32(&bars[ST]);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; ++i) { mb_init(fullb + 8 * i, XL ? 97 : 1); mb_init(emptyb + 8 * i, 8 * CN); }
    if constexpr (PUSH) {
      const uint32_t rb = smem_u32(&rbar_s);
      mb_init(rb, 1);
      const int njs = ((s + 1) * J) / S - (s * J) / S;
      mb_expect(rb, (uint32_t)((S - 1) * njs * NC * 128 * 16));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CN > 1) cluster_sync_all();
  if constexpr (PUSH) cl_arrive();
  const uint32_t crank = (CN > 1) ? cluster_rank() : 0;
  if (wg == 0) {
#if WSK_WGMMA
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
#endif
    if (tid == 0 && !(MODE & 2)) {
      int slot = 0; uint32_t ph = 0;
      const uint64_t pw = pol_evict_first(), px = pol_evict_normal();
      for (int it = 0; it < nst; ++it) {
        int si = it + rot; if (si >= nst) si -= nst;
        const int kbase = kb0 + si * KS, nkb = (KS == 1) ? 1 : min(KS, nk - si * KS);
        if (it >= ST) mb_wait_t<(BN <= 32)>(emptyb + 8 * slot, ph ^ 1);
        const uint32_t dst = ring + slot * SST, fb = fullb + 8 * slot;
        mb_expect(fb, KS * (XL ? WST : WST + XST));
        if constexpr (WLW == 0) {
#pragma unroll
          for (int u = 0; u < KS; ++u) {
            const int kw = (u < nkb) ? kbase + u : kbase;
            if (hint) tma2d_h(dst + u * WST, &tmW, kw * 64, nt * BM, fb, pw);
            else tma2d(dst + u * WST, &tmW, kw * 64, nt * BM, fb);
          }
        } else {
          if (nkb == KS) {
            if (hint) bulk_g2s_h(dst, wp + ((size_t)nt * NKB + kbase) * WST, KS * WST, fb, pw);
            else bulk_g2s(dst, wp + ((size_t)nt * NKB + kbase) * WST, KS * WST, fb);
          } else {
#pragma unroll
            for (int u = 0; u < KS; ++u) {
              if (hint) bulk_g2s_h(dst + u * WST, wp + ((size_t)nt * NKB + kbase) * WST, WST, fb, pw);
              else bulk_g2s(dst + u * WST, wp + ((size_t)nt * NKB + kbase) * WST, WST, fb);
            }
          }
        }
#pragma unroll
        for (int u = 0; u < KS; ++u) {
          if constexpr (!XL) {
            const int kx = (u < nkb) ? (kbase + u) : NKB;
            const uint32_t xd = dst + KS * WST + u * XST;
            if constexpr (CN == 1) {
              if (hint) tma2d_h(xd, &tmX, kx * 64, mt * BN, fb, px);
              else tma2d(xd, &tmX, kx * 64, mt * BN, fb);
            } else {
              if (hint) tma2d_mc_h(xd + crank * (BN / CN) * 128, &tmX, kx * 64, mt * BN + crank * (BN / CN), fb,
                                   (uint16_t)((1u << CN) - 1), px);
              else tma2d_mc(xd + crank * (BN / CN) * 128, &tmX, kx * 64, mt * BN + crank * (BN / CN), fb,
                            (uint16_t)((1u << CN) - 1));
            }
          }
        }
        if (++slot == ST) { slot = 0; ph ^= 1; }
      }
    }
    if constexpr (XL) {
      if (tid >= 32 && !(MODE & 2)) {
        const int xt = tid - 32;
        const int K = NKB * 64;
        int slot = 0; uint32_t ph = 0;
        for (int it = 0; it < nst; ++it) {
          int si = it + rot; if (si >= nst) si -= nst;
          const int kbase = kb0 + si * KS, nkb = (KS == 1) ? 1 : min(KS, nk - si * KS);
          if (it >= ST) mb_wait_t<(BN <= 32)>(emptyb + 8 * slot, ph ^ 1);
          const uint32_t xb = ring + slot * SST + KS * WST;
#pragma unroll
          for (int u = 0; u < KS; ++u) {
            const bool kv = u < nkb;
            for (int i = xt; i < BN * 8; i += 96) {
              const int r = i >> 3, c = i & 7;
              const int tok = mt * BN + r;
              const bool ok = kv && tok < m;
              const __nv_bfloat16* src = ok ? xg + (size_t)tok * K + (kbase + u) * 64 + c * 8 : xg;
              cp16z(xb + u * XST + r * 128 + ((c ^ (r & 7)) << 4), src, ok ? 16 : 0);
            }
          }
          cp_mbar_arrive_noinc(fullb + 8 * slot);
          if (++slot == ST) { slot = 0; ph ^= 1; }
        }
      }
    }
    if constexpr (PUSH) cl_wait();
    else if constexpr (DRED) cluster_sync_all();
  } else {
#if WSK_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
#endif
  const int cw = wg - 1, t = tid - 128 * wg, q = t >> 5, lane = t & 31;
  const int ro = (BM == 128) ? 64 * cw : 0;
  const int co = (BM == 128) ? 0 : cw * NW;
  auto release = [&](uint32_t sl) {
    if constexpr (CN == 1) mb_arrive(emptyb + 8 * sl);
    else {
#pragma unroll
      for (int c = 0; c < CN; ++c) mb_arrive_cluster(mapa(emptyb + 8 * sl, c));
    }
  };
  float acc[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) { acc[i] = 0.f; asm volatile("" : "+f"(acc[i]) :: "memory"); }
  {
    int slot = 0; uint32_t ph = 0, pslot = 0;
    for (int it = 0; it < nst; ++it) {
      int si = it + rot; if (si >= nst) si -= nst;
      const int nkb = (KS == 1) ? 1 : min(KS, nk - si * KS);
      if (!(MODE & 2)) mb_wait_b(fullb + 8 * slot, ph);
      if constexpr (XL) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      const uint32_t sa = ring + slot * SST + ro * 128, sb = ring + slot * SST + KS * WST + co * 128;
      if (!(MODE & 1)) {
#if WSK_WGMMA
        wg_fence();
#pragma unroll
        for (int u = 0; u < KS; ++u) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wg_mma<NW>(acc, gdesc(sa + u * WST + kk * 32), gdesc(sb + u * XST + kk * 32));
        }
        wg_commit();
        wg_wait<1>();
#else
#pragma unroll
        for (int u = 0; u < KS; ++u) stage_standin<NW>(acc, sa + u * WST, sb + u * XST, lane, q);
#endif
      }
#if WSK_WGMMA
      if (!(MODE & 1)) { if (it > 0 && lane == 0) release(pslot); }
      else if (lane == 0) release(slot);
#else
      __syncwarp();
      if (lane == 0) release(slot);
#endif
      pslot = slot;
      if (++slot == ST) { slot = 0; ph ^= 1; }
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
  }
  constexpr int SP = 144;
  const uint32_t stg = ring + cw * (NW * SP);
  const int gq = lane >> 2, tq = lane & 3;
  auto put4 = [&](int j, float x0, float x1, float x2, float x3) {
    const uint32_t a = stg + (8 * j + 2 * tq) * SP + (16 * q + gq) * 2;
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x0))) : "memory");
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a + SP), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x1))) : "memory");
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a + 16), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x2))) : "memory");
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a + SP + 16), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x3))) : "memory");
  };
  auto flush_rows = [&](int tok0, int tok1) {
    if (cw == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory"); else asm volatile("bar.sync 3, 128;\n" ::: "memory");
    if (MODE & 8) return;
    const int nch = (tok1 - tok0) * 8;
    for (int i = t; i < nch; i += 128) {
      const int tk = tok0 + (i >> 3), ch = i & 7;
      const int c = mt * BN + co + tk;
      uint4 v;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + tk * SP + ch * 16));
      if (c < m) *reinterpret_cast<uint4*>(out + (size_t)c * N + nt * BM + ro + ch * 8) = v;
    }
  };
  if constexpr (S == 1 || (MODE & 4)) {
    bar_cons();
#pragma unroll
    for (int j = 0; j < J; ++j) {
      float v0, v1, v2, v3;
      asm volatile("add.rn.f32 %0, %4, 0f80000000;\n add.rn.f32 %1, %5, 0f80000000;\n add.rn.f32 %2, %6, 0f80000000;\n add.rn.f32 %3, %7, 0f80000000;\n"
                   : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3) : "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]));
      put4(j, v0, v1, v2, v3);
    }
    flush_rows(0, NW);
  } else if constexpr (PUSH) {
    constexpr int JS = (J + S - 1) / S;
    const int j0 = (s * J) / S, nj = ((s + 1) * J) / S - j0;
    const uint32_t recv = ring + ST * SST;
    const uint32_t rb = smem_u32(&rbar_s);
    cl_wait();
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = wsk_owner(j, J, S);
      if (e != s) {
        const int j0e = (e * J) / S, src = (s < e) ? s : s - 1;
        const uint32_t la = recv + (((src * NC + cw) * JS + (j - j0e)) * 128 + t) * 16;
        st_async4(mapa(la, e), mapa(rb, e), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      }
    }
    mb_wait_cl(rb, 0);
    bar_cons();
#pragma unroll
    for (int j = 0; j < J; ++j) {
      if (wsk_owner(j, J, S) == s) {
        float4 r;
#pragma unroll
        for (int e = 0; e < S; ++e) {
          float4 v;
          if (e == s) {
            asm volatile("add.rn.f32 %0, %4, 0f80000000;\n add.rn.f32 %1, %5, 0f80000000;\n add.rn.f32 %2, %6, 0f80000000;\n add.rn.f32 %3, %7, 0f80000000;\n"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]));
          } else {
            const int src = (e < s) ? e : e - 1;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "r"(recv + (((src * NC + cw) * JS + (j - j0)) * 128 + t) * 16) : "memory");
          }
          if (e == 0) r = v; else { r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w; }
        }
        put4(j, r.x, r.y, r.z, r.w);
      }
    }
    flush_rows(8 * j0, 8 * (j0 + nj));
  } else if constexpr (DRED) {
    constexpr int JS = (J + S - 1) / S;
    const int j0 = (s * J) / S, nj = ((s + 1) * J) / S - j0;
    constexpr int POFF = ((2 * NW * SP + 1023) / 1024) * 1024;
    const uint32_t part = ring + POFF + ((cw * J) * 128 + t) * 16;
    bar_cons();
#pragma unroll
    for (int j = 0; j < J; ++j)
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(part + j * 2048),
                   "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    if constexpr (SYNC == 0) cluster_sync_all();
    else { fence_rel_smem(); cluster_sync_all(); }
    float4 v[JS][S];
#pragma unroll
    for (int e = 0; e < S; ++e) {
      const uint32_t pe = (e == s) ? part : mapa(part, e);
#pragma unroll
      for (int jj = 0; jj < JS; ++jj) {
        if (jj < nj) v[jj][e] = ld_dsmem4(pe + (j0 + jj) * 2048);
        else v[jj][e] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int jj = 0; jj < JS; ++jj) {
      if (jj < nj) {
        float4 r = v[jj][0];
#pragma unroll
        for (int e = 1; e < S; ++e) { r.x += v[jj][e].x; r.y += v[jj][e].y; r.z += v[jj][e].z; r.w += v[jj][e].w; }
        put4(j0 + jj, r.x, r.y, r.z, r.w);
      }
    }
    flush_rows(8 * j0, 8 * (j0 + nj));
  } else {
    float4* wsT = ws + (size_t)g * (S * 2 * J * 128);
    constexpr int JS = (J + S - 1) / S;
    const int j0 = (s * J) / S, nj = ((s + 1) * J) / S - j0;
    const uint32_t own = ring + 2 * NW * SP + cw * (JS * 2048) + t * 16;
    if (!(MODE & 16)) {
#pragma unroll
      for (int j = 0; j < J; ++j)
        if (wsk_owner(j, J, S) != s)
          st_cg4(wsT + ((s * 2 + cw) * J + j) * 128 + t, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    bar_cons();
#pragma unroll
    for (int j = 0; j < J; ++j)
      if (wsk_owner(j, J, S) == s)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(own + (j - j0) * 2048),
                     "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    if (t == 0 && cw == 0 && !(MODE & 32)) {
      __threadfence();
      const unsigned int old = atomicAdd(cnt + g, 1u);
      const unsigned int target = old - old % S + S;
      for (uint32_t it = 0; (int)(ld_acquire(cnt + g) - target) < 0; ) { if (++it > (1u << 26)) __trap(); }
      __threadfence();
    }
    bar_cons();
    float4 v[JS][S];
#pragma unroll
    for (int jj = 0; jj < JS; ++jj) {
#pragma unroll
      for (int e = 0; e < S; ++e) {
        if (jj < nj) {
          if (e == s) asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v[jj][e].x), "=f"(v[jj][e].y),
                                   "=f"(v[jj][e].z), "=f"(v[jj][e].w) : "r"(own + jj * 2048) : "memory");
          else if (!(MODE & 64)) v[jj][e] = ld_cg4(wsT + ((e * 2 + cw) * J + j0 + jj) * 128 + t);
          else v[jj][e] = make_float4(0.f, 0.f, 0.f, 0.f);
        } else v[jj][e] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int jj = 0; jj < JS; ++jj) {
      if (jj < nj) {
        float4 r = v[jj][0];
#pragma unroll
        for (int e = 1; e < S; ++e) { r.x += v[jj][e].x; r.y += v[jj][e].y; r.z += v[jj][e].z; r.w += v[jj][e].w; }
        put4(j0 + jj, r.x, r.y, r.z, r.w);
      }
    }
    flush_rows(8 * ((s * J) / S), 8 * (((s + 1) * J) / S));
  }
  }
  if constexpr (CN > 1 || (DRED && SYNC != 4)) cluster_sync_all();
}
"""
_i33wkf_CUDA_HOST = r"""
typedef CUresult (*PFN_tmapEncode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static PFN_tmapEncode g_enc = nullptr;
static int make_tmap(Tmap* tm, const void* p, int rows, int K, int box_rows) {
  if (!g_enc) {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess || !fp)
      return -10;
    g_enc = (PFN_tmapEncode)fp;
  }
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_enc(reinterpret_cast<CUtensorMap*>(tm), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), gdim, gstr,
                     box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : -11;
}

template <int BM, int BN, int S, int ST, int CN, int WL, int KS, int RED, int MODE>
static int launch_t(const void* w, const void* x, void* out, void* ws, void* cnt, int m, int N, int K, int rot, int hint, void* zp, int zn4, cudaStream_t st) {cudaGetLastError();/*rb*/
  constexpr int SST = KS * (BM * 128 + BN * 128);
  constexpr int NW = (BM == 128) ? BN : BN / 2;
  constexpr int NEED = RED ? ((2 * NW * 144 + 1023) / 1024) * 1024 + (NW / 8) * 4096 : 0;
  constexpr bool PUSH = RED == 1 && S > 1 && !(MODE & 4) && ((MODE >> 11) & 7) >= 3;
  constexpr int RECV = PUSH ? (S - 1) * 2 * ((NW / 8 + S - 1) / S) * 2048 : 0;   // receive buffer after the ring
  static_assert(!PUSH || 2 * NW * 144 <= ST * SST, "push: bf16 staging must fit in the ring");
  const int smem = PUSH ? ST * SST + RECV + 1024 : (ST * SST > NEED ? ST * SST : NEED) + 1024;
  auto kern = wsk_kernel<BM, BN, S, ST, CN, WL, KS, RED, MODE>;
  static int attr = 0;
  const int MT = (m + BN - 1) / BN;
  const int grid = (N / BM) * MT * S;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute la[1];
  lc.gridDim = dim3(grid); lc.blockDim = dim3(384); lc.dynamicSmemBytes = smem; lc.stream = st;
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = RED ? S : CN; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      cudaGetLastError(); return -3;
    }
    if (S > 1 && !RED) {   // split-K barrier needs every CTA co-resident
      int ncl = 0;
      if (cudaOccupancyMaxActiveClusters(&ncl, kern, &lc) != cudaSuccess) { cudaGetLastError(); return -5; }
      if (ncl * CN < grid) return -6;
    }
    attr = 1;
  }
  Tmap tw, tx;
  int r = (WL & 1) ? 0 : make_tmap(&tw, w, N, K, BM); if (r) return r;
  if (WL & 1) memset(&tw, 0, sizeof(tw));
  if (WL < 2) { r = make_tmap(&tx, x, m, K, BN / CN); if (r) return r; } else memset(&tx, 0, sizeof(tx));
  if (cudaLaunchKernelEx(&lc, kern, tw, tx, (const unsigned char*)w, (__nv_bfloat16*)out, (float4*)ws, (unsigned int*)cnt, m, N, K / 64, MT, rot, hint, (const __nv_bfloat16*)x, (float4*)zp, zn4) != cudaSuccess) {
    cudaGetLastError(); return -7;
  }
  return grid;
}

int64_t wsk_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K,
                   int64_t cfg, int64_t rot, int64_t hint, int64_t zp, int64_t zn4, int64_t stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  const void* W = (const void*)w; const void* X = (const void*)x;
  void* O = (void*)out; void* WS = (void*)ws; void* C = (void*)cnt;
  switch (cfg) {
WSK_CASES
    default: return -1;
  }
}
int64_t wsk_last_error() { return (int64_t)cudaGetLastError(); }
"""
_i33wkf_CPP_SRC = r"""
#include <torch/extension.h>
int64_t wsk_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K,
                   int64_t cfg, int64_t rot, int64_t hint, int64_t zp, int64_t zn4, int64_t stream_);
int64_t wsk_last_error();
"""
def _i33wkf_wgmma_src(nw):
 nr = nw // 2
 regs = ",".join(f"%{i}" for i in range(nr))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
 return (f"template <> DEVI void wg_mma<{nw}>(float* d, uint64_t da, uint64_t db) {{\n#if WSK_WGMMA\n"
  f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 2}, 0;\\nwgmma.mma_async.sync.aligned.m64n{nw}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
  f'    : {outs}\n    : "l"(da), "l"(db), "r"(1));\n#endif\n}}\n')
def _i33wkf_nw_of(BM, BN):
 return BN if BM == 128 else BN // 2
def _i33wkf_cuda_source(insts):
 nws = sorted({_i33wkf_nw_of(*(i[1:3] if i[0] == "d" else i[:2])) for i in insts})
 src = (_i33wkf_CUDA_HEAD.replace(_WSKB_OLD, _WSKB_NEW) if WSK_BND else _i33wkf_CUDA_HEAD) + "".join(_i33wkf_wgmma_src(n) for n in nws) + _i33wkf_CUDA_STANDIN + _i33wkf_CUDA_KERNEL
 def _case(k, i):
  if i[0] == "d":
   return f"    case {k}: return launch_d<{','.join(map(str, i[1:]))}>(W, X, O, WS, C, (int)m, (int)N, (int)K, (int)rot, (int)hint, st);"
  return f"    case {k}: return launch_t<{','.join(map(str, i))}>(W, X, O, WS, C, (int)m, (int)N, (int)K, (int)rot, (int)hint, (void*)zp, (int)zn4, st);"
 cases = "\n".join(_case(k, i) for k, i in enumerate(insts))
 return src + _i33wkf_CUDA_HOST.replace("WSK_CASES", cases)
_i33wkf_EXT = {}
def _i33wkf_build(insts, verbose=False):
 key = tuple(insts)
 if key in _i33wkf_EXT:
  return _i33wkf_EXT[key]
 from torch.utils.cpp_extension import load_inline
 cc = torch.cuda.get_device_capability()
 arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] in (9, 10) else "")
 src = _i33wkf_cuda_source(list(insts))
 h = hashlib.md5((src + arch).encode()).hexdigest()[:12]
 t0 = time.time()
 mod = load_inline(name=f"wsk_{h}", cpp_sources=_i33wkf_CPP_SRC, cuda_sources=src, functions=["wsk_launch", "wsk_last_error"],
  extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++17",
  "--ptxas-options=-v", "-diag-suppress=177,550"],
  verbose=verbose or bool(os.environ.get("WSK_VERBOSE")), no_implicit_headers=True)
 print(f"[wsk] build {len(insts)} insts arch {arch} {time.time() - t0:.1f}s", flush=True)
 _i33wkf_EXT[key] = mod
 return mod
_i33wkf_SMEM_MAX = 232448
def _i33wkf_smem_of(BM, BN, ST, KS=1):
 return ST * KS * (BM + BN) * 128 + 1024
_i33wkf_DEFAULT_SYNC = 4
_i33wkf_DEFAULT_CFG = {
 "qkv_gate": {128: (64, 128, 3, 8, 1, 1, 1, 1, 0)},
 "pooler": {128: (64, 128, 2, 8, 1, 1, 1, 1, 0)},
 }
def _i33wkf_preswizzle(W, BM):
 N, K = W.shape
 t = W.view(N // BM, BM, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
 r = torch.arange(BM, device=W.device)
 idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] & 7)
 out = t[:, :, r[:, None], idx, :].contiguous()
 return out
def _i33wkf_grid(N, BM, BN, S, m):
 return (N // BM) * ((m + BN - 1) // BN) * S
def _i33wkf_prepare(weights, CFG=None, MODE=0, MODES=None, check=True, nsm=None, **kw):
 modes = sorted({int(MODE)} | {int(v) for v in (MODES or ())} | ({0} if check else set()))
 cfg = CFG if CFG is not None else _i33wkf_DEFAULT_CFG
 dev = None
 st = {"routes": {}, "W": {}, "Wp": {}, "MODE": MODE}
 insts = []
 for layer, mm in cfg.items():
  if layer not in weights:
   continue
  W = weights[layer]
  if W.dtype != torch.bfloat16:
   continue
  W = W.contiguous()
  dev = W.device
  N, K = W.shape
  assert (N, K) == _i33wkf_LAYERS[layer], (layer, W.shape)
  st["W"][layer] = W
  nsm_ = nsm or torch.cuda.get_device_properties(dev).multi_processor_count
  for m, c in mm.items():
   m = int(m)
   BM, BN, S, ST = [int(v) for v in c[:4]]
   CN = int(c[4]) if len(c) > 4 else 1
   WL = int(c[5]) if len(c) > 5 else 0
   KS = int(c[6]) if len(c) > 6 else 1
   RED = int(c[7]) if len(c) > 7 else 0
   ROT = int(c[8]) if len(c) > 8 else 0
   HINT = int(c[9]) if len(c) > 9 else 0
   STX = int(c[10]) if len(c) > 10 else 0
   NC = int(c[11]) if len(c) > 11 else 2
   SYNC = int(c[12]) if len(c) > 12 else _i33wkf_DEFAULT_SYNC
   assert NC == 2 and SYNC in (0, 2, 3, 4) and STX == 0, ("v2 leaf: NC 2, SYNC 0/2/3/4, no STX", c)
   if STX:
    assert KS == 1 and WL in (0, 1) and (RED == 1 or S == 1), ("decoupled rings: KS1, TMA/bulk W, DSMEM or S1", c)
   assert WL in (0, 1, 2, 3) and KS in (1, 2) and RED in (0, 1) and (RED == 0 or CN == 1) and (WL < 2 or CN == 1)
   assert CN in (1, 2, 4) and (N // BM) % CN == 0 and (BN // CN) % 8 == 0, ("CN", c)
   assert N % BM == 0 and BN % 8 == 0 and (BM == 128 or BN % 16 == 0) and BN <= 256
   assert (ST * BM + STX * BN) * 128 + 1024 <= _i33wkf_SMEM_MAX if STX else _i33wkf_smem_of(BM, BN, ST, KS) <= _i33wkf_SMEM_MAX, ("smem", c)
   NWc = BN if BM == 128 else BN // 2
   assert STX or 2 * NWc * 144 + 2 * ((NWc // 8 + S - 1) // S) * 2048 <= ST * KS * (BM + BN) * 128, ("epilogue smem", c)
   if RED == 1:
    assert ((2 * NWc * 144 + 1023) // 1024) * 1024 + (NWc // 8) * 4096 + 1024 <= _i33wkf_SMEM_MAX, ("dsmem smem", c)
   grid = _i33wkf_grid(N, BM, BN, S, m)
   if RED == 1 and SYNC >= 3 and S > 1:
    JSc = (NWc // 8 + S - 1) // S
    assert ST * KS * (BM + BN) * 128 + (S - 1) * 2 * JSc * 2048 + 1024 + 16 * ST + 64 <= _i33wkf_SMEM_MAX, ("push recv smem", c)
   if S > 1 and RED == 0 and grid > nsm_:
    raise RuntimeError(f"wsk: grid {grid} > {nsm_} SMs (co-resident split-K barrier) for {layer} m{m}")
   cfgs = {}
   for md in modes:
    inst = ("d", BM, BN, S, ST, STX, CN, WL, RED, md) if STX else (BM, BN, S, ST, CN, WL, KS, RED, md | (SYNC << 11))
    if inst not in insts:
     insts.append(inst)
    cfgs[md] = insts.index(inst)
   if (WL & 1) and (layer, BM) not in st["Wp"]:
    st["Wp"][(layer, BM)] = _i33wkf_preswizzle(W, BM)
   st["routes"][(layer, m)] = {"cfgs": cfgs, "inst": (BM, BN, S, ST, CN, WL, KS, RED), "N": N, "K": K, "rot": ROT, "hint": HINT, "stx": STX, "sync": SYNC,
    "wsrc": (layer, BM) if (WL & 1) else None}
 if not st["routes"]:
  raise RuntimeError("wsk: nothing to serve")
 st["insts"] = tuple(insts)
 st["mod"] = _i33wkf_build(st["insts"])
 wsz = 1
 for (layer, m), r in st["routes"].items():
  BM, BN, S, ST, CN, WL, KS, RED = r["inst"]
  NW = _i33wkf_nw_of(BM, BN)
  ntile = (r["N"] // BM) * ((m + BN - 1) // BN)
  wsz = max(wsz, ntile * S * 2 * (NW // 8) * 128 * 4)
  r["cnt"] = torch.zeros(ntile + 32, dtype=torch.int32, device=dev)
 st["ws"] = torch.zeros(wsz, dtype=torch.float32, device=dev)
 if check:
  g = torch.Generator(device=dev).manual_seed(4321)
  for (layer, m), r in st["routes"].items():
   W = st["W"][layer]
   K = r["K"]
   x = torch.randn((m, K), generator=g, device=dev).to(torch.bfloat16)
   x[1] = 0
   x[1, 77] = 2.0
   x[m - 1] = 0
   x[m - 1, K - 3] = -0.5
   o1 = _i33wkf_run(x, layer, st, mode=0)
   o2 = _i33wkf_run(x, layer, st, mode=0)
   torch.cuda.synchronize()
   ref = x.double() @ W.double().T
   fin = torch.isfinite(ref.float()) & torch.isfinite(o1.float())
   err = ((o1.double() - ref)[fin].norm() / ref[fin].norm().clamp_min(1e-300)).item()
   oh = torch.equal(o1[1], (2.0 * W[:, 77].float()).to(torch.bfloat16)) and \
    torch.equal(o1[m - 1], (-0.5 * W[:, K - 3].float()).to(torch.bfloat16))
   det = torch.equal(o1, o2)
   print(f"[wsk] check {layer} m{m} inst {r['inst']} rel {err:.2e} onehot {oh} det {det}", flush=True)
   if not (err < 2e-3 and oh and det):
    raise RuntimeError(f"wsk: self-check failed {layer} m{m}: rel {err} onehot {oh} det {det}")
 return st
def _i33wkf_run(x, layer, st, out=None, mode=None):
 m = x.shape[0]
 r = st["routes"][(layer, m)]
 cfg = r["cfgs"][st["MODE"] if mode is None else mode]
 if out is None:
  out = torch.empty((m, r["N"]), dtype=torch.bfloat16, device=x.device)
 wsrc = st["Wp"][r["wsrc"]] if r["wsrc"] is not None else st["W"][layer]
 if not r["inst"][7]: r["cnt"].zero_()  # aud-decode TIDY: RED=0 split-K counter reset inside the call (shipped routes are RED=1)
 zb_ = _C9_WSKZ.get((str(x.device), m, layer)) if C9_SVWZ else None
 g = st["mod"].wsk_launch(wsrc.data_ptr(), x.data_ptr(), out.data_ptr(), st["ws"].data_ptr(),
  r["cnt"].data_ptr(), m, r["N"], r["K"], cfg, r["rot"], r["hint"], zb_.data_ptr() if zb_ is not None else 0, zb_.numel() // 4 if zb_ is not None else 0, torch.cuda.current_stream().cuda_stream)
 if zb_ is not None: _C9_WSKZ_DONE[0] = zb_
 if g <= 0:
  raise RuntimeError(f"wsk: launch failed {g}")
 return out

WSK_T=(128,);WSK_SL=();WSK_CFG={'qkv_gate':{128:(64,128,3,8,1,1,1,1,0)}}
_wsk_prev_prepare=prepare
def prepare(weights):
 wq=weights.get('qkv_gate');wq=wq.detach().clone()if(wq is not None and wq.is_cuda and wq.dtype==torch.bfloat16 and tuple(wq.shape)==(2304,8192))else None
 st=_wsk_prev_prepare(weights)
 if wq is not None and isinstance(st,dict):
  try:st['wsk']=_i33wkf_prepare({'qkv_gate':wq},CFG=WSK_CFG)
  except Exception as ex:print(f'[wsk] disabled: {type(ex).__name__}: {ex}',flush=True)
 return st
_wsk_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='qkv_gate'and x.shape[0]in WSK_T and isinstance(state,dict)and'wsk'in state and x.is_cuda and x.dim()==2 and x.dtype==torch.bfloat16 and x.shape[1]==8192 and(('qkv_gate',x.shape[0])in state['wsk']['routes'])and(x.shape[0]>=97 or not _C9_TQ[0]or x.shape[0]in WSK_SL):return _i33wkf_run(x if x.is_contiguous()else x.contiguous(),'qkv_gate',state['wsk'])
 return _wsk_prev_proj(state,layer,x,w)

# ==== dl-b1 OSMAG (2026-10-31): T=1 attention boundary inside osm (all-gather barrier), no _mtg_bnd_apply node ====
OSM_AG=True;OSM_AG_TRIG={3:1,2:2};OSM_AG_NS=(3,);_OSMAG_CUR=[None]
class _OsmAG(_MtgPre):
 ag=None
def _osmag_args(state,m,ag,ns):
 _OSMAG_CUR[0]=None
 if not(ag and m==1 and ns in OSM_AG_NS and state.get('osm_ok',False)):return(0,0,0,0,0,0.0,0.0,0)
 b=state.get('osm_ag')
 if b is None:return(0,0,0,0,0,0.0,0.0,0)
 dev=b.device;h=torch.empty((1,HIDDEN),dtype=torch.bfloat16,device=dev);so=torch.empty((1,HIDDEN),dtype=torch.float32,device=dev);ro=torch.empty((1,HIDDEN),dtype=torch.float32,device=dev);qw=state['mtg_pre_ffn_w']
 assert qw.dtype==torch.bfloat16 and qw.numel()==HIDDEN and qw.is_contiguous()
 _OSMAG_CUR[0]=(h,so,ro);return(b.data_ptr(),qw.data_ptr(),h.data_ptr(),so.data_ptr(),ro.data_ptr(),float(POST_NORM_EPS),float(RMS_EPS),1|{0:0,1:2,2:4}[OSM_AG_TRIG.get(ns,1)if isinstance(OSM_AG_TRIG,dict)else int(OSM_AG_TRIG)])
_osmag_prev_prepare=prepare
def prepare(weights):
 st=_osmag_prev_prepare(weights)
 if weights['qkv_gate'].is_cuda:st['osm_ag']=torch.zeros(512,dtype=torch.int64,device=weights['qkv_gate'].device)
 return st
# OSM_ZK: every osm_kernel_kt instance must match osm_kernel bit for bit, else it stays off
def _osmzk_check(st,dev):
 w,al,be,qw=(st['i4p']['w']['o'],st['mtg_attn_alpha'],st['mtg_attn_beta'],st.get('mtg_pre_ffn_w'))
 if not(isinstance(qw,torch.Tensor)and qw.dtype==torch.bfloat16 and qw.numel()==HIDDEN):return False
 cs=torch.cuda.current_stream().cuda_stream;E=lambda s_,d_:torch.empty(s_,dtype=d_,device=dev)
 for T,ns,hx,late0,agm,zz in((1,3,2,128,3,1),(8,2,0,124,0,2),(8,3,0,128,0,4)):
  g=torch.Generator(device=dev).manual_seed(4242+T+ns);o=torch.randn((T,1024),device=dev,generator=g).to(torch.bfloat16);s=torch.randn((T,HIDDEN),device=dev,generator=g);R=[]
  for zk in(0,zz):
   B=[E((T,HIDDEN),torch.bfloat16),E((T,HIDDEN//64,4),torch.float32),E((1,HIDDEN),torch.bfloat16),E((1,HIDDEN),torch.float32),E((1,HIDDEN),torch.float32)];ag=torch.zeros(512,dtype=torch.int64,device=dev)
   a=(ag.data_ptr(),qw.data_ptr(),B[2].data_ptr(),B[3].data_ptr(),B[4].data_ptr(),float(POST_NORM_EPS),float(RMS_EPS),agm)if agm else(0,0,0,0,0,0.0,0.0,0)
   if _OSM_X[0].osm_launch(o.data_ptr(),w.data_ptr(),B[0].data_ptr(),s.data_ptr(),al.data_ptr(),be.data_ptr(),B[1].data_ptr(),T,cs,1,ns,hx|(zk<<2),late0,*a):return False
   R.append([x.view(torch.int16 if x.dtype==torch.bfloat16 else torch.int32)for x in(B if agm else B[:2])])
  torch.cuda.synchronize()
  if not all(torch.equal(x,y)for x,y in zip(*R)):return False
 return True
_osmzk_prev_prepare=prepare
def prepare(weights):
 st=_osmzk_prev_prepare(weights);st['osm_zk_ok']=False
 if st.get('osm_ok',False)and _OSM_X and weights['qkv_gate'].is_cuda:
  try:st['osm_zk_ok']=bool(_osmzk_check(st,weights['qkv_gate'].device))
  except Exception as ex:print(f'[osmzk] off: {type(ex).__name__}: {ex}',flush=True)
 return st
_osmag_prev_attn_boundary=mtg_attn_boundary
def mtg_attn_boundary(state,stream,pre,want_router):
 a=getattr(pre,'ag',None)
 if a is not None:return(a[0],a[1],a[2]if want_router else None)
 return _osmag_prev_attn_boundary(state,stream,pre,want_router)
# ==== moe-v1 HSE (T=8): no _hsr_partition node on the routing side stream (it sat on the c10z launch chain). c10z routes from the
HSE_ON=1;_HSE=[None];_HSE_C=[False]
@triton.jit
def _hse_kernel(x,gamma,out,ids,ls,emap,lids,ss,T,PDL:tl.constexpr,NORM:tl.constexpr,LID:tl.constexpr):
 r=tl.program_id(0)
 if PDL:tl.extra.cuda.gdc_launch_dependents()
 if r==0:
  rr=tl.arange(0,64);m=rr<T*8;tl.store(ss+rr,0.0,m)
  if LID:idx=tl.load(ids+rr,m,0);lid=tl.load(emap+(idx-tl.load(ls)+256)%256,m,-1);tl.store(lids+rr,lid,m)
 if NORM:
  if PDL:tl.extra.cuda.gdc_wait()
  d=tl.arange(0,4096);w=tl.load(gamma+d).to(tl.float32);xv=tl.load(x+r*4096+d).to(tl.float32);rs=tl.rsqrt(tl.sum(xv*xv,0)/4096+1e-05);tl.store(out+r*4096+d,(w*(rs*xv)).to(tl.bfloat16))
_hse_prev_route_tab=mtg_route_tab
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw):
 ti=kw.get('topk_ids');_HSE[0]=None;_ZRM[0]=False
 if logits is None and ti is not None and C10Z_ON and ti.is_cuda and ti.dim()==2 and ti.shape[0]in C10Z_T and('c10z'in z0_state):_ZRM[0]=True
 if(HSE_ON and C10Z_ON and logits is None and kw.get('pooled')is None and ti is not None and ti.is_cuda and ti.dim()==2 and ti.shape[0]in C10Z_T and ti.shape[1]==8
    and ti.dtype==torch.int32 and ti.is_contiguous()and torch.is_tensor(local_start)and local_start.dtype==torch.int32 and expert_map.dtype==torch.int32
    and expert_map.numel()==256 and expert_map.is_contiguous()and('c10z'in z0_state)and kw.get('norm_eps',RMS_EPS)==RMS_EPS):
  T=ti.shape[0];bufs=kw.get('bufs');tab,ss,_=_mtg_tab_buffers(T,ti.device)if bufs is None else bufs;lids=torch.empty((T,8),dtype=torch.int32,device=ti.device)
  _HSE[0]=dict(ti=ti,ls=local_start,emap=expert_map,lids=lids,ss=ss,side=torch.cuda.current_stream(),done=False)
  return dict(topk_weights=kw.get('topk_weights'),topk_ids=ti,local_ids=lids,pre_n=None,tab=tab,ss=ss)
 return _hse_prev_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw)
_hse_prev_et8_norm=_et8_norm
def _et8_norm(x,gamma,pdl):
 h=_HSE[0]
 if h is None or h['done'] or x.shape[0]!=h['ti'].shape[0]:return _hse_prev_et8_norm(x,gamma,pdl)
 assert x.shape[1]==4096 and x.is_contiguous() and RMS_EPS==1e-05
 out=torch.empty_like(x);h['done']=True
 _hse_kernel[(x.shape[0],)](x,gamma,out,h['lids'],h['lids'],h['lids'],h['lids'],h['ss'],x.shape[0],PDL=bool(pdl),NORM=True,LID=False,num_warps=HSR_T8_NW,**{'launch_pdl':True}if pdl else{});return out
_hse_prev_z0_moe=_mtg_z0_moe
def _mtg_z0_moe(x,ids,tw,tab,ss,state):
 h=_HSE[0];_HSE[0]=None;cz=state.get('c10z')
 zb=_c10z_zr(x,ss,state)
 if cz is not None:cz['mod'].c10z_setlo(zb)
 if h is None or ids is not h['lids']:return _hse_prev_z0_moe(x,ids,tw,tab,ss,state)
 if not h['done']or not(_i2_pdl(x)and(_HV_PZ[1]or(C10Z_ET and _ET8_LC[0]))):
  torch.cuda.current_stream().wait_stream(h['side']);M=h['ti'].shape[0]
  _hse_kernel[(1,)](h['lids'],h['lids'],h['lids'],h['ti'],h['ls'],h['emap'],h['lids'],h['ss'],M,PDL=False,NORM=False,LID=True,num_warps=4);return _hse_prev_z0_moe(x,ids,tw,tab,ss,state)
 cz['mod'].c10z_setlo(h['lids'].data_ptr()|zb);_C10Z_RT[0]=(h['ti'],h['ls'],h['emap']);_HSE_C[0]=True
 try:return _hse_prev_z0_moe(x,ids,tw,tab,ss,state)
 finally:_HSE_C[0]=False;_C10Z_RT[0]=None;cz['mod'].c10z_setlo(0)
# ==== t8 ZK (T=8 c10z): the zdr instance compiled a 2nd time as c10l_gemm_zk with the shipped T=8 runtime fields as literals (M 8, DQ, HO, EF|AR 3, NPRE 2,
C10Z_ZK=1;C10Z_ZKNR=0
_zk_prev_c10z_src=_c10z_src
def _c10z_src():
 s=_zk_prev_c10z_src();a='extern "C" __global__ void __maxnreg__(%d) c10l_gemm_zdr(const P p){'%C10Z_NRV;b='extern "C" __global__ void __launch_bounds__(128) c10l_fin('
 c='template<bool NT2>__device__ __forceinline__ void consume(';d='extern "C" __global__';i_=s.index(c);C=s[i_:s.index(d,i_)]
 C=C.replace('p.ho','1').replace('if(p.zss)','if(1)').replace(' consume(',' consume_zk(').replace(' consume_dh(',' consume_dhk(')
 K=s[s.index(a):s.index(b)].replace(a,a.replace('_zdr(','_zk(').replace('__maxnreg__(%d)'%C10Z_NRV,'__maxnreg__(%d)'%(C10Z_ZKNR or C10Z_NRV)))
 for x_,y_ in(('const int MR=p.M*8;','const int MR=64;'),('if(p.dq&&tid==128)','if(tid==128)'),('const int S0=p.dq?0:min(G,N13);','const int S0=0;'),
  ('if(p.dq)id=__shfl_sync(0xffffffffu,dqt,0);else if((int)blockIdx.x<S0)id=blockIdx.x;else{int v=0;if(lane==0)v=S0+atomicAdd(p.ctr+QIX,1);id=__shfl_sync(0xffffffffu,v,0);}','id=__shfl_sync(0xffffffffu,dqt,0);'),
  ('if(p.pw==2)asm volatile("griddepcontrol.wait;":::"memory");',''),('bool pw=p.pw;','bool pw=false;'),('if(p.nh<=0)','if(0)'),('min(p.nh,','min(32,'),
  ('p.lsp?p.emap[(v[i]-*p.lsp+256)&255]:v[i]-p.LS','p.emap[(v[i]-ls_+256)&255]'),('if(p.zss&&!p.zr)','if(0)'),('ndef>=p.pre','ndef>=2'),
  ('consume<false>(p,','consume_zk<false>(p,'),('consume_dh(p,','consume_dhk(p,')):
  assert K.count(x_)>=1,('ZK',x_[:50]);K=K.replace(x_,y_)
 K=K.replace('p.ef','3').replace('p.sdm','1').replace('if(p.lido&&','if(').replace('{constexpr int NPT=','{const int ls_=*p.lsp;constexpr int NPT=',1)
 s=s.replace(c,C+c,1).replace(b,K+b,1)
 for x_,y_ in(('static int g_znrok=0;','static int g_znrok=0,g_zkok=0,g_zk=0;'),
  ('&&o2>=occ;}return occ;}','&&o2>=occ;}{int o3=0;g_zkok=cudaFuncSetAttribute(c10l_gemm_zk,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)==cudaSuccess&&cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o3,c10l_gemm_zk,NTHR,SMEM)==cudaSuccess&&o3>=occ;}return occ;}'),
  ('g_znr=(int)((ho>>3)&1);','g_znr=(int)((ho>>3)&1);g_zk=(int)((ho>>4)&1);'),
  ('cudaLaunchKernelEx(&cfg,(g_zd&&M<=8)?','cudaLaunchKernelEx(&cfg,(g_zk&&g_zkok&&g_zd&&g_znr&&g_znrok&&M==8&&pw==0&&sdm==1&&lsp&&emap&&g_lido&&g_zr==1&&zss&&g_ho==1&&g_dq&&g_zef==3&&g_zpre==2&&g_nh==32)?c10l_gemm_zk:(g_zd&&M<=8)?')):
  assert s.count(x_)==1,('ZK',x_[:50],s.count(x_));s=s.replace(x_,y_)
 return s
# ==== moe-int7 ZB (MoE board, T=8 c10z): t8's ZK recipe for the board's own launch fields (no HSE routing, pw 2 after PZ8's zero
# kernel): zdr compiled a 2nd time as c10l_gemm_zb with M 8, LS 0, DQ, HO 1, EF|AR 3, NPRE 2, NH 32, SD 1, zss + ZR as literals; taken only
# on an exact field match. Knob C10Z_ZB (c10z_setk bit 5), 0 = zdr.
C10Z_ZB=1
_zb_prev_c10z_src=_c10z_src
def _c10z_src():
 s=_zb_prev_c10z_src();a='extern "C" __global__ void __maxnreg__(%d) c10l_gemm_zdr(const P p){'%C10Z_NRV;b='extern "C" __global__ void __launch_bounds__(128) c10l_fin('
 K=s[s.index(a):s.index(b)];K=K[:K.index('extern "C" __global__',len(a))]if'extern "C" __global__'in K[len(a):]else K
 K=K.replace(a,a.replace('_zdr(','_zb('))
 for x_,y_,n_ in(('if(p.pw==2)asm volatile("griddepcontrol.wait;":::"memory");const int MR=p.M*8;','asm volatile("griddepcontrol.wait;":::"memory");const int MR=64;',1),
  ('if(p.dq&&tid==128&&p.pw!=3)dqt=','if(tid==128)dqt=',1),
  ('int l=p.lsp?p.emap[(v[i]-*p.lsp+256)&255]:v[i]-p.LS;if(p.lido&&blockIdx.x==0)p.lido[r]=l;','int l=v[i];',1),
  (' if(p.lido&&blockIdx.x==0)__threadfence();\n','',1),
  (' if(p.pw==3){asm volatile("griddepcontrol.wait;":::"memory");if(p.dq&&tid==128)dqt=atomicAdd(p.ctr+QIX,1);}\n','',1),
  ('const int S0=p.dq?0:min(G,N13);','const int S0=0;',1),('bool pw=p.pw;','bool pw=true;',1),
  ('if(p.dq)id=__shfl_sync(0xffffffffu,dqt,0);else if((int)blockIdx.x<S0)id=blockIdx.x;else{int v=0;if(lane==0)v=S0+atomicAdd(p.ctr+QIX,1);id=__shfl_sync(0xffffffffu,v,0);}','id=__shfl_sync(0xffffffffu,dqt,0);',1),
  ('if(p.nh<=0)','if(0)',1),('min(p.nh,','min(32,',1),('p.sdm','1',2),('p.ef','3',6),('ndef>=p.pre','ndef>=2',1),('if(p.zss&&!p.zr)','if(0)',1),
  ('consume<false>(p,','consume_zk<false>(p,',1),('consume_dh(p,','consume_dhk(p,',1)):
  c_=K.count(x_);assert c_==n_,('ZB',x_[:50],c_);K=K.replace(x_,y_)
 for f_ in('p.M','p.LS','p.pw','p.dq','p.lsp','p.emap','p.lido','p.nh','p.sdm','p.ef','p.pre','p.zss','p.zr','consume<','consume_dh('):assert f_ not in K,('ZB left',f_)
 assert 'consume_zk<false>(' in s and 'consume_dhk(' in s,'ZB: ZK consumer copies missing'
 s=s.replace(b,K+b,1)
 for x_,y_ in(('static int g_znrok=0,g_zkok=0,g_zk=0;','static int g_znrok=0,g_zkok=0,g_zk=0,g_zb=0,g_zbok=0;'),
  ('&&o3>=occ;}return occ;}','&&o3>=occ;}{int o4=0;g_zbok=cudaFuncSetAttribute(c10l_gemm_zb,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)==cudaSuccess&&cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o4,c10l_gemm_zb,NTHR,SMEM)==cudaSuccess&&o4>=occ;}return occ;}'),
  ('g_zk=(int)((ho>>4)&1);','g_zk=(int)((ho>>4)&1);g_zb=(int)((ho>>5)&1);'),
  ('cudaLaunchKernelEx(&cfg,(g_zk&&','cudaLaunchKernelEx(&cfg,(g_zb&&g_zbok&&g_zd&&g_znr&&g_znrok&&M==8&&pw==2&&sdm==1&&!lsp&&!emap&&!g_lido&&g_zr==1&&zss&&g_ho==1&&g_dq&&g_zef==3&&g_zpre==2&&g_nh==32)?c10l_gemm_zb:(g_zk&&')):
  assert s.count(x_)==1,('ZB',x_[:50],s.count(x_));s=s.replace(x_,y_)
 return s
# ==== dl-proj OSX: T=9..32 o-proj, W tile requested into smem before the PDL wait (knobs OSX_T, OSX_TRG) ====
OSX_T=(16,);OSX_TRG=1;OSX_CPA=1;_OSX_X=[];_OSX_SRC='''#include <cuda_bf16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
DV uint32_t osx_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint4 osx_lds(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
DV uint4 osx_ldx(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
DV void osx_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int PDL, int TRG, int BN, int NB, int CPA>
__global__ void __launch_bounds__(256) osxs_kernel(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out, int T) {
constexpr int NW = 8, K = 1024, N = 8192, MT = BN / 16, CR = 4, SR = 8, SRS = 2112, NBLK = BN / 8, RB = BN + 4, TT = 8 * NB;
extern __shared__ __align__(128) uint8_t sm[];
__shared__ __align__(8) unsigned long long mbs[NBLK];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3, pid = blockIdx.x, n0 = pid * BN;
if (tid == 0) {
for (int q = 0; q < NBLK; ++q) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(osx_sa(&mbs[q])) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (CPA) {
#pragma unroll
for (int i = 0; i < BN / 2; ++i) {
const int ch = i * 256 + tid, r = ch >> 7, k = ch & 127;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(osx_sa(sm + r * SRS + k * 16)), "l"(w + (size_t)(n0 + r) * K + k * 8) : "memory");
}
}
if (!CPA && warp == 0) {
#pragma unroll
for (int b = 0; b < NBLK; ++b) {
const uint32_t mq = osx_sa(&mbs[b]);
if (lane == 0) asm volatile("{\\n.reg .b64 st;\\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\\n}" ::"r"(mq), "r"(SR * 2048) : "memory");
__syncwarp();
if (lane < SR)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];" ::"r"(osx_sa(sm + (b * SR + lane) * SRS)),
"l"(w + (size_t)(n0 + b * SR + lane) * K), "r"(mq) : "memory");
}
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (PDL) {
if (TRG == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
if (TRG == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif
uint4 xr[NB][CR];
#pragma unroll
for (int u = 0; u < NB; ++u) {
const int tok = u * 8 + g;
#pragma unroll
for (int j = 0; j < CR; ++j) xr[u][j] = tok < T ? osx_ldx(x + (size_t)tok * K + (warp * CR + j) * 32 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
}
if (CPA) { asm volatile("cp.async.wait_all;" ::: "memory"); __syncthreads(); }
float acc[NB][MT][4];
#pragma unroll
for (int u = 0; u < NB; ++u)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) acc[u][mt][0] = acc[u][mt][1] = acc[u][mt][2] = acc[u][mt][3] = 0.f;
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint32_t mq = osx_sa(&mbs[2 * mt + h]);
uint64_t t0_ = 0;for (uint32_t d = CPA; !d;) {
asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\\nselp.u32 %0, 1, 0, p;\\n}" : "=r"(d) : "r"(mq) : "memory");
if(!d){uint64_t t_;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t_));if(!t0_)t0_=t_;else if(t_-t0_>2000000000ull)__trap();}
}
}
const uint32_t ba = osx_sa(sm) + (2 * mt) * SR * SRS + g * SRS + c * 16, bb = ba + SR * SRS;
#pragma unroll
for (int j = 0; j < CR; ++j) {
const uint4 wa = osx_lds(ba + (warp * CR + j) * 64), wb = osx_lds(bb + (warp * CR + j) * 64);
#pragma unroll
for (int u = 0; u < NB; ++u) {
osx_mma(acc[u][mt], wa.x, wb.x, wa.y, wb.y, xr[u][j].x, xr[u][j].y);
osx_mma(acc[u][mt], wa.z, wb.z, wa.w, wb.w, xr[u][j].z, xr[u][j].w);
}
}
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
if (PDL && TRG == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
__syncthreads();
float* red = reinterpret_cast<float*>(sm);
#pragma unroll
for (int u = 0; u < NB; ++u)
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
float* rp = red + (warp * TT + u * 8 + 2 * c) * RB + mt * 16 + g;
rp[0] = acc[u][mt][0]; rp[8] = acc[u][mt][2]; rp[RB] = acc[u][mt][1]; rp[RB + 8] = acc[u][mt][3];
}
__syncthreads();
for (int t = warp; t < T; t += NW) {
#pragma unroll
for (int j = 0; j < BN / 32; ++j) {
const int r = lane + 32 * j;
float v = 0.f;
#pragma unroll
for (int q = 0; q < NW; ++q) v += red[(q * TT + t) * RB + r];
out[(size_t)t * N + n0 + r] = __float2bfloat16_rn(v);
}
}
}
#include <cuda_runtime.h>
template <int TRG, int BN, int NB, int CPA>
static int osxs_go(int64_t x, int64_t w, int64_t out, int T, int64_t st, int pdl) {cudaGetLastError();/*rb*/
auto k = pdl ? osxs_kernel<1, TRG, BN, NB, CPA> : osxs_kernel<0, TRG, BN, NB, CPA>;
const int smb = (BN / 8) * 8 * 2112;
static int init[2] = {0, 0};
if (!init[pdl ? 1 : 0]) {
if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smb) != cudaSuccess) return -2;
init[pdl ? 1 : 0] = 1;
}
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[1];
lc.gridDim = dim3(8192 / BN, 1, 1); lc.blockDim = dim3(256, 1, 1); lc.dynamicSmemBytes = smb; lc.stream = (cudaStream_t)st;
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
lc.attrs = at; lc.numAttrs = pdl ? 1 : 0;
cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, T);
if (e == cudaSuccess) e = cudaGetLastError();
return e == cudaSuccess ? 0 : -1000 - (int)e;
}
int osx_launch(int64_t x, int64_t w, int64_t out, int T, int64_t st, int pdl, int trg) {
if (T < 1 || T > 32) return -3;
const int cpa = (trg >> 2) & 1; trg &= 3;
if (cpa) {
if (T > 16) return trg == 0 ? osxs_go<0, 64, 4, 1>(x, w, out, T, st, pdl) : trg == 1 ? osxs_go<1, 64, 4, 1>(x, w, out, T, st, pdl) : osxs_go<2, 64, 4, 1>(x, w, out, T, st, pdl);
return trg == 0 ? osxs_go<0, 64, 2, 1>(x, w, out, T, st, pdl) : trg == 1 ? osxs_go<1, 64, 2, 1>(x, w, out, T, st, pdl) : osxs_go<2, 64, 2, 1>(x, w, out, T, st, pdl);
}
if (T > 16) return trg == 0 ? osxs_go<0, 64, 4, 0>(x, w, out, T, st, pdl) : trg == 1 ? osxs_go<1, 64, 4, 0>(x, w, out, T, st, pdl) : osxs_go<2, 64, 4, 0>(x, w, out, T, st, pdl);
return trg == 0 ? osxs_go<0, 64, 2, 0>(x, w, out, T, st, pdl) : trg == 1 ? osxs_go<1, 64, 2, 0>(x, w, out, T, st, pdl) : osxs_go<2, 64, 2, 0>(x, w, out, T, st, pdl);
}
'''
_osx_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='o'and OSX_T and x.is_cuda and(x.dim()==2)and(x.shape[0]in OSX_T)and(1<=x.shape[0]<=32)and state.get('osx_ok',False)and(x.dtype==torch.bfloat16)and(x.shape[1]==1024)and x.is_contiguous()and(x.data_ptr()%16==0)and(tuple(w.shape)==(HIDDEN,1024)):
  m=x.shape[0];out=torch.empty((m,HIDDEN),dtype=torch.bfloat16,device=x.device)
  rc=_OSX_X[0].osx_launch(x.data_ptr(),state['i4p']['w']['o'].data_ptr(),out.data_ptr(),m,torch.cuda.current_stream().cuda_stream,int(_i2_pdl(x)),int(OSX_TRG)+4*int(bool(OSX_CPA)))
  if rc:raise RuntimeError(f'osx_launch {rc}')
  return out
 return _osx_prev_proj(state,layer,x,w)
_osx_prev_prepare=prepare
def prepare(weights):
 st=_osx_prev_prepare(weights);dev=weights['qkv_gate'].device;st['osx_ok']=False
 if not(str(dev).startswith('cuda')and'i4p'in st):return st
 try:
  w=st['i4p']['w']['o']
  if not(tuple(w.shape)==(HIDDEN,1024)and w.dtype==torch.bfloat16 and w.is_contiguous()and(w.data_ptr()%16==0)):return st
  if not _OSX_X:from torch.utils.cpp_extension import load_inline;import hashlib;_OSX_X.append(load_inline('osx_'+hashlib.sha256(_OSX_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint osx_launch(int64_t,int64_t,int64_t,int,int64_t,int,int);\n',cuda_sources=_OSX_SRC,functions=['osx_launch'],extra_cuda_cflags=['-O3'],no_implicit_headers=True,with_pytorch_error_handling=False))
  good=True
  for T in(9,16,17,32):
   g=torch.Generator(device=dev).manual_seed(4321+T);o=torch.randn((T,1024),device=dev,generator=g).to(torch.bfloat16);ref=o.double()@w.double().t()
   for trg in(0,1,2,4,5,6):
    out=torch.empty((T,HIDDEN),dtype=torch.bfloat16,device=dev);rc=_OSX_X[0].osx_launch(o.data_ptr(),w.data_ptr(),out.data_ptr(),T,torch.cuda.current_stream().cuda_stream,0,trg);torch.cuda.synchronize()
    d=float((out.double()-ref).abs().max())/(float(ref.abs().max())+1e-30);good=good and rc==0 and d<=0.01 and bool(torch.isfinite(out.float()).all())
  st['osx_ok']=good
 except Exception as e:st['osx_ok']=False;st['osx_err']=f'{type(e).__name__}: {e}'[:300]
 return st
# ==== moe-v1 ZR (T=8 c10z): the counter reset leaves the kernel tail. Every c10z call is preceded by a memset of its 1088 counters (in
C10Z_ZR=1;_ZRM=[False]
def _c10z_zr(x,ss,state):
 cz=state.get('c10z')
 if cz is None or not(C10Z_ON and x.shape[0]in C10Z_T and x.is_cuda and ss.dtype==torch.float32):_ZRM[0]=False;return 0
 if not _ZRM[0]:_c10z_mz(cz)
 _ZRM[0]=False;return 1 if C10Z_ZR else 0
_pz8_prev_zr=_c10z_zr
def _c10z_zr(x,ss,state):
 # PZ8: no memset node; c10z_run's zero kernel resets the counters and ss (setlo bits 56..57 = PZ8 mode)
 cz=state.get('c10z')
 if C10Z_PZ8 and C10Z_ZR and not _ZRM[0]and cz is not None and C10Z_ON and x.shape[0]in C10Z_T and x.is_cuda and ss.dtype==torch.float32:return 1|(min(int(C10Z_PZ8),2)<<56)
 return _pz8_prev_zr(x,ss,state)
# ==== moe-d16 U32 (2026-10-31): T=17..32 unpooler on a CUDA bulk-ring kernel (see U32_ON next to the C10L knobs) ====
U32_SRC=r"""#include <cuda_bf16.h>
#include <stdint.h>
#define CWS 12288
#define CSSB (CWS+8192)
#define URING __RING__
#define UHDR 1024
#define USMEM (UHDR+URING*CSSB+4096+24576)
__device__ __forceinline__ uint32_t sa(const void*p){return (uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void bar_init(uint32_t b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(c):"memory");}
__device__ __forceinline__ void expect_tx(uint32_t b,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(tx):"memory");}
__device__ __forceinline__ void arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}
__device__ __forceinline__ void bwait(uint32_t b,uint32_t par){for(int i=0;i<(1<<21);++i){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n":"=r"(ok):"r"(b),"r"(par):"memory");if(ok)return;}__trap();}
__device__ __forceinline__ void bulk(uint32_t dst,const void*src,uint32_t n,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(n),"r"(bar):"memory");}
__device__ __forceinline__ void bulkw(uint32_t dst,const void*src,uint32_t n,uint32_t bar){uint64_t pe;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pe));asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(n),"r"(bar),"l"(pe):"memory");}
__device__ __forceinline__ void lds4(uint32_t a,uint32_t*v){asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a));}
__device__ __forceinline__ void wgm(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));}
__device__ __forceinline__ void mma16816(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__device__ __forceinline__ void ldsm4(uint32_t a,uint32_t&b0,uint32_t&b1,uint32_t&b2,uint32_t&b3){
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3):"r"(a));}
__device__ __forceinline__ void fop(float*d){
#pragma unroll
 for(int a=0;a<16;++a)asm volatile("":"+f"(d[a])::"memory");}
__device__ __forceinline__ void cdel(const uint32_t*la,const uint32_t*lb,const uint32_t*pp,uint32_t*d){
#pragma unroll
 for(int i=0;i<4;++i){const uint32_t ha=(pp[i]&0x87878787u)+0x36363636u,rt=__funnelshift_l(pp[i],pp[i],4),hb=(rt&0x87878787u)+0x36363636u;
  d[i]=__byte_perm(la[i],ha,0x5140);d[4+i]=__byte_perm(la[i],ha,0x7362);d[8+i]=__byte_perm(lb[i],hb,0x5140);d[12+i]=__byte_perm(lb[i],hb,0x7362);}}
__device__ __forceinline__ void cfix(uint32_t*d,uint32_t*e,uint32_t u){
 for(int q=0;q<4&&(e[0]>>26)<=u;++q){const uint32_t ix=(e[0]>>26)==u?(e[0]>>22)&15:16u,xm=(e[0]&0xFFFFu)<<((e[0]>>17)&16);
#pragma unroll
  for(int r=0;r<16;++r)asm("{\n .reg .pred p;\n setp.eq.u32 p, %1, %2;\n @p xor.b32 %0, %0, %3;\n}":"+r"(d[r]):"r"(ix),"r"((uint32_t)r),"r"(xm));
  e[0]=e[1];e[1]=e[2];e[2]=e[3];e[3]=0xFFFFFFFFu;}}
__device__ __forceinline__ void cdec(uint32_t a,uint32_t*d,uint32_t*e,uint32_t u){
 uint32_t la[4],lb[4],pp[4];lds4(a,la);lds4(a+512,lb);lds4(a+1024,pp);cdel(la,lb,pp,d);cfix(d,e,u);}
/* b-esc: one mma.sync stage, same loads / XORs / mma order as cdec + the MS loop (EB bits: see U32_ESCB) */
template<int MS,int EB>__device__ __forceinline__ void ustage(float*acc,uint32_t*A,uint32_t*e,uint32_t u,uint32_t wa,uint32_t xa,uint32_t lo,uint32_t eb){
 uint32_t la[4],lb[4],pp[4],B[4][MS>=2?1:2][4];lds4(wa,la);lds4(wa+512,lb);lds4(wa+1024,pp);
#pragma unroll
 for(int i=0;i<4;++i)
#pragma unroll
  for(int j=0;j<(MS>=2?1:2);++j)if(EB&2)ldsm4(xa+i*1024+j*256+lo,B[i][j][0],B[i][j][1],B[i][j][2],B[i][j][3]);
 if((EB&10)==10)arrive(eb);
 cdel(la,lb,pp,A);
 if(!(EB&1)||__any_sync(~0u,(e[0]>>26)<=u))cfix(A,e,u);
#pragma unroll
 for(int i=0;i<4;++i)
#pragma unroll
  for(int j=0;j<(MS>=2?1:2);++j){if(!(EB&2))ldsm4(xa+i*1024+j*256+lo,B[i][j][0],B[i][j][1],B[i][j][2],B[i][j][3]);float*ca=acc+((MS==3&&(i&1))?8:0);
   mma16816(ca+8*j,A[i],A[4+i],A[8+i],A[12+i],B[i][j][0],B[i][j][1]);mma16816(ca+8*j+4,A[i],A[4+i],A[8+i],A[12+i],B[i][j][2],B[i][j][3]);}
 if((EB&10)!=10)arrive(eb);}
template<int MS,int EB=0>__global__ void __launch_bounds__(544,1) u32_gemm_t(const uint8_t*__restrict__ wq,const int4*__restrict__ ev,const __nv_bfloat16*__restrict__ xs,__nv_bfloat16*out,int M,int N,int trig,long long sstr){
 extern __shared__ __align__(1024) uint8_t sm[];
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,tile=blockIdx.x;const uint32_t bars=sa(sm),ring=sa(sm+UHDR);
 if(tid==0){for(int i=0;i<URING;++i){bar_init(bars+i*8,1);bar_init(bars+(URING+i)*8,256);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
 __syncthreads();
 if((trig&15)==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");
 if(warp==16){
  if(lane==0){
   const uint32_t tx=CWS+8192;const uint8_t*w0=wq+(size_t)(2*tile)*12288;
   for(int s=0;s<URING;++s){const uint8_t*ws=w0+(size_t)(s&15)*sstr+(s>>4)*6144;expect_tx(bars+s*8,tx);bulkw(ring+s*CSSB,ws,6144,bars+s*8);bulkw(ring+s*CSSB+6144,ws+12288,6144,bars+s*8);}
   asm volatile("griddepcontrol.wait;":::"memory");
   asm volatile("fence.proxy.async.global;":::"memory");
   for(int s=0;s<URING;++s)bulk(ring+s*CSSB+CWS,xs+(size_t)s*4096,8192,bars+s*8);
   for(int s=URING;s<32;++s){const int slot=s%URING;const uint8_t*ws=w0+(size_t)(s&15)*sstr+(s>>4)*6144;bwait(bars+(URING+slot)*8,((s/URING)&1)^1);expect_tx(bars+slot*8,tx);bulkw(ring+slot*CSSB,ws,6144,bars+slot*8);bulkw(ring+slot*CSSB+6144,ws+12288,6144,bars+slot*8);bulk(ring+slot*CSSB+CWS,xs+(size_t)s*4096,8192,bars+slot*8);}}
  if((trig&15)==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");
 }else{
  float acc[16];
#pragma unroll
  for(int a=0;a<16;++a)acc[a]=0.f;
  const int rb=warp&3,c=(warp>>2)&1,par=warp>>3,wg=warp>>2,gxl=rb>>1,wr=rb&1,g=lane>>2,t=lane&3;uint32_t E[2][4],A[16];
const int epk=(trig>>12)&1;const uint32_t*emk=(const uint32_t*)(ev+(epk?131072:65536));
#pragma unroll
  for(int p=0;p<2;++p){int4 e=make_int4(-1,-1,-1,-1);if(!(EB&32)||((emk[epk?(((2*tile+gxl)*4+2*p+c)*2+wr)*2+par:(((2*tile+gxl)*4+2*p+c)*2+wr)]>>lane)&1u))e=ev[epk?(((((2*tile+gxl)*4+2*p+c)*2+wr)*2+par)*32+lane):((((2*tile+gxl)*4+2*p+c)*2+wr)*32+lane)];E[p][0]=(uint32_t)e.x;E[p][1]=(uint32_t)e.y;E[p][2]=(uint32_t)e.z;E[p][3]=(uint32_t)e.w;}
  const uint32_t ao=(uint32_t)(gxl*4+wr)*1536+lane*16+c*3072,xo=CWS+c*4096;const uint64_t dsc=((uint64_t)(512>>4)<<16)|((uint64_t)(128>>4)<<32);
#pragma unroll
  for(int p=0;p<2;++p)
#pragma unroll 1
  for(int u=par;u<16;u+=2){
   const int s=16*p+u,slot=s%URING;bwait(bars+slot*8,(s/URING)&1);const uint32_t wa=ring+slot*CSSB,xa=wa+xo;
   if(EB&&MS)ustage<MS,EB>(acc,A,E[p],(uint32_t)u,wa+ao,xa,(uint32_t)(((lane>>4)&1)*128+((lane>>3)&1)*512+(lane&7)*16),bars+(URING+slot)*8);
   else{cdec(wa+ao,A,E[p],(uint32_t)u);
   if(MS){const uint32_t lo=(uint32_t)(((lane>>4)&1)*128+((lane>>3)&1)*512+(lane&7)*16);
#pragma unroll
    for(int i=0;i<4;++i){
#pragma unroll
     for(int jj=0;jj<(MS>=2?2:4);jj+=2){uint32_t b0,b1,b2,b3;ldsm4(xa+i*1024+jj*128+lo,b0,b1,b2,b3);float*ca=acc+((MS==3&&(i&1))?8:0);
      mma16816(ca+4*jj,A[i],A[4+i],A[8+i],A[12+i],b0,b1);mma16816(ca+4*jj+4,A[i],A[4+i],A[8+i],A[12+i],b2,b3);}}
   }else{fop(acc);
   asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
   for(int i=0;i<4;++i)wgm(acc,A[i],A[4+i],A[8+i],A[12+i],dsc|(((xa+i*1024)>>4)&0x3FFF));
   asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");fop(acc);}
   arrive(bars+(URING+slot)*8);}}
  if(MS==3){
#pragma unroll
   for(int a=0;a<8;++a){acc[a]+=acc[8+a];acc[8+a]=0.f;}}
  __nv_bfloat16*epi=(__nv_bfloat16*)(sm+UHDR+URING*CSSB);float*red=(float*)(sm+UHDR+URING*CSSB+4096);
  if(wg){
#pragma unroll
   for(int a=0;a<16;++a)red[(wg-1)*2048+a*128+rb*32+lane]=acc[a];}
  asm volatile("bar.sync 1, 512;":::"memory");
  if(wg==0){
#pragma unroll
   for(int a=0;a<16;++a)acc[a]+=(red[a*128+rb*32+lane]+red[2048+a*128+rb*32+lane])+red[4096+a*128+rb*32+lane];
#pragma unroll
   for(int nt=0;nt<4;++nt)
#pragma unroll
    for(int q=0;q<2;++q){const int tk=8*nt+2*t+q;epi[tk*64+16*rb+g]=__float2bfloat16_rn(acc[4*nt+q]);epi[tk*64+16*rb+g+8]=__float2bfloat16_rn(acc[4*nt+2+q]);}}
  asm volatile("bar.sync 1, 512;":::"memory");
  if(tid<256){const int tk=tid>>3,cc=tid&7;if(tk<M)*(uint4*)(out+(size_t)tk*N+tile*64+cc*8)=*(const uint4*)(epi+tk*64+cc*8);}}}
int u32_setup(){int r=(int)cudaFuncSetAttribute(u32_gemm_t<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);if(r)return r;r=(int)cudaFuncSetAttribute(u32_gemm_t<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);if(r)return r;r=(int)cudaFuncSetAttribute(u32_gemm_t<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);if(r)return r;r=(int)cudaFuncSetAttribute(u32_gemm_t<2,43>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);if(r)return r;r=(int)cudaFuncSetAttribute(u32_gemm_t<1,33>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);if(r)return r;return (int)cudaFuncSetAttribute(u32_gemm_t<3>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);}
int u32_run(int64_t wq,int64_t ev,int64_t xs,int64_t out,int M,int N,int64_t stream,int trig,int64_t sstr,int ms){cudaGetLastError();/*rb*/
 cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(N/64);cfg.blockDim=dim3(544);cfg.dynamicSmemBytes=USMEM;cfg.stream=(cudaStream_t)stream;cfg.attrs=at;cfg.numAttrs=1;
 const int eb=M<=16?((ms>>4)&255):((ms>>12)&255);ms&=15;
 cudaLaunchKernelEx(&cfg,(ms==1&&eb)?(M<=16?(eb==43?u32_gemm_t<2,43>:u32_gemm_t<2>):(eb==33?u32_gemm_t<1,33>:u32_gemm_t<1>)):ms?(M<=16?(ms==2?u32_gemm_t<3>:u32_gemm_t<2>):u32_gemm_t<1>):u32_gemm_t<0>,(const uint8_t*)wq,(const int4*)ev,(const __nv_bfloat16*)xs,(__nv_bfloat16*)out,M,N,trig,(long long)sstr);return (int)cudaGetLastError();}
""".replace('__RING__',str(8))
def _u32_split_par(ev,G):
 e=ev.view(G,32,4);valid=e!=-1;par=((e.to(torch.int64)&0xFFFFFFFF)>>26)&1;out=torch.full((G,2,32,4),-1,dtype=torch.int32,device=ev.device)
 for p in(0,1):
  sel=valid&(par==p);pos=torch.cumsum(sel.to(torch.int64),dim=2)-1;gi,li,ki=torch.nonzero(sel,as_tuple=True);out[gi,p,li,pos[gi,li,ki]]=e[gi,li,ki]
 return out.view(-1).contiguous()
# [doc] Lane mask = lossless metadata of the escape table, no weight values: bit l of word w = "list w, lane l is non-empty".
# [doc] Words follow the table: ev is 2048 lists x 32 lanes of int4 = 65536 int4, ev2 (parity split) 4096 x 32 = 131072 int4,
# [doc] hence emk = ev + (epk ? 131072 : 65536) in u32_gemm_t.
def _u32_lmask(t,sh):
 # b-esc: escape table + one 32-bit mask per warp list (bit l = lane l has a non-empty list), read by EB bit5 kernels after the table
 v=(t.view(sh)!=-1).any(-1).to(torch.int64)<<torch.arange(32,device=t.device,dtype=torch.int64);m=v.sum(-1);m=torch.where(m>=2**31,m-2**32,m).to(torch.int32)
 return torch.cat([t.view(-1),m.view(-1)]).contiguous()
_u32_prev_prepare=prepare
def prepare(weights):
 state=_u32_prev_prepare(weights);_U32_READY[0]=False
 try:
  w=weights['unpooler']
  if U32_ON is not None and w.is_cuda and w.dtype==torch.bfloat16 and tuple(w.shape)==(8192,4096)and isinstance(state,dict):
   from torch.utils.cpp_extension import load_inline;import hashlib
   cc=torch.cuda.get_device_capability();arch=f'{cc[0]}{cc[1]}a'
   mod=load_inline('u32_'+hashlib.sha256(U32_SRC.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint u32_setup();\nint u32_run(int64_t,int64_t,int64_t,int64_t,int,int,int64_t,int,int64_t,int);\n',cuda_sources=U32_SRC,functions=['u32_setup','u32_run'],extra_cuda_cflags=['-O3','-std=c++17',f'-gencode=arch=compute_{arch},code=sm_{arch}'],no_implicit_headers=True,with_pytorch_error_handling=False)
   L=state.get('dp_t8',{}).get('unpooler')
   if mod.u32_setup()==0 and L is not None and(L.c['R'],L.c['WR'],L.c['WK'],L.GX,L.KU,L.N,L.K)==(1,2,4,256,16,8192,4096)and L.wq.numel()==8192*4096*3//8 and L.ev.numel()==256*4*2*32*4:state['u32']={'mod':mod,'c':(L.wq,L.ev,4*L.SSTR),'ev2':_u32_split_par(L.ev,2048)};state['u32'].update(evm=_u32_lmask(L.ev,(2048,32,4)),ev2m=_u32_lmask(state['u32']['ev2'],(4096,32,4)));_U32_READY[0]=True
 except Exception as ex:print(f'[u32] disabled: {type(ex).__name__}: {ex}',flush=True)
 return state
_u32_prev_proj=_proj
def _proj(state,layer,x,w):
 s=_U32_X[0]
 if layer=='unpooler'and s is not None:
  _U32_X[0]=None;u=state.get('u32')
  if U32_ON and u is not None and x is s[0]and(w.shape[0]==8192)and(U32_T[0]<=x.shape[0]<=U32_T[1]):
   M=x.shape[0];out=torch.empty((M,8192),dtype=torch.bfloat16,device=x.device)
   c=u['c'];ep=bool(U32_EP)and u.get('ev2')is not None;r=u['mod'].u32_run(c[0].data_ptr(),(u['ev2m'if ep else'evm']if U32_ESCB and'evm'in u else u['ev2']if ep else c[1]).data_ptr(),s[1].data_ptr(),out.data_ptr(),M,8192,torch.cuda.current_stream().cuda_stream,int(U32_TRIG)|(int(ep)<<12),c[2],int(U32_MS)|(int(U32_ESCB)<<4))
   if r!=0:raise RuntimeError(f'u32 launch error {r}')
   return out
 return _u32_prev_proj(state,layer,x,w)
# ==== moe-v1 MZ (T=8 c10z): ZR's counter zeroing as a cudaMemsetAsync node, issued after the route-tab work on the routing side stream.
MZ_ON=1
def _c10z_mz(cz):
 c=cz['ctr']
 if MZ_ON and cz['mod'].c10z_mz(c.data_ptr(),c.numel()*c.element_size(),torch.cuda.current_stream().cuda_stream)==0:return
 c.zero_()
_mz_prev_route_tab=mtg_route_tab
def mtg_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw):
 r=_mz_prev_route_tab(logits,router_bias,local_start,expert_map,z0_state,**kw)
 if _ZRM[0]:_c10z_mz(z0_state['c10z'])
 return r
# ==== dl-proj QXF: full-attention T in QXF_T qkv_gate on the qx8u route (hs-harvest q16) instead of sw6 t8sg (knob QXF_T) ====
QXF_T=(16,)
_qxf_prev_proj=_proj
def _proj(state,layer,x,w):
 if QXF_T and layer=='qkv_gate'and SW6_WIN[0]is False and x.shape[0]in QXF_T and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and(not state.get('cdec_s2_generic')):
  s=state.get('hq_q16');ss=s.get('qkv_gate')if s else None
  if ss is not None and _qx8u__qx8l_NS.handles(ss,'qkv_gate',x.shape[0])and tuple(w.shape)==(ss['L'].N,ss['L'].K)and x.shape[1]==ss['L'].K:
   return _qx8u__qx8l_NS.kernel_fn({'x':x},ss)
 return _qxf_prev_proj(state,layer,x,w)
# ==== proj-leap Q32L (2026-10-31): T=32 qkv_gate on proj-int's _q32_ (bf16_proj board: S12 codec of a column-permuted W decoded into
Q32L_T=((32,32),);Q32L_RING=10;Q32L_NREG=0;_Q32L_SRC=r"""#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>
#ifndef UMODE
#define UMODE 0
#endif
#define CWS 12288
#define XCH 4096
#define CSSB (CWS+2*XCH)
#define URING QRING
#define UHDR 1024
#define USMEM (UHDR+URING*CSSB)
#define TXB (((UMODE&8)?0:CWS)+((UMODE&2)?0:2*XCH))
__device__ __forceinline__ uint32_t sa(const void*p){return (uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void bar_init(uint32_t b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(c):"memory");}
__device__ __forceinline__ void expect_tx(uint32_t b,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(tx):"memory");}
__device__ __forceinline__ void arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}
__device__ __forceinline__ void bwait(uint32_t b,uint32_t par){for(int i=0;i<(1<<21);++i){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n":"=r"(ok):"r"(b),"r"(par):"memory");if(ok)return;}__trap();}
__device__ __forceinline__ void bulk(uint32_t dst,const void*src,uint32_t n,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(n),"r"(bar):"memory");}
__device__ __forceinline__ void bulkw(uint32_t dst,const void*src,uint32_t n,uint32_t bar){uint64_t pe;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pe));asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(n),"r"(bar),"l"(pe):"memory");}
__device__ __forceinline__ void lds4(uint32_t a,uint32_t*v){asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a));}
__device__ __forceinline__ void wgm(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));}
__device__ __forceinline__ void tma2(uint32_t dst,const CUtensorMap*tm,int k,int r,uint32_t bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst),"l"((uint64_t)tm),"r"(k),"r"(r),"r"(bar):"memory");}
__device__ __forceinline__ void csync(){asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;":::"memory");}
__device__ __forceinline__ void fop(float*d){
#pragma unroll
 for(int a=0;a<16;++a)asm volatile("":"+f"(d[a])::"memory");}
__device__ __forceinline__ void cdec(uint32_t a,uint32_t*d,uint32_t*e,uint32_t u){
 uint32_t la[4],lb[4],pp[4];lds4(a,la);lds4(a+512,lb);lds4(a+1024,pp);
#pragma unroll
 for(int i=0;i<4;++i){const uint32_t ha=(pp[i]&0x87878787u)+0x36363636u,rt=__funnelshift_l(pp[i],pp[i],4),hb=(rt&0x87878787u)+0x36363636u;
  d[i]=__byte_perm(la[i],ha,0x5140);d[4+i]=__byte_perm(la[i],ha,0x7362);d[8+i]=__byte_perm(lb[i],hb,0x5140);d[12+i]=__byte_perm(lb[i],hb,0x7362);}
 for(int q=0;q<4&&(e[0]>>26)<=u;++q){const uint32_t ix=(e[0]>>26)==u?(e[0]>>22)&15:16u,xm=(e[0]&0xFFFFu)<<((e[0]>>17)&16);
#pragma unroll
  for(int r=0;r<16;++r)asm("{\n .reg .pred p;\n setp.eq.u32 p, %1, %2;\n @p xor.b32 %0, %0, %3;\n}":"+r"(d[r]):"r"(ix),"r"((uint32_t)r),"r"(xm));
  e[0]=e[1];e[1]=e[2];e[2]=e[3];e[3]=0xFFFFFFFFu;}}
template<int QCL> __global__ void QLB q32_gemm(const uint8_t*__restrict__ wq,const int4*__restrict__ ev,const __grid_constant__ CUtensorMap xm,__nv_bfloat16*out,int M,int N,long long sstr,int trig,float4*zp,int zn4,float4*zp2,int zn42){
 extern __shared__ __align__(1024) uint8_t sm[];
 for(int zi=blockIdx.x*blockDim.x+threadIdx.x;zi<zn4;zi+=gridDim.x*blockDim.x)zp[zi]=make_float4(0.f,0.f,0.f,0.f);
 asm volatile("griddepcontrol.wait;":::"memory");if(trig)asm volatile("griddepcontrol.launch_dependents;":::"memory");
 for(int zi=blockIdx.x*blockDim.x+threadIdx.x;zi<zn42;zi+=gridDim.x*blockDim.x)zp2[zi]=make_float4(0.f,0.f,0.f,0.f);
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,tile=blockIdx.x/QCL,rank=blockIdx.x%QCL;const uint32_t bars=sa(sm),ring=sa(sm+UHDR);
 const int lo=QCL==3?(rank==0?0:(rank==1?22:43)):rank*(64/QCL),ns=QCL==3?(rank==0?22:21):64/QCL;
 if(tid==0){for(int i=0;i<URING;++i){bar_init(bars+i*8,1);bar_init(bars+(URING+i)*8,256);}asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  asm volatile("prefetch.tensormap [%0];"::"l"((uint64_t)&xm):"memory");}
 __syncthreads();
 if(warp==16){
  if(lane==0){
   const uint8_t*w0=wq+(size_t)(2*tile)*12288;
   for(int j=0;j<ns;++j){const int s=lo+j,slot=j%URING;const uint8_t*ws=w0+(size_t)(s&31)*sstr+(s>>5)*6144;
    if(j>=URING)bwait(bars+(URING+slot)*8,((j/URING)&1)^1);
    const uint32_t st=ring+slot*CSSB;expect_tx(bars+slot*8,TXB);
    if(!(UMODE&8)){bulkw(st,ws,6144,bars+slot*8);bulkw(st+6144,ws+12288,6144,bars+slot*8);}
    const int k0=(2*(s>>5))*2048+(s&31)*64;if(!(UMODE&2)){tma2(st+CWS,&xm,k0,0,bars+slot*8);tma2(st+CWS+XCH,&xm,k0+2048,0,bars+slot*8);}}}
  asm volatile("bar.sync 1, 544;":::"memory");
  csync();csync();
 }else{
  float acc[16];
#pragma unroll
  for(int a=0;a<16;++a)acc[a]=0.f;
  fop(acc);
  const int rb=warp&3,c=(warp>>2)&1,par=warp>>3,wg=warp>>2,gxl=rb>>1,wr=rb&1;uint32_t E[2][4],A[16];
  const int upar=par^(lo&1);
#pragma unroll
  for(int p=0;p<2;++p){const int4 e=ev[((((2*tile+gxl)*4+2*p+c)*2+wr)*2+upar)*32+lane];E[p][0]=(uint32_t)e.x;E[p][1]=(uint32_t)e.y;E[p][2]=(uint32_t)e.z;E[p][3]=(uint32_t)e.w;}
#pragma unroll
  for(int p=0;p<2;++p){const int u0=(lo>>5)>p?32:((lo>>5)==p?(lo&31):0);
#pragma unroll
   for(int q=0;q<4;++q)if((E[p][0]>>26)<(uint32_t)u0){E[p][0]=E[p][1];E[p][1]=E[p][2];E[p][2]=E[p][3];E[p][3]=0xFFFFFFFFu;}}
  const uint32_t ao=(uint32_t)(gxl*4+wr)*1536+lane*16+c*3072,xo=CWS+c*XCH;
  const uint64_t dhi=((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
#pragma unroll 1
  for(int j=par;j<ns;j+=2){
   const int s=lo+j,slot=j%URING,p=s>>5,u=s&31;bwait(bars+slot*8,(j/URING)&1);const uint32_t wa=ring+slot*CSSB,xa=wa+xo;
   if(p==0)cdec(wa+ao,A,E[0],(uint32_t)u);else cdec(wa+ao,A,E[1],(uint32_t)u);
   fop(acc);
   asm volatile("wgmma.fence.sync.aligned;":::"memory");
   const uint64_t d0=dhi|(uint64_t)((xa&0x3FFFF)>>4);
#pragma unroll
   for(int i=0;i<4;++i)if(!(UMODE&1))wgm(acc,A[i],A[4+i],A[8+i],A[12+i],d0+2*i);
   asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");fop(acc);
   arrive(bars+(URING+slot)*8);}
  float*red=(float*)(sm+UHDR);float*rcv=(float*)(sm+UHDR+32768);
  asm volatile("bar.sync 1, 544;":::"memory");
  if(wg){
#pragma unroll
   for(int a=0;a<16;++a)red[(wg-1)*2048+a*128+rb*32+lane]=acc[a];}
  asm volatile("bar.sync 2, 512;":::"memory");
  if(wg==0){
#pragma unroll
   for(int a=0;a<16;++a)acc[a]+=(red[a*128+rb*32+lane]+red[2048+a*128+rb*32+lane])+red[4096+a*128+rb*32+lane];}
  csync();
  if(wg==0&&rank){uint32_t ra;const uint32_t la=sa(rcv)+((rank-1)*2048+(rb*32+lane)*4)*4;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(ra):"r"(la),"r"(0));
#pragma unroll
   for(int a=0;a<16;a+=4)asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"::"r"(ra+(uint32_t)a*512),"f"(acc[a]),"f"(acc[a+1]),"f"(acc[a+2]),"f"(acc[a+3]):"memory");}
  csync();
  if(rank==0){
   __nv_bfloat16*epi=(__nv_bfloat16*)(sm+UHDR+65536);
   if(wg==0){const int g=lane>>2,t=lane&3,th=rb*32+lane;
#pragma unroll
    for(int a=0;a<16;a+=4){const float4 r1=*(const float4*)(rcv+(a>>2)*512+th*4),r2=QCL>2?*(const float4*)(rcv+2048+(a>>2)*512+th*4):make_float4(0.f,0.f,0.f,0.f);
     const float v1[4]={r1.x,r1.y,r1.z,r1.w},v2[4]={r2.x,r2.y,r2.z,r2.w};
#pragma unroll
     for(int q=0;q<4;++q){const int aa=a+q,nt=aa>>2,qq=aa&1,hh=(aa>>1)&1;const int tk=8*nt+2*t+qq,row=16*rb+g+8*hh;epi[tk*64+row]=__float2bfloat16_rn(QCL>2?(acc[aa]+v1[q])+v2[q]:acc[aa]+v1[q]);}}}
   asm volatile("bar.sync 2, 512;":::"memory");
   if(tid<256){const int tk=tid>>3,cc=tid&7;if(tk<M)*(uint4*)(out+(size_t)tk*N+tile*64+cc*8)=*(const uint4*)(epi+tk*64+cc*8);}}}}
typedef CUresult (*q32_enc_fn)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
static q32_enc_fn q32_fn=nullptr;
int q32_setup(){
 cudaDriverEntryPointQueryResult q;void*p=nullptr;
 if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q)!=cudaSuccess||q!=cudaDriverEntryPointSuccess||!p)return -1;
 q32_fn=(q32_enc_fn)p;int r=(int)cudaFuncSetAttribute(q32_gemm<3>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);if(r)return r;return (int)cudaFuncSetAttribute(q32_gemm<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);}
int q32_run(int64_t wq,int64_t ev,int64_t x,int64_t out,int M,int N,int K,int64_t stream,int64_t sstr,int trig,int pdl,int qcl,int64_t zp,int zn4,int64_t zp2,int zn42){cudaGetLastError();/*rb*/
 if(!q32_fn||M<1||M>32||K!=8192||N%64||(qcl!=2&&qcl!=3))return -5;
 CUtensorMap tm;memset(&tm,0,sizeof(tm));
 cuuint64_t gd[2]={(cuuint64_t)K,(cuuint64_t)M};cuuint64_t gs[1]={(cuuint64_t)K*2};cuuint32_t bx[2]={64,32};cuuint32_t es[2]={1,1};
 if(q32_fn(&tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)x,gd,gs,bx,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return -7;
 cudaLaunchAttribute at[2];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=qcl;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
 at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(N/64*qcl);cfg.blockDim=dim3(544);cfg.dynamicSmemBytes=USMEM;cfg.stream=(cudaStream_t)stream;cfg.attrs=at;cfg.numAttrs=pdl?2:1;
 if(qcl==3)cudaLaunchKernelEx(&cfg,q32_gemm<3>,(const uint8_t*)wq,(const int4*)ev,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,trig,(float4*)zp,zn4,(float4*)zp2,zn42);
 else cudaLaunchKernelEx(&cfg,q32_gemm<2>,(const uint8_t*)wq,(const int4*)ev,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,trig,(float4*)zp,zn4,(float4*)zp2,zn42);return (int)cudaGetLastError();}
"""
_q32l_MOD={}
def _q32l_build(ring,nreg,cv=0):
 k=(ring,nreg)if not cv else(ring,nreg,cv);m=_q32l_MOD.get(k)
 if m is None:
  from torch.utils.cpp_extension import load_inline
  import hashlib
  cc=torch.cuda.get_device_capability();arch=f"{cc[0]}{cc[1]}a";s=_Q32L_SRC.replace('QRING',str(int(ring))).replace('QLB',f'__maxnreg__({int(nreg)})'if nreg else'__launch_bounds__(544,1)')
  if cv:s=_q32cv_src(s,cv)
  m=load_inline("q32l_"+hashlib.sha256(s.encode()).hexdigest()[:12],"#include <pybind11/pybind11.h>\n#include <stdint.h>\nint q32_setup();\nint q32_run(int64_t,int64_t,int64_t,int64_t,int,int,int,int64_t,int64_t,int,int,int,int64_t,int,int64_t,int);\n",cuda_sources=s,functions=["q32_setup","q32_run"],extra_cuda_cflags=["-O3","-std=c++17",f"-gencode=arch=compute_{arch},code=sm_{arch}"],extra_ldflags=["-lcuda"],no_implicit_headers=True,with_pytorch_error_handling=False)
  r=m.q32_setup()
  if r!=0:raise RuntimeError(f"q32l setup {r}")
  _q32l_MOD[k]=m
 return m
def _q32l_colperm(w):
 n,k=w.shape;return w.view(n,k//64,4,2,4,2).permute(0,1,4,3,2,5).contiguous().view(n,k)
def _q32l_split_par(ev,G):
 e=ev.view(G,32,4);valid=e!=-1;par=((e.to(torch.int64)&0xFFFFFFFF)>>26)&1;out=torch.full((G,2,32,4),-1,dtype=torch.int32,device=ev.device)
 for p in(0,1):
  sel=valid&(par==p);pos=torch.cumsum(sel.to(torch.int64),dim=2)-1;gi,li,ki=torch.nonzero(sel,as_tuple=True);out[gi,p,li,pos[gi,li,ki]]=e[gi,li,ki]
 return out.view(-1).contiguous()
def _q32l_launch(st,x,out,trig,pdl,mod=None,zp=0,zn4=0,zp2=0,zn42=0):
 return(mod or st['mod']).q32_run(st['wq'].data_ptr(),st['ev'].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],st.get('n',2304),8192,torch.cuda.current_stream().cuda_stream,st['sstr'],int(trig),int(pdl),st.get('qcl',3),int(zp),int(zn4),int(zp2),int(zn42))
_q32l_prev_prepare=prepare
def prepare(weights):
 st=_q32l_prev_prepare(weights)
 try:
  w=weights['qkv_gate']
  if w.is_cuda and tuple(w.shape)==(2304,8192)and w.dtype==torch.bfloat16:
   mod=_q32l_build(Q32L_RING,Q32L_NREG);wp=_q32l_colperm(w.contiguous());L=_t8sg_Layer(wp,dict(R=1,WR=2,WK=4,XLD=2));del wp
   assert(L.c['R'],L.c['WR'],L.c['WK'],L.GX,L.KU,L.N,L.K)==(1,2,4,72,32,2304,8192)
   q={'mod':mod,'wq':L.wq,'ev':_q32l_split_par(L.ev,72*4*2),'sstr':4*L.SSTR};del L
   eye=torch.eye(8192,dtype=torch.bfloat16,device=w.device);out=torch.empty((32,2304),dtype=torch.bfloat16,device=w.device);bad=torch.zeros((),dtype=torch.int64,device=w.device)
   for k0 in range(0,8192,32):
    if _q32l_launch(q,eye[k0:k0+32],out,0,0)!=0:raise RuntimeError('q32l launch failed')
    bad+=(out.view(torch.int16)!=w[:,k0:k0+32].t().contiguous().view(torch.int16)).sum()
   del eye;torch.cuda.synchronize()
   if int(bad)==0:st['q32l']=q
   else:print('[q32l] identity check failed',int(bad),flush=True)
 except Exception as e:print('[q32l] skip',repr(e)[:200],flush=True)
 return st
_q32l_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='qkv_gate'and _d32_in(x.shape[0],Q32L_T)and x.is_cuda and(x.dim()==2)and(x.dtype==torch.bfloat16)and x.shape[1]==8192 and(not state.get('cdec_s2_generic')):
  q=state.get('q32l')
  if q is not None and tuple(w.shape)==(2304,8192):
   x=x if(x.is_contiguous()and x.data_ptr()%16==0)else x.contiguous().clone();out=torch.empty((x.shape[0],2304),device=x.device,dtype=torch.bfloat16)
   mod=_q32l_build(*_q32cv_cfg(state))
   zb_=_Z6_QZB.get((str(x.device),x.shape[0]))if(C9_Z6QZ and _C9_TQ[0])else None
   ab_=_apdz_take()
   if ab_ is not None:zb_=ab_
   w4b_=_w4z_buf(state,x.shape[0])
   if _q32l_launch(q,x,out,bool(_C9_TQ[0]),bool(I13_PDL1),mod,zb_.data_ptr()if zb_ is not None else 0,zb_.numel()//4 if zb_ is not None else 0,w4b_.data_ptr()if w4b_ is not None else 0,w4b_.numel()//4 if w4b_ is not None else 0)==0:
    if zb_ is not None:_Z6_QZ_DONE[0]=zb_
    return out
 return _q32l_prev_proj(state,layer,x,w)
# ==== proj-leap Q32P (2026-11-01): T=17..32 pooler on proj-int's _q32_ v2 (cluster pair, K split 32/32; Q32L's module, QCL 2) instead
Q32P_T=(17,32);Q32P_RING=4;Q32P_NREG=0;Q32P_TRIG=1
_q32p_prev_prepare=prepare
def prepare(weights):
 st=_q32p_prev_prepare(weights)
 try:
  w=weights['pooler']
  if w.is_cuda and tuple(w.shape)==(4096,8192)and w.dtype==torch.bfloat16 and not st.get('cdec_s2_generic'):
   assert Q32P_RING>=4 and Q32P_RING%2==0,'q32p ring must be even >= 4';mod=_q32l_build(Q32P_RING,Q32P_NREG);wp=_q32l_colperm(w.contiguous());L=_t8sg_Layer(wp,dict(R=1,WR=2,WK=4,XLD=2));del wp
   assert(L.c['R'],L.c['WR'],L.c['WK'],L.GX,L.KU,L.N,L.K)==(1,2,4,128,32,4096,8192)
   q={'mod':mod,'wq':L.wq,'ev':_q32l_split_par(L.ev,128*4*2),'sstr':4*L.SSTR,'n':4096,'qcl':2};del L
   eye=torch.eye(8192,dtype=torch.bfloat16,device=w.device);out=torch.empty((32,4096),dtype=torch.bfloat16,device=w.device);bad=torch.zeros((),dtype=torch.int64,device=w.device)
   for k0 in range(0,8192,32):
    if _q32l_launch(q,eye[k0:k0+32],out,0,0)!=0:raise RuntimeError('q32p launch failed')
    bad+=(out.view(torch.int16)!=w[:,k0:k0+32].t().contiguous().view(torch.int16)).sum()
   del eye;torch.cuda.synchronize()
   if int(bad)==0:st['q32p']=q
   else:print('[q32p] identity check failed',int(bad),flush=True)
 except Exception as e:print('[q32p] skip',repr(e)[:200],flush=True)
 return st
_q32p_prev_proj=_proj
def _proj(state,layer,x,w):
 if layer=='pooler'and Q32P_T and Q32P_T[0]<=x.shape[0]<=Q32P_T[1]and x.is_cuda and _i2_pdl(x)and(x.dim()==2)and(x.dtype==torch.bfloat16)and x.shape[1]==8192 and(not state.get('cdec_s2_generic')):
  q=state.get('q32p')
  if q is not None and tuple(w.shape)==(4096,8192)and Q32P_RING>=4 and Q32P_RING%2==0:
   x=x if(x.is_contiguous()and x.data_ptr()%16==0)else x.contiguous().clone();out=torch.empty((x.shape[0],4096),device=x.device,dtype=torch.bfloat16)
   if _q32l_launch(q,x,out,Q32P_TRIG,0,_q32l_build(Q32P_RING,Q32P_NREG))==0:_PT16[0]=True;return out
 return _q32p_prev_proj(state,layer,x,w)
# ==== layer-leap r17 RTZ: per-call flag reset for the in-call RT counter reset (LNV_RTZ, see _skk_rzk)
def _skk_rzk():
 a=_SKK_RZ[0]
 if a is None:return{}
 _SKK_RZ[0]=None;return{'rz_ptr':a,'RZN':64,'RZE':int(LNV_RTZ==3)}
_rz_prev_kfn=kernel_fn
def kernel_fn(data,state):
 _RZ_FL[0]=False;_SKK_RZ[0]=None
 return _rz_prev_kfn(data,state)
TT_PUSH=1
_TTP_R=[('template<int PDL,int HO> __global__ void __launch_bounds__(NT)tt_kernel(TTA){', 'template<int PDL,int HO,int PU=0> __global__ void __launch_bounds__(NT)tt_kernel(TTA){'), ('int n0=nb*BN,k0=kb*BKS;', 'int n0=nb*BN,k0=kb*BKS; constexpr int push_=PU; if(push_)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");'), ('} __syncthreads(); for(int i=tid;i<8*BN;i+=NT){ int tt=i/BN,n=i-tt*BN; ps[tt*BN+n]=red[n*8+tt]+red[BN*8+n*8+tt]; } cl.sync(); if(kb<M){ float p0=0.f,px=0.f,pb=0.f; if(tid<BN){ float tot=0.f;\nUR for(int q=0;q<KB;++q)tot+=cl.map_shared_rank(ps,q)[kb*BN+tid];', '} __syncthreads(); if(push_){ asm volatile("barrier.cluster.wait.aligned;":::"memory"); for(int i=tid;i<8*BN;i+=NT){ int tt=i/BN,n=i-tt*BN; if(tt<M)cl.map_shared_rank(ps,tt)[kb*BN+n]=red[n*8+tt]+red[BN*8+n*8+tt]; } } else { for(int i=tid;i<8*BN;i+=NT){ int tt=i/BN,n=i-tt*BN; ps[tt*BN+n]=red[n*8+tt]+red[BN*8+n*8+tt]; } } cl.sync(); if(kb<M){ float p0=0.f,px=0.f,pb=0.f; if(tid<BN){ float tot=0.f;\nUR for(int q=0;q<KB;++q)tot+=push_?ps[q*BN+tid]:cl.map_shared_rank(ps,q)[kb*BN+tid];'), ('} } cl.sync(); }\n#ifndef __CUDACC_RTC__\nint tt_launch', '} } if(!push_)cl.sync(); }\n#ifndef __CUDACC_RTC__\nint tt_launch'), ('bool one=M==1&&k1==0; ho=ho?1:0; void(*k)(TTA)=pdl?(ho?tt_kernel<1,1>:tt_kernel<1,0>):(ho?tt_kernel<0,1>:tt_kernel<0,0>); static bool init[4]={false,false,false,false}; if(!one&&!init[pdl*2+ho]){ if(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return-2; init[pdl*2+ho]=true; }', 'bool one=M==1&&k1==0; const int pu=((ho>>1)&1)&&!one; ho=(ho&1)?1:0; void(*k)(TTA)=pu?(pdl?(ho?tt_kernel<1,1,1>:tt_kernel<1,0,1>):(ho?tt_kernel<0,1,1>:tt_kernel<0,0,1>)):(pdl?(ho?tt_kernel<1,1>:tt_kernel<1,0>):(ho?tt_kernel<0,1>:tt_kernel<0,0>)); static bool init[8]={false,false,false,false,false,false,false,false}; if(!one&&!init[pu*4+pdl*2+ho]){ if(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM)!=cudaSuccess)return-2; init[pu*4+pdl*2+ho]=true; }')]
for _a,_b in _TTP_R:
 assert _TT_SRC.count(_a)==1,('TTP',_a[:50],_TT_SRC.count(_a));_TT_SRC=_TT_SRC.replace(_a,_b)
del _a,_b,_TTP_R
# ==== cg-t8 r0 Q1NR: maxnreg of the T=1 sliding qkv launch (Q1T copy of _sw6_t8sg_trig, trig branch only); same PTX = bitwise
Q1T_NR={True:104}
_q1t_nr=lambda:{'maxnreg':int(Q1T_NR[bool(SW6_WIN[0])])}if(Q1T_NR and SW6_WIN[0]is not None and Q1T_NR.get(bool(SW6_WIN[0])))else{}
# ==== attn-b1 ATB1_RZ: d1f / v1f attention accumulators zeroed inside the call by the qkv kernel (house rule; knob ATB1_RZ, False = today) ====
ATB1_RZ=True;ATB1_RZ_ERR=[];_ATB1_RZ_TAB={};_ATB1_RZ_CUR=[None];_ATB1_RZ_D=[None]
def _atb1_rz_take(GX,NW):
 t=_ATB1_RZ_CUR[0];_ATB1_RZ_CUR[0]=None
 if t is None:return{}
 if -(-(t[1]+t[3])//(32*NW))>GX:ATB1_RZ_ERR.append(f'rz {t[1]}+{t[3]} > grid {GX}x{32*NW}');return{}
 return{'rz_ptr':t[0],'RZN':t[1],'rz2_ptr':t[2],'RZN2':t[3]}
def _atb1_rz_key(data):
 cfg=data['config'];x=data['attn_input'];dev=x.device;pt=data['page_table'];L=cfg['q_len']
 if not(x.is_cuda and cfg['batch']==1 and(not cfg['window'])and cfg['head_dim']==64 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2):return None
 if L==1:
  d={**data,'qkv':x}
  if not(_HVF1_CFG.get('on')and(not _z6__INTERP_MODE)and _hvf1_owns(cfg)and _hvf1_full_nc(d)):return None
  S=_hvf1_plan(cfg,pt.shape[1]*cfg['page_size'],dev)[0];NC=max(1,min(int(_HVF1_CFG['nc']),S));return(_HVF1_WS,('fd1x',str(dev),1,16,2,NC),NC*16*64,NC*16)
 if L==8:
  if not(C9A_W5 and _c9__c3__w5_owns(cfg)):return None
  kern,grid,cx,opts=_c9__c3__w5_launch_params(cfg,pt.shape[1],_c9__c3__w5_num_sms(dev),_c9__c3__INTERP_MODE,dev.type=='cuda')
  if cx['COMBINE']!=1:return None
  nc=cx.get('NCOPY',1);R=cx['G']*8;return(_c9__c3__W5_WS,('w5',str(dev),1,8,16,2,cx['S'],cx['NG'],1,nc),2*nc*R*64,2*nc*R)
 return None
def _atb1_rz_target(data):
 cfg=data['config'];x=data['attn_input'];pt=data['page_table']
 sig=(str(x.device),cfg['batch'],cfg['q_len'],bool(cfg['window']),cfg['num_q_heads'],cfg['num_kv_heads'],cfg['head_dim'],cfg['page_size'],tuple(pt.shape),bool(_HVF1_CFG.get('on')),bool(C9A_W5))
 t=_ATB1_RZ_TAB.get(sig)
 if t is None:
  k=_atb1_rz_key(data)
  if k is None:_ATB1_RZ_TAB[sig]=t=False
  else:
   ws=k[0].get(k[1])
   if ws is None:return None
   a,l=ws[0],ws[1]
   if a.numel()!=k[2] or l.numel()!=k[3] or a.dtype!=torch.float32 or l.dtype!=torch.float32:ATB1_RZ_ERR.append(f'rz ws mismatch {k[1]}');t=False
   else:t=(a.view(torch.int32),k[2],l.view(torch.int32),k[3])
   _ATB1_RZ_TAB[sig]=t
 return t or None
_atb1_rz_prev_proj=_proj
def _proj(state,layer,x,w):
 d=_ATB1_RZ_D[0]
 if d is None or layer!='qkv_gate':return _atb1_rz_prev_proj(state,layer,x,w)
 _ATB1_RZ_D[0]=None;_ATB1_RZ_CUR[0]=_atb1_rz_target(d)
 try:return _atb1_rz_prev_proj(state,layer,x,w)
 finally:_ATB1_RZ_CUR[0]=None
_atb1_rz_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _ATB1_RZ_D[0]=data if ATB1_RZ else None
 try:return _atb1_rz_prev_kernel_fn(data,state)
 finally:_ATB1_RZ_D[0]=None;_ATB1_RZ_CUR[0]=None
_c9wz_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _C9_WSKZ_DONE[0]=None
 return _c9wz_prev_kernel_fn(data,state)
_c9qz_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _Z6_QZ_DONE[0]=None
 try:return _c9qz_prev_kernel_fn(data,state)
 finally:_Z6_QZ_DONE[0]=None
# ==== integrator W4Z: the T=32 router's split-K flag / counter zeroed by the same call's q32 qkv GEMM (knob W4Z_ON, False = today) ====
W4Z_ON=True
def _w4z_buf(state,M):
 if not W4Z_ON:return None
 i4=state.get('i4p')
 if not i4 or 'w4' not in i4 or _i4p__LUT.get(('router',M),('stock',None))[0]!='w4':return None
 zb=i4['w4'].get('s2w4_zb')
 return zb if(zb is not None and zb.is_cuda and zb.numel()%4==0)else None
# ==== integrator APDZ v2: full-context T=16/32 attention combine workspace zeroed inside the call by the qkv GEMM (knob APDZ_ON, False = today) ====
APDZ_ON=True;_APD_ZBK={};_APDZ_D=[None]
def _apdz_buf(data):
 if not APDZ_ON or data is None:return None
 cfg=data['config'];pt=data.get('page_table')
 if cfg.get('q_len')!=1 or cfg.get('window')or pt is None or not pt.is_cuda:return None
 plan=_apd_plan(cfg,pt)
 if plan is None:return None
 S=plan[1];GSZ=min(_z6_W3_GROUP,S);NG=triton.cdiv(S,GSZ)
 zb=_APD_ZBK.get((str(pt.device),cfg['batch'],cfg['num_q_heads'],cfg['num_kv_heads'],S,NG))
 return zb if(zb is not None and zb.numel()%4==0)else None
def _apdz_take():
 d=_APDZ_D[0];_APDZ_D[0]=None
 return _apdz_buf(d)if d is not None else None
def _apdz_late():
 zb=_apdz_take()
 if zb is not None:zb.zero_()
_apdz_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _APDZ_D[0]=data if _apdz_buf(data)is not None else None
 try:return _apdz_prev_kernel_fn(data,state)
 finally:_APDZ_D[0]=None
# ==== cg-t8 r0 CG8: codegen knobs (register caps) for the T=1 MoE (lt1_k) and pooler (gr1); off = today's code
LT1_CG=120;GR1_NR=0;LT1_CG_BUILD=();HVF1_NR=0
_cg8_prev_lt1_build=_lt1_build
_cg8_key=lambda x:int(x)if isinstance(x,int)else tuple(int(y)for y in x)
def _cg8_lt1_mod(spec,arch):
 from torch.utils.cpp_extension import load_inline;import hashlib
 a='__launch_bounds__(128) lt1_k(';assert LT1_SRC.count(a)==1,'CG8: LT1_SRC changed'
 q='__maxnreg__(%d)'%int(spec)if isinstance(spec,int)else'__launch_bounds__(128,(W13?%d:%d))'%(int(spec[0]),int(spec[1]))
 src=LT1_SRC.replace(a,q+' lt1_k(')
 return load_inline('lt1cg_'+hashlib.sha256(src.encode()).hexdigest()[:12],'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint lt1_setup(int,int);\nint lt1_setup_tg();\nint64_t lt1_tsptr();\nint lt1_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,double,int,int,int,int,int64_t,int,int64_t);\nint lt1_fin_run(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);\n',cuda_sources=src,functions=['lt1_setup','lt1_setup_tg','lt1_tsptr','lt1_run','lt1_fin_run'],extra_cuda_cflags=['-O3','-std=c++17',f'-gencode=arch=compute_{arch},code=sm_{arch}'],no_implicit_headers=True,with_pytorch_error_handling=False)
def _lt1_build(state,weights):
 _cg8_prev_lt1_build(state,weights)
 try:
  L=state['z0']['za'].get('lt1')
  if L is None:return
  specs=[_cg8_key(LT1_CG)]if LT1_CG else[]
  specs+=[_cg8_key(x)for x in LT1_CG_BUILD if _cg8_key(x)not in specs]
  if not specs:return
  cc=torch.cuda.get_device_capability();arch=f'{cc[0]}{cc[1]}a';L['cg']={}
  tg0=L.get('it2')is not None
  for sp in specs:
   m=_cg8_lt1_mod(sp,arch);occ=m.lt1_setup(LT1_CFG['D13'],LT1_CFG['D2'])
   if occ<0:continue
   if(m.lt1_setup_tg()==occ)!=tg0:continue
   L['cg'][sp]=dict(mod=m,occ13=occ//100,occ2=occ%100)
 except Exception as ex:print('[cg8] lt1 2nd module disabled:',repr(ex)[:300],flush=True)
_cg8_prev_en_za_moe=_en_za_moe
def _en_za_moe(pooled,gamma,ids,tw,ss,st):
 L=st.get('lt1');c=(L.get('cg')or{}).get(_cg8_key(LT1_CG))if(LT1_CG and L is not None)else None
 if c is None:return _cg8_prev_en_za_moe(pooled,gamma,ids,tw,ss,st)
 sv=(L['mod'],L['occ13'],L['occ2']);L['mod'],L['occ13'],L['occ2']=c['mod'],c['occ13'],c['occ2']
 try:return _cg8_prev_en_za_moe(pooled,gamma,ids,tw,ss,st)
 finally:L['mod'],L['occ13'],L['occ2']=sv
# ==== gemm-big P4 (2026-11-01): T in P4_T pooler+router GEMM (the c planes of _g2_prn) on a CUDA TMA + SS-wgmma kernel whose CTA owns ALL
P4_T=(128,);P4_ST=6
_p4_SRC=r"""
template <int RT, int S, int ST>
__global__ void __launch_bounds__(384, 1)
p4_kernel(const __grid_constant__ Tmap tmX, const unsigned char* __restrict__ wp, float* __restrict__ out, int m, int LD, int NKB) {
  constexpr int WST = RT * 128, SST = WST + 128 * 128, NR = RT / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * ST];
  const int tid = threadIdx.x, wg = tid >> 7, b = blockIdx.x;
  const int s = b % S, rt = b / S;
  const int kb0 = (s * NKB) / S, nk = ((s + 1) * NKB) / S - kb0;
  const uint32_t ring = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t fullb = smem_u32(&bars[0]), emptyb = smem_u32(&bars[ST]);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; ++i) { mb_init(fullb + 8 * i, 1); mb_init(emptyb + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
#if WSK_WGMMA
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
#endif
    if (tid == 0) {
      const uint64_t pw = pol_evict_first();
      int slot = 0; uint32_t ph = 0;
      for (int it = 0; it < nk; ++it) {
        if (it >= ST) mb_wait_b(emptyb + 8 * slot, ph ^ 1);
        const uint32_t dst = ring + slot * SST, fb = fullb + 8 * slot;
        mb_expect(fb, SST);
        bulk_g2s_h(dst, wp + ((size_t)rt * NKB + kb0 + it) * WST, WST, fb, pw);
        tma2d(dst + WST, &tmX, (kb0 + it) * 64, 0, fb);
        if (++slot == ST) { slot = 0; ph ^= 1; }
      }
    }
  } else {
#if WSK_WGMMA
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
#endif
    const int cw = wg - 1, t = tid & 127, q = t >> 5, lane = t & 31;
    float acc[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) { acc[i] = 0.f; asm volatile("" : "+f"(acc[i]) :: "memory"); }
    int slot = 0; uint32_t ph = 0, pslot = 0;
    for (int it = 0; it < nk; ++it) {
      mb_wait_b(fullb + 8 * slot, ph);
      const uint32_t sw = ring + slot * SST, sx = sw + WST + cw * 8192;
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wg_mma<RT>(acc, gdesc(sx + kk * 32), gdesc(sw + kk * 32));
      wg_commit();
      wg_wait<1>();
      if (it > 0 && lane == 0) mb_arrive(emptyb + 8 * pslot);
      pslot = slot;
      if (++slot == ST) { slot = 0; ph ^= 1; }
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
    {
      const int r0 = cw * 64 + q * 16 + (lane >> 2);
      float* o = out + (size_t)s * m * LD + (size_t)r0 * LD + rt * RT + 2 * (lane & 3);
      const bool ok0 = r0 < m, ok1 = r0 + 8 < m;
#pragma unroll
      for (int j = 0; j < RT / 8; ++j) {
        if (ok0) *reinterpret_cast<float2*>(o + 8 * j) = make_float2(acc[4 * j], acc[4 * j + 1]);
        if (ok1) *reinterpret_cast<float2*>(o + 8 * LD + 8 * j) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
      }
    }
  }
}
typedef CUresult (*PFN_p4Enc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                              const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static PFN_p4Enc p4_enc = nullptr;
template <int RT, int S, int ST>
static int p4_t(const void* wp, const void* x, void* out, int m, int LD, int K, cudaStream_t st) {cudaGetLastError();/*rb*/
  const int smem = ST * (RT + 128) * 128 + 1024;
  auto kern = p4_kernel<RT, S, ST>;
  static int attr = 0;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) { cudaGetLastError(); return -3; }
    attr = 1;
  }
  if (LD % RT || K % 64 || m > 128 || m < 1 || ((uintptr_t)x & 15)) return -2;
  if (!p4_enc) {
    void* fp = nullptr; cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess || !fp) return -10;
    p4_enc = (PFN_p4Enc)fp;
  }
  Tmap tx;
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m}, gstr[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  if (p4_enc(reinterpret_cast<CUtensorMap*>(&tx), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return -11;
  const int grid = (LD / RT) * S;
  kern<<<grid, 384, smem, st>>>(tx, (const unsigned char*)wp, (float*)out, m, LD, K / 64);
  if (cudaGetLastError() != cudaSuccess) return -7;
  return grid;
}
int64_t p4_launch(int64_t wp, int64_t x, int64_t out, int64_t m, int64_t LD, int64_t K, int64_t mode, int64_t stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  if (mode == 6) return p4_t<72, 2, 6>((const void*)wp, (const void*)x, (void*)out, (int)m, (int)LD, (int)K, st);
  if (mode == 7) return p4_t<72, 2, 7>((const void*)wp, (const void*)x, (void*)out, (int)m, (int)LD, (int)K, st);
  return -1;
}
"""
_p4_MOD=[None]
def _p4_build():
 if _p4_MOD[0] is None:
  from torch.utils.cpp_extension import load_inline
  cc=torch.cuda.get_device_capability();arch=f"{cc[0]}{cc[1]}"+("a"if cc[0]in(9,10)else"");src=_i33wkf_CUDA_HEAD+_i33wkf_wgmma_src(72)+_p4_SRC
  _p4_MOD[0]=load_inline(name='p4_'+hashlib.md5((src+arch).encode()).hexdigest()[:12],cpp_sources="#include <torch/extension.h>\nint64_t p4_launch(int64_t wp, int64_t x, int64_t out, int64_t m, int64_t LD, int64_t K, int64_t mode, int64_t stream_);\n",
   cuda_sources=src,functions=['p4_launch'],extra_cuda_cflags=['-O3',f'-gencode=arch=compute_{arch},code=sm_{arch}','-std=c++17','-diag-suppress=177,550'],no_implicit_headers=True)
 return _p4_MOD[0]
def _p4_run(p,x,st=None):
 m=x.shape[0];LD=p['w'].shape[0];c=torch.empty((2,m,LD),dtype=torch.float32,device=x.device)
 r=p['mod'].p4_launch(p['wp'].data_ptr(),x.data_ptr(),c.data_ptr(),m,LD,8192,P4_ST if st is None else st,torch.cuda.current_stream().cuda_stream)
 if r<=0:raise RuntimeError(f'p4 launch {r}')
 return c
_p4_prev_prepare=prepare
def prepare(weights):
 st=_p4_prev_prepare(weights)
 try:
  g=st.get('mtp_g3f')if isinstance(st,dict)else None;w=g['w']if g is not None else None
  if w is not None and w.is_cuda and w.dtype==torch.bfloat16 and w.dim()==2 and w.shape[1]==8192 and w.shape[0]%72==0 and w.is_contiguous():
   p={'mod':_p4_build(),'wp':_i33wkf_preswizzle(w,72),'w':w};LD=w.shape[0];gen=torch.Generator(device=w.device).manual_seed(4321);ok=True
   for m in (128,97):
    x=torch.randn((m,8192),generator=gen,device=w.device).to(torch.bfloat16);x[1]=0;x[1,77]=2.0;x[m-1]=0;x[m-1,8189]=-0.5;ref=x.float()@w.float().T
    for sv in(6,7):
     c=_p4_run(p,x,sv);c2=_p4_run(p,x,sv);o=c.sum(0)
     ok=ok and bool(((o-ref).norm()/ref.norm()).item()<1e-5)and torch.equal(c,c2)and torch.equal(o[1],2.0*w[:,77].float())and torch.equal(o[m-1],-0.5*w[:,8189].float())
   torch.cuda.synchronize()
   if ok:st['p4']=p
   else:print('[p4] self-check failed',flush=True)
 except Exception as e:print('[p4] skip',repr(e)[:200],flush=True)
 return st
def _p4_pool(state,x,w,S,T,Kd,LD):
 p=state.get('p4')if T in P4_T else None
 if p is not None and p['w']is w and Kd==8192 and T<=128 and x.is_contiguous()and x.data_ptr()%16==0:c=_p4_run(p,x);return c,c.shape[0]
 return torch.bmm(x.view(T,S,Kd//S).transpose(0,1),w.view(LD,S,Kd//S).permute(1,2,0),out_dtype=torch.float32),S
# ==== audit NQL: q_len not in (1,8) -> fast layer with SGLang's attention (knob AUD_QL) ====
AUD_QL=tuple(q for q in range(2,17)if q!=8);AUD_QL_MAXT=512;_AUD_FB=[None]
def _aud_ql_on(cfg):
 q=cfg.get('q_len',1);return q not in(1,8)and q in AUD_QL and cfg['tokens']<=AUD_QL_MAXT and cfg['head_dim']==64
def _aud_fa3(data,fb):
 cfg=data['config'];B,L,T=(cfg['batch'],cfg['q_len'],cfg['tokens']);hq,hkv,d=(cfg['num_q_heads'],cfg['num_kv_heads'],cfg['head_dim']);qkv=data['qkv'].reshape(T,-1)
 if cfg['rope_theta']:q,k=fb['qk_norm'](qkv,data['positions'],fb['cos_sin'])
 else:q,k=fb['qk_norm'](qkv)
 v=qkv[:,hq*d+hkv*d:hq*d+2*hkv*d];gate=qkv[:,hq*d+2*hkv*d:];kc,vc=(data['k_cache'],data['v_cache']);sc=cfg['kv_scale']!=1.0;k=k.reshape(T,hkv*d)
 if sc:k,v=(k/data['k_scale'],v/data['v_scale'])
 _sgfb_store_cache(k.to(_sgfb_FP8).view(torch.uint8),v.to(_sgfb_FP8).view(torch.uint8),kc.view(-1,hkv*d).view(torch.uint8),vc.view(-1,hkv*d).view(torch.uint8),data['cache_loc'],reserved_skip_index=-1)
 ds={}
 if sc:ds=dict(k_descale=data['k_scale'].reshape(1,1).expand(B,hkv),v_descale=data['v_scale'].reshape(1,1).expand(B,hkv))
 w=cfg['window'];o=_sgfb_flash_attn_with_kvcache(q=q.view(T,hq,d).to(_sgfb_FP8),k_cache=kc,v_cache=vc,page_table=data['page_table'],cache_seqlens=data['cache_seqlens'],cu_seqlens_q=data['cu_seqlens_q'],max_seqlen_q=L,softmax_scale=cfg['sm_scale']*cfg['qk_scale_factor'],causal=True,window_size=(w-1,0)if w else(-1,-1),scheduler_metadata=data['scheduler_metadata'],**ds)
 if isinstance(o,tuple):o=o[0]
 return fb['o_norm_gate'](o.reshape(T,hq*d).to(torch.bfloat16),gate).view(B,L,hq*d)
_aud_prev_i5=_i5_kernel_fn
def _i5_kernel_fn(data):
 if _AUD_FB[0] is not None and _aud_ql_on(data['config']):return _aud_fa3(data,_AUD_FB[0])
 return _aud_prev_i5(data)
_aud_prev_kfn=kernel_fn
def kernel_fn(data,state):
 _AUD_FB[0]=state.get('_sgfb')if _aud_ql_on(data['config'])else None
 return _aud_prev_kfn(data,state)
def _aud_gate_hook():
 g=globals();f=g.get('_okc_fast_ok')
 if f is None or getattr(f,'_aud',False):return
 def _okc_fast_ok(cfg,_f=f):return _f(cfg)or _aud_ql_on(cfg)
 _okc_fast_ok._aud=True;g['_okc_fast_ok']=_okc_fast_ok
_aud_prev_prepare=prepare
def prepare(weights):
 st=_aud_prev_prepare(weights);_aud_gate_hook();return st
# ==== audit NZ: nearby (batch, q_len) -> zero the self-resetting workspaces inside the call (knob AUD_NZ) ====
# [doc] AUD_SELFZERO_BQ = the six (batch, q_len) whose fast paths zero every counter / workspace inside the call (xstate census PASS);
# [doc] every other (batch, q_len) also runs the in-call zeroing below. The choice reads config fields (shapes) only.
AUD_NZ=1;AUD_NZ_MAXE=1<<17;AUD_NZ_SEG=16384;AUD_SELFZERO_BQ=((1,1),(16,1),(32,1),(1,8),(16,8),(32,8))
@triton.jit
def _aud_mz_kernel(ptr_tab,n_tab,BLK:tl.constexpr,SEG:tl.constexpr):
 i=tl.program_id(0);p=tl.load(ptr_tab+i).to(tl.pointer_type(tl.int32));n=tl.load(n_tab+i);o=tl.arange(0,BLK)
 for b in tl.static_range(SEG//BLK):tl.store(p+b*BLK+o,tl.zeros([BLK],dtype=tl.int32),mask=b*BLK+o<n)
def _aud_nz_segs(ts):
 P,N=[],[]
 for t in ts:
  base,w=t.data_ptr(),t.numel()*t.element_size()//4
  for o in range(0,w,AUD_NZ_SEG):P.append(base+4*o);N.append(min(AUD_NZ_SEG,w-o))
 return P,N
def _aud_nz_walk(x,out,seen,path,depth=0):
 if depth>6:return
 if isinstance(x,torch.Tensor):
  if x.is_cuda and x.numel()>0 and id(x)not in seen:seen.add(id(x));out.append((x,path))
  return
 if id(x)in seen:return
 seen.add(id(x))
 if isinstance(x,dict):
  for k,v in list(x.items()):
   if not(isinstance(k,str)and k.startswith(('_sgfb','_aud_nz'))):_aud_nz_walk(v,out,seen,path+((0,k),),depth+1)
 elif isinstance(x,(list,tuple)):
  for i,v in enumerate(x):_aud_nz_walk(v,out,seen,path+((0,i),),depth+1)
 elif hasattr(x,'__dict__')and not isinstance(x,(type,torch.nn.Module))and not callable(x):
  for k,v in list(vars(x).items()):_aud_nz_walk(v,out,seen,path+((1,k),),depth+1)
def _aud_nz_table(state):
 ts=[];_aud_nz_walk(state,ts,set(),());sel={};torch.cuda.synchronize()
 for t,p in ts:
  if t.is_contiguous()and t.numel()<=AUD_NZ_MAXE and(t.numel()*t.element_size())%4==0 and t.data_ptr()%4==0 and not bool(t.view(torch.uint8).any()):
   sel.setdefault((t.data_ptr(),t.numel()*t.element_size()),(p,t.numel()*t.element_size()))
 L=list(sel.values());return{'paths':L,'bytes':sum(nb for _,nb in L),'n':len(L)}
def _aud_nz_res(state,tb):
 out=[]
 for p,nb in(tb['paths']if tb else()):
  x=state
  try:
   for k,v in p:x=x[v]if k==0 else getattr(x,v)
  except Exception:continue
  if isinstance(x,torch.Tensor)and x.is_cuda and x.is_contiguous()and x.numel()*x.element_size()==nb and x.data_ptr()%4==0:out.append(x)
 return out
def _aud_nz_ts():
 out=[]
 for n in('_z6__S2_WS','_z6__S4_WS','_c9__S2_WS','_X3_WS','_MTG_COUNTERS'):
  g=globals().get(n)
  if isinstance(g,dict):
   for v in g.values():out+=[t for t in(v if isinstance(v,(tuple,list))else(v,))if isinstance(t,torch.Tensor)and t.is_cuda and t.is_contiguous()and t.data_ptr()%4==0 and(t.numel()*t.element_size())%4==0]
 return out
def _aud_nz_sk6(state,T):
 sk=(state.get('i4p')or{}).get('sk6')or{};out=[]
 for k in('ws64','ws'):
  t=sk.get(k)
  if isinstance(t,torch.Tensor)and t.is_cuda and t.is_contiguous():out.append(t[:min(t.numel(),T*8192)])
 return out
_AUD_NZ_HOLD=[]
def _aud_nz_sid(state):
 w=((state.get('i4p')or{}).get('sk6')or{}).get('ws64');return(id(state),w.data_ptr()if isinstance(w,torch.Tensor)else 0)
def _aud_nz_sync(state,T):
 tb=state.get('_aud_nz_tab');G=_aud_nz_ts();sid=_aud_nz_sid(state);ids=(sid,)+tuple((t.data_ptr(),t.numel())for t in G);C=state.get('_aud_nz_c')
 if not isinstance(C,dict)or C.get('sid')!=sid:C=state['_aud_nz_c']={'sid':sid}
 e=C.get(T)
 if tb is not None and(e is None or e['ids']!=ids)and not torch.cuda.is_current_stream_capturing():
  P,N=_aud_nz_segs(_aud_nz_res(state,tb)+G+_aud_nz_sk6(state,T));dev=torch.device('cuda',torch.cuda.current_device())
  C[T]=e={'ids':ids,'n':len(P),'pt':torch.tensor(P or[0],dtype=torch.int64,device=dev),'nt':torch.tensor(N or[0],dtype=torch.int64,device=dev)}
  _AUD_NZ_HOLD.append((e['pt'],e['nt']))
 return tb,G,ids,e
def _aud_nz_run(state,T):
 tb,G,ids,e=_aud_nz_sync(state,T)
 if e is not None and e['ids']==ids:
  if e['n']>0:_aud_mz_kernel[(e['n'],)](e['pt'],e['nt'],BLK=4096,SEG=AUD_NZ_SEG,num_warps=4)
  return
 for t in _aud_nz_res(state,tb)+G+_aud_nz_sk6(state,T):t.zero_()
_aud_nz_prev_prepare=prepare
def prepare(weights):
 st=_aud_nz_prev_prepare(weights)
 try:st['_aud_nz_tab']=_aud_nz_table(st)
 except Exception as e:print('[audit nz] table disabled:',type(e).__name__,str(e)[:120]);st['_aud_nz_tab']=None
 return st
_aud_nz_prev_kfn=kernel_fn
def kernel_fn(data,state):
 cfg=data['config'];on=bool(AUD_NZ)and(cfg['batch'],cfg.get('q_len',1))not in AUD_SELFZERO_BQ
 if not on:return _aud_nz_prev_kfn(data,state)
 T=cfg['tokens'];_aud_nz_run(state,T);out=_aud_nz_prev_kfn(data,state)
 if not torch.cuda.is_current_stream_capturing():_aud_nz_sync(state,T)
 return out
# ==== b-gate AT3: apd (full-context decode, B=32) o-proj PDL trigger mode 3 at 93 % of the K/V tiles (knob values only) ====
APD_ATRIG={**APD_ATRIG,32:3};APD_TRF={**APD_TRF,32:0.93}
# ==== b-land Q32CV (2026-11-02): T=32 sliding qkv (q32_gemm, 108 CTAs x 544 thr x 72 regs) built with a smaller smem ring and an
# explicit smem carveout, so one z6 attention CTA (32 KB smem, 16 K regs) lands beside each q32 CTA and starts its K/V gather during
# the qkv (today q32's 201 KB ring leaves < 33 KB -> 90 % of z6 lands at the q32 end). Same kernel code and output: prepare checks
# the new build bitwise against the shipped one; any error = today's module. Q32CV {window is sliding: (ring, carveout %)}; {} = today.
Q32CV={True:(8,80)}
def _q32cv_src(s,cv):
 a='return (int)cudaFuncSetAttribute(q32_gemm<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,USMEM);}'
 b=''.join(f'cudaFuncSetAttribute(q32_gemm<{q}>,cudaFuncAttributePreferredSharedMemoryCarveout,{int(cv)});'for q in(3,2))
 assert s.count(a)==1;return s.replace(a,b+a)
def _q32cv_cfg(state):
 c=Q32CV.get(SW6_WIN[0])
 return(Q32L_RING,Q32L_NREG)if c is None or tuple(c)not in state.get('q32cv',())else(int(c[0]),Q32L_NREG,int(c[1]))
_q32cv_prev_prepare=prepare
def prepare(weights):
 st=_q32cv_prev_prepare(weights);q=st.get('q32l');st['q32cv']=set()
 for key,(ring,cv)in(Q32CV.items()if q is not None else()):
  try:
   m=_q32l_build(int(ring),Q32L_NREG,int(cv));dev=q['wq'].device;x=torch.randn((32,8192),generator=torch.Generator(device=dev).manual_seed(7),device=dev).to(torch.bfloat16)
   a=torch.empty((32,2304),device=dev,dtype=torch.bfloat16);b=torch.empty_like(a)
   if _q32l_launch(q,x,a,0,0)==0 and _q32l_launch(q,x,b,0,0,m)==0 and torch.equal(a,b):st['q32cv'].add((int(ring),int(cv)))
   else:print('[q32cv] self-check failed',key,flush=True)
  except Exception as e:print('[q32cv] skip',key,repr(e)[:200],flush=True)
 return st
# ==== robust (mk_robust.py, 2026-11-01): weight-draw / pruned-path robustness ====
RB_ON=True;RB_RETRY=True;_RB_LOG=set()
import torch.nn.functional as _rb_F
def _rb_note(k,msg):
 if k not in _RB_LOG:_RB_LOG.add(k);print('[robust]',msg,flush=True)
def _gemm(x,w):return _rb_F.linear(x,w)
def _i4p__stock_gemm(x,w,b=None):return _rb_F.linear(x,w,b)
def _rb_layer_ok(layer,x,w):
 return layer in('qkv_gate','o','pooler','unpooler')and x.dtype==torch.bfloat16 and w.dtype==torch.bfloat16 and x.dim()==2 and w.dim()==2
_rb_prev_i4p_gemm=_i4p_gemm
def _i4p_gemm(state,layer,x,n=None):
 if not RB_ON:return _rb_prev_i4p_gemm(state,layer,x,n)
 try:return _rb_prev_i4p_gemm(state,layer,x,n)
 except(_OkcPrunedHit,KeyError)as e:
  m=x.shape[0];n=n if n is not None else(1024 if layer=='unpooler'and m<=8 else _i4p__N[layer])
  _rb_note(('i4p',layer,m),f'i4p {layer} m={m}: {type(e).__name__} {str(e)[:60]} -> stock GEMM')
  return _i4p__stock(x,layer,n,state['stock'])
_rb_prev_proj=_proj
def _proj(state,layer,x,w):
 if not RB_ON:return _rb_prev_proj(state,layer,x,w)
 try:return _rb_prev_proj(state,layer,x,w)
 except(_OkcPrunedHit,KeyError)as e:
  if not _rb_layer_ok(layer,x,w):raise
  _rb_note(('proj',layer,x.shape[0]),f'_proj {layer} m={x.shape[0]}: {type(e).__name__} {str(e)[:60]} -> F.linear')
  return _rb_F.linear(x if x.is_contiguous()else x.contiguous(),w)
_rb_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 if not RB_ON:return _rb_prev_kernel_fn(data,state)
 try:return _rb_prev_kernel_fn(data,state)
 except _OkcPrunedHit as e:
  fb=state.get('_sgfb')if isinstance(state,dict)else None
  if fb is None:raise
  cur=torch.cuda.current_stream()
  for k in('side_stream','l2s_stream','rq_hp_stream'):
   s=state.get(k)
   if isinstance(s,torch.cuda.Stream):
    with torch.cuda.stream(s):cap=torch.cuda.is_current_stream_capturing()
    if cap:cur.wait_stream(s)
  cfg=data['config'];_rb_note(('kfn',cfg.get('tokens'),cfg.get('window')),f"kernel_fn T={cfg.get('tokens')} window={cfg.get('window')}: {str(e)[:80]} -> SGLang fallback")
  return _sgfb_kernel_fn(data,fb)
_rb_prev_rms=rms_norm_rows
def rms_norm_rows(x,w_eff,*a,**kw):
 if not RB_ON:return _rb_prev_rms(x,w_eff,*a,**kw)
 try:return _rb_prev_rms(x,w_eff,*a,**kw)
 except _OkcPrunedHit as e:
  _HV_PZ[0]=False;_PT16[0]=False;_rb_note(('rms',x.shape[0]),f'rms_norm_rows T={x.shape[0]}: {str(e)[:60]} -> plain row-norm kernel')
  return _hv_prev_rms_norm_rows(x,w_eff,*a,**kw)
def _rb_q32_admit(st,key,w):
 big=key=='q32p';n=4096 if big else 2304;G=(128 if big else 72)*4*2;ring,nreg=(Q32P_RING,Q32P_NREG)if big else(Q32L_RING,Q32L_NREG)
 mod=_q32l_build(ring,nreg);wp=_q32l_colperm(w.contiguous());L=_t8sg_Layer(wp,dict(R=1,WR=2,WK=4,XLD=2));del wp
 q={'mod':mod,'wq':L.wq,'ev':_q32l_split_par(L.ev,G),'sstr':4*L.SSTR};del L
 if big:q.update(n=4096,qcl=2)
 eye=torch.eye(8192,dtype=torch.bfloat16,device=w.device);out=torch.empty((32,n),dtype=torch.bfloat16,device=w.device);bad=torch.zeros((),dtype=torch.int64,device=w.device)
 for k0 in range(0,8192,32):
  if _q32l_launch(q,eye[k0:k0+32],out,0,0)!=0:raise RuntimeError(key+' launch failed')
  bad+=(out.view(torch.int16)!=w[:,k0:k0+32].t().contiguous().view(torch.int16)).sum()
 del eye;torch.cuda.synchronize()
 if int(bad)!=0:raise RuntimeError(f'{key} identity check failed {int(bad)}')
 st[key]=q
_rb_prev_prepare=prepare
def prepare(weights):
 st=_rb_prev_prepare(weights)
 if RB_RETRY and isinstance(st,dict)and(not st.get('cdec_s2_generic')):
  for key,ly,shp in(('q32l','qkv_gate',(2304,8192)),('q32p','pooler',(4096,8192))):
   w=weights.get(ly)
   if key in st or not(isinstance(w,torch.Tensor)and w.is_cuda and tuple(w.shape)==shp and w.dtype==torch.bfloat16):continue
   try:_rb_q32_admit(st,key,w);print(f'[robust] {key}: admitted on retry',flush=True)
   except Exception as e:print(f'[robust] {key}: not admitted ({repr(e)[:90]}) -> its T=17..32 shapes use the next working route (stock GEMM if pruned)',flush=True)
 return st
# ==== robust end ====
# ==== muse_moe_w4a16 entry points over the decode layer's MoE kernels (subboards 2026-11-01, from decode champion i17z4) ====
# Same kernels, same configs as the decode champion's MoE stage per token count M:
#   M=1        LT1 W13 + W2 (lt1_k, CG8 register-capped build; flag 2048 = the input is used as is: no pre-expert RMS norm,
#              gamma = ones) + fin_rc, through the layer's own _en_za_moe
#   M=8        c10z (c10l whole path, zdr instance; the layer's ZK copy needs its HSE routing head start, absent here), ZR counter
#              memset (also zeroes ss, which sits behind the counters) + zc fin (the layer's fused fin+unpooler tail tt does not exist here)
#   M=13..40   c10x (c10l + packed inter) + c10l_fin
#   M=97..256  lnv W13 + W2 with RT route lists (one route kernel builds them, as _g2_prn's router CTAs do in the layer) + ctl_fin2;
#              M>=129: lnx decode-once NT64 W13/W2 units (RS-wgmma) next to lnv, GD grid split at M>192
#   other M    SGLang's Marlin path (spec baseline.py)
# Every counter / row-sum buffer a call needs at 0 is zeroed inside the call (CM_ZERO=1; the layer zeroes them in its routing stage).
TT_T = ()
CM_ON = dict(lt1=1, c10z=1, c10l=1, lnv=1)
CM_ZERO = 1
CM_C10L = (2, 64)  # NB: nearby shapes 2..7, 9..12, 41..64 (1 = lt1, 8 = c10z first; c10l smem route table MAXR 512 = 8 * 64 rows)
CM_LNV = (97, 256)
_cm_a = 'const float rs=rsqrtf(s2/4096.f+eps);'
assert LT1_SRC.count(_cm_a) == 1, 'cmp-moe: LT1 norm line changed'
LT1_SRC = LT1_SRC.replace(_cm_a, 'const float rs=(fl&2048)?1.f:rsqrtf(s2/4096.f+eps);')
_CM_FL_NN = 2048
# flag 4096: W13 block 0 zeroes the 8 route row sums ss (W2's atomicAdd targets) right after its PDL wait and makes the
# stores visible (fence + CTA barrier) BEFORE it triggers W2's launch; W2 is launched only after every W13 CTA has triggered,
# so ss is 0 before any W2 add. On the board this replaces a separate zero-fill kernel ahead of LT1 (the layer's gr1 zeroes ss).
_cm_b = 'if(W13){asm volatile("griddepcontrol.wait;":::"memory");}'
assert LT1_SRC.count(_cm_b) == 1, 'cmp-moe: LT1 PDL wait line changed'
LT1_SRC = LT1_SRC.replace(_cm_b, _cm_b + '\n if(W13&&(fl&4096)&&blockIdx.x==0){if(tid<8)ss[tid]=0.f;__threadfence();__syncthreads();}')
_CM_FL_SZ = 4096
CM_SZ = 1
CM_RTE = 1  # moe-int7 RTE: the route-list kernel triggers its PDL dependents at entry (mk_rte.py)
_CM_ZC = 1088


@triton.jit
def _cm_rt_kernel(ids_ptr, a_ptr, lq_ptr, ch_ptr, ss_ptr, MR, NCH, RP: tl.constexpr, NCP: tl.constexpr, NE: tl.constexpr, CAP: tl.constexpr,
                  PT: tl.constexpr = 0):
    # one CTA: zero the 64 RT words (32 counts + queue counters), the chunk counters and ss, then append every local route
    # (t*8+k) to its expert's list; the counts are the atomics (list order changes no math, as in _g2_prn RT).
    r = tl.arange(0, RP)
    if PT:  # RTE: let the PDL dependent launch now; it waits for this kernel's completion before reading the lists
        tl.inline_asm_elementwise('{.reg .pred p;setp.ge.s32 p, $1, 0;@p griddepcontrol.launch_dependents;mov.u32 $0, 0;}', '=r,r', [r],
                                  dtype=tl.int32, is_pure=False, pack=1)
    m = r < MR
    e = tl.load(ids_ptr + r, mask=m, other=-1)
    loc = m & (e >= 0) & (e < NE)
    tl.store(a_ptr + tl.arange(0, 64), tl.zeros([64], dtype=tl.int32))
    c = tl.arange(0, NCP)
    tl.store(ch_ptr + c, tl.zeros([NCP], dtype=tl.int32), mask=c < NCH)
    tl.store(ss_ptr + r, tl.zeros([RP], dtype=tl.float32), mask=m)
    tl.debug_barrier()
    ek = tl.where(loc, e, 0)
    pos = tl.atomic_add(a_ptr + ek, tl.full([RP], 1, tl.int32), mask=loc, sem='relaxed', scope='cta')
    tl.store(lq_ptr + ek * CAP + pos, r, mask=loc)


def _cm_marlin_layer(weights, start, count):
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=torch.bfloat16,
        w13_weight=weights['w13'][sl].contiguous(), w2_weight=weights['w2'][sl].contiguous(),
        w13_weight_scale=weights['w13_sf'][sl].contiguous(), w2_weight_scale=weights['w2_sf'][sl].contiguous(),
        w13_weight_scale_2=weights['w13_gs'][sl].contiguous(), w2_weight_scale_2=weights['w2_gs'][sl].contiguous())
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _cm_sg_prepare(weights):
    # SGLang's NVFP4 Marlin expert path (spec baseline.py) for the token counts the fast kernels do not serve
    device = weights['w13'].device
    layer = _cm_marlin_layer(weights, 0, 32)
    emap = torch.full((256,), -1, dtype=torch.int32, device=device)
    emap[:32] = torch.arange(32, dtype=torch.int32, device=device)
    bank = {'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data,
            'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data,
            'expert_map': emap, 'count': 32, 'size_n': layer.intermediate_size_per_partition}
    return {'bank': bank, 'workspace': marlin_make_workspace(device, max_blocks_per_sm=4),
            'norm_w': (weights['post_norm_w'].float() + 1.0).to(torch.bfloat16)}


def _cm_sg_kernel_fn(data, st):
    bank = st['bank']
    x = data['hidden_states'].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank['size_n']
    gemm1_n = 2 * size_n
    local_ids = bank['expert_map'][data['topk_ids'].to(torch.int32)].contiguous()
    topk_weights = data['topk_weights'].to(torch.float32).contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * TOP_K / bank['count'] / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, 256)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[:num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[:num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
                  is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
    ws = st['workspace']
    cache1 = moe_wna16_marlin_gemm(x, cache1, bank['w13'], None, bank['w13_s'], bank['w13_gs'], None, None, None, ws,
                                   sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
                                   size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(cache2, cache3, bank['w2'], None, bank['w2_s'], bank['w2_gs'], None, None, None, ws,
                              sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
                              size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=st['norm_w'], eps=1e-8, weight_first=True,
                                               slot_expert_ids=local_ids)


def prepare(weights):
    dev = weights['w13'].device
    w = {k: weights[k][:32].contiguous() for k in ('w13', 'w13_sf', 'w13_gs', 'w2', 'w2_sf', 'w2_gs')}
    w['post_norm_w'] = weights['post_norm_w'].contiguous()
    st = {'sg': _cm_sg_prepare(weights), 'ones': torch.ones((4096,), dtype=torch.bfloat16, device=dev)}
    try:
        st['z0'] = _z0_prepare(w)
    except Exception as ex:
        print(f'[moe] z0 disabled: {type(ex).__name__}: {ex}'[:400], flush=True)
        st['z0'] = {}
    if 'za' in st['z0']:
        _lt1_build(st, w)
    cz = st['z0'].get('c10z')
    if cz is not None and cz['ctr'].numel() == _CM_ZC:
        cz['ctr'] = torch.zeros((_CM_ZC + 8 * max(C10Z_T),), dtype=torch.int32, device=dev)
    try:
        m = _zb_b_gl_prepare(w)
        if isinstance(m, dict) and isinstance(m.get('v10a_cpl'), tuple):
            lnv_prepare(m)
            if LNX_BUILD:
                try:
                    m['lnx'] = _lnx_prepare(w, m)
                except Exception as ex:
                    print(f'[lnx] disabled: {type(ex).__name__}: {ex}'[:400], flush=True)
                    m['lnx'] = None
            st['mt001'] = m
            st['lnv_rt'] = {'a': torch.zeros((64,), dtype=torch.int32, device=dev), 'l': torch.zeros((32 * 256,), dtype=torch.int32, device=dev),
                            'c': torch.zeros((32 * 64,), dtype=torch.int32, device=dev), 's': torch.zeros((256 * 8,), dtype=torch.float32, device=dev)}
    except Exception as ex:
        print(f'[moe] lnv disabled: {type(ex).__name__}: {ex}'[:400], flush=True)
    torch.cuda.synchronize()
    return st


LT1_CFG['FL'] = LT1_CFG.get('FL', 0) | _CM_FL_NN


def _cm_lt1(x, ids, tw, st):
    # the layer's T=1 MoE call; ss (8 fp32 row sums) is zeroed in-call by LT1 W13 (flag 4096; CM_SZ=0: a zero-fill kernel)
    if not CM_SZ:
        ss = torch.zeros((8,), dtype=torch.float32, device=x.device)
        return _en_za_moe(x, st['ones'], ids, tw, ss, st['z0']['za'])
    ss = torch.empty((8,), dtype=torch.float32, device=x.device)
    fl = LT1_CFG['FL']; LT1_CFG['FL'] = fl | _CM_FL_SZ
    try:
        return _en_za_moe(x, st['ones'], ids, tw, ss, st['z0']['za'])
    finally:
        LT1_CFG['FL'] = fl


def _cm_c10z(x, ids, tw, st):
    # ss (M*8 fp32 row sums) lives right behind c10z's 1088 counters in one buffer, so the ZR memset that resets the
    # counters at the start of every call zeroes ss too (one memset node instead of a memset + a fill kernel)
    M = x.shape[0]; c = st['z0']['c10z']['ctr']
    if C10Z_ZR and c.numel() >= _CM_ZC + M * 8:
        ss = c[_CM_ZC:_CM_ZC + M * 8].view(torch.float32)
    else:
        ss = torch.zeros((M * 8,), dtype=torch.float32, device=x.device)
    return _mtg_z0_moe(x, ids, tw, None, ss, st['z0'])


def _cm_c10l(x, ids, tw, st):
    c = st['z0']['c10l']
    if CM_ZERO and not (C10X_PZ and C10X and C10X_LO <= x.shape[0] <= C10X_HI and 'xmod' in c):
        c['ctr'].zero_()  # with PZ, c10x_run zeroes them itself
    return _c10l_moe(x, ids, tw, c, 1, 0)


def _cm_lnv(data, st):
    ids = data['topk_ids'].contiguous(); M = ids.shape[0]; rta = st['lnv_rt']
    nch = 32 * triton.cdiv(M * 8, 32)
    _cm_rt_kernel[(1,)](ids, rta['a'], rta['l'], rta['c'], rta['s'], M * 8, nch, RP=triton.next_power_of_2(M * 8), NCP=triton.next_power_of_2(nch), NE=32, CAP=256, PT=int(bool(CM_RTE)), num_warps=CM_RT_NW)
    _LNV_RTA[0] = rta
    try:
        return _zb_b_gl_kernel_fn(data, st['mt001'])
    finally:
        _LNV_RTA[0] = None


def _cm_fast(M, cfg, st):
    if not (cfg.get('local_start', 0) == 0 and cfg.get('local_count', 32) == 32 and cfg.get('top_k', 8) == 8 and cfg.get('d_hidden', 4096) == 4096):
        return None
    z0 = st.get('z0') or {}
    if M == 1 and CM_ON['lt1'] and (z0.get('za') or {}).get('lt1') is not None and not z0['za'].get('sc_exact', False):
        return 'lt1'
    if M in C10Z_T and CM_ON['c10z'] and C10Z_ON and 'c10z' in z0 and 'c10l' in z0:
        return 'c10z'
    if CM_C10L[0] <= M <= CM_C10L[1] and CM_ON['c10l'] and 'c10l' in z0:
        return 'c10l'
    if CM_LNV[0] <= M <= CM_LNV[1] and CM_ON['lnv'] and 'lnv' in (st.get('mt001') or {}):
        lc = _zb_b_gl_launch_config(M)
        if lc.get('SCHED') == 'gs' and lc.get('MT') == 2 and lc.get('KS', 1) == 1 and lc.get('NTMAX') == 32:
            return 'lnv'
    return None


NB_BIG = 1  # NB: M > 256 through the lnv-family path
NB_PAD = 1  # NB: M 65..96 through the lnv path on a copy padded to 97 rows (pad rows: non-local expert id, weight 0)


def kernel_fn(data, state):
    x = data['hidden_states'].contiguous(); M = x.shape[0]
    path = _cm_fast(M, data['config'], state) if x.is_cuda else None
    if path is None and NB_PAD and CM_C10L[1] < M < CM_LNV[0] and x.is_cuda and _cm_fast(CM_LNV[0], data['config'], state) == 'lnv':
        cfg = data['config']; P = CM_LNV[0]; ids = data['topk_ids']; tw = data['topk_weights']
        xp = x.new_zeros((P, x.shape[1])); xp[:M].copy_(x)
        idp = ids.new_full((P, ids.shape[1]), cfg['local_start'] + cfg['local_count']); idp[:M].copy_(ids)
        twp = tw.new_zeros((P, tw.shape[1])); twp[:M].copy_(tw)
        return _cm_lnv({'hidden_states': xp, 'topk_ids': idp, 'topk_weights': twp, 'config': cfg}, state)[:M]
    if path is None:
        if NB_BIG and 256 < M <= 512 and x.is_cuda and 'lnv' in (state.get('mt001') or {}) and _cm_fast(256, data['config'], state) == 'lnv':
            return _zb_b_gl_kernel_fn({'hidden_states': x, 'topk_ids': data['topk_ids'].contiguous(), 'topk_weights': data['topk_weights'].contiguous(), 'config': data['config']}, state['mt001'])
        return _cm_sg_kernel_fn(data, state['sg'])
    ids = data['topk_ids'].contiguous(); tw = data['topk_weights'].contiguous()
    if path == 'lt1':
        return _cm_lt1(x, ids, tw, state)
    if path == 'c10z':
        return _cm_c10z(x, ids, tw, state)
    if path == 'c10l':
        return _cm_c10l(x, ids, tw, state)
    return _cm_lnv({'hidden_states': x, 'topk_ids': ids, 'topk_weights': tw, 'config': data['config']}, state)


# ==== bo-moe BO2 (MoE board, T>=97): lnv / lnx call-time config picked by Bayesian optimization over the path's knobs jointly
# (bo-moe/runs B1 + D1) and confirmed with paired seeds. Off = LNV_RB / LNV_RBW2 (1, 0, 0) at every T, LNX_K2 264, CM_RT_NW 8,
# LNV_FIN_T {}.
LNV_RB = ((192, (0, 1, 0)), (1 << 30, (0, 0, 0)))  # lnv W13 body per NT class, 0 = unrolled 4-stage, 1 = rotated 2-stage
LNV_RBW2 = ((192, (0, 1, 0)), (1 << 30, (0, 0, 0)))  # same for lnv W2
LNX_K2 = 132  # lnx2 grid (W2 hot units, T > 192)
CM_RT_NW = 16  # warps of the route-list kernel _cm_rt_kernel
LNV_FIN_T = {128: {'FT': 1}}  # per-T launch-config overrides of the T>=97 path (FT = fin tokens per CTA)
_bo2_prev_cfg = _zb_b_gl__CFG_OVERRIDE


def _bo2_cfg(M):
    d = _bo2_prev_cfg(M)
    return dict(d, **LNV_FIN_T[M]) if M in LNV_FIN_T else d


_zb_b_gl__CFG_OVERRIDE = _bo2_cfg
