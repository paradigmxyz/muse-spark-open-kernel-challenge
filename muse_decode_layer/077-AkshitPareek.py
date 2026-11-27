# okc: problem=muse_decode_layer
import os
import time
from typing import TypedDict
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents,gdc_wait
from torch import nn
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.srt.layers.muse_spark_layers import (
 MuseSpark1xNormPreservingResidualConnection,
 MuseSpark1xRMSNorm,
 MuseSpark1xRMSNormWithInputScale,
 )
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
class Config(TypedDict):
 batch:int
 q_len:int
 tokens:int
 hidden:int
 num_q_heads:int
 num_kv_heads:int
 head_dim:int
 page_size:int
 window:int
 rope_theta:float
 qk_scale_factor:float
 sm_scale:float
 kv_scale:float
 n_experts:int
 top_k:int
 local_experts:int
HIDDEN=8192
POST_NORM_EPS=1e-8
N_EXPERTS=256
TOP_K=8
LOCAL_EXPERTS=32
D_EXPERT=4096
SLICED_UNPOOL_MAX_TOKENS=8
UNPOOL_SLICE=HIDDEN//8
ROUTER_N,ROUTER_K=256,8192
SKINNY_MAX_M=256
WS_FLOATS=16*2**20
SEM_COUNT=16384
@triton.jit(do_not_specialize=["M"])
def _router_kernel(x_ptr,hi_ptr,lo_ptr,out_ptr,M,stride_xm,
 N:tl.constexpr,K:tl.constexpr,K_SPLIT:tl.constexpr,
 BN:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr,X_FP32:tl.constexpr=False):
 pid_n=tl.program_id(0)
 pid_k=tl.program_id(1)
 pid_m=tl.program_id(2)
 rn=pid_n*BN+tl.arange(0,BN)
 rm=pid_m*BM+tl.arange(0,BM)
 rk=tl.arange(0,BK)
 m_mask=rm<M
 k0=pid_k*K_SPLIT
 w_offs=rn[:,None]*K+ (k0+rk)[None,:]
 x_offs=rm[None,:]*stride_xm+ (k0+rk)[:,None]
 acc=tl.zeros((BN,BM),dtype=tl.float32)
 for _ in range(0,K_SPLIT,BK):
  hi=tl.load(hi_ptr+w_offs)
  lo=tl.load(lo_ptr+w_offs)
  xt=tl.load(x_ptr+x_offs,mask=m_mask[None,:],other=0.0)
  if X_FP32:
   x_hi=xt.to(tl.bfloat16)
   x_lo= (xt-x_hi.to(tl.float32)).to(tl.bfloat16)
   acc=tl.dot(hi,x_hi,acc)
   acc=tl.dot(lo,x_hi,acc)
   acc=tl.dot(hi,x_lo,acc)
  else:
   acc=tl.dot(hi,xt,acc)
   acc=tl.dot(lo,xt,acc)
  w_offs+=BK
  x_offs+=BK
 out_offs=rm[None,:]*N+rn[:,None]
 tl.atomic_add(out_ptr+out_offs,acc,mask=m_mask[None,:],sem="relaxed")
def _router_cfg(m):
 if m<=16:
  return 64,16,128,32,4,3
 if m<=32:
  return 64,32,128,32,4,3
 if m<=128:
  return 64,64,128,16,4,3
 return 64,64,128,8,4,3
def _router(x,state,cfg=None):
 m=x.shape[0]
 bn,bm,bk,split,warps,stages=cfg or _router_cfg(m)
 k_split=ROUTER_K//split
 bk=min(bk,k_split)
 out=torch.zeros((m,ROUTER_N),dtype=torch.float32,device=x.device)
 grid= (ROUTER_N//bn,split,triton.cdiv(m,bm))
 _router_kernel[grid](x,state["router_hi"],state["router_lo"],out,m,x.stride(0),
 N=ROUTER_N,K=ROUTER_K,K_SPLIT=k_split,BN=bn,BM=bm,BK=bk,
 X_FP32=x.dtype==torch.float32,num_warps=warps,num_stages=stages)
 return out
_SKINNY_CFG= {
 "qkv_gate": {8: ("c12",4,1,8),16: ("tma",64,256,2,4,4),32: ("tma",64,128,4,4,4)},
 "o": {16: ("tma",64,256,1,4,4),32: ("tma",64,128,1,4,6)},
 "pooler": {8: ("c12",4,1,4),16: ("tma",64,256,1,4,4),32: (64,128,1,4,7)},
 "unpooler": {16: ("tma",64,256,1,4,4),32: ("tma",64,128,1,4,6)},
 "unpooler_slice": {16: ("tma",64,256,4,4,4),32:None},
 }
def _skinny_cfg(layer,m,n):
 if m>SKINNY_MAX_M:
  return None
 key="unpooler_slice" if layer=="unpooler" and n<8192 else layer
 table=_SKINNY_CFG[key]
 if m<=8 and 8 in table:
  return table[8]
 return table.get(next(b for b in (16,32,128,256)if m<=b))
def _project(x,w,n,state,cfg,layer):
 pass
STREAM_WS_FLOATS=16*2**20
STREAM_SEM_COUNT=2**16
def repack_bf16_frag(w):
 n,k=w.shape
 s_count,t_count=n//16,k//16
 assert n%16==0 and k%128==0
 rows=torch.tensor(_FRAG_ROWS,device=w.device)
 cols=torch.tensor(_FRAG_COLS,device=w.device)
 return w.view(s_count,16,t_count,16).permute(0,2,1,3)[:,:,rows,cols].contiguous()
def stream_rb_scale(base):
 assert 1<=base<=120,base
 b=min(112,max(8, (base+4)//8*8))
 return b*0x01010101,2.0** (2* (base-b))
_C12N_A,_C12N_B= (0,1,4,5), (2,3,6,7)
def repack_c12n(packed):
 blk=packed["blk"]
 q=blk[:,:,:,4:].contiguous().view(torch.int32).to(torch.int64)&0xFFFFFFFF
 old= [12,28,8,24,4,20,0,16]
 xs= [(q>>p)&7 for p in old]
 ss= [(q>> (p+3))&1 for p in old]
 new=torch.zeros_like(q)
 for k in range(4):
  a,b=_C12N_A[k],_C12N_B[k]
  new|=xs[a]<< (8*k)|ss[a]<< (8*k+7)|xs[b]<< (8*k+4)|ss[b]<< (8* ((k+1)%4)+3)
 new= (new- (new>>31<<32)).to(torch.int32)
 out=dict(packed)
 nb=blk.clone()
 nb[:,:,:,4:]=new.view(torch.uint8).view(nb[:,:,:,4:].shape)
 out["blk"]=nb
 return out
STREAM_CFG= {
 ("pooler",1): (3,2,8,0,1,1,0),
 ("qkv_gate",1): (67,3,4,0,4,8,2),
 ("unpooler_slice",1): (0,3,8,0,1,2,2),
 ("pooler",8): (3,3,8,0,8,8,0),
 ("qkv_gate",8): (67,3,4,0,4,8,2),
 ("unpooler_slice",8): (0,2,8,0,4,8,2),
 ("pooler",16): (35,2,8,0,8,8,0),
 }
_SHARED_STREAM_CU = r"""#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
"""
_STREAM_CU = r"""// weights as A), with no shared memory, cp.async or barrier on the weights' path.
// cp.async, barriers) and, at m >= 16, every warp re-read the whole activation stage from shared
//   ldmatrix (rows past m read one shared zero row, so nothing pads x);
""" + _SHARED_STREAM_CU + r"""#define DEV __device__ __forceinline__
namespace okc_stream {
DEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
// 16 bytes from global memory, not allocated in L1; nothing when pred is 0 (the registers keep
DEV uint4 ldg_nc(const void*p,int pred){uint4 v;asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n""@q ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p),"r"(pred));return v;}DEV void cp_async16(uint32_t dst,const void*src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(dst),"l"(src):"memory");}DEV void mbar_init(uint32_t bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(count):"memory");}DEV void mbar_init_fence(){asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}DEV void cp_async_mbar_arrive(uint32_t bar){asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(bar):"memory");}DEV bool mbar_test(uint32_t bar,uint32_t parity){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}DEV void mbar_wait(uint32_t bar,uint32_t parity){asm volatile("{\n.reg .pred p;\nWAITP_%=:\n""mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n""@!p bra WAITP_%=;\n}\n"::"r"(bar),"r"(parity):"memory");}DEV void mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}DEV void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}DEV void tma_load_2d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"::"r"(dst),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(bar):"memory");}DEV void mbar_wait0(uint32_t bar){asm volatile("{\n.reg .pred p;\nWAIT_%=:\n""mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n""@!p bra WAIT_%=;\n}\n"::"r"(bar):"memory");}DEV void ldsm_x4(uint32_t addr,uint32_t*d){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]):"r"(addr));}DEV void mma16816(float*c,const uint32_t*a,const uint32_t*b){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}DEV uint32_t component(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}
// Thread block clusters: every thread of the cluster arrives (release) and waits (acquire); a
DEV void cluster_sync(){asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n":::"memory");}DEV uint32_t cluster_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;\n":"=r"(r));return r;}DEV uint32_t mapa(uint32_t addr,uint32_t rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(r):"r"(addr),"r"(rank));return r;}DEV void cluster_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");}DEV void cluster_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");}DEV void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(bar),"r"(bytes):"memory");}DEV void mbar_wait0_cluster(uint32_t bar){asm volatile("{\n.reg .pred p;\nWAITC_%=:\n""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n""@!p bra WAITC_%=;\n}\n"::"r"(bar):"memory");}DEV void st_async_v4(uint32_t raddr,float a,float b,float c,float d,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"::"r"(raddr),"f"(a),"f"(b),"f"(c),"f"(d),"r"(rbar):"memory");}DEV int atom_add_acq_rel(int*p,int v){int r;asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(r):"l"(p),"r"(v):"memory");return r;}DEV float ld_dsmem(uint32_t addr){float v;asm volatile("ld.shared::cluster.f32 %0, [%1];\n":"=f"(v):"r"(addr):"memory");return v;}
// every byte), so x + B = x | B and one LOP3 masks and ORs: the value comes out exactly
DEV void decode_c12(uint32_t l0,uint32_t l1,uint32_t q,uint32_t rb,uint32_t*a){const uint32_t hh=(q&0x80808080u)|((q>>4)&0x07070707u)|rb;const uint32_t hl=((q<<4)&0x80808080u)|(q&0x07070707u)|rb;a[0]=__byte_perm(l0,hh,0x7150);a[1]=__byte_perm(l0,hl,0x7352);a[2]=__byte_perm(l1,hh,0x6140);a[3]=__byte_perm(l1,hl,0x6342);}DEV void decode_c12n(uint32_t l0,uint32_t l1,uint32_t q,uint32_t rb,uint32_t*a){const uint32_t ha=(q&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(q,q,4)&0x87878787u)|rb;a[0]=__byte_perm(l0,ha,0x5140);a[1]=__byte_perm(l0,hb,0x5342);a[2]=__byte_perm(l1,ha,0x7160);a[3]=__byte_perm(l1,hb,0x7362);}DEV uint64_t sw128_desc(uint32_t addr){return static_cast<uint64_t>((addr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKC_WG(...)asm volatile(__VA_ARGS__)
#else
#define OKC_WG(...)__trap()
#endif
DEV void wg_fence(){OKC_WG("wgmma.fence.sync.aligned;\n":::"memory");}DEV void wg_commit(){OKC_WG("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>DEV void wg_wait(){OKC_WG("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}DEV void proxy_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}DEV void pin_u(uint32_t&r){asm volatile("":"+r"(r));}template<int N>DEV void wgmma_rs(float*d,const uint32_t*a,uint64_t db);template<>DEV void wgmma_rs<16>(float*d,const uint32_t*a,uint64_t db){OKC_WG("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n""wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));}template<>DEV void wgmma_rs<32>(float*d,const uint32_t*a,uint64_t db){OKC_WG("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n""wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ""{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"r"(1));}template<int FMT>struct Fmt;template<>struct Fmt<1>{static constexpr int WPS=6;static constexpr int SB=12288;DEV static size_t strip_base(int s,int T){return static_cast<size_t>(s>>2)*(T>>3)*12288+(s&3)*3072;}DEV static size_t strip_step(int T){return 3072;}DEV static void a_frag(const uint4*w,int kk,uint32_t rb,uint32_t*a){const uint4&l=w[kk>>1];decode_c12((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,component(w[4+(kk>>2)],kk&3),rb,a);}};template<>struct Fmt<2>:Fmt<1>{DEV static void a_frag(const uint4*w,int kk,uint32_t,uint32_t*a){const uint4&l=w[kk>>1];a[0]=(kk&1)?l.z:l.x;a[1]=(kk&1)?l.w:l.y;a[2]=component(w[4+(kk>>2)],kk&3);a[3]=a[0]^a[2];}};template<>struct Fmt<3>:Fmt<1>{DEV static void a_frag(const uint4*w,int kk,uint32_t rb,uint32_t*a){const uint4&l=w[kk>>1];decode_c12n((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,component(w[4+(kk>>2)],kk&3),rb,a);}};template<>struct Fmt<4>:Fmt<3>{};template<>struct Fmt<0>{static constexpr int WPS=8;static constexpr int SB=4096;DEV static size_t strip_base(int s,int T){return static_cast<size_t>(s)*(T>>3)*4096;}DEV static size_t strip_step(int T){return static_cast<size_t>(T>>3)*4096;}DEV static void a_frag(const uint4*w,int kk,uint32_t,uint32_t*a){a[0]=w[kk].x;a[1]=w[kk].y;a[2]=w[kk].z;a[3]=w[kk].w;}};template<int FC,int NT,int SPW,int D,int WARPS,int MB>__global__ void __launch_bounds__(WARPS*32,MB)
stream_kernel(const __nv_bfloat16* __restrict__ x,  // [m, K]
const uint4*__restrict__ wq,const int*__restrict__ exc_key,const float2*__restrict__ exc_val,
              __nv_bfloat16* __restrict__ out,      // [m, N]
float*__restrict__ work,int*__restrict__ sem,int m,int K,int N,int ws,int split,
              uint32_t rb, float scale, int slots, int cl, const __grid_constant__ CUtensorMap tmx) {
constexpr bool XHEAD=FC>=64;constexpr int FMT=FC%8,XR=(FC%64)/8;constexpr bool RING=XR>0;constexpr int XP=272,SLOT=(8*NT+1)*XP;using F=Fmt<FMT>;constexpr int BT=8*NT,NV=SPW*NT*4,NTHR=WARPS*32;constexpr bool WG=FMT==4,EXC=FMT==1||FMT==3||FMT==4;static_assert(!WG||(NT>=2&&SPW==1&&WARPS%4==0),"wgmma: N 16 / 32, warpgroups");constexpr bool WGR=WG&&RING;constexpr int NA=!WG&&(NT==1||(NT==2&&D==2))&&SPW==1?2:1;static_assert(D>=1&&(NT==1||NT==2||NT==4)&&(SPW==1||SPW==2)&&WARPS<=32,"");extern __shared__ __align__(16)uint8_t smem[];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int wk=WARPS/ws,wsi=warp%ws,wki=warp/ws;const int cs=blockIdx.x%split,g=blockIdx.x/split;const int T=K>>4,n_all=K>>7,s0=cs*n_all/split,s1=(cs+1)*n_all/split;const int n_stc=s1-s0,w0=wki*n_stc/wk,w1=(wki+1)*n_stc/wk;const int kc0=s0*128,kw0=w0*128,Kw=(w1-w0)*128;const int n_st=w1-w0;const int strip0=(g*ws+wsi)*SPW;const int mr=m<BT?m:BT;const int pitch=(n_all+split-1)/split*256+16;const uint32_t sx=smem_addr(smem);const int xoff=WG?(1024-static_cast<int>(sx&1023))&1023:0;const int n_kb=(n_all+split-1)/split*2;const int xend=WGR?xoff+XR*BT*256:RING?XR*SLOT:WG?xoff+n_kb*BT*128:(mr+1)*pitch;const uint32_t xb=sx+xoff;
  float* tile = reinterpret_cast<float*>(smem + xend) + warp * (NV * 32);
const char*wp[SPW];
#pragma unroll
for(int p=0;p<SPW;p++)wp[p]=reinterpret_cast<const char*>(wq)+F::strip_base(strip0,T)+p*F::strip_step(T)+static_cast<size_t>((kc0+kw0)>>7)*F::SB+lane*16;uint4 buf[D][SPW][F::WPS];
#pragma unroll
for(int d=0;d<D;d++)
#pragma unroll
for(int p=0;p<SPW;p++)
#pragma unroll
for(int j=0;j<F::WPS;j++)buf[d][p][j]=ldg_nc(wp[p]+d*F::SB+j*512,d<n_st);const int pieces=mr*16,n_cp=pieces<32?pieces:32;const uint32_t bars=sx+xend+WARPS*NV*32*4;if(RING){for(int i=tid;i<XR;i+=NTHR){mbar_init(bars+i*8,1);mbar_init(bars+(XR+i)*8,WARPS);}if(!WGR)for(int i=tid;i<XR*17;i+=NTHR)*reinterpret_cast<uint4*>(smem+(i/17)*SLOT+BT*XP+(i%17)*16)=make_uint4(0u,0u,0u,0u);
  } else {
for(int i=tid;i<n_stc;i+=NTHR)mbar_init(bars+i*8,n_cp);}if(RING){
  } else if (WG) {  // rows mr..BT-1 of every block are zeros (the MMA reads all BT rows)
for(int i=tid;i<n_kb*(BT-mr)*8;i+=NTHR){const int kb=i/((BT-mr)*8),rest=i-kb*((BT-mr)*8);*reinterpret_cast<uint4*>(smem+xoff+kb*BT*128+(mr+(rest>>3))*128+(rest&7)*16)=make_uint4(0u,0u,0u,0u);}
  } else {
for(int i=tid;i<(pitch>>4);i+=NTHR)*reinterpret_cast<uint4*>(smem+mr*pitch+i*16)=make_uint4(0u,0u,0u,0u);}
  // before pushing (so every CTA's rbar is initialized by then).
const bool push=cl==2&&split>1;const uint32_t rbar=bars+(RING?2*XR:(n_stc+1)&~1)*8,rbuf=rbar+16;if(push&&tid==0){mbar_init(rbar,1);mbar_init_fence();mbar_expect_tx(rbar,ws*32*NV*4);}mbar_init_fence();
__syncthreads();
if(push)cluster_arrive_relaxed();const uint32_t full_b=bars,empty_b=bars+XR*8;const int t_lo=warp*mr/WARPS,t_hi=(warp+1)*mr/WARPS;auto ring_issue=[&](int st){if constexpr(WGR){if(lane==0){const uint32_t slot=st%XR,fb=full_b+slot*8;mbar_expect_tx(fb,BT*256);tma_load_2d(xb+slot*(BT*256),&tmx,fb,kc0+st*128,0);tma_load_2d(xb+slot*(BT*256)+BT*128,&tmx,fb,kc0+st*128+64,0);}}else if(lane==0){const uint32_t slot=st%(RING?XR:1),fb=full_b+slot*8;if(warp==0)mbar_expect_tx(fb,mr*256);const __nv_bfloat16*xs=x+kc0+st*128;for(int t=t_lo;t<t_hi;t++)bulk_g2s(sx+slot*SLOT+t*XP,xs+static_cast<size_t>(t)*K,256,fb);}};
  int nxt = 0;  // this warp's next ring stage to issue
if(RING){if(!WGR||warp==0)for(;nxt<XR&&nxt<n_stc;nxt++)ring_issue(nxt);
  } else if (lane < n_cp) {
    const __nv_bfloat16* xs = x + kc0;
for(int st=warp*n_stc/WARPS;st<(warp+1)*n_stc/WARPS;st++){for(int i=lane;i<pieces;i+=32){const int r=i>>4,c=i&15;const uint32_t dst=WG?xb+(2*st+(c>>3))*(BT*128)+r*128+(((c&7)^(r&7))<<4):sx+r*pitch+st*256+c*16;cp_async16(dst,xs+static_cast<size_t>(r)*K+st*128+c*8);}cp_async_mbar_arrive(bars+st*8);}}int ekey[SPW][4];float2 eval[SPW][4];
#pragma unroll
for(int p=0;p<SPW;p++)
#pragma unroll
for(int j=0;j<4;j++){ekey[p][j]=-1;eval[p][j]=make_float2(0.f,0.f);if(EXC&&j<slots){const size_t e=static_cast<size_t>(strip0+p)*(32*slots)+32*j+lane;ekey[p][j]=__ldg(exc_key+e);eval[p][j]=__ldg(exc_val+e);}}auto row_addr=[&](int t){return RING?sx+(t<mr?t:BT)*XP:sx+(t<mr?t:mr)*pitch;};uint32_t xa0,xa1=0;if(NT==1){xa0=row_addr(lane&7)+(lane>>3)*16+kw0*2;
  } else {
const int t=((lane>>4)<<3)+(lane&7);xa0=row_addr(t)+((lane>>3)&1)*16+kw0*2;if(NT==4)xa1=row_addr(t+16)+((lane>>3)&1)*16+kw0*2;}float acc[NA][NV];
#pragma unroll
for(int u=0;u<NA;u++)
#pragma unroll
for(int v=0;v<NV;v++)acc[u][v]=0.f;if constexpr(WGR){
#pragma unroll
for(int v=0;v<NV;v++)tile[v*32+lane]=0.f;}const float inv_scale=1.f/scale;[[maybe_unused]]int prev_slot=-1;auto ring_produce=[&](int st){while(nxt<n_stc&&nxt<st+XR){const uint32_t eb=empty_b+(nxt%(RING?XR:1))*8,par=((nxt/(RING?XR:1))-1)&1;if(nxt>st){if(!mbar_test(eb,par))break;
      } else {
mbar_wait(eb,par);}ring_issue(nxt);nxt++;}};auto xval=[&](uint32_t slot,int t,int kc){const uint8_t*p=WGR?smem+xoff+slot*(BT*256)+(kc>>6)*(BT*128)+t*128+((((kc>>3)&7)^(t&7))<<4)+(kc&7)*2:smem+slot*SLOT+t*XP+kc*2;return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));};auto ring_patch=[&](int st,uint32_t slot){if constexpr(EXC&&RING){const int sk0=kc0+st*128;
#pragma unroll
for(int p=0;p<SPW;p++){unsigned hm[4];
#pragma unroll
for(int j=0;j<4;j++){const int kr=(ekey[p][j]&0xffff)-sk0;hm[j]=__ballot_sync(0xffffffffu,ekey[p][j]>=0&&static_cast<unsigned>(kr)<128u);}while(hm[0]|hm[1]|hm[2]|hm[3]){const int j=hm[0]?0:hm[1]?1:hm[2]?2:3;const unsigned mj=j==0?hm[0]:j==1?hm[1]:j==2?hm[2]:hm[3];const int src=__ffs(mj)-1;if(j==0)hm[0]&=mj-1;else if(j==1)hm[1]&=mj-1;else if(j==2)hm[2]&=mj-1;else hm[3]&=mj-1;const int key=j==0?ekey[p][0]:j==1?ekey[p][1]:j==2?ekey[p][2]:ekey[p][3];const float2 ev=j==0?eval[p][0]:j==1?eval[p][1]:j==2?eval[p][2]:eval[p][3];const int hk=__shfl_sync(0xffffffffu,key,src);const float ex=__shfl_sync(0xffffffffu,ev.x,src),de=__shfl_sync(0xffffffffu,ev.y,src);const int r=hk>>16,kc=(hk&0xffff)-sk0;if((r&7)==(lane>>2)){
#pragma unroll
for(int jt=0;jt<NT;jt++)
#pragma unroll
for(int cc=0;cc<2;cc++){const int t=jt*8+(lane&3)*2+cc;const float xv=t<mr?xval(slot,t,kc):0.f;const float dv=(xv*ex-xv*de)*inv_scale;if constexpr(WG){tile[((p*NT+jt)*4+cc)*32+lane]+=r<8?dv:0.f;tile[((p*NT+jt)*4+2+cc)*32+lane]+=r<8?0.f:dv;
                  } else {
acc[0][(p*NT+jt)*4+cc]+=r<8?dv:0.f;acc[0][(p*NT+jt)*4+2+cc]+=r<8?0.f:dv;}}}}}}};auto compute=[&](const uint4(&w)[SPW][F::WPS],uint32_t xo,uint32_t bar,int st){if constexpr(WG){uint32_t xs0=xb+((kw0+xo/2)>>6)*(BT*128);[[maybe_unused]]uint32_t slot=0;if constexpr(WGR){slot=st%XR;if(warp==0)ring_produce(st);mbar_wait(full_b+slot*8,(st/XR)&1);xs0=xb+slot*(BT*256);ring_patch(st,slot);}
#pragma unroll
for(int h=0;h<2;h++){uint32_t a[4][4];
#pragma unroll
for(int j=0;j<4;j++){F::a_frag(w[0],4*h+j,rb,a[j]);
#pragma unroll
for(int r=0;r<4;r++)pin_u(a[j][r]);}wg_fence();
#pragma unroll
for(int j=0;j<4;j++)wgmma_rs<BT>(acc[0],a[j],sw128_desc(xs0+h*(BT*128)+j*32));wg_commit();wg_wait<1>();if constexpr(WGR){if(h==0&&prev_slot>=0){
            __syncwarp();
if(lane==0)mbar_arrive(empty_b+prev_slot*8);}}}if constexpr(WGR)prev_slot=static_cast<int>(slot);
    } else {
[[maybe_unused]]uint32_t slot=0;if constexpr(RING){slot=st%XR;ring_produce(st);mbar_wait(full_b+slot*8,(st/XR)&1);xo=slot*SLOT;ring_patch(st,slot);
    } else {
mbar_wait0(bar);}
#pragma unroll
for(int kp=0;kp<4;kp++){uint32_t b[2][NT][2];if constexpr(NT==1){uint32_t r[4];ldsm_x4(xa0+xo+kp*64,r);b[0][0][0]=r[0];b[0][0][1]=r[1];b[1][0][0]=r[2];b[1][0][1]=r[3];
      } else {
#pragma unroll
for(int h=0;h<2;h++){uint32_t r[4];ldsm_x4(xa0+xo+(2*kp+h)*32,r);b[h][0][0]=r[0];b[h][0][1]=r[1];b[h][1][0]=r[2];b[h][1][1]=r[3];if constexpr(NT==4){ldsm_x4(xa1+xo+(2*kp+h)*32,r);b[h][2][0]=r[0];b[h][2][1]=r[1];b[h][3][0]=r[2];b[h][3][1]=r[3];}}}
#pragma unroll
for(int h=0;h<2;h++){
#pragma unroll
for(int p=0;p<SPW;p++){uint32_t a[4];F::a_frag(w[p],2*kp+h,rb,a);
#pragma unroll
for(int j=0;j<NT;j++)mma16816(&acc[h%NA][(p*NT+j)*4],a,b[h][j]);}}}if constexpr(RING){
      __syncwarp();
if(lane==0)mbar_arrive(empty_b+slot*8);}}};if constexpr(WG&&!RING){for(int st=w0;st<w1;st++)mbar_wait0(bars+st*8);proxy_fence_async();}const int r0=lane>>2,c0=(lane&3)*2;float corr[NV];
#pragma unroll
for(int v=0;v<NV;v++)corr[v]=0.f;auto exc_pass=[&](float*tgt){const __nv_bfloat16*xt=reinterpret_cast<const __nv_bfloat16*>(smem);
#pragma unroll
for(int p=0;p<SPW;p++)
#pragma unroll
for(int j=0;j<4;j++){const int key=ekey[p][j],kr=(key&0xffff)-kc0;unsigned hits=__ballot_sync(0xffffffffu,key>=0&&kr>=kw0&&kr<kw0+Kw);while(hits){const int src=__ffs(hits)-1;hits&=hits-1;const int hk=__shfl_sync(0xffffffffu,key,src);const float ex=__shfl_sync(0xffffffffu,eval[p][j].x,src);const float de=__shfl_sync(0xffffffffu,eval[p][j].y,src);const int r=hk>>16,kc=(hk&0xffff)-kc0;if((r&7)==r0){
#pragma unroll
for(int jt=0;jt<NT;jt++)
#pragma unroll
for(int cc=0;cc<2;cc++){const int t=jt*8+c0+cc;if(t<mr){const float xv=__bfloat162float(WG?xt[(xoff+(kc>>6)*BT*128+t*128+((((kc>>3)&7)^(t&7))<<4))/2+(kc&7)]:xt[t*(pitch>>1)+kc]);const float dv=xv*ex-xv*de;if(r<8)tgt[(p*NT+jt)*4+cc]+=dv;
                  else
tgt[(p*NT+jt)*4+2+cc]+=dv;}}}}}};if(EXC&&!RING&&XHEAD){for(int st=w0;st<w1;st++)mbar_wait0(bars+st*8);exc_pass(corr);}int it=0;uint32_t xo=0,bar=bars+(kw0>>7)*8;for(;it+D<=n_st;it+=D){
#pragma unroll
for(int d=0;d<D;d++){compute(buf[d],xo+d*256,bar+d*8,it+d);const int more=it+d+D<n_st;
#pragma unroll
for(int p=0;p<SPW;p++)
#pragma unroll
for(int j=0;j<F::WPS;j++)buf[d][p][j]=ldg_nc(wp[p]+(d+D)*F::SB+j*512,more);}xo+=D*256;bar+=D*8;
#pragma unroll
for(int p=0;p<SPW;p++)wp[p]+=D*F::SB;}
#pragma unroll
for(int d=0;d<D-1;d++)if(it+d<n_st)compute(buf[d],xo+d*256,bar+d*8,it+d);
  if constexpr (WG) wg_wait<0>();  // every wgmma retired before the accumulators are read
if constexpr(WGR){
#pragma unroll
for(int v=0;v<NV;v++)acc[0][v]+=tile[v*32+lane];}float res[NV];
#pragma unroll
for(int v=0;v<NV;v++)res[v]=(NA==2?acc[0][v]+acc[NA-1][v]:acc[0][v])*scale;if(EXC&&!RING&&!XHEAD)exc_pass(res);
#pragma unroll
for(int v=0;v<NV;v++)res[v]+=corr[v];
  // The K slices of this CTA's strips meet in shared memory (in slice order), in the tiles of the
const bool lead=wki==0,dsm=cl==1&&split>1;
  if (push) cluster_wait();  // (every thread: it arrived at the start)
if(wk>1){
    __syncwarp();
#pragma unroll
for(int v=0;v<NV;v++)tile[v*32+lane]=res[v];
    __syncthreads();
if(!lead&&!dsm)return;if(lead)for(int i=1;i<wk;i++){const float*o=tile+i*ws*(NV*32);
#pragma unroll
for(int v=0;v<NV;v++)res[v]+=o[v*32+lane];}}if(push){if(!lead)return;const int lpc=32/split,me=static_cast<int>(cluster_rank()),q=lane/lpc;const uint32_t dst=rbuf+((me*ws+wsi)*lpc+lane%lpc)*NV*4;
#pragma unroll
for(int v=0;v<NV;v+=4)st_async_v4(mapa(dst+v*4,q),res[v],res[v+1],res[v+2],res[v+3],mapa(rbar,q));if(q!=me)return;mbar_wait0_cluster(rbar);
#pragma unroll
for(int v=0;v<NV;v++)res[v]=0.f;for(int r=0;r<split;r++){const float*src=reinterpret_cast<const float*>(smem+(rbuf-sx))+((r*ws+wsi)*lpc+lane%lpc)*NV;
#pragma unroll
for(int v=0;v<NV;v++)res[v]+=src[v];}}else if(dsm){if(lead){
      __syncwarp();
#pragma unroll
for(int v=0;v<NV;v++)tile[v*32+lane]=res[v];}
    cluster_sync();  // every partial is in
const bool root=cluster_rank()==0;if(root&&lead){const uint32_t ta=smem_addr(tile)+lane*4;for(int c=1;c<split;c++){const uint32_t ra=mapa(ta,c);
#pragma unroll
for(int v=0;v<NV;v++)res[v]+=ld_dsmem(ra+v*128);}}cluster_sync();if(!root||!lead)return;}else if(split>1){const size_t ts=static_cast<size_t>(strip0/SPW);float*wt=work+ts*split*NV*32;
#pragma unroll
for(int v=0;v<NV;v++)wt[(cs*NV+v)*32+lane]=res[v];
__syncwarp();
int arrived=0;if(lane==0)arrived=atom_add_acq_rel(sem+ts,1);arrived=__shfl_sync(0xffffffffu,arrived,0);if(arrived!=split-1)return;
__syncwarp();
#pragma unroll
for(int v=0;v<NV;v++)res[v]=0.f;for(int c=0;c<split;c++){
#pragma unroll
for(int v=0;v<NV;v++)res[v]+=__ldcg(wt+(c*NV+v)*32+lane);}if(lane==0)atomicExch(sem+ts,0);}
#pragma unroll
for(int j=0;j<NT;j++)
#pragma unroll
for(int cc=0;cc<2;cc++){const int t=j*8+c0+cc;if(t>=m)continue;
#pragma unroll
for(int p=0;p<SPW;p++)
#pragma unroll
for(int rr=0;rr<2;rr++)out[static_cast<size_t>(t)*N+(strip0+p)*16+r0+rr*8]=__float2bfloat16(res[(p*NT+j)*4+rr*2+cc]);}}
}  // namespace okc_stream
static PFN_cuTensorMapEncodeTiled_v12000 okc_stream_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;if(!fn){void*p=nullptr;cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION>=12050
const cudaError_t e=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q);
#else
const cudaError_t e=cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);
#endif
if(e==cudaSuccess&&q==cudaDriverEntryPointSuccess)fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);}return fn;}
// fmt 1: wq = repack_c12's blk, exc_* its tables, rb = B in every byte, scale = 2^(2 (base - B));
int64_t stream_gemm(int64_t x, int64_t wq, int64_t exc_key, int64_t exc_val, int64_t slots, int64_t out,
int64_t work,int64_t sem,int64_t stream,int64_t m,int64_t K,int64_t N,int64_t fmt,int64_t nt,int64_t spw,int64_t d,int64_t warps,int64_t mb,int64_t ws,int64_t split,
                    int64_t rb, double scale, int64_t cl) {
const int64_t fmt_k=fmt;fmt%=64;if(ws<=0||warps%ws||N%(16*spw*ws)||K%128||split<1||split>K/128||m>8*nt||K>65536||(cl&&split>16)||(cl==2&&32%split)||(fmt%8==4&&(ws%4||nt<2))||(fmt/8&&ws!=warps))return 2;const int kc=static_cast<int>((K/128+split-1)/split*128),bt=static_cast<int>(8*nt);const int mr=static_cast<int>(m<bt?m:bt);const int nv=static_cast<int>(spw*nt*4);const int xr=static_cast<int>(fmt/8),bf=static_cast<int>(fmt%8);const int xbytes=xr?(bf==4?1024+xr*bt*256:xr*(bt+1)*272):bf==4?1024+kc/64*bt*128:(mr+1)*(kc*2+16);const int smem=xbytes+static_cast<int>(warps)*nv*32*4+(xr?16*xr:kc/128*8)+32+(cl==2?static_cast<int>(ws)*32*nv*4:0);if(smem>227*1024)return 3;const dim3 grid(static_cast<unsigned>(N/(16*spw*ws)*split));CUtensorMap tmx;std::memset(&tmx,0,sizeof(tmx));if(xr&&bf==4){auto fn=okc_stream_encode_fn();if(!fn)return 20;const cuuint64_t dims[2]={static_cast<cuuint64_t>(K),static_cast<cuuint64_t>(m)};const cuuint64_t strides[1]={static_cast<cuuint64_t>(K)*2};const cuuint32_t box[2]={64u,static_cast<cuuint32_t>(bt)};const cuuint32_t es[2]={1u,1u};if(fn(&tmx,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,reinterpret_cast<void*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return 21;}cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);cudaLaunchConfig_t lc={};lc.gridDim=grid;lc.dynamicSmemBytes=smem;lc.stream=st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(split);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  lc.attrs = attr;
  lc.numAttrs = cl && split > 1 ? 1 : 0;
#define OKC_CASE(FM, NT, P, DD, W, MB)                                                                  \
 if(fmt_k==FM&&nt==NT&&spw==P&&d==DD&&warps==W&&mb==MB){ \
    auto* kern = okc_stream::stream_kernel<FM, NT, P, DD, W, MB>;                                       \
static bool attr_set=false; \
 if(!attr_set){ \
 cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,227*1024); \
 cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1); \
 attr_set=true; \
 } \
 lc.blockDim=dim3(W*32); \
 const cudaError_t err=cudaLaunchKernelEx( \
 &lc,kern,reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<const uint4*>(wq), \
reinterpret_cast<const int*>(exc_key),reinterpret_cast<const float2*>(exc_val), \
 reinterpret_cast<__nv_bfloat16*>(out),reinterpret_cast<float*>(work),reinterpret_cast<int*>(sem), \
static_cast<int>(m),static_cast<int>(K),static_cast<int>(N),static_cast<int>(ws), \
 static_cast<int>(split),static_cast<uint32_t>(rb),static_cast<float>(scale),static_cast<int>(slots), \
        static_cast<int>(cl), tmx);                                                                     \
return err==cudaSuccess?0:1000+static_cast<int64_t>(err); \
 }
  // OKC_CASES_BEGIN (stream_host.STREAM_BUILT: fmt, nt, spw, D, warps, mb)
OKC_CASE(0,1,1,2,4,0)OKC_CASE(0,1,1,3,4,0)OKC_CASE(0,1,1,2,8,0)OKC_CASE(0,1,1,3,8,0)OKC_CASE(0,2,1,2,4,0)OKC_CASE(0,2,1,2,8,0)OKC_CASE(0,4,1,2,4,0)OKC_CASE(0,4,1,2,8,0)OKC_CASE(2,1,1,2,4,0)OKC_CASE(2,1,1,3,4,0)OKC_CASE(2,1,1,2,8,0)OKC_CASE(2,1,1,3,8,0)OKC_CASE(0,1,1,2,16,0)OKC_CASE(2,1,1,3,16,0)OKC_CASE(0,4,1,2,16,0)OKC_CASE(3,1,1,2,4,0)OKC_CASE(3,1,1,3,4,0)OKC_CASE(3,1,1,4,4,0)OKC_CASE(3,1,1,2,8,0)OKC_CASE(3,1,1,3,8,0)OKC_CASE(3,1,1,4,8,0)OKC_CASE(3,2,1,2,4,0)OKC_CASE(3,2,1,3,4,0)OKC_CASE(3,2,1,2,8,0)OKC_CASE(3,2,1,3,8,0)OKC_CASE(3,4,1,2,4,0)OKC_CASE(3,4,1,2,8,0)OKC_CASE(3,1,1,2,16,0)OKC_CASE(3,1,1,3,16,0)OKC_CASE(3,4,1,2,16,0)OKC_CASE(3,2,1,2,16,0)OKC_CASE(0,2,1,2,16,0)OKC_CASE(2,2,1,2,8,0)OKC_CASE(2,4,1,2,8,0)OKC_CASE(35,2,1,2,4,0)OKC_CASE(35,2,1,2,8,0)OKC_CASE(35,2,1,2,16,0)OKC_CASE(35,4,1,2,4,0)OKC_CASE(35,4,1,2,8,0)OKC_CASE(35,4,1,2,16,0)OKC_CASE(51,2,1,2,8,0)OKC_CASE(51,2,1,2,16,0)OKC_CASE(51,4,1,2,8,0)OKC_CASE(51,4,1,2,16,0)OKC_CASE(35,2,1,3,8,0)OKC_CASE(32,2,1,2,8,0)OKC_CASE(32,2,1,2,16,0)OKC_CASE(32,4,1,2,8,0)OKC_CASE(32,4,1,2,16,0)OKC_CASE(48,2,1,2,8,0)OKC_CASE(48,4,1,2,8,0)OKC_CASE(36,2,1,2,4,0)OKC_CASE(36,2,1,2,8,0)OKC_CASE(36,4,1,2,4,0)OKC_CASE(36,4,1,2,8,0)OKC_CASE(36,4,1,2,8,2)
  OKC_CASE(36, 2, 1, 2, 16, 0) OKC_CASE(36, 4, 1, 2, 16, 0) OKC_CASE(52, 4, 1, 2, 8, 0) OKC_CASE(52, 2, 1, 2, 8, 0)
  // OKC_CASES_END
#undef OKC_CASE
return 1;}
"""
_FRAG_ROWS= [[l//4+dr for dr in (0,0,8,8,0,0,8,8)]for l in range(32)]
_FRAG_COLS= [[2* (l%4)+dc for dc in (0,1,0,1,8,9,8,9)]for l in range(32)]
_NIBBLE_POS= [12,28,8,24,4,20,0,16]
def _c12_base(hi7):
 counts=torch.bincount(hi7.flatten(),minlength=128)
 windows=torch.stack([counts[b:b+8].sum()for b in range(121)])
 return int(windows.argmax())
def repack_c12(w):
 n,k=w.shape
 s_count,t_count=n//16,k//16
 assert n%64==0 and k%128==0
 dev=w.device
 rows=torch.tensor(_FRAG_ROWS,device=dev)
 cols=torch.tensor(_FRAG_COLS,device=dev)
 bits=w.view(torch.int16).to(torch.int32)&0xFFFF
 frag=bits.view(s_count,16,t_count,16).permute(0,2,1,3)[:,:,rows,cols]
 lo,hi=frag&0xFF,frag>>8
 sign,hi7=hi>>7,hi&0x7F
 base=_c12_base(hi7)
 x=hi7-base
 exc= (x<0)| (x>7)
 x=x.clamp(0,7)
 nib= (sign<<3)|x
 lo_plane=lo.to(torch.uint8).view(s_count,t_count//2,2,32,8).permute(0,1,3,2,4)
 lo_plane=lo_plane.reshape(s_count,t_count//2,32,16).contiguous()
 word=torch.zeros(frag.shape[:-1],dtype=torch.int64,device=dev)
 for v,pos in enumerate(_NIBBLE_POS):
  word|=nib[...,v].to(torch.int64)<<pos
 word= (word- (word>>31<<32)).to(torch.int32)
 q_plane=word.view(s_count,t_count//4,4,32).permute(0,1,3,2).contiguous()
 s_i,t_i,l_i,v_i=exc.nonzero(as_tuple=True)
 r_i=rows[l_i,v_i]
 k_i=t_i*16+cols[l_i,v_i]
 order=torch.argsort(s_i* (16*k)+k_i*16+r_i)
 s_i,r_i,k_i=s_i[order],r_i[order],k_i[order]
 t_i,l_i,v_i=t_i[order],l_i[order],v_i[order]
 dec_bits= (((sign<<7)| (x+base))<<8|lo)[s_i,t_i,l_i,v_i]
 dec= (dec_bits- (dec_bits>>15<<16)).to(torch.int16).view(torch.bfloat16).float()
 exact=w[s_i*16+r_i,k_i].float()
 counts=torch.bincount(s_i,minlength=s_count)
 slots=max(1, (int(counts.max())+31)//32)if s_i.numel()else 1
 assert slots<=4, f"{int(counts.max())} exceptions in one strip"
 e_pad=32*slots
 first=torch.cumsum(counts,0)-counts
 j_i=torch.arange(s_i.numel(),device=dev)-first[s_i]
 exc_key=torch.full((s_count,e_pad),-1,dtype=torch.int32,device=dev)
 exc_val=torch.zeros((s_count,e_pad,2),dtype=torch.float32,device=dev)
 exc_key[s_i,j_i]= ((r_i<<16)|k_i).to(torch.int32)
 exc_val[s_i,j_i]=torch.stack((exact,dec),dim=1)
 lo_st=lo_plane.view(s_count,t_count//8,4,32,16)
 q_st=q_plane.view(torch.uint8).view(s_count,t_count//8,2,32,16)
 blk=torch.cat((lo_st,q_st),dim=2).view(s_count//4,4,t_count//8,6,32,16)
 blk=blk.permute(0,2,1,3,4,5).contiguous()
 return {
 "blk":blk,"base":base,"slots":slots,"n_exc":int(s_i.numel()),
 "exc_key":exc_key.contiguous(),"exc_val":exc_val.contiguous(),
 }
GEMM_WS_FLOATS=8*2**20
GEMM_SEM_COUNT=4096
_GEMM_CFG= {
 ("qkv_gate",128): ("wg",1,72,8,4,1,1,1),
 ("pooler",128): ("wg",1,64,8,2,2,1,1),
 ("unpooler",128): ("cublas","tc"),
 }
_GEMM_SEL=dict(_GEMM_CFG)
def _gemm_ext(prod=False):
 return None
def _gemm_state(state,dev,prod=False):
 state["gemm_ws"]=torch.empty(GEMM_WS_FLOATS,dtype=torch.float32,device=dev)
 state["gemm_sem"]=torch.zeros(GEMM_SEM_COUNT,dtype=torch.int32,device=dev)
 state["gemm_err"]=torch.zeros(1,dtype=torch.int32,device=dev)
 _gemm_ext(prod)
 for (layer,m),cfg in _GEMM_SEL.items():
  if cfg[0]=="wg" and cfg[7]:
   _wblk(state,layer,cfg[2]if cfg[1]else 128)
  if cfg== ("cublas","tc")and "wt_"+layer not in state:
   state["wt_"+layer]=state[layer].t().contiguous()
def _wblk(state,layer,rb):
 key= f"wblk_{layer}_{rb}"
 if key not in state:
  w=state[layer]
  n,k=w.shape
  t=w.view(n//rb,rb,k//64,8,8).permute(0,2,1,3,4)
  r=torch.arange(rb,device=w.device)
  src=torch.arange(8,device=w.device)[None,:]^ (r%8)[:,None]
  state[key]=t[:,:,r[:,None],src].contiguous()
 return state[key]
def _gemm_c12(x,layer,n,state,cfg):
 pass
def _gemm(x,w,n,state,cfg,query=0,wb=None):
 m,k=x.shape
 xa,nb,stages,split,mode,mc,blk=cfg
 x=x.contiguous()
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
 rc=_gemm_ext().gemm_wg(x.data_ptr(),w.data_ptr(),wb.data_ptr()if blk else 0,out.data_ptr(),
 state["gemm_ws"].data_ptr(),
 state["gemm_sem"].data_ptr(),state["gemm_err"].data_ptr(),
 torch.cuda.current_stream().cuda_stream,m,n,k,xa,nb,stages,split,mode,mc,
 query)
 if query:
  return rc
 assert rc==0, f"gemm_wg rc={rc} for m={m} n={n} k={k} {cfg}"
 return out
def _cublas(x,w,n,state,variant,layer):
 if variant=="lin":
  return torch.nn.functional.linear(x,w[:n])
 if variant=="tc":
  return torch.mm(x,state["wt_"+layer][:,:n])
 if variant=="wx":
  return torch.mm(w[:n],x.t()).t()
 return x@w[:n].T
def _gemm_run(x,layer,n,state,cfg):
 if cfg[0]=="wg":
  wb=_wblk(state,layer,cfg[2]if cfg[1]else 128)if cfg[7]else None
  return _gemm(x,state[layer],n,state,cfg[1:],wb=wb)
 if cfg[0]=="c12":
  return _gemm_c12(x,layer,n,state,cfg[1:])
 return _cublas(x,state[layer],n,state,cfg[1],layer)
_STREAM_TC_CU = r"""// Skinny GEMM out[m, N] = x[m, K] @ W[N, K].T for 8 < m <= 32 on H200, "production-style": a CTA
// per-warp mma.sync (A from registers, B by ldmatrix) and its decode sit on every warp's critical
// path; production's Triton kernel (TMA ring, 4 warps, wgmma from shared memory) streams BF16 at
//   that tile (their exact values, pre-scaled and checked exact on the host, exc_sb), so nothing is
""" + _SHARED_STREAM_CU + r"""#include <type_traits>
#define DEV __device__ __forceinline__
namespace okc_tc {
DEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV uint32_t component(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}DEV void mbar_init(uint32_t bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(count):"memory");}DEV void mbar_init_fence(){asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}DEV void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(bar),"r"(bytes):"memory");}DEV void mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}constexpr long long TIMEOUT=400000000LL;DEV bool mbar_try_wait(uint32_t bar,uint32_t parity){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}DEV bool mbar_try_wait0_cluster(uint32_t bar){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar):"memory");return ok!=0;}DEV void mbar_wait(uint32_t bar,uint32_t parity,bool&dead,int*err,int code){if(dead||mbar_try_wait(bar,parity))return;const long long t0=clock64();while(!mbar_try_wait(bar,parity)){if(clock64()-t0>TIMEOUT){dead=true;atomicExch(err,code);
      return;
}}}DEV void mbar_wait0_cluster(uint32_t bar,bool&dead,int*err,int code){if(dead||mbar_try_wait0_cluster(bar))return;const long long t0=clock64();while(!mbar_try_wait0_cluster(bar)){if(clock64()-t0>TIMEOUT){dead=true;atomicExch(err,code);
      return;
}}}DEV void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}DEV void tma_load_2d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"::"r"(dst),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(bar):"memory");}
// The same two with an L2 cache policy (createpolicy): weights evict_first, x evict_last (flags & 1).
DEV void bulk_g2s_hint(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}DEV void tma_load_2d_hint(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,uint64_t pol){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"" [%0], [%1, {%2, %3}], [%4], %5;\n"::"r"(dst),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(bar),"l"(pol):"memory");}DEV uint64_t policy_evict_first(){uint64_t p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n":"=l"(p));return p;}DEV uint64_t policy_evict_last(){uint64_t p;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n":"=l"(p));return p;}DEV void tma_prefetch_desc(const CUtensorMap*map){asm volatile("prefetch.tensormap [%0];\n"::"l"(reinterpret_cast<uint64_t>(map)):"memory");}DEV void named_bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}DEV void proxy_fence_async(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}DEV void cluster_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");}DEV void cluster_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");}DEV uint32_t cluster_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;\n":"=r"(r));return r;}DEV uint32_t mapa(uint32_t addr,uint32_t rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(r):"r"(addr),"r"(rank));return r;}DEV void st_async_v4(uint32_t raddr,float a,float b,float c,float d,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"::"r"(raddr),"f"(a),"f"(b),"f"(c),"f"(d),"r"(rbar):"memory");}DEV int atom_add_acq_rel(int*p,int v){int r;asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(r):"l"(p),"r"(v):"memory");return r;}DEV void ldsm_x4(uint32_t addr,uint32_t*d){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]):"r"(addr));}DEV void mma16816(float*c,const uint32_t*a,const uint32_t*b){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}DEV void sts32(uint32_t addr,uint32_t v){asm volatile("st.shared.b32 [%0], %1;\n"::"r"(addr),"r"(v):"memory");}DEV void sts16(uint32_t addr,uint16_t v){asm volatile("st.shared.b16 [%0], %1;\n"::"r"(addr),"h"(v):"memory");}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKC_WG(...)asm volatile(__VA_ARGS__)
#else
#define OKC_WG(...)__trap()
#endif
DEV void wg_fence(){OKC_WG("wgmma.fence.sync.aligned;\n":::"memory");}DEV void wg_commit(){OKC_WG("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>DEV void wg_wait(){OKC_WG("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}DEV uint64_t sw128_desc(uint32_t addr){return static_cast<uint64_t>((addr&0x3FFFFu)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);}template<int N>DEV void wgmma_ss(float*d,uint64_t da,uint64_t db);template<>DEV void wgmma_ss<16>(float*d,uint64_t da,uint64_t db){OKC_WG("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n""wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"l"(da),"l"(db),"r"(1));}template<>DEV void wgmma_ss<32>(float*d,uint64_t da,uint64_t db){OKC_WG("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n""wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ""%16, %17, p, 1, 1, 0, 0;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"l"(da),"l"(db),"r"(1));}DEV void decode_c12n(uint32_t l0,uint32_t l1,uint32_t q,uint32_t rb,uint32_t*a){const uint32_t ha=(q&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(q,q,4)&0x87878787u)|rb;a[0]=__byte_perm(l0,ha,0x5140);a[1]=__byte_perm(l0,hb,0x5342);a[2]=__byte_perm(l1,ha,0x7160);a[3]=__byte_perm(l1,hb,0x7362);}
// MODE 1 loading the words, every x fragment and the exceptions of its sub-stage first and freeing the
// flags & 1: L2 policies on the copies (weights evict_first, x evict_last).
// TM teams (MODE 1 / 5 / 6): TM x G warpgroups, team t taking sub-stages t KS / TM .. of every slot
template<int NB,int G,int R,int KS,int MODE,int TM>__global__ void __launch_bounds__(G*TM*(MODE==16?64:128)+32,1)tc_kernel(const uint8_t*__restrict__ wq,const int*__restrict__ exc_key,const int*__restrict__ exc_sb,const float2*__restrict__ exc_val,
          __nv_bfloat16* __restrict__ out,       // [m, N]
float*__restrict__ work,int*__restrict__ sem,int*__restrict__ err,int m,int K,int N,int split,
          uint32_t rb, float scale, int slots, int cl, int flags, const __grid_constant__ CUtensorMap tmx) {
constexpr bool HALF=MODE==16;constexpr bool LEAN=MODE>=11,SLOT_TEAMS=MODE==12||HALF,NO_EXC=MODE==13||MODE==15,NO_MMA=MODE==14||MODE==15,NO_DEC=MODE==15;constexpr bool FIX=LEAN&&!NO_EXC;constexpr bool MMA=MODE==1||MODE==4||MODE==5||MODE==6||MODE==7||LEAN;constexpr bool EARLY=MODE==7;constexpr bool WAIT_ONLY=MODE==3||MODE==5||MODE==6;constexpr int SPW=MODE==4?2:1;static_assert((KS==1&&TM==1)||MMA,"the decoded-tile modes take one 128-k sub-stage a slot");static_assert(MODE!=0,"MODE 0 read exc_sb's old layout (exact values per slot); it is gone");static_assert((SLOT_TEAMS?R%TM:KS%TM)==0&&(TM==1||SPW==1),"each team takes KS / TM sub-stages of every slot (or, SLOT_TEAMS, every TM-th slot)");static_assert(!EARLY||KS==TM,"MODE 7 holds one sub-stage a warp in registers");static_assert(!HALF||G==1,"half groups: one a CTA");constexpr int WPT=HALF?2:4,WST=HALF?6144:12288;constexpr int NT=NB/8,NV=NT*4,NCW=G*TM*WPT,NPW=G*WPT,NGR=G*SPW,KPT=SLOT_TEAMS?KS:KS/TM;constexpr int XB=NB*256,XBS=KS*XB,WGS=KS*WST,SLOTB=XBS+NGR*WGS,DT=16384;static_assert(SLOTB%1024==0&&(TM-1)*NPW*NV*32*4<=R*SLOTB,"");extern __shared__ __align__(1024)uint8_t smem_raw[];const uint32_t sraw=smem_addr(smem_raw);const uint32_t pad=(1024u-(sraw&1023u))&1023u,sb=sraw+pad;uint8_t*smem=smem_raw+pad;const uint32_t ring=sb,dec=sb+R*SLOTB,bars=dec+(MMA?0:2*G*DT),full_b=bars,empty_b=bars+R*8;const uint32_t rbar=bars+2*R*8,rbuf=rbar+16;const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int cs=blockIdx.x%split,gc=blockIdx.x/split;const int T=K>>4,n_all=K/(128*KS),s0=cs*n_all/split,n_stc=(cs+1)*n_all/split-s0;const bool push=cl==2&&split>1;bool dead=false;
  if (tid == 0) {
for(int i=0;i<R;i++){mbar_init(full_b+i*8,1);mbar_init(empty_b+i*8,SLOT_TEAMS?NPW:NCW);}if(push){mbar_init(rbar,1);mbar_expect_tx(rbar,SPW*NPW*NV*4*(32-32/split));}mbar_init_fence();}if(warp==NCW&&lane==0)tma_prefetch_desc(&tmx);
  __syncthreads();
if(push)cluster_arrive_relaxed();if(warp==NCW){if(lane==0){const bool hint=flags&1;uint64_t pol_w=0,pol_x=0;if(hint){pol_w=policy_evict_first();pol_x=policy_evict_last();}
      for (int s = 0; s < n_stc; s++) {
        const int slot = s % R;
if(s>=R)mbar_wait(empty_b+slot*8,((s/R)-1)&1,dead,err,1);const uint32_t fb=full_b+slot*8,sa=ring+slot*SLOTB;
const int st = (s0 + s) * KS;
        mbar_expect_tx(fb, SLOTB);
#pragma unroll
        for (int u = 0; u < KS; u++) {
if(hint){tma_load_2d_hint(sa+u*XB,&tmx,fb,(st+u)*128,0,pol_x);tma_load_2d_hint(sa+u*XB+NB*128,&tmx,fb,(st+u)*128+64,0,pol_x);
          } else {
tma_load_2d(sa+u*XB,&tmx,fb,(st+u)*128,0);tma_load_2d(sa+u*XB+NB*128,&tmx,fb,(st+u)*128+64,0);}}
if constexpr (HALF) {
#pragma unroll
          for (int u = 0; u < KS; u++) {
            const uint8_t* src = wq + (static_cast<size_t>(gc >> 1) * (T >> 3) + st + u) * 12288 + (gc & 1) * 6144;
            if (hint) bulk_g2s_hint(sa + XBS + u * 6144, src, 6144, fb, pol_w);
            else bulk_g2s(sa + XBS + u * 6144, src, 6144, fb);
          }
          continue;
}
#pragma unroll
        for (int gi = 0; gi < NGR; gi++) {
          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gi) * (T >> 3) + st) * 12288;
if(hint)bulk_g2s_hint(sa+XBS+gi*WGS,src,WGS,fb,pol_w);else bulk_g2s(sa+XBS+gi*WGS,src,WGS,fb);}}}
    __syncwarp();
    if (push) cluster_wait();
    return;
  }
const int tm=warp/NPW,gi=(warp/WPT)%G,w=warp%WPT;int strip[SPW];
#pragma unroll
for(int h=0;h<SPW;h++)strip[h]=HALF?(gc>>1)*4+(gc&1)*2+w:(gc*NGR+gi*SPW+h)*4+w;const int r0=lane>>2,c0=(lane&3)*2;uint32_t st_c[8];
#pragma unroll
for(int c=0;c<8;c++)st_c[c]=(16*w+r0)*128+((c^r0)<<4)+c0*2;int ekey[SPW][4],esb[4];float2 eval[SPW][4];
#pragma unroll
for(int h=0;h<SPW;h++)
#pragma unroll
for(int j=0;j<4;j++){ekey[h][j]=-1;if(h==0)esb[j]=0;eval[h][j]=make_float2(0.f,0.f);if(!WAIT_ONLY&&!FIX&&j<slots){const size_t e=static_cast<size_t>(strip[h])*(32*slots)+32*j+lane;ekey[h][j]=__ldg(exc_key+e);if(MMA)eval[h][j]=__ldg(exc_val+e);else esb[j]=__ldg(exc_sb+e);}}float acc[SPW][NV],acc2[NV];
#pragma unroll
for(int h=0;h<SPW;h++)
#pragma unroll
for(int v=0;v<NV;v++)acc[h][v]=0.f;
#pragma unroll
for(int v=0;v<NV;v++)acc2[v]=0.f;unsigned iacc=0;unsigned long long emask=0;if constexpr(LEAN&&!NO_EXC&&!FIX){unsigned long long em=0;
#pragma unroll
for(int j=0;j<4;j++)if(ekey[0][j]>=0)em|=1ull<<(((ekey[0][j]&0xffff)>>7)&63);const unsigned lo=__reduce_or_sync(0xffffffffu,static_cast<unsigned>(em));const unsigned hi=__reduce_or_sync(0xffffffffu,static_cast<unsigned>(em>>32));emask=(static_cast<unsigned long long>(hi)<<32)|lo;}uint32_t le[8];auto le_shift=[&](){
#pragma unroll
for(int q=0;q<7;q++)le[q]=le[q+1];le[7]=0xFFFFFFFFu;};if constexpr(FIX){const uint32_t*lt=reinterpret_cast<const uint32_t*>(exc_sb)+static_cast<size_t>(strip[0])*8*32+lane;
#pragma unroll
for(int q=0;q<8;q++)le[q]=__ldg(lt+q*32);while((le[0]&0x3FFFu)<static_cast<uint32_t>(s0*KS*128))le_shift();}const int xt=((lane>>4)<<3)+(lane&7),xh=(lane>>3)&1;uint32_t xq[4];
#pragma unroll
for(int q=0;q<4;q++)xq[q]=xt*128+(((2*q+xh)^(lane&7))<<4);const float inv_scale=1.f/scale;int slot=0,s=0;auto patch_exc=[&](int u){const int sk0=((s0+s)*KS+u)*128;
#pragma unroll
for(int h=0;h<SPW;h++){unsigned hm[4];
#pragma unroll
for(int j=0;j<4;j++)hm[j]=__ballot_sync(0xffffffffu,ekey[h][j]>=0&&static_cast<unsigned>((ekey[h][j]&0xffff)-sk0)<128u);while(hm[0]|hm[1]|hm[2]|hm[3]){const int j=hm[0]?0:hm[1]?1:hm[2]?2:3;const unsigned mj=j==0?hm[0]:j==1?hm[1]:j==2?hm[2]:hm[3];const int src=__ffs(mj)-1;if(j==0)hm[0]&=mj-1;else if(j==1)hm[1]&=mj-1;else if(j==2)hm[2]&=mj-1;else hm[3]&=mj-1;const int key=j==0?ekey[h][0]:j==1?ekey[h][1]:j==2?ekey[h][2]:ekey[h][3];const float2 ev=j==0?eval[h][0]:j==1?eval[h][1]:j==2?eval[h][2]:eval[h][3];const int hk=__shfl_sync(0xffffffffu,key,src);const float ex=__shfl_sync(0xffffffffu,ev.x,src),de=__shfl_sync(0xffffffffu,ev.y,src);const int r=hk>>16,kr=(hk&0xffff)-sk0;if((r&7)==r0){
#pragma unroll
for(int jt=0;jt<NT;jt++)
#pragma unroll
for(int cc=0;cc<2;cc++){const int t=jt*8+c0+cc;const uint8_t*px=smem+slot*SLOTB+u*XB+(kr>>6)*(NB*128)+t*128+((((kr>>3)&7)^(t&7))<<4)+(kr&7)*2;const float xv=__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(px));const float dv=(xv*ex-xv*de)*inv_scale;acc[h][jt*4+cc]+=r<8?dv:0.f;acc[h][jt*4+2+cc]+=r<8?0.f:dv;}}}}};for(s=SLOT_TEAMS?tm:0;s<n_stc;s+=SLOT_TEAMS?TM:1){slot=s%R;mbar_wait(full_b+slot*8,(s/R)&1,dead,err,2);if constexpr(WAIT_ONLY){
      __syncwarp();
if(lane==0)mbar_arrive(empty_b+slot*8);
      continue;
}const uint32_t sa=ring+slot*SLOTB,dt=dec+((s&1)*G+gi)*DT;const uint8_t*pw=smem+slot*SLOTB+XBS+gi*SPW*WGS+w*3072+lane*16;
    if constexpr (EARLY) {  // MODE 7: words, every x fragment and the exceptions first, free the slot, then compute
const int u=tm;uint4 wv[6];
#pragma unroll
for(int j=0;j<6;j++)wv[j]=*reinterpret_cast<const uint4*>(pw+u*12288+j*512);uint32_t bx[8][NT][2];
#pragma unroll
for(int kk=0;kk<8;kk++){const uint32_t xa=sa+u*XB+(kk>>2)*(NB*128)+xq[kk&3];
#pragma unroll
for(int i=0;i<NT/2;i++){uint32_t r[4];ldsm_x4(xa+i*16*128,r);bx[kk][2*i][0]=r[0];bx[kk][2*i][1]=r[1];bx[kk][2*i+1][0]=r[2];bx[kk][2*i+1][1]=r[3];}}patch_exc(u);
      __syncwarp();
if(lane==0)mbar_arrive(empty_b+slot*8);if(__any_sync(0xffffffffu,dead))continue;
#pragma unroll
for(int kk=0;kk<8;kk++){uint32_t a[4];const uint4&l=wv[kk>>1];decode_c12n((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,component(wv[4+(kk>>2)],kk&3),rb,a);
#pragma unroll
for(int j=0;j<NT;j++)mma16816(&acc[0][j*4],a,bx[kk][j]);}
      continue;
}else if constexpr(LEAN){
#pragma unroll
for(int uu=0;uu<KPT;uu++){const int u=SLOT_TEAMS?uu:tm*KPT+uu;uint4 wv[6];
#pragma unroll
for(int j=0;j<6;j++)wv[j]=*reinterpret_cast<const uint4*>(pw+u*WST+j*512);const uint32_t k0=static_cast<uint32_t>(((s0+s)*KS+u)*128);bool hit=false;if constexpr(FIX){hit=__any_sync(0xffffffffu,(le[0]&0x3FFFu)<k0+128);if(hit)while((le[0]&0x3FFFu)<k0)le_shift();}auto ksteps=[&](auto patch_tag){constexpr bool PATCH=decltype(patch_tag)::value;
  #pragma unroll
for(int kk=0;kk<8;kk++){uint32_t bq[NT][2];const uint32_t xa=sa+u*XB+(kk>>2)*(NB*128)+xq[kk&3];
  #pragma unroll
for(int i=0;i<NT/2;i++){uint32_t r[4];ldsm_x4(xa+i*16*128,r);bq[2*i][0]=r[0];bq[2*i][1]=r[1];bq[2*i+1][0]=r[2];bq[2*i+1][1]=r[3];}uint32_t a[4];const uint4&l=wv[kk>>1];if constexpr(NO_DEC){a[0]=(kk&1)?l.z:l.x;a[1]=(kk&1)?l.w:l.y;a[2]=component(wv[4+(kk>>2)],kk&3);a[3]=a[0];
            } else {
decode_c12n((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,component(wv[4+(kk>>2)],kk&3),rb,a);}if constexpr(PATCH){{while((le[0]&0x3FFFu)<k0+16*kk+16){const uint32_t e=le[0],v=e>>16;const int reg=static_cast<int>((e>>14)&1u)+((e&8u)?2:0);
  #pragma unroll
for(int i=0;i<4;i++)if(reg==i)a[i]=(e&1u)?__byte_perm(a[i],v,0x5410):__byte_perm(a[i],v,0x3254);le_shift();}}}
  #pragma unroll
for(int j=0;j<NT;j++){if constexpr(NO_MMA)iacc^=a[0]^a[1]^a[2]^a[3]^bq[j][0]^bq[j][1];else mma16816((kk&1)?&acc2[j*4]:&acc[0][j*4],a,bq[j]);}}};if(hit)ksteps(std::true_type{});else ksteps(std::false_type{});if constexpr(!NO_EXC&&!FIX){if((emask>>(((s0+s)*KS+u)&63))&1)patch_exc(u);}}
      __syncwarp();
if(lane==0)mbar_arrive(empty_b+slot*8);
      continue;
}else if constexpr(MMA){
#pragma unroll
for(int uu=0;uu<KPT;uu++){const int u=tm*KPT+uu;uint4 wv[SPW][6];
#pragma unroll
for(int h=0;h<SPW;h++)
#pragma unroll
for(int j=0;j<6;j++)wv[h][j]=*reinterpret_cast<const uint4*>(pw+h*WGS+u*12288+j*512);
#pragma unroll
for(int kk=0;kk<8;kk++){uint32_t bq[NT][2];const uint32_t xa=sa+u*XB+(kk>>2)*(NB*128)+xq[kk&3];
#pragma unroll
for(int i=0;i<NT/2;i++){uint32_t r[4];ldsm_x4(xa+i*16*128,r);bq[2*i][0]=r[0];bq[2*i][1]=r[1];bq[2*i+1][0]=r[2];bq[2*i+1][1]=r[3];}
#pragma unroll
for(int h=0;h<SPW;h++){uint32_t a[4];const uint4&l=wv[h][kk>>1];decode_c12n((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,component(wv[h][4+(kk>>2)],kk&3),rb,a);
#pragma unroll
for(int j=0;j<NT;j++)mma16816(&acc[h][j*4],a,bq[j]);}}patch_exc(u);}
      __syncwarp();
if(lane==0)mbar_arrive(empty_b+slot*8);
      continue;
}uint4 wv[6];
#pragma unroll
for(int j=0;j<6;j++)wv[j]=*reinterpret_cast<const uint4*>(pw+j*512);
#pragma unroll
for(int kk=0;kk<8;kk++){uint32_t a[4];const uint4&l=wv[kk>>1];if constexpr(MODE==2){a[0]=(kk&1)?l.z:l.x;a[1]=(kk&1)?l.w:l.y;a[2]=component(wv[4+(kk>>2)],kk&3);a[3]=a[0]^a[2];
      } else {
decode_c12n((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,component(wv[4+(kk>>2)],kk&3),rb,a);}const uint32_t base=dt+(kk>>2)*8192,c=2*(kk&3);sts32(base+st_c[c],a[0]);sts32(base+st_c[c]+8*128,a[1]);sts32(base+st_c[c+1],a[2]);sts32(base+st_c[c+1]+8*128,a[3]);}{const int sk0=(s0+s)*128;unsigned hm[4];
#pragma unroll
for(int j=0;j<4;j++)hm[j]=__ballot_sync(0xffffffffu,ekey[0][j]>=0&&static_cast<unsigned>((ekey[0][j]&0xffff)-sk0)<128u);if(hm[0]|hm[1]|hm[2]|hm[3]){
__syncwarp();
#pragma unroll
for(int j=0;j<4;j++)if(hm[j]>>lane&1){const int r=ekey[0][j]>>16,kr=(ekey[0][j]&0xffff)-sk0,row=16*w+r;sts16(dt+(kr>>6)*8192+row*128+((((kr>>3)&7)^(row&7))<<4)+(kr&7)*2,static_cast<uint16_t>(esb[j]));}}}proxy_fence_async();named_bar_sync(1+gi,128);wg_fence();const uint64_t da=sw128_desc(dt),dbx=sw128_desc(sa);
#pragma unroll
for(int kk=0;kk<8;kk++)wgmma_ss<NB>(acc[0],da+(((kk>>2)*8192+(kk&3)*32)>>4),dbx+(((kk>>2)*(NB*128)+(kk&3)*32)>>4));wg_commit();wg_wait<1>();if(s>0){
      __syncwarp();
if(lane==0)mbar_arrive(empty_b+((s-1)%R)*8);}}if constexpr(MODE==0||MODE==2)wg_wait<0>();
  if constexpr (MODE == 6) {  // no epilogue (a cluster's CTAs still meet before exiting)
    if (push) cluster_wait();
    return;
}if constexpr(LEAN){
#pragma unroll
for(int v=0;v<NV;v++)acc[0][v]+=acc2[v];if constexpr(NO_MMA)acc[0][0]+=static_cast<float>(iacc&1u);}if constexpr(TM>1){
    named_bar_sync(15, NCW * 32);  // every consumer is past its last slot (and every copy has landed)
float*red=reinterpret_cast<float*>(smem);if(tm>0){
#pragma unroll
for(int v=0;v<NV;v++)red[(((tm-1)*NPW+warp%NPW)*NV+v)*32+lane]=acc[0][v];}named_bar_sync(15,NCW*32);if(tm>0){
      if (push) cluster_wait();
      return;
}
#pragma unroll
for(int t=1;t<TM;t++)
#pragma unroll
for(int v=0;v<NV;v++)acc[0][v]+=red[(((t-1)*NPW+warp)*NV+v)*32+lane];}float res[SPW][NV];
#pragma unroll
for(int h=0;h<SPW;h++)
#pragma unroll
for(int v=0;v<NV;v++)res[h][v]=acc[h][v]*scale;bool mine[SPW];
#pragma unroll
for(int h=0;h<SPW;h++)mine[h]=true;if(push){cluster_wait();const int lpc=32/split,me=static_cast<int>(cluster_rank()),q=lane/lpc;if(q!=me){
#pragma unroll
for(int h=0;h<SPW;h++){const uint32_t dst=rbuf+(((me*NPW+warp)*SPW+h)*lpc+lane%lpc)*NV*4;
#pragma unroll
for(int v=0;v<NV;v+=4)st_async_v4(mapa(dst+v*4,q),res[h][v],res[h][v+1],res[h][v+2],res[h][v+3],mapa(rbar,q));}
      return;
}mbar_wait0_cluster(rbar,dead,err,3);
#pragma unroll
for(int h=0;h<SPW;h++){float own[NV];
#pragma unroll
for(int v=0;v<NV;v++){own[v]=res[h][v];res[h][v]=0.f;}for(int r=0;r<split;r++){const float*src=reinterpret_cast<const float*>(smem+(rbuf-sb))+(((r*NPW+warp)*SPW+h)*lpc+lane%lpc)*NV;
#pragma unroll
for(int v=0;v<NV;v++)res[h][v]+=r==me?own[v]:src[v];}}}else if(split>1){
#pragma unroll
for(int h=0;h<SPW;h++){float*wt=work+static_cast<size_t>(strip[h])*split*NV*32;
#pragma unroll
for(int v=0;v<NV;v++)wt[(cs*NV+v)*32+lane]=res[h][v];
      __syncwarp();
int arrived=0;if(lane==0)arrived=atom_add_acq_rel(sem+strip[h],1);arrived=__shfl_sync(0xffffffffu,arrived,0);mine[h]=arrived==split-1;if(mine[h]){
        __syncwarp();
#pragma unroll
for(int v=0;v<NV;v++)res[h][v]=0.f;for(int c=0;c<split;c++){
#pragma unroll
for(int v=0;v<NV;v++)res[h][v]+=__ldcg(wt+(c*NV+v)*32+lane);}if(lane==0)atomicExch(sem+strip[h],0);}}}
#pragma unroll
for(int h=0;h<SPW;h++){if(!mine[h])continue;
#pragma unroll
for(int j=0;j<NT;j++)
#pragma unroll
for(int cc=0;cc<2;cc++){const int t=j*8+c0+cc;if(t>=m)continue;
#pragma unroll
for(int rr=0;rr<2;rr++)out[static_cast<size_t>(t)*N+strip[h]*16+r0+rr*8]=__float2bfloat16(res[h][j*4+rr*2+cc]);}}}
}  // namespace okc_tc
static PFN_cuTensorMapEncodeTiled_v12000 okc_tc_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;if(!fn){void*p=nullptr;cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION>=12050
const cudaError_t e=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q);
#else
const cudaError_t e=cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);
#endif
if(e==cudaSuccess&&q==cudaDriverEntryPointSuccess)fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);}return fn;}
int64_t tc_gemm(int64_t x, int64_t wq, int64_t exc_key, int64_t exc_sb, int64_t exc_val, int64_t slots, int64_t out,
int64_t work,int64_t sem,int64_t err,int64_t stream,int64_t m,int64_t K,int64_t N,int64_t nb,int64_t g,int64_t r,int64_t mb,int64_t split,int64_t rb,double scale,int64_t cl,int64_t mode,int64_t ks,
                int64_t flags, int64_t tm) {
const int64_t spw=mode==4?2:1,mma=mode==1||mode>=4;const int64_t rows=mode==16?32:64*g*spw,wst=mode==16?6144:12288;(void)mb;if(m>nb||N%rows||K%(128*ks)||split<1||split>K/(128*ks)||slots>4||(mode==12||mode==16?r%tm:ks%tm)||(mode>=11&&K>8192)||(cl==2&&(split>16||32%split)))return 2;const int nv=static_cast<int>(nb/2);const int smem=1024+static_cast<int>(r*ks*(nb*256+g*spw*wst)+(mma?0:2*g*16384)+2*r*8+16+(cl==2?g*4*spw*32*nv*4:0));if(smem>227*1024)return 2;CUtensorMap tmx;std::memset(&tmx,0,sizeof(tmx));{auto fn=okc_tc_encode_fn();if(!fn)return 20;const cuuint64_t dims[2]={static_cast<cuuint64_t>(K),static_cast<cuuint64_t>(m)};const cuuint64_t strides[1]={static_cast<cuuint64_t>(K)*2};const cuuint32_t box[2]={64u,static_cast<cuuint32_t>(nb)};const cuuint32_t es[2]={1u,1u};if(fn(&tmx,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,reinterpret_cast<void*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return 21;}cudaLaunchConfig_t lc={};lc.gridDim=dim3(static_cast<unsigned>(N/rows*split));lc.dynamicSmemBytes=smem;lc.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(split);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  lc.attrs = attr;
  lc.numAttrs = cl == 2 && split > 1 ? 1 : 0;
#define OKC_TC(NB, G, R, KS, MO, TM)                                                                    \
 if(nb==NB&&g==G&&r==R&&ks==KS&&mode==MO&&tm==TM){ \
    auto* kern = okc_tc::tc_kernel<NB, G, R, KS, MO, TM>;                                               \
static bool attr_set=false; \
 if(!attr_set){ \
 cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,227*1024); \
 cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1); \
 attr_set=true; \
 } \
 lc.blockDim=dim3(G*TM*(MO==16?64:128)+32); \
 const cudaError_t ce=cudaLaunchKernelEx( \
 &lc,kern,reinterpret_cast<const uint8_t*>(wq),reinterpret_cast<const int*>(exc_key), \
 reinterpret_cast<const int*>(exc_sb),reinterpret_cast<const float2*>(exc_val), \
 reinterpret_cast<__nv_bfloat16*>(out),reinterpret_cast<float*>(work),reinterpret_cast<int*>(sem), \
reinterpret_cast<int*>(err),static_cast<int>(m),static_cast<int>(K),static_cast<int>(N), \
 static_cast<int>(split),static_cast<uint32_t>(rb),static_cast<float>(scale),static_cast<int>(slots), \
        static_cast<int>(cl), static_cast<int>(flags), tmx);                                            \
return ce==cudaSuccess?0:1000+static_cast<int64_t>(ce); \
 }
  // OKC_TC_CASES_BEGIN (stream_r4_host.R4_BUILT: nb, g, r, ks, mode, tm; production keeps TC_CFG's)
OKC_TC(16,1,3,1,1,1)OKC_TC(16,1,3,1,5,1)OKC_TC(16,1,3,1,6,1)OKC_TC(16,1,4,1,1,1)OKC_TC(16,1,4,1,5,1)OKC_TC(16,1,4,1,6,1)OKC_TC(16,1,4,2,1,2)OKC_TC(16,1,4,2,5,2)OKC_TC(16,1,4,2,6,2)OKC_TC(32,1,3,1,1,1)OKC_TC(32,1,3,1,5,1)OKC_TC(32,1,3,1,6,1)OKC_TC(32,1,4,1,1,1)OKC_TC(32,1,4,1,5,1)OKC_TC(32,1,4,1,6,1)OKC_TC(32,1,4,2,1,2)OKC_TC(32,1,4,2,5,2)OKC_TC(32,1,4,2,6,2)OKC_TC(16,1,3,1,11,1)OKC_TC(16,1,4,1,11,1)OKC_TC(16,1,6,1,11,1)OKC_TC(16,1,4,2,11,2)OKC_TC(16,1,6,2,11,2)OKC_TC(32,1,3,1,11,1)OKC_TC(32,1,4,1,11,1)OKC_TC(32,1,6,1,11,1)OKC_TC(32,1,4,2,11,2)OKC_TC(32,1,6,2,11,2)OKC_TC(16,1,4,1,12,2)OKC_TC(16,1,6,1,12,2)OKC_TC(16,1,8,1,12,2)OKC_TC(16,1,4,1,12,4)OKC_TC(16,1,8,1,12,4)OKC_TC(16,1,12,1,12,4)OKC_TC(16,1,4,2,12,2)OKC_TC(16,1,6,2,12,2)OKC_TC(32,1,4,1,12,2)OKC_TC(32,1,6,1,12,2)OKC_TC(32,1,8,1,12,2)OKC_TC(32,1,4,2,12,2)OKC_TC(16,1,4,1,16,2)OKC_TC(16,1,8,1,16,2)OKC_TC(16,1,12,1,16,2)OKC_TC(16,1,8,1,16,4)OKC_TC(16,1,12,1,16,4)OKC_TC(32,1,4,1,16,2)OKC_TC(32,1,8,1,16,2)OKC_TC(32,1,12,1,16,2)
  OKC_TC(32, 1, 8, 1, 16, 4) OKC_TC(32, 1, 12, 1, 16, 4)
  // OKC_TC_CASES_END
#undef OKC_TC
return 1;}
"""
def tc_exc_sb(packed):
 rb,scale=stream_rb_scale(packed["base"])
 keys=packed["exc_key"]
 s_n=keys.shape[0]
 valid=keys>=0
 sc=packed["exc_val"][...,0]* (1.0/scale)
 b=sc.to(torch.bfloat16)
 ok=bool(((b.float()==sc)|~valid).all())
 bits=b.view(torch.int16).to(torch.int64)&0xFFFF
 k= (keys&0xFFFF).to(torch.int64)
 r= (keys>>16).to(torch.int64)
 strip=torch.arange(s_n,device=keys.device)[:,None].expand_as(keys)
 lane= (r%8)*4+ (k%8)//2
 ent=k| ((r>=8).to(torch.int64)<<14)| (bits<<16)
 ent=torch.where(ent>=2**31,ent-2**32,ent)
 sel=valid.flatten()
 st_v,ln_v,k_v,e_v=strip.flatten()[sel],lane.flatten()[sel],k.flatten()[sel],ent.flatten()[sel]
 order=torch.argsort((st_v*32+ln_v)*16384+k_v)
 st_v,ln_v,e_v=st_v[order],ln_v[order],e_v[order]
 grp=st_v*32+ln_v
 idx=torch.arange(grp.numel(),device=grp.device)
 first=torch.ones_like(grp,dtype=torch.bool)
 first[1:]=grp[1:]!=grp[:-1]
 rank=idx-torch.cummax(torch.where(first,idx,torch.zeros_like(idx)),0).values
 table=torch.full((s_n,8,32),-1,dtype=torch.int32,device=keys.device)
 if grp.numel():
  ok=ok and int(rank.max())<8
  keep=rank<8
  table[st_v[keep],rank[keep],ln_v[keep]]=e_v[keep].to(torch.int32)
 packed["exc_lane_ok"]=ok
 return table.contiguous()
def tc_packed(state,layer):
 key="c12n_"+layer
 if key not in state:
  c12=state.get("c12_"+layer)
  if c12 is None:
   c12=state["c12_"+layer]=repack_c12(state[layer])
  state[key]=repack_c12n(c12)
 if "exc_sb" not in state[key]:
  state[key]["exc_sb"]=tc_exc_sb(state[key])
 if "tc_err" not in state:
  state["tc_err"]=torch.zeros(4,dtype=torch.int32,device=state[layer].device)
 return state[key]
TC_CFG= {('pooler',16): (16,1,8,0,2,2,16,1,0,4), ('unpooler',16): (16,1,8,0,1,0,16,1,0,4), ('qkv_gate',16): (16,1,8,0,3,0,16,1,0,4), ('pooler',32): (32,1,8,0,2,2,12,1,0,2), ('unpooler',32): (32,1,8,0,1,0,12,1,0,2), ('qkv_gate',32): (32,1,8,0,3,0,12,1,0,2)}
RMS_EPS=1e-5
LOG2E=1.4426950408889634
_INV_FREQ= {}
_SMS= {}
def _inv_freq(theta,d,device):
 key= (theta,d,str(device))
 if key not in _INV_FREQ:
  _INV_FREQ[key]=1.0/ (theta** (torch.arange(0,d,2,device=device).float()/d))
 return _INV_FREQ[key]
def _sm_count(device):
 if device.type!="cuda":
  return 132
 key=str(device)
 if key not in _SMS:
  _SMS[key]=torch.cuda.get_device_properties(device).multi_processor_count
 return _SMS[key]
@triton.jit
def _norm_rope(x_ptr,offs,mask,scale,pos,inv_freq_ptr,eps,D:tl.constexpr,ROPE:tl.constexpr):
 xe=tl.load(x_ptr+offs,mask=mask,other=0.0).to(tl.float32)
 xo=tl.load(x_ptr+offs+1,mask=mask,other=0.0).to(tl.float32)
 rs=tl.expand_dims(tl.rsqrt((tl.sum(xe*xe,-1)+tl.sum(xo*xo,-1))/D+eps)*scale,-1)
 xe,xo=xe*rs,xo*rs
 if ROPE:
  ang=tl.expand_dims(pos.to(tl.float32),-1)*tl.load(inv_freq_ptr+tl.arange(0,D//2))
  cos,sin=tl.cos(ang),tl.sin(ang)
  xe,xo=xe*cos-xo*sin,xe*sin+xo*cos
 return xe,xo
@triton.jit
def _rows(pt_row,pos,ok,PAGE:tl.constexpr):
 if PAGE==1:
  return tl.load(pt_row+pos,mask=ok,other=0).to(tl.int64)
 return tl.load(pt_row+pos//PAGE,mask=ok,other=0).to(tl.int64)*PAGE+pos%PAGE
@triton.jit
def _write_new(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,b,h,seq,start,end,
 k_scale,v_scale,eps,L:tl.constexpr,LP:tl.constexpr,HQ:tl.constexpr,
 HKV:tl.constexpr,D:tl.constexpr,ROPE:tl.constexpr):
 ROW:tl.constexpr= (2*HQ+2*HKV)*D
 i=tl.arange(0,D//2)
 jj=tl.arange(0,LP)
 tok=b*L+jj
 w_ok= (jj<L)& (seq+jj>=start)& (seq+jj<end)
 offs= (tok*ROW+ (HQ+h)*D)[:,None]+2*i[None,:]
 ke,ko=_norm_rope(qkv_ptr,offs,w_ok[:,None],1.0,tl.load(pos_ptr+tok,mask=w_ok,other=0),
 inv_freq_ptr,eps,D,ROPE)
 dst= (tl.load(loc_ptr+tok,mask=w_ok,other=0).to(tl.int64)* (HKV*D)+h*D)[:,None]+2*i[None,:]
 tl.store(k_ptr+dst, (ke/k_scale).to(tl.float8e4nv).to(tl.uint8,bitcast=True),mask=w_ok[:,None])
 tl.store(k_ptr+dst+1, (ko/k_scale).to(tl.float8e4nv).to(tl.uint8,bitcast=True),mask=w_ok[:,None])
 ve=tl.load(qkv_ptr+offs+HKV*D,mask=w_ok[:,None],other=0.0).to(tl.float32)
 vo=tl.load(qkv_ptr+offs+HKV*D+1,mask=w_ok[:,None],other=0.0).to(tl.float32)
 tl.store(v_ptr+dst, (ve/v_scale).to(tl.float8e4nv).to(tl.uint8,bitcast=True),mask=w_ok[:,None])
 tl.store(v_ptr+dst+1, (vo/v_scale).to(tl.float8e4nv).to(tl.uint8,bitcast=True),mask=w_ok[:,None])
@triton.jit
def _queries(qkv_ptr,pos_ptr,inv_freq_ptr,b,h,qk_factor,eps,L:tl.constexpr,TQ:tl.constexpr,
 G:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,ROPE:tl.constexpr,
 FP8_Q:tl.constexpr):
 ROW:tl.constexpr= (2*HQ+2*HKV)*D
 i=tl.arange(0,D//2)
 tq=tl.arange(0,TQ)
 tok=b*L+tq
 offs= ((tok*ROW)[:,None]+ (h*G+tl.arange(0,G))[None,:]*D)[:,:,None]+2*i[None,None,:]
 qe,qo=_norm_rope(qkv_ptr,offs, (tq<L)[:,None,None],1.0 if FP8_Q else qk_factor,
 tl.load(pos_ptr+tok,mask=tq<L,other=0)[:,None],inv_freq_ptr,eps,D,ROPE)
 q=tl.reshape(tl.join(qe,qo), [TQ*G,D])
 if FP8_Q:
  q=q.to(tl.float8e4nv)
 else:
  q=q.to(tl.bfloat16)
 return q
@triton.jit
def _exp2_f16(x):
 return tl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;","=r,r", [x.to(tl.float16)],dtype=tl.float16,
 is_pure=True,pack=2)
@triton.jit
def _attend(q,k,v,pos,ok,qpos,m_i,l_i,acc,qk_scale,WINDOW:tl.constexpr,FP8_Q:tl.constexpr,
 MASKED:tl.constexpr=True,LAZY:tl.constexpr=False,EX2H:tl.constexpr=False):
 if FP8_Q:
  sc=tl.dot(q,tl.trans(k))*qk_scale
 else:
  sc=tl.dot(q,tl.trans(k.to(tl.bfloat16)))*qk_scale
 if MASKED:
  vis=ok[None,:]& (pos[None,:]<=qpos[:,None])
  if WINDOW>0:
   vis=vis& (pos[None,:]>qpos[:,None]-WINDOW)
  sc=tl.where(vis,sc,float("-inf"))
 m_new=tl.maximum(m_i,tl.max(sc,1))
 if LAZY:
  grow=tl.where(m_new>m_i,m_new-m_i,0.0)
  if tl.max(grow,0)>8.0:
   m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
   alpha=tl.exp2(m_i-m_safe)
   acc=acc*alpha[:,None]
   l_i=l_i*alpha
   m_i=m_new
  m_use=tl.where(m_i==float("-inf"),0.0,m_i)
  p=tl.exp2(sc-m_use[:,None])
  l_i=l_i+tl.sum(p,1)
  acc=acc+tl.dot(p.to(tl.float16),v.to(tl.float16))
  return m_i,l_i,acc
 m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
 alpha=tl.exp2(m_i-m_safe)
 if EX2H:
  p16=_exp2_f16(sc-m_safe[:,None])
  l_i=l_i*alpha+tl.sum(p16.to(tl.float32),1)
  acc=acc*alpha[:,None]+tl.dot(p16,v.to(tl.float16))
  return m_new,l_i,acc
 p=tl.exp2(sc-m_safe[:,None])
 l_i=l_i*alpha+tl.sum(p,1)
 acc=acc*alpha[:,None]+tl.dot(p.to(tl.float16),v.to(tl.float16))
 return m_new,l_i,acc
@triton.jit
def _kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,PAGE:tl.constexpr,
 HKV:tl.constexpr,D:tl.constexpr,WINDOW:tl.constexpr,FP8_Q:tl.constexpr,BLOCK_N:tl.constexpr,
 MASKED:tl.constexpr,LAZY:tl.constexpr,EX2H:tl.constexpr=False):
 pos=n0+tl.arange(0,BLOCK_N)
 ok=pos<end
 kv=_rows(pt_row,pos,ok,PAGE)[:,None]* (HKV*D)+col
 k=tl.load(k_ptr+kv,mask=ok[:,None],other=0,cache_modifier=".cg").to(tl.float8e4nv,bitcast=True)
 v=tl.load(v_ptr+kv,mask=ok[:,None],other=0,cache_modifier=".cg").to(tl.float8e4nv,bitcast=True)
 return _attend(q,k,v,pos,ok,qpos,m_i,l_i,acc,qk_scale,WINDOW,FP8_Q,MASKED,LAZY,EX2H)
def _sem(device):
 pass
@triton.jit
def _arrive(sem_ptr,n):
 tl.debug_barrier()
 return tl.atomic_add(sem_ptr,1,sem="acq_rel",scope="gpu")==n-1
@triton.jit
def _merge_splits(po_ptr,pm_ptr,pl_ptr,rows,n,SR,R:tl.constexpr,D:tl.constexpr,BLOCK_S:tl.constexpr,
 PFL1:tl.constexpr=False,MS:tl.constexpr=1):
 d=tl.arange(0,D)
 sp=tl.arange(0,BLOCK_S)
 if PFL1:
  lines=tl.arange(0,D//32)*32
  for s1 in range(0,n):
   _prefetch(po_ptr+ (s1*SR+rows)[:,None]*D+lines[None,:],1)
 m_run=tl.full([R],float("-inf"),tl.float32)
 l_run=tl.zeros([R],tl.float32)
 acc=tl.zeros([R,D],tl.float32)
 for s0 in tl.range(0,n,BLOCK_S,num_stages=MS):
  ok= (s0+sp)<n
  idx= (s0+sp)[:,None]*SR+rows[None,:]
  m=tl.load(pm_ptr+idx,mask=ok[:,None],other=float("-inf"),cache_modifier=".cg")
  l=tl.load(pl_ptr+idx,mask=ok[:,None],other=0.0,cache_modifier=".cg")
  if PFL1:
   o=tl.load(po_ptr+idx[:,:,None]*D+d[None,None,:],mask=ok[:,None,None],other=0.0,
 cache_modifier=".ca")
  else:
   o=tl.load(po_ptr+idx[:,:,None]*D+d[None,None,:],mask=ok[:,None,None],other=0.0,
 cache_modifier=".cg")
  m_new=tl.maximum(m_run,tl.max(m,0))
  m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
  alpha=tl.exp2(m_run-m_safe)
  w=tl.exp2(m-m_safe[None,:])
  l_run=l_run*alpha+tl.sum(w*l,0)
  acc=acc*alpha[:,None]+tl.sum(w[:,:,None]*o,0)
  m_run=m_new
 return acc,m_run,l_run
@triton.jit
def _load_gate(qkv_ptr,tok,head,ok,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr):
 d=tl.arange(0,D)
 offs= (tok* ((2*HQ+2*HKV)*D)+ (HQ+2*HKV)*D+head*D)[:,None]+d[None,:]
 return tl.load(qkv_ptr+offs,mask=ok[:,None],other=0.0).to(tl.float32)
@triton.jit
def _gate_out(o,l,gate,out_ptr,tok,head,ok,eps,HQ:tl.constexpr,D:tl.constexpr):
 d=tl.arange(0,D)
 o=o/l[:,None]
 o=o*tl.rsqrt(tl.sum(o*o,1)/D+eps)[:,None]
 tl.store(out_ptr+ (tok* (HQ*D)+head*D)[:,None]+d[None,:], (o*tl.sigmoid(gate)).to(tl.bfloat16),
 mask=ok[:,None])
@triton.jit
def _prefetch_l2(ptrs):
 tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;","=r,l", [ptrs],dtype=tl.int32,
 is_pure=False,pack=1)
@triton.jit
def _prefetch(ptrs,LEVEL:tl.constexpr):
 if LEVEL==1:
  tl.inline_asm_elementwise("prefetch.global.L1 [$1];\n\tmov.u32 $0, 0;","=r,l", [ptrs],dtype=tl.int32,
 is_pure=False,pack=1)
 else:
  _prefetch_l2(ptrs)
@triton.jit
def _merge_rows(po_ptr,pm_ptr,pl_ptr,qkv_ptr,out_ptr,row0,HS,tok0,TS,head0,HG,NT,n,SR,c0,eps,
 HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,G:tl.constexpr,RC:tl.constexpr,
 BLOCK_S:tl.constexpr,PFL1:tl.constexpr,MS:tl.constexpr=1):
 r=c0+tl.arange(0,RC)
 tok=tok0+ (r//G)*TS
 head=head0+ (r//G)*HG+r%G
 ok=r//G<NT
 gate=_load_gate(qkv_ptr,tok,head,ok,HQ,HKV,D)
 o,m,l=_merge_splits(po_ptr,pm_ptr,pl_ptr,row0+ (r//G)*HS+r%G,n,SR,RC,D,BLOCK_S,PFL1,MS)
 _gate_out(o,l,gate,out_ptr,tok,head,ok,eps,HQ,D)
@triton.jit
def _finish(po_ptr,pm_ptr,pl_ptr,p2o_ptr,p2m_ptr,p2l_ptr,sem_ptr,qkv_ptr,out_ptr,
 row0,HS,tok0,TS,head0,HG,NT,unit,s,n_splits,SR,GS,NG,eps,
 HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,G:tl.constexpr,R:tl.constexpr,
 RC:tl.constexpr,BLOCK_S:tl.constexpr,TREE:tl.constexpr,SEM_HALF:tl.constexpr,
 PFL1:tl.constexpr=False,DIAG:tl.constexpr=0,MS:tl.constexpr=1):
 if DIAG==2:
  pass
 elif DIAG==1:
  c=sem_ptr+unit
  if _arrive(c,n_splits):
   tl.atomic_xchg(c,0)
 elif TREE:
  grp=s//GS
  n_in=tl.minimum(GS,n_splits-grp*GS)
  c1=sem_ptr+unit*NG+grp
  if _arrive(c1,n_in):
   tl.atomic_xchg(c1,0)
   for c0 in tl.static_range(0,R,RC):
    r=c0+tl.arange(0,RC)
    o2,m2,l2=_merge_splits(po_ptr,pm_ptr,pl_ptr,row0+grp*GS*SR+ (r//G)*HS+r%G,
 n_in,SR,RC,D,BLOCK_S,PFL1,MS)
    row2= (unit*NG+grp)*R+r
    tl.store(p2o_ptr+row2[:,None]*D+tl.arange(0,D)[None,:],o2)
    tl.store(p2m_ptr+row2,m2)
    tl.store(p2l_ptr+row2,l2)
   c2=sem_ptr+SEM_HALF+unit
   if _arrive(c2,NG):
    tl.atomic_xchg(c2,0)
    for c0 in tl.static_range(0,R,RC):
     _merge_rows(p2o_ptr,p2m_ptr,p2l_ptr,qkv_ptr,out_ptr,unit*NG*R,G,tok0,TS,head0,HG,
 NT,NG,R,c0,eps,HQ,HKV,D,G,RC,BLOCK_S,PFL1,MS)
 else:
  c=sem_ptr+unit
  if _arrive(c,n_splits):
   tl.atomic_xchg(c,0)
   for c0 in tl.static_range(0,R,RC):
    _merge_rows(po_ptr,pm_ptr,pl_ptr,qkv_ptr,out_ptr,row0,HS,tok0,TS,head0,HG,NT,n_splits,
 SR,c0,eps,HQ,HKV,D,G,RC,BLOCK_S,PFL1,MS)
@triton.jit
def _attn_kernel(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,pt_ptr,seqlen_ptr,
 part_o_ptr,part_m_ptr,part_l_ptr,k_scale_ptr,v_scale_ptr,
 qk_factor,eps,sm_scale_log2,pt_stride,CH,n_splits,
 L:tl.constexpr,LP:tl.constexpr,G:tl.constexpr,HQ:tl.constexpr,
 HKV:tl.constexpr,D:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,
 ROPE:tl.constexpr,TQ:tl.constexpr,BLOCK_N:tl.constexpr,FP8_Q:tl.constexpr,
 TAIL:tl.constexpr=False,LAZY:tl.constexpr=False,EX2H:tl.constexpr=False,
 p2o_ptr=None,p2m_ptr=None,p2l_ptr=None,sem_ptr=None,out_ptr=None,GS=1,NG=1,
 FUSE:tl.constexpr=0,MR:tl.constexpr=16,BLOCK_S:tl.constexpr=1,
 TREE:tl.constexpr=False,PF:tl.constexpr=False,SEM_HALF:tl.constexpr=32768,
 PFL1:tl.constexpr=False,RC:tl.constexpr=16,PDL:tl.constexpr=0,
 DIAG:tl.constexpr=0,MS:tl.constexpr=1):
 b=tl.program_id(0)
 h=tl.program_id(1)
 s=tl.program_id(2)
 QR:tl.constexpr=TQ*G
 seq=tl.load(seqlen_ptr+b)
 if WINDOW>0:
  lo=tl.maximum(seq-WINDOW+1,0)
 else:
  lo=0
 start=lo+s*CH
 end=tl.minimum(start+CH,seq+L)
 k_scale=tl.load(k_scale_ptr)
 v_scale=tl.load(v_scale_ptr)
 if PDL==1:
  gdc_launch_dependents()
 if PF:
  rp=tl.arange(0,MR)
  _prefetch_l2(qkv_ptr+ (b*L+rp//G)* ((2*HQ+2*HKV)*D)+ (HQ+2*HKV)*D
 + (h*G+rp%G)*D)
 if (start<seq+L)& (end>seq):
  _write_new(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,b,h,seq,start,end,
 k_scale,v_scale,eps,L,LP,HQ,HKV,D,ROPE)
  tl.debug_barrier()
 q=_queries(qkv_ptr,pos_ptr,inv_freq_ptr,b,h,qk_factor,eps,L,TQ,G,HQ,HKV,D,ROPE,FP8_Q)
 qk_scale=sm_scale_log2*k_scale
 if FP8_Q:
  qk_scale=qk_scale*qk_factor
 qpos=seq+tl.arange(0,QR)//G
 m_i=tl.full([QR],float("-inf"),tl.float32)
 l_i=tl.zeros([QR],tl.float32)
 acc=tl.zeros([QR,D],tl.float32)
 pt_row=pt_ptr+b*pt_stride
 col=h*D+tl.arange(0,D)[None,:]
 mid=start
 if TAIL and WINDOW>0:
  a0=tl.maximum(seq-WINDOW+L,start)
  mid=start+ (a0-start+BLOCK_N-1)//BLOCK_N*BLOCK_N
  mid2=mid+tl.maximum(tl.minimum(end,seq+1)-mid,0)//BLOCK_N*BLOCK_N
  for n0 in range(mid,mid2,BLOCK_N):
   m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,FP8_Q,BLOCK_N,False,LAZY,EX2H)
  n_head= (tl.maximum(tl.minimum(mid,end)-start,0)+BLOCK_N-1)//BLOCK_N
  n_tail= (tl.maximum(end-mid2,0)+BLOCK_N-1)//BLOCK_N
  for i in range(0,n_head+n_tail):
   n0=tl.where(i<n_head,start+i*BLOCK_N,mid2+ (i-n_head)*BLOCK_N)
   m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,FP8_Q,BLOCK_N,True,LAZY,EX2H)
 else:
  if TAIL:
   mid=start+tl.maximum(tl.minimum(end,seq)-start,0)//BLOCK_N*BLOCK_N
   for n0 in range(start,mid,BLOCK_N):
    m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,FP8_Q,BLOCK_N,False,LAZY,EX2H)
  for n0 in range(mid,end,BLOCK_N):
   m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,FP8_Q,BLOCK_N,True,LAZY,EX2H)
 rr=tl.arange(0,QR)
 d=tl.arange(0,D)
 if FUSE==2:
  tok=b*L+rr//G
  head=h*G+rr%G
  gate=_load_gate(qkv_ptr,tok,head,rr//G<L,HQ,HKV,D)
  _gate_out(acc*v_scale,l_i,gate,out_ptr,tok,head,rr//G<L,eps,HQ,D)
 else:
  base= ((b*HKV+h)*n_splits+s)*QR
  if FUSE==1:
   keep=rr<MR
   tl.store(part_o_ptr+ (base+rr)[:,None]*D+d[None,:],acc*v_scale,mask=keep[:,None])
   tl.store(part_m_ptr+base+rr,m_i,mask=keep)
   tl.store(part_l_ptr+base+rr,l_i,mask=keep)
  else:
   tl.store(part_o_ptr+ (base+rr)[:,None]*D+d[None,:],acc*v_scale)
   tl.store(part_m_ptr+base+rr,m_i)
   tl.store(part_l_ptr+base+rr,l_i)
  if FUSE==1:
   _finish(part_o_ptr,part_m_ptr,part_l_ptr,p2o_ptr,p2m_ptr,p2l_ptr,sem_ptr,qkv_ptr,out_ptr,
 (b*HKV+h)*n_splits*QR,G,b*L,1,h*G,0,L,b*HKV+h,s,n_splits,QR,GS,NG,
 eps,HQ,HKV,D,G,MR,RC,BLOCK_S,TREE,SEM_HALF,PFL1,DIAG,MS)
  if PDL==2:
   gdc_launch_dependents()
@triton.jit
def _combine_kernel(part_o_ptr,part_m_ptr,part_l_ptr,qkv_ptr,out_ptr,n_splits,eps,
 L:tl.constexpr,G:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,
 D:tl.constexpr,QR:tl.constexpr,BLOCK_S:tl.constexpr,V2:tl.constexpr=False,
 PDL:tl.constexpr=False):
 if PDL:
  gdc_launch_dependents()
 t=tl.program_id(0)
 head=tl.program_id(1)
 b=t//L
 row= (t%L)*G+head%G
 base= (b*HKV+head//G)*n_splits
 sp=tl.arange(0,BLOCK_S)
 if V2:
  d=tl.arange(0,D)
  gate=tl.load(qkv_ptr+t* ((2*HQ+2*HKV)*D)+ (HQ+2*HKV)*D+head*D+d).to(tl.float32)
  if PDL:
   gdc_wait()
  ok=sp<n_splits
  idx= (base+sp)*QR+row
  mv=tl.load(part_m_ptr+idx,mask=ok,other=float("-inf"))
  lv=tl.load(part_l_ptr+idx,mask=ok,other=0.0)
  ov=tl.load(part_o_ptr+idx[:,None]*D+d[None,:],mask=ok[:,None],other=0.0)
  w=tl.where(ok,tl.exp2(mv-tl.max(mv,0)),0.0)
  o=tl.sum(w[:,None]*ov,0)/tl.sum(w*lv,0)
  o=o*tl.rsqrt(tl.sum(o*o,0)/D+eps)
  tl.store(out_ptr+t* (HQ*D)+head*D+d, (o*tl.sigmoid(gate)).to(tl.bfloat16))
 else:
  if PDL:
   gdc_wait()
  mx=tl.full([BLOCK_S],float("-inf"),tl.float32)
  for s0 in range(0,n_splits,BLOCK_S):
   idx= (base+s0+sp)*QR+row
   mx=tl.maximum(mx,tl.load(part_m_ptr+idx,mask=s0+sp<n_splits,other=float("-inf")))
  m=tl.max(mx,0)
  d=tl.arange(0,D)
  l_acc=tl.zeros([BLOCK_S],tl.float32)
  o_acc=tl.zeros([BLOCK_S,D],tl.float32)
  for s0 in range(0,n_splits,BLOCK_S):
   ok=s0+sp<n_splits
   idx= (base+s0+sp)*QR+row
   w=tl.where(ok,tl.exp2(tl.load(part_m_ptr+idx,mask=ok,other=float("-inf"))-m),0.0)
   l_acc+=w*tl.load(part_l_ptr+idx,mask=ok,other=0.0)
   o_acc+=w[:,None]*tl.load(part_o_ptr+idx[:,None]*D+d[None,:],mask=(ok& (w>0))[:,None],
 other=0.0)
  o=tl.sum(o_acc,0)/tl.sum(l_acc,0)
  o=o*tl.rsqrt(tl.sum(o*o,0)/D+eps)
  gate=tl.load(qkv_ptr+t* ((2*HQ+2*HKV)*D)+ (HQ+2*HKV)*D+head*D+d).to(tl.float32)
  tl.store(out_ptr+t* (HQ*D)+head*D+d, (o*tl.sigmoid(gate)).to(tl.bfloat16))
@triton.jit
def _combine3_kernel(part_o_ptr,part_m_ptr,part_l_ptr,qkv_ptr,out_ptr,n_splits,eps,
 L:tl.constexpr,G:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,
 QR:tl.constexpr,HPC:tl.constexpr,BLOCK_S:tl.constexpr,PDL:tl.constexpr=False):
 if PDL:
  gdc_launch_dependents()
 t=tl.program_id(0)
 head0=tl.program_id(1)*HPC
 b=t//L
 r=tl.arange(0,HPC)
 tok=t+0*r
 head=head0+r
 ok=r<HPC
 gate=_load_gate(qkv_ptr,tok,head,ok,HQ,HKV,D)
 if PDL:
  gdc_wait()
 rows= (b*HKV+head0//G)*n_splits*QR+ (t%L)*G+head0%G+r
 o,m,l=_merge_splits(part_o_ptr,part_m_ptr,part_l_ptr,rows,n_splits,QR,HPC,D,BLOCK_S)
 _gate_out(o,l,gate,out_ptr,tok,head,ok,eps,HQ,D)
@triton.jit
def _attn_bd_kernel(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,pt_ptr,seqlen_ptr,
 part_o_ptr,part_m_ptr,part_l_ptr,k_scale_ptr,v_scale_ptr,
 eps,score_scale,pt_stride,CH,n_splits,
 HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,PAGE:tl.constexpr,
 WINDOW:tl.constexpr,ROPE:tl.constexpr,BLOCK_N:tl.constexpr,TAIL:tl.constexpr=False,
 LAZY:tl.constexpr=False,p2o_ptr=None,p2m_ptr=None,p2l_ptr=None,sem_ptr=None,
 out_ptr=None,GS=1,NG=1,FUSE:tl.constexpr=0,BLOCK_S:tl.constexpr=1,
 TREE:tl.constexpr=False,PF:tl.constexpr=False,SEM_HALF:tl.constexpr=32768,
 PFL1:tl.constexpr=False,RC:tl.constexpr=16,PDL:tl.constexpr=0,
 DIAG:tl.constexpr=0,MS:tl.constexpr=1):
 b=tl.program_id(0)
 s=tl.program_id(1)
 W:tl.constexpr=HKV*D
 G:tl.constexpr=HQ//HKV
 ROW:tl.constexpr= (2*HQ+2*HKV)*D
 seq=tl.load(seqlen_ptr+b)
 if WINDOW>0:
  lo=tl.maximum(seq-WINDOW+1,0)
 else:
  lo=0
 start=lo+s*CH
 end=tl.minimum(start+CH,seq+1)
 k_scale=tl.load(k_scale_ptr)
 v_scale=tl.load(v_scale_ptr)
 if PDL==1:
  gdc_launch_dependents()
 if PF:
  _prefetch_l2(qkv_ptr+b*ROW+ (HQ+2*HKV)*D+tl.arange(0,HQ)*D)
 if (start<=seq)& (end>seq):
  for h in tl.static_range(HKV):
   _write_new(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,b,h,seq,start,end,
 k_scale,v_scale,eps,1,2,HQ,HKV,D,ROPE)
  tl.debug_barrier()
 r=tl.arange(0,HQ)
 c=tl.arange(0,W)
 diag= (c[None,:]//D)== (r[:,None]//G)
 q_offs=b*ROW+r[:,None]*D+ (c%D)[None,:]
 x=tl.load(qkv_ptr+q_offs,mask=diag,other=0.0).to(tl.float32)
 rs=tl.rsqrt(tl.sum(x*x,1)/D+eps)[:,None]
 x=x*rs
 if ROPE:
  partner=tl.load(qkv_ptr+ (q_offs^1),mask=diag,other=0.0).to(tl.float32)*rs
  ang=tl.load(pos_ptr+b).to(tl.float32)*tl.load(inv_freq_ptr+ (c%D)//2)
  sgn=tl.where(c%2==0,-1.0,1.0)
  x=x*tl.cos(ang)[None,:]+ (sgn*tl.sin(ang))[None,:]*partner
 q=x.to(tl.float8e4nv)
 qk_scale=score_scale*k_scale
 m_i=tl.full([HQ],float("-inf"),tl.float32)
 l_i=tl.zeros([HQ],tl.float32)
 acc=tl.zeros([HQ,W],tl.float32)
 pt_row=pt_ptr+b*pt_stride
 qpos=tl.zeros([HQ],tl.int32)+seq
 mid=start
 if TAIL:
  mid=start+ (end-start)//BLOCK_N*BLOCK_N
  for n0 in range(start,mid,BLOCK_N):
   m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,c[None,:],n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,True,BLOCK_N,False,LAZY)
 for n0 in range(mid,end,BLOCK_N):
  m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,c[None,:],n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,True,BLOCK_N,True,LAZY)
 if FUSE==2:
  o=acc*v_scale/l_i[:,None]
  o=o*tl.rsqrt(tl.sum(tl.where(diag,o*o,0.0),1)/D+eps)[:,None]
  g_offs=b*ROW+ (HQ+2*HKV)*D+r[:,None]*D+ (c%D)[None,:]
  gate=tl.load(qkv_ptr+g_offs,mask=diag,other=0.0).to(tl.float32)
  tl.store(out_ptr+b* (HQ*D)+r[:,None]*D+ (c%D)[None,:], (o*tl.sigmoid(gate)).to(tl.bfloat16),
 mask=diag)
 else:
  base= (b*HKV+r//G)*n_splits+s
  row=base*G+r%G
  tl.store(part_o_ptr+ (row*D)[:,None]+ (c%D)[None,:],acc*v_scale,mask=diag)
  tl.store(part_m_ptr+row,m_i)
  tl.store(part_l_ptr+row,l_i)
  if FUSE==1:
   _finish(part_o_ptr,part_m_ptr,part_l_ptr,p2o_ptr,p2m_ptr,p2l_ptr,sem_ptr,qkv_ptr,out_ptr,
 b*HKV*n_splits*G,n_splits*G,b,0,0,G,HKV,b,s,n_splits,G,GS,NG,
 eps,HQ,HKV,D,G,HQ,RC,BLOCK_S,TREE,SEM_HALF,PFL1,DIAG,MS)
  if PDL==2:
   gdc_launch_dependents()
USE_BD=True
FUSE=True
PREFETCH_GATE=True
MERGE_ELEMS=4096
_INTERP=os.environ.get("TRITON_INTERPRET","0")=="1"
_BD_CFG= {
 True: [(1<<30,None)],
 False: [(4,None), (16, (128,2,4,5)), (1<<30, (128,4,4,5))],
 }
_FBD_CFG= {
 True: [(1<<30,None)],
 False: [(4,None), (16, (128,2,4,5,0,0,0,0,0,0,4,2)), (1<<30, (128,4,4,5,0,0,0,0,0,0,4,2))],
 }
def _bd_table(cfg):
 return (_FBD_CFG if FUSE else _BD_CFG)[cfg["window"]>0]
def _bd_ok(cfg):
 return (USE_BD and cfg["q_len"]==1 and cfg["num_kv_heads"]*cfg["head_dim"]<=128
 and cfg["num_q_heads"]<=16
 and next(c for bound,c in _bd_table(cfg)if cfg["batch"]<=bound)is not None)
def _merge_plan(fuse,gs,n_splits,units,rows,d,warps,elems=0):
 tree=0<gs<n_splits
 ng=triton.cdiv(n_splits,gs)if tree else 1
 if not fuse or units*ng>SEM_COUNT//2:
  return 0,False,1,1,rows
 if n_splits==1:
  return 2,False,1,1,rows
 budget= (abs(elems)or MERGE_ELEMS)*warps//4
 rc=min(rows,max(1,1<< ((budget//d).bit_length()-1))if budget>=d else 1)
 cap=max(1,budget// (rc*d))
 bs=min(triton.next_power_of_2(max(gs,ng)if tree else n_splits),1<< (cap.bit_length()-1))
 return 1,tree,ng,bs,rc
def _fuse_args(mode,tree,ng,gs,bs,rc,units,rows,d,out,dev,elems=0,ms=0):
 if not mode:
  return {}
 if tree:
  p2o=torch.empty((units*ng,rows,d),dtype=torch.float32,device=dev)
  p2m=torch.empty((units*ng,rows),dtype=torch.float32,device=dev)
  p2l=torch.empty_like(p2m)
 else:
  p2o=p2m=p2l=out
 return dict(p2o_ptr=p2o,p2m_ptr=p2m,p2l_ptr=p2l,sem_ptr=_sem(dev),out_ptr=out,GS=gs if tree else 1,
 NG=ng,FUSE=mode,BLOCK_S=bs,TREE=tree,PF=PREFETCH_GATE and not _INTERP,SEM_HALF=SEM_COUNT//2,
 PFL1=elems<0 and not _INTERP,RC=rc,DIAG=_DIAG,MS=max(1,ms))
def _regs(regs):
 return {"maxnreg":regs}if regs and not _INTERP else {}
_DIAG=0
def _combine(part_o,part_m,part_l,qkv,out,n_splits,tokens,length,hq,hkv,d,qr,comb=0,pdl=0,cw=0):
 cw=cw or 4
 pdl=bool(pdl)and not _INTERP
 if comb>=2:
  hpc=min(1<< (comb-2),hq//hkv)
  cap=max(1,MERGE_ELEMS*cw//2// (hpc*d))
  bs=min(triton.next_power_of_2(n_splits),1<< (cap.bit_length()-1))
  _combine3_kernel[(tokens,hq//hpc)](
 part_o,part_m,part_l,qkv,out,n_splits,RMS_EPS,L=length,G=hq//hkv,HQ=hq,HKV=hkv,D=d,
 QR=qr,HPC=hpc,BLOCK_S=bs,PDL=pdl,num_warps=cw,**({"launch_pdl":True}if pdl else {}))
  return
 v2=bool(comb)and n_splits<=128
 bs=max(2,triton.next_power_of_2(n_splits))if v2 else min(32,max(2,triton.next_power_of_2(n_splits)))
 _combine_kernel[(tokens,hq)](
 part_o,part_m,part_l,qkv,out,n_splits,RMS_EPS,L=length,G=hq//hkv,HQ=hq,HKV=hkv,D=d,
 QR=qr,BLOCK_S=bs,V2=v2,PDL=pdl,num_warps=cw,**({"launch_pdl":True}if pdl else {}))
def attention_bd(qkv,data,tune=None):
 cfg=data["config"]
 batch=cfg["batch"]
 hq,hkv,d,page=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 group=hq//hkv
 dev=qkv.device
 theta,window=cfg["rope_theta"],cfg["window"]
 page_table=data["page_table"]
 block_n,per_sm,warps,stages,*rest=tune or next(c for bound,c in _bd_table(cfg)if batch<=bound)
 tail,lazy,fuse,gs,elems,regs,comb,pdl,ms,cw= (tuple(rest)+ (0,)*10)[:10]
 span=window if window else page_table.shape[1]*page
 n_splits,ch=_splits(batch,span,dev,block_n,per_sm)
 mode,tree,ng,bs,rc=_merge_plan(fuse,gs,n_splits,batch,hq,d,warps,elems)
 out=torch.empty((batch,hq*d),dtype=torch.bfloat16,device=dev)
 if mode==2:
  part_o=part_m=part_l=out
 else:
  part_o=torch.empty((batch,hkv,n_splits,group,d),dtype=torch.float32,device=dev)
  part_m=torch.empty((batch,hkv,n_splits,group),dtype=torch.float32,device=dev)
  part_l=torch.empty_like(part_m)
 _attn_bd_kernel[(batch,n_splits)](
 qkv,data["positions"],data["cache_loc"],_inv_freq(theta or 1.0,d,dev),data["k_cache"].view(torch.uint8),
 data["v_cache"].view(torch.uint8),page_table,data["seq_lens"],part_o,part_m,part_l,data["k_scale"],
 data["v_scale"],RMS_EPS,cfg["sm_scale"]*LOG2E*cfg["qk_scale_factor"],page_table.stride(0),ch,
 n_splits,HQ=hq,HKV=hkv,D=d,PAGE=page,WINDOW=window,ROPE=bool(theta),BLOCK_N=block_n,
 TAIL=bool(tail),LAZY=bool(lazy),**_fuse_args(mode,tree,ng,gs,bs,rc,batch,hq,d,out,dev,elems,ms),
 **_regs(regs),PDL=0 if mode or _INTERP else pdl,num_warps=warps,num_stages=stages)
 if not mode:
  _combine(part_o,part_m,part_l,qkv,out,n_splits,batch,1,hq,hkv,d,group,comb,pdl,cw)
 return out
_CFG= {
 (True,False): [(4, (64,4,4,5,1)), (1<<30, (128,2,4,5,1))],
 (True,True): [(1<<30, (64,2,4,5,1))],
 (False,False): [(4, (128,2,4,5,1)), (1<<30, (64,16,4,5,1))],
 (False,True): [(4, (128,2,4,5,1,1,1)), (16, (64,4,4,5,1,1,1)), (1<<30, (64,8,4,5,1,1,1))],
 }
_FCFG= {
 (True,False): [(4, (32,-64,4,5,1,1,0,0,0,0,0,0,0,1,1)),
 (1<<30, (128,2,4,5,1,1,0,0,0,0,0,0,0,5,1))],
 (True,True): [(4, (64,2,4,5,1,1,0,0,0,0,0,0,0,1,2)),
 (1<<30, (64,2,4,5,1,1,2,0,0,0,0,0,0,5,2))],
 (False,False): [(4, (128,2,4,5,1,1,0,0,0,0,0,0,0,1,1)),
 (1<<30, (64,16,4,5,1,1,0,0,0,0,0,0,0,1,1))],
 (False,True): [(4, (128,2,4,5,1,1,1,0,0,0,0,0,0,1,2)),
 (16, (64,4,4,5,1,1,1,0,0,0,0,0,0,4,1)),
 (1<<30, (64,8,4,5,1,1,1,0,0,0,0,0,0,5,1))],
 }
def _config(window,batch,length):
 return next(c for bound,c in (_FCFG if FUSE else _CFG)[(window>0,length>1)]if batch<=bound)
def _splits(work_items,span,device,block_n,per_sm):
 if per_sm<0:
  n=max(1,min(-per_sm,triton.cdiv(span,block_n)))
 else:
  n=max(1,min(triton.cdiv(per_sm*_sm_count(device),work_items),triton.cdiv(span,block_n)))
 ch=triton.cdiv(triton.cdiv(span,n),block_n)*block_n
 return triton.cdiv(span,ch),ch
def attention(qkv,data,tune=None):
 cfg=data["config"]
 if tune is None and _fa3d_ok(cfg,qkv.device):
  return attention_fa3d(qkv,data)
 if tune is None and _fa3_ok(cfg,qkv.device):
  return attention_fa3(qkv,data)
 if tune is None and _cuda_full(cfg,qkv.device):
  return attention_cuda(qkv,data)
 if tune is None and _bd_ok(cfg):
  return attention_bd(qkv,data)
 batch,length=cfg["batch"],cfg["q_len"]
 hq,hkv,d,page=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 group=hq//hkv
 tokens=batch*length
 dev=qkv.device
 k_cache=data["k_cache"].view(torch.uint8)
 v_cache=data["v_cache"].view(torch.uint8)
 theta=cfg["rope_theta"]
 window=cfg["window"]
 page_table=data["page_table"]
 knobs=tuple(tune or _config(window,batch,length))
 block_n,per_sm,warps,stages,fp8_q,_,tail,lazy,ex2h,fuse,gs,elems,regs,comb,pdl,ms,cw= \
 knobs+ (0,1,0,0,0,0,0,0,0,0,0,0,0)[len(knobs)-4:]
 tail=bool(tail)and (not window or tail==2)
 span=window+length-1 if window else page_table.shape[1]*page
 n_splits,ch=_splits(batch*hkv,span,dev,block_n,per_sm)
 tq=max(triton.next_power_of_2(length),triton.cdiv(16,group))
 qr=tq*group
 mr=triton.next_power_of_2(length)*group
 mode,tree,ng,bs,rc=_merge_plan(fuse,gs,n_splits,batch*hkv,mr,d,warps,elems)
 out=torch.empty((tokens,hq*d),dtype=torch.bfloat16,device=dev)
 if mode==2:
  part_o=part_m=part_l=out
 else:
  part_o=torch.empty((batch,hkv,n_splits,qr,d),dtype=torch.float32,device=dev)
  part_m=torch.empty((batch,hkv,n_splits,qr),dtype=torch.float32,device=dev)
  part_l=torch.empty_like(part_m)
 _attn_kernel[(batch,hkv,n_splits)](
 qkv,data["positions"],data["cache_loc"],_inv_freq(theta or 1.0,d,dev),k_cache,v_cache,
 page_table,data["seq_lens"],part_o,part_m,part_l,data["k_scale"],data["v_scale"],
 cfg["qk_scale_factor"],RMS_EPS,cfg["sm_scale"]*LOG2E,page_table.stride(0),ch,n_splits,
 L=length,LP=max(2,triton.next_power_of_2(length)),G=group,HQ=hq,HKV=hkv,D=d,PAGE=page,
 WINDOW=window,ROPE=bool(theta),TQ=tq,BLOCK_N=block_n,FP8_Q=bool(fp8_q),TAIL=tail,LAZY=bool(lazy),
 EX2H=bool(ex2h),MR=mr,**_fuse_args(mode,tree,ng,gs,bs,rc,batch*hkv,mr,d,out,dev,elems,ms),
 **_regs(regs),PDL=0 if mode or _INTERP else pdl,num_warps=warps,num_stages=stages)
 if not mode:
  _combine(part_o,part_m,part_l,qkv,out,n_splits,tokens,length,hq,hkv,d,qr,comb,pdl,cw)
 return out
USE_CUDA_FULL=False
def _attn_ext():
 pass
def _cuda_full(cfg,device):
 return (USE_CUDA_FULL and device.type=="cuda" and cfg["window"]==0 and not cfg["rope_theta"]
 and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["head_dim"]==64
 and cfg["q_len"]in (1,8))
def attention_cuda(qkv,data,tune=None):
 pass
USE_FA3=True
USE_FA3_TABLE=True
_FA3_CNT= {}
_FA3_CFG= {1: {},8: {}}
_FA3_TABLE= {8: [(8,32, (128,4,0,0,0,1,3,1,1))],1: [(12,24, (128,4,0,0,0,1,3,1,1)),
 (25,32, (128,4,0,0,0,1,3,0,1))]}
def _fa3_ext():
 return None
def _fa3_cnt(device):
 key=str(device)
 if key not in _FA3_CNT:
  _FA3_CNT[key]=torch.zeros(64,dtype=torch.int32,device=device)
 return _FA3_CNT[key]
def _fa3_cfg(cfg):
 c=_FA3_CFG.get(cfg["q_len"], {}).get(cfg["batch"])
 if c is None and USE_FA3_TABLE:
  c=next((t for lo,hi,t in _FA3_TABLE.get(cfg["q_len"], [])if lo<=cfg["batch"]<=hi),None)
 return c
def _fa3_ok(cfg,device):
 return (USE_FA3 and device.type=="cuda" and cfg["window"]==0 and not cfg["rope_theta"]
 and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["head_dim"]==64
 and cfg["page_size"]==1 and cfg.get("kv_scale",1.0)==1.0 and cfg["q_len"]in (1,8)
 and 1<=cfg["batch"]<=32 and _fa3_cfg(cfg)is not None)
def attention_fa3(qkv,data,tune=None):
 pass
USE_FA3D=True
_FA3D_TABLE= [(12,32, (4,2,4,3,2))]
_FA3D_CFG= {}
def _fa3d_ext():
 return None
def _fa3d_cfg(cfg):
 c=_FA3D_CFG.get(cfg["batch"])
 if c is None:
  c=next((t for lo,hi,t in _FA3D_TABLE if lo<=cfg["batch"]<=hi),None)
 return c
def _fa3d_ok(cfg,device):
 return (USE_FA3D and device.type=="cuda" and cfg["window"]==0 and not cfg["rope_theta"]
 and cfg["q_len"]==1 and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2
 and cfg["head_dim"]==64 and cfg["page_size"]==1 and cfg.get("kv_scale",1.0)==1.0
 and 1<=cfg["batch"]<=32 and _fa3d_cfg(cfg)is not None)
def attention_fa3d(qkv,data,tune=None,pdl=1):
 pass
MOE_WORK_FLOATS=128*2**20
MOE_SEM_COUNT=2**20
_REG_POS= [("r0",0), ("r1",0), ("r0",8), ("r1",8)]
_BIT_POS= [(9,15), (6,12), (0,13), (3,14)]
def _lane_positions():
 rows=torch.zeros(32,8,dtype=torch.long)
 cols=torch.zeros(32,8,dtype=torch.long)
 for lane in range(32):
  r0,c0=lane//4,2* (lane%4)
  for i, (which,dc)in enumerate(_REG_POS):
   r=r0 if which=="r0" else r0+8
   for h in range(2):
    rows[lane,2*i+h],cols[lane,2*i+h]=r,c0+dc+h
 return rows,cols
def repack_codes(w):
 e_count,r_count,half_k=w.shape
 k=2*half_k
 s_count,t_count=r_count//16,k//16
 rows,cols=_lane_positions()
 rows,cols=rows.to(w.device),cols.to(w.device)
 out=torch.empty((e_count,s_count,t_count//4,32,4),dtype=torch.int32,device=w.device)
 for e in range(e_count):
  b=w[e]
  nib=torch.stack((b&0xF,b>>4),dim=-1).reshape(r_count,k)
  tiles=nib.view(s_count,16,t_count,16).permute(0,2,1,3)
  codes=tiles[:,:,rows,cols].to(torch.int64)
  word=torch.zeros(codes.shape[:-1],dtype=torch.int64,device=w.device)
  for i, (field,sign)in enumerate(_BIT_POS):
   for h in range(2):
    c=codes[...,2*i+h]
    word|= ((c&7)<< (16*h+field))| ((c>>3)<< (16*h+sign))
  word= (word- (word>>31<<32)).to(torch.int32)
  out[e]=word.view(s_count,t_count//4,4,32).permute(0,1,3,2)
 return out
def repack_scales(sf):
 e_count,r_count,t_count=sf.shape
 s_count=r_count//16
 x=sf.view(e_count,s_count,2,8,t_count)
 x=x.permute(0,1,4,3,2)
 x=x.reshape(e_count,s_count,t_count//8,8,8,2)
 return x.permute(0,1,2,4,3,5).contiguous()
def _ext():
 return None
_MOE_CFG= [
 (4, (1, (4,2,1,1,3,4), (4,4,0,1,3,4),True)),
 (8, (1, (4,1,0,1,0,4), (4,2,1,2,3,4),True)),
 (16, (1, (3,1,0,1,0,4,40|8<<8), (4,1,1,2,3,4,40|8<<8),True)),
 (32, (1, (4,1,1,1,3,4,40|8<<8), (4,1,1,2,0,4,40|8<<8),True)),
 (128, (2, (4,1,0,1,0,4|1<<16), (4,1,1,2,3,4|1<<16),True)),
 (1<<30, (3, (3,1,0,1,0,4|1<<16), (3,1,0,2,0,4|1<<16),True)),
 ]
def _moe_config(num_tokens):
 return next(c for bound,c in _MOE_CFG if num_tokens<=bound)
def _align_cuda(topk_ids,block,local_start=None,pdl=False,norm=None):
 pass
def _gemm_cuda(act,w,scales,gs,sorted_ids,eblk,npad,out,state,row_div,gated,nt,stages,max_split,
 dual,spw,ctas_per_sm,warps=4,tail=0,pdl=False,early=False):
 pass
_LGLUE_CU=r"""// boundary_kernel  SGLang's FusedPostNormResidualPreNorm (muse_spark_norm_residual_kernel), one CTA a
//                  normed. The branch has nb columns (8192, or 1024 for the sliced unpooler: the rest
//                  routing (sigmoid(0.177 l), + bias, top 8, weights renormalized) in one launch: CTAs
//                  reads, routes and zeroes again (the buffer is all zeros between calls). Weights load
//                  before the wait; the next kernel may launch once every CTA has passed its wait.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#define DEV __device__ __forceinline__
namespace lg_glue {
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void griddep_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }
DEV float bf_lo(uint32_t u){return __uint_as_float(u<<16);}DEV float bf_hi(uint32_t u){return __uint_as_float(u&0xffff0000u);}DEV uint32_t pack_bf2(float a,float b){
 __nv_bfloat162 v=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&v);}DEV uint4 ldg_nc(const void*p){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
// Sum over the CTA (THREADS threads); every thread gets the total. red: 32 floats of shared memory.
template<int THREADS>DEV float block_sum(float v,float*red){
#pragma unroll
for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
__syncthreads();
if(lane==0)red[warp]=v;
  __syncthreads();
float t=lane<THREADS/32?red[lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)t+=__shfl_xor_sync(0xffffffffu,t,o);return t;}template<int MODE,int THREADS>__global__ void __launch_bounds__(THREADS)
boundary_kernel(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,
                int pdl, int* __restrict__ z0, int n0, int* __restrict__ z1, int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192,CH=H/(4*THREADS);static_assert(H%(4*THREADS)==0,"");__shared__ float red[32];if(pdl&4)griddep_launch_dependents();const int row=blockIdx.x,tid=threadIdx.x;const size_t base=static_cast<size_t>(row)*H;float4 al[CH],be[CH],s[CH];uint2 pw[CH],qw[CH];
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;al[c]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c]=__ldg(reinterpret_cast<const float4*>(beta+i));pw[c]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(MODE==1)qw[c]=__ldg(reinterpret_cast<const uint2*>(post_w+i));
    if (pdl & 2) s[c] = __ldcg(reinterpret_cast<const float4*>(stream + base + i));
  }
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}
  {  // (lg) zero up to three int regions for later kernels (atomics' targets), across the grid
const int gt=row*THREADS+tid,gs=gridDim.x*THREADS;for(int i=gt;i<n0;i+=gs)z0[i]=0;for(int i=gt;i<n1;i+=gs)z1[i]=0;for(int i=gt;i<n2;i+=gs)z2[i]=0;}float b[CH][4];float ss=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(!(pdl&2))s[c]=__ldcg(reinterpret_cast<const float4*>(stream+base+i));uint2 r=make_uint2(0u,0u);if(i<nb)r=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row)*nb+i));b[c][0]=bf_lo(r.x);b[c][1]=bf_hi(r.x);b[c][2]=bf_lo(r.y);b[c][3]=bf_hi(r.y);if(MODE==1){b[c][0]=bf16_round(b[c][0]*bf_lo(qw[c].x));b[c][1]=bf16_round(b[c][1]*bf_hi(qw[c].x));b[c][2]=bf16_round(b[c][2]*bf_lo(qw[c].y));b[c][3]=bf16_round(b[c][3]*bf_hi(qw[c].y));}
#pragma unroll
for(int j=0;j<4;j++)ss+=b[c][j]*b[c][j];}const float r1=rsqrtf(block_sum<THREADS>(ss,red)/H+post_eps);float ns[CH][4];float ss2=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const float sv[4]={s[c].x,s[c].y,s[c].z,s[c].w};const float av[4]={al[c].x,al[c].y,al[c].z,al[c].w};const float bv[4]={be[c].x,be[c].y,be[c].z,be[c].w};
#pragma unroll
for(int j=0;j<4;j++){ns[c][j]=av[j]*sv[j]+bv[j]*bf16_round(b[c][j]*r1);ss2+=ns[c][j]*ns[c][j];}const int i=(c*THREADS+tid)*4;
    *reinterpret_cast<float4*>(new_stream + base + i) = make_float4(ns[c][0], ns[c][1], ns[c][2], ns[c][3]);
}const float r2=rsqrtf(block_sum<THREADS>(ss2,red)/H+pre_eps);
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;uint2 o;o.x=pack_bf2(ns[c][0]*r2*bf_lo(pw[c].x),ns[c][1]*r2*bf_hi(pw[c].x));o.y=pack_bf2(ns[c][2]*r2*bf_lo(pw[c].y),ns[c][3]*r2*bf_hi(pw[c].y));
    *reinterpret_cast<uint2*>(out + base + i) = o;
}}DEV void mma16816(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}constexpr int RN=256,RK=8192,R_WARPS=8;template<int SPC,int TPC,int NT>__global__ void __launch_bounds__(R_WARPS*32)router_kernel(const __nv_bfloat16*__restrict__ x,const uint4*__restrict__ wpk,const float*__restrict__ bias,float*__restrict__ logits,int*__restrict__ cnt,int*__restrict__ topk_ids,float*__restrict__ topk_w,int T,float mult,float eps,float route_scale,int pdl,const int*__restrict__ local_start,int*__restrict__ sorted_ids,int*__restrict__ eblk,
              int* __restrict__ npad, int* __restrict__ local_ids, int block, int max_blocks) {
constexpr int KPW=TPC/R_WARPS;static_assert(TPC%R_WARPS==0,"");__shared__ float part[R_WARPS][SPC][NT][4][32];__shared__ int last;__shared__ int s_ids[64*NT],s_cnt[64],s_off[65],s_cur[64],s_lid[64*NT];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int row_groups=RN/(16*SPC);const int ks=blockIdx.x/row_groups,rg=blockIdx.x%row_groups;const int t0=ks*TPC+warp*KPW;
  uint4 a[SPC][KPW][2];
#pragma unroll
  for (int p = 0; p < SPC; p++)
#pragma unroll
    for (int j = 0; j < KPW; j++)
#pragma unroll
      for (int h = 0; h < 2; h++)
        a[p][j][h] = ldg_nc(wpk + ((static_cast<size_t>(SPC * rg + p) * (RK / 16) + t0 + j) * 2 + h) * 32 + lane);
  if (pdl & 1) griddep_wait();
  griddep_launch_dependents();  // (after the wait: the next kernel may read what the one before wrote)
uint32_t b[KPW][NT][2];
#pragma unroll
  for (int j = 0; j < KPW; j++) {
const int k=(t0+j)*16+2*(lane&3);
#pragma unroll
for(int g=0;g<NT;g++){const int n=8*g+(lane>>2);b[j][g][0]=b[j][g][1]=0u;if(n<T){const uint32_t*xr=reinterpret_cast<const uint32_t*>(x+static_cast<size_t>(n)*RK+k);b[j][g][0]=__ldcg(xr);b[j][g][1]=__ldcg(xr+4);}}}float acc[SPC][NT][4];
#pragma unroll
  for (int p = 0; p < SPC; p++)
#pragma unroll
for(int g=0;g<NT;g++){acc[p][g][0]=acc[p][g][1]=acc[p][g][2]=acc[p][g][3]=0.f;
#pragma unroll
      for (int j = 0; j < KPW; j++)
#pragma unroll
for(int h=0;h<2;h++){const uint32_t af[4]={a[p][j][h].x,a[p][j][h].y,a[p][j][h].z,a[p][j][h].w};mma16816(acc[p][g],af,b[j][g][0],b[j][g][1]);}}
#pragma unroll
  for (int p = 0; p < SPC; p++)
#pragma unroll
for(int g=0;g<NT;g++)
#pragma unroll
for(int r=0;r<4;r++)part[warp][p][g][r][lane]=acc[p][g][r];
  __syncthreads();
for(int i=tid;i<SPC*NT*128;i+=R_WARPS*32){const int p=i/(NT*128),g=(i>>7)%NT,r=(i>>5)&3,l=i&31;float v=0.f;
#pragma unroll
for(int w=0;w<R_WARPS;w++)v+=part[w][p][g][r][l];const int row=(SPC*rg+p)*16+(l>>2)+(r>=2?8:0),tok=8*g+2*(l&3)+(r&1);
    if (tok < T) atomicAdd(logits + tok * RN + row, v);
}
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(cnt, 1) == static_cast<int>(gridDim.x) - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
for(int tk=warp;tk<T;tk+=R_WARPS){float*lr=logits+tk*RN+lane*8;const float4 l0=__ldcg(reinterpret_cast<const float4*>(lr));const float4 l1=__ldcg(reinterpret_cast<const float4*>(lr+4));*reinterpret_cast<float4*>(lr)=make_float4(0.f,0.f,0.f,0.f);*reinterpret_cast<float4*>(lr+4)=make_float4(0.f,0.f,0.f,0.f);const float lv[8]={l0.x,l0.y,l0.z,l0.w,l1.x,l1.y,l1.z,l1.w};float sc[8],bs[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
sc[j]=1.f/(1.f+__expf(-lv[j]*mult));bs[j]=sc[j]+__ldg(bias+lane*8+j);}unsigned taken=0;int my_id=0;float my_sc=0.f,total=0.f;
#pragma unroll
for(int r=0;r<8;r++){float bv=-INFINITY;int bi=0x7fffffff;
#pragma unroll
for(int j=0;j<8;j++)if(!(taken>>j&1)&&bs[j]>bv){bv=bs[j];bi=lane*8+j;}
#pragma unroll
for(int o=16;o;o>>=1){const float ov=__shfl_xor_sync(0xffffffffu,bv,o);const int oi=__shfl_xor_sync(0xffffffffu,bi,o);if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;}}float s_sel=0.f;
#pragma unroll
for(int j=0;j<8;j++)if(bi==lane*8+j){taken|=1u<<j;s_sel=sc[j];}s_sel=__shfl_sync(0xffffffffu,s_sel,bi>>3);total+=s_sel;if(lane==r){my_id=bi;my_sc=s_sel;}}if(lane<8){topk_ids[tk*8+lane]=my_id;topk_w[tk*8+lane]=my_sc/(total+eps)*route_scale;s_ids[tk*8+lane]=my_id;}}if(tid==0)*cnt=0;if(sorted_ids==nullptr)return;
  // moe_align (n_experts 256, n_local 32), as moe_align_kernel's CTA 0 with 256 threads.
constexpr int NE=256,NL=32;const int n_slots=T*8;if(tid<64)s_cnt[tid]=s_cur[tid]=0;const int first=__ldg(local_start);
  __syncthreads();
for(int i=tid;i<n_slots;i+=blockDim.x){int e=((s_ids[i]-first)%NE+NE)%NE;e=e<NL?e:-1;s_lid[i]=e;local_ids[i]=e;if(e>=0)atomicAdd(&s_cnt[e],1);}
  __syncthreads();
if(tid<32){const int e0=2*lane,e1=e0+1;const int c0=e0<NL?(s_cnt[e0]+block-1)/block*block:0;const int c1=e1<NL?(s_cnt[e1]+block-1)/block*block:0;int incl=c0+c1;
#pragma unroll
for(int d=1;d<32;d<<=1){const int t=__shfl_up_sync(0xffffffffu,incl,d);if(lane>=d)incl+=t;}s_off[e0]=incl-c0-c1;s_off[e1]=incl-c1;if(lane==31){s_off[64]=incl;*npad=incl;}}
  __syncthreads();
const int total_pad=s_off[64];for(int i=tid;i<max_blocks*block;i+=blockDim.x)sorted_ids[i]=n_slots;for(int b=tid;b<max_blocks;b+=blockDim.x){const int p=b*block;int lo=0,hi=NL-1;while(lo<hi){const int mid=(lo+hi+1)>>1;if(s_off[mid]<=p)lo=mid;else hi=mid-1;}eblk[b]=p<total_pad?lo:-1;}
__syncthreads();
for(int i=tid;i<n_slots;i+=blockDim.x){const int e=s_lid[i];if(e>=0)sorted_ids[s_off[e]+atomicAdd(&s_cur[e],1)]=i;}}
// GEMM, weights first) launch at its start.
__global__ void __launch_bounds__(1024)prenorm_kernel(const __nv_bfloat16*__restrict__ x,const float*__restrict__ w, __nv_bfloat16*__restrict__ y,int H,float eps,int pdl){__shared__ float red[32];
  griddep_launch_dependents();
const int t=blockIdx.x,i0=4*threadIdx.x;float4 w4=make_float4(0.f,0.f,0.f,0.f);if(i0<H)w4=__ldg(reinterpret_cast<const float4*>(w+i0));
  if (pdl & 1) griddep_wait();
float v[4]={0.f,0.f,0.f,0.f};if(i0<H){const uint2 raw=__ldcg(reinterpret_cast<const uint2*>(x+static_cast<size_t>(t)*H+i0));v[0]=bf_lo(raw.x);v[1]=bf_hi(raw.x);v[2]=bf_lo(raw.y);v[3]=bf_hi(raw.y);}const float tot=block_sum<1024>(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3],red);const float rs=rsqrtf(tot/H+eps);if(i0<H){uint2 o;o.x=pack_bf2(v[0]*rs*w4.x,v[1]*rs*w4.y);o.y=pack_bf2(v[2]*rs*w4.z,v[3]*rs*w4.w);*reinterpret_cast<uint2*>(y+static_cast<size_t>(t)*H+i0)=o;}}template<typename...Params,typename...Args>int64_t launch(void(*kernel)(Params...),dim3 grid,int threads,cudaStream_t st,bool pdl,Args...args){cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=0;cfg.stream=st;
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=pdl?1:0;const cudaError_t err=cudaLaunchKernelEx(&cfg,kernel,static_cast<Params>(args)...);return err==cudaSuccess?0:1000+static_cast<int64_t>(err);}
}  // namespace lg_glue
// mode 0 / 1 (see boundary_kernel), threads 256 / 512 / 1024, rows = tokens.
int64_t layer_boundary(int64_t branch,int64_t nb,int64_t stream_in,int64_t new_stream,int64_t out,int64_t post_w,int64_t pre_w,int64_t alpha,int64_t beta,double post_eps,double pre_eps,int64_t rows,int64_t mode,int64_t threads,int64_t pdl,int64_t stream,int64_t z0,int64_t n0,int64_t z1,
                       int64_t n1, int64_t z2, int64_t n2) {
  using namespace lg_glue;
if(nb%4||nb>8192||rows<=0)return 2;cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define OKC_B(M,TH) \
 if(mode==M&&threads==TH) \
    return launch(boundary_kernel<M, TH>, dim3(static_cast<unsigned>(rows)), TH, st, (pdl & 1) != 0,        \
 reinterpret_cast<const __nv_bfloat16*>(branch),static_cast<int>(nb), \
reinterpret_cast<const float*>(stream_in),reinterpret_cast<float*>(new_stream), \
 reinterpret_cast<__nv_bfloat16*>(out),reinterpret_cast<const __nv_bfloat16*>(post_w), \
 reinterpret_cast<const __nv_bfloat16*>(pre_w),reinterpret_cast<const float*>(alpha), \
reinterpret_cast<const float*>(beta),static_cast<float>(post_eps),static_cast<float>(pre_eps), \
 static_cast<int>(pdl),reinterpret_cast<int*>(z0),static_cast<int>(n0),reinterpret_cast<int*>(z1), \
                  static_cast<int>(n1), reinterpret_cast<int*>(z2), static_cast<int>(n2));
OKC_B(0,256)OKC_B(0,512)OKC_B(0,1024)OKC_B(1,256)OKC_B(1,512)OKC_B(1,1024)
#undef OKC_B
return 1;}int64_t layer_router(int64_t x,int64_t wpk,int64_t bias,int64_t logits,int64_t cnt,int64_t topk_ids,int64_t topk_w,int64_t T,double mult,double eps,double route_scale,int64_t cfg,int64_t pdl,int64_t local_start,int64_t sorted_ids,int64_t eblk,int64_t npad,int64_t local_ids,
                     int64_t block, int64_t max_blocks, int64_t stream) {
  using namespace lg_glue;
if(T<1||T>32)return 2;cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define OKC_R(C,SPC,TPC,NT) \
  if (cfg == C && (T + 7) / 8 <= NT && (NT == 1 || (T + 7) / 8 > NT / 2))                                    \
return launch(router_kernel<SPC,TPC,NT>,dim3((RN/(16*SPC))*(RK/(16*TPC))),R_WARPS*32,st, \
 (pdl&1)!=0,reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<const uint4*>(wpk), \
reinterpret_cast<const float*>(bias),reinterpret_cast<float*>(logits), \
 reinterpret_cast<int*>(cnt),reinterpret_cast<int*>(topk_ids),reinterpret_cast<float*>(topk_w), \
 static_cast<int>(T),static_cast<float>(mult),static_cast<float>(eps), \
 static_cast<float>(route_scale),static_cast<int>(pdl),reinterpret_cast<const int*>(local_start), \
reinterpret_cast<int*>(sorted_ids),reinterpret_cast<int*>(eblk),reinterpret_cast<int*>(npad), \
                  reinterpret_cast<int*>(local_ids), static_cast<int>(block), static_cast<int>(max_blocks));
OKC_R(0,2,32,1)OKC_R(2,1,32,1)OKC_R(0,2,32,2)OKC_R(2,1,32,2)OKC_R(0,2,32,4)OKC_R(2,1,32,4)
#undef OKC_R
return 1;}int64_t layer_prenorm(int64_t x,int64_t w,int64_t y,int64_t rows,int64_t H,double eps,int64_t pdl,int64_t stream){
  using namespace lg_glue;
if(H%4||H>4096||rows<=0)return 2;return launch(prenorm_kernel,dim3(static_cast<unsigned>(rows)),1024,reinterpret_cast<cudaStream_t>(stream),(pdl&1)!=0,reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<const float*>(w),reinterpret_cast<__nv_bfloat16*>(y),static_cast<int>(H),static_cast<float>(eps),static_cast<int>(pdl));}__global__ void l2pace_kernel(const long long*__restrict__ addrs,int n,int bytes,int sleep_ns,int policy){uint64_t pol=0;if(policy==1)asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n":"=l"(pol));for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){const long long a=addrs[i];if(policy==1)asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;\n"::"l"(a),"r"(bytes),"l"(pol):"memory");
    else
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"::"l"(a),"r"(bytes):"memory");if(sleep_ns>0)__nanosleep(static_cast<unsigned>(sleep_ns));}}int64_t layer_l2pace(int64_t addrs,int64_t n,int64_t bytes,int64_t sleep_ns,int64_t policy,int64_t threads,int64_t stream){if(n<=0||bytes%16||threads<=0)return 2;const int64_t blocks=(threads+63)/64;l2pace_kernel<<<static_cast<unsigned>(blocks),64,0,reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const long long*>(addrs),static_cast<int>(n),static_cast<int>(bytes),static_cast<int>(sleep_ns),static_cast<int>(policy));return static_cast<int64_t>(cudaGetLastError());}
"""
_RT_GLUE_CU=r"""// The pooler GEMM runs over [pooler; router_hi; router_lo] (N = H + 512 rows) with FP32 output g [T, ldg]:
//    (ties to the lower expert id), weights = picked scores / (their sum + eps) * route_scale
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#define DEV __device__ __forceinline__
namespace rt_glue{
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void griddep_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV uint32_t pack16(float a,float b,int x16){
 __nv_bfloat162 v=__floats2bfloat162_rn(a,b);if(x16){__half2 h=__floats2half2_rn(__low2float(v),__high2float(v));return*reinterpret_cast<uint32_t*>(&h);}return*reinterpret_cast<uint32_t*>(&v);}constexpr int RN=256;constexpr int THREADS=256;DEV void align_cta(const int*topk,int n_slots,int first,int n_experts,int n_local,int block,int max_blocks,int*__restrict__ sorted_ids,int*__restrict__ eblk,int*__restrict__ npad,int*__restrict__ local_ids,int*__restrict__ ctr,int*cnt,int*off,int*cur,int*ord){const int tid=threadIdx.x,lane=tid&31;if(tid<64)cnt[tid]=cur[tid]=0;if(ctr)for(int i=tid;i<=2*max_blocks+1024;i+=THREADS)ctr[i]=0;
  __syncthreads();
for(int i=tid;i<n_slots;i+=THREADS){int e=((__ldcg(topk+i)-first)% n_experts + n_experts)% n_experts;e=e<n_local?e:-1;local_ids[i]=e;if(e>=0)atomicAdd(&cnt[e],1);}
  __syncthreads();
if(tid<32){const int c=lane<n_local?cnt[lane]:-1;int rank=0,before=0;for(int e=0;e<n_local;e++){const int ce=cnt[e];const bool ahead=ce>c||(ce==c&&e<lane);rank+=ahead;before+=ahead?(ce+block-1)/block*block:0;}if(lane<n_local){off[lane]=before;ord[rank]=lane;}if(lane==0){int tot=0;for(int e=0;e<n_local;e++)tot+=(cnt[e]+block-1)/block*block;off[64]=tot;*npad=tot;}}
  __syncthreads();
const int total=off[64];for(int i=tid;i<max_blocks*block;i+=THREADS)sorted_ids[i]=n_slots;for(int b=tid;b<max_blocks;b+=THREADS){const int p=b*block;int lo=0,hi=n_local-1;while(lo<hi){const int mid=(lo+hi+1)>>1;if(off[ord[mid]]<=p)lo=mid;else hi=mid-1;}eblk[b]=p<total?ord[lo]:-1;}
  __syncthreads();
for(int i=tid;i<n_slots;i+=THREADS){const int e=local_ids[i];if(e>=0)sorted_ids[off[e]+atomicAdd(&cur[e],1)]=i;}}struct AlignArgs{const int* local_start;int n_experts,n_local,block,max_blocks;int*sorted_ids,*eblk,*npad,*local_ids,*ctr,*arrive;};DEV uint32_t okey(float f){const uint32_t u=__float_as_uint(f);return(u&0x80000000u)?~u:(u|0x80000000u);}template<int H>__global__ void __launch_bounds__(THREADS)route_norm_kernel(const float*__restrict__ g,int ldg,const float*__restrict__ bias,const float*__restrict__ nw,uint2*__restrict__ xn,int*__restrict__ topk_ids,float*__restrict__ topk_w,float mult,float reps,float route_scale,float neps,int x16,int trig,AlignArgs al){constexpr int V=H/(4*THREADS);constexpr int RW=THREADS/32-1;__shared__ float red[THREADS/32];__shared__ int s_cnt[64],s_off[65],s_cur[64],s_ord[64];__shared__ bool s_last;const int t=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;float4 w4[V];
#pragma unroll
for(int j=0;j<V;j++)w4[j]=__ldg(reinterpret_cast<const float4*>(nw)+tid+THREADS*j);float bv8[8];if(warp==RW){const float4 b0=__ldg(reinterpret_cast<const float4*>(bias)+2*lane);const float4 b1=__ldg(reinterpret_cast<const float4*>(bias)+2*lane+1);bv8[0]=b0.x;bv8[1]=b0.y;bv8[2]=b0.z;bv8[3]=b0.w;bv8[4]=b1.x;bv8[5]=b1.y;bv8[6]=b1.z;bv8[7]=b1.w;}
  griddep_wait();
if(trig==0)griddep_launch_dependents();const float*row=g+static_cast<size_t>(t)*ldg;float4 v[V];
#pragma unroll
for(int j=0;j<V;j++)v[j]=__ldcg(reinterpret_cast<const float4*>(row)+tid+THREADS*j);float lv[8];if(warp==RW){const float4*hp=reinterpret_cast<const float4*>(row+H)+2*lane;const float4*lp=reinterpret_cast<const float4*>(row+H+RN)+2*lane;const float4 h0=__ldcg(hp),h1=__ldcg(hp+1),l0=__ldcg(lp),l1=__ldcg(lp+1);lv[0]=h0.x+l0.x;lv[1]=h0.y+l0.y;lv[2]=h0.z+l0.z;lv[3]=h0.w+l0.w;lv[4]=h1.x+l1.x;lv[5]=h1.y+l1.y;lv[6]=h1.z+l1.z;lv[7]=h1.w+l1.w;}float ss=0.f;
#pragma unroll
for(int j=0;j<V;j++)ss+=v[j].x*v[j].x+v[j].y*v[j].y+v[j].z*v[j].z+v[j].w*v[j].w;
#pragma unroll
for(int o=16;o;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);if(lane==0)red[warp]=ss;
  __syncthreads();
float tot=lane<THREADS/32?red[lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)tot+=__shfl_xor_sync(0xffffffffu,tot,o);const float rs=rsqrtf(tot/H+neps);uint2*const out=xn+static_cast<size_t>(t)*(H/4);
#pragma unroll
for(int j=0;j<V;j++){const int i=tid+THREADS*j;uint2 o;o.x=pack16(v[j].x*rs*w4[j].x,v[j].y*rs*w4[j].y,x16);o.y=pack16(v[j].z*rs*w4[j].z,v[j].w*rs*w4[j].w,x16);out[i]=o;}if(warp==RW){float sc[8];uint32_t key[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
sc[j]=1.f/(1.f+__expf(-lv[j]*mult));key[j]=(okey(sc[j]+bv8[j])&0xffffff00u)|static_cast<uint32_t>(255-(lane*8+j));}int my_id=0;float my_sc=0.f,total=0.f;
#pragma unroll
for(int r=0;r<8;r++){uint32_t best=0;
#pragma unroll
for(int j=0;j<8;j++)best=max(best,key[j]);best=__reduce_max_sync(0xffffffffu,best);const int bi=255-static_cast<int>(best&0xffu);float s_sel=0.f;
#pragma unroll
for(int j=0;j<8;j++)if(bi==lane*8+j){key[j]=0;s_sel=sc[j];}s_sel=__shfl_sync(0xffffffffu,s_sel,bi>>3);total+=s_sel;if(lane==r){my_id=bi;my_sc=s_sel;}}if(lane<8){topk_ids[t*8+lane]=my_id;topk_w[t*8+lane]=my_sc/(total+reps)*route_scale;}}if(trig==1)griddep_launch_dependents();if(al.sorted_ids==nullptr)return;
__threadfence();
  __syncthreads();
if(tid==0)s_last=atomicAdd(al.arrive,1)==static_cast<int>(gridDim.x)-1;
  __syncthreads();
if(!s_last)return;
  __threadfence();
  if (tid == 0) *al.arrive = 0;  // (every CTA has arrived: reset for the next call)
 align_cta(topk_ids,static_cast<int>(gridDim.x)*8,__ldg(al.local_start),al.n_experts,al.n_local,al.block,al.max_blocks,al.sorted_ids,al.eblk,al.npad,al.local_ids,al.ctr,s_cnt,s_off,s_cur,s_ord);}
}  // namespace rt_glue
int64_t rt_route(int64_t g,int64_t ldg,int64_t bias,int64_t nw,int64_t xn,int64_t ids,int64_t w,int64_t T,int64_t H,double mult,double reps,double route_scale,double neps,int64_t x16,int64_t pdl,int64_t stream,int64_t local_start,int64_t n_experts,int64_t n_local,int64_t block,int64_t max_blocks,int64_t sorted_ids,int64_t eblk,int64_t npad,int64_t local_ids,int64_t ctr,int64_t arrive){if(H!=4096||ldg<H+2*rt_glue::RN||ldg%4)return 2;if(sorted_ids&&(n_local>32||!arrive||!local_start))return 3;rt_glue::AlignArgs al{reinterpret_cast<const int*>(local_start),static_cast<int>(n_experts),static_cast<int>(n_local),static_cast<int>(block),static_cast<int>(max_blocks),reinterpret_cast<int*>(sorted_ids),reinterpret_cast<int*>(eblk),reinterpret_cast<int*>(npad),reinterpret_cast<int*>(local_ids),reinterpret_cast<int*>(ctr),reinterpret_cast<int*>(arrive)};cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(static_cast<unsigned>(T));cfg.blockDim=dim3(rt_glue::THREADS);cfg.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=(pdl&1)?1:0;const cudaError_t err=cudaLaunchKernelEx(&cfg,rt_glue::route_norm_kernel<4096>,reinterpret_cast<const float*>(g),static_cast<int>(ldg),reinterpret_cast<const float*>(bias),reinterpret_cast<const float*>(nw),reinterpret_cast<uint2*>(xn),reinterpret_cast<int*>(ids),reinterpret_cast<float*>(w),static_cast<float>(mult),static_cast<float>(reps),static_cast<float>(route_scale),static_cast<float>(neps),static_cast<int>(x16),static_cast<int>(pdl>>1),al);return err==cudaSuccess?0:1000+static_cast<int64_t>(err);}
"""
@triton.jit
def _lattn_kernel(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,pt_ptr,seqlen_ptr,
 part_o_ptr,part_m_ptr,part_l_ptr,k_scale_ptr,v_scale_ptr,
 qk_factor,eps,sm_scale_log2,pt_stride,CH,n_splits,
 L:tl.constexpr,LP:tl.constexpr,G:tl.constexpr,HQ:tl.constexpr,
 HKV:tl.constexpr,D:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,
 ROPE:tl.constexpr,TQ:tl.constexpr,BLOCK_N:tl.constexpr,FP8_Q:tl.constexpr,
 TAIL:tl.constexpr=False,LAZY:tl.constexpr=False,EX2H:tl.constexpr=False,
 p2o_ptr=None,p2m_ptr=None,p2l_ptr=None,sem_ptr=None,out_ptr=None,GS=1,NG=1,
 FUSE:tl.constexpr=0,MR:tl.constexpr=16,BLOCK_S:tl.constexpr=1,
 TREE:tl.constexpr=False,PF:tl.constexpr=False,SEM_HALF:tl.constexpr=32768,
 PFL1:tl.constexpr=False,RC:tl.constexpr=16,PDL:tl.constexpr=0,
 DIAG:tl.constexpr=0,MS:tl.constexpr=1,PDLW:tl.constexpr=0,
 PFKV:tl.constexpr=0):
 b=tl.program_id(0)
 h=tl.program_id(1)
 s=tl.program_id(2)
 QR:tl.constexpr=TQ*G
 seq=tl.load(seqlen_ptr+b)
 if WINDOW>0:
  lo=tl.maximum(seq-WINDOW+1,0)
 else:
  lo=0
 start=lo+s*CH
 end=tl.minimum(start+CH,seq+L)
 k_scale=tl.load(k_scale_ptr)
 v_scale=tl.load(v_scale_ptr)
 if PDLW:
  if PFKV:
   pt_row0=pt_ptr+b*pt_stride
   for n0 in range(start,end,BLOCK_N):
    pp=n0+tl.arange(0,BLOCK_N)
    kv0=_rows(pt_row0,pp,pp<end,PAGE)* (HKV*D)+h*D
    _prefetch_l2(k_ptr+kv0)
    _prefetch_l2(v_ptr+kv0)
  gdc_wait()
 if PDL==1:
  gdc_launch_dependents()
 if PF:
  rp=tl.arange(0,MR)
  _prefetch_l2(qkv_ptr+ (b*L+rp//G)* ((2*HQ+2*HKV)*D)+ (HQ+2*HKV)*D
 + (h*G+rp%G)*D)
 if (start<seq+L)& (end>seq):
  _write_new(qkv_ptr,pos_ptr,loc_ptr,inv_freq_ptr,k_ptr,v_ptr,b,h,seq,start,end,
 k_scale,v_scale,eps,L,LP,HQ,HKV,D,ROPE)
  tl.debug_barrier()
 q=_queries(qkv_ptr,pos_ptr,inv_freq_ptr,b,h,qk_factor,eps,L,TQ,G,HQ,HKV,D,ROPE,FP8_Q)
 qk_scale=sm_scale_log2*k_scale
 if FP8_Q:
  qk_scale=qk_scale*qk_factor
 qpos=seq+tl.arange(0,QR)//G
 m_i=tl.full([QR],float("-inf"),tl.float32)
 l_i=tl.zeros([QR],tl.float32)
 acc=tl.zeros([QR,D],tl.float32)
 pt_row=pt_ptr+b*pt_stride
 col=h*D+tl.arange(0,D)[None,:]
 mid=start
 if TAIL:
  mid=start+tl.maximum(tl.minimum(end,seq)-start,0)//BLOCK_N*BLOCK_N
  for n0 in range(start,mid,BLOCK_N):
   m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,FP8_Q,BLOCK_N,False,LAZY,EX2H)
 for n0 in range(mid,end,BLOCK_N):
  m_i,l_i,acc=_kv_tile(k_ptr,v_ptr,pt_row,col,n0,end,q,qpos,m_i,l_i,acc,qk_scale,
 PAGE,HKV,D,WINDOW,FP8_Q,BLOCK_N,True,LAZY,EX2H)
 rr=tl.arange(0,QR)
 d=tl.arange(0,D)
 if FUSE==2:
  tok=b*L+rr//G
  head=h*G+rr%G
  gate=_load_gate(qkv_ptr,tok,head,rr//G<L,HQ,HKV,D)
  _gate_out(acc*v_scale,l_i,gate,out_ptr,tok,head,rr//G<L,eps,HQ,D)
 else:
  base= ((b*HKV+h)*n_splits+s)*QR
  if FUSE==1:
   keep=rr<MR
   tl.store(part_o_ptr+ (base+rr)[:,None]*D+d[None,:],acc*v_scale,mask=keep[:,None])
   tl.store(part_m_ptr+base+rr,m_i,mask=keep)
   tl.store(part_l_ptr+base+rr,l_i,mask=keep)
  else:
   tl.store(part_o_ptr+ (base+rr)[:,None]*D+d[None,:],acc*v_scale)
   tl.store(part_m_ptr+base+rr,m_i)
   tl.store(part_l_ptr+base+rr,l_i)
  if FUSE==1:
   _finish(part_o_ptr,part_m_ptr,part_l_ptr,p2o_ptr,p2m_ptr,p2l_ptr,sem_ptr,qkv_ptr,out_ptr,
 (b*HKV+h)*n_splits*QR,G,b*L,1,h*G,0,L,b*HKV+h,s,n_splits,QR,GS,NG,
 eps,HQ,HKV,D,G,MR,RC,BLOCK_S,TREE,SEM_HALF,PFL1,DIAG,MS)
  if PDL==2:
   gdc_launch_dependents()
def _lattention(qkv,data,tune=None,pdlw=0,pfkv=0):
 cfg=data["config"]
 if tune is None and _fa3_ok(cfg,qkv.device):
  return attention_fa3(qkv,data)
 if tune is None and _cuda_full(cfg,qkv.device):
  return attention_cuda(qkv,data)
 if tune is None and _bd_ok(cfg):
  return attention_bd(qkv,data)
 batch,length=cfg["batch"],cfg["q_len"]
 hq,hkv,d,page=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 group=hq//hkv
 tokens=batch*length
 dev=qkv.device
 k_cache=data["k_cache"].view(torch.uint8)
 v_cache=data["v_cache"].view(torch.uint8)
 theta=cfg["rope_theta"]
 window=cfg["window"]
 page_table=data["page_table"]
 knobs=tuple(tune or _config(window,batch,length))
 block_n,per_sm,warps,stages,fp8_q,_,tail,lazy,ex2h,fuse,gs,elems,regs,comb,pdl,ms,cw= \
 knobs+ (0,1,0,0,0,0,0,0,0,0,0,0,0)[len(knobs)-4:]
 tail=bool(tail)and not window
 span=window+length-1 if window else page_table.shape[1]*page
 n_splits,ch=_splits(batch*hkv,span,dev,block_n,per_sm)
 tq=max(triton.next_power_of_2(length),triton.cdiv(16,group))
 qr=tq*group
 mr=triton.next_power_of_2(length)*group
 mode,tree,ng,bs,rc=_merge_plan(fuse,gs,n_splits,batch*hkv,mr,d,warps,elems)
 out=torch.empty((tokens,hq*d),dtype=torch.bfloat16,device=dev)
 if mode==2:
  part_o=part_m=part_l=out
 else:
  part_o=torch.empty((batch,hkv,n_splits,qr,d),dtype=torch.float32,device=dev)
  part_m=torch.empty((batch,hkv,n_splits,qr),dtype=torch.float32,device=dev)
  part_l=torch.empty_like(part_m)
 pdlw=bool(pdlw)and not _INTERP
 _lattn_kernel[(batch,hkv,n_splits)](
 qkv,data["positions"],data["cache_loc"],_inv_freq(theta or 1.0,d,dev),k_cache,v_cache,
 page_table,data["seq_lens"],part_o,part_m,part_l,data["k_scale"],data["v_scale"],
 cfg["qk_scale_factor"],RMS_EPS,cfg["sm_scale"]*LOG2E,page_table.stride(0),ch,n_splits,
 L=length,LP=max(2,triton.next_power_of_2(length)),G=group,HQ=hq,HKV=hkv,D=d,PAGE=page,
 WINDOW=window,ROPE=bool(theta),TQ=tq,BLOCK_N=block_n,FP8_Q=bool(fp8_q),TAIL=tail,LAZY=bool(lazy),
 EX2H=bool(ex2h),MR=mr,**_fuse_args(mode,tree,ng,gs,bs,rc,batch*hkv,mr,d,out,dev,elems,ms),
 **_regs(regs),PDL=0 if mode or _INTERP else pdl,num_warps=warps,num_stages=stages,PDLW=pdlw,PFKV=bool(pfkv)and pdlw,
 **({"launch_pdl":True}if pdlw else {}))
 if not mode:
  _combine(part_o,part_m,part_l,qkv,out,n_splits,tokens,length,hq,hkv,d,qr,comb,pdl,cw)
 return out
def _lproject(x,w,n,state,cfg,pdl=0,pf=0):
 pass
def _patch(src,edits,name):
 for old,new in edits:
  if src.count(old)!=1:
   pass
   return None
  src=src.replace(old,new)
 return src
def _ltc_source(src):
 wait='  if (pdl & 1) asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n'
 trig='asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");'
 edits= [
 ("namespace okc_tc {","namespace okc_ltc {"),
 ("}  // namespace okc_tc","}  // namespace okc_ltc"),
 ("auto* kern = okc_tc::tc_kernel<","auto* kern = okc_ltc::tc_kernel<"),
 ("int cl, int flags, const __grid_constant__ CUtensorMap tmx) {",
 "int cl, int flags, const __grid_constant__ CUtensorMap tmx, int pdl) {"),
 ("        mbar_expect_tx(fb, SLOTB);\n#pragma unroll\n        for (int u = 0; u < KS; u++) {",
 "        if (s >= npre) mbar_expect_tx(fb, SLOTB);\n#pragma unroll\n        for (int u = 0; u < KS; u++) {"),
 ("        for (int gi = 0; gi < NGR; gi++) {\n"
 "          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gi) * (T >> 3) + st) * 12288;",
 "        for (int gi = 0; gi < (s >= npre ? NGR : 0); gi++) {\n"
 "          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gi) * (T >> 3) + st) * 12288;"),
 ("      for (int s = 0; s < n_stc; s++) {\n        const int slot = s % R;\n",
 "      // (layer) weights first: the first R stages' weight copies don't depend on the kernel before\n"
 "      const int npre = (pdl & 1) ? (n_stc < R ? n_stc : R) : 0;\n"
 "      for (int s = 0; s < npre; s++) {\n"
 "        const uint32_t fb = full_b + s * 8, sa = ring + s * SLOTB;\n"
 "        const int st = (s0 + s) * KS;\n"
 "        mbar_expect_tx(fb, SLOTB);\n"
 "        for (int gj = 0; gj < NGR; gj++) {\n"
 "          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gj) * (T >> 3) + st) * 12288;\n"
 "          if (hint) bulk_g2s_hint(sa + XBS + gj * WGS, src, WGS, fb, pol_w);\n"
 "          else bulk_g2s(sa + XBS + gj * WGS, src, WGS, fb);\n"
 "        }\n"
 "      }\n"
 "    "+wait+
 "      for (int s = 0; s < n_stc; s++) {\n        const int slot = s % R;\n"),
 ("    __syncwarp();\n    if (push) cluster_wait();\n    return;\n  }\n",
 "    "+trig+"  // (layer) every copy issued\n"
 "    __syncwarp();\n    if (push) cluster_wait();\n    return;\n  }\n"),
 ("  if constexpr (MODE == 6) {  // no epilogue",
 "  "+trig+"  // (layer) past the main loop\n  if constexpr (MODE == 6) {  // no epilogue"),
 ("int64_t tc_gemm(","int64_t layer_tc_gemm("),
 ("int64_t flags, int64_t tm) {","int64_t flags, int64_t tm, int64_t pdl) {"),
 ("  cudaLaunchAttribute attr[1];\n"
 "  attr[0].id = cudaLaunchAttributeClusterDimension;\n"
 "  attr[0].val.clusterDim.x = static_cast<unsigned>(split);\n"
 "  attr[0].val.clusterDim.y = 1;\n"
 "  attr[0].val.clusterDim.z = 1;\n"
 "  lc.attrs = attr;\n"
 "  lc.numAttrs = cl == 2 && split > 1 ? 1 : 0;\n",
 "  cudaLaunchAttribute attr[2];\n"
 "  int na = 0;\n"
 "  if (cl == 2 && split > 1) {\n"
 "    attr[na].id = cudaLaunchAttributeClusterDimension;\n"
 "    attr[na].val.clusterDim.x = static_cast<unsigned>(split);\n"
 "    attr[na].val.clusterDim.y = 1;\n"
 "    attr[na].val.clusterDim.z = 1;\n"
 "    na++;\n"
 "  }\n"
 "  if (pdl & 1) {\n"
 "    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
 "    attr[na].val.programmaticStreamSerializationAllowed = 1;\n"
 "    na++;\n"
 "  }\n"
 "  lc.attrs = attr;\n"
 "  lc.numAttrs = na;\n"),
 ("static_cast<int>(cl), static_cast<int>(flags), tmx);",
 "static_cast<int>(cl), static_cast<int>(flags), tmx, static_cast<int>(pdl));"),
 ]
 return _patch(src,edits,"stream_tc")
def _lmoe_ef_ext():
 pass
def _ltc(x,n,state,cfg,layer,pdl=0):
 m,k=x.shape
 nb,g,r,mb,split,cl,mode=cfg[:7]
 ks,flags,tm= (tuple(cfg[7:])+ (1,0,1)[len(cfg)-7:])[:3]
 packed=tc_packed(state,layer)
 x=x.contiguous()
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
 rb,scale=stream_rb_scale(packed["base"])
 rc=_layer_ext().layer_tc_gemm(
 x.data_ptr(),packed["blk"].data_ptr(),packed["exc_key"].data_ptr(),packed["exc_sb"].data_ptr(),
 packed["exc_val"].data_ptr(),packed["slots"],out.data_ptr(),state["c12_ws"].data_ptr(),
 state["c12_sem"].data_ptr(),state["tc_err"].data_ptr(),torch.cuda.current_stream().cuda_stream,m,k,n,
 nb,g,r,mb,split,rb,scale,cl,mode,ks,flags,tm,pdl)
 assert rc==0, f"layer_tc_gemm rc={rc} m={m} cfg={cfg}"
 return out
def _lgemm(x,layer,n,state,cfg,pdl=0):
 pass
PMOE_E=32
def _pmoe_ext():
 pass
class PmoeCuda:
 def __init__(self,grid):
  self.ext=_pmoe_ext()
  self.grid=grid
 @staticmethod
 def _st():
  return torch.cuda.current_stream().cuda_stream
 def route(self,m,topk,bn):
  pass
 def gather(self,m,x,bn):
  pass
 def gemm(self,m,mode,bn,kb):
  pass
 def combine(self,m,topk_w,out,add=None):
  pass
 def split(self,topk,thr,cold,hot):
  pass
class PMoE:
 def __init__(self,weights,t_max,ops,local=slice(0,PMOE_E)):
  pass
 def __call__(self,x,topk_ids,topk_w,add=None):
  pass
_MS_CFG= [
 (8, (1, (3,1,0,1,4,4,40|8<<8), (4,1,1,2,3,4|1<<17,2),True)),
 (16, (1, (3,1,0,1,4,4,40|8<<8), (4,1,1,2,3,4|1<<17,2),True)),
 (32, (1, (3,1,0,1,0,4,40|8<<8), (4,1,1,2,3,4|1<<17,4),True)),
 ]
def _ms_ext():
 return None
_ext_prod,_moe_config_prod=_ext,_moe_config
def _ext():
 e=_ext_prod()
 _ms_ext()
 return e
def _ms_rows(num_tokens):
 return 4<num_tokens<=32
def _moe_config(num_tokens):
 if _ms_rows(num_tokens):
  return next(c for bound,c in _MS_CFG if num_tokens<=bound)
 return _moe_config_prod(num_tokens)
def _gemm_cuda(act,w,scales,gs,sorted_ids,eblk,npad,out,state,row_div,gated,nt,stages,max_split,
 dual,spw,ctas_per_sm,warps=4,tail=0,pdl=False,early=False):
 pass
_LFA3_PDL=True
_LGEMM_PDL=True
BASE_OPTS=dict(o_stream=True,pdl=True,boundary=True,router=True,nws_pdl=True,bt=512,rcfg=0,
 o_cfg=None,attn=0,tma=0,tma_pf=0,early_moe=0,pmoe=1,o_pdl=1,pool_pdl=2,unp_pdl=5,
 pool_cfg=None,attn_full=True,rmax=8,side_align=0,fa3pdl=0,qtrig=8,moe_early=1,side_fused=0,
 tc=0,wgpdl=0,upf=0,upf_pol=1,upf_sleep=1000,upf_thr=64,moe_ef=0,attn_mid=0,nws_mid=0,
 wg128=None,o_mid=0,b2pdl=1,unp_cfg=None,pside=0,zside=0,rfirst=0,rpdl=0,rcfgx=None,nws2=0,zmin=0)
LAYER_OPTS=dict(BASE_OPTS,early_moe=1,o_cfg=(0,4,8,0,4,1,0),tma=1,tma_pf=0,nws_pdl=False,attn=3,
 attn_full=False,fa3pdl=1,tc=1,wgpdl=1,nws_mid=2)
LAYER_OPTS=dict(LAYER_OPTS,nws2=8,nws_pdl=2,pside=1,zside=2,zmin=256,rfirst=256,rpdl=1,
 rcfgx={256: (64,64,128,8,4,4)})
LAYER_OPTS=dict(LAYER_OPTS,ml=1)
SAFE_OPTS=dict(BASE_OPTS,o_cfg=(0,3,8,0,4,1,0),bt=512,pmoe=0)
PROD_OPTS=dict(BASE_OPTS,o_stream=False,pdl=False,boundary=False,router=False,nws_pdl=False,bt=1024,
 pmoe=0)
LAYER_OPTS=dict(LAYER_OPTS,b2pdl=3,unp_cfg={1: (0,2,8,0,1,2,2)})
LAYER_OPTS=dict(LAYER_OPTS,rfold=(256,),ralign=0,rtrig=0)
_LOPTS= [LAYER_OPTS]
PMOE_TOKENS= (256,)
PMOE_CFG= (64,4,4)
SWEEP=False
LSTREAM_CFG=dict(STREAM_CFG)
LSTREAM_CFG.update({("o",1): (0,3,8,0,4,1,0), ("o",8): (0,3,8,0,4,1,0),
 ("o",16): (0,4,8,0,4,1,0), ("o",32): (0,4,8,0,4,1,0)})
LSTREAM_EXTRA= {("o",1,"a"): (0,4,8,0,4,1,0), ("o",1,"b"): (0,4,4,0,2,1,0),
 ("pooler",1,"a"): (3,3,8,0,8,8,0), ("pooler",1,"b"): (3,2,4,0,4,8,2),
 ("pooler",1,"c"): (3,3,8,0,1,1,0)}
def _lstream_source(src):
 edits= [
 ("namespace okc_stream {","namespace okc_lstream {"),
 ("}  // namespace okc_stream","}  // namespace okc_lstream"),
 ("okc_stream::stream_kernel<","okc_lstream::stream_kernel<"),
 ("DEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }\n",
 "DEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }\n"
 "DEV void griddep_wait() { asm volatile(\"griddepcontrol.wait;\\n\" ::: \"memory\"); }\n"
 "DEV void griddep_launch_dependents() { asm volatile(\"griddepcontrol.launch_dependents;\\n\" ::: \"memory\"); }\n"),
 ("int slots, int cl, const __grid_constant__ CUtensorMap tmx) {",
 "int slots, int cl, const __grid_constant__ CUtensorMap tmx, int pdl) {"),
 ("  float* tile = reinterpret_cast<float*>(smem + xend) + warp * (NV * 32);\n",
 "  float* tile = reinterpret_cast<float*>(smem + xend) + warp * (NV * 32);\n"
 "  if ((pdl & 4) || !(pdl & 11)) griddep_launch_dependents();\n"),
 ("  int nxt = 0;  // this warp's next ring stage to issue\n",
 "  if (pdl & 1) {  // x comes from the kernel we were launched behind (the weights are in flight)\n"
 "    griddep_wait();\n"
 "    if (!(pdl & 4)) griddep_launch_dependents();\n"
 "  }\n"
 "  int nxt = 0;  // this warp's next ring stage to issue\n"),
 ("  // The K slices of this CTA's strips meet in shared memory (in slice order), in the tiles of the\n",
 "  if ((pdl & 8) && !(pdl & 4)) griddep_launch_dependents();  // (the main loop is done)\n"
 "  if (pdl & 2) {  // nothing global written before the kernel we were launched behind is done\n"
 "    griddep_wait();\n"
 "    if (!(pdl & 4)) griddep_launch_dependents();\n"
 "  }\n"
 "  // The K slices of this CTA's strips meet in shared memory (in slice order), in the tiles of the\n"),
 ("int64_t stream_gemm(","int64_t layer_stream_gemm("),
 ("int64_t rb, double scale, int64_t cl) {","int64_t rb, double scale, int64_t cl, int64_t pdl) {"),
 ("  cudaLaunchAttribute attr[1];\n"
 "  attr[0].id = cudaLaunchAttributeClusterDimension;\n"
 "  attr[0].val.clusterDim.x = static_cast<unsigned>(split);\n"
 "  attr[0].val.clusterDim.y = 1;\n"
 "  attr[0].val.clusterDim.z = 1;\n"
 "  lc.attrs = attr;\n"
 "  lc.numAttrs = cl && split > 1 ? 1 : 0;\n",
 "  cudaLaunchAttribute attr[2];\n"
 "  int na = 0;\n"
 "  if (cl && split > 1) {\n"
 "    attr[na].id = cudaLaunchAttributeClusterDimension;\n"
 "    attr[na].val.clusterDim.x = static_cast<unsigned>(split);\n"
 "    attr[na].val.clusterDim.y = 1;\n"
 "    attr[na].val.clusterDim.z = 1;\n"
 "    na++;\n"
 "  }\n"
 "  if (pdl & 3) {  // a programmatic dependent of the previous kernel in the stream\n"
 "    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
 "    attr[na].val.programmaticStreamSerializationAllowed = 1;\n"
 "    na++;\n"
 "  }\n"
 "  lc.attrs = attr;\n"
 "  lc.numAttrs = na;\n"),
 ("static_cast<int>(cl), tmx);","static_cast<int>(cl), tmx, static_cast<int>(pdl));"),
 ]
 for old,new in edits:
  if old not in src:
   pass
   return None
  src=src.replace(old,new)
 return src
def _lg_tc_source(src):
 src=_ltc_source(src)
 if src is None:
  return None
 edits= [
 ("        for (int gj = 0; gj < NGR; gj++) {\n"
 "          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gj) * (T >> 3) + st) * 12288;\n"
 "          if (hint) bulk_g2s_hint(sa + XBS + gj * WGS, src, WGS, fb, pol_w);\n"
 "          else bulk_g2s(sa + XBS + gj * WGS, src, WGS, fb);\n"
 "        }\n",
 "        if constexpr (HALF) {\n"
 "          for (int u = 0; u < KS; u++) {\n"
 "            const uint8_t* src = wq + (static_cast<size_t>(gc >> 1) * (T >> 3) + st + u) * 12288 + (gc & 1) * 6144;\n"
 "            if (hint) bulk_g2s_hint(sa + XBS + u * 6144, src, 6144, fb, pol_w);\n"
 "            else bulk_g2s(sa + XBS + u * 6144, src, 6144, fb);\n"
 "          }\n"
 "        } else {\n"
 "        for (int gj = 0; gj < NGR; gj++) {\n"
 "          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gj) * (T >> 3) + st) * 12288;\n"
 "          if (hint) bulk_g2s_hint(sa + XBS + gj * WGS, src, WGS, fb, pol_w);\n"
 "          else bulk_g2s(sa + XBS + gj * WGS, src, WGS, fb);\n"
 "        }\n"
 "        }\n"),
 ("          for (int u = 0; u < KS; u++) {\n"
 "            const uint8_t* src = wq + (static_cast<size_t>(gc >> 1) * (T >> 3) + st + u) * 12288 + (gc & 1) * 6144;\n"
 "            if (hint) bulk_g2s_hint(sa + XBS + u * 6144, src, 6144, fb, pol_w);\n"
 "            else bulk_g2s(sa + XBS + u * 6144, src, 6144, fb);\n"
 "          }\n"
 "          continue;\n",
 "          for (int u = 0; u < (s >= npre ? KS : 0); u++) {\n"
 "            const uint8_t* src = wq + (static_cast<size_t>(gc >> 1) * (T >> 3) + st + u) * 12288 + (gc & 1) * 6144;\n"
 "            if (hint) bulk_g2s_hint(sa + XBS + u * 6144, src, 6144, fb, pol_w);\n"
 "            else bulk_g2s(sa + XBS + u * 6144, src, 6144, fb);\n"
 "          }\n"
 "          continue;\n"),
 ]
 for old,new in edits:
  if src.count(old)!=1:
   pass
   return None
  src=src.replace(old,new)
 return src
_LAYER_EXT= []
_LTC_OK= [False]
def _layer_ext():
 if not _LAYER_EXT:
  import re
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  src=_lstream_source(_STREAM_CU)
  assert src is not None,"the production stream kernel changed shape: update _lstream_source"
  items=list(LSTREAM_CFG.items())+ [((k[0],k[1]),v)for k,v in LSTREAM_EXTRA.items()]
  need= {(c[0],1 if b<=8 else 2 if b<=16 else 4,1,c[1],c[2],c[3])for (k,b),c in items}
  cases="\n".join("  OKC_CASE(%d, %d, %d, %d, %d, %d)"%n for n in sorted(need))
  src=re.sub(r"  // OKC_CASES_BEGIN.*?  // OKC_CASES_END",
 "  // OKC_CASES_BEGIN\n"+cases+"\n  // OKC_CASES_END",src,flags=re.S)
  fns= ["layer_stream_gemm","layer_boundary","layer_router","layer_prenorm","layer_l2pace"]
  tc=_lg_tc_source(_STREAM_TC_CU)
  if tc is not None:
   tneed=sorted({c[:3]+ ((c[7]if len(c)>7 else 1),c[6], (c[9]if len(c)>9 else 1))
 for c in TC_CFG.values()})
   tcases="\n".join("  OKC_TC(%d, %d, %d, %d, %d, %d)"%t for t in tneed)
   tc=re.sub(r"  // OKC_TC_CASES_BEGIN.*?  // OKC_TC_CASES_END",
 "  // OKC_TC_CASES_BEGIN\n"+tcases+"\n  // OKC_TC_CASES_END",tc,flags=re.S)
   fns.append("layer_tc_gemm")
  _LTC_OK[0]=tc is not None
  allsrc=src+"\n"+_LGLUE_CU+ ("\n"+tc if tc else "")
  decl="\n".join(re.search(r"int64_t %s\([^)]*\)"%f,allsrc).group(0)+";" for f in fns)
  _LAYER_EXT.append(load_inline(name="lg_layer_v2",cpp_sources=decl,cuda_sources=allsrc,
 functions=fns,extra_cuda_cflags=["-O3","-std=c++20"]))
 return _LAYER_EXT[0]
def _lstream(x,wq,n,state,cfg,packed=None,pdl=0):
 m,k=x.shape
 fmt,d,warps,mb,ws,split,cl=cfg
 nt=1 if m<=8 else 2 if m<=16 else 4
 assert m<=32 and (n//16)%ws==0
 x=x.contiguous()
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
 if fmt%8 in (1,3,4):
  ek,ev,slots=packed["exc_key"].data_ptr(),packed["exc_val"].data_ptr(),packed["slots"]
  rb,scale=stream_rb_scale(packed["base"])
 else:
  ek=ev=slots=rb=0
  scale=1.0
 rc=_layer_ext().layer_stream_gemm(
 x.data_ptr(),wq.data_ptr(),ek,ev,slots,out.data_ptr(),state["c12_ws"].data_ptr(),
 state["c12_sem"].data_ptr(),torch.cuda.current_stream().cuda_stream,m,k,n,fmt,nt,1,d,warps,mb,
 ws,split,rb,scale,cl,pdl)
 assert rc==0, f"layer_stream_gemm rc={rc} m={m} cfg={cfg}"
 return out
def _lstream_cfg(layer,m,n):
 if m>32:
  return None
 key="unpooler_slice" if layer=="unpooler" and n<8192 else layer
 return LSTREAM_CFG.get((key,1 if m==1 else 8 if m<=8 else 16 if m<=16 else 32))
def _lstream_project(x,n,state,cfg,layer,pdl=0):
 if cfg[0]%8 in (1,3,4):
  packed=state[("c12_" if cfg[0]%8==1 else "c12n_")+layer]
  return _lstream(x,packed["blk"],n,state,cfg,packed,pdl)
 return _lstream(x,state["sbf_"+layer],n,state,cfg,None,pdl)
def _lstream_prepare(state):
 dev=state["router_hi"].device
 items=list(LSTREAM_CFG.items())+ [((k[0],k[1]),v)for k,v in LSTREAM_EXTRA.items()]
 for (key,b),cfg in items:
  layer="unpooler" if key=="unpooler_slice" else key
  if cfg[0]%8 in (1,3,4)and "c12_"+layer not in state:
   state["c12_"+layer]=repack_c12(state[layer])
  if cfg[0]%8 in (3,4)and "c12n_"+layer not in state:
   state["c12n_"+layer]=repack_c12n(state["c12_"+layer])
  if cfg[0]%8==0 and "sbf_"+layer not in state:
   state["sbf_"+layer]=repack_bf16_frag(state[layer])
 if "c12_ws" not in state:
  state["c12_ws"]=torch.empty(STREAM_WS_FLOATS,dtype=torch.float32,device=dev)
  state["c12_sem"]=torch.zeros(STREAM_SEM_COUNT,dtype=torch.int32,device=dev)
 for (key,b),cfg in items:
  layer="unpooler" if key=="unpooler_slice" else key
  n_full,k=state[layer].shape
  n=1024 if key=="unpooler_slice" else n_full
  _lstream_project(torch.zeros((b,k),dtype=torch.bfloat16,device=dev),n,state,cfg,layer)
USE_TUNABLE=True
def _ltune_cublas(state,device):
 tun=torch.cuda.tunable
 tun.set_filename("/tmp/okc_decode_tunableop.csv")
 tun.enable(True)
 tun.tuning_enable(True)
 tun.set_max_tuning_duration(200)
 tun.set_max_tuning_iterations(100)
 for layer in ("qkv_gate","o","pooler","unpooler"):
  k=state[layer].shape[1]
  for m in (128,256):
   x=torch.zeros((m,k),dtype=torch.bfloat16,device=device)
   for _ in range(2):
    _ldense(x,state,layer)
 torch.cuda.synchronize()
 tun.tuning_enable(False)
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 w=state[layer]
 n=n or w.shape[0]
 m=x.shape[0]
 if tc and 8<m<=32 and _LTC_OK[0]and n==w.shape[0]:
  tcc=TC_CFG.get((layer,16 if m<=16 else 32))
  if tcc:
   return _ltc(x,n,state,tcc,layer,1 if tpdl&1 and tc==1 else 0)
 sc= ((cfg if m<=8 else None)or _lstream_cfg(layer,m,n))if stream else None
 if sc:
  return _lstream_project(x,n,state,sc,layer,pdl)
 gemm=None
 if gemm and gemm[0]=="wg" and wpdl is not None and _LGEMM_PDL:
  return _lgemm(x,layer,n,state,gemm,wpdl)
 if gemm:
  return _gemm_run(x,layer,n,state,gemm)
 sk=_skinny_cfg(layer,m,n)
 if sk and sk[0]=="c12":
  sk=_SKINNY_CFG[layer][16]
 if sk and tpdl:
  return _lproject(x,w,n,state,sk,tpdl,pf)
 if sk:
  return _project(x,w,n,state,sk,layer)
 return _sgl_gemm(x,w if n==w.shape[0]else w[:n])
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 rows=stream.shape[0]
 stream=stream.contiguous()
 branch=branch.contiguous()
 out=torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
 new=torch.empty((rows,HIDDEN),dtype=torch.float32,device=stream.device)
 post_w,pre_w,alpha,beta,post_eps,pre_eps=state["lb"][mode]
 rc=_layer_ext().layer_boundary(branch.data_ptr(),branch.shape[1],stream.data_ptr(),new.data_ptr(),
 out.data_ptr(),post_w.data_ptr(),pre_w.data_ptr(),alpha.data_ptr(),
 beta.data_ptr(),post_eps,pre_eps,rows,mode,threads,pdl,
 torch.cuda.current_stream().cuda_stream,*_lzero_args(zero))
 assert rc==0, f"layer_boundary rc={rc}"
 return out,new
def _lrouter(x,state,cfg=0,pdl=0,local_start=None):
 rows=x.shape[0]
 x=x.contiguous()
 dev=x.device
 ids=torch.empty((rows,TOP_K),dtype=torch.int32,device=dev)
 w=torch.empty((rows,TOP_K),dtype=torch.float32,device=dev)
 align= (0,)*5+ (8,0)
 meta=None
 if local_start is not None:
  block=8*_moe_config(rows)[0]
  max_blocks=triton.cdiv(rows*TOP_K+LOCAL_EXPERTS* (block-1),block)
  sorted_ids=torch.empty(max_blocks*block,dtype=torch.int32,device=dev)
  eblk=torch.empty(max_blocks,dtype=torch.int32,device=dev)
  npad=torch.empty(1,dtype=torch.int32,device=dev)
  local_ids=torch.empty((rows,TOP_K),dtype=torch.int32,device=dev)
  meta= ((sorted_ids,eblk,npad),local_ids)
  align= (local_start.data_ptr(),sorted_ids.data_ptr(),eblk.data_ptr(),npad.data_ptr(),
 local_ids.data_ptr(),block,max_blocks)
 rc=_layer_ext().layer_router(x.data_ptr(),state["rt_wpk"].data_ptr(),state["rt_bias"].data_ptr(),
 state["rt_logits"].data_ptr(),state["rt_cnt"].data_ptr(),ids.data_ptr(),
 w.data_ptr(),rows,0.1767766952966369,1e-15,1.0,cfg,pdl,*align,
 torch.cuda.current_stream().cuda_stream)
 assert rc==0, f"layer_router rc={rc}"
 return ids,w,meta
def _lmoe(x,topk_ids,topk_weights,state,local_start=None,pre_norm=None,nws_pdl=False,aligned=None,
 early=True,prenorm_pdl=1,ef=False,nws2=0):
 pass
def _lrcfg(opts,tokens):
 pass
def _lzero_args(zero):
 z= [(t.data_ptr(),t.numel()*t.element_size()//4)for t in zero]+ [(0,0)]* (3-len(zero))
 return [v for pair in z[:3]for v in pair]
def _lgrouter(x,state,out,pdl=False,cfg=None):
 pass
def _lg_pmoe_ext():
 pass
def _lg_pmoe_route(m,topk,bn):
 pass
ML_CFG= {128: (3,3,4,132),256: (3,3,4,132)}
def _ml_ext():
 return None
def _ml_moe(x,topk_ids,topk_weights,state,local_start,nws_pdl=0,nws2=0):
 pass
_RT_EXT= []
def _rt_ext():
 if not _RT_EXT:
  from torch.utils.cpp_extension import load_inline
  decl= ("int64_t rt_route(int64_t g, int64_t ldg, int64_t bias, int64_t nw, int64_t xn, int64_t ids, int64_t w, "
 "int64_t T, int64_t H, double mult, double reps, double route_scale, double neps, int64_t x16, "
 "int64_t pdl, int64_t stream, int64_t local_start, int64_t n_experts, int64_t n_local, int64_t block, "
 "int64_t max_blocks, int64_t sorted_ids, int64_t eblk, int64_t npad, int64_t local_ids, int64_t ctr, "
 "int64_t arrive);")
  _RT_EXT.append(load_inline(name="rt_glue_v3",cpp_sources=decl,cuda_sources=_RT_GLUE_CU,
 functions=["rt_route"],extra_cuda_cflags=["-O3","-std=c++20"]))
 return _RT_EXT[0]
def _rt_align_bufs(t,dev):
 n_slots=t*TOP_K
 block=8*ML_CFG[t][0]
 max_blocks= (n_slots+LOCAL_EXPERTS* (block-1)+block-1)//block
 bufs= (torch.empty(max_blocks*block,dtype=torch.int32,device=dev),
 torch.empty(max_blocks,dtype=torch.int32,device=dev),torch.empty(1,dtype=torch.int32,device=dev),
 torch.empty((t,TOP_K),dtype=torch.int32,device=dev),
 torch.empty(2*max_blocks+1025,dtype=torch.int32,device=dev))
 return bufs,block,max_blocks
def _rt_pool_route(x,state,pdl=1,x16=1,local_start=None):
 t=x.shape[0]
 g=torch.mm(x,state["rt_wcat"].t(),out_dtype=torch.float32)
 dev=x.device
 ids=torch.empty((t,TOP_K),dtype=torch.int32,device=dev)
 w=torch.empty((t,TOP_K),dtype=torch.float32,device=dev)
 xn=torch.empty((t,D_EXPERT),dtype=torch.float16 if x16 else torch.bfloat16,device=dev)
 al,aa=None, (0,)*11
 if local_start is not None:
  al=_rt_align_bufs(t,dev)
  aa= (local_start.data_ptr(),N_EXPERTS,LOCAL_EXPERTS,al[1],al[2],*(b.data_ptr()for b in al[0]),
 state["rt_arrive"].data_ptr())
 rc=_rt_ext().rt_route(g.data_ptr(),g.stride(0),state["rt_bias"].data_ptr(),state["pre_norm_w"].data_ptr(),
 xn.data_ptr(),ids.data_ptr(),w.data_ptr(),t,D_EXPERT,0.1767766952966369,1e-15,1.0,
 RMS_EPS,x16,pdl,torch.cuda.current_stream().cuda_stream,*aa)
 assert rc==0, f"rt_route rc={rc}"
 return ids,w,xn,al
def _rt_ml_moe(xn,topk_ids,topk_weights,state,local_start,nws_pdl=0,nws2=0,al=None):
 pass
def _rt_setup(state):
 state["rt_ok"]=False
 state["rt_arrive"]=torch.zeros(1,dtype=torch.int32,device=state["pooler"].device)
 state["rt_wcat"]=torch.cat([state["pooler"],state["router_hi"],state["router_lo"]]).contiguous()
 dev=state["rt_wcat"].device
 gen=torch.Generator(device=dev).manual_seed(79)
 for t in (128,256):
  x=torch.randn((t,HIDDEN),generator=gen,device=dev).to(torch.bfloat16)
  _rt_pool_route(x,state,0,0)
  ls=torch.tensor([96],dtype=torch.int32,device=dev)
  for _ in range(2):
   _rt_pool_route(x,state,0,1,ls)
 torch.cuda.synchronize()
 state["rt_ok"]=True
def _lpmoe(x,topk_ids,topk_weights,state,local_start,routed=False):
 pass
def _ml_setup(state):
 state["ml_ok"]=True
def _pmoe_setup(state,weights):
 pass
def _sgl_gemm(x,w):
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
 gate=MuseSpark1xNormPreservingResidualConnection(HIDDEN,temperature=0.3)
 gate.gate=_param(w)
 gate.precompute_coefficients()
 return gate
def _lupf_table(state,tokens,opts):
 frac=opts["upf"]
 if not frac:
  return None
 if 8<tokens<=32 and opts["tc"]and _LTC_OK[0]and TC_CFG.get(("unpooler",16 if tokens<=16 else 32)):
  key= ("upf_tc",frac)
  if key not in state:
   blk=tc_packed(state,"unpooler")["blk"]
   groups,stages=blk.shape[0],blk.shape[1]
   sb=blk.numel()// (groups*stages)
   n_st=max(1,stages*frac//8)
   offs= (torch.arange(groups,dtype=torch.int64)[:,None]*stages
 +torch.arange(n_st,dtype=torch.int64)[None,:]).reshape(-1)*sb
   state[key]= (offs.to(blk.device)+blk.data_ptr(),sb)
  return state[key]
 if tokens==128 and _GEMM_SEL.get(("unpooler",128))== ("cublas","tc")and "wt_unpooler" in state:
  key= ("upf_wt",frac)
  if key not in state:
   wt=state["wt_unpooler"]
   nbytes=wt.numel()*wt.element_size()*frac//8
   cb=16384
   state[key]= (torch.arange(nbytes//cb,dtype=torch.int64,device=wt.device)*cb+wt.data_ptr(),cb)
  return state[key]
 return None
def _boundary_params(fused):
 fused._ensure_cached_weights(torch.bfloat16)
 pre_w=fused._cc_pre_weight
 post_w=fused._cc_post_weight if fused._post_norm.has_weight else pre_w
 return (post_w.contiguous(),pre_w.contiguous(),fused._cc_alpha.contiguous(),fused._cc_beta.contiguous(),
 float(fused._post_norm.eps),float(fused._pre_norm.eps))
def _prebuild():
 import concurrent.futures as cf
 jobs= [_ext,_ms_ext,lambda:_gemm_ext(True),_layer_ext,_ml_ext,_rt_ext,_rp_ext,
 _pj_ext,  # (pj: vjeux's sk2 projections at 9..32 tokens, Apache-2.0, see the pj block at the end)
 _np_ext,  # (np: Nathen Fernandes's small-m projections with PDL, MIT, see the np block at the end)
 _p3_ext,_p3_sk2_ext,
 _cl_ext,
 _n2_ext,  # (n2: Nathen Fernandes's 128 / 256-token projections with PDL, MIT, see the n2 block)
 lambda:qk_ext(sorted(set(QK_CFG.values()))),
 lambda:qg_ext(sorted({(r,th, {"o":1024,"unpooler":D_EXPERT}.get(l,HIDDEN))
 for l, (r,th,_)in QG_CFG.items()}))]
 if USE_FA3:
  jobs.append(_fa3_ext)
 if USE_FA3D:
  jobs.append(_fa3d_ext)
 if VA_ROUTE:  # va: vjeux's fused attention (Apache-2.0, see the va block at the end; rewrite/va_*)
  jobs+= [lambda e=e:_va_ext(e)for e in sorted({_va_extra(s)for s in VA_ROUTE})]
 t=time.time()
 with cf.ThreadPoolExecutor(max_workers=len(jobs))as ex:
  errs= [f.exception()for f in [ex.submit(j)for j in jobs]]
 bad= [repr(e)[:120]for e in errs if e is not None]
 pass
def prepare(weights):
 _prebuild()
 t_prep=time.time()
 device=weights["qkv_gate"].device
 router=weights["router"].contiguous()
 hi=router.to(torch.bfloat16)
 lo= (router-hi.float()).to(torch.bfloat16)
 pre_ffn=_norm(MuseSpark1xRMSNorm,weights["pre_ffn_norm"],HIDDEN,RMS_EPS)
 next_pre_attn=_norm(MuseSpark1xRMSNorm,weights["next_pre_attn_norm"],HIDDEN,RMS_EPS)
 post_attn=_norm(MuseSpark1xRMSNorm,None,HIDDEN,POST_NORM_EPS,is_post_norm=True,
 post_norm_gain_center_type="one",residual_id=1)
 post_ffn=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_ffn_norm"],HIDDEN,POST_NORM_EPS,
 is_post_norm=True,post_norm_gain_center_type="one",residual_id=2)
 post_expert=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_expert_norm"],D_EXPERT,POST_NORM_EPS,
 is_post_norm=True,post_norm_gain_center_type="one",residual_id=2)
 state= {name:weights[name].contiguous()for name in ("qkv_gate","o","pooler","unpooler")}
 state.update({
 "router_hi":hi.contiguous(),
 "router_lo":lo.contiguous(),
 "ws":torch.empty(WS_FLOATS,dtype=torch.float32,device=device),
 "sem":torch.zeros(SEM_COUNT,dtype=torch.int32,device=device),
 "routing":FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(),route_scale=1.0,
 router_output_multiplier=0.1767766952966369,
 router_score_division_eps=1e-15),
 "attn_boundary":FusedPostNormResidualPreNorm(post_attn,_residual(weights["attn_residual_gate"]),pre_ffn),
 "ffn_boundary":FusedPostNormResidualPreNorm(post_ffn,_residual(weights["ffn_residual_gate"]),next_pre_attn),
 "pre_expert_norm":_norm(MuseSpark1xRMSNorm,weights["pre_expert_norm"],D_EXPERT,RMS_EPS),
 "norm_w":post_expert._get_effective_weight().detach().to(torch.bfloat16),
 "side_stream":torch.cuda.Stream(device),
 "_modules": (pre_ffn,next_pre_attn,post_attn,post_ffn,post_expert),
 "w13":repack_codes(weights["w13"].contiguous()),
 "w13_sf":repack_scales(weights["w13_sf"].contiguous().view(torch.uint8)),
 "w13_gs":weights["w13_gs"].float().contiguous(),
 "w2":repack_codes(weights["w2"].contiguous()),
 "w2_sf":repack_scales(weights["w2_sf"].contiguous().view(torch.uint8)),
 "w2_gs":weights["w2_gs"].float().contiguous(),
 "inter_size":weights["w2"].shape[2]*2,
 "pre_norm_w": (1.0+weights["pre_expert_norm"].float()).contiguous(),
 "moe_work":torch.empty(MOE_WORK_FLOATS,dtype=torch.float32,device=device),
 "moe_sem":torch.zeros(MOE_SEM_COUNT,dtype=torch.int32,device=device),
 })
 state["lb"]= {0:_boundary_params(state["attn_boundary"]),1:_boundary_params(state["ffn_boundary"])}
 state["rt_wpk"]=torch.stack([repack_bf16_frag(hi),repack_bf16_frag(lo)],dim=2).contiguous()
 state["rt_bias"]=weights["router_bias"].float().contiguous()
 state["rt_logits"]=torch.zeros((32,ROUTER_N),dtype=torch.float32,device=device)
 state["rt_cnt"]=torch.zeros(1,dtype=torch.int32,device=device)
 state["lg_rlog"]=torch.zeros((256,ROUTER_N),dtype=torch.float32,device=device)
 t=time.time()
 _ext()
 _gemm_state(state,device,prod=True)
 _layer_ext()
 _lstream_prepare(state)
 state["pf_stream"]=torch.cuda.Stream(device)
 if _LTC_OK[0]:
  for (layer,b),c in TC_CFG.items():
   _ltc(torch.zeros((b,state[layer].shape[1]),dtype=torch.bfloat16,device=device),state[layer].shape[0],
 state,c,layer)
 if LAYER_OPTS["moe_ef"]:
  _lmoe_ef_ext()
 for ov in [LAYER_OPTS["wg128"]]+ (list(WG128_SWEEP)if SWEEP else []):
  for layer,c in (ov or {}).items():
   _wblk(state,layer,c[2]if c[1]else 128)
 pass
 if PMOE_TOKENS:
  if not (LAYER_OPTS.get("ml")and set(PMOE_TOKENS)<=set(ML_CFG)):
   _pmoe_setup(state,weights)
   if state.get("pmoe")is not None:
    _lg_pmoe_ext()
  else:
   state["pmoe"]=None
  _ml_setup(state)
  _rt_setup(state)
 if USE_CUDA_FULL:
  _attn_ext()
 if USE_FA3:
  _fa3_ext()
  _fa3_cnt(device)
 if USE_FA3D:
  _fa3d_ext()
 if USE_TUNABLE:
  _ltune_cublas(state,device)
 torch.cuda.synchronize()
 if SWEEP:
  _lsweep(state,t_prep)
 pass
 return state
_QK_CU=r"""// qk: skinny GEMM out[m, N] = x[m, K] @ W[N, K].T for m <= 32 with lossless 12-bit c12n weights and
//   qk.cu arrived right after ISSUING the 6-22 shared loads (the SASS SYNCS.ARRIVE waits on no scoreboard: every
//        every loaded register has been consumed, so every load has retired, whatever the hardware ordering).
//     2: no fence; the arrive predicated on an XOR of every loaded register (pure retirement, diagnostic).
// - Decode: c12n (decode_c12n: 7 SASS a k-step) straight into the mma.m16n8k16 A fragment (weights =
//   A, 16 rows; x = B, 8 tokens a tile). A warp loads its chunk's words AND every x fragment first, hands the
#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#define QKDEV __device__ __forceinline__
namespace okc_qk{
QKDEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
QKDEV uint32_t comp(const uint4&v,int i){return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}QKDEV float ld_cg_bf16(const __nv_bfloat16*p){unsigned short v;asm volatile("ld.global.u16 %0, [%1];\n":"=h"(v):"l"(p):"memory");return __uint_as_float(static_cast<uint32_t>(v)<<16);}QKDEV void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
QKDEV void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
QKDEV void mbar_init(uint32_t bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(bar),"r"(count):"memory");}QKDEV void mbar_init_fence(){asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}QKDEV void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(bar),"r"(bytes):"memory");}QKDEV void mbar_arrive(uint32_t bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(bar):"memory");}QKDEV void fence_proxy_async_smem(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}
#ifndef QR_RELEASE
#define QR_RELEASE 0
#endif
static_assert(QR_RELEASE==0||QR_RELEASE==1||QR_RELEASE==2||QR_RELEASE==9,"QR_RELEASE: 0, 1, 2 or 9");
// team is slot % TM == s % TM (R is a multiple of TM by construction), so every slot has ONE team, which visits
template<int TM,int RPT>struct QrRing{static_assert(TM>=1&&RPT>=1,"at least one team and one slot a team");static constexpr int R=TM*RPT;static QKDEV int slot(int s){return s%R;}static QKDEV uint32_t use(int s){return static_cast<uint32_t>(s/R);}};constexpr long long TIMEOUT=400000000LL;QKDEV bool mbar_try_wait(uint32_t bar,uint32_t parity){uint32_t ok;asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}QKDEV void mbar_wait(uint32_t bar,uint32_t parity,bool&dead,int*err,int code){if(dead||mbar_try_wait(bar,parity))return;const long long t0=clock64();while(!mbar_try_wait(bar,parity)){if(clock64()-t0>TIMEOUT){dead=true;atomicExch(err,code);
      return;
}}}QKDEV void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}QKDEV void tma_load_3d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,int c2){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"::"r"(dst),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(c1),"r"(c2),"r"(bar):"memory");}QKDEV void tma_prefetch_desc(const CUtensorMap*map){asm volatile("prefetch.tensormap [%0];\n"::"l"(reinterpret_cast<uint64_t>(map)):"memory");}QKDEV void cluster_sync_all(){asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n":::"memory");}QKDEV uint32_t cluster_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;\n":"=r"(r));return r;}QKDEV float ld_dsmem(uint32_t addr,uint32_t rank){uint32_t ra;float v;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(ra):"r"(addr),"r"(rank));asm volatile("ld.shared::cluster.f32 %0, [%1];\n":"=f"(v):"r"(ra):"memory");return v;}QKDEV void named_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n"::"r"(id),"r"(n):"memory");}QKDEV void named_bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}QKDEV void ldsm_x4(uint32_t addr,uint32_t*d){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]):"r"(addr));}QKDEV void ldsm_x2(uint32_t addr,uint32_t*d){asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n":"=r"(d[0]),"=r"(d[1]):"r"(addr));}QKDEV void mma16816(float*c,const uint32_t*a,const uint32_t*b){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}QKDEV void decode_c12n(uint32_t l0,uint32_t l1,uint32_t q,uint32_t rb,uint32_t*a){const uint32_t ha=(q&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(q,q,4)&0x87878787u)|rb;a[0]=__byte_perm(l0,ha,0x5140);a[1]=__byte_perm(l0,hb,0x5342);a[2]=__byte_perm(l1,ha,0x7160);a[3]=__byte_perm(l1,hb,0x7362);}template<int NB,int SPC,int KC,int TM,int RPT,int MB,int CL>__global__ void __launch_bounds__(TM*KC*32+64,MB)qk_kernel(const uint8_t*__restrict__ wq,
          const __nv_bfloat16* __restrict__ x,   // [m, K] (the escape warp reads it directly)
const int*__restrict__ exc_key,const float2*__restrict__ exc_val,
          __nv_bfloat16* __restrict__ out,       // [m, N]
int*__restrict__ err,int m,int K,int N,int nrb,int slots,uint32_t rb,float scale,int pdl,const __grid_constant__ CUtensorMap tmx){using Ring=QrRing<TM,RPT>;constexpr int R=Ring::R;constexpr int NT=NB/8,NV=NT*4,NCW=TM*KC;constexpr int NACC=SPC*NT<=8&&SPC<=2?2:1;constexpr int XC=NB*256,XS=KC*XC,WS=KC*SPC*3072,SLOT=XS+WS;static_assert(SLOT%1024==0&&XC%1024==0,"slots and x chunks 1024-aligned (128B swizzle)");static_assert(R%TM==0,"(QrRing: R = TM x RPT)");static_assert((NCW+(CL>1))*SPC*NV*32*4<=R*SLOT,"the reduction fits in the ring");extern __shared__ __align__(1024)uint8_t smem_raw[];const uint32_t sraw=smem_addr(smem_raw);const uint32_t pad=(1024u-(sraw&1023u))&1023u,sb=sraw+pad;uint8_t*smem=smem_raw+pad;const uint32_t full_b=sb+R*SLOT,empty_b=full_b+R*8;float*corr=reinterpret_cast<float*>(smem+R*SLOT+16*R);const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int cta=blockIdx.x/CL,rank=CL>1?static_cast<int>(blockIdx.x%CL):0,nall=K/(128*KC);const int s_lo=rank*nall/CL,nst=(rank+1)*nall/CL-s_lo;bool dead=false;if(pdl&4)griddep_trigger();
  if (tid == 0) {
for(int i=0;i<R;i++){mbar_init(full_b+i*8,1);mbar_init(empty_b+i*8,KC);}mbar_init_fence();}if(warp==NCW&&lane==0)tma_prefetch_desc(&tmx);
  __syncthreads();
if(warp==NCW){if(lane==0){const size_t wstride=static_cast<size_t>(nrb)*WS;const uint8_t*wb=wq+static_cast<size_t>(cta)*WS+s_lo*wstride;const int npre=(pdl&1)?(nst<R?nst:R):0;
      for (int s = 0; s < npre; s++) {  // weights first: they don't depend on the kernel before (npre <= R: first uses)
mbar_expect_tx(full_b+Ring::slot(s)*8,SLOT);bulk_g2s(sb+Ring::slot(s)*SLOT+XS,wb+s*wstride,WS,full_b+Ring::slot(s)*8);}
      if (pdl & 1) griddep_wait();
for(int s=0;s<nst;s++){const int slot=Ring::slot(s);const uint32_t fb=full_b+slot*8,sa=sb+slot*SLOT;if(s>=R)mbar_wait(empty_b+slot*8,(Ring::use(s)-1)&1,dead,err,1);if(s>=npre){mbar_expect_tx(fb,SLOT);bulk_g2s(sa+XS,wb+s*wstride,WS,fb);}tma_load_3d(sa,&tmx,fb,0,0,(s_lo+s)*2*KC);}}
    __syncwarp();
if(!(pdl&4))griddep_trigger();
    if constexpr (CL > 1) {  // (the cluster barriers of the epilogue count every thread)
cluster_sync_all();cluster_sync_all();}
    return;
}if(warp==NCW+1){for(int i=lane;i<SPC*16*NB;i+=32)corr[i]=0.f;
    __syncwarp();
    if (pdl & 1) griddep_wait();
const int klo=s_lo*KC*128,khi=(s_lo+nst)*KC*128,ne=32*slots;float*contrib=corr+SPC*16*NB;int*rowk=reinterpret_cast<int*>(contrib+32*NB);for(int q=0;q<SPC*slots;q++){const int j=q/slots;const size_t e=static_cast<size_t>(cta*SPC+j)*ne+(q%slots)*32+lane;const int key=__ldg(exc_key+e);const int k=key&0xffff;const bool ok=key>=0&&k>=klo&&k<khi;if(!__any_sync(0xffffffffu,ok))continue;const float2 ev=ok?__ldg(exc_val+e):make_float2(0.f,0.f);float xv[NB];
#pragma unroll
for(int t=0;t<NB;t++)xv[t]=ok&&t<m?ld_cg_bf16(x+static_cast<size_t>(t)*K+k):0.f;
#pragma unroll
for(int t=0;t<NB;t++)contrib[lane*NB+t]=fmaf(xv[t],ev.x,-xv[t]*ev.y);rowk[lane]=ok?j*16+(key>>16):-1;
      __syncwarp();
if(lane<m){for(int i=0;i<32;i++){const int r=rowk[i];if(r>=0)corr[r*NB+lane]+=contrib[i*NB+lane];}}
      __syncwarp();
}
    __syncwarp();
if(!(pdl&4))griddep_trigger();named_bar_arrive(2,(NCW+1)*32);if constexpr(CL>1){cluster_sync_all();cluster_sync_all();}
    return;
}const int tm=warp/KC,u=warp%KC;const int xt=((lane>>4)<<3)+(lane&7),xh=(lane>>3)&1;uint32_t xq[4];
#pragma unroll
for(int q=0;q<4;q++)xq[q]=xt*128+(((2*q+xh)^(lane&7))<<4);float acc[NACC][SPC][NV];
#pragma unroll
for(int h=0;h<NACC;h++)
#pragma unroll
for(int j=0;j<SPC;j++)
#pragma unroll
for(int v=0;v<NV;v++)acc[h][j][v]=0.f;for(int s=tm;s<nst;s+=TM){const int slot=Ring::slot(s);mbar_wait(full_b+slot*8,Ring::use(s)&1,dead,err,2);const uint32_t xa0=sb+slot*SLOT+u*XC;const uint8_t*pw=smem+slot*SLOT+XS+u*(SPC*3072)+lane*16;uint4 wv[SPC][6];
#pragma unroll
for(int j=0;j<SPC;j++)
#pragma unroll
for(int i=0;i<6;i++)wv[j][i]=*reinterpret_cast<const uint4*>(pw+j*3072+i*512);
    // every x fragment of the chunk too (like the weights): the slot is then in registers and goes back to the
uint32_t bx[8][NT][2];
#pragma unroll
for(int kk=0;kk<8;kk++){const uint32_t xa=xa0+(kk>>2)*(NB*128)+xq[kk&3];if constexpr(NT==1){ldsm_x2(xa,bx[kk][0]);
      } else {
#pragma unroll
for(int i=0;i<NT/2;i++){uint32_t r[4];ldsm_x4(xa+i*16*128,r);bx[kk][2*i][0]=r[0];bx[kk][2*i][1]=r[1];bx[kk][2*i+1][0]=r[2];bx[kk][2*i+1][1]=r[3];}}}
#if QR_RELEASE==0
fence_proxy_async_smem();
    __syncwarp();
if(lane==0)mbar_arrive(empty_b+slot*8);
#elif QR_RELEASE==2
#elif QR_RELEASE==9
#endif
auto ksteps=[&](auto patch_tag){
#pragma unroll
for(int kk=0;kk<8;kk++){
#pragma unroll
for(int j=0;j<SPC;j++){uint32_t a[4];const uint4&l=wv[j][kk>>1];decode_c12n((kk&1)?l.z:l.x,(kk&1)?l.w:l.y,comp(wv[j][4+(kk>>2)],kk&3),rb,a);
#pragma unroll
for(int jt=0;jt<NT;jt++)mma16816(&acc[(kk&1)%NACC][j][jt*4],a,bx[kk][jt]);}}};if(!(pdl&16))ksteps(std::false_type{});
}
  if (!(pdl & 4)) griddep_trigger();  // (the main loop is done)
  // K partials of every warp meet in the (now idle) ring; fixed order.
  named_bar_sync(1, NCW * 32);  // every consumer is past its last slot (so every copy has landed)
float*red=reinterpret_cast<float*>(smem);
#pragma unroll
for(int j=0;j<SPC;j++)
#pragma unroll
for(int v=0;v<NV;v++)red[((warp*SPC+j)*NV+v)*32+lane]=NACC==2?acc[0][j][v]+acc[NACC-1][j][v]:acc[0][j][v];named_bar_sync(1,NCW*32);named_bar_sync(2,(NCW+1)*32);
  if constexpr (CL == 1) {
for(int e=tid;e<SPC*NV*32;e+=NCW*32){const int j=e/(NV*32),v=(e>>5)%NV,l=e&31;const int token=(v>>2)*8+(l&3)*2+(v&1);if(token>=m)continue;
      float sum = 0.f;
#pragma unroll
for(int p=0;p<NCW;p++)sum+=red[((p*SPC+j)*NV+v)*32+l];const int rs=(l>>2)+((v&2)?8:0);out[static_cast<size_t>(token)*N+(cta*SPC+j)*16+rs]=__float2bfloat16(sum*scale+corr[(j*16+rs)*NB+token]);}
  } else {  // this CTA's sums to `part`; then rank r finishes outputs e = r, r + CL, ... from every rank's part
constexpr int NE=SPC*NV*32;float*part=red+NCW*NE;for(int e=tid;e<NE;e+=NCW*32){
      float sum = 0.f;
#pragma unroll
for(int p=0;p<NCW;p++)sum+=red[p*NE+e];const int j=e/(NV*32),v=(e>>5)%NV,l=e&31;const int token=(v>>2)*8+(l&3)*2+(v&1),rs=(l>>2)+((v&2)?8:0);part[e]=sum*scale+corr[(j*16+rs)*NB+token];}
    cluster_sync_all();  // every rank's part is written
const uint32_t pa=smem_addr(part);for(int e=rank+CL*tid;e<NE;e+=CL*NCW*32){const int j=e/(NV*32),v=(e>>5)%NV,l=e&31;const int token=(v>>2)*8+(l&3)*2+(v&1);if(token>=m)continue;
      float sum = 0.f;
#pragma unroll
for(int q=0;q<CL;q++)sum+=ld_dsmem(pa+4*e,q);const int row=(cta*SPC+j)*16+(l>>2)+((v&2)?8:0);out[static_cast<size_t>(token)*N+row]=__float2bfloat16(sum);}cluster_sync_all();}}
}  // namespace okc_qk
static PFN_cuTensorMapEncodeTiled_v12000 okc_qk_encode_fn(){static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;if(!fn){void*p=nullptr;cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION>=12050
const cudaError_t e=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q);
#else
const cudaError_t e=cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);
#endif
if(e==cudaSuccess&&q==cudaDriverEntryPointSuccess)fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);}return fn;}int64_t qk_gemm(int64_t x,int64_t wq,int64_t exc_key,int64_t exc_val,int64_t slots,int64_t out,int64_t err,int64_t stream,int64_t m,int64_t K,int64_t N,int64_t nrows,int64_t nb,int64_t spc,int64_t kc,int64_t tm,int64_t r,int64_t mb,int64_t cl,int64_t rb,double scale,int64_t pdl){if(tm<1||r<tm||r%tm||m<1||m>nb||slots<1||slots>4||N%(16*spc)||K%(128*kc)||K>8192||K/(128*kc)<cl||cl<1||cl>8||nrows%(16*spc)||N>nrows)return 2;const int slot=static_cast<int>(kc*nb*256+kc*spc*3072);const int smem=1024+static_cast<int>(r)*slot+16*static_cast<int>(r)+static_cast<int>(spc*16*nb*4)+static_cast<int>(32*nb*4+128);if(smem>227*1024)return 2;CUtensorMap tmx;std::memset(&tmx,0,sizeof(tmx));{auto fn=okc_qk_encode_fn();if(!fn)return 20;const cuuint64_t dims[3]={64u,static_cast<cuuint64_t>(m),static_cast<cuuint64_t>(K/64)};const cuuint64_t strides[2]={static_cast<cuuint64_t>(K)*2,128u};const cuuint32_t box[3]={64u,static_cast<cuuint32_t>(nb),static_cast<cuuint32_t>(2*kc)};const cuuint32_t es[3]={1u,1u,1u};if(fn(&tmx,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,reinterpret_cast<void*>(x),dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return 21;}cudaLaunchConfig_t lc={};lc.gridDim=dim3(static_cast<unsigned>(N/(16*spc)*cl));lc.dynamicSmemBytes=smem;lc.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[2];
  int na = 0;
if(cl>1){
    attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=static_cast<unsigned>(cl);
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    na++;
}
  if (pdl & 1) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
}
  lc.attrs = attr;
  lc.numAttrs = na;
#define OKC_QK(NB, SPC, KC, TM, R, MB, CL)                                                                   \
 if(nb==NB&&spc==SPC&&kc==KC&&tm==TM&&r==R&&mb==MB&&cl==CL){ \
 static_assert((R)%(TM)==0,"qk cfg: r must be a multiple of tm (one team a slot)"); \
 auto*kern=okc_qk::qk_kernel<NB,SPC,KC,TM,(R)/(TM),MB,CL>; \
 static bool attr_set=false; \
 if(!attr_set){ \
 cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,227*1024); \
 cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1); \
 attr_set=true; \
 } \
 lc.blockDim=dim3(TM*KC*32+64); \
 const cudaError_t ce=cudaLaunchKernelEx( \
 &lc,kern,reinterpret_cast<const uint8_t*>(wq),reinterpret_cast<const __nv_bfloat16*>(x), \
reinterpret_cast<const int*>(exc_key),reinterpret_cast<const float2*>(exc_val), \
 reinterpret_cast<__nv_bfloat16*>(out),reinterpret_cast<int*>(err),static_cast<int>(m), \
static_cast<int>(K),static_cast<int>(N),static_cast<int>(nrows/(16*spc)),static_cast<int>(slots),static_cast<uint32_t>(rb),\
 static_cast<float>(scale), \
 static_cast<int>(pdl),tmx); \
 return ce==cudaSuccess?0:1000+static_cast<int64_t>(ce); \
 }
  // OKC_QK_CASES_BEGIN (nb, spc, kc, tm, r, mb, cl). (32, 1, 2, 2, 4, 2, 1): wrong from m = 17 in qk.cu (the release
  // race, NOTES_qr.md); back here as the fix's deterministic test case, not to be routed before the box stress passes.
OKC_QK(32,1,2,2,4,2,1)OKC_QK(8,1,4,2,4,2,1)OKC_QK(8,2,4,2,6,1,1)OKC_QK(8,3,2,4,8,1,2)OKC_QK(8,1,2,4,8,2,1)OKC_QK(16,1,2,2,6,2,1)OKC_QK(16,2,2,4,8,1,1)OKC_QK(16,2,2,2,10,1,1)OKC_QK(16,3,2,4,8,1,2)OKC_QK(16,2,2,2,4,2,2)OKC_QK(32,2,2,2,6,1,1)OKC_QK(32,2,1,4,12,1,1)OKC_QK(32,3,2,2,6,1,2)OKC_QK(32,4,2,2,4,1,3)OKC_QK(8,1,4,2,10,1,2)OKC_QK(8,4,2,2,6,1,1)OKC_QK(16,4,2,2,6,1,1)OKC_QK(32,4,2,2,4,1,1)OKC_QK(16,3,4,1,4,1,2)OKC_QK(16,2,4,1,5,1,1)OKC_QK(16,1,4,1,3,2,1)OKC_QK(32,3,4,1,3,1,2)OKC_QK(32,3,2,1,6,1,2)OKC_QK(32,2,4,1,3,1,1)OKC_QK(32,2,2,1,6,1,1)OKC_QK(8,3,4,1,4,1,2)OKC_QK(8,2,4,1,6,1,1)OKC_QK(8,1,4,1,4,2,1)OKC_QK(8,3,8,1,2,1,2)OKC_QK(16,3,2,1,8,1,2)OKC_QK(8,4,1,4,8,1,1)OKC_QK(8,2,2,2,4,2,1)OKC_QK(8,1,2,4,8,1,2)
  OKC_QK(8, 1, 2, 4, 8, 1, 4)
  // OKC_QK_CASES_END
#undef OKC_QK
return 1;}
"""
QK_CFG= {}
QK_BUILT= [
 (8,1,4,2,4,2,1),
 (8,2,4,2,6,1,1),
 (8,3,2,4,8,1,2),
 (8,1,2,4,8,2,1),
 (16,1,2,2,6,2,1),
 (16,2,2,4,8,1,1),
 (16,2,2,2,10,1,1),
 (16,3,2,4,8,1,2),
 (16,2,2,2,4,2,2),
 (32,2,2,2,6,1,1),
 (32,2,1,4,12,1,1),
 (32,3,2,2,6,1,2),
 (32,4,2,2,4,1,3),
 (8,1,4,2,10,1,2),
 (8,4,2,2,6,1,1),
 (16,4,2,2,6,1,1),
 (32,4,2,2,4,1,1),
 (16,3,4,1,4,1,2),
 (16,2,4,1,5,1,1),
 (16,1,4,1,3,2,1),
 (32,3,4,1,3,1,2),
 (32,3,2,1,6,1,2),
 (32,2,4,1,3,1,1),
 (32,2,2,1,6,1,1),
 (8,3,4,1,4,1,2),
 (8,2,4,1,6,1,1),
 (8,1,4,1,4,2,1),
 (8,3,8,1,2,1,2),
 (16,3,2,1,8,1,2),
 (8,4,1,4,8,1,1),
 (8,2,2,2,4,2,1),
 (8,1,2,4,8,1,2),
 (8,1,2,4,8,1,4),
 ]
_QK_EXT= []
def qk_ext(cases=None):
 if not _QK_EXT:
  import re
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  need=sorted(set(cases or QK_BUILT))
  body="\n".join("  OKC_QK(%d, %d, %d, %d, %d, %d, %d)"%c for c in need)
  src=re.sub(r"  // OKC_QK_CASES_BEGIN.*?  // OKC_QK_CASES_END",
 "  // OKC_QK_CASES_BEGIN\n"+body+"\n  // OKC_QK_CASES_END",_QK_CU,flags=re.S)
  decl=re.search(r"int64_t qk_gemm\([^)]*\)",src).group(0)+";"
  t=time.time()
  _QK_EXT.append(load_inline(name="okc_qk_v1_%d"% (abs(hash(tuple(need)))%100000),cpp_sources=decl,
 cuda_sources=src,functions=["qk_gemm"],extra_cuda_cflags=["-O3","-std=c++20"]))
  pass
 return _QK_EXT[0]
def qk_pack(state,layer,spc,kc):
 key="qk_%s_%d_%d"% (layer,spc,kc)
 if key not in state:
  c12n=tc_packed(state,layer)
  blk=c12n["blk"]
  g4,t8=blk.shape[0],blk.shape[1]
  s_n=g4*4
  assert s_n%spc==0 and t8%kc==0
  strip=blk.reshape(g4,t8,4,3072).permute(0,2,1,3).reshape(s_n,t8,3072)
  st=strip.reshape(s_n//spc,spc,t8//kc,kc,3072).permute(2,0,3,1,4).contiguous()
  state[key]=st
 if "qk_err" not in state:
  state["qk_err"]=torch.zeros(4,dtype=torch.int32,device=state[layer].device)
 return state[key]
def qk_bucket(m):
 return 1 if m==1 else 8 if m<=8 else 16 if m<=16 else 32 if m<=32 else None
def qk_run(x,n,state,cfg,layer,pdl=0):
 m,k=x.shape
 nb,spc,kc,tm,r,mb,cl=cfg
 assert tuple(cfg)!= (32,1,2,2,4,2,1),"qk cfg known bad (wrong results, NOTES_qk.md)"
 c12n=tc_packed(state,layer)
 wq=qk_pack(state,layer,spc,kc)
 x=x.contiguous()
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
 rb,scale=stream_rb_scale(c12n["base"])
 rc=qk_ext().qk_gemm(x.data_ptr(),wq.data_ptr(),c12n["exc_key"].data_ptr(),c12n["exc_val"].data_ptr(),
 c12n["slots"],out.data_ptr(),
 state["qk_err"].data_ptr(),torch.cuda.current_stream().cuda_stream,m,k,n,
 state[layer].shape[0],nb,spc,kc,tm,r,mb,cl,rb,scale,pdl)
 assert rc==0, f"qk_gemm rc={rc} m={m} cfg={cfg}"
 return out
def qk_prepare(state):
 qk_ext(sorted(set(QK_CFG.values())))
 for (layer,b),c in QK_CFG.items():
  w=state[layer]
  qk_run(torch.zeros((b,w.shape[1]),dtype=torch.bfloat16,device=w.device),w.shape[0],state,c,layer)
QK_CFG.update({
 ("qkv_gate",8): (8,1,4,2,4,2,1),
 })
_QG_CU=r"""// qg: m = 1 GEMV out[1, N] = x[1, K] @ W[:N].T on lossless 12-bit weights, every load in flight at once.
// before reading x (weights before it); 2 = wait before the store only; 4 = trigger dependents at the start, else
#include <cuda_bf16.h>
#include <cstdint>
namespace okc_qg{__device__ __forceinline__ void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
__device__ __forceinline__ void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ uint4 ldg_nc(const void*p){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
// can be). (.cg loads bypass L1: every CTA re-read x from L2, measured +20-30% at m = 1.)
__device__ __forceinline__ uint4 ld_cg4(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;}__device__ __forceinline__ float ld_cg_bf16(const __nv_bfloat16*p){unsigned short v;asm volatile("ld.global.u16 %0, [%1];\n":"=h"(v):"l"(p):"memory");return __uint_as_float(static_cast<uint32_t>(v)<<16);}__device__ __forceinline__ uint2 ldg_nc2(const void*p){uint2 v;asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"l"(p));return v;}template<int ROWS,int NTH,int K>__global__ void __launch_bounds__(NTH+32)qg_kernel(const uint8_t*__restrict__ L,const uint32_t*__restrict__ Q,const int4*__restrict__ etab,int pmax,const __nv_bfloat16*__restrict__ x,
 __nv_bfloat16*__restrict__ out,uint32_t rb,float scale,int pdl){constexpr int PER=K/(16*NTH),NW=NTH/32;static_assert(PER>=1&&K%(16*NTH)==0&&NTH%32==0,"qg: K a multiple of 16 NTH");const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int r0=blockIdx.x*ROWS;__shared__ float red[ROWS][NW+1];if((pdl&4)||!(pdl&11))griddep_trigger();if(warp==NW){const int4*tb=etab+static_cast<size_t>(blockIdx.x)*pmax;const int cnt=__ldg(&tb[0].x);int4 en[2];
#pragma unroll
for(int h=0;h<2;h++){const int i=1+32*h+lane;en[h]=i<=cnt&&i<pmax?__ldg(&tb[i]):make_int4(-1,0,0,0);}
    if (pdl & 1) griddep_wait();
float ec[ROWS];
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]=0.f;for(int i0=0;i0<cnt;i0+=64){
#pragma unroll
for(int h=0;h<2;h++){int4 e=en[h];if(i0>0){const int i=1+i0+32*h+lane;e=i<=cnt?__ldg(&tb[i]):make_int4(-1,0,0,0);}if(e.x>=0){const float xv=ld_cg_bf16(x+(e.x&0xffff));const float c=fmaf(xv,__int_as_float(e.y),-xv*__int_as_float(e.z));
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]+=(e.x>>16)==r?c:0.f;}}}
#pragma unroll
for(int r=0;r<ROWS;r++){float v=ec[r];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);if(lane==0)red[r][NW]=v;}
    __syncthreads();
    return;
}uint4 lw[ROWS][PER];uint2 qw[ROWS][PER];
#pragma unroll
for(int r=0;r<ROWS;r++)
#pragma unroll
for(int j=0;j<PER;j++){const size_t e0=static_cast<size_t>(r0+r)*K+static_cast<size_t>(16)*(j*NTH+tid);lw[r][j]=ldg_nc(L+e0);qw[r][j]=ldg_nc2(Q+e0/8);}
  if (pdl & 1) {
    griddep_wait();
if(!(pdl&4))griddep_trigger();}uint4 xv[PER][2];
#pragma unroll
for(int j=0;j<PER;j++){const uint4*xp=reinterpret_cast<const uint4*>(x+16*(j*NTH+tid));xv[j][0]=ld_cg4(xp);xv[j][1]=ld_cg4(xp+1);}float acc[ROWS];
#pragma unroll
for(int r=0;r<ROWS;r++)acc[r]=0.f;
#pragma unroll
for(int j=0;j<PER;j++){float xf[16];
#pragma unroll
for(int h=0;h<2;h++){const uint32_t w4[4]={xv[j][h].x,xv[j][h].y,xv[j][h].z,xv[j][h].w};
#pragma unroll
for(int e=0;e<4;e++){xf[8*h+2*e]=__uint_as_float(w4[e]<<16);xf[8*h+2*e+1]=__uint_as_float(w4[e]&0xFFFF0000u);}}
#pragma unroll
for(int r=0;r<ROWS;r++){const uint32_t l4[4]={lw[r][j].x,lw[r][j].y,lw[r][j].z,lw[r][j].w};const uint32_t q2[2]={qw[r][j].x,qw[r][j].y};float v=acc[r];
#pragma unroll
for(int g=0;g<2;g++){const uint32_t q=q2[g];const uint32_t ha=(q&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(q,q,4)&0x87878787u)|rb;const uint32_t p[4]={__byte_perm(l4[2*g],ha,0x5140),__byte_perm(l4[2*g],ha,0x7362),__byte_perm(l4[2*g+1],hb,0x5140),__byte_perm(l4[2*g+1],hb,0x7362)};const float*xg=xf+8*g;
#pragma unroll
for(int i=0;i<4;i++){v=fmaf(__uint_as_float(p[i]<<16),xg[2*i],v);v=fmaf(__uint_as_float(p[i]&0xFFFF0000u),xg[2*i+1],v);}}acc[r]=v;}}if((pdl&8)&&!(pdl&4))griddep_trigger();
#pragma unroll
for(int r=0;r<ROWS;r++){float v=acc[r];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);if(lane==0)red[r][warp]=v;}
  __syncthreads();
if(pdl&2){
    griddep_wait();
if(!(pdl&4))griddep_trigger();}if(tid<ROWS){float v=0.f;
#pragma unroll
for(int w=0;w<NW;w++)v+=red[tid][w];out[r0+tid]=__float2bfloat16(v*scale+red[tid][NW]);}}
}  // namespace okc_qg
int64_t qg_gemv(int64_t L,int64_t Q,int64_t etab,int64_t pmax,int64_t x,int64_t out,int64_t stream,int64_t K,int64_t N,int64_t rows,int64_t nth,int64_t rb,double scale,int64_t pdl){if(N%rows)return 2;cudaLaunchConfig_t lc={};lc.gridDim=dim3(static_cast<unsigned>(N/rows));lc.dynamicSmemBytes=0;lc.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;
  lc.attrs = attr;
lc.numAttrs=(pdl&3)?1:0;
#define OKC_QG(R, T, KK)                                                                                         \
 if(rows==R&&nth==T&&K==KK){ \
 lc.blockDim=dim3(T+32); \
 const cudaError_t ce=cudaLaunchKernelEx(&lc,okc_qg::qg_kernel<R,T,KK>,reinterpret_cast<const uint8_t*>(L), \
 reinterpret_cast<const uint32_t*>(Q),reinterpret_cast<const int4*>(etab),static_cast<int>(pmax), \
 reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<__nv_bfloat16*>(out),static_cast<uint32_t>(rb), \
static_cast<float>(scale),static_cast<int>(pdl)); \
 return ce==cudaSuccess?0:1000+static_cast<int64_t>(ce); \
 }
  // OKC_QG_CASES_BEGIN (rows, nth, K)
OKC_QG(2,64,1024)OKC_QG(4,64,1024)OKC_QG(2,32,1024)OKC_QG(1,64,1024)OKC_QG(2,128,4096)OKC_QG(4,128,4096)OKC_QG(2,64,4096)OKC_QG(1,128,4096)
  OKC_QG(2, 256, 8192) OKC_QG(4, 256, 8192) OKC_QG(2, 512, 8192) OKC_QG(2, 128, 8192)
  // OKC_QG_CASES_END
#undef OKC_QG
return 1;}
"""
QG_CFG= {}
QG_BUILT= [(2,64,1024), (4,64,1024), (2,32,1024), (1,64,1024), (2,128,4096), (4,128,4096),
 (2,64,4096), (1,128,4096), (2,256,8192), (4,256,8192), (2,512,8192), (2,128,8192),
 (1,256,8192), (1,128,8192), (4,128,8192), (8,64,1024), (4,32,1024), (1,64,4096), (1,256,4096), (2,256,4096),
 (16,64,1024), (8,32,1024), (16,32,1024)]
_QG_EXT= []
def qg_ext(cases=None):
 if not _QG_EXT:
  import re
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  need=sorted(set(cases or QG_BUILT))
  body="\n".join("  OKC_QG(%d, %d, %d)"%c for c in need)
  src=re.sub(r"  // OKC_QG_CASES_BEGIN.*?  // OKC_QG_CASES_END",
 "  // OKC_QG_CASES_BEGIN\n"+body+"\n  // OKC_QG_CASES_END",_QG_CU,flags=re.S)
  decl=re.search(r"int64_t qg_gemv\([^)]*\)",src).group(0)+";"
  t=time.time()
  _QG_EXT.append(load_inline(name="okc_qg_v1_%d"% (abs(hash(tuple(need)))%100000),cpp_sources=decl,
 cuda_sources=src,functions=["qg_gemv"],extra_cuda_cflags=["-O3","-std=c++20"]))
  pass
 return _QG_EXT[0]
def qg_pack(w,rows):
 n,k=w.shape
 assert n%rows==0 and k%16==0
 bits=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 lo,hi=bits&0xFF,bits>>8
 sign,hi7=hi>>7,hi&0x7F
 base=_c12_base(hi7)
 xx=hi7-base
 exc= (xx<0)| (xx>7)
 xx=xx.clamp(0,7)
 g,s=xx.view(n,k//8,8),sign.view(n,k//8,8)
 a,sa,b,sb=g[...,:4],s[...,:4],g[...,4:],s[...,4:]
 byte=a| (sa<<7)| (b<<4)| (torch.roll(sb,1,dims=-1)<<3)
 q=byte.to(torch.uint8).contiguous().view(torch.int32).reshape(n,k//8).contiguous()
 rr,cc=exc.nonzero(as_tuple=True)
 dec_bits= ((sign[rr,cc]<<15)| ((xx[rr,cc]+base)<<8)|lo[rr,cc])
 dec= (dec_bits- (dec_bits>>15<<16)).to(torch.int16).view(torch.bfloat16).float()
 exact=w[rr,cc].float()
 ncta=n//rows
 cta=rr//rows
 counts=torch.bincount(cta,minlength=ncta)
 pmax=int(counts.max())+1 if rr.numel()else 1
 start=torch.cumsum(counts,0)-counts
 pos=torch.arange(rr.numel(),device=w.device)-start[cta]+1
 tab=torch.zeros((ncta,pmax,4),dtype=torch.int32,device=w.device)
 tab[:,0,0]=counts.to(torch.int32)
 tab[cta,pos,0]= (((rr-cta*rows)<<16)|cc).to(torch.int32)
 tab[cta,pos,1]=exact.view(torch.int32)
 tab[cta,pos,2]=dec.view(torch.int32)
 rb,scale=stream_rb_scale(base)
 return {"L":lo.to(torch.uint8).contiguous(),"Q":q,"tab":tab.contiguous(),"pmax":pmax,"rb":rb,
 "scale":scale,"rows":rows,"n_exc":int(rr.numel())}
def qg_run(x,n,state,layer,cfg=None,pdl=0):
 rows,nth,prow=cfg or QG_CFG[layer]
 key="qg_%s_%d_%d"% (layer,rows,prow)
 if key not in state:
  state[key]=qg_pack(state[layer][:prow],rows)
 p=state[key]
 k=x.shape[1]
 x=x.contiguous()
 out=torch.empty((1,n),dtype=torch.bfloat16,device=x.device)
 rc=qg_ext().qg_gemv(p["L"].data_ptr(),p["Q"].data_ptr(),p["tab"].data_ptr(),p["pmax"],x.data_ptr(),
 out.data_ptr(),torch.cuda.current_stream().cuda_stream,k,n,rows,nth,p["rb"],p["scale"],pdl)
 assert rc==0, f"qg_gemv rc={rc} layer={layer} cfg={(rows, nth, prow)}"
 return out
def qg_prepare(state):
 qg_ext(sorted({(r,t,state[l].shape[1])for l, (r,t,p)in QG_CFG.items()}))
 for layer,c in QG_CFG.items():
  w=state[layer]
  qg_run(torch.zeros((1,w.shape[1]),dtype=torch.bfloat16,device=w.device),c[2],state,layer)
QG_CFG.update({"qkv_gate": (2,128,2304)})
_qk_ldense_prod=_ldense
_qk_prepare_prod=prepare
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 m=x.shape[0]
 if m==1 and stream and layer in QG_CFG and (n or state[layer].shape[0])<=QG_CFG[layer][2] \
 and "qg_%s_%d_%d"% (layer,QG_CFG[layer][0],QG_CFG[layer][2])in state:
  return qg_run(x,n or state[layer].shape[0],state,layer,pdl=pdl)
 if layer=="qkv_gate" and m<=32 and (n is None or n==state[layer].shape[0])and "qk_err" in state:
  c=QK_CFG.get((layer,qk_bucket(m)))
  if c:
   return qk_run(x,state[layer].shape[0],state,c,layer,pdl=0 if (m>8 or pdl&8)else 4)
 return _qk_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def prepare(weights):
 state=_qk_prepare_prod(weights)
 if state["qkv_gate"].is_cuda:
  qk_prepare(state)
  qg_prepare(state)
  torch.cuda.synchronize()
 return state
def kernel_fn(data,state):
 return _layer(data,state,_LOPTS[0])
def _layer(data,state,opts):
 cfg=data["config"]
 tokens=cfg["tokens"]
 small=tokens<=SLICED_UNPOOL_MAX_TOKENS
 mid=8<tokens<=32
 pdl=bool(opts["pdl"])
 tma=bool(opts["tma"])and pdl and mid
 pf=opts["tma_pf"]
 sliding=cfg["window"]>0
 attn_pdl=bool(opts["attn"])and pdl and (sliding or opts["attn_full"])and (small or opts["attn"]!=3
 or (mid and opts["attn_mid"]))
 fa3d=bool(opts["fa3pdl"])and pdl and not sliding and _fa3d_ok(cfg,data["attn_input"].device)
 fa3= (bool(opts["fa3pdl"])and pdl and _LFA3_PDL and not sliding and not fa3d
 and _fa3_ok(cfg,data["attn_input"].device))
 late= (attn_pdl and opts["attn"]==3)or fa3 or fa3d
 side_path=not (opts["router"]and tokens<=opts["rmax"])
 if tokens<opts["zmin"]:
  opts=dict(opts,zside=0)
 rt_fold= (tokens in (opts.get("rfold")or ())and bool(opts.get("ml"))and tokens in ML_CFG
 and bool(state.get("ml_ok"))and bool(opts["boundary"])and bool(state.get("rt_ok")))
 if rt_fold:
  opts=dict(opts,zside=0,rfirst=0)
 rp_on= (not rt_fold and tokens in (opts.get("rpn")or ())and bool(state.get("rp_ok"))and bool(opts["boundary"])
 and not (opts["router"]and tokens<=opts["rmax"])and not opts["side_fused"]
 and not (opts["pmoe"]and tokens in PMOE_TOKENS)and not opts["side_align"])
 rlog=None
 zpm=bool(opts["zside"])and bool(opts["pside"])and opts["pmoe"]and tokens in PMOE_TOKENS \
 and not (opts.get("ml")and tokens in ML_CFG and state.get("ml_ok")) \
 and state.get("pmoe")is not None
 if opts["zside"]==2 and side_path:
  rlog=state["lg_rlog"][:tokens]
 elif opts["zside"]and side_path:
  main_stream,side_stream=torch.cuda.current_stream(),state["side_stream"]
  side_stream.wait_stream(main_stream)
  with torch.cuda.stream(side_stream):
   rlog=torch.zeros((tokens,ROUTER_N),dtype=torch.float32,device=data["stream"].device)
   if zpm:
    state["pmoe"].counts.zero_()
    state["pmoe"].ss.zero_()
 wg=bool(opts["wgpdl"])and pdl
 qkv=_ldense(data["attn_input"],state,"qkv_gate",pdl=8 if late and small else 0,
 tpdl=(opts["qtrig"]if late else 4)if tma else 0,tc=opts["tc"],wpdl=0 if wg else None)
 if fa3d:
  attn=attention_fa3d(qkv,data,pdl=3)
 elif fa3:
  c=list(_fa3_cfg(cfg))
  c[8]=int(c[8])|2
  attn=attention_fa3(qkv,data,tune=tuple(c))
 elif attn_pdl:
  attn=_lattention(qkv,data,pdlw=1,pfkv=opts["attn"]==2)
 else:
  attn=attention(qkv,data)
 attn_output=_ldense(attn,state,"o",pdl=opts["o_pdl"]if pdl else 0,
 stream=opts["o_stream"]and (small or (mid and opts["o_mid"])),
 cfg=opts["o_cfg"],tpdl=1 if tma else 0,pf=pf,wpdl=1 if wg else None,
 gov=opts["wg128"])
 fused_router=opts["router"]and tokens<=opts["rmax"]
 if opts["boundary"]:
  zero= ()
  if opts["zside"]==2 and side_path:
   zero= (rlog,)+ ((state["pmoe"].counts,state["pmoe"].ss)if zpm else ())
  ffn_input,stream=_lboundary(0,attn_output,data["stream"],state,7 if pdl else 0,opts["bt"],zero)
  router_input=ffn_input
 else:
  ffn_input,stream,router_input=state["attn_boundary"](
 data["stream"],attn_output,branch_dtype=torch.bfloat16,
 router_dtype=torch.float32 if small else None)
  if router_input is None:
   router_input=ffn_input
 use_ml=bool(opts.get("ml"))and tokens in ML_CFG and state.get("ml_ok")
 use_pmoe=opts["pmoe"]and tokens in PMOE_TOKENS and state.get("pmoe")is not None and not use_ml
 aligned=None
 if rt_fold:
  topk_ids,topk_weights,expert_input,rt_al=_rt_pool_route(
 ffn_input,state, (1 if pdl else 0)| (opts.get("rtrig",0)<<1),local_start=data["local_start"]if opts.get("ralign")else None)
 elif fused_router:
  early=bool(opts["early_moe"])and pdl and opts["boundary"]and not use_pmoe
  topk_ids,topk_weights,aligned=_lrouter(ffn_input,state,opts["rcfg"],1 if pdl and opts["boundary"]else 0,
 data["local_start"]if early else None)
  expert_input=_ldense(ffn_input,state,"pooler",pdl=opts["pool_pdl"]if pdl else 0,
 cfg=opts["pool_cfg"]if small else None,tpdl=2 if pdl and mid else 0)
 else:
  main_stream,side_stream=torch.cuda.current_stream(),state["side_stream"]
  logits=None
  if opts["rfirst"]and tokens>=opts["rfirst"]:
   if rlog is None:
    rlog=torch.zeros((tokens,ROUTER_N),dtype=torch.float32,device=ffn_input.device)
   elif opts["zside"]!=2:
    main_stream.wait_stream(side_stream)
   logits=_lgrouter(router_input,state,rlog,pdl=opts["rpdl"]if pdl and opts["zside"]==2 else 0,
 cfg=_lrcfg(opts,tokens))
  side_stream.wait_stream(main_stream)
  expert_input=_ldense(ffn_input,state,"pooler",pdl=1 if pdl else 0,tpdl=1 if tma else 0,pf=pf,
 tc=opts["tc"],wpdl=1 if wg else None)
  side_align=opts["side_align"]>=tokens>8 and pdl and not use_pmoe
  with torch.cuda.stream(side_stream):
   if opts["side_fused"]and tokens<=32:
    topk_ids,topk_weights,_=_lrouter(ffn_input,state,opts["rcfg"],0)
   else:
    if logits is None:
     logits= (_router(router_input,state)if rlog is None
 else _lgrouter(router_input,state,rlog,cfg=_lrcfg(opts,tokens)))
    if rp_on:
     topk_weights=topk_ids=None
    else:
     topk_weights,topk_ids=state["routing"](None,logits,TOP_K,True)
   if use_pmoe and opts["pside"]:
    pm=state["pmoe"]
    pm.local_start=data["local_start"]
    if zpm:
     _lg_pmoe_route(pm,topk_ids.to(torch.int32).contiguous(),pm.cfg.get(tokens,PMOE_CFG)[0])
    else:
     pm.ops.route(pm,topk_ids.to(torch.int32).contiguous(),pm.cfg.get(tokens,PMOE_CFG)[0])
   if side_align:
    aligned=_align_cuda(topk_ids.to(torch.int32).contiguous(),8*_moe_config(tokens)[0],
 data["local_start"])
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for tensor in ((logits,)if rp_on else (topk_weights,topk_ids))+ ((*aligned[0],aligned[1])if aligned else ()):
    tensor.record_stream(main_stream)
 upf=_lupf_table(state,tokens,opts)if pdl and tokens>SLICED_UNPOOL_MAX_TOKENS else None
 if upf is not None:
  main_stream,pf_stream=torch.cuda.current_stream(),state["pf_stream"]
  pf_stream.wait_stream(main_stream)
  with torch.cuda.stream(pf_stream):
   rc=_layer_ext().layer_l2pace(upf[0].data_ptr(),upf[0].numel(),upf[1],opts["upf_sleep"],
 opts["upf_pol"],opts["upf_thr"],pf_stream.cuda_stream)
   assert rc==0, f"layer_l2pace rc={rc}"
 if rp_on:
  expert_output,topk_ids=_rp_moe(logits,expert_input,state,data["local_start"],1 if pdl else 0)
 elif rt_fold:
  expert_output=_rt_ml_moe(expert_input,topk_ids,topk_weights,state,data["local_start"],
 opts["nws_pdl"],opts["nws2"],rt_al)
 elif use_ml:
  expert_output=_ml_moe(expert_input,topk_ids.to(torch.int32),topk_weights,state,data["local_start"],
 opts["nws_pdl"],opts["nws2"])
 elif use_pmoe:
  expert_output=_lpmoe(expert_input,topk_ids.to(torch.int32),topk_weights,state,data["local_start"],
 routed=bool(opts["pside"])and not fused_router)
 else:
  expert_output=_lmoe(expert_input,topk_ids.to(torch.int32),topk_weights,state,data["local_start"],
 (state["pre_norm_w"],RMS_EPS),opts["nws_mid"]if mid else opts["nws_pdl"],aligned,
 opts["moe_early"],
 0 if aligned is not None and not fused_router else 1,bool(opts["moe_ef"]),
 opts["nws2"])
 if small:
  uc= (opts["unp_cfg"]or {}).get(1 if tokens==1 else 8)
  unpooled=_ldense(expert_output,state,"unpooler",UNPOOL_SLICE,pdl=opts["unp_pdl"]if pdl else 0,
 cfg=uc)
  if opts["boundary"]:
   next_attn_input,stream=_lboundary(1,unpooled,stream,state,opts["b2pdl"]if pdl else 0,opts["bt"])
   return next_attn_input,stream,topk_ids
  ffn_output=torch.nn.functional.pad(unpooled, (0,HIDDEN-UNPOOL_SLICE))
 else:
  ffn_output=_ldense(expert_output,state,"unpooler",tpdl=1 if tma else 0,pf=pf,tc=opts["tc"],
 wpdl=1 if wg else None,gov=opts["wg128"])
 if opts["boundary"]:
  next_attn_input,stream=_lboundary(1,ffn_output,stream,state,opts["b2pdl"]if pdl else 0,opts["bt"])
 else:
  next_attn_input,stream,_=state["ffn_boundary"](stream,ffn_output,branch_dtype=torch.bfloat16)
 if upf is not None:
  main_stream.wait_stream(pf_stream)
 return next_attn_input,stream,topk_ids
def _lgen(batch,q_len,layer,dev,seed,ctx=80000):
 import math
 gen=torch.Generator(device=dev).manual_seed(seed)
 if batch==1:
  seq,longest=torch.full((1,),ctx,device=dev,dtype=torch.long),ctx
 else:
  u=torch.rand((batch,),generator=gen,device=dev)
  seq,longest= (ctx* (1+0.075* (2*u-1))).long(),math.ceil(ctx*1.075)
 width=longest+q_len
 page_table=torch.randperm(batch*width,generator=gen,device=dev).to(torch.int32).view(batch,width)
 shape= (batch*width,1,2,64)
 k_cache=torch.randn(shape,generator=gen,device=dev,dtype=torch.float16).to(torch.float8_e4m3fn)
 v_cache=torch.randn(shape,generator=gen,device=dev,dtype=torch.float16).to(torch.float8_e4m3fn)
 pos=seq[:,None]+torch.arange(q_len,device=dev)
 tokens=batch*q_len
 g0=torch.Generator().manual_seed(5354)
 mean=torch.randn((HIDDEN,),generator=g0).to(dev)
 shared=torch.randn((4,HIDDEN),generator=g0).to(dev)
 coef=torch.randn((tokens,4),generator=gen,device=dev)
 scale=torch.ones((batch,q_len,1),device=dev)
 if q_len>1:
  scale[:,1:]=0.6
 scale=scale.reshape(tokens,1)
 stream= (scale* (0.7*mean+math.sqrt(0.9/4)*coef@shared)
 + (1-0.9*scale*scale).sqrt()*torch.randn((tokens,HIDDEN),generator=gen,device=dev))
 one=torch.tensor(1.0,device=dev)
 sliding=layer=="sliding"
 return {
 "stream":stream.contiguous(),
 "attn_input": (stream*torch.rsqrt(stream.pow(2).mean(-1,keepdim=True)+1e-5)).to(torch.bfloat16),
 "positions":pos.reshape(-1),"cache_loc":torch.gather(page_table.long(),1,pos).reshape(-1),
 "k_cache":k_cache,"v_cache":v_cache,"k_scale":one,"v_scale":one,"page_table":page_table,
 "seq_lens":seq.to(torch.int32),"local_start":torch.zeros(1,dtype=torch.int32,device=dev),
 "config": {"batch":batch,"q_len":q_len,"tokens":tokens,"hidden":HIDDEN,"num_q_heads":16,
 "num_kv_heads":2,"head_dim":64,"page_size":1,"window":2048 if sliding else 0,
 "rope_theta":500000.0 if sliding else 0.0,"qk_scale_factor":5.4730064863875,
 "sm_scale":0.125,"kv_scale":1.0,"n_experts":256,"top_k":8,"local_experts":32},
 }
def _lcompare(ref,out,data):
 def rel(a,b):
  return float((a.float()-b.float()).norm()/ (b.float().norm()+1e-30))
 s0=data["stream"]
 ids_ref,ids=ref[2].long().sort(1).values,out[2].long().sort(1).values
 return rel(out[0],ref[0]),rel(out[1]-s0,ref[1]-s0),int((ids_ref!=ids).sum())
WG128_SWEEP= ({"unpooler": ("wg",1,64,8,1,0,1,1)}, {"o": ("wg",1,64,8,1,0,1,1)})
def _lsweep(state,t_prep):
 pass
 # MoE kernel: credit vjeux, https://github.com/vjeux/okc-2026 (okc::moe_fused), Apache-2.0
 # (http://www.apache.org/licenses/LICENSE-2.0). Modified by AkshitPareek (local_start on device, PDL, and the mo/s5/bf/hx
 # expert read the same block at the same time; OKC_DQ8: the 8-op E2M1 decode after lee101/openkernels, Apache-2.0,
 # Apache-2.0; switches off = sx_moe.cu's cubins)
 # (ag) ag_kp_moe.cu = m23_moe.cu + OKC_KPERM (KPERM3 K re-layout after alygg77/okc-muse-spark-kernels, Apache-2.0,
 # Copyright 2026 alygg77; switch off = m23_moe.cu's cubins)
 # (nf) nf_moe.cu = ag_kp_moe.cu + OKC_NOFENCE (after alygg77/okc-muse-spark-kernels, Apache-2.0, Copyright 2026
 # after keell0renz/muse-open-kernel-challenge (Apache-2.0, Copyright 2026 keell0renz) OKC_YBF and
_MO_CU=r"""// (mg3) team AkshitPareek, rewrite/mg3_patch.py: OKC_MGNORM (the pre-expert RMSNorm folded into the MID / main32
// x loads from the raw pooler output + per-CTA ss partials; OKC_MGNORM2: rs in the phase-A epilogue on
// keell0renz/muse-open-kernel-challenge OKC_WSI, Apache-2.0; switch off = sb_moe.cu's code)
// Third-party code: this file is vjeux's MoE kernel (okc::moe_fused) from https://github.com/vjeux/okc-2026,
// muse_moe_w4a16.py (v216x). Copyright (c) vjeux. Licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); used here under that license, with attribution.
// decode layer's local_start tensor instead of a host integer) and okc_run taking that tensor.
// after lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels), with its host repack table.
// (Apache-2.0, https://github.com/flashinfer-ai/flashinfer csrc/fused_moe/monomoe). Off by default.
// epilogue statement order), re-implemented after Madhavan113/kerneloptimizer (Apache-2.0). Off by default.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1
#endif
#ifndef OKC_DK1
#define OKC_DK1 0
#endif
#ifndef OKC_DK2
#define OKC_DK2 0
#endif
#ifndef OKC_DK3
#define OKC_DK3 0
#endif
#ifndef OKC_KPERM
#define OKC_KPERM 0  // (ag) WGS: K permuted inside every 256-K stage so lane t's columns of k16 step j in all four load groups
// after alygg77/okc-muse-spark-kernels, Apache-2.0; host: ag_kp_host.py; needs DK3 or WGSSC2, GATHB)
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#define FAST1_ON (OKC_FAST1>0&&OKC_TINY&&FAST1_ARCH&&OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
#endif
#ifndef OKC_DYN
#define OKC_DYN 1
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#ifndef OKC_TDYN
#define OKC_TDYN 0
#endif
#define SKDYN (OKC_DYN&&(!OKC_TINY||OKC_TDYN)&&FAST1_ARCH&&OKC_USE_TMA&&OKC_SKT==8&&!OKC_XPF&&!OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
#endif
#ifndef OKC_S5
#define OKC_S5 0
#endif
#ifndef OKC_S5B0
#define OKC_S5B0 0x50
#endif
#ifndef OKC_S5SH
#define OKC_S5SH 1
#endif
#ifndef OKC_S5HI
#define OKC_S5HI 0
#endif
#ifndef OKC_BF
#define OKC_BF 0
// CTA crediting the last phase-B unit runs the whole final pass at M <= OKC_BFLA (else as 1)
#endif
#ifndef OKC_BFLA
#define OKC_BFLA 1
#endif
#ifndef OKC_BFTRIG
#define OKC_BFTRIG 0
#endif
#ifndef OKC_BFWD
#define OKC_BFWD (1<<22)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#ifndef OKC_BIGM
#define OKC_BIGM 64
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
#define OKC_XPF 0
#endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#ifndef OKC_FATSTATIC
#define OKC_FATSTATIC 1
#endif
#ifndef OKC_FCOST
#define OKC_FCOST 40
#endif
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0
#endif
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1
#endif
#if OKC_FDIV
#define SILU_DIV(a,b)__fdividef((a),(b))
#else
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t)__shfl_sync(0xffffffffu,(t)>>5,0)
#else
#define WARP_IDX(t)((t)>>5)
#endif
#ifndef OKC_T8BAL
#define OKC_T8BAL 0
#endif
#ifndef OKC_T8EARLY
#define OKC_T8EARLY 0
#endif
#ifndef OKC_SWYBF
#define OKC_SWYBF 0  // (sw) WGS ybuf in BF16 (after keell0renz OKC_YBF, Apache-2.0)
#endif
#ifndef OKC_SWWP
#define OKC_SWWP 0  // (sw) WGS weights warp: stage n issues once stage n - OKC_SWWP has landed
#endif
#ifndef OKC_MGNORM
#define OKC_MGNORM 0  // (mg3) the pre-expert RMSNorm folded into the x loads (raw px + ssp partials + pnw), rewrite/mg3_patch.py
#endif
#ifndef OKC_MGNORM2
#define OKC_MGNORM2 0  // (mg3) v2: x = q = bf16(p_bf * nw) from the pooler, rs_t applied in the phase-A epilogue
#endif
#ifndef OKC_MG2G
#define OKC_MG2G 0
#endif
#ifndef OKC_MG2H
#define OKC_MG2H 0
#endif
#ifndef OKC_MG2DBG
#define OKC_MG2DBG 0
#endif
#if OKC_MGNORM && OKC_MGNORM2
#error "(mg3) OKC_MGNORM and OKC_MGNORM2 are exclusive"
#endif
#ifndef OKC_MGNP
#define OKC_MGNP 128
#endif
#ifndef OKC_MGOV
#define OKC_MGOV 0
#endif
#ifndef OKC_MGG
#define OKC_MGG 4
#endif
#ifndef OKC_M32FE
#define OKC_M32FE 0  // (m32) WGS final item: 1 = rows of already-complete routes loaded before the token's wait; 2 = one
                     // CTA barrier for the 16 warps' partial sums (every thread sums them, same order); 3 = both
#endif
#ifndef OKC_BMFR
#define OKC_BMFR 0
#endif
#ifndef OKC_NOFENCE
#define OKC_NOFENCE 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
namespace okc{
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG ,"l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16*a, __nv_bfloat16 v){asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n"::"l"(a),"h"(*reinterpret_cast<unsigned short*>(&v)),"l"(0x14F0000000000000ull):"memory");}__device__ __forceinline__ void st_keep_f32(float*a,float v){asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n"::"l"(a),"f"(v),"l"(0x14F0000000000000ull):"memory");}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16*a, __nv_bfloat16 v){*a=v;}__device__ __forceinline__ void st_keep_f32(float*a,float v){*a=v;}
#endif
constexpr int HD=4096,ID=4096;constexpr int NW=OKC_NW,NT=NW*32;
#ifndef OKC_MGWSI
#define OKC_MGWSI 0
#endif
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_MGWSI ? 64 : 32) : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB=OKC_WS?OKC_WSNR:2;
#ifndef OKC_WSH0
#define OKC_WSH0 0
#endif
#ifndef OKC_M1EPI
#define OKC_M1EPI OKC_WSH0
#endif
#if OKC_WSH0
#define TIDX ((threadIdx.x+NT)%NTL)
#else
#define TIDX threadIdx.x
#endif
#if OKC_WS||OKC_WGS
#define CTA_SYNC()asm volatile("bar.sync 1, %0;\n"::"n"(NT):"memory")
#define WS_JOIN()asm volatile("bar.sync 2, %0;\n"::"n"(NTL):"memory")
#ifndef OKC_M32EW
#define OKC_M32EW 0  // (m32) WGS + OKC_M32DX: the weights producer starts after the stage ranges (barrier 14 with the x
#endif
#else
#endif
constexpr int NCH=64/NW;
#ifndef OKC_SKT
#define OKC_SKT 8
#endif
constexpr int SK_T=OKC_SKT;constexpr int RED_W=OKC_SKT>8?8:4;static_assert(!OKC_WS||OKC_SKT==8,"OKC_WS assumes single-tile skinny jobs");constexpr int FT_T=OKC_FT_T;constexpr int RB_A=2*ID/16,RB_B=HD/16;constexpr int UB_A=RB_A/16,UB_B=RB_B/16;constexpr int RB_A_LOG=9,RB_B_LOG=8;static_assert((1<<RB_B_LOG)==RB_B,"RB_B must be 256");constexpr int BFLAG=1<<30;__device__ __forceinline__ int dyn_pool(int nS,int G){const int d=G*OKC_DYNK;return SKDYN?(d<nS?d:nS):0;}static_assert((1<<RB_A_LOG)==RB_A,"RB_A must be 512");static_assert(OKC_NSF<=7&&OKC_NS<=5,"barrier slots");constexpr int MMAX=384,EMAX=MMAX*8,JMAX=32+EMAX/FT_T+8;constexpr int XP_SK=HD+8;constexpr int KS=256;constexpr int XP_FT=KS+8;constexpr float TWO62=4.611686018427388e18f;struct Params{const uint4*wA;const uint4*sA;const float*gsA;const uint4*wB;const uint4*sB;const float*gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
const unsigned char*wAf;const unsigned char*wBf;const unsigned char*wAu;const unsigned char*wBu;const unsigned char*wAn;const unsigned char*wBn;const unsigned char*wAs;const unsigned char*wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
int*xready;int*doneAs;uint32_t zero;const __nv_bfloat16*x;const int*topk_ids;const float*topk_w;int M,lo,nloc;
  const int* lo_ptr;  // vjmoe (ours): this GPU's first expert, read on device (the layer's local_start tensor)
int*ctr;int*doneA;
  __nv_bfloat16* inter;  // [EMAX, ID]
float*ybuf;float*ss;float*ss1;
 __nv_bfloat16*out;unsigned long long*dbg;
#if OKC_MGNORM || OKC_MGNORM2
const float*mgss;const float*mgw;int mgld;int mgnp;float mgeps;
#endif
};struct Smem{uint32_t lut[256];
#if!OKC_WGS
float red[NRB][NW][32][RED_W];
#else
float red[1][1][1][RED_W];
#endif
#if OKC_WS
uint64_t wse[8],wsrf[8],wsre[8];int wsr[4];
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
int wglast[4];int wcp[JMAX+1];int wcpB[JMAX+1];int jrow[JMAX+1];uint32_t wtot;uint32_t wtotB;
#else
uint64_t bars[12];
#endif
#if OKC_WGS
int wgr[4];
#endif
int seq,fseq,preissued,preissuedB;int fcnt[32];void*xbuf_ptr;int cnt[64],off[64];int wc[NW][32];int jE[JMAX],jS[JMAX],jC[JMAX],forder[JMAX];int njF,njS,unit;int gen;float*ssp;int uslot[8];
int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
int unit_next,unit_next2;
int bfl;          // (bf) this CTA credited the last phase-B unit
signed char eid[EMAX];short ent[EMAX];short pos[EMAX];
#if OKC_T8EARLY
unsigned t8m;
#endif
#if OKC_MGNORM || OKC_MGNORM2
float mgrs[32];
#endif
};__device__ __forceinline__ int muldiv_g(int a,int c,int G,float rG){const int p=a*c;int q=__float2int_rz((float)p*rG);if(q*G>p)--q;else if((q+1)*G<=p)++q;return q;}
#if OKC_MGNORM
__device__ __forceinline__ void mg3_wait(uint64_t*bar){for(int it=0;;++it){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"((uint32_t)__cvta_generic_to_shared(bar)):"memory");if(ok)return;if(it>(1<<22))__trap();}}__device__ __forceinline__ uint32_t mg_nrm2(uint32_t u,float rs,float w0,float w1){const __nv_bfloat162 v=__floats2bfloat162_rn(__uint_as_float(u<<16)*rs*w0,__uint_as_float(u&0xffff0000u)*rs*w1);return*reinterpret_cast<const uint32_t*>(&v);}
#endif
#ifndef OKC_MB2SW
#define OKC_MB2SW 0
#endif
#ifndef OKC_MB2HNW
#define OKC_MB2HNW 0
#endif
#ifndef OKC_MB2PS
#define OKC_MB2PS 64  // (mb2) skinny WS phase-B doneA poll: ns of __nanosleep between polls (production 64; 0 = spin)
#endif
#ifndef OKC_MB2BNB
#define OKC_MB2BNB 0
#endif
#ifndef OKC_MB2PA
#define OKC_MB2PA 4  // (mb2) phase-A gap per job boundary, quarter units
#endif
#ifndef OKC_MB2PB
#define OKC_MB2PB 4  // (mb2) phase-B gap per job boundary, quarter units
#endif
#if OKC_MB2SW
// J x 4R + (J - 1) x P quarter units (a P gap after every job but the last), split evenly (muldiv_g: exact while
__device__ __forceinline__ int mb2_v0(int n,int c,int G,float rG,bool phA){const int R=phA?512:256,P=phA?OKC_MB2PA:OKC_MB2PB,sh=phA?9:8;const int J=n>>sh,L=4*R+P;const int T=J>0?4*n+(J-1)*P:0;const int x=muldiv_g(T,c,G,rG);int j=__float2int_rz((float)x*__fdividef(1.f,(float)L));if(j*L>x)--j;else if((j+1)*L<=x)++j;const int off=x-j*L;return(j<<sh)+(min(off,4*R)>>2);}
#define T8MD(n,c,G,rG,hi)mb2_v0((n),(c),(G),(rG),(hi))
#elif OKC_T8BAL
#else
#define T8MD(n,c,G,rG,hi)muldiv_g((n),(c),(G),(rG))
#endif
__device__ __forceinline__ uint32_t bmul2(uint32_t a,uint32_t b){
 __nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),*reinterpret_cast<__nv_bfloat162*>(&b));return*reinterpret_cast<uint32_t*>(&r);}__device__ __forceinline__ uint32_t bmul2l(uint32_t a,uint32_t b){
 __nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),__low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));return*reinterpret_cast<uint32_t*>(&r);}__device__ __forceinline__ uint32_t bmul2h(uint32_t a,uint32_t b){
 __nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),__high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));return*reinterpret_cast<uint32_t*>(&r);}__device__ __forceinline__ void mma_bf16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ uint4 ldg_stream(const uint4*p){uint4 r;asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));return r;}__device__ __forceinline__ void cp_async16(void*smem,const void*gmem,bool valid){uint32_t s=(uint32_t)__cvta_generic_to_shared(smem);int sz=valid?16:0;asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(s),"l"(gmem),"r"(sz));}__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;\n"::);}template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}
#if OKC_T8EARLY
#define T8LD(ptr)__ldcg(ptr)
#else
#define T8LD(ptr)__ldg(ptr)
#endif
__device__ __forceinline__ unsigned long long gtimer(){unsigned long long t;asm volatile("mov.u64 %0, %globaltimer;":"=l"(t));return t;}
#define DBG(k)do{if(OKC_DEBUG&&TIDX==0&&p.dbg)p.dbg[blockIdx.x*8+(k)]=gtimer();}while(0)
extern __shared__ __align__(16)unsigned char smem_raw[];__device__ __forceinline__ float*ss_cur();__device__ __forceinline__ int ld_acquire(const int*p){int v;asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n":"=r"(v):"l"(p));return v;}__device__ __forceinline__ bool dk_lt(const int*p,int t){
#if OKC_DK2==2
#elif OKC_DK2
#else
return ld_acquire(p)<t;
#endif
}
// a job's counter is zeroed by the CTAs that saw all of its phase-B units credited (every reader of it is past its
constexpr int BF_GEN=0,BF_CNT=4,BF_ERR=8,BF_DB=16,BF_SS=((BF_DB+2*JMAX+3)/4)*4;constexpr int BF_INTS=BF_SS+2*EMAX;__device__ __forceinline__ int*bf_base(const Params&p){return reinterpret_cast<int*>(p.ss1)+EMAX;}__device__ __forceinline__ void bf_fail(const Params&p,int code){asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n"::"l"(bf_base(p)+BF_ERR),"r"(code):"memory");asm volatile("membar.gl;\n":::"memory");__trap();}__device__ __forceinline__ void bf_wait_ge(const Params&p,const int*c,int target,int code){int n=0;while(dk_lt(c,target)){if(++n>OKC_BFWD)bf_fail(p,code);__nanosleep(32);}}__device__ __forceinline__ void dq4(uint32_t q,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){constexpr uint32_t M=0x81C081C0u;r0=q&M;r1=__funnelshift_r(q,q,6)&M;r2=__funnelshift_r(q,q,10)&M;
#if OKC_DQ8
// (mo) DQ8 layout, after lee101/openkernels (Apache-2.0): 7 ALU + 1 IMAD per 8 weights; the masked
r1=__funnelshift_l(q,q,10)&M;r2=__funnelshift_l(q,q,13)&M;r3=((q&0x001B001Bu)*0x1084u)&M;
  return;
#endif
#if OKC_DQ7
r1=(q*16u)&M;r2=__funnelshift_l(q,q,10)&M;r3=((q*64u)&0x80C080C0u)|(__funnelshift_l(q,q,14)&0x01000100u);
  return;
#endif
#if OKC_DQIMAD
r3=((q*16u)&0x81808180u)|(__funnelshift_r(q,q,4)&0x00400040u);
#else
#endif
}
// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params&p,Smem&S);__device__ void route(const Params&p,Smem&S){const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);const int E=p.M*8;const int CH=((E+NW*32-1)/(NW*32))*32;const int i0=warp*CH,i1=min(E,i0+CH);if(tid<NW*32)S.wc[tid>>5][tid&31]=0;
#if OKC_RLOAD&&OKC_WGS
{constexpr int LPT=(EMAX/4+NT-1)/NT;int4 ev[LPT];const int E4=E>>2;
#pragma unroll
for(int k=0;k<LPT;++k){const int i4=tid+k*NT;ev[k]=i4<E4?__ldg(reinterpret_cast<const int4*>(p.topk_ids)+i4):make_int4(0,0,0,0);}
#pragma unroll
for(int k=0;k<LPT;++k){const int i4=tid+k*NT;if(i4<E4){const int v[4]={ev[k].x-__ldg(p.lo_ptr),ev[k].y-__ldg(p.lo_ptr),ev[k].z-__ldg(p.lo_ptr),ev[k].w-__ldg(p.lo_ptr)};char4 c;c.x=(signed char)((v[0]>=0&&v[0]<p.nloc)?v[0]:-1);c.y=(signed char)((v[1]>=0&&v[1]<p.nloc)?v[1]:-1);c.z=(signed char)((v[2]>=0&&v[2]<p.nloc)?v[2]:-1);c.w=(signed char)((v[3]>=0&&v[3]<p.nloc)?v[3]:-1);*reinterpret_cast<char4*>(&S.eid[i4*4])=c;}}}
#else
#pragma unroll 8
for(int i=tid;i<E;i+=NT){int e=T8LD(p.topk_ids+i)-T8LD(p.lo_ptr);S.eid[i]=(signed char)((e>=0&&e<p.nloc)?e:-1);}
#endif
CTA_SYNC();for(int base=i0;base<i1;base+=32){const int i=base+lane;const int e=(i<i1)?(int)S.eid[i]:-1;const unsigned peers=__match_any_sync(0xffffffffu,e);if(e>=0&&lane==__ffs(peers)-1)S.wc[warp][e]+=__popc(peers);}CTA_SYNC();if(warp==0){int c[NW];int tot=0;
#pragma unroll
for(int w=0;w<NW;++w){c[w]=(lane<p.nloc)?S.wc[w][lane]:0;tot+=c[w];}int incl=tot;
#pragma unroll
for(int d=1;d<32;d<<=1){int v=__shfl_up_sync(0xffffffffu,incl,d);if(lane>=d)incl+=v;}int off=incl-tot;S.cnt[lane]=tot;S.off[lane]=off;int o2=off;
#pragma unroll
for(int w=0;w<NW;++w){S.wc[w][lane]=o2;o2+=c[w];}
#if OKC_SPLIT
static_assert(OKC_TINY,"OKC_SPLIT: skinny-only (tiny-style) build");const int nfj=0;const int nsj=(tot+SK_T-1)/SK_T;
#else
const int nfj=tot>SK_T?(tot+FT_T-1)/FT_T:0;const int nsj=(tot>0&&tot<=SK_T)?1:0;
#endif
int fi=nfj,si=nsj;
#pragma unroll
for(int d=1;d<32;d<<=1){int v1=__shfl_up_sync(0xffffffffu,fi,d),v2=__shfl_up_sync(0xffffffffu,si,d);if(lane>=d){fi+=v1;si+=v2;}}const int nfTot=__shfl_sync(0xffffffffu,fi,31),nsTot=__shfl_sync(0xffffffffu,si,31);int fj=fi-nfj,sj=nfTot+si-nsj;for(int q=0;q<nfj;++q){S.jE[fj+q]=lane;S.jS[fj+q]=off+q*FT_T;S.jC[fj+q]=min(FT_T,tot-q*FT_T);}
#if OKC_SPLIT
for(int q=0;q<nsj;++q){S.jE[sj+q]=lane;S.jS[sj+q]=off+q*SK_T;S.jC[sj+q]=min(SK_T,tot-q*SK_T);}
#else
if(nsj){S.jE[sj]=lane;S.jS[sj]=off;S.jC[sj]=tot;}
#endif
if(lane==0){S.njF=nfTot;S.njS=nsTot;}
    __syncwarp();
#if!OKC_WGS
int pos=0;for(int key=FT_T/8;key>=1;--key){for(int f0=0;f0<nfTot;f0+=32){const int f=f0+lane;const bool m=f<nfTot&&((S.jC[f]+7)>>3)==key;const unsigned bal=__ballot_sync(0xffffffffu,m);if(m)S.forder[pos+__popc(bal&((1u<<lane)-1u))]=f;pos+=__popc(bal);}}
#endif
}CTA_SYNC();early_issue(p,S);for(int base=i0;base<i1;base+=32){const int i=base+lane;const int e=(i<i1)?(int)S.eid[i]:-1;const unsigned peers=__match_any_sync(0xffffffffu,e);if(e>=0){const int q=S.wc[warp][e]+__popc(peers&((1u<<lane)-1u));S.ent[q]=(short)i;S.pos[i]=(short)q;}else if(i<i1){S.pos[i]=-1;}
    __syncwarp();
if(e>=0&&lane==__ffs(peers)-1)S.wc[warp][e]+=__popc(peers);
    __syncwarp();
}CTA_SYNC();}template<bool PB>__device__ __forceinline__ void sk_stage_x(const Params&p,const Smem&S,int j, __nv_bfloat16*xs,int nrows){const int tid=TIDX;const int cnt=S.jC[j],st=S.jS[j];const int tot=nrows*(HD/8);
#pragma unroll 4
for(int i=tid;i<tot;i+=NT){int r=i>>9,c=i&511;bool v=r<cnt;const __nv_bfloat16*src;if(PB)src=p.inter+(size_t)(st+(v?r:0))*ID+c*8;else src=p.x+(size_t)(v?(S.ent[st+r]>>3):0)*HD+c*8;cp_async16(xs+r*XP_SK+c*8,src,v);}cp_commit();}__device__ __forceinline__ float probe_q(float v){
#if OKC_PROBE
#else
return v;
#endif
}__device__ __forceinline__ void epi_A(const Params&p,int pstart,int ntok,int tok0,int col,float gsc,const float*r){
#pragma unroll
for(int h=0;h<2;++h){int tk=tok0+h;if(tk<ntok){float gt=r[h]*gsc,up=r[2+h]*gsc;float v=SILU_DIV(gt,1.f+__expf(-gt))*up;st_keep_bf16(p.inter+((size_t)(pstart+tk)*ID+col),__float2bfloat16(probe_q(v)));}}}__device__ __forceinline__ void epi_B(const Params&p,int pstart,int ntok,int tok0,int n0,float gsc,const float*r,float*sq){const float w0=1.f+__bfloat162float(p.normw[n0]),w1=1.f+__bfloat162float(p.normw[n0+8]);
#pragma unroll
for(int h=0;h<2;++h){int tk=tok0+h;float v0=r[h]*gsc*w0,v1=r[2+h]*gsc*w1;sq[h]=v0*v0+v1*v1;if(tk<ntok){st_keep_f32(p.ybuf+((size_t)(pstart+tk)*HD+n0),v0);st_keep_f32(p.ybuf+((size_t)(pstart+tk)*HD+n0+8),v1);}}}__device__ __forceinline__ void ss_reduce_add(const Params&p,int pstart,int ntok,int tok0,float*sq,int g){
#pragma unroll
for(int h=0;h<2;++h){sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],4);sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],8);sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],16);}if(g==0){
#pragma unroll
for(int h=0;h<2;++h)if(tok0+h<ntok)atomicAdd(&ss_cur()[pstart+tok0+h],sq[h]);}}constexpr int UNIT_CODES=32768,UNIT_SC=4096,UNIT_BYTES=UNIT_CODES+UNIT_SC;constexpr int UNIT_G=OKC_S5?UNIT_CODES+3072:UNIT_BYTES;
#if OKC_S5
__device__ __forceinline__ uint32_t s5pair(uint32_t w,int k,uint32_t k16,uint32_t K){uint32_t r;if(k==0){r=(w&0x001F001Fu)*k16+K;
  } else {
#if OKC_S5SH
r=(k==1?(w&0x03E003E0u)>>1:(w&0x7C007C00u)>>6)+K;
#elif OKC_S5HI
#else
#endif
}return r;}constexpr uint32_t S5_K0=0x5C005C00u+(uint32_t)OKC_S5B0*0x00100010u;
#endif
__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
#if OKC_PRMTSC
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word,b)(__byte_perm((word),0u,0x4040u|((b)*0x0101u))*16u+0x5C005C00u)
#define SCDK(word,b,k16)(__byte_perm((word),0u,0x4040u|((b)*0x0101u))*(k16)+0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t*bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(smem_u32(bar)),"r"(count));}__device__ __forceinline__ void mbar_arrive1(uint64_t*bar){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(bar)):"memory");}__device__ __forceinline__ void mbar_wait(uint64_t*bar,uint32_t parity){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"::"r"(smem_u32(bar)),"r"(parity):"memory");
#else
asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"::"r"(smem_u32(bar)),"r"(parity):"memory");
#endif
}
#if OKC_MGNORM2
__device__ __forceinline__ void mg2_rs_load(const Params&p,int t0,float4(&v)[OKC_MGNP/8]){const int lane=TIDX&31;constexpr int H=OKC_MGNP/8;static_assert(OKC_MGNP%8==0,"(mg3) OKC_MGNP: a multiple of 8");const int t=t0+(lane>>1),hq=p.mgnp>>3;const float4*src=reinterpret_cast<const float4*>(p.mgss+(size_t)t*p.mgld)+(lane&1)*hq;
#pragma unroll
for(int k=0;k<H;++k)v[k]=(!(OKC_MG2DBG&2)&&t<p.M&&k<hq)?__ldg(src+k):make_float4(0.f,0.f,0.f,0.f);}__device__ __forceinline__ void mg2_rs_sum(const Params&p,Smem&S,int t0,const float4(&v)[OKC_MGNP/8]){const int lane=TIDX&31;constexpr int H=OKC_MGNP/8;const int t=t0+(lane>>1);
#if OKC_MG2DBG&2
#else
float4 a=v[0];
#pragma unroll
for(int k=1;k<H;++k){a.x+=v[k].x;a.y+=v[k].y;a.z+=v[k].z;a.w+=v[k].w;}float s=(a.x+a.y)+(a.z+a.w);s+=__shfl_xor_sync(0xffffffffu,s,1);if(!(lane&1)&&t<p.M)S.mgrs[t]=rsqrtf(s/(float)HD+p.mgeps);
#endif
}
#endif
template<bool PB>__device__ __forceinline__ void ring_issue(const Params&p,const Smem&S,int v,unsigned char*slot,uint64_t*bar){const int rbs=PB?RB_B:RB_A;const int njF=S.njF;const int j=njF+v/rbs,rb=v-(v/rbs)*rbs;const size_t blk=(size_t)S.jE[j]*rbs+rb;const unsigned char*src=(PB?p.wBu:p.wAu)+blk*(size_t)UNIT_G;
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&OKC_USE_TMA
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(UNIT_G):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX" [%0], [%1], %2, [%3]" L2H_OPERAND";\n"::"r"(smem_u32(slot)),"l"(src),"r"(UNIT_G),"r"(smem_u32(bar))L2H_ARG:"memory");
#else
for(int i=TIDX;i<UNIT_G/16;i+=NT)asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(smem_u32(slot+i*16)),"l"(src+i*16));asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(smem_u32(bar)):"memory");
#endif
}template<bool PB>__device__ __forceinline__ void ring_issue_all(const Params&p,const Smem&S,int v,unsigned char*slot,uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&OKC_USE_TMA
if(TIDX==0)ring_issue<PB>(p,S,v,slot,bar);
#else
ring_issue<PB>(p,S,v,slot,bar);
#endif
}template<bool PB>__device__ __forceinline__ void load_x_regs(const Params&p,const Smem&S,int j,int lane,int warp,uint4(&x)[2*NCH]){const int g=lane>>2,t=lane&3;const int cnt=S.jC[j],st=S.jS[j];{const int r=g;if(r<cnt){const __nv_bfloat16*row;if(PB)row=p.inter+(size_t)(st+r)*ID;else row=p.x+(size_t)(S.ent[st+r]>>3)*HD;const uint4*src=reinterpret_cast<const uint4*>(row+warp*(64*NCH)+16*t);
#pragma unroll
for(int c=0;c<NCH;++c){x[2*c]=PB?__ldcg(src+c*8):__ldg(src+c*8);x[2*c+1]=PB?__ldcg(src+c*8+1):__ldg(src+c*8+1);}
#if OKC_MGNORM && OKC_WS
      if (!PB) {  // (mg3) the pre-expert norm of this row's K slice, OKC_MGG words of x at a time: weights from smem, each
const float rs=S.mgrs[S.ent[st+r]>>3];const float*wrow=S.mgw+warp*(64*NCH)+16*t;uint32_t dep=0u;
#pragma unroll
for(int c0=0;c0<2*NCH;c0+=OKC_MGG){const float4*wq=reinterpret_cast<const float4*>(wrow+(dep&p.zero));
#pragma unroll
for(int c=c0;c<c0+OKC_MGG;++c){const float4 a=wq[(c>>1)*16+(c&1)*2],b=wq[(c>>1)*16+(c&1)*2+1];x[c].x=mg_nrm2(x[c].x,rs,a.x,a.y);x[c].y=mg_nrm2(x[c].y,rs,a.z,a.w);x[c].z=mg_nrm2(x[c].z,rs,b.x,b.y);x[c].w=mg_nrm2(x[c].w,rs,b.z,b.w);}dep=x[c0+OKC_MGG-1].w;}}
#endif
    } else {
#pragma unroll
for(int c=0;c<2*NCH;++c)x[c]=make_uint4(0,0,0,0);}}}constexpr int X1P=512+8;template<bool PB>__device__ __forceinline__ void load_x1_smem(const Params&p,const Smem&S,int j,int lane,int warp,
 __nv_bfloat16*x1s){const int cnt=S.jC[j],st=S.jS[j];for(int i=lane;i<8*64;i+=32){const int r=i>>6,c=i&63;uint4 v=make_uint4(0,0,0,0);if(8+r<cnt){const __nv_bfloat16*row=PB?p.inter+(size_t)(st+8+r)*ID:p.x+(size_t)(S.ent[st+8+r]>>3)*HD;const uint4*src=reinterpret_cast<const uint4*>(row+warp*512)+c;v=PB?__ldcg(src):__ldg(src);}*reinterpret_cast<uint4*>(x1s+r*X1P+c*8)=v;}
  __syncwarp();
}
#if SKDYN
template<bool PB>__device__ void skinny_ring(const Params&p,Smem&S,int v0,int v1,unsigned char*ring,uint64_t*bars,int&seq,
 __nv_bfloat16*x1base,bool cpf_ok,int cB0,int cBn,int nSall,int poolBase){const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);const uint32_t k16=16u+p.zero;(void)k16;const int rbs=PB?RB_B:RB_A;const int njF=S.njF;const int nU=v1-v0;const int rsh=PB?RB_B_LOG:RB_A_LOG;const int seq0=seq;
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if(tid==0)asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
int preB=0;const bool cpf=OKC_CPF&&!PB&&cpf_ok;const int v0B=cB0,nB=cBn;const int pre=PB?S.preissuedB:S.preissued;int snext=v0+pre,pend=-2,jdmin=1<<30,jdmax=-1;bool exh=poolBase>=nSall;int*pctr=p.ctr+(PB?1:0);auto take=[&]()->int{if(snext<v1)return snext++;if(exh)return-1;const int cl=pend>=0?pend:atomicAdd(pctr,1);const int v=poolBase+cl;if(v>=nSall){exh=true;pend=-2;return-1;}pend=atomicAdd(pctr,1);if(!PB){const int jj=njF+(v>>rsh);S.dync[jj]+=1;jdmin=min(jdmin,jj);jdmax=max(jdmax,jj);}return v;};auto refill=[&](int sl){const int v=take();if(v>=0){ring_issue<PB>(p,S,v,ring+sl*UNIT_BYTES,bars+sl);S.uslot[sl]=v;}else if(cpf&&preB<nB){ring_issue<true>(p,S,v0B+preB,ring+sl*UNIT_BYTES,bars+sl);S.uslot[sl]=BFLAG|(v0B+preB);++preB;
    } else {
S.uslot[sl]=-1;}};if(tid==0)for(int i=pre;i<OKC_NS;++i){const int sl=(seq0+i)%OKC_NS;if(i<nU){ring_issue<PB>(p,S,v0+i,ring+sl*UNIT_BYTES,bars+sl);++snext;}else refill(sl);}if(nU<OKC_NS)CTA_SYNC();uint4 x0[2*NCH];int curj=-1;bool two=false;
 __nv_bfloat16*x1s=x1base+warp*8*X1P;float nwc0=0.f,nwc1=0.f;
#if OKC_EPI4
#else
const int egg=(tid&31)>>2;
#endif
if(PB&&tid<128){const int u0=nU>0?v0:(S.uslot[seq0%OKC_NS]&~BFLAG);const int rbq=(u0<0?0:u0)&(rbs-1);nwc0=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg));nwc1=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg+8));}int nproc=0;for(int i=0;;++i){int v;if(i<nU){v=v0+i;
    } else {
v=S.uslot[(seq0+i)%OKC_NS];if(v<0||(!PB&&(v&BFLAG)))break;v&=~BFLAG;}const int j=njF+(v>>rsh),rb=v&(rbs-1);float nwn0=0.f,nwn1=0.f;int vn=-1;if(PB)vn=i+1<nU?v+1:S.uslot[(seq0+i+1)%OKC_NS];if(PB&&tid<128&&vn>=0){const int rbq=(vn&~BFLAG)&(rbs-1);nwn0=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg));nwn1=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg+8));}
if(j!=curj){curj=j;two=(OKC_SKT>8)&&S.jC[j]>8;if(PB){if(lane==0){while(dk_lt(p.doneA+j,RB_A))__nanosleep(64);}
        __syncwarp();
}load_x_regs<PB>(p,S,j,lane,warp,x0);if(two)load_x1_smem<PB>(p,S,j,lane,warp,x1s);}const int sl=(seq0+i)%OKC_NS;const uint32_t par=(uint32_t)(((seq0+i)/OKC_NS)&1);
#if!OKC_NOLOAD
mbar_wait(bars+sl,par);
#else
#endif
const unsigned char*slot=ring+sl*UNIT_BYTES;
#if OKC_NW==16
const uint2 sc2=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(warp>>1)*512+lane*16+(warp&1)*8);const uint4 sc=make_uint4(sc2.x,sc2.y,0u,0u);
#else
#endif
float acc[4]={0.f,0.f,0.f,0.f},acc2[4]={0.f,0.f,0.f,0.f};
 const __nv_bfloat16*x1r=x1s+(lane>>2)*X1P+16*(lane&3);
#if!OKC_NOCOMPUTE
#pragma unroll
for(int c=0;c<NCH;++c){const uint4 w=*reinterpret_cast<const uint4*>(slot+(warp*NCH+c)*512+lane*16);
#if OKC_PRMTSC
const uint32_t swd=c<4?(c<2?sc.x:sc.y):(c<6?sc.z:sc.w);
#if OKC_SKSC2
#else
const uint32_t sg=SCDK(swd,(c&1)*2,k16),sg8=SCDK(swd,(c&1)*2+1,k16);
#define MULG(r)bmul2((r),sg)
#define MULG8(r)bmul2((r),sg8)
#endif
#else
#endif
const uint32_t ww[4]={w.x,w.y,w.z,w.w};const uint32_t b[8]={x0[2*c].x,x0[2*c].y,x0[2*c].z,x0[2*c].w,x0[2*c+1].x,x0[2*c+1].y,x0[2*c+1].z,x0[2*c+1].w};if(!two){
#pragma unroll
for(int st=0;st<4;++st){uint32_t r0,r1,r2,r3;dq4(ww[st],r0,r1,r2,r3);
#if OKC_NACC==4
#elif OKC_TWOACC
mma_bf16((st&1)?acc2:acc,MULG(r0),MULG8(r1),MULG(r2),MULG8(r3),b[2*st],b[2*st+1]);
#else
#endif
}
      } else {
const uint4 c0=*reinterpret_cast<const uint4*>(x1r+c*64);const uint4 c1=*reinterpret_cast<const uint4*>(x1r+c*64+8);const uint32_t bb[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w};
#pragma unroll
for(int st=0;st<4;++st){uint32_t r0,r1,r2,r3;dq4(ww[st],r0,r1,r2,r3);const uint32_t a0=MULG(r0),a1=MULG8(r1),a2=MULG(r2),a3=MULG8(r3);mma_bf16(acc,a0,a1,a2,a3,b[2*st],b[2*st+1]);mma_bf16(acc2,a0,a1,a2,a3,bb[2*st],bb[2*st+1]);}}}
#endif
#undef MULG
#undef MULG8
#if OKC_NACC==4
#elif OKC_TWOACC
if(!two){acc[0]+=acc2[0];acc[1]+=acc2[1];acc[2]+=acc2[2];acc[3]+=acc2[3];}
#endif
float*rd=&S.red[i&1][warp][lane][0];*reinterpret_cast<float4*>(rd)=make_float4(acc[0],acc[1],acc[2],acc[3]);
CTA_SYNC();
    if (tid == 0) {
if(i+OKC_NS<nU){ring_issue<PB>(p,S,v+OKC_NS,ring+sl*UNIT_BYTES,bars+sl);++snext;}else refill(sl);}
#if OKC_BEPI
{
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
const int hw=tid>>5,h=hw>>2,tt=hw&3,gg=(tid>>2)&7,q=tid&3;const int ln=gg*4+tt;const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int ntiles=two?2:1;for(int nt=0;nt<ntiles;++nt){const int kk=nt*4+h+((q&2)?2:0);const int w0=(q&1)*4;float v=S.red[i&1][w0][ln][kk]+S.red[i&1][w0+1][ln][kk]+S.red[i&1][w0+2][ln][kk]+S.red[i&1][w0+3][ln][kk];v+=__shfl_xor_sync(0xffffffffu,v,1);const float s1=__shfl_xor_sync(0xffffffffu,v,2);const float s0=v;const int tk=nt*8+2*tt+h;if(!PB){if(q==0&&tk<cnt){const float gsc=p.gsA[ce]*TWO62;const float gt=s0*gsc,up=s1*gsc;st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}
        } else {
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;const float v0f=s0*gsc*(1.f+__bfloat162float(p.normw[n0])),v1f=s1*gsc*(1.f+__bfloat162float(p.normw[n0+8]));float sq=v0f*v0f+v1f*v1f;if(q==0&&tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);sq+=__shfl_xor_sync(0xffffffffu,sq,16);if(q==0&&gg==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}}
#elif OKC_EPI4
if(tid<128){const int half=(tid>>4)&1;const int o=(tid>>5)*16+(tid&15);const int h=o>>5,ln=o&31;const int gg=ln>>2,tt=ln&3;float s0=0.f,s1=0.f;
#pragma unroll
for(int k=0;k<NW/2;++k){const float*q=&S.red[i&1][half*(NW/2)+k][ln][0];s0+=q[h];s1+=q[2+h];}s0+=__shfl_xor_sync(0xffffffffu,s0,16);s1+=__shfl_xor_sync(0xffffffffu,s1,16);const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int tk=2*tt+h;if(!PB){if(half==0&&tk<cnt){const float gsc=p.gsA[ce]*TWO62;const float gt=s0*gsc,up=s1*gsc;st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}
      } else {
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;const float v0f=s0*gsc*nwc0,v1f=s1*gsc*nwc1;float sq=v0f*v0f+v1f*v1f;if(half==0&&tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);if(half==0&&(tid&12)==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}
#else
if(tid<(two?128:64)){const int nt=tid>>6,h=(tid>>5)&1,ln=tid&31;const int gg=ln>>2,tt=ln&3;float s0=0.f,s1=0.f;
#pragma unroll
for(int ww=0;ww<NW;++ww){const float*q=&S.red[i&1][ww][ln][nt*4];s0+=q[h];s1+=q[2+h];}const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int tk=nt*8+2*tt+h;if(!PB){if(tk<cnt){const float gsc=p.gsA[ce]*TWO62;const float gt=s0*gsc,up=s1*gsc;st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}
      } else {
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;const float v0f=s0*gsc*nwc0,v1f=s1*gsc*nwc1;float sq=v0f*v0f+v1f*v1f;if(tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);sq+=__shfl_xor_sync(0xffffffffu,sq,16);if(gg==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}
#endif
nwc0=nwn0;nwc1=nwn1;++nproc;}seq=seq0+nproc;if(!PB){
    __threadfence();
CTA_SYNC();
    if (tid == 0) {
if(nU>0){const int jf=njF+(v0>>rsh),jl=njF+((v1-1)>>rsh);for(int jj=jf;jj<=jl;++jj){const int a=max(v0,(jj-njF)*rbs),b=min(v1,(jj-njF+1)*rbs);atomicAdd(p.doneA+jj,b-a);}}for(int jj=jdmin;jj<=jdmax;++jj){const int k=S.dync[jj];if(k){atomicAdd(p.doneA+jj,k);S.dync[jj]=0;}}}}if(!PB&&tid==0)S.preissuedB=preB;if(PB&&tid==0)S.preissuedB=0;CTA_SYNC();}
#else
template<bool PB>__device__ void skinny_ring(const Params&p,Smem&S,int v0,int v1,unsigned char*ring,uint64_t*bars,int&seq,
 __nv_bfloat16*x1base,bool cpf_ok,int cB0,int cBn,int nSall,int poolBase){const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);const uint32_t k16=16u+p.zero;(void)k16;const int rbs=PB?RB_B:RB_A;const int njF=S.njF;const int nU=v1-v0;if(nU<=0)return;const int seq0=seq;
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if(tid==0)asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
int preB=0;const bool cpf=OKC_CPF&&!PB&&cpf_ok;const int v0B=cB0,nB=cBn;const int pre=PB?S.preissuedB:S.preissued;for(int i=pre;i<OKC_NS;++i){const int sl=(seq0+i)%OKC_NS;if(i<nU)ring_issue_all<PB>(p,S,v0+i,ring+sl*UNIT_BYTES,bars+sl);else if(cpf&&i-nU<nB){ring_issue_all<true>(p,S,v0B+(i-nU),ring+sl*UNIT_BYTES,bars+sl);++preB;}}uint4 x0[2*NCH];int curj=-1;bool two=false;
 __nv_bfloat16*x1s=x1base+warp*8*X1P;float nwc0=0.f,nwc1=0.f;
#if OKC_EPI4
#else
const int egg=(tid&31)>>2;
#endif
if(PB&&tid<128){const int rbq=v0%rbs;nwc0=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg));nwc1=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg+8));}for(int i=0;i<nU;++i){const int v=v0+i;const int j=njF+v/rbs,rb=v-(v/rbs)*rbs;float nwn0=0.f,nwn1=0.f;if(PB&&tid<128&&i+1<nU){const int rbq=(v+1)%rbs;nwn0=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg));nwn1=1.f+__bfloat162float(__ldg(p.normw+rbq*16+egg+8));}
if(j!=curj){curj=j;two=(OKC_SKT>8)&&S.jC[j]>8;if(PB){if(lane==0){while(dk_lt(p.doneA+j,RB_A))__nanosleep(64);}
        __syncwarp();
}load_x_regs<PB>(p,S,j,lane,warp,x0);if(two)load_x1_smem<PB>(p,S,j,lane,warp,x1s);}const int sl=(seq0+i)%OKC_NS;const uint32_t par=(uint32_t)(((seq0+i)/OKC_NS)&1);
#if!OKC_NOLOAD
mbar_wait(bars+sl,par);
#else
#endif
const unsigned char*slot=ring+sl*UNIT_BYTES;
#if OKC_NW==16
const uint2 sc2=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(warp>>1)*512+lane*16+(warp&1)*8);const uint4 sc=make_uint4(sc2.x,sc2.y,0u,0u);
#else
const uint4 sc=*reinterpret_cast<const uint4*>(slot+UNIT_CODES+warp*512+lane*16);
#endif
float acc[4]={0.f,0.f,0.f,0.f},acc2[4]={0.f,0.f,0.f,0.f};
#if OKC_NACC==4
float acc3[4]={0.f,0.f,0.f,0.f},acc4[4]={0.f,0.f,0.f,0.f};
#endif
 const __nv_bfloat16*x1r=x1s+(lane>>2)*X1P+16*(lane&3);
#if!OKC_NOCOMPUTE
#pragma unroll
for(int c=0;c<NCH;++c){const uint4 w=*reinterpret_cast<const uint4*>(slot+(warp*NCH+c)*512+lane*16);
#if OKC_PRMTSC
const uint32_t swd=c<4?(c<2?sc.x:sc.y):(c<6?sc.z:sc.w);
#if OKC_SKSC2
#else
const uint32_t sg=SCDK(swd,(c&1)*2,k16),sg8=SCDK(swd,(c&1)*2+1,k16);
#define MULG(r)bmul2((r),sg)
#define MULG8(r)bmul2((r),sg8)
#endif
#else
#endif
const uint32_t ww[4]={w.x,w.y,w.z,w.w};const uint32_t b[8]={x0[2*c].x,x0[2*c].y,x0[2*c].z,x0[2*c].w,x0[2*c+1].x,x0[2*c+1].y,x0[2*c+1].z,x0[2*c+1].w};if(!two){
#pragma unroll
for(int st=0;st<4;++st){uint32_t r0,r1,r2,r3;dq4(ww[st],r0,r1,r2,r3);
#if OKC_NACC==4
mma_bf16(st==0?acc:st==1?acc2:st==2?acc3:acc4,MULG(r0),MULG8(r1),MULG(r2),MULG8(r3),b[2*st],b[2*st+1]);
#elif OKC_TWOACC
mma_bf16((st&1)?acc2:acc,MULG(r0),MULG8(r1),MULG(r2),MULG8(r3),b[2*st],b[2*st+1]);
#else
#endif
}
      } else {
const uint4 c0=*reinterpret_cast<const uint4*>(x1r+c*64);const uint4 c1=*reinterpret_cast<const uint4*>(x1r+c*64+8);const uint32_t bb[8]={c0.x,c0.y,c0.z,c0.w,c1.x,c1.y,c1.z,c1.w};
#pragma unroll
for(int st=0;st<4;++st){uint32_t r0,r1,r2,r3;dq4(ww[st],r0,r1,r2,r3);const uint32_t a0=MULG(r0),a1=MULG8(r1),a2=MULG(r2),a3=MULG8(r3);mma_bf16(acc,a0,a1,a2,a3,b[2*st],b[2*st+1]);mma_bf16(acc2,a0,a1,a2,a3,bb[2*st],bb[2*st+1]);}}}
#endif
#undef MULG
#undef MULG8
#if OKC_NACC==4
if(!two){
#pragma unroll
for(int k=0;k<4;++k)acc[k]+=acc2[k]+acc3[k]+acc4[k];}
#elif OKC_TWOACC
if(!two){acc[0]+=acc2[0];acc[1]+=acc2[1];acc[2]+=acc2[2];acc[3]+=acc2[3];}
#endif
float*rd=&S.red[i&1][warp][lane][0];*reinterpret_cast<float4*>(rd)=make_float4(acc[0],acc[1],acc[2],acc[3]);
CTA_SYNC();
#if!OKC_NOLOAD
if(i+OKC_NS<nU)ring_issue_all<PB>(p,S,v+OKC_NS,ring+sl*UNIT_BYTES,bars+sl);else if(cpf&&i+OKC_NS-nU<nB){ring_issue_all<true>(p,S,v0B+(i+OKC_NS-nU),ring+sl*UNIT_BYTES,bars+sl);++preB;}
#endif
#if OKC_BEPI
{
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
const int hw=tid>>5,h=hw>>2,tt=hw&3,gg=(tid>>2)&7,q=tid&3;const int ln=gg*4+tt;const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int ntiles=two?2:1;for(int nt=0;nt<ntiles;++nt){const int kk=nt*4+h+((q&2)?2:0);const int w0=(q&1)*4;float v=S.red[i&1][w0][ln][kk]+S.red[i&1][w0+1][ln][kk]+S.red[i&1][w0+2][ln][kk]+S.red[i&1][w0+3][ln][kk];v+=__shfl_xor_sync(0xffffffffu,v,1);const float s1=__shfl_xor_sync(0xffffffffu,v,2);const float s0=v;const int tk=nt*8+2*tt+h;if(!PB){if(q==0&&tk<cnt){const float gsc=p.gsA[ce]*TWO62;const float gt=s0*gsc,up=s1*gsc;st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}
        } else {
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;const float v0f=s0*gsc*(1.f+__bfloat162float(p.normw[n0])),v1f=s1*gsc*(1.f+__bfloat162float(p.normw[n0+8]));float sq=v0f*v0f+v1f*v1f;if(q==0&&tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);sq+=__shfl_xor_sync(0xffffffffu,sq,16);if(q==0&&gg==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}}
#elif OKC_EPI4
if(tid<128){const int half=(tid>>4)&1;const int o=(tid>>5)*16+(tid&15);const int h=o>>5,ln=o&31;const int gg=ln>>2,tt=ln&3;float s0=0.f,s1=0.f;
#pragma unroll
for(int k=0;k<NW/2;++k){const float*q=&S.red[i&1][half*(NW/2)+k][ln][0];s0+=q[h];s1+=q[2+h];}s0+=__shfl_xor_sync(0xffffffffu,s0,16);s1+=__shfl_xor_sync(0xffffffffu,s1,16);const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int tk=2*tt+h;if(!PB){if(half==0&&tk<cnt){const float gsc=p.gsA[ce]*TWO62;const float gt=s0*gsc,up=s1*gsc;st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}
      } else {
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;const float v0f=s0*gsc*nwc0,v1f=s1*gsc*nwc1;float sq=v0f*v0f+v1f*v1f;if(half==0&&tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);if(half==0&&(tid&12)==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}
#else
if(tid<(two?128:64)){const int nt=tid>>6,h=(tid>>5)&1,ln=tid&31;const int gg=ln>>2,tt=ln&3;float s0=0.f,s1=0.f;
#pragma unroll
for(int ww=0;ww<NW;++ww){const float*q=&S.red[i&1][ww][ln][nt*4];s0+=q[h];s1+=q[2+h];}const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int tk=nt*8+2*tt+h;if(!PB){if(tk<cnt){const float gsc=p.gsA[ce]*TWO62;const float gt=s0*gsc,up=s1*gsc;st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}
      } else {
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;const float v0f=s0*gsc*nwc0,v1f=s1*gsc*nwc1;float sq=v0f*v0f+v1f*v1f;if(tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);sq+=__shfl_xor_sync(0xffffffffu,sq,16);if(gg==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}
#endif
nwc0=nwn0;nwc1=nwn1;}
#if OKC_NOLOAD
#else
seq=seq0+nU;
#endif
if(!PB){
    __threadfence();
CTA_SYNC();
    if (tid == 0) {
const int jf=njF+v0/rbs,jl=njF+(v1-1)/rbs;for(int jj=jf;jj<=jl;++jj){const int a=max(v0,(jj-njF)*rbs),b=min(v1,(jj-njF+1)*rbs);atomicAdd(p.doneA+jj,b-a);}}}if(!PB&&tid==0)S.preissuedB=preB;if(PB&&tid==0)S.preissuedB=0;CTA_SYNC();}
#endif
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
constexpr int NSF=OKC_NSF;template<bool PB>__device__ __forceinline__ void fat_issue(const Params&p,int e,int ub,int ks,unsigned char*slot,uint64_t*bar,bool nat=false){const int nub=PB?UB_B:UB_A;const unsigned char*src=(nat?(PB?p.wBn:p.wAn):(PB?p.wBf:p.wAf))+(((size_t)e*nub+ub)*16+ks)*(size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&OKC_USE_TMA
if(TIDX==0){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(UNIT_BYTES):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX" [%0], [%1], %2, [%3]" L2H_OPERAND";\n"::"r"(smem_u32(slot)),"l"(src),"r"(UNIT_BYTES),"r"(smem_u32(bar))L2H_ARG:"memory");}
#else
for(int i=TIDX;i<UNIT_BYTES/16;i+=NT)asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(smem_u32(slot+i*16)),"l"(src+i*16));asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr){return(uint64_t)((saddr>>4)&0x3FFF)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|(1ull<<62);}__device__ __forceinline__ void wg_pin(uint32_t&a,uint32_t&b,uint32_t&c,uint32_t&d){asm volatile("":"+r"(a),"+r"(b),"+r"(c),"+r"(d));}__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr,uint32_t lbo,uint32_t sbo){return(uint64_t)((saddr>>4)&0x3FFF)|((uint64_t)((lbo>>4)&0x3FFF)<<16)|((uint64_t)((sbo>>4)&0x3FFF)<<32);}
// (a C-level {lo + o, hi} rebuild made it re-materialize the high word next to every add).
__device__ __forceinline__ uint64_t dk_lo_add(uint64_t d,uint32_t o){uint64_t r;asm("{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, %1;\nadd.u32 lo, lo, %2;\nmov.b64 %0, {lo, hi};\n}\n":"=l"(r):"l"(d),"r"(o));return r;}__device__ __forceinline__ void wg_fence(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wg_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}template<int N>__device__ __forceinline__ void wg_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");}template<int NTT>struct WG;template<>struct WG<1>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 ""{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<2>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<3>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<4>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<5>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<6>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<7>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};template<>struct WG<8>{static __device__ __forceinline__ void mma(float(&acc)[FT_T/8][4],uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n""wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n":"+f"(acc[0][0]),"+f"(acc[0][1]),"+f"(acc[0][2]),"+f"(acc[0][3]),"+f"(acc[1][0]),"+f"(acc[1][1]),"+f"(acc[1][2]),"+f"(acc[1][3]),"+f"(acc[2][0]),"+f"(acc[2][1]),"+f"(acc[2][2]),"+f"(acc[2][3]),"+f"(acc[3][0]),"+f"(acc[3][1]),"+f"(acc[3][2]),"+f"(acc[3][3]),"+f"(acc[4][0]),"+f"(acc[4][1]),"+f"(acc[4][2]),"+f"(acc[4][3]),"+f"(acc[5][0]),"+f"(acc[5][1]),"+f"(acc[5][2]),"+f"(acc[5][3]),"+f"(acc[6][0]),"+f"(acc[6][1]),"+f"(acc[6][2]),"+f"(acc[6][3]),"+f"(acc[7][0]),"+f"(acc[7][1]),"+f"(acc[7][2]),"+f"(acc[7][3]),"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3):"l"(desc));
#endif
}};
// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
template<int NTT>__device__ __forceinline__ void fat_compute_wg(const Smem&S,const unsigned char*slot,const __nv_bfloat16*xs,int warp,int lane,float(&acc0)[FT_T/8][4],float(&acc1)[FT_T/8][4],uint32_t zero){const int g=lane>>2;const uint32_t xb=smem_u32(xs);uint32_t A[2][8][4];
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
for(int cc=0;cc<4;++cc){const int sb=cc&1;const uint4 w0=*reinterpret_cast<const uint4*>(slot+((warp*4+cc)*32+lane)*16);const uint4 w1=*reinterpret_cast<const uint4*>(slot+(((warp+8)*4+cc)*32+lane)*16);const uint2 sc0=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+((warp*4+cc)*8+g)*8);const uint2 sc1=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(((warp+8)*4+cc)*8+g)*8);
#pragma unroll
for(int st=0;st<4;++st){
#if OKC_WGALU
const uint32_t K92=0x6D806D80u;const uint32_t p0=bmul2(bmul2((__byte_perm(sc0.x,sc0.y,0x0400u|st|((st+4)<<8))&0x00FF00FFu)<<4,K92),K92);const uint32_t p1=bmul2(bmul2((__byte_perm(sc1.x,sc1.y,0x0400u|st|((st+4)<<8))&0x00FF00FFu)<<4,K92),K92);
#if OKC_FTSC2
#else
const uint32_t sg0=__byte_perm(p0,p0,0x1010u),sg80=__byte_perm(p0,p0,0x3232u);const uint32_t sg1=__byte_perm(p1,p1,0x1010u),sg81=__byte_perm(p1,p1,0x3232u);
#define FMG0(r)bmul2((r),sg0)
#define FMG80(r)bmul2((r),sg80)
#define FMG1(r)bmul2((r),sg1)
#define FMG81(r)bmul2((r),sg81)
#endif
#else
#endif
uint32_t r0,r1,r2,r3,q0,q1,q2,q3;dq4((&w0.x)[st],r0,r1,r2,r3);dq4((&w1.x)[st],q0,q1,q2,q3);A[sb][2*st][0]=FMG0(r0);A[sb][2*st][1]=FMG80(r1);A[sb][2*st][2]=FMG0(r2);A[sb][2*st][3]=FMG80(r3);A[sb][2*st+1][0]=FMG1(q0);A[sb][2*st+1][1]=FMG81(q1);A[sb][2*st+1][2]=FMG1(q2);A[sb][2*st+1][3]=FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
}wg_fence();
#pragma unroll
for(int st=0;st<4;++st){const uint64_t dk=wg_desc_sw128(xb+cc*8192+st*32);WG<NTT>::mma(acc0,A[sb][2*st][0],A[sb][2*st][1],A[sb][2*st][2],A[sb][2*st][3],dk);WG<NTT>::mma(acc1,A[sb][2*st+1][0],A[sb][2*st+1][1],A[sb][2*st+1][2],A[sb][2*st+1][3],dk);}wg_commit();if(cc>=1){wg_wait<1>();
#pragma unroll
for(int k=0;k<8;++k)keep^=A[sb^1][k][0]^A[sb^1][k][1]^A[sb^1][k][2]^A[sb^1][k][3];}}wg_wait<0>();
#pragma unroll
for(int k=0;k<8;++k)keep^=A[1][k][0]^A[1][k][1]^A[1][k][2]^A[1][k][3];acc0[0][0]+=__uint_as_float(keep&zero);}template<int NTT>__device__ __forceinline__ void fat_compute(const Smem&S,const unsigned char*slot,const __nv_bfloat16*xs,int warp,int lane,float(&acc0)[FT_T/8][4],float(&acc1)[FT_T/8][4]){const int g=lane>>2,t=lane&3;const uint2 sc0=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+(warp*32+lane)*8);
#if OKC_NW==8
const uint2 sc1=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+((warp+8)*32+lane)*8);
#endif
#pragma unroll
for(int cc=0;cc<4;++cc){const uint4 w0=*reinterpret_cast<const uint4*>(slot+((warp*4+cc)*32+lane)*16);
#if OKC_NW==8
const uint4 w1=*reinterpret_cast<const uint4*>(slot+(((warp+8)*4+cc)*32+lane)*16);
#endif
#if OKC_PRMTSC
const uint32_t sg0=SCD(cc<2?sc0.x:sc0.y,(cc&1)*2),sg80=SCD(cc<2?sc0.x:sc0.y,(cc&1)*2+1);
#if OKC_NW==8
const uint32_t sg1=SCD(cc<2?sc1.x:sc1.y,(cc&1)*2),sg81=SCD(cc<2?sc1.x:sc1.y,(cc&1)*2+1);
#endif
#else
#endif
 const __nv_bfloat16*xr=xs+g*XP_FT+cc*64+16*t;
#pragma unroll
for(int sp=0;sp<2;++sp){uint32_t a0[2][4],a1[2][4];(void)a1;
#pragma unroll
for(int h=0;h<2;++h){const int s2=2*sp+h;uint32_t r0,r1,r2,r3;dq4((&w0.x)[s2],r0,r1,r2,r3);a0[h][0]=bmul2(r0,sg0);a0[h][1]=bmul2(r1,sg80);a0[h][2]=bmul2(r2,sg0);a0[h][3]=bmul2(r3,sg80);
#if OKC_NW==8
dq4((&w1.x)[s2],r0,r1,r2,r3);a1[h][0]=bmul2(r0,sg1);a1[h][1]=bmul2(r1,sg81);a1[h][2]=bmul2(r2,sg1);a1[h][3]=bmul2(r3,sg81);
#endif
}
#pragma unroll
for(int nt=0;nt<NTT;++nt){const uint4 bv=*reinterpret_cast<const uint4*>(xr+nt*8*XP_FT+8*sp);mma_bf16(acc0[nt],a0[0][0],a0[0][1],a0[0][2],a0[0][3],bv.x,bv.y);
#if OKC_NW==8
mma_bf16(acc1[nt],a1[0][0],a1[0][1],a1[0][2],a1[0][3],bv.x,bv.y);
#endif
mma_bf16(acc0[nt],a0[1][0],a0[1][1],a0[1][2],a0[1][3],bv.z,bv.w);
#if OKC_NW==8
mma_bf16(acc1[nt],a1[1][0],a1[1][1],a1[1][2],a1[1][3],bv.z,bv.w);
#endif
}}}}template<bool PB,bool BIG>__device__ __forceinline__ void fat_stream(const Params&p,Smem&S, __nv_bfloat16*xbuf,int nF,int ubs){const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);const int g=lane>>2,t=lane&3;int*ctr=p.ctr+(PB?1:0);unsigned char*ring=reinterpret_cast<unsigned char*>(xbuf);uint64_t*fb=S.bars+5;
 __nv_bfloat16*xs0=reinterpret_cast<__nv_bfloat16*>(ring+NSF*UNIT_BYTES);constexpr int NKS=HD/KS;
#if OKC_FATSTATIC
int u=blockIdx.x;(void)ctr;
#else
#endif
if(u>=nF)return;constexpr int UBS=PB?UB_B:UB_A;(void)ubs;auto job_of=[&](int uu,int&j,int&ub){const int jq=uu/UBS;ub=uu-jq*UBS;j=S.forder[jq];};auto wait_A=[&](int j){if(PB){if(tid==0){while(dk_lt(p.doneA+j,UB_A))__nanosleep(64);}CTA_SYNC();}};
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
auto is_nat=[&](int j){return BIG&&OKC_WGMIN<=8&&((S.jC[j]+7)>>3)>=OKC_WGMIN;};
#else
auto is_nat=[&](int j){(void)j;return false;};
#endif
auto stage_x=[&](int j,int ks,int xsl){const int cnt=S.jC[j],st=S.jS[j];const int ntl=(cnt+7)>>3;const int nrow=ntl*8;
 __nv_bfloat16*xs=xs0+xsl*(FT_T*XP_FT);const int per=nrow*(KS/8);if(is_nat(j)){unsigned char*xsb=reinterpret_cast<unsigned char*>(xs);for(int i=tid;i<per;i+=NT){const int r=i>>5,ch=i&31;const bool v=r<cnt;const __nv_bfloat16*src;if(PB)src=p.inter+(size_t)(st+(v?r:0))*ID+ks*KS+ch*8;else src=p.x+(size_t)(v?(S.ent[st+r]>>3):0)*HD+ks*KS+ch*8;cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb+(ch>>3)*8192+r*128+(((ch&7)^(r&7))<<4)),src,v);}
    } else {
for(int i=tid;i<per;i+=NT){int r=i/(KS/8),c=i-r*(KS/8);bool v=r<cnt;const __nv_bfloat16*src;if(PB)src=p.inter+(size_t)(st+(v?r:0))*ID+ks*KS+c*8;else src=p.x+(size_t)(v?(S.ent[st+r]>>3):0)*HD+ks*KS+c*8;cp_async16(xs+r*XP_FT+c*8,src,v);}}cp_commit();};const __nv_bfloat16*xsrc[8];uint32_t xdst[8];uint32_t xval=0;int xn=0;auto prep_x=[&](int j){const int cnt=S.jC[j],st=S.jS[j];const int per=((cnt+7)>>3)*8*(KS/8);xval=0;xn=per>tid?min(8,(per-tid+NT-1)/NT):0;
#pragma unroll
for(int k=0;k<8;++k){const int i=tid+k*NT;const int r=i>>5,c=i&31;const bool v=i<per&&r<cnt;if(PB)xsrc[k]=p.inter+(size_t)(st+(v?r:0))*ID+c*8;else xsrc[k]=p.x+(size_t)(v?(S.ent[st+r]>>3):0)*HD+c*8;xdst[k]=r*XP_FT+c*8;if(v)xval|=1u<<k;}};auto stage_xp=[&](int ks,int xsl){
 __nv_bfloat16*xs=xs0+xsl*(FT_T*XP_FT);
#pragma unroll
for(int k=0;k<8;++k)if(k<xn)cp_async16(xs+xdst[k],xsrc[k]+ks*KS,(xval>>k)&1u);cp_commit();};
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if(tid==0)asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
int f=S.fseq;int xq=0;int j,ub;job_of(u,j,ub);
#pragma unroll
for(int k=0;k<NSF;++k)fat_issue<PB>(p,S.jE[j],ub,k,ring+((f+k)%NSF)*UNIT_BYTES,fb+(f+k)%NSF,is_nat(j));wait_A(j);if(OKC_XPRE){prep_x(j);stage_xp(0,0);}else stage_x(j,0,0);while(true){
#if OKC_FATSTATIC
const int un=u+gridDim.x;
#else
#endif
int jn=0,ubn=0;if(un<nF)job_of(un,jn,ubn);const int e=S.jE[j],cnt=S.jC[j],st=S.jS[j];const int ntile=(cnt+7)>>3;const int ntc=ntile;const bool nat=is_nat(j);const int rb0=ub*16+warp,rb1=rb0+8;float acc0[FT_T/8][4],acc1[FT_T/8][4];
#pragma unroll
for(int i=0;i<FT_T/8;++i)
#pragma unroll
for(int k=0;k<4;++k){acc0[i][k]=0.f;acc1[i][k]=0.f;}for(int ks=0;ks<NKS;++ks){if(OKC_XPRE){if(ks+1<NKS)stage_xp(ks+1,(xq+1)&1);else if(un<nF){wait_A(jn);prep_x(jn);stage_xp(0,(xq+1)&1);}else cp_commit();
      } else {
if(ks+1<NKS)stage_x(j,ks+1,(xq+1)&1);else if(un<nF){wait_A(jn);stage_x(jn,0,(xq+1)&1);}else cp_commit();}cp_wait<1>();const int q=f+ks,sl=q%NSF;mbar_wait(fb+sl,(uint32_t)((q/NSF)&1));
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if(nat)asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
      CTA_SYNC();  // x stage visible to every warp
const unsigned char*slot=ring+sl*UNIT_BYTES;const __nv_bfloat16*xs=xs0+(xq&1)*(FT_T*XP_FT);if(nat){switch(ntc){
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
default:fat_compute_wg<8>(S,slot,xs,warp,lane,acc0,acc1,p.zero);break;}
      } else {
switch(ntc){
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
default:fat_compute<8>(S,slot,xs,warp,lane,acc0,acc1);break;}}CTA_SYNC();++xq;const int kn=ks+NSF;if(kn<NKS)fat_issue<PB>(p,e,ub,kn,ring+sl*UNIT_BYTES,fb+sl,nat);else if(un<nF)fat_issue<PB>(p,S.jE[jn],ubn,kn-NKS,ring+sl*UNIT_BYTES,fb+sl,is_nat(jn));}const float gsc=(PB?p.gsB[e]:p.gsA[e])*TWO62;if(!PB){
#pragma unroll
for(int nt=0;nt<FT_T/8;++nt)if(nt<ntile){epi_A(p,st,cnt,nt*8+2*t,rb0*8+g,gsc,acc0[nt]);
#if OKC_NW==8
epi_A(p,st,cnt,nt*8+2*t,rb1*8+g,gsc,acc1[nt]);
#endif
}
      __threadfence();
CTA_SYNC();if(tid==0)atomicAdd(p.doneA+j,1);
    } else {
#pragma unroll
for(int nt=0;nt<FT_T/8;++nt)if(nt<ntile){float sq0[2],sq1[2];epi_B(p,st,cnt,nt*8+2*t,rb0*16+g,gsc,acc0[nt],sq0);
#if OKC_NW==8
epi_B(p,st,cnt,nt*8+2*t,rb1*16+g,gsc,acc1[nt],sq1);sq0[0]+=sq1[0];sq0[1]+=sq1[1];
#else
(void)sq1;
#endif
ss_reduce_add(p,st,cnt,nt*8+2*t,sq0,g);}}f+=NKS;if(un>=nF)break;u=un;j=jn;ub=ubn;}cp_wait<0>();
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
if(tid==0)S.fseq=f;CTA_SYNC();}template<bool PB>__device__ __noinline__ void fat_stream_ni(const Params&p,Smem&S, __nv_bfloat16*xbuf,int nF,int ubs){fat_stream<PB,false>(p,S,xbuf,nF,ubs);}
// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params&p,Smem&S){
#if FAST1_ON||OKC_WGS
return;
#endif
if(OKC_FATSTATIC&&S.njF>0){if(TIDX==0)S.preissued=0;
    return;
}const int nS=S.njS*RB_A-dyn_pool(S.njS*RB_A,gridDim.x);const float rG=__fdividef(1.f,(float)gridDim.x);const int v0=muldiv_g(nS,blockIdx.x,gridDim.x,rG),v1=muldiv_g(nS,blockIdx.x+1,gridDim.x,rG);unsigned char*ring=reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&OKC_USE_TMA
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
const int n=min(OKC_EARLYN,v1-v0);if(TIDX==NT-32){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");for(int i=0;i<n;++i){ring_issue<false>(p,S,v0+i,ring+i*UNIT_BYTES,S.bars+i);S.uslot[i]=v0+i;}S.preissued=n>0?n:0;}
#else
const int n=min(OKC_NS,v1-v0);for(int i=0;i<n;++i)ring_issue_all<false>(p,S,v0+i,ring+i*UNIT_BYTES,S.bars+i);if(TIDX==0)S.preissued=n>0?n:0;
#endif
}
// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params&p,Smem&S,int q,int nA,int a0,int b0,unsigned char*ring);template<bool PB>__device__ void skinny_ring_ws(const Params&p,Smem&S,int v0,int v1,unsigned char*ring,uint64_t*bars,int&seq){
const int tid=TIDX,lane=tid&31,warp=WARP_IDX(tid);const uint32_t k16=16u+p.zero;(void)k16;const int rbs=PB?RB_B:RB_A;const int njF=S.njF;const int nU=v1-v0;const int seq0=seq;uint4 x0[2*NCH];int curj=-1;
#if OKC_WSB&&OKC_WSBL
float lgs=0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
#endif
for(int i=0;i<nU;++i){const int v=v0+i;const int j=njF+v/rbs;
#if OKC_WSB&&OKC_WSBL==2
if(PB&&warp<OKC_WSBLK&&i==nU-1-warp){const int rbl=v-(v/RB_B)*RB_B,n0l=rbl*16+(lane>>2);lgs=__ldg(p.gsB+S.jE[j]);lnw0=(uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw)+n0l);lnw1=(uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw)+n0l+8);}
#endif
if(j!=curj){curj=j;if(PB){
#if OKC_MB2PS
if(lane==0){while(dk_lt(p.doneA+j,RB_A))__nanosleep(OKC_MB2PS);}
#else
#endif
        __syncwarp();
}load_x_regs<PB>(p,S,j,lane,warp,x0);
}const int q=seq0+i;const int sl=q%OKC_NS;
mbar_wait(bars+sl,(uint32_t)((q/OKC_NS)&1));
const unsigned char*slot=ring+sl*UNIT_BYTES;
#if OKC_S5
const uint2 s5a=*reinterpret_cast<const uint2*>(slot+UNIT_CODES+warp*384+lane*8);const uint32_t s5c=*reinterpret_cast<const uint32_t*>(slot+UNIT_CODES+warp*384+256+lane*4);const uint32_t s5K=s5pair(s5c,2,k16,S5_K0);
#elif OKC_NW==16
#else
#endif
float acc[4]={0.f,0.f,0.f,0.f},acc2[4]={0.f,0.f,0.f,0.f};
#if OKC_NACC==4
float acc3[4]={0.f,0.f,0.f,0.f},acc4[4]={0.f,0.f,0.f,0.f};
#endif
#pragma unroll
for(int c=0;c<NCH;++c){const uint4 w=*reinterpret_cast<const uint4*>(slot+(warp*NCH+c)*512+lane*16);
#if OKC_S5
const uint32_t sgp=s5pair(c<3?s5a.x:c<6?s5a.y:s5c,c%3,k16,s5K);
#define S5MG(r)bmul2l((r),sgp)
#define S5MG8(r)bmul2h((r),sgp)
#elif OKC_PRMTSC
#else
#endif
const uint32_t ww[4]={w.x,w.y,w.z,w.w};const uint32_t b[8]={x0[2*c].x,x0[2*c].y,x0[2*c].z,x0[2*c].w,x0[2*c+1].x,x0[2*c+1].y,x0[2*c+1].z,x0[2*c+1].w};
#pragma unroll
for(int st=0;st<4;++st){uint32_t r0,r1,r2,r3;
#if OKC_XNODQ
#else
dq4(ww[st],r0,r1,r2,r3);
#endif
#if OKC_XNOMMA
#elif OKC_NACC==4
mma_bf16(st==0?acc:st==1?acc2:st==2?acc3:acc4,S5MG(r0),S5MG8(r1),S5MG(r2),S5MG8(r3),b[2*st],b[2*st+1]);
#else
#endif
}}
#undef S5MG
#undef S5MG8
#if OKC_NACC==4&&!OKC_XNOMMA
#pragma unroll
for(int k=0;k<4;++k)acc[k]+=acc2[k]+acc3[k]+acc4[k];
#else
#endif
#if OKC_MGWSI
    // (mg) this warp is done with the slot: every MMA of the unit has consumed its LDS results (warp-collective HMMA),
if(lane==0){const uint32_t mgz=__float_as_uint(acc[0])&p.zero;asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(S.wse+sl)+mgz):"memory");}
#endif
#if OKC_WSB
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
const int bb=q%NRB;mbar_wait(S.wsre+bb,(uint32_t)(((q/NRB)&1)^1));*reinterpret_cast<float4*>(&S.red[bb][warp][lane][0])=make_float4(acc[0],acc[1],acc[2],acc[3]);
#if OKC_MB2BNB
if(PB){
      __syncwarp();
if(lane==0&&!(OKC_WSBL&&i>=nU-OKC_WSBLK))asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(S.wsrf+bb)):"memory");
    } else {
CTA_SYNC();
      if (tid == 0) {
const int nA=S.wsr[1]-S.wsr[0],N=nA+(S.wsr[3]-S.wsr[2]);if(!OKC_MGWSI&&q+OKC_NS<N)ws_issue(p,S,q+OKC_NS,nA,S.wsr[0],S.wsr[2],ring);asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(S.wsrf+bb)),"r"(NW):"memory");}}
#else
CTA_SYNC();
    if (tid == 0) {
const int nA=S.wsr[1]-S.wsr[0],N=nA+(S.wsr[3]-S.wsr[2]);if(!OKC_MGWSI&&q+OKC_NS<N)ws_issue(p,S,q+OKC_NS,nA,S.wsr[0],S.wsr[2],ring);if(!(OKC_WSBL&&PB&&i>=nU-OKC_WSBLK))mbar_arrive1(S.wsrf+bb);}
#endif
#else
#endif
}
#if OKC_WSB&&OKC_WSBL
if(PB&&warp<OKC_WSBLK&&warp<nU){const int ul=nU-1-warp;const int q=seq0+ul,bb=q%NRB;const int v=v0+ul,j=njF+v/RB_B,rb=v-(v/RB_B)*RB_B;const int gg=lane>>2,tt=lane&3;float4 sm=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int w=0;w<NW;++w){const float4 t=*reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);sm.x+=t.x;sm.y+=t.y;sm.z+=t.z;sm.w+=t.w;}const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];const int n0=rb*16+gg;
#if OKC_WSBL==2
const float gsc=lgs*TWO62;const float nw0=1.f+__uint_as_float(lnw0<<16),nw1=1.f+__uint_as_float(lnw1<<16);
#else
#endif
#pragma unroll
for(int h=0;h<2;++h){const int tk=2*tt+h;const float v0f=(h?sm.y:sm.x)*gsc*nw0,v1f=(h?sm.w:sm.z)*gsc*nw1;float sq=v0f*v0f+v1f*v1f;if(tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);sq+=__shfl_xor_sync(0xffffffffu,sq,16);if(gg==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}
#endif
seq=seq0+nU;}__device__ __forceinline__ void ws_issue(const Params&p,Smem&S,int q,int nA,int a0,int b0,unsigned char*ring){const int sl=q%OKC_NS;if(q<nA)ring_issue<false>(p,S,a0+q,ring+sl*UNIT_BYTES,S.bars+sl);else ring_issue<true>(p,S,b0+(q-nA),ring+sl*UNIT_BYTES,S.bars+sl);}__device__ void ws_helper(const Params&p,Smem&S,unsigned char*ring){const int lane=TIDX&31;
#if OKC_MGNORM2
float4 mgv2[OKC_MGNP/8];mg2_rs_load(p,0,mgv2);
#endif
WS_JOIN();const int a0=S.wsr[0],a1=S.wsr[1],b0=S.wsr[2],b1=S.wsr[3];const int nA=a1-a0,N=nA+(b1-b0);const int njF=S.njF;if(!OKC_MGWSI&&lane==0)for(int q=S.preissued;q<OKC_NS&&q<N;++q)ws_issue(p,S,q,nA,a0,b0,ring);
#if OKC_T8EARLY && !(OKC_SWPN || OKC_MGNORM || OKC_MGNORM2)
asm volatile("griddepcontrol.wait;\n":::"memory");
#endif
#if OKC_T8EARLY
{const int E8=p.M*8;uint32_t m=0u;bool bad=false;for(int i=lane;i<E8;i+=32){int e=__ldcg(p.topk_ids+i)-__ldcg(p.lo_ptr);e=(e>=0&&e<p.nloc)?e:-1;if(e>=0)m|=1u<<e;bad|=(int)S.eid[i]!=e;}m=__reduce_or_sync(0xffffffffu,m);if(__any_sync(0xffffffffu,bad)||m!=S.t8m)__trap();}
#endif
#if OKC_MGNORM2
mg2_rs_sum(p,S,0,mgv2);
  __syncwarp();
#endif
const int gg=lane>>2,tt=lane&3;const int Nh=(OKC_WSB&&OKC_WSBL)?N-min(OKC_WSBLK,b1-b0):N;for(int q=0;q<Nh;++q){
#if!OKC_NOLOAD
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
mbar_wait(S.wse+q%OKC_NS,(uint32_t)((q/OKC_NS)&1));ws_issue(p,S,q+OKC_NS,nA,a0,b0,ring);}
#endif
const bool PB=q>=nA;const int v=PB?b0+(q-nA):a0+q;const int rbs=PB?RB_B:RB_A;const int j=njF+v/rbs,rb=v-(v/rbs)*rbs;const int bb=q%NRB;
mbar_wait(S.wsrf+bb,(uint32_t)((q/NRB)&1));
float4 sm=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int w=0;w<NW;++w){const float4 t=*reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);sm.x+=t.x;sm.y+=t.y;sm.z+=t.z;sm.w+=t.w;}
    __syncwarp();
if(lane==0)mbar_arrive1(S.wsre+bb);const int cnt=S.jC[j],st=S.jS[j],ce=S.jE[j];if(!PB){
#if OKC_MB2HNW
#else
const float gsc=p.gsA[ce]*TWO62;
#endif
#pragma unroll
for(int h=0;h<2;++h){const int tk=2*tt+h;if(tk<cnt){
#if OKC_MGNORM2
#if OKC_MG2H
#else
const float mrs=S.mgrs[S.ent[st+tk]>>3];
#endif
#if OKC_MG2DBG&1
#else
const float gt=(h?sm.y:sm.x)*gsc*mrs,up=(h?sm.w:sm.z)*gsc*mrs;
#endif
#else
const float gt=(h?sm.y:sm.x)*gsc,up=(h?sm.w:sm.z)*gsc;
#endif
st_keep_bf16(p.inter+((size_t)(st+tk)*ID+rb*8+gg),__float2bfloat16(probe_q(SILU_DIV(gt,1.f+__expf(-gt))*up)));}}
if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
if(lane==0){const int jf=njF+a0/RB_A,jl=njF+(a1-1)/RB_A;for(int jj=jf;jj<=jl;++jj){const int a=max(a0,(jj-njF)*RB_A),b=min(a1,(jj-njF+1)*RB_A);atomicAdd(p.doneA+jj,b-a);}
}}
    } else {
#if OKC_MB2HNW
#else
#if OKC_M1EPI
const int n0=rb*16+gg;const float gsc=p.gsB[ce]*TWO62;
#else
const float gsc=p.gsB[ce]*TWO62;const int n0=rb*16+gg;
#endif
const float nw0=1.f+__bfloat162float(p.normw[n0]),nw1=1.f+__bfloat162float(p.normw[n0+8]);
#endif
#pragma unroll
for(int h=0;h<2;++h){const int tk=2*tt+h;const float v0f=(h?sm.y:sm.x)*gsc*nw0,v1f=(h?sm.w:sm.z)*gsc*nw1;float sq=v0f*v0f+v1f*v1f;if(tk<cnt){st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0),v0f);st_keep_f32(p.ybuf+((size_t)(st+tk)*HD+n0+8),v1f);}sq+=__shfl_xor_sync(0xffffffffu,sq,4);sq+=__shfl_xor_sync(0xffffffffu,sq,8);sq+=__shfl_xor_sync(0xffffffffu,sq,16);if(gg==0&&tk<cnt)atomicAdd(&ss_cur()[st+tk],sq);}}}
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#if OKC_MGWSI
__device__ __forceinline__ void mg_wait(uint64_t*bar,uint32_t parity){for(int it=0;;++it){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(smem_u32(bar)),"r"(parity):"memory");if(ok)return;if(it>(1<<22))__trap();}}
// (mg) the ring-issuer warp: fills the ring after FAST1's pre-issued units, then refills unit u's slot as soon as every
__device__ void mg_ws_issuer(const Params&p,Smem&S,unsigned char*ring){const int lane=TIDX&31;WS_JOIN();const int a0=S.wsr[0],a1=S.wsr[1],b0=S.wsr[2],b1=S.wsr[3];const int nA=a1-a0,N=nA+(b1-b0);if(lane==0){for(int q=S.preissued;q<OKC_NS&&q<N;++q)ws_issue(p,S,q,nA,a0,b0,ring);for(int u=OKC_NS;u<N;++u){const int q=u-OKC_NS;mg_wait(S.wse+q%OKC_NS,(uint32_t)((q/OKC_NS)&1));ws_issue(p,S,u,nA,a0,b0,ring);}}
  __syncwarp();
WS_JOIN();}
#endif
#endif
template<bool BIG,bool PB>__device__ __forceinline__ void skinny_split(int nS,int nF,int G,int c,int&v0,int&v1){const float rG=__fdividef(1.f,(float)G);const int q=muldiv_g(nF,1,G,rG),r=nF-q*G;auto fcost=[](long long k)->long long{const int fc=BIG?(PB?OKC_FCOSTBB:OKC_FCOSTB):(PB?OKC_FCOSTSB:OKC_FCOST);return k>0?(long long)fc*k:0;};const long long T=(long long)nS+(long long)r*fcost(q+1)+(long long)(G-r)*fcost(q);long long wA=T-(long long)G*fcost(q+1);if(wA<0)wA=0;long long wB=T-(long long)G*fcost(q);if(wB<0)wB=0;auto W=[&](int cc)->long long{return cc<=r?(long long)cc*wA:(long long)r*wA+(long long)(cc-r)*wB;};const long long WG=W(G);if(nF>0&&WG>0){const float sc=__fdividef((float)nS,(float)WG);auto split=[&](int x)->int{if(x>=G)return nS;const int v=__float2int_rz((float)W(x)*sc);return v<nS?v:nS;};v0=split(c);v1=split(c+1);
  } else {
v0=T8MD(nS,c,G,rG,!PB);v1=T8MD(nS,c+1,G,rG,!PB);}}
#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#ifndef OKC_WGSNX
#define OKC_WGSNX 3
#endif
constexpr int WGS_NS=3;constexpr int WGS_NX=OKC_WGSNX;constexpr int WGS_NT=FT_T/8;
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
constexpr int WGS_PIECE_G=OKC_S5?8192+768:WGS_PIECE;constexpr int WGS_XS=WGS_NT*4096;constexpr int BW_F=0,BW_E=3,BX_F=6,BX_E=6+WGS_NX;static_assert(BX_E+WGS_NX<=24,"WGS barriers");constexpr int WGS_SLOTS=160;constexpr int WGS_FIXW=WGS_NT*512;constexpr size_t WGS_FIXF=(size_t)2*WGS_SLOTS*4*WGS_FIXW+2*WGS_SLOTS*4+136*16;__device__ __forceinline__ float*wgs_fix(const Params&p,int pb){return p.ybuf+(size_t)EMAX*HD+(size_t)pb*WGS_SLOTS*4*WGS_FIXW;}__device__ __forceinline__ int*wgs_cnt(const Params&p,int pb){return reinterpret_cast<int*>(p.ybuf+(size_t)EMAX*HD+(size_t)2*WGS_SLOTS*4*WGS_FIXW)+pb*WGS_SLOTS*4;}
#ifndef OKC_HXTAB
#define OKC_HXTAB 0
#endif
#if OKC_HXTAB==1&&!defined(OKC_WGSA)
#define OKC_WGSA 111,142,142,186,186,186,200,207
#define OKC_WGSB 98,117,128,154,154,154,156,174
#endif
#ifndef OKC_WGSA
#define OKC_WGSA 112,135,140,158,173,185,200,207
#endif
#ifndef OKC_WGSB
#define OKC_WGSB 100,104,115,123,132,144,156,174
#endif
constexpr unsigned long long wgs_pack8(const int(&c)[8]){unsigned long long r=0;for(int i=0;i<8;++i)r|=(unsigned long long)(c[i]&255)<<(8*i);return r;}constexpr int WGS_CA[8]={OKC_WGSA};constexpr int WGS_CB[8]={OKC_WGSB};constexpr unsigned long long WGS_PA=wgs_pack8(WGS_CA),WGS_PB=wgs_pack8(WGS_CB);static_assert(WGS_CA[0]>0&&WGS_CA[7]<256&&WGS_CB[0]>0&&WGS_CB[7]<256,"WGS cost tables: 1..255");__device__ __forceinline__ int wgs_cost(int pb,int cnt){return(int)(((pb?WGS_PB:WGS_PA)>>(8*(((cnt+7)>>3)-1)))&255ull);}
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8
#endif
#ifndef OKC_WGSPR
#define OKC_WGSPR 1
#endif
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0
#endif
__device__ __forceinline__ void wgs_wait(uint64_t*bar,uint32_t parity,int tag){
#if OKC_WGSDBG
#else
(void)tag;mbar_wait(bar,parity);
#endif
}template<int NTT>struct WGSMMA;template<>struct WGSMMA<1>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<2>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<3>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<4>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<5>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<6>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]),"=f"(d[5][0]),"=f"(d[5][1]),"=f"(d[5][2]),"=f"(d[5][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]),"+f"(d[5][0]),"+f"(d[5][1]),"+f"(d[5][2]),"+f"(d[5][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<7>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]),"=f"(d[5][0]),"=f"(d[5][1]),"=f"(d[5][2]),"=f"(d[5][3]),"=f"(d[6][0]),"=f"(d[6][1]),"=f"(d[6][2]),"=f"(d[6][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]),"+f"(d[5][0]),"+f"(d[5][1]),"+f"(d[5][2]),"+f"(d[5][3]),"+f"(d[6][0]),"+f"(d[6][1]),"+f"(d[6][2]),"+f"(d[6][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};template<>struct WGSMMA<8>{static __device__ __forceinline__ void mma0(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n":"=f"(d[0][0]),"=f"(d[0][1]),"=f"(d[0][2]),"=f"(d[0][3]),"=f"(d[1][0]),"=f"(d[1][1]),"=f"(d[1][2]),"=f"(d[1][3]),"=f"(d[2][0]),"=f"(d[2][1]),"=f"(d[2][2]),"=f"(d[2][3]),"=f"(d[3][0]),"=f"(d[3][1]),"=f"(d[3][2]),"=f"(d[3][3]),"=f"(d[4][0]),"=f"(d[4][1]),"=f"(d[4][2]),"=f"(d[4][3]),"=f"(d[5][0]),"=f"(d[5][1]),"=f"(d[5][2]),"=f"(d[5][3]),"=f"(d[6][0]),"=f"(d[6][1]),"=f"(d[6][2]),"=f"(d[6][3]),"=f"(d[7][0]),"=f"(d[7][1]),"=f"(d[7][2]),"=f"(d[7][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}static __device__ __forceinline__ void mma(float(&d)[WGS_NT][4],uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!(OKC_WGSX&1)
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n":"+f"(d[0][0]),"+f"(d[0][1]),"+f"(d[0][2]),"+f"(d[0][3]),"+f"(d[1][0]),"+f"(d[1][1]),"+f"(d[1][2]),"+f"(d[1][3]),"+f"(d[2][0]),"+f"(d[2][1]),"+f"(d[2][2]),"+f"(d[2][3]),"+f"(d[3][0]),"+f"(d[3][1]),"+f"(d[3][2]),"+f"(d[3][3]),"+f"(d[4][0]),"+f"(d[4][1]),"+f"(d[4][2]),"+f"(d[4][3]),"+f"(d[5][0]),"+f"(d[5][1]),"+f"(d[5][2]),"+f"(d[5][3]),"+f"(d[6][0]),"+f"(d[6][1]),"+f"(d[6][2]),"+f"(d[6][3]),"+f"(d[7][0]),"+f"(d[7][1]),"+f"(d[7][2]),"+f"(d[7][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
__device__ __forceinline__ int wgs_split(int pb,int g0,int g1){const int ue=((g1-1)>>4)<<4;return(OKC_WGSREORD&&pb==0&&(g1&15)!=0&&ue>g0)?ue:g0;}
#ifndef OKC_SXEW
#define OKC_SXEW 0  // (sx) weights / x producers start right after the stage ranges, not after the x gather
#endif
#ifndef OKC_SXDX
#define OKC_SXDX 0
#endif
#ifndef OKC_SXDBG
#define OKC_SXDBG 0
#endif
#ifndef OKC_SXEWK
#define OKC_SXEWK 3
#endif
#ifndef OKC_SXW0F
#define OKC_SXW0F 0  // (sx) weights warp: after K (1..2) stages, wait until stage 0 has landed before the next
#endif
#ifndef OKC_SXWARM
#define OKC_SXWARM 0
#endif
#define SXT2(k)do{if(OKC_DEBUG&&OKC_SXDBG&&p.dbg)p.dbg[(2*gridDim.x+blockIdx.x)*8+(k)]=gtimer();}while(0)
__device__ void sx_ranges_warp(Smem&S);
#define SXT(k)do{if(OKC_DEBUG&&OKC_SXDBG&&p.dbg)p.dbg[(gridDim.x+blockIdx.x)*8+(k)]=gtimer();}while(0)
#ifndef OKC_M32BORD
#define OKC_M32BORD 0
#endif
#ifndef OKC_M32XW
#define OKC_M32XW 0  // (m32) weights stage OKC_M32XW and later wait until the x producer issued its first copy
#endif
#ifndef OKC_M32DX
#define OKC_M32DX 0
#endif
#if OKC_M32DX && !(OKC_WGS && OKC_WGSPR && !OKC_SXEW && !OKC_MGNORM && !(OKC_MGNORM2 && OKC_MG2G) && OKC_M32DX <= 3)
#error "(m32) OKC_M32DX (1..2): the WGS build with OKC_WGSPR, without OKC_SXEW / OKC_MGNORM / MGNORM2 + MG2G (the gather's x math)"
#endif
#ifndef OKC_M32SS
#define OKC_M32SS 0
#endif
#if OKC_SXEW
__device__ __forceinline__ int sx_direct(const Params&p,Smem&S,unsigned char*xring){
#if OKC_SXDX
const int lane=TIDX&31;const int g0=S.wgr[0],g1=S.wgr[1],sp=wgs_split(0,g0,g1);
  // (every job keeps at least one x-ring stage, so xready of every job is complete before its phase-B credits and its
const int nd=(int)gridDim.x*OKC_SXDX<512?min(OKC_SXDX,g1-g0):0;
#pragma unroll 1
for(int i=0,gs=sp;i<nd;++i,++gs){if(gs==g1)gs=g0;const int j=gs>>9,st=gs&15;const int cnt=S.jC[j],jst=S.jS[j];const uint32_t slot=smem_u32(xring+i*WGS_XS)+(uint32_t)lane*128u;const __nv_bfloat16*src=p.x+st*256+lane*8;
#pragma unroll 4
for(int r=0;r<cnt;++r){const int tok=S.ent[jst+r]>>3;asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(slot+(uint32_t)(((r>>3)*32*8+(r&7))*16)),"l"(src+(size_t)tok*HD):"memory");}}asm volatile("cp.async.wait_all;\n":::"memory");asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
  __syncwarp();
if(lane==0){for(int i=0;i<nd;++i)mbar_arrive1(S.bars+BX_F+i);SXT(2);}return nd;
#else
#endif
}
#endif
__device__ void wgs_wproducer(const Params&p,Smem&S,unsigned char*ring){
#if OKC_SXEW
#else
#if OKC_M32EW
#else
WS_JOIN();
#endif
#endif
#if OKC_SXEW&&OKC_SXEWK<3
#else
if((TIDX&31)!=0)return;
#endif
int ws=0,n=0;uint32_t wph=0;
#pragma unroll 1
for(int pb=0;pb<2;++pb){const int g0=S.wgr[2*pb],g1=S.wgr[2*pb+1],sp=wgs_split(pb,g0,g1);const int ubl=pb?4:5;const unsigned char*base=pb?p.wBs:p.wAs;
#pragma unroll 1
for(int i=0,gs=sp;i<g1-g0;++i,++gs,++n){if(gs==g1)gs=g0;
#if OKC_M32BORD
#else
const int u=gs>>4,st=gs&15;
#endif
const int j=u>>ubl,ub=u&((1<<ubl)-1);
#if OKC_SXW0F
if(n==OKC_SXW0F)mbar_wait(S.bars+BW_F,0);
#endif
if(n>=WGS_NS){
wgs_wait(S.bars+BW_E+ws,wph^1,1000+gs);if(n==WGS_NS)SXT(5);}uint64_t*bar=S.bars+BW_F+ws;const unsigned char*src=base+((size_t)(((S.jE[j]<<ubl)+ub)*16+st))*(size_t)UNIT_G;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(UNIT_G):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX" [%0], [%1], %2, [%3]" L2H_OPERAND";\n"::"r"(smem_u32(ring+ws*UNIT_BYTES)),"l"(src),"r"(UNIT_G),"r"(smem_u32(bar))L2H_ARG:"memory");if(n==0)SXT(4);
if(++ws==WGS_NS){ws=0;wph^=1;}}}
}
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS=EMAX+8*JMAX;__device__ void wgs_xproducer(const Params&p,Smem&S,unsigned char*ring){
#if OKC_WGSPR
#if OKC_SXWARM
{Smem&F=*reinterpret_cast<Smem*>(ring+32768);if((TIDX&31)==0){F.njF=0;F.njS=1;F.jC[0]=64;}
    __syncwarp();
}
#pragma unroll 1
for(int pass=0;pass<2;++pass){if(pass){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");asm volatile("griddepcontrol.wait;\n":::"memory");asm volatile("bar.sync 7, %0;\n"::"n"(NT+32):"memory");}Smem&T=pass?S:*reinterpret_cast<Smem*>(ring+32768);
#if OKC_SXWR
sx_ranges_warp(T);
#else
#endif
}if((TIDX&31)==0)SXT2(3);
#else
asm volatile("bar.sync 7, %0;\n"::"n"(NT+32):"memory");if((TIDX&31)==0)SXT2(2);
#if OKC_SXWR
sx_ranges_warp(S);
#else
#endif
if((TIDX&31)==0)SXT2(3);
#endif
#endif
#if OKC_M32EW
  __syncwarp();
  asm volatile("bar.arrive 14, 64;\n" ::: "memory");  // (m32) ranges -> weights producer
asm volatile("bar.arrive 15, %0;\n"::"n"(NT+32):"memory");
#endif
#if OKC_SXEW
  // (sx) the ranges go to the weights producer (barrier 9) and the consumers (barrier 10) at once
if((TIDX&31)==0)SXT(1);asm volatile("bar.arrive 9, 64;\n":::"memory");asm volatile("bar.arrive 10, %0;\n"::"n"(NT+32):"memory");unsigned char*xring=ring+WGS_NS*UNIT_BYTES;const int nd=sx_direct(p,S,xring);asm volatile("bar.sync 11, %0;\n"::"n"(NT+32):"memory");if((TIDX&31)!=0)return;
#else
WS_JOIN();if((TIDX&31)!=0)return;unsigned char*xring=ring+WGS_NS*UNIT_BYTES;
#if OKC_M32DX
#else
constexpr int nd=0;
#endif
#endif
int xs=0,n=0;uint32_t xph=0;
#pragma unroll 1
for(int pb=0;pb<2;++pb){const int g0=S.wgr[2*pb],g1=S.wgr[2*pb+1],sp=wgs_split(pb,g0,g1);const int ubl=pb?4:5;const __nv_bfloat16*xsrc=pb?p.xB:p.xA;int curj=-1,npad=8;const __nv_bfloat16*jb=xsrc;
#pragma unroll 1
for(int i=0,gs=sp;i<g1-g0;++i,++gs,++n){if(gs==g1)gs=g0;
#if OKC_M32BORD
#else
const int u=gs>>4,st=gs&15;
#endif
const int j=u>>ubl;if(!pb&&i<nd){if(++xs==WGS_NX){xs=0;xph^=1;}
        continue;
}if(n>=WGS_NX){
wgs_wait(S.bars+BX_E+xs,xph^1,2000000+gs);if(n==WGS_NX)SXT(6);}if(j!=curj){curj=j;npad=((S.jC[j]+7)>>3)<<3;jb=xsrc+(size_t)S.jrow[j]*HD;
        if (!pb && !(OKC_WGSX & 8)) { while (dk_lt(p.xready + j, npad)) __nanosleep(32); }  // every row gathered
}if(!pb&&i==nd)SXT(3);
if(pb&&!(OKC_WGSX&8)){while(dk_lt(p.doneAs+j*16+st,8))__nanosleep(32);}uint64_t*bar=S.bars+BX_F+xs;const uint32_t bytes=(uint32_t)npad*512u;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(bytes):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(smem_u32(xring+xs*WGS_XS)),"l"(jb+(size_t)st*npad*256),"r"(bytes),"r"(smem_u32(bar)):"memory");
if(++xs==WGS_NX){xs=0;xph^=1;}}}}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
__device__ void wgs_gather(const Params&p,Smem&S){const int tid=TIDX,nj=S.njF+S.njS;const int R=S.jrow[nj];const float rG=__fdividef(1.f,(float)gridDim.x);const int q0=muldiv_g(R,blockIdx.x,gridDim.x,rG),q1=muldiv_g(R,blockIdx.x+1,gridDim.x,rG);int j=0;
#if OKC_GATHB
static_assert(NT*8==HD,"one 16 B chunk per thread per row");constexpr int GB=OKC_GATHB;
#if OKC_MGNORM
 static_assert(OKC_KPERM,"(mg3) OKC_MGNORM: the WGS gather fold is in the KPERM path only");
  float2 mgw4[4];  // (mg3) this thread's pre-norm weights (the same K columns in every row)
if(q0<q1){const int G=tid&31;const float2*wq=reinterpret_cast<const float2*>(p.mgw)+(tid>>5)*128+(8*((G>>1)&3)+2*(G>>3)+(G&1));
#pragma unroll
for(int i=0;i<4;++i)mgw4[i]=__ldg(wq+32*i);}
#endif
for(int qb=q0;qb<q1;qb+=GB){uint4 v[GB];uint4*d[GB];
#pragma unroll
for(int k=0;k<GB;++k){const int q=qb+k;d[k]=nullptr;if(q<q1){while(S.jrow[j+1]<=q)++j;const int r=q-S.jrow[j],cnt=S.jC[j];if(r<cnt){const int ntt=(cnt+7)>>3;d[k]=reinterpret_cast<uint4*>(p.xA+(size_t)S.jrow[j]*HD)+((((tid>>5)*ntt+(r>>3))*32+(tid&31))*8+(r&7));
#if OKC_KPERM
{const int G=tid&31;const unsigned*xs=reinterpret_cast<const unsigned*>(p.x+(size_t)(S.ent[S.jS[j]+r]>>3)*HD+(tid>>5)*256)+(8*((G>>1)&3)+2*(G>>3)+(G&1));v[k]=make_uint4(__ldg(xs),__ldg(xs+32),__ldg(xs+64),__ldg(xs+96));
}
#else
#endif
}}}
#pragma unroll
for(int k=0;k<GB;++k)
#if OKC_MGNORM
#else
if(d[k])*d[k]=v[k];
#endif
}
if(tid==0)SXT(7);
#else
#endif
CTA_SYNC();
if (tid == 0) {
int jj=0;for(int q=q0;q<q1;){while(S.jrow[jj+1]<=q)++jj;const int e=min(q1,S.jrow[jj+1]);asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n"::"l"(p.xready+jj),"r"(e-q):"memory");q=e;}}}struct WgsPend{int kind,u,slot,nst;};
#if OKC_SWYBF
__device__ __forceinline__ float sw_bf_lo(uint32_t w){return __uint_as_float(w<<16);}__device__ __forceinline__ float sw_bf_hi(uint32_t w){return __uint_as_float(w&0xffff0000u);}__device__ __forceinline__ void sw_unpack8(const uint4 v,float4&a,float4&b){a=make_float4(sw_bf_lo(v.x),sw_bf_hi(v.x),sw_bf_lo(v.y),sw_bf_hi(v.y));b=make_float4(sw_bf_lo(v.z),sw_bf_hi(v.z),sw_bf_lo(v.w),sw_bf_hi(v.w));}
#endif
#if OKC_M32SS
__device__ __forceinline__ float*m32_ssp(const Params&p){return wgs_fix(p,0)+(size_t)144*4*WGS_FIXW;}static_assert(144+(256*256)/(4*WGS_FIXW)<=WGS_SLOTS,"(m32) ssp in the unused phase-A fixup slots");
#endif
template<bool PB>__device__ __forceinline__ void wgs_epi_tile(const Params&p,const Smem&S,int j,int r16,int nt,const float*d4){const int lane=TIDX&31,g=lane>>2,t=lane&3;const int cnt=S.jC[j],jst=S.jS[j],e=S.jE[j];if(!PB){const int col=r16*8+g,ntt=(cnt+7)>>3;const float gsc=p.gsA[e]*TWO62;
 __nv_bfloat16*xb=p.xB+(size_t)S.jrow[j]*HD+(col&7);
#pragma unroll
for(int h=0;h<2;++h){const int tk=nt*8+2*t+h;if(tk<cnt){
#if OKC_MGNORM2&&(OKC_MG2DBG&1)
#elif OKC_MGNORM2
#else
const float gt=d4[h]*gsc,up=d4[2+h]*gsc;
#endif
const float v=SILU_DIV(gt,1.f+__expf(-gt))*up;st_keep_bf16(xb+(size_t)((((col>>8)*ntt+(tk>>3))*32+((col&255)>>3))*64+(tk&7)*8),__float2bfloat16(probe_q(v)));}}
  } else {
#if OKC_WGSFINSS
const int n0=r16*16+g,tok0=nt*8+2*t;const float gsc=p.gsB[e]*TWO62;const float w0=(1.f+__bfloat162float(__ldg(p.normw+n0)))*gsc,w1=(1.f+__bfloat162float(__ldg(p.normw+n0+8)))*gsc;
#pragma unroll
for(int h=0;h<2;++h){const int tk=tok0+h;if(tk<cnt){
#if OKC_SWYBF == 1
        __nv_bfloat16* yb16 = reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(jst + tk) * HD + n0;  // (sw)
st_keep_bf16(yb16,__float2bfloat16(d4[h]*w0));st_keep_bf16(yb16+8,__float2bfloat16(d4[2+h]*w1));
#elif OKC_SWYBF == 2
 const __nv_bfloat162 pr=(g&1)?__floats2bfloat162_rn(rv[h],d4[2+h]*w1):__floats2bfloat162_rn(d4[h]*w0,rv[h]);st_keep_f32(reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p.ybuf)+(size_t)(jst+tk)*HD+n0+((g&1)?7:0)),__uint_as_float(*reinterpret_cast<const uint32_t*>(&pr)));
#else
st_keep_f32(p.ybuf+((size_t)(jst+tk)*HD+n0),d4[h]*w0);st_keep_f32(p.ybuf+((size_t)(jst+tk)*HD+n0+8),d4[2+h]*w1);
#endif
}}
#if OKC_M32SS
{float sq[2];
#pragma unroll
for(int h=0;h<2;++h){const float a=d4[h]*w0,b=d4[2+h]*w1;sq[h]=a*a+b*b;}
#pragma unroll
for(int h=0;h<2;++h){sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],4);sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],8);sq[h]+=__shfl_xor_sync(0xffffffffu,sq[h],16);}if(g==0){
#pragma unroll
for(int h=0;h<2;++h)if(tok0+h<cnt)m32_ssp(p)[(size_t)(jst+tok0+h)*256+r16]=sq[h];}}
#endif
#else
#endif
}}template<bool PB>__device__ __forceinline__ void wgs_flush(const Params&p,Smem&S,WgsPend&pd){if(pd.kind==0)return;const int tid=TIDX,warp=WARP_IDX(tid),wg=warp>>2,wp=warp&3,wt=tid&127;constexpr int UBL=PB?4:5;const int j=pd.u>>UBL,ub=pd.u&((1<<UBL)-1);asm volatile("bar.sync %0, 128;\n"::"r"(3+wg):"memory");if(pd.kind==1){if(wt==0)asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n"::"l"(p.doneAs+j*16+(ub>>1)),"r"(1):"memory");pd.kind=0;
    return;
}int*fc=wgs_cnt(p,PB)+pd.slot*4+wg;constexpr bool DF=(OKC_WGSDFIN>>(PB?1:0))&1;if constexpr(DF){if(pd.kind==2){if(wt==0)asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n"::"l"(fc),"r"(pd.nst):"memory");pd.kind=0;
    return;
}if(wt==0){while(dk_lt(fc,16-pd.nst))__nanosleep(32);}asm volatile("bar.sync %0, 128;\n"::"r"(3+wg):"memory");pd.kind=0;
  } else {
if(wt==0){int old;asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(fc),"r"(pd.nst):"memory");S.wglast[wg]=old+pd.nst==16;}asm volatile("bar.sync %0, 128;\n"::"r"(3+wg):"memory");const bool last=S.wglast[wg];pd.kind=0;
  if (!last) return;
}
float*fb=wgs_fix(p,PB)+(size_t)(pd.slot*4+wg)*WGS_FIXW+wt*4;const int ntt=(S.jC[j]+7)>>3,r16=ub*16+wg*4+wp;for(int nt0=0;nt0<ntt;nt0+=2){float4 v[2];
#pragma unroll
for(int k=0;k<2;++k)if(nt0+k<ntt)v[k]=__ldcg(reinterpret_cast<const float4*>(fb+(nt0+k)*512));
#pragma unroll
for(int k=0;k<2;++k)if(nt0+k<ntt){*reinterpret_cast<float4*>(fb+(nt0+k)*512)=make_float4(0.f,0.f,0.f,0.f);const float d4[4]={v[k].x,v[k].y,v[k].z,v[k].w};wgs_epi_tile<PB>(p,S,j,r16,nt0+k,d4);}}if(wt==0)*fc=0;if(!PB){asm volatile("bar.sync %0, 128;\n"::"r"(3+wg):"memory");if(wt==0)asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n"::"l"(p.doneAs+j*16+(ub>>1)),"r"(1):"memory");}}template<bool PB,int NTT>__device__ __forceinline__ void wgs_seg(const Params&p,Smem&S,unsigned char*ring,int u,int s0,int s1,int slot,int&seq,WgsPend&pd){const int tid=TIDX,lane=tid&31;const int warp=WARP_IDX(tid);const int wg=warp>>2,wp=warp&3,g=lane>>2,wt=tid&127;constexpr int UBL=PB?4:5;const uint32_t k16c=16u+p.zero;
#if OKC_DK3
static_assert(OKC_WGSSC2&&!OKC_S5,"OKC_DK3: WGSSC2 8-bit scales");const uint32_t dkC=0x60006000u+p.zero;
#endif
const uint32_t xring_s=smem_u32(ring+WGS_NS*UNIT_BYTES);float d[WGS_NT][4];
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
constexpr int GS=OKC_WGSGS;uint32_t af[2][GS][4];int prev=-1;
#if OKC_WGSDESC0
const uint64_t xd0=wg_desc(xring_s,128,4096);const unsigned char*pc0=ring+wg*WGS_PIECE_G;
#endif
auto stage=[&](auto first){constexpr bool FIRST=decltype(first)::value;const int ws=seq%WGS_NS,xs=seq%WGS_NX;wgs_wait(S.bars+BW_F+ws,(uint32_t)(seq/WGS_NS)&1u,3000000+seq);
#if OKC_WGSDESC0
const unsigned char*pc=pc0+ws*UNIT_BYTES;
#else
#endif
wgs_wait(S.bars+BX_F+xs,(uint32_t)(seq/WGS_NX)&1u,4000000+seq);
#if OKC_WGSDESC0
const uint64_t xd=xd0+(uint64_t)(uint32_t)(xs*(WGS_XS>>4));
#else
#endif
#if OKC_DK1
#else
#define DK_XD(o)(xd+(uint64_t)(o))
#endif
uint4 cwn=*reinterpret_cast<const uint4*>(pc+(wp*32+lane)*16);
#if OKC_S5
#elif OKC_KPERM
static_assert(OKC_WGSSC2&&!OKC_S5,"OKC_KPERM: 8-bit [j][h] scales");const uint2 scs=*reinterpret_cast<const uint2*>(pc+8192+(wp*32+lane)*8);
#else
#endif
#pragma unroll
for(int lg=0;lg<4;++lg){const uint4 cwg=cwn;
#if OKC_S5
#elif OKC_KPERM
      const uint2 scg = scs;  // (ag, KPERM) the same 4 scale pairs in every load group: built once per stage
#else
#endif
if(lg<3){cwn=*reinterpret_cast<const uint4*>(pc+(((lg+1)*4+wp)*32+lane)*16);
}else if(lane==0){
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
}
#pragma unroll
for(int h=0;h<4/GS;++h){const int ci=lg*(4/GS)+h;
#pragma unroll
for(int jj=0;jj<GS;++jj){const int js=h*GS+jj;const uint32_t q=js==0?cwg.x:js==1?cwg.y:js==2?cwg.z:cwg.w;uint32_t r0,r1,r2,r3;dq4(q,r0,r1,r2,r3);
#if OKC_S5
#elif OKC_WGSSC2
#if OKC_DK3
const uint32_t sw=js<2?scg.x:scg.y;uint32_t s6=sw;if(js&1){
#if OKC_DK3==2
s6=sw>>6;
#else
#endif
}const uint32_t sgp=(s6&0x03F003F0u)|dkC;
#else
const uint32_t sw=js<2?scg.x:scg.y,sb=(uint32_t)(js&1)*2u;const uint32_t sgp=__byte_perm(sw,0u,0x4040u|sb|((sb+1u)<<8))*k16c+0x5C005C00u;
#endif
af[ci&1][jj][0]=bmul2l(r0,sgp);af[ci&1][jj][1]=bmul2h(r1,sgp);af[ci&1][jj][2]=bmul2l(r2,sgp);af[ci&1][jj][3]=bmul2h(r3,sgp);
#else
#endif
}wg_fence();
#pragma unroll
for(int jj=0;jj<GS;++jj){if(FIRST&&ci==0&&jj==0)WGSMMA<NTT>::mma0(d,af[0][0][0],af[0][0][1],af[0][0][2],af[0][0][3],DK_XD(0));
          else
WGSMMA<NTT>::mma(d,af[ci&1][jj][0],af[ci&1][jj][1],af[ci&1][jj][2],af[ci&1][jj][3],DK_XD((lg*4+h*GS+jj)*16));}wg_commit();wg_wait<1>();if(ci==0){if(prev>=0){if(lane==0)mbar_arrive1(S.bars+BX_E+prev);prev=-1;}}if(FIRST&&ci==OKC_WGSFCI&&pd.kind)wgs_flush<PB>(p,S,pd);}}
#undef DK_XD
prev=xs;++seq;};stage(std::true_type{});
#pragma unroll 1
for(int st=s0+1;st<s1;++st)stage(std::false_type{});wg_wait<0>();if(lane==0)mbar_arrive1(S.bars+BX_E+prev);if(OKC_WGSX&8){if(d[0][0]==1234.5f)S.wglast[0]=7;return;}if(slot>=0){float*fb=wgs_fix(p,PB)+(size_t)(slot*4+wg)*WGS_FIXW+wt*4;
#pragma unroll
for(int nt=0;nt<NTT;++nt)asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"::"l"(fb+nt*512),"f"(d[nt][0]),"f"(d[nt][1]),"f"(d[nt][2]),"f"(d[nt][3]):"memory");pd=WgsPend{(((OKC_WGSDFIN>>(PB?1:0))&1)&&(PB?s0==0:s1==16))?3:2,u,slot,s1-s0};
    return;
}const int j=u>>UBL,r16=(u&((1<<UBL)-1))*16+wg*4+wp;
#pragma unroll
for(int nt=0;nt<NTT;++nt)wgs_epi_tile<PB>(p,S,j,r16,nt,d[nt]);if(!PB)pd=WgsPend{1,u,-1,0};}template<bool PB>__device__ __forceinline__ void wgs_phase(const Params&p,Smem&S,unsigned char*ring,int g0,int g1,int&seq){
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
constexpr int UBL=PB?4:5;WgsPend pd{0,0,0,0};
#pragma unroll 1
for(int gs=wgs_split(PB,g0,g1),ge=g1;;){if(gs>=ge){const int a0=S.wgr[2*PB],a1=S.wgr[2*PB+1],sp=wgs_split(PB,a0,a1);if(ge==a1&&sp>a0){gs=a0;ge=sp;}else break;}const int u=gs>>4,s0=gs&15,s1=min(16,s0+(ge-gs));const int slot=(s1-s0==16)?-1:(s0==0?(int)blockIdx.x:wgs_cta_of(S,PB,u<<4,gridDim.x));const int ntt=(S.jC[u>>UBL]+7)>>3;switch(ntt){
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#if OKC_FT_T>8
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#if OKC_FT_T>32
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
default:wgs_seg<PB,8>(p,S,ring,u,s0,s1,slot,seq,pd);break;
#endif
}gs+=s1-s0;}wgs_flush<PB>(p,S,pd);}
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ int wgs_stage_at(const Smem&S,int nj,int pb,uint32_t x){const int*pre=pb?S.wcpB:S.wcp;int lo=0,hi=nj;while(hi-lo>1){const int mid=(lo+hi)>>1;if((uint32_t)pre[mid]<=x)lo=mid;else hi=mid;}const uint32_t cs=(uint32_t)wgs_cost(pb,S.jC[lo]);return(lo<<(9-pb))+(int)((x-(uint32_t)pre[lo])/cs);}__device__ __noinline__ void sx_ranges_warp(Smem&S){const int lane=TIDX&31,nj=S.njF+S.njS;uint32_t ca=0,cb=0;for(int j0=0;j0<nj;j0+=32){const int j=j0+lane;const int cnt=j<nj?S.jC[j]:1;const uint32_t a=j<nj?(uint32_t)wgs_cost(0,cnt)<<9:0u,b=j<nj?(uint32_t)wgs_cost(1,cnt)<<8:0u;uint32_t ia=a,ib=b;
#pragma unroll
for(int d=1;d<32;d<<=1){const uint32_t ta=__shfl_up_sync(0xffffffffu,ia,d),tb=__shfl_up_sync(0xffffffffu,ib,d);if(lane>=d){ia+=ta;ib+=tb;}}if(j<nj){S.wcp[j]=(int)(ca+ia-a);S.wcpB[j]=(int)(cb+ib-b);}ca+=__shfl_sync(0xffffffffu,ia,31);cb+=__shfl_sync(0xffffffffu,ib,31);}if(lane==0){S.wcp[nj]=(int)ca;S.wcpB[nj]=(int)cb;S.wtot=ca;S.wtotB=cb;}
  __syncwarp();
if(lane<4){const int pb=lane>>1,c=(int)blockIdx.x+(lane&1),G=gridDim.x;const uint32_t tot=pb?cb:ca;S.wgr[lane]=(lane&1)&&c==G?(nj<<(9-pb)):wgs_stage_at(S,nj,pb,tot*(uint32_t)c/(uint32_t)G);}
  __syncwarp();
}__device__ __forceinline__ int wgs_cta_of(const Smem&S,int pb,int s,int G){const uint32_t tot=pb?S.wtotB:S.wtot;const int j=s>>(9-pb);const uint32_t xe=(uint32_t)(pb?S.wcpB:S.wcp)[j]+(uint32_t)((s&((1<<(9-pb))-1))+1)*(uint32_t)wgs_cost(pb,S.jC[j]);int c=(int)(((xe-1)*(unsigned long long)G)/tot);if(c>G-1)c=G-1;while(c+1<G&&tot*(uint32_t)(c+1)/(uint32_t)G<xe)++c;while(c>0&&tot*(uint32_t)c/(uint32_t)G>=xe)--c;return c;}
#endif
template<bool PB,bool BIG>__device__ __forceinline__ void run_phase(const Params&p,Smem&S, __nv_bfloat16*xbuf){const int njF=S.njF,njS=S.njS;const int ubs=PB?UB_B:UB_A,rbs=PB?RB_B:RB_A;const int nS=njS*rbs,nF=njF*ubs;
#if OKC_FATSTATIC
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
if(nF>0)__trap();
#else
if(nF>0){if(BIG)fat_stream<PB,true>(p,S,xbuf,nF,ubs);else fat_stream_ni<PB>(p,S,xbuf,nF,ubs);}
#endif
const int G=gridDim.x,c=blockIdx.x;int v0,v1;const int nSs=nS-dyn_pool(nS,G);
#if OKC_MB2SW&&OKC_WS&&OKC_TINY
(void)nSs;v0=S.wsr[PB?2:0];v1=S.wsr[PB?3:1];
#else
skinny_split<BIG,PB>(nSs,nF,G,c,v0,v1);
#endif
int cB0=0,cBn=0;bool cpf=false;if(!PB){const int nFB=njF*UB_B;if(c>=nFB){int b1;skinny_split<BIG,true>(njS*RB_B-dyn_pool(njS*RB_B,G),nFB,G,c,cB0,b1);cBn=b1-cB0;cpf=OKC_CPFF||njF==0;}}
#if OKC_WS
(void)cpf;(void)cBn;skinny_ring_ws<PB>(p,S,v0,v1,reinterpret_cast<unsigned char*>(xbuf),S.bars,S.seq);
#else
skinny_ring<PB>(p,S,v0,v1,reinterpret_cast<unsigned char*>(xbuf),S.bars,S.seq,reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf)+OKC_NS*UNIT_BYTES),cpf,cB0,cBn,nS,nSs);
#endif
#else
const int v0=(int)((long long)nS*blockIdx.x/gridDim.x),v1=(int)((long long)nS*(blockIdx.x+1)/gridDim.x);skinny_ring<PB>(p,S,v0,v1,reinterpret_cast<unsigned char*>(xbuf),S.bars,S.seq,reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf)+OKC_NS*UNIT_BYTES),false,0,0,nS,nS);
#endif
}
// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
__device__ __forceinline__ float*ss_cur(){
#if OKC_WGS
unsigned long long v;asm volatile("ld.volatile.shared.u64 %0, [%1];\n":"=l"(v):"r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));return reinterpret_cast<float*>(v);
#else
return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
}
#if OKC_BF
// (bf) this CTA's phase-B arrivals; warp 0, after a CTA barrier that follows every epilogue store of the CTA (the WS
// helper warp also fenced its own): per-job credits of its phase-B units / stages [b0, b1) (256 a job in both
// it is awaited now for S.bfl (this CTA credited the last of nSB units).
__device__ __forceinline__ int bf_credit(const Params&p,Smem&S,int b0,int b1,int nSB,bool la){const int tid=TIDX,G=gridDim.x;int*bb=bf_base(p);const int par=S.gen&1;int*dB=bb+BF_DB+par*JMAX;int old=0;if(!la&&b1>b0){const int jf=b0>>RB_B_LOG,jl=(b1-1)>>RB_B_LOG;for(int jj=jf+tid;jj<=jl;jj+=32){const int k=min(b1,(jj+1)*RB_B)-max(b0,jj*RB_B);asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n"::"l"(dB+jj),"r"(k):"memory");}}
  if (tid == 0) {
if(G>255)bf_fail(p,1);const int add=((b1-b0)<<8)+1;asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;\n":"=r"(old):"l"(bb+BF_CNT+par),"r"(add):"memory");if(la)S.bfl=(old+add==(nSB<<8)+G)?1:0;}return old;}
// (bf) thread 0 at the CTA's end: the CTA that counted itself in last bumps the bf generation (every CTA read it at
__device__ __forceinline__ void bf_bump(const Params&p,const Smem&S,int old){if(TIDX==0&&(old&255)==(int)gridDim.x-1)asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n"::"l"(bf_base(p)+BF_GEN),"r"(S.gen+1):"memory");}
// (bf) wait until every job holding a route of token tk has all of its phase-B units / stages credited (warp w < 8 takes
// launch (every reader of them is past its wait by then). The caller syncs the CTA before reading the rows.
__device__ __forceinline__ void bf_wait_token(const Params&p,const Smem&S,int tk){const int tid=TIDX,lane=tid&31,warp=tid>>5;if(warp<8){const int q=S.pos[tk*8+warp];if(q>=0){const int nj=S.njF+S.njS;int j=-1;for(int j0=0;j0<nj;j0+=32){const int jj=j0+lane;const unsigned b=__ballot_sync(0xffffffffu,jj<nj&&S.jS[jj]<=q&&q<S.jS[jj]+S.jC[jj]);if(b){j=j0+__ffs(b)-1;break;}}if(j<0)bf_fail(p,3);if(lane==0)bf_wait_ge(p,bf_base(p)+BF_DB+(S.gen&1)*JMAX+j,RB_B,2);
      __syncwarp();
#if OKC_WGS
if(lane<16)p.doneAs[j*16+lane]=0;if(lane==0)p.xready[j]=0;
#else
#endif
}}}
#endif
#if OKC_M32FE&1
// (m32) warps 0..7: S.m32done[w] = 1 if route w of token tk is not local or its job has all phase-B credits now
#endif
#if OKC_BF&&!OKC_WGS
__device__ __forceinline__ void bf_item(const Params&p,const Smem&S,int tk,int col,const float*wv){float4 acc=make_float4(0.f,0.f,0.f,0.f);float ssv[8];float4 yv[8];
#pragma unroll
for(int s=0;s<8;++s){const int q=S.pos[tk*8+s];ssv[s]=q>=0?__ldcg(ss_cur()+q):0.f;yv[s]=q>=0?__ldcg(reinterpret_cast<const float4*>(p.ybuf+(size_t)q*HD+col)):make_float4(0.f,0.f,0.f,0.f);}
#pragma unroll
for(int s=0;s<8;++s){if(S.pos[tk*8+s]>=0){const float r=wv[s]*rsqrtf(ssv[s]*(1.f/HD)+1e-8f);acc.x+=r*yv[s].x;acc.y+=r*yv[s].y;acc.z+=r*yv[s].z;acc.w+=r*yv[s].w;}}
 __nv_bfloat162 o0=__floats2bfloat162_rn(acc.x,acc.y),o1=__floats2bfloat162_rn(acc.z,acc.w);uint2 o;o.x=*reinterpret_cast<uint32_t*>(&o0);o.y=*reinterpret_cast<uint32_t*>(&o1);*reinterpret_cast<uint2*>(p.out+(size_t)tk*HD+col)=o;}
// pass on the CTA that credited the last unit; CTAs without final items exit at once
__device__ __forceinline__ void bf_tail(const Params&p,Smem&S){
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // (no-op if OKC_BFTRIG triggered at the start)
const int tid=TIDX,G=gridDim.x;constexpr int FSEG=HD/(NT*4);static_assert(FSEG*NT*4==HD,"column final pass");const int nItems=p.M*FSEG;const bool la=OKC_BF==2&&p.M<=OKC_BFLA;
  // the first item's route weights (inputs) before any wait
const int it0=la?0:(int)blockIdx.x;const int tk0=it0<nItems?it0/FSEG:0;float wv[8];
#pragma unroll
for(int s=0;s<8;++s)wv[s]=(it0<nItems&&S.pos[tk0*8+s]>=0)?__ldg(p.topk_w+tk0*8+s):0.f;int old=0;if(tid<32)old=bf_credit(p,S,S.wsr[2],S.wsr[3],S.njS*RB_B,la);if(la){CTA_SYNC();DBG(4);if(S.bfl){
      for (int j = tid; j < S.njS; j += NT) p.doneA[j] = 0;  // every phase-B unit is credited: no reader is left
for(int tk=0;tk<p.M;++tk){int qa[8],nv=0;float wa[8];
#pragma unroll
for(int s=0;s<8;++s){qa[s]=-1;wa[s]=0.f;}
#pragma unroll
for(int s=0;s<8;++s){const int q=S.pos[tk*8+s];if(q>=0){const float w=tk==tk0?wv[s]:__ldg(p.topk_w+tk*8+s);
#pragma unroll
for(int k=0;k<8;++k)if(k==nv){qa[k]=q;wa[k]=w;}++nv;}}float4 acc[FSEG];
#pragma unroll
for(int f=0;f<FSEG;++f)acc[f]=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int c0=0;c0<8;c0+=4){if(c0>=nv)break;float ssv[4];float4 yv[4][FSEG];
#pragma unroll
for(int k=0;k<4;++k){const int q=qa[c0+k];ssv[k]=q>=0?__ldcg(ss_cur()+q):0.f;
#pragma unroll
for(int f=0;f<FSEG;++f)yv[k][f]=q>=0?__ldcg(reinterpret_cast<const float4*>(p.ybuf+(size_t)q*HD+f*(NT*4)+tid*4)):make_float4(0.f,0.f,0.f,0.f);}
#pragma unroll
for(int k=0;k<4;++k)if(qa[c0+k]>=0){const float r=wa[c0+k]*rsqrtf(ssv[k]*(1.f/HD)+1e-8f);
#pragma unroll
for(int f=0;f<FSEG;++f){acc[f].x+=r*yv[k][f].x;acc[f].y+=r*yv[k][f].y;acc[f].z+=r*yv[k][f].z;acc[f].w+=r*yv[k][f].w;}}}
#pragma unroll
for(int f=0;f<FSEG;++f){
 __nv_bfloat162 o0=__floats2bfloat162_rn(acc[f].x,acc[f].y),o1=__floats2bfloat162_rn(acc[f].z,acc[f].w);uint2 o;o.x=*reinterpret_cast<uint32_t*>(&o0);o.y=*reinterpret_cast<uint32_t*>(&o1);*reinterpret_cast<uint2*>(p.out+(size_t)tk*HD+f*(NT*4)+tid*4)=o;}}DBG(5);}bf_bump(p,S,old);
    return;
}
// (no CTA barrier after the credits: warps 1..7 start their token's waits while warp 0's release completes)
for(int it=blockIdx.x;it<nItems;it+=G){const int tk=it/FSEG;bf_wait_token(p,S,tk);CTA_SYNC();DBG(4);float w2[8];
#pragma unroll
for(int s=0;s<8;++s)w2[s]=tk==tk0?wv[s]:(S.pos[tk*8+s]>=0?__ldg(p.topk_w+tk*8+s):0.f);bf_item(p,S,tk,(it%FSEG)*(NT*4)+tid*4,w2);DBG(5);}bf_bump(p,S,old);}
#endif
template<bool BIG>
__global__ void __launch_bounds__(NTL,1)moe_fused(Params p){Smem&S=*reinterpret_cast<Smem*>(smem_raw);
 __nv_bfloat16*xbuf=reinterpret_cast<__nv_bfloat16*>(smem_raw+((sizeof(Smem)+127)/128)*128);const int tid=TIDX;DBG(0);
#if OKC_WGS&&OKC_SXWARM
static_assert(sizeof(Smem)<=32768,"(sx) the warm-up's scratch Smem in the x ring");
#endif
#if OKC_WGS&&OKC_SXWARM
if(tid<NT+32)
#endif
#if!OKC_T8EARLY
asm volatile("griddepcontrol.wait;\n":::"memory");
#endif
#if OKC_WGS
if(tid==0)SXT(0);
#endif
#if OKC_BFTRIG
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // (bf)
#endif
#if OKC_MGNORM
#if!((OKC_WS&&OKC_TINY&&!OKC_WGS)||(OKC_WGS&&OKC_KPERM&&OKC_GATHB&&!(OKC_SXEW&&OKC_SXDX)))
#error "(mg3) OKC_MGNORM: the skinny WS tiny-style builds (MID) or the WGS KPERM + GATHB builds (main32) only"
#endif
if(tid>=NT&&tid<NT+32){
}
#endif
#if OKC_WS
#if OKC_MGWSI
if(tid>=NT+32){mg_ws_issuer(p,S,reinterpret_cast<unsigned char*>(xbuf));return;}
#endif
if(tid>=NT){ws_helper(p,S,reinterpret_cast<unsigned char*>(xbuf));return;}
#endif
#if OKC_MGNORM2
#if!((OKC_WS&&OKC_WSB&&OKC_TINY&&!OKC_WGS)||(OKC_WGS&&!OKC_SXEW))
#error "(mg3) OKC_MGNORM2: the skinny WS (WSB) tiny-style builds or the WGS builds without SXEW only"
#endif
#endif
#if OKC_WGS
if(tid>=NT){if(tid<NT+32)wgs_wproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));else wgs_xproducer(p,S,reinterpret_cast<unsigned char*>(xbuf));
    return;
}
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
if(tid>=NT-32){const int ln=tid&31;
#if OKC_SPLIT
S.fcnt[ln]=0;
    __syncwarp();
for(int i0=0;i0<p.M*8;i0+=32){const int i=i0+ln;int e=-1;if(i<p.M*8){e=__ldg(p.topk_ids+i)-__ldg(p.lo_ptr);if(e<0||e>=p.nloc)e=-1;}const unsigned peers=__match_any_sync(0xffffffffu,e);if(e>=0&&ln==__ffs(peers)-1)atomicAdd(&S.fcnt[e],__popc(peers));}
    __syncwarp();
int jincl=(S.fcnt[ln]+SK_T-1)/SK_T;
#pragma unroll
for(int d=1;d<32;d<<=1){const int v=__shfl_up_sync(0xffffffffu,jincl,d);if(ln>=d)jincl+=v;}const int njob=__shfl_sync(0xffffffffu,jincl,31);const int nS1=njob*RB_A-dyn_pool(njob*RB_A,gridDim.x);const float rG1=__fdividef(1.f,(float)gridDim.x);
#if OKC_MB2SW
const int v01=T8MD(nS1,blockIdx.x,gridDim.x,rG1,true),v11=T8MD(nS1,blockIdx.x+1,gridDim.x,rG1,true);
#else
#endif
const int n1=min(OKC_FAST1,v11-v01);int fex[OKC_FAST1>0?OKC_FAST1:1];
#pragma unroll
for(int i=0;i<OKC_FAST1;++i){
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
fex[i]=i<n1?__ffs(__ballot_sync(0xffffffffu,jincl>jj))-1:0;}
#elif OKC_F1EARLY
uint32_t m=0;const int E8=p.M*8;const int ev0=ln<E8?T8LD(p.topk_ids+ln):0,ev1=ln+32<E8?T8LD(p.topk_ids+ln+32):0;if(ln==0){for(int k=0;k<12;++k)mbar_init(S.bars+k,1);
#if OKC_WS
for(int k=0;k<OKC_NS;++k)mbar_init(S.wse+k,NW);for(int k=0;k<NRB;++k){mbar_init(S.wsrf+k,(OKC_WSB&&!OKC_MB2BNB)?1:NW);mbar_init(S.wsre+k,1);}
#endif
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");}if(ln<E8){const int e=ev0-T8LD(p.lo_ptr);if(e>=0&&e<p.nloc)m|=1u<<e;}if(ln+32<E8){const int e=ev1-T8LD(p.lo_ptr);if(e>=0&&e<p.nloc)m|=1u<<e;}for(int i=ln+64;i<E8;i+=32){const int e=T8LD(p.topk_ids+i)-T8LD(p.lo_ptr);if(e>=0&&e<p.nloc)m|=1u<<e;}m=__reduce_or_sync(0xffffffffu,m);
#if OKC_T8EARLY
if(ln==0)S.t8m=m;
#endif
#else
#endif
if(ln==0){
#if OKC_SPLIT||!OKC_F1EARLY
for(int k=0;k<12;++k)mbar_init(S.bars+k,1);
#if OKC_WS
for(int k=0;k<OKC_NS;++k)mbar_init(S.wse+k,NW);for(int k=0;k<NRB;++k){mbar_init(S.wsrf+k,(OKC_WSB&&!OKC_MB2BNB)?1:NW);mbar_init(S.wsre+k,1);}
#endif
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
#endif
#if OKC_SPLIT
const int v0=v01,n=n1;
#else
const int nS=__popc(m)*RB_A-dyn_pool(__popc(m)*RB_A,gridDim.x);const float rG=__fdividef(1.f,(float)gridDim.x);const int v0=T8MD(nS,blockIdx.x,gridDim.x,rG,true),v1=T8MD(nS,blockIdx.x+1,gridDim.x,rG,true);const int n=min(OKC_FAST1,v1-v0);
#endif
asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#if OKC_SPLIT
#pragma unroll
for(int i=0;i<OKC_FAST1;++i){if(i>=n)break;const int v=v0+i;const int e=fex[i];
#else
for(int i=0;i<n;++i){const int v=v0+i;const int e=(int)__fns(m,0,(v>>RB_A_LOG)+1);
#endif
const unsigned char*src=p.wAu+((size_t)e*RB_A+(v&(RB_A-1)))*(size_t)UNIT_G;unsigned char*slot=reinterpret_cast<unsigned char*>(xbuf)+i*UNIT_BYTES;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(S.bars+i)),"r"(UNIT_G):"memory");asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX" [%0], [%1], %2, [%3]" L2H_OPERAND";\n"::"r"(smem_u32(slot)),"l"(src),"r"(UNIT_G),"r"(smem_u32(S.bars+i))L2H_ARG:"memory");}S.preissued=n>0?n:0;
}}
#endif
#if OKC_XPF2&&!OKC_T8EARLY
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
for(int li=blockIdx.x*NT+tid;li<p.M*(HD*2/128);li+=gridDim.x*NT)asm volatile("prefetch.global.L2 [%0];\n"::"l"(reinterpret_cast<const char*>(p.x)+(size_t)li*128));
#endif
for(int i=tid;i<(OKC_PRMTSC?0:256);i+=NT){const int sgn=i>>7,ex=(i>>3)&15,mt=i&7;uint32_t b;if(ex==15&&mt==7){b=0xFFFFu;
    } else {
float v=ex==0?(float)mt*0x1p-9f:(1.f+(float)mt*0.125f)*__int_as_float((ex-7+127)<<23);v*=0x1p64f;b=__float_as_uint(sgn?-v:v)>>16;}S.lut[i]=b|(b<<16);}
  if (tid == 0) {
#if!FAST1_ON
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&OKC_USE_TMA
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
for(int k=0;k<BX_E+WGS_NX;++k)mbar_init(S.bars+k,k<BW_E?1:k<BX_F?NW:k<BX_E?1:NW);
#else
#endif
#else
for(int k=0;k<12;++k)mbar_init(S.bars+k,NT);
#endif
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
#endif
S.preissued=0;
#endif
S.seq=0;S.fseq=0;S.preissuedB=0;
S.xbuf_ptr=xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
#if OKC_BF
    // (bf) bf launch generation (bumped by the last CTA to count itself in, after every CTA read it here)
const int gen=ld_acquire(bf_base(p)+BF_GEN);S.gen=gen;S.ssp=reinterpret_cast<float*>(bf_base(p)+BF_SS)+(gen&1)*EMAX;
#else
#if!OKC_T8EARLY
const int gen=*reinterpret_cast<volatile const int*>(p.ctr+3);S.gen=gen;S.ssp=(gen&1)?p.ss1:p.ss;
#endif
#endif
}
#if SKDYN
for(int i=tid;i<JMAX;i+=NT)S.dync[i]=0;
#endif
route(p,S);
#if OKC_WGS&&OKC_WGSPR
__threadfence_block();asm volatile("bar.arrive 7, %0;\n"::"n"(NT+32):"memory");
#endif
DBG(1);
{
#if OKC_BF
    // (bf) the other copy of every bf flag (used by the previous bf launch, complete) for the next one
{const int o=(S.gen+1)&1;int*bb=bf_base(p);float*oss=reinterpret_cast<float*>(bb+BF_SS)+o*EMAX;for(int i=blockIdx.x*NT+tid;i<EMAX+JMAX+1;i+=gridDim.x*NT){if(i<EMAX)oss[i]=0.f;else if(i<EMAX+JMAX)bb[BF_DB+o*JMAX+(i-EMAX)]=0;else bb[BF_CNT+o]=0;}}
#else
#if!OKC_T8EARLY
float*other=(S.gen&1)?p.ss:p.ss1;for(int i=blockIdx.x*NT+tid;i<EMAX;i+=gridDim.x*NT)other[i]=0.f;if(blockIdx.x==0&&tid==0)p.ctr[4+((S.gen+1)&1)]=0;
#endif
#endif
}
#if OKC_WS
if (tid == 0) {
const int G=gridDim.x,c=blockIdx.x;const float rG=__fdividef(1.f,(float)G);const int nA=S.njS*RB_A,nB=S.njS*RB_B;S.wsr[0]=T8MD(nA,c,G,rG,true);S.wsr[1]=T8MD(nA,c+1,G,rG,true);S.wsr[2]=T8MD(nB,c,G,rG,false);S.wsr[3]=T8MD(nB,c+1,G,rG,false);}WS_JOIN();
#if OKC_T8EARLY
asm volatile("griddepcontrol.wait;\n":::"memory");
#if OKC_XPF2
for(int li=blockIdx.x*NT+tid;li<p.M*(HD*2/128);li+=gridDim.x*NT)asm volatile("prefetch.global.L2 [%0];\n"::"l"(reinterpret_cast<const char*>(p.x)+(size_t)li*128));
#endif
#endif
#endif
#if OKC_WGS
if(tid==0)SXT2(0);
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
const int nj=S.njF+S.njS;int carry=0;for(int j0=0;j0<nj;j0+=32){const int j=j0+tid;const int v=j<nj?(((S.jC[j]+7)>>3)<<3):0;int incl=v;
#pragma unroll
for(int d=1;d<32;d<<=1){const int t=__shfl_up_sync(0xffffffffu,incl,d);if(tid>=d)incl+=t;}if(j<nj)S.jrow[j]=carry+incl-v;carry+=__shfl_sync(0xffffffffu,incl,31);}if(tid==0)S.jrow[nj]=carry;}CTA_SYNC();if(tid==0)SXT2(1);
  // every CTA's first weight stages
#if OKC_MGNORM && !OKC_MGOV
  asm volatile("bar.sync 13, %0;\n" ::"n"(NT + 32) : "memory");  // (mg3) the weights producer wrote S.mgrs
#endif
wgs_gather(p,S);
#if!OKC_WGSFIT
DBG(7);
#endif
#if OKC_SXEW
#else
WS_JOIN();
#endif
#if!OKC_WGSFIT
DBG(6);
#endif
{unsigned char*ring=reinterpret_cast<unsigned char*>(xbuf);int seq=0;wgs_phase<false>(p,S,ring,S.wgr[0],S.wgr[1],seq);DBG(2);wgs_phase<true>(p,S,ring,S.wgr[2],S.wgr[3],seq);DBG(3);}
#else
run_phase<false,BIG>(p,S,xbuf);DBG(2);
#if OKC_T8EARLY
{const int gen=*reinterpret_cast<volatile const int*>(p.ctr+3);if(tid==0){S.gen=gen;S.ssp=(gen&1)?p.ss1:p.ss;}float*other=(gen&1)?p.ss:p.ss1;for(int i=blockIdx.x*NT+tid;i<EMAX;i+=gridDim.x*NT)other[i]=0.f;if(blockIdx.x==0&&tid==0)p.ctr[4+((gen+1)&1)]=0;}
#endif
run_phase<true,BIG>(p,S,xbuf);DBG(3);
#endif
#if OKC_WS
WS_JOIN();
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_FINPF&&OKC_FINCOL&&!OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
constexpr int FSEGP=HD/(NT*4);const int itp=blockIdx.x;const bool hasp=itp<p.M*FSEGP;const int tkp=hasp?itp/FSEGP:0;int qvp[8];float wvp[8];
#pragma unroll
for(int s=0;s<8;++s){qvp[s]=hasp?(int)S.pos[tkp*8+s]:-1;wvp[s]=(qvp[s]>=0)?__ldg(p.topk_w+tkp*8+s):0.f;}
#endif
CTA_SYNC();
#if OKC_BF && OKC_WGS  // (bf) no grid barrier: this CTA's phase-B stage credits (final tokens wait for their jobs)
if(tid<32)bf_bump(p,S,bf_credit(p,S,S.wgr[2],S.wgr[3],0,false));
#else
  if (tid == 0) {
int*bc=p.ctr+4+(S.gen&1);
    __threadfence();
const int old=atomicAdd(bc,1);if(old==(int)gridDim.x-1)atomicAdd(p.ctr+3,1);while(dk_lt(bc,(int)gridDim.x))__nanosleep(64);
}CTA_SYNC();
#endif
DBG(4);
#if!(OKC_BF&&OKC_WGS)
{const int G=gridDim.x,i0=blockIdx.x*NT+tid;if(i0<2)p.ctr[i0]=0;for(int i=i0;i<JMAX;i+=G*NT)p.doneA[i]=0;
}
#endif
#if OKC_WGS&&OKC_WGSFINSS&&OKC_M32SS
{constexpr int K=OKC_M32SS,CPT=HD/K/NT;static_assert(CPT*NT*K==HD&&(CPT==8||CPT==4||CPT==2),"(m32) final split");if(p.M>32)__trap();float*red=reinterpret_cast<float*>(xbuf);const int lane=tid&31,warp=tid>>5;for(int it=blockIdx.x;it<p.M*K;it+=gridDim.x){const int tk=it/K,c0=(it%K)*(HD/K)+tid*CPT;float twl=0.f;if(warp<8&&lane==0&&S.pos[tk*8+warp]>=0)twl=__ldg(p.topk_w+tk*8+warp);bf_wait_token(p,S,tk);CTA_SYNC();int qv[8];
#pragma unroll
for(int sl=0;sl<8;++sl)qv[sl]=S.pos[tk*8+sl];float y[8][CPT];
#pragma unroll
for(int sl=0;sl<8;++sl){const float*src=p.ybuf+(size_t)(qv[sl]>=0?qv[sl]:0)*HD+c0;if constexpr(CPT==8){float4 a=make_float4(0.f,0.f,0.f,0.f),b=a;if(qv[sl]>=0){a=__ldcg(reinterpret_cast<const float4*>(src));b=__ldcg(reinterpret_cast<const float4*>(src)+1);}y[sl][0]=a.x;y[sl][1]=a.y;y[sl][2]=a.z;y[sl][3]=a.w;y[sl][4]=b.x;y[sl][5]=b.y;y[sl][6]=b.z;y[sl][7]=b.w;}else if constexpr(CPT==4){float4 a=make_float4(0.f,0.f,0.f,0.f);if(qv[sl]>=0)a=__ldcg(reinterpret_cast<const float4*>(src));y[sl][0]=a.x;y[sl][1]=a.y;y[sl][2]=a.z;y[sl][3]=a.w;
        } else {
float2 a=make_float2(0.f,0.f);if(qv[sl]>=0)a=__ldcg(reinterpret_cast<const float2*>(src));y[sl][0]=a.x;y[sl][1]=a.y;}}if(warp<8){const int q=S.pos[tk*8+warp];float ss=0.f;if(q>=0){const float4*ps=reinterpret_cast<const float4*>(m32_ssp(p)+(size_t)q*256+lane*8);const float4 a=__ldcg(ps),b=__ldcg(ps+1);ss=((((((a.x+a.y)+a.z)+a.w)+b.x)+b.y)+b.z)+b.w;}
#pragma unroll
for(int o=16;o>0;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);if(lane==0)red[warp]=q>=0?twl*rsqrtf(ss*(1.f/HD)+1e-8f):0.f;}CTA_SYNC();float acc[CPT];
#pragma unroll
for(int i=0;i<CPT;++i)acc[i]=0.f;
#pragma unroll
for(int sl=0;sl<8;++sl)if(qv[sl]>=0){const float r=red[sl];
#pragma unroll
for(int i=0;i<CPT;++i)acc[i]+=r*y[sl][i];}uint32_t ow[CPT/2];
#pragma unroll
for(int i=0;i<CPT/2;++i){
 __nv_bfloat162 v=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);ow[i]=*reinterpret_cast<uint32_t*>(&v);}
 __nv_bfloat16*dst=p.out+(size_t)tk*HD+c0;if constexpr(CPT==8)*reinterpret_cast<uint4*>(dst)=make_uint4(ow[0],ow[1],ow[2],ow[3]);else if constexpr(CPT==4)*reinterpret_cast<uint2*>(dst)=make_uint2(ow[0],ow[1]);else*reinterpret_cast<uint32_t*>(dst)=ow[0];CTA_SYNC();}}
#elif OKC_WGS&&OKC_WGSFINSS
{static_assert(HD==NT*8,"8 columns per thread");float*red=reinterpret_cast<float*>(xbuf);const int lane=tid&31,warp=WARP_IDX(tid);for(int tk=blockIdx.x;tk<p.M;tk+=gridDim.x){
#if OKC_BMFR
      float twv[8];  // (bm) route weights (an input) before the token's wait
#pragma unroll
for(int sl=0;sl<8;++sl)twv[sl]=S.pos[tk*8+sl]>=0?__ldg(p.topk_w+tk*8+sl):0.f;
#endif
#if OKC_M32FE&1
      // (m32) the rows of routes whose jobs are already complete go out before the wait for the others (same values:
// a job's rows are final once its credits are in; acquire by lane 0, then the CTA barrier, as bf_wait_token)
m32_probe_token(p,S,tk);CTA_SYNC();int qv[8];
#pragma unroll
for(int sl=0;sl<8;++sl)qv[sl]=S.pos[tk*8+sl];float ps[8];float4 ya[8],yb[8];int m32e=0;
#pragma unroll
for(int sl=0;sl<8;++sl){ps[sl]=0.f;ya[sl]=make_float4(0.f,0.f,0.f,0.f);yb[sl]=make_float4(0.f,0.f,0.f,0.f);if(qv[sl]>=0&&S.m32done[sl]){const float4*src=reinterpret_cast<const float4*>(p.ybuf+(size_t)qv[sl]*HD)+tid*2;const float4 a=__ldcg(src),b=__ldcg(src+1);ps[sl]=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w+b.x*b.x+b.y*b.y+b.z*b.z+b.w*b.w;ya[sl]=a;yb[sl]=b;m32e|=1<<sl;}}bf_wait_token(p,S,tk);CTA_SYNC();
#pragma unroll
for(int sl=0;sl<8;++sl){if(qv[sl]>=0&&!((m32e>>sl)&1)){const float4*src=reinterpret_cast<const float4*>(p.ybuf+(size_t)qv[sl]*HD)+tid*2;const float4 a=__ldcg(src),b=__ldcg(src+1);ps[sl]=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w+b.x*b.x+b.y*b.y+b.z*b.z+b.w*b.w;ya[sl]=a;yb[sl]=b;}}
#else
#if OKC_BF
bf_wait_token(p,S,tk);CTA_SYNC();
#endif
int qv[8];
#pragma unroll
for(int sl=0;sl<8;++sl)qv[sl]=S.pos[tk*8+sl];float ps[8];
#if OKC_BMFR && OKC_SWYBF
uint4 yr[8];
#elif OKC_BMFR
#endif
#pragma unroll
for(int sl=0;sl<8;++sl){ps[sl]=0.f;
#if OKC_BMFR && OKC_SWYBF
yr[sl]=make_uint4(0u,0u,0u,0u);
#elif OKC_BMFR
#endif
if(qv[sl]>=0){
#if OKC_SWYBF
 const uint4 y8=__ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf)+(size_t)qv[sl]*HD)+tid);float4 a,b;sw_unpack8(y8,a,b);
#if OKC_BMFR
yr[sl]=y8;
#endif
#else
#endif
ps[sl]=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w+b.x*b.x+b.y*b.y+b.z*b.z+b.w*b.w;
}}
#endif
#pragma unroll
for(int sl=0;sl<8;++sl)if(qv[sl]>=0){
#pragma unroll
for(int o=16;o>0;o>>=1)ps[sl]+=__shfl_xor_sync(0xffffffffu,ps[sl],o);}
#if OKC_M32FE&2
#else
if(lane==0){
#pragma unroll
for(int sl=0;sl<8;++sl)red[warp*8+sl]=ps[sl];}CTA_SYNC();if(tid<8){float tsum=0.f;for(int w=0;w<NW;++w)tsum+=red[w*8+tid];red[NW*8+tid]=tsum;}CTA_SYNC();
#endif
float acc[8];
#pragma unroll
for(int i=0;i<8;++i)acc[i]=0.f;
#pragma unroll
for(int sl=0;sl<8;++sl)if(qv[sl]>=0){
#if OKC_BMFR && OKC_SWYBF
const float r=twv[sl]*rsqrtf(red[NW*8+sl]*(1.f/HD)+1e-8f);float4 a,b;sw_unpack8(yr[sl],a,b);
#elif OKC_BMFR
#elif OKC_SWYBF
const float r=p.topk_w[tk*8+sl]*rsqrtf(red[NW*8+sl]*(1.f/HD)+1e-8f);float4 a,b;sw_unpack8(__ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf)+(size_t)qv[sl]*HD)+tid),a,b);
#else
#endif
acc[0]+=r*a.x;acc[1]+=r*a.y;acc[2]+=r*a.z;acc[3]+=r*a.w;acc[4]+=r*b.x;acc[5]+=r*b.y;acc[6]+=r*b.z;acc[7]+=r*b.w;}uint4 o;uint32_t*ow=reinterpret_cast<uint32_t*>(&o);
#pragma unroll
for(int i=0;i<4;++i){
 __nv_bfloat162 v=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);ow[i]=*reinterpret_cast<uint32_t*>(&v);}*reinterpret_cast<uint4*>(p.out+(size_t)tk*HD+tid*8)=o;
CTA_SYNC();}}
#elif OKC_FINCOL
constexpr int FSEG=HD/(NT*4);int it0=blockIdx.x;
#if OKC_FINPF
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
const int col=(itp%FSEG)*(NT*4)+tid*4;float ssv[8];float4 yv[8];
#pragma unroll
for(int s=0;s<8;++s){ssv[s]=qvp[s]>=0?__ldcg(ss_cur()+qvp[s]):0.f;yv[s]=qvp[s]>=0?__ldcg(reinterpret_cast<const float4*>(p.ybuf+(size_t)qvp[s]*HD+col)):make_float4(0.f,0.f,0.f,0.f);}float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<8;++s){if(qvp[s]>=0){const float r=wvp[s]*rsqrtf(ssv[s]*(1.f/HD)+1e-8f);acc.x+=r*yv[s].x;acc.y+=r*yv[s].y;acc.z+=r*yv[s].z;acc.w+=r*yv[s].w;}}
 __nv_bfloat162 o0=__floats2bfloat162_rn(acc.x,acc.y),o1=__floats2bfloat162_rn(acc.z,acc.w);uint2 o;o.x=*reinterpret_cast<uint32_t*>(&o0);o.y=*reinterpret_cast<uint32_t*>(&o1);*reinterpret_cast<uint2*>(p.out+(size_t)tkp*HD+col)=o;}it0+=gridDim.x;
#endif
for(int it=it0;it<p.M*FSEG;it+=gridDim.x){const int tk=it/FSEG,col=(it%FSEG)*(NT*4)+tid*4;float4 acc=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int s=0;s<8;++s){const int q=S.pos[tk*8+s];if(q>=0){const float r=p.topk_w[tk*8+s]*rsqrtf(__ldcg(ss_cur()+q)*(1.f/HD)+1e-8f);const float4 v=__ldcg(reinterpret_cast<const float4*>(p.ybuf+(size_t)q*HD+col));acc.x+=r*v.x;acc.y+=r*v.y;acc.z+=r*v.z;acc.w+=r*v.w;}}
 __nv_bfloat162 o0=__floats2bfloat162_rn(acc.x,acc.y),o1=__floats2bfloat162_rn(acc.z,acc.w);uint2 o;o.x=*reinterpret_cast<uint32_t*>(&o0);o.y=*reinterpret_cast<uint32_t*>(&o1);*reinterpret_cast<uint2*>(p.out+(size_t)tk*HD+col)=o;}
#else
for(int tk=blockIdx.x;tk<p.M;tk+=gridDim.x){float acc[16];
#pragma unroll
for(int i=0;i<16;++i)acc[i]=0.f;
#pragma unroll
for(int s=0;s<8;++s){const int q=S.pos[tk*8+s];if(q>=0){const float r=p.topk_w[tk*8+s]*rsqrtf(__ldcg(ss_cur()+q)*(1.f/HD)+1e-8f);const float4*src=reinterpret_cast<const float4*>(p.ybuf+(size_t)q*HD)+tid*4;
#pragma unroll
for(int i=0;i<4;++i){float4 v=__ldcg(src+i);acc[4*i]+=r*v.x;acc[4*i+1]+=r*v.y;acc[4*i+2]+=r*v.z;acc[4*i+3]+=r*v.w;}}}uint4 o[2];uint32_t*ow=reinterpret_cast<uint32_t*>(o);
#pragma unroll
for(int i=0;i<8;++i){
 __nv_bfloat162 v=__floats2bfloat162_rn(acc[2*i],acc[2*i+1]);ow[i]=*reinterpret_cast<uint32_t*>(&v);}uint4*dst=reinterpret_cast<uint4*>(p.out+(size_t)tk*HD+tid*16);dst[0]=o[0];dst[1]=o[1];}
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}
}  // namespace okc
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes(){size_t base=((sizeof(okc::Smem)+127)/128)*128;
#if OKC_WGS
return base+(size_t)okc::WGS_NS*okc::UNIT_BYTES+(size_t)okc::WGS_NX*okc::WGS_XS;
#endif
size_t xa=(size_t)OKC_NS*okc::UNIT_BYTES+(OKC_SKT>8?(size_t)okc::NW*8*okc::X1P*2:0);size_t xb=(size_t)okc::NSF*okc::UNIT_BYTES+2*(size_t)okc::FT_T*okc::XP_FT*2;return base+(xa>xb?xa:xb);}
static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
#if OKC_MGNORM || OKC_MGNORM2
struct MgIn{const float*ss;const float*w;int ld,np;float eps;};
static MgIn g_mg3 = {nullptr, nullptr, 0, 0, 0.f};  // (mg3) set by okc_run_mg for the one okc_run call it makes
#endif
void okc_set_pdl(int64_t on){g_okc_pdl=on?1:0;}
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
torch::Tensor tw,torch::Tensor out,torch::Tensor lot,int64_t nloc,int64_t grid){okc::Params p;p.wA=(const uint4*)w[0].data_ptr();p.sA=(const uint4*)w[1].data_ptr();p.gsA=(const float*)w[2].data_ptr();p.wB=(const uint4*)w[3].data_ptr();p.sB=(const uint4*)w[4].data_ptr();p.gsB=(const float*)w[5].data_ptr();p.lut=(const uint32_t*)w[6].data_ptr();p.normw=(const __nv_bfloat16*)w[7].data_ptr();p.wAf=(const unsigned char*)w[8].data_ptr();p.wBf=(const unsigned char*)w[9].data_ptr();p.wAu=(const unsigned char*)w[10].data_ptr();p.wBu=(const unsigned char*)w[11].data_ptr();if(w.size()>13){p.wAn=(const unsigned char*)w[12].data_ptr();p.wBn=(const unsigned char*)w[13].data_ptr();}else{p.wAn=p.wAf;p.wBn=p.wBf;}
#if OKC_WGS
TORCH_CHECK(w.size()>13,"OKC_WGS needs the WGS weight copies (w[12], w[13])");TORCH_CHECK((size_t)scratch[1].numel()>=(size_t)okc::EMAX+(size_t)okc::EMAX*okc::HD+okc::WGS_FIXF,"OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");p.wAs=(const unsigned char*)w[12].data_ptr();p.wBs=(const unsigned char*)w[13].data_ptr();
#else
p.wAs=nullptr;p.wBs=nullptr;
#endif
p.zero=0;p.x=(const __nv_bfloat16*)x.data_ptr();p.topk_ids=(const int*)ids.data_ptr();p.topk_w=(const float*)tw.data_ptr();p.M=(int)x.size(0);p.lo=0;p.lo_ptr=(const int*)lot.data_ptr();p.nloc=(int)nloc;
#if OKC_WGS&&OKC_RLOAD
TORCH_CHECK(((uintptr_t)ids.data_ptr()&15)==0&&ids.is_contiguous(),"topk_ids must be 16 B aligned and contiguous");
#endif
int*ib=(int*)scratch[0].data_ptr();p.ctr=ib;p.doneA=ib+8;p.ss=(float*)scratch[1].data_ptr();TORCH_CHECK(scratch[0].numel()>=8+1024+okc::EMAX,"scratch[0] needs the second ss copy");
#if OKC_BF
TORCH_CHECK(scratch[0].numel()>=8+1024+okc::EMAX+okc::BF_INTS,"(bf) scratch[0] needs the bf area");
#endif
p.ss1=reinterpret_cast<float*>(ib+8+1024);p.ybuf=p.ss+okc::EMAX;p.inter=(__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
TORCH_CHECK((size_t)scratch[2].numel()>=((size_t)okc::EMAX+2*(size_t)okc::WGS_XROWS)*okc::HD,"OKC_WGS needs xA / xB after inter (scratch[2])");p.xA=p.inter+(size_t)okc::EMAX*okc::HD;p.xB=p.xA+(size_t)okc::WGS_XROWS*okc::HD;p.xready=ib+8+512;p.doneAs=reinterpret_cast<int*>(p.ybuf+(size_t)okc::EMAX*okc::HD+(size_t)2*okc::WGS_SLOTS*4*okc::WGS_FIXW)+2*okc::WGS_SLOTS*4;
#else
p.xA=p.xB=nullptr;p.xready=nullptr;p.doneAs=nullptr;
#endif
 p.out=(__nv_bfloat16*)out.data_ptr();p.dbg=scratch.size()>3?(unsigned long long*)scratch[3].data_ptr():nullptr;
#if OKC_MGNORM || OKC_MGNORM2
 TORCH_CHECK(g_mg3.ss!=nullptr,"(mg3) an OKC_MGNORM build runs through okc_run_mg");TORCH_CHECK(p.M>=1&&p.M<=(OKC_WGS?32:16),"(mg3) OKC_MGNORM: at most 16 (skinny) / 32 (WGS) tokens");p.mgss=g_mg3.ss;p.mgw=g_mg3.w;p.mgld=g_mg3.ld;p.mgnp=g_mg3.np;p.mgeps=g_mg3.eps;
#endif
static bool attr=false;size_t sm=okc_smem_bytes();if(!attr){cudaError_t e0=cudaFuncSetAttribute(okc::moe_fused<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)sm);cudaError_t e1=cudaFuncSetAttribute(okc::moe_fused<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)sm);
#if OKC_LAUNCHCHK
#else
(void)e0;(void)e1;
#endif
attr=true;}cudaStream_t st=at::cuda::getCurrentCUDAStream();if(g_okc_pdl){cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)grid);cfg.blockDim=dim3(okc::NTL);cfg.dynamicSmemBytes=sm;cfg.stream=st;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=1;if(p.M>=OKC_BIGM)cudaLaunchKernelEx(&cfg,okc::moe_fused<true>,p);else cudaLaunchKernelEx(&cfg,okc::moe_fused<false>,p);
    return;
}if(p.M>=OKC_BIGM)okc::moe_fused<true><<<(int)grid,okc::NTL,sm,st>>>(p);else okc::moe_fused<false><<<(int)grid,okc::NTL,sm,st>>>(p);
}
#if OKC_MGNORM || OKC_MGNORM2
// (mg3) OKC_MGNORM2: x = q = bf16(p_bf * nw) (the pooler's), pnw unused (any tensor; pass state["pre_norm_w"]).
// pnw FP32 [HD]. Any OKC_MGNORM build (skinny WS TINY-style: TINY / TINY2 / MID; WGS KPERM: main32), M <= 2 NW.
void okc_run_mg(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid, torch::Tensor ssp,
torch::Tensor pnw,double eps){TORCH_CHECK(ssp.scalar_type()==torch::kFloat32&&ssp.dim()==2&&ssp.stride(1)==1&&ssp.size(0)>=x.size(0)&&ssp.size(1)>=8&&ssp.size(1)<=OKC_MGNP&&ssp.size(1)%8==0&&ssp.stride(0)%4==0&&((uintptr_t)ssp.data_ptr()&15)==0&&ssp.is_cuda(),"(mg3) ssp: FP32 [>= M][NP], NP a multiple of 8 <= OKC_MGNP, row stride a multiple of 4, 16 B aligned");
g_mg3={(const float*)ssp.data_ptr(),(const float*)pnw.data_ptr(),(int)ssp.stride(0),(int)ssp.size(1),(float)eps};okc_run(w,scratch,x,ids,tw,out,lot,nloc,grid);g_mg3={nullptr,nullptr,0,0,0.f};}
#endif
"""
MO_DQ8=True
MO_ROT=False
MO_MID_MAX=16
_VJ_CPP=r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
_VJ_EXTS= {}
_VJ_MAIN= ("-DOKC_NW=16","-DOKC_FAST1=0","-DOKC_EPI4=0","-DOKC_WGS=1")
_VJ_TINY= ("-DOKC_NW=8","-DOKC_TINY=1","-DOKC_EPI4=0","-DOKC_FAST1=2","-DOKC_L2H=0","-DOKC_NACC=4","-DOKC_UWARP=0",
 "-DOKC_WS=1","-DOKC_WSB=1","-DOKC_WSBL=2","-DOKC_WSBLK=2","-DOKC_FINPF=1")
_VJ_TINY2= ("-DOKC_NW=8","-DOKC_TINY=1","-DOKC_CPF=0","-DOKC_EPI4=0","-DOKC_FAST1=2","-DOKC_NACC=4","-DOKC_UWARP=0",
 "-DOKC_WS=1","-DOKC_WSB=1","-DOKC_WSBL=2","-DOKC_WSBLK=1","-DOKC_FINPF=1")
_VJ_MID= ("-DOKC_NW=8","-DOKC_TINY=1","-DOKC_SPLIT=1","-DOKC_CPF=0","-DOKC_EPI4=0","-DOKC_FAST1=2","-DOKC_NACC=4",
 "-DOKC_UWARP=0","-DOKC_WS=1","-DOKC_WSB=1","-DOKC_WSBL=2","-DOKC_WSBLK=2","-DOKC_FINPF=1")
_VJ_FALLBACK= ("-DOKC_CPF=0","-DOKC_CPFF=0","-DOKC_DYNK=7","-DOKC_EARLYN=2","-DOKC_EPI4=0","-DOKC_FCOSTB=35",
 "-DOKC_FCOSTBB=36","-DOKC_FINCOL=0","-DOKC_FPF=5")
_VJ_MMAX=384
_VJ_EMAX=_VJ_MMAX*8
_VJ_FIXF=2*160*4*4096+2*160*4+136*16
_VJ_XROWS=_VJ_EMAX+8* (32+_VJ_EMAX//32+8)
def _vj_ext(defines):
 defines=tuple(defines)+ ("-DOKC_DQ7=1",)
 if defines not in _VJ_EXTS:
  from torch.utils.cpp_extension import load_inline
  tag="_".join(d.replace("=","").replace("-D","").lower()for d in defines)
  import hashlib
  tag=hashlib.md5(tag.encode()).hexdigest()[:10]
  _VJ_EXTS[defines]=load_inline(
 name=f"okc_bfs5_v1_{tag}",cpp_sources=_VJ_CPP,cuda_sources=_MO_CU,
 functions=["okc_run","okc_set_pdl"],
 extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo","-DOKC_NS=3","-DOKC_FNST=4",
 "-DOKC_NSF=3",*defines],verbose=False)
  _VJ_EXTS[defines].okc_set_pdl(1)
 return _VJ_EXTS[defines]
_VJ_REG_HJ= [(0,0), (1,0), (0,2), (1,2)]
def _vj_stored_pos(dq8=False):
 pos= {}
 for R in range(4):
  for up in range(2):
   outb= {0:6+16*up,1:7+16*up,2:8+16*up,3:15+16*up}
   for b,o in outb.items():
    d= (0,22,19, (30,25,25,20)[b])[R]if dq8 else (0,28,22,18 if b==2 else 26)[R]
    pos[(R,up,b)]= (o+d)%32
 assert sorted(pos.values())==list(range(32))
 return pos
_VJ_POS=_vj_stored_pos()
_MO_POS8=_vj_stored_pos(True)
def _vj_pack_codes(codes,rows,pos=_VJ_POS):
 c=codes.index_select(0,rows)
 R=c.shape[0]
 nib=torch.stack((c&0xF,c>>4),-1).reshape(R,-1)
 nb=R//16
 n=nib.view(nb,2,8,8,8,4,4,4).permute(0,3,4,2,5,6,1,7).to(torch.int64)
 word=torch.zeros(n.shape[:-2],dtype=torch.int64,device=codes.device)
 for Rg, (h,j0)in enumerate(_VJ_REG_HJ):
  for up in range(2):
   code=n[...,h,j0+up]
   for b in range(4):
    word|= ((code>>b)&1)<<pos[(Rg,up,b)]
 word=torch.where(word>=2**31,word-2**32,word).to(torch.int32)
 return word.contiguous().view(-1)
def _vj_pack_scales(sf,rows):
 s=sf.view(torch.uint8).index_select(0,rows)
 nb=s.shape[0]//16
 return s.view(nb,2,8,8,8,4).permute(0,3,2,5,4,1).contiguous().view(-1)
def _vj_fat_order(codes,scales):
 nub=codes.numel()// (16*8*8*32*4)
 c=codes.view(nub,16,8,2,4,32,4).permute(0,2,3,1,4,5,6).contiguous()
 c=c.view(torch.uint8).view(nub,16,32768)
 s=scales.view(nub,16,8,32,2,4,2).permute(0,2,4,1,3,5,6).contiguous().view(nub,16,4096)
 return torch.cat([c,s],dim=2).contiguous().view(-1)
def _vj_unit_order(codes,scales):
 nblk=codes.numel()// (8*8*32*4)
 c=codes.contiguous().view(torch.uint8).view(nblk,32768)
 s=scales.contiguous().view(nblk,4096)
 return torch.cat([c,s],dim=1).contiguous().view(-1)
def _vj_pack_codes_nat(codes,rows,pos=_VJ_POS):
 c=codes.index_select(0,rows)
 R=c.shape[0]
 nib=torch.stack((c&0xF,c>>4),-1).reshape(R,-1)
 nb=R//16
 n=nib.view(nb,2,8,8,8,4,2,4,2).permute(0,3,4,2,7,5,1,6,8).to(torch.int64)
 word=torch.zeros(n.shape[:-3],dtype=torch.int64,device=codes.device)
 for Rg, (h,q)in enumerate(((0,0), (1,0), (0,1), (1,1))):
  for up in range(2):
   code=n[...,h,q,up]
   for b in range(4):
    word|= ((code>>b)&1)<<pos[(Rg,up,b)]
 word=torch.where(word>=2**31,word-2**32,word).to(torch.int32)
 return word.contiguous().view(-1)
def _vj_wgs_copy(codes,sf,rows,pos=_VJ_POS):
 wn=_vj_pack_codes_nat(codes,rows,pos)
 R=rows.numel()
 nb,nub=R//16,R//256
 w=wn.view(nb,8,8,8,4,4).permute(0,1,2,5,3,4).contiguous().view(nb,256,32)
 w=w.view(nub,4,4,16,4,4,32).permute(0,3,1,4,2,6,5).contiguous()
 cb=w.view(torch.uint8).view(nub,16,4,8192)
 s=sf.view(torch.uint8).index_select(0,rows)
 s=s.view(nub,4,4,2,8,16,4,4).permute(0,5,1,6,2,4,7,3).contiguous().view(nub,16,4,1024)
 return torch.cat([cb,s],dim=3).contiguous().view(-1)
def _vj_prmt_exact(*sfs):
 for sf in sfs:
  b=sf.contiguous().view(torch.uint8)
  if bool(((b<0x08)| (b>0x7E)).any()):
   return False
 return True
def vj_prepare(weights,n_local=32,dq8=None,rot=None,mid_max=None,build=True):
 dev=weights["w13"].device
 I=weights["w13"].shape[1]//2
 H=weights["w2"].shape[1]
 assert I==4096 and H==4096
 rb=torch.arange(I//8,device=dev)
 g=torch.arange(8,device=dev)
 rowsA=torch.stack((8*rb[:,None]+g[None,:],I+8*rb[:,None]+g[None,:]),1).reshape(-1)
 rowsB=torch.arange(H,device=dev)
 dq8=MO_DQ8 if dq8 is None else dq8
 rot=MO_ROT if rot is None else rot
 mid_max=MO_MID_MAX if mid_max is None else mid_max
 pos=_MO_POS8 if dq8 else _VJ_POS
 wA,sA,wB,sB,fA,fB,uA,uB,nA,nB= [], [], [], [], [], [], [], [], [], []
 for e in range(n_local):
  a,s=_vj_pack_codes(weights["w13"][e],rowsA,pos),_vj_pack_scales(weights["w13_sf"][e],rowsA)
  b,t=_vj_pack_codes(weights["w2"][e],rowsB,pos),_vj_pack_scales(weights["w2_sf"][e],rowsB)
  wA.append(a);sA.append(s);wB.append(b);sB.append(t)
  fA.append(_vj_fat_order(a,s));fB.append(_vj_fat_order(b,t))
  uA.append(_vj_unit_order(a,s));uB.append(_vj_unit_order(b,t))
  nA.append(_vj_wgs_copy(weights["w13"][e],weights["w13_sf"][e],rowsA,pos))
  nB.append(_vj_wgs_copy(weights["w2"][e],weights["w2_sf"][e],rowsB,pos))
 lut= (torch.arange(256,dtype=torch.int32,device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
 *2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32)&0xFFFF
 lut= (lut| (lut<<16)).to(torch.int32)
 nw=weights["post_expert_norm"]
 assert nw.dtype==torch.bfloat16
 vst= {"w": [torch.cat(wA),torch.cat(sA),weights["w13_gs"][:n_local].float().contiguous(),
 torch.cat(wB),torch.cat(sB),weights["w2_gs"][:n_local].float().contiguous(),
 lut.contiguous(),nw.contiguous(),torch.cat(fA),torch.cat(fB),torch.cat(uA),torch.cat(uB),
 torch.cat(nA),torch.cat(nB)],
 "grid":torch.cuda.get_device_properties(dev).multi_processor_count}
 del wA,sA,wB,sB,fA,fB,uA,uB,nA,nB
 prmt=_vj_prmt_exact(weights["w13_sf"][:n_local],weights["w2_sf"][:n_local])
 sfx= ("-DOKC_PRMTSC=1",)if prmt else ()
 sfx+= ("-DOKC_DQ8=1",)if dq8 else ()
 vst["sfx"]=sfx
 vst["mid_max"]=mid_max
 vst["mods"]= {"tiny":_VJ_TINY+sfx,"tiny2":_VJ_TINY2+sfx,
 "mid":_VJ_MID+ (("-DOKC_L2ROT=1",)if rot else ())+sfx,
 "main": (_VJ_MAIN if prmt else _VJ_FALLBACK)+sfx}
 if not prmt:
  pass
 vst["scratch"]= [torch.zeros(8+1024+_VJ_EMAX+8192,dtype=torch.int32,device=dev),
 torch.zeros(_VJ_EMAX+_VJ_EMAX*4096+_VJ_FIXF,dtype=torch.float32,device=dev),
 torch.zeros((_VJ_EMAX+2*_VJ_XROWS)*4096,dtype=torch.bfloat16,device=dev)]
 os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
 if build:
  with concurrent.futures.ThreadPoolExecutor(4)as ex:
   list(ex.map(_vj_ext,vst["mods"].values()))
 torch.cuda.synchronize()
 return vst
def vj_run(xn,ids,tw,ls,vst):
 M=xn.shape[0]
 ids=ids.to(torch.int32).contiguous()
 if ids.data_ptr()&15:
  ids=ids.clone()
 tw=tw.to(torch.float32).contiguous()
 out=torch.empty((M,4096),dtype=torch.bfloat16,device=xn.device)
 m=vst["mods"]
 ext=_vj_ext(m["tiny"]if M<=4 else m["tiny2"]if M<=8 else m["mid"]if M<=vst["mid_max"]
 else m["main32"]if M<=32 and "main32" in m else m["main"])
 for m0 in range(0,M,_VJ_MMAX):
  m1=min(M,m0+_VJ_MMAX)
  ext.okc_run(vst["w_tiny"]if M<=4 and "w_tiny" in vst else vst["w"],vst["scratch"],xn[m0:m1],ids[m0:m1],
 tw[m0:m1],out[m0:m1],ls,32,vst["grid"])
 return out
S5_LD=2
def _s5_groups(pairs,b0):
 mn=pairs.amin((-1,-2))
 mx=pairs.amax((-1,-2))
 base=torch.clamp(mn,max=b0+31)
 ok=bool((mn>=b0).all())and bool((mx-base<=31).all())
 return base-b0,pairs-base[...,None,None],ok
def _s5_words(slots):
 s=slots.reshape(*slots.shape[:-2],slots.shape[-2]//3,3,2)
 w=torch.zeros(s.shape[:-2],dtype=torch.int64,device=s.device)
 for k in range(3):
  w|= (s[...,k,0]<< (5*k))| (s[...,k,1]<< (16+5*k))
 return w.to(torch.int32)
def _s5_unit(u,b0):
 U=u.view(torch.uint8).view(-1,36864)
 nb=U.shape[0]
 pairs=U[:,32768:].reshape(nb,8,32,8,2).to(torch.int64)
 bp,idx,ok=_s5_groups(pairs,b0)
 slots=torch.cat([idx,bp[...,None,None].expand(nb,8,32,1,2)],dim=3)
 w=_s5_words(slots)
 sc=torch.cat([w[...,:2].reshape(nb,8,64),w[...,2]],dim=2).contiguous().view(torch.uint8).view(nb,3072)
 return torch.cat([U[:,:32768],sc],dim=1).contiguous().view(-1),ok
def _s5_wgs(n,b0):
 N=n.view(torch.uint8).view(-1,9216)
 npc=N.shape[0]
 pairs=N[:,8192:].reshape(npc,4,4,8,4,2).permute(0,2,3,1,4,5).reshape(npc,4,8,16,2).to(torch.int64)
 bp,idx,ok=_s5_groups(pairs,b0)
 bs=bp[...,None,None].expand(npc,4,8,1,2)
 w=_s5_words(torch.cat([bs,idx,bs],dim=3))
 sc=w.contiguous().view(torch.uint8).view(npc,768)
 return torch.cat([N[:,:8192],sc],dim=1).contiguous().view(-1),ok
def s5_pack(vst,sfs):
 b0=min(int(sf.contiguous().view(torch.uint8).min())for sf in sfs)
 out,ok= [],True
 for i in (10,11):
  t,o=_s5_unit(vst["w"][i],b0)
  out.append(t)
  ok=ok and o
 for i in (12,13):
  t,o=_s5_wgs(vst["w"][i],b0)
  out.append(t)
  ok=ok and o
 info= f"b0=0x{b0:02x} " + ("ok" if ok else "DOES NOT FIT")
 if not ok or "-DOKC_PRMTSC=1" not in vst["sfx"]:
  return None,info
 v=dict(vst)
 v["w"]=list(vst["w"][:10])+out+list(vst["w"][14:])
 sfx=vst["sfx"]+ ("-DOKC_S5=1", f"-DOKC_S5B0={b0}", f"-DOKC_S5LD={S5_LD}")
 v["sfx"]=sfx
 v["mods"]= {k:tuple(d for d in m if d not in vst["sfx"])+sfx for k,m in vst["mods"].items()}
 return v,info
def dk_wgs_bytes(b):
 b=b.to(torch.int32)&63
 out=torch.stack(((b[...,0]<<4)&0xF0, (b[...,0]>>4)| (b[...,2]<<2),
 (b[...,1]<<4)&0xF0, (b[...,1]>>4)| (b[...,3]<<2)),-1)
 return out.to(torch.uint8)
def _dk_is3(d):
 return d.startswith("-DOKC_DK3=")and d!="-DOKC_DK3=0"
def m23_finish(v,extra160=None):
 info= []
 if extra160 is not None and "-DOKC_WGS=1" in v["mods"]["main"]:
  v=dict(v,mods=dict(v["mods"],main160=tuple(v["mods"]["main"])+tuple(extra160)))
  info.append("main160")
 dk3=tuple(k for k in ("main160","main")if any(_dk_is3(d)for d in v["mods"].get(k, ())))
 assert not any(_dk_is3(d)for d in v["mods"].get("main32", ())),"m23: no DK3 on main32"
 if dk3:
  ws= []
  for i in (12,13):
   s=v["w"][i].view(-1,9216)[:,8192:]
   if bool(((s&0xC0)!=0x40).any()):
    ws=None
    break
   w=v["w"][i].clone()
   w.view(-1,9216)[:,8192:]=dk_wgs_bytes(s.reshape(-1,256,4)).view(-1,1024)
   ws.append(w)
  if ws is None:
   v=dict(v,mods={k: (tuple(d for d in m if not _dk_is3(d))if k in dk3 else m)for k,m in v["mods"].items()})
   info.append("dk3 off (codes)")
  else:
   v=dict(v,w_dk3=list(v["w"][:12])+ws+list(v["w"][14:]),dk3=dk3)
   info.append("dk3 copy ("+", ".join(dk3)+")")
 if "-DOKC_FT_T=32" in v["mods"].get("main32", ()):
  v=dict(v,scratch32=[torch.zeros_like(t)for t in v["scratch"]])
  info.append("ft32 scratch")
 return v,", ".join(info)or "-"
def m23_pick(v,M):
 if M<=v["mid_max"]:
  return v
 if M<=32 and "main32" in v["mods"]:
  if "scratch32" not in v:
   return v
  if "_m23_32" not in v:
   v["_m23_32"]=dict(v,scratch=v["scratch32"])
  return v["_m23_32"]
 b="main160" if M<=160 and "main160" in v["mods"]else "main"
 if b=="main" and "main" not in v.get("dk3", ()):
  return v
 key="_m23_"+b
 if key not in v:
  v[key]=dict(v,mods=dict(v["mods"],main=v["mods"][b]),w=v["w_dk3"]if b in v.get("dk3", ())else v["w"])
 return v[key]
 # alygg77's (github.com/alygg77/okc-muse-spark-kernels, Apache-2.0, Copyright 2026 alygg77); rewritten for our packer.
def _ag_kperm_src(dev):
 p=torch.arange(256,device=dev)
 s,c=p>>4,p&15
 lg,j,t,i=s>>2,s&3, (c>>1)&3, (c&1)| ((c>>3)<<1)
 return 16* (4*t+j)+4*lg+i
def _ag_kperm_codes(codes):
 R,K=codes.shape[0],codes.shape[1]*2
 nib=torch.stack((codes&0xF,codes>>4),-1).reshape(R,K//256,256)
 nib=nib.index_select(2,_ag_kperm_src(codes.device)).reshape(R,K//2,2)
 return (nib[...,0]| (nib[...,1]<<4)).contiguous()
def _ag_kperm_rows(rowsA):
 r=rowsA.view(-1,2,8)
 gate,up=r[:,0,:].reshape(-1),r[:,1,:].reshape(-1)
 P=torch.arange(gate.numel(),device=rowsA.device)
 cm= (P>>8)*256+_ag_kperm_src(rowsA.device)[P&255]
 return torch.stack((gate.index_select(0,cm).view(-1,8),up.index_select(0,cm).view(-1,8)),1).reshape(-1)
def _ag_kp_wgs_copy(codes,sf,rows,pos):
 wn=_vj_pack_codes_nat(_ag_kperm_codes(codes),rows,pos)
 R=rows.numel()
 nb,nub=R//16,R//256
 w=wn.view(nb,8,8,8,4,4).permute(0,1,2,5,3,4).contiguous().view(nb,256,32)
 w=w.view(nub,4,4,16,4,4,32).permute(0,3,1,4,2,6,5).contiguous()
 cb=w.view(torch.uint8).view(nub,16,4,8192)
 s=sf.view(torch.uint8).index_select(0,rows)
 s=s.view(nub,4,4,2,8,16,4,4).permute(0,5,1,2,4,6,7,3).contiguous().view(nub,16,4,1024)
 return torch.cat([cb,s],dim=3).contiguous().view(-1)
def ag_kp_finish(v,sub,dq8):
 kp="-DOKC_KPERM=1"
 m=v["mods"]
 on= {k for k,d in m.items()if kp in d}
 if not on:
  return v,"-"
 dk3=set(v.get("dk3", ()))
 rw= {k for k in ("main32","main","main160")if k in m and "-DOKC_WGS=1" in m[k]and k not in dk3}
 rd=dk3 if "w_dk3" in v else set()
 use_w,use_d=bool(on&rw),bool(on&rd)
 if not on<= (rw|rd)or (use_w and not rw<=on)or (use_d and not rd<=on):
  return dict(v,mods={k:tuple(x for x in d if x!=kp)for k,d in m.items()}),"kperm off (readers %s / %s)"% (rw,rd)
 dev=sub["w13"].device
 I=sub["w13"].shape[1]//2
 rb,g=torch.arange(I//8,device=dev),torch.arange(8,device=dev)
 rowsA=_ag_kperm_rows(torch.stack((8*rb[:,None]+g[None,:],I+8*rb[:,None]+g[None,:]),1).reshape(-1))
 rowsB=torch.arange(sub["w2"].shape[1],device=dev)
 pos=_MO_POS8 if dq8 else _VJ_POS
 v=dict(v)
 for i, (key,rows)in enumerate((("w13",rowsA), ("w2",rowsB))):
  w=torch.cat([_ag_kp_wgs_copy(sub[key][e],sub[key+"_sf"][e],rows,pos)for e in range(32)])
  assert w.numel()==v["w"][12+i].numel()
  if use_d:
   wd=w.clone()if use_w else w
   s=wd.view(-1,9216)[:,8192:]
   wd.view(-1,9216)[:,8192:]=dk_wgs_bytes(s.reshape(-1,256,4)).view(-1,1024)
   v["w_dk3"]=list(v["w_dk3"][:12+i])+ [wd]+list(v["w_dk3"][13+i:])
  if use_w:
   v["w"]=list(v["w"][:12+i])+ [w]+list(v["w"][13+i:])
  del w
 return v,"kperm (%s)"%", ".join(sorted(on))
import concurrent.futures
import os
_LOPTS[0]=dict(_LOPTS[0],early_moe=0)
_VJ_ST= []
_vj_prepare_prod=prepare
_vj_rt_pool_route_prod=_rt_pool_route
def prepare(weights):
 if weights["w13"].is_cuda and not _VJ_ST:
  t=time.time()
  _VJ_ST.append(vj_prepare({k:weights[k]for k in ("w13","w13_sf","w13_gs","w2","w2_sf","w2_gs",
 "post_expert_norm")}))
  pass
 return _vj_prepare_prod(weights)
def _vj_prenorm(x,pnw,eps,pdl):
 x=x.contiguous()
 xn=torch.empty_like(x)
 rc=_layer_ext().layer_prenorm(x.data_ptr(),pnw.data_ptr(),xn.data_ptr(),x.shape[0],x.shape[1],eps,pdl,
 torch.cuda.current_stream().cuda_stream)
 assert rc==0, f"layer_prenorm rc={rc}"
 return xn
def _vj_ls(local_start,dev):
 if local_start is None:
  local_start=torch.zeros(1,dtype=torch.int32,device=dev)
 return local_start.to(torch.int32)
def _lmoe(x,topk_ids,topk_weights,state,local_start=None,pre_norm=None,nws_pdl=False,aligned=None,
 early=True,prenorm_pdl=1,ef=False,nws2=0):
 xn=_vj_prenorm(x,pre_norm[0],pre_norm[1],prenorm_pdl)if pre_norm is not None else x.contiguous()
 return vj_run(xn,topk_ids,topk_weights,_vj_ls(local_start,x.device),_VJ_ST[0])
def _ml_moe(x,topk_ids,topk_weights,state,local_start,nws_pdl=0,nws2=0):
 xn=_vj_prenorm(x,state["pre_norm_w"],RMS_EPS,1)
 return vj_run(xn,topk_ids,topk_weights,_vj_ls(local_start,x.device),_VJ_ST[0])
def _lpmoe(x,topk_ids,topk_weights,state,local_start,routed=False):
 xn=_vj_prenorm(x,state["pre_norm_w"],RMS_EPS,1)
 return vj_run(xn,topk_ids,topk_weights,_vj_ls(local_start,x.device),_VJ_ST[0])
def _rt_pool_route(x,state,pdl=1,x16=0,local_start=None):
 return _vj_rt_pool_route_prod(x,state,pdl,x16,local_start)
def _rt_ml_moe(xn,topk_ids,topk_weights,state,local_start,nws_pdl=0,nws2=0,al=None):
 assert xn.dtype==torch.bfloat16
 return vj_run(xn,topk_ids,topk_weights,_vj_ls(local_start,xn.device),_VJ_ST[0])
 # Attention kernel (shapes in VA_ROUTE): credit vjeux, https://github.com/vjeux/okc-2026 (muse_attention_decode),
 # Apache-2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified by AkshitPareek: host wrappers, PDL, per-shape
_VA_ATTN_CU=r"""#ifndef OKC_ADDR
#define OKC_ADDR 1
#endif
#ifndef OKC_ADDRN
#define OKC_ADDRN 1
#endif
#ifndef OKC_BALPART
#define OKC_BALPART 0
#endif
#ifndef OKC_CLDBG
#define OKC_CLDBG 0
#endif
#ifndef OKC_CLSM
#define OKC_CLSM 0
#endif
#ifndef OKC_CONT
#define OKC_CONT 0
#endif
#ifndef OKC_COOP
#define OKC_COOP 1
#endif
#ifndef OKC_COOPGUARD
#define OKC_COOPGUARD 1
#endif
#ifndef OKC_DBGON
#define OKC_DBGON 0
#endif
#ifndef OKC_DYN
#define OKC_DYN 0
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 3
#endif
#ifndef OKC_EARLYBAR
#define OKC_EARLYBAR 1
#endif
#ifndef OKC_EXH8
#define OKC_EXH8 0
#endif
#ifndef OKC_EXPPOLY
#define OKC_EXPPOLY 0
#endif
#ifndef OKC_F2
#define OKC_F2 0
#endif
#ifndef OKC_FINWARM
#define OKC_FINWARM 0
#endif
#ifndef OKC_FLATCOOP1C
#define OKC_FLATCOOP1C 0
#endif
#ifndef OKC_FPART
#define OKC_FPART 1
#endif
#ifndef OKC_FPRO
#define OKC_FPRO 0
#endif
#ifndef OKC_IDXFIRST
#define OKC_IDXFIRST 1
#endif
#ifndef OKC_INEW
#define OKC_INEW 0
#endif
#ifndef OKC_INV2
#define OKC_INV2 1
#endif
#ifndef OKC_IRANGE
#define OKC_IRANGE 0
#endif
#ifndef OKC_LATESYNC
#define OKC_LATESYNC 1
#endif
#ifndef OKC_LATESYNCN
#define OKC_LATESYNCN 1
#endif
#ifndef OKC_LATETID
#define OKC_LATETID 1
#endif
#ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1
#endif
#ifndef OKC_MAGICDIV
#define OKC_MAGICDIV 1
#endif
#ifndef OKC_MERGE2
#define OKC_MERGE2 1
#endif
#ifndef OKC_MERGE3
#define OKC_MERGE3 1
#endif
#ifndef OKC_MRGDBG
#define OKC_MRGDBG 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
#ifndef OKC_NOSYNC0
#define OKC_NOSYNC0 1
#endif
#ifndef OKC_NOXCH1
#define OKC_NOXCH1 0
#endif
#ifndef OKC_NP
#define OKC_NP 128
#endif
#ifndef OKC_NP8
#define OKC_NP8 128
#endif
#ifndef OKC_ONE
#define OKC_ONE 1
#endif
#ifndef OKC_ONENEW
#define OKC_ONENEW 1
#endif
#ifndef OKC_ONEPRED
#define OKC_ONEPRED 1
#endif
#ifndef OKC_ONETILE
#define OKC_ONETILE 1
#endif
#ifndef OKC_OZF
#define OKC_OZF 1
#endif
#ifndef OKC_PARITY
#define OKC_PARITY 1
#endif
#ifndef OKC_PATCHNI
#define OKC_PATCHNI 1
#endif
#ifndef OKC_PCHK
#define OKC_PCHK 1
#endif
#ifndef OKC_PCHKTEST
#define OKC_PCHKTEST 0
#endif
#ifndef OKC_PDLKV
#define OKC_PDLKV 0
#endif
#ifndef OKC_PDLLATE
#define OKC_PDLLATE 0
#endif
#ifndef OKC_PFASTPR
#define OKC_PFASTPR 1
#endif
#ifndef OKC_PGCONT
#define OKC_PGCONT 0
#endif
#ifndef OKC_PINDIV
#define OKC_PINDIV 1
#endif
#ifndef OKC_PREGS
#define OKC_PREGS 0
#endif
#ifndef OKC_PTPF
#define OKC_PTPF 1
#endif
#ifndef OKC_PTR
#define OKC_PTR 0
#endif
#ifndef OKC_PTRD
#define OKC_PTRD 2
#endif
#ifndef OKC_PV8
#define OKC_PV8 1
#endif
#ifndef OKC_PV8FLAT
#define OKC_PV8FLAT 1
#endif
#ifndef OKC_PV8SYNC
#define OKC_PV8SYNC 0
#endif
#ifndef OKC_PVSPLIT
#define OKC_PVSPLIT 1
#endif
#ifndef OKC_PVW
#define OKC_PVW 0
#endif
#ifndef OKC_PVW1
#define OKC_PVW1 1
#endif
#ifndef OKC_Q8RAW
#define OKC_Q8RAW 1
#endif
#ifndef OKC_QKFIRST
#define OKC_QKFIRST 1
#endif
#ifndef OKC_QKZ
#define OKC_QKZ 0
#endif
#ifndef OKC_QP16
#define OKC_QP16 1
#endif
#ifndef OKC_QSS
#define OKC_QSS 1
#endif
#ifndef OKC_RARE
#define OKC_RARE 1
#endif
#ifndef OKC_RAWTHR
#define OKC_RAWTHR 0
#endif
#ifndef OKC_RED4
#define OKC_RED4 1
#endif
#ifndef OKC_S2
#define OKC_S2 0
#endif
#ifndef OKC_SC1
#define OKC_SC1 1
#endif
#ifndef OKC_SC8
#define OKC_SC8 1
#endif
#ifndef OKC_SEGDBG
#define OKC_SEGDBG 0
#endif
#ifndef OKC_SEGK1
#define OKC_SEGK1 400
#endif
#ifndef OKC_SEGK8
#define OKC_SEGK8 600
#endif
#ifndef OKC_SENSE
#define OKC_SENSE 0
#endif
#ifndef OKC_SENSE2
#define OKC_SENSE2 0
#endif
#ifndef OKC_SETMAXNREG
#define OKC_SETMAXNREG 1
#endif
#ifndef OKC_SPEC
#define OKC_SPEC 1
#endif
#ifndef OKC_SPINDBG
#define OKC_SPINDBG 0
#endif
#ifndef OKC_ST1F
#define OKC_ST1F 3
#endif
#ifndef OKC_ST8F
#define OKC_ST8F 4
#endif
#ifndef OKC_STN
#define OKC_STN 3
#endif
#ifndef OKC_STSM
#define OKC_STSM 0
#endif
#ifndef OKC_STSMPR
#define OKC_STSMPR 1
#endif
#ifndef OKC_SWAPHALF
#define OKC_SWAPHALF 0
#endif
#ifndef OKC_TCHUNK
#define OKC_TCHUNK 1
#endif
#ifndef OKC_TMA
#define OKC_TMA 0
#endif
#ifndef OKC_TMAPG
#define OKC_TMAPG 1
#endif
#ifndef OKC_TMAPG8
#define OKC_TMAPG8 0
#endif
#ifndef OKC_TURN
#define OKC_TURN 0
#endif
#ifndef OKC_UNEV
#define OKC_UNEV 0
#endif
#ifndef OKC_UNR8
#define OKC_UNR8 2
#endif
#ifndef OKC_UNRN
#define OKC_UNRN 1
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#ifndef OKC_W0BID
#define OKC_W0BID 1
#endif
#ifndef OKC_W0EARLY
#define OKC_W0EARLY 1
#endif
#ifndef OKC_W0FORCEBAD
#define OKC_W0FORCEBAD 0
#endif
#ifndef OKC_W0L1
#define OKC_W0L1 0
#endif
#ifndef OKC_W0SPREAD
#define OKC_W0SPREAD 0
#endif
#ifndef OKC_WGDEC
#define OKC_WGDEC 1
#endif
#ifndef OKC_WS
#define OKC_WS 1
#endif
#ifndef OKC_WS8
#define OKC_WS8 1
#endif
#ifndef OKC_WSMINB
#define OKC_WSMINB 2
#endif
#ifndef OKC_WSPLIT
#define OKC_WSPLIT 500
#endif
#ifndef OKC_XHALFPV
#define OKC_XHALFPV 0
#endif
#ifndef OKC_XNOWAIT
#define OKC_XNOWAIT 0
#endif
#ifndef OKC_XP_ARRALL
#define OKC_XP_ARRALL 1
#endif
#ifndef OKC_XP_NOEXP
#define OKC_XP_NOEXP 0
#endif
#ifndef OKC_XP_NOFENCE
#define OKC_XP_NOFENCE 0
#endif
#ifndef OKC_XP_NOMASK
#define OKC_XP_NOMASK 0
#endif
#ifndef OKC_XP_NOTR
#define OKC_XP_NOTR 0
#endif
// Third-party code: this file is vjeux's fused decode-attention kernel (attn_kernel<L, FLAT, MODE> and its `run`
// muse_decode_layer.py). Copyright (c) vjeux. Licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); used here under that license, with attribution.
// flags (-DOKC_QDIRECT=0 -DOKC_PK2=0 -DOKC_W0ENABLE=1) by rewrite/va_host.py.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace{
#ifndef OKC_QDIRECT
#define OKC_QDIRECT 1
#endif
#define DBGSTRIDE (OKC_SEGDBG?64:16)
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#define PV8ON (OKC_PV8&&(!OKC_PROF||OKC_PROFPV8)&&!OKC_PVW)
#ifndef OKC_W0ENABLE
#define OKC_W0ENABLE 0
#endif
#ifndef OKC_SWBULK
#define OKC_SWBULK 0
#endif
#ifndef OKC_OFF32
#define OKC_OFF32 1
#endif
#define FPRO_STAMP(k)do{if(OKC_FPRO&&p.dbg){long long*_dp=p.dbg+(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+(k);if(*_dp==0)*_dp=gtime();}}while(0)
__device__ __noinline__ void spin_fail(){__trap();}
#define SPIN_T0 unsigned _spin_n=0
#define SPIN_CHECK do{if(OKC_COOPGUARD&&++_spin_n>(1u<<24))spin_fail();}while(0)
#ifndef OKC_PK2
#define OKC_PK2 1
#endif
template<int L,bool F>struct Cfg{static constexpr bool S2=(L==8)&&!F&&OKC_S2&&OKC_SM90&&PV8ON;static constexpr bool F2=(L==8)&&F&&OKC_F2&&OKC_SM90&&PV8ON&&OKC_PV8FLAT&&OKC_QSS&&!OKC_CONT&&!OKC_PTR;static constexpr int NT=(L==1)?128:((S2||F2)?512:256);
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
static constexpr bool WS=F&&OKC_SM90&&OKC_WS&&(L==1||OKC_WS8);static constexpr int NP=WS?((L==1)?OKC_NP:OKC_NP8):0;static constexpr int NTX=NT+NP;static constexpr int MINB=WS?(F2?1:OKC_WSMINB):(S2?1:2);static constexpr int BASEREGS=(65536/(MINB*NTX))/8*8>255?248:(65536/(MINB*NTX))/8*8;static constexpr int PREGS=OKC_PREGS>0?OKC_PREGS:((L==1&&NP<=128)?56:32);static constexpr int CREGS=((BASEREGS*NTX-PREGS*NP)/(NT>0?NT:1))/8*8>248?248:((BASEREGS*NTX-PREGS*NP)/(NT>0?NT:1))/8*8;static constexpr int STAGES=F?((L==1)?OKC_ST1F:(F2?8:OKC_ST8F)):(S2?6:OKC_STN);static_assert(!WS||(NP%8==0&&NP>=8&&64%(NP>=8?NP/8:1)==0),"producer threads must cover a tile in whole passes");};constexpr int TILE=64;constexpr int STAGES=4;constexpr int ROWB=128;constexpr int STAGE_BYTES=TILE*ROWB;constexpr int IDX_SLOTS=2*STAGES;constexpr int MAXB=512;constexpr int MAXSEG=64;struct Params{const __nv_bfloat16*qkv;const int* seq_lens;const int64_t* cache_loc;uint8_t*k_cache;uint8_t*v_cache;const int* page_table;const float*k_scale;const float*v_scale;const float*inv_freq;
 __nv_bfloat16*out;float*ws_acc;float*ws_l;int*ws_cnt;int B,Hq,Hkv,P,max_pages,window,rope, n_splits,flat,nc;long long*dbg;int cs,ncl;float*scratch;int*bar;int ld_qkv,row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
int tma;
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
int lp;int lrb;int off32;int w0;int resident;
  unsigned ns_magic;    // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
int unev;int pdlf;int l1;CUtensorMap tk,tv;CUtensorMap tpt;};__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src),"r"(src_bytes));}__device__ __forceinline__ void cp_async16_pred(uint32_t dst,const void*src,int src_bytes,bool pred){
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"::"r"(dst),"l"(src),"r"(src_bytes),"r"((int)pred));}__device__ __forceinline__ void cp_async4(uint32_t dst,const void*src){asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"::"r"(dst),"l"(src));}__device__ __forceinline__ void cp_async4z(uint32_t dst,const void*src,int src_bytes){asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"::"r"(dst),"l"(src),"r"(src_bytes));}__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;\n"::);}template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n"::"n"(N));}__device__ __forceinline__ void mbar_init(uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"::"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ void mbar_fence_init(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");
#endif
}__device__ __forceinline__ void mbar_expect_tx(uint64_t*bar,int bytes){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(bar)),"r"(bytes):"memory");
#endif
}__device__ __forceinline__ void mbar_wait(uint64_t*bar,int parity){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
for(int spin=0;spin<(1<<16);++spin){uint32_t ok;asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n":"=r"(ok):"r"(smem_u32(bar)),"r"(parity):"memory");if(ok)break;}
#endif
}__device__ __forceinline__ void mbar_init_n(uint64_t*bar,int count){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(smem_u32(bar)),"r"(count):"memory");
#endif
}__device__ __forceinline__ void mbar_arrive(uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ void mbar_wait_full(uint64_t*bar,int parity){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"::"r"(smem_u32(bar)),"r"(parity):"memory");
#endif
}__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"::"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ void bulk_load(void*dst,const void*src,int bytes,uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"::"r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ void tma_load_1d(void*dst,const CUtensorMap*map,int c0,uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"::"r"(smem_u32(dst)),"l"(reinterpret_cast<uint64_t>(map)),"r"(c0),"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ void cp_async16_zero(uint32_t dst,const void*any_src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"::"r"(dst),"l"(any_src));}__device__ __forceinline__ void bar_sync_n(int id,int n){asm volatile("bar.sync %0, %1;\n"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ void bar_arrive_n(int id,int n){asm volatile("bar.arrive %0, %1;\n"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ void wgsync(int wg){asm volatile("bar.sync %0, 128;\n"::"r"(3+wg):"memory");}template<bool WS,int NT>__device__ __forceinline__ void csync(){if constexpr(WS)asm volatile("bar.sync 1, %0;\n"::"n"(NT):"memory");else __syncthreads();}__device__ __forceinline__ void tma_row(void*dst,const CUtensorMap*map,int x,int y,uint64_t*bar){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"::"r"(smem_u32(dst)),"l"(reinterpret_cast<uint64_t>(map)),"r"(x),"r"(y),"r"(smem_u32(bar)):"memory");
#endif
}__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(sel));
  return d;
}__device__ __forceinline__ uint32_t cvt2h(uint32_t x){uint32_t d;asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}":"=r"(d):"r"(x));
  return d;
}__device__ __forceinline__ uint32_t cvt2(uint32_t x){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=890
uint32_t d;asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}":"=r"(d):"r"(x));
  return d;
#else
const uint32_t h=prmt(x,0u,0x7170);const uint32_t bits=((h&0x007f007fu)<<7)|((h&0x00800080u)<<8);__half2 v=*reinterpret_cast<const __half2*>(&bits);v=__hmul2(v,__floats2half2_rn(256.f,256.f));return*reinterpret_cast<uint32_t*>(&v);
#endif
}__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}__device__ __forceinline__ uint32_t ex2h2(float lo,float hi){return pack_h2(ex2(lo),ex2(hi));}__device__ __forceinline__ float pr8(float x){return x;}__device__ __forceinline__ uint8_t to_e4m3(float x){return(uint8_t)__nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);}__device__ __forceinline__ void mma_f16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ void mma_fp8(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=890
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, ""{%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
mma_f16(c,cvt2(a0),cvt2(a1),cvt2(a0>>16),cvt2(a1>>16),cvt2(b0),cvt2(b0>>16));mma_f16(c,cvt2(a2),cvt2(a3),cvt2(a2>>16),cvt2(a3>>16),cvt2(b1),cvt2(b1>>16));
#endif
}__device__ __forceinline__ uint4 lds128(const uint8_t*p){return*reinterpret_cast<const uint4*>(p);}__device__ __forceinline__ uint2 lds64(const uint8_t*p){return*reinterpret_cast<const uint2*>(p);}__device__ __forceinline__ void load_v_frags(const uint8_t*V,int kb,int hk,int g,int tig,uint32_t*b0,uint32_t*b1){const int ch=hk*4+(g>>1),off=(g&1)*8;const int k0=kb+2*tig;const uint2 v0=lds64(V+k0*ROWB+((ch^(k0&7))<<4)+off);const uint2 v1=lds64(V+(k0+1)*ROWB+((ch^((k0+1)&7))<<4)+off);const uint2 v2=lds64(V+(k0+8)*ROWB+((ch^((k0+8)&7))<<4)+off);const uint2 v3=lds64(V+(k0+9)*ROWB+((ch^((k0+9)&7))<<4)+off);uint32_t x;x=prmt(v0.x,v1.x,0x5140);b0[0]=cvt2(x);b0[1]=cvt2h(x);x=prmt(v0.x,v1.x,0x7362);b0[2]=cvt2(x);b0[3]=cvt2h(x);x=prmt(v0.y,v1.y,0x5140);b0[4]=cvt2(x);b0[5]=cvt2h(x);x=prmt(v0.y,v1.y,0x7362);b0[6]=cvt2(x);b0[7]=cvt2h(x);x=prmt(v2.x,v3.x,0x5140);b1[0]=cvt2(x);b1[1]=cvt2h(x);x=prmt(v2.x,v3.x,0x7362);b1[2]=cvt2(x);b1[3]=cvt2h(x);x=prmt(v2.y,v3.y,0x5140);b1[4]=cvt2(x);b1[5]=cvt2h(x);x=prmt(v2.y,v3.y,0x7362);b1[6]=cvt2(x);b1[7]=cvt2h(x);}__device__ __forceinline__ void gpu_fence(){
  __threadfence();
}__device__ __forceinline__ void red_f32(float*a,float x){asm volatile("red.global.add.f32 [%0], %1;"::"l"(a),"f"(x):"memory");}__device__ __forceinline__ void red_v4(float*a,float x,float y,float z,float w){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(a),"f"(x),"f"(y),"f"(z),"f"(w):"memory");
#else
red_f32(a,x);red_f32(a+1,y);red_f32(a+2,z);red_f32(a+3,w);
#endif
}
#if OKC_SWBULK
__device__ __forceinline__ void sw_bulk_add(float*dst,const void*src,int bytes){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"::"l"(dst),"r"((uint32_t)__cvta_generic_to_shared(src)),"r"(bytes):"memory");
#endif
}__device__ __forceinline__ void sw_bulk_done(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("cp.async.bulk.commit_group;\n":::"memory");asm volatile("cp.async.bulk.wait_group 0;\n":::"memory");asm volatile("fence.proxy.async.global;\n":::"memory");
#endif
}
#endif
__device__ __forceinline__ long long gtime(){long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
#define DBG(k) \
 if(OKC_DBGON&&p.dbg&&threadIdx.x==0) \
 p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+(k)]=gtime();
__device__ __forceinline__ void ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void ldsm_x4_t(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void stsm_x4(uint32_t addr,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::"r"(addr),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");
#endif
}
#if OKC_PROF
#else
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
#endif
__device__ __forceinline__ void fence_proxy_async(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
}__device__ __forceinline__ void wgmma_fence(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("wgmma.fence.sync.aligned;\n":::"memory");
#endif
}__device__ __forceinline__ void wgmma_commit(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");
#endif
}template<int N>__device__ __forceinline__ void wgmma_wait(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");
#endif
}__device__ __forceinline__ void reg_fence(float&r){asm volatile("":"+f"(r)::"memory");}__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr){return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);}__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc,int scale_d){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, ""{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc),"r"(scale_d));
#endif
}__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float*d,uint64_t da,uint64_t db,int scale_d){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, ""%32, %33, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"l"(da),"l"(db),"r"(scale_d));
#endif
}
// serializes every wgmma of the function)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float*d,uint64_t da,uint64_t db){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n""wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, ""%32, %33, p, 1, 1;\n}\n":"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]):"l"(da),"l"(db),"r"(0));
#endif
}__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr){return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);}__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float*d,float*e,const uint32_t*a,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n""wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, ""{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(e[0]),"+f"(e[1]),"+f"(e[2]),"+f"(e[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
#endif
}__device__ __forceinline__ int fdiv_i(int x,int d){const float rd=__fdividef(1.f,__int2float_rn(d));int q=__float2int_rz(__int2float_rn(x)*rd);const int r=x-q*d;q+=(r>=d)-(r<0);return q;}__device__ __forceinline__ uint32_t ex2_e4m3x4_h(float x0,float x1,float x2,float x3){uint32_t a,b,ea,eb;asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(a):"f"(x0),"f"(x1));asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(b):"f"(x2),"f"(x3));asm("ex2.approx.f16x2 %0, %1;":"=r"(ea):"r"(a));asm("ex2.approx.f16x2 %0, %1;":"=r"(eb):"r"(b));uint16_t lo,hi;asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(lo):"r"(ea));asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(hi):"r"(eb));return(uint32_t)lo|((uint32_t)hi<<16);}__device__ __forceinline__ float sigm(float x){return __fdividef(1.f,1.f+__expf(-x));}__device__ __forceinline__ void pdl_wait(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("griddepcontrol.wait;":::"memory");
#endif
}__device__ __forceinline__ void pdl_launch_dependents(){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900&&!OKC_PDLLATE
asm volatile("griddepcontrol.launch_dependents;":::"memory");
#endif
}
#if OKC_OFF32
typedef int ix_t;
#else
#endif
__device__ __forceinline__ const uint8_t*cache_row(const uint8_t*base,const Params&p,int64_t row,int col_bytes){
#if OKC_OFF32
if(p.off32)return base+(((uint32_t)row<<p.lrb)+(uint32_t)col_bytes);
#endif
return base+row*p.row_bytes+col_bytes;}template<int N,int NTH,class F>__device__ __forceinline__ void tfor(int tid,F&&f){
#pragma unroll
for(int e0=0;e0<N;e0+=NTH){const int e=e0+tid;if((N%NTH)==0||e<N)f(e);}}__device__ __forceinline__ uint32_t e4m3x4f(float x0,float x1,float x2,float x3){uint16_t lo,hi;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;":"=h"(lo):"f"(x0),"f"(x1));asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;":"=h"(hi):"f"(x2),"f"(x3));return(uint32_t)lo|((uint32_t)hi<<16);}__device__ __forceinline__ void wgmma_m64n64k16_f16_tb(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("{\n""wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 ""{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, ""%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, ""{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
#endif
}__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01,uint32_t h23){__half2_raw a,b;a.x=(unsigned short)(h01&0xffffu);a.y=(unsigned short)(h01>>16);b.x=(unsigned short)(h23&0xffffu);b.y=(unsigned short)(h23>>16);const uint32_t lo=__nv_cvt_halfraw2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3);const uint32_t hi=__nv_cvt_halfraw2_to_fp8x2(b,__NV_SATFINITE,__NV_E4M3);return(lo&0xffffu)|(hi<<16);}__device__ __forceinline__ void red_v2(float*a,float x,float y){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("red.global.add.v2.f32 [%0], {%1, %2};"::"l"(a),"f"(x),"f"(y):"memory");
#else
red_f32(a,x);red_f32(a+1,y);
#endif
}__device__ __forceinline__ float quad_max(float v){v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));return v;}__device__ __forceinline__ float quad_sum(float v){v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);return v;}__device__ __forceinline__ float oct_sum(float v){v+=__shfl_xor_sync(0xffffffffu,v,1);v+=__shfl_xor_sync(0xffffffffu,v,2);v+=__shfl_xor_sync(0xffffffffu,v,4);return v;}__device__ __forceinline__ int cl_rank(const Params&p){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return(int)r;
#else
return blockIdx.x%p.cs;
#endif
}__device__ __forceinline__ int cl_gid(const Params&p){return(blockIdx.z*gridDim.y+blockIdx.y)*(gridDim.x/p.cs)+blockIdx.x/p.cs;}__device__ __forceinline__ void cl_sync(const Params&p,int phase){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n":::"memory");
#else
  __syncthreads();
if(threadIdx.x==0){int*bar=p.bar+cl_gid(p);
    __threadfence();
atomicAdd(bar,1);const int target=phase*p.cs;SPIN_T0;while(true){int v;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];":"=r"(v):"l"(bar));if(v>=target)break;SPIN_CHECK;}
    __threadfence();
}
  __syncthreads();
#endif
}__device__ __forceinline__ void cl_done(const Params&p){
#if!(defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900)
if(threadIdx.x==0){int*bar=p.bar+cl_gid(p);if(atomicAdd(bar,1)==3*p.cs-1)*bar=0;}
#endif
}__device__ __forceinline__ float4 cl_ld4(const Params&p,const float*local,int rank,int off_floats,int region_floats){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
uint32_t a=smem_u32(local+off_floats),r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(r):"r"(a),"r"(rank));float4 v;asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(r));return v;
#else
const float*g=p.scratch+((int64_t)cl_gid(p)*p.cs+rank)*region_floats+off_floats;return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}__device__ __forceinline__ float cl_ld1(const Params&p,const float*local,int rank,int off_floats,int region_floats){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
uint32_t a=smem_u32(local+off_floats),r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(r):"r"(a),"r"(rank));float v;asm volatile("ld.shared::cluster.f32 %0, [%1];":"=f"(v):"r"(r));return v;
#else
return __ldcg(p.scratch+((int64_t)cl_gid(p)*p.cs+rank)*region_floats+off_floats);
#endif
}template<int L,bool F>struct Smem{uint8_t k[Cfg<L,F>::STAGES*STAGE_BYTES];uint8_t v[Cfg<L,F>::STAGES*STAGE_BYTES];uint64_t mbar[8];uint64_t pbar[4];int pgc;int dbgn;int vidx;alignas(128)int pidx[4][80];uint64_t full[8];uint64_t empty[8];uint64_t vtf[2];uint64_t vte[2];uint64_t qdone;int claim[2];int nxt[4][2];int idx[2*Cfg<L,F>::STAGES*TILE];alignas(1024)uint8_t kvq[(L==1)?L*16*64*2:(OKC_PVW?32768:(PV8ON?((Cfg<L,F>::S2||Cfg<L,F>::F2)?36864:18432):16384))];alignas(1024)uint8_t q8s[(L==8&&PV8ON&&OKC_QSS&&(!F||OKC_PV8FLAT))?8192:16];__device__ __forceinline__ __nv_bfloat16*qst(){return reinterpret_cast<__nv_bfloat16*>(kvq);}
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
uint8_t kn[L*ROWB];uint8_t vn[L*ROWB];float cs[L*32];float sn[L*32];float ifreq[32];float scl[4];long long cloc[L];int flag;int sense;int cum[F?MAXB+1:1];int seg[F?MAXSEG:1][3];int nseg;int fcs,fce;int pseg[F?MAXSEG:1][3];int pnseg,pchunk;int dq[F?16:1][4];uint64_t dqf[F?16:1];uint64_t dqe[F?16:1];};template<int L,typename SM>__device__ __noinline__ bool cluster_multi(const Params&p,SM&S,const int CS,const int rank,const int RPC,const int row0,const int bp,float*RB,float*RL){constexpr int NT=Cfg<L,false>::NT;const int tid=threadIdx.x;bool fin=true;const int clu=fdiv_i(blockIdx.x,CS);const int copy=clu-fdiv_i(clu,p.nc)*p.nc;for(int e=tid;e<RPC*16;e+=NT){const int row=row0+(e>>4);float*acc=p.ws_acc+((ix_t)(bp*p.nc+copy)*L*16+row)*64+(e&15)*4;const float4 a=*reinterpret_cast<const float4*>(&RB[e*4]);red_v4(acc,a.x,a.y,a.z,a.w);}for(int e=tid;e<RPC;e+=NT)red_f32(p.ws_l+(bp*p.nc+copy)*L*16+row0+e,RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      // every cluster of the request arrives (empty ones with zero partials)
const int old=atomicAdd(p.ws_cnt+bp*CS+rank,1);S.flag=(old==p.ncl-1);}
    __syncthreads();
fin=S.flag;if(fin){
      __threadfence();
for(int e=tid;e<RPC*16;e+=NT){const int row=row0+(e>>4);constexpr int NCM=4;float4 v[NCM];
#pragma unroll
for(int c=0;c<NCM;++c)if(c<p.nc)v[c]=__ldcg(reinterpret_cast<const float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*64+(e&15)*4));float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int c=0;c<NCM;++c){if(c<p.nc){a.x+=v[c].x;a.y+=v[c].y;a.z+=v[c].z;a.w+=v[c].w;*reinterpret_cast<float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*64+(e&15)*4)=make_float4(0.f,0.f,0.f,0.f);}}*reinterpret_cast<float4*>(&RB[e*4])=a;}for(int e=tid;e<RPC;e+=NT){float a=0.f;for(int c=0;c<p.nc;++c){float*lw=p.ws_l+(bp*p.nc+c)*L*16+row0+e;a+=__ldcg(lw);*lw=0.f;}RL[e]=a;}if(tid==0)p.ws_cnt[bp*CS+rank]=0;
      __syncthreads();
}return fin;}template<int L,typename SM>__device__ __forceinline__ void cluster_finish(const Params&p,SM&S,const int b,const int pair,const int n_keys,const int chunk){constexpr int NT=Cfg<L,false>::NT;constexpr int STAGES=Cfg<L,false>::STAGES;constexpr int IDX_SLOTS=2*STAGES;const int tid=threadIdx.x;const int CS=p.cs,rank=cl_rank(p);const int RPC=fdiv_i(L*16,CS);const int pairs=p.Hkv>>1;const int bp=b*pairs+pair;float*PB=reinterpret_cast<float*>(S.k);float*PL=PB+L*16*64;float*RB=PL+1024;float*RL=RB+RPC*64;constexpr int REGION=L*16*64+1024;
#if!(defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900)
{float*g=p.scratch+((int64_t)cl_gid(p)*CS+rank)*REGION;for(int e=tid;e<L*16*64;e+=NT)g[e]=PB[e];for(int e=tid;e<L*16;e+=NT)g[L*16*64+e]=PL[e];
    __threadfence();
}
#endif
if(OKC_CLDBG)DBG(7);cl_sync(p,1);DBG(4);long long dbgc0=0;if(OKC_CLDBG)asm volatile("mov.u64 %0, %%clock64;":"=l"(dbgc0));const int row0=rank*RPC;if constexpr(L==1){
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
const int TOT0=RPC*17*CS;const int lcs=31-__clz(CS);
#pragma unroll 1
for(int rep2=(OKC_CLDBG==2?0:1);rep2<2;++rep2){int TOT=TOT0;if(rep2==0)asm volatile("mov.u32 %0, 0;":"=r"(TOT));if(OKC_CLDBG==2&&rep2==1)asm volatile("mov.u64 %0, %%clock64;":"=l"(dbgc0));for(int k0=0;k0<(rep2==0?2*NT:TOT);k0+=2*NT){float4 v[2];
#pragma unroll
for(int u=0;u<2;++u){const int k=k0+u*NT+tid;const int item=k>>lcs,q=k&(CS-1);const int rl=item/17,slot=item-rl*17;v[u]=make_float4(0.f,0.f,0.f,0.f);if(k<TOT){if(slot<16)v[u]=cl_ld4(p,PB,q,(row0+rl)*64+slot*4,REGION);
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
else v[u].x=cl_ld1(p,PL,q,row0+rl,REGION);
#else
else v[u].x=cl_ld1(p,PL,q,L*16*64+row0+rl,REGION);
#endif
}}
#pragma unroll
for(int u=0;u<2;++u){for(int off=1;off<CS;off<<=1){v[u].x+=__shfl_xor_sync(0xffffffffu,v[u].x,off);v[u].y+=__shfl_xor_sync(0xffffffffu,v[u].y,off);v[u].z+=__shfl_xor_sync(0xffffffffu,v[u].z,off);v[u].w+=__shfl_xor_sync(0xffffffffu,v[u].w,off);}const int k=k0+u*NT+tid;const int item=k>>lcs,q=k&(CS-1);const int rl=item/17,slot=item-rl*17;if(k<TOT&&q==0){if(slot<16)*reinterpret_cast<float4*>(&RB[(rl*16+slot)*4])=v[u];else RL[rl]=v[u].x;}}}}}else{constexpr int CSMAX=16;for(int e=tid;e<RPC*16;e+=NT){const int off=(row0+(e>>4))*64+(e&15)*4;const bool lrow=(e&15)==0;float4 a=make_float4(0.f,0.f,0.f,0.f);float la=0.f;
#pragma unroll 1
for(int q0=0;q0<CS;q0+=4){float4 v[4];float lv[4];
#pragma unroll
for(int u=0;u<4;++u){v[u]=cl_ld4(p,PB,q0+u,off,REGION);
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
lv[u]=lrow?cl_ld1(p,PL,q0+u,row0+(e>>4),REGION):0.f;
#else
lv[u]=lrow?cl_ld1(p,PL,q0+u,L*16*64+row0+(e>>4),REGION):0.f;
#endif
}
#pragma unroll
for(int u=0;u<4;++u){a.x+=v[u].x;a.y+=v[u].y;a.z+=v[u].z;a.w+=v[u].w;la+=lv[u];}}*reinterpret_cast<float4*>(&RB[e*4])=a;if(lrow)RL[e>>4]=la;}if(false)for(int e=tid;e<RPC*16;e+=NT){const int off=(row0+(e>>4))*64+(e&15)*4;const bool lrow=(e&15)==0;float4 v[CSMAX];float lv[CSMAX];
#pragma unroll
for(int q=0;q<CSMAX;++q){if(q<CS){v[q]=cl_ld4(p,PB,q,off,REGION);
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
lv[q]=lrow?cl_ld1(p,PL,q,row0+(e>>4),REGION):0.f;
#else
lv[q]=lrow?cl_ld1(p,PL,q,L*16*64+row0+(e>>4),REGION):0.f;
#endif
}}float4 a=make_float4(0.f,0.f,0.f,0.f);float la=0.f;
#pragma unroll
for(int q=0;q<CSMAX;++q)if(q<CS){a.x+=v[q].x;a.y+=v[q].y;a.z+=v[q].z;a.w+=v[q].w;la+=lv[q];}*reinterpret_cast<float4*>(&RB[e*4])=a;if(lrow)RL[e>>4]=la;}}if(OKC_CLDBG){long long c1;asm volatile("mov.u64 %0, %%clock64;":"=l"(c1));if(p.dbg&&threadIdx.x==0)p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+11]=c1-dbgc0;}if(OKC_CLDBG)DBG(8);DBG(14);cl_sync(p,2);cl_done(p);DBG(6);bool fin=true;if(OKC_CLDBG)DBG(9);if(p.ncl>1){fin=cluster_multi<L>(p,S,CS,rank,RPC,row0,bp,RB,RL);}if(fin){if(OKC_CLDBG)DBG(10);long long dbgc2=0;if(OKC_CLDBG)asm volatile("mov.u64 %0, %%clock64;":"=l"(dbgc2));const float vscale=S.scl[1];for(int eb=tid-(tid&31);eb<RPC*16;eb+=NT){const int e=eb+(tid&31);const bool act=e<RPC*16;const int rl=act?(e>>4):0,c4=e&15;const int row=row0+rl;const int j=row>>4,hh=row&15;const float lsum=act?RL[rl]:0.f;const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;const float4 a=act?*reinterpret_cast<const float4*>(&RB[e*4]):make_float4(0.f,0.f,0.f,0.f);float y[4]={pr8(a.x*inv),pr8(a.y*inv),pr8(a.z*inv),pr8(a.w*inv)};float ss=y[0]*y[0]+y[1]*y[1]+y[2]*y[2]+y[3]*y[3];ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);ss+=__shfl_xor_sync(0xffffffffu,ss,8);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const uint2 graw=*reinterpret_cast<const uint2*>(&S.gst[rl*64+c4*4]);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);uint2 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int k=0;k<2;++k){const float2 gt=__bfloat1622float2(g2[k]);const float s0=sigm(gt.x),s1=sigm(gt.y);
 __nv_bfloat162 r2=__floats2bfloat162_rn(y[2*k]*rn*s0,y[2*k+1]*rn*s1);ow[k]=*reinterpret_cast<uint32_t*>(&r2);}if(act)*reinterpret_cast<uint2*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+c4*4)=ov;}if(OKC_CLDBG){long long c3;asm volatile("mov.u64 %0, %%clock64;":"=l"(c3));if(p.dbg&&threadIdx.x==0)p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+15]=c3-dbgc2;}DBG(5);}}template<int L,typename SM>__device__ __forceinline__ void cluster_stage_gate(const Params&p,SM&S,const int b,const int pair){constexpr int NT=Cfg<L,false>::NT;constexpr int STAGES=Cfg<L,false>::STAGES;constexpr int IDX_SLOTS=2*STAGES;const int RPC=fdiv_i(L*16,p.cs),row0=cl_rank(p)*RPC;for(int e=threadIdx.x;e<RPC*8;e+=NT){const int rl=e>>3,ch=e&7;const int row=row0+rl,j=row>>4,hh=row&15;cp_async16(smem_u32(&S.gst[rl*64+ch*8]),p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+ch*8,16);}}
// One (request b, KV pair) segment [start, end) of the request's key positions.
template<int L>__device__ __forceinline__ void sum_copies(const Params&p,const int bp,const int j,const int hh,const int part,const bool act,float(&y)[8],float&lsum){if(OKC_SC1&&p.nc==1){if(act){float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;const float4 xa=__ldcg(reinterpret_cast<const float4*>(acc));const float4 xb=__ldcg(reinterpret_cast<const float4*>(acc)+1);const float lc=__ldcg(p.ws_l+(bp*L+j)*16+hh);y[0]+=xa.x;y[1]+=xa.y;y[2]+=xa.z;y[3]+=xa.w;y[4]+=xb.x;y[5]+=xb.y;y[6]+=xb.z;y[7]+=xb.w;lsum+=lc;*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)p.ws_l[(bp*L+j)*16+hh]=0.f;}
    return;
}
  if (OKC_SC8 && p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
if(act){float4 xa[8],xb[8];float lc[8];
#pragma unroll
for(int c=0;c<8;++c){const float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;xa[c]=__ldcg(reinterpret_cast<const float4*>(acc));xb[c]=__ldcg(reinterpret_cast<const float4*>(acc)+1);lc[c]=__ldcg(p.ws_l+((bp*8+c)*L+j)*16+hh);}
#pragma unroll
for(int c=0;c<8;++c){y[0]+=xa[c].x;y[1]+=xa[c].y;y[2]+=xa[c].z;y[3]+=xa[c].w;y[4]+=xb[c].x;y[5]+=xb[c].y;y[6]+=xb[c].z;y[7]+=xb[c].w;lsum+=lc[c];float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)p.ws_l[((bp*8+c)*L+j)*16+hh]=0.f;}}
    return;
}
#pragma unroll 1
for(int c0=0;c0<p.nc;c0+=4){float4 xa[4],xb[4];float lc[4];
#pragma unroll
for(int u=0;u<4;++u){const int c=c0+u;xa[u]=make_float4(0.f,0.f,0.f,0.f);xb[u]=make_float4(0.f,0.f,0.f,0.f);lc[u]=0.f;if(act&&c<p.nc){const float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);lc[u]=__ldcg(p.ws_l+((bp*p.nc+c)*L+j)*16+hh);}}
#pragma unroll
for(int u=0;u<4;++u){const int c=c0+u;if(act&&c<p.nc){y[0]+=xa[u].x;y[1]+=xa[u].y;y[2]+=xa[u].z;y[3]+=xa[u].w;y[4]+=xb[u].x;y[5]+=xb[u].y;y[6]+=xb[u].z;y[7]+=xb[u].w;lsum+=lc[u];float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)p.ws_l[((bp*p.nc+c)*L+j)*16+hh]=0.f;}}}}template<int L,int NT>__device__ __forceinline__ void fin_nc1(const Params&p,const int b,const int pair,const int bp,const float vscale,const int dry){const int tid=threadIdx.x;constexpr int PASSES=L*16/(NT/8);constexpr int GP=PASSES>=2?2:1;const int part=tid&7;
#pragma unroll 1
for(int p0=0;p0<PASSES;p0+=GP){float4 xa[GP],xb[GP];float lc[GP];uint4 graw[GP];
#pragma unroll
for(int u=0;u<GP;++u){const int rr=(p0+u)*(NT/8)+(tid>>3);const int j=rr>>4,hh=rr&15;const float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);lc[u]=__ldcg(p.ws_l+(bp*L+j)*16+hh);graw[u]=*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);}
#pragma unroll
for(int u=0;u<GP;++u){const int rr=(p0+u)*(NT/8)+(tid>>3);const int j=rr>>4,hh=rr&15;float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;if(!dry){*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);if(part==0)p.ws_l[(bp*L+j)*16+hh]=0.f;}const float inv=lc[u]>0.f?__fdividef(vscale,lc[u]):0.f;float y[8]={pr8(xa[u].x*inv),pr8(xa[u].y*inv),pr8(xa[u].z*inv),pr8(xa[u].w*inv),pr8(xb[u].x*inv),pr8(xb[u].y*inv),pr8(xb[u].z*inv),pr8(xb[u].w*inv)};float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=y[e]*y[e];ss=oct_sum(ss);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw[u]);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);
 __nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}if(!dry)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}}}
// common path of every tile
template<int L,int NT,bool PTR,class SM>__device__ __noinline__ bool ws_patch_ni(SM*Sp,int i,int st,int start,int seq,int end,int tid){SM&S=*Sp;const int t0=start+i*TILE;const int lo=max(t0,seq),hi=min(t0+TILE,end);if(lo<hi){for(int e=tid;e<(hi-lo)*8;e+=NT){const int pos=lo+(e>>3),c=e&7,r=pos-t0;const int sw=((c^(r&7))<<4);*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);if constexpr(!PTR)*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);}if(L==8)fence_proxy_async();}return lo<hi;}template<int L,bool FLAT,int ROLE,int MODE=0>__device__ __forceinline__ bool segment(const Params&p,Smem<L,FLAT>&S,const int b_,const int pair_,const bool first,const int start_,const int end_,const int seq_,const int n_keys_,const int copy_,const int chunk_,const int tb_=0,const int seq_real_=0,const bool skip_init_=false){
  // (returns false only in the OKC_SPEC builds, when the speculated length missed: nothing global was written yet and
#define UNI(x)__shfl_sync(0xffffffffu,(x),0)
const int b=UNI(b_),pair=UNI(pair_),start=UNI(start_),end=UNI(end_),seq=UNI(seq_);const int n_keys=UNI(n_keys_),copy=UNI(copy_),chunk=UNI(chunk_),tb=UNI(tb_);
#undef UNI
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
constexpr bool ONE=!FLAT&&(MODE&4)!=0;const bool M_CL=!FLAT&&((MODE&3)==0?p.cs>1:(MODE&3)==2);const bool M_COOP=(MODE&3)==0?p.coop!=0:(MODE&3)==3;constexpr int NT=Cfg<L,FLAT>::NT;constexpr int STAGES=Cfg<L,FLAT>::STAGES;constexpr bool CONT=FLAT&&Cfg<L,FLAT>::WS&&OKC_CONT;constexpr bool PTR=(L==8)&&FLAT&&Cfg<L,FLAT>::WS&&OKC_PTR&&PV8ON&&OKC_PV8FLAT&&OKC_QSS&&!OKC_CONT;constexpr int IDX_SLOTS=2*STAGES;constexpr bool WS=Cfg<L,FLAT>::WS;const int tid=threadIdx.x,lane=tid&31,warp=OKC_UWARP?__shfl_sync(0xffffffffu,tid>>5,0):tid>>5;const int g=lane>>2,tig=lane&3;const int split=first?0:1;const int pairs=p.Hkv>>1;const int bp=b*pairs+pair;const int ntiles=ONE?1:(end-start+TILE-1)/TILE;if constexpr(WS){constexpr int NP=Cfg<L,FLAT>::NP;constexpr int PR=NP/8;constexpr int PK=TILE/PR;if(!CONT&&!skip_init_){
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
for(int st=0;st<STAGES;++st){mbar_init_n(&S.full[st],NP);mbar_init_n(&S.empty[st],Cfg<L,FLAT>::F2?8:(OKC_XP_ARRALL?NT:NT/32));}if constexpr(PTR){for(int k=0;k<2;++k){mbar_init_n(&S.vtf[k],NP);mbar_init_n(&S.vte[k],NT/32);}mbar_init_n(&S.qdone,NT/32);}mbar_fence_init();}
      __syncthreads();
}if constexpr(ROLE==1){
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
const int q=tid-NT;if(q==0)FPRO_STAMP(42);const int ch=q&7,r0=q>>3;const int*ptr=p.page_table +(ix_t)b*p.max_pages;const int cache_end=min(end,seq);int pg[PK];static_assert(PR%8==0,"PFAST: the swizzle chunk is the same for all of a thread's rows");const bool pfast=OKC_OFF32&&p.off32&&p.lp==0;const uint32_t pcol=(uint32_t)(pair*128+ch*16);const uint32_t pso=r0*ROWB+((ch^(r0&7))<<4);constexpr bool TMAPG_ON=OKC_TMAPG&&(L==1||OKC_TMAPG8);constexpr int PS=4,PD=3;int pgb=0;if constexpr(TMAPG_ON){if constexpr(OKC_PGCONT){pgb=S.pgc;
        } else {
if(q==0){for(int st=0;st<PS;++st)mbar_init_n(&S.pbar[st],1);mbar_fence_init();}asm volatile("bar.sync 2, %0;\n"::"n"(NP):"memory");}}const long long pt_total=(long long)p.B*p.max_pages;const long long pt_lim=(pt_total+3)&~3LL;auto fetch_pages=[&](int x){if(q==0&&x<ntiles){const int slot=(pgb+x)%PS;const long long e0=(long long)b*p.max_pages+((start+x*TILE)>>p.lp);const long long w0=e0&~3LL;const long long w1=min(pt_lim,(e0+64+3)&~3LL);const int bytes=(int)(w1-w0)*4;mbar_expect_tx(&S.pbar[slot],bytes);bulk_load(&S.pidx[slot][0],p.page_table +w0,bytes,&S.pbar[slot]);}};if constexpr(TMAPG_ON){for(int x=0;x<PD;++x)fetch_pages(x);}auto load_pages_t=[&](int x,int*dst){const int slot=(pgb+x)%PS;mbar_wait_full(&S.pbar[slot],((pgb+x)/PS)&1);const int fp=(start+x*TILE)>>p.lp;const int dl=(int)(((long long)b*p.max_pages+fp)&3);
#pragma unroll
for(int k=0;k<PK;++k){const int pos=start+x*TILE+r0+PR*k;dst[k]=(pos<cache_end)?S.pidx[slot][(pos>>p.lp)-fp+dl]:0;}};auto load_pages=[&](int x,int*dst){
#pragma unroll
for(int k=0;k<PK;++k){const int pos=start+x*TILE+r0+PR*k;dst[k]=(x<ntiles&&pos<cache_end)?__ldg(ptr+(pos>>p.lp)):0;}};if constexpr(!TMAPG_ON)load_pages(0,pg);if(OKC_FPRO>=2&&q==0){asm volatile(""::"r"(pg[0]),"r"(pg[PK-1]));volatile int sink=pg[0]+pg[PK-1];(void)sink;FPRO_STAMP(45);}auto ptr_transpose=[&](int y){if constexpr(PTR){const int sty=(tb+y)%STAGES;if(y==0){mbar_wait_full(&S.qdone,0);for(int e=q;e<4*32;e+=NP)*reinterpret_cast<uint4*>(S.kvq+(e>>5)*4608+4096+(e&31)*16)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);}mbar_wait_full(&S.full[sty],((tb+y)/STAGES)&1);const int t0=start+y*TILE;const int nlo=max(t0,seq),nhi=min(t0+TILE,end);if(nlo<nhi){for(int e=q;e<(nhi-nlo)*8;e+=NP){const int pos=nlo+(e>>3),c=e&7,r=pos-t0;*reinterpret_cast<uint4*>(S.v+sty*STAGE_BYTES+r*ROWB+((c^(r&7))<<4))=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);}asm volatile("bar.sync 2, %0;\n"::"n"(NP):"memory");}if(y>=2)mbar_wait_full(&S.vte[y&1],((y>>1)-1)&1);const int pl=q&31,pw=(q>>5)&3,pvq=pl&3,pvw=pl>>2;const uint32_t s0=(pvw>=4)?0x7531u:0x6420u,s1=(pvw>=4)?0x6420u:0x7531u;const int pr0=(pvw>=4)?1:0;const uint32_t o0=128*pvw+((pw^(pvw&3))<<4)+4*pvq+64*pr0;const uint32_t o1=128*pvw+((pw^(pvw&3))<<4)+4*pvq+64*(1-pr0);const int pkey=16*pw+8*((pl>>3)&1)+(pl&7);const uint32_t vsrc=smem_u32(S.v+sty*STAGE_BYTES)+pkey*ROWB;uint8_t*vt=S.kvq+(y&1)*2*4608;
#pragma unroll
for(int h=0;h<2;++h){
#pragma unroll
for(int u=0;u<2;++u){uint32_t r0,r1,r2,r3;ldsm_x4_t(vsrc+(((4*h+2*u+((pl>>3)>>1))^(pl&7))<<4),r0,r1,r2,r3);
#pragma unroll
for(int g2=0;g2<2;++g2){const uint32_t R0=g2?r2:r0,R1=g2?r3:r1;*reinterpret_cast<uint32_t*>(vt+h*4608+o0+1024*(2*u+g2))=prmt(R0,R1,s0);*reinterpret_cast<uint32_t*>(vt+h*4608+o1+1024*(2*u+g2))=prmt(R0,R1,s1);}}}fence_proxy_async();mbar_arrive(&S.vtf[y&1]);}};PROF_INIT for(int x=0;x<ntiles;++x){const int st=(tb+x)%STAGES;int pgn[PK];if constexpr(TMAPG_ON){fetch_pages(x+PD);load_pages_t(x,pg);
        } else {
load_pages(x+1,pgn);}PROF_MARK(2);if(tb+x>=STAGES)mbar_wait_full(&S.empty[st],(((tb+x)/STAGES)-1)&1);PROF_MARK(0);if(x==0&&q==0)FPRO_STAMP(46);const uint32_t kb=smem_u32(S.k+st*STAGE_BYTES),vb=smem_u32(S.v+st*STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
if(pfast&&start+x*TILE+TILE<=cache_end){
#pragma unroll
for(int k=0;k<PK;++k){const uint32_t off=((uint32_t)pg[k]<<p.lrb)+pcol;cp_async16(kb+pso+k*(PR*ROWB),p.k_cache+off,16);cp_async16(vb+pso+k*(PR*ROWB),p.v_cache+off,16);}}else
#pragma unroll
for(int k=0;k<PK;++k){const int r=r0+PR*k;const int pos=start+x*TILE+r;const uint32_t so=r*ROWB+((ch^(r&7))<<4);if(pos<cache_end){
#if OKC_OFF32
if(p.off32){const uint32_t off=((((uint32_t)pg[k]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+ch*16);cp_async16(kb+so,p.k_cache+off,16);cp_async16(vb+so,p.v_cache+off,16);}else
#endif
{const int64_t off=(((int64_t)pg[k]<<p.lp)+(pos&(p.P-1)))*p.row_bytes+pair*128+ch*16;cp_async16(kb+so,p.k_cache+off,16);cp_async16(vb+so,p.v_cache+off,16);}}else if(pos>=end){cp_async16_zero(kb+so,p.k_cache);cp_async16_zero(vb+so,p.v_cache);}}cp_async_mbar_arrive(&S.full[st]);if(x==0&&q==0)FPRO_STAMP(43);if constexpr(PTR){if(x>=OKC_PTRD)ptr_transpose(x-OKC_PTRD);}PROF_MARK(1);PROF_TILE;if constexpr(TMAPG_ON){asm volatile("bar.sync 2, %0;\n"::"n"(NP):"memory");
        } else {
#pragma unroll
for(int k=0;k<PK;++k)pg[k]=pgn[k];}}if constexpr(PTR){for(int y=max(0,ntiles-OKC_PTRD);y<ntiles;++y)ptr_transpose(y);}
      if constexpr (TMAPG_ON && OKC_PGCONT) {   // every producer read pgb at the segment start (tile barriers since)
if(q==0)S.pgc=pgb+ntiles;}PROF_DUMP;if constexpr(!CONT){cp_wait<0>();
__syncthreads();
}return true;}}if constexpr(ROLE!=1){const int prow=tid>>1,phalf=tid&1;const int*pt_row=p.page_table +(ix_t)b*p.max_pages;const int part=tid&7;const int cchunk=tid&7,crow0=tid>>3;constexpr int RPP=NT/8;auto issue_kv=[&](int x,bool with_new){const int st=x%STAGES;const int*idxs=&S.idx[(x%IDX_SLOTS)*TILE];bool generic=false;
#if OKC_PFASTPR&&OKC_OFF32&&!OKC_TMA
    // OKC_PFASTPR: every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
if(with_new&&p.off32&&p.lp==0&&start+x*TILE+TILE<=min(end,seq)){const uint32_t kst=smem_u32(S.k+st*STAGE_BYTES),vst=smem_u32(S.v+st*STAGE_BYTES);const uint32_t col=(uint32_t)(pair*128+cchunk*16);
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const uint32_t so=r*ROWB+((cchunk^(r&7))<<4);const uint32_t off=((uint32_t)idxs[r]<<p.lrb)+col;cp_async16(kst+so,p.k_cache+off,16);cp_async16(vst+so,p.v_cache+off,16);}
      return;
}
#endif
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const int pos=start+x*TILE+r;const int sw=((cchunk^(r&7))<<4);uint8_t*dk=S.k+st*STAGE_BYTES+r*ROWB+sw;uint8_t*dv=S.v+st*STAGE_BYTES+r*ROWB+sw;if(pos<end&&pos<seq){
#if OKC_OFF32
if(p.off32){const uint32_t off=((((uint32_t)idxs[r]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+cchunk*16);cp_async16(smem_u32(dk),p.k_cache+off,16);cp_async16(smem_u32(dv),p.v_cache+off,16);}else
#endif
{const int64_t row=((int64_t)idxs[r]<<p.lp)+(pos&(p.P-1));const int64_t off=row*p.row_bytes+pair*128+cchunk*16;cp_async16(smem_u32(dk),p.k_cache+off,16);cp_async16(smem_u32(dv),p.v_cache+off,16);}}else if(pos<end){if(with_new){*reinterpret_cast<uint4*>(dk)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);*reinterpret_cast<uint4*>(dv)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);generic=true;}
} else {
*reinterpret_cast<uint4*>(dk)=make_uint4(0,0,0,0);*reinterpret_cast<uint4*>(dv)=make_uint4(0,0,0,0);}}if(L==8&&generic)fence_proxy_async();};auto issue_idx=[&](int y){if(phalf==0&&prow<TILE&&y<ntiles){const int pos=start+y*TILE+prow;if(pos<end&&pos<seq)cp_async4(smem_u32(&S.idx[(y%IDX_SLOTS)*TILE+prow]),pt_row+(pos>>p.lp));}};
  auto ws_patch = [&](int i, int st) {   // the block's own new rows (positions >= seq) into tile i's stage
const int t0=start+i*TILE;const int lo=max(t0,seq),hi=min(t0+TILE,end);
    if (lo < hi) {   // same for every consumer thread
for(int e=tid;e<(hi-lo)*8;e+=NT){const int pos=lo+(e>>3),c=e&7,r=pos-t0;const int sw=((c^(r&7))<<4);*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);if constexpr(!PTR)*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);}if(L==8)fence_proxy_async();}return lo<hi;};auto ws_acquire=[&](int i,int st){mbar_wait_full(&S.full[st],((tb+i)/STAGES)&1);const int t0=start+i*TILE;const int lo=max(t0,seq),hi=min(t0+TILE,end);
    if (lo < hi) {   // same for every consumer thread
for(int e=tid;e<(hi-lo)*8;e+=NT){const int pos=lo+(e>>3),c=e&7,r=pos-t0;const int sw=((c^(r&7))<<4);*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);if constexpr(!PTR)*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);}if(L==8)fence_proxy_async();}return lo<hi;};int tidL=tid,partL=part;constexpr int QPASS=L*16/RPP;const bool has_new=end>seq;constexpr int KPASS=(L*4+RPP-1)/RPP;constexpr bool QDIR=OKC_QDIRECT&&L==8&&!WS&&!Cfg<L,FLAT>::S2&&PV8ON&&OKC_QSS&&OKC_SM90&&OKC_Q8RAW&&(!FLAT||OKC_PV8FLAT);constexpr bool IDXF=OKC_IDXFIRST&&!WS&&!Cfg<L,FLAT>::S2&&!OKC_PDLKV;{if constexpr(!WS){
#pragma unroll
for(int y=0;y<STAGES-1;++y)issue_idx(y);}cp_commit();if(OKC_LATETID&&!WS&&(MODE&8)){asm volatile("mov.u32 %0, %%tid.x;":"=r"(tidL));partL=tidL&7;}
  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
if(tid==0)FPRO_STAMP(44);tfor<L*16*8,NT>(tidL,[&](int e){const int rr=e>>3,ch=e&7;const int j=rr>>4,hh=rr&15;cp_async16(smem_u32(&S.qst()[rr*64+ch*8]),p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(16*pair+hh)*64+ch*8,16);});if(has_new){tfor<L*4*8,NT>(tidL,[&](int e){const int rr=e>>3,ch=e&7;const int kind=rr/(2*L),jj=(rr%(2*L))>>1,hh=rr&1;const int col=(kind==0?p.Hq:p.Hq+p.Hkv)*64+(2*pair+hh)*64+ch*8;cp_async16(smem_u32(&S.kvst[rr*64+ch*8]),p.qkv+(ix_t)(b*L+jj)*p.ld_qkv+col,16);});}if(M_CL)cluster_stage_gate<L>(p,S,b,pair);if(tidL<8)cp_async16(smem_u32(&S.ifreq[tidL*4]),p.inv_freq+tidL*4,16);else if(tidL==8)cp_async4(smem_u32(&S.scl[0]),p.k_scale);else if(tidL==9)cp_async4(smem_u32(&S.scl[1]),p.v_scale);else if((OKC_SENSE2||OKC_PARITY)&&!FLAT&&M_COOP&&tidL==10)cp_async4(smem_u32(&S.sense),p.ws_cnt+24576+bp);else if(tidL>=16&&tidL<16+L){const int jj=tidL-16;asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"::"r"(smem_u32(&S.cloc[jj])),"l"(p.cache_loc +b*L+jj));}cp_commit();if(split==0&&(FLAT||!M_CL)){tfor<L*16,NT>(tidL,[&](int e){const __nv_bfloat16*gp=p.qkv+(ix_t)(b*L+(e>>4))*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+(e&15))*64;asm volatile("prefetch.global.L2 [%0];"::"l"(gp));});}cp_wait<IDXF?1:0>();csync<WS,NT>();if constexpr(!FLAT&&(MODE&8)!=0){
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
if(seq_real_!=seq){cp_wait<0>();
      __syncthreads();
return false;}}DBG(1);if constexpr(!WS){constexpr int PRE=Cfg<L,FLAT>::S2?STAGES-2:STAGES-1;bool one=false;
#if OKC_ONETILE&&OKC_OFF32&&!OKC_TMA
if(ONE&&!Cfg<L,FLAT>::S2&&p.off32&&p.lp==0&&(OKC_ONENEW||start+TILE<=min(end,seq))){one=true;const uint32_t kst=smem_u32(S.k),vst=smem_u32(S.v);const uint32_t col=(uint32_t)(pair*128+cchunk*16);const int cend=min(end,seq);
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const uint32_t so=r*ROWB+((cchunk^(r&7))<<4);if constexpr(OKC_ONEPRED){const int pr=start+r;const bool cached=!OKC_ONENEW||pr<cend;const bool doit=cached||pr>=end;const uint32_t off=((uint32_t)S.idx[r]<<p.lrb)+col;cp_async16_pred(kst+so,p.k_cache+off,cached?16:0,doit);cp_async16_pred(vst+so,p.v_cache+off,cached?16:0,doit);}else if(!OKC_ONENEW||start+r<cend){const uint32_t off=((uint32_t)S.idx[r]<<p.lrb)+col;cp_async16(kst+so,p.k_cache+off,16);cp_async16(vst+so,p.v_cache+off,16);}else if(start+r>=end){cp_async16_zero(kst+so,p.k_cache);cp_async16_zero(vst+so,p.v_cache);}}
#pragma unroll
for(int k=0;k<STAGES-1;++k)cp_commit();}
#endif
if(!one){
#pragma unroll
for(int k=0;k<STAGES-1;++k){if(k<PRE&&k<ntiles)issue_kv(k,false);issue_idx(k+STAGES-1);if(k<PRE-1||k==STAGES-2)cp_commit();}}}DBG(8);}
  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
cp_wait<STAGES-1>();csync<WS,NT>();}if(p.rope){tfor<L*32,NT>(tidL,[&](int e){const int j=e>>5,i=e&31;const float ang=(float)(seq+j)*S.ifreq[i];float sv,cv;const float kq=rintf(ang*0.15915493667125702f);float rr=fmaf(-kq,6.25f,ang);rr=fmaf(-kq,0.03318530693650246f,rr);rr=fmaf(-kq,2.430837753308879e-10f,rr);__sincosf(rr,&sv,&cv);S.cs[e]=cv;S.sn[e]=sv;});}csync<WS,NT>();DBG(9);const float kscale=S.scl[0],vscale=S.scl[1];const float sl2=p.scale_log2*kscale;if constexpr(QDIR&&OKC_QP16){constexpr int RP4=NT/4;constexpr int QP4=L*16/RP4;const int q4=tidL&3;
#pragma unroll
for(int ps=0;ps<QP4;++ps){const int rr=ps*RP4+(tidL>>2);const int j=rr>>4,hh=rr&15;const uint4 qa=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16]);const uint4 qb=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16+8]);const __nv_bfloat162*ha=reinterpret_cast<const __nv_bfloat162*>(&qa);const __nv_bfloat162*hb=reinterpret_cast<const __nv_bfloat162*>(&qb);float x[16];
#pragma unroll
for(int e=0;e<4;++e){const float2 fa=__bfloat1622float2(ha[e]);const float2 fb=__bfloat1622float2(hb[e]);x[2*e]=fa.x;x[2*e+1]=fa.y;x[8+2*e]=fb.x;x[8+2*e+1]=fb.y;}float ss=0.f;
#pragma unroll
for(int e=0;e<16;++e)ss+=x[e]*x[e];ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<16;++e)x[e]*=r;if(p.rope){
#pragma unroll
for(int e=0;e<8;++e){const int i=q4*8+e;const float c=S.cs[j*32+i],sn=S.sn[j*32+i];const float a0=x[2*e],a1=x[2*e+1];x[2*e]=a0*c-a1*sn;x[2*e+1]=a0*sn+a1*c;}}const int hk4=hh>>3,gg4=hh&7;const int r4=j*8+gg4,kb=q4*16;*reinterpret_cast<uint4*>(S.q8s+hk4*4096+r4*64+(((kb>>4)^((r4>>1)&3))<<4))=make_uint4(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]),e4m3x4f(x[8],x[9],x[10],x[11]),e4m3x4f(x[12],x[13],x[14],x[15]));}}else
#pragma unroll
for(int ps=0;ps<QPASS;++ps){const int rr=ps*RPP+(tidL>>3);const int j=rr>>4,hh=rr&15;const uint4 qv=*reinterpret_cast<const uint4*>(&S.qst()[rr*64+partL*8]);const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&qv);float x[8];
#pragma unroll
for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(h2[e]);x[2*e]=f.x;x[2*e+1]=f.y;}float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=x[e]*x[e];ss=oct_sum(ss);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e)x[e]*=r;if(p.rope){
#pragma unroll
for(int e=0;e<4;++e){const int i=partL*4+e;const float c=S.cs[j*32+i],sn=S.sn[j*32+i];const float a0=x[2*e],a1=x[2*e+1];x[2*e]=a0*c-a1*sn;x[2*e+1]=a0*sn+a1*c;}}uint4 qw;uint32_t*qwp=reinterpret_cast<uint32_t*>(&qw);const float qsc=(L==8&&OKC_SM90&&OKC_Q8RAW)?1.f:sl2;const int hk=hh>>3,gg=hh&7;if constexpr(QDIR){const int r=j*8+gg,kb=partL*8;*reinterpret_cast<uint2*>(S.q8s+hk*4096+r*64+(((kb>>4)^((r>>1)&3))<<4)+(kb&15))=make_uint2(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]));
      continue;
}
#pragma unroll
for(int e=0;e<4;++e)qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);if constexpr(L==1){const uint32_t t1=qwp[1];qwp[1]=qwp[2];qwp[2]=t1;}if constexpr(WS){*reinterpret_cast<uint4*>(S.kvq+rr*128+partL*16)=qw;
    } else {
uint8_t*qs=(hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES;*reinterpret_cast<uint4*>(qs+(j*8+gg)*128+partL*16)=qw;}}if constexpr(QDIR)fence_proxy_async();DBG(10);if(has_new){
#pragma unroll
for(int ps=0;ps<KPASS;++ps){const int rr=ps*RPP+(tidL>>3);const bool live=rr<L*4;const int kind=rr/(2*L);const int jj=(rr%(2*L))>>1,hh=rr&1;float x[8];const uint4 kvv=live?*reinterpret_cast<const uint4*>(&S.kvst[rr*64+partL*8]):make_uint4(0,0,0,0);const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
for(int e=0;e<4;++e){const float2 f=__bfloat1622float2(h2[e]);x[2*e]=f.x;x[2*e+1]=f.y;}float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=x[e]*x[e];
      ss = oct_sum(ss);   // every lane of the warp (rows of both kinds share warps)
float sc;if(kind==0){const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e)x[e]*=r;if(p.rope&&live){
#pragma unroll
for(int e=0;e<4;++e){const int i=partL*4+e;const float c=S.cs[jj*32+i],sn=S.sn[jj*32+i];const float a0=x[2*e],a1=x[2*e+1];x[2*e]=a0*c-a1*sn;x[2*e+1]=a0*sn+a1*c;}}sc=__fdividef(1.f,kscale);
} else {
sc=__fdividef(1.f,vscale);}if(live){uint32_t w0=0,w1=0;
#pragma unroll
for(int e=0;e<4;++e){w0|=(uint32_t)to_e4m3(x[e]*sc)<<(8*e);w1|=(uint32_t)to_e4m3(x[4+e]*sc)<<(8*e);}uint8_t*dst=(kind==0?S.kn:S.vn)+jj*ROWB+hh*64+partL*8;*reinterpret_cast<uint2*>(dst)=make_uint2(w0,w1);const int pos=seq+jj;if(pos>=start&&pos<end){const int64_t row=S.cloc[jj];uint8_t*g8=const_cast<uint8_t*>(cache_row(kind==0?p.k_cache:p.v_cache,p,row,(2*pair+hh)*64+partL*8));*reinterpret_cast<uint2*>(g8)=make_uint2(w0,w1);}}}}csync<WS,NT>();DBG(11);if(!WS&&has_new){for(int x=0;x<(Cfg<L,FLAT>::S2?STAGES-2:STAGES-1)&&x<ntiles;++x){const int st=x%STAGES;
#pragma unroll
for(int k=0;k<TILE/RPP;++k){const int r=crow0+RPP*k;const int pos=start+x*TILE+r;if(pos>=seq&&pos<end){const int sw=((cchunk^(r&7))<<4);*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);}}}if(L==8)fence_proxy_async();}if constexpr(!FLAT&&OKC_FINWARM){if(p.cs<=1&&!p.coop&&p.nc==1)fin_nc1<L,NT>(p,b,pair,bp,0.f,1);}DBG(2);constexpr int MT=1;constexpr int NROW=(L==1)?1:2;constexpr bool S2=Cfg<L,FLAT>::S2;constexpr bool F2=Cfg<L,FLAT>::F2;const int sid=(S2||F2)?(warp>>3):0;
  // (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
const int hk=OKC_INV2?__shfl_sync(0xffffffffu,(L==1)?(warp&1):((warp&7)>>2),0):((L==1)?(warp&1):((warp&7)>>2));const int wsub=OKC_INV2?__shfl_sync(0xffffffffu,(L==1)?(warp>>1):(warp&3),0):((L==1)?(warp>>1):(warp&3));const int wgi=(S2||F2)?2*sid+hk:hk;float o[MT][8][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int t=0;t<8;++t)
#pragma unroll
for(int e=0;e<4;++e)o[mt][t][e]=0.f;float m_r[NROW],l_r[NROW];
#pragma unroll
for(int r=0;r<NROW;++r){m_r[r]=-INFINITY;l_r[r]=0.f;}const int lo_all=(L==1||!p.window)?start:max(start,seq+(L-1)-p.window+1);const int hi_all=OKC_INV2?__shfl_sync(0xffffffffu,min(end-1,seq),0):min(end-1,seq);if constexpr(L==1){uint32_t qa[4][2];{const uint8_t*qs=WS?S.kvq+hk*8*128:(hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES;const uint4 l0=*reinterpret_cast<const uint4*>(qs+g*128+32*tig);const uint4 l1=*reinterpret_cast<const uint4*>(qs+g*128+32*tig+16);qa[0][0]=l0.x;qa[0][1]=l0.y;qa[1][0]=l0.z;qa[1][1]=l0.w;qa[2][0]=l1.x;qa[2][1]=l1.y;qa[3][0]=l1.z;qa[3][1]=l1.w;}PROF_INIT for(int i=0;i<ntiles;++i){if constexpr(WS){if(ws_acquire(i,(tb+i)%STAGES))csync<WS,NT>();PROF_MARK(0);if(i==0)DBG(12);
    } else {
cp_wait<STAGES-2>();
      __syncthreads();
PROF_MARK(0);if(i==0)DBG(12);if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);issue_idx(i+2*STAGES-2);cp_commit();PROF_MARK(1);}const uint8_t*K=S.k+((tb+i)%STAGES)*STAGE_BYTES;const uint8_t*V=S.v+((tb+i)%STAGES)*STAGE_BYTES;const int t0=start+i*TILE;const bool interior=(t0>=lo_all)&&(t0+TILE-1<=hi_all);float s[4][4];uint32_t kw[4][4];
#pragma unroll
for(int nt=0;nt<4;++nt){const int key=32*wsub+8*nt+g;const uint4 kb=lds128(K+key*ROWB+(((hk*4+tig)^(key&7))<<4));kw[nt][0]=kb.x;kw[nt][1]=kb.y;kw[nt][2]=kb.z;kw[nt][3]=kb.w;}
#pragma unroll
for(int nt=0;nt<4;++nt){float se[4]={0.f,0.f,0.f,0.f},so[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int h=0;h<2;++h){mma_f16(se,qa[2*h][0],qa[2*h][1],qa[2*h+1][0],qa[2*h+1][1],cvt2(kw[nt][2*h]),cvt2h(kw[nt][2*h]));mma_f16(so,qa[2*h][0],qa[2*h][1],qa[2*h+1][0],qa[2*h+1][1],cvt2(kw[nt][2*h+1]),cvt2h(kw[nt][2*h+1]));}s[nt][0]=se[0]+so[2];s[nt][1]=se[1]+so[3];s[nt][2]=0.f;s[nt][3]=0.f;}PROF_MARK(2);if(!interior){
#pragma unroll
for(int nt=0;nt<4;++nt)
#pragma unroll
for(int e=0;e<2;++e){const int pos=t0+32*wsub+8*nt+2*tig+e;if(pos>=end)s[nt][e]=-INFINITY;}}float mx=-INFINITY;
#pragma unroll
for(int nt=0;nt<4;++nt)mx=fmaxf(mx,fmaxf(s[nt][0],s[nt][1]));mx=quad_max(mx);const float m_new=fmaxf(m_r[0],mx);if(m_new!=-INFINITY){const float alpha=ex2(m_r[0]-m_new);m_r[0]=m_new;float ls=0.f;
#pragma unroll
for(int nt=0;nt<4;++nt)
#pragma unroll
for(int e=0;e<2;++e){const float pv=ex2(s[nt][e]-m_new);s[nt][e]=pv;ls+=pv;}if constexpr(ONE){l_r[0]=ls;
      } else {
l_r[0]=l_r[0]*alpha+ls;
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alpha;o[0][t][1]*=alpha;}}
#pragma unroll
for(int ks=0;ks<(OKC_XHALFPV?1:2);++ks){uint32_t b0[8],b1[8];load_v_frags(V,32*wsub+16*ks,hk,g,tig,b0,b1);const uint32_t a0=pack_h2(s[2*ks][0],s[2*ks][1]);const uint32_t a2=pack_h2(s[2*ks+1][0],s[2*ks+1][1]);
#pragma unroll
for(int t=0;t<8;++t)mma_f16(o[0][t],a0,0u,a2,0u,b0[t],b1[t]);}}if constexpr(WS){
      __syncwarp();
if(OKC_XP_ARRALL||lane==0)mbar_arrive(&S.empty[(tb+i)%STAGES]);}PROF_MARK(3);PROF_TILE;if(i==0)DBG(13);}PROF_DUMP;pdl_launch_dependents();
  } else {
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
uint8_t*V16=S.kvq;const uint32_t v16_base=smem_u32(V16)+hk*8192;uint32_t qa8[2][4];if constexpr(!QDIR){const uint8_t*qs=(hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES;const int r0=16*wsub+g,r1=r0+8;const uint8_t*q0=WS?S.kvq+((r0>>3)*16+hk*8+(r0&7))*128:qs+r0*128;const uint8_t*q1=WS?S.kvq+((r1>>3)*16+hk*8+(r1&7))*128:qs+r1*128;
#pragma unroll
for(int ks=0;ks<2;++ks){
#pragma unroll
for(int hf=0;hf<2;++hf){const int dofs=(32*ks+16*hf+4*tig)*2;const uint2 lo=*reinterpret_cast<const uint2*>(q0+dofs);const uint2 hi=*reinterpret_cast<const uint2*>(q1+dofs);qa8[ks][2*hf]=pack_e4m3x4(lo.x,lo.y);qa8[ks][2*hf+1]=pack_e4m3x4(hi.x,hi.y);}}if constexpr(PV8ON&&OKC_QSS&&(!FLAT||OKC_PV8FLAT)){
#pragma unroll
for(int ks=0;ks<2;++ks)
#pragma unroll
for(int hf=0;hf<2;++hf){const int kb=32*ks+16*hf+4*tig;*reinterpret_cast<uint32_t*>(S.q8s+hk*4096+r0*64+(((kb>>4)^((r0>>1)&3))<<4)+(kb&15))=qa8[ks][2*hf];*reinterpret_cast<uint32_t*>(S.q8s+hk*4096+r1*64+(((kb>>4)^((r1>>1)&3))<<4)+(kb&15))=qa8[ks][2*hf+1];}fence_proxy_async();}if constexpr(PTR){
      __syncwarp();
if(lane==0)mbar_arrive(&S.qdone);}}float cr[2]={0.f,0.f};const float ssc=OKC_Q8RAW?sl2:1.f;const float rssc=OKC_RAWTHR?__fdividef(1.f,ssc):1.f;float thr[2]={0.f,0.f};float lacc[4]={0.f,0.f,0.f,0.f};bool first=true;if constexpr(OKC_OZF){
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
for(int e=0;e<32;++e)reg_fence(oz[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}const uint32_t ONES=0x3C003C00u;const int ckey=tid>>2,cq=tid&3;constexpr bool PV8=PV8ON&&(!FLAT||OKC_PV8FLAT);const int vwq=warp&3,vq=lane&3,vw=lane>>2;const uint32_t vsel0=(vw>=4)?0x7531u:0x6420u,vsel1=(vw>=4)?0x6420u:0x7531u;const int vr0=(vw>=4)?1:0;
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
const uint32_t vt_off0=128*vw+((vwq^(vw&3))<<4)+4*vq+64*vr0;const uint32_t vt_off1=128*vw+((vwq^(vw&3))<<4)+4*vq+64*(1-vr0);const int vkey_t=16*vwq+8*((lane>>3)&1)+(lane&7);const uint32_t vld_off0=vkey_t*ROWB+(((4*hk+0+((lane>>3)>>1))^(lane&7))<<4);const uint32_t vld_off1=vkey_t*ROWB+(((4*hk+2+((lane>>3)>>1))^(lane&7))<<4);const int stj=lane&7,stm=lane>>3;const uint32_t vst_off=1024*(stm>>1)+128*stj+64*((stm&1)^(stj>>2))+((vwq^(stj&3))<<4);constexpr bool STSM_ON=OKC_STSM||(OKC_STSMPR&&!FLAT);uint32_t pa[2][4]={{0u,0u,0u,0u},{0u,0u,0u,0u}};
  // OKC_ADDR: per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
constexpr bool ADDR=OKC_ADDR&&!S2&&!F2&&(WS||OKC_ADDRN);constexpr bool PVSPLIT=OKC_PVSPLIT&&!S2&&!F2&&PV8&&!PTR&&!OKC_PROF;constexpr bool LSYNCN=OKC_LATESYNCN&&!WS&&!FLAT&&PV8&&!PTR&&PVSPLIT&&!OKC_XP_NOFENCE&&!S2&&!F2;constexpr bool LSYNC=OKC_LATESYNC&&OKC_PK2&&(OKC_PCHK&&OKC_LAZYMAX&&!OKC_RAWTHR&&PV8&&!OKC_EXH8&&!OKC_PROF&&!PTR&&WS)&&PVSPLIT&&OKC_PVSPLIT==1&&!OKC_XP_NOEXP&&OKC_EXPPOLY==0&&!(OKC_TURN&&WS&&PV8&&!S2&&!F2&&!OKC_PROF)&&!OKC_XP_NOFENCE;int st_c=tb%STAGES;uint32_t ph_c=(uint32_t)(tb/STAGES)&1u;const uint32_t qlo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.q8s)+hk*4096)>>4)|0x10000u,0);const uint32_t klo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.k)+hk*64)>>4)|0x10000u,0);const uint64_t qdesc0=((uint64_t)((512>>4)|(2u<<30))<<32)|qlo0;const uint64_t kdesc0=((uint64_t)((1024>>4)|(1u<<30))<<32)|klo0;const uint32_t vsrc0=smem_u32(S.v);uint8_t*vtb_c=S.kvq+hk*4608;const uintptr_t vtb_x=(uintptr_t)(S.kvq+hk*4608)^(uintptr_t)(S.kvq+(2+hk)*4608);uint64_t vdesc_c=desc_sw64(smem_u32(S.kvq+hk*4608));const uint64_t vdesc_x=vdesc_c^desc_sw64(smem_u32(S.kvq+(2+hk)*4608));const int i_new=seq>start?(seq-start)/TILE:0;uint32_t i_lo=0,i_span=0;if constexpr(OKC_IRANGE){const int a=(lo_all-start+TILE-1)/TILE;const int z=hi_all-(TILE-1)-start;const int bz=z>=0?z/TILE:-1;i_lo=__shfl_sync(0xffffffffu,bz>=a?(uint32_t)a:0x7fffffffu,0);i_span=__shfl_sync(0xffffffffu,bz>=a?(uint32_t)(bz-a):0u,0);}
  // OKC_RARE (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
uint32_t r_lo=0x7fffffffu,r_span=0u;if constexpr(OKC_RARE&&WS&&ADDR){const int hi2=min(end-1,seq-1);const int a=(lo_all-start+TILE-1)/TILE;const int z=hi2-(TILE-1)-start;const int bz=z>=0?z/TILE:-1;r_lo=__shfl_sync(0xffffffffu,bz>=a?(uint32_t)a:0x7fffffffu,0);r_span=__shfl_sync(0xffffffffu,bz>=a?(uint32_t)(bz-a):0u,0);}PROF_INIT constexpr bool TURN=OKC_TURN&&WS&&PV8&&!S2&&!F2&&!OKC_PROF;if constexpr(TURN&&OKC_TURN==1){if(hk==1&&ntiles>0)bar_arrive_n(5,256);}int i_cur=0,cnt2=0;if constexpr(F2){if(tid==0){S.claim[0]=0;S.claim[1]=0;}csync<WS,NT>();if((tid&127)==0)S.nxt[wgi][0]=atomicAdd(&S.claim[hk],1);wgsync(wgi);i_cur=S.nxt[wgi][0];}const int nit=S2?((ntiles+1)>>1):(F2?0x7fffffff:ntiles);constexpr int UNR8=WS?OKC_UNR8:((MODE&3)==1?OKC_UNRN:1);
#pragma unroll (UNR8)
for(int jj=0;jj<nit;++jj){const int i=S2?2*jj+sid:(F2?i_cur:jj);if(F2&&i>=ntiles)break;if constexpr(F2){if((tid&127)==0)S.nxt[wgi][(cnt2+1)&1]=atomicAdd(&S.claim[hk],1);const int st0=(tb+i)%STAGES;mbar_wait_full(&S.full[st0],((tb+i)/STAGES)&1);const int t0n=start+i*TILE;const int nlo=max(t0n,seq),nhi=min(t0n+TILE,end);if(nlo<nhi){for(int e=(tid&127);e<(nhi-nlo)*4;e+=128){const int pos=nlo+(e>>2),c=4*hk+(e&3),r=pos-t0n;const int sw=((c^(r&7))<<4);*reinterpret_cast<uint4*>(S.k+st0*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);*reinterpret_cast<uint4*>(S.v+st0*STAGE_BYTES+r*ROWB+sw)=*reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);}fence_proxy_async();wgsync(wgi);}PROF_MARK(0);}else if constexpr(WS){bool patched;if constexpr(ADDR){mbar_wait_full(&S.full[st_c],ph_c);if constexpr(OKC_RARE)patched=((uint32_t)i-r_lo>r_span)&&(i>=i_new)&&ws_patch_ni<L,NT,PTR>(&S,i,st_c,start,seq,end,tid);else if constexpr(OKC_PATCHNI&&WS)patched=(i>=i_new)&&ws_patch_ni<L,NT,PTR>(&S,i,st_c,start,seq,end,tid);else patched=(i>=i_new)&&ws_patch(i,st_c);}else if constexpr(OKC_INEW){mbar_wait_full(&S.full[(tb+i)%STAGES],((tb+i)/STAGES)&1);patched=(i>=i_new)&&ws_patch(i,(tb+i)%STAGES);
      } else {
patched=ws_acquire(i,(tb+i)%STAGES);}if(patched||i==0||!OKC_WGDEC)csync<WS,NT>();else if(!(PV8ON&&OKC_PV8FLAT&&OKC_NOSYNC0))wgsync(hk);PROF_MARK(0);if(i==0)DBG(12);}else if constexpr(S2){cp_wait<2>();
__syncthreads();
PROF_MARK(0);if(jj==0)DBG(12);if(2*jj+4<ntiles)issue_kv(2*jj+4,true);issue_idx(2*jj+2*STAGES-2);cp_commit();if(2*jj+5<ntiles)issue_kv(2*jj+5,true);issue_idx(2*jj+2*STAGES-1);cp_commit();PROF_MARK(1);if(i>=ntiles)continue;
    } else {
if constexpr(!OKC_XNOWAIT)cp_wait<STAGES-2>();
__syncthreads();
PROF_MARK(0);if(i==0)DBG(12);if constexpr(!OKC_QKFIRST){if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);issue_idx(i+2*STAGES-2);cp_commit();}PROF_MARK(1);}const int st=ADDR?st_c:(tb+i)%STAGES;const uint32_t kaddr=smem_u32(S.k+st*STAGE_BYTES)+hk*64;if constexpr(PVSPLIT&&OKC_PVSPLIT==2){wgmma_wait<0>();float*od=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));}float s[32];wgmma_fence();if constexpr(PV8&&OKC_QSS&&ADDR){const uint32_t kl=klo0+(uint32_t)(st*(STAGE_BYTES>>4));const uint64_t kd=((uint64_t)((1024>>4)|(1u<<30))<<32)|kl;const uint64_t kd2=((uint64_t)((1024>>4)|(1u<<30))<<32)|(kl+2u);const uint64_t qd2=((uint64_t)((512>>4)|(2u<<30))<<32)|(qlo0+2u);if constexpr(OKC_QKZ)wgmma_m64n64k32_e4m3_ss_z(s,qdesc0,kd);else wgmma_m64n64k32_e4m3_ss(s,qdesc0,kd,0);wgmma_m64n64k32_e4m3_ss(s,qd2,kd2,1);}else if constexpr(PV8&&OKC_QSS){const uint32_t qaddr=smem_u32(S.q8s)+hk*4096;if constexpr(OKC_QKZ)wgmma_m64n64k32_e4m3_ss_z(s,desc_sw64(qaddr),desc_sw128(kaddr));else wgmma_m64n64k32_e4m3_ss(s,desc_sw64(qaddr),desc_sw128(kaddr),0);wgmma_m64n64k32_e4m3_ss(s,desc_sw64(qaddr+32),desc_sw128(kaddr+32),1);
    } else {
wgmma_m64n64k32_e4m3(s,qa8[0][0],qa8[0][1],qa8[0][2],qa8[0][3],desc_sw128(kaddr),0);wgmma_m64n64k32_e4m3(s,qa8[1][0],qa8[1][1],qa8[1][2],qa8[1][3],desc_sw128(kaddr+32),1);}wgmma_commit();if constexpr(OKC_QKFIRST&&!WS&&!Cfg<L,FLAT>::S2){if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);issue_idx(i+2*STAGES-2);cp_commit();}if constexpr(PV8&&FLAT&&OKC_PVW1){wgmma_wait<1>();
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));float*od0=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od0[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}uint8_t*V16t=V16+(OKC_PVW?(i&1)*16384:0);const uint32_t v16b=smem_u32(V16t)+hk*8192;uint8_t*vtb=ADDR?vtb_c:S.kvq+((S2?2*sid+(jj&1):(F2?2*sid+(cnt2&1):(i&1)))*2+hk)*4608;if constexpr(PV8&&!PTR){if(F2?cnt2==0:jj==0){const int wt=tid&127;*reinterpret_cast<uint2*>(S.kvq+((((S2||F2)?2*sid:0)+(wt>>6))*2+hk)*4608+4096+(wt&63)*8)=make_uint2(0x38383838u,0x38383838u);}}if constexpr(PTR){}else if constexpr(PV8){const uint32_t vsrc=ADDR?vsrc0+st*STAGE_BYTES:smem_u32(S.v+st*STAGE_BYTES);
#pragma unroll
for(int u=0;u<(OKC_XP_NOTR?0:2);++u){uint32_t r0,r1,r2,r3;ldsm_x4_t(vsrc+(u?(OKC_INV2?(vld_off0^32u):vld_off1):vld_off0),r0,r1,r2,r3);if constexpr(STSM_ON){stsm_x4(smem_u32(vtb)+vst_off+2048*u,prmt(r0,r1,vsel0),prmt(r0,r1,vsel1),prmt(r2,r3,vsel0),prmt(r2,r3,vsel1));
        } else {
#pragma unroll
for(int g2=0;g2<2;++g2){const uint32_t R0=g2?r2:r0,R1=g2?r3:r1;const uint32_t w0=prmt(R0,R1,vsel0),w1=prmt(R0,R1,vsel1);*reinterpret_cast<uint32_t*>(vtb+vt_off0+1024*(2*u+g2))=w0;*reinterpret_cast<uint32_t*>(vtb+vt_off1+1024*(2*u+g2))=w1;}}}if(!OKC_XP_NOFENCE&&!LSYNC&&!LSYNCN)fence_proxy_async();
} else {
const uint8_t*V=S.v+st*STAGE_BYTES;const bool dec=WS&&OKC_WGDEC;const int wt=tid&127;const int vkey=dec?(wt>>1):ckey;
#pragma unroll
for(int u=0;u<2;++u){const int c=dec?(hk*4+(wt&1)*2+u):(2*cq+u);const int hd=c>>2,fc=(c&3)*2;const int ckey=vkey;const uint4 vb=lds128(V+ckey*ROWB+((c^(ckey&7))<<4));*reinterpret_cast<uint4*>(V16t+hd*8192+ckey*128+((fc^(ckey&7))<<4))=make_uint4(cvt2(vb.x),cvt2(vb.x>>16),cvt2(vb.y),cvt2(vb.y>>16));*reinterpret_cast<uint4*>(V16t+hd*8192+ckey*128+(((fc+1)^(ckey&7))<<4))=make_uint4(cvt2(vb.z),cvt2(vb.z>>16),cvt2(vb.w),cvt2(vb.w>>16));}if(OKC_PVW)fence_proxy_async();}if constexpr(PTR){}else if(LSYNC||LSYNCN){}else if((WS&&OKC_WGDEC)||PV8)wgsync(wgi);else csync<WS,NT>();PROF_MARK(2);wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(s[e]);if constexpr(PV8){
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));}if constexpr(WS){if(OKC_XP_ARRALL||lane==0)mbar_arrive(&S.empty[st]);}if constexpr(PTR){if(i>=1&&lane==0)mbar_arrive(&S.vte[(i-1)&1]);}PROF_MARK(3);const bool common_t=OKC_RARE&&WS&&ADDR&&((uint32_t)i-r_lo<=r_span);const int t0=start+i*TILE;const bool interior=OKC_XP_NOMASK||common_t||(OKC_IRANGE?((uint32_t)i-i_lo<=i_span):((t0>=lo_all)&&(t0+TILE-1<=hi_all)));if(!interior){
#pragma unroll
for(int hf=0;hf<2;++hf){const int pj=seq+2*wsub+hf;const int vlo=p.window?max(start,pj-p.window+1):start;const int vhi=min(end-1,pj);
#pragma unroll
for(int nt=0;nt<8;++nt)
#pragma unroll
for(int e=0;e<2;++e){const int pos=t0+8*nt+2*tig+e;if(pos<vlo||pos>vhi)s[4*nt+2*hf+e]=-INFINITY;}}}
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
constexpr bool PCHK=OKC_PCHK&&OKC_LAZYMAX&&!OKC_RAWTHR&&PV8&&!OKC_EXH8&&!OKC_PROF&&!PTR&&WS;const bool chk=PCHK&&!first;float mlo=-INFINITY,mhi=-INFINITY;if(!chk){
#pragma unroll
for(int nt=0;nt<8;++nt){mlo=fmaxf(mlo,fmaxf(s[4*nt],s[4*nt+1]));mhi=fmaxf(mhi,fmaxf(s[4*nt+2],s[4*nt+3]));}}if(!OKC_RAWTHR&&!chk){mlo*=ssc;mhi*=ssc;}float dlo,dhi;if(first){if(OKC_LAZYMAX){mlo=quad_max(mlo);mhi=quad_max(mhi);}if(OKC_LAZYMAX&&OKC_RAWTHR){mlo*=ssc;mhi*=ssc;}dlo=(mlo==-INFINITY)?0.f:mlo;dhi=(mhi==-INFINITY)?0.f:mhi;cr[0]=dlo;cr[1]=dhi;if(OKC_RAWTHR){thr[0]=(dlo+8.f)*rssc;thr[1]=(dhi+8.f)*rssc;}first=false;
    } else {
dlo=cr[0];dhi=cr[1];if(!PCHK&&__any_sync(0xffffffffu,(OKC_LAZYMAX&&OKC_RAWTHR)?(mlo>thr[0]||mhi>thr[1]):(mlo>cr[0]+8.f||mhi>cr[1]+8.f))){if(OKC_LAZYMAX){mlo=quad_max(mlo);mhi=quad_max(mhi);}if(OKC_LAZYMAX&&OKC_RAWTHR){mlo*=ssc;mhi*=ssc;}const float nlo=fmaxf(mlo,cr[0]),nhi=fmaxf(mhi,cr[1]);const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;cr[0]=nlo;cr[1]=nhi;dlo=nlo;dhi=nhi;if(OKC_RAWTHR){thr[0]=(nlo+8.f)*rssc;thr[1]=(nhi+8.f)*rssc;}}}PROF_MARK(4);if constexpr(TURN&&OKC_TURN==1)bar_sync_n(5+hk,256);if constexpr(TURN&&OKC_TURN==2){if(hk==1&&jj==0)bar_sync_n(6,256);}
#if OKC_PROF&&!OKC_PROFPV8
#else
if constexpr(PV8){constexpr bool PK2=OKC_PK2&&PCHK&&PVSPLIT&&OKC_PVSPLIT==1&&!OKC_EXH8&&!OKC_XP_NOEXP&&OKC_EXPPOLY==0&&!TURN&&!PTR;if constexpr(PK2){auto pack2=[&](){
#pragma unroll
for(int kk=0;kk<2;++kk){const float*sv=s+16*kk;pa[kk][0]=e4m3x4f(ex2(fmaf(sv[0],ssc,-dlo)),ex2(fmaf(sv[1],ssc,-dlo)),ex2(fmaf(sv[4],ssc,-dlo)),ex2(fmaf(sv[5],ssc,-dlo)));pa[kk][1]=e4m3x4f(ex2(fmaf(sv[2],ssc,-dhi)),ex2(fmaf(sv[3],ssc,-dhi)),ex2(fmaf(sv[6],ssc,-dhi)),ex2(fmaf(sv[7],ssc,-dhi)));pa[kk][2]=e4m3x4f(ex2(fmaf(sv[8],ssc,-dlo)),ex2(fmaf(sv[9],ssc,-dlo)),ex2(fmaf(sv[12],ssc,-dlo)),ex2(fmaf(sv[13],ssc,-dlo)));pa[kk][3]=e4m3x4f(ex2(fmaf(sv[10],ssc,-dhi)),ex2(fmaf(sv[11],ssc,-dhi)),ex2(fmaf(sv[14],ssc,-dhi)),ex2(fmaf(sv[15],ssc,-dhi)));}};pack2();if(chk){constexpr uint32_t PB=OKC_PCHKTEST?0x47474747u:0x07070707u;const uint32_t ov=((pa[0][0]+PB)|(pa[0][1]+PB)|(pa[0][2]+PB)|(pa[0][3]+PB)|(pa[1][0]+PB)|(pa[1][1]+PB)|(pa[1][2]+PB)|(pa[1][3]+PB))&0x80808080u;if(__any_sync(0xffffffffu,ov!=0u)){float hlo=-INFINITY,hhi=-INFINITY;
#pragma unroll
for(int nt=0;nt<8;++nt){hlo=fmaxf(hlo,fmaxf(s[4*nt],s[4*nt+1]));hhi=fmaxf(hhi,fmaxf(s[4*nt+2],s[4*nt+3]));}hlo=quad_max(hlo)*ssc;hhi=quad_max(hhi)*ssc;const float nlo=fmaxf(hlo,cr[0]),nhi=fmaxf(hhi,cr[1]);const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;cr[0]=nlo;cr[1]=nhi;dlo=nlo;dhi=nhi;pack2();}}float*odk=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(odk[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));
        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
fence_proxy_async();wgsync(wgi);}wgmma_fence();if constexpr(ADDR){wgmma_m64n72k32_e4m3(odk,lacc,pa[0],vdesc_c);wgmma_m64n72k32_e4m3(odk,lacc,pa[1],vdesc_c+2);
        } else {
wgmma_m64n72k32_e4m3(odk,lacc,pa[0],desc_sw64(smem_u32(vtb)));wgmma_m64n72k32_e4m3(odk,lacc,pa[1],desc_sw64(smem_u32(vtb)+32));}wgmma_commit();}
#pragma unroll
for(int kk=0;kk<(PK2?0:2);++kk){const float*sv=s+16*kk;
#define EXQ(x,q)ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
#pragma unroll 1
for(;;){pa[kk][0]=e4m3x4f(EXQ(fmaf(sv[0],ssc,-dlo),0),EXQ(fmaf(sv[1],ssc,-dlo),1),EXQ(fmaf(sv[4],ssc,-dlo),2),EXQ(fmaf(sv[5],ssc,-dlo),3));pa[kk][1]=e4m3x4f(EXQ(fmaf(sv[2],ssc,-dhi),0),EXQ(fmaf(sv[3],ssc,-dhi),1),EXQ(fmaf(sv[6],ssc,-dhi),2),EXQ(fmaf(sv[7],ssc,-dhi),3));pa[kk][2]=e4m3x4f(EXQ(fmaf(sv[8],ssc,-dlo),0),EXQ(fmaf(sv[9],ssc,-dlo),1),EXQ(fmaf(sv[12],ssc,-dlo),2),EXQ(fmaf(sv[13],ssc,-dlo),3));pa[kk][3]=e4m3x4f(EXQ(fmaf(sv[10],ssc,-dhi),0),EXQ(fmaf(sv[11],ssc,-dhi),1),EXQ(fmaf(sv[14],ssc,-dhi),2),EXQ(fmaf(sv[15],ssc,-dhi),3));if constexpr(!PCHK)break;else{if(!rchk)break;{constexpr uint32_t PB=OKC_PCHKTEST?0x47474747u:0x07070707u;const uint32_t ov=((pa[kk][0]+PB)|(pa[kk][1]+PB)|(pa[kk][2]+PB)|(pa[kk][3]+PB))&0x80808080u;if(!__any_sync(0xffffffffu,ov!=0u))break;{float hlo=fmaxf(fmaxf(fmaxf(sv[0],sv[1]),fmaxf(sv[4],sv[5])),fmaxf(fmaxf(sv[8],sv[9]),fmaxf(sv[12],sv[13])));float hhi=fmaxf(fmaxf(fmaxf(sv[2],sv[3]),fmaxf(sv[6],sv[7])),fmaxf(fmaxf(sv[10],sv[11]),fmaxf(sv[14],sv[15])));hlo=quad_max(hlo)*ssc;hhi=quad_max(hhi)*ssc;const float nlo=fmaxf(hlo,cr[0]),nhi=fmaxf(hhi,cr[1]);const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);if(PVSPLIT&&(kk==1||OKC_PVSPLIT==2)){wgmma_wait<0>();float*odw=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(odw[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;cr[0]=nlo;cr[1]=nhi;dlo=nlo;dhi=nhi;rchk=false;}}}}
#undef EXQ
if constexpr(PVSPLIT){float*od=&o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
if(kk==0){fence_proxy_async();wgsync(wgi);}}if(kk==0){
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}
#pragma unroll
for(int e=0;e<4;++e)asm volatile("":"+r"(pa[kk][e]));wgmma_fence();if constexpr(ADDR)wgmma_m64n72k32_e4m3(od,lacc,pa[kk],vdesc_c+2*kk);else wgmma_m64n72k32_e4m3(od,lacc,pa[kk],desc_sw64(smem_u32(vtb)+32*kk));wgmma_commit();}}if constexpr(TURN&&OKC_TURN==1){if(!(hk==1&&i==ntiles-1))bar_arrive_n(6-hk,256);}if constexpr(TURN&&OKC_TURN==2){if(hk==0&&jj==0)bar_arrive_n(6,256);}float*od=&o[0][0][0];if constexpr(PVSPLIT){if constexpr(OKC_PVSPLIT==1){wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));}
      } else {
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));if constexpr(PTR)mbar_wait_full(&S.vtf[i&1],(i>>1)&1);wgmma_fence();if constexpr(ADDR){wgmma_m64n72k32_e4m3(od,lacc,pa[0],vdesc_c);wgmma_m64n72k32_e4m3(od,lacc,pa[1],vdesc_c+2);
      } else {
const uint32_t vtaddr=smem_u32(vtb);wgmma_m64n72k32_e4m3(od,lacc,pa[0],desc_sw64(vtaddr));wgmma_m64n72k32_e4m3(od,lacc,pa[1],desc_sw64(vtaddr+32));}wgmma_commit();if(OKC_PV8SYNC){wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}}
    } else {
#pragma unroll
for(int ks=0;ks<4;++ks){const uint32_t a0=ex2h2(fmaf(s[8*ks],ssc,-dlo),fmaf(s[8*ks+1],ssc,-dlo));const uint32_t a1=ex2h2(fmaf(s[8*ks+2],ssc,-dhi),fmaf(s[8*ks+3],ssc,-dhi));const uint32_t a2=ex2h2(fmaf(s[8*ks+4],ssc,-dlo),fmaf(s[8*ks+5],ssc,-dlo));const uint32_t a3=ex2h2(fmaf(s[8*ks+6],ssc,-dhi),fmaf(s[8*ks+7],ssc,-dhi));const int mi=lane>>3;const int key=16*ks+(mi&1)*8+(lane&7);
#pragma unroll
for(int dp=0;dp<4;++dp){uint32_t b0a,b1a,b0b,b1b;ldsm_x4_t(v16b+key*128+(((2*dp+(mi>>1))^(key&7))<<4),b0a,b1a,b0b,b1b);mma_f16(o[0][2*dp],a0,a1,a2,a3,b0a,b1a);mma_f16(o[0][2*dp+1],a0,a1,a2,a3,b0b,b1b);}mma_f16(lacc,a0,a1,a2,a3,ONES,ONES);}}PROF_MARK(5);
#endif
PROF_TILE;if(i==0)DBG(13);if constexpr(F2){i_cur=S.nxt[wgi][(cnt2+1)&1];++cnt2;}if constexpr(ADDR){if(++st_c==STAGES){st_c=0;ph_c^=1u;}vtb_c=reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c)^vtb_x);vdesc_c^=vdesc_x;}}PROF_DUMP;pdl_launch_dependents();if constexpr((OKC_PVW&&!OKC_PROF)||PV8){wgmma_wait<0>();if constexpr(PV8){
#pragma unroll
for(int e=0;e<8;++e)asm volatile("":"+r"(pa[e>>2][e&3]));}{float*od=&o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);}}m_r[0]=first?-INFINITY:cr[0];m_r[1]=first?-INFINITY:cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
l_r[1]=0.25f*lacc[2];if constexpr(F2){
    csync<WS, NT>();    // every tile of the segment is consumed: the K stages are free scratch
float*xs=reinterpret_cast<float*>(S.k)+(hk*128+(tid&127))*37;if(sid==1){xs[0]=m_r[0];xs[1]=m_r[1];xs[2]=l_r[0];xs[3]=l_r[1];
#pragma unroll
for(int t=0;t<8;++t)
#pragma unroll
for(int e=0;e<4;++e)xs[4+4*t+e]=o[0][t][e];}csync<WS,NT>();if(sid==0){
#pragma unroll
for(int r=0;r<2;++r){const float m1=xs[r],mm=fmaxf(m_r[r],m1);const float f0=(m_r[r]==-INFINITY)?0.f:ex2(m_r[r]-mm);const float f1=(m1==-INFINITY)?0.f:ex2(m1-mm);m_r[r]=mm;l_r[r]=l_r[r]*f0+xs[2+r]*f1;
#pragma unroll
for(int t=0;t<8;++t){o[0][t][2*r]=o[0][t][2*r]*f0+xs[4+4*t+2*r]*f1;o[0][t][2*r+1]=o[0][t][2*r+1]*f0+xs[4+4*t+2*r+1]*f1;}}}}
#else
uint8_t*K16=S.kvq;uint8_t*V16=S.kvq+2*64*128;const uint32_t k16_base=smem_u32(K16)+hk*8192,v16_base=smem_u32(V16)+hk*8192;uint32_t qa[4][4];{const uint32_t qs=smem_u32((hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES);const int mi=lane>>3,rr=lane&7;
#pragma unroll
for(int ks=0;ks<4;++ks){const int row=16*wsub+(mi&1)*8+rr;ldsm_x4(qs+row*128+(2*ks+(mi>>1))*16,qa[ks][0],qa[ks][1],qa[ks][2],qa[ks][3]);}}
__syncthreads();
float cr[2]={0.f,0.f};float lacc[4]={0.f,0.f,0.f,0.f};bool first=true;const uint32_t ONES=0x3C003C00u;const int ckey=tid>>2,cq=tid&3;for(int i=0;i<ntiles;++i){cp_wait<STAGES-2>();
__syncthreads();
if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);issue_idx(i+2*STAGES-2);cp_commit();{const uint8_t*K=S.k+(i%STAGES)*STAGE_BYTES;const uint8_t*V=S.v+(i%STAGES)*STAGE_BYTES;
#pragma unroll
for(int u=0;u<2;++u){const int c=2*cq+u;const int hd=c>>2,fc=(c&3)*2;const int src=ckey*ROWB+((c^(ckey&7))<<4);const int dst0=hd*8192+ckey*128+((fc^(ckey&7))<<4);const int dst1=hd*8192+ckey*128+(((fc+1)^(ckey&7))<<4);const uint4 kb=lds128(K+src);const uint4 vb=lds128(V+src);*reinterpret_cast<uint4*>(K16+dst0)=make_uint4(cvt2(kb.x),cvt2(kb.x>>16),cvt2(kb.y),cvt2(kb.y>>16));*reinterpret_cast<uint4*>(K16+dst1)=make_uint4(cvt2(kb.z),cvt2(kb.z>>16),cvt2(kb.w),cvt2(kb.w>>16));*reinterpret_cast<uint4*>(V16+dst0)=make_uint4(cvt2(vb.x),cvt2(vb.x>>16),cvt2(vb.y),cvt2(vb.y>>16));*reinterpret_cast<uint4*>(V16+dst1)=make_uint4(cvt2(vb.z),cvt2(vb.z>>16),cvt2(vb.w),cvt2(vb.w>>16));}}
__syncthreads();
const int t0=start+i*TILE;const bool interior=(t0>=lo_all)&&(t0+TILE-1<=hi_all);
#pragma unroll 1
for(int kh=0;kh<2;++kh){float s[4][4];const float ilo=first?0.f:-cr[0],ihi=first?0.f:-cr[1];
#pragma unroll
for(int nn=0;nn<4;++nn){const int nt=4*kh+nn;s[nn][0]=ilo;s[nn][1]=ilo;s[nn][2]=ihi;s[nn][3]=ihi;const int key=8*nt+(lane&7);
#pragma unroll
for(int h2=0;h2<2;++h2){uint32_t b0a,b1a,b0b,b1b;ldsm_x4(k16_base+key*128+(((4*h2+(lane>>3))^(key&7))<<4),b0a,b1a,b0b,b1b);mma_f16(s[nn],qa[2*h2][0],qa[2*h2][1],qa[2*h2][2],qa[2*h2][3],b0a,b1a);mma_f16(s[nn],qa[2*h2+1][0],qa[2*h2+1][1],qa[2*h2+1][2],qa[2*h2+1][3],b0b,b1b);}}if(!interior){
#pragma unroll
for(int hf=0;hf<2;++hf){const int pj=seq+2*wsub+hf;const int vlo=p.window?max(start,pj-p.window+1):start;const int vhi=min(end-1,pj);
#pragma unroll
for(int nn=0;nn<4;++nn)
#pragma unroll
for(int e=0;e<2;++e){const int pos=t0+32*kh+8*nn+2*tig+e;if(pos<vlo||pos>vhi)s[nn][2*hf+e]=-INFINITY;}}}float mlo=-INFINITY,mhi=-INFINITY;
#pragma unroll
for(int nn=0;nn<4;++nn){mlo=fmaxf(mlo,fmaxf(s[nn][0],s[nn][1]));mhi=fmaxf(mhi,fmaxf(s[nn][2],s[nn][3]));}mlo=quad_max(mlo);mhi=quad_max(mhi);if(first){
      // offsets from the first half-tile's row maxima (raw scores): every later score is relative to them
const float nlo=(mlo==-INFINITY)?0.f:mlo,nhi=(mhi==-INFINITY)?0.f:mhi;cr[0]=nlo;cr[1]=nhi;
#pragma unroll
for(int nn=0;nn<4;++nn){s[nn][0]-=nlo;s[nn][1]-=nlo;s[nn][2]-=nhi;s[nn][3]-=nhi;}first=false;}else if(__any_sync(0xffffffffu,mlo>8.f||mhi>8.f)){const float dlo=fmaxf(mlo,0.f),dhi=fmaxf(mhi,0.f);const float alo=ex2(-dlo),ahi=ex2(-dhi);cr[0]+=dlo;cr[1]+=dhi;
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;
#pragma unroll
for(int nn=0;nn<4;++nn){s[nn][0]-=dlo;s[nn][1]-=dlo;s[nn][2]-=dhi;s[nn][3]-=dhi;}}
#pragma unroll
for(int kk=0;kk<2;++kk){const int ks=2*kh+kk;const uint32_t a0=pack_h2(ex2(s[2*kk][0]),ex2(s[2*kk][1]));const uint32_t a1=pack_h2(ex2(s[2*kk][2]),ex2(s[2*kk][3]));const uint32_t a2=pack_h2(ex2(s[2*kk+1][0]),ex2(s[2*kk+1][1]));const uint32_t a3=pack_h2(ex2(s[2*kk+1][2]),ex2(s[2*kk+1][3]));const int mi=lane>>3;const int key=16*ks+(mi&1)*8+(lane&7);
#pragma unroll
for(int dp=0;dp<4;++dp){uint32_t b0a,b1a,b0b,b1b;ldsm_x4_t(v16_base+key*128+(((2*dp+(mi>>1))^(key&7))<<4),b0a,b1a,b0b,b1b);mma_f16(o[0][2*dp],a0,a1,a2,a3,b0a,b1a);mma_f16(o[0][2*dp+1],a0,a1,a2,a3,b0b,b1b);}mma_f16(lacc,a0,a1,a2,a3,ONES,ONES);}}}m_r[0]=first?-INFINITY:cr[0];m_r[1]=first?-INFINITY:cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
l_r[1]=0.25f*lacc[2];
#endif
}DBG(3);bool do_red=true;if constexpr(Cfg<L,FLAT>::F2)do_red=(warp>>3)==0;if(L==1&&!CONT&&!(OKC_NOXCH1&&!M_CL)){cp_wait<0>();csync<WS,NT>();float*xs=reinterpret_cast<float*>(S.k)+((warp&1)*32+lane)*18;if(wsub==1){xs[0]=m_r[0];xs[1]=l_r[0];
#pragma unroll
for(int t=0;t<8;++t){xs[2+2*t]=o[0][t][0];xs[3+2*t]=o[0][t][1];}}csync<WS,NT>();if(wsub==0){const float m1=xs[0],l1=xs[1];const float mm=fmaxf(m_r[0],m1);const float f0=(m_r[0]==-INFINITY)?0.f:ex2(m_r[0]-mm);const float f1=(m1==-INFINITY)?0.f:ex2(m1-mm);m_r[0]=mm;l_r[0]=l_r[0]*f0+l1*f1;
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]=o[0][t][0]*f0+xs[2+2*t]*f1;o[0][t][1]=o[0][t][1]*f0+xs[3+2*t]*f1;}
    } else {
do_red=false;}}if(M_CL){cp_wait<0>();csync<WS,NT>();float*PB=reinterpret_cast<float*>(S.k);float*PL=PB+L*16*64;
#pragma unroll 1
for(int ph=0;ph<(Cfg<L,FLAT>::S2?2:1);++ph){if(ph==1)csync<WS,NT>();const bool mine=!Cfg<L,FLAT>::S2||(warp>>3)==ph;
#pragma unroll
for(int r=0;r<NROW;++r){const int mt=r>>1,hf=r&1;const int j=(L==1)?0:2*(wsub+mt)+hf;const int row=j*16+hk*8+g;const float lsum=quad_sum(l_r[r]);if(do_red&&mine){const float f=(m_r[r]==-INFINITY)?0.f:ex2(fminf(m_r[r],126.f));if constexpr(L==1){
#pragma unroll
for(int c=0;c<2;++c)
#pragma unroll
for(int t4=0;t4<8;t4+=4)*reinterpret_cast<float4*>(&PB[row*64+16*tig+8*c+t4])=make_float4(o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);
} else {
#pragma unroll
for(int t=0;t<8;++t){float2*d2=reinterpret_cast<float2*>(&PB[row*64+8*t+2*tig]);const float2 pv=ph?*d2:make_float2(0.f,0.f);*d2=make_float2(pv.x+o[mt][t][2*hf]*f,pv.y+o[mt][t][2*hf+1]*f);}}if(tig==0)PL[row]=(ph?PL[row]:0.f)+lsum*f;}}}csync<WS,NT>();cluster_finish<L>(p,S,b,pair,n_keys,chunk);return true;}
#if OKC_SWBULK&&OKC_SM90
if constexpr(L==1&&!FLAT){
    // (sw) after the key-half exchange (smem in S.k), warps 0..1 hold the CTA's 16 rows: stage them in S.v (free: every
float*sb=reinterpret_cast<float*>(S.v);if(do_red){const int hh=hk*8+g;const float lsum=quad_sum(l_r[0]);const float f=(m_r[0]==-INFINITY)?0.f:ex2(fminf(m_r[0],126.f));
#pragma unroll
for(int c=0;c<2;++c)
#pragma unroll
for(int t4=0;t4<8;t4+=4)*reinterpret_cast<float4*>(sb+hh*64+16*tig+8*c+t4)=make_float4(o[0][t4][c]*f,o[0][t4+1][c]*f,o[0][t4+2][c]*f,o[0][t4+3][c]*f);if(tig==0)sb[16*64+hh]=lsum*f;asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}csync<WS,NT>();
    if (tid == 0) {
sw_bulk_add(p.ws_acc+(ix_t)(bp*p.nc+copy)*16*64,sb,16*64*4);sw_bulk_add(p.ws_l+(bp*p.nc+copy)*16,sb+16*64,16*4);sw_bulk_done();}}else
#endif
if(do_red){
#pragma unroll
for(int r=0;r<NROW;++r){const int mt=r>>1,hf=r&1;const int j=(L==1)?0:2*(wsub+mt)+hf;const int hh=hk*8+g;const float lsum=quad_sum(l_r[r]);const float f=(m_r[r]==-INFINITY)?0.f:ex2(fminf(m_r[r],126.f));float*acc=p.ws_acc+((ix_t)((bp*p.nc+copy)*L+j)*16+hh)*64;if constexpr(L==1){
#pragma unroll
for(int c=0;c<2;++c)
#pragma unroll
for(int t4=0;t4<8;t4+=4)red_v4(acc+16*tig+8*c+t4,o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);}else if constexpr(OKC_RED4){const bool odd=tig&1;
#pragma unroll
for(int t=0;t<8;t+=2){const float a0=o[mt][t][2*hf]*f,a1=o[mt][t][2*hf+1]*f;const float b0=o[mt][t+1][2*hf]*f,b1=o[mt][t+1][2*hf+1]*f;const float s0=odd?a0:b0,s1=odd?a1:b1;const float r0=__shfl_xor_sync(0xffffffffu,s0,1),r1=__shfl_xor_sync(0xffffffffu,s1,1);red_v4(acc+8*(t+(odd?1:0))+4*(tig>>1),odd?r0:a0,odd?r1:a1,odd?b0:r0,odd?b1:r1);}
    } else {
#pragma unroll
for(int t=0;t<8;++t)red_v2(acc+8*t+2*tig,o[mt][t][2*hf]*f,o[mt][t][2*hf+1]*f);}if(tig==0)red_f32(p.ws_l+((bp*p.nc+copy)*L+j)*16+hh,lsum*f);}}if(OKC_MRGDBG)DBG(7);
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
if(p.l1&1){if constexpr(CONT)csync<WS,NT>();else __syncthreads();return true;}constexpr bool MRG2=OKC_MERGE2;const bool mode1=!((FLAT&&(L==8||OKC_FLATCOOP1C))&&M_COOP)&&!(!FLAT&&M_COOP);if(!((MRG2&&mode1)||(OKC_MERGE3&&!mode1)))gpu_fence();csync<WS,NT>();
  if (OKC_MRGDBG) DBG(6);   // (debug: every thread's reds performed)
if((FLAT&&(L==8||OKC_FLATCOOP1C))&&M_COOP){
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
DBG(4);}else if(!FLAT&&M_COOP){
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
const int split_idx=(int)blockIdx.x;int nact=(OKC_UNEV&&(MODE&3)==3&&p.unev>0&&((n_keys+63)>>6)>=2*p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
int R=fdiv_i(L*16+nact-1,nact);if(OKC_PINDIV)asm volatile("":"+r"(nact),"+r"(R));if(tid==0&&(OKC_SENSE||OKC_SENSE2)){
      // OKC_SENSE2: the flag was read in the prologue (it can only flip after every split has arrived)
int*flag=p.ws_cnt+24576+bp;int sense;if(OKC_SENSE2)sense=S.sense;else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(sense):"l"(flag):"memory");const int mine=end-start;
      int old;   // acq_rel: the last arrival synchronizes with every earlier one, then releases the flag
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(p.ws_cnt+bp),"r"(mine):"memory");if(old+mine==n_keys){p.ws_cnt[bp]=0;asm volatile("st.release.gpu.global.s32 [%0], %1;\n"::"l"(flag),"r"(sense^1):"memory");
      } else {
int v;SPIN_T0;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(flag):"memory");if(v!=sense)break;SPIN_CHECK;__nanosleep(64);}}}else if(tid==0&&OKC_PARITY){const int ep=S.sense;int*c=p.ws_cnt+((ep&1)?12288:8192)+bp;const int mine=end-start;int old;if constexpr(OKC_MERGE3)asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(c),"r"(mine):"memory");else old=atomicAdd(c,mine);if(old+mine==n_keys){p.ws_cnt[((ep&1)?8192:12288)+bp]=0;p.ws_cnt[24576+bp]=ep+1;
      } else {
int v;SPIN_T0;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(c):"memory");if(v>=n_keys)break;SPIN_CHECK;__nanosleep(64);}}}else if(tid==0){atomicAdd(p.ws_cnt+bp,end-start);int v;SPIN_T0;for(int spin=0;;++spin){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(p.ws_cnt+bp):"memory");if(v>=n_keys)break;SPIN_CHECK;if(OKC_SPINDBG&&spin>(1<<20)){printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n",blockIdx.x,blockIdx.y,blockIdx.z,bp,v,n_keys,start,end);break;}__nanosleep(64);}}csync<WS,NT>();DBG(4);const int r_lo=split_idx*R,r_hi=min(L*16,r_lo+R);const int part=tid&7;for(int rbase=r_lo;rbase<r_hi;rbase+=NT/8){const int rr=rbase+(tid>>3);const bool act=rr<r_hi;const int j=act?rr>>4:0,hh=act?rr&15:0;const uint4 graw=act?*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8):make_uint4(0,0,0,0);float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};float lsum=0.f;sum_copies<L>(p,bp,j,hh,part,act,y,lsum);const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e){y[e]=pr8(y[e]*inv);ss+=y[e]*y[e];}ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);
 __nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}if(act)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}if(!OKC_SENSE&&!OKC_SENSE2&&!OKC_PARITY){csync<WS,NT>();
      if (tid == 0) {   // the last CTA out resets both counters (every CTA has left the wait by then)
const int old=atomicAdd(p.ws_cnt+16384+bp,1);if(old+1==nact){p.ws_cnt[bp]=0;p.ws_cnt[16384+bp]=0;}}}DBG(5);
  } else {
  if (tid == 0) {
const int mine=end-start;int old;if constexpr(MRG2)asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n":"=r"(old):"l"(p.ws_cnt+bp),"r"(mine):"memory");else old=atomicAdd(p.ws_cnt+bp,mine);S.flag=(old+mine==n_keys);}csync<WS,NT>();DBG(4);if(S.flag){if constexpr(!MRG2)gpu_fence();DBG(14);if(p.nc==1){fin_nc1<L,NT>(p,b,pair,bp,vscale,0);}else{const int part=tid&7;for(int rr=tid>>3;rr<L*16;rr+=NT/8){const int j=rr>>4,hh=rr&15;float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};float lsum=0.f;const uint4 graw=*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);sum_copies<L>(p,bp,j,hh,part,true,y,lsum);const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e){y[e]=pr8(y[e]*inv);ss+=y[e]*y[e];}ss=oct_sum(ss);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);
 __nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}}if(tid==0)p.ws_cnt[bp]=0;DBG(5);if(p.dbg&&tid==0)p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+6]=1;}}if constexpr(CONT)csync<WS,NT>();else __syncthreads();}return true;}
// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
template<int L,bool WS,int NT>__device__ __forceinline__ void flat_finalize(const Params&p,const int*sense_s){const int tid=threadIdx.x;pdl_wait();const int G=gridDim.x*gridDim.y*gridDim.z;const int c=blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z);int*cnt=p.ws_cnt+30000;if constexpr(!OKC_MERGE3)gpu_fence();csync<WS,NT>();constexpr bool PAR=OKC_PARITY;if(tid==0&&PAR){cp_wait<0>();const int ep=*reinterpret_cast<const volatile int*>(sense_s);int*ac=p.ws_cnt+30020+(ep&1);int old;if constexpr(OKC_MERGE3)asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n":"=r"(old):"l"(ac):"memory");else old=atomicAdd(ac,1);if(old+1==G){p.ws_cnt[30020+((ep&1)^1)]=0;p.ws_cnt[30022]=ep+1;
      if (OKC_W0ENABLE) {   // the per-SM rank registration (read by every CTA at kernel start, before arriving here)
cnt[2]=0;cnt[3]=0;for(int k=0;k<8;++k)p.ws_cnt[30030+k]=0;for(int i=0;i<G/2&&i<1700;++i)p.ws_cnt[31000+i]=0;}
    } else {
int v;SPIN_T0;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(ac):"memory");if(v>=G)break;SPIN_CHECK;__nanosleep(64);}}}else if(tid==0&&OKC_SENSE){int sense;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(sense):"l"(cnt+8):"memory");int old;asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n":"=r"(old):"l"(cnt):"memory");if(old+1==G){cnt[0]=0;asm volatile("st.release.gpu.global.s32 [%0], %1;\n"::"l"(cnt+8),"r"(sense^1):"memory");
    } else {
int v;SPIN_T0;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(cnt+8):"memory");if(v!=sense)break;SPIN_CHECK;__nanosleep(64);}}}else if(tid==0){atomicAdd(cnt,1);int v;SPIN_T0;for(;;){
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
if(v>=G)break;SPIN_CHECK;__nanosleep(64);}}csync<WS,NT>();const int pairs=p.Hkv>>1;const int rows=p.B*pairs*L*16;const int R=fdiv_i(rows+G-1,G);const int r_lo=c*R,r_hi=min(rows,r_lo+R);const float vscale=__ldg(p.v_scale);const int part=tid&7;for(int rbase=r_lo;rbase<r_hi;rbase+=NT/8){const int r=rbase+(tid>>3);const bool act=r<r_hi;const int bp=act?r/(L*16):0,rr=act?r%(L*16):0;const int j=rr>>4,hh=rr&15;const int b=(pairs==1)?bp:fdiv_i(bp,pairs),pair=bp-b*pairs;const uint4 graw=act?*reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8):make_uint4(0,0,0,0);float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};float lsum=0.f;sum_copies<L>(p,bp,j,hh,part,act,y,lsum);const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e){y[e]=pr8(y[e]*inv);ss+=y[e]*y[e];}ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);uint4 ov;uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){const float2 gt=__bfloat1622float2(g2[e]);const float s0=sigm(gt.x),s1=sigm(gt.y);
 __nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}if(act)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;}if(!OKC_SENSE&&!PAR){csync<WS,NT>();
    if (tid == 0) {
const int old=atomicAdd(cnt+1,1);if(old+1==G){cnt[0]=0;cnt[1]=0;cnt[2]=0;cnt[3]=0;for(int i=0;i<G/2&&i<1700;++i)p.ws_cnt[31000+i]=0;}}}}template<int L,bool FLAT,int MODE=0>__global__ void __launch_bounds__(Cfg<L,FLAT>::NTX,Cfg<L,FLAT>::MINB)attn_kernel(const __grid_constant__ Params p){constexpr int NT=Cfg<L,FLAT>::NT;constexpr int STAGES=Cfg<L,FLAT>::STAGES;constexpr int IDX_SLOTS=2*STAGES;extern __shared__ __align__(1024)uint8_t smem_raw[];Smem<L,FLAT>&S=*reinterpret_cast<Smem<L,FLAT>*>(smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u));const int pair=blockIdx.z;DBG(0);if(p.l1&2)pdl_launch_dependents();if(!FLAT){
    // grid (n_splits, B): request b, split s of its window / context
const int split=blockIdx.x,b=blockIdx.y;
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
 const int seq_ld=__ldg(p.seq_lens +b);constexpr bool SPEC=(MODE&8)!=0;int seq=SPEC?p.max_pages-L:seq_ld;for(;;){const int lo=p.window?max(0,seq+1-p.window):0;const int n_keys=seq+L-lo;int chunk=fdiv_i(n_keys+p.n_splits -1,p.n_splits);chunk=(chunk+15)&~15;if((MODE&3)==0?p.cs<=1:(MODE&3)!=2){const int ntl=((n_keys+63)>>6)+p.n_splits -1;
      // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
if constexpr(OKC_MAGICDIV)chunk=(p.ns_magic?(int)__umulhi((unsigned)ntl,p.ns_magic):ntl)<<6;else chunk=fdiv_i(ntl,p.n_splits)<<6;}int start=lo+split*chunk;int end=min(seq+L,start+chunk);
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
const int unev_tiles=(n_keys+63)>>6;const bool unev=OKC_UNEV&&(MODE&3)==3&&p.unev>0&&unev_tiles>=2*p.n_splits;if(unev){const int H=p.unev;const long long wn=(long long)p.w0*min(p.n_splits,H)+1024LL*max(0,p.n_splits -H);const long long w_s=(long long)p.w0*min(split,H)+1024LL*max(0,split-H);const long long w_e=(long long)p.w0*min(split+1,H)+1024LL*max(0,split+1-H);start=lo+(int)(unev_tiles*w_s/wn)*64;end=min(seq+L,lo+(int)(unev_tiles*w_e/wn)*64);}if(start>=end){if(SPEC&&seq!=seq_ld){seq=seq_ld;continue;}if((MODE&3)==0?p.cs>1:(MODE&3)==2){pdl_wait();cluster_stage_gate<L>(p,S,b,pair);if(threadIdx.x==0)cp_async4(smem_u32(&S.scl[1]),p.v_scale);cp_commit();float*PB=reinterpret_cast<float*>(S.k);float*PL=PB+L*16*64;for(int e=threadIdx.x;e<L*16*64;e+=NT)PB[e]=0.f;for(int e=threadIdx.x;e<L*16;e+=NT)PL[e]=0.f;cp_wait<0>();
        __syncthreads();
cluster_finish<L>(p,S,b,pair,n_keys,chunk);}
      return;
}if(segment<L,FLAT,0,MODE>(p,S,b,pair,split==0,start,end,seq,n_keys,split-fdiv_i(split,p.nc)*p.nc,chunk,0,SPEC?seq_ld:seq))
      return;
seq=seq_ld;}}if constexpr(FLAT&&(L==8||OKC_FLATCOOP1C)&&OKC_PARITY){if(p.coop&&threadIdx.x==0){cp_async4(smem_u32(&S.sense),p.ws_cnt+30022);cp_commit();}}const bool w0on=OKC_W0ENABLE&&p.coop&&p.resident&&p.w0!=1024&&gridDim.y*gridDim.z==1&&(gridDim.x&1)==0;const bool w0g=OKC_W0L1&&OKC_W0ENABLE&&!p.coop&&p.resident&&p.w0!=1024;int w0g_rank=2,w0g_par=0,w0g_gen=0;unsigned w0_smid=0;int w0_rank=0;if(OKC_W0EARLY&&w0on&&threadIdx.x==32){asm volatile("mov.u32 %0, %%smid;":"=r"(w0_smid));const int Gx=gridDim.x;w0_rank=((int)w0_smid<Gx/2)?atomicAdd(p.ws_cnt+31000+w0_smid,1):2;if(w0_rank>=2||OKC_W0FORCEBAD)atomicExch(p.ws_cnt+30003,1);if(OKC_W0BID&&w0_rank<2)p.ws_cnt[31200+2*w0_smid+w0_rank]=(int)blockIdx.x+1;gpu_fence();atomicAdd(p.ws_cnt+(OKC_W0SPREAD?30030+(blockIdx.x&7):30002),1);}if(w0g&&threadIdx.x==32){unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));const int Gx=gridDim.x;const unsigned og=(unsigned)atomicAdd(p.ws_cnt+32000,1);w0g_gen=(int)(og/(unsigned)Gx);w0g_par=w0g_gen&1;if(og%(unsigned)Gx==(unsigned)Gx-1){for(int i=0;i<Gx/2;++i)p.ws_cnt[32010+(w0g_par^1)*136+i]=0;p.ws_cnt[32002+(w0g_par^1)]=0;}w0g_rank=((int)smid<Gx/2)?atomicAdd(p.ws_cnt+32010+w0g_par*136+smid,1):2;if(w0g_rank>=2||OKC_W0FORCEBAD)atomicExch(p.ws_cnt+32002+w0g_par,1);if(w0g_rank<2)p.ws_cnt[32300+2*smid+w0g_rank]=(int)blockIdx.x+1;
    __threadfence();
atomicAdd(p.ws_cnt+32001,1);w0g_rank=(w0g_rank&3)|((int)smid<<2);}constexpr bool fpart=OKC_FPART&&L==1&&!OKC_W0ENABLE&&!OKC_W0L1&&OKC_WSPLIT==500&&!OKC_BALPART&&!OKC_SWAPHALF&&!OKC_DYN;if constexpr(OKC_EARLYBAR&&L==1&&Cfg<L,FLAT>::WS&&!OKC_CONT&&!OKC_PTR){if(threadIdx.x==32){for(int st=0;st<Cfg<L,FLAT>::STAGES;++st){mbar_init_n(&S.full[st],Cfg<L,FLAT>::NP);mbar_init_n(&S.empty[st],Cfg<L,FLAT>::F2?8:(OKC_XP_ARRALL?Cfg<L,FLAT>::NT:Cfg<L,FLAT>::NT/32));}mbar_fence_init();}}if(threadIdx.x<32){int run=0;int incl_l=0,n_l=0,seq_l=0;for(int b0=0;b0<p.B;b0+=32){const int b=b0+(int)threadIdx.x;int n=0;if(b<p.B){const int seq=__ldg(p.seq_lens +b);const int lo=p.window?max(0,seq+1-p.window):0;n=seq+L-lo;seq_l=seq;}int incl=n;
#pragma unroll
for(int o=1;o<32;o<<=1){const int t=__shfl_up_sync(0xffffffffu,incl,o);if((int)threadIdx.x>=o)incl+=t;}if(b<p.B)S.cum[b+1]=run+incl;run+=__shfl_sync(0xffffffffu,incl,31);incl_l=incl;n_l=n;}if(threadIdx.x==0)S.cum[0]=0;if(fpart&&p.B>32){
      __syncwarp();
if(threadIdx.x==0){constexpr int SEGKF=(L==8)?OKC_SEGK8:OKC_SEGK1;const int64_t Tg=(int64_t)S.cum[p.B]+(SEGKF>0?(int64_t)(p.B-1)*SEGKF:0);int csg=(int)((int64_t)blockIdx.x*Tg/gridDim.x),ceg=(int)((int64_t)(blockIdx.x+1)*Tg/gridDim.x);if(SEGKF>0){auto vmapg=[&](int v)->int{int lo_b=0,hi_b=p.B-1;while(lo_b<hi_b){const int mid=(lo_b+hi_b+1)>>1;if(S.cum[mid]+mid*SEGKF<=v)lo_b=mid;else hi_b=mid-1;}return min(v-lo_b*SEGKF,S.cum[lo_b+1]);};csg=vmapg(csg);ceg=vmapg(ceg);}int b=0,n=0;while(S.cum[b+1]<=csg)++b;for(;b<p.B&&S.cum[b]<ceg&&n<MAXSEG;++b){S.seg[n][0]=b;S.seg[n][1]=max(csg,S.cum[b])-S.cum[b];S.seg[n][2]=min(ceg,S.cum[b+1])-S.cum[b];++n;}S.nseg=n;S.fcs=csg;S.fce=ceg;}}else if(fpart){const unsigned FULL=0xffffffffu;const int lane_f=(int)threadIdx.x;constexpr int SEGKF=(L==8)?OKC_SEGK8:OKC_SEGK1;const int excl=incl_l-n_l;const int64_t Tf=(int64_t)__shfl_sync(FULL,incl_l,31)+(SEGKF>0?(int64_t)(p.B-1)*SEGKF:0);const int cf=blockIdx.x,Gf=gridDim.x;int csf=(int)((int64_t)cf*Tf/Gf),cef=(int)((int64_t)(cf+1)*Tf/Gf);if(SEGKF>0){const int vstart=excl+lane_f*SEGKF;const unsigned ms=__ballot_sync(FULL,lane_f<p.B&&vstart<=csf);const unsigned me=__ballot_sync(FULL,lane_f<p.B&&vstart<=cef);const int bs=31-__clz(ms),be=31-__clz(me);const int is=__shfl_sync(FULL,incl_l,bs),ie=__shfl_sync(FULL,incl_l,be);csf=min(csf-bs*SEGKF,is);cef=min(cef-be*SEGKF,ie);}const bool in=lane_f<p.B&&incl_l>csf&&excl<cef;const unsigned mi=__ballot_sync(FULL,in);const int rank=__popc(mi&((1u<<lane_f)-1u));if(in&&rank<MAXSEG){S.seg[rank][0]=lane_f;S.seg[rank][1]=max(csf,excl)-excl;S.seg[rank][2]=min(cef,incl_l)-excl;}if(lane_f==0){S.nseg=min(__popc(mi),MAXSEG);S.fcs=csf;S.fce=cef;}if(OKC_PTPF&&mi!=0u&&csf<cef){const int b0=__ffs(mi)-1;const int seqb=__shfl_sync(FULL,seq_l,b0),exb=__shfl_sync(FULL,excl,b0),inb=__shfl_sync(FULL,incl_l,b0);const int lob=p.window?max(0,seqb+1-p.window):0;const int s0=max(csf,exb)-exb+lob,s1=min(cef,inb)-exb+lob;const int cend=min(min(s1,seqb),s0+Cfg<L,FLAT>::STAGES*TILE);if(cend>s0){const long long e0=(long long)b0*p.max_pages+(s0>>p.lp);const long long e1=(long long)b0*p.max_pages+((cend-1)>>p.lp);const long long l0=e0>>5,l1=e1>>5;if(l0+lane_f<=l1)asm volatile("prefetch.global.L2 [%0];"::"l"(p.page_table +((l0+lane_f)<<5)));}}}}
  __syncthreads();
if(threadIdx.x==0)FPRO_STAMP(40);const int64_t T0=S.cum[p.B];
  // OKC_SEGK: every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
constexpr int SEGK=(L==8)?OKC_SEGK8:OKC_SEGK1;const int64_t T=T0+(SEGK>0?(int64_t)(p.B-1)*SEGK:0);const int c=blockIdx.x,G=gridDim.x;const int cpart=(OKC_SWAPHALF&&(G&1)==0)?(c+(G>>1))%G:c;int cs,ce;if constexpr(fpart){cs=S.fcs;ce=S.fce;
  } else {
cs=(int)((int64_t)cpart*T/G);ce=(int)((int64_t)(cpart+1)*T/G);}if(OKC_WSPLIT!=500&&(G&1)==0&&gridDim.y*gridDim.z==1){const int64_t Th=T*OKC_WSPLIT/1000,H=G>>1;if(c<H){cs=(int)((int64_t)c*Th/H);ce=(int)((int64_t)(c+1)*Th/H);}else{cs=(int)(Th+(int64_t)(c-H)*(T-Th)/H);ce=(int)(Th+(int64_t)(c+1-H)*(T-Th)/H);}}int vc=c;if(w0on){if(threadIdx.x==(OKC_W0EARLY?32:0)){unsigned smid=w0_smid;int*reg=p.ws_cnt+31000;int*arrive=p.ws_cnt+30002;int*bad=p.ws_cnt+30003;int rank=w0_rank;if(!OKC_W0EARLY){asm volatile("mov.u32 %0, %%smid;":"=r"(smid));rank=((int)smid<G/2)?atomicAdd(reg+smid,1):2;if(rank>=2||OKC_W0FORCEBAD)atomicExch(bad,1);if(OKC_W0BID&&rank<2)p.ws_cnt[31200+2*smid+rank]=c+1;gpu_fence();atomicAdd(OKC_W0SPREAD?p.ws_cnt+30030+(c&7):arrive,1);}int v;SPIN_T0;
      if (OKC_W0SPREAD) {   // every CTA registered: counter k holds the CTAs c with c % 8 == k
for(int k=0;k<8;++k){const int need=(G-k+7)>>3;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(p.ws_cnt+30030+k):"memory");if(v>=need)break;SPIN_CHECK;}}
      } else {
for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(arrive):"memory");if(v>=G)break;SPIN_CHECK;}}asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(bad):"memory");if(OKC_W0BID&&!v){int other;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(other):"l"(p.ws_cnt+31200+2*smid+(rank^1)):"memory");rank=(other>0&&other-1<c)?1:0;}S.vidx=v?-1:(int)(smid*2+rank);}
    __syncthreads();
if(S.vidx>=0){vc=S.vidx;const int64_t sp=vc>>1,r=vc&1;cs=(int)(T*(2048*sp+r*p.w0)/(1024LL*G));ce=(int)(T*(2048*sp+(r?2048:p.w0))/(1024LL*G));}}if(w0g){if(threadIdx.x==32){const unsigned smid=(unsigned)w0g_rank>>2;int rank=w0g_rank&3;int v;const unsigned need=((unsigned)w0g_gen+1u)*(unsigned)G;SPIN_T0;for(;;){asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(p.ws_cnt+32001):"memory");if((int)((unsigned)v-need)>=0)break;SPIN_CHECK;}asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(v):"l"(p.ws_cnt+32002+w0g_par):"memory");if(!v){int other;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n":"=r"(other):"l"(p.ws_cnt+32300+2*smid+(rank^1)):"memory");rank=(other>0&&other-1<c)?1:0;}S.vidx=v?-1:(int)(smid*2+rank);}
    __syncthreads();
if(S.vidx>=0){vc=S.vidx;const int64_t sp=vc>>1,r=vc&1;cs=(int)(T*(2048*sp+r*p.w0)/(1024LL*G));ce=(int)(T*(2048*sp+(r?2048:p.w0))/(1024LL*G));}}
  if (SEGK > 0 && !fpart) {   // virtual -> real key positions
auto vmap=[&](int v)->int{int lo_b=0,hi_b=p.B-1;while(lo_b<hi_b){const int mid=(lo_b+hi_b+1)>>1;if(S.cum[mid]+mid*SEGK<=v)lo_b=mid;else hi_b=mid-1;}return min(v-lo_b*SEGK,S.cum[lo_b+1]);};cs=vmap(cs);ce=vmap(ce);}if(!(OKC_DYN&&Cfg<L,FLAT>::WS)&&cs>=ce){if constexpr(L==8||OKC_FLATCOOP1C){if(p.coop){if constexpr(Cfg<L,FLAT>::WS){if(threadIdx.x<Cfg<L,FLAT>::NT)flat_finalize<L,true,Cfg<L,FLAT>::NT>(p,&S.sense);
        } else {
flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);}}}
    return;
}if constexpr(Cfg<L,FLAT>::WS&&OKC_TMAPG&&OKC_PGCONT&&(L==1||OKC_TMAPG8)){if(threadIdx.x==Cfg<L,FLAT>::NT){for(int st=0;st<4;++st)mbar_init_n(&S.pbar[st],1);S.pgc=0;mbar_fence_init();}
    __syncthreads();
}if constexpr(Cfg<L,FLAT>::WS&&OKC_CONT){if(threadIdx.x==0){for(int st=0;st<Cfg<L,FLAT>::STAGES;++st){mbar_init_n(&S.full[st],Cfg<L,FLAT>::NP);mbar_init_n(&S.empty[st],OKC_XP_ARRALL?Cfg<L,FLAT>::NT:Cfg<L,FLAT>::NT/32);}mbar_fence_init();}}if(threadIdx.x==0&&!fpart){int b=0,n=0;while(S.cum[b+1]<=cs)++b;for(;b<p.B&&S.cum[b]<ce&&n<MAXSEG;++b){S.seg[n][0]=b;S.seg[n][1]=max(cs,S.cum[b])-S.cum[b];S.seg[n][2]=min(ce,S.cum[b+1])-S.cum[b];++n;}S.nseg=n;}if(!fpart)__syncthreads();if(threadIdx.x==0)FPRO_STAMP(41);const int nseg=S.nseg;auto run_segments=[&](auto role){constexpr int R=decltype(role)::value;int tb=0;
#pragma unroll 1
for(int k=0;k<nseg;++k){const int b=S.seg[k][0];const int seq=__ldg(p.seq_lens +b);const int lo=p.window?max(0,seq+1-p.window):0;const int n_keys=seq+L-lo;const int s0=S.seg[k][1]+lo,s1=S.seg[k][2]+lo;const bool lead=OKC_SEGDBG&&p.dbg&&threadIdx.x==0&&k<2;const int dbase=(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*DBGSTRIDE+16+4*k;if(lead){p.dbg[dbase]=gtime();p.dbg[dbase+2]=s1-s0;p.dbg[dbase+3]=b;}if(s0<s1){segment<L,FLAT,R>(p,S,b,pair,s0==lo,s0,s1,seq,n_keys,vc-fdiv_i(vc,p.nc)*p.nc,0,OKC_CONT?tb:0,0,OKC_EARLYBAR&&L==1&&Cfg<L,FLAT>::WS&&!OKC_CONT&&!OKC_PTR&&k==0);tb+=(s1-s0+TILE-1)/TILE;}if(lead)p.dbg[dbase+1]=gtime();}if constexpr(R==1&&OKC_CONT)cp_wait<0>();};if constexpr(Cfg<L,FLAT>::WS){if(threadIdx.x>=Cfg<L,FLAT>::NT){
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if constexpr(OKC_SETMAXNREG)asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n"::"n"(Cfg<L,FLAT>::PREGS));
#endif
run_segments(std::integral_constant<int,1>());
    } else {
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
if constexpr(OKC_SETMAXNREG)asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n"::"n"(Cfg<L,FLAT>::CREGS));
#endif
run_segments(std::integral_constant<int,2>());if constexpr(L==8||OKC_FLATCOOP1C){if(p.coop)flat_finalize<L,true,Cfg<L,FLAT>::NT>(p,&S.sense);}}
  } else {
run_segments(std::integral_constant<int,0>());if constexpr(FLAT&&(L==8||OKC_FLATCOOP1C)){if(p.coop)flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);}}}
}  // namespace
template<int L>void launch(const Params&p0,dim3 grid,cudaStream_t stream,int cs,bool clusters,bool pdl){Params p=p0;p.pdlf=pdl?1:0;static bool init=false;const int sm_f=(int)sizeof(Smem<L,true>)+1024,sm_n=(int)sizeof(Smem<L,false>)+1024;const int sm=p.flat?sm_f:sm_n;static int occ_c=0,occ_f=0,nsm=0;static int occ_c1=0,occ_sp=0,occ_sp1=0;typedef void(*KernFn)(const Params);static const KernFn kn[4]={attn_kernel<L,false,OKC_SM90?2:0>,attn_kernel<L,false,1>,attn_kernel<L,false,2>,attn_kernel<L,false,3>};static const KernFn kn1[4]={nullptr,attn_kernel<L,false,5>,nullptr,attn_kernel<L,false,7>};static const KernFn ksp[4]={nullptr,attn_kernel<L,false,9>,nullptr,attn_kernel<L,false,11>};static const KernFn ksp1[4]={nullptr,attn_kernel<L,false,13>,nullptr,attn_kernel<L,false,15>};if(!init){for(int m=1;m<4;++m)cudaFuncSetAttribute(kn[m],cudaFuncAttributeMaxDynamicSharedMemorySize,(m==2&&OKC_CLSM>sm_n)?OKC_CLSM:sm_n);cudaFuncSetAttribute(kn1[1],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);cudaFuncSetAttribute(kn1[3],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);for(int m=1;m<4;m+=2){cudaFuncSetAttribute(ksp[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);cudaFuncSetAttribute(ksp1[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);}cudaFuncSetAttribute(attn_kernel<L,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm_f);if(clusters)cudaFuncSetAttribute(kn[2],cudaFuncAttributeNonPortableClusterSizeAllowed,1);cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c,kn[3],Cfg<L,false>::NTX,sm_n);cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1,kn1[3],Cfg<L,false>::NTX,sm_n);cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp,ksp[3],Cfg<L,false>::NTX,sm_n);cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1,ksp1[3],Cfg<L,false>::NTX,sm_n);cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f,attn_kernel<L,true>,Cfg<L,true>::NTX,sm_f);int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);init=true;}
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
Params q=p;if(q.coop&&(long long)grid.x*grid.y*grid.z>(long long)(p.flat?occ_f:occ_c)*nsm)q.coop=0;q.resident=(p.flat&&grid.y*grid.z==1&&(int)grid.x==2*nsm&&occ_f>=2)?1:0;q.unev=(OKC_UNEV&&!p.flat&&q.coop&&p.w0!=1024&&grid.y*grid.z==1&&(int)grid.x>nsm&&(int)grid.x<=2*nsm)?nsm:0;const bool cl=cs>1&&clusters;KernFn kern=p.flat?(KernFn)attn_kernel<L,true>:kn[cl?2:(q.coop?3:1)];if(!p.flat&&!cl&&!(OKC_UNEV&&q.unev)){
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
const long long kmax=p.window?std::min<long long>((long long)p.window+L-1,(long long)p.max_pages*p.P):(long long)p.max_pages*p.P;if(OKC_TCHUNK&&(long long)p.n_splits *64>=kmax)kern=kn1[q.coop?3:1];}if(!p.flat&&!cl&&!(OKC_UNEV&&q.unev)&&p.B==1&&p.P==1&&p.max_pages>=L&&(int)grid.y==1){const bool one=kern!=kn[q.coop?3:1];kern=one?ksp1[q.coop?3:1]:ksp[q.coop?3:1];}if(OKC_COOPGUARD&&q.coop&&!p.flat&&!cl){int occ_k=occ_c;KernFn plain=kn[1];if(kern==kn1[3]){occ_k=occ_c1;plain=kn1[1];}if(kern==ksp[3]){occ_k=occ_sp;plain=ksp[1];}if(kern==ksp1[3]){occ_k=occ_sp1;plain=ksp1[1];}if((long long)grid.x*grid.y*grid.z>(long long)occ_k*nsm){q.coop=0;kern=plain;}}if(!p.flat&&cs>1&&!clusters)kern=kn[0];if(cl||pdl){cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=dim3(p.flat?Cfg<L,true>::NTX:Cfg<L,false>::NTX,1,1);cfg.dynamicSmemBytes=(cl&&OKC_CLSM>sm)?OKC_CLSM:sm;cfg.stream=stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
if(cl){
      attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
++na;}if(pdl){
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
++na;}cfg.attrs=attr;cfg.numAttrs=na;cudaLaunchKernelEx(&cfg,kern,q);
  } else {
kern<<<grid,p.flat?Cfg<L,true>::NTX:Cfg<L,false>::NTX,sm,stream>>>(q);}}typedef CUresult(*EncodeTiledFn)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);static EncodeTiledFn get_encode(){static EncodeTiledFn encode=nullptr;if(!encode){void*fn=nullptr;cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&fn,cudaEnableDefault,&q);TORCH_CHECK(fn!=nullptr,"cuTensorMapEncodeTiled unavailable");encode=reinterpret_cast<EncodeTiledFn>(fn);}return encode;}static CUtensorMap pt_map(void*base,long long n){CUtensorMap m;cuuint64_t dims[1]={(cuuint64_t)n};cuuint64_t strides[1]={0};cuuint32_t box[1]={64};cuuint32_t es[1]={1};const CUresult r=get_encode()(&m,CU_TENSOR_MAP_DATA_TYPE_INT32,1,base,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (page table) failed: ", (int)r);
return m;}static CUtensorMap row_map(void*base,long long rows,long long row_bytes){static EncodeTiledFn encode=nullptr;if(!encode){void*fn=nullptr;cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&fn,cudaEnableDefault,&q);TORCH_CHECK(fn!=nullptr,"cuTensorMapEncodeTiled unavailable");encode=reinterpret_cast<EncodeTiledFn>(fn);}CUtensorMap m;cuuint64_t dims[2]={(cuuint64_t)row_bytes,(cuuint64_t)rows};cuuint64_t strides[1]={(cuuint64_t)row_bytes};cuuint32_t box[2]={128,1};cuuint32_t es[2]={1,1};const CUresult r=encode(&m,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,base,dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
int64_t tma){Params p;p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());p.seq_lens = seq_lens.data_ptr<int>();p.cache_loc = cache_loc.data_ptr<int64_t>();p.k_cache=reinterpret_cast<uint8_t*>(k_cache.data_ptr());p.v_cache=reinterpret_cast<uint8_t*>(v_cache.data_ptr());p.page_table = page_table.data_ptr<int>();p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();p.inv_freq=inv_freq.data_ptr<float>();p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());p.ws_acc=ws_acc.data_ptr<float>();p.ws_l=ws_l.data_ptr<float>();p.ws_cnt=ws_cnt.data_ptr<int>();p.B=(int)B;p.Hq=(int)Hq;p.Hkv=(int)Hkv;p.P=(int)P;TORCH_CHECK(P>0&&(P&(P-1))==0,"page size must be a power of two");TORCH_CHECK(k_cache.numel()/(Hkv*64)<(1LL<<31),"cache rows must fit in 31 bits");p.lp=0;while((1<<p.lp)<P)++p.lp;p.max_pages=(int)page_table.size(1);p.window=(int)window;p.rope=(int)rope;p.n_splits =(int)n_splits;p.flat=(int)flat;p.nc=(int)nc;p.ns_magic=(n_splits >=2&& n_splits <=1024)?(unsigned)(((1ull<<32)+(uint64_t)n_splits -1)/(uint64_t)n_splits):0u;TORCH_CHECK(n_splits <=1024||!OKC_MAGICDIV,"OKC_MAGICDIV: n_splits <= 1024");p.dbg=dbg.has_value()?reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()):nullptr;p.cs=(int)cs;p.ncl=(int)ncl;p.scratch=scratch.data_ptr<float>();p.bar=bar.data_ptr<int>();p.ld_qkv=(int)qkv.size(-1);p.row_bytes=(int)(Hkv*64);TORCH_CHECK((p.row_bytes&(p.row_bytes-1))==0,"Hkv * 64 must be a power of two");p.lrb=0;while((1<<p.lrb)<p.row_bytes)++p.lrb;p.off32=(k_cache.numel()<(1LL<<32)&&v_cache.numel()<(1LL<<32))?1:0;TORCH_CHECK(!OKC_OFF32||ws_acc.numel()<(1LL<<31),"OKC_OFF32: workspace too large");TORCH_CHECK(B*(Hkv/2)<=4096,"at most 4096 (request, kv pair) slots in the counter workspace");TORCH_CHECK(!OKC_OFF32||qkv.numel()<(1LL<<31),"OKC_OFF32: qkv too large");TORCH_CHECK(!OKC_OFF32||(out.numel()<(1LL<<31)&& page_table.numel()<(1LL<<31)),"OKC_OFF32: out / page table too large");p.scale_log2=(float)scale_log2;dim3 grid((unsigned)n_splits,flat?1u:(unsigned)B,(unsigned)(Hkv/2));cudaStream_t stream=at::cuda::getCurrentCUDAStream();static int major=-1;if(major<0){int dev;cudaGetDevice(&dev);cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev);}p.tma=(OKC_TMA&&(tma&1)&&major>=9)?1:0;p.coop=OKC_COOP?(int)((tma>>1)&1):0;p.w0=(int)((tma>>2)&4095);p.l1=(int)((tma>>17)&3);TORCH_CHECK(!(p.l1&1)||(!flat&&cs<=1)||(flat&&L==1),"l1: per-request or q_len 1 flat grids only");if(p.w0==0)p.w0=1024;if(p.tma){const long long rows=k_cache.numel()/(Hkv*64);p.tk=row_map(k_cache.data_ptr(),rows,Hkv*64);p.tv=row_map(v_cache.data_ptr(),rows,Hkv*64);
  } else {
memset(&p.tk,0,sizeof(p.tk));memset(&p.tv,0,sizeof(p.tv));}memset(&p.tpt,0,sizeof(p.tpt));const bool pdl=((tma>>16)&1)&&major>=9;if(L==1)launch<1>(p,grid,stream,(int)cs,major>=9,pdl);else launch<8>(p,grid,stream,(int)cs,major>=9,pdl);}
"""
_VA_CPP=r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""
_VA_EXT= {}
_VA_FLAGS= ("-DOKC_QDIRECT=0","-DOKC_PK2=0","-DOKC_W0ENABLE=1")
def _va_ext(extra=()):
 extra=tuple(extra)
 if extra not in _VA_EXT:
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  major=torch.cuda.get_device_capability()[0]
  tag="".join(f.replace("-DOKC_","_").replace("=","").lower()for f in extra)
  _VA_EXT[extra]=load_inline(name="va_att_v298w1"+tag,cpp_sources=_VA_CPP,cuda_sources=_VA_ATTN_CU,
 functions=["run"],
 extra_cuda_cflags=[*_VA_FLAGS,*extra,"-O3", f"-DOKC_SM90={1 if major >= 9 else 0}",
 "--expt-relaxed-constexpr"],verbose=False)
 return _VA_EXT[extra]
_VA_WS= {}
_VA_NSMS= {}
_VA_INVF= {}
_VA_CL= {}
_VA_LOG2E=1.4426950408889634
def _va_workspace(n_rows,device):
 key=str(device)
 ws=_VA_WS.get(key)
 if ws is None or ws[0].numel()<n_rows*64:
  n=max(n_rows,1<<15)
  ws= (torch.zeros(n*64,dtype=torch.float32,device=device),
 torch.zeros(n,dtype=torch.float32,device=device),
 torch.zeros(n,dtype=torch.int32,device=device))
  _VA_WS[key]=ws
 return ws
def _va_num_sms(device):
 key=str(device)
 if key not in _VA_NSMS:
  _VA_NSMS[key]=torch.cuda.get_device_properties(device).multi_processor_count
 return _VA_NSMS[key]
def _va_inv_freq(theta,device):
 key= (float(theta),str(device))
 t=_VA_INVF.get(key)
 if t is None:
  if theta:
   t=1.0/ (theta** (torch.arange(0,64,2,device=device).float()/64))
  else:
   t=torch.zeros(32,device=device)
  t=t.float().contiguous()
  _VA_INVF[key]=t
 return t
def _va_cluster_bufs(n_ctas,L,device):
 key=str(device)
 need=n_ctas* (L*16*64+1024)
 cur=_VA_CL.get(key)
 if cur is None or cur[0].numel()<need or cur[1].numel()<n_ctas:
  cur= (torch.zeros(max(need,1<<20),dtype=torch.float32,device=device),
 torch.zeros(max(n_ctas,1<<12),dtype=torch.int32,device=device))
  _VA_CL[key]=cur
 return cur
_VA_TUNED= {
 (32,8,True,1):dict(n_splits=4,nc=1,coop=1),
 (1,1,False,1):dict(nc=8,coop=1,n_splits=252),
 }
_VA_FLATCOOP=1
_VA_FLAT1B=0
_VA_PLAIN8=1
_VA_F2=0
_VA_S2=0
_VA_W0_L1=1024
_VA_W0_PR=1024
_VA_W0_L8=1135
def _va_plan(B,pairs,L,window,max_pages,P,device):
 sms=_va_num_sms(device)
 target=2*sms
 if not window and 1<B<=512:
  ft=sms if (L==8 and _VA_F2 and torch.cuda.get_device_capability(device)[0]>=9)else target
  return dict(n_splits=max(1,ft//pairs),flat=1,cs=0,ncl=1,nc=1)
 keys_max=min(window+L-1,max_pages*P)if window else max_pages*P
 tiles=max(1, (keys_max+63)//64)
 reqs=B*pairs
 if L==8 and _VA_S2 and torch.cuda.get_device_capability(device)[0]>=9:
  target=sms
 if not window:
  if L==1 and B==1 and _VA_FLAT1B:
   return dict(n_splits=max(1, ((target*21)//22)//pairs),flat=1,cs=0,ncl=1,nc=4)
  if L==8:
   n=max(1,min(tiles, ((target*21)//22)//reqs))
   return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=max(1,min(n,8)))
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=max(1,min(n,4)),coop=0)
 if L==1 and reqs<24:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1)
 if L==8 and reqs<16 and _VA_PLAIN8:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1,coop=1)
 if L==8 and reqs>=16 and _VA_PLAIN8:
  n=max(1,min(tiles, (target if reqs>=24 else sms)//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1,coop=1)
 if reqs>=24:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=1)
 cs=16
 limit=2*sms if L==1 else sms
 if L==8 and target==sms:
  limit= (sms*15)//16
 while cs>4 and reqs*cs>limit:
  cs//=2
 ncl=1
 while cs*ncl>tiles and ncl>1:
  ncl-=1
 while cs*ncl>tiles and cs>4:
  cs//=2
 if cs*ncl>tiles or cs<4:
  n=max(1,min(tiles,target//reqs))
  return dict(n_splits=n,flat=0,cs=0,ncl=1,nc=max(1,min(n,4)))
 return dict(n_splits=cs*ncl,flat=0,cs=cs,ncl=ncl,nc=max(1,min(ncl,4)))
def _va_launch(data,qkv,pdl=False,extra=(),**override):
 cfg=data["config"]
 B,L=cfg["batch"],cfg["q_len"]
 hq,hkv,d,P=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 device=qkv.device
 pairs=hkv//2
 window=cfg["window"]
 page_table=data["page_table"]
 out=torch.empty((B*L,hq*d),dtype=torch.bfloat16,device=device)
 plan=_va_plan(B,pairs,L,window,page_table.shape[1],P,device)
 tuned=_VA_TUNED.get((B,L,bool(window),pairs))
 if tuned and not override:
  override=tuned
 if override:
  plan=dict(plan,**override)
  if "cs" in override and override["cs"]>1:
   plan["flat"]=0
   if "ncl" not in override:
    plan["ncl"]=max(1,plan["n_splits"]//override["cs"])
   plan["n_splits"]=plan["cs"]*plan["ncl"]
   if "nc" not in override:
    plan["nc"]=max(1,min(plan["ncl"],4))
  elif "n_splits" in override and "nc" not in override:
   plan["nc"]=1 if plan["flat"]else max(1,min(plan["n_splits"],4))
 n_splits,flat,cs,ncl,nc=plan["n_splits"],plan["flat"],plan["cs"],plan["ncl"],plan["nc"]
 if flat:
  coop=int(plan.get("coop",int(_VA_FLATCOOP and L==8 and n_splits*pairs<=2*_va_num_sms(device))))
 else:
  coop=int(plan.get("coop",0 if (cs>1 or n_splits<64)else
 int(n_splits*B*pairs<=2*_va_num_sms(device))))
 w0=int(plan.get("w0", (_VA_W0_L1 if L==1 else _VA_W0_L8)if (flat and (coop or L==1))else
 (_VA_W0_PR if (coop and not flat and B*pairs==1)else 1024)))
 tma=int(plan.get("tma",0))| (coop<<1)| (min(max(w0,0),4095)<<2)| (int(bool(pdl))<<16)
 if flat or cs<=1:
  cs,ncl=0,1
 ws_acc,ws_l,ws_cnt=_va_workspace(B*pairs*nc*L*16,device)
 n_ctas=n_splits* (1 if flat else B)*pairs
 scratch,bar=_va_cluster_bufs(n_ctas if cs>1 else 1,L,device)
 scale_log2=cfg["sm_scale"]*cfg["qk_scale_factor"]*_VA_LOG2E
 _va_ext(extra).run(qkv,data["seq_lens"],data["cache_loc"],data["k_cache"],data["v_cache"],page_table,
 data["k_scale"],data["v_scale"],_va_inv_freq(cfg["rope_theta"],device),out,ws_acc,ws_l,
 ws_cnt,B,L,hq,hkv,P,window,1 if cfg["rope_theta"]else 0,n_splits,flat,nc,scale_log2,
 None,cs,ncl,scratch,bar,tma)
 return out
def _va_supported(cfg):
 P=cfg["page_size"]
 return (cfg["head_dim"]==64 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and cfg["num_kv_heads"]%2==0
 and cfg["q_len"]in (1,8)and cfg["batch"]<=512 and P>0 and (P& (P-1))==0
 and cfg["batch"]* (cfg["num_kv_heads"]//2)<=4096)
def _va_fits(data,cfg):
 kc,vc=data["k_cache"],data["v_cache"]
 rows=kc.numel()//max(1,cfg["num_kv_heads"]*cfg["head_dim"])
 return (kc.numel()< (1<<32)and vc.numel()< (1<<32)and rows< (1<<31)
 and data["page_table"].numel()< (1<<31)
 and cfg["batch"]*cfg["q_len"]*2304< (1<<31)
 and cfg["batch"]* (cfg["num_kv_heads"]//2)<=4096)
def va_prepare(device,shapes,nq=2304,extra_of=lambda shape: ()):
 g=torch.Generator(device=device).manual_seed(4242)
 _va_workspace(1<<15,device)
 for (B,L,sliding)in sorted(shapes):
  ctx=3000 if B==1 else 1500
  window=2048 if sliding else 0
  cfg=dict(batch=B,q_len=L,num_q_heads=16,num_kv_heads=2,head_dim=64,page_size=1,window=window,
 rope_theta=500000.0 if window else 0.0,qk_scale_factor=5.4730064863875,sm_scale=0.125)
  seq=torch.full((B,),ctx,dtype=torch.int32,device=device)
  per=ctx+L
  pt=torch.arange(B*per,dtype=torch.int32,device=device).view(B,per)
  pos= (seq[:,None].long()+torch.arange(L,device=device)).view(B,L)
  loc=torch.gather(pt.long(),1,pos).reshape(-1)
  kc=torch.zeros((B*per,1,2,64),dtype=torch.float8_e4m3fn,device=device)
  vc=torch.zeros_like(kc)
  qkv= (torch.randn(B*L,nq,generator=g,device=device)*0.1).to(torch.bfloat16)
  one=torch.ones((),dtype=torch.float32,device=device)
  for pdl in (0,1):
   _va_launch({"config":cfg,"seq_lens":seq,"cache_loc":loc,"k_cache":kc,"v_cache":vc,
 "page_table":pt,"k_scale":one,"v_scale":one},qkv,pdl=pdl,extra=extra_of((B,L,sliding)))
 torch.cuda.synchronize()
import os
VA_ROUTE= {(b,l,s)for b in (1,16,32)for l in (1,8)for s in (False,True)}
VA_PDL=1
VA_PDLKV=set()
VA_EARLY= {s for s in VA_ROUTE if s[0]*s[1]<=8}
_VA_OK= [False]
_VA_CUR= [None]
_va_prepare_prod=prepare
_va_kernel_fn_prod=kernel_fn
_va_ldense_prod=_ldense
_va_attention_prod=attention
_va_lattention_prod=_lattention
_va_fa3_prod=attention_fa3
_va_fa3d_prod=attention_fa3d
def _va_extra(shape):
 return ("-DOKC_PDLKV=1",)if shape in VA_PDLKV else ()
def prepare(weights):
 state=_va_prepare_prod(weights)
 if VA_ROUTE and weights["qkv_gate"].is_cuda:
  t=time.time()
  va_prepare(weights["qkv_gate"].device,VA_ROUTE,extra_of=_va_extra)
  _VA_OK[0]=True
  pass
 return state
def _va_shape(cfg):
 return cfg["batch"],cfg["q_len"],cfg["window"]>0
def _va_on(qkv,data):
 cfg=data["config"]
 return (_VA_OK[0]and _va_shape(cfg)in VA_ROUTE and cfg["page_size"]==1 and _va_supported(cfg)
 and _va_fits(data,cfg))
def _va_attn(qkv,data):
 return _va_launch(data,qkv.contiguous(),pdl=bool(VA_PDL and _LOPTS[0]["pdl"]),
 extra=_va_extra(_va_shape(data["config"])))
def kernel_fn(data,state):
 _VA_CUR[0]=_va_shape(data["config"])if _va_on(None,data)else None
 try:
  return _va_kernel_fn_prod(data,state)
 finally:
  _VA_CUR[0]=None
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 if layer=="qkv_gate" and _VA_CUR[0]in VA_EARLY and x.shape[0]<=8:
  pdl&=~8
 return _va_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def attention(qkv,data,**kw):
 return _va_attn(qkv,data)if _va_on(qkv,data)else _va_attention_prod(qkv,data,**kw)
def _lattention(qkv,data,**kw):
 return _va_attn(qkv,data)if _va_on(qkv,data)else _va_lattention_prod(qkv,data,**kw)
def attention_fa3(qkv,data,**kw):
 return _va_attn(qkv,data)if _va_on(qkv,data)else _va_fa3_prod(qkv,data,**kw)
def attention_fa3d(qkv,data,**kw):
 return _va_attn(qkv,data)if _va_on(qkv,data)else _va_fa3d_prod(qkv,data,**kw)
_SHARED_BD_CU = r"""    } else {
const float4*hp=reinterpret_cast<const float4*>(lrow+H)+2*lane;const float4*lp=reinterpret_cast<const float4*>(lrow+H+RN)+2*lane;const float4 h0=__ldcg(hp),h1=__ldcg(hp+1),l0=__ldcg(lp),l1=__ldcg(lp+1);lv[0]=h0.x+l0.x;lv[1]=h0.y+l0.y;lv[2]=h0.z+l0.z;lv[3]=h0.w+l0.w;lv[4]=h1.x+l1.x;lv[5]=h1.y+l1.y;lv[6]=h1.z+l1.z;lv[7]=h1.w+l1.w;}float sc[8];uint32_t key[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
sc[j]=1.f/(1.f+__expf(-lv[j]*mult));key[j]=(okey(sc[j]+bv8[j])&0xffffff00u)|static_cast<uint32_t>(255-(lane*8+j));}int my_id=0;float my_sc=0.f,total=0.f;
#pragma unroll
for(int r=0;r<8;r++){uint32_t best=0;
#pragma unroll
for(int j=0;j<8;j++)best=max(best,key[j]);best=__reduce_max_sync(0xffffffffu,best);const int bi=255-static_cast<int>(best&0xffu);float s_sel=0.f;
#pragma unroll
for(int j=0;j<8;j++)if(bi==lane*8+j){key[j]=0;s_sel=sc[j];}s_sel=__shfl_sync(0xffffffffu,s_sel,bi>>3);total+=s_sel;if(lane==r){my_id=bi;my_sc=s_sel;}}if(lane<8){topk_ids[t*8+lane]=my_id;topk_w[t*8+lane]=my_sc/(total+reps)*route_scale;}
    return;
}float4 w4[V];
#pragma unroll
for(int j=0;j<V;j++)w4[j]=__ldg(reinterpret_cast<const float4*>(nw)+tid+NTH*j);
  griddep_wait();
  griddep_launch_dependents();
"""
_RP_GLUE_CU = r"""// rp: routing + the pre-expert RMSNorm in one launch, ahead of vjeux's moe_fused (which takes topk ids / weights and
// Replaces SGLang's routing kernel (side stream) + layer_prenorm (main stream after the join).
// rp_route_norm_kernel, one CTA a token (256 threads):
//    expert id), weights = picked scores / (their sum + eps) * route_scale (SGLang's FusedMuseSparkRouting; the same
//  - the pre-expert RMSNorm of the BF16 pooler row: y = bf16(p * rsqrt(mean(p^2) + eps) * w) (layer_prenorm's formula).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#define DEV __device__ __forceinline__
namespace rp_glue{
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void griddep_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV uint32_t pack_bf2(float a,float b){
 __nv_bfloat162 v=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&v);}DEV float bf_lo(uint32_t u){return __uint_as_float(u<<16);}DEV float bf_hi(uint32_t u){return __uint_as_float(u&0xffff0000u);}constexpr int RN=256;DEV uint32_t okey(float f){const uint32_t u=__float_as_uint(f);return(u&0x80000000u)?~u:(u|0x80000000u);}template<int H,int MODE,int NTH>__global__ void __launch_bounds__(NTH+32)
rp_route_norm_kernel(const float*__restrict__ lg,int ldl,const __nv_bfloat16*__restrict__ px,const float*__restrict__ bias,const float*__restrict__ nw,uint2*__restrict__ xn,int*__restrict__ topk_ids,float*__restrict__ topk_w,float mult,float reps,float route_scale,float neps){constexpr int V=H/(4*NTH);__shared__ float red[NTH/32];const int t=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;const float*lrow=lg+static_cast<size_t>(t)*ldl;if(warp==NTH/32){float bv8[8],lv[8];const float4 b0=__ldg(reinterpret_cast<const float4*>(bias)+2*lane);const float4 b1=__ldg(reinterpret_cast<const float4*>(bias)+2*lane+1);bv8[0]=b0.x;bv8[1]=b0.y;bv8[2]=b0.z;bv8[3]=b0.w;bv8[4]=b1.x;bv8[5]=b1.y;bv8[6]=b1.z;bv8[7]=b1.w;
    griddep_wait();
    griddep_launch_dependents();
if(MODE==0){const float4 h0=__ldcg(reinterpret_cast<const float4*>(lrow)+2*lane);const float4 h1=__ldcg(reinterpret_cast<const float4*>(lrow)+2*lane+1);lv[0]=h0.x;lv[1]=h0.y;lv[2]=h0.z;lv[3]=h0.w;lv[4]=h1.x;lv[5]=h1.y;lv[6]=h1.z;lv[7]=h1.w;
""" + _SHARED_BD_CU + r"""float v[V][4];if(MODE==0){const uint2*prow=reinterpret_cast<const uint2*>(px+static_cast<size_t>(t)*H);
#pragma unroll
for(int j=0;j<V;j++){const uint2 r=__ldcg(prow+tid+NTH*j);v[j][0]=bf_lo(r.x);v[j][1]=bf_hi(r.x);v[j][2]=bf_lo(r.y);v[j][3]=bf_hi(r.y);}
  } else {
#pragma unroll
for(int j=0;j<V;j++){const float4 r=__ldcg(reinterpret_cast<const float4*>(lrow)+tid+NTH*j);v[j][0]=r.x;v[j][1]=r.y;v[j][2]=r.z;v[j][3]=r.w;}}float ss=0.f;
#pragma unroll
for(int j=0;j<V;j++)ss+=v[j][0]*v[j][0]+v[j][1]*v[j][1]+v[j][2]*v[j][2]+v[j][3]*v[j][3];
#pragma unroll
for(int o=16;o;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);if(lane==0)red[warp]=ss;asm volatile("bar.sync 1, %0;\n"::"r"(NTH):"memory");float tot=lane<NTH/32?red[lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)tot+=__shfl_xor_sync(0xffffffffu,tot,o);const float rs=rsqrtf(tot/H+neps);uint2*const out=xn+static_cast<size_t>(t)*(H/4);
#pragma unroll
for(int j=0;j<V;j++){uint2 o;o.x=pack_bf2(v[j][0]*rs*w4[j].x,v[j][1]*rs*w4[j].y);o.y=pack_bf2(v[j][2]*rs*w4[j].z,v[j][3]*rs*w4[j].w);out[tid+NTH*j]=o;}}
}  // namespace rp_glue
int64_t rp_route(int64_t lg,int64_t ldl,int64_t px,int64_t bias,int64_t nw,int64_t xn,int64_t ids,int64_t w,int64_t T,int64_t H,double mult,double reps,double route_scale,double neps,int64_t mode,int64_t pdl,int64_t stream,int64_t nth){if(H!=4096||ldl%4||T<1)return 2;if(mode==0&&(ldl<rp_glue::RN||!px))return 3;if(mode==1&&ldl<H+2*rp_glue::RN)return 4;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(static_cast<unsigned>(T));if(nth!=256&&nth!=512)return 5;cfg.blockDim=dim3(static_cast<unsigned>(nth+32));cfg.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=pdl?1:0;auto kern=mode==0?(nth==256?rp_glue::rp_route_norm_kernel<4096,0,256>:rp_glue::rp_route_norm_kernel<4096,0,512>):(nth==256?rp_glue::rp_route_norm_kernel<4096,1,256>:rp_glue::rp_route_norm_kernel<4096,1,512>);const cudaError_t err=cudaLaunchKernelEx(&cfg,kern,reinterpret_cast<const float*>(lg),static_cast<int>(ldl),reinterpret_cast<const __nv_bfloat16*>(px),reinterpret_cast<const float*>(bias),reinterpret_cast<const float*>(nw),reinterpret_cast<uint2*>(xn),reinterpret_cast<int*>(ids),reinterpret_cast<float*>(w),static_cast<float>(mult),static_cast<float>(reps),static_cast<float>(route_scale),static_cast<float>(neps));return err==cudaSuccess?0:1000+static_cast<int64_t>(err);}
"""
_RP_EXT= []
def _rp_ext():
 if not _RP_EXT:
  from torch.utils.cpp_extension import load_inline
  decl= ("int64_t rp_route(int64_t lg, int64_t ldl, int64_t px, int64_t bias, int64_t nw, int64_t xn, int64_t ids, "
 "int64_t w, int64_t T, int64_t H, double mult, double reps, double route_scale, double neps, "
 "int64_t mode, int64_t pdl, int64_t stream, int64_t nth);")
  _RP_EXT.append(load_inline(name="rp_glue_v2",cpp_sources=decl,cuda_sources=_RP_GLUE_CU,
 functions=["rp_route"],extra_cuda_cflags=["-O3","-std=c++20"]))
 return _RP_EXT[0]
RP_NTH= {16:512,32:512}
def _rp_route_norm(lg,px,state,pdl=0):
 t=lg.shape[0]
 dev=lg.device
 if lg.stride(1)!=1:
  lg=lg.contiguous()
 px=px.contiguous()if px is not None else None
 ids=torch.empty((t,TOP_K),dtype=torch.int32,device=dev)
 w=torch.empty((t,TOP_K),dtype=torch.float32,device=dev)
 xn=torch.empty((t,D_EXPERT),dtype=torch.bfloat16,device=dev)
 rc=_rp_ext().rp_route(lg.data_ptr(),lg.stride(0),px.data_ptr()if px is not None else 0,
 state["rt_bias"].data_ptr(),state["pre_norm_w"].data_ptr(),xn.data_ptr(),ids.data_ptr(),
 w.data_ptr(),t,D_EXPERT,0.1767766952966369,1e-15,1.0,RMS_EPS,0 if px is not None else 1,
 pdl,torch.cuda.current_stream().cuda_stream,RP_NTH.get(t,256))
 assert rc==0, f"rp_route rc={rc}"
 return ids,w,xn
def _rp_moe(logits,pooled,state,local_start,pdl=1):
 ids,w,xn=_rp_route_norm(logits,pooled,state,pdl)
 return vj_run(xn,ids,w,_vj_ls(local_start,pooled.device),_VJ_ST[0]),ids
RP_FOLDK= [True]
def _rt_pool_route(x,state,pdl=1,x16=0,local_start=None):
 if not RP_FOLDK[0]or local_start is not None or x16:
  return _vj_rt_pool_route_prod(x,state,pdl,x16,local_start)
 g=torch.mm(x,state["rt_wcat"].t(),out_dtype=torch.float32)
 ids,w,xn=_rp_route_norm(g,None,state,pdl&1)
 return ids,w,xn,None
RPF_TIE=1e-4
def _rpf_route_ok(ids,w,lg,bias,mult=0.1767766952966369,eps=1e-15,tie=RPF_TIE):
 sc=torch.sigmoid(lg.float()*mult)
 biased=sc+bias.float()[None,:]
 idl=ids.long()
 if int(idl.min())<0 or int(idl.max())>=biased.shape[1]:
  return False,"id range"
 srt=idl.sort(-1).values
 if bool((srt[:,1:]==srt[:,:-1]).any()):
  return False,"duplicate id"
 top=biased.topk(9,dim=-1)
 eighth,ninth=top.values[:,7:8],top.values[:,8:9]
 short=float((eighth-biased.gather(1,idl)).max())
 kept= (top.indices[:,:8,None]==idl[:,None,:]).any(-1)
 over=float(torch.where(kept,torch.zeros_like(top.values[:,:8]),top.values[:,:8]-ninth).max())
 picked=sc.gather(1,idl)
 ew=float((w.float()-picked/ (picked.sum(-1,keepdim=True)+eps)).abs().max())
 swaps=int((~kept).sum())
 ok=short<=tie and over<=tie and ew<1e-5
 return ok, (swaps,short,over,ew)
def _rp_setup(state):
 state["rp_ok"]=False
 try:
  dev=state["pre_norm_w"].device
  gen=torch.Generator(device=dev).manual_seed(83)
  bad,ties= [],0
  for t in (1,16,32,128):
   lg=torch.randn((t,ROUTER_N),generator=gen,device=dev)*6.0
   px= (torch.randn((t,D_EXPERT),generator=gen,device=dev)*3.0).to(torch.bfloat16)
   ids,w,xn=_rp_route_norm(lg,px,state,0)
   rw,rids=state["routing"](None,lg,TOP_K,True)
   ref=_vj_prenorm(px,state["pre_norm_w"],RMS_EPS,0)
   torch.cuda.synchronize()
   ok,info=_rpf_route_ok(ids,w,lg,state["rt_bias"])
   ok2,info2=_rpf_route_ok(rids.to(torch.int32),rw,lg,state["rt_bias"])
   en=float((xn.float()-ref.float()).abs().max())
   ties+=info[0]if ok else 0
   if not (ok and ok2 and en<=0.0625):
    bad.append((t,info,info2,en))
   if t>=16 and "rt_wcat" in state:
    x=torch.randn((t,HIDDEN),generator=gen,device=dev).to(torch.bfloat16)
    a=_vj_rt_pool_route_prod(x,state,0,0,None)
    b=_rt_pool_route(x,state,0,0,None)
    torch.cuda.synchronize()
    if not (bool((a[0]==b[0]).all())and float((a[1]-b[1]).abs().max())<1e-6
 and float((a[2].float()-b[2].float()).abs().max())<=0.0625):
     bad.append((t,"fold"))
  state["rp_ok"]=not bad
  pass
 except Exception as exc:
  pass
  state["rp_ok"]=False
_rp_prepare_prod=prepare
RP_SIDE_PRIO= [0]
def prepare(weights):
 state=_rp_prepare_prod(weights)
 if weights["w13"].is_cuda:
  _rp_setup(state)
  if RP_SIDE_PRIO[0]:
   state["side_stream"]=torch.cuda.Stream(state["pre_norm_w"].device,priority=RP_SIDE_PRIO[0])
 return state
_LOPTS[0]=dict(_LOPTS[0],rpn=(16,32),rfold=(128,256))
# sk2 projection kernel (pairs in PJ_ROUTE): credit vjeux, https://github.com/vjeux/okc-2026 (muse_decode_layer, "bfp"),
# Apache-2.0 (http://www.apache.org/licenses/LICENSE-2.0). Device code and packing as published; routing, packing
_SHARED_MG_POOL_CU = r"""  return d;
}__device__ __forceinline__ uint32_t lop3_sel(uint32_t a,uint32_t b,uint32_t c){uint32_t d;asm("lop3.b32 %0, %1, %2, %3, 0xD8;":"=r"(d):"r"(a),"r"(b),"r"(c));
  return d;
}
// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
"""
bfp_CUDA_SRC = r"""#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg_stream(const uint4*p){uint4 r;
#if __CUDA_ARCH__>=800
uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p),"l"(pol));
#else
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w):"l"(p));
#endif
return r;}__device__ __forceinline__ void ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void mma_bf16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(sel));
""" + _SHARED_MG_POOL_CU + r"""__device__ __forceinline__ void decode8(uint32_t lw0,uint32_t lw1,uint32_t nw,uint32_t base4,uint32_t*r){uint32_t ha=lop3_sel(nw&0x07070707u,nw<<4,0x80808080u)+base4;uint32_t hb=lop3_sel((nw>>4)&0x07070707u,nw,0x80808080u)+base4;r[0]=prmt(lw0,ha,0x5140);r[1]=prmt(lw0,ha,0x7362);r[2]=prmt(lw1,hb,0x5140);r[3]=prmt(lw1,hb,0x7362);}template<typename T>__device__ __forceinline__ T cvt_out(float v);template<>__device__ __forceinline__ float cvt_out<float>(float v){return v;}template<>__device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v){return __float2bfloat16_rn(v);}
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
@@MBAR@@
__device__ __noinline__ void okc_spin_trap(){asm volatile("trap;");}__device__ __forceinline__ void okc_spin_ge(const int*p,int target,int ns){for(unsigned it=0;;++it){if(*((volatile const int*)p)-target>=0)return;if(ns>0)__nanosleep(ns);if(it>=(1u<<24))okc_spin_trap();}}
@@BODY@@
"""
bfp_MBAR_HELPERS=r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
#if __CUDA_ARCH__ >= 900
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#else
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#endif
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
#else
  mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v86y = v86r + bf16_proj v131's hints): weight streams are read once per call -> evict_first; x tiles
// are re-read by every CTA -> evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef()) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
#endif
"""
bfp_WG_HELPERS=r"""
// ---------------------------------------------------------------- wgmma helpers (sm_90a)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;       // SBO
  d |= (uint64_t)1 << 62;                 // 128B swizzle
  return d;
}
"""
bfp_MAP_SRC=r"""#include <cudaTypedefs.h>
#include <cstring>
#if defined(__CUDA_ARCH__)&&__CUDA_ARCH__>=900
__device__ __forceinline__ void tma_load_2d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"::"r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1):"memory");}__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,uint64_t pol){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"::"r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"l"(pol):"memory");}__device__ __forceinline__ void tma_load_3d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,int c2){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"::"r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"r"(c2),"l"(l2_pol_el()):"memory");}
#endif
static PFN_cuTensorMapEncodeTiled_v12000 get_encode(){static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;if(!fn){cudaDriverEntryPointQueryResult q;void*p=nullptr;cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);TORCH_CHECK(p!=nullptr,"cuTensorMapEncodeTiled not found");fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);}return fn;}static CUtensorMap make_map_x3d(const void*ptr,uint64_t m,uint64_t k,uint32_t box_rows,uint32_t units){CUtensorMap mp;cuuint64_t dims[3]={64,m,k/64};cuuint64_t strides[2]={k*2,128};cuuint32_t box[3]={64,box_rows,units};cuuint32_t estr[3]={1,1,1};CUresult r=get_encode()(&mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,estr,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
return mp;}static CUtensorMap make_map_2d(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows){CUtensorMap m;cuuint64_t dims[2]={cols,rows};cuuint64_t strides[1]={cols*2};cuuint32_t box[2]={64,box_rows};cuuint32_t estr[2]={1,1};CUresult r=get_encode()(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,estr,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;}
"""
bfp_SK2_SRC=r"""#ifndef SK2_DELAY_ESC
#define SK2_DELAY_ESC 0
#endif
#if SK2_DELAY_ESC
#else
#define SK2_WAIT(bar,par)mbar_wait_sleep((bar),(par))
#endif
// stream serialization and issue the first N weight stages before griddepcontrol.wait (set by sk2_set_pdl)
static int g_sk2_pdl=0;void sk2_set_pdl(int64_t n){g_sk2_pdl=(int)n;}
#ifndef SK2_DIAG
#define SK2_DIAG 0
#endif
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,bool COMP,bool HL,int NACC,int CL,typename OutT,bool PK,bool FUSE>__global__ void __launch_bounds__((NWR*WSK+1+(COMP?(NSTAGE>=4?4:NSTAGE):1))*32,1)sk2_kernel(const __grid_constant__ CUtensorMap xmap,const uint8_t*__restrict__ Ws,const __nv_bfloat16*__restrict__ x,OutT*__restrict__ out,const int2*__restrict__ ptab,int pmax,uint32_t base4,int M,int N,int K,int dg,unsigned long long*__restrict__ dbg,const uint8_t*__restrict__ Wsr,float*__restrict__ outr,
           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
#if __CUDA_ARCH__>=900
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
auto gtime=[](){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;};const unsigned other_cta=CL>1?1u:gridDim.x/2;const bool trace=(dgv&32)&&dbg!=nullptr&&(blockIdx.x==0||blockIdx.x==other_cta);unsigned long long*tr=trace?dbg+(blockIdx.x==0?0:4096):nullptr;const unsigned long long t_start=(dgv&32)?gtime():0ull;if(trace&&threadIdx.x==0)tr[0]=t_start;constexpr int NW=NWR*WSK;constexpr int NC=NW*32;constexpr int R=NWR*NT*8;constexpr int UPS=WSK*UPW;constexpr int TU=COMP?768:(HL?2048:1024);constexpr int WBY=NW*UPW*NT*TU;constexpr int XT=TOKR*128;constexpr int XBY=UPS*XT;constexpr int SST=((XBY+WBY)+1023)&~1023;constexpr int TOKS=16*MT;constexpr int RP=R+((40-(R%32))%32);constexpr int CP=R+1;extern __shared__ __align__(1024)unsigned char smem_raw[];const uint32_t sraw=(uint32_t)__cvta_generic_to_shared(smem_raw);const uint32_t sbase=(sraw+1023u)&~1023u;unsigned char*gbase=smem_raw+(sbase-sraw);const uint32_t bars=sbase+NSTAGE*SST;const uint32_t full0=bars,empty0=bars+8*NSTAGE,pbar=bars+16*NSTAGE,cbar=pbar+8,qbar=pbar+16;constexpr int NESC=COMP?(NSTAGE>=4?4:NSTAGE):1;static_assert(NESC<=NSTAGE,"sk2: escape warps need NESC <= NSTAGE");float*corr=reinterpret_cast<float*>(gbase+NSTAGE*SST+16*NSTAGE+32);constexpr int CSZ=(TOKS*CP+3)&~3;float*peer=corr+NESC*CSZ;int2*ptab_s=reinterpret_cast<int2*>(peer+(CL>1?(CL-1)*WSK*TOKS*RP:0));const uint32_t zrow=(uint32_t)__cvta_generic_to_shared(ptab_s+pmax);const int Mb=PK?M:TOKR;const uint32_t XU=(uint32_t)Mb*128u;const uint32_t XBYr=UPS*XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int cta=blockIdx.x/CL,crank=CL>1?(int)(blockIdx.x%CL):0;const int tst=K/(UPS*64);const int gs0=(crank*tst)/CL;const int nst=((crank+1)*tst)/CL-gs0;const uint8_t*wsrc=Ws+(size_t)cta*WBY;const size_t wstride=(size_t)(gridDim.x/CL)*WBY;
  // FUSE (pooler + router in one launch): after its pooler stages every CTA streams one router piece: 8 router rows
constexpr int NSTR=FUSE?4:0;constexpr int WBYR=NW*2048;static_assert(!FUSE||(COMP&&CL==1&&UPW==1&&UPS==8&&WBYR<=WBY),"sk2 fused: pooler-like config only");const int rt=cta>>2,rq=cta&3;const uint8_t*wsr=FUSE?Wsr+(size_t)rt*WBYR:nullptr;const int nstt=nst+NSTR;const int P=(CL==1&&pdl>0)?min(pdl,min(NSTAGE,nst)):1;
  if (tid == 0) {
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");mbar_init(full0,1);
    if constexpr (CL == 1)   // PDL: the first P stages' weights go out before the wait; their barriers first
for(int i=1;i<P;++i)mbar_init(full0+8*i,1);if constexpr(CL>1){mbar_init(empty0,NW+(COMP?NESC:0));for(int i=1;i<NSTAGE;++i){mbar_init(full0+8*i,1);mbar_init(empty0+8*i,NW+(COMP?NESC:0));}
      mbar_init(pbar, 1);
mbar_init(cbar,32*NESC);mbar_init(qbar,1);if(crank==0)mbar_expect_tx(qbar,(CL-1)*NC*MT*NT*16);}
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // weights never depend on the previous kernel: under PDL (pdl > 0) they stream while it finishes; x (its output)
for(int st=0;st<P;++st){mbar_expect_tx(full0+8*st,((dgv&4)?0:XBYr)+WBY);bulk_g2s(sbase+st*SST+XBY,wsrc+(size_t)(gs0+st)*wstride,WBY,full0+8*st);}
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
for(int st=0;st<P;++st)tma_load_3d(sbase+st*SST,&xmap,full0+8*st,0,0,(gs0+st)*UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
mbar_init(empty0,NW+(COMP?NESC:0));for(int i=1;i<NSTAGE;++i){if(i>=P)mbar_init(full0+8*i,1);mbar_init(empty0+8*i,NW+(COMP?NESC:0));}if(!COMP)mbar_init(pbar,1);mbar_init(cbar,32*NESC);mbar_init(qbar,1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}}if(tid>=32&&tid<64)reinterpret_cast<uint32_t*>(ptab_s+pmax)[tid-32]=0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
if constexpr(CL>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if(warp==NW){if(lane==0){for(int st=P;st<nstt;++st){const int slot=st%NSTAGE;if(st>=NSTAGE)SK2_WAIT(empty0+8*slot,((st/NSTAGE)-1)&1);if(trace)tr[16+3*st]=gtime();const uint32_t s0=sbase+slot*SST;if(!FUSE||st<nst){mbar_expect_tx(full0+8*slot,((dgv&4)?0:XBYr)+WBY);bulk_g2s(s0+XBY,wsrc+(size_t)(gs0+st)*wstride,WBY,full0+8*slot);if(!(dgv&4))tma_load_3d(s0,&xmap,full0+8*slot,0,0,(gs0+st)*UPS);
} else {
const int gsr=rq*NSTR+(st-nst);mbar_expect_tx(full0+8*slot,XBYr+WBYR);bulk_g2s(s0+XBY,wsr+(size_t)gsr*(32*WBYR),WBYR,full0+8*slot);tma_load_3d(s0,&xmap,full0+8*slot,0,0,gsr*UPS);}}}
    __syncwarp();
if constexpr(CL>1)asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    return;
}if(warp>=NW+1){const int ew=warp-(NW+1);if(COMP){float*cr=corr+ew*CSZ;for(int i=lane;i<TOKS*CP;i+=32)cr[i]=0.f;mbar_wait_sleep(pbar,0);const int cnt=ptab_s[0].x;constexpr int KST=UPS*64;int pe=1;for(int st=0;st<nstt;++st){const int slot=st%NSTAGE;
        if (FUSE && st >= nst) {   // router stages: nothing to correct, only the slot hand-back (in order, as below)
SK2_WAIT(full0+8*slot,(st/NSTAGE)&1);
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);   // every escape warp hands every stage back
          continue;
}const int kbeg=(gs0+st)*KST,kend=kbeg+KST;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
SK2_WAIT(full0+8*slot,(st/NSTAGE)&1);if((st%NESC)!=ew){while(pe<=cnt&&(ptab_s[pe].x&0xFFFF)<kend)++pe;
          __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
          continue;
}const unsigned char*xs=gbase+slot*SST;while(pe<=cnt){const int2 e=ptab_s[pe];const int kk=e.x&0xFFFF;if(kk>=kend)break;if(lane<M&&kk>=kbeg){const int kl=kk-kbeg,u=kl>>6,kc=kl&63;const __nv_bfloat16 v=*reinterpret_cast<const __nv_bfloat16*>(xs+u*XU+lane*128+(((kc>>3)^((u*Mb+lane)&7))<<4)+(kc&7)*2);cr[lane*CP+(e.x>>16)]+=__int_as_float(e.y)*__bfloat162float(v);}++pe;}
        __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
}}mbar_arrive(cbar);
    __syncwarp();
if constexpr(CL>1)asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    return;
}const int wr=warp/WSK,wk=warp%WSK;const int g=lane>>2,t4=lane&3;const int q=lane>>3;const int chi=q>>1;int trow[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)trow[mt]=TOKR>=16?mt*16+(lane&7)+8*(q&1):(lane&7);float acc[NACC][MT][NT][4];
#pragma unroll
for(int c=0;c<NACC;++c)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt)acc[c][mt][nt][0]=acc[c][mt][nt][1]=acc[c][mt][nt][2]=acc[c][mt][nt][3]=0.f;for(int st=0;st<nst;++st){const int slot=st%NSTAGE;mbar_wait(full0+8*slot,(st/NSTAGE)&1);if(trace&&warp==0&&lane==0)tr[16+3*st+1]=gtime();const uint32_t s0=sbase+slot*SST;if(dgv&2){__syncwarp();if(lane==0)mbar_arrive(empty0+8*slot);continue;}
#pragma unroll
for(int uu=0;uu<UPW;++uu){const int ui=wk*UPW+uu;const uint32_t xt=s0+ui*XU;const uint32_t wb=s0+XBY+(warp*UPW+uu)*NT*TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
uint4 lw[NT];uint2 cw[NT];uint32_t b[NT][8];uint32_t bl[HL?NT:1][8];
#pragma unroll
for(int nt=0;nt<NT;++nt){if constexpr(COMP){asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(lw[nt].x),"=r"(lw[nt].y),"=r"(lw[nt].z),"=r"(lw[nt].w):"r"(wb+nt*TU+lane*16));asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(cw[nt].x),"=r"(cw[nt].y):"r"(wb+nt*TU+512+lane*8));
        } else {
const uint32_t a0=wb+nt*TU+lane*32;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(b[nt][0]),"=r"(b[nt][1]),"=r"(b[nt][2]),"=r"(b[nt][3]):"r"(a0));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(b[nt][4]),"=r"(b[nt][5]),"=r"(b[nt][6]),"=r"(b[nt][7]):"r"(a0+16));if constexpr(HL){asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bl[nt][0]),"=r"(bl[nt][1]),"=r"(bl[nt][2]),"=r"(bl[nt][3]):"r"(a0+1024));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bl[nt][4]),"=r"(bl[nt][5]),"=r"(bl[nt][6]),"=r"(bl[nt][7]):"r"(a0+1040));}}}uint32_t a[4][MT][4];if(dgv&16){
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)a[j][mt][0]=a[j][mt][1]=a[j][mt][2]=a[j][mt][3]=0x3f803f80u;
      } else {
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)ldsm_x4((PK&&trow[mt]>=M)?zrow:xt+trow[mt]*128+(((2*j+chi)^((ui*Mb+trow[mt])&7))<<4),a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3]);}if(UPW==1&&uu==0){
#if OKC_SK2RF
        // (team AkshitPareek, OKC_SK2RF) WAR-safe: the arrive's address depends on every value loaded from the slot
uint32_t rf_dep=0;
#pragma unroll
for(int nt=0;nt<NT;++nt){if constexpr(COMP){rf_dep^=lw[nt].x^lw[nt].y^lw[nt].z^lw[nt].w^cw[nt].x^cw[nt].y;
          } else {
#pragma unroll
for(int i=0;i<8;++i)rf_dep^=b[nt][i];if constexpr(HL){
#pragma unroll
for(int i=0;i<8;++i)rf_dep^=bl[nt][i];}}}
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)rf_dep^=a[j][mt][0]^a[j][mt][1]^a[j][mt][2]^a[j][mt][3];rf_dep&=(uint32_t)M>>31;if constexpr(OKC_SK2RF>=2&&MT!=1){rf_dep=(OKC_SK2RF==3&&OKC_SK2RF_V==1)?(a[3][MT-1][0]&((uint32_t)M>>31)):0u;}if constexpr(!(OKC_SK2RF==3&&OKC_SK2RF_V==2&&MT!=1)){
          __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot+rf_dep);}
#else
#endif
}if constexpr(COMP){
#pragma unroll
for(int nt=0;nt<NT;++nt){decode8(lw[nt].x,lw[nt].y,cw[nt].x,base4,&b[nt][0]);decode8(lw[nt].z,lw[nt].w,cw[nt].y,base4,&b[nt][4]);}}if(dgv&8){const int nh=0;
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int nt=0;nt<NT;++nt){if(j<nh)mma_bf16(acc[j%NACC][0][nt],a[j][0][0],a[j][0][1],a[j][0][2],a[j][0][3],b[nt][2*j],b[nt][2*j+1]);else acc[j%NACC][0][nt][0]+=__uint_as_float((b[nt][2*j]^b[nt][2*j+1])&a[j][0][0]&0x007fffffu);}
        continue;
}
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){constexpr int HM=HL?2:1;mma_bf16(acc[((uu*4+j)*HM)%NACC][mt][nt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],b[nt][2*j],b[nt][2*j+1]);if constexpr(HL)mma_bf16(acc[((uu*4+j)*HM+1)%NACC][mt][nt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bl[nt][2*j],bl[nt][2*j+1]);}
}if(UPW>1){
      __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);}if(trace&&warp==0&&lane==0)tr[16+3*st+2]=gtime();}
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue
if constexpr(FUSE){float accr[2][MT][4];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int mt=0;mt<MT;++mt)accr[h][mt][0]=accr[h][mt][1]=accr[h][mt][2]=accr[h][mt][3]=0.f;for(int st=nst;st<nstt;++st){const int slot=st%NSTAGE;mbar_wait(full0+8*slot,(st/NSTAGE)&1);const uint32_t s0=sbase+slot*SST;const int ui=wk;const uint32_t xt=s0+ui*XU;const uint32_t a0=s0+XBY+warp*2048+lane*32;uint32_t bh[8],bo[8];asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bh[0]),"=r"(bh[1]),"=r"(bh[2]),"=r"(bh[3]):"r"(a0));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bh[4]),"=r"(bh[5]),"=r"(bh[6]),"=r"(bh[7]):"r"(a0+16));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bo[0]),"=r"(bo[1]),"=r"(bo[2]),"=r"(bo[3]):"r"(a0+1024));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bo[4]),"=r"(bo[5]),"=r"(bo[6]),"=r"(bo[7]):"r"(a0+1040));uint32_t a[4][MT][4];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)ldsm_x4((PK&&trow[mt]>=M)?zrow:xt+trow[mt]*128+(((2*j+chi)^((ui*Mb+trow[mt])&7))<<4),a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3]);
#if OKC_SK2RF
{uint32_t rf_dep=0;
#pragma unroll
for(int i=0;i<8;++i)rf_dep^=bh[i]^bo[i];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)rf_dep^=a[j][mt][0]^a[j][mt][1]^a[j][mt][2]^a[j][mt][3];rf_dep&=(uint32_t)M>>31;
        __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot+rf_dep);}
#else
#endif
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt){mma_bf16(accr[0][mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bh[2*j],bh[2*j+1]);mma_bf16(accr[1][mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bo[2*j],bo[2*j+1]);}}if constexpr(COMP)mbar_wait(cbar,0);named_bar(1,NC);float*redr=reinterpret_cast<float*>(gbase);
#pragma unroll
for(int mt=0;mt<MT;++mt){const int row=2*t4,tok=mt*16+g;redr[(wk*TOKS+tok)*8+row]=accr[0][mt][0]+accr[1][mt][0];redr[(wk*TOKS+tok)*8+row+1]=accr[0][mt][1]+accr[1][mt][1];redr[(wk*TOKS+tok+8)*8+row]=accr[0][mt][2]+accr[1][mt][2];redr[(wk*TOKS+tok+8)*8+row+1]=accr[0][mt][3]+accr[1][mt][3];}named_bar(1,NC);float*pp=part+((size_t)rt*4+rq)*32*8;for(int i=tid;i<TOKS*8;i+=NC){float v=0.f;
#pragma unroll
for(int w=0;w<WSK;++w)v+=redr[(w*TOKS+(i>>3))*8+(i&7)];__stcg(pp+i,v);}named_bar(1,NC);__shared__ int s_rlast;
    if (tid == 0) {
int old;asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;":"=r"(old):"l"(rcnt+rt):"memory");s_rlast=(old&3)==3;if(s_rlast)asm volatile("fence.acq_rel.gpu;":::"memory");}named_bar(1,NC);if(s_rlast){const float*pr=part+(size_t)rt*4*32*8;for(int i=tid;i<M*8;i+=NC){const float v=__ldcg(pr+i)+__ldcg(pr+256+i)+__ldcg(pr+512+i)+__ldcg(pr+768+i);outr[(size_t)(i>>3)*256+rt*8+(i&7)]=v;}}named_bar(1,NC);}if(trace&&lane==0)tr[1+warp]=gtime();if(dgv&1){if(acc[0][0][0][0]==1.2345e-30f)out[tid]=cvt_out<OutT>(acc[NACC-1][0][0][1]);
    return;
}if constexpr(COMP)mbar_wait(cbar,0);if(CL>1&&crank>0){asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
const uint32_t peer_l=(uint32_t)__cvta_generic_to_shared(peer+(crank-1)*WSK*TOKS*RP);uint32_t peer_r,qbar_r;asm volatile("mapa.shared::cluster.u32 %0, %1, 0;":"=r"(peer_r):"r"(peer_l));asm volatile("mapa.shared::cluster.u32 %0, %1, 0;":"=r"(qbar_r):"r"(qbar));
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){const int row=(wr*NT+nt)*8+2*t4;const int tok=mt*16+g;float v[4];
#pragma unroll
for(int e=0;e<4;++e){v[e]=acc[0][mt][nt][e];
#pragma unroll
for(int c=1;c<NACC;++c)v[e]+=acc[c][mt][nt][e];}if(COMP&&wk==0){v[0]+=corr[tok*CP+row];v[1]+=corr[tok*CP+row+1];if(tok+8<32){v[2]+=corr[(tok+8)*CP+row];v[3]+=corr[(tok+8)*CP+row+1];}}const uint32_t a0=peer_r+(uint32_t)(((wk*TOKS+tok)*RP+row)*4);asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"::"r"(a0),"r"(__float_as_uint(v[0])),"r"(__float_as_uint(v[1])),"r"(qbar_r):"memory");asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"::"r"(a0+8*RP*4),"r"(__float_as_uint(v[2])),"r"(__float_as_uint(v[3])),"r"(qbar_r):"memory");}if(trace&&tid==0)tr[15]=gtime();
    return;
}named_bar(1,NC);if(trace&&tid==0)tr[9]=gtime();
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){const int row=(wr*NT+nt)*8+2*t4;const int tok=mt*16+g;float*r0=red+(wk*TOKS+tok)*RP+row;float v[4];
#pragma unroll
for(int e=0;e<4;++e){v[e]=acc[0][mt][nt][e];
#pragma unroll
for(int c=1;c<NACC;++c)v[e]+=acc[c][mt][nt][e];}if(trace&&mt==0&&nt==0){asm volatile(""::"f"(v[0]),"f"(v[1]),"f"(v[2]),"f"(v[3]));if(tid==0)tr[12]=gtime();}*reinterpret_cast<float2*>(r0)=make_float2(v[0],v[1]);*reinterpret_cast<float2*>(r0+8*RP)=make_float2(v[2],v[3]);}if(trace&&tid==0)tr[11]=gtime();named_bar(1,NC);if(trace&&tid==0)tr[10]=gtime();if(trace&&tid==0)tr[13]=gtime();if constexpr(CL>1){asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");mbar_wait_cluster(qbar,0);}if(trace&&tid==0)tr[14]=gtime();constexpr int R4=R/4;for(int idx=tid;idx<R4*M;idx+=NC){const int tt=idx/R4,row=(idx-tt*R4)*4;float4 v=make_float4(0.f,0.f,0.f,0.f);if constexpr(COMP){
#pragma unroll
for(int c=0;c<NESC;++c){v.x+=corr[c*CSZ+tt*CP+row];v.y+=corr[c*CSZ+tt*CP+row+1];v.z+=corr[c*CSZ+tt*CP+row+2];v.w+=corr[c*CSZ+tt*CP+row+3];}}
#pragma unroll
for(int w=0;w<WSK;++w){const float4 p=*reinterpret_cast<const float4*>(red+(w*TOKS+tt)*RP+row);v.x+=p.x;v.y+=p.y;v.z+=p.z;v.w+=p.w;
#pragma unroll
for(int c=0;c<CL-1;++c){const float4 q=*reinterpret_cast<const float4*>(peer+((c*WSK+w)*TOKS+tt)*RP+row);v.x+=q.x;v.y+=q.y;v.z+=q.z;v.w+=q.w;}}OutT*o=out+(size_t)tt*N+cta*R+row;if constexpr(sizeof(OutT)==4){*reinterpret_cast<float4*>(o)=v;
    } else {
 __nv_bfloat162 lo=__floats2bfloat162_rn(v.x,v.y),hi=__floats2bfloat162_rn(v.z,v.w);uint2 pk;pk.x=*reinterpret_cast<uint32_t*>(&lo);pk.y=*reinterpret_cast<uint32_t*>(&hi);*reinterpret_cast<uint2*>(o)=pk;}}if(trace&&tid==0)tr[15]=gtime();
  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time
unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));dbg[8192+3*cta]=smid;dbg[8192+3*cta+1]=t_start;dbg[8192+3*cta+2]=gtime();}
#endif
}template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,bool COMP,bool HL,int NACC,int CL,typename OutT,bool FUSE=false>static void launch_sk2(const at::Tensor&Ws,const at::Tensor&x,at::Tensor&out,const at::Tensor&ptab,int64_t pmax,int64_t base4,int M,int N,int K,int64_t dg,unsigned long long*dbg,const uint8_t*wsr=nullptr,float*outr=nullptr,float*part=nullptr,int*rcnt=nullptr){constexpr int NW=NWR*WSK;constexpr int R=NWR*NT*8;constexpr int UPS=WSK*UPW;constexpr int TU=COMP?768:(HL?2048:1024);constexpr int WBY=NW*UPW*NT*TU;constexpr int XBY=UPS*TOKR*128;constexpr int SST=((XBY+WBY)+1023)&~1023;constexpr int TOKS=16*MT;constexpr int RP=R+((40-(R%32))%32);constexpr int CP=R+1;constexpr int NESC=COMP?(NSTAGE>=4?4:NSTAGE):1;const size_t smem=1024+(size_t)NSTAGE*SST+16*NSTAGE+32+(size_t)NESC*((TOKS*CP+3)&~3)*4+(CL>1?(size_t)(CL-1)*WSK*TOKS*RP*4:0)+(size_t)pmax*8+128;auto go=[&](auto pkc){constexpr bool PK=decltype(pkc)::value;auto kern=sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,COMP,HL,NACC,CL,OutT,PK,FUSE>;static bool attr_done=false;if(!attr_done){int dev=0,optin=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&optin,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,kern);cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,optin-(int)fa.sharedSizeBytes);attr_done=true;}CUtensorMap xm=make_map_x3d(x.data_ptr(),(uint64_t)M,(uint64_t)K,PK?(uint32_t)M:(uint32_t)TOKR,UPS);const uint8_t*wsp=reinterpret_cast<const uint8_t*>(Ws.data_ptr());const __nv_bfloat16*xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());OutT*op=reinterpret_cast<OutT*>(out.data_ptr());const int2*tp=reinterpret_cast<const int2*>(ptab.data_ptr());const int pdl=g_sk2_pdl;if(CL>1||pdl>0){cudaLaunchConfig_t lc={};lc.gridDim=dim3(N/R*CL);lc.blockDim=dim3((NW+1+NESC)*32);lc.dynamicSmemBytes=smem;lc.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute at_[2];
      int na = 0;
if(CL>1){at_[na].id=cudaLaunchAttributeClusterDimension;at_[na].val.clusterDim.x=CL;at_[na].val.clusterDim.y=1;at_[na].val.clusterDim.z=1;++na;}if(pdl>0){at_[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;at_[na].val.programmaticStreamSerializationAllowed=1;++na;}lc.attrs=at_;
      lc.numAttrs = na;
C10_CUDA_CHECK(cudaLaunchKernelEx(&lc,kern,xm,wsp,xp,op,tp,(int)pmax,(uint32_t)base4,M,N,K,(int)dg,dbg,wsr,outr,part,rcnt,pdl));
    } else {
kern<<<N/R,(NW+1+NESC)*32,smem,at::cuda::getCurrentCUDAStream()>>>(xm,wsp,xp,op,tp,(int)pmax,(uint32_t)base4,M,N,K,(int)dg,dbg,wsr,outr,part,rcnt,0);C10_CUDA_KERNEL_LAUNCH_CHECK();}};if(TOKR==8||M<TOKR)go(std::true_type{});else go(std::false_type{});}void sk2f(at::Tensor Ws,at::Tensor Wsr,at::Tensor x,at::Tensor out,at::Tensor outr,at::Tensor ptab,int64_t pmax,int64_t base4,at::Tensor part,at::Tensor rcnt,int64_t M,int64_t tokr){
  @@SK2F_DISPATCH@@
TORCH_CHECK(false,"sk2f: no config");}void sk2(at::Tensor Ws,at::Tensor x,at::Tensor out,at::Tensor ptab,int64_t pmax,int64_t base4,int64_t M,int64_t N,int64_t K,int64_t cfg,int64_t tokr,int64_t dg,at::Tensor dbgt){unsigned long long*dbg=dbgt.numel()>=8192+3*1024?reinterpret_cast<unsigned long long*>(dbgt.data_ptr()):nullptr;
  @@SK2_DISPATCH@@
TORCH_CHECK(false,"sk2: no config");}
"""
bfp_SK2_CONFIGS= [
 ('o32h_r100','o',8192,32,2,2,2,2,1,1),
 ('o8h_r88','o',8192,32,4,1,4,1,2,1),
 ('pooler','pooler',4096,32,4,1,8,1,2,1),
 ('pooler32_r144','pooler',4096,32,2,2,2,2,1,1),
 ('pooler8h_r72','pooler',4096,16,1,2,2,4,1,1),
 ('qkv16_r176','qkv_gate',2304,24,3,1,4,2,1,1),
 ('qkv32_r208','qkv_gate',2304,24,3,1,4,2,1,1),
 ('qkv8_r176','qkv_gate',2304,24,3,1,4,2,1,1),
 ('router','router',256,8,1,1,8,1,4,3),
 ('slice8_r192','unpooler',1024,8,1,1,8,2,2,1),
 ('unpooler16h_r100','unpooler',8192,32,4,1,4,1,2,1),
 ('unpooler32_r144','unpooler',8192,64,4,2,2,2,1,1),
 ]
bfp_SK2_K= {"pooler":8192,"unpooler":4096,"o":1024,"qkv_gate":8192,"router":8192}
def bfp__sk2_tokr(m):
 return 8 if m<=8 else 16 if m<=16 else 32
def bfp__sk2_geom(cfg,tokr):
 name,layer,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
 hl=layer=="router"
 tu=2048 if hl else 768
 ups=WSK*UPW
 wby=NWR*WSK*UPW*NT*tu
 xby=ups*tokr*128
 sst= (xby+wby+1023)//1024*1024
 nst=-(-(bfp_SK2_K[layer]// (ups*64))//CL)
 mt=2 if tokr==32 else 1
 toks=16*mt
 cp=R+1
 nesc=4 if not hl else 1
 rp=R+ ((40- (R%32))%32)
 extra= (1024+16*16+32+nesc* ((toks*cp+3)//4*4)*4+ ((CL-1)*WSK*toks*rp*4 if CL>1 else 0)
 +64*8+128)
 cap=200
 tail=name.rsplit("_r",1)
 if len(tail)==2 and tail[1].isdigit():
  cap=int(tail[1])
 ring=min(cap*1024,232448-extra)
 nstage=max(2,min(16,nst,ring//sst))
 return hl,nstage
def bfp_sk2_tileunits(w):
 n,k=w.shape
 t=w.view(n//8,8,k//64,4,2,4,2)
 return t.permute(0,2,1,5,3,4,6).reshape(n//8,k//64,32,16)
def bfp_sk2_compress(w):
 n,k=w.shape
 tu=bfp_sk2_tileunits(w)
 bits=tu.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 hi=bits>>8
 low=bits&0xFF
 e71=hi&0x7F
 sign=hi>>7
 hist=torch.bincount(e71.flatten(),minlength=128)
 win=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(win.argmax())
 o= (e71-base).clamp(0,7)
 code= (sign<<3)|o
 esc= (e71<base)| (e71>base+7)
 if int(esc.sum())>n*k//200:
  return None
 T,U=n//8,k//64
 c8=code.to(torch.uint8)
 w0=c8[...,0:4]| (c8[...,4:8]<<4)
 w1=c8[...,8:12]| (c8[...,12:16]<<4)
 codes=torch.cat([w0,w1],dim=-1)
 packed=torch.cat([low.to(torch.uint8).reshape(T,U,512),codes.reshape(T,U,256)],dim=-1).contiguous()
 idx=esc.nonzero()
 dec_bits= ((((sign<<7)| (base+o))<<8)|low)[esc]
 wdec=dec_bits.to(torch.int16).view(torch.bfloat16).float()
 wtrue=tu[esc].float()
 delta=wtrue-wdec
 if not bool(((wdec+delta)==wtrue).all()):
  return None
 lane,v=idx[:,2],idx[:,3]
 rows=idx[:,0]*8+ (lane>>2)
 cols=idx[:,1]*64+16* (v>>2)+8* ((v>>1)&1)+2* (lane&3)+ (v&1)
 return {"packed":packed,"base4":base*0x01010101,"rows":rows,"cols":cols,"delta":delta.contiguous()}
def bfp_sk2_stream(tub,n_cfg,R,NT,NWR,WSK,UPW):
 dev=tub.device
 U=tub.shape[1]
 ups=WSK*UPW
 ar=lambda v:torch.arange(v,device=dev)
 s=ar(U//ups).view(-1,1,1,1,1)
 c=ar(n_cfg//R).view(1,-1,1,1,1)
 w=ar(NWR*WSK).view(1,1,-1,1,1)
 uu=ar(UPW).view(1,1,1,-1,1)
 nt=ar(NT).view(1,1,1,1,-1)
 tile=c* (R//8)+ (w//WSK)*NT+nt
 unit=s*ups+ (w%WSK)*UPW+uu
 return tub[tile,unit].contiguous()
def bfp_sk2_table(comp,n_cfg,R):
 dev=comp["rows"].device
 rows,cols,delta=comp["rows"],comp["cols"],comp["delta"]
 keep=rows<n_cfg
 rows,cols,delta=rows[keep],cols[keep],delta[keep]
 ncta=n_cfg//R
 cta=rows//R
 counts=torch.bincount(cta,minlength=ncta)
 pmax=int(counts.max().item())+1 if rows.numel()else 1
 pmax+=pmax%2
 order=torch.argsort(cta.long()*65536+cols.long())
 cta,rows,cols,delta=cta[order],rows[order],cols[order],delta[order]
 start=torch.zeros(ncta+1,dtype=torch.long,device=dev)
 start[1:]=torch.cumsum(counts,0)
 slot=torch.arange(cta.numel(),device=dev)-start[cta]+1
 tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=dev)
 tab[:,0,0]=counts.to(torch.int32)
 tab[cta,slot,0]= (((rows%R)<<16)|cols).to(torch.int32)
 tab[cta,slot,1]=delta.view(torch.int32)
 return tab.contiguous(),pmax
bfp_SK2_SRC="#define OKC_SK2RF 3\n#define OKC_SK2RF_V 1\n"+bfp_SK2_SRC
PJ_ROUTE= {("o",8):"o8h_r88", ("unpooler",8):"slice8_r192", ("qkv_gate",16):"qkv16_r176", ("qkv_gate",32):"qkv32_r208", ("o",32):"o32h_r100",
 ("pooler",16):"pooler", ("pooler",32):"pooler32_r144",
 ("unpooler",16):"unpooler16h_r100", ("unpooler",32):"unpooler32_r144"}
PJ_PDL_N=2
_PJ_EXT= []
_PJ_ST= {}
_PJ_CPP= ("#include <torch/extension.h>\n"
 "void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,"
 " int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);\n"
 "void sk2_set_pdl(int64_t n);\n")
def _pj_cfg_index(layer,name):
 for ci,cfg in enumerate(bfp_SK2_CONFIGS):
  if cfg[0]==name and cfg[1]==layer:
   return ci
 raise KeyError(name)
def _pj_src():
 lines= []
 for (layer,tokr),name in sorted(PJ_ROUTE.items()):
  ci=_pj_cfg_index(layer,name)
  cfg=bfp_SK2_CONFIGS[ci]
  _,_,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  hl,nstage=bfp__sk2_geom(cfg,tokr)
  mt=2 if tokr==32 else 1
  ot="float" if hl else "__nv_bfloat16"
  nacc=1 if (mt==2 and not hl and nstage>=4 and NT==4)else NACC
  lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
 f"{str(not hl).lower()}, {str(hl).lower()}, {nacc}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, "
 f"dg, dbg); return; }}")
 common=bfp_CUDA_SRC.replace("@@MBAR@@",bfp_MBAR_HELPERS).replace("@@BODY@@",bfp_WG_HELPERS)
 return (common+bfp_MAP_SRC+bfp_SK2_SRC.replace("@@SK2_DISPATCH@@","\n  ".join(lines))
 .replace("@@SK2F_DISPATCH@@",""))
def _pj_ext():
 if not _PJ_EXT:
  from torch.utils.cpp_extension import load_inline
  tag="_".join(f"{l[0]}{t}{PJ_ROUTE[(l, t)].split('_')[0]}" for l,t in sorted(PJ_ROUTE))
  _PJ_EXT.append(load_inline(name="pj_sk2_v1_"+tag[:80],cpp_sources=_PJ_CPP,cuda_sources=_pj_src(),
 functions=["sk2","sk2_set_pdl"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,verbose=False))
 return _PJ_EXT[0]
def _pj_prepare(weights,dev):
 comp= {}
 for (layer,tokr),name in sorted(PJ_ROUTE.items()):
  ci=_pj_cfg_index(layer,name)
  _,_,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=bfp_SK2_CONFIGS[ci]
  if layer not in comp:
   comp[layer]=bfp_sk2_compress(weights[layer].contiguous())
  c=comp[layer]
  if c is None:
   continue
  stream=bfp_sk2_stream(c["packed"],n_rows,R,NT,NWR,WSK,UPW)
  tab,pmax=bfp_sk2_table(c,n_rows,R)
  _PJ_ST[(layer,tokr)]= (ci,stream,tab,pmax,c["base4"],n_rows,weights[layer].shape[1])
 _PJ_ST["dummy"]=torch.zeros(2,dtype=torch.int32,device=dev)
def _pj_run(x,layer,tokr,pdl):
 ci,stream,tab,pmax,b4,n_rows,k=_PJ_ST[(layer,tokr)]
 x=x.contiguous()
 m=x.shape[0]
 out=torch.empty((m,n_rows),dtype=torch.bfloat16,device=x.device)
 ext=_pj_ext()
 ext.sk2_set_pdl(PJ_PDL_N if pdl else 0)
 ext.sk2(stream,x,out,tab,pmax,b4,m,n_rows,k,ci,tokr,0,_PJ_ST["dummy"])
 return out
_pj_ldense_prod=_ldense
_pj_prepare_prod=prepare
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 m=x.shape[0]
 if 2<=m<=32 and x.dtype==torch.bfloat16:
  key= (layer,8 if m<=8 else 16 if m<=16 else 32)
  if key in _PJ_ST and (n is None or n==_PJ_ST[key][5]):
   return _pj_run(x,layer,key[1],bool(_LOPTS[0]["pdl"]))
 return _pj_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def prepare(weights):
 state=_pj_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and PJ_ROUTE:
  _PJ_ST.clear()
  t=time.time()
  _pj_ext()
  _pj_prepare(weights,weights["qkv_gate"].device)
  torch.cuda.synchronize()
  pass
 return state
 # Starting configurations credited to Nathen Fernandes's muse_bf16_proj entry; the numbers were re-searched on the
_CL_LT_CPP=r"""// Fernandes's bf16_proj entry (MIT) and re-searched here for our shapes.
#include <torch/extension.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <vector>
#include <array>
#include <set>
#include <algorithm>
static cublasLtHandle_t cl_handle(){static cublasLtHandle_t h=nullptr;if(!h)cublasLtCreate(&h);return h;}struct ClPlan{cublasLtMatmulDesc_t op=nullptr;cublasLtMatrixLayout_t la=nullptr,lb=nullptr,ld=nullptr;int m,n,k,layout,f32;cublasLtMatmulAlgo_t algo{};size_t ws=0;bool have=false;ClPlan(int m_,int n_,int k_,int layout_,int f32_):m(m_),n(n_),k(k_),layout(layout_),f32(f32_){cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);bool row=layout&1,packed=layout>=2;cublasOperation_t ta=(!row&&!packed)?CUBLAS_OP_T:CUBLAS_OP_N;cublasOperation_t tb=(row&&!packed)?CUBLAS_OP_T:CUBLAS_OP_N;cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb));cudaDataType_t dt=f32?CUDA_R_32F:CUDA_R_16BF;if(row){cublasLtMatrixLayoutCreate(&la,CUDA_R_16BF,m,k,k);cublasLtMatrixLayoutCreate(&lb,CUDA_R_16BF,packed?k:n,packed?n:k,packed?n:k);cublasLtMatrixLayoutCreate(&ld,dt,m,n,n);cublasLtOrder_t o=CUBLASLT_ORDER_ROW;for(auto d:{la,lb,ld})cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_ORDER,&o,sizeof(o));
    } else {
cublasLtMatrixLayoutCreate(&la,CUDA_R_16BF,packed?n:k,packed?k:n,packed?n:k);cublasLtMatrixLayoutCreate(&lb,CUDA_R_16BF,k,m,k);cublasLtMatrixLayoutCreate(&ld,dt,n,m,n);}}~ClPlan(){if(op)cublasLtMatmulDescDestroy(op);for(auto d:{la,lb,ld})if(d)cublasLtMatrixLayoutDestroy(d);}static std::vector<int64_t>cfg_of(const cublasLtMatmulAlgo_t&a){std::vector<int64_t>c(9,0);for(int i=0;i<9;++i){size_t w=0;if(i>=7){uint16_t v=0;cublasLtMatmulAlgoConfigGetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)i,&v,sizeof(v),&w);c[i]=v;}else{uint32_t v=0;cublasLtMatmulAlgoConfigGetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)i,&v,sizeof(v),&w);c[i]=v;}}return c;}static bool setc(cublasLtMatmulAlgo_t&a,int i,int64_t val){if(i>=7){uint16_t v=(uint16_t)val;return cublasLtMatmulAlgoConfigSetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)i,&v,sizeof(v))==CUBLAS_STATUS_SUCCESS;}uint32_t v=(uint32_t)val;return cublasLtMatmulAlgoConfigSetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)i,&v,sizeof(v))==CUBLAS_STATUS_SUCCESS;}int64_t check(cublasLtMatmulAlgo_t&a,int64_t max_ws){auto c=cfg_of(a);if(c[2]>1&&c[3]!=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)return-1;if(c[3]!=CUBLASLT_REDUCTION_SCHEME_NONE&&c[3]!=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)return-1;uint64_t flags=0;size_t w=0;if(cublasLtMatmulAlgoCapGetAttribute(&a,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,&flags,sizeof(flags),&w)!=CUBLAS_STATUS_SUCCESS)return-1;if((flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)return-1;if(flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)return-1;cublasLtMatmulHeuristicResult_t r{};if(cublasLtMatmulAlgoCheck(cl_handle(),op,la,lb,ld,ld,&a,&r)!=CUBLAS_STATUS_SUCCESS)return-1;if(r.state!=CUBLAS_STATUS_SUCCESS||(int64_t)r.workspaceSize>max_ws)return-1;return(int64_t)r.workspaceSize;}bool init(cublasLtMatmulAlgo_t&a,int id){return cublasLtMatmulAlgoInit(cl_handle(),CUBLAS_COMPUTE_32F,CUDA_R_32F,CUDA_R_16BF,CUDA_R_16BF,f32?CUDA_R_32F:CUDA_R_16BF,f32?CUDA_R_32F:CUDA_R_16BF,id,&a)==CUBLAS_STATUS_SUCCESS;}int64_t set(std::vector<int64_t>c,int64_t max_ws){cublasLtMatmulAlgo_t a{};if(!init(a,(int)c[0]))return-1;for(int i=1;i<9;++i)if(!setc(a,i,c[i])&&c[i]!=0)return-1;if(cfg_of(a)!=c)return-1;int64_t w=check(a,max_ws);if(w<0)return-1;algo=a;ws=(size_t)w;have=true;return w;}std::vector<std::vector<int64_t>>search(std::vector<int64_t>ids,int64_t max_ws,int64_t wide,std::vector<int64_t>stage_f,std::vector<int64_t>clusters){std::set<std::vector<int64_t>>seen;std::vector<std::vector<int64_t>>out;auto add=[&](cublasLtMatmulAlgo_t&a){auto c=cfg_of(a);if(seen.count(c))return;seen.insert(c);int64_t w=check(a,max_ws);if(w<0)return;c.push_back(w);out.push_back(c);};cublasLtMatmulPreference_t pref;cublasLtMatmulPreferenceCreate(&pref);for(size_t cap:{size_t(0),size_t(1<<20),size_t(8<<20),size_t(32<<20)}){cap=std::min(cap,(size_t)max_ws);cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap));std::vector<cublasLtMatmulHeuristicResult_t>r(128);int cnt=0;if(cublasLtMatmulAlgoGetHeuristic(cl_handle(),op,la,lb,ld,ld,pref,128,r.data(),&cnt)!=CUBLAS_STATUS_SUCCESS)continue;for(int i=0;i<cnt;++i)if(r[i].state==CUBLAS_STATUS_SUCCESS)add(r[i].algo);}cublasLtMatmulPreferenceDestroy(pref);for(auto id:ids){cublasLtMatmulAlgo_t a{};if(!init(a,(int)id))continue;auto caps=[&](cublasLtMatmulAlgoCapAttributes_t at){size_t b=0;cublasLtMatmulAlgoCapGetAttribute(&a,at,nullptr,0,&b);std::vector<uint32_t>v(b/4);if(b)cublasLtMatmulAlgoCapGetAttribute(&a,at,v.data(),b,&b);if(v.empty())v.push_back(0);return v;};uint32_t cmax=0,swz=0;size_t w=0;cublasLtMatmulAlgoCapGetAttribute(&a,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,&cmax,sizeof(cmax),&w);cublasLtMatmulAlgoCapGetAttribute(&a,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,&swz,sizeof(swz),&w);auto tiles=caps(CUBLASLT_ALGO_CAP_TILE_IDS);auto stages=caps(CUBLASLT_ALGO_CAP_STAGES_IDS);std::vector<int>customs;for(int c=0;c<=(int)std::min<uint32_t>(cmax,(uint32_t)wide);++c)customs.push_back(c);for(auto t:tiles)for(auto s:stages)for(auto cl:clusters)for(int cu:customs){if(!stage_f.empty()&&std::find(stage_f.begin(),stage_f.end(),(int64_t)s)==stage_f.end())continue;auto b=a;if(!setc(b,1,t)||!setc(b,6,s))continue;if(cl&&!setc(b,8,cl))continue;if(cu&&!setc(b,5,cu))continue;add(b);}}return out;}int run(int64_t x,int64_t w,int64_t out,int64_t wsp,int64_t stream){if(!have)return-100;const float alpha=1.f,beta=0.f;const void*a=(layout&1)?(const void*)x:(const void*)w;const void*b=(layout&1)?(const void*)w:(const void*)x;return(int)cublasLtMatmul(cl_handle(),op,&alpha,a,la,b,lb,&beta,(void*)out,ld,(void*)out,ld,&algo,(void*)wsp,ws,(cudaStream_t)stream);}int run_cfg(std::vector<int64_t>c,int64_t x,int64_t w,int64_t out,int64_t wsp,int64_t max_ws,int64_t stream){if(set(c,max_ws)<0)return-101;return run(x,w,out,wsp,stream);}};PYBIND11_MODULE(TORCH_EXTENSION_NAME,mod){mod.def("version",[](){return(int64_t)cublasLtGetVersion();});pybind11::class_<ClPlan,std::shared_ptr<ClPlan>>(mod,"Plan").def(pybind11::init<int,int,int,int,int>()).def("set",&ClPlan::set).def("search",&ClPlan::search).def("run",&ClPlan::run).def("run_cfg",&ClPlan::run_cfg).def_readonly("ws",&ClPlan::ws);}
"""
CL_ROUTE= {("qkv_gate",128): (1, [66,80,1,0,0,2,35,0,5]),
 ("qkv_gate",256): (0, [66,124,1,0,0,0,35,0,2]),
 ("o",128): (2, [66,17,1,0,0,4,35,0,2]),
 ("o",256): (0, [66,20,1,0,0,4,35,0,2]),
 ("unpooler",128): (2, [66,18,1,0,0,6,35,0,5]),
 ("unpooler",256): (1, [66,20,1,0,0,4,35,0,2])}
CL_FOLD= {128: (0, [66,134,1,0,0,0,35,0,5]),
 256: (1, [66,183,1,0,0,4,35,0,2])}
_CL_EXT= []
_CL_ST= {}
def _cl_ext():
 if not _CL_EXT:
  from torch.utils.cpp_extension import load_inline
  _CL_EXT.append(load_inline(name="cl_lt_v1",cpp_sources=_CL_LT_CPP,with_cuda=True,
 extra_cflags=["-O3","-std=c++20"],extra_ldflags=["-l:libcublasLt.so.13"],
 verbose=False))
 return _CL_EXT[0]
def _cl_prepare(state,dev):
 _CL_ST.clear()
 ext=_cl_ext()
 gen=torch.Generator(device=dev).manual_seed(91)
 jobs= [((layer,m),state[layer],False,v)for (layer,m),v in CL_ROUTE.items()]
 if "rt_wcat" in state:
  jobs+= [(("fold",m),state["rt_wcat"],True,v)for m,v in CL_FOLD.items()]
 packed= {}
 for key,w,f32, (layout,cfg)in jobs:
  n,k=w.shape
  m=key[1]
  if layout>=2:
   if key[0]not in packed:
    packed[key[0]]=w.t().contiguous()
   wp=packed[key[0]]
  else:
   wp=w
  plan=ext.Plan(m,n,k,layout,int(f32))
  ws=plan.set(list(cfg),64<<20)
  if ws<0:
   pass
   continue
  wsb=torch.empty(max(int(ws),256),dtype=torch.uint8,device=dev)
  x=torch.randn((m,k),generator=gen,device=dev).to(torch.bfloat16)
  out=torch.empty((m,n),dtype=torch.float32 if f32 else torch.bfloat16,device=dev)
  rc=plan.run(x.data_ptr(),wp.data_ptr(),out.data_ptr(),wsb.data_ptr(),torch.cuda.current_stream().cuda_stream)
  ref=torch.mm(x,w.t(),out_dtype=torch.float32)if f32 else torch.mm(x,w.t())
  err=float((out.float()-ref.float()).norm()/ref.float().norm())if rc==0 else 1.0
  if rc!=0 or not err<2e-3:
   pass
   continue
  _CL_ST[key]= (plan,wp,wsb,n,f32)
 pass
def _cl_run(x,key):
 plan,wp,wsb,n,f32=_CL_ST[key]
 x=x.contiguous()
 out=torch.empty((x.shape[0],n),dtype=torch.float32 if f32 else torch.bfloat16,device=x.device)
 rc=plan.run(x.data_ptr(),wp.data_ptr(),out.data_ptr(),wsb.data_ptr(),torch.cuda.current_stream().cuda_stream)
 assert rc==0, f"cl {key} rc={rc}"
 return out
_cl_ldense_prod=_ldense
_cl_rt_pool_route_prod=_rt_pool_route
_cl_prepare_prod=prepare
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 key= (layer,x.shape[0])
 if key in _CL_ST and (n is None or n==_CL_ST[key][3])and x.dtype==torch.bfloat16:
  return _cl_run(x,key)
 return _cl_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def _rt_pool_route(x,state,pdl=1,x16=0,local_start=None):
 key= ("fold",x.shape[0])
 if key not in _CL_ST or not RP_FOLDK[0]or local_start is not None or x16:
  return _cl_rt_pool_route_prod(x,state,pdl,x16,local_start)
 g=_cl_run(x,key)
 ids,w,xn=_rp_route_norm(g,None,state,pdl&1)
 return ids,w,xn,None
def prepare(weights):
 state=_cl_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and (CL_ROUTE or CL_FOLD):
  t=time.time()
  _cl_prepare(state,weights["qkv_gate"].device)
  torch.cuda.synchronize()
  pass
 return state
 # THIRD-PARTY CODE, used under the MIT License: _NP_CU (np_proj.cu) and the np_nf_* packing helpers (np_host.py) are
 #   Copyright (c) 2026 Nathen Fernandes
 #   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 #   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
 #   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
_NP_CU=r"""// np_proj.cu: four of Nathen Fernandes's muse_bf16_proj v18 GEMV kernels (12-bit lossless weights in register-direct
// THIRD-PARTY CODE: from https://github.com/NathenFernandes/muse-bf16-proj (submission.py, v18), MIT License:
// Copyright (c) 2026 Nathen Fernandes
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// The above copyright notice and this permission notice shall be included in all
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// programmatic-stream-serialization launch attribute; the load lambda split into weights / x so the weights of the
// first stages are in flight before the wait; the instance switch generated (@@NP_*_CASES@@); his m=1 router
#ifndef NP_GDC_HELPERS
#define NP_GDC_HELPERS
__device__ __forceinline__ void np_gdc_wait(){asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__ void np_gdc_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
#endif
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define NP_SM2D __device__ __forceinline__
NP_SM2D int4 np_sm2_ldw(const int4*p){int4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_SM2D uint4 np_sm2_ldx(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_SM2D uint32_t np_sm2_lde(const uint32_t*p){uint32_t v;asm volatile("ld.global.nc.u32 %0, [%1];":"=r"(v):"l"(p));return v;}NP_SM2D uint32_t np_sm2_prmt(uint32_t a,uint32_t b,uint32_t s){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(s));
  return d;
}NP_SM2D void np_sm2_mma(float(&c)[4],const uint32_t*a,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
NP_SM2D void np_sm2_dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t*a){const uint32_t cm=C&0x77777777u;const uint32_t hlo=np_sm2_prmt(T0,T1,cm);const uint32_t hhi=np_sm2_prmt(T0,T1,cm>>16);a[0]=np_sm2_prmt(L0,hlo,0x5140u)|((C<<12)&0x80008000u);a[1]=np_sm2_prmt(L0,hlo,0x7362u)|((C<<8)&0x80008000u);a[2]=np_sm2_prmt(L1,hhi,0x5140u)|((C<<4)&0x80008000u);a[3]=np_sm2_prmt(L1,hhi,0x7362u)|(C&0x80008000u);}__device__ __noinline__ void np_sm2_never(void*p){asm volatile("trap;");}NP_SM2D void np_sm2_order_point(int m,void*p){uint32_t t;asm volatile("mov.u32 %0, %%clock;":"=r"(t));if((t&(uint32_t)m)==0x7fffffffu)np_sm2_never(p);}NP_SM2D uint32_t np_sm2_smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}NP_SM2D uint32_t np_sm2_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}NP_SM2D uint32_t np_sm2_mapa(uint32_t a,uint32_t rank){uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(a),"r"(rank));
  return d;
}NP_SM2D void np_sm2_mbar_init(uint32_t bar,uint32_t count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}NP_SM2D void np_sm2_mbar_expect(uint32_t bar,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(tx):"memory");}NP_SM2D void np_sm2_fence_init(){asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}NP_SM2D void np_sm2_cl_arrive(){asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");}NP_SM2D void np_sm2_cl_wait(){asm volatile("barrier.cluster.wait.aligned;":::"memory");}NP_SM2D void np_sm2_st_async4(uint32_t ra,float4 v,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rbar):"memory");}NP_SM2D bool np_sm2_mbar_try(uint32_t bar){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"" selp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar):"memory");return ok!=0;}NP_SM2D uint64_t np_sm2_gtime(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}NP_SM2D void np_sm2_wait_bar(uint32_t bar){if(np_sm2_mbar_try(bar))return;const uint64_t t0=np_sm2_gtime();while(!np_sm2_mbar_try(bar))if(np_sm2_gtime()-t0>20000000ull)__trap();}NP_SM2D void np_sm2_add4(float4&a,const float4&b){a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;}NP_SM2D void np_sm2_store(__nv_bfloat16*p,float v){*p=__float2bfloat16_rn(v);}NP_SM2D void np_sm2_store(float*p,float v){*p=v;}template<int FMT>struct NpSm2Fmt;template<>struct NpSm2Fmt<0>{static constexpr int NL=4,NA=1;};template<>struct NpSm2Fmt<1>{static constexpr int NL=3,NA=1;};template<>struct NpSm2Fmt<2>{static constexpr int NL=8,NA=2;};template<>struct NpSm2Fmt<3>{static constexpr int NL=6,NA=2;};template<int FMT>NP_SM2D void np_sm2_decode(const int4(&w)[NpSm2Fmt<FMT>::NL],uint32_t(&A)[NpSm2Fmt<FMT>::NA*16],uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1){if constexpr(FMT==0||FMT==2){
#pragma unroll
for(int l=0;l<NpSm2Fmt<FMT>::NL;++l){A[4*l+0]=(uint32_t)w[l].x;A[4*l+1]=(uint32_t)w[l].y;A[4*l+2]=(uint32_t)w[l].z;A[4*l+3]=(uint32_t)w[l].w;}
  } else {
#pragma unroll
for(int h=0;h<NpSm2Fmt<FMT>::NA;++h){const int4*u=w+3*h;const uint32_t t0=h?U0:T0,t1=h?U1:T1;np_sm2_dec(u[0].x,u[0].y,u[2].x,t0,t1,A+16*h+0);np_sm2_dec(u[0].z,u[0].w,u[2].y,t0,t1,A+16*h+4);np_sm2_dec(u[1].x,u[1].y,u[2].z,t0,t1,A+16*h+8);np_sm2_dec(u[1].z,u[1].w,u[2].w,t0,t1,A+16*h+12);}}}template<int NR>NP_SM2D void np_sm2_patch(uint32_t(&A)[NR],uint32_t e){const uint32_t reg=(e>>8)&31u;const uint32_t xr=(e&0x7Fu)<<(8+((e>>7)&1u)*16);
#pragma unroll
for(int r=0;r<NR;++r)if(reg==(uint32_t)r)A[r]^=xr;}template<class Emit>NP_SM2D void np_sm2_reduce(const float4*src,int NI,int P,int PSTR,int tid,int nt,Emit emit){for(int idx=tid;idx<NI;idx+=nt){float4 v=make_float4(0.f,0.f,0.f,0.f);for(int p=0;p<P;++p)np_sm2_add4(v,src[(size_t)p*PSTR+idx]);emit(idx,v);}}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int OPT>__global__ void __launch_bounds__(NTMAX)np_sm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* x /* np */, void* __restrict__ outp,
const uint32_t*__restrict__ esc,int m_arg,int N_arg,int K_arg,int WR_arg,int WK_arg,int KU_arg,uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1,int pdl){const int m=CM?CM:m_arg;const int N=CN?CN:N_arg,K=CK?CK:K_arg;const int WR=CWR?CWR:WR_arg,WK=CWK?CWK:WK_arg,KU=CKU?CKU:KU_arg;constexpr int NL=NpSm2Fmt<FMT>::NL,NA=NpSm2Fmt<FMT>::NA;constexpr bool C12=FMT==1||FMT==3;constexpr bool HILO=FMT>=2;constexpr bool NOMMA=DIAG&1,NOX=DIAG&2,NORED=DIAG&4,RO=DIAG&8,EMPTY=DIAG&16;constexpr bool RO_STORE=DIAG&32,RO_CODE=DIAG&64,NOSTORE=DIAG&128;constexpr bool PUSH=(RED==2||RED==3)&&!NORED&&!RO&&!EMPTY;using OutT=typename std::conditional<HILO,float, __nv_bfloat16>::type;OutT*out=reinterpret_cast<OutT*>(outp);extern __shared__ __align__(16)unsigned char smem[];__shared__ __align__(8)uint64_t s_bar;if constexpr(EMPTY){
    return;
  } else {
if(pdl&4)np_gdc_launch();const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,nt=CWR?CWR*CWK*32:blockDim.x;const int NW=WR*WK,wr=warp%WR,wk=warp/WR;const int S=CS?CS:gridDim.y;const int GX=CN?CN/(WR*RT*16):gridDim.x;const int G=GX*S*NW;const int gw=(blockIdx.y*GX+blockIdx.x)*NW+warp;const int rt0=(blockIdx.x*WR+wr)*RT;const int c0=(blockIdx.y*WK+wk)*KU;const int TV=(OPT&8)?4*MT:min(4*MT,(m+1)>>1);const uint32_t bar=np_sm2_smem_u32(&s_bar);uint32_t rank=0,my_e=0xFFFFFFFFu;if constexpr(!(OPT&1)){if constexpr(PUSH){rank=np_sm2_rank();if(rank==0&&tid==0){const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);np_sm2_mbar_init(bar,1);np_sm2_mbar_expect(bar,parts*RT*TV*128u);np_sm2_fence_init();}np_sm2_cl_arrive();}if constexpr(C12&&!RO)my_e=np_sm2_lde(esc+(size_t)gw*32+lane);}const int4*wq=wp+(size_t)gw*(RT*NL*32)+lane;const size_t sstride=(size_t)G*(RT*NL*32);const __nv_bfloat16*x0=x+(size_t)c0*64+(lane&3)*16;int4 w[ST][RT][NL];uint4 xv[ST][MT][2];
    auto load_w = [&](int slot, int s) {  // np: split into weights / x
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)w[slot][j][l]=np_sm2_ldw(wq+(size_t)s*sstride+(j*NL+l)*32);};auto load_x=[&](int slot,int s){if constexpr(!NOX&&!RO&&!(OPT&2)){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min(n*8+(lane>>2),m-1)*K+s*64;xv[slot][n][0]=np_sm2_ldx(xp);xv[slot][n][1]=np_sm2_ldx(xp+8);}}};auto load=[&](int slot,int s){load_w(slot,s);load_x(slot,s);};
#pragma unroll
for(int s=0;s<ST;++s)load_w(s,s);
    if (pdl & 1) { np_gdc_wait(); if (!(pdl & 12)) np_gdc_launch(); }  // np: PDL
#pragma unroll
for(int s=0;s<ST;++s)load_x(s,s);if constexpr(!(OPT&4))np_sm2_order_point(m,outp);if constexpr(OPT&1){if constexpr(PUSH){rank=np_sm2_rank();if(rank==0&&tid==0){const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);np_sm2_mbar_init(bar,1);np_sm2_mbar_expect(bar,parts*RT*TV*128u);np_sm2_fence_init();}np_sm2_cl_arrive();}if constexpr(C12&&!RO)my_e=np_sm2_lde(esc+(size_t)gw*32+lane);}float acc[NA][RT][MT][4];
#pragma unroll
for(int h=0;h<NA;++h)
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)acc[h][j][n][c]=0.f;uint32_t fold=0;uint32_t nxt=0xFFFFFFFFu;int ep=0;if constexpr(C12&&!RO)nxt=__shfl_sync(0xffffffffu,my_e,0);
#pragma unroll 1
for(int i=0;i<KU;i+=ST){
#pragma unroll
for(int s=0;s<ST;++s){const int si=i+s;if(ST==3&&si>=KU)break;if constexpr(RO){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)fold^=(uint32_t)(w[s][j][l].x^w[s][j][l].y^w[s][j][l].z^w[s][j][l].w);if(si+ST<KU)load(s,si+ST);if constexpr(!(OPT&4))np_sm2_order_point(m,outp);
        } else {
uint32_t b[MT][8];
#pragma unroll
for(int n=0;n<MT;++n){if constexpr(NOX){
#pragma unroll
for(int e=0;e<8;++e)b[n][e]=0x3f803f80u;}else if constexpr(OPT&2){const __nv_bfloat16*xp=x0+(size_t)min(n*8+(lane>>2),m-1)*K+si*64;uint4 u=np_sm2_ldx(xp),v=np_sm2_ldx(xp+8);b[n][0]=u.x;b[n][1]=u.y;b[n][2]=u.z;b[n][3]=u.w;b[n][4]=v.x;b[n][5]=v.y;b[n][6]=v.z;b[n][7]=v.w;
            } else {
b[n][0]=xv[s][n][0].x;b[n][1]=xv[s][n][0].y;b[n][2]=xv[s][n][0].z;b[n][3]=xv[s][n][0].w;b[n][4]=xv[s][n][1].x;b[n][5]=xv[s][n][1].y;b[n][6]=xv[s][n][1].z;b[n][7]=xv[s][n][1].w;}}uint32_t A[RT][NA*16];
#pragma unroll
for(int j=0;j<RT;++j)np_sm2_decode<FMT>(w[s][j],A[j],T0,T1,U0,U1);if(si+ST<KU)load(s,si+ST);if constexpr(!(OPT&4))np_sm2_order_point(m,outp);if constexpr(C12){
#pragma unroll
for(int j=0;j<RT;++j){const uint32_t useq=(uint32_t)(si*RT+j);if((nxt>>18)==useq){
                do {
if(lane==(int)((nxt>>13)&31u))np_sm2_patch<NA*16>(A[j],nxt);++ep;nxt=ep<32?__shfl_sync(0xffffffffu,my_e,ep):0xFFFFFFFFu;}while((nxt>>18)==useq);}}}
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int q=0;q<4;++q){if constexpr(NOMMA){
#pragma unroll
for(int h=0;h<NA;++h)fold^=A[j][16*h+4*q]^A[j][16*h+4*q+1]^A[j][16*h+4*q+2]^A[j][16*h+4*q+3];fold^=b[n][2*q]^b[n][2*q+1];
                } else {
np_sm2_mma(acc[0][j][n],A[j]+4*q,b[n][2*q],b[n][2*q+1]);if constexpr(HILO)np_sm2_mma(acc[NA-1][j][n],A[j]+16+4*q,b[n][2*q],b[n][2*q+1]);}}}}}if(pdl&8)np_gdc_launch();if(pdl&2){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}if constexpr(RO){if constexpr(RO_CODE){if(warp==0){uint32_t a=fold,b=fold^1u,c=fold^2u,d=fold^3u;const uint32_t k=(uint32_t)m|1u;
#pragma unroll
for(int q=0;q<64;++q)asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"" mad.lo.u32 %3, %3, %4, %5;":"+r"(a),"+r"(b),"+r"(c),"+r"(d):"r"(k),"r"(q));fold=a^b^c^d;}}if constexpr(RO_STORE){if((lane&3)==0)np_sm2_store(out+rt0*16+(lane>>2),__uint_as_float(fold&0x3fffffffu));
      } else {
if(fold==0x9e3779b9u)np_sm2_store(out,1.f);}
      return;
    } else {
float r[RT][MT][4];
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)r[j][n][c]=HILO?acc[0][j][n][c]+acc[NA-1][j][n][c]:acc[0][j][n][c];if constexpr(NOMMA){if(fold==0x9e3779b9u)r[0][0][0]=1.f;}const int RB=WR*RT*16;const int row0=blockIdx.x*RB;if(NORED||(RED==0&&WK==1)){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c){const int tok=n*8+2*(lane&3)+(c&1);const int row=(rt0+j)*16+(lane>>2)+8*(c>>1);if(NOSTORE?__float_as_uint(r[j][n][c])==0x9e3779b9u:tok<m)np_sm2_store(out+(size_t)tok*N+row,r[j][n][c]);}
        return;
}if constexpr(!NORED){auto emit_full=[&](int idx,float4 v){const int ln=idx&31,rest=idx>>5,n=rest%MT,tile=rest/MT;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=n*8+2*(ln&3)+(c&1);const int row=row0+tile*16+(ln>>2)+8*(c>>1);if(tok<m)np_sm2_store(out+(size_t)tok*N+row,vv[c]);}};auto emit_compact=[&](int idx,float4 v){if constexpr(OPT&8){emit_full(idx,v);return;}const int g=idx&7,rest=idx>>3,t=rest%TV,tile=rest/TV;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=2*t+(c&1);const int row=row0+tile*16+g+8*(c>>1);if(tok<m)np_sm2_store(out+(size_t)tok*N+row,vv[c]);}};if constexpr(RED==0||RED==1){float4*part=reinterpret_cast<float4*>(smem);const int NI=(OPT&16)?WR*RT*TV*8:WR*RT*MT*32;
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)if(!(OPT&16)||n*4+(lane&3)<TV)part[(OPT&16)?(size_t)wk*NI+((wr*RT+j)*TV+n*4+(lane&3))*8+(lane>>2):((size_t)warp*RT*MT+j*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
          __syncthreads();
if constexpr(RED==0){np_sm2_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v){if constexpr(OPT&16)emit_compact(idx,v);else emit_full(idx,v);});
          } else {
float4*csum=part+(size_t)NW*RT*MT*32;np_sm2_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v){csum[idx]=v;});cooperative_groups::cluster_group cl=cooperative_groups::this_cluster();cl.sync();const int rk=(int)cl.block_rank();const int per=(NI+S-1)/S;const int e1=min(NI,(rk+1)*per);for(int idx=rk*per+tid;idx<e1;idx+=nt){float4 v=*cl.map_shared_rank(csum+idx,0);for(int q=1;q<S;++q)np_sm2_add4(v,*cl.map_shared_rank(csum+idx,q));emit_full(idx,v);}cl.sync();}
        } else {
const int NIc=WR*RT*TV*8;const int t=lane&3,g=lane>>2;float4*recv=reinterpret_cast<float4*>(smem);if constexpr(RED==2){np_sm2_cl_wait();if(t<TV){const uint32_t rbar=np_sm2_mapa(bar,0);
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){const int tn=n*4+t;if(tn<TV){const int idx=((OPT&8)?((wr*RT+j)*MT+n)*32+lane:((wr*RT+j)*TV+tn)*8+g);float4*dst=recv+(size_t)(rank*WK+wk)*NIc+idx;const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);if(rank==0)*dst=v;else np_sm2_st_async4(np_sm2_mapa(np_sm2_smem_u32(dst),0),v,rbar);}}}if(rank!=0)return;
            __syncthreads();
np_sm2_wait_bar(bar);np_sm2_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_compact);
          } else {
float4*part=recv+(size_t)S*NIc;if(t<TV){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)if(n*4+t<TV)part[(size_t)wk*NIc+((OPT&8)?((wr*RT+j)*MT+n)*32+lane:((wr*RT+j)*TV+n*4+t)*8+g)]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);}
            __syncthreads();
np_sm2_cl_wait();const uint32_t rbar=np_sm2_mapa(bar,0);np_sm2_reduce(part,NIc,WK,NIc,tid,nt,[&](int idx,float4 v){float4*dst=recv+(size_t)rank*NIc+idx;if(rank==0)*dst=v;else np_sm2_st_async4(np_sm2_mapa(np_sm2_smem_u32(dst),0),v,rbar);});if(rank!=0)return;
            __syncthreads();
np_sm2_wait_bar(bar);np_sm2_reduce(recv,NIc,S,NIc,tid,nt,emit_compact);}}}}}}static int np_sm2_smem_optin(){static int v=-1;if(v<0){int dev=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&v,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);}return v;}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int OPT>static int np_sm2_launch_t(int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){auto kern=np_sm2_gemv<FMT,MT,RT,ST,RED,DIAG,NTMAX,CM,CN,CK,CWR,CWK,CKU,CS,OPT>;if(query==2){cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess)return-10;return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);}if((CM&&m!=CM)||(CN&&N!=CN)||(CK&&K!=CK))return-12;if((CWR&&WR!=CWR)||(CWK&&WK!=CWK)||(CKU&&KU!=CKU)||(CS&&S!=CS))return-12;const int NW=WR*WK,nt=NW*32,RB=WR*RT*16;if(WR<1||WK<1||nt>NTMAX)return-1;if(N%RB)return-2;if((int64_t)S*WK*KU*64!=K)return-3;if((ST!=3&&KU%ST)||KU<ST)return-4;if(m<1||m>MT*8)return-5;const bool cl=RED!=0;if(!cl&&S!=1)return-9;if(cl&&(S<2||S>16))return-9;const int TV=(OPT&8)?4*MT:std::min(4*MT,(m+1)/2);size_t sm=0;if(!(DIAG&28)){if(RED==0)sm=WK>1?(size_t)NW*RT*MT*512:0;else if(RED==1)sm=(size_t)(NW+WR)*RT*MT*512;else if(RED==2)sm=(size_t)S*NW*RT*TV*128;else sm=(size_t)(S+WK)*WR*RT*TV*128;}static int max_dyn=-1;if(max_dyn<0){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,kern);max_dyn=np_sm2_smem_optin()-(int)fa.sharedSizeBytes;cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,max_dyn);if(cl)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);}if((int64_t)sm>max_dyn)return-6;cudaLaunchConfig_t lc={};cudaLaunchAttribute at[1];lc.gridDim=dim3(N/RB,S,1);lc.blockDim=dim3(nt,1,1);lc.dynamicSmemBytes=sm;lc.stream=(cudaStream_t)stream;if(cl){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=1;at[0].val.clusterDim.y=S;at[0].val.clusterDim.z=1;lc.attrs=at;lc.numAttrs=1;}if(query==1){
    int v = 0;
cudaError_t e=cl?cudaOccupancyMaxActiveClusters(&v,kern,&lc):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm);cudaGetLastError();return e==cudaSuccess?v:-11;}cudaLaunchAttribute np_at[3];for(unsigned i=0;i<lc.numAttrs;++i)np_at[i]=lc.attrs[i];if(pdl&3){np_at[lc.numAttrs].id=cudaLaunchAttributeProgrammaticStreamSerialization;np_at[lc.numAttrs].val.programmaticStreamSerializationAllowed=1;++lc.numAttrs;}lc.attrs=np_at;cudaLaunchKernelEx(&lc,kern,reinterpret_cast<const int4*>(wp),reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<void*>(out),reinterpret_cast<const uint32_t*>(esc),m,N,K,WR,WK,KU,(uint32_t)(t01&0xffffffff),(uint32_t)((uint64_t)t01>>32),(uint32_t)(u01&0xffffffff),(uint32_t)((uint64_t)u01>>32),pdl);return cudaGetLastError()==cudaSuccess?0:-8;}int np_sm2_launch(int inst,int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){switch(inst){
@@NP_SM2_CASES@@
default:return-99;}}
"""
np_nf_M32X_SIGN_POS= (3,19,7,23,11,27,15,31)
np_nf_M32X_ESC_CAP=32
def np_nf_units(w,layout=0):
 n,k=w.shape
 bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
 if layout==9:
  v=bits.view(n//16,2,8,k//64,2,4,2,2,2).permute(0,3,2,5,4,6,7,1,8)
 elif layout==5:
  v=bits.view(n//16,2,8,k//64,4,2,4,2).permute(0,3,2,6,4,5,1,7)
 else:
  v=bits.view(n//16,2,8,k//64,4,4,2,2).permute(0,3,2,4,5,6,1,7)
 return v.reshape(n//16,k//64,32,32)
def np_nf_to_i32(v):
 return torch.where(v>=2**31,v-2**32,v).to(torch.int32)
def np_nf_bf16_bytes(v):
 pass
def np_nf_c12_bytes(v,decode=0):
 r,c=v.shape[:2]
 dev=v.device
 lo=v&255
 sign=v>>15
 eh=v>>8&127
 hist=torch.bincount(eh.flatten(),minlength=128).cpu()
 window=torch.stack([hist[b:b+8].sum()for b in range(121)])
 base=int(window.argmax())
 d=eh-base
 inwin= (d>=0)& (d<8)
 d=torch.where(inwin,d,torch.zeros_like(d))
 nib=torch.tensor((0,8,16,24,4,12,20,28),device=dev).long()if decode>=2 else (torch.arange(8,device=dev)*4).long()
 pos=torch.tensor((7,15,23,31,11,19,27,3)if decode>=4 else (7,15,23,31,3,11,19,27)if decode>=2 else np_nf_M32X_SIGN_POS,device=dev).long()
 code= ((d.view(r,c,32,4,8).long()<<nib)+ (sign.view(r,c,32,4,8).long()<<pos)).sum(-1)
 code=np_nf_to_i32(code).contiguous().view(torch.uint8).view(r,c,32,16)
 lo8=lo.to(torch.uint8)
 data=torch.stack([lo8[...,:16],lo8[...,16:],code],dim=2).reshape(r,c,1536).contiguous()
 er,ec,el,ev= (~inwin).nonzero().unbind(1)
 xor7=eh[er,ec,el,ev]^base
 return (data,base, (er,ec,el,ev,xor7))
def np_nf_c12_unpack(data,base,esc,decode=0):
 r,c=data.shape[:2]
 dev=data.device
 p=data.view(r,c,3,32,16)
 lo=torch.cat([p[:,:,0],p[:,:,1]],dim=-1).to(torch.int32)
 code=p[:,:,2].contiguous().view(torch.int32).view(r,c,32,4).long()&4294967295
 nib=torch.tensor((0,8,16,24,4,12,20,28),device=dev).long()if decode>=2 else (torch.arange(8,device=dev)*4).long()
 pos=torch.tensor((7,15,23,31,11,19,27,3)if decode>=4 else (7,15,23,31,3,11,19,27)if decode>=2 else np_nf_M32X_SIGN_POS,device=dev).long()
 d= (code[...,None]>>nib&7).reshape(r,c,32,32)
 sg= (code[...,None]>>pos&1).reshape(r,c,32,32)
 val= (sg<<15|base+d<<8).to(torch.int32)|lo
 er,ec,el,ev,xor7=esc
 val[er,ec,el,ev]^= (xor7<<8).to(torch.int32)
 return val
def np_nf_table(base):
 t0=base|base+1<<8|base+2<<16|base+3<<24
 t1=base+4|base+5<<8|base+6<<16|base+7<<24
 v=t0|t1<<32
 return v-2**64 if v>=2**63 else v
def np_nf_pack_format(w,fmt,layout=0,decode=2):
 if fmt in (2,3):
  hi=w.to(torch.bfloat16)
  lo= (w-hi.float()).to(torch.bfloat16)
  mats= [np_nf_units(hi),np_nf_units(lo)]
 else:
  mats= [np_nf_units(w,layout)]
 if fmt in (0,2):
  data=torch.cat([np_nf_bf16_bytes(v)for v in mats],dim=-1).contiguous()
  return {'data':data,'t01':0,'u01':0,'esc':None,'fmt':fmt}
 parts,tabs,escs= ([], [], [])
 for h,v in enumerate(mats):
  data,base,esc=np_nf_c12_bytes(v,decode)
  if not torch.equal(np_nf_c12_unpack(data,base,esc,decode),v):
   return None
  if decode in (1,2,4)and (not 1<=base<=119):
   return None
  parts.append(data)
  if decode in (1,2,4):
   scale=127+2* (base-64)<<7
   tabs.append(scale|scale<<16)
  elif decode in (3,5):
   tabs.append(base<<8|base<<24)
  else:
   tabs.append(np_nf_table(base))
  escs.append(esc+ (torch.full_like(esc[0],h),))
 esc=tuple((torch.cat([e[i]for e in escs])for i in range(6)))
 return {'data':torch.cat(parts,dim=-1).contiguous(),'t01':tabs[0],'u01':tabs[-1]if fmt==3 else 0,'esc':esc,'fmt':fmt,'n_esc':int(esc[0].numel())}
def np_nf_geometry(R,C,rt,wr,wk,ku,s):
 if R% (wr*rt)or C!=s*wk*ku:
  return None
 gx=R// (wr*rt)
 return (gx,wr*wk,gx*s*wr*wk)
def np_nf_stream(pk,rt,wr,wk,ku,s):
 data=pk['data']
 R,C,B=data.shape
 geo=np_nf_geometry(R,C,rt,wr,wk,ku,s)
 if geo is None:
  return None
 gx,nw,G=geo
 dev=data.device
 si=torch.arange(ku,device=dev).view(ku,1,1)
 gw=torch.arange(G,device=dev).view(1,G,1)
 j=torch.arange(rt,device=dev).view(1,1,rt)
 cta,warp= (gw//nw,gw%nw)
 by,bx= (cta//gx,cta%gx)
 wri,wki= (warp%wr,warp//wr)
 tile= (bx*wr+wri)*rt+j
 chunk= (by*wk+wki)*ku+si
 idx= (tile*C+chunk).reshape(-1)
 wp=data.view(R*C,B)[idx].contiguous().view(-1)
 esc=torch.full((G,np_nf_M32X_ESC_CAP),-1,dtype=torch.int32,device=dev)
 if pk['esc']is not None and pk['esc'][0].numel():
  er,ec,el,ev,x7,half=pk['esc']
  bx_e,rem= (er// (wr*rt),er% (wr*rt))
  wr_e,j_e= (rem//rt,rem%rt)
  by_e,rem2= (ec// (wk*ku),ec% (wk*ku))
  wk_e,s_e= (rem2//ku,rem2%ku)
  g_e= (by_e*gx+bx_e)*nw+wk_e*wr+wr_e
  seq=s_e*rt+j_e
  if int(seq.max())>= (1<<14)-1:
   return None
  counts=torch.bincount(g_e,minlength=G)
  if int(counts.max())>np_nf_M32X_ESC_CAP:
   return None
  order=torch.argsort(g_e* (1<<14)+seq)
  g_s,seq_s= (g_e[order],seq[order])
  rank=torch.arange(len(g_s),device=dev)-torch.searchsorted(g_s,g_s)
  reg=ev[order]//2+16*half[order]
  entry=seq_s.long()<<18|el[order].long()<<13|reg.long()<<8| (ev[order]%2).long()<<7|x7[order].long()
  esc[g_s,rank]=np_nf_to_i32(entry)
 return {'wp':wp,'esc':esc,'t01':pk['t01'],'u01':pk['u01'],'fmt':pk['fmt'],'max_esc':int((esc!=-1).sum(1).max())}
NP_KERNELS= {
 "pool8_p0": ("sm2", (1,1,1,1,0,0,1024,0,4096,8192,2,16,8,1,6), (2,16,8,1),"pooler",0, (1,8)),
 "pool8_p1": ("sm2", (1,1,1,1,0,0,1024,0,4096,8192,1,16,8,1,6), (1,16,8,1),"pooler",0, (1,8)),
 "pool8_p2": ("sm2", (1,1,1,2,0,0,512,0,4096,8192,2,8,16,1,6), (2,8,16,1),"pooler",0, (1,8)),
 "pool8_p3": ("sm2", (1,1,1,1,0,0,1024,0,4096,8192,1,8,16,1,6), (1,8,16,1),"pooler",0, (1,8)),
 "pool8_p5": ("sm2", (1,1,1,2,0,0,512,0,4096,8192,1,16,8,1,6), (1,16,8,1),"pooler",0, (1,8)),
 "pool8_p1x": ("sm2", (1,1,1,1,0,0,1024,0,4096,8192,1,16,8,1,4), (1,16,8,1),"pooler",0, (1,8)),
 "qkv8": ("q8", (1,1,1,2,5,0,256,8,2304,8192,1,4,8,4), (1,4,8,4),"qkv_gate",5, (8,8)),
 "qkv16": ("q16", (1,2,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0), (1,4,8,4),"qkv_gate",5, (9,16)),
 "pool16": ("dd", (1,2,1,2,0,0,256,0,4096,8192,1,8,16,1,2), (1,8,16,1),"pooler",5, (9,16)),
 "unpool16": ("dd", (1,2,1,2,0,0,256,0,8192,4096,2,4,16,1,2), (2,4,16,1),"unpooler",5, (9,16)),
 }
NP_ROUTE= {("pooler",1):"pool8_p1x", ("pooler",8):"pool8_p1x"}
NP_SWEEP=False
NP_SWEEP_VARIANTS= {
 1: {"p1": {("pooler",1):"pool8_p1"},"p1x": {("pooler",1):"pool8_p1x"},
 "p1x_t8": {("pooler",1): ("pool8_p1x",8)},"p1x_t4": {("pooler",1): ("pool8_p1x",4)}},
 8: {"p1": {("pooler",8):"pool8_p1"},"p1x": {("pooler",8):"pool8_p1x"},
 "p1x_t8": {("pooler",8): ("pool8_p1x",8)},"p1x_t4": {("pooler",8): ("pool8_p1x",4)}},
 16: {"q16": {("qkv_gate",16):"qkv16"}},
 }
if os.environ.get("NP_ROUTE")is not None:
 NP_ROUTE= {(e.split("=")[0].split(":")[0],int(e.split("=")[0].split(":")[1])):e.split("=")[1]
 for e in os.environ["NP_ROUTE"].split(",")if e}
NP_PDL16=1|8
_NP_FAMS= ("sm2",)
_NP_EXT= []
_NP_ST= {}
_NP_PLANS= {}
_NP_OVR= [None]
_NP_CPP="#include <pybind11/pybind11.h>\n#include <stdint.h>\n"+"".join(
 f"int np_{f}_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, "
 f"int WK, int KU, int S, int64_t t01, int64_t u01, int64_t stream, int query, int pdl);\n" for f in _NP_FAMS)
def _np_names():
 names=set(NP_ROUTE.values())
 if NP_SWEEP:
  names|= {k if isinstance(k,str)else k[0]for vs in NP_SWEEP_VARIANTS.values()for r in vs.values()
 for k in r.values()}
 return sorted(names)
def _np_insts():
 out= {f: []for f in _NP_FAMS}
 for name in _np_names():
  fam,inst=NP_KERNELS[name][:2]
  if inst not in out[fam]:
   out[fam].append(inst)
 return out
def _np_src():
 src=_NP_CU
 for fam,insts in _np_insts().items():
  src=src.replace(f"@@NP_{fam.upper()}_CASES@@","\n".join(
 f"    case {i}: return np_{fam}_launch_t<{', '.join(map(str, inst))}>(wp, x, out, esc, m, N, K, WR, WK, KU, "
 f"S, t01, u01, stream, query, pdl);" for i,inst in enumerate(insts)))
 return src
def _np_ext():
 if not _NP_EXT:
  import hashlib
  from torch.utils.cpp_extension import load_inline
  src=_np_src()
  _NP_EXT.append(load_inline(name="np_proj_v1_"+hashlib.sha256((_NP_CPP+src).encode()).hexdigest()[:12],
 cpp_sources=_NP_CPP,cuda_sources=src,functions=[f"np_{f}_launch" for f in _NP_FAMS],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False))
 return _NP_EXT[0]
def _np_launch(st,x,out,pdl):
 assert x.is_contiguous()and x.data_ptr()%16==0 and x.shape[1]==st["k"]
 rc=st["fn"](st["inst"],st["wp"].data_ptr(),x.data_ptr(),out.data_ptr(),st["esc"].data_ptr(),x.shape[0],
 st["n"],st["k"],*st["cfg"],st["t01"],st["u01"],torch.cuda.current_stream().cuda_stream,0,pdl)
 assert rc==0, f"np {st['name']} rc={rc} m={x.shape[0]}"
def _np_check(st,w,pdl):
 n,k,mm=st["n"],st["k"],st["mhi"]
 dev=w.device
 eye=torch.eye(k,dtype=torch.bfloat16,device=dev).view(k//mm,mm,k)
 got=torch.empty((k//mm,mm,n),dtype=torch.bfloat16,device=dev)
 for i in range(k//mm):
  _np_launch(st,eye[i],got[i],0)
 if not torch.equal(got.view(k,n),w.t()):
  return "one-hot"
 del eye,got
 gen=torch.Generator(device=dev).manual_seed(11)
 ms=sorted({st["mlo"], (st["mlo"]+st["mhi"])//2,st["mhi"]})
 for m in ms:
  x=torch.randn((m,k),generator=gen,device=dev)
  x[m-1].zero_()
  x[m-1, (11*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref= (x.double()@w.double().T).to(torch.bfloat16).double()
  out=torch.empty((m,n),dtype=torch.bfloat16,device=dev)
  _np_launch(st,x,out,pdl if m==ms[-1]else 0)
  diff=out.double()-ref
  rows=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  if (not bool(torch.isfinite(out).all())or float(diff.norm()/ref.norm())>0.0025 or float(rows.max())>0.01
 or float(rows[m-1])>0.00025):
   return f"random m={m}"
 return None
def _np_plan(name,weights,packs,fns,ids):
 fam,inst,cfg,layer,dec, (mlo,mhi)=NP_KERNELS[name]
 w=weights[layer].contiguous()
 n,k=w.shape
 if (n,k)!= (inst[8],inst[9])or w.dtype!=torch.bfloat16:
  return None,"shape"
 if (layer,dec)not in packs:
  packs[(layer,dec)]=np_nf_pack_format(w,1,0,dec)
 pk=packs[(layer,dec)]
 skey= (layer,dec,inst[2],tuple(cfg))
 if skey not in packs:
  packs[skey]=None if pk is None else np_nf_stream(pk,inst[2],*cfg)
 sp=packs[skey]
 if sp is None:
  return None,"pack" if pk is None else "escapes"
 t01=int(sp["t01"])
 if dec==5 and fam in ("q16","dd"):
  t01= ((t01>>8)&0xFF)*0x01010101
 st=dict(fn=fns[fam],inst=ids[fam].index(inst),wp=sp["wp"],esc=sp["esc"],t01=t01,u01=0,cfg=tuple(cfg),n=n,
 k=k,mlo=mlo,mhi=mhi,name=name,max_esc=sp["max_esc"])
 st["regs"]=st["fn"](st["inst"],0,0,0,0,mhi,n,k,*cfg,0,0,0,2,0)
 bad=_np_check(st,w,NP_PDL16 if mlo>8 else 4 if layer=="qkv_gate" else 2)
 return (None,bad)if bad else (st,"ok")
def _np_prepare(weights):
 ext=_np_ext()
 fns= {f:getattr(ext, f"np_{f}_launch")for f in _NP_FAMS}
 ids=_np_insts()
 packs,log= {}, []
 _NP_PLANS.clear()
 for name in _np_names():
  st,why=_np_plan(name,weights,packs,fns,ids)
  log.append(f"{name} {why}" + (f" (regs {st['regs'] // 1000}, max esc/warp {st['max_esc']})" if st else ""))
  if st is not None:
   _NP_PLANS[name]=st
 for key,name in sorted(NP_ROUTE.items()):
  if name in _NP_PLANS:
   _NP_ST[key]=_NP_PLANS[name]
 return log
def _np_pdl(layer,m,pdl):
 if not _LOPTS[0]["pdl"]:
  return 0
 if m>8:
  return NP_PDL16
 if layer=="qkv_gate":
  if _VA_CUR[0]in VA_EARLY:
   pdl&=~8
  return 8 if pdl&8 else 4
 return pdl
_np_ldense_prod=_ldense
_np_prepare_prod=prepare
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 m=x.shape[0]
 tab=_NP_ST if _NP_OVR[0]is None else _NP_OVR[0]
 st=tab.get((layer,1 if m==1 else 8 if m<=8 else 16))if m<=16 else None
 if (st is not None and st["mlo"]<=m<=st["mhi"]and (n is None or n==st["n"])and x.dtype==torch.bfloat16
 and x.shape[1]==st["k"]):
  x=x.contiguous()
  out=torch.empty((m,st["n"]),dtype=torch.bfloat16,device=x.device)
  _np_launch(st,x,out,_np_pdl(layer,m,pdl)|st.get("pdl_or",0))
  return out
 return _np_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def prepare(weights):
 t0=time.time()
 state=_np_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and _np_names():
  _NP_ST.clear()
  t=time.time()
  log=_np_prepare(weights)
  torch.cuda.synchronize()
  pass
  if NP_SWEEP:
   try:
    _np_sweep(state,t0)
   except Exception as exc:
    pass
   _NP_OVR[0]=None
   torch.cuda.synchronize()
   pass
 return state
def _np_sweep(state,t0):
 pass
 # 1. THIRD-PARTY CODE, used under the MIT License: _P3_CU (p3_proj.cu) holds three more of Nathen Fernandes's
 #      Copyright (c) 2026 Nathen Fernandes, MIT License (full notice in the np block above).
 # 2. vjeux's sk2 (Apache-2.0, the pj block's code, unchanged) with other configurations of his own SK2_CONFIGS at a
_P3_CU=r"""// p3_proj.cu: three of Nathen Fernandes's muse_bf16_proj v18 GEMV kernels (12-bit lossless weights in register-
// THIRD-PARTY CODE: from https://github.com/NathenFernandes/muse-bf16-proj (submission.py, v18), MIT License:
// Copyright (c) 2026 Nathen Fernandes
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// The above copyright notice and this permission notice shall be included in all
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// weights / x so the weights of the first stages are in flight before the wait; the instance switch generated
// (@@NP_*_CASES@@). Device math, packing formats, reductions and escapes are unchanged.
#ifndef NP_GDC_HELPERS
#define NP_GDC_HELPERS
__device__ __forceinline__ void np_gdc_wait(){asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__ void np_gdc_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
#endif
#define DC2_DECODE 5
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define NP_Q32D __device__ __forceinline__
NP_Q32D int4 np_q32_ldw(const int4*p){int4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_Q32D uint4 np_q32_ldx(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_Q32D uint32_t np_q32_lde(const uint32_t*p){uint32_t v;asm volatile("ld.global.nc.u32 %0, [%1];":"=r"(v):"l"(p));return v;}NP_Q32D uint32_t np_q32_prmt(uint32_t a,uint32_t b,uint32_t s){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(s));
  return d;
}NP_Q32D void np_q32_mma(float(&c)[4],const uint32_t*a,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
NP_Q32D uint32_t np_q32_mul(uint32_t a,uint32_t scale){uint32_t d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(scale));
  return d;
}NP_Q32D uint32_t np_q32_mask_bias(uint32_t a){uint32_t d;asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;":"=r"(d):"r"(a));
  return d;
}NP_Q32D void np_q32_dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t*a){
#if DC2_DECODE==0
#elif DC2_DECODE==1
#else
#if DC2_DECODE>=4
uint32_t hi;asm("shf.r.wrap.b32 %0, %1, %1, 4;":"=r"(hi):"r"(C));
#else
#endif
a[0]=np_q32_prmt(L0,C,0x5140u);a[1]=np_q32_prmt(L0,C,0x7362u);a[2]=np_q32_prmt(L1,hi,0x5140u);a[3]=np_q32_prmt(L1,hi,0x7362u);
#pragma unroll
for(int q=0;q<4;++q){
#if DC2_DECODE==2||DC2_DECODE==4
#else
a[q]=(a[q]&0x87ff87ffu)+T0;
#endif
}
#endif
}__device__ __noinline__ void np_q32_never(void*p){asm volatile("trap;");}NP_Q32D void np_q32_order_point(int m,void*p){uint32_t t;asm volatile("mov.u32 %0, %%clock;":"=r"(t));if((t&(uint32_t)m)==0x7fffffffu)np_q32_never(p);}NP_Q32D uint32_t np_q32_smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}NP_Q32D uint32_t np_q32_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}NP_Q32D uint32_t np_q32_mapa(uint32_t a,uint32_t rank){uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(a),"r"(rank));
  return d;
}NP_Q32D void np_q32_mbar_init(uint32_t bar,uint32_t count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}NP_Q32D void np_q32_mbar_expect(uint32_t bar,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(tx):"memory");}NP_Q32D void np_q32_fence_init(){asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}NP_Q32D void np_q32_cl_arrive(){asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");}NP_Q32D void np_q32_cl_wait(){asm volatile("barrier.cluster.wait.aligned;":::"memory");}NP_Q32D void np_q32_st_async4(uint32_t ra,float4 v,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rbar):"memory");}NP_Q32D bool np_q32_mbar_try(uint32_t bar){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"" selp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar):"memory");return ok!=0;}NP_Q32D uint64_t np_q32_gtime(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}NP_Q32D void np_q32_wait_bar(uint32_t bar){if(np_q32_mbar_try(bar))return;const uint64_t t0=np_q32_gtime();while(!np_q32_mbar_try(bar))if(np_q32_gtime()-t0>20000000ull)__trap();}NP_Q32D void np_q32_add4(float4&a,const float4&b){a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;}NP_Q32D void np_q32_store(__nv_bfloat16*p,float v){*p=__float2bfloat16_rn(v);}NP_Q32D void np_q32_store(float*p,float v){*p=v;}template<int FMT>struct NpQ32Fmt;template<>struct NpQ32Fmt<0>{static constexpr int NL=4,NA=1;};template<>struct NpQ32Fmt<1>{static constexpr int NL=3,NA=1;};template<>struct NpQ32Fmt<2>{static constexpr int NL=8,NA=2;};template<>struct NpQ32Fmt<3>{static constexpr int NL=6,NA=2;};template<int FMT>NP_Q32D void np_q32_decode(const int4(&w)[NpQ32Fmt<FMT>::NL],uint32_t(&A)[NpQ32Fmt<FMT>::NA*16],uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1){if constexpr(FMT==0||FMT==2){
#pragma unroll
for(int l=0;l<NpQ32Fmt<FMT>::NL;++l){A[4*l+0]=(uint32_t)w[l].x;A[4*l+1]=(uint32_t)w[l].y;A[4*l+2]=(uint32_t)w[l].z;A[4*l+3]=(uint32_t)w[l].w;}
  } else {
#pragma unroll
for(int h=0;h<NpQ32Fmt<FMT>::NA;++h){const int4*u=w+3*h;const uint32_t t0=h?U0:T0,t1=h?U1:T1;np_q32_dec(u[0].x,u[0].y,u[2].x,t0,t1,A+16*h+0);np_q32_dec(u[0].z,u[0].w,u[2].y,t0,t1,A+16*h+4);np_q32_dec(u[1].x,u[1].y,u[2].z,t0,t1,A+16*h+8);np_q32_dec(u[1].z,u[1].w,u[2].w,t0,t1,A+16*h+12);}}}template<int NR>NP_Q32D void np_q32_patch(uint32_t(&A)[NR],uint32_t e){const uint32_t reg=(e>>8)&31u;const uint32_t xr=(e&0x7Fu)<<(8+((e>>7)&1u)*16);
#pragma unroll
for(int r=0;r<NR;++r)if(reg==(uint32_t)r)A[r]^=xr;}template<class Emit>NP_Q32D void np_q32_reduce(const float4*src,int NI,int P,int PSTR,int tid,int nt,Emit emit){for(int idx=tid;idx<NI;idx+=nt){float4 v=make_float4(0.f,0.f,0.f,0.f);for(int p=0;p<P;++p)np_q32_add4(v,src[(size_t)p*PSTR+idx]);emit(idx,v);}}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int XM,int TG,int CP>__global__ void __launch_bounds__(NTMAX,(NTMAX==128?5:3))np_q32_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* x /* np */, void* __restrict__ outp,
const uint32_t*__restrict__ esc,int m_arg,int N_arg,int K_arg,int WR_arg,int WK_arg,int KU_arg,uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1,int pdl){const int m=CM?CM:m_arg;const int N=CN?CN:N_arg,K=CK?CK:K_arg;const int WR=CWR?CWR:WR_arg,WK=CWK?CWK:WK_arg,KU=CKU?CKU:KU_arg;constexpr int NL=NpQ32Fmt<FMT>::NL,NA=NpQ32Fmt<FMT>::NA,MTT=MT*TG;constexpr bool NOW=DIAG&256;constexpr bool C12=(FMT==1||FMT==3)&&!NOW;constexpr bool HILO=FMT>=2;constexpr bool NOMMA=DIAG&1,NOX=DIAG&2,NORED=DIAG&4,RO=DIAG&8,EMPTY=DIAG&16;constexpr bool RO_STORE=DIAG&32,RO_CODE=DIAG&64,NOSTORE=DIAG&128;constexpr bool PUSH=(RED>=2&&RED<=6)&&!NORED&&!RO&&!EMPTY;using OutT=typename std::conditional<HILO,float, __nv_bfloat16>::type;OutT*out=reinterpret_cast<OutT*>(outp);extern __shared__ __align__(16)unsigned char smem[];__shared__ __align__(8)uint64_t s_bar;const int xbytes=(XM==2||XM==3||XM==5)?MTT*8*(K/(CS?CS:gridDim.y)+8)*2:0;
 __nv_bfloat16*sx=reinterpret_cast<__nv_bfloat16*>(smem);const int rawbytes=CP*WR*WK*RT*NL*512;const int wbytes=rawbytes+(XM==4?CWR*CWK*RT*NA*2048:0);int4*sw=reinterpret_cast<int4*>(smem+xbytes);if constexpr(EMPTY){
    return;
  } else {
if(pdl&4)np_gdc_launch();const int tid=threadIdx.x,pw=tid>>5,warp=pw/TG,tg=pw%TG,lane=tid&31;const int nt=CWR?CWR*CWK*TG*32:blockDim.x;const int NW=WR*WK,wr=warp%WR,wk=warp/WR;const int S=CS?CS:gridDim.y;const int GX=CN?CN/(WR*RT*16):gridDim.x;const int G=GX*S*NW;const int gw=(blockIdx.y*GX+blockIdx.x)*NW+warp;const int rt0=(blockIdx.x*WR+wr)*RT;const int c0=(blockIdx.y*WK+wk)*KU;const int TV=min(4*MTT,(m+1)>>1);const uint32_t bar=np_q32_smem_u32(&s_bar);uint32_t rank=0;if constexpr(PUSH){rank=np_q32_rank();if constexpr(RED>=5){if(tid==0)np_q32_mbar_init(bar,1);
        __syncthreads();
}if((RED>=5||rank==0)&&tid==0){const uint32_t parts=(RED==2||RED==4)?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);if constexpr(RED<5)np_q32_mbar_init(bar,1);if constexpr(RED>=5){np_q32_mbar_expect(bar,(S-1)*(RED==5?NW:WR)*RT*(MTT/S)*512u);}else np_q32_mbar_expect(bar,parts*RT*(RED==4?MTT*4:TV)*128u);np_q32_fence_init();}np_q32_cl_arrive();}if constexpr(XM==2||XM==3||XM==5){
      if (pdl & 1) { np_gdc_wait(); if (!(pdl & 12)) np_gdc_launch(); }
}if constexpr(XM==2||XM==3||XM==5){const int ks=K/S;for(int v=tid;v<MTT*8*ks/8;v+=nt){const int t=v/(ks/8),c=v%(ks/8);const void*src=x+(size_t)min(t,m-1)*K+blockIdx.y*ks+c*8;void*dst=sx+t*(ks+8)+c*8;if constexpr(XM==3||XM==5){const uint32_t sa=np_q32_smem_u32(dst);asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sa),"l"(src):"memory");}else*reinterpret_cast<uint4*>(dst)=np_q32_ldx(src);}if constexpr(XM==3||XM==5)asm volatile("cp.async.commit_group;":::"memory");else __syncthreads();}uint32_t my_e=0xFFFFFFFFu;if constexpr(C12&&!RO)my_e=np_q32_lde(esc+(size_t)gw*32+lane);const int4*wq=wp+(size_t)gw*(RT*NL*32)+lane;const size_t sstride=(size_t)G*(RT*NL*32);const __nv_bfloat16*x0=x+(size_t)c0*64+(lane&3)*(XM>=9?8:16);int4*rawring=reinterpret_cast<int4*>(smem+xbytes);
    auto stage_weights = [&](int slot, int si) {
if constexpr(CP>0&&!NOW){if(si<KU){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l){const uint32_t dst=np_q32_smem_u32(rawring+(((slot*NW+warp)*RT+j)*NL+l)*32+lane);const int4*src=wq+(size_t)si*sstride+(j*NL+l)*32;asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");}}asm volatile("cp.async.commit_group;":::"memory");}};
#pragma unroll
for(int q=0;q<CP;++q)stage_weights(q,q);int4 w[ST][RT][NL];uint4 xv[ST][MT][2];
    auto load_w = [&](int slot, int s) {  // np: split into weights / x
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)if constexpr(CP==0&&!NOW)if(XM!=4||tg==0)w[slot][j][l]=np_q32_ldw(wq+(size_t)s*sstride+(j*NL+l)*32);};auto load_x=[&](int slot,int s){if constexpr(!NOX&&!RO&&(XM==0||XM==6||XM==9||XM==10)){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min((tg*MT+n)*8+(lane>>2),m-1)*K+s*64;xv[slot][n][0]=np_q32_ldx(xp);xv[slot][n][1]=np_q32_ldx(xp+(XM>=9?32:8));}}};auto load=[&](int slot,int s){load_w(slot,s);load_x(slot,s);};
#pragma unroll
for(int s=0;s<ST;++s)load_w(s,s);if(!(XM==2||XM==3||XM==5)&&(pdl&1)){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}
#pragma unroll
for(int s=0;s<ST;++s)load_x(s,s);np_q32_order_point(m,outp);if constexpr(XM==3||XM==5){asm volatile("cp.async.wait_group 0;":::"memory");
      __syncthreads();
}float acc[NA][RT][MT][4];
#pragma unroll
for(int h=0;h<NA;++h)
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)acc[h][j][n][c]=0.f;uint32_t fold=0;uint32_t nxt=0xFFFFFFFFu;int ep=0;if constexpr(C12&&!RO)nxt=__shfl_sync(0xffffffffu,my_e,0);
#pragma unroll 1
for(int i=0;i<KU;i+=ST){
#pragma unroll
for(int s=0;s<ST;++s){const int si=i+s;if(ST==3&&si>=KU)break;if constexpr(RO){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)fold^=(uint32_t)(w[s][j][l].x^w[s][j][l].y^w[s][j][l].z^w[s][j][l].w);if(si+ST<KU)load(s,si+ST);np_q32_order_point(m,outp);
        } else {
uint32_t b[MT][8];if constexpr(!NOX&&(XM==7||XM==8||XM==11)){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min((tg*MT+n)*8+(lane>>2),m-1)*K+si*64;const uint4 z0=np_q32_ldx(xp),z1=np_q32_ldx(xp+(XM>=9?32:8));b[n][0]=z0.x;b[n][1]=z0.y;b[n][2]=z0.z;b[n][3]=z0.w;b[n][4]=z1.x;b[n][5]=z1.y;b[n][6]=z1.z;b[n][7]=z1.w;}np_q32_order_point(m,outp);}if constexpr(CP>0&&!NOW){asm volatile("cp.async.wait_group %0;"::"n"(CP-1):"memory");
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l){const uint32_t src=np_q32_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);int4&v=w[s][j][l];asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(src):"memory");}}uint32_t A[RT][NA*16];
#pragma unroll
for(int j=0;j<RT;++j){if constexpr(NOW){
#pragma unroll
for(int a=0;a<NA*16;a++)A[j][a]=0x3f803f80u;}else if(XM!=4||tg==0)np_q32_decode<FMT>(w[s][j],A[j],T0,T1,U0,U1);}if constexpr(CP>0&&!NOW)stage_weights(si%CP,si+CP);
#pragma unroll
for(int n=0;n<MT;++n){if constexpr(NOX){
#pragma unroll
for(int e=0;e<8;++e)b[n][e]=0x3f803f80u;}else if constexpr((XM==0||XM==6||XM==9||XM==10)){b[n][0]=xv[s][n][0].x;b[n][1]=xv[s][n][0].y;b[n][2]=xv[s][n][0].z;b[n][3]=xv[s][n][0].w;b[n][4]=xv[s][n][1].x;b[n][5]=xv[s][n][1].y;b[n][6]=xv[s][n][1].z;b[n][7]=xv[s][n][1].w;}}if(si+ST<KU)load(s,si+ST);np_q32_order_point(m,outp);if constexpr(C12){
#pragma unroll
for(int j=0;j<RT;++j){const uint32_t useq=(XM==4&&tg!=0)?0xFFFFFFFEu:(uint32_t)(si*RT+j);if((nxt>>18)==useq){
                do {
if(lane==(int)((nxt>>13)&31u))np_q32_patch<NA*16>(A[j],nxt);++ep;nxt=ep<32?__shfl_sync(0xffffffffu,my_e,ep):0xFFFFFFFFu;}while((nxt>>18)==useq);}}}if constexpr(XM==4){if(tg==0){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int q=0;q<NA*4;++q)sw[((warp*RT+j)*NA*4+q)*32+lane]=make_int4(A[j][q*4],A[j][q*4+1],A[j][q*4+2],A[j][q*4+3]);}
            __syncthreads();
if(tg!=0){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int q=0;q<NA*4;++q){const int4 v=sw[((warp*RT+j)*NA*4+q)*32+lane];A[j][q*4]=v.x;A[j][q*4+1]=v.y;A[j][q*4+2]=v.z;A[j][q*4+3]=v.w;}}}if constexpr(XM==6||XM==8||XM==10){
#pragma unroll
for(int q=0;q<4;++q)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int j=0;j<RT;++j)np_q32_mma(acc[0][j][n],A[j]+q*4,b[n][2*q],b[n][2*q+1]);}else if constexpr(XM==5){
#pragma unroll
for(int q=0;q<4;++q){
#pragma unroll
for(int np=0;np<(MT+1)/2;++np){const int tok=tg*MT*8+np*16+(lane&7)+(MT==1?0:(lane>>4)*8);const int col=(wk*KU+si)*64+q*16+((lane>>3)&1)*8;const uint32_t addr=np_q32_smem_u32(sx+tok*(K/S+8)+col);uint32_t b0,b1,b2,b3;if constexpr(MT==1)asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(b0),"=r"(b1):"r"(addr));
                else
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3):"r"(addr));
#pragma unroll
for(int j=0;j<RT;++j){np_q32_mma(acc[0][j][np*2],A[j]+q*4,b0,b1);if constexpr(MT>1)np_q32_mma(acc[0][j][np*2+1],A[j]+q*4,b2,b3);}}}
          } else {
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){uint32_t bx[8];if constexpr(XM>=1&&XM<=4&&!NOX){const int tok=min((tg*MT+n)*8+(lane>>2),m-1);const __nv_bfloat16*xp;if constexpr(XM==2||XM==3||XM==5)xp=sx+(size_t)tok*(K/S+8)+(wk*KU+si)*64+(lane&3)*16;else xp=x0+(size_t)tok*K+si*64;uint4 z0,z1;if constexpr(XM==2||XM==3||XM==5){z0=*reinterpret_cast<const uint4*>(xp);z1=*reinterpret_cast<const uint4*>(xp+8);
                } else {
z0=np_q32_ldx(xp);z1=np_q32_ldx(xp+(XM>=9?32:8));}bx[0]=z0.x;bx[1]=z0.y;bx[2]=z0.z;bx[3]=z0.w;bx[4]=z1.x;bx[5]=z1.y;bx[6]=z1.z;bx[7]=z1.w;}
#pragma unroll
for(int q=0;q<4;++q){if constexpr(NOMMA){
#pragma unroll
for(int h=0;h<NA;++h)fold^=A[j][16*h+4*q]^A[j][16*h+4*q+1]^A[j][16*h+4*q+2]^A[j][16*h+4*q+3];fold^=((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q])^((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]);
                } else {
np_q32_mma(acc[0][j][n],A[j]+4*q,((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q]),((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]));if constexpr(HILO)np_q32_mma(acc[NA-1][j][n],A[j]+16+4*q,((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q]),((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]));}}}}if constexpr(XM==4)__syncthreads();}}}if constexpr(CP>0&&!NOW)asm volatile("cp.async.wait_group 0;":::"memory");if(pdl&8)np_gdc_launch();if(pdl&2){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}if constexpr(RO){if constexpr(RO_CODE){if(warp==0){uint32_t a=fold,b=fold^1u,c=fold^2u,d=fold^3u;const uint32_t k=(uint32_t)m|1u;
#pragma unroll
for(int q=0;q<64;++q)asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"" mad.lo.u32 %3, %3, %4, %5;":"+r"(a),"+r"(b),"+r"(c),"+r"(d):"r"(k),"r"(q));fold=a^b^c^d;}}if constexpr(RO_STORE){if((lane&3)==0)np_q32_store(out+rt0*16+(lane>>2),__uint_as_float(fold&0x3fffffffu));
      } else {
if(fold==0x9e3779b9u)np_q32_store(out,1.f);}
      return;
    } else {
float r[RT][MT][4];
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)r[j][n][c]=HILO?acc[0][j][n][c]+acc[NA-1][j][n][c]:acc[0][j][n][c];if constexpr(NOMMA){if(fold==0x9e3779b9u)r[0][0][0]=1.f;}const int RB=WR*RT*16;const int row0=blockIdx.x*RB;if(NORED||(RED==0&&WK==1)){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c){const int tok=(tg*MT+n)*8+2*(lane&3)+(c&1);const int row=(rt0+j)*16+(lane>>2)+8*(c>>1);if(NOSTORE?__float_as_uint(r[j][n][c])==0x9e3779b9u:tok<m)np_q32_store(out+(size_t)tok*N+row,r[j][n][c]);}
        return;
}if constexpr(!NORED){auto emit_full=[&](int idx,float4 v){const int ln=idx&31,rest=idx>>5,n=rest%MTT,tile=rest/MTT;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=n*8+2*(ln&3)+(c&1);const int row=row0+tile*16+(ln>>2)+8*(c>>1);if(tok<m)np_q32_store(out+(size_t)tok*N+row,vv[c]);}};auto emit_compact=[&](int idx,float4 v){const int g=idx&7,rest=idx>>3,t=rest%TV,tile=rest/TV;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=2*t+(c&1);const int row=row0+tile*16+g+8*(c>>1);if(tok<m)np_q32_store(out+(size_t)tok*N+row,vv[c]);}};if constexpr(RED>=5){const int NI=WR*RT*MTT*32;const int OWN=NI/S;float4*recv=reinterpret_cast<float4*>(smem+xbytes+wbytes);auto emit_owned=[&](int idx,float4 v){const int ln=idx&31,rest=idx>>5;const int local_n=rest%(MTT/S),tile=rest/(MTT/S);emit_full((tile*MTT+local_n*S+rank)*32+ln,v);};np_q32_cl_wait();if constexpr(RED==5){
#pragma unroll
for(int j=0;j<RT;j++)
#pragma unroll
for(int n=0;n<MT;n++){const int token_tile=tg*MT+n,dst_rank=token_tile%S;const int idx=((wr*RT+j)*(MTT/S)+token_tile/S)*32+lane;float4*dst=recv+(rank*WK+wk)*OWN+idx;const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);if(rank==dst_rank)*dst=v;else np_q32_st_async4(np_q32_mapa(np_q32_smem_u32(dst),dst_rank),v,np_q32_mapa(bar,dst_rank));}
          } else {
float4*part=recv+S*OWN;
#pragma unroll
for(int j=0;j<RT;j++)
#pragma unroll
for(int n=0;n<MT;n++)part[wk*NI+((wr*RT+j)*MTT+tg*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
            __syncthreads();
np_q32_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v){const int ln=idx&31,rest=idx>>5,token_tile=rest%MTT,tile=rest/MTT;const int dst_rank=token_tile%S;const int owned_idx=(tile*(MTT/S)+token_tile/S)*32+ln;float4*dst=recv+rank*OWN+owned_idx;if(rank==dst_rank)*dst=v;else np_q32_st_async4(np_q32_mapa(np_q32_smem_u32(dst),dst_rank),v,np_q32_mapa(bar,dst_rank));});}
          __syncthreads();
np_q32_wait_bar(bar);np_q32_reduce(recv,OWN,S*(RED==5?WK:1),OWN,tid,nt,emit_owned);}else if constexpr(RED==0||RED==1){float4*part=reinterpret_cast<float4*>(smem+xbytes+wbytes);const int NI=WR*RT*MTT*32;
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)part[(((size_t)warp*RT+j)*MTT+tg*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
          __syncthreads();
if constexpr(RED==0){np_q32_reduce(part,NI,WK,NI,tid,nt,emit_full);
          } else {
float4*csum=part+(size_t)NW*RT*MTT*32;np_q32_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v){csum[idx]=v;});cooperative_groups::cluster_group cl=cooperative_groups::this_cluster();cl.sync();const int rk=(int)cl.block_rank();const int per=(NI+S-1)/S;const int e1=min(NI,(rk+1)*per);for(int idx=rk*per+tid;idx<e1;idx+=nt){float4 v=*cl.map_shared_rank(csum+idx,0);for(int q=1;q<S;++q)np_q32_add4(v,*cl.map_shared_rank(csum+idx,q));emit_full(idx,v);}cl.sync();}
        } else {
const int NIc=RED==4?WR*RT*MTT*32:WR*RT*TV*8;const int t=lane&3,g=lane>>2;float4*recv=reinterpret_cast<float4*>(smem+xbytes+wbytes);if constexpr(RED==2||RED==4){np_q32_cl_wait();if(RED==4||t<TV){const uint32_t rbar=np_q32_mapa(bar,0);
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){const int tn=(tg*MT+n)*4+t;if(RED==4||tn<TV){const int idx=RED==4?((wr*RT+j)*MTT+tg*MT+n)*32+lane:((wr*RT+j)*TV+tn)*8+g;float4*dst=recv+(size_t)(rank*WK+wk)*NIc+idx;const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);if(rank==0)*dst=v;else np_q32_st_async4(np_q32_mapa(np_q32_smem_u32(dst),0),v,rbar);}}}if(rank!=0)return;
            __syncthreads();
np_q32_wait_bar(bar);if constexpr(RED==4)np_q32_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_full);else np_q32_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_compact);
          } else {
float4*part=recv+(size_t)S*NIc;if(RED==4||t<TV){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)if((tg*MT+n)*4+t<TV)part[(size_t)wk*NIc+((wr*RT+j)*TV+(tg*MT+n)*4+t)*8+g]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);}
            __syncthreads();
np_q32_cl_wait();const uint32_t rbar=np_q32_mapa(bar,0);np_q32_reduce(part,NIc,WK,NIc,tid,nt,[&](int idx,float4 v){float4*dst=recv+(size_t)rank*NIc+idx;if(rank==0)*dst=v;else np_q32_st_async4(np_q32_mapa(np_q32_smem_u32(dst),0),v,rbar);});if(rank!=0)return;
            __syncthreads();
np_q32_wait_bar(bar);np_q32_reduce(recv,NIc,S,NIc,tid,nt,emit_compact);}}}}}}static int np_q32_smem_optin(){static int v=-1;if(v<0){int dev=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&v,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);}return v;}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int XM,int TG,int CP>static int np_q32_launch_t(int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){auto kern=np_q32_gemv<FMT,MT,RT,ST,RED,DIAG,NTMAX,CM,CN,CK,CWR,CWK,CKU,CS,XM,TG,CP>;const int policy=query/100;query%=100;if(query==2){cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess)return-10;return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);}if((CM&&m!=CM)||(CN&&N!=CN)||(CK&&K!=CK))return-12;if((CWR&&WR!=CWR)||(CWK&&WK!=CWK)||(CKU&&KU!=CKU)||(CS&&S!=CS))return-12;const int NW=WR*WK,nt=NW*TG*32,RB=WR*RT*16;if(WR<1||WK<1||nt>NTMAX)return-1;if(N%RB)return-2;if((int64_t)S*WK*KU*64!=K)return-3;if((ST!=3&&KU%ST)||KU<ST)return-4;if(m<1||m>MT*TG*8)return-5;if(RED>=5&&(MT*TG)%S)return-14;const bool cl=RED!=0;if(!cl&&S!=1)return-9;if(cl&&(S<2||S>16))return-9;const int TV=std::min(4*MT*TG,(m+1)/2);size_t sm=0;if(!(DIAG&28)){if(RED==0)sm=WK>1?(size_t)NW*RT*MT*TG*512:0;else if(RED==5)sm=(size_t)NW*RT*MT*TG*512;else if(RED==6)sm=(size_t)(1+WK)*WR*RT*MT*TG*512;else if(RED==1)sm=(size_t)(NW+WR)*RT*MT*TG*512;else if(RED==2||RED==4)sm=(size_t)S*NW*RT*(RED==4?MT*TG*4:TV)*128;else sm=(size_t)(S+WK)*WR*RT*TV*128;}if(XM==2||XM==3||XM==5)sm+=(size_t)MT*TG*8*(K/S+8)*2;if(XM==4)sm+=(size_t)WR*WK*RT*NpQ32Fmt<FMT>::NA*2048;sm+=(size_t)CP*NW*RT*NpQ32Fmt<FMT>::NL*512;static int max_dyn=-1;if(max_dyn<0){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,kern);max_dyn=np_q32_smem_optin()-(int)fa.sharedSizeBytes;cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,max_dyn);if(cl)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);}if((int64_t)sm>max_dyn)return-6;cudaLaunchConfig_t lc={};cudaLaunchAttribute at[2];lc.gridDim=dim3(N/RB,S,1);lc.blockDim=dim3(nt,1,1);lc.dynamicSmemBytes=sm;lc.stream=(cudaStream_t)stream;if(cl){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=1;at[0].val.clusterDim.y=S;at[0].val.clusterDim.z=1;lc.attrs=at;at[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;at[1].val.clusterSchedulingPolicyPreference=static_cast<cudaClusterSchedulingPolicy>(policy);lc.numAttrs=2;}if(query==3){int v=0;cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm);return e==cudaSuccess?v:-11;}if(query==4)return(int)sm;if(query==1){
    int v = 0;
cudaError_t e=cl?cudaOccupancyMaxActiveClusters(&v,kern,&lc):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm);cudaGetLastError();return e==cudaSuccess?v:-11;}cudaLaunchAttribute np_at[3];for(unsigned i=0;i<lc.numAttrs;++i)np_at[i]=lc.attrs[i];if(pdl&3){np_at[lc.numAttrs].id=cudaLaunchAttributeProgrammaticStreamSerialization;np_at[lc.numAttrs].val.programmaticStreamSerializationAllowed=1;++lc.numAttrs;}lc.attrs=np_at;cudaLaunchKernelEx(&lc,kern,reinterpret_cast<const int4*>(wp),reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<void*>(out),reinterpret_cast<const uint32_t*>(esc),m,N,K,WR,WK,KU,(uint32_t)(t01&0xffffffff),(uint32_t)((uint64_t)t01>>32),(uint32_t)(u01&0xffffffff),(uint32_t)((uint64_t)u01>>32),pdl);return cudaGetLastError()==cudaSuccess?0:-8;}int np_q32_launch(int inst,int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){switch(inst){
@@NP_Q32_CASES@@
default:return-99;}}
#define DC2_DECODE 5
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define NP_P32D __device__ __forceinline__
NP_P32D int4 np_p32_ldw(const int4*p){int4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_P32D uint4 np_p32_ldx(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_P32D uint32_t np_p32_lde(const uint32_t*p){uint32_t v;asm volatile("ld.global.nc.u32 %0, [%1];":"=r"(v):"l"(p));return v;}NP_P32D uint32_t np_p32_prmt(uint32_t a,uint32_t b,uint32_t s){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(s));
  return d;
}NP_P32D void np_p32_mma(float(&c)[4],const uint32_t*a,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
NP_P32D uint32_t np_p32_mul(uint32_t a,uint32_t scale){uint32_t d;asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(scale));
  return d;
}NP_P32D uint32_t np_p32_mask_bias(uint32_t a){uint32_t d;asm("lop3.b32 %0, %1, 0x87ff87ff, 0x40004000, 0xea;":"=r"(d):"r"(a));
  return d;
}NP_P32D void np_p32_dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t*a){uint32_t rotated;asm("shf.r.wrap.b32 %0, %1, %1, 4;":"=r"(rotated):"r"(C));const uint32_t low_high=(C&0x87878787u)+T0;const uint32_t high_high=(rotated&0x87878787u)+T0;a[0]=np_p32_prmt(L0,low_high,0x5140u);a[1]=np_p32_prmt(L0,low_high,0x7362u);a[2]=np_p32_prmt(L1,high_high,0x5140u);a[3]=np_p32_prmt(L1,high_high,0x7362u);}__device__ __noinline__ void np_p32_never(void*p){asm volatile("trap;");}NP_P32D void np_p32_order_point(int m,void*p){uint32_t t;asm volatile("mov.u32 %0, %%clock;":"=r"(t));if((t&(uint32_t)m)==0x7fffffffu)np_p32_never(p);}NP_P32D uint32_t np_p32_smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}NP_P32D uint32_t np_p32_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}NP_P32D uint32_t np_p32_mapa(uint32_t a,uint32_t rank){uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(a),"r"(rank));
  return d;
}NP_P32D void np_p32_mbar_init(uint32_t bar,uint32_t count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}NP_P32D void np_p32_mbar_expect(uint32_t bar,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(tx):"memory");}NP_P32D void np_p32_fence_init(){asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}NP_P32D void np_p32_cl_arrive(){asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");}NP_P32D void np_p32_cl_wait(){asm volatile("barrier.cluster.wait.aligned;":::"memory");}NP_P32D void np_p32_st_async4(uint32_t ra,float4 v,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rbar):"memory");}NP_P32D bool np_p32_mbar_try(uint32_t bar){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"" selp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar):"memory");return ok!=0;}NP_P32D uint64_t np_p32_gtime(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}NP_P32D void np_p32_wait_bar(uint32_t bar){if(np_p32_mbar_try(bar))return;const uint64_t t0=np_p32_gtime();while(!np_p32_mbar_try(bar))if(np_p32_gtime()-t0>20000000ull)__trap();}NP_P32D void np_p32_add4(float4&a,const float4&b){a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;}NP_P32D void np_p32_store(__nv_bfloat16*p,float v){*p=__float2bfloat16_rn(v);}NP_P32D void np_p32_store(float*p,float v){*p=v;}template<int FMT>struct NpP32Fmt;template<>struct NpP32Fmt<0>{static constexpr int NL=4,NA=1;};template<>struct NpP32Fmt<1>{static constexpr int NL=3,NA=1;};template<>struct NpP32Fmt<2>{static constexpr int NL=8,NA=2;};template<>struct NpP32Fmt<3>{static constexpr int NL=6,NA=2;};template<int FMT>NP_P32D void np_p32_decode(const int4(&w)[NpP32Fmt<FMT>::NL],uint32_t(&A)[NpP32Fmt<FMT>::NA*16],uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1){if constexpr(FMT==0||FMT==2){
#pragma unroll
for(int l=0;l<NpP32Fmt<FMT>::NL;++l){A[4*l+0]=(uint32_t)w[l].x;A[4*l+1]=(uint32_t)w[l].y;A[4*l+2]=(uint32_t)w[l].z;A[4*l+3]=(uint32_t)w[l].w;}
  } else {
#pragma unroll
for(int h=0;h<NpP32Fmt<FMT>::NA;++h){const int4*u=w+3*h;const uint32_t t0=h?U0:T0,t1=h?U1:T1;np_p32_dec(u[0].x,u[0].y,u[2].x,t0,t1,A+16*h+0);np_p32_dec(u[0].z,u[0].w,u[2].y,t0,t1,A+16*h+4);np_p32_dec(u[1].x,u[1].y,u[2].z,t0,t1,A+16*h+8);np_p32_dec(u[1].z,u[1].w,u[2].w,t0,t1,A+16*h+12);}}}template<int NR>NP_P32D void np_p32_patch(uint32_t(&A)[NR],uint32_t e){const uint32_t reg=(e>>8)&31u;const uint32_t xr=(e&0x7Fu)<<(8+((e>>7)&1u)*16);
#pragma unroll
for(int r=0;r<NR;++r)if(reg==(uint32_t)r)A[r]^=xr;}template<class Emit>NP_P32D void np_p32_reduce(const float4*src,int NI,int P,int PSTR,int tid,int nt,Emit emit){for(int idx=tid;idx<NI;idx+=nt){float4 v=make_float4(0.f,0.f,0.f,0.f);for(int p=0;p<P;++p)np_p32_add4(v,src[(size_t)p*PSTR+idx]);emit(idx,v);}}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int XM,int TG,int CP>__global__ void __launch_bounds__(NTMAX,2)np_p32_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* x /* np */, void* __restrict__ outp,
const uint32_t*__restrict__ esc,int m_arg,int N_arg,int K_arg,int WR_arg,int WK_arg,int KU_arg,uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1,int pdl){const int m=CM?CM:m_arg;const int N=CN?CN:N_arg,K=CK?CK:K_arg;const int WR=CWR?CWR:WR_arg,WK=CWK?CWK:WK_arg,KU=CKU?CKU:KU_arg;constexpr int NL=NpP32Fmt<FMT>::NL,NA=NpP32Fmt<FMT>::NA,MTT=MT*TG;constexpr bool NOW=DIAG&256;constexpr bool C12=(FMT==1||FMT==3)&&!NOW;constexpr bool HILO=FMT>=2;constexpr bool NOMMA=DIAG&1,NOX=DIAG&2,NORED=DIAG&4,RO=DIAG&8,EMPTY=DIAG&16;constexpr bool RO_STORE=DIAG&32,RO_CODE=DIAG&64,NOSTORE=DIAG&128;constexpr bool PUSH=(RED==2||RED==3||RED==4)&&!NORED&&!RO&&!EMPTY;using OutT=typename std::conditional<HILO,float, __nv_bfloat16>::type;OutT*out=reinterpret_cast<OutT*>(outp);extern __shared__ __align__(16)unsigned char smem[];__shared__ __align__(8)uint64_t s_bar;const int xbytes=(XM==2||XM==3||XM==5)?MTT*8*(K/(CS?CS:gridDim.y)+8)*2:0;
 __nv_bfloat16*sx=reinterpret_cast<__nv_bfloat16*>(smem);const int rawbytes=CP*WR*WK*RT*NL*512;const int wbytes=rawbytes+(XM==4?CWR*CWK*RT*NA*2048:0);int4*sw=reinterpret_cast<int4*>(smem+xbytes);if constexpr(EMPTY){
    return;
  } else {
if(pdl&4)np_gdc_launch();const int tid=threadIdx.x,pw=tid>>5,warp=pw/TG,tg=pw%TG,lane=tid&31;const int nt=CWR?CWR*CWK*TG*32:blockDim.x;const int NW=WR*WK,wr=warp%WR,wk=warp/WR;const int S=CS?CS:gridDim.y;const int GX=CN?CN/(WR*RT*16):gridDim.x;const int G=GX*S*NW;const int gw=(blockIdx.y*GX+blockIdx.x)*NW+warp;const int rt0=(blockIdx.x*WR+wr)*RT;const int c0=(blockIdx.y*WK+wk)*KU;const int TV=min(4*MTT,(m+1)>>1);const uint32_t bar=np_p32_smem_u32(&s_bar);uint32_t rank=0;if constexpr(PUSH){rank=np_p32_rank();if(rank==0&&tid==0){const uint32_t parts=(RED==2||RED==4)?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);np_p32_mbar_init(bar,1);np_p32_mbar_expect(bar,parts*RT*(RED==4?MTT*4:TV)*128u);np_p32_fence_init();}np_p32_cl_arrive();}if constexpr(XM==2||XM==3||XM==5){
      if (pdl & 1) { np_gdc_wait(); if (!(pdl & 12)) np_gdc_launch(); }
}if constexpr(XM==2||XM==3||XM==5){const int ks=K/S;for(int v=tid;v<MTT*8*ks/8;v+=nt){const int t=v/(ks/8),c=v%(ks/8);const void*src=x+(size_t)min(t,m-1)*K+blockIdx.y*ks+c*8;void*dst=sx+t*(ks+8)+c*8;if constexpr(XM==3||XM==5){const uint32_t sa=np_p32_smem_u32(dst);asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sa),"l"(src):"memory");}else*reinterpret_cast<uint4*>(dst)=np_p32_ldx(src);}if constexpr(XM==3||XM==5)asm volatile("cp.async.commit_group;":::"memory");else __syncthreads();}uint32_t my_e=0xFFFFFFFFu;if constexpr(C12&&!RO)my_e=np_p32_lde(esc+(size_t)gw*32+lane);const int4*wq=wp+(size_t)gw*(RT*NL*32)+lane;const size_t sstride=(size_t)G*(RT*NL*32);const __nv_bfloat16*x0=x+(size_t)c0*64+(lane&3)*(XM>=9?8:16);int4*rawring=reinterpret_cast<int4*>(smem+xbytes);
    auto stage_weights = [&](int slot, int si) {
if constexpr(CP>0&&!NOW){if(si<KU){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l){const uint32_t dst=np_p32_smem_u32(rawring+(((slot*NW+warp)*RT+j)*NL+l)*32+lane);const int4*src=wq+(size_t)si*sstride+(j*NL+l)*32;asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");}}asm volatile("cp.async.commit_group;":::"memory");}};
#pragma unroll
for(int q=0;q<CP;++q)stage_weights(q,q);int4 w[ST][RT][NL];uint4 xv[ST][MT][2];
    auto load_w = [&](int slot, int s) {  // np: split into weights / x
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)if constexpr(CP==0&&!NOW)if(XM!=4||tg==0)w[slot][j][l]=np_p32_ldw(wq+(size_t)s*sstride+(j*NL+l)*32);};auto load_x=[&](int slot,int s){if constexpr(!NOX&&!RO&&(XM==0||XM==6||XM==9||XM==10)){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min((tg*MT+n)*8+(lane>>2),m-1)*K+s*64;xv[slot][n][0]=np_p32_ldx(xp);xv[slot][n][1]=np_p32_ldx(xp+(XM>=9?32:8));}}};auto load=[&](int slot,int s){load_w(slot,s);load_x(slot,s);};
#pragma unroll
for(int s=0;s<ST;++s)load_w(s,s);if(!(XM==2||XM==3||XM==5)&&(pdl&1)){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}
#pragma unroll
for(int s=0;s<ST;++s)load_x(s,s);np_p32_order_point(m,outp);if constexpr(XM==3||XM==5){asm volatile("cp.async.wait_group 0;":::"memory");
      __syncthreads();
}float acc[NA][RT][MT][4];
#pragma unroll
for(int h=0;h<NA;++h)
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)acc[h][j][n][c]=0.f;uint32_t fold=0;uint32_t nxt=0xFFFFFFFFu;int ep=0;if constexpr(C12&&!RO)nxt=__shfl_sync(0xffffffffu,my_e,0);
#pragma unroll 1
for(int i=0;i<KU;i+=ST){
#pragma unroll
for(int s=0;s<ST;++s){const int si=i+s;if(ST==3&&si>=KU)break;if constexpr(RO){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)fold^=(uint32_t)(w[s][j][l].x^w[s][j][l].y^w[s][j][l].z^w[s][j][l].w);if(si+ST<KU)load(s,si+ST);np_p32_order_point(m,outp);
        } else {
uint32_t b[MT][8];if constexpr(!NOX&&(XM==7||XM==8||XM==11)){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min((tg*MT+n)*8+(lane>>2),m-1)*K+si*64;const uint4 z0=np_p32_ldx(xp),z1=np_p32_ldx(xp+(XM>=9?32:8));b[n][0]=z0.x;b[n][1]=z0.y;b[n][2]=z0.z;b[n][3]=z0.w;b[n][4]=z1.x;b[n][5]=z1.y;b[n][6]=z1.z;b[n][7]=z1.w;}np_p32_order_point(m,outp);}if constexpr(CP>0&&!NOW){asm volatile("cp.async.wait_group %0;"::"n"(CP-1):"memory");
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l){const uint32_t src=np_p32_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);int4&v=w[s][j][l];asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(src):"memory");}}if constexpr(CP>0&&!NOW)stage_weights(si%CP,si+CP);uint32_t A[RT][NA*16];
#pragma unroll
for(int j=0;j<RT;++j){if constexpr(NOW){
#pragma unroll
for(int a=0;a<NA*16;a++)A[j][a]=0x3f803f80u;}else if(XM!=4||tg==0)np_p32_decode<FMT>(w[s][j],A[j],T0,T1,U0,U1);}
#pragma unroll
for(int n=0;n<MT;++n){if constexpr(NOX){
#pragma unroll
for(int e=0;e<8;++e)b[n][e]=0x3f803f80u;}else if constexpr((XM==0||XM==6||XM==9||XM==10)){b[n][0]=xv[s][n][0].x;b[n][1]=xv[s][n][0].y;b[n][2]=xv[s][n][0].z;b[n][3]=xv[s][n][0].w;b[n][4]=xv[s][n][1].x;b[n][5]=xv[s][n][1].y;b[n][6]=xv[s][n][1].z;b[n][7]=xv[s][n][1].w;}}if(si+ST<KU)load(s,si+ST);np_p32_order_point(m,outp);if constexpr(C12){
#pragma unroll
for(int j=0;j<RT;++j){const uint32_t useq=(XM==4&&tg!=0)?0xFFFFFFFEu:(uint32_t)(si*RT+j);if((nxt>>18)==useq){
                do {
if(lane==(int)((nxt>>13)&31u))np_p32_patch<NA*16>(A[j],nxt);++ep;nxt=ep<32?__shfl_sync(0xffffffffu,my_e,ep):0xFFFFFFFFu;}while((nxt>>18)==useq);}}}if constexpr(XM==4){if(tg==0){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int q=0;q<NA*4;++q)sw[((warp*RT+j)*NA*4+q)*32+lane]=make_int4(A[j][q*4],A[j][q*4+1],A[j][q*4+2],A[j][q*4+3]);}
            __syncthreads();
if(tg!=0){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int q=0;q<NA*4;++q){const int4 v=sw[((warp*RT+j)*NA*4+q)*32+lane];A[j][q*4]=v.x;A[j][q*4+1]=v.y;A[j][q*4+2]=v.z;A[j][q*4+3]=v.w;}}}if constexpr(XM==6||XM==8||XM==10){
#pragma unroll
for(int q=0;q<4;++q)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int j=0;j<RT;++j)np_p32_mma(acc[0][j][n],A[j]+q*4,b[n][2*q],b[n][2*q+1]);}else if constexpr(XM==5){
#pragma unroll
for(int q=0;q<4;++q){
#pragma unroll
for(int np=0;np<(MT+1)/2;++np){const int tok=tg*MT*8+np*16+(lane&7)+(MT==1?0:(lane>>4)*8);const int col=(wk*KU+si)*64+q*16+((lane>>3)&1)*8;const uint32_t addr=np_p32_smem_u32(sx+tok*(K/S+8)+col);uint32_t b0,b1,b2,b3;if constexpr(MT==1)asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(b0),"=r"(b1):"r"(addr));
                else
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3):"r"(addr));
#pragma unroll
for(int j=0;j<RT;++j){np_p32_mma(acc[0][j][np*2],A[j]+q*4,b0,b1);if constexpr(MT>1)np_p32_mma(acc[0][j][np*2+1],A[j]+q*4,b2,b3);}}}
          } else {
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){uint32_t bx[8];if constexpr(XM>=1&&XM<=4&&!NOX){const int tok=min((tg*MT+n)*8+(lane>>2),m-1);const __nv_bfloat16*xp;if constexpr(XM==2||XM==3||XM==5)xp=sx+(size_t)tok*(K/S+8)+(wk*KU+si)*64+(lane&3)*16;else xp=x0+(size_t)tok*K+si*64;uint4 z0,z1;if constexpr(XM==2||XM==3||XM==5){z0=*reinterpret_cast<const uint4*>(xp);z1=*reinterpret_cast<const uint4*>(xp+8);
                } else {
z0=np_p32_ldx(xp);z1=np_p32_ldx(xp+(XM>=9?32:8));}bx[0]=z0.x;bx[1]=z0.y;bx[2]=z0.z;bx[3]=z0.w;bx[4]=z1.x;bx[5]=z1.y;bx[6]=z1.z;bx[7]=z1.w;}
#pragma unroll
for(int q=0;q<4;++q){if constexpr(NOMMA){
#pragma unroll
for(int h=0;h<NA;++h)fold^=A[j][16*h+4*q]^A[j][16*h+4*q+1]^A[j][16*h+4*q+2]^A[j][16*h+4*q+3];fold^=((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q])^((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]);
                } else {
np_p32_mma(acc[0][j][n],A[j]+4*q,((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q]),((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]));if constexpr(HILO)np_p32_mma(acc[NA-1][j][n],A[j]+16+4*q,((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q]),((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]));}}}}if constexpr(XM==4)__syncthreads();}}}if constexpr(CP>0&&!NOW)asm volatile("cp.async.wait_group 0;":::"memory");if(pdl&8)np_gdc_launch();if(pdl&2){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}if constexpr(RO){if constexpr(RO_CODE){if(warp==0){uint32_t a=fold,b=fold^1u,c=fold^2u,d=fold^3u;const uint32_t k=(uint32_t)m|1u;
#pragma unroll
for(int q=0;q<64;++q)asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"" mad.lo.u32 %3, %3, %4, %5;":"+r"(a),"+r"(b),"+r"(c),"+r"(d):"r"(k),"r"(q));fold=a^b^c^d;}}if constexpr(RO_STORE){if((lane&3)==0)np_p32_store(out+rt0*16+(lane>>2),__uint_as_float(fold&0x3fffffffu));
      } else {
if(fold==0x9e3779b9u)np_p32_store(out,1.f);}
      return;
    } else {
float r[RT][MT][4];
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)r[j][n][c]=HILO?acc[0][j][n][c]+acc[NA-1][j][n][c]:acc[0][j][n][c];if constexpr(NOMMA){if(fold==0x9e3779b9u)r[0][0][0]=1.f;}const int RB=WR*RT*16;const int row0=blockIdx.x*RB;if(NORED||(RED==0&&WK==1)){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c){const int tok=(tg*MT+n)*8+2*(lane&3)+(c&1);const int row=(rt0+j)*16+(lane>>2)+8*(c>>1);if(NOSTORE?__float_as_uint(r[j][n][c])==0x9e3779b9u:tok<m)np_p32_store(out+(size_t)tok*N+row,r[j][n][c]);}
        return;
}if constexpr(!NORED){auto emit_full=[&](int idx,float4 v){const int ln=idx&31,rest=idx>>5,n=rest%MTT,tile=rest/MTT;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=n*8+2*(ln&3)+(c&1);const int row=row0+tile*16+(ln>>2)+8*(c>>1);if(tok<m)np_p32_store(out+(size_t)tok*N+row,vv[c]);}};auto emit_compact=[&](int idx,float4 v){const int g=idx&7,rest=idx>>3,t=rest%TV,tile=rest/TV;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=2*t+(c&1);const int row=row0+tile*16+g+8*(c>>1);if(tok<m)np_p32_store(out+(size_t)tok*N+row,vv[c]);}};if constexpr(RED==0||RED==1){float4*part=reinterpret_cast<float4*>(smem+xbytes+wbytes);const int NI=WR*RT*MTT*32;
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)part[(((size_t)warp*RT+j)*MTT+tg*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
          __syncthreads();
if constexpr(RED==0){np_p32_reduce(part,NI,WK,NI,tid,nt,emit_full);
          } else {
float4*csum=part+(size_t)NW*RT*MTT*32;np_p32_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v){csum[idx]=v;});cooperative_groups::cluster_group cl=cooperative_groups::this_cluster();cl.sync();const int rk=(int)cl.block_rank();const int per=(NI+S-1)/S;const int e1=min(NI,(rk+1)*per);for(int idx=rk*per+tid;idx<e1;idx+=nt){float4 v=*cl.map_shared_rank(csum+idx,0);for(int q=1;q<S;++q)np_p32_add4(v,*cl.map_shared_rank(csum+idx,q));emit_full(idx,v);}cl.sync();}
        } else {
const int NIc=RED==4?WR*RT*MTT*32:WR*RT*TV*8;const int t=lane&3,g=lane>>2;float4*recv=reinterpret_cast<float4*>(smem+xbytes+wbytes);if constexpr(RED==2||RED==4){np_p32_cl_wait();if(RED==4||t<TV){const uint32_t rbar=np_p32_mapa(bar,0);
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){const int tn=(tg*MT+n)*4+t;if(RED==4||tn<TV){const int idx=RED==4?((wr*RT+j)*MTT+tg*MT+n)*32+lane:((wr*RT+j)*TV+tn)*8+g;float4*dst=recv+(size_t)(rank*WK+wk)*NIc+idx;const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);if(rank==0)*dst=v;else np_p32_st_async4(np_p32_mapa(np_p32_smem_u32(dst),0),v,rbar);}}}if(rank!=0)return;
            __syncthreads();
np_p32_wait_bar(bar);if constexpr(RED==4)np_p32_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_full);else np_p32_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_compact);
          } else {
float4*part=recv+(size_t)S*NIc;if(RED==4||t<TV){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)if((tg*MT+n)*4+t<TV)part[(size_t)wk*NIc+((wr*RT+j)*TV+(tg*MT+n)*4+t)*8+g]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);}
            __syncthreads();
np_p32_cl_wait();const uint32_t rbar=np_p32_mapa(bar,0);np_p32_reduce(part,NIc,WK,NIc,tid,nt,[&](int idx,float4 v){float4*dst=recv+(size_t)rank*NIc+idx;if(rank==0)*dst=v;else np_p32_st_async4(np_p32_mapa(np_p32_smem_u32(dst),0),v,rbar);});if(rank!=0)return;
            __syncthreads();
np_p32_wait_bar(bar);np_p32_reduce(recv,NIc,S,NIc,tid,nt,emit_compact);}}}}}}static int np_p32_smem_optin(){static int v=-1;if(v<0){int dev=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&v,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);}return v;}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int XM,int TG,int CP>static int np_p32_launch_t(int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){auto kern=np_p32_gemv<FMT,MT,RT,ST,RED,DIAG,NTMAX,CM,CN,CK,CWR,CWK,CKU,CS,XM,TG,CP>;const int policy=query/100;query%=100;if(query==2){cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess)return-10;return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);}if((CM&&m!=CM)||(CN&&N!=CN)||(CK&&K!=CK))return-12;if((CWR&&WR!=CWR)||(CWK&&WK!=CWK)||(CKU&&KU!=CKU)||(CS&&S!=CS))return-12;const int NW=WR*WK,nt=NW*TG*32,RB=WR*RT*16;if(WR<1||WK<1||nt>NTMAX)return-1;if(N%RB)return-2;if((int64_t)S*WK*KU*64!=K)return-3;if((ST!=3&&KU%ST)||KU<ST)return-4;if(m<1||m>MT*TG*8)return-5;const bool cl=RED!=0;if(!cl&&S!=1)return-9;if(cl&&(S<2||S>16))return-9;const int TV=std::min(4*MT*TG,(m+1)/2);size_t sm=0;if(!(DIAG&28)){if(RED==0)sm=WK>1?(size_t)NW*RT*MT*TG*512:0;else if(RED==1)sm=(size_t)(NW+WR)*RT*MT*TG*512;else if(RED==2||RED==4)sm=(size_t)S*NW*RT*(RED==4?MT*TG*4:TV)*128;else sm=(size_t)(S+WK)*WR*RT*TV*128;}if(XM==2||XM==3||XM==5)sm+=(size_t)MT*TG*8*(K/S+8)*2;if(XM==4)sm+=(size_t)WR*WK*RT*NpP32Fmt<FMT>::NA*2048;sm+=(size_t)CP*NW*RT*NpP32Fmt<FMT>::NL*512;static int max_dyn=-1;if(max_dyn<0){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,kern);max_dyn=np_p32_smem_optin()-(int)fa.sharedSizeBytes;cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,max_dyn);if(cl)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);}if((int64_t)sm>max_dyn)return-6;cudaLaunchConfig_t lc={};cudaLaunchAttribute at[2];lc.gridDim=dim3(N/RB,S,1);lc.blockDim=dim3(nt,1,1);lc.dynamicSmemBytes=sm;lc.stream=(cudaStream_t)stream;if(cl){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=1;at[0].val.clusterDim.y=S;at[0].val.clusterDim.z=1;lc.attrs=at;at[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;at[1].val.clusterSchedulingPolicyPreference=static_cast<cudaClusterSchedulingPolicy>(policy);lc.numAttrs=2;}if(query==3){int v=0;cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm);return e==cudaSuccess?v:-11;}if(query==4)return(int)sm;if(query==1){
    int v = 0;
cudaError_t e=cl?cudaOccupancyMaxActiveClusters(&v,kern,&lc):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm);cudaGetLastError();return e==cudaSuccess?v:-11;}cudaLaunchAttribute np_at[3];for(unsigned i=0;i<lc.numAttrs;++i)np_at[i]=lc.attrs[i];if(pdl&3){np_at[lc.numAttrs].id=cudaLaunchAttributeProgrammaticStreamSerialization;np_at[lc.numAttrs].val.programmaticStreamSerializationAllowed=1;++lc.numAttrs;}lc.attrs=np_at;cudaLaunchKernelEx(&lc,kern,reinterpret_cast<const int4*>(wp),reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<void*>(out),reinterpret_cast<const uint32_t*>(esc),m,N,K,WR,WK,KU,(uint32_t)(t01&0xffffffff),(uint32_t)((uint64_t)t01>>32),(uint32_t)(u01&0xffffffff),(uint32_t)((uint64_t)u01>>32),pdl);return cudaGetLastError()==cudaSuccess?0:-8;}int np_p32_launch(int inst,int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){switch(inst){
@@NP_P32_CASES@@
default:return-99;}}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
#define NP_O16D __device__ __forceinline__
NP_O16D int4 np_o16_ldw(const int4*p){int4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_O16D uint4 np_o16_ldx(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}NP_O16D uint32_t np_o16_lde(const uint32_t*p){uint32_t v;asm volatile("ld.global.nc.u32 %0, [%1];":"=r"(v):"l"(p));return v;}NP_O16D uint32_t np_o16_prmt(uint32_t a,uint32_t b,uint32_t s){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(s));
  return d;
}NP_O16D void np_o16_mma(float(&c)[4],const uint32_t*a,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
NP_O16D void np_o16_dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t*a){const uint32_t cm=C&0x77777777u;const uint32_t hlo=np_o16_prmt(T0,T1,cm);const uint32_t hhi=np_o16_prmt(T0,T1,cm>>16);a[0]=np_o16_prmt(L0,hlo,0x5140u)|((C<<12)&0x80008000u);a[1]=np_o16_prmt(L0,hlo,0x7362u)|((C<<8)&0x80008000u);a[2]=np_o16_prmt(L1,hhi,0x5140u)|((C<<4)&0x80008000u);a[3]=np_o16_prmt(L1,hhi,0x7362u)|(C&0x80008000u);}__device__ __noinline__ void np_o16_never(void*p){asm volatile("trap;");}NP_O16D void np_o16_order_point(int m,void*p){uint32_t t;asm volatile("mov.u32 %0, %%clock;":"=r"(t));if((t&(uint32_t)m)==0x7fffffffu)np_o16_never(p);}NP_O16D uint32_t np_o16_smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}NP_O16D uint32_t np_o16_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}NP_O16D uint32_t np_o16_mapa(uint32_t a,uint32_t rank){uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(a),"r"(rank));
  return d;
}NP_O16D void np_o16_mbar_init(uint32_t bar,uint32_t count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}NP_O16D void np_o16_mbar_expect(uint32_t bar,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(tx):"memory");}NP_O16D void np_o16_fence_init(){asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}NP_O16D void np_o16_cl_arrive(){asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");}NP_O16D void np_o16_cl_wait(){asm volatile("barrier.cluster.wait.aligned;":::"memory");}NP_O16D void np_o16_st_async4(uint32_t ra,float4 v,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rbar):"memory");}NP_O16D bool np_o16_mbar_try(uint32_t bar){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"" selp.u32 %0, 1, 0, p;\n}":"=r"(ok):"r"(bar):"memory");return ok!=0;}NP_O16D uint64_t np_o16_gtime(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}NP_O16D void np_o16_wait_bar(uint32_t bar){if(np_o16_mbar_try(bar))return;const uint64_t t0=np_o16_gtime();while(!np_o16_mbar_try(bar))if(np_o16_gtime()-t0>20000000ull)__trap();}NP_O16D void np_o16_add4(float4&a,const float4&b){a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;}NP_O16D void np_o16_store(__nv_bfloat16*p,float v){*p=__float2bfloat16_rn(v);}NP_O16D void np_o16_store(float*p,float v){*p=v;}template<int FMT>struct NpO16Fmt;template<>struct NpO16Fmt<0>{static constexpr int NL=4,NA=1;};template<>struct NpO16Fmt<1>{static constexpr int NL=3,NA=1;};template<>struct NpO16Fmt<2>{static constexpr int NL=8,NA=2;};template<>struct NpO16Fmt<3>{static constexpr int NL=6,NA=2;};template<int FMT>NP_O16D void np_o16_decode(const int4(&w)[NpO16Fmt<FMT>::NL],uint32_t(&A)[NpO16Fmt<FMT>::NA*16],uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1){if constexpr(FMT==0||FMT==2){
#pragma unroll
for(int l=0;l<NpO16Fmt<FMT>::NL;++l){A[4*l+0]=(uint32_t)w[l].x;A[4*l+1]=(uint32_t)w[l].y;A[4*l+2]=(uint32_t)w[l].z;A[4*l+3]=(uint32_t)w[l].w;}
  } else {
#pragma unroll
for(int h=0;h<NpO16Fmt<FMT>::NA;++h){const int4*u=w+3*h;const uint32_t t0=h?U0:T0,t1=h?U1:T1;np_o16_dec(u[0].x,u[0].y,u[2].x,t0,t1,A+16*h+0);np_o16_dec(u[0].z,u[0].w,u[2].y,t0,t1,A+16*h+4);np_o16_dec(u[1].x,u[1].y,u[2].z,t0,t1,A+16*h+8);np_o16_dec(u[1].z,u[1].w,u[2].w,t0,t1,A+16*h+12);}}}template<int NR>NP_O16D void np_o16_patch(uint32_t(&A)[NR],uint32_t e){const uint32_t reg=(e>>8)&31u;const uint32_t xr=(e&0x7Fu)<<(8+((e>>7)&1u)*16);
#pragma unroll
for(int r=0;r<NR;++r)if(reg==(uint32_t)r)A[r]^=xr;}template<class Emit>NP_O16D void np_o16_reduce(const float4*src,int NI,int P,int PSTR,int tid,int nt,Emit emit){for(int idx=tid;idx<NI;idx+=nt){float4 v=make_float4(0.f,0.f,0.f,0.f);for(int p=0;p<P;++p)np_o16_add4(v,src[(size_t)p*PSTR+idx]);emit(idx,v);}}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int XM,int TG>__global__ void __launch_bounds__(NTMAX)np_o16_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* x /* np */, void* __restrict__ outp,
const uint32_t*__restrict__ esc,int m_arg,int N_arg,int K_arg,int WR_arg,int WK_arg,int KU_arg,uint32_t T0,uint32_t T1,uint32_t U0,uint32_t U1,int pdl){const int m=CM?CM:m_arg;const int N=CN?CN:N_arg,K=CK?CK:K_arg;const int WR=CWR?CWR:WR_arg,WK=CWK?CWK:WK_arg,KU=CKU?CKU:KU_arg;constexpr int NL=NpO16Fmt<FMT>::NL,NA=NpO16Fmt<FMT>::NA,MTT=MT*TG;constexpr bool C12=FMT==1||FMT==3;constexpr bool HILO=FMT>=2;constexpr bool NOMMA=DIAG&1,NOX=DIAG&2,NORED=DIAG&4,RO=DIAG&8,EMPTY=DIAG&16;constexpr bool RO_STORE=DIAG&32,RO_CODE=DIAG&64,NOSTORE=DIAG&128;constexpr bool PUSH=(RED==2||RED==3||RED==4)&&!NORED&&!RO&&!EMPTY;using OutT=typename std::conditional<HILO,float, __nv_bfloat16>::type;OutT*out=reinterpret_cast<OutT*>(outp);extern __shared__ __align__(16)unsigned char smem[];__shared__ __align__(8)uint64_t s_bar;const int xbytes=(XM==2||XM==3||XM==5)?MTT*8*(K/(CS?CS:gridDim.y)+8)*2:0;
 __nv_bfloat16*sx=reinterpret_cast<__nv_bfloat16*>(smem);const int wbytes=XM==4?CWR*CWK*RT*NA*2048:0;int4*sw=reinterpret_cast<int4*>(smem+xbytes);if constexpr(EMPTY){
    return;
  } else {
if(pdl&4)np_gdc_launch();const int tid=threadIdx.x,pw=tid>>5,warp=pw/TG,tg=pw%TG,lane=tid&31;const int nt=CWR?CWR*CWK*TG*32:blockDim.x;const int NW=WR*WK,wr=warp%WR,wk=warp/WR;const int S=CS?CS:gridDim.y;const int GX=CN?CN/(WR*RT*16):gridDim.x;const int G=GX*S*NW;const int gw=(blockIdx.y*GX+blockIdx.x)*NW+warp;const int rt0=(blockIdx.x*WR+wr)*RT;const int c0=(blockIdx.y*WK+wk)*KU;const int TV=min(4*MTT,(m+1)>>1);const uint32_t bar=np_o16_smem_u32(&s_bar);uint32_t rank=0;if constexpr(PUSH){rank=np_o16_rank();if(rank==0&&tid==0){const uint32_t parts=(RED==2||RED==4)?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);np_o16_mbar_init(bar,1);np_o16_mbar_expect(bar,parts*RT*(RED==4?MTT*4:TV)*128u);np_o16_fence_init();}np_o16_cl_arrive();}if constexpr(XM==2||XM==3||XM==5){
      if (pdl & 1) { np_gdc_wait(); if (!(pdl & 12)) np_gdc_launch(); }
}if constexpr(XM==2||XM==3||XM==5){const int ks=K/S;for(int v=tid;v<MTT*8*ks/8;v+=nt){const int t=v/(ks/8),c=v%(ks/8);const void*src=x+(size_t)min(t,m-1)*K+blockIdx.y*ks+c*8;void*dst=sx+t*(ks+8)+c*8;if constexpr(XM==3||XM==5){const uint32_t sa=np_o16_smem_u32(dst);asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sa),"l"(src):"memory");}else*reinterpret_cast<uint4*>(dst)=np_o16_ldx(src);}if constexpr(XM==3||XM==5)asm volatile("cp.async.commit_group;":::"memory");else __syncthreads();}uint32_t my_e=0xFFFFFFFFu;if constexpr(C12&&!RO)my_e=np_o16_lde(esc+(size_t)gw*32+lane);const int4*wq=wp+(size_t)gw*(RT*NL*32)+lane;const size_t sstride=(size_t)G*(RT*NL*32);const __nv_bfloat16*x0=x+(size_t)c0*64+(lane&3)*(XM>=9?8:16);int4 w[ST][RT][NL];uint4 xv[ST][MT][2];
    auto load_w = [&](int slot, int s) {  // np: split into weights / x
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)if(XM!=4||tg==0)w[slot][j][l]=np_o16_ldw(wq+(size_t)s*sstride+(j*NL+l)*32);};auto load_x=[&](int slot,int s){if constexpr(!NOX&&!RO&&(XM==0||XM==6||XM==9||XM==10)){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min((tg*MT+n)*8+(lane>>2),m-1)*K+s*64;xv[slot][n][0]=np_o16_ldx(xp);xv[slot][n][1]=np_o16_ldx(xp+(XM>=9?32:8));}}};auto load=[&](int slot,int s){load_w(slot,s);load_x(slot,s);};
#pragma unroll
for(int s=0;s<ST;++s)load_w(s,s);if(!(XM==2||XM==3||XM==5)&&(pdl&1)){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}
#pragma unroll
for(int s=0;s<ST;++s)load_x(s,s);np_o16_order_point(m,outp);if constexpr(XM==3||XM==5){asm volatile("cp.async.wait_group 0;":::"memory");
      __syncthreads();
}float acc[NA][RT][MT][4];
#pragma unroll
for(int h=0;h<NA;++h)
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)acc[h][j][n][c]=0.f;uint32_t fold=0;uint32_t nxt=0xFFFFFFFFu;int ep=0;if constexpr(C12&&!RO)nxt=__shfl_sync(0xffffffffu,my_e,0);
#pragma unroll 1
for(int i=0;i<KU;i+=ST){
#pragma unroll
for(int s=0;s<ST;++s){const int si=i+s;if(ST==3&&si>=KU)break;if constexpr(RO){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int l=0;l<NL;++l)fold^=(uint32_t)(w[s][j][l].x^w[s][j][l].y^w[s][j][l].z^w[s][j][l].w);if(si+ST<KU)load(s,si+ST);np_o16_order_point(m,outp);
        } else {
int4 current[RT][NL];
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];if(si+ST<KU)load(s,si+ST);uint32_t b[MT][8];if constexpr(XM==7||XM==8||XM==11){
#pragma unroll
for(int n=0;n<MT;++n){const __nv_bfloat16*xp=x0+(size_t)min((tg*MT+n)*8+(lane>>2),m-1)*K+si*64;const uint4 z0=np_o16_ldx(xp),z1=np_o16_ldx(xp+(XM>=9?32:8));b[n][0]=z0.x;b[n][1]=z0.y;b[n][2]=z0.z;b[n][3]=z0.w;b[n][4]=z1.x;b[n][5]=z1.y;b[n][6]=z1.z;b[n][7]=z1.w;}np_o16_order_point(m,outp);}uint32_t A[RT][NA*16];
#pragma unroll
for(int j=0;j<RT;++j)if(XM!=4||tg==0)np_o16_decode<FMT>(current[j],A[j],T0,T1,U0,U1);
#pragma unroll
for(int n=0;n<MT;++n){if constexpr(NOX){
#pragma unroll
for(int e=0;e<8;++e)b[n][e]=0x3f803f80u;}else if constexpr((XM==0||XM==6||XM==9||XM==10)){b[n][0]=xv[s][n][0].x;b[n][1]=xv[s][n][0].y;b[n][2]=xv[s][n][0].z;b[n][3]=xv[s][n][0].w;b[n][4]=xv[s][n][1].x;b[n][5]=xv[s][n][1].y;b[n][6]=xv[s][n][1].z;b[n][7]=xv[s][n][1].w;}}np_o16_order_point(m,outp);if constexpr(C12){
#pragma unroll
for(int j=0;j<RT;++j){const uint32_t useq=(XM==4&&tg!=0)?0xFFFFFFFEu:(uint32_t)(si*RT+j);if((nxt>>18)==useq){
                do {
if(lane==(int)((nxt>>13)&31u))np_o16_patch<NA*16>(A[j],nxt);++ep;nxt=ep<32?__shfl_sync(0xffffffffu,my_e,ep):0xFFFFFFFFu;}while((nxt>>18)==useq);}}}if constexpr(XM==4){if(tg==0){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int q=0;q<NA*4;++q)sw[((warp*RT+j)*NA*4+q)*32+lane]=make_int4(A[j][q*4],A[j][q*4+1],A[j][q*4+2],A[j][q*4+3]);}
            __syncthreads();
if(tg!=0){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int q=0;q<NA*4;++q){const int4 v=sw[((warp*RT+j)*NA*4+q)*32+lane];A[j][q*4]=v.x;A[j][q*4+1]=v.y;A[j][q*4+2]=v.z;A[j][q*4+3]=v.w;}}}if constexpr(XM==6||XM==8||XM==10){
#pragma unroll
for(int q=0;q<4;++q)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int j=0;j<RT;++j)np_o16_mma(acc[0][j][n],A[j]+q*4,b[n][2*q],b[n][2*q+1]);}else if constexpr(XM==5){
#pragma unroll
for(int q=0;q<4;++q){
#pragma unroll
for(int np=0;np<(MT+1)/2;++np){const int tok=tg*MT*8+np*16+(lane&7)+(MT==1?0:(lane>>4)*8);const int col=(wk*KU+si)*64+q*16+((lane>>3)&1)*8;const uint32_t addr=np_o16_smem_u32(sx+tok*(K/S+8)+col);uint32_t b0,b1,b2,b3;if constexpr(MT==1)asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(b0),"=r"(b1):"r"(addr));
                else
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(b0),"=r"(b1),"=r"(b2),"=r"(b3):"r"(addr));
#pragma unroll
for(int j=0;j<RT;++j){np_o16_mma(acc[0][j][np*2],A[j]+q*4,b0,b1);if constexpr(MT>1)np_o16_mma(acc[0][j][np*2+1],A[j]+q*4,b2,b3);}}}
          } else {
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){uint32_t bx[8];if constexpr(XM>=1&&XM<=4&&!NOX){const int tok=min((tg*MT+n)*8+(lane>>2),m-1);const __nv_bfloat16*xp;if constexpr(XM==2||XM==3||XM==5)xp=sx+(size_t)tok*(K/S+8)+(wk*KU+si)*64+(lane&3)*16;else xp=x0+(size_t)tok*K+si*64;uint4 z0,z1;if constexpr(XM==2||XM==3||XM==5){z0=*reinterpret_cast<const uint4*>(xp);z1=*reinterpret_cast<const uint4*>(xp+8);
                } else {
z0=np_o16_ldx(xp);z1=np_o16_ldx(xp+(XM>=9?32:8));}bx[0]=z0.x;bx[1]=z0.y;bx[2]=z0.z;bx[3]=z0.w;bx[4]=z1.x;bx[5]=z1.y;bx[6]=z1.z;bx[7]=z1.w;}
#pragma unroll
for(int q=0;q<4;++q){if constexpr(NOMMA){
#pragma unroll
for(int h=0;h<NA;++h)fold^=A[j][16*h+4*q]^A[j][16*h+4*q+1]^A[j][16*h+4*q+2]^A[j][16*h+4*q+3];fold^=((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q])^((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]);
                } else {
np_o16_mma(acc[0][j][n],A[j]+4*q,((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q]),((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]));if constexpr(HILO)np_o16_mma(acc[NA-1][j][n],A[j]+16+4*q,((XM>=1&&XM<=4&&!NOX)?bx[2*q]:b[n][2*q]),((XM>=1&&XM<=4&&!NOX)?bx[2*q+1]:b[n][2*q+1]));}}}}if constexpr(XM==4)__syncthreads();}}}if(pdl&8)np_gdc_launch();if(pdl&2){np_gdc_wait();if(!(pdl&12))np_gdc_launch();}if constexpr(RO){if constexpr(RO_CODE){if(warp==0){uint32_t a=fold,b=fold^1u,c=fold^2u,d=fold^3u;const uint32_t k=(uint32_t)m|1u;
#pragma unroll
for(int q=0;q<64;++q)asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"" mad.lo.u32 %3, %3, %4, %5;":"+r"(a),"+r"(b),"+r"(c),"+r"(d):"r"(k),"r"(q));fold=a^b^c^d;}}if constexpr(RO_STORE){if((lane&3)==0)np_o16_store(out+rt0*16+(lane>>2),__uint_as_float(fold&0x3fffffffu));
      } else {
if(fold==0x9e3779b9u)np_o16_store(out,1.f);}
      return;
    } else {
float r[RT][MT][4];
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c)r[j][n][c]=HILO?acc[0][j][n][c]+acc[NA-1][j][n][c]:acc[0][j][n][c];if constexpr(NOMMA){if(fold==0x9e3779b9u)r[0][0][0]=1.f;}const int RB=WR*RT*16;const int row0=blockIdx.x*RB;if(NORED||(RED==0&&WK==1)){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)
#pragma unroll
for(int c=0;c<4;++c){const int tok=(tg*MT+n)*8+2*(lane&3)+(c&1);const int row=(rt0+j)*16+(lane>>2)+8*(c>>1);if(NOSTORE?__float_as_uint(r[j][n][c])==0x9e3779b9u:tok<m)np_o16_store(out+(size_t)tok*N+row,r[j][n][c]);}
        return;
}if constexpr(!NORED){auto emit_full=[&](int idx,float4 v){const int ln=idx&31,rest=idx>>5,n=rest%MTT,tile=rest/MTT;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=n*8+2*(ln&3)+(c&1);const int row=row0+tile*16+(ln>>2)+8*(c>>1);if(tok<m)np_o16_store(out+(size_t)tok*N+row,vv[c]);}};auto emit_compact=[&](int idx,float4 v){const int g=idx&7,rest=idx>>3,t=rest%TV,tile=rest/TV;const float vv[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int c=0;c<4;++c){const int tok=2*t+(c&1);const int row=row0+tile*16+g+8*(c>>1);if(tok<m)np_o16_store(out+(size_t)tok*N+row,vv[c]);}};if constexpr(RED==0||RED==1){float4*part=reinterpret_cast<float4*>(smem+xbytes+wbytes);const int NI=WR*RT*MTT*32;
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)part[(((size_t)warp*RT+j)*MTT+tg*MT+n)*32+lane]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);
          __syncthreads();
if constexpr(RED==0){np_o16_reduce(part,NI,WK,NI,tid,nt,emit_full);
          } else {
float4*csum=part+(size_t)NW*RT*MTT*32;np_o16_reduce(part,NI,WK,NI,tid,nt,[&](int idx,float4 v){csum[idx]=v;});cooperative_groups::cluster_group cl=cooperative_groups::this_cluster();cl.sync();const int rk=(int)cl.block_rank();const int per=(NI+S-1)/S;const int e1=min(NI,(rk+1)*per);for(int idx=rk*per+tid;idx<e1;idx+=nt){float4 v=*cl.map_shared_rank(csum+idx,0);for(int q=1;q<S;++q)np_o16_add4(v,*cl.map_shared_rank(csum+idx,q));emit_full(idx,v);}cl.sync();}
        } else {
const int NIc=RED==4?WR*RT*MTT*32:WR*RT*TV*8;const int t=lane&3,g=lane>>2;float4*recv=reinterpret_cast<float4*>(smem+xbytes+wbytes);if constexpr(RED==2||RED==4){np_o16_cl_wait();if(RED==4||t<TV){const uint32_t rbar=np_o16_mapa(bar,0);
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n){const int tn=(tg*MT+n)*4+t;if(RED==4||tn<TV){const int idx=RED==4?((wr*RT+j)*MTT+tg*MT+n)*32+lane:((wr*RT+j)*TV+tn)*8+g;float4*dst=recv+(size_t)(rank*WK+wk)*NIc+idx;const float4 v=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);if(rank==0)*dst=v;else np_o16_st_async4(np_o16_mapa(np_o16_smem_u32(dst),0),v,rbar);}}}if(rank!=0)return;
            __syncthreads();
np_o16_wait_bar(bar);if constexpr(RED==4)np_o16_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_full);else np_o16_reduce(recv,NIc,S*WK,NIc,tid,nt,emit_compact);
          } else {
float4*part=recv+(size_t)S*NIc;if(RED==4||t<TV){
#pragma unroll
for(int j=0;j<RT;++j)
#pragma unroll
for(int n=0;n<MT;++n)if((tg*MT+n)*4+t<TV)part[(size_t)wk*NIc+((wr*RT+j)*TV+(tg*MT+n)*4+t)*8+g]=make_float4(r[j][n][0],r[j][n][1],r[j][n][2],r[j][n][3]);}
            __syncthreads();
np_o16_cl_wait();const uint32_t rbar=np_o16_mapa(bar,0);np_o16_reduce(part,NIc,WK,NIc,tid,nt,[&](int idx,float4 v){float4*dst=recv+(size_t)rank*NIc+idx;if(rank==0)*dst=v;else np_o16_st_async4(np_o16_mapa(np_o16_smem_u32(dst),0),v,rbar);});if(rank!=0)return;
            __syncthreads();
np_o16_wait_bar(bar);np_o16_reduce(recv,NIc,S,NIc,tid,nt,emit_compact);}}}}}}static int np_o16_smem_optin(){static int v=-1;if(v<0){int dev=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&v,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);}return v;}template<int FMT,int MT,int RT,int ST,int RED,int DIAG,int NTMAX,int CM,int CN,int CK,int CWR,int CWK,int CKU,int CS,int XM,int TG>static int np_o16_launch_t(int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){auto kern=np_o16_gemv<FMT,MT,RT,ST,RED,DIAG,NTMAX,CM,CN,CK,CWR,CWK,CKU,CS,XM,TG>;if(query==2){cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess)return-10;return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);}if((CM&&m!=CM)||(CN&&N!=CN)||(CK&&K!=CK))return-12;if((CWR&&WR!=CWR)||(CWK&&WK!=CWK)||(CKU&&KU!=CKU)||(CS&&S!=CS))return-12;const int NW=WR*WK,nt=NW*TG*32,RB=WR*RT*16;if(WR<1||WK<1||nt>NTMAX)return-1;if(N%RB)return-2;if((int64_t)S*WK*KU*64!=K)return-3;if((ST!=3&&KU%ST)||KU<ST)return-4;if(m<1||m>MT*TG*8)return-5;const bool cl=RED!=0;if(!cl&&S!=1)return-9;if(cl&&(S<2||S>16))return-9;const int TV=std::min(4*MT*TG,(m+1)/2);size_t sm=0;if(!(DIAG&28)){if(RED==0)sm=WK>1?(size_t)NW*RT*MT*TG*512:0;else if(RED==1)sm=(size_t)(NW+WR)*RT*MT*TG*512;else if(RED==2||RED==4)sm=(size_t)S*NW*RT*(RED==4?MT*TG*4:TV)*128;else sm=(size_t)(S+WK)*WR*RT*TV*128;}if(XM==2||XM==3||XM==5)sm+=(size_t)MT*TG*8*(K/S+8)*2;if(XM==4)sm+=(size_t)WR*WK*RT*NpO16Fmt<FMT>::NA*2048;static int max_dyn=-1;if(max_dyn<0){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,kern);max_dyn=np_o16_smem_optin()-(int)fa.sharedSizeBytes;cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,max_dyn);if(cl)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);}if((int64_t)sm>max_dyn)return-6;cudaLaunchConfig_t lc={};cudaLaunchAttribute at[1];lc.gridDim=dim3(N/RB,S,1);lc.blockDim=dim3(nt,1,1);lc.dynamicSmemBytes=sm;lc.stream=(cudaStream_t)stream;if(cl){at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=1;at[0].val.clusterDim.y=S;at[0].val.clusterDim.z=1;lc.attrs=at;lc.numAttrs=1;}if(query==1){
    int v = 0;
cudaError_t e=cl?cudaOccupancyMaxActiveClusters(&v,kern,&lc):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm);cudaGetLastError();return e==cudaSuccess?v:-11;}cudaLaunchAttribute np_at[3];for(unsigned i=0;i<lc.numAttrs;++i)np_at[i]=lc.attrs[i];if(pdl&3){np_at[lc.numAttrs].id=cudaLaunchAttributeProgrammaticStreamSerialization;np_at[lc.numAttrs].val.programmaticStreamSerializationAllowed=1;++lc.numAttrs;}lc.attrs=np_at;cudaLaunchKernelEx(&lc,kern,reinterpret_cast<const int4*>(wp),reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<void*>(out),reinterpret_cast<const uint32_t*>(esc),m,N,K,WR,WK,KU,(uint32_t)(t01&0xffffffff),(uint32_t)((uint64_t)t01>>32),(uint32_t)(u01&0xffffffff),(uint32_t)((uint64_t)u01>>32),pdl);return cudaGetLastError()==cudaSuccess?0:-8;}int np_o16_launch(int inst,int64_t wp,int64_t x,int64_t out,int64_t esc,int m,int N,int K,int WR,int WK,int KU,int S,int64_t t01,int64_t u01,int64_t stream,int query,int pdl){switch(inst){
@@NP_O16_CASES@@
default:return-99;}}
"""
P3_KERNELS= {
 "qkv32": ("q32", (1,4,1,1,5,0,128,0,2304,8192,1,4,8,4,7,1,0), (1,4,8,4),"qkv_gate",5, (17,32)),
 "pool32": ("p32", (1,4,1,1,0,0,256,0,4096,8192,1,8,16,1,7,1,1), (1,8,16,1),"pooler",5, (17,32)),
 "o16": ("o16", (1,2,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1), (2,4,4,1),"o",0, (9,16)),
 "o32n": ("o16", (1,4,1,1,0,0,256,0,8192,1024,2,4,4,1,7,1), (2,4,4,1),"o",0, (17,32)),
 }
P3_SK2= {"u32b": ("unpooler",32,"unpooler16h_r100"),"p32b": ("pooler",32,"pooler"),"o32b": ("o",32,"o8h_r88"),
 "u16b": ("unpooler",16,"unpooler32_r144"),"p16b": ("pooler",16,"pooler32_r144")}
P3_ROUTE= {("o",16): ("o16",1|4), ("unpooler",16):"u16b", ("unpooler",32): ("u32b",1)}
P3_PDLN= {("qkv_gate",32):1, ("o",32):1}
P3_SWEEP=False
_P3_F16= {("o",16): ("o16",1|4), ("unpooler",16):"u16b"}
_P3_F32= {("unpooler",32): ("u32b",1), ("qkv_gate",32):1, ("o",32):1}
P3_SWEEP_VARIANTS= {
 16: {"o16t4": {("o",16): ("o16",1|4)},"fin":_P3_F16,"fin+u16": {**_P3_F16, ("unpooler",16): ("u16b",1)},
 "fin+p1": {**_P3_F16, ("pooler",16):1},"fin_t1": {**_P3_F16, ("o",16): ("o16",1)}},
 32: {"u32b+qo_d1": {("unpooler",32):"u32b", ("qkv_gate",32):1, ("o",32):1},"fin":_P3_F32,
 "fin+p32b": {**_P3_F32, ("pooler",32):"p32b"},"fin+p1": {**_P3_F32, ("pooler",32):1},
 "fin+o2": {**_P3_F32, ("o",32):2}},
 }
_P3_FAMS= ("q32","p32","o16")
_P3_EXT= []
_P3_SK2_EXT= []
_P3_PLANS= {}
_P3_ST= {}
_P3_OVR= [None]
_P3_CPP="#include <pybind11/pybind11.h>\n#include <stdint.h>\n"+"".join(
 f"int np_{f}_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, "
 f"int WK, int KU, int S, int64_t t01, int64_t u01, int64_t stream, int query, int pdl);\n" for f in _P3_FAMS)
def _p3_name(v):
 return v if isinstance(v,str)else v[0]if isinstance(v,tuple)else None
def _p3_names():
 names= {_p3_name(v)for v in P3_ROUTE.values()}
 if P3_SWEEP:
  names|= {_p3_name(k)for vs in P3_SWEEP_VARIANTS.values()for r in vs.values()for k in r.values()}
 return sorted(names- {None})
def _p3_insts():
 out= {f: []for f in _P3_FAMS}
 for name in _p3_names():
  if name in P3_KERNELS:
   fam,inst=P3_KERNELS[name][:2]
   if inst not in out[fam]:
    out[fam].append(inst)
 return out
def _p3_src():
 src=_P3_CU
 for fam,insts in _p3_insts().items():
  src=src.replace(f"@@NP_{fam.upper()}_CASES@@","\n".join(
 f"    case {i}: return np_{fam}_launch_t<{', '.join(map(str, inst))}>(wp, x, out, esc, m, N, K, WR, WK, KU, "
 f"S, t01, u01, stream, query, pdl);" for i,inst in enumerate(insts)))
 return src
def _p3_ext():
 if not _P3_EXT and any(_p3_insts().values()):
  import hashlib
  from torch.utils.cpp_extension import load_inline
  src=_p3_src()
  _P3_EXT.append(load_inline(name="p3_proj_v1_"+hashlib.sha256((_P3_CPP+src).encode()).hexdigest()[:12],
 cpp_sources=_P3_CPP,cuda_sources=src,functions=[f"np_{f}_launch" for f in _P3_FAMS],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,with_pytorch_error_handling=False,verbose=False))
 return _P3_EXT[0]if _P3_EXT else None
def _p3_sk2_list():
 return sorted({P3_SK2[n]for n in _p3_names()if n in P3_SK2})
def _p3_sk2_src(items):
 lines= []
 for layer,tokr,name in items:
  ci=_pj_cfg_index(layer,name)
  cfg=bfp_SK2_CONFIGS[ci]
  _,_,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  hl,nstage=bfp__sk2_geom(cfg,tokr)
  mt=2 if tokr==32 else 1
  ot="float" if hl else "__nv_bfloat16"
  nacc=1 if (mt==2 and not hl and nstage>=4 and NT==4)else NACC
  lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
 f"{str(not hl).lower()}, {str(hl).lower()}, {nacc}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, "
 f"dg, dbg); return; }}")
 common=bfp_CUDA_SRC.replace("@@MBAR@@",bfp_MBAR_HELPERS).replace("@@BODY@@",bfp_WG_HELPERS)
 return (common+bfp_MAP_SRC+bfp_SK2_SRC.replace("@@SK2_DISPATCH@@","\n  ".join(lines))
 .replace("@@SK2F_DISPATCH@@",""))
def _p3_sk2_ext():
 items=_p3_sk2_list()
 if not _P3_SK2_EXT and items:
  from torch.utils.cpp_extension import load_inline
  tag="_".join(f"{l[0]}{t}{c.split('_')[0]}" for l,t,c in items)
  _P3_SK2_EXT.append(load_inline(name="p3_sk2_v1_"+tag[:80],cpp_sources=_PJ_CPP,cuda_sources=_p3_sk2_src(items),
 functions=["sk2","sk2_set_pdl"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,verbose=False))
 return _P3_SK2_EXT[0]if _P3_SK2_EXT else None
def _p3_sk2_launch(ext,sp,x,pdln):
 ci,stream,tab,pmax,b4,n_rows,k,tokr=sp
 x=x.contiguous()
 out=torch.empty((x.shape[0],n_rows),dtype=torch.bfloat16,device=x.device)
 ext.sk2_set_pdl(pdln)
 ext.sk2(stream,x,out,tab,pmax,b4,x.shape[0],n_rows,k,ci,tokr,0,_PJ_ST["dummy"])
 return out
def _p3_verify(run,w,mlo,mhi):
 n,k=w.shape
 dev=w.device
 for i in range(0,k,mhi):
  rows=min(mhi,k-i)
  x=torch.zeros((rows,k),dtype=torch.bfloat16,device=dev)
  x[torch.arange(rows,device=dev),i+torch.arange(rows,device=dev)]=1
  if not torch.equal(run(x),w[:,i:i+rows].t()):
   return "one-hot"
 gen=torch.Generator(device=dev).manual_seed(11)
 for m in sorted({mlo, (mlo+mhi)//2,mhi}):
  x=torch.randn((m,k),generator=gen,device=dev)
  x[m-1].zero_()
  x[m-1, (11*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref= (x.double()@w.double().T).to(torch.bfloat16).double()
  out=run(x).double()
  diff=out-ref
  rows=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  if (not bool(torch.isfinite(out).all())or float(diff.norm()/ref.norm())>0.0025 or float(rows.max())>0.01
 or float(rows[m-1])>0.00025):
   return f"random m={m}"
 return None
def _p3_plan(name,weights,packs,fns,ids):
 fam,inst,cfg,layer,dec, (mlo,mhi)=P3_KERNELS[name]
 w=weights[layer].contiguous()
 n,k=w.shape
 if (n,k)!= (inst[8],inst[9])or w.dtype!=torch.bfloat16:
  return None,"shape"
 if (layer,dec)not in packs:
  packs[(layer,dec)]=np_nf_pack_format(w,1,0,dec)
 pk=packs[(layer,dec)]
 skey= (layer,dec,inst[2],tuple(cfg))
 if skey not in packs:
  packs[skey]=None if pk is None else np_nf_stream(pk,inst[2],*cfg)
 sp=packs[skey]
 if sp is None:
  return None,"pack" if pk is None else "escapes"
 t01=int(sp["t01"])
 if dec==5 and fam=="p32":
  t01= ((t01>>8)&0xFF)*0x01010101
 st=dict(fn=fns[fam],inst=ids[fam].index(inst),wp=sp["wp"],esc=sp["esc"],t01=t01,u01=0,cfg=tuple(cfg),n=n,
 k=k,mlo=mlo,mhi=mhi,name=name,max_esc=sp["max_esc"])
 st["regs"]=st["fn"](st["inst"],0,0,0,0,mhi,n,k,*cfg,0,0,0,2,0)
 st["occ"]=st["fn"](st["inst"],0,0,0,0,mhi,n,k,*cfg,0,0,0,1,0)
 bad=_np_check(st,w,NP_PDL16)
 return (None,bad)if bad else (st,"ok")
def _p3_prepare(weights):
 names=_p3_names()
 log= []
 _P3_PLANS.clear()
 ext=_p3_ext()
 if ext is not None:
  fns= {f:getattr(ext, f"np_{f}_launch")for f in _P3_FAMS}
  ids,packs=_p3_insts(), {}
  for name in names:
   if name in P3_KERNELS:
    try:
     st,why=_p3_plan(name,weights,packs,fns,ids)
    except Exception as exc:
     st,why=None, f"error {type(exc).__name__}: {str(exc)[:80]}"
    log.append(f"{name} {why}" + (f" (regs {st['regs'] // 1000}, occ {st['occ']}, esc/warp {st['max_esc']})"
 if st else ""))
    if st is not None:
     _P3_PLANS[name]= ("np",st)
  del packs
 sext=_p3_sk2_ext()
 if sext is not None:
  comp= {}
  for name in names:
   if name not in P3_SK2:
    continue
   layer,tokr,cname=P3_SK2[name]
   ci=_pj_cfg_index(layer,cname)
   _,_,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=bfp_SK2_CONFIGS[ci]
   if layer not in comp:
    comp[layer]=bfp_sk2_compress(weights[layer].contiguous())
   c=comp[layer]
   if c is None:
    log.append(f"{name} pack")
    continue
   sp= (ci,bfp_sk2_stream(c["packed"],n_rows,R,NT,NWR,WSK,UPW),*bfp_sk2_table(c,n_rows,R),
 c["base4"],n_rows,weights[layer].shape[1],tokr)
   lo=tokr//2+1
   try:
    bad=_p3_verify(lambda x,sp=sp:_p3_sk2_launch(sext,sp,x,PJ_PDL_N),weights[layer].contiguous(),
 lo,tokr)
   except Exception as exc:
    bad= f"error {type(exc).__name__}: {str(exc)[:80]}"
   log.append(f"{name} {bad or 'ok'}")
   if bad is None:
    _P3_PLANS[name]= ("sk2",sp)
 tab=_p3_ovr(P3_ROUTE,partial=True)[0]
 _P3_ST.update(tab)
 return log
_p3_pj_run_prod=_pj_run
def _pj_run(x,layer,tokr,pdl):
 tab=P3_PDLN if _P3_OVR[0]is None else _P3_OVR[0][1]
 n=tab.get((layer,tokr))
 if n is None or not pdl:
  return _p3_pj_run_prod(x,layer,tokr,pdl)
 ci,stream,ptab,pmax,b4,n_rows,k=_PJ_ST[(layer,tokr)]
 x=x.contiguous()
 out=torch.empty((x.shape[0],n_rows),dtype=torch.bfloat16,device=x.device)
 ext=_pj_ext()
 ext.sk2_set_pdl(n)
 ext.sk2(stream,x,out,ptab,pmax,b4,x.shape[0],n_rows,k,ci,tokr,0,_PJ_ST["dummy"])
 return out
_p3_ldense_prod=_ldense
_p3_prepare_prod=prepare
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 m=x.shape[0]
 if 8<m<=32 and x.dtype==torch.bfloat16:
  tab=_P3_ST if _P3_OVR[0]is None else _P3_OVR[0][0]
  e=tab.get((layer,16 if m<=16 else 32))
  on=bool(_LOPTS[0]["pdl"])
  if e is not None and e[0]=="np":
   st=e[1]
   if st["mlo"]<=m<=st["mhi"]and (n is None or n==st["n"])and x.shape[1]==st["k"]:
    x=x.contiguous()
    out=torch.empty((m,st["n"]),dtype=torch.bfloat16,device=x.device)
    _np_launch(st,x,out, (NP_PDL16 if e[2]is None else e[2])if on else 0)
    return out
  elif e is not None and e[0]=="sk2" and (n is None or n==e[1][5])and x.shape[1]==e[1][6]:
   return _p3_sk2_launch(_p3_sk2_ext(),e[1],x, (PJ_PDL_N if e[2]is None else e[2])if on else 0)
 return _p3_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def prepare(weights):
 t0=time.time()
 state=_p3_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and _p3_names():
  _P3_ST.clear()
  t=time.time()
  try:
   log=_p3_prepare(weights)
  except Exception as exc:
   _P3_ST.clear()
   _P3_PLANS.clear()
   log= [f"FAILED {type(exc).__name__}: {str(exc)[:300]}"]
  torch.cuda.synchronize()
  pass
  if P3_SWEEP:
   try:
    _p3_standalone(state,t0)
    _p3_sweep(state,t0)
   except Exception as exc:
    pass
   _P3_OVR[0]=None
   torch.cuda.synchronize()
   pass
 return state
def _p3_ovr(route,partial=False):
 tab,dep= {}, {}
 for key,v in route.items():
  if isinstance(v,int):
   dep[key]=v
  elif _p3_name(v)in _P3_PLANS:
   tab[key]=_P3_PLANS[_p3_name(v)]+ ((v[1]if isinstance(v,tuple)else None),)
  elif not partial:
   return None
 return tab,dep
def _p3_standalone(state,t0):
 pass
def _p3_sweep(state,t0):
 pass
 # Apache-2.0, with our OKC_L2ROT and the DQ8 decode after lee101/openkernels, Apache-2.0). MO_KFN picks the
_BF_1,_BF_T= ("-DOKC_BF=1",), ("-DOKC_BFTRIG=1",)
MO_VSTS= {
 "ref": (False,False,16,False,0),
 "dq8": (True,False,16,False,0),
 "dq8r0": (True,False,16,True,0),
 "s5": (True,False,16,True,1),
 "s5k": (True,False,16,True,2),
 "s5t": (True,False,16,True,3),
 "s5kbf": (True,False,16,True,2, {"main32":_BF_1,"main":_BF_1}),
 "s5kbft": (True,False,16,True,2, {"main32":_BF_1+_BF_T,"main":_BF_1+_BF_T}),
 "s5kbfh": (True,False,16,True,2, {"main32":_BF_1+ ("-DOKC_HXTAB=1",),"main":_BF_1}),
 "s5kbfhs32": (True,False,16,True,2, {"main32":_BF_1+ ("-DOKC_HXTAB=1","-DOKC_SXWR=1","-DOKC_SXW0F=1","-DOKC_SXWARM=1"),"main":_BF_1}),
 "s5kbfhsA": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1')}),
 "s5kbfhsAm": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1'),'mid': ('-DOKC_WSH0=1',)}),
 "s5kbfhsAmt": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1'),'mid': ('-DOKC_WSH0=1',),'tiny2': ('-DOKC_WSH0=1',)}),
 "s5kbfhsAmtf": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1','-DOKC_FT_T=32'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1'),'mid': ('-DOKC_WSH0=1',),'tiny2': ('-DOKC_WSH0=1',)}),
 "s5kbfhsAmtD": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1','-DOKC_KPERM=1','-DOKC_NOFENCE=1','-DOKC_BMFR=1','-DOKC_M32SS=2'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_DK3=2','-DOKC_KPERM=1','-DOKC_NOFENCE=1','-DOKC_BMFR=1'),'mid': ('-DOKC_WSH0=1','-DOKC_MGWSI=1','-DOKC_MB2SW=1','-DOKC_MB2PA=8','-DOKC_MB2PB=0'),'tiny2': ('-DOKC_WSH0=1','-DOKC_T8EARLY=1')}),
 "s5kbfhsAmtd": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1'),'mid': ('-DOKC_WSH0=1',),'tiny2': ('-DOKC_WSH0=1',),'main160': ('-DOKC_DK3=2',)}),
 "s5kbfhsAmtfD": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1','-DOKC_FT_T=32'),'main': ('-DOKC_BF=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_DK3=2'),'mid': ('-DOKC_WSH0=1',),'tiny2': ('-DOKC_WSH0=1',)}),
 "s5kbfhsW": (True,False,16,True,2, {'main32': ('-DOKC_BF=1','-DOKC_HXTAB=1','-DOKC_SXWR=1','-DOKC_SXW0F=1','-DOKC_SXWARM=1'),'main': ('-DOKC_BF=1','-DOKC_SXW0F=1')}),
 }
MO_KFN="s5kbfhsAmtD"
MO_SWEEP=False
MO_SWEEP_NAMES= ["s5k","s5kbf","s5kbft"]
MO_SWEEP_VARIANTS= {T:list(MO_SWEEP_NAMES)for T in (1,8,16,32,128,256)}
_MO_ST= {}
_MO_OVR= [None]
_mo_vj_run_prod=vj_run
_mo_prepare_prod=prepare
def vj_run(xn,ids,tw,ls,vst):
 v=_MO_ST[_MO_OVR[0]]if _MO_OVR[0]is not None else vst
 return _mo_vj_run_prod(xn,ids,tw,ls,m23_pick(v,xn.shape[0]))
def _mo_vsts(weights,names):
 sub= {k:weights[k]for k in ("w13","w13_sf","w13_gs","w2","w2_sf","w2_gs","post_expert_norm")}
 packs= {}
 out= {}
 for n in names:
  dq8,rot,mid_max,r0,s5=MO_VSTS[n][:5]
  bfx=MO_VSTS[n][5]if len(MO_VSTS[n])>5 else {}
  if dq8 not in packs:
   packs[dq8]=vj_prepare(sub,dq8=dq8,rot=False,mid_max=16,build=False)
  v=dict(packs[dq8])
  v["mods"]=dict(v["mods"],mid=_VJ_MID+ (("-DOKC_L2ROT=1",)if rot else ())+v["sfx"])
  if r0 and "-DOKC_WGS=1" in v["mods"]["main"]:
   v["mods"]["main32"]=v["mods"]["main"]+ ("-DOKC_WGSREORD=0",)
  v["mid_max"]=mid_max
  if s5:
   v5,info=s5_pack(v, (sub["w13_sf"][:32],sub["w2_sf"][:32]))
   if v5 is not None and s5==2:
    v5["w"]=list(v5["w"][:12])+list(v["w"][12:14])+list(v5["w"][14:])
    v5["mods"]=dict(v5["mods"],main=v["mods"]["main"],**({"main32":v["mods"]["main32"]}if "main32" in v["mods"]else {}))
   if v5 is not None and s5==3:
    v5=dict(v,w_tiny=list(v["w"][:10])+list(v5["w"][10:12])+list(v["w"][12:]),
 mods=dict(v["mods"],tiny=v5["mods"]["tiny"]))
   pass
   v=v5 if v5 is not None else v
  if bfx:
   v=dict(v,mods={k:tuple(d)+tuple(bfx.get(k, ()))for k,d in v["mods"].items()})
  if bfx.get("main160")is not None or any("-DOKC_FT_T=" in d or "-DOKC_DK3=" in d for m in v["mods"].values()for d in m):
   v,m23info=m23_finish(v,bfx.get("main160"))
   pass
  v,kpinfo=ag_kp_finish(v,sub,dq8)
  if kpinfo!="-":
   pass
  out[n]=v
 return out
def prepare(weights):
 if not (weights["w13"].is_cuda and not _VJ_ST):
  return _mo_prepare_prod(weights)
 t0=time.time()
 names=list(dict.fromkeys(MO_SWEEP_NAMES+ [MO_KFN]))if MO_SWEEP else [MO_KFN]
 _MO_ST.update(_mo_vsts(weights,names))
 _VJ_ST.append(_MO_ST[MO_KFN])
 mods= []
 for n in names:
  for d in _MO_ST[n]["mods"].values():
   if d not in mods:
    mods.append(d)
 import threading
 def _build():
  with concurrent.futures.ThreadPoolExecutor(len(mods))as ex:
   list(ex.map(_vj_ext,mods))
 th=threading.Thread(target=_build)
 th.start()
 pass
 state=_mo_prepare_prod(weights)
 th.join()
 for d in mods:
  _vj_ext(d)
 torch.cuda.synchronize()
 pass
 if MO_SWEEP:
  try:
   _mo_sweep(state,t0)
  except Exception as exc:
   pass
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
  _MO_OVR[0]=None
  torch.cuda.synchronize()
 return state
def _mo_sweep(state,t0):
 pass
 # (rewrite/NOTES_n2.md) THIRD-PARTY CODE, used under the MIT License: _N2_CU (n2_proj.cu) and n2_opack (n2_host.py) are
 #   Copyright (c) 2026 Nathen Fernandes, MIT License (full notice in the np block above).
_N2_CU=r"""// BF16 weights as stored or re-tiled losslessly, FP32 accumulation), with programmatic dependent launch added for
// THIRD-PARTY CODE: from https://github.com/NathenFernandes/muse-bf16-proj (submission.py, v18), MIT License:
// Copyright (c) 2026 Nathen Fernandes
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// The above copyright notice and this permission notice shall be included in all
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// @@MMA@@ / @@CALL@@ / @@SWAP@@ strings expanded as his Python does; each template in a namespace (n2q / n2o) with
// one exported launcher (n2q_launch / n2o_launch, instance switch generated by the n2 block,
//   kernel's output) TMA; without 1 his prologue order (weights and x stage by stage) is kept; 4 launch_dependents at
#ifndef N2_GDC_HELPERS
#define N2_GDC_HELPERS
__device__ __forceinline__ void n2_gdc_wait(){asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__ void n2_gdc_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
namespace n2q {  // n2: his build wraps the source in a namespace too
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}QD void q_init(uint32_t p,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}QD void q_expect(uint32_t p,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}QD void q_wait(uint32_t p,int phase){asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");}QD void q_sync(){asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}QD uint32_t q_map(uint32_t p,int rank){uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}QD void q_push(uint32_t p,float4 v,uint32_t b){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");}QD uint64_t q_desc(uint32_t p){return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}QD uint64_t q_time(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}QD void q_tma(uint32_t p,const void*tm,int k,int r,uint32_t b,uint64_t policy){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");}QD void q_tma3(uint32_t p,const void*tm,int k,int r,uint32_t b,uint64_t policy){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");}__device__ __forceinline__ void q_mma_64(float*a,uint64_t x,uint64_t w){asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]):"l"(x),"l"(w));}__device__ __forceinline__ void q_mma_128(float*a,uint64_t x,uint64_t w){asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]):"l"(x),"l"(w));}__device__ __forceinline__ void q_mma_256(float*a,uint64_t x,uint64_t w){asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]),"+f"(a[96]),"+f"(a[97]),"+f"(a[98]),"+f"(a[99]),"+f"(a[100]),"+f"(a[101]),"+f"(a[102]),"+f"(a[103]),"+f"(a[104]),"+f"(a[105]),"+f"(a[106]),"+f"(a[107]),"+f"(a[108]),"+f"(a[109]),"+f"(a[110]),"+f"(a[111]),"+f"(a[112]),"+f"(a[113]),"+f"(a[114]),"+f"(a[115]),"+f"(a[116]),"+f"(a[117]),"+f"(a[118]),"+f"(a[119]),"+f"(a[120]),"+f"(a[121]),"+f"(a[122]),"+f"(a[123]),"+f"(a[124]),"+f"(a[125]),"+f"(a[126]),"+f"(a[127]):"l"(x),"l"(w));}template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>__global__ __launch_bounds__((PIPE&2)?256:128)void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps,int pdl /* n2 */) {
constexpr int KT=(PIPE&32)?2:1,LR=(2304+G-1)/G,WB=NR*128,XB=TM*128,SB=KT*(WB+XB);constexpr int NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);constexpr int RB=ST*SB+ST*16,RECV=RED==3?0:RB+16;extern __shared__ __align__(1024)unsigned char sm[];const int tid=threadIdx.x,lane=tid&31,rank=blockIdx.x%S,group=blockIdx.x/S;const int tok=blockIdx.y*TM,row=group*2304/G,rows=(group+1)*2304/G-row;const int kb=(128/KT)*rank/S,nkb=(128/KT)*(rank+1)/S-kb,own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);const uint32_t base=q_addr(sm),bars=base+ST*SB,empty=bars+ST*8,rb=base+RB;uint64_t begin=0,stream_end=0;if(pdl&4)n2_gdc_launch();if constexpr(PROFILE)begin=q_time();if constexpr(LR<NR){for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x){int stage=i/((NR-LR)*32),j=i%((NR-LR)*32);((uint32_t*)(sm+stage*SB+LR*128))[j]=0;}asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
}uint64_t pw,px;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));auto tma=[&](uint32_t p,const void*tm,int k,int r,uint32_t b,uint64_t policy){if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);};if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  auto load_w=[&](int i) {  // n2: split into weights / x
const int stage=i%ST;q_expect(bars+stage*8,KT*(LR*128+XB));if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);};auto load_x=[&](int i){const int stage=i%ST;
#pragma unroll
for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);};auto load=[&](int i){load_w(i);load_x(i);};if(tid==((PIPE&2)?128:0)){
#pragma unroll
for(int i=0;i<ST;i++){q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}if constexpr(S>1)q_init(rb,1);asm volatile("fence.proxy.async.shared::cta;":::"memory");if constexpr(S>1&&RED<4){q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
    if(pdl&1) {  // n2: PDL: x after the weights of the first NW stages (ST; 1 / 2 with pdl & 16 / 32)
const int nw=(pdl&16)?1:(pdl&32)?2:ST;for(int i=0;i<nw;i++)if(i<nkb)load_w(i);n2_gdc_wait();for(int i=0;i<nw;i++)if(i<nkb)load_x(i);for(int i=nw;i<ST;i++)if(i<nkb)load(i);
    } else {
#pragma unroll
for(int i=0;i<ST;i++)if(i<nkb)load(i);}}
  __syncthreads();
if constexpr(S>1&&RED>=4){if(tid==((PIPE&2)?128:0)){q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
    __syncthreads();
}if constexpr(S>1&&RED!=3)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if constexpr(PIPE&2){if(tid>=128){if(tid==128)for(int i=ST;i<nkb;i++){q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}if constexpr(S>1){if constexpr(RED==3)asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");if constexpr(RED==1||RED==3)q_sync();}
      return;
}}float a[(TM/64)*(NR/2)];
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++)asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));if constexpr(PIPE&64)asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
for(int i=0;i<nkb;i++){const int stage=i%ST;q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++)if constexpr(!(PIPE&128))asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");if constexpr(!(PIPE&64))asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
for(int k=0;k<4*KT;k++){if constexpr(PIPE&8){uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);if constexpr(TM==64)q_mma_64(a,dw,dx);if constexpr(TM==128)q_mma_128(a,dw,dx);if constexpr(TM==256)q_mma_256(a,dw,dx);
      } else {
#pragma unroll
for(int h=0;h<TM/64;h++){uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);if constexpr(NR==64)q_mma_64(a+h*(NR/2),dx,dw);if constexpr(NR==128)q_mma_128(a+h*(NR/2),dx,dw);if constexpr(NR==256)q_mma_256(a+h*(NR/2),dx,dw);}}}asm volatile("wgmma.commit_group.sync.aligned;":::"memory");if constexpr(PIPE&1)asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++)if constexpr(!(PIPE&128))asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);if(done>=0&&done+ST<nkb){if constexpr(PIPE&2){if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}else if(tid==0)load(done+ST);}}asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");if(pdl&8)n2_gdc_launch();if constexpr(PROFILE)stream_end=q_time();auto emit=[&](int v,float4 z){int t=v%128,j=(v/128)%(NR/8),h=(v/128)/(NR/8);int rr=h*64+(t/32)*16+(t%32)/4,cc=j*8+(t%4)*2;float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
for(int c=0;c<4;c++){int tr,wc;if constexpr(PIPE&8){tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}else{tr=tok+rr+(c/2)*8;wc=cc+(c&1);}if(tr<m&&wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);}};if constexpr(S==1){
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));}else if constexpr(RED>=4){static_assert(NR==64&&(PIPE&8));asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
for(int j=0;j<TM/8;j++){int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);if(dst!=rank)q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));}q_wait(rb,0);
#pragma unroll
for(int j=0;j<TM/8;j++)if(j%S==rank){float4 sum=make_float4(0,0,0,0);
#pragma unroll
for(int r=0;r<S;r++){float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):*(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;}if constexpr(RED==4)emit(j*128+tid,sum);else{a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;}}if constexpr(RED==5){asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
for(int j=0;j<TM/8;j++)if(j%S==rank){
 __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::"r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");}asm volatile("bar.sync 1,128;":::"memory");for(int q=tid;q<(own/128)*64;q+=128){int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;if(tok+token<m)*(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);}}
  } else {
if constexpr(RED==3)asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/8;j++){int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);uint32_t p=base+RECV+(rank*OWN+local)*16;if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;else q_push(q_map(p,dst),z,q_map(rb,dst));}if constexpr(PIPE&2)asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();q_wait(rb,0);for(int t=tid;t<own;t+=128){float4 sum=make_float4(0,0,0,0);
#pragma unroll
for(int r=0;r<S;r++){float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;}emit(rank*OWN+t,sum);}if constexpr(RED==1||RED==3)q_sync();}if constexpr(PROFILE)if(lane==0){unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();}}using QEncode=decltype(&cuTensorMapEncodeTiled);int q_tensor_map(CUtensorMap*tm,int64_t p,int inner,int rows,int box,bool map3){static QEncode encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return-100;}if(map3){uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));}uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));}template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats,int pdl){constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);constexpr int KT=(PIPE&32)?2:1;constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1&&RED!=3?(RED>=4?S-1:S)*OWN*16:0);auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;static bool ready=false;if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return-(int)e;e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return-(int)e;ready=true;}if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;cudaLaunchAttribute attr[2]={};attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};cfg.attrs=attr;if(S>1)cfg.numAttrs=1;if(pdl&1){attr[cfg.numAttrs].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed=1;cfg.numAttrs++;}if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats,pdl));}
}  // namespace n2q
int n2q_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int pdl) {  // n2
using namespace n2q;switch(id){
@@N2Q_CASES@@
default:return-99;}}
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace n2o{
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void*p){return(uint32_t)__cvta_generic_to_shared(p);}OD void rl_wait(uint32_t b,int ph){asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}"::"r"(b),"r"(ph):"memory");}OD void rl_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(b):"memory");}OD uint64_t rl_desc(uint32_t a){return uint64_t((a&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}OD void rl_tma(uint32_t d,const void*map,int row,int kb,uint32_t b,uint64_t p){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p):"memory");}OD void rl_mma64(float*a,uint64_t w,uint64_t x){asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]):"l"(w),"l"(x));}OD void rl_mma128(float*a,uint64_t w,uint64_t x){asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]):"l"(w),"l"(x));}OD void rl_mma256(float*a,uint64_t w,uint64_t x){asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]),"+f"(a[96]),"+f"(a[97]),"+f"(a[98]),"+f"(a[99]),"+f"(a[100]),"+f"(a[101]),"+f"(a[102]),"+f"(a[103]),"+f"(a[104]),"+f"(a[105]),"+f"(a[106]),"+f"(a[107]),"+f"(a[108]),"+f"(a[109]),"+f"(a[110]),"+f"(a[111]),"+f"(a[112]),"+f"(a[113]),"+f"(a[114]),"+f"(a[115]),"+f"(a[116]),"+f"(a[117]),"+f"(a[118]),"+f"(a[119]),"+f"(a[120]),"+f"(a[121]),"+f"(a[122]),"+f"(a[123]),"+f"(a[124]),"+f"(a[125]),"+f"(a[126]),"+f"(a[127]):"l"(w),"l"(x));}template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0))void rl_early_projection(const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m,int pdl /* n2 */) {
constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);extern __shared__ __align__(1024)uint8_t sm[];uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;if(pdl&4)n2_gdc_launch();uint64_t pw,px;if constexpr(HINT){asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  } else {
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));px=pw;}
  auto load_w=[&](int i) {  // n2: split into weights / x
int s=i%ST;asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(full+s*8),"r"(SB):"memory");if constexpr(PACK==1){const uint8_t*src=w+((long)nt*IT+i)*AB;asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"::"r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw):"memory");}else if constexpr(PACK==2)rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);};auto load_x=[&](int i){int s=i%ST;rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);};auto load=[&](int i){load_w(i);load_x(i);};if(tid==((PIPE&2)?CT:0)){
    #pragma unroll
for(int s=0;s<ST;s++){asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(full+s*8):"memory");if constexpr(PIPE&2)asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(empty+s*8),"n"(TW):"memory");}
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}if constexpr(PIPE&4)__syncthreads();if(tid==((PIPE&2)?CT:0)){
    if(pdl&1) {  // n2: PDL: x after the weights of the first NW stages (ST; 1 / 2 with pdl & 16 / 32)
const int nw=(pdl&16)?1:(pdl&32)?2:ST;for(int i=0;i<nw&&i<IT;i++)load_w(i);n2_gdc_wait();for(int i=0;i<nw&&i<IT;i++)load_x(i);for(int i=nw;i<ST&&i<IT;i++)load(i);
    } else {
    #pragma unroll
for(int i=0;i<ST&&i<IT;i++)load(i);}}if constexpr(!(PIPE&4))__syncthreads();if((PIPE&2)&&tid>=CT){if(tid==CT){
#pragma unroll 1
for(int i=ST;i<IT;i++){rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}}
  } else {
float a[BN/2];
    #pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("mov.f32 %0,0f00000000;":"=f"(a[j])::"memory");
#pragma unroll 1
for(int i=0;i<IT;i++){int s=i%ST;rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("":"+f"(a[j])::"memory");asm volatile("wgmma.fence.sync.aligned;":::"memory");
      #pragma unroll
for(int kk=0;kk<BK/16;kk++){uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);if constexpr(BN==64)rl_mma64(a,aw,ax);if constexpr(BN==128)rl_mma128(a,aw,ax);if constexpr(BN==256)rl_mma256(a,aw,ax);}asm volatile("wgmma.commit_group.sync.aligned;":::"memory");if constexpr(PIPE&1)asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
      #pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("":"+f"(a[j])::"memory");int done=i-((PIPE&1)?1:0);if(done>=0&&done+ST<IT&&tid%128==0){if constexpr(PIPE&2)rl_arrive(empty+(done%ST)*8);else load(done+ST);}}asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");if(pdl&8)n2_gdc_launch();
    #pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("":"+f"(a[j])::"memory");asm volatile("bar.sync 1,%0;"::"n"(CT):"memory");
    #pragma unroll
for(int j=0;j<BN/8;j++){
 __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
 __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);uint32_t d=base+2*(cb*72+rb);asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::"r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");}}
  __syncthreads();
for(int q=tid;q<T*(R/8);q+=TH){int token=q/(R/8),row=(q%(R/8))*8;if(mt*T+token<m)*(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);}}using OLEncode=decltype(&cuTensorMapEncodeTiled);int rl_map(CUtensorMap*tm,const void*ptr,int rows,int box,int bk,bool tiled=false){static OLEncode encode=nullptr;if(!encode){cudaDriverEntryPointQueryResult q;auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(rc!=cudaSuccess||!encode)return-100;}uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));}template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query,int pdl){constexpr int T=BN*TW,R=PACK==2?32:64;constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;static bool configured=false;if(!configured){int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;configured=true;}if(query){cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}CUtensorMap tw,tx;int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;cudaLaunchConfig_t lc={};lc.gridDim=dim3(8192/R,(m+T-1)/T);lc.blockDim=dim3(128*TW+((PIPE&2)?128:0));lc.dynamicSmemBytes=SMEM;lc.stream=(cudaStream_t)stream;cudaLaunchAttribute at[1]={};at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;if(pdl&1){lc.attrs=at;lc.numAttrs=1;}return int(cudaLaunchKernelEx(&lc,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m,pdl));}
}  // namespace n2o
int n2o_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query,int pdl) {  // n2
using namespace n2o;switch(id){
@@N2O_CASES@@
default:return-99;}}
"""
N2_KERNELS= {
 "q128": ("q", (64,36,128,3,8,539,5),"qkv_gate",128),
 "q128b": ("q", (64,36,128,3,8,6683,5),"qkv_gate",128),
 "q256": ("q", (64,36,256,3,4,219,5),"qkv_gate",256),
 "o128": ("o", (128,128,4,3,1,1,1),"o",128),
 "o256": ("o", (256,64,5,7,1,1,1),"o",256),
 "o256b": ("o", (128,64,5,3,1,1,2),"o",256),
 }
N2_CPP= ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
 "int n2q_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int pdl);\n"
 "int n2o_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query,int pdl);\n")
def n2_insts(names):
 out= {"q": [],"o": []}
 for name in sorted(set(names)):
  fam,inst=N2_KERNELS[name][:2]
  if inst not in out[fam]:
   out[fam].append(inst)
 return out
def n2_src(cu,names):
 ids=n2_insts(names)
 q="\n".join(f"  case {i}: return qb_launch_t<{','.join(map(str, c))},false>(w,x,out,m,stream,query,0,pdl);"
 for i,c in enumerate(ids["q"]))
 o="\n".join(f"  case {i}: return rl_launch_t<{','.join(map(str, c))}>(x,w,out,m,stream,query,pdl);"
 for i,c in enumerate(ids["o"]))
 return cu.replace("@@N2Q_CASES@@",q).replace("@@N2O_CASES@@",o)
def n2_build(cu,names,tag="v1"):
 import hashlib
 from torch.utils.cpp_extension import load_inline
 src=n2_src(cu,names)
 return load_inline(name=f"n2_proj_{tag}_" +hashlib.sha256((N2_CPP+src).encode()).hexdigest()[:12],
 cpp_sources=N2_CPP,cuda_sources=src,functions=["n2q_launch","n2o_launch"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,with_pytorch_error_handling=False,
 verbose=False)
def n2_opack(w:torch.Tensor,rows:int)->torch.Tensor:
 n,k=w.shape
 col=torch.arange(64,device=w.device)[None,:]^ (torch.arange(rows,device=w.device)[:,None]&7)*8
 return w.reshape(n//rows,rows,k//64,64).permute(0,2,1,3).gather(-1,col.expand(n//rows,k//64,rows,64)).reshape(n,k).contiguous()
def n2_plan(ext,names,name,w,packs):
 fam,inst,layer,T=N2_KERNELS[name]
 n,k=w.shape
 if w.dtype!=torch.bfloat16 or (fam=="q" and (n,k)!= (2304,8192))or (fam=="o" and (n,k)!= (8192,1024)):
  return None
 if fam not in packs:
  packs[fam]=w.contiguous()if fam=="q" else n2_opack(w.contiguous(),64)
 idx=n2_insts(names)[fam].index(inst)
 fn=ext.n2q_launch if fam=="q" else ext.n2o_launch
 p=dict(name=name,fam=fam,fn=fn,idx=idx,wp=packs[fam],n=n,k=k,T=T)
 p["regs"]=fn(idx,0,0,0,T,0,2 if fam=="q" else 1,0)
 return p
def n2_run(p,x,pdl=0):
 x=x.contiguous()
 m=x.shape[0]
 out=torch.empty((m,p["n"]),dtype=torch.bfloat16,device=x.device)
 s=torch.cuda.current_stream().cuda_stream
 if p["fam"]=="q":
  rc=p["fn"](p["idx"],p["wp"].data_ptr(),x.data_ptr(),out.data_ptr(),m,s,0,pdl)
 else:
  rc=p["fn"](p["idx"],x.data_ptr(),p["wp"].data_ptr(),out.data_ptr(),m,s,0,pdl)
 assert rc==0, f"n2 {p['name']} launch rc={rc}"
 return out
def n2_verify(run,w,ms):
 n,k=w.shape
 dev=w.device
 mhi=max(ms)
 for i in range(0,k,mhi):
  rows=min(mhi,k-i)
  x=torch.zeros((mhi,k),dtype=torch.bfloat16,device=dev)
  x[torch.arange(rows,device=dev),i+torch.arange(rows,device=dev)]=1
  if not torch.equal(run(x)[:rows],w[:,i:i+rows].t()):
   return "one-hot"
 gen=torch.Generator(device=dev).manual_seed(13)
 for m in ms:
  x=torch.randn((m,k),generator=gen,device=dev)
  x[m-1].zero_()
  x[m-1, (11*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref= (x.double()@w.double().T).to(torch.bfloat16).double()
  out=run(x).double()
  diff=out-ref
  rows=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  if (not bool(torch.isfinite(out).all())or float(diff.norm()/ref.norm())>0.0025 or float(rows.max())>0.01
 or float(rows[m-1])>0.00025):
   return f"random m={m} err {float(diff.norm() / ref.norm()):.1e}"
 return None
N2_ROUTE= {("qkv_gate",128): ("q128",0), ("o",128): ("o128",41), ("o",256): ("o256",41)}
N2_SWEEP=False
_N2Q,_N2O,_N2O2= ("qkv_gate",128), ("o",128), ("o",256)
N2_SWEEP_VARIANTS= {
 128: {"fin": {_N2Q: ("q128",0),_N2O: ("o128",41)},"fin_q8": {_N2Q: ("q128",8),_N2O: ("o128",41)},
 "fin_o21": {_N2Q: ("q128",0),_N2O: ("o128",21)},"q0": {_N2Q: ("q128",0)},"o41": {_N2O: ("o128",41)}},
 256: {"fin": {_N2O2: ("o256",41)},"o21": {_N2O2: ("o256",21)},"o25": {_N2O2: ("o256",25)},
 "ob41": {_N2O2: ("o256b",41)}},
 }
_N2_EXT= []
_N2_PLANS= {}
_N2_ST= {}
_N2_OVR= [None]
def _n2_names():
 names= {v[0]for v in N2_ROUTE.values()}
 if N2_SWEEP:
  names|= {v[0]for vs in N2_SWEEP_VARIANTS.values()for r in vs.values()for v in r.values()}
 return sorted(names)
def _n2_ext():
 if not _N2_EXT and _n2_names():
  _N2_EXT.append(n2_build(_N2_CU,_n2_names()))
 return _N2_EXT[0]if _N2_EXT else None
def _n2_prepare(weights):
 _N2_PLANS.clear()
 _N2_ST.clear()
 log,packs= [], {}
 ext=_n2_ext()
 for name in _n2_names():
  layer,T=N2_KERNELS[name][2:]
  try:
   p=n2_plan(ext,_n2_names(),name,weights[layer],packs)
   bad="shape" if p is None else None
   used= {v[1]for v in N2_ROUTE.values()if v[0]==name}
   if N2_SWEEP:
    used|= {v[1]for vs in N2_SWEEP_VARIANTS.values()for r in vs.values()for v in r.values()if v[0]==name}
   for b in sorted({0,25}|used):
    bad=bad or n2_verify(lambda x,p=p,b=b:n2_run(p,x,b),weights[layer].contiguous(), [T])
  except Exception as exc:
   p,bad=None, f"error {type(exc).__name__}: {str(exc)[:80]}"
  log.append(f"{name} {bad or 'ok'}")
  if bad is None:
   _N2_PLANS[name]=p
 _N2_ST.update(_n2_tab(N2_ROUTE))
 return log
def _n2_tab(route):
 return {k: (_N2_PLANS[v[0]],v[1])for k,v in route.items()if v[0]in _N2_PLANS}
N2_Q8F=True
_N2_Q8F= [False]
_n2_ldense_prod=_ldense
_n2_prepare_prod=prepare
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 m=x.shape[0]
 if m in (128,256)and x.dtype==torch.bfloat16:
  e= (_N2_ST if _N2_OVR[0]is None else _N2_OVR[0]).get((layer,m))
  if e is not None and (n is None or n==e[0]["n"])and x.shape[1]==e[0]["k"]:
   x=x.contiguous()
   if x.data_ptr()%16==0:
    b= (e[1]|8)if (_N2_Q8F[0]and layer=="qkv_gate" and m==128)else e[1]
    return n2_run(e[0],x,b if _LOPTS[0]["pdl"]else 0)
 return _n2_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
_n2_q8f_kernel_fn_prev=kernel_fn
def kernel_fn(data,state):
 _N2_Q8F[0]=bool(N2_Q8F)and not data["config"]["window"]>0
 try:
  return _n2_q8f_kernel_fn_prev(data,state)
 finally:
  _N2_Q8F[0]=False
def prepare(weights):
 t0=time.time()
 state=_n2_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and _n2_names():
  t=time.time()
  try:
   log=_n2_prepare(weights)
  except Exception as exc:
   _N2_ST.clear()
   _N2_PLANS.clear()
   log= [f"FAILED {type(exc).__name__}: {str(exc)[:300]}"]
  torch.cuda.synchronize()
  pass
  if N2_SWEEP:
   try:
    _n2_standalone(state,t0)
    _n2_sweep(state,t0)
   except Exception as exc:
    pass
   _N2_OVR[0]=None
   torch.cuda.synchronize()
   pass
 return state
def _n2_standalone(state,t0):
 pass
def _n2_sweep(state,t0):
 pass
_BD_CU = r"""// boundary_mr   lg_glue.cu boundary_kernel's math (SGLang FusedPostNormResidualPreNorm: new = alpha * s + beta *
//               bf16(post_norm(branch)), out = bf16(rmsnorm(new) * pre_w)), R rows a CTA: the weights (alpha, beta,
//               pre_w, post_w: 96 KB a row in production, re-read from L2 by every row's CTA) load once a CTA, and
//               arithmetic and reduction order as boundary_kernel<MODE, THREADS> (bit-identical outputs).
// boundary_cl   column split over a cluster of 8 CTAs (1024 columns each, 256 threads, 4 columns a thread): the
//               weights load once per CTA, NB rows a batch with every load of the batch in flight; the two row
//               norms reduce through distributed shared memory (each CTA's partial sums pushed to every peer,
//               summed in rank order: every CTA gets the same scale).
// rp_mr         rp_glue.cu rp_route_norm_kernel (routing + pre-expert RMSNorm), R tokens a CTA (R routing warps, the
//               norm weight loaded once a CTA). Same arithmetic / order as rp_route_norm_kernel<4096, MODE, NTH>.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#define BD_DEV __device__ __forceinline__
namespace bd_glue{BD_DEV void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
BD_DEV void griddep_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
BD_DEV float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }
BD_DEV float bf_lo(uint32_t u){return __uint_as_float(u<<16);}BD_DEV float bf_hi(uint32_t u){return __uint_as_float(u&0xffff0000u);}BD_DEV uint32_t pack_bf2(float a,float b){
 __nv_bfloat162 v=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&v);}template<int HINT>BD_DEV float4 ld_stream(const float*p){if(HINT&2)return __ldcs(reinterpret_cast<const float4*>(p));return __ldcg(reinterpret_cast<const float4*>(p));}template<int HINT>BD_DEV void st_stream(float*p,float4 v){if(HINT&1)__stcs(reinterpret_cast<float4*>(p),v);else*reinterpret_cast<float4*>(p)=v;}template<int THREADS>BD_DEV float block_sum(float v,float*red){
#pragma unroll
for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  __syncthreads();
if(lane==0)red[warp]=v;
  __syncthreads();
float t=lane<THREADS/32?red[lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)t+=__shfl_xor_sync(0xffffffffu,t,o);return t;}BD_DEV void zero_regions(int gt,int gs,int*z0,int n0,int*z1,int n1,int*z2,int n2){for(int i=gt;i<n0;i+=gs)z0[i]=0;for(int i=gt;i<n1;i+=gs)z1[i]=0;for(int i=gt;i<n2;i+=gs)z2[i]=0;}
// pdl bits as boundary_kernel (1 wait, 2 stream row before the wait, 4 trigger at start).
template<int MODE,int THREADS,int R,int HINT>__global__ void __launch_bounds__(THREADS,1)
boundary_mr(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int rows,int*__restrict__ z0,int n0,int*__restrict__ z1,
            int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192,CH=H/(4*THREADS);static_assert(H%(4*THREADS)==0,"");__shared__ float red[32];if(pdl&4)griddep_launch_dependents();const int tid=threadIdx.x;const int r0=blockIdx.x*R,rend=min(r0+R,rows);float4 al[CH],be[CH],s[CH];uint2 pw[CH],qw[CH],br[CH];
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;al[c]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c]=__ldg(reinterpret_cast<const float4*>(beta+i));pw[c]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(MODE==1)qw[c]=__ldg(reinterpret_cast<const uint2*>(post_w+i));if(pdl&2)s[c]=ld_stream<HINT>(stream+static_cast<size_t>(r0)*H+i);}
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}zero_regions(blockIdx.x*THREADS+tid,gridDim.x*THREADS,z0,n0,z1,n1,z2,n2);
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(!(pdl&2))s[c]=ld_stream<HINT>(stream+static_cast<size_t>(r0)*H+i);br[c]=make_uint2(0u,0u);if(i<nb)br[c]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(r0)*nb+i));}
#pragma unroll 1
for(int row=r0;row<rend;row++){const size_t base=static_cast<size_t>(row)*H;float4 sn[CH];uint2 bn[CH];if(R>1&&row+1<rend){
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;sn[c]=ld_stream<HINT>(stream+base+H+i);bn[c]=make_uint2(0u,0u);if(i<nb)bn[c]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row+1)*nb+i));}}float b[CH][4];float ss=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const uint2 r=br[c];b[c][0]=bf_lo(r.x);b[c][1]=bf_hi(r.x);b[c][2]=bf_lo(r.y);b[c][3]=bf_hi(r.y);if(MODE==1){b[c][0]=bf16_round(b[c][0]*bf_lo(qw[c].x));b[c][1]=bf16_round(b[c][1]*bf_hi(qw[c].x));b[c][2]=bf16_round(b[c][2]*bf_lo(qw[c].y));b[c][3]=bf16_round(b[c][3]*bf_hi(qw[c].y));}
#pragma unroll
for(int j=0;j<4;j++)ss+=b[c][j]*b[c][j];}const float r1=rsqrtf(block_sum<THREADS>(ss,red)/H+post_eps);float ns[CH][4];float ss2=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const float sv[4]={s[c].x,s[c].y,s[c].z,s[c].w};const float av[4]={al[c].x,al[c].y,al[c].z,al[c].w};const float bv[4]={be[c].x,be[c].y,be[c].z,be[c].w};
#pragma unroll
for(int j=0;j<4;j++){ns[c][j]=av[j]*sv[j]+bv[j]*bf16_round(b[c][j]*r1);ss2+=ns[c][j]*ns[c][j];}const int i=(c*THREADS+tid)*4;st_stream<HINT>(new_stream+base+i,make_float4(ns[c][0],ns[c][1],ns[c][2],ns[c][3]));}const float r2=rsqrtf(block_sum<THREADS>(ss2,red)/H+pre_eps);
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;uint2 o;o.x=pack_bf2(ns[c][0]*r2*bf_lo(pw[c].x),ns[c][1]*r2*bf_hi(pw[c].x));o.y=pack_bf2(ns[c][2]*r2*bf_lo(pw[c].y),ns[c][3]*r2*bf_hi(pw[c].y));
      *reinterpret_cast<uint2*>(out + base + i) = o;
}if(R>1){
#pragma unroll
for(int c=0;c<CH;c++){s[c]=sn[c];br[c]=bn[c];}}}}
// boundary_v2: boundary_mr with the branch kept packed (BF16 pairs: exact, MODE 1's products are BF16-rounded) and,
// with LATE, the weights read where they are used (LATE 2: prefetched to L1 at the start) instead of held in
BD_DEV void prefetch_l1(const void*p){asm volatile("prefetch.global.L1 [%0];\n"::"l"(p));}template<int MODE,int THREADS,int R,int LATE,int MINB>__global__ void __launch_bounds__(THREADS,MINB)
boundary_v2(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int rows,int*__restrict__ z0,int n0,int*__restrict__ z1,
            int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192,CH=H/(4*THREADS);static_assert(H%(4*THREADS)==0,"");__shared__ float red[32];if(pdl&4)griddep_launch_dependents();const int tid=threadIdx.x;const int r0=blockIdx.x*R,rend=min(r0+R,rows);float4 al[CH],be[CH],s[CH];uint2 pw[CH],qw[CH],br[CH];
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(!LATE){al[c]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c]=__ldg(reinterpret_cast<const float4*>(beta+i));pw[c]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(MODE==1)qw[c]=__ldg(reinterpret_cast<const uint2*>(post_w+i));}else if(LATE==2){prefetch_l1(alpha+i);prefetch_l1(beta+i);prefetch_l1(pre_w+i);if(MODE==1)prefetch_l1(post_w+i);}if(pdl&2)s[c]=__ldcg(reinterpret_cast<const float4*>(stream+static_cast<size_t>(r0)*H+i));}
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}zero_regions(blockIdx.x*THREADS+tid,gridDim.x*THREADS,z0,n0,z1,n1,z2,n2);
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(!(pdl&2))s[c]=__ldcg(reinterpret_cast<const float4*>(stream+static_cast<size_t>(r0)*H+i));br[c]=make_uint2(0u,0u);if(i<nb)br[c]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(r0)*nb+i));}
#pragma unroll 1
for(int row=r0;row<rend;row++){const size_t base=static_cast<size_t>(row)*H;float4 sn[CH];uint2 bn[CH];if(R>1&&row+1<rend){
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;sn[c]=__ldcg(reinterpret_cast<const float4*>(stream+base+H+i));bn[c]=make_uint2(0u,0u);if(i<nb)bn[c]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row+1)*nb+i));}}float ss=0.f;
#pragma unroll
for(int c=0;c<CH;c++){float b[4]={bf_lo(br[c].x),bf_hi(br[c].x),bf_lo(br[c].y),bf_hi(br[c].y)};if(MODE==1){const uint2 q=LATE?__ldg(reinterpret_cast<const uint2*>(post_w+(c*THREADS+tid)*4)):qw[c];b[0]=bf16_round(b[0]*bf_lo(q.x));b[1]=bf16_round(b[1]*bf_hi(q.x));b[2]=bf16_round(b[2]*bf_lo(q.y));b[3]=bf16_round(b[3]*bf_hi(q.y));br[c]=make_uint2(pack_bf2(b[0],b[1]),pack_bf2(b[2],b[3]));}
#pragma unroll
for(int j=0;j<4;j++)ss+=b[j]*b[j];}const float r1=rsqrtf(block_sum<THREADS>(ss,red)/H+post_eps);float ss2=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;const float4 a4=LATE?__ldg(reinterpret_cast<const float4*>(alpha+i)):al[c];const float4 e4=LATE?__ldg(reinterpret_cast<const float4*>(beta+i)):be[c];const float sv[4]={s[c].x,s[c].y,s[c].z,s[c].w};const float av[4]={a4.x,a4.y,a4.z,a4.w};const float bv[4]={e4.x,e4.y,e4.z,e4.w};const float b[4]={bf_lo(br[c].x),bf_hi(br[c].x),bf_lo(br[c].y),bf_hi(br[c].y)};float ns[4];
#pragma unroll
for(int j=0;j<4;j++){ns[j]=av[j]*sv[j]+bv[j]*bf16_round(b[j]*r1);ss2+=ns[j]*ns[j];}s[c]=make_float4(ns[0],ns[1],ns[2],ns[3]);*reinterpret_cast<float4*>(new_stream+base+i)=s[c];}const float r2=rsqrtf(block_sum<THREADS>(ss2,red)/H+pre_eps);
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;const uint2 p=LATE?__ldg(reinterpret_cast<const uint2*>(pre_w+i)):pw[c];uint2 o;o.x=pack_bf2(s[c].x*r2*bf_lo(p.x),s[c].y*r2*bf_hi(p.x));o.y=pack_bf2(s[c].z*r2*bf_lo(p.y),s[c].w*r2*bf_hi(p.y));
      *reinterpret_cast<uint2*>(out + base + i) = o;
}if(R>1){
#pragma unroll
for(int c=0;c<CH;c++){s[c]=sn[c];br[c]=bn[c];}}}}
// boundary_dr: R rows a CTA processed together (all their loads in flight at once, both row norms of every row in
// one pair of CTA reductions), the weights in registers once: 256 rows in one wave of 128 CTAs. Per-row arithmetic
// and reduction order as boundary_kernel<MODE, THREADS> (bit-identical outputs at the same thread count).
template<int R,int THREADS>BD_DEV void block_sum_r(float(&v)[R],float(*red)[32]){const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
#pragma unroll
for(int k=0;k<R;k++)
#pragma unroll
for(int o=16;o;o>>=1)v[k]+=__shfl_xor_sync(0xffffffffu,v[k],o);
  __syncthreads();
if(lane==0){
#pragma unroll
for(int k=0;k<R;k++)red[k][warp]=v[k];}
  __syncthreads();
#pragma unroll
for(int k=0;k<R;k++){float t=lane<THREADS/32?red[k][lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)t+=__shfl_xor_sync(0xffffffffu,t,o);v[k]=t;}}template<int MODE,int THREADS,int R>__global__ void __launch_bounds__(THREADS,1)
boundary_dr(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int rows,int*__restrict__ z0,int n0,int*__restrict__ z1,
            int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192,CH=H/(4*THREADS);static_assert(H%(4*THREADS)==0,"");__shared__ float red[R][32];if(pdl&4)griddep_launch_dependents();const int tid=threadIdx.x,r0=blockIdx.x*R;
  int rr[R];  // (rows past the end re-read the last row; nothing of theirs is stored)
#pragma unroll
for(int k=0;k<R;k++)rr[k]=min(r0+k,rows-1);float4 al[CH],be[CH],s[R][CH];uint2 pw[CH],qw[CH],br[R][CH];
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;al[c]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c]=__ldg(reinterpret_cast<const float4*>(beta+i));pw[c]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(MODE==1)qw[c]=__ldg(reinterpret_cast<const uint2*>(post_w+i));if(pdl&2){
#pragma unroll
for(int k=0;k<R;k++)s[k][c]=__ldcg(reinterpret_cast<const float4*>(stream+static_cast<size_t>(rr[k])*H+i));}}
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}zero_regions(blockIdx.x*THREADS+tid,gridDim.x*THREADS,z0,n0,z1,n1,z2,n2);
#pragma unroll
for(int k=0;k<R;k++)
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(!(pdl&2))s[k][c]=__ldcg(reinterpret_cast<const float4*>(stream+static_cast<size_t>(rr[k])*H+i));br[k][c]=make_uint2(0u,0u);if(i<nb)br[k][c]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(rr[k])*nb+i));}float ss[R];
#pragma unroll
for(int k=0;k<R;k++){ss[k]=0.f;
#pragma unroll
for(int c=0;c<CH;c++){float b[4]={bf_lo(br[k][c].x),bf_hi(br[k][c].x),bf_lo(br[k][c].y),bf_hi(br[k][c].y)};if(MODE==1){b[0]=bf16_round(b[0]*bf_lo(qw[c].x));b[1]=bf16_round(b[1]*bf_hi(qw[c].x));b[2]=bf16_round(b[2]*bf_lo(qw[c].y));b[3]=bf16_round(b[3]*bf_hi(qw[c].y));br[k][c]=make_uint2(pack_bf2(b[0],b[1]),pack_bf2(b[2],b[3]));}
#pragma unroll
for(int j=0;j<4;j++)ss[k]+=b[j]*b[j];}}block_sum_r<R,THREADS>(ss,red);
#pragma unroll
for(int k=0;k<R;k++){const float r1=rsqrtf(ss[k]/H+post_eps);const size_t base=static_cast<size_t>(r0+k)*H;float ss2=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;const float sv[4]={s[k][c].x,s[k][c].y,s[k][c].z,s[k][c].w};const float av[4]={al[c].x,al[c].y,al[c].z,al[c].w};const float bv[4]={be[c].x,be[c].y,be[c].z,be[c].w};const float b[4]={bf_lo(br[k][c].x),bf_hi(br[k][c].x),bf_lo(br[k][c].y),bf_hi(br[k][c].y)};float ns[4];
#pragma unroll
for(int j=0;j<4;j++){ns[j]=av[j]*sv[j]+bv[j]*bf16_round(b[j]*r1);ss2+=ns[j]*ns[j];}s[k][c]=make_float4(ns[0],ns[1],ns[2],ns[3]);if(r0+k<rows)*reinterpret_cast<float4*>(new_stream+base+i)=s[k][c];}ss[k]=ss2;}block_sum_r<R,THREADS>(ss,red);
#pragma unroll
for(int k=0;k<R;k++){const float r2=rsqrtf(ss[k]/H+pre_eps);const size_t base=static_cast<size_t>(r0+k)*H;
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;uint2 o;o.x=pack_bf2(s[k][c].x*r2*bf_lo(pw[c].x),s[k][c].y*r2*bf_hi(pw[c].x));o.y=pack_bf2(s[k][c].z*r2*bf_lo(pw[c].y),s[k][c].w*r2*bf_hi(pw[c].y));if(r0+k<rows)*reinterpret_cast<uint2*>(out+base+i)=o;}}}constexpr int CL=8,CL_TH=256,CL_COLS=8192/CL;static_assert(CL_COLS==4*CL_TH,"");BD_DEV uint32_t cluster_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;\n":"=r"(r));return r;}BD_DEV void cluster_sync(){asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n":::"memory");}BD_DEV void st_peer(float*local,uint32_t peer,float v){uint32_t a=static_cast<uint32_t>(__cvta_generic_to_shared(local)),ra;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n":"=r"(ra):"r"(a),"r"(peer));asm volatile("st.shared::cluster.f32 [%0], %1;\n"::"r"(ra),"f"(v):"memory");}
// to slot [rank][k] of every peer's xs, a cluster barrier, then every thread sums the 8 ranks in order.
template<int NB>BD_DEV void cluster_rowsum(float(&v)[NB],float(*part)[CL_TH/32],float(*xs)[NB],uint32_t rank){const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
#pragma unroll
for(int k=0;k<NB;k++){
#pragma unroll
for(int o=16;o;o>>=1)v[k]+=__shfl_xor_sync(0xffffffffu,v[k],o);}if(lane==0){
#pragma unroll
for(int k=0;k<NB;k++)part[k][warp]=v[k];}
  __syncthreads();
if(threadIdx.x<NB*CL){const int k=threadIdx.x%NB,peer=threadIdx.x/NB;float t=0.f;
#pragma unroll
for(int w=0;w<CL_TH/32;w++)t+=part[k][w];st_peer(&xs[rank][k],static_cast<uint32_t>(peer),t);}cluster_sync();
#pragma unroll
for(int k=0;k<NB;k++){float t=0.f;
#pragma unroll
for(int r=0;r<CL;r++)t+=xs[r][k];v[k]=t;}}template<int MODE,int NB,int HINT>__global__ void __cluster_dims__(CL,1,1)__launch_bounds__(CL_TH)
boundary_cl(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int rows,int*__restrict__ z0,int n0,int*__restrict__ z1,
            int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192;__shared__ float part[NB][CL_TH/32];__shared__ float xs1[CL][NB],xs2[CL][NB];if(pdl&4)griddep_launch_dependents();const int tid=threadIdx.x;const uint32_t rank=cluster_rank();const int g=blockIdx.x/CL,G=gridDim.x/CL;const int i=static_cast<int>(rank)*CL_COLS+4*tid;const float4 al=__ldg(reinterpret_cast<const float4*>(alpha+i));const float4 be=__ldg(reinterpret_cast<const float4*>(beta+i));const uint2 pw=__ldg(reinterpret_cast<const uint2*>(pre_w+i));uint2 qw=make_uint2(0u,0u);if(MODE==1)qw=__ldg(reinterpret_cast<const uint2*>(post_w+i));float4 s[NB];const int first=g*NB;if(pdl&2){
#pragma unroll
for(int k=0;k<NB;k++)if(first+k<rows)s[k]=ld_stream<HINT>(stream+static_cast<size_t>(first+k)*H+i);}
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}zero_regions(blockIdx.x*CL_TH+tid,gridDim.x*CL_TH,z0,n0,z1,n1,z2,n2);
  cluster_sync();  // every peer running before any distributed shared memory store
  // (every CTA of the cluster runs the same batches, so the cluster barriers match)
#pragma unroll 1
for(int rb=first;rb<rows;rb+=G*NB){uint2 br[NB];
#pragma unroll
for(int k=0;k<NB;k++){const int row=rb+k;br[k]=make_uint2(0u,0u);if(row<rows){if(!(pdl&2)||rb!=first)s[k]=ld_stream<HINT>(stream+static_cast<size_t>(row)*H+i);if(i<nb)br[k]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row)*nb+i));
      } else {
s[k]=make_float4(0.f,0.f,0.f,0.f);}}float b[NB][4],v[NB];
#pragma unroll
for(int k=0;k<NB;k++){b[k][0]=bf_lo(br[k].x);b[k][1]=bf_hi(br[k].x);b[k][2]=bf_lo(br[k].y);b[k][3]=bf_hi(br[k].y);if(MODE==1){b[k][0]=bf16_round(b[k][0]*bf_lo(qw.x));b[k][1]=bf16_round(b[k][1]*bf_hi(qw.x));b[k][2]=bf16_round(b[k][2]*bf_lo(qw.y));b[k][3]=bf16_round(b[k][3]*bf_hi(qw.y));}v[k]=0.f;
#pragma unroll
for(int j=0;j<4;j++)v[k]+=b[k][j]*b[k][j];}cluster_rowsum<NB>(v,part,xs1,rank);const float av[4]={al.x,al.y,al.z,al.w},bv[4]={be.x,be.y,be.z,be.w};
#pragma unroll
for(int k=0;k<NB;k++){const float r1=rsqrtf(v[k]/H+post_eps);const float sv[4]={s[k].x,s[k].y,s[k].z,s[k].w};float ss2=0.f;
#pragma unroll
for(int j=0;j<4;j++){b[k][j]=av[j]*sv[j]+bv[j]*bf16_round(b[k][j]*r1);ss2+=b[k][j]*b[k][j];}v[k]=ss2;if(rb+k<rows)st_stream<HINT>(new_stream+static_cast<size_t>(rb+k)*H+i,make_float4(b[k][0],b[k][1],b[k][2],b[k][3]));}
__syncthreads();
cluster_rowsum<NB>(v,part,xs2,rank);
#pragma unroll
for(int k=0;k<NB;k++){const float r2=rsqrtf(v[k]/H+pre_eps);uint2 o;o.x=pack_bf2(b[k][0]*r2*bf_lo(pw.x),b[k][1]*r2*bf_hi(pw.x));o.y=pack_bf2(b[k][2]*r2*bf_lo(pw.y),b[k][3]*r2*bf_hi(pw.y));if(rb+k<rows)*reinterpret_cast<uint2*>(out+static_cast<size_t>(rb+k)*H+i)=o;}
__syncthreads();
}}constexpr int RN=256;BD_DEV uint32_t okey(float f){const uint32_t u=__float_as_uint(f);return(u&0x80000000u)?~u:(u|0x80000000u);}template<int H,int MODE,int NTH,int R>__global__ void __launch_bounds__(NTH+32*R)rp_mr(const float*__restrict__ lg,int ldl,const __nv_bfloat16*__restrict__ px,const float*__restrict__ bias,const float*__restrict__ nw,uint2*__restrict__ xn,int*__restrict__ topk_ids,float*__restrict__ topk_w,float mult,float reps,float route_scale,float neps,int T){constexpr int V=H/(4*NTH);__shared__ float red[R][NTH/32];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int t0=blockIdx.x*R;if(warp>=NTH/32){const int t=t0+warp-NTH/32;float bv8[8],lv[8];const float4 b0=__ldg(reinterpret_cast<const float4*>(bias)+2*lane);const float4 b1=__ldg(reinterpret_cast<const float4*>(bias)+2*lane+1);bv8[0]=b0.x;bv8[1]=b0.y;bv8[2]=b0.z;bv8[3]=b0.w;bv8[4]=b1.x;bv8[5]=b1.y;bv8[6]=b1.z;bv8[7]=b1.w;
    griddep_wait();
    griddep_launch_dependents();
if(t>=T)return;const float*lrow=lg+static_cast<size_t>(t)*ldl;if(MODE==0){const float4 h0=__ldcg(reinterpret_cast<const float4*>(lrow)+2*lane);const float4 h1=__ldcg(reinterpret_cast<const float4*>(lrow)+2*lane+1);lv[0]=h0.x;lv[1]=h0.y;lv[2]=h0.z;lv[3]=h0.w;lv[4]=h1.x;lv[5]=h1.y;lv[6]=h1.z;lv[7]=h1.w;
""" + _SHARED_BD_CU + r"""float v[R][V][4];
#pragma unroll
for(int k=0;k<R;k++){const int t=min(t0+k,T-1);if(MODE==0){const uint2*prow=reinterpret_cast<const uint2*>(px+static_cast<size_t>(t)*H);
#pragma unroll
for(int j=0;j<V;j++){const uint2 r=__ldcg(prow+tid+NTH*j);v[k][j][0]=bf_lo(r.x);v[k][j][1]=bf_hi(r.x);v[k][j][2]=bf_lo(r.y);v[k][j][3]=bf_hi(r.y);}
    } else {
const float*lrow=lg+static_cast<size_t>(t)*ldl;
#pragma unroll
for(int j=0;j<V;j++){const float4 r=__ldcg(reinterpret_cast<const float4*>(lrow)+tid+NTH*j);v[k][j][0]=r.x;v[k][j][1]=r.y;v[k][j][2]=r.z;v[k][j][3]=r.w;}}}float ss[R];
#pragma unroll
for(int k=0;k<R;k++){ss[k]=0.f;
#pragma unroll
for(int j=0;j<V;j++)ss[k]+=v[k][j][0]*v[k][j][0]+v[k][j][1]*v[k][j][1]+v[k][j][2]*v[k][j][2]+v[k][j][3]*v[k][j][3];
#pragma unroll
for(int o=16;o;o>>=1)ss[k]+=__shfl_xor_sync(0xffffffffu,ss[k],o);if(lane==0)red[k][warp]=ss[k];}asm volatile("bar.sync 1, %0;\n"::"r"(NTH):"memory");
#pragma unroll
for(int k=0;k<R;k++){float tot=lane<NTH/32?red[k][lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)tot+=__shfl_xor_sync(0xffffffffu,tot,o);const float rs=rsqrtf(tot/H+neps);if(t0+k<T){uint2*const o4=xn+static_cast<size_t>(t0+k)*(H/4);
#pragma unroll
for(int j=0;j<V;j++){uint2 o;o.x=pack_bf2(v[k][j][0]*rs*w4[j].x,v[k][j][1]*rs*w4[j].y);o.y=pack_bf2(v[k][j][2]*rs*w4[j].z,v[k][j][3]*rs*w4[j].w);o4[tid+NTH*j]=o;}}}}template<typename...Params,typename...Args>int64_t launch(void(*kernel)(Params...),dim3 grid,int threads,cudaStream_t st,bool pdl,Args...args){cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=0;cfg.stream=st;
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=pdl?1:0;const cudaError_t err=cudaLaunchKernelEx(&cfg,kernel,static_cast<Params>(args)...);return err==cudaSuccess?0:1000+static_cast<int64_t>(err);}
}  // namespace bd_glue
// layer_boundary's arguments + kind (0: boundary_mr with threads / R, hint; 1: boundary_cl with NB = R, G clusters, hint;
// 2: boundary_v2 with threads / R, LATE = hint, MINB = G; 3: boundary_dr with threads / R).
int64_t bd_boundary(int64_t branch,int64_t nb,int64_t stream_in,int64_t new_stream,int64_t out,int64_t post_w,int64_t pre_w,int64_t alpha,int64_t beta,double post_eps,double pre_eps,int64_t rows,int64_t mode,int64_t threads,int64_t pdl,int64_t stream,int64_t z0,int64_t n0,int64_t z1,int64_t n1,int64_t z2,int64_t n2,int64_t kind,int64_t R,int64_t hint,int64_t G){using namespace bd_glue;if(nb%4||nb>8192||rows<=0)return 2;cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define BD_ARGS \
 reinterpret_cast<const __nv_bfloat16*>(branch),static_cast<int>(nb),reinterpret_cast<const float*>(stream_in), \
 reinterpret_cast<float*>(new_stream),reinterpret_cast<__nv_bfloat16*>(out), \
 reinterpret_cast<const __nv_bfloat16*>(post_w),reinterpret_cast<const __nv_bfloat16*>(pre_w), \
reinterpret_cast<const float*>(alpha),reinterpret_cast<const float*>(beta),static_cast<float>(post_eps), \
 static_cast<float>(pre_eps),static_cast<int>(pdl),static_cast<int>(rows),reinterpret_cast<int*>(z0), \
 static_cast<int>(n0),reinterpret_cast<int*>(z1),static_cast<int>(n1),reinterpret_cast<int*>(z2), \
 static_cast<int>(n2)
#define BD_MR(M,TH,RR,HI) \
 if(kind==0&&mode==M&&threads==TH&&R==RR&&hint==HI) \
 return launch(boundary_mr<M,TH,RR,HI>,dim3(static_cast<unsigned>((rows+RR-1)/RR)),TH,st, \
(pdl&1)!=0,BD_ARGS);
#define BD_CL(M,NB,HI) \
 if(kind==1&&mode==M&&R==NB&&hint==HI){ \
 const int64_t gmax=(rows+NB-1)/NB; \
 const int64_t g=G>0&&G<gmax?G:gmax; \
 return launch(boundary_cl<M,NB,HI>,dim3(static_cast<unsigned>(g*CL)),CL_TH,st,(pdl&1)!=0,BD_ARGS); \
}
#define BD_V2(M,TH,RR,LT,MB) \
 if(kind==2&&mode==M&&threads==TH&&R==RR&&hint==LT&&G==MB) \
 return launch(boundary_v2<M,TH,RR,LT,MB>,dim3(static_cast<unsigned>((rows+RR-1)/RR)),TH,st, \
(pdl&1)!=0,BD_ARGS);
#define BD_DR(M,TH,RR) \
 if(kind==3&&mode==M&&threads==TH&&R==RR) \
 return launch(boundary_dr<M,TH,RR>,dim3(static_cast<unsigned>((rows+RR-1)/RR)),TH,st, \
(pdl&1)!=0,BD_ARGS);
  // BD_INSTANCES_BEGIN
BD_MR(0,512,1,0)BD_MR(1,512,1,0)BD_MR(0,512,2,0)BD_MR(1,512,2,0)BD_MR(0,512,4,0)BD_MR(1,512,4,0)BD_MR(0,1024,2,0)BD_MR(1,1024,2,0)BD_MR(0,512,1,1)BD_MR(1,512,1,1)BD_MR(0,512,2,1)BD_MR(1,512,2,1)BD_MR(0,512,1,3)BD_MR(1,512,1,3)BD_MR(0,512,2,3)BD_MR(1,512,2,3)BD_CL(0,4,0)BD_CL(1,4,0)BD_CL(0,8,0)BD_CL(1,8,0)BD_CL(0,8,1)BD_CL(1,8,1)BD_V2(0,512,2,0,1)BD_V2(1,512,2,0,1)BD_V2(0,512,1,1,2)BD_V2(1,512,1,1,2)BD_V2(0,512,1,2,2)BD_V2(1,512,1,2,2)BD_V2(0,256,1,2,4)BD_V2(1,256,1,2,4)BD_V2(0,1024,1,2,2)BD_V2(1,1024,1,2,2)BD_V2(0,512,2,2,1)BD_V2(1,512,2,2,1)BD_V2(0,512,1,0,1)BD_V2(1,512,1,0,1)BD_DR(0,512,2)BD_DR(1,512,2)BD_DR(0,1024,2)BD_DR(1,1024,2)
  // BD_INSTANCES_END
#undef BD_MR
#undef BD_CL
#undef BD_V2
#undef BD_DR
#undef BD_ARGS
return 1;}
// rp_route's arguments + R tokens a CTA.
int64_t bd_rp(int64_t lg,int64_t ldl,int64_t px,int64_t bias,int64_t nw,int64_t xn,int64_t ids,int64_t w,int64_t T,int64_t H,double mult,double reps,double route_scale,double neps,int64_t mode,int64_t pdl,int64_t stream,int64_t nth,int64_t R){using namespace bd_glue;if(H!=4096||ldl%4||T<1)return 2;if(mode==0&&(ldl<RN||!px))return 3;if(mode==1&&ldl<H+2*RN)return 4;cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define BD_RP(M,NTH,RR) \
 if(mode==M&&nth==NTH&&R==RR) \
 return launch(rp_mr<4096,M,NTH,RR>,dim3(static_cast<unsigned>((T+RR-1)/RR)),NTH+32*RR,st, \
 pdl!=0,reinterpret_cast<const float*>(lg),static_cast<int>(ldl), \
 reinterpret_cast<const __nv_bfloat16*>(px),reinterpret_cast<const float*>(bias), \
reinterpret_cast<const float*>(nw),reinterpret_cast<uint2*>(xn),reinterpret_cast<int*>(ids), \
 reinterpret_cast<float*>(w),static_cast<float>(mult),static_cast<float>(reps), \
 static_cast<float>(route_scale),static_cast<float>(neps),static_cast<int>(T));
  // BD_RP_INSTANCES_BEGIN
BD_RP(1,256,2)BD_RP(1,256,4)BD_RP(1,512,1)BD_RP(1,512,2)BD_RP(1,512,4)
  // BD_RP_INSTANCES_END
#undef BD_RP
return 1;}
"""
BD_BCFG= {256: {0: (2,512,2,0,1)}}
BD_RCFG= {128: (512,1)}
BD_SWEEP=False
BD_SWEEP_VARIANTS= {
 128: {"rp512": (None, (512,1))},
 256: {"b0v2": ({0: (2,512,2,0,1)},None),"b1dr": ({1: (3,512,2,0,0)},None),
 "both": ({0: (2,512,2,0,1),1: (3,512,2,0,0)},None),"rp512": (None, (512,1)),
 "all": ({0: (2,512,2,0,1),1: (3,512,2,0,0)}, (512,1))},
 }
_BD_EXT= []
_BD_OVR= [None]
def _bd_insts():
 bc= [c for d in BD_BCFG.values()for c in d.items()]
 rc=list(BD_RCFG.values())
 if BD_SWEEP:
  for vs in BD_SWEEP_VARIANTS.values():
   for b,r in vs.values():
    bc+=list((b or {}).items())
    rc+= [r]if r else []
 mr=sorted({(m,c[1],c[2],c[3])for m,c in bc if c[0]==0})
 cl=sorted({(m,c[2],c[3])for m,c in bc if c[0]==1})
 v2=sorted({(m,c[1],c[2],c[3],c[4])for m,c in bc if c[0]==2})
 dr=sorted({(m,c[1],c[2])for m,c in bc if c[0]==3})
 return mr,cl,v2,dr,sorted(set(rc))
def _bd_ext():
 if not _BD_EXT:
  import re
  from torch.utils.cpp_extension import load_inline
  mr,cl,v2,dr,rp=_bd_insts()
  cases=" ".join(["BD_MR(%d, %d, %d, %d)"%c for c in mr]+ ["BD_CL(%d, %d, %d)"%c for c in cl]
 + ["BD_V2(%d, %d, %d, %d, %d)"%c for c in v2]+ ["BD_DR(%d, %d, %d)"%c for c in dr])
  rcases=" ".join("BD_RP(1, %d, %d)"%c for c in rp)
  src=re.sub(r"// BD_INSTANCES_BEGIN.*?// BD_INSTANCES_END","\n  "+cases+"\n",_BD_CU,flags=re.S)
  src=re.sub(r"// BD_RP_INSTANCES_BEGIN.*?// BD_RP_INSTANCES_END","\n  "+rcases+"\n",src,flags=re.S)
  fns= ["bd_boundary","bd_rp"]
  decl="\n".join(re.search(r"int64_t %s\([^)]*\)"%f,src).group(0)+";" for f in fns)
  _BD_EXT.append(load_inline(name="bd_glue_v1",cpp_sources=decl,cuda_sources=src,functions=fns,
 extra_cuda_cflags=["-O3","-std=c++20"]))
 return _BD_EXT[0]
_bd_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   if BD_BCFG or BD_RCFG or BD_SWEEP:
    _bd_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _bd_prebuild_prod()
 th.join()
 if err:
  pass
_bd_lboundary_prod=_lboundary
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 rows=stream.shape[0]
 bcfg=BD_BCFG if _BD_OVR[0]is None else _BD_OVR[0][0]
 c= (bcfg.get(rows)or {}).get(mode)
 if c is None:
  return _bd_lboundary_prod(mode,branch,stream,state,pdl,threads,zero)
 stream=stream.contiguous()
 branch=branch.contiguous()
 out=torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
 new=torch.empty((rows,HIDDEN),dtype=torch.float32,device=stream.device)
 post_w,pre_w,alpha,beta,post_eps,pre_eps=state["lb"][mode]
 kind,th,R,hint,G=c
 rc=_bd_ext().bd_boundary(branch.data_ptr(),branch.shape[1],stream.data_ptr(),new.data_ptr(),out.data_ptr(),
 post_w.data_ptr(),pre_w.data_ptr(),alpha.data_ptr(),beta.data_ptr(),post_eps,
 pre_eps,rows,mode,th,pdl,torch.cuda.current_stream().cuda_stream,
 *_lzero_args(zero),kind,R,hint,G)
 assert rc==0, f"bd_boundary rc={rc}"
 return out,new
_bd_rp_route_norm_prod=_rp_route_norm
def _rp_route_norm(lg,px,state,pdl=0):
 t=lg.shape[0]
 rcfg=BD_RCFG if _BD_OVR[0]is None else _BD_OVR[0][1]
 c=rcfg.get(t)
 if c is None or px is not None:
  return _bd_rp_route_norm_prod(lg,px,state,pdl)
 dev=lg.device
 if lg.stride(1)!=1:
  lg=lg.contiguous()
 ids=torch.empty((t,TOP_K),dtype=torch.int32,device=dev)
 w=torch.empty((t,TOP_K),dtype=torch.float32,device=dev)
 xn=torch.empty((t,D_EXPERT),dtype=torch.bfloat16,device=dev)
 rc=_bd_ext().bd_rp(lg.data_ptr(),lg.stride(0),0,state["rt_bias"].data_ptr(),state["pre_norm_w"].data_ptr(),
 xn.data_ptr(),ids.data_ptr(),w.data_ptr(),t,D_EXPERT,0.1767766952966369,1e-15,1.0,
 RMS_EPS,1,pdl,torch.cuda.current_stream().cuda_stream,c[0],c[1])
 assert rc==0, f"bd_rp rc={rc}"
 return ids,w,xn
_bd_prepare_prod=prepare
def prepare(weights):
 t0=time.time()
 state=_bd_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda:
  pass
  if BD_SWEEP:
   try:
    _bd_sweep(state,t0)
   except Exception as exc:
    pass
   _BD_OVR[0]=None
   torch.cuda.synchronize()
   pass
 return state
def _bd_sweep(state,t0):
 pass
 # (team AkshitPareek, rewrite/NOTES_ad.md) The va block builds vjeux's attention kernel (Apache-2.0, see the va block)
import os
AD_VA_SETS= {"board": ()}
AD_VA_SHAPE= {(1,8,False):"board", (1,8,True):"board", (16,1,False):"board", (32,1,False):"board"}
AD_VA_SETS["swb"]=tuple(_VA_FLAGS)+ ("-DOKC_SWBULK=1",)
AD_VA_SHAPE.update({(1,1,False):"swb"})
AD_SWEEP=False
_AD_VA_EXTS= {}
_AD_SEL= [None]
_AD_OVR= [None]
def _ad_va_build(name):
 if name not in _AD_VA_EXTS:
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  major=torch.cuda.get_device_capability()[0]
  _AD_VA_EXTS[name]=load_inline(name="ad_va_v298_"+name,cpp_sources=_VA_CPP,cuda_sources=_VA_ATTN_CU,
 functions=["run"],
 extra_cuda_cflags=[*AD_VA_SETS[name],"-O3", f"-DOKC_SM90={1 if major >= 9 else 0}",
 "--expt-relaxed-constexpr"],verbose=False)
 return _AD_VA_EXTS[name]
_ad_va_ext_prod=_va_ext
def _va_ext(extra=()):
 name=_AD_SEL[0]
 if name is None or tuple(extra):
  return _ad_va_ext_prod(extra)
 return _ad_va_build(name)
def _ad_pick(cfg):
 return None if _AD_OVR[0]=="prod" else AD_VA_SHAPE.get((cfg["batch"],cfg["q_len"],cfg["window"]>0))
_ad_va_attn_prod=_va_attn
def _va_attn(qkv,data):
 _AD_SEL[0]=_ad_pick(data["config"])
 try:
  return _ad_va_attn_prod(qkv,data)
 finally:
  _AD_SEL[0]=None
_ad_prebuild_prod=_prebuild
def _prebuild():
 import threading
 names=sorted(set(AD_VA_SHAPE.values()))
 err= []
 def job(n):
  try:
   _ad_va_build(n)
  except Exception as exc:
   err.append(exc)
 ths= [threading.Thread(target=job,args=(n,))for n in names]
 for th in ths:
  th.start()
 _ad_prebuild_prod()
 for th in ths:
  th.join()
 if err:
  pass
_ad_prepare_prod=prepare
def prepare(weights):
 t0=time.time()
 state=_ad_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and VA_ROUTE and AD_VA_SHAPE:
  for name in sorted(set(AD_VA_SHAPE.values())):
   shapes= {s for s in VA_ROUTE if AD_VA_SHAPE.get(tuple(s))==name}
   _AD_SEL[0]=name
   try:
    va_prepare(weights["qkv_gate"].device,shapes,extra_of=_va_extra)
   finally:
    _AD_SEL[0]=None
  pass
  if AD_SWEEP:
   try:
    _ad_sweep(state,t0)
   except Exception as exc:
    pass
   _AD_OVR[0]=None
   torch.cuda.synchronize()
   pass
 return state
def _ad_sweep(state,t0):
 pass
_L3_CU=r"""// Same computation as lg_glue.cu boundary_kernel / bd_glue.cu boundary_v2 (SGLang FusedPostNormResidualPreNorm):
// Production needs two dependent CTA reductions (r2 needs every new element, which needs r1). Here sum new^2 comes
// the same pairwise tree for every value as lg_glue's block_sum). A and c = u * beta only need the stream row, so with
// Numerics: sum b^2 has block_sum's exact tree, r1 and `new` (explicit fma(alpha, s, beta * q), as production's SASS)
// are bit-identical to production; r2 differs from production's by the BF16 rounding inside `new` (q = bf16(b r1),
// not b r1) and the FP32 order of the moment sums: ~1e-6 relative, so `out` differs by 1 BF16 ulp in a small fraction
// l3_boundary     one row a CTA (boundary_kernel's structure; THREADS 256 / 512 / 1024).
// l3_boundary_v2  R rows a CTA, the next row's loads in flight (boundary_v2 LATE 0 MINB 1's structure).
// pdl bits as boundary_kernel: 1 = programmatic dependent (wait before the branch), 2 = the stream row loads before the
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#define L3_DEV __device__ __forceinline__
namespace l3_glue{L3_DEV void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
L3_DEV void griddep_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
L3_DEV float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }
L3_DEV float bf_lo(uint32_t u){return __uint_as_float(u<<16);}L3_DEV float bf_hi(uint32_t u){return __uint_as_float(u&0xffff0000u);}L3_DEV uint32_t pack_bf2(float a,float b){
 __nv_bfloat162 v=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&v);}
// Sums of four values over the CTA; every thread gets all four. red: 128 floats of shared memory, written once (no
// leading barrier: a second call must use another buffer). For every value the additions pair the same lanes / warps
template<int THREADS>L3_DEV void block_sum4(float(&q)[4],float*red){constexpr int NW=THREADS/32;static_assert(NW==8||NW==16||NW==32,"");const int lane=threadIdx.x&31,warp=threadIdx.x>>5;const bool h16=lane&16,h8=lane&8;float k0=h16?q[2]:q[0],k1=h16?q[3]:q[1];const float s0=h16?q[0]:q[2],s1=h16?q[1]:q[3];k0+=__shfl_xor_sync(0xffffffffu,s0,16);k1+=__shfl_xor_sync(0xffffffffu,s1,16);float k=h8?k1:k0;k+=__shfl_xor_sync(0xffffffffu,h8?k0:k1,8);
#pragma unroll
for(int o=4;o;o>>=1)k+=__shfl_xor_sync(0xffffffffu,k,o);if((lane&7)==0)red[(lane>>3)*32+warp]=k;
  __syncthreads();
if(NW==16){float t0=red[(lane>>4)*32+(lane&15)],t1=red[(2+(lane>>4))*32+(lane&15)];
#pragma unroll
for(int o=8;o;o>>=1){t0+=__shfl_xor_sync(0xffffffffu,t0,o);t1+=__shfl_xor_sync(0xffffffffu,t1,o);}const float u0=__shfl_xor_sync(0xffffffffu,t0,16),u1=__shfl_xor_sync(0xffffffffu,t1,16);q[0]=h16?u0:t0;q[1]=h16?t0:u0;q[2]=h16?u1:t1;q[3]=h16?t1:u1;}else if(NW==8){float t=red[(lane>>3)*32+(lane&7)];
#pragma unroll
for(int o=4;o;o>>=1)t+=__shfl_xor_sync(0xffffffffu,t,o);
#pragma unroll
for(int j=0;j<4;j++)q[j]=__shfl_sync(0xffffffffu,t,8*j);
  } else {
    // 32 warps: every lane reads all four (lane = warp); the same reduce-scatter as above, then a broadcast
float a[4];
#pragma unroll
for(int j=0;j<4;j++)a[j]=red[j*32+lane];float m0=h16?a[2]:a[0],m1=h16?a[3]:a[1];m0+=__shfl_xor_sync(0xffffffffu,h16?a[0]:a[2],16);m1+=__shfl_xor_sync(0xffffffffu,h16?a[1]:a[3],16);float m=h8?m1:m0;m+=__shfl_xor_sync(0xffffffffu,h8?m0:m1,8);
#pragma unroll
for(int o=4;o;o>>=1)m+=__shfl_xor_sync(0xffffffffu,m,o);
#pragma unroll
for(int j=0;j<4;j++)q[j]=__shfl_sync(0xffffffffu,m,8*j);}}L3_DEV void zero_regions(int gt,int gs,int*z0,int n0,int*z1,int n1,int*z2,int n2){for(int i=gt;i<n0;i+=gs)z0[i]=0;for(int i=gt;i<n1;i+=gs)z1[i]=0;for(int i=gt;i<n2;i+=gs)z2[i]=0;}
// r1, r2 from the four reduced sums (q: sum b^2, A, B, D); production's r1 expression (FFMA(sum, 1/H, eps), rsqrt).
template<int H>L3_DEV void scales(const float(&q)[4],float post_eps,float pre_eps,float&r1,float&r2){r1=rsqrtf(__fmaf_rn(q[0],1.0f/H,post_eps));const float s2=fmaxf(__fmaf_rn(r1,__fmaf_rn(r1,q[3],2.0f*q[2]),q[1]),0.0f);r2=rsqrtf(__fmaf_rn(s2,1.0f/H,pre_eps));}L3_DEV void pre_moments(float4 s,float4 al,float4 be,float4&c,float&A){const float sv[4]={s.x,s.y,s.z,s.w},av[4]={al.x,al.y,al.z,al.w},bv[4]={be.x,be.y,be.z,be.w};float cv[4];
#pragma unroll
for(int j=0;j<4;j++){const float u=__fmul_rn(av[j],sv[j]);A=__fmaf_rn(u,u,A);cv[j]=__fmul_rn(u,bv[j]);}c=make_float4(cv[0],cv[1],cv[2],cv[3]);}L3_DEV float sum_u2(float4 s,float4 al,float A){const float sv[4]={s.x,s.y,s.z,s.w},av[4]={al.x,al.y,al.z,al.w};
#pragma unroll
for(int j=0;j<4;j++){const float u=__fmul_rn(av[j],sv[j]);A=__fmaf_rn(u,u,A);}return A;}
// (alpha s)(beta b) after it (16 more FMULs, 16 fewer registers: production's register count, see NOTES_l3.md).
template<int MODE,int THREADS,int HC>__global__ void __launch_bounds__(THREADS)
l3_boundary(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int rows,int*__restrict__ z0,int n0,int*__restrict__ z1,
            int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192,CH=H/(4*THREADS);static_assert(H%(4*THREADS)==0,"");__shared__ float red[128];if(pdl&4)griddep_launch_dependents();const int row=blockIdx.x,tid=threadIdx.x;const size_t base=static_cast<size_t>(row)*H;float4 al[CH],be[CH],s[CH],c[HC?CH:1];uint2 pw[CH],qw[CH];float A=0.f;
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;al[c_]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c_]=__ldg(reinterpret_cast<const float4*>(beta+i));pw[c_]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(MODE==1)qw[c_]=__ldg(reinterpret_cast<const uint2*>(post_w+i));}if(pdl&2){
#pragma unroll
for(int c_=0;c_<CH;c_++){s[c_]=__ldcg(reinterpret_cast<const float4*>(stream+base+(c_*THREADS+tid)*4));if(HC)pre_moments(s[c_],al[c_],be[c_],c[c_],A);else A=sum_u2(s[c_],al[c_],A);}}
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}zero_regions(row*THREADS+tid,gridDim.x*THREADS,z0,n0,z1,n1,z2,n2);uint2 br[CH];
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;if(!(pdl&2))s[c_]=__ldcg(reinterpret_cast<const float4*>(stream+base+i));br[c_]=make_uint2(0u,0u);if(i<nb)br[c_]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row)*nb+i));}if(!(pdl&2)){
#pragma unroll
for(int c_=0;c_<CH;c_++){if(HC)pre_moments(s[c_],al[c_],be[c_],c[c_],A);else A=sum_u2(s[c_],al[c_],A);}}float b[CH][4];float q[4]={0.f,A,0.f,0.f};
#pragma unroll
for(int c_=0;c_<CH;c_++){b[c_][0]=bf_lo(br[c_].x);b[c_][1]=bf_hi(br[c_].x);b[c_][2]=bf_lo(br[c_].y);b[c_][3]=bf_hi(br[c_].y);if(MODE==1){b[c_][0]=bf16_round(b[c_][0]*bf_lo(qw[c_].x));b[c_][1]=bf16_round(b[c_][1]*bf_hi(qw[c_].x));b[c_][2]=bf16_round(b[c_][2]*bf_lo(qw[c_].y));b[c_][3]=bf16_round(b[c_][3]*bf_hi(qw[c_].y));}const float4 c4=c[HC?c_:0];const float cv[4]={c4.x,c4.y,c4.z,c4.w},bv[4]={be[c_].x,be[c_].y,be[c_].z,be[c_].w};const float sv[4]={s[c_].x,s[c_].y,s[c_].z,s[c_].w},av[4]={al[c_].x,al[c_].y,al[c_].z,al[c_].w};
#pragma unroll
for(int j=0;j<4;j++){q[0]=__fmaf_rn(b[c_][j],b[c_][j],q[0]);const float v=__fmul_rn(bv[j],b[c_][j]);if(HC)q[2]=__fmaf_rn(cv[j],b[c_][j],q[2]);else q[2]=__fmaf_rn(__fmul_rn(av[j],sv[j]),v,q[2]);q[3]=__fmaf_rn(v,v,q[3]);}}block_sum4<THREADS>(q,red);float r1,r2;scales<H>(q,post_eps,pre_eps,r1,r2);
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;const float sv[4]={s[c_].x,s[c_].y,s[c_].z,s[c_].w};const float av[4]={al[c_].x,al[c_].y,al[c_].z,al[c_].w};const float bv[4]={be[c_].x,be[c_].y,be[c_].z,be[c_].w};float ns[4];
#pragma unroll
for(int j=0;j<4;j++)ns[j]=__fmaf_rn(av[j],sv[j],__fmul_rn(bv[j],bf16_round(__fmul_rn(b[c_][j],r1))));*reinterpret_cast<float4*>(new_stream+base+i)=make_float4(ns[0],ns[1],ns[2],ns[3]);uint2 o;o.x=pack_bf2(__fmul_rn(__fmul_rn(ns[0],r2),bf_lo(pw[c_].x)),__fmul_rn(__fmul_rn(ns[1],r2),bf_hi(pw[c_].x)));o.y=pack_bf2(__fmul_rn(__fmul_rn(ns[2],r2),bf_lo(pw[c_].y)),__fmul_rn(__fmul_rn(ns[3],r2),bf_hi(pw[c_].y)));
    *reinterpret_cast<uint2*>(out + base + i) = o;
}}
// R rows a CTA (bd_glue boundary_v2 LATE 0's structure: weights once a CTA, the branch packed, the next row's
template<int MODE,int THREADS,int R>__global__ void __launch_bounds__(THREADS,1)
l3_boundary_v2(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int rows,
               int* __restrict__ z0, int n0, int* __restrict__ z1, int n1, int* __restrict__ z2, int n2) {
constexpr int H=8192,CH=H/(4*THREADS);static_assert(H%(4*THREADS)==0,"");__shared__ float red[2][128];if(pdl&4)griddep_launch_dependents();const int tid=threadIdx.x;const int r0=blockIdx.x*R,rend=min(r0+R,rows);float4 al[CH],be[CH],s[CH];uint2 pw[CH],qw[CH],br[CH];float A=0.f;
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;al[c_]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c_]=__ldg(reinterpret_cast<const float4*>(beta+i));pw[c_]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(MODE==1)qw[c_]=__ldg(reinterpret_cast<const uint2*>(post_w+i));}if(pdl&2){
#pragma unroll
for(int c_=0;c_<CH;c_++){s[c_]=__ldcg(reinterpret_cast<const float4*>(stream+static_cast<size_t>(r0)*H+(c_*THREADS+tid)*4));A=sum_u2(s[c_],al[c_],A);}}
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_launch_dependents();
}zero_regions(blockIdx.x*THREADS+tid,gridDim.x*THREADS,z0,n0,z1,n1,z2,n2);
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;if(!(pdl&2))s[c_]=__ldcg(reinterpret_cast<const float4*>(stream+static_cast<size_t>(r0)*H+i));br[c_]=make_uint2(0u,0u);if(i<nb)br[c_]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(r0)*nb+i));}if(!(pdl&2)){
#pragma unroll
for(int c_=0;c_<CH;c_++)A=sum_u2(s[c_],al[c_],A);}
#pragma unroll 1
for(int row=r0;row<rend;row++){const size_t base=static_cast<size_t>(row)*H;float4 sn[CH];uint2 bn[CH];if(R>1&&row+1<rend){
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;sn[c_]=__ldcg(reinterpret_cast<const float4*>(stream+base+H+i));bn[c_]=make_uint2(0u,0u);if(i<nb)bn[c_]=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row+1)*nb+i));}}float q[4]={0.f,A,0.f,0.f};
#pragma unroll
for(int c_=0;c_<CH;c_++){float b[4]={bf_lo(br[c_].x),bf_hi(br[c_].x),bf_lo(br[c_].y),bf_hi(br[c_].y)};if(MODE==1){b[0]=bf16_round(b[0]*bf_lo(qw[c_].x));b[1]=bf16_round(b[1]*bf_hi(qw[c_].x));b[2]=bf16_round(b[2]*bf_lo(qw[c_].y));b[3]=bf16_round(b[3]*bf_hi(qw[c_].y));br[c_]=make_uint2(pack_bf2(b[0],b[1]),pack_bf2(b[2],b[3]));}const float sv[4]={s[c_].x,s[c_].y,s[c_].z,s[c_].w},av[4]={al[c_].x,al[c_].y,al[c_].z,al[c_].w};const float bv[4]={be[c_].x,be[c_].y,be[c_].z,be[c_].w};
#pragma unroll
for(int j=0;j<4;j++){q[0]=__fmaf_rn(b[j],b[j],q[0]);const float v=__fmul_rn(bv[j],b[j]);q[2]=__fmaf_rn(__fmul_rn(av[j],sv[j]),v,q[2]);q[3]=__fmaf_rn(v,v,q[3]);}}block_sum4<THREADS>(q,red[(row-r0)&1]);float r1,r2;scales<H>(q,post_eps,pre_eps,r1,r2);A=0.f;
#pragma unroll
for(int c_=0;c_<CH;c_++){const int i=(c_*THREADS+tid)*4;const float sv[4]={s[c_].x,s[c_].y,s[c_].z,s[c_].w};const float av[4]={al[c_].x,al[c_].y,al[c_].z,al[c_].w};const float bv[4]={be[c_].x,be[c_].y,be[c_].z,be[c_].w};const float b[4]={bf_lo(br[c_].x),bf_hi(br[c_].x),bf_lo(br[c_].y),bf_hi(br[c_].y)};float ns[4];
#pragma unroll
for(int j=0;j<4;j++)ns[j]=__fmaf_rn(av[j],sv[j],__fmul_rn(bv[j],bf16_round(__fmul_rn(b[j],r1))));*reinterpret_cast<float4*>(new_stream+base+i)=make_float4(ns[0],ns[1],ns[2],ns[3]);uint2 o;o.x=pack_bf2(__fmul_rn(__fmul_rn(ns[0],r2),bf_lo(pw[c_].x)),__fmul_rn(__fmul_rn(ns[1],r2),bf_hi(pw[c_].x)));o.y=pack_bf2(__fmul_rn(__fmul_rn(ns[2],r2),bf_lo(pw[c_].y)),__fmul_rn(__fmul_rn(ns[3],r2),bf_hi(pw[c_].y)));
      *reinterpret_cast<uint2*>(out + base + i) = o;
if(R>1&&row+1<rend){s[c_]=sn[c_];br[c_]=bn[c_];A=sum_u2(s[c_],al[c_],A);}}}}template<typename...Params,typename...Args>int64_t launch(void(*kernel)(Params...),dim3 grid,int threads,cudaStream_t st,bool pdl,Args...args){cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=0;cfg.stream=st;
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=pdl?1:0;const cudaError_t err=cudaLaunchKernelEx(&cfg,kernel,static_cast<Params>(args)...);return err==cudaSuccess?0:1000+static_cast<int64_t>(err);}
}  // namespace l3_glue
// layer_boundary's arguments + kind (0: l3_boundary HC 1, threads; 1: l3_boundary_v2, threads / R rows a CTA; 2: l3_boundary
int64_t l3_boundary(int64_t branch,int64_t nb,int64_t stream_in,int64_t new_stream,int64_t out,int64_t post_w,int64_t pre_w,int64_t alpha,int64_t beta,double post_eps,double pre_eps,int64_t rows,int64_t mode,int64_t threads,int64_t pdl,int64_t stream,int64_t z0,int64_t n0,int64_t z1,int64_t n1,int64_t z2,int64_t n2,int64_t kind,int64_t R){using namespace l3_glue;if(nb%4||nb>8192||rows<=0)return 2;cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define L3_ARGS \
 reinterpret_cast<const __nv_bfloat16*>(branch),static_cast<int>(nb),reinterpret_cast<const float*>(stream_in), \
 reinterpret_cast<float*>(new_stream),reinterpret_cast<__nv_bfloat16*>(out), \
 reinterpret_cast<const __nv_bfloat16*>(post_w),reinterpret_cast<const __nv_bfloat16*>(pre_w), \
reinterpret_cast<const float*>(alpha),reinterpret_cast<const float*>(beta),static_cast<float>(post_eps), \
 static_cast<float>(pre_eps),static_cast<int>(pdl),static_cast<int>(rows),reinterpret_cast<int*>(z0), \
 static_cast<int>(n0),reinterpret_cast<int*>(z1),static_cast<int>(n1),reinterpret_cast<int*>(z2), \
 static_cast<int>(n2)
#define L3_B(M,TH) \
 if(kind==0&&mode==M&&threads==TH) \
 return launch(l3_boundary<M,TH,1>,dim3(static_cast<unsigned>(rows)),TH,st,(pdl&1)!=0,L3_ARGS);
#define L3_L(M,TH) \
 if(kind==2&&mode==M&&threads==TH) \
 return launch(l3_boundary<M,TH,0>,dim3(static_cast<unsigned>(rows)),TH,st,(pdl&1)!=0,L3_ARGS);
#define L3_V2(M,TH,RR) \
 if(kind==1&&mode==M&&threads==TH&&R==RR) \
 return launch(l3_boundary_v2<M,TH,RR>,dim3(static_cast<unsigned>((rows+RR-1)/RR)),TH,st, \
(pdl&1)!=0,L3_ARGS);
  // L3_INSTANCES_BEGIN
L3_B(0,256)L3_B(1,256)L3_B(0,512)L3_B(1,512)L3_B(0,1024)L3_B(1,1024)L3_V2(0,512,2)L3_V2(1,512,2)L3_L(0,512)L3_L(1,512)
  // L3_INSTANCES_END
#undef L3_L
#undef L3_B
#undef L3_V2
#undef L3_ARGS
return 1;}
"""
L3_ONE= {0: (2,512,1),1: (2,512,1)}
L3_HEAVY= {0: (0,512,1),1: (0,512,1)}
L3_CFG= {256: {1: (1,512,2)}}
L3_DEFAULT= {}
L3_DEFAULT_MAX=64
L3_SWEEP=False
L3_SWEEP_VARIANTS= {T: {"lean": {T:L3_ONE},"lb0": {T: {0:L3_ONE[0]}},"lb1": {T: {1:L3_ONE[1]}},
 "heavy": {T:L3_HEAVY}}for T in (1,8,16,32)}
L3_SWEEP_VARIANTS[256]= {"b1v2": {256: {1: (1,512,2)}}}
_L3_EXT= []
_L3_OVR= [None]
_L3_OK= [True]
def _l3_insts():
 return sorted({(m,c)for T,m,c in _l3_cases()})
def _l3_cases():
 cfgs= [L3_CFG, {T:L3_DEFAULT for T in (3,24,40)if T<=L3_DEFAULT_MAX}]
 cfgs+= [o for vs in L3_SWEEP_VARIANTS.values()for o in vs.values()]if L3_SWEEP else []
 return sorted({(T,m,c)for d in cfgs for T,dd in d.items()for m,c in dd.items()})
def _l3_ext():
 if not _L3_EXT:
  import re
  from torch.utils.cpp_extension import load_inline
  cases= []
  for m, (kind,th,R)in _l3_insts():
   cases.append(("L3_B(%d, %d)"% (m,th))if kind==0 else ("L3_L(%d, %d)"% (m,th))if kind==2 else
 ("L3_V2(%d, %d, %d)"% (m,th,R)))
  src=re.sub(r"// L3_INSTANCES_BEGIN.*?// L3_INSTANCES_END","\n  "+" ".join(sorted(set(cases)))+"\n",
 _L3_CU,flags=re.S)
  decl=re.search(r"int64_t l3_boundary\([^)]*\)",src).group(0)+";"
  _L3_EXT.append(load_inline(name="l3_glue_v1",cpp_sources=decl,cuda_sources=src,functions=["l3_boundary"],
 extra_cuda_cflags=["-O3","-std=c++20"]))
 return _L3_EXT[0]
_l3_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   if _l3_insts():
    _l3_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _l3_prebuild_prod()
 th.join()
 if err:
  pass
def _l3_run(c,mode,branch,stream,state,pdl,zero=()):
 rows=stream.shape[0]
 stream=stream.contiguous()
 branch=branch.contiguous()
 out=torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
 new=torch.empty((rows,HIDDEN),dtype=torch.float32,device=stream.device)
 post_w,pre_w,alpha,beta,post_eps,pre_eps=state["lb"][mode]
 kind,th,R=c
 rc=_l3_ext().l3_boundary(branch.data_ptr(),branch.shape[1],stream.data_ptr(),new.data_ptr(),out.data_ptr(),
 post_w.data_ptr(),pre_w.data_ptr(),alpha.data_ptr(),beta.data_ptr(),post_eps,
 pre_eps,rows,mode,th,pdl,torch.cuda.current_stream().cuda_stream,
 *_lzero_args(zero),kind,R)
 assert rc==0, f"l3_boundary rc={rc}"
 return out,new
_l3_lboundary_prod=_lboundary
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 rows=stream.shape[0]
 if _L3_OVR[0]is not None:
  c= (_L3_OVR[0].get(rows)or {}).get(mode)
 else:
  c= (L3_CFG[rows]if rows in L3_CFG else L3_DEFAULT if rows<=L3_DEFAULT_MAX else {}).get(mode)
 if not _L3_OK[0]:
  c=None
 if c is None:
  return _l3_lboundary_prod(mode,branch,stream,state,pdl,threads,zero)
 return _l3_run(c,mode,branch,stream,state,pdl,zero)
def _l3_selftest(state,dev):
 g=torch.Generator(device=dev).manual_seed(31337)
 worst=0
 for T,mode,c in _l3_cases():
  nb=1024 if (mode==1 and T<=8)else HIDDEN
  s=torch.randn((T,HIDDEN),device=dev,generator=g)*3.0
  br= (torch.randn((T,nb),device=dev,generator=g)* (0.05 if mode==0 else 1.0)).bfloat16()
  br[0]*=40.0
  for pdl in (0,7 if mode==0 else 3):
   o0,n0=_l3_lboundary_prod(mode,br,s,state,pdl,512)
   o1,n1=_l3_run(c,mode,br,s,state,pdl)
   torch.cuda.synchronize()
   if not torch.equal(n0,n1):
    return f"T={T} m{mode} {c} pdl {pdl}: new stream differs ({int((n0 != n1).sum())} elements)"
   i0=o0.view(torch.int16).int()
   i1=o1.view(torch.int16).int()
   i0=torch.where(i0<0,-(i0&0x7FFF),i0)
   i1=torch.where(i1<0,-(i1&0x7FFF),i1)
   u=int((i0-i1).abs().max())
   worst=max(worst,u)
   if u>1 or not bool(torch.isfinite(o1.float()).all()):
    return f"T={T} m{mode} {c} pdl {pdl}: output differs by {u} BF16 ulp"
 return worst
_l3_prepare_prod=prepare
def prepare(weights):
 t0=time.time()
 state=_l3_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and (L3_CFG or L3_DEFAULT or L3_SWEEP):
  try:
   r=_l3_selftest(state,weights["qkv_gate"].device)
  except Exception as exc:
   r= f"{type(exc).__name__}: {str(exc)[:200]}"
  _L3_OK[0]=not isinstance(r,str)
  pass
  if L3_SWEEP and _L3_OK[0]:
   try:
    _l3_sweep(state,t0)
   except Exception as exc:
    pass
   _L3_OVR[0]=None
   torch.cuda.synchronize()
   torch.cuda.empty_cache()
   pass
 return state
def _l3_sweep(state,t0):
 pass
 # vjeux's attention (Apache-2.0, va block) is built from rewrite/l1_va_attn.cu (= va_attn.cu + a run-time l1 mode,
L1_SHAPES= {(1,1,True): {"l1":False,"early":1}, (1,8,True): {"l1":False,"early":1},
 (16,1,False): {"l1":False,"early":1}}
L1_SWEEP=False
L1_SWEEP_VARIANTS= {
 (1,1,True): {"e": {"l1":False,"early":1}}, (1,8,True): {"e": {"l1":False,"early":1}},
 (1,8,False): {"e": {"l1":False,"early":1}},
 }
_L1_NCMAX=2
_L1_STREAM_ON=any(v.get("l1",True)for v in L1_SHAPES.values())or (
 L1_SWEEP and any(v.get("l1",True)for vs in L1_SWEEP_VARIANTS.values()for v in vs.values()))
_L1_OVR= [None]
_L1_CTX= [False]
_L1_SEL= [None]
_L1_PEND= [None]
_L1_SARGS= [None]
_L1_ZERO= [None]
def _l1_pick(cfg):
 o=_LOPTS[0]
 if not (_L1_CTX[0]and o["pdl"]):
  return None
 tab=L1_SHAPES if _L1_OVR[0]is None else _L1_OVR[0]
 return tab.get((cfg["batch"],cfg["q_len"],cfg["window"]>0))
class _L1Run:
 def __init__(self,ext):
  self.ext=ext
 def run(self,*a):
  a=list(a)
  qkv,v_scale,out,acc,lsum=a[0],a[7],a[9],a[10],a[11]
  B,L,hq,hkv,flat,nc,cs=a[13],a[14],a[15],a[16],a[21],a[22],a[25]
  sel=_L1_SEL[0]
  o=_LOPTS[0]
  ok= (_L1_STREAM_ON and sel.get("l1",True)and o["o_stream"]and o["boundary"]and B*L<=8 and not flat and cs<=1 and hkv==2 and hq==16 and (B==1 or nc==1)and nc<=_L1_NCMAX
 and qkv.stride(1)==1 and qkv.shape[1]==2304)
  if sel.get("early"):
   a[29]=int(a[29])| (1<<18)
  if ok:
   a[29]=int(a[29])| (1<<17)
   rows=B*nc*L*16
   _L1_PEND[0]=dict(out=out,acc=acc,l=lsum,nc=nc,cs=L*16*64,qkv=qkv,vs=v_scale,
 zero=(acc[:rows*64],lsum[:rows]))
  return self.ext.run(*a)
_l1_va_ext_prod=_va_ext
def _va_ext(extra=()):
 ext=_l1_va_ext_prod(extra)
 return _L1Run(ext)if _L1_SEL[0]is not None else ext
_l1_va_launch_prod=_va_launch
def _va_launch(data,qkv,pdl=False,extra=(),**override):
 sel=_L1_SEL[0]
 sel= {k:v for k,v in (sel or {}).items()if k not in ("l1","early")}
 if sel:
  cfg=data["config"]
  tuned=_VA_TUNED.get((cfg["batch"],cfg["q_len"],bool(cfg["window"]),cfg["num_kv_heads"]//2))or {}
  override=dict(tuned,**override,**sel)
 return _l1_va_launch_prod(data,qkv,pdl,extra,**override)
_l1_va_attn_prod=_va_attn
def _va_attn(qkv,data):
 sel=_l1_pick(data["config"])
 if sel is None:
  return _l1_va_attn_prod(qkv,data)
 if _L1_PEND[0]is not None:
  raise RuntimeError("l1: an earlier l1 attention launch was never consumed")
 _L1_SEL[0]=sel
 try:
  return _l1_va_attn_prod(qkv,data)
 finally:
  _L1_SEL[0]=None
_l1_ldense_prod=_ldense
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 pend=_L1_PEND[0]
 if pend is None or layer!="o":
  return _l1_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
 _L1_PEND[0]=None
 _L1_ZERO[0]=pend["zero"]
 if x is not pend["out"]:
  raise RuntimeError("l1: the o projection's input is not the pending l1 attention output")
 qkv=pend["qkv"]
 _L1_SARGS[0]= (pend["acc"].data_ptr(),pend["l"].data_ptr(),qkv.data_ptr()+1280*qkv.element_size(),
 pend["vs"].data_ptr(),pend["nc"],pend["cs"],qkv.stride(0))
 try:
  out=_l1_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
 finally:
  left=_L1_SARGS[0]
  _L1_SARGS[0]=None
 if left is not None:
  raise RuntimeError("l1: the o projection did not run on the l1 stream kernel")
 return out
_l1_lstream_prod=_lstream
def _lstream(x,wq,n,state,cfg,packed=None,pdl=0):
 if not _L1_STREAM_ON:
  assert _L1_SARGS[0]is None
  return _l1_lstream_prod(x,wq,n,state,cfg,packed,pdl)
 m,k=x.shape
 fmt,d,warps,mb,ws,split,cl=cfg
 a=_L1_SARGS[0]
 _L1_SARGS[0]=None
 if a is not None:
  assert fmt%8!=4 and (fmt%64)//8==0,"l1: the stream kernel's x chunk path only"
  assert (pdl&1)or not (pdl&3),"l1: the workspace is read after griddepcontrol.wait (pdl bit 1)"
 nt=1 if m<=8 else 2 if m<=16 else 4
 assert m<=32 and (n//16)%ws==0
 x=x.contiguous()
 out=torch.empty((m,n),dtype=torch.bfloat16,device=x.device)
 if fmt%8 in (1,3,4):
  ek,ev,slots=packed["exc_key"].data_ptr(),packed["exc_val"].data_ptr(),packed["slots"]
  rb,scale=stream_rb_scale(packed["base"])
 else:
  ek=ev=slots=rb=0
  scale=1.0
 rc=_layer_ext().layer_stream_gemm(
 x.data_ptr(),wq.data_ptr(),ek,ev,slots,out.data_ptr(),state["c12_ws"].data_ptr(),
 state["c12_sem"].data_ptr(),torch.cuda.current_stream().cuda_stream,m,k,n,fmt,nt,1,d,warps,mb,
 ws,split,rb,scale,cl,pdl,*(a or (0,0,0,0,0,0,0)))
 assert rc==0, f"layer_stream_gemm rc={rc} m={m} cfg={cfg}"
 return out
_l1_lboundary_prod=_lboundary
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 z=_L1_ZERO[0]
 if mode==0 and z is not None:
  _L1_ZERO[0]=None
  zero=tuple(zero)+tuple(z)
  assert len(zero)<=3,"l1: boundary 1 zeroes at most three regions"
 return _l1_lboundary_prod(mode,branch,stream,state,pdl,threads,zero)
_L1_STREAM_X=r"""#ifndef L1NC
#define L1NC 2
#endif
}else if(!WG&&l1a!=nullptr){float vs;asm volatile("ld.global.cg.f32 %0, [%1];\n":"=f"(vs):"l"(l1vs):"memory");for(int st=warp*n_stc/WARPS;st<(warp+1)*n_stc/WARPS;st++){for(int i0=0;i0<pieces;i0+=32){const int i=i0+lane,r=i<pieces?i>>4:0,c=i&15;const int k=kc0+st*128+c*8;float4 a0[L1NC],a1[L1NC];float lv[L1NC];
#pragma unroll
for(int cc=0;cc<L1NC;cc++){a0[cc]=a1[cc]=make_float4(0.f,0.f,0.f,0.f);lv[cc]=0.f;if(cc<l1nc){const float*ap=l1a+(cc*l1cs+r*K+k);const float*lp=l1l+(cc*(l1cs>>6)+r*(K>>6)+(k>>6));asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n":"=f"(a0[cc].x),"=f"(a0[cc].y),"=f"(a0[cc].z),"=f"(a0[cc].w):"l"(ap):"memory");asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n":"=f"(a1[cc].x),"=f"(a1[cc].y),"=f"(a1[cc].z),"=f"(a1[cc].w):"l"(ap+4):"memory");asm volatile("ld.global.cg.f32 %0, [%1];\n":"=f"(lv[cc]):"l"(lp):"memory");}}uint32_t gw[4];asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(gw[0]),"=r"(gw[1]),"=r"(gw[2]),"=r"(gw[3]):"l"(l1g+(r*l1ld+k)):"memory");float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};float ls=0.f;
#pragma unroll
for(int cc=0;cc<L1NC;cc++){if(cc<l1nc){y[0]+=a0[cc].x;y[1]+=a0[cc].y;y[2]+=a0[cc].z;y[3]+=a0[cc].w;y[4]+=a1[cc].x;y[5]+=a1[cc].y;y[6]+=a1[cc].z;y[7]+=a1[cc].w;ls+=lv[cc];}}const float inv=ls>0.f?__fdividef(vs,ls):0.f;float ss=0.f;
#pragma unroll
for(int e=0;e<8;e++)y[e]=y[e]*inv;
#pragma unroll
for(int e=0;e<8;e++)ss+=y[e]*y[e];ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);uint32_t ow[4];
#pragma unroll
for(int e=0;e<4;e++){const float2 gt=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[e]));const float s0=__fdividef(1.f,1.f+__expf(-gt.x)),s1=__fdividef(1.f,1.f+__expf(-gt.y));
 __nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);ow[e]=*reinterpret_cast<uint32_t*>(&r2);}if(i<pieces)asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"::"r"(sx+r*pitch+st*256+c*16),"r"(ow[0]),"r"(ow[1]),"r"(ow[2]),"r"(ow[3]):"memory");}if(lane<n_cp)mbar_arrive(bars+st*8);}
  } else if (lane < n_cp) {
    const __nv_bfloat16* xs = x + kc0;
"""
_L1_STREAM_EDITS= [
 ("int slots, int cl, const __grid_constant__ CUtensorMap tmx, int pdl) {",
 "int slots, int cl, const __grid_constant__ CUtensorMap tmx, int pdl,\n"
 "              const float* l1a, const float* l1l, const __nv_bfloat16* l1g, const float* l1vs, int l1nc,\n"
 "              int l1cs, int l1ld) {"),
 ("  } else if (lane < n_cp) {\n    const __nv_bfloat16* xs = x + kc0;\n",_L1_STREAM_X),
 ("int64_t rb, double scale, int64_t cl, int64_t pdl) {",
 "int64_t rb, double scale, int64_t cl, int64_t pdl, int64_t l1a, int64_t l1l, int64_t l1g,\n"
 "                    int64_t l1vs, int64_t l1nc, int64_t l1cs, int64_t l1ld) {"),
 ("static_cast<int>(cl), tmx, static_cast<int>(pdl));",
 "static_cast<int>(cl), tmx, static_cast<int>(pdl), reinterpret_cast<const float*>(l1a), "
 "reinterpret_cast<const float*>(l1l), reinterpret_cast<const __nv_bfloat16*>(l1g), "
 "reinterpret_cast<const float*>(l1vs), static_cast<int>(l1nc), static_cast<int>(l1cs), static_cast<int>(l1ld));"),
 ]
_l1_lstream_source_prod=_lstream_source
def _lstream_source(src):
 src=_l1_lstream_source_prod(src)
 if src is None or not _L1_STREAM_ON:
  return src
 for old,new in _L1_STREAM_EDITS:
  if src.count(old)!=1:
   pass
   return None
  src=src.replace(old,new)
 return src
def _l1_reset():
 pass
_l1_kernel_fn_prod=kernel_fn
def kernel_fn(data,state):
 _L1_CTX[0]=True
 ok=False
 try:
  out=_l1_kernel_fn_prod(data,state)
  ok=_L1_PEND[0]is None and _L1_ZERO[0]is None
  if not ok:
   raise RuntimeError("l1: an l1 attention launch was not paired with its o projection / boundary")
  return out
 finally:
  _L1_CTX[0]=False
  if not ok:
   _l1_reset()
_l1_prepare_prod=prepare
def prepare(weights):
 t0=time.time()
 state=_l1_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda:
  pass
  if L1_SWEEP:
   try:
    _l1_sweep(state,t0)
   except Exception as exc:
    pass
    if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
     raise
   _L1_OVR[0]=None
   torch.cuda.synchronize()
   torch.cuda.empty_cache()
   pass
 return state
def _l1_sweep(state,t0):
 pass
_QGP_CU=r"""// qg (the production m = 1 kernel) issues register loads from 1000+ small CTAs and runs at ~3.2 TB/s of packed bytes;
// PDL bits as qg / the layer's stream kernel: 1 = griddepcontrol.wait before reading x (weights before it); 2 = wait
#include <cuda_bf16.h>
#include <cstdint>
namespace okc_qgp{__device__ __forceinline__ void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
__device__ __forceinline__ void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ uint4 ld_x4(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;}__device__ __forceinline__ float ld_x_bf16(const __nv_bfloat16*p){unsigned short v;asm volatile("ld.global.u16 %0, [%1];\n":"=h"(v):"l"(p):"memory");return __uint_as_float(static_cast<uint32_t>(v)<<16);}__device__ __forceinline__ void mbar_init(uint32_t bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}__device__ __forceinline__ void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}__device__ __forceinline__ void mbar_wait(uint32_t bar,uint32_t parity){uint32_t ok=0;
  do {
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");}while(!ok);}template<int HINT>__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){if constexpr((HINT&1)==1){uint64_t pol;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");
  } else {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}}template<int ROWS,int NTH,int K,int RPS,int HINT,int ST>__global__ void __launch_bounds__(NTH+32,1)qgp_kernel(const uint8_t*__restrict__ L,const uint32_t*__restrict__ Q,const int4*__restrict__ etab,int pmax,const __nv_bfloat16*x, __nv_bfloat16*out,uint32_t rb,float scale,int pdl){constexpr int TPR=K/16,RG=NTH/TPR,NS=ROWS/RPS,WPR=TPR/32>0?TPR/32:1;constexpr int RPG=ROWS/RG;static_assert(K%16==0&&TPR%32==0&&NTH%TPR==0&&ROWS%RPS==0&&ROWS%RG==0,"qgp: shape");constexpr uint32_t LB=RPS*K,QB=RPS*K/2,SB=LB+QB;
  constexpr int NSL = ST < NS ? ST : NS;  // ring slots (NSL == NS: every stage in flight at once)
static_assert(NSL==NS||RG==1,"qgp: the ring needs one row group");extern __shared__ __align__(128)uint8_t smem[];__shared__ __align__(8)uint64_t bars[NSL];__shared__ float red[ROWS][WPR+1];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int r0=blockIdx.x*ROWS;const uint32_t sb=static_cast<uint32_t>(__cvta_generic_to_shared(smem));const uint32_t b0=static_cast<uint32_t>(__cvta_generic_to_shared(bars));
  if (tid == 0) {
#pragma unroll
for(int s=0;s<NSL;s++)mbar_init(b0+8*s,1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
for(int s=0;s<NSL;s++){const size_t row=static_cast<size_t>(r0+s*RPS);mbar_expect_tx(b0+8*s,SB);if constexpr((HINT&2)!=0){bulk_g2s<HINT>(sb+s*SB,L+(static_cast<size_t>(s)*gridDim.x+blockIdx.x)*SB,SB,b0+8*s);
      } else {
bulk_g2s<HINT>(sb+s*SB,L+row*K,LB,b0+8*s);bulk_g2s<HINT>(sb+s*SB+LB,Q+row*(K/8),QB,b0+8*s);}}}if((pdl&4)||!(pdl&11))griddep_trigger();
__syncthreads();
if(warp==NTH/32){const int4*tb=etab+static_cast<size_t>(blockIdx.x)*pmax;const int cnt=__ldg(&tb[0].x);
    if (pdl & 1) griddep_wait();
if constexpr(ROWS>24){for(int r=lane;r<ROWS;r+=32)red[r][WPR]=0.f;
      __syncwarp();
#pragma unroll 1
for(int i0=0;i0<cnt;i0+=32){const int i=1+i0+lane;const int4 e=i<=cnt&&i<pmax?__ldg(&tb[i]):make_int4(-1,0,0,0);if(e.x>=0){const float xv=ld_x_bf16(x+(e.x&0xffff));atomicAdd(&red[e.x>>16][WPR],fmaf(xv,__int_as_float(e.y),-xv*__int_as_float(e.z)));}}
    } else {
float ec[ROWS];
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]=0.f;
#pragma unroll 1
for(int i0=0;i0<cnt;i0+=32){const int i=1+i0+lane;const int4 e=i<=cnt&&i<pmax?__ldg(&tb[i]):make_int4(-1,0,0,0);if(e.x>=0){const float xv=ld_x_bf16(x+(e.x&0xffff));const float c=fmaf(xv,__int_as_float(e.y),-xv*__int_as_float(e.z));
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]+=(e.x>>16)==r?c:0.f;}}
#pragma unroll
for(int r=0;r<ROWS;r++){float v=ec[r];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);if(lane==0)red[r][WPR]=v;}}
    __syncthreads();
    return;
}const int g=tid/TPR,t=tid%TPR,wg=t>>5;
  if (pdl & 1) {
    griddep_wait();
if(!(pdl&4))griddep_trigger();}float xf[16];{const uint4*xp=reinterpret_cast<const uint4*>(x+16*t);const uint4 xa=ld_x4(xp),xb=ld_x4(xp+1);const uint32_t w8[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
#pragma unroll
for(int e=0;e<8;e++){xf[2*e]=__uint_as_float(w8[e]<<16);xf[2*e+1]=__uint_as_float(w8[e]&0xFFFF0000u);}}float acc[RPG];uint4 l4s[RPS];uint2 q2s[RPS];
#pragma unroll
for(int j=0;j<RPG;j++){const int r=RG==1?j:j*RG+g,s=r/RPS,rr=r%RPS,slot=s%NSL;if(NSL==NS){mbar_wait(b0+8*s,0);l4s[0]=*reinterpret_cast<const uint4*>(smem+s*SB+rr*K+16*t);q2s[0]=*reinterpret_cast<const uint2*>(smem+s*SB+LB+rr*(K/2)+8*t);}else if(rr==0){mbar_wait(b0+8*slot,(s/NSL)&1);
#pragma unroll
for(int q=0;q<RPS;q++){l4s[q]=*reinterpret_cast<const uint4*>(smem+slot*SB+q*K+16*t);q2s[q]=*reinterpret_cast<const uint2*>(smem+slot*SB+LB+q*(K/2)+8*t);}if(s+NSL<NS){asm volatile("bar.sync 1, %0;"::"r"(NTH):"memory");
        if (tid == 0) {
const size_t row=static_cast<size_t>(r0+(s+NSL)*RPS);asm volatile("fence.proxy.async.shared::cta;":::"memory");mbar_expect_tx(b0+8*slot,SB);if constexpr((HINT&2)!=0){bulk_g2s<HINT>(sb+slot*SB,L+(static_cast<size_t>(s+NSL)*gridDim.x+blockIdx.x)*SB,SB,b0+8*slot);
          } else {
bulk_g2s<HINT>(sb+slot*SB,L+row*K,LB,b0+8*slot);bulk_g2s<HINT>(sb+slot*SB+LB,Q+row*(K/8),QB,b0+8*slot);}}}}const int qi=NSL==NS?0:rr;const uint32_t l4[4]={l4s[qi].x,l4s[qi].y,l4s[qi].z,l4s[qi].w};const uint32_t q2[2]={q2s[qi].x,q2s[qi].y};float v=0.f;
#pragma unroll
for(int h=0;h<2;h++){const uint32_t q=q2[h];const uint32_t ha=(q&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(q,q,4)&0x87878787u)|rb;const uint32_t p[4]={__byte_perm(l4[2*h],ha,0x5140),__byte_perm(l4[2*h],ha,0x7362),__byte_perm(l4[2*h+1],hb,0x5140),__byte_perm(l4[2*h+1],hb,0x7362)};const float*xg=xf+8*h;
#pragma unroll
for(int i=0;i<4;i++){v=fmaf(__uint_as_float(p[i]<<16),xg[2*i],v);v=fmaf(__uint_as_float(p[i]&0xFFFF0000u),xg[2*i+1],v);}}acc[j]=v;}if((pdl&8)&&!(pdl&4))griddep_trigger();
#pragma unroll
for(int j=0;j<RPG;j++){float v=acc[j];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);if(lane==0)red[j*RG+g][wg]=v;}
  __syncthreads();
if(pdl&2){
    griddep_wait();
if(!(pdl&4))griddep_trigger();}if(tid<ROWS){float v=0.f;
#pragma unroll
for(int w=0;w<WPR;w++)v+=red[tid][w];out[r0+tid]=__float2bfloat16(v*scale+red[tid][WPR]);}}
}  // namespace okc_qgp
int64_t qgp_gemv(int64_t L,int64_t Q,int64_t etab,int64_t pmax,int64_t x,int64_t out,int64_t stream,int64_t K,int64_t N,int64_t rows,int64_t nth,int64_t rps,int64_t hint,int64_t st,int64_t rb,double scale,int64_t pdl){if(N%rows)return 2;cudaLaunchConfig_t lc={};lc.gridDim=dim3(static_cast<unsigned>(N/rows));lc.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;
  lc.attrs = attr;
lc.numAttrs=(pdl&3)?1:0;
#define OKC_QGP(R, T, KK, RP, H, S)                                                                                   \
 if(rows==R&&nth==T&&K==KK&&rps==RP&&hint==H&&st==S){ \
 auto kern=okc_qgp::qgp_kernel<R,T,KK,RP,H,S>; \
 const int smem=((S)<(R)/(RP)?(S)*(RP):(R))*(KK+KK/2); \
 static bool attr_set=false; \
 if(!attr_set){ \
 const cudaError_t ae=cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); \
 if(ae!=cudaSuccess)return 1000+static_cast<int64_t>(ae); \
 attr_set=true; \
 } \
 lc.blockDim=dim3(T+32); \
 lc.dynamicSmemBytes=smem; \
 const cudaError_t ce=cudaLaunchKernelEx(&lc,kern,reinterpret_cast<const uint8_t*>(L), \
 reinterpret_cast<const uint32_t*>(Q),reinterpret_cast<const int4*>(etab),static_cast<int>(pmax), \
 reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<__nv_bfloat16*>(out),static_cast<uint32_t>(rb), \
static_cast<float>(scale),static_cast<int>(pdl)); \
 return ce==cudaSuccess?0:1000+static_cast<int64_t>(ce); \
 }
  // OKC_QGP_CASES_BEGIN (rows, nth, K, rps, hint, ring stages)
  OKC_QGP(18, 512, 8192, 2, 0, 99)
  // OKC_QGP_CASES_END
#undef OKC_QGP
return 1;}
"""
QGP_CFG= {"unpooler": (4,512,2,0,99)}
QGP_N= {"qkv_gate":2304,"unpooler":UNPOOL_SLICE,"o":HIDDEN,"pooler":D_EXPERT}
_QGP_EXT= []
_QGP_K= {"unpooler":D_EXPERT,"o":1024}
def _qgp_ext():
 if not _QGP_EXT:
  import hashlib
  import re
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  need=sorted({(r,t,_QGP_K.get(l,HIDDEN),p,h,s)for l, (r,t,p,h,s)in QGP_CFG.items()})
  body="\n".join("  OKC_QGP(%d, %d, %d, %d, %d, %d)"%c for c in need)
  src=re.sub(r"  // OKC_QGP_CASES_BEGIN.*?  // OKC_QGP_CASES_END",
 "  // OKC_QGP_CASES_BEGIN\n"+body+"\n  // OKC_QGP_CASES_END",_QGP_CU,flags=re.S)
  decl=re.search(r"int64_t qgp_gemv\([^)]*\)",src).group(0)+";"
  _QGP_EXT.append(load_inline(name="okc_qgp_v1_"+hashlib.sha256(src.encode()).hexdigest()[:12],
 cpp_sources=decl,cuda_sources=src,functions=["qgp_gemv"],
 extra_cuda_cflags=["-O3","-std=c++20"]))
 return _QGP_EXT[0]
def _qgp_run(x,n,state,layer,pdl=0):
 rows,nth,rps,hint,st=QGP_CFG[layer]
 p=state["qgp_"+layer]
 x=x.contiguous()
 out=torch.empty((1,n),dtype=torch.bfloat16,device=x.device)
 rc=_qgp_ext().qgp_gemv(p["L"].data_ptr(),p["Q"].data_ptr(),p["tab"].data_ptr(),p["pmax"],x.data_ptr(),
 out.data_ptr(),torch.cuda.current_stream().cuda_stream,x.shape[1],n,rows,nth,rps,
 hint,st,p["rb"],p["scale"],pdl)
 assert rc==0, f"qgp_gemv rc={rc} layer={layer}"
 return out
def _qgp_pack(w,cfg):
 rows,nth,rps,hint,st=cfg
 p=qg_pack(w,rows)
 if hint&2:
  n,k=w.shape
  g,ns=n//rows,rows//rps
  lr=p["L"].view(g,ns,rps*k)
  qb=p["Q"].contiguous().view(torch.uint8).view(g,ns,rps*k//2)
  p["L"]=torch.cat([lr,qb],dim=2).permute(1,0,2).contiguous()
  p["Q"]=p["L"]
 return p
def _qgp_prepare(state):
 for layer in QGP_CFG:
  state.pop("qgp_ok_"+layer,None)
  n=QGP_N[layer]
  w=state[layer][:n]
  state["qgp_"+layer]=_qgp_pack(w,QGP_CFG[layer])
  g=torch.Generator(device=w.device).manual_seed(4242)
  worst=0.0
  for trial in range(4):
   x=torch.randn((1,w.shape[1]),generator=g,device=w.device)
   if trial==1:
    x=x* (torch.rand((1,w.shape[1]),generator=g,device=w.device)<0.01)*30+x*0.01
   if trial==2:
    x=torch.zeros_like(x)
    tab=state["qgp_"+layer]["tab"]
    cols= (tab[:,1:,0]&0xFFFF)[tab[:,1:,1]!=0].long()
    if cols.numel():
     x[0,cols]=1.0+torch.rand((cols.numel(),),generator=g,device=w.device)
    else:
     x[0,0]=1.0
   xb=x.to(torch.bfloat16)
   for pdl in (0,5):
    out=_qgp_run(xb,n,state,layer,pdl).float()
    ref=xb.float()@w.float().T
    err=float((out-ref).norm()/ref.norm().clamp_min(1e-30))
    worst=max(worst,err)
  torch.cuda.synchronize()
  ok=worst<4e-3
  if ok:
   state["qgp_ok_"+layer]=True
  pass
_qgp_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   if QGP_CFG:
    _qgp_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _qgp_prebuild_prod()
 th.join()
 if err:
  pass
_qgp_prepare_prod=prepare
def prepare(weights):
 state=_qgp_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and QGP_CFG:
  try:
   _qgp_prepare(state)
  except Exception as exc:
   pass
   for layer in QGP_CFG:
    state.pop("qgp_ok_"+layer,None)
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
 return state
_qgp_ldense_prod=_ldense
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 if x.shape[0]==1 and stream and state.get("qgp_ok_"+layer)and (n or state[layer].shape[0])==QGP_N[layer] \
 and (layer!="o" or _L1_PEND[0]is None):
  return _qgp_run(x,QGP_N[layer],state,layer,pdl)
 return _qgp_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
X1_NCW,X1_CPS=16,32
def _x1_pos():
 pos= {}
 for R in range(4):
  for up in range(2):
   for b,o in {0:6,1:7,2:8,3:15}.items():
    o+=16*up
    d= (0,22,19, (30,25,25,20)[b])[R]
    pos[(R,up,b)]= (o+d)%32
 assert sorted(pos.values())==list(range(32))
 return pos
_X1_POS=_x1_pos()
def _x1_words(nib):
 w=torch.zeros(nib.shape[:-2],dtype=torch.int64,device=nib.device)
 for R, (h,v0)in enumerate(((0,0), (1,0), (0,2), (1,2))):
  for up in range(2):
   code=nib[...,h,v0+up]
   for b in range(4):
    w|= ((code>>b)&1)<<_X1_POS[(R,up,b)]
 return torch.where(w>=2**31,w-2**32,w).to(torch.int32)
def _x1_nibbles(packed):
 p=packed.to(torch.int64)
 return torch.stack((p&0xF,p>>4),-1).reshape(packed.shape[0],-1)
def _x1_s5_words(SA,b0):
 g,ns,ncw=SA.shape[:3]
 P=SA.view(g,2,4,ncw,32,2,2).permute(0,1,3,4,2,5,6).reshape(g,2,ncw,32,8,2)
 base=P.amin((-1,-2))
 ok=bool(((P.amax((-1,-2))-base)<=31).all())and bool(((base-b0)<=31).all())and bool((base>=b0).all())
 off= (P-base[...,None,None]).clamp(0,31)
 bo= (base-b0).clamp(0,31)
 slots=torch.cat([off,torch.stack([bo,bo],-1)[...,None,:]],-2)
 w=torch.zeros((g,2,ncw,32,3),dtype=torch.int64,device=SA.device)
 for k in range(3):
  for sl in range(3):
   w[...,k]|= (slots[...,3*k+sl,0]<< (5*sl))| (slots[...,3*k+sl,1]<< (16+5*sl))
 return w.to(torch.int32).permute(0,1,2,4,3).contiguous(),ok
def x1_pack_expert(w13,s13,w2,s2,ncw=X1_NCW,cps=X1_CPS,s5b0=None):
 cpw=cps//ncw
 nsa,nsb=256//cps,128//cps
 dev=w13.device
 n13=_x1_nibbles(w13)
 sc13=s13.contiguous().view(torch.uint8).to(torch.int64)
 n2=_x1_nibbles(w2)
 sc2=s2.contiguous().view(torch.uint8).to(torch.int64)
 gi=torch.arange(128,device=dev)
 r32=torch.arange(32,device=dev)
 rows=torch.cat([(32*gi[:,None]+r32[None,:]),4096+32*gi[:,None]+r32[None,:]],1)
 A=n13[rows.reshape(-1)].view(128,4,2,8,64,4,4,4)
 A=A.permute(0,1,4,3,5,6,2,7)
 WA=_x1_words(A)
 SA=sc13[rows.reshape(-1)].view(128,4,2,8,64,4)
 SA=SA.permute(0,1,4,3,5,2)
 assert cps==32 and nsa==8
 WA=WA.reshape(128,4,2,ncw,cpw,32,4).reshape(128,nsa,ncw,cpw,32,4)
 SA=SA.reshape(128,4,2,ncw,cpw,32,2).permute(0,1,2,3,5,4,6)
 SA=SA.reshape(128,nsa,ncw,32,cpw,2)
 stA_codes=WA.contiguous().view(torch.uint8).view(128,nsa,cps*512)
 stA_sc=SA.to(torch.uint8).contiguous().view(128,nsa,ncw*64*cpw)
 B=n2.view(128,2,2,8,128,4,2,4)
 B=B.permute(4,0,3,5,1,6,2,7)
 WB=_x1_words(B)
 WB=WB.reshape(128,nsb,ncw,cpw,32,4)
 SB=sc2.view(128,2,2,8,128,2)
 SB=SB.permute(4,0,3,5,1,2)
 SB=SB.reshape(128,nsb,ncw,cpw,8,2,4).permute(0,1,2,4,5,3,6)
 stB_codes=WB.contiguous().view(torch.uint8).view(128,nsb,cps*512)
 stB_sc=SB.to(torch.uint8).contiguous().view(128,nsb,ncw*64*cpw)
 stB=torch.cat([stB_codes,stB_sc],2)
 if s5b0 is not None:
  wds,ok=_x1_s5_words(SA,s5b0)
  if not ok:
   return None
  wb=wds.contiguous().view(torch.uint8).view(128,2,-1)
  parts= []
  for st in range(nsa):
   parts.append(stA_codes[:,st])
   if st%4==0:
    parts.append(wb[:,st//4])
  return torch.cat(parts+ [stB.reshape(128,-1)],1).contiguous().view(-1)
 stA=torch.cat([stA_codes,stA_sc],2)
 return torch.cat([stA,stB],1).contiguous().view(-1)
def x1_prepare(weights,n_local=32,ncw=X1_NCW,cps=X1_CPS,s5a=False):
 pass
def x1_ext(ntok,extra=()):
 pass
def x1_run(xn,ids,tw,ls,st,ext=None,pdl=0,out=None,nw=None,eps=0.0):
 pass
X1_TOKENS= (1,)
X1_EXTRA= {1: ("-DX1_EARLY=1",),8: ("-DX1_EARLY=1",)}
X2_NORM=True
_X1_ST= []
_X1_PRE= []
_x1_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   for T in X1_TOKENS:
    x1_ext(T,X1_EXTRA[T]+tuple(_X1_PRE))
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _x1_prebuild_prod()
 th.join()
 if err:
  pass
_x1_prepare_prod=prepare
def prepare(weights):
 if weights["w13"].is_cuda and X1_TOKENS and not _X1_ST:
  b0=int(weights["w13_sf"][:32].contiguous().view(torch.uint8).min())
  _X1_PRE[:]= ["-DX1_S5A=1", f"-DX1_S5B0={b0}"]
 state=_x1_prepare_prod(weights)
 if weights["w13"].is_cuda and X1_TOKENS and not _X1_ST:
  t=time.time()
  try:
   st=x1_prepare({k:weights[k]for k in ("w13","w13_sf","w13_gs","w2","w2_sf","w2_gs",
 "post_expert_norm")},s5a=True)
   if st is not None:
    for T in X1_TOKENS:
     x1_ext(T,X1_EXTRA[T]+st["defs"])
   if st is not None:
    _X1_ST.append(st)
   torch.cuda.synchronize()
   if _X1_ST and X2_NORM and 1 in X1_TOKENS:
    _x2_normcheck(state)
   pass
  except Exception as exc:
   _X1_ST.clear()
   pass
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
 return state
_X2_NORM_OK= []
def _x2_normcheck(state):
 pass
_x1_vj_run_prod=vj_run
def vj_run(xn,ids,tw,ls,vst):
 M=xn.shape[0]
 if _X1_ST and M in X1_TOKENS:
  ids=ids.to(torch.int32).contiguous()
  return x1_run(xn.contiguous(),ids,tw.to(torch.float32).contiguous(),ls,_X1_ST[0],
 ext=x1_ext(M,X1_EXTRA[M]+_X1_ST[0]["defs"]),pdl=1)
 return _x1_vj_run_prod(xn,ids,tw,ls,vst)
_x2_lmoe_prod=_lmoe
def _lmoe(x,topk_ids,topk_weights,state,local_start=None,pre_norm=None,nws_pdl=False,aligned=None,
 early=True,prenorm_pdl=1,ef=False,nws2=0):
 if (_X2_NORM_OK and _X1_ST and x.shape[0]==1 and 1 in X1_TOKENS and pre_norm is not None and prenorm_pdl==1
 and pre_norm[0].dtype==torch.float32):
  return x1_run(x.contiguous(),topk_ids.to(torch.int32).contiguous(),topk_weights.to(torch.float32).contiguous(),
 _vj_ls(local_start,x.device),_X1_ST[0],ext=x1_ext(1,X1_EXTRA[1]+_X1_ST[0]["defs"]),pdl=1,
 nw=pre_norm[0],eps=pre_norm[1])
 return _x2_lmoe_prod(x,topk_ids,topk_weights,state,local_start,pre_norm,nws_pdl,aligned,early,prenorm_pdl,
 ef,nws2)
_SLI_CU=r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace sli{typedef __nv_bfloat16 bf;constexpr int LD=2304,ROWB=128,CL=16,CK=128,NKW=4;struct P{const bf*qkv;const int* seq_lens;const int64_t*loc;uint8_t*kc;uint8_t*vc;const int*pt;const float*ksc;const float*vsc;const float*ifr;bf*out;int width;int spec;float s2;int fl;};__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(y):"f"(x));return y;}__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(s));return d;}__device__ __forceinline__ uint32_t cvt2(uint32_t x){uint32_t d;asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}":"=r"(d):"r"(x));return d;}__device__ __forceinline__ uint32_t cvt2h(uint32_t x){uint32_t d;asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}":"=r"(d):"r"(x));return d;}__device__ __forceinline__ uint32_t pk2(float lo,float hi){__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}__device__ __forceinline__ uint32_t e4x4(float x0,float x1,float x2,float x3){uint16_t lo,hi;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;":"=h"(lo):"f"(x0),"f"(x1));asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;":"=h"(hi):"f"(x2),"f"(x3));return(uint32_t)lo|((uint32_t)hi<<16);}__device__ __forceinline__ void dec4(uint32_t w,float*f){const uint32_t a=cvt2(w),b=cvt2h(w);const float2 fa=__half22float2(*reinterpret_cast<const __half2*>(&a)),fb=__half22float2(*reinterpret_cast<const __half2*>(&b));f[0]=fa.x;f[1]=fa.y;f[2]=fb.x;f[3]=fb.y;}__device__ __forceinline__ void mma_f16(float*c,uint32_t a0,uint32_t a2,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(0u),"r"(a2),"r"(0u),"r"(b0),"r"(b1));}__device__ __forceinline__ void mma_fp8(float*c,uint32_t a0,uint32_t a2,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(0u),"r"(a2),"r"(0u),"r"(b0),"r"(b1));}__device__ __forceinline__ int ldi(const int*p){int v;asm volatile("ld.global.nc.b32 %0, [%1];":"=r"(v):"l"(p));return v;}__device__ __forceinline__ float ldf(const float*p){float v;asm volatile("ld.global.nc.f32 %0, [%1];":"=f"(v):"l"(p));return v;}__device__ __forceinline__ uint4 ld16(const void*p){uint4 v;asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;}__device__ __forceinline__ uint4 ldk(const void*p){uint4 v;asm volatile("ld.global.nc.L2::128B.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}__device__ __forceinline__ uint2 ldv(const void*p){uint2 v;asm volatile("ld.global.nc.L2::128B.v2.b32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(p));return v;}__device__ __forceinline__ void stg16(void*p,uint4 v){asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}__device__ __forceinline__ uint32_t mapa(uint32_t a,uint32_t r){uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(a),"r"(r));return d;}__device__ __forceinline__ void pdl_wait(int fl){if(fl&1)asm volatile("griddepcontrol.wait;":::"memory");}__device__ __forceinline__ void pdl_go(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}__device__ __forceinline__ void rope_cs(float ang,float&c,float&s){const float kq=rintf(ang*0.15915493667125702f);float r=fmaf(-kq,6.25f,ang);r=fmaf(-kq,0.03318530693650246f,r);r=fmaf(-kq,2.430837753308879e-10f,r);__sincosf(r,&s,&c);}__device__ __forceinline__ void unbf(uint4 wa,uint4 wb,float*x){const __nv_bfloat162*ha=reinterpret_cast<const __nv_bfloat162*>(&wa);const __nv_bfloat162*hb=reinterpret_cast<const __nv_bfloat162*>(&wb);
#pragma unroll
for(int e=0;e<4;++e){const float2 fa=__bfloat1622float2(ha[e]),fb=__bfloat1622float2(hb[e]);x[2*e]=fa.x;x[2*e+1]=fa.y;x[8+2*e]=fb.x;x[9+2*e]=fb.y;}}__device__ __forceinline__ void norm_rope16(uint4 wa,uint4 wb,float*x,const float*cs,const float*sn){unbf(wa,wb,x);float ss=0.f;
#pragma unroll
for(int e=0;e<16;++e)ss=fmaf(x[e],x[e],ss);ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e){const float a0=x[2*e]*r,a1=x[2*e+1]*r;x[2*e]=a0*cs[e]-a1*sn[e];x[2*e+1]=a0*sn[e]+a1*cs[e];}}__device__ __forceinline__ void rope8(const P&p,int q4,int seq,float*cs,float*sn){const float4 f0=*reinterpret_cast<const float4*>(p.ifr+8*q4),f1=*reinterpret_cast<const float4*>(p.ifr+8*q4+4);const float f[8]={f0.x,f0.y,f0.z,f0.w,f1.x,f1.y,f1.z,f1.w};
#pragma unroll
for(int e=0;e<8;++e)rope_cs((float)seq*f[e],cs[e],sn[e]);}struct __align__(16)Smem{float red[NKW+1][8][64];float redl[NKW+1][8];float fin[CL][64];float finl[CL];unsigned long long bar;};__global__ void __launch_bounds__((NKW+1)*32,1)dec1(const P p){__shared__ Smem S;const int c=blockIdx.x,h=blockIdx.y,b=blockIdx.z;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,q4=lane&3;const int fl=p.fl;if(fl&2)pdl_go();const uint32_t bar=su32(&S.bar);
  if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");if(c<8)asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(CL*260):"memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");const bf*qrow=p.qkv+(size_t)b*LD;int seq=p.spec?p.width-1:ldi(p.seq_lens +b);const int seq_real=p.spec?ldi(p.seq_lens +b):seq;const int*ptb=p.pt+(size_t)b*p.width;const bool fin=warp==0&&c<8;if(warp<NKW){int iK[4],iV[2][4],sb=0;for(int it=0;it<2;++it){sb=seq-2047+c*CK+warp*32;
#pragma unroll
for(int nt=0;nt<4;++nt)iK[nt]=ldi(ptb+max(sb+8*nt+g,0));
#pragma unroll
for(int ks=0;ks<2;++ks)
#pragma unroll
for(int u=0;u<4;++u)iV[ks][u]=ldi(ptb+max(sb+16*ks+2*q4+(u&1)+(u>>1)*8,0));if(seq_real==seq)break;seq=seq_real;}const float ksc=ldf(p.ksc),vscl=ldf(p.vsc);const uint8_t*kb=p.kc+h*64+16*q4;const uint8_t*vb=p.vc+h*64+8*g;uint4 kr[4];uint2 vr[2][4];if(!(fl&4))pdl_wait(fl);
#pragma unroll
for(int nt=0;nt<4;++nt)kr[nt]=ldk(kb+(size_t)(uint32_t)iK[nt]*ROWB);
#pragma unroll
for(int ks=0;ks<2;++ks)
#pragma unroll
for(int u=0;u<4;++u)vr[ks][u]=ldv(vb+(size_t)(uint32_t)iV[ks][u]*ROWB);if(fl&4)pdl_wait(fl);const uint4 qa=ld16(qrow+(8*h+g)*64+16*q4),qb=ld16(qrow+(8*h+g)*64+16*q4+8);uint32_t gate2=0;if(fin){uint32_t v;asm volatile("ld.global.b32 %0, [%1];":"=r"(v):"l"(qrow+1280+(8*h+c)*64+2*lane):"memory");gate2=v;}float x[16],cs[8],sn[8];rope8(p,q4,seq,cs,sn);norm_rope16(qa,qb,x,cs,sn);const uint32_t qf0=e4x4(x[0],x[1],x[2],x[3]),qf1=e4x4(x[4],x[5],x[6],x[7]);const uint32_t qf2=e4x4(x[8],x[9],x[10],x[11]),qf3=e4x4(x[12],x[13],x[14],x[15]);const float sc=p.s2*ksc;float s[4][4];
#pragma unroll
for(int nt=0;nt<4;++nt){s[nt][0]=s[nt][1]=s[nt][2]=s[nt][3]=0.f;mma_fp8(s[nt],qf0,qf1,kr[nt].x,kr[nt].y);mma_fp8(s[nt],qf2,qf3,kr[nt].z,kr[nt].w);}float mx=-INFINITY;
#pragma unroll
for(int nt=0;nt<4;++nt)
#pragma unroll
for(int e=0;e<2;++e){const int pos=sb+8*nt+2*q4+e;s[nt][e]=(pos>=0&&pos<seq)?s[nt][e]*sc:-INFINITY;mx=fmaxf(mx,s[nt][e]);}mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,1));mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,2));const float m_w=mx==-INFINITY?0.f:mx;uint32_t pa[2][2];
#pragma unroll
for(int ks=0;ks<2;++ks){pa[ks][0]=pk2(ex2(s[2*ks][0]-m_w),ex2(s[2*ks][1]-m_w));pa[ks][1]=pk2(ex2(s[2*ks+1][0]-m_w),ex2(s[2*ks+1][1]-m_w));}float acc[9][4];
#pragma unroll
for(int j=0;j<9;++j)acc[j][0]=acc[j][1]=acc[j][2]=acc[j][3]=0.f;
#pragma unroll
for(int ks=0;ks<2;++ks){uint32_t b0[8],b1[8],t;const uint2*v=vr[ks];
#pragma unroll
for(int hf=0;hf<2;++hf){uint32_t*bb=hf?b1:b0;const uint2 va=v[2*hf],vb2=v[2*hf+1];t=prmt(va.x,vb2.x,0x5140);bb[0]=cvt2(t);bb[1]=cvt2h(t);t=prmt(va.x,vb2.x,0x7362);bb[2]=cvt2(t);bb[3]=cvt2h(t);t=prmt(va.y,vb2.y,0x5140);bb[4]=cvt2(t);bb[5]=cvt2h(t);t=prmt(va.y,vb2.y,0x7362);bb[6]=cvt2(t);bb[7]=cvt2h(t);}
#pragma unroll
for(int j=0;j<8;++j)mma_f16(acc[j],pa[ks][0],pa[ks][1],b0[j],b1[j]);mma_f16(acc[8],pa[ks][0],pa[ks][1],0x3C003C00u,0x3C003C00u);}if(!(fl&2))pdl_go();const float f=ex2(m_w);float*rr=&S.red[warp][g][16*q4];
#pragma unroll
for(int e=0;e<4;++e)*reinterpret_cast<float4*>(rr+4*e)=make_float4(acc[4*(e&1)][e>>1]*f,acc[4*(e&1)+1][e>>1]*f,acc[4*(e&1)+2][e>>1]*f,acc[4*(e&1)+3][e>>1]*f);if(q4==0)S.redl[warp][g]=acc[8][0]*f;
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every finalizer's mbarrier is initialized
{const int hd=tid>>4,d4=(tid&15)*4;float4 v=*reinterpret_cast<const float4*>(&S.red[0][hd][d4]);
#pragma unroll
for(int w=1;w<=NKW;++w){const float4 u=*reinterpret_cast<const float4*>(&S.red[w][hd][d4]);v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"::"r"(mapa(su32(&S.fin[c][d4]),hd)),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(mapa(bar,hd)):"memory");}if(fin){for(int spin=0;spin<(1<<22);++spin){uint32_t ok;asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n""selp.u32 %0, 1, 0, q;\n}\n":"=r"(ok):"r"(bar):"memory");if(ok)break;}float o0=0.f,o1=0.f,l=0.f,o0b=0.f,o1b=0.f,lb=0.f;
#pragma unroll
for(int s2=0;s2<CL;s2+=2){const float2 u=*reinterpret_cast<const float2*>(&S.fin[s2][2*lane]);const float2 w=*reinterpret_cast<const float2*>(&S.fin[s2+1][2*lane]);o0+=u.x;o1+=u.y;o0b+=w.x;o1b+=w.y;l+=S.finl[s2];lb+=S.finl[s2+1];}const float inv=__fdividef(vscl,l+lb);o0=(o0+o0b)*inv;o1=(o1+o1b)*inv;float ss=o0*o0+o1*o1;
#pragma unroll
for(int o=1;o<32;o<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);const float rs=rsqrtf(ss*(1.f/64.f)+1e-5f);const float2 gf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate2));*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)b*1024+(8*h+c)*64+2*lane)=__floats2bfloat162_rn(o0*rs*__fdividef(1.f,1.f+__expf(-gf.x)),o1*rs*__fdividef(1.f,1.f+__expf(-gf.y)));}
  } else {
float*rr=&S.red[NKW][g][16*q4];if(c==CL-1){const float ksc=ldf(p.ksc),vsc=ldf(p.vsc);const long long loc=p.loc[b];float cs[8],sn[8],x[16],kx[16],vx[16];rope8(p,q4,seq_real,cs,sn);pdl_wait(fl);const uint4 qa=ld16(qrow+(8*h+g)*64+16*q4),qb=ld16(qrow+(8*h+g)*64+16*q4+8);const uint4 ka=ld16(qrow+1024+h*64+16*q4),kb2=ld16(qrow+1024+h*64+16*q4+8);const uint4 va=ld16(qrow+1152+h*64+16*q4),vb2=ld16(qrow+1152+h*64+16*q4+8);norm_rope16(ka,kb2,kx,cs,sn);unbf(va,vb2,vx);const float ik=1.f/ksc,iv=1.f/vsc;uint32_t kq[4],vq[4];
#pragma unroll
for(int e=0;e<4;++e){kq[e]=e4x4(kx[4*e]*ik,kx[4*e+1]*ik,kx[4*e+2]*ik,kx[4*e+3]*ik);vq[e]=e4x4(vx[4*e]*iv,vx[4*e+1]*iv,vx[4*e+2]*iv,vx[4*e+3]*iv);}if(g==0){stg16(p.kc+(size_t)loc*ROWB+h*64+16*q4,make_uint4(kq[0],kq[1],kq[2],kq[3]));stg16(p.vc+(size_t)loc*ROWB+h*64+16*q4,make_uint4(vq[0],vq[1],vq[2],vq[3]));}norm_rope16(qa,qb,x,cs,sn);float d=0.f;
#pragma unroll
for(int e=0;e<4;++e){float a4[4],k4[4];dec4(e4x4(x[4*e],x[4*e+1],x[4*e+2],x[4*e+3]),a4);dec4(kq[e],k4);d=fmaf(a4[0],k4[0],fmaf(a4[1],k4[1],fmaf(a4[2],k4[2],fmaf(a4[3],k4[3],d))));}d+=__shfl_xor_sync(0xffffffffu,d,1);d+=__shfl_xor_sync(0xffffffffu,d,2);const float f=ex2(d*p.s2*ksc);float v4[16];
#pragma unroll
for(int e=0;e<4;++e)dec4(vq[e],v4+4*e);
#pragma unroll
for(int e=0;e<4;++e)*reinterpret_cast<float4*>(rr+4*e)=make_float4(v4[4*e]*f,v4[4*e+1]*f,v4[4*e+2]*f,v4[4*e+3]*f);if(q4==0)S.redl[NKW][g]=f;
    } else {
#pragma unroll
for(int e=0;e<4;++e)*reinterpret_cast<float4*>(rr+4*e)=make_float4(0.f,0.f,0.f,0.f);if(q4==0)S.redl[NKW][g]=0.f;}
    __syncthreads();
asm volatile("barrier.cluster.wait.aligned;":::"memory");if(lane<8){float l=0.f;
#pragma unroll
for(int w=0;w<=NKW;++w)l+=S.redl[w][lane];asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"::"r"(mapa(su32(&S.finl[c]),lane)),"r"(__float_as_uint(l)),"r"(mapa(bar,lane)):"memory");}}}
}  // namespace sli
void sli_run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
             torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq,torch::Tensor out,double scale_log2,int64_t fl){static bool init=false;if(!init){cudaFuncSetAttribute(sli::dec1,cudaFuncAttributeNonPortableClusterSizeAllowed,1);init=true;}const int B=(int)seq_lens.size(0);sli::P p{reinterpret_cast<const sli::bf*>(qkv.data_ptr()), seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(),reinterpret_cast<uint8_t*>(k_cache.data_ptr()),reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
 page_table.data_ptr<int>(),k_scale.data_ptr<float>(),v_scale.data_ptr<float>(),inv_freq.data_ptr<float>(),reinterpret_cast<sli::bf*>(out.data_ptr()),(int)page_table.size(1),B==1,(float)scale_log2,(int)fl};cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(sli::CL,2,(unsigned)B);cfg.blockDim=dim3((sli::NKW+1)*32);cfg.stream=at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=sli::CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=(fl&1)?2:1;const cudaError_t e=cudaLaunchKernelEx(&cfg,sli::dec1,p);TORCH_CHECK(e==cudaSuccess,"sli launch: ",cudaGetErrorString(e));}
"""
_SLI_CPP= ("void sli_run(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
 "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t);")
SLI_ROUTE= {(1,1,True):6}
SLI_TOL= (0.15,0.03)
_SLI_EXT= []
_SLI_OK= [False]
def _sli_ext():
 pass
def _sli_launch(data,qkv,fl):
 pass
def _sli_fl(qkv,data):
 cfg=data["config"]
 fl=SLI_ROUTE.get(_va_shape(cfg))
 if (fl is None or not _SLI_OK[0]or cfg["window"]!=2048 or not cfg["rope_theta"]or cfg["num_kv_heads"]!=2
 or cfg["num_q_heads"]!=16 or qkv.shape[1]!=2304 or data["cache_loc"].dtype!=torch.int64):
  return None
 return (fl|1)if (VA_PDL and _LOPTS[0]["pdl"])else 0
_sli_va_attn_prod=_va_attn
def _va_attn(qkv,data):
 qkv=qkv.contiguous()
 fl=_sli_fl(qkv,data)
 return _sli_va_attn_prod(qkv,data)if fl is None else _sli_launch(data,qkv,fl)
def _sli_rel(a,b):
 a,b=a.float(),b.float()
 return float((b-a).norm()/a.norm().clamp_min(1e-30))if torch.isfinite(b).all()else float("inf")
def _sli_selftest(weights):
 dev=weights["qkv_gate"].device
 ok=True
 for (b,l,s),fl in sorted(SLI_ROUTE.items()):
  for seed,ctx in ((71,80000), (72,3000)):
   d=_lgen(b,l,"sliding" if s else "full",dev,seed,ctx=ctx)
   qkv= (d["attn_input"]@weights["qkv_gate"].to(torch.bfloat16).T).contiguous()
   r= []
   for name in ("va","sli"):
    e=dict(d,k_cache=d["k_cache"].clone(),v_cache=d["v_cache"].clone())
    o=_va_launch(e,qkv,pdl=False)if name=="va" else [_sli_launch(e,qkv,f)for f in (fl|1,fl)][-1]
    r.append((o,e["k_cache"].view(torch.uint8).view(-1,128),e["v_cache"].view(torch.uint8).view(-1,128)))
   (oa,ka,va), (ob,kb,vb)=r
   loc=d["cache_loc"]
   other= ((ka!=kb).any(1)| (va!=vb).any(1)).index_fill_(0,loc,False)
   f8=lambda t:t[loc].view(torch.float8_e4m3fn).float()
   errs= (_sli_rel(oa,ob),_sli_rel(f8(ka),f8(kb)),_sli_rel(f8(va),f8(vb)))
   ok&=errs[0]<=SLI_TOL[0]and max(errs[1:])<=SLI_TOL[1]and not bool(other.any())
   pass
 return ok
_sli_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   _sli_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _sli_prebuild_prod()
 th.join()
 if err:
  pass
_sli_prepare_prod=prepare
def prepare(weights):
 state=_sli_prepare_prod(weights)
 if SLI_ROUTE and weights["qkv_gate"].is_cuda and _VA_OK[0]:
  t=time.time()
  try:
   _SLI_OK[0]=bool(_sli_selftest(weights))
  except Exception as exc:
   _SLI_OK[0]=False
   pass
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
  torch.cuda.synchronize()
  pass
 return state
_SHARED_SLI2_CU = r"""#pragma unroll
for(int e=0;e<32;++e)ot[e]=fmaf(on[e],gA,ot[e]);lt=fmaf(on[32],gA,lt);}{const int R=8*warp+g;const float il=lt>0.f?1.f/lt:0.f;uint32_t w[8];
#pragma unroll
for(int j=0;j<8;++j)w[j]=pk2(ot[4*j]*il,ot[4*j+1]*il);asm volatile("barrier.cluster.wait.aligned;":::"memory");const uint32_t dr=R/RPR;const uint32_t ra=mapa(su32(S.recv+c*BS+(R%RPR)*128+q4*32),dr),rbar=mapa(bar,dr);asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"::"r"(ra),"r"(w[0]),"r"(w[1]),"r"(w[2]),"r"(w[3]),"r"(rbar):"memory");asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"::"r"(ra+16),"r"(w[4]),"r"(w[5]),"r"(w[6]),"r"(w[7]),"r"(rbar):"memory");if(q4==0)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"::"r"(mapa(su32(S.recv+c*BS+RPR*128+4*(R%RPR)),dr)),"r"(__float_as_uint(lt)),"r"(rbar):"memory");}for(int spin=0;spin<(1<<22);++spin){uint32_t ok;asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n""selp.u32 %0, 1, 0, q;\n}\n":"=r"(ok):"r"(bar):"memory");if(ok)break;}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");if(warp<RPR){const int jj=lane>>2,qq=lane&3,fR=32*hf+c*RPR+warp;float o0=0.f,o1=0.f,wsum=0.f;
#pragma unroll
for(int s2=0;s2<CL;++s2){const uint8_t*rb=S.recv+s2*BS;const float wt=*reinterpret_cast<const float*>(rb+RPR*128+4*warp);const float2 u=__half22float2(*reinterpret_cast<const __half2*>(rb+warp*128+qq*32+jj*4));o0=fmaf(wt,u.x,o0);o1=fmaf(wt,u.y,o1);wsum+=wt;}const float inv=__fdividef(vsc,wsum);o0*=inv;o1*=inv;float ss=o0*o0+o1*o1;
#pragma unroll
for(int o2=1;o2<32;o2<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o2);const float rs=rsqrtf(ss*(1.f/64.f)+1e-5f);const float2 gf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate2));*reinterpret_cast<__nv_bfloat162*>(p.out+((size_t)b*8+(fR>>3))*1024+(8*h+(fR&7))*64+2*lane)=__floats2bfloat162_rn(o0*rs*sigm(gf.x),o1*rs*sigm(gf.y));}asm volatile("barrier.cluster.wait.aligned;":::"memory");
  } else {
asm volatile("barrier.cluster.wait.aligned;":::"memory");if(last){if(seq_real!=seq)seq=seq_real;const long long loc=p.loc[(size_t)b*8+g];const float4 f0=*reinterpret_cast<const float4*>(p.ifr+8*q4),f1=*reinterpret_cast<const float4*>(p.ifr+8*q4+4);const float ifr[8]={f0.x,f0.y,f0.z,f0.w,f1.x,f1.y,f1.z,f1.w};float cs[8],sn[8],x[16];
#pragma unroll
for(int e=0;e<8;++e)rope_cs((float)(seq+g)*ifr[e],cs[e],sn[e]);
#pragma unroll
for(int i=0;i<4;++i){const int e=lane+32*i,row=e>>1,ch=(e&1)^(row&7);*reinterpret_cast<uint4*>(S.vtn+row*128+(ch<<4))=make_uint4(0u,0u,0u,0u);}
#pragma unroll
for(int i=0;i<2;++i)*reinterpret_cast<uint4*>(S.vtn+64*128+(lane+32*i)*16)=make_uint4(0x38383838u,0x38383838u,0x38383838u,0x38383838u);pdl_wait(fl);const bf*tk=qkv+g*LD;const uint4 ka=ld16(tk+1024+h*64+16*q4),kb2=ld16(tk+1024+h*64+16*q4+8);const uint4 va=ld16(tk+1152+h*64+16*q4),vb2=ld16(tk+1152+h*64+16*q4+8);norm_rope16(ka,kb2,x,cs,sn);const float ik=1.f/ksc,iv=1.f/vsc;uint32_t kq[4],vq[4];
#pragma unroll
for(int e=0;e<4;++e)kq[e]=e4x4(x[4*e]*ik,x[4*e+1]*ik,x[4*e+2]*ik,x[4*e+3]*ik);unbf(va,vb2,x);
#pragma unroll
for(int e=0;e<4;++e)vq[e]=e4x4(x[4*e]*iv,x[4*e+1]*iv,x[4*e+2]*iv,x[4*e+3]*iv);stg16(p.kc+(size_t)loc*ROWB+h*64+16*q4,make_uint4(kq[0],kq[1],kq[2],kq[3]));stg16(p.vc+(size_t)loc*ROWB+h*64+16*q4,make_uint4(vq[0],vq[1],vq[2],vq[3]));*reinterpret_cast<uint4*>(S.kn+g*64+((q4^((g>>1)&3))<<4))=make_uint4(kq[0],kq[1],kq[2],kq[3]);
      __syncwarp();
const int pk=4*(g>>1)+(g&1);
#pragma unroll
for(int e=0;e<16;++e){const int d=16*q4+e;S.vtn[d*128+((d&7)<<4)+pk]=(uint8_t)(vq[e>>2]>>(8*(e&3)));}fas();}asm volatile("bar.sync 2, 160;":::"memory");if(last)bsync(3,160);asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;":::"memory");}}
}  // namespace sli
void sli2_run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
              torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq,torch::Tensor out,double scale_log2,int64_t fl){static bool init=false;if(!init){cudaFuncSetAttribute(sli::ver8,cudaFuncAttributeNonPortableClusterSizeAllowed,1);cudaFuncSetAttribute(sli::ver8,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)sizeof(sli::S8)+1024);init=true;}const int B=(int)seq_lens.size(0);sli::P p{reinterpret_cast<const sli::bf*>(qkv.data_ptr()), seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(),reinterpret_cast<uint8_t*>(k_cache.data_ptr()),reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
 page_table.data_ptr<int>(),k_scale.data_ptr<float>(),v_scale.data_ptr<float>(),inv_freq.data_ptr<float>(),reinterpret_cast<sli::bf*>(out.data_ptr()),(int)page_table.size(1),B==1,(float)scale_log2,(int)fl};cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(sli::CL,4,(unsigned)B);cfg.blockDim=dim3(160);cfg.dynamicSmemBytes=sizeof(sli::S8)+1024;cfg.stream=at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=sli::CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=(fl&1)?2:1;const cudaError_t e=cudaLaunchKernelEx(&cfg,sli::ver8,p);TORCH_CHECK(e==cudaSuccess,"sli2 launch: ",cudaGetErrorString(e));}
"""
_SLI2_CU = r"""namespace sli{__device__ __forceinline__ void cp16(uint32_t d,const void*s){asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"::"r"(d),"l"(s):"memory");}__device__ __forceinline__ void bsync(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ uint32_t ex2e4(float x0,float x1,float x2,float x3){uint32_t a,b,ea,eb;asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(a):"f"(x0),"f"(x1));asm("cvt.rn.f16x2.f32 %0, %2, %1;":"=r"(b):"f"(x2),"f"(x3));asm("ex2.approx.f16x2 %0, %1;":"=r"(ea):"r"(a));asm("ex2.approx.f16x2 %0, %1;":"=r"(eb):"r"(b));uint16_t lo,hi;asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(lo):"r"(ea));asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;":"=h"(hi):"r"(eb));return(uint32_t)lo|((uint32_t)hi<<16);}
#define SLI2_D16(o)"+f"(d[o]),"+f"(d[o+1]),"+f"(d[o+2]),"+f"(d[o+3]),"+f"(d[o+4]),"+f"(d[o+5]),"+f"(d[o+6]), \
 "+f"(d[o+7]),"+f"(d[o+8]),"+f"(d[o+9]),"+f"(d[o+10]),"+f"(d[o+11]),"+f"(d[o+12]),"+f"(d[o+13]),"+f"(d[o+14]),"+f"(d[o+15])
__device__ __forceinline__ void wg128(float*d,uint64_t da,uint64_t db,int sd){asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {""%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,""%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63""}, %64, %65, p, 1, 1;\n}\n":SLI2_D16(0),SLI2_D16(16),SLI2_D16(32),SLI2_D16(48):"l"(da),"l"(db),"r"(sd));}__device__ __forceinline__ void wg72(float*d,const uint32_t*a,uint64_t desc){asm volatile("{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {""%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,""%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n":SLI2_D16(0),SLI2_D16(16),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}__device__ __forceinline__ void wg8(float*d,uint64_t da,uint64_t db,int sd){asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n""wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"l"(da),"l"(db),"r"(sd));}__device__ __forceinline__ uint64_t dsc64(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);}__device__ __forceinline__ uint64_t dsc128(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);}__device__ __forceinline__ void wgf(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wgc(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wgw(){asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");}__device__ __forceinline__ void fas(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}__device__ __forceinline__ void rf(float*r,int n){
#pragma unroll
for(int e=0;e<n;++e)asm volatile("":"+f"(r[e])::"memory");}__device__ __forceinline__ float sigm(float x){return __fdividef(1.f,1.f+__expf(-x));}constexpr int RPR=2,BS=RPR*128+16;struct __align__(1024)S8{uint8_t q8[64*64];uint8_t vt[72*128];uint8_t vtn[72*128];uint8_t kn[8*64];uint8_t pad_[512];uint8_t kt[128*64];uint8_t vb[128][64];uint8_t recv[CL*BS];unsigned long long bar;};__global__ void __launch_bounds__(160,1)ver8(const P p){extern __shared__ __align__(1024)uint8_t smraw[];S8&S=*reinterpret_cast<S8*>(((uintptr_t)smraw+1023)&~(uintptr_t)1023);const int c=blockIdx.x,h=blockIdx.y&1,hf=blockIdx.y>>1,b=blockIdx.z;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,q4=lane&3;const int fl=p.fl;if(fl&2)pdl_go();const uint32_t bar=su32(&S.bar);
  if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(CL*(RPR*132)):"memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");const bf*qkv=p.qkv+(size_t)b*8*LD;int seq=p.spec?p.width-8:ldi(p.seq_lens +b);const int seq_real=p.spec?ldi(p.seq_lens +b):seq;const float ksc=ldf(p.ksc),vsc=ldf(p.vsc);const float sc=p.s2*ksc;const bool last=c==CL-1;if(warp<4){int idx=0,sb=0;for(int it=0;it<2;++it){sb=seq-2047+c*CK;idx=ldi(p.pt+(size_t)b*p.width+max(sb+tid,0));if(seq_real==seq)break;seq=seq_real;}float4 fq[2];
#pragma unroll
for(int i=0;i<2;++i)fq[i]=*reinterpret_cast<const float4*>(p.ifr+(((tid+128*i)&7)*4));if(!(fl&4))pdl_wait(fl);{const size_t off=(size_t)(uint32_t)idx*ROWB+h*64;const uint32_t kd=su32(S.kt)+tid*64,vd=su32(&S.vb[tid][0]);const int sw=(tid>>1)&3;
#pragma unroll
for(int c4=0;c4<4;++c4){cp16(kd+((c4^sw)<<4),p.kc+off+16*c4);cp16(vd+((c4^sw)<<4),p.vc+off+16*c4);}asm volatile("cp.async.commit_group;\n":::"memory");}if(fl&4)pdl_wait(fl);uint32_t gate2=0;if(warp<RPR){const int fR=32*hf+c*RPR+warp;asm volatile("ld.global.b32 %0, [%1];":"=r"(gate2):"l"(qkv+(fR>>3)*LD+1280+(8*h+(fR&7))*64+2*lane):"memory");}uint4 qw[2];
#pragma unroll
for(int i=0;i<2;++i){const int e=tid+128*i,qR=e>>3,qd=(e&7)*8;qw[i]=ld16(qkv+(4*hf+(qR>>3))*LD+(8*h+(qR&7))*64+qd);}
#pragma unroll
for(int i=0;i<2;++i){const int e=tid+128*i,qL=e>>3,qd=(e&7)*8;const int qR=16*(qL>>3)+(qL&7);const __nv_bfloat162*hq=reinterpret_cast<const __nv_bfloat162*>(&qw[i]);float x[8];
#pragma unroll
for(int u=0;u<4;++u){const float2 f=__bfloat1622float2(hq[u]);x[2*u]=f.x;x[2*u+1]=f.y;}float ss=0.f;
#pragma unroll
for(int u=0;u<8;++u)ss=fmaf(x[u],x[u],ss);ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const float fr[4]={fq[i].x,fq[i].y,fq[i].z,fq[i].w};const float pos=(float)(seq+4*hf+(qL>>3));
#pragma unroll
for(int u=0;u<4;++u){float cs,sn;rope_cs(pos*fr[u],cs,sn);const float a0=x[2*u]*rn,a1=x[2*u+1]*rn;x[2*u]=a0*cs-a1*sn;x[2*u+1]=a0*sn+a1*cs;}*reinterpret_cast<uint2*>(S.q8+qR*64+(((qd>>4)^((qR>>1)&3))<<4)+(qd&15))=make_uint2(e4x4(x[0],x[1],x[2],x[3]),e4x4(x[4],x[5],x[6],x[7]));}{const int zr=16*(tid>>5)+8+((tid>>2)&7);*reinterpret_cast<uint4*>(S.q8+zr*64+(tid&3)*16)=make_uint4(0u,0u,0u,0u);}asm volatile("bar.arrive 2, 160;":::"memory");*reinterpret_cast<uint2*>(S.vt+64*128+tid*8)=make_uint2(0x38383838u,0x38383838u);const int jA=4*hf+warp;const int loA=max(0,seq+jA-2047);float ot[32],lt;asm volatile("cp.async.wait_group 0;\n":::"memory");fas();bsync(1,128);{float s[64];wgf();wg128(s,dsc64(su32(S.q8)),dsc64(su32(S.kt)),0);wg128(s,dsc64(su32(S.q8)+32),dsc64(su32(S.kt)+32),1);wgc();{const int m=tid&31,dg=tid>>5;const int base=32*(m>>3)+16*((m>>2)&1)+2*(m&3);const int vch=(dg^((base>>1)&3))<<4;const uint4 r0=*reinterpret_cast<const uint4*>(&S.vb[base][vch]);const uint4 r1=*reinterpret_cast<const uint4*>(&S.vb[base+1][vch]);const uint4 r2=*reinterpret_cast<const uint4*>(&S.vb[base+8][vch]);const uint4 r3=*reinterpret_cast<const uint4*>(&S.vb[base+9][vch]);const uint32_t a[4]={r0.x,r0.y,r0.z,r0.w},bb[4]={r1.x,r1.y,r1.z,r1.w};const uint32_t cc[4]={r2.x,r2.y,r2.z,r2.w},dd[4]={r3.x,r3.y,r3.z,r3.w};
#pragma unroll
for(int w4=0;w4<4;++w4){const uint32_t abl=prmt(a[w4],bb[w4],0x5140),abh=prmt(a[w4],bb[w4],0x7362);const uint32_t cdl=prmt(cc[w4],dd[w4],0x5140),cdh=prmt(cc[w4],dd[w4],0x7362);const uint32_t o4[4]={prmt(abl,cdl,0x5410),prmt(abl,cdl,0x7632),prmt(abh,cdh,0x5410),prmt(abh,cdh,0x7632)};
#pragma unroll
for(int i=0;i<4;++i){const int row=16*dg+4*w4+i;*reinterpret_cast<uint32_t*>(S.vt+row*128+((((m>>2)^(row&7)))<<4)+4*(m&3))=o4[i];}}}fas();wgw();rf(s,64);float mA=-INFINITY;if(sb>=loA&&!last){
#pragma unroll
for(int j=0;j<16;++j)mA=fmaxf(mA,fmaxf(s[4*j],s[4*j+1]));
      } else {
#pragma unroll
for(int j=0;j<16;++j)
#pragma unroll
for(int e=0;e<2;++e){const int pos=sb+8*j+2*q4+e;s[4*j+e]=(pos>=loA&&pos<seq)?s[4*j+e]:-INFINITY;mA=fmaxf(mA,s[4*j+e]);}}mA=fmaxf(mA,__shfl_xor_sync(0xffffffffu,mA,1));mA=fmaxf(mA,__shfl_xor_sync(0xffffffffu,mA,2));mA=mA==-INFINITY?0.f:mA*sc;const float nmA=-mA;uint32_t pa[4][4];
#pragma unroll
for(int ks=0;ks<4;++ks){const int j0=4*ks;pa[ks][0]=ex2e4(fmaf(s[4*j0],sc,nmA),fmaf(s[4*j0+1],sc,nmA),fmaf(s[4*j0+4],sc,nmA),fmaf(s[4*j0+5],sc,nmA));pa[ks][2]=ex2e4(fmaf(s[4*j0+8],sc,nmA),fmaf(s[4*j0+9],sc,nmA),fmaf(s[4*j0+12],sc,nmA),fmaf(s[4*j0+13],sc,nmA));pa[ks][1]=pa[ks][3]=0u;}bsync(1,128);float o[36];
#pragma unroll
for(int e=0;e<36;++e)o[e]=0.f;wgf();
#pragma unroll
for(int ks=0;ks<4;++ks)wg72(o,pa[ks],dsc128(su32(S.vt)+32*ks));wgc();wgw();rf(o,36);if(!(fl&2))pdl_go();const float fA=ex2(mA);
#pragma unroll
for(int e=0;e<32;++e)ot[e]=o[e]*fA;lt=o[32]*fA;}if(last){bsync(3,160);float sn4[4]={0.f,0.f,0.f,0.f};wgf();wg8(sn4,dsc64(su32(S.q8)),dsc64(su32(S.kn)),0);wg8(sn4,dsc64(su32(S.q8)+32),dsc64(su32(S.kn)+32),1);wgc();wgw();rf(sn4,4);const int k0=2*q4;sn4[0]=k0<=jA?sn4[0]*sc:-INFINITY;sn4[1]=k0+1<=jA?sn4[1]*sc:-INFINITY;float nA=fmaxf(sn4[0],sn4[1]);nA=fmaxf(nA,__shfl_xor_sync(0xffffffffu,nA,1));nA=fmaxf(nA,__shfl_xor_sync(0xffffffffu,nA,2));const uint32_t pn[4]={ex2e4(sn4[0]-nA,sn4[1]-nA,-INFINITY,-INFINITY),0u,0u,0u};float on[36];
#pragma unroll
for(int e=0;e<36;++e)on[e]=0.f;wgf();wg72(on,pn,dsc128(su32(S.vtn)));wgc();wgw();rf(on,36);const float gA=ex2(nA);
""" + _SHARED_SLI2_CU
_SLI2_DECL=_SLI_CPP
_SLI_CPP+=_SLI2_DECL.replace("sli_run","sli2_run")
SLI_ROUTE[(1,8,True)]=6
_SLI2_SRC= [_SLI2_CU]
_SLI2_FN= {8:"sli2_run"}
def _sli_ext():
 if not _SLI_EXT:
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  _SLI_EXT.append(load_inline(name=f"sli2_v{len(_SLI2_SRC)}",cpp_sources=_SLI_CPP,
 cuda_sources=_SLI_CU+"".join(_SLI2_SRC),functions=["sli_run",*_SLI2_FN.values()],
 extra_cuda_cflags=["-O3","-std=c++20","--expt-relaxed-constexpr"]))
 return _SLI_EXT[0]
def _sli_launch(data,qkv,fl):
 pass
_sli2_selftest_prod=_sli_selftest
def _sli_selftest(weights):
 global SLI_ROUTE
 full,keep=SLI_ROUTE, {}
 try:
  for k,v in sorted(full.items()):
   SLI_ROUTE= {k:v}
   try:
    if _sli2_selftest_prod(weights):
     keep[k]=v
   except Exception as exc:
    if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
     raise
    pass
 finally:
  SLI_ROUTE=keep
 return bool(keep)
_SLP_CU=r"""namespace sli{__device__ __forceinline__ uint4 ldkn(const void*p){uint4 v;asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}__device__ __forceinline__ uint2 ldvn(const void*p){uint2 v;asm volatile("ld.global.nc.v2.b32 {%0,%1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(p));return v;}__device__ __forceinline__ void mmat(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ void vfragt(const uint2*v,uint32_t*b0,uint32_t*b1){uint32_t t;t=prmt(v[0].x,v[1].x,0x5140);b0[0]=cvt2(t);b0[1]=cvt2h(t);t=prmt(v[0].x,v[1].x,0x7362);b0[2]=cvt2(t);b0[3]=cvt2h(t);t=prmt(v[0].y,v[1].y,0x5140);b0[4]=cvt2(t);b0[5]=cvt2h(t);t=prmt(v[0].y,v[1].y,0x7362);b0[6]=cvt2(t);b0[7]=cvt2h(t);t=prmt(v[2].x,v[3].x,0x5140);b1[0]=cvt2(t);b1[1]=cvt2h(t);t=prmt(v[2].x,v[3].x,0x7362);b1[2]=cvt2(t);b1[3]=cvt2h(t);t=prmt(v[2].y,v[3].y,0x5140);b1[4]=cvt2(t);b1[5]=cvt2h(t);t=prmt(v[2].y,v[3].y,0x7362);b1[6]=cvt2(t);b1[7]=cvt2h(t);}template<int CLT,int R>struct __align__(16)SmT{static constexpr int KW=64/(CLT*R);float red[KW+1][8][64];float redl[KW+1][8];float fin[CLT][64];float finl[CLT];unsigned long long bar;};template<int CLT,int R,int MB>__global__ void __launch_bounds__((64/(CLT*R)+1)*32,MB)dec1t(const P p){static_assert(CLT>=8&&CLT<=16,"one finalized head per rank");constexpr int KW=64/(CLT*R),CKT=2048/CLT;__shared__ SmT<CLT,R>S;const int c=blockIdx.x,h=blockIdx.y,b=blockIdx.z;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,q4=lane&3;const int fl=p.fl;if(fl&2)pdl_go();const uint32_t bar=su32(&S.bar);
  if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");if(c<8)asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(CLT*260):"memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");const bf*qrow=p.qkv+(size_t)b*LD;int seq=p.spec?p.width-1:ldi(p.seq_lens +b);const int seq_real=p.spec?ldi(p.seq_lens +b):seq;const int*ptb=p.pt+(size_t)b*p.width;const bool fin=warp==0&&c<8;if(warp<KW){int iK[R][4],iV[R][2][4],sb=0;for(int it=0;it<2;++it){sb=seq-2047+c*CKT+warp*32*R;
#pragma unroll
for(int r=0;r<R;++r){
#pragma unroll
for(int nt=0;nt<4;++nt)iK[r][nt]=ldi(ptb+max(sb+32*r+8*nt+g,0));
#pragma unroll
for(int ks=0;ks<2;++ks)
#pragma unroll
for(int u=0;u<4;++u)iV[r][ks][u]=ldi(ptb+max(sb+32*r+16*ks+2*q4+(u&1)+(u>>1)*8,0));}if(seq_real==seq)break;seq=seq_real;}const float ksc=ldf(p.ksc),vscl=ldf(p.vsc);const uint8_t*kb=p.kc+h*64+16*q4;const uint8_t*vb=p.vc+h*64+8*g;uint4 kr[R][4];uint2 vr[R][2][4];if(!(fl&4))pdl_wait(fl);
#pragma unroll
for(int r=0;r<R;++r){
#pragma unroll
for(int nt=0;nt<4;++nt)kr[r][nt]=ldkn(kb+(size_t)(uint32_t)iK[r][nt]*ROWB);
#pragma unroll
for(int ks=0;ks<2;++ks)
#pragma unroll
for(int u=0;u<4;++u)vr[r][ks][u]=ldvn(vb+(size_t)(uint32_t)iV[r][ks][u]*ROWB);}if(fl&4)pdl_wait(fl);const uint4 qa=ld16(qrow+(8*h+g)*64+16*q4),qb=ld16(qrow+(8*h+g)*64+16*q4+8);uint32_t gate2=0;if(fin)asm volatile("ld.global.b32 %0, [%1];":"=r"(gate2):"l"(qrow+1280+(8*h+c)*64+2*lane):"memory");uint32_t qh[8];{float x[16],cs[8],sn[8];rope8(p,q4,seq,cs,sn);norm_rope16(qa,qb,x,cs,sn);const float qs=p.s2*ksc;
#pragma unroll
for(int e=0;e<8;++e)qh[e]=pk2(x[2*e]*qs,x[2*e+1]*qs);}float ot[16],lt=0.f,lt2=0.f;
#pragma unroll
for(int e=0;e<16;++e)ot[e]=0.f;
#pragma unroll
for(int r=0;r<R;++r){float sv[2][4];
#pragma unroll
for(int mt=0;mt<2;++mt){sv[mt][0]=sv[mt][1]=sv[mt][2]=sv[mt][3]=0.f;const uint4 ka=kr[r][2*mt],kb4=kr[r][2*mt+1];const uint32_t wa[4]={ka.x,ka.y,ka.z,ka.w},wb[4]={kb4.x,kb4.y,kb4.z,kb4.w};
#pragma unroll
for(int st=0;st<4;++st)mmat(sv[mt],cvt2(wa[st]),cvt2(wb[st]),cvt2h(wa[st]),cvt2h(wb[st]),qh[2*st],qh[2*st+1]);}float m0=-INFINITY,m1=-INFINITY;
#pragma unroll
for(int mt=0;mt<2;++mt)
#pragma unroll
for(int hh=0;hh<2;++hh){const int pos=sb+32*r+16*mt+g+8*hh;const bool ok=pos>=0&&pos<seq;sv[mt][2*hh]=ok?sv[mt][2*hh]:-INFINITY;sv[mt][2*hh+1]=ok?sv[mt][2*hh+1]:-INFINITY;m0=fmaxf(m0,sv[mt][2*hh]);m1=fmaxf(m1,sv[mt][2*hh+1]);}
#pragma unroll
for(int o=4;o<32;o<<=1){m0=fmaxf(m0,__shfl_xor_sync(0xffffffffu,m0,o));m1=fmaxf(m1,__shfl_xor_sync(0xffffffffu,m1,o));}m0=m0==-INFINITY?0.f:m0;m1=m1==-INFINITY?0.f:m1;uint32_t pb0[2],pb1[2];
#pragma unroll
for(int mt=0;mt<2;++mt){const uint32_t lo=pk2(ex2(sv[mt][0]-m0),ex2(sv[mt][1]-m1));const uint32_t hi=pk2(ex2(sv[mt][2]-m0),ex2(sv[mt][3]-m1));asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(pb0[mt]):"r"(lo));asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(pb1[mt]):"r"(hi));}float acc[5][4];
#pragma unroll
for(int j=0;j<5;++j)acc[j][0]=acc[j][1]=acc[j][2]=acc[j][3]=0.f;
#pragma unroll
for(int mt=0;mt<2;++mt){uint32_t X[8],Y[8];vfragt(vr[r][mt],X,Y);
#pragma unroll
for(int dt=0;dt<4;++dt)mmat(acc[dt],X[2*dt],X[2*dt+1],Y[2*dt],Y[2*dt+1],pb0[mt],pb1[mt]);mmat(acc[4],0x3C003C00u,0x3C003C00u,0x3C003C00u,0x3C003C00u,pb0[mt],pb1[mt]);}const float f0=ex2(m0),f1=ex2(m1);
#pragma unroll
for(int dt=0;dt<4;++dt){ot[2*dt]=fmaf(acc[dt][0],f0,ot[2*dt]);ot[2*dt+1]=fmaf(acc[dt][2],f0,ot[2*dt+1]);ot[8+2*dt]=fmaf(acc[dt][1],f1,ot[8+2*dt]);ot[8+2*dt+1]=fmaf(acc[dt][3],f1,ot[8+2*dt+1]);}lt=fmaf(acc[4][0],f0,lt);lt2=fmaf(acc[4][1],f1,lt2);}if(!(fl&2))pdl_go();float sg0,sg1;{const float2 gf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate2));sg0=__fdividef(1.f,1.f+__expf(-gf.x));sg1=__fdividef(1.f,1.f+__expf(-gf.y));}float*r0=&S.red[warp][2*q4][8*g];float*r1=&S.red[warp][2*q4+1][8*g];*reinterpret_cast<float4*>(r0)=make_float4(ot[0],ot[1],ot[2],ot[3]);*reinterpret_cast<float4*>(r0+4)=make_float4(ot[4],ot[5],ot[6],ot[7]);*reinterpret_cast<float4*>(r1)=make_float4(ot[8],ot[9],ot[10],ot[11]);*reinterpret_cast<float4*>(r1+4)=make_float4(ot[12],ot[13],ot[14],ot[15]);if(g==0){S.redl[warp][2*q4]=lt;S.redl[warp][2*q4+1]=lt2;}
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every finalizer's mbarrier is initialized
{const int hd=tid>>4,d4=(tid&15)*4;float4 v=*reinterpret_cast<const float4*>(&S.red[0][hd][d4]);
#pragma unroll
for(int w=1;w<=KW;++w){const float4 u=*reinterpret_cast<const float4*>(&S.red[w][hd][d4]);v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"::"r"(mapa(su32(&S.fin[c][d4]),hd)),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(mapa(bar,hd)):"memory");}if(fin){for(int spin=0;spin<(1<<22);++spin){uint32_t ok;asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n""selp.u32 %0, 1, 0, q;\n}\n":"=r"(ok):"r"(bar):"memory");if(ok)break;}float o0=0.f,o1=0.f,l=0.f,o0b=0.f,o1b=0.f,lb=0.f;
#pragma unroll
for(int s2=0;s2<CLT;s2+=2){const float2 u=*reinterpret_cast<const float2*>(&S.fin[s2][2*lane]);const float2 w=*reinterpret_cast<const float2*>(&S.fin[s2+1][2*lane]);o0+=u.x;o1+=u.y;o0b+=w.x;o1b+=w.y;l+=S.finl[s2];lb+=S.finl[s2+1];}const float inv=__fdividef(vscl,l+lb);o0=(o0+o0b)*inv;o1=(o1+o1b)*inv;float ss=o0*o0+o1*o1;
#pragma unroll
for(int o=1;o<32;o<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);const float rs=rsqrtf(ss*(1.f/64.f)+1e-5f);*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)b*1024+(8*h+c)*64+2*lane)=__floats2bfloat162_rn(o0*rs*sg0,o1*rs*sg1);}
  } else {
float*rr=&S.red[KW][g][16*q4];if(c==CLT-1){const float ksc=ldf(p.ksc),vsc=ldf(p.vsc);const long long loc=p.loc[b];float cs[8],sn[8],x[16],kx[16],vx[16];rope8(p,q4,seq_real,cs,sn);pdl_wait(fl);const uint4 qa=ld16(qrow+(8*h+g)*64+16*q4),qb=ld16(qrow+(8*h+g)*64+16*q4+8);const uint4 ka=ld16(qrow+1024+h*64+16*q4),kb2=ld16(qrow+1024+h*64+16*q4+8);const uint4 va=ld16(qrow+1152+h*64+16*q4),vb2=ld16(qrow+1152+h*64+16*q4+8);norm_rope16(ka,kb2,kx,cs,sn);unbf(va,vb2,vx);const float ik=1.f/ksc,iv=1.f/vsc;uint32_t kq[4],vq[4];
#pragma unroll
for(int e=0;e<4;++e){kq[e]=e4x4(kx[4*e]*ik,kx[4*e+1]*ik,kx[4*e+2]*ik,kx[4*e+3]*ik);vq[e]=e4x4(vx[4*e]*iv,vx[4*e+1]*iv,vx[4*e+2]*iv,vx[4*e+3]*iv);}if(g==0){stg16(p.kc+(size_t)loc*ROWB+h*64+16*q4,make_uint4(kq[0],kq[1],kq[2],kq[3]));stg16(p.vc+(size_t)loc*ROWB+h*64+16*q4,make_uint4(vq[0],vq[1],vq[2],vq[3]));}norm_rope16(qa,qb,x,cs,sn);const float qs=p.s2*ksc;float d=0.f;
#pragma unroll
for(int e=0;e<4;++e){float k4[4];dec4(kq[e],k4);
#pragma unroll
for(int i=0;i<4;++i)d=fmaf(__half2float(__float2half_rn(x[4*e+i]*qs)),k4[i],d);}d+=__shfl_xor_sync(0xffffffffu,d,1);d+=__shfl_xor_sync(0xffffffffu,d,2);const float f=ex2(d);float v4[16];
#pragma unroll
for(int e=0;e<4;++e)dec4(vq[e],v4+4*e);
#pragma unroll
for(int e=0;e<4;++e)*reinterpret_cast<float4*>(rr+4*e)=make_float4(v4[4*e]*f,v4[4*e+1]*f,v4[4*e+2]*f,v4[4*e+3]*f);if(q4==0)S.redl[KW][g]=f;
    } else {
#pragma unroll
for(int e=0;e<4;++e)*reinterpret_cast<float4*>(rr+4*e)=make_float4(0.f,0.f,0.f,0.f);if(q4==0)S.redl[KW][g]=0.f;}
    __syncthreads();
asm volatile("barrier.cluster.wait.aligned;":::"memory");if(lane<8){float l=0.f;
#pragma unroll
for(int w=0;w<=KW;++w)l+=S.redl[w][lane];asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"::"r"(mapa(su32(&S.finl[c]),lane)),"r"(__float_as_uint(l)),"r"(mapa(bar,lane)):"memory");}}}
}  // namespace sli
void slp_run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
             torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq,torch::Tensor out,double scale_log2,int64_t fl){constexpr int CLT=8,R=2,MB=3;auto kern=sli::dec1t<CLT,R,MB>;static bool init=false;if(!init){cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);init=true;}const int B=(int)seq_lens.size(0);sli::P p{reinterpret_cast<const sli::bf*>(qkv.data_ptr()), seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(),reinterpret_cast<uint8_t*>(k_cache.data_ptr()),reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
 page_table.data_ptr<int>(),k_scale.data_ptr<float>(),v_scale.data_ptr<float>(),inv_freq.data_ptr<float>(),reinterpret_cast<sli::bf*>(out.data_ptr()),(int)page_table.size(1),B==1,(float)scale_log2,(int)fl};cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(CLT,2,(unsigned)B);cfg.blockDim=dim3((64/(CLT*R)+1)*32);cfg.stream=at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x=CLT;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[1].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=(fl&1)?2:1;const cudaError_t e=cudaLaunchKernelEx(&cfg,kern,p);TORCH_CHECK(e==cudaSuccess,"slp launch: ",cudaGetErrorString(e));}
"""
_SLI_CPP+=_SLI2_DECL.replace("sli_run","slp_run")
SLI_ROUTE[(16,1,True)]=6
_SLI2_SRC.append(_SLP_CU)
_SLI2_FN[(16,1)]="slp_run"
def _sli_launch(data,qkv,fl):
 cfg=data["config"]
 out=torch.empty((cfg["batch"]*cfg["q_len"],1024),dtype=torch.bfloat16,device=qkv.device)
 fn="slp_run" if cfg["q_len"]==1 and cfg["batch"]>1 else _SLI2_FN.get(cfg["q_len"],"sli_run")
 getattr(_sli_ext(),fn)(
 qkv,data["seq_lens"],data["cache_loc"],data["k_cache"],data["v_cache"],data["page_table"],
 data["k_scale"],data["v_scale"],_va_inv_freq(cfg["rope_theta"],qkv.device),out,
 cfg["sm_scale"]*cfg["qk_scale_factor"]*_VA_LOG2E,fl)
 return out
import os
VS_VA_SETS= {"bfpx": ("-DOKC_BFPR=1","-DOKC_BFP=1","-DOKC_PK2=1")}
VS_VA_SHAPE= {}
VS_VA_PLAN= {(16,8,False): {"w0":1024}, (32,8,False): {"w0":1024}}
_VS_VA_EXTS= {}
_VS_SEL= [None]
_VS_KEY= [None]
_VS_OVR= [None]
def _vs_va_build(name):
 if name not in _VS_VA_EXTS:
  from torch.utils.cpp_extension import load_inline
  os.environ.setdefault("TORCH_CUDA_ARCH_LIST","9.0a")
  major=torch.cuda.get_device_capability()[0]
  own= {f.split("=")[0]for f in VS_VA_SETS[name]}
  base= [f for f in _VA_FLAGS if f.split("=")[0]not in own]
  _VS_VA_EXTS[name]=load_inline(name="vs_va_v298_"+name,cpp_sources=_VA_CPP,cuda_sources=_VS_VA_CU,
 functions=["run"],
 extra_cuda_cflags=[*base,*VS_VA_SETS[name],"-O3", f"-DOKC_SM90={1 if major >= 9 else 0}",
 "--expt-relaxed-constexpr"],verbose=False)
 return _VS_VA_EXTS[name]
_vs_va_ext_prod=_va_ext
def _va_ext(extra=()):
 name=_VS_SEL[0]
 if name is None or tuple(extra):
  return _vs_va_ext_prod(extra)
 return _vs_va_build(name)
def _vs_pick(cfg):
 return None if _VS_OVR[0]=="prod" else VS_VA_SHAPE.get((cfg["batch"],cfg["q_len"],cfg["window"]>0))
_vs_va_launch_prod=_va_launch
def _va_launch(data,qkv,pdl=False,extra=(),**override):
 ovr=VS_VA_PLAN.get(_VS_KEY[0])if _VS_SEL[0]is not None else None
 if ovr:
  cfg=data["config"]
  tuned=_VA_TUNED.get((cfg["batch"],cfg["q_len"],bool(cfg["window"]),cfg["num_kv_heads"]//2))or {}
  override=dict(tuned,**override,**ovr)
 return _vs_va_launch_prod(data,qkv,pdl,extra,**override)
_vs_va_attn_prod=_va_attn
def _va_attn(qkv,data):
 cfg=data["config"]
 _VS_SEL[0]=_vs_pick(cfg)
 _VS_KEY[0]= (cfg["batch"],cfg["q_len"],cfg["window"]>0)
 try:
  return _vs_va_attn_prod(qkv,data)
 finally:
  _VS_SEL[0]=None
  _VS_KEY[0]=None
_vs_prebuild_prod=_prebuild
def _prebuild():
 import threading
 names=sorted(set(VS_VA_SHAPE.values()))
 err= []
 def job(n):
  try:
   _vs_va_build(n)
  except Exception as exc:
   err.append(exc)
 ths= [threading.Thread(target=job,args=(n,))for n in names]
 for th in ths:
  th.start()
 _vs_prebuild_prod()
 for th in ths:
  th.join()
 if err:
  pass
_vs_prepare_prod=prepare
def prepare(weights):
 t0=time.time()
 state=_vs_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and VA_ROUTE and VS_VA_SHAPE:
  try:
   for name in sorted(set(VS_VA_SHAPE.values())):
    shapes= {s for s in VA_ROUTE if VS_VA_SHAPE.get(tuple(s))==name}
    _VS_SEL[0]=name
    try:
     va_prepare(weights["qkv_gate"].device,shapes,extra_of=_va_extra)
    finally:
     _VS_SEL[0]=None
   _vs_selftest(state)
  except Exception as exc:
   pass
   VS_VA_SHAPE.clear()
  pass
 return state
def _vs_call(data,state,ovr):
 _VS_OVR[0]=ovr
 try:
  return kernel_fn(data,state)
 finally:
  _VS_OVR[0]=None
def _vs_selftest(state):
 dev=state["rt_wpk"].device
 bad= []
 for (batch,q_len,sliding),name in sorted(VS_VA_SHAPE.items()):
  layer="sliding" if sliding else "full"
  data=_lgen(batch,q_len,layer,dev,7700+batch+q_len)
  ref= [t.clone()for t in _vs_call(data,state,"prod")]
  out=_vs_call(data,state,None)
  torch.cuda.synchronize()
  e0,e1,nd=_lcompare(ref,out,data)
  pass
  fin=all(bool(torch.isfinite(o.float()).all())for o in out[:2])
  if not fin or max(e0,e1)>0.3:
   bad.append((batch,q_len,sliding))
  del data,ref,out
 for k in bad:
  pass
  VS_VA_SHAPE.pop(k,None)
 torch.cuda.empty_cache()
 # (_VA_ATTN_CU, Apache-2.0) with fv's text patches applied here (every edit marked "(fv)"; all switches off = the
_VS_VA_CU=""
VS_VA_SETS.update({'fve': ('-DOKC_PK2=1','-DFV_BIAS=2','-DFV_EARLY=1'),'fvefe': ('-DOKC_PK2=1','-DFV_BIAS=2','-DFV_EARLY=1','-DFV_FPART8=1','-DFV_EARLYBAR8=1','-DOKC_W0ENABLE=0')})
VS_VA_SHAPE.clear()
for _fv_k in VS_VA_SHAPE:
 VS_VA_PLAN.pop(_fv_k,None)
X1_EXTRA=dict(X1_EXTRA)
X1_EXTRA[1]=tuple(X1_EXTRA[1])+ ("-DX2_QF=3","-DX1_EPIWARM=0")
_M1X_RS_CU=r"""//  - phase B: CTA b < 128 owns output rows 32 b .. 32 b + 31 of every local expert's down projection, w2[rows, 0:4096]
// The 8-op E2M1 decode (DQ8) bit layout follows lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels);
// the PRMT e4m3 scale decode and the e2m1 * 2^-126 BF16 trick follow vjeux/okc-2026 (Apache-2.0,
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef OKC_AB1B
#define OKC_AB1B 0
#endif
#ifndef OKC_AB1TS
#define OKC_AB1TS 0
#endif
#if OKC_AB1TS
#else
#define AB1_TS(k,cond)do{}while(0)
#endif
#ifndef OKC_AB1XT
#define OKC_AB1XT 0  // (ab1) first FC burst of k stages; the rest after the consumers' x is staged (0 = production)
#endif
#ifndef OKC_M1EP
#define OKC_M1EP 0
#endif
#ifndef OKC_M1S1
#define OKC_M1S1 0
#endif
#ifndef OKC_M1HE
#define OKC_M1HE 0  // (m1) helper warp: every unit's epilogue + the row owner's output (consumers never wait on warp 0)
#endif
#ifndef OKC_M1PR
#define OKC_M1PR 0
#endif
#ifndef OKC_M1PU
#define OKC_M1PU 0  // (m1, profiling only) X1_PROF + OKC_SWUPF: m1x_set_prof takes {prof buffer, prefetch table}
#endif
#ifndef X1_BOUND
#define X1_BOUND (1 << 22)  // spin bound on every wait (then trap)
#endif
#ifndef X1_L2EF
#define X1_L2EF 1
#endif
#ifndef X1_PROF
#define X1_PROF 0
#endif
#ifndef X1_NOCOMP
#define X1_NOCOMP 0
#endif
#ifndef M1X_TIB
#define M1X_TIB 0
#endif
#ifndef M1X_GEARLY
#define M1X_GEARLY 0  // the gather starts this many A positions earlier
#endif
#ifndef M1X_CNT
#define M1X_CNT 0
#endif
#ifndef M1X_GW
#define M1X_GW 0
#endif
#ifndef M1X_DYN
#define M1X_DYN 0
#endif
namespace m1x{constexpr int NCW=16,CPS=32,NS=X1_NS,CPW=2;constexpr int NSA=8;constexpr int STA_B=CPS*512;constexpr int S5W_B=NCW*3*32*4;__host__ __device__ constexpr int st_off(int st){return st*STA_B+(st>0)*S5W_B+(st>4)*S5W_B;}__host__ __device__ constexpr int st_size(int st){return STA_B+((st==0||st==4)?S5W_B:0);}constexpr int ITEM_A=st_off(NSA);constexpr int BLK_B=st_off(4);constexpr long long EXP_B=128LL*(ITEM_A+BLK_B);constexpr int SLOT_B=STA_B+S5W_B;constexpr int H=4096;constexpr int XP=H+8;constexpr int NRB=128;constexpr int NTH=(NCW+2+(OKC_M1HE?1:0))*32;constexpr int NC=NCW*32;constexpr int MAXE=8;constexpr int IBP=H+8;struct Meta{unsigned long long full[NS],empty[NS],ready[MAXE][2],ibf[2],ibe[2];
int emask,gen,flag,pos;int exps[32];float gsa[32],gsb[32];float etw[MAXE];float ss[MAXE];uint4 zero[2];
#if OKC_AB1XT
unsigned long long xr;
#endif
int ops[16];};constexpr int OFF_X=NS*SLOT_B;constexpr int OFF_IBG=OFF_X+((XP*2+127)/128)*128;constexpr int OFF_P=OFF_IBG+(M1X_TIB?2*16384:MAXE*IBP*2);constexpr int PSZ=NCW*4*16;constexpr int OFF_Y=OFF_P+2*PSZ*4;
constexpr int OFF_PW = OFF_Y + MAXE * 32 * 4;  // (DYN) 1 + post_expert_norm, fp32 [4096]
constexpr int OFF_META=OFF_PW+(M1X_DYN?H*4:0);constexpr int SMEM=OFF_META+((int)sizeof(Meta)+127)/128*128;static_assert(SMEM<=232448,"smem");struct Params{const uint8_t*w;const float*gsA;const float*gsB;const __nv_bfloat16*pw;const __nv_bfloat16*x;const int*ids;const float*tw;const int*ls;
 __nv_bfloat16*out;unsigned long long*inter;unsigned long long*ssg;unsigned int*gctr;const float*nw;float eps;int*tick;unsigned long long*av;unsigned int*icnt;};
#ifndef OKC_SWUPF
#define OKC_SWUPF 0  // (sw) the producer prefetches its share of the next kernel's weights into L2 after its last stage
#endif
#if OKC_SWUPF&&X1_PROF&&!OKC_M1PU
#error "(sw) OKC_SWUPF reuses m1x_set_prof: not with X1_PROF"
#endif
#if OKC_SWUPF
__device__ const unsigned long long*sw_upf_desc;
#endif
#if X1_PROF
#else
#define STAMP(k,cond)do{}while(0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}__device__ __forceinline__ void mbar_init(unsigned long long*b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(smem_u32(b)),"r"(n));}__device__ __forceinline__ void mbar_wait(unsigned long long*b,uint32_t par){uint32_t ok=0;int n=0;while(true){asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(smem_u32(b)),"r"(par):"memory");if(ok)return;if(++n>X1_BOUND)__trap();}}__device__ __forceinline__ void mbar_arrive(unsigned long long*b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(smem_u32(b)):"memory");}__device__ __forceinline__ void mbar_expect(unsigned long long*b,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(smem_u32(b)),"r"(bytes):"memory");}__device__ __forceinline__ void bulk_g2s(void*dst,const void*src,uint32_t bytes,unsigned long long*b,uint64_t pol){
#if X1_L2EF
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"::"r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(b)),"l"(pol):"memory");
#else
#endif
}__device__ __forceinline__ void bar_c(){asm volatile("bar.sync 1, %0;\n"::"n"(NC):"memory");}__device__ __forceinline__ uint4 lds128(const void*p){uint4 v;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(smem_u32(p)));return v;}__device__ __forceinline__ unsigned long long ld_relaxed(const unsigned long long*p){unsigned long long v;asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n":"=l"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void st_relaxed(unsigned long long*p,unsigned long long v){asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n"::"l"(p),"l"(v):"memory");}__device__ __forceinline__ void dq8(uint32_t q,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){constexpr uint32_t M=0x81C081C0u;r0=q&M;r1=__funnelshift_l(q,q,10)&M;r2=__funnelshift_l(q,q,13)&M;r3=((q&0x001B001Bu)*0x1084u)&M;}__device__ __forceinline__ uint32_t bm_lo(uint32_t a,uint32_t b){
 __nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),__low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));return*reinterpret_cast<uint32_t*>(&r);}__device__ __forceinline__ uint32_t bm_hi(uint32_t a,uint32_t b){
 __nv_bfloat162 r=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a),__high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));return*reinterpret_cast<uint32_t*>(&r);}__device__ __forceinline__ void mma(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
// the CTA's work sequence (producer and consumers walk the same one): A items at positions p (vi = b + p G), each
#if OKC_M1W1
template<class FA,class FB>__device__ __forceinline__ void walk1(int b,int G,int E,FA&&fa,FB&&fb){const int NI=128*E;const int P=b<NI?(NI-1-b)/G+1:0;
#if defined(M1X_NOB)||defined(M1X_NOBC)
#else
const int NU=b<NRB?E:0;
#endif
int u=0,pd=0;
#pragma unroll 1
while(pd<P||u<NU){if(u<NU&&(pd>=P||(128*(u+1)-1)/G<=pd-2))fb(u++);else fa(b+(pd++)*G);}}
#define M1_WALK walk1
#else
#endif
// rel(dep) is called once every shared-memory read of the stage is issued (M1X_FPA 5: with dep = the loaded values, so
// the slot is released as soon as the loads have returned, before the MMAs); it returns nothing
template<int SA,class REL>__device__ __forceinline__ uint32_t stage_mma(const uint8_t*sb,uint32_t(&s5w)[3],uint32_t&s5K,const uint32_t(&xf)[CPW][8],float(&acc)[2][4],int warp,int lane,REL&&rel){if constexpr(SA==0||SA==4){
#pragma unroll
for(int k=0;k<3;++k)s5w[k]=*reinterpret_cast<const uint32_t*>(sb+STA_B+(warp*3+k)*128+lane*4);s5K=((s5w[2]&0x7C007C00u)>>6)+(0x5C005C00u+(uint32_t)X1_S5B0*0x00100010u);}uint4 qs[CPW];uint32_t dep=0u;
#pragma unroll
for(int c=0;c<CPW;++c){qs[c]=lds128(sb+(warp*CPW+c)*512+lane*16);dep|=qs[c].x;}dep|=s5w[0]|s5w[1]|s5w[2];rel(dep);
#pragma unroll
for(int c=0;c<CPW;++c){const uint4 q=qs[c];constexpr int jb=(SA&3)*CPW;const int j=jb+c;const uint32_t wd=s5w[j/3];const uint32_t sg=(j%3==0)?(wd&0x001F001Fu)*16u+s5K:(j%3==1)?((wd&0x03E003E0u)>>1)+s5K:((wd&0x7C007C00u)>>6)+s5K;const uint32_t w[4]={q.x,q.y,q.z,q.w};
#pragma unroll
for(int st=0;st<4;++st){uint32_t r0,r1,r2,r3;dq8(w[st],r0,r1,r2,r3);if(!X1_NOCOMP)mma(acc[st&1],bm_lo(r0,sg),bm_hi(r1,sg),bm_lo(r2,sg),bm_hi(r3,sg),xf[c][2*st],xf[c][2*st+1]);else acc[0][0]+=__uint_as_float(r0&r1&r2&r3&sg&xf[c][2*st]);}}return dep;}__global__ void __launch_bounds__(NTH,1)m1x_rs(const Params p){extern __shared__ __align__(128)uint8_t smem[];uint8_t*ring=smem;
 __nv_bfloat16*xs=reinterpret_cast<__nv_bfloat16*>(smem+OFF_X);
 __nv_bfloat16*ibg=reinterpret_cast<__nv_bfloat16*>(smem+OFF_IBG);float*P=reinterpret_cast<float*>(smem+OFF_P);float*Yv=reinterpret_cast<float*>(smem+OFF_Y);Meta&S=*reinterpret_cast<Meta*>(smem+OFF_META);const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int G=gridDim.x,b=blockIdx.x;STAMP(0,tid==0);
#if M1X_TRIG0
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  if (tid == 0) {
#if!OKC_M1EP
#pragma unroll
for(int s=0;s<NS;++s){mbar_init(&S.full[s],1);mbar_init(&S.empty[s],NCW);}
#endif
#pragma unroll
for(int e=0;e<MAXE;++e){mbar_init(&S.ready[e][0],32);mbar_init(&S.ready[e][1],32);}
#if OKC_AB1XT
mbar_init(&S.xr,1);
#endif
mbar_init(&S.ibf[0],1);mbar_init(&S.ibf[1],1);mbar_init(&S.ibe[0],NCW);mbar_init(&S.ibe[1],NCW);
asm volatile("fence.mbarrier_init.release.cluster;\n":::"memory");S.emask=0;S.pos=0;}if(tid<2)S.zero[tid]=make_uint4(0u,0u,0u,0u);
const bool fnorm=p.nw!=nullptr;float4 nwa=make_float4(0.f,0.f,0.f,0.f),nwb=nwa;int rid=0,rls=0;float rtw=0.f,w1r=0.f;uint4 xv=make_uint4(0u,0u,0u,0u);if(warp<NCW){if(warp==0&&b<NRB)w1r=1.f+__bfloat162float(p.pw[32*b+lane]);if(fnorm){nwa=__ldg(reinterpret_cast<const float4*>(p.nw)+tid);nwb=__ldg(reinterpret_cast<const float4*>(p.nw)+tid+NC);}
if(tid<8){rid=__ldg(p.ids+tid);rls=__ldg(p.ls);rtw=__ldg(p.tw+tid);}if(tid>=64&&tid<96)S.gsa[tid-64]=__ldg(p.gsA+tid-64);if(tid>=96&&tid<128)S.gsb[tid-96]=__ldg(p.gsB+tid-96);if(tid==128){S.gen=(int)(atomicAdd(p.gctr,1u)/(unsigned)G)+1;
}
#if M1X_DYN
{const uint4 pv=__ldg(reinterpret_cast<const uint4*>(p.pw)+tid);const __nv_bfloat16*pb_=reinterpret_cast<const __nv_bfloat16*>(&pv);float*pws=reinterpret_cast<float*>(smem+OFF_PW);
#pragma unroll
for(int i=0;i<8;++i)pws[8*tid+i]=1.f+__bfloat162float(pb_[i]);}
#endif
}
#if OKC_M1EP
#else
  __syncthreads();
const unsigned long long tag=(unsigned long long)(unsigned)S.gen<<32;
#endif
if(warp==NCW){
#if OKC_M1PR
#else
const int lsv=__ldg(p.ls);uint32_t m=0;if(lane<8){const int e=(__ldg(p.ids+lane)-lsv+512)&255;if(e<32)m|=1u<<e;}
#endif
m=__reduce_or_sync(0xffffffffu,m);const int E=__popc(m);if(lane==0){STAMP(10,true);uint64_t pol=0;
#if X1_L2EF
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n":"=l"(pol));
#endif
int slot=0;uint32_t ph=0;
#if OKC_M1FC
int fc_skip=0;if(b<128*E){const uint8_t*s0=p.w+(long long)__fns(m,0,(b>>7)+1)*EXP_B+(long long)(b&127)*ITEM_A;
#pragma unroll
for(int st=0;st<(OKC_AB1XT?OKC_AB1XT:NS);++st){mbar_expect(&S.full[st],st_size(st));bulk_g2s(ring+st*SLOT_B,s0+st_off(st),st_size(st),&S.full[st],pol);
}
#if OKC_AB1XT
slot=OKC_AB1XT;fc_skip=OKC_AB1XT;
#else
#endif
}
#endif
auto issue=[&](const uint8_t*src,int bytes){mbar_wait(&S.empty[slot],ph^1u);mbar_expect(&S.full[slot],bytes);bulk_g2s(ring+slot*SLOT_B,src,bytes,&S.full[slot],pol);
if(++slot==NS){slot=0;ph^=1u;}};
auto issue_a=[&](int vi){const uint8_t*src=p.w+(long long)__fns(m,0,(vi>>7)+1)*EXP_B+(long long)(vi&127)*ITEM_A;
#if OKC_M1FC
int st0=0;if(fc_skip&&vi==b){st0=fc_skip;fc_skip=0;}
#else
#endif
#pragma unroll 1
for(int st=st0;st<NSA;++st){
issue(src+st_off(st),st_size(st));}};int nub=0;auto issue_b=[&](int u,int r){const int exu=__fns(m,0,u+1);
const uint8_t*src=p.w+(long long)exu*EXP_B+128LL*ITEM_A+(long long)r*BLK_B;
issue(src+st_off(0),st_size(0));issue(src+st_off(2),st_size(2));issue(src+st_off(1),st_size(1));issue(src+st_off(3),st_size(3));};
#if M1X_DYN
{const int NI=128*E,P=b<NI?(NI-1-b)/G+1:0,NBT=128*E;int*tk=p.tick+(S.gen&1);int t=NBT>0?atomicAdd(tk,1):NBT;int pi=0,k=0;while(true){const bool bok=t<NBT&&(pi>=P||(128*((t>>7)+1)-1)/G+1<pi);if(pi<P&&!bok){S.ops[k++&15]=b+pi*G;issue_a(b+pi*G);++pi;}else if(t<NBT){S.ops[k++&15]=1024+t;const int tc=t;t=atomicAdd(tk,1);issue_b(tc>>7,tc&127);
          } else {
S.ops[k&15]=-1;mbar_wait(&S.empty[slot],ph^1u);mbar_arrive(&S.full[slot]);break;}}}
#else
#if OKC_AB1XT
mbar_wait(&S.xr,0);
#endif
M1_WALK(b,G,E,[&](int vi){issue_a(vi);},[&](int u){issue_b(u,b);});
#endif
STAMP(11,true);
#if OKC_SWUPF
if(sw_upf_desc!=nullptr){
#pragma unroll 1
for(int r=0;r<3;++r){const unsigned long long base=__ldg(sw_upf_desc+2*r),n=__ldg(sw_upf_desc+2*r+1);const unsigned long long sh=((n+(unsigned long long)G-1)/(unsigned long long)G+15ull)&~15ull;const unsigned long long o0=sh*(unsigned long long)b,o1=o0+sh<n?o0+sh:n;
#pragma unroll 1
for(unsigned long long o=o0;o+16<=o1;o+=65536ull){const unsigned long long e=o+65536ull<o1?o+65536ull:o1;asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"::"l"(base+o),"r"((uint32_t)((e-o)&~15ull)):"memory");}}}
#endif
}
    return;
}
if(warp==NCW+1){
if(M1X_TIB||(b>=NRB&&!M1X_DYN))return;const int lsv=__ldg(p.ls);uint32_t m=0;if(lane<8){const int e=(__ldg(p.ids+lane)-lsv+512)&255;if(e<32)m|=1u<<e;}m=__reduce_or_sync(0xffffffffu,m);const int E=__popc(m);for(int u=0;u<E;++u){const int ex=__fns(m,0,u+1);const int qn=(128*(u+1)-1)/G+1-M1X_GEARLY,P=b<128*E?(128*E-1-b)/G+1:0;{int n=0;while(*reinterpret_cast<volatile int*>(&S.pos)<min(qn,P)){if(++n>X1_BOUND)__trap();__nanosleep(M1X_SLEEP);}}constexpr int GH=M1X_GW?1:2,GK=32/GH;for(int h=0;h<GH;++h){AB1_TS(109+h,lane==0&&E==1&&u==0);const unsigned long long*src=p.inter+((long long)ex*128+(128/GH)*h)*16;uint32_t*dst=reinterpret_cast<uint32_t*>(ibg+u*IBP+(128/GH)*h*32);int n=0;
        while (true) {  // the piece's tagged words, coalesced (16 B per lane per load), every tag checked
bool ok=true;
#pragma unroll
for(int k=0;k<GK;++k){unsigned long long v0,v1;asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];\n":"=l"(v0),"=l"(v1):"l"(src+k*64+lane*2):"memory");ok&=((v0&0xffffffff00000000ull)==tag)&&((v1&0xffffffff00000000ull)==tag);*reinterpret_cast<uint2*>(dst+k*64+lane*2)=make_uint2((uint32_t)v0,(uint32_t)v1);}if(__all_sync(0xffffffffu,ok))break;
          // not all there yet: poll word 0 of each item (64 sectors, not 256) until every item's tag shows, then reload
while(true){if(++n>X1_BOUND)__trap();__nanosleep(M1X_SLEEP);bool ok0=true;
#pragma unroll
for(int k=0;k<4/GH;++k)ok0&=(ld_relaxed(src+(lane+32*k)*16)&0xffffffff00000000ull)==tag;if(__all_sync(0xffffffffu,ok0))break;}}mbar_arrive(&S.ready[u][h]);AB1_TS(107+h,lane==0&&E==1&&u==0);if(GH==1)mbar_arrive(&S.ready[u][1]);}}
    return;
}
int le=-1;if(tid<8){const int e=(rid-rls+512)&255;if(e<32){le=e;atomicOr(&S.emask,1<<e);}}bar_c();const uint32_t emask=(uint32_t)S.emask;const int E=__popc(emask);if(le>=0)S.etw[__popc(emask&((1u<<le)-1u))]=rtw;if(tid<32&&((emask>>tid)&1u))S.exps[__popc(emask&((1u<<tid)-1u))]=tid;
#if!OKC_M1S1
STAMP(1,tid==0);
#endif
#if X1_EARLY
asm volatile("griddepcontrol.wait;\n":::"memory");
if(!fnorm)xv=__ldg(reinterpret_cast<const uint4*>(p.x)+tid);
#endif
uint2 xra=make_uint2(0u,0u),xrb=xra;if(fnorm){xra=__ldcg(reinterpret_cast<const uint2*>(p.x)+tid);xrb=__ldcg(reinterpret_cast<const uint2*>(p.x)+tid+NC);}
  if (fnorm) {  // (x2) layer_prenorm bit for bit (see x2_moe.cu)
float*RS=P;const float va[4]={__uint_as_float(xra.x<<16),__uint_as_float(xra.x&0xffff0000u),__uint_as_float(xra.y<<16),__uint_as_float(xra.y&0xffff0000u)};const float vb[4]={__uint_as_float(xrb.x<<16),__uint_as_float(xrb.x&0xffff0000u),__uint_as_float(xrb.y<<16),__uint_as_float(xrb.y&0xffff0000u)};float sa=va[0]*va[0]+va[1]*va[1]+va[2]*va[2]+va[3]*va[3];float sb=vb[0]*vb[0]+vb[1]*vb[1]+vb[2]*vb[2]+vb[3]*vb[3];
#pragma unroll
for(int o=16;o;o>>=1){sa+=__shfl_xor_sync(0xffffffffu,sa,o);sb+=__shfl_xor_sync(0xffffffffu,sb,o);}if(lane==0){RS[warp]=sa;RS[warp+NCW]=sb;}bar_c();float tt=RS[lane];
#pragma unroll
for(int o=16;o;o>>=1)tt+=__shfl_xor_sync(0xffffffffu,tt,o);const float rs=rsqrtf(tt/(float)H+p.eps);
 __nv_bfloat162 o2[4]={__floats2bfloat162_rn(va[0]*rs*nwa.x,va[1]*rs*nwa.y),__floats2bfloat162_rn(va[2]*rs*nwa.z,va[3]*rs*nwa.w),__floats2bfloat162_rn(vb[0]*rs*nwb.x,vb[1]*rs*nwb.y),__floats2bfloat162_rn(vb[2]*rs*nwb.z,vb[3]*rs*nwb.w)};*reinterpret_cast<uint2*>(xs+4*tid)=*reinterpret_cast<const uint2*>(&o2[0]);*reinterpret_cast<uint2*>(xs+4*(tid+NC))=*reinterpret_cast<const uint2*>(&o2[2]);
  } else {
*reinterpret_cast<uint4*>(xs+tid*8)=xv;}bar_c();
#if OKC_AB1XT
if(tid==0)mbar_arrive(&S.xr);
#endif
const int g8=lane>>2,t=lane&3;int slot=0,pb=0;uint32_t ph=0;bool first=true,pre=false;
auto wait_full=[&]()->const uint8_t*{if(pre){pre=false;return ring+slot*SLOT_B;}mbar_wait(&S.full[slot],ph);STAMP(2,first&&tid==0);
first=false;return ring+slot*SLOT_B;};const uint32_t zr=S.zero[0].x;auto release_dep=[&](uint32_t dep){
__syncwarp();
if(lane==0)mbar_arrive(&S.empty[slot]+(dep&zr));if(++slot==NS){slot=0;ph^=1u;}};auto release=[&](){
    __syncwarp();
if(lane==0)mbar_arrive(&S.empty[slot]);if(++slot==NS){slot=0;ph^=1u;}};auto load_frag=[&](uint32_t(&f)[CPW][8],const __nv_bfloat16*vec,int h){const uint32_t xb0=g8==0?smem_u32(vec+16*t):smem_u32(&S.zero[0]);const uint32_t xst=g8==0?128u:0u;
#pragma unroll
for(int c=0;c<CPW;++c){const uint32_t a_=xb0+(uint32_t)(h*CPS+warp*CPW+c)*xst;asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(f[c][0]),"=r"(f[c][1]),"=r"(f[c][2]),"=r"(f[c][3]):"r"(a_));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+16];\n":"=r"(f[c][4]),"=r"(f[c][5]),"=r"(f[c][6]),"=r"(f[c][7]):"r"(a_));}};auto do_a=[&](int vi){const int ei=vi>>7,ex=S.exps[ei];uint32_t xf0[CPW][8],xf1[CPW][8];load_frag(xf0,xs,0);load_frag(xf1,xs,1);uint32_t s5w[3]={0u,0u,0u},s5K=0u;float acc[4][2][4];
#pragma unroll
for(int i=0;i<4;++i)
#pragma unroll
for(int j=0;j<2;++j)acc[i][j][0]=acc[i][j][1]=acc[i][j][2]=acc[i][j][3]=0.f;
#if M1X_FPA==3&&!X1_NOCOMP
#define M1X_REL(A,D)release_dep(__float_as_uint((A)[1][0]))
#elif M1X_FPA==4
#elif M1X_FPA==5
#else
#endif
#if M1X_FPA==5
#else
#define M1X_RL [](uint32_t){}
#endif
#define M1X_A(SA){const uint8_t*sb=wait_full();const uint32_t d_=stage_mma<SA>(sb,s5w,s5K,(SA&1)?xf1:xf0,acc[SA>>1],warp,lane,M1X_RL);M1X_REL(acc[SA>>1],d_);}
M1X_A(0)M1X_A(1)M1X_A(2)M1X_A(3)M1X_A(4)M1X_A(5)M1X_A(6)M1X_A(7)
#undef M1X_A
#if!OKC_M1HE
float*pp=P+pb*PSZ;if(t==0){
#pragma unroll
for(int mt=0;mt<4;++mt){pp[(warp*4+mt)*16+g8]=acc[mt][0][0]+acc[mt][1][0];pp[(warp*4+mt)*16+g8+8]=acc[mt][0][2]+acc[mt][1][2];}}bar_c();STAMP(3,tid==0);
#endif
#ifdef M1X_NOPUB
#else
if(warp==0){
#endif
const int gm=lane>>4,r=lane&15;float gt=0.f,up=0.f;
#pragma unroll
for(int k=0;k<NCW;++k){gt+=pp[(k*4+gm)*16+r];up+=pp[(k*4+gm+2)*16+r];}const float sA=S.gsa[ex];gt*=sA;up*=sA;const float v=gt/(1.f+__expf(-gt))*up;const uint32_t bv=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v));const uint32_t hi=__shfl_down_sync(0xffffffffu,bv,1);if((lane&1)==0)st_relaxed(p.inter+((long long)ex*128+(vi&127))*16+(lane>>1),tag|(bv|(hi<<16)));
}if(tid==0)*reinterpret_cast<volatile int*>(&S.pos)=(vi-b)/G+1;
pb^=1;};int nub=0;auto load_frag_t=[&](uint32_t(&f)[CPW][8],const unsigned long long*tb,const unsigned long long*gsrc,int h)->uint32_t{uint32_t dep=0u;
#pragma unroll
for(int c=0;c<CPW;++c){const int wb=(h*CPS+warp*CPW+c)*32+8*t;unsigned long long wv[8];bool ok=true;if(g8==0){
#pragma unroll
for(int i=0;i<4;++i){const uint4 q=lds128(tb+wb+2*i);wv[2*i]=(unsigned long long)q.x|((unsigned long long)q.y<<32);wv[2*i+1]=(unsigned long long)q.z|((unsigned long long)q.w<<32);dep|=q.x;}
#pragma unroll
for(int i=0;i<8;++i)ok&=(wv[i]&0xffffffff00000000ull)==tag;int n=0;while(!ok){if(++n>X1_BOUND)__trap();__nanosleep(M1X_SLEEP);
          ok = true;
#pragma unroll
for(int i=0;i<8;++i){wv[i]=ld_relaxed(gsrc+wb+i);ok&=(wv[i]&0xffffffff00000000ull)==tag;}}
      } else {
#pragma unroll
for(int i=0;i<8;++i)wv[i]=0ull;}
#pragma unroll
for(int i=0;i<8;++i)f[c][i]=(uint32_t)wv[i];}return dep;};auto do_b=[&](int u,int rb){const int ex=S.exps[u];
 const __nv_bfloat16*vec=ibg+u*IBP;uint32_t s5w[3]={0u,0u,0u},s5K=0u;float acc[2][2][4];
#pragma unroll
for(int i=0;i<2;++i)
#pragma unroll
for(int j=0;j<2;++j)acc[i][j][0]=acc[i][j][1]=acc[i][j][2]=acc[i][j][3]=0.f;
#if OKC_AB1B&1
#else
#define AB1_RELB(A,D)M1X_REL(A,D)
#endif
#if OKC_AB1B>=2
#else
{STAMP(u==0?7:12,tid==0);uint32_t f[CPW][8];
#if M1X_TIB
#else
#ifndef M1X_NOG
mbar_wait(&S.ready[u][0],0);
#endif
load_frag(f,vec,0);
#endif
STAMP(u==0?8:13,tid==0);{const uint8_t*sb=wait_full();const uint32_t d_=stage_mma<0>(sb,s5w,s5K,f,acc[0],warp,lane,M1X_RL);AB1_RELB(acc[0],d_);}AB1_TS(101,tid==0&&E==1);{const uint8_t*sb=wait_full();const uint32_t d_=stage_mma<2>(sb,s5w,s5K,f,acc[1],warp,lane,M1X_RL);AB1_RELB(acc[1],d_);}AB1_TS(102,tid==0&&E==1);}{uint32_t f[CPW][8];
#if M1X_TIB
#else
#ifndef M1X_NOG
mbar_wait(&S.ready[u][1],0);
#endif
load_frag(f,vec,1);AB1_TS(103,tid==0&&E==1);
#endif
{const uint8_t*sb=wait_full();const uint32_t d_=stage_mma<1>(sb,s5w,s5K,f,acc[0],warp,lane,M1X_RL);AB1_RELB(acc[0],d_);}AB1_TS(104,tid==0&&E==1);{const uint8_t*sb=wait_full();const uint32_t d_=stage_mma<3>(sb,s5w,s5K,f,acc[1],warp,lane,M1X_RL);AB1_RELB(acc[1],d_);}AB1_TS(105,tid==0&&E==1);}
#endif
#if OKC_M1HE
#else
float*pp=P+pb*PSZ;if(t==0){
#pragma unroll
for(int mt=0;mt<2;++mt){pp[(warp*4+mt)*16+g8]=acc[mt][0][0]+acc[mt][1][0];pp[(warp*4+mt)*16+g8+8]=acc[mt][0][2]+acc[mt][1][2];}}bar_c();if(warp==0){
#endif:(1+w)*y,its sum of squares over the 32 rows
const int mt=lane>>4,r=lane&15;float s=0.f;
#pragma unroll
for(int k=0;k<NCW;++k)s+=pp[(k*4+mt)*16+r];
#if M1X_DYN
#else
const float a=s*S.gsb[ex]*w1r;Yv[u*32+lane]=a;
#endif
float q=a*a;
#pragma unroll
for(int o=16;o;o>>=1)q+=__shfl_xor_sync(0xffffffffu,q,o);if(lane==0)st_relaxed(p.ssg+(long long)ex*NRB+rb,tag|__float_as_uint(q));}STAMP(u==0?9:14,tid==0);pb^=1;};
#if M1X_DYN
#else
M1_WALK(b,G,E,[&](int vi){do_a(vi);},[&](int u){do_b(u,b);});
#endif
STAMP(4,tid==0);
  if (!M1X_TRIG0 && tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
if(b>=NRB||warp!=0)return;
  // ---------------- row owner, warp 0: every owner's partial sums of squares (fixed order), scale, write 32 rows
float o=0.f;for(int u=0;u<E;++u){const unsigned long long*src=p.ssg+(long long)S.exps[u]*NRB;unsigned long long v[4],av=0ull;
    bool ok;
int n=0;while(true){
#pragma unroll
for(int k=0;k<4;++k)v[k]=ld_relaxed(src+lane+32*k);
      ok = true;
#pragma unroll
for(int k=0;k<4;++k)ok&=(v[k]&0xffffffff00000000ull)==tag;
if(ok)break;if(++n>X1_BOUND)__trap();__nanosleep(M1X_SLEEP/4);}
    __syncwarp();
float s=(__uint_as_float((uint32_t)v[0])+__uint_as_float((uint32_t)v[1]))+(__uint_as_float((uint32_t)v[2])+__uint_as_float((uint32_t)v[3]));
#pragma unroll
for(int k=16;k;k>>=1)s+=__shfl_xor_sync(0xffffffffu,s,k);const float c=S.etw[u]*rsqrtf(s*(1.f/H)+1e-8f);
#if M1X_DYN
#else
o+=c*Yv[u*32+lane];
#endif
}STAMP(5,lane==0);
p.out[32*b+lane]=__float2bfloat16_rn(o);STAMP(6,lane==0);}
}  // namespace m1x
#ifndef X1_NO_HOST
#include <torch/extension.h>
static bool g_m1x_attr=false;
int64_t m1x_run(int64_t w, int64_t gsA, int64_t gsB, int64_t pw, int64_t x, int64_t ids, int64_t tw, int64_t ls,
                int64_t out, int64_t inter, int64_t ssg, int64_t gctr, int64_t grid, int64_t pdl, int64_t stream,
int64_t nw,double eps,int64_t tick,int64_t av,int64_t icnt){if(grid<m1x::NRB)return-1;if(M1X_DYN&&(!tick||!av))return-4;if(!g_m1x_attr){if(cudaFuncSetAttribute(m1x::m1x_rs,cudaFuncAttributeMaxDynamicSharedMemorySize,m1x::SMEM)!=cudaSuccess)return-2;g_m1x_attr=true;}m1x::Params p;p.w=reinterpret_cast<const uint8_t*>(w);p.gsA=reinterpret_cast<const float*>(gsA);p.gsB=reinterpret_cast<const float*>(gsB);p.pw=reinterpret_cast<const __nv_bfloat16*>(pw);p.x=reinterpret_cast<const __nv_bfloat16*>(x);p.ids=reinterpret_cast<const int*>(ids);p.tw=reinterpret_cast<const float*>(tw);p.ls=reinterpret_cast<const int*>(ls);p.out=reinterpret_cast<__nv_bfloat16*>(out);p.inter=reinterpret_cast<unsigned long long*>(inter);p.ssg=reinterpret_cast<unsigned long long*>(ssg);p.gctr=reinterpret_cast<unsigned int*>(gctr);p.nw=reinterpret_cast<const float*>(nw);p.eps=(float)eps;p.tick=reinterpret_cast<int*>(tick);p.av=reinterpret_cast<unsigned long long*>(av);p.icnt=reinterpret_cast<unsigned int*>(icnt);if(M1X_CNT&&!icnt)return-5;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)grid);cfg.blockDim=dim3(m1x::NTH);cfg.dynamicSmemBytes=m1x::SMEM;cfg.stream=reinterpret_cast<cudaStream_t>(stream);cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=pdl?1:0;cfg.attrs=at;cfg.numAttrs=1;return(int64_t)cudaLaunchKernelEx(&cfg,m1x::m1x_rs,p);}int64_t m1x_set_prof(int64_t ptr){
#if X1_PROF&&OKC_SWUPF&&OKC_M1PU
#elif X1_PROF
#elif OKC_SWUPF
const unsigned long long*q=reinterpret_cast<const unsigned long long*>(ptr);return(int64_t)cudaMemcpyToSymbol(m1x::sw_upf_desc,&q,sizeof(q));
#else
return-1;
#endif
}std::vector<int64_t> m1x_info(){cudaFuncAttributes a;cudaFuncGetAttributes(&a,m1x::m1x_rs);return{(int64_t)a.numRegs,(int64_t)a.localSizeBytes,(int64_t)m1x::SMEM,(int64_t)m1x::NS,(int64_t)m1x::NTH};}
#endif
"""
M1X_RS_EXTS= {}
M1X_RS_CPP=r'''
#include <torch/extension.h>
int64_t m1x_run(int64_t w, int64_t gsA, int64_t gsB, int64_t pw, int64_t x, int64_t ids, int64_t tw, int64_t ls,
                int64_t out, int64_t inter, int64_t ssg, int64_t gctr, int64_t grid, int64_t pdl, int64_t stream,
                int64_t nw, double eps, int64_t tick, int64_t av, int64_t icnt);
std::vector<int64_t> m1x_info();
int64_t m1x_set_prof(int64_t ptr);
'''
M1X_ITEM_A=8*16384+2*6144
M1X_BLK_B=4*16384+6144
def m1x_rs_prepare(weights,n_local=32):
 for k in ("w13_sf","w2_sf"):
  bb=weights[k][:n_local].contiguous().view(torch.uint8)
  if bool(((bb<0x08)| (bb>0x7E)).any()):
   return None
 dev=weights["w13"].device
 b0=min(int(weights["w13_sf"][:n_local].contiguous().view(torch.uint8).min()),
 int(weights["w2_sf"][:n_local].contiguous().view(torch.uint8).min()))
 full_item=8*16384+2*6144+4*18432
 exp_b=128* (M1X_ITEM_A+M1X_BLK_B)
 w=torch.empty(n_local*exp_b,dtype=torch.uint8,device=dev)
 for e in range(n_local):
  w13,s13,w2,s2=weights["w13"][e],weights["w13_sf"][e],weights["w2"][e],weights["w2_sf"][e]
  pa=x1_pack_expert(w13,s13,w2,s2,s5b0=b0)
  if pa is None:
   return None
  pa=pa.view(128,full_item)[:,:M1X_ITEM_A]
  s2u=s2.contiguous().view(torch.uint8)
  pb=x1_pack_expert(torch.cat([w2,w2],0),torch.cat([s2u,s2u],0),w2,s2,s5b0=b0)
  if pb is None:
   return None
  pb=pb.view(128,full_item)[:,:M1X_BLK_B]
  w[e*exp_b:e*exp_b+128*M1X_ITEM_A]=pa.reshape(-1)
  w[e*exp_b+128*M1X_ITEM_A:(e+1)*exp_b]=pb.reshape(-1)
  del pa,pb
 return {"w":w,"gsA": (weights["w13_gs"][:n_local].float()*2.0**62).contiguous(),
 "gsB": (weights["w2_gs"][:n_local].float()*2.0**62).contiguous(),
 "pw":weights["post_expert_norm"].to(torch.bfloat16).contiguous(),
 "inter":torch.zeros(32*128*16,dtype=torch.int64,device=dev),
 "ssg":torch.zeros(32*128,dtype=torch.int64,device=dev),
 "gctr":torch.zeros(4,dtype=torch.int32,device=dev),
 "tick":torch.zeros(4,dtype=torch.int32,device=dev),
 "av":torch.zeros(32*128*32,dtype=torch.int64,device=dev),
 "icnt":torch.zeros(128,dtype=torch.int32,device=dev),
 "grid":torch.cuda.get_device_properties(dev).multi_processor_count,
 "defs": (f"-DX1_S5B0={b0}",)}
def m1x_rs_ext(defs=()):
 key=tuple(defs)
 if key not in M1X_RS_EXTS:
  from torch.utils.cpp_extension import load_inline
  import hashlib
  tag=hashlib.md5(("|".join(key)+_M1X_RS_CU).encode()).hexdigest()[:10]
  M1X_RS_EXTS[key]=load_inline(name=f"m1x_rs_{tag}",cpp_sources=M1X_RS_CPP,cuda_sources=_M1X_RS_CU,
 functions=["m1x_run","m1x_info","m1x_set_prof"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a",
 "-lineinfo",*key],verbose=False)
 return M1X_RS_EXTS[key]
def m1x_rs_run(xn,ids,tw,ls,st,ext,pdl=0,out=None,nw=None,eps=0.0):
 assert xn.shape[0]==1
 if out is None:
  out=torch.empty((1,4096),dtype=torch.bfloat16,device=xn.device)
 rc=ext.m1x_run(st["w"].data_ptr(),st["gsA"].data_ptr(),st["gsB"].data_ptr(),st["pw"].data_ptr(),
 xn.data_ptr(),ids.data_ptr(),tw.data_ptr(),ls.data_ptr(),out.data_ptr(),st["inter"].data_ptr(),
 st["ssg"].data_ptr(),st["gctr"].data_ptr(),st["grid"],pdl,torch.cuda.current_stream().cuda_stream,
 nw.data_ptr()if nw is not None else 0,float(eps),st["tick"].data_ptr(),st["av"].data_ptr(),
 st["icnt"].data_ptr())
 assert rc==0, f"m1x_run rc={rc}"
 return out
M1X_RS_ON=True
M1X_RS_REPLACE=True
if M1X_RS_REPLACE:
 X1_TOKENS= ()
M1X_RS_DEFS= ("-DX1_NS=4","-DX1_EARLY=1","-DM1X_FPA=3","-DM1X_SLEEP=50","-DM1X_TRIG0=1","-DOKC_M1W1=1","-DOKC_M1FC=1","-DOKC_AB1XT=2")
M1X_RS_BUILDS= [M1X_RS_DEFS]
_M1XRS_PRE= []
_M1XRS_ST= []
_M1XRS_OK= []
_M1XRS_NORM_OK= []
_M1XRS_CUR= [M1X_RS_DEFS if M1X_RS_ON else None]
_m1xrs_prebuild_prod=_prebuild
def _m1xrs_defs(base):
 return tuple(base)+tuple(_M1XRS_PRE)
def _prebuild():
 import threading
 err= []
 def job():
  try:
   for d in M1X_RS_BUILDS:
    m1x_rs_ext(_m1xrs_defs(d))
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)if _M1XRS_PRE else None
 if th:
  th.start()
 _m1xrs_prebuild_prod()
 if th:
  th.join()
 if err:
  pass
  _M1XRS_PRE.clear()
def _m1xrs_selftest(state):
 pnw=state.get("pre_norm_w")
 rs=_M1XRS_ST[0]
 dev=rs["w"].device
 if _X1_ST:
  st,ext2=_X1_ST[0],x1_ext(1,X1_EXTRA[1]+_X1_ST[0]["defs"])
  refrun=lambda xn,i,w_,ls_:x1_run(xn,i,w_,ls_,st,ext=ext2,pdl=0)
 else:
  refrun=lambda xn,i,w_,ls_:_m1xrs_vj_run_prod(xn,i,w_,ls_,_VJ_ST[0])
 g=torch.Generator(device=dev).manual_seed(4242)
 ls=torch.zeros(1,dtype=torch.int32,device=dev)
 worst,wf,det=0.0,0.0,True
 for trial in range(8):
  x= (torch.randn((1,4096),generator=g,device=dev)* (0.01,1.0,30.0,3.0)[trial%4]).to(torch.bfloat16)
  ids=torch.randperm(64 if trial<6 else 256,generator=g,device=dev)[:8].to(torch.int32).view(1,8)
  tw=torch.rand((1,8),generator=g,device=dev).float()
  for d in M1X_RS_BUILDS:
   ext=m1x_rs_ext(_m1xrs_defs(d))
   a=refrun(x,ids,tw,ls)
   b=m1x_rs_run(x,ids,tw,ls,rs,ext)
   b2=m1x_rs_run(x,ids,tw,ls,rs,ext)
   det&=bool(torch.equal(b,b2))
   worst=max(worst,float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-30))
 if float(a.float().norm())>0 else float(b.float().norm()))
   if pnw is not None and pnw.dtype==torch.float32 and pnw.numel()==4096:
    a=refrun(_vj_prenorm(x,pnw,RMS_EPS,0),ids,tw,ls)
    b=m1x_rs_run(x,ids,tw,ls,rs,ext,nw=pnw,eps=RMS_EPS)
    wf=max(wf,float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-30))
 if float(a.float().norm())>0 else float(b.float().norm()))
 torch.cuda.synchronize()
 ok=worst<2e-3 and wf<2e-3 and det
 _M1XRS_NORM_OK.clear()
 if ok and wf>0.0:
  _M1XRS_NORM_OK.append(True)
 pass
 return ok
_m1xrs_prepare_prod=prepare
def prepare(weights):
 cuda=weights["w13"].is_cuda
 if cuda and not _M1XRS_ST:
  b0=min(int(weights["w13_sf"][:32].contiguous().view(torch.uint8).min()),
 int(weights["w2_sf"][:32].contiguous().view(torch.uint8).min()))
  _M1XRS_PRE[:]= [f"-DX1_S5B0={b0}"]
 state=_m1xrs_prepare_prod(weights)
 if cuda and not _M1XRS_ST and _M1XRS_PRE and (_X1_ST or M1X_RS_REPLACE):
  t=time.time()
  try:
   rs=m1x_rs_prepare({k:weights[k]for k in ("w13","w13_sf","w13_gs","w2","w2_sf","w2_gs",
 "post_expert_norm")})
   if rs is not None:
    rs["defs"]=tuple(_M1XRS_PRE)
    _M1XRS_ST.append(rs)
    for d in M1X_RS_BUILDS:
     m1x_rs_ext(_m1xrs_defs(d))
    _M1XRS_OK.clear()
    if _m1xrs_selftest(state):
     _M1XRS_OK.append(True)
   pass
  except Exception as exc:
   _M1XRS_ST.clear()
   _M1XRS_OK.clear()
   pass
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
 return state
def _m1xrs_ext_cur():
 return m1x_rs_ext(_m1xrs_defs(_M1XRS_CUR[0]))if (_M1XRS_OK and _M1XRS_CUR[0]is not None)else None
_m1xrs_vj_run_prod=vj_run
def vj_run(xn,ids,tw,ls,vst):
 if xn.shape[0]==1:
  ext=_m1xrs_ext_cur()
  if ext is not None:
   return m1x_rs_run(xn.contiguous(),ids.to(torch.int32).contiguous(),tw.to(torch.float32).contiguous(),ls,
 _M1XRS_ST[0],ext,pdl=1)
 return _m1xrs_vj_run_prod(xn,ids,tw,ls,vst)
_m1xrs_lmoe_prod=_lmoe
def _lmoe(x,topk_ids,topk_weights,state,local_start=None,pre_norm=None,nws_pdl=False,aligned=None,
 early=True,prenorm_pdl=1,ef=False,nws2=0):
 if (x.shape[0]==1 and pre_norm is not None and prenorm_pdl==1 and pre_norm[0].dtype==torch.float32
 and _M1XRS_NORM_OK):
  ext=_m1xrs_ext_cur()
  if ext is not None:
   return m1x_rs_run(x.contiguous(),topk_ids.to(torch.int32).contiguous(),
 topk_weights.to(torch.float32).contiguous(),_vj_ls(local_start,x.device),_M1XRS_ST[0],
 ext,pdl=1,nw=pre_norm[0],eps=pre_norm[1])
 return _m1xrs_lmoe_prod(x,topk_ids,topk_weights,state,local_start,pre_norm,nws_pdl,aligned,early,
 prenorm_pdl,ef,nws2)
_TL_CU=r"""// qc_kernel<CL>: the unpooler slice at 1 token (qgp.cu's all-in-flight GEMV, 4 rows x 256 CTAs, 2 CTAs an SM) that
//   epilogue). The CTAs of a cluster of CL share the epilogue: CTA rank q loads only columns [q 4096/CL, ...) of every
//   local route (one round trip), v = y * (gsB_e * (1 + post_expert_norm)), per-warp sums of squares -> the CTA's
//   partial pushed into every cluster CTA's shared memory -> cluster barrier -> c_r = tw_r * rsqrt(mean(v_r^2) + 1e-8)
//   (x1's formula) -> x = bf16(sum_r c_r v_r) for its columns, pushed into every cluster CTA's x buffer -> cluster
// b2s_kernel<G, PRE>: lg_glue.cu boundary_kernel<1, 512> (the post-FFN residual boundary) with each row split over G
//   CTAs: every CTA computes the whole row (same sums as boundary_kernel) but stores only columns [blockIdx.y 8192/G, ...) of
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace tl_tail{__device__ __forceinline__ void griddep_wait(){asm volatile("griddepcontrol.wait;\n":::"memory");}
__device__ __forceinline__ void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar,int count){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}__device__ __forceinline__ void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");}__device__ __forceinline__ void mbar_wait(uint32_t bar,uint32_t parity){uint32_t ok=0;
  do {
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");}while(!ok);}__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(bytes),"r"(bar):"memory");}__device__ __forceinline__ void cl_arrive_relaxed(){asm volatile("barrier.cluster.arrive.relaxed.aligned;\n":::"memory");}__device__ __forceinline__ void cl_arrive(){asm volatile("barrier.cluster.arrive.release.aligned;\n":::"memory");}__device__ __forceinline__ void cl_wait(){asm volatile("barrier.cluster.wait.acquire.aligned;\n":::"memory");}__device__ __forceinline__ uint32_t cl_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}__device__ __forceinline__ uint32_t mapa(uint32_t a,uint32_t rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(r):"r"(a),"r"(rank));return r;}__device__ __forceinline__ void st_cl_f32(uint32_t a,float v){asm volatile("st.shared::cluster.f32 [%0], %1;"::"r"(a),"f"(v):"memory");}__device__ __forceinline__ void st_cl_b32(uint32_t a,uint32_t v){asm volatile("st.shared::cluster.b32 [%0], %1;"::"r"(a),"r"(v):"memory");}__device__ __forceinline__ void st_cl_v2(uint32_t a,uint32_t v0,uint32_t v1){asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};"::"r"(a),"r"(v0),"r"(v1):"memory");}__device__ __forceinline__ void st_cl_b16(uint32_t a,unsigned short v){asm volatile("st.shared::cluster.b16 [%0], %1;"::"r"(a),"h"(v):"memory");}
#if TL_QC
struct QcArgs{const float*y;const int*cnt;const int*ids;const float*tw;const int*ls;const float*gsB;const __nv_bfloat16*pw;};constexpr int QROWS=4,QNTH=512,QK=4096,QRPS=2;template<int CL>__global__ void __launch_bounds__(QNTH+32,2)qc_kernel(const uint8_t*__restrict__ L,const uint32_t*__restrict__ Q,const int4*__restrict__ etab,int pmax, __nv_bfloat16*out,uint32_t rb,float scale,int pdl,QcArgs qa){constexpr int ROWS=QROWS,NTH=QNTH,K=QK,RPS=QRPS;constexpr int TPR=K/16,RG=NTH/TPR,NS=ROWS/RPS,WPR=TPR/32,RPG=ROWS/RG;constexpr uint32_t LB=RPS*K,QB=RPS*K/2,SB=LB+QB;constexpr int SLICE=K/CL,EPT=SLICE/NTH,NW=NTH/32;static_assert(EPT==1||EPT==2||EPT==4,"qc: CL in {2, 4, 8}");extern __shared__ __align__(128)uint8_t smem[];__shared__ __align__(8)uint64_t bars[NS];__shared__ float red[ROWS][WPR+1];
  __shared__ __align__(16) __nv_bfloat16 xs[K];  // this kernel's x (the MoE output), filled by the whole cluster
__shared__ __align__(16)float rsl[8][NW];
  __shared__ __align__(16) float rcl[8][CL];     // per-CTA partials [route][cluster rank], pushed by every rank
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;const int r0=blockIdx.x*ROWS;const uint32_t cr=cl_rank();const uint32_t sb=static_cast<uint32_t>(__cvta_generic_to_shared(smem));const uint32_t b0=static_cast<uint32_t>(__cvta_generic_to_shared(bars));
  if (tid == 0) {
#pragma unroll
for(int s=0;s<NS;s++)mbar_init(b0+8*s,1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
for(int s=0;s<NS;s++){const size_t row=static_cast<size_t>(r0+s*RPS);mbar_expect_tx(b0+8*s,SB);bulk_g2s(sb+s*SB,L+row*K,LB,b0+8*s);bulk_g2s(sb+s*SB+LB,Q+row*(K/8),QB,b0+8*s);}}
  cl_arrive_relaxed();  // (every CTA of the cluster has started once the matching wait returns)
if((pdl&4)||!(pdl&1))griddep_trigger();
__syncthreads();
if(warp==NW){const int4*tb=etab+static_cast<size_t>(blockIdx.x)*pmax;const int cnt=__ldg(&tb[0].x);const int4 e0=1+lane<=cnt&&1+lane<pmax?__ldg(&tb[1+lane]):make_int4(-1,0,0,0);cl_wait();cl_arrive();cl_wait();cl_arrive();cl_wait();float ec[ROWS];
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]=0.f;int4 e=e0;
#pragma unroll 1
for(int i0=0;i0<cnt;i0+=32){if(i0){const int i=1+i0+lane;e=i<=cnt&&i<pmax?__ldg(&tb[i]):make_int4(-1,0,0,0);}if(e.x>=0){const float xv=__bfloat162float(xs[e.x&0xffff]);const float c=fmaf(xv,__int_as_float(e.y),-xv*__int_as_float(e.z));
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]+=(e.x>>16)==r?c:0.f;}}
#pragma unroll
for(int r=0;r<ROWS;r++){float v=ec[r];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);if(lane==0)red[r][WPR]=v;}
    __syncthreads();
    return;
}const int n0=static_cast<int>(cr)*SLICE+EPT*tid;float w1[EPT];
#pragma unroll
for(int e=0;e<EPT;e++)w1[e]=1.f+__bfloat162float(qa.pw[n0+e]);int rid=0,rls=0;float rtw=0.f,rsc=0.f;if(lane<8){rid=__ldg(qa.ids+lane);rls=__ldg(qa.ls);rtw=__ldg(qa.tw+lane);}const int le=(rid-rls+512)&255;const bool loc=lane<8&&le<32;if(loc)rsc=__ldg(qa.gsB+le);const uint32_t rm=__ballot_sync(0xffffffffu,loc);const int gb=__ldcg(qa.cnt+2)&1;
  if (pdl & 1) {
    griddep_wait();
if(!(pdl&4))griddep_trigger();}const float*yb=qa.y+(gb?80*K:0)+n0;float a[8][EPT];
#pragma unroll
for(int r=0;r<8;r++){if((rm>>r)&1u){const float*p=yb+r*K;if constexpr(EPT==4){const float4 v=__ldcg(reinterpret_cast<const float4*>(p));a[r][0]=v.x;a[r][1]=v.y;a[r][2]=v.z;a[r][3]=v.w;}else if constexpr(EPT==2){const float2 v=__ldcg(reinterpret_cast<const float2*>(p));a[r][0]=v.x;a[r][1]=v.y;
      } else {
a[r][0]=__ldcg(p);}
    } else {
#pragma unroll
for(int e=0;e<EPT;e++)a[r][e]=0.f;}}float sr[8];
#pragma unroll
for(int r=0;r<8;r++){const float sc=__shfl_sync(0xffffffffu,rsc,r);sr[r]=0.f;
#pragma unroll
for(int e=0;e<EPT;e++){a[r][e]*=sc*w1[e];sr[r]+=a[r][e]*a[r][e];}}
#pragma unroll
for(int o=16;o;o>>=1)
#pragma unroll
for(int r=0;r<8;r++)if((rm>>r)&1u)sr[r]+=__shfl_xor_sync(0xffffffffu,sr[r],o);if(lane==0){
#pragma unroll
for(int r=0;r<8;r++)if((rm>>r)&1u)rsl[r][warp]=sr[r];}asm volatile("bar.sync 3, %0;"::"r"(NTH):"memory");
  cl_wait();  // every cluster CTA has started (its shared memory exists)
if(tid<8*CL){const int r=tid/CL,d=tid%CL;if((rm>>r)&1u){float s=0.f;
#pragma unroll
for(int k=0;k<NW/4;k++){const float4 v4=*reinterpret_cast<const float4*>(&rsl[r][4*k]);s+=(v4.x+v4.y)+(v4.z+v4.w);}st_cl_f32(mapa(static_cast<uint32_t>(__cvta_generic_to_shared(&rcl[r][cr])),d),s);}}cl_arrive();cl_wait();float o[EPT];
#pragma unroll
for(int e=0;e<EPT;e++)o[e]=0.f;
#pragma unroll
for(int r=0;r<8;r++){const float tw=__shfl_sync(0xffffffffu,rtw,r);if((rm>>r)&1u){float s=0.f;
#pragma unroll
for(int q=0;q<CL;q++)s+=rcl[r][q];const float c=tw*rsqrtf(s*(1.f/K)+1e-8f);
#pragma unroll
for(int e=0;e<EPT;e++)o[e]+=c*a[r][e];}}{const uint32_t xa=static_cast<uint32_t>(__cvta_generic_to_shared(xs+n0));if constexpr(EPT==4){
 __nv_bfloat162 p0=__floats2bfloat162_rn(o[0],o[1]),p1=__floats2bfloat162_rn(o[2],o[3]);const uint32_t u0=*reinterpret_cast<uint32_t*>(&p0),u1=*reinterpret_cast<uint32_t*>(&p1);
#pragma unroll
for(int d=0;d<CL;d++)st_cl_v2(mapa(xa,d),u0,u1);}else if constexpr(EPT==2){
 __nv_bfloat162 p0=__floats2bfloat162_rn(o[0],o[1]);const uint32_t u0=*reinterpret_cast<uint32_t*>(&p0);
#pragma unroll
for(int d=0;d<CL;d++)st_cl_b32(mapa(xa,d),u0);
    } else {
 __nv_bfloat16 h=__float2bfloat16(o[0]);const unsigned short u=*reinterpret_cast<unsigned short*>(&h);
#pragma unroll
for(int d=0;d<CL;d++)st_cl_b16(mapa(xa,d),u);}}cl_arrive();cl_wait();
  // ---- qgp's GEMV (NSL == NS: every stage in flight), x from xs
const int g=tid/TPR,t=tid%TPR,wg=t>>5;float xf[16];{const uint4*xp=reinterpret_cast<const uint4*>(xs+16*t);const uint4 xa=xp[0],xb=xp[1];const uint32_t w8[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
#pragma unroll
for(int e=0;e<8;e++){xf[2*e]=__uint_as_float(w8[e]<<16);xf[2*e+1]=__uint_as_float(w8[e]&0xFFFF0000u);}}float acc[RPG];
#pragma unroll
for(int j=0;j<RPG;j++){const int r=j*RG+g,s=r/RPS,rr=r%RPS;mbar_wait(b0+8*s,0);const uint4 l4v=*reinterpret_cast<const uint4*>(smem+s*SB+rr*K+16*t);const uint2 q2v=*reinterpret_cast<const uint2*>(smem+s*SB+LB+rr*(K/2)+8*t);const uint32_t l4[4]={l4v.x,l4v.y,l4v.z,l4v.w};const uint32_t q2[2]={q2v.x,q2v.y};float v=0.f;
#pragma unroll
for(int h=0;h<2;h++){const uint32_t q=q2[h];const uint32_t ha=(q&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(q,q,4)&0x87878787u)|rb;const uint32_t p[4]={__byte_perm(l4[2*h],ha,0x5140),__byte_perm(l4[2*h],ha,0x7362),__byte_perm(l4[2*h+1],hb,0x5140),__byte_perm(l4[2*h+1],hb,0x7362)};const float*xg=xf+8*h;
#pragma unroll
for(int i=0;i<4;i++){v=fmaf(__uint_as_float(p[i]<<16),xg[2*i],v);v=fmaf(__uint_as_float(p[i]&0xFFFF0000u),xg[2*i+1],v);}}acc[j]=v;}
#pragma unroll
for(int j=0;j<RPG;j++){float v=acc[j];
#pragma unroll
for(int o2=16;o2>0;o2>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o2);if(lane==0)red[j*RG+g][wg]=v;}
  __syncthreads();
if(tid<ROWS){float v=0.f;
#pragma unroll
for(int w=0;w<WPR;w++)v+=red[tid][w];out[r0+tid]=__float2bfloat16(v*scale+red[tid][WPR]);}}
#endif  // TL_QC
// ---------------------------------------------------------------- boundary 2, rows split over G CTAs
__device__ __forceinline__ float bf16_round(float v){return __bfloat162float(__float2bfloat16(v));}__device__ __forceinline__ float bf_lo(uint32_t u){return __uint_as_float(u<<16);}__device__ __forceinline__ float bf_hi(uint32_t u){return __uint_as_float(u&0xffff0000u);}__device__ __forceinline__ uint32_t pack_bf2(float a,float b){
 __nv_bfloat162 v=__floats2bfloat162_rn(a,b);return*reinterpret_cast<uint32_t*>(&v);}template<int THREADS>__device__ __forceinline__ float block_sum(float v,float*red){
#pragma unroll
for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  __syncthreads();
if(lane==0)red[warp]=v;
  __syncthreads();
float t=lane<THREADS/32?red[lane]:0.f;
#pragma unroll
for(int o=16;o;o>>=1)t+=__shfl_xor_sync(0xffffffffu,t,o);return t;}
// pdl bits as boundary_kernel: 1 = programmatic dependent (wait before reading the branch); 2 = the stream row loads
template<int G,int PRE>__global__ void __launch_bounds__(512)b2s_kernel(const __nv_bfloat16*__restrict__ branch,int nb,const float*__restrict__ stream,float*__restrict__ new_stream, __nv_bfloat16*__restrict__ out,const __nv_bfloat16*__restrict__ post_w,const __nv_bfloat16*__restrict__ pre_w,const float*__restrict__ alpha,const float*__restrict__ beta,float post_eps,float pre_eps,int pdl,int*__restrict__ flip){constexpr int THREADS=512,H=8192,CH=H/(4*THREADS);constexpr int SL=H/G;__shared__ float red[32];if(pdl&4)griddep_trigger();const int row=blockIdx.x,tid=threadIdx.x,gy=blockIdx.y;const size_t base=static_cast<size_t>(row)*H;float4 al[CH],be[CH],s[CH];uint2 pw[CH],qw[CH];
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;al[c]=__ldg(reinterpret_cast<const float4*>(alpha+i));be[c]=__ldg(reinterpret_cast<const float4*>(beta+i));if(((c*THREADS+tid)*4)/SL==gy)pw[c]=__ldg(reinterpret_cast<const uint2*>(pre_w+i));if(c*THREADS*4<nb)qw[c]=__ldg(reinterpret_cast<const uint2*>(post_w+i));
    if (pdl & 2) s[c] = __ldcg(reinterpret_cast<const float4*>(stream + base + i));
}int fv=0;const bool flipper=flip!=nullptr&&row==0&&gy==0&&tid==0;if(flipper)fv=__ldcg(flip);if(PRE&&(pdl&2)){
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(i/SL==gy&&i>=nb)*reinterpret_cast<float4*>(new_stream+base+i)=make_float4(al[c].x*s[c].x,al[c].y*s[c].y,al[c].z*s[c].z,al[c].w*s[c].w);}}
  if (pdl & 1) {
    griddep_wait();
if(!(pdl&4))griddep_trigger();}if(flipper)*flip=(fv&1)^1;float b[CH][4];float ss=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(!(pdl&2))s[c]=__ldcg(reinterpret_cast<const float4*>(stream+base+i));uint2 r=make_uint2(0u,0u);if(i<nb)r=__ldcg(reinterpret_cast<const uint2*>(branch+static_cast<size_t>(row)*nb+i));b[c][0]=bf_lo(r.x);b[c][1]=bf_hi(r.x);b[c][2]=bf_lo(r.y);b[c][3]=bf_hi(r.y);if(c*THREADS*4<nb){b[c][0]=bf16_round(b[c][0]*bf_lo(qw[c].x));b[c][1]=bf16_round(b[c][1]*bf_hi(qw[c].x));b[c][2]=bf16_round(b[c][2]*bf_lo(qw[c].y));b[c][3]=bf16_round(b[c][3]*bf_hi(qw[c].y));}
#pragma unroll
for(int j=0;j<4;j++)ss+=b[c][j]*b[c][j];}const float r1=rsqrtf(block_sum<THREADS>(ss,red)/H+post_eps);float ns[CH][4];float ss2=0.f;
#pragma unroll
for(int c=0;c<CH;c++){const float sv[4]={s[c].x,s[c].y,s[c].z,s[c].w};const float av[4]={al[c].x,al[c].y,al[c].z,al[c].w};const float bv[4]={be[c].x,be[c].y,be[c].z,be[c].w};
#pragma unroll
for(int j=0;j<4;j++){ns[c][j]=av[j]*sv[j]+bv[j]*bf16_round(b[c][j]*r1);ss2+=ns[c][j]*ns[c][j];}const int i=(c*THREADS+tid)*4;if(i/SL==gy&&!(PRE&&(pdl&2)&&i>=nb))
      *reinterpret_cast<float4*>(new_stream + base + i) = make_float4(ns[c][0], ns[c][1], ns[c][2], ns[c][3]);
}const float r2=rsqrtf(block_sum<THREADS>(ss2,red)/H+pre_eps);
#pragma unroll
for(int c=0;c<CH;c++){const int i=(c*THREADS+tid)*4;if(i/SL!=gy)continue;uint2 o;o.x=pack_bf2(ns[c][0]*r2*bf_lo(pw[c].x),ns[c][1]*r2*bf_hi(pw[c].x));o.y=pack_bf2(ns[c][2]*r2*bf_lo(pw[c].y),ns[c][3]*r2*bf_hi(pw[c].y));
    *reinterpret_cast<uint2*>(out + base + i) = o;
}}template<typename K,typename...Args>int64_t launch_ex(K kernel,dim3 grid,int threads,int smem,cudaStream_t st,bool pdl,int cluster,Args...args){cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=dim3(threads);cfg.dynamicSmemBytes=smem;cfg.stream=st;
  cudaLaunchAttribute attr[2];
int n=0;if(pdl){attr[n].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[n].val.programmaticStreamSerializationAllowed=1;n++;}if(cluster>1){attr[n].id=cudaLaunchAttributeClusterDimension;attr[n].val.clusterDim.x=cluster;attr[n].val.clusterDim.y=1;attr[n].val.clusterDim.z=1;n++;}cfg.attrs=attr;cfg.numAttrs=n;const cudaError_t err=cudaLaunchKernelEx(&cfg,kernel,args...);return err==cudaSuccess?0:1000+static_cast<int64_t>(err);}
}  // namespace tl_tail
#if TL_QC
// The fused unpooler slice at 1 token: L / Q / etab = qg_pack(unpooler[:1024], 4) (qgp's pack), out [1, 1024] bf16.
int64_t tl_qc(int64_t L,int64_t Q,int64_t etab,int64_t pmax,int64_t out,int64_t stream,int64_t rb,double scale,int64_t pdl,int64_t cl,int64_t y,int64_t cnt,int64_t ids,int64_t tw,int64_t ls,int64_t gsb,int64_t pw){using namespace tl_tail;QcArgs qa;qa.y=reinterpret_cast<const float*>(y);qa.cnt=reinterpret_cast<const int*>(cnt);qa.ids=reinterpret_cast<const int*>(ids);qa.tw=reinterpret_cast<const float*>(tw);qa.ls=reinterpret_cast<const int*>(ls);qa.gsB=reinterpret_cast<const float*>(gsb);qa.pw=reinterpret_cast<const __nv_bfloat16*>(pw);const int smem=QROWS*(QK+QK/2);const dim3 grid(1024/QROWS);cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define OKC_QC(C) \
 if(cl==C){ \
 auto kern=qc_kernel<C>; \
 static bool attr_set=false; \
 if(!attr_set){ \
 const cudaError_t ae=cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem); \
 if(ae!=cudaSuccess)return 1000+static_cast<int64_t>(ae); \
 attr_set=true; \
 } \
 return launch_ex(kern,grid,QNTH+32,smem,st,(pdl&1)!=0,C,reinterpret_cast<const uint8_t*>(L), \
 reinterpret_cast<const uint32_t*>(Q),reinterpret_cast<const int4*>(etab),static_cast<int>(pmax), \
 reinterpret_cast<__nv_bfloat16*>(out),static_cast<uint32_t>(rb),static_cast<float>(scale), \
static_cast<int>(pdl),qa); \
 }
OKC_QC(2)OKC_QC(4)OKC_QC(8)
#undef OKC_QC
return 1;}
#else
int64_t tl_qc(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t){return 1;}
#endif
int64_t tl_b2s(int64_t branch,int64_t nb,int64_t stream_in,int64_t new_stream,int64_t out,int64_t post_w,int64_t pre_w,int64_t alpha,int64_t beta,double post_eps,double pre_eps,int64_t rows,int64_t g,int64_t pre,int64_t pdl,int64_t flip,int64_t stream){using namespace tl_tail;if(nb%4||nb>8192||rows<=0)return 2;cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
#define OKC_B2(GG,PP) \
 if(g==GG&&pre==PP) \
 return launch_ex(b2s_kernel<GG,PP>,dim3(static_cast<unsigned>(rows),GG),512,0,st,(pdl&1)!=0,1, \
 reinterpret_cast<const __nv_bfloat16*>(branch),static_cast<int>(nb), \
reinterpret_cast<const float*>(stream_in),reinterpret_cast<float*>(new_stream), \
 reinterpret_cast<__nv_bfloat16*>(out),reinterpret_cast<const __nv_bfloat16*>(post_w), \
 reinterpret_cast<const __nv_bfloat16*>(pre_w),reinterpret_cast<const float*>(alpha), \
reinterpret_cast<const float*>(beta),static_cast<float>(post_eps),static_cast<float>(pre_eps), \
 static_cast<int>(pdl),reinterpret_cast<int*>(flip));
OKC_B2(1,0)OKC_B2(2,0)OKC_B2(4,0)OKC_B2(1,1)OKC_B2(2,1)OKC_B2(4,1)OKC_B2(8,1)OKC_B2(16,1)
#undef OKC_B2
return 1;}
"""
TL_CFG= {'qc':0,'b2g':4,'b2pre':1,'b2rows':1,'s8t':1,'u8pf':None}
TL_EXTRA_CFGS= []
_TL_OVR= [None]
_TL_EXT= {}
_TL_OK= {}
_TL_PEND= [None]
_TL_FLIP= [False]
_TL_JOIN= [None]
_TL_BUF= [None]
_TL_ERR= []
def _tl_cfg():
 return TL_CFG if _TL_OVR[0]is None else dict(TL_CFG,**_TL_OVR[0])
def _tl_all_cfgs():
 return [TL_CFG]+ [dict(TL_CFG,**c)for c in TL_EXTRA_CFGS]
def _tl_x1_ext():
 pass
def _tl_ext():
 if "tl" not in _TL_EXT:
  import hashlib
  import re
  from torch.utils.cpp_extension import load_inline
  decl="\n".join(re.search(r"int64_t %s\([^)]*\)"%f,_TL_CU).group(0)+";" for f in ("tl_qc","tl_b2s"))
  qc=any(c.get("qc")for c in _tl_all_cfgs())
  _TL_EXT["tl"]=load_inline(name=f"tl_tail{int(qc)}_" +hashlib.sha256(_TL_CU.encode()).hexdigest()[:12],
 cpp_sources=decl,cuda_sources=_TL_CU,functions=["tl_qc","tl_b2s"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a",
 f"-DTL_QC={int(qc)}"])
 return _TL_EXT["tl"]
def _tl_need():
 cs=_tl_all_cfgs()
 return any(c.get("qc")for c in cs),any(c.get("qc")or c.get("b2g",1)>1 or c.get("b2pre")for c in cs)
_tl_pj_src_prod=_pj_src
def _pj_src():
 src=_tl_pj_src_prod()
 for a,b in (("float* __restrict__ part, int* __restrict__ rcnt, int pdl) {\n",
 "float* __restrict__ part, int* __restrict__ rcnt, int pdl) {\n  const bool tl_early = pdl >= 256;  // (tl)\n"
 "  pdl &= 255;\n"),
 ('  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here\n',
 '  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here\n'
 '  if (pdl && tl_early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // (tl)\n'),
 ('  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue\n',
 '  if (pdl && !tl_early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue\n')):
  assert src.count(a)==1, ("tl: sk2 source",a[:60])
  src=src.replace(a,b)
 return src
def _tl_pj_ext():
 return _pj_ext()
_tl_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def run(fn):
  try:
   fn()
  except Exception as exc:
   err.append(exc)
 nx,nt=_tl_need()
 jobs= ([_tl_x1_ext]if nx and X1_TOKENS and 1 in X1_TOKENS else [])+ ([_tl_ext]if nt else [])
 ths= [threading.Thread(target=run,args=(j,))for j in jobs]
 for th in ths:
  th.start()
 _tl_prebuild_prod()
 for th in ths:
  th.join()
 if err:
  _TL_ERR.append(err[0])
  pass
def _tl_qc_run(state,ids,tw,ls,cl,pdl):
 pass
def _tl_x1_launch(xin,ids,tw,ls,nw=None,eps=0.0,pdl=1):
 pass
def _tl_pj_run(x,pdl):
 ci,stream,tab,pmax,b4,n_rows,k=_PJ_ST[("unpooler",8)]
 x=x.contiguous()
 m=x.shape[0]
 out=torch.empty((m,n_rows),dtype=torch.bfloat16,device=x.device)
 ext=_tl_pj_ext()
 ext.sk2_set_pdl(_tl_cfg().get("s8n",PJ_PDL_N)+256 if pdl else 0)
 ext.sk2(stream,x,out,tab,pmax,b4,m,n_rows,k,ci,8,0,_PJ_ST["dummy"])
 return out
def _tl_flip_eager():
 c=_X1_ST[0]["cnt"]
 c[2:3].copy_(torch.bitwise_xor(torch.bitwise_and(c[2:3],1),1))
def _tl_b2s_run(branch,stream,state,pdl,g,pre,flip):
 rows=stream.shape[0]
 stream=stream.contiguous()
 branch=branch.contiguous()
 bufs=_TL_BUF[0]
 _TL_BUF[0]=None
 if bufs is not None and bufs[1].shape[0]==rows:
  out,new=bufs
 else:
  assert not pre or not (torch.cuda.is_current_stream_capturing()or _TL_IN_CALL[0]),"tl: b2pre without its early buffers"
  out=torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
  new=torch.empty((rows,HIDDEN),dtype=torch.float32,device=stream.device)
 post_w,pre_w,alpha,beta,post_eps,pre_eps=state["lb"][1]
 fp=_X1_ST[0]["cnt"].data_ptr()+8 if flip else 0
 rc=_tl_ext().tl_b2s(branch.data_ptr(),branch.shape[1],stream.data_ptr(),new.data_ptr(),out.data_ptr(),
 post_w.data_ptr(),pre_w.data_ptr(),alpha.data_ptr(),beta.data_ptr(),post_eps,pre_eps,
 rows,g,pre,pdl,fp,torch.cuda.current_stream().cuda_stream)
 assert rc==0, f"tl_b2s rc={rc}"
 return out,new
def _tl_prepare(state):
 _TL_OK.clear()
 dev=state["unpooler"].device
 g=torch.Generator(device=dev).manual_seed(4242)
 log= []
 cs=_tl_all_cfgs()
 b2s=sorted({(c.get("b2g",1),c.get("b2pre",0))for c in cs}| ({(1,0)}if any(c.get("qc")for c in cs)else set()))
 if any(c.get("qc")or c.get("b2g",1)>1 or c.get("b2pre")for c in cs):
  for (bg,bp)in b2s:
   worst=0.0
   for rows in (1,8):
    for trial in range(2):
     stream=torch.randn((rows,HIDDEN),generator=g,device=dev)* (1.0,40.0)[trial]
     br= (torch.randn((rows,UNPOOL_SLICE),generator=g,device=dev)* (0.3,5.0)[trial]).to(torch.bfloat16)
     ro,rn=_tl_lboundary_prod(1,br,stream,state,0,512)
     for pdl in (0,3):
      o,n=_tl_b2s_run(br,stream,state,pdl,bg,bp,False)
      worst=max(worst,float((o.float()-ro.float()).norm()/ro.float().norm()),
 float((n-rn).norm()/rn.norm()))
   torch.cuda.synchronize()
   if worst<1e-5:
    _TL_OK[("b2",bg,bp)]=True
   log.append(f"b2 g{bg} pre{bp} max rel {worst:.1e}")
 if any(c.get("s8t")for c in cs)and ("unpooler",8)in _PJ_ST:
  worst=0.0
  for m in (2,5,8):
   x=torch.randn((m,D_EXPERT),generator=g,device=dev).to(torch.bfloat16)
   ref=_pj_run(x,"unpooler",8,True).float()
   out=_tl_pj_run(x,True).float()
   worst=max(worst,float((out-ref).norm()/ref.norm()))
  torch.cuda.synchronize()
  if worst==0.0:
   _TL_OK[("s8t",)]=True
  log.append(f"s8t max rel {worst:.1e}")
 qcs=sorted({c["qc"]for c in cs if c.get("qc")})
 if qcs and _X1_ST and state.get("qgp_ok_unpooler")and 1 in X1_TOKENS and QGP_CFG.get("unpooler")== (4,512,2,0,99):
  pnw=state.get("pre_norm_w")
  use_nw=bool(_X2_NORM_OK)and pnw is not None and pnw.dtype==torch.float32
  prod_ext=x1_ext(1,X1_EXTRA[1]+_X1_ST[0]["defs"])
  ls=torch.zeros(1,dtype=torch.int32,device=dev)
  worst= {q:0.0 for q in qcs}
  for trial in range(8):
   x= (torch.randn((1,4096),generator=g,device=dev)* (0.5,1.0,3.0,20.0,1.0,0.05,1.0,2.0)[trial])
   x=x.to(torch.bfloat16)
   nloc= (1,2,3,5,0,8,4,2)[trial]
   loc=torch.randperm(32,generator=g,device=dev)[:nloc]
   rem=32+torch.randperm(224,generator=g,device=dev)[:8-nloc]
   ids=torch.cat([loc,rem])[torch.randperm(8,generator=g,device=dev)].to(torch.int32).view(1,8)
   tw=torch.rand((1,8),generator=g,device=dev).float().contiguous()
   xin=x if use_nw else _vj_prenorm(x,pnw,RMS_EPS,0)
   nw=pnw if use_nw else None
   a=x1_run(xin,ids,tw,ls,_X1_ST[0],ext=prod_ext,pdl=0,nw=nw,eps=RMS_EPS)
   ref=_qgp_run(a,UNPOOL_SLICE,state,"unpooler",0).float()
   for q in qcs:
    for rep in range(2):
     _tl_x1_launch(xin,ids,tw,ls,nw,RMS_EPS,pdl=0)
     out=_tl_qc_run(state,ids.view(-1),tw.view(-1),ls,q,0).float()
     _tl_flip_eager()
     if nloc==0:
      err=float(out.abs().max())+float(ref.abs().max())
     else:
      err=float((out-ref).norm()/ref.norm().clamp_min(1e-30))
     worst[q]=max(worst[q],err if err==err else 1e9)
  torch.cuda.synchronize()
  for q,e in worst.items():
   if e<2e-3:
    _TL_OK[("qc",q)]=True
   log.append(f"qc{q} max rel {e:.1e}")
 return log
_tl_prepare_prod=prepare
def prepare(weights):
 t0=time.time()
 state=_tl_prepare_prod(weights)
 nx,nt=_tl_need()
 nt=nt or any(c.get("s8t")for c in _tl_all_cfgs())
 if weights["qkv_gate"].is_cuda and (nx or nt):
  if _TL_ERR:
   pass
  else:
   try:
    log=_tl_prepare(state)
    pass
   except Exception as exc:
    _TL_OK.clear()
    pass
    if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
     raise
 return state
_tl_lmoe_prod=_lmoe
def _lmoe(x,topk_ids,topk_weights,state,local_start=None,pre_norm=None,nws_pdl=False,aligned=None,
 early=True,prenorm_pdl=1,ef=False,nws2=0):
 c=_tl_cfg()
 q=c.get("qc",0)
 if (q and _TL_OK.get(("qc",q))and _TL_OK.get(("b2",c.get("b2g",1),c.get("b2pre",0)))and _X1_ST
 and x.shape[0]==1 and 1 in X1_TOKENS and pre_norm is not None and _X2_NORM_OK and prenorm_pdl==1
 and pre_norm[0].dtype==torch.float32):
  assert _TL_PEND[0]is None and not _TL_FLIP[0],"tl: a qc MoE launch without its unpooler / boundary"
  ids=topk_ids.to(torch.int32).contiguous().view(-1)
  tw=topk_weights.to(torch.float32).contiguous().view(-1)
  ls=_vj_ls(local_start,x.device)
  mk=_tl_x1_launch(x.contiguous(),ids,tw,ls,pre_norm[0],pre_norm[1],pdl=1)
  _TL_PEND[0]= (mk,ids,tw,ls,q)
  return mk
 u=c.get("u8pf")
 if u and 2<=x.shape[0]<=8 and ("unpooler",8)in _PJ_ST and "pf_stream" in state and _TL_JOIN[0]is None:
  sl,thr,ckb=u
  key= ("tl_u8pf",ckb)
  if key not in state:
   ws=_PJ_ST[("unpooler",8)][1]
   nb=ws.numel()*ws.element_size()
   cb=ckb*1024
   state[key]= (torch.arange(nb//cb,dtype=torch.int64,device=ws.device)*cb+ws.data_ptr(),cb)
  tab,cb=state[key]
  main_stream,pf_stream=torch.cuda.current_stream(),state["pf_stream"]
  pf_stream.wait_stream(main_stream)
  with torch.cuda.stream(pf_stream):
   rc=_layer_ext().layer_l2pace(tab.data_ptr(),tab.numel(),cb,sl,0,thr,pf_stream.cuda_stream)
   assert rc==0, f"tl u8pf l2pace rc={rc}"
  _TL_JOIN[0]=pf_stream
 return _tl_lmoe_prod(x,topk_ids,topk_weights,state,local_start,pre_norm,nws_pdl,aligned,early,
 prenorm_pdl,ef,nws2)
_tl_ldense_prod=_ldense
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 p=_TL_PEND[0]
 if p is not None and x is p[0]:
  assert layer=="unpooler" and (n or UNPOOL_SLICE)==UNPOOL_SLICE,"tl: the qc marker reached "+layer
  _TL_PEND[0]=None
  _TL_FLIP[0]=True
  return _tl_qc_run(state,p[1],p[2],p[3],p[4],pdl)
 m=x.shape[0]
 if (2<=m<=8 and layer=="unpooler" and _tl_cfg().get("s8t")and _TL_OK.get(("s8t",))and x.dtype==torch.bfloat16
 and ("unpooler",8)in _PJ_ST and (n is None or n==_PJ_ST[("unpooler",8)][5])):
  return _tl_pj_run(x,bool(_LOPTS[0]["pdl"]))
 return _tl_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
_tl_lboundary_prod=_lboundary
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 c=_tl_cfg()
 bg,bp=c.get("b2g",1),c.get("b2pre",0)
 flip=_TL_FLIP[0]
 if mode==1 and (flip or ((bg>1 or bp)and stream.shape[0]<=c.get("b2rows",8)))and stream.shape[0]<=8 \
 and not zero and _TL_OK.get(("b2",bg,bp)):
  _TL_FLIP[0]=False
  res=_tl_b2s_run(branch,stream,state,pdl,bg,bp,flip)
 else:
  assert not flip,"tl: qc ran but boundary 2 did not flip"
  res=_tl_lboundary_prod(mode,branch,stream,state,pdl,threads,zero)
 if mode==1 and _TL_JOIN[0]is not None:
  torch.cuda.current_stream().wait_stream(_TL_JOIN[0])
  _TL_JOIN[0]=None
 return res
_tl_kernel_fn_prod=kernel_fn
_TL_IN_CALL= [False]
def kernel_fn(data,state):
 c=_tl_cfg()
 rows=data["stream"].shape[0]
 if c.get("b2pre")and rows<=min(8,c.get("b2rows",8))and _TL_OK.get(("b2",c.get("b2g",1),1)):
  dev=data["stream"].device
  _TL_BUF[0]= (torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=dev),
 torch.empty((rows,HIDDEN),dtype=torch.float32,device=dev))
 _TL_IN_CALL[0]=True
 try:
  out=_tl_kernel_fn_prod(data,state)
  assert _TL_PEND[0]is None and not _TL_FLIP[0]and _TL_JOIN[0]is None,"tl: unpaired qc launch / join"
  return out
 finally:
  _TL_IN_CALL[0]=False
  _TL_BUF[0]=None
  _TL_PEND[0]=None
  _TL_FLIP[0]=False
  if _TL_JOIN[0]is not None:
   torch.cuda.current_stream().wait_stream(_TL_JOIN[0])
   _TL_JOIN[0]=None
   # The helper follows the one Matsvei (kernarc user 'matvey') posted, as used in alygg77's Apache-2.0 decode file
import threading
_CB_TLS=threading.local()
_CB_API= []
def _cb_api():
 if not _CB_API:
  import ctypes as C
  lib=C.CDLL("libcuda.so.1")
  for name,args in (("cuCtxGetCurrent", [C.POINTER(C.c_void_p)]), ("cuCtxGetDevice", [C.POINTER(C.c_int)]),
 ("cuDeviceGet", [C.POINTER(C.c_int),C.c_int]),
 ("cuDevicePrimaryCtxRetain", [C.POINTER(C.c_void_p),C.c_int]),
 ("cuCtxSetCurrent", [C.c_void_p])):
   f=getattr(lib,name)
   f.argtypes,f.restype=args,C.c_int
  _CB_API.append(lib)
 return _CB_API[0]
def _cb_bind(t):
 if not t.is_cuda:
  return
 idx=t.device.index if t.device.index is not None else torch.cuda.current_device()
 if getattr(_CB_TLS,"dev",None)==idx:
  return
 _CB_TLS.dev=idx
 try:
  import ctypes as C
  lib=_cb_api()
  ctx,cur,dev=C.c_void_p(),C.c_int(-1),C.c_int(-1)
  if lib.cuCtxGetCurrent(C.byref(ctx))or lib.cuDeviceGet(C.byref(dev),idx):
   return
  if ctx.value and not lib.cuCtxGetDevice(C.byref(cur))and cur.value==dev.value:
   return
  prim=C.c_void_p()
  if not lib.cuDevicePrimaryCtxRetain(C.byref(prim),dev)and prim.value:
   lib.cuCtxSetCurrent(prim)
 except Exception as exc:
  pass
_cb_kernel_fn_prod=kernel_fn
_cb_prepare_prod=prepare
def kernel_fn(data,state):
 _cb_bind(data["attn_input"])
 return _cb_kernel_fn_prod(data,state)
def prepare(weights):
 _cb_bind(weights["qkv_gate"])
 return _cb_prepare_prod(weights)
FXP_PF= {}
FXP_RT= {}
FXP_B1G= {1:4,16:4}
_FXP_PART= []
_FXP_RT_EXT= []
_FXP_PF_ST= {}
_FXP_PF_DEV=r"""
// fxp: this CTA's share of [base, base + total): 4 KB cp.async.bulk.prefetch.L2 requests, one per thread per round.
DEV void fxp_prefetch(const char* base, unsigned long long total, int pol) {
  if (!total) return;
  const unsigned long long per = ((total / gridDim.x) + 4095ull) & ~4095ull;
  const unsigned long long beg = per * blockIdx.x;
  uint64_t cp = 0;
  if (pol == 1) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(cp));
  for (unsigned long long off = 4096ull * threadIdx.x; off < per && beg + off < total; off += 4096ull * blockDim.x) {
    const unsigned long long rest = total - (beg + off);
    const unsigned n = static_cast<unsigned>(rest < 4096ull ? rest : 4096ull);
    const char* p = base + beg + off;
    if (pol == 1)
      asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;\n" ::"l"(p), "r"(n), "l"(cp) : "memory");
    else
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(n) : "memory");
  }
}
"""
def _fxp_sub(s,a,b):
 assert s.count(a)==1,a[:60]
 return s.replace(a,b)
def _fxp_rt_src():
 s=_LGLUE_CU.replace("namespace lg_glue","namespace fxp_lg").replace("using namespace lg_glue;",
 "using namespace fxp_lg;")
 s=_fxp_sub(s,"DEV float bf16_round(float v)",_FXP_PF_DEV+"\nDEV float bf16_round(float v)")
 pf_args="const char* __restrict__ fxp_pfb, unsigned long long fxp_pfn, int fxp_pol"
 host_args= ("reinterpret_cast<const char*>(pfb), static_cast<unsigned long long>(pfn), "
 "static_cast<int>(pol)")
 s=_fxp_sub(s,"int block, int max_blocks) {","int block, int max_blocks, "+pf_args+
 ",\n              unsigned long long* __restrict__ fxp_part) {")
 w="  if (pdl & 1) griddep_wait();\n  griddep_launch_dependents();  // (after the wait"
 s=_fxp_sub(s,w,"  fxp_prefetch(fxp_pfb, fxp_pfn, fxp_pol & 1);\n"
 "  const int fxp_rm = fxp_pol >> 4;  // fxp: 0 production, 1 no per-thread fence, 2 designated routing CTA,"
 " 3 epoch-tagged partials\n"
 "  unsigned long long fxp_e = 0;\n"
 "  if (fxp_rm == 3) {\n"
 "    asm volatile(\"ld.relaxed.gpu.global.b64 %0, [%1];\\n\" : \"=l\"(fxp_e) : \"l\"(fxp_part) : \"memory\");\n"
 "    fxp_e = (fxp_e + 1) & 0xffffffffull;\n"
 "  }\n"+w)
 red="    if (tok < T) atomicAdd(logits + tok * RN + row, v);\n"
 s=_fxp_sub(s,red,"""    if (tok < T) {
      if (fxp_rm == 3) {
        const unsigned long long tv = (fxp_e << 32) | __float_as_uint(v);
        asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\\n" ::"l"(fxp_part + 1 + (static_cast<size_t>(ks) * 32 + tok) * RN + row),
                     "l"(tv) : "memory");
      } else {
        atomicAdd(logits + tok * RN + row, v);
      }
    }
""")
 sync= ("  __threadfence();\n  __syncthreads();\n  if (tid == 0) {\n    __threadfence();\n"
 "    last = atomicAdd(cnt, 1) == static_cast<int>(gridDim.x) - 1;\n  }\n  __syncthreads();\n"
 "  if (!last) return;\n  __threadfence();\n")
 s=_fxp_sub(s,sync,"""  if (fxp_rm == 3) {  // CTA 0 sums the 16 k-slices' tagged partials in k order (deterministic), the others are done
    if (blockIdx.x != 0) return;
    const int KS = static_cast<int>(gridDim.x) / row_groups;
    for (int idx = tid; idx < T * RN; idx += R_WARPS * 32) {
      const int tok = idx / RN, row = idx % RN;
      float sum = 0.f;
      for (int k0 = 0; k0 < KS; k0 += 8) {
        unsigned long long v[8];
        bool ok;
        long long it = 0;
        do {
          ok = true;
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const unsigned long long* q = fxp_part + 1 + (static_cast<size_t>(k0 + j) * 32 + tok) * RN + row;
            if (k0 + j < KS) {
              asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\\n" : "=l"(v[j]) : "l"(q) : "memory");
              ok = ok && (v[j] >> 32) == fxp_e;
            } else {
              v[j] = 0ull;
            }
          }
        } while (!ok && ++it < (1ll << 24));
#pragma unroll
        for (int j = 0; j < 8; j++) sum += __uint_as_float(static_cast<unsigned>(v[j]));
      }
      logits[tok * RN + row] = sum;
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\\n" ::"l"(fxp_part), "l"(fxp_e) : "memory");
  } else if (fxp_rm == 0) {
"""+sync.replace("  if (!last) return;\n","    if (!last) return;\n")+"""  } else if (fxp_rm == 1) {  // (cooperative groups' grid-sync pattern: one fence after the CTA barrier)
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      last = atomicAdd(cnt, 1) == static_cast<int>(gridDim.x) - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
  } else {  // CTA 0 routes: the others release-add the counter (no return value to wait for) and exit
    __syncthreads();
    if (blockIdx.x != 0) {
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\\n" ::"l"(cnt) : "memory");
      return;
    }
    if (tid == 0) {
      int v = 0;
      long long it = 0;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(cnt) : "memory");
      } while (v < static_cast<int>(gridDim.x) - 1 && ++it < (1ll << 26));
    }
    __syncthreads();
    __threadfence();
  }
""")
 s=_fxp_sub(s,"static_cast<int>(block), static_cast<int>(max_blocks));",
 "static_cast<int>(block), static_cast<int>(max_blocks), \\\n                  "+host_args+
 ", reinterpret_cast<unsigned long long*>(part));")
 s=_fxp_sub(s,"int64_t block, int64_t max_blocks, int64_t stream) {",
 "int64_t block, int64_t max_blocks, int64_t stream, int64_t pfb, int64_t pfn, int64_t pol,\n"
 "                     int64_t part) {")
 s=_fxp_sub(s,"int* __restrict__ z2, int n2) {","int* __restrict__ z2, int n2, "+pf_args+") {")
 w="    if (pdl & 2) s[c] = __ldcg(reinterpret_cast<const float4*>(stream + base + i));\n  }\n  if (pdl & 1) {"
 s=_fxp_sub(s,w,w.replace("  if (pdl & 1) {","  fxp_prefetch(fxp_pfb, fxp_pfn, fxp_pol & 1);\n  if (pdl & 1) {"))
 s=_fxp_sub(s,"static_cast<int>(n1), reinterpret_cast<int*>(z2), static_cast<int>(n2));",
 "static_cast<int>(n1), reinterpret_cast<int*>(z2), static_cast<int>(n2), \\\n                  "
 +host_args+");")
 s=_fxp_sub(s,"int64_t z2, int64_t n2) {","int64_t z2, int64_t n2, int64_t pfb, int64_t pfn, int64_t pol) {")
 s=_fxp_sub(s,"  {  // (lg) zero up to three","  const int fxp_sl = H / static_cast<int>(gridDim.y), fxp_gy = blockIdx.y;\n"
 "  if (fxp_gy == 0) {  // (lg) zero up to three")
 s=_fxp_sub(s,"    *reinterpret_cast<float4*>(new_stream + base + i) = make_float4(ns[c][0], ns[c][1], ns[c][2], ns[c][3]);",
 "    if (i / fxp_sl == fxp_gy)\n"
 "      *reinterpret_cast<float4*>(new_stream + base + i) = make_float4(ns[c][0], ns[c][1], ns[c][2], ns[c][3]);")
 s=_fxp_sub(s,"    *reinterpret_cast<uint2*>(out + base + i) = o;","    if (i / fxp_sl == fxp_gy) *reinterpret_cast<uint2*>(out + base + i) = o;")
 s=_fxp_sub(s,"return launch(boundary_kernel<M, TH>, dim3(static_cast<unsigned>(rows)), TH",
 "return launch(boundary_kernel<M, TH>, dim3(static_cast<unsigned>(rows), (pol >> 8) ? static_cast<unsigned>(pol >> 8) : 1u), TH")
 return s
def _fxp_rt_ext():
 if not _FXP_RT_EXT:
  import hashlib
  import re
  from torch.utils.cpp_extension import load_inline
  src=_fxp_rt_src()
  decl="\n".join(re.search(r"int64_t %s\([^)]*\)"%f,src).group(0)+";"
 for f in ("layer_router","layer_boundary"))
  _FXP_RT_EXT.append(load_inline(name="fxp_rt_"+hashlib.sha256(src.encode()).hexdigest()[:12],
 cpp_sources=decl,cuda_sources=src,functions=["layer_router","layer_boundary"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"]))
 return _FXP_RT_EXT[0]
_fxp_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   _fxp_rt_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _fxp_prebuild_prod()
 th.join()
 if err:
  pass
def _fxp_pf_args(rows,issuer):
 pf=FXP_PF.get(rows)
 if not pf or pf[2]!=issuer or not _FXP_RT_EXT:
  return None
 wp=_FXP_PF_ST.get(1 if rows==1 else 8 if rows<=8 else 16 if rows<=16 else 32)
 if wp is None:
  return None
 total=wp.numel()*wp.element_size()
 skip=min(int((pf[3]if len(pf)>3 else 0)*2**20),total)&~4095
 nbytes=min(int(pf[0]*2**20),total-skip)&~15
 return wp.data_ptr()+skip,nbytes,int(pf[1])
_fxp_lrouter_prod=_lrouter
def _lrouter(x,state,cfg=0,pdl=0,local_start=None):
 rows=x.shape[0]
 pfa=_fxp_pf_args(rows,"r")if pdl else None
 rm=FXP_RT.get(rows,0)if _FXP_RT_EXT else 0
 if pfa is None and not rm:
  return _fxp_lrouter_prod(x,state,cfg,pdl,local_start)
 pfa=pfa or (0,0,0)
 pfa= (pfa[0],pfa[1],pfa[2]| (rm<<4))
 x=x.contiguous()
 dev=x.device
 ids=torch.empty((rows,TOP_K),dtype=torch.int32,device=dev)
 w=torch.empty((rows,TOP_K),dtype=torch.float32,device=dev)
 align= (0,)*5+ (8,0)
 meta=None
 if local_start is not None:
  block=8*_moe_config(rows)[0]
  max_blocks=triton.cdiv(rows*TOP_K+LOCAL_EXPERTS* (block-1),block)
  sorted_ids=torch.empty(max_blocks*block,dtype=torch.int32,device=dev)
  eblk=torch.empty(max_blocks,dtype=torch.int32,device=dev)
  npad=torch.empty(1,dtype=torch.int32,device=dev)
  local_ids=torch.empty((rows,TOP_K),dtype=torch.int32,device=dev)
  meta= ((sorted_ids,eblk,npad),local_ids)
  align= (local_start.data_ptr(),sorted_ids.data_ptr(),eblk.data_ptr(),npad.data_ptr(),
 local_ids.data_ptr(),block,max_blocks)
 rc=_FXP_RT_EXT[0].layer_router(x.data_ptr(),state["rt_wpk"].data_ptr(),state["rt_bias"].data_ptr(),
 state["rt_logits"].data_ptr(),state["rt_cnt"].data_ptr(),ids.data_ptr(),
 w.data_ptr(),rows,0.1767766952966369,1e-15,1.0,cfg,pdl,*align,
 torch.cuda.current_stream().cuda_stream,*pfa,_FXP_PART[0].data_ptr())
 assert rc==0, f"fxp layer_router rc={rc}"
 return ids,w,meta
_fxp_lboundary_prod=_lboundary
_FXP_B1_OK= {}
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 rows=stream.shape[0]
 ok=mode==0 and pdl and _FXP_B1_OK.get(rows)and _FXP_RT_EXT
 pfa=_fxp_pf_args(rows,"b")if ok else None
 g=FXP_B1G.get(rows,1)if ok else 1
 if pfa is None and g<=1:
  return _fxp_lboundary_prod(mode,branch,stream,state,pdl,threads,zero)
 pfa=pfa or (0,0,0)
 pfa= (pfa[0],pfa[1],pfa[2]| (g<<8))
 z=_L1_ZERO[0]
 if z is not None:
  _L1_ZERO[0]=None
  zero=tuple(zero)+tuple(z)
  assert len(zero)<=3
 stream=stream.contiguous()
 branch=branch.contiguous()
 out=torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
 new=torch.empty((rows,HIDDEN),dtype=torch.float32,device=stream.device)
 post_w,pre_w,alpha,beta,post_eps,pre_eps=state["lb"][mode]
 rc=_FXP_RT_EXT[0].layer_boundary(branch.data_ptr(),branch.shape[1],stream.data_ptr(),new.data_ptr(),
 out.data_ptr(),post_w.data_ptr(),pre_w.data_ptr(),alpha.data_ptr(),
 beta.data_ptr(),post_eps,pre_eps,rows,mode,threads,pdl,
 torch.cuda.current_stream().cuda_stream,*_lzero_args(zero),*pfa)
 assert rc==0, f"fxp layer_boundary rc={rc}"
 return out,new
def _fxp_b1_native(rows):
 try:
  if ((BD_BCFG.get(rows)or {}).get(0))is not None:
   return False
  c= (L3_CFG[rows]if rows in L3_CFG else L3_DEFAULT if rows<=L3_DEFAULT_MAX else {}).get(0)
  return c is None or not _L3_OK[0]
 except Exception:
  return False
def _fxp_b1g_check(state,dev):
 g=torch.Generator(device=dev).manual_seed(5150)
 cfg=dict(FXP_B1G)
 try:
  for T,G in sorted(cfg.items()):
   s=torch.randn((T,HIDDEN),device=dev,generator=g)*3.0
   br= (torch.randn((T,HIDDEN),device=dev,generator=g)*0.05).bfloat16()
   br[0]*=40.0
   FXP_B1G.clear()
   r0=_lboundary(0,br,s,state,1,512)
   FXP_B1G[T]=G
   r1=_lboundary(0,br,s,state,1,512)
   torch.cuda.synchronize()
   if not (torch.equal(r0[0],r1[0])and torch.equal(r0[1],r1[1])):
    return f"T{T} G{G}"
 except Exception as exc:
  return f"{type(exc).__name__}: {str(exc)[:120]}"
 finally:
  FXP_B1G.clear()
  FXP_B1G.update(cfg)
 return None
_fxp_pf_prepare_prod=prepare
def prepare(weights):
 state=_fxp_pf_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda:
  _FXP_PF_ST.clear()
  st=_NP_ST.get(("pooler",1))
  if st is not None:
   _FXP_PF_ST[1]=st["wp"]
  st=_NP_ST.get(("pooler",8))
  if st is not None:
   _FXP_PF_ST[8]=st["wp"]
  for b in (16,32):
   e=_PJ_ST.get(("pooler",b))
   if e is not None and not (_P3_ST.get(("pooler",b))):
    _FXP_PF_ST[b]=e[1]
  for r in (1,8,16,32):
   _FXP_B1_OK[r]=_fxp_b1_native(r)
  _FXP_PART.clear()
  _FXP_PART.append(torch.zeros(1+16*32*256,dtype=torch.int64,device=weights["qkv_gate"].device))
  if FXP_B1G and _FXP_RT_EXT:
   bad=_fxp_b1g_check(state,weights["qkv_gate"].device)
   if bad:
    pass
    FXP_B1G.clear()
  pass
 return state
 # github.com/keell0renz/muse-open-kernel-challenge, Apache-2.0, Copyright 2026 keell0renz) on the WGS main build for
SW_YBF_ON=True
_sw_ybf_mo_vsts_prod=_mo_vsts
def sw_ybf_split(v):
 m=v["mods"]
 if "-DOKC_WGS=1" not in m.get("main", ())or "main160" in m:
  return v
 dk3=tuple(v.get("dk3", ()))
 return dict(v,mods=dict(m,main160=tuple(m["main"]),main=tuple(m["main"])+ ("-DOKC_SWYBF=1",)),
 dk3=dk3+ (("main160",)if "main" in dk3 else ()))
def _mo_vsts(weights,names):
 out=_sw_ybf_mo_vsts_prod(weights,names)
 if SW_YBF_ON and MO_KFN in out:
  out[MO_KFN]=sw_ybf_split(out[MO_KFN])
  pass
 return out
SW_UPFM_ON=True
SW_UPFM_DEFS=tuple(M1X_RS_DEFS)+ ("-DOKC_SWUPF=1",)
M1X_RS_BUILDS.append(SW_UPFM_DEFS)
SW_UPFM_OK= [False]
_SW_UPFM_DESC= []
def _sw_upfm_setup(state):
 SW_UPFM_OK[0]=False
 try:
  if not (_M1XRS_OK and _M1XRS_ST and state.get("qgp_ok_unpooler")):
   pass
   return
  q=state["qgp_unpooler"]
  dev=q["L"].device
  rows= [(t.data_ptr(),t.numel()*t.element_size())for t in (q["L"],q["Q"],q["tab"])]
  desc=torch.tensor([v for r in rows for v in r],dtype=torch.int64,device=dev)
  _SW_UPFM_DESC[:]= [desc]
  ev=m1x_rs_ext(_m1xrs_defs(SW_UPFM_DEFS))
  rc=ev.m1x_set_prof(desc.data_ptr())
  if rc!=0:
   pass
   return
  ep=m1x_rs_ext(_m1xrs_defs(M1X_RS_DEFS))
  g=torch.Generator(device=dev).manual_seed(4242)
  bad=0
  for ne in (1,3,8):
   xn=torch.randn((1,4096),device=dev,generator=g).bfloat16()
   loc=torch.randperm(32,device=dev,generator=g)[:ne].to(torch.int32)
   far=64+torch.randperm(192,device=dev,generator=g)[:8-ne].to(torch.int32)
   ids=torch.cat([loc,far]).view(1,8)
   tw=torch.rand((1,8),device=dev,generator=g)
   ls=torch.zeros(1,dtype=torch.int32,device=dev)
   a=m1x_rs_run(xn,ids,tw,ls,_M1XRS_ST[0],ep,pdl=0)
   b=m1x_rs_run(xn,ids,tw,ls,_M1XRS_ST[0],ev,pdl=0)
   torch.cuda.synchronize()
   bad+=0 if torch.equal(a,b)else 1
  SW_UPFM_OK[0]=bad==0
  tot=sum(r[1]for r in rows)
  pass
 except Exception as exc:
  pass
def _sw_upfm_set(on):
 _M1XRS_CUR[0]=SW_UPFM_DEFS if (on and SW_UPFM_OK[0])else M1X_RS_DEFS
_sw_upfm_prepare_prod=prepare
def prepare(weights):
 state=_sw_upfm_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and SW_UPFM_ON:
  if not SW_UPFM_OK[0]:
   _sw_upfm_setup(state)
  _sw_upfm_set(True)
  pass
 return state
TL2_B2G= {16:4}
TL2_B1G= {32:2}
_TL2_NATIVE= {}
def _tl2_native(rows,mode):
 try:
  if ((BD_BCFG.get(rows)or {}).get(mode))is not None:
   return False
  c= (L3_CFG[rows]if rows in L3_CFG else L3_DEFAULT if rows<=L3_DEFAULT_MAX else {}).get(mode)
  return c is None or not _L3_OK[0]
 except Exception:
  return False
_tl2_lboundary_prod=_lboundary
def _lboundary(mode,branch,stream,state,pdl,threads=1024,zero=()):
 rows=stream.shape[0]
 cfg=TL2_B2G if mode==1 else TL2_B1G
 g=cfg.get(rows,1)
 if (g<=1 or not pdl or zero or not _FXP_RT_EXT or not _TL2_NATIVE.get((rows,mode))
 or (mode==0 and _L1_ZERO[0]is not None)or (mode==1 and rows<=8)):
  return _tl2_lboundary_prod(mode,branch,stream,state,pdl,threads,zero)
 stream=stream.contiguous()
 branch=branch.contiguous()
 out=torch.empty((rows,HIDDEN),dtype=torch.bfloat16,device=stream.device)
 new=torch.empty((rows,HIDDEN),dtype=torch.float32,device=stream.device)
 post_w,pre_w,alpha,beta,post_eps,pre_eps=state["lb"][mode]
 rc=_FXP_RT_EXT[0].layer_boundary(branch.data_ptr(),branch.shape[1],stream.data_ptr(),new.data_ptr(),
 out.data_ptr(),post_w.data_ptr(),pre_w.data_ptr(),alpha.data_ptr(),
 beta.data_ptr(),post_eps,pre_eps,rows,mode,threads,pdl,
 torch.cuda.current_stream().cuda_stream,*_lzero_args(()),0,0,g<<8)
 assert rc==0, f"tl2 layer_boundary rc={rc}"
 return out,new
def _tl2_check(state,dev,cases):
 g=torch.Generator(device=dev).manual_seed(7171)
 saved=dict(TL2_B2G),dict(TL2_B1G)
 try:
  for T,mode,G in cases:
   s=torch.randn((T,HIDDEN),device=dev,generator=g)*3.0
   br= (torch.randn((T,HIDDEN),device=dev,generator=g)* (0.05 if mode==0 else 1.0)).bfloat16()
   br[0]*=40.0
   for pdl in ((7,512),)if mode==0 else ((3,512),):
    TL2_B2G.clear()
    TL2_B1G.clear()
    r0=_lboundary(mode,br,s,state,pdl[0],pdl[1])
    (TL2_B2G if mode==1 else TL2_B1G)[T]=G
    r1=_lboundary(mode,br,s,state,pdl[0],pdl[1])
    torch.cuda.synchronize()
    if not (torch.equal(r0[0],r1[0])and torch.equal(r0[1],r1[1])):
     return f"T{T} m{mode} G{G}"
 except Exception as exc:
  return f"{type(exc).__name__}: {str(exc)[:160]}"
 finally:
  TL2_B2G.clear()
  TL2_B2G.update(saved[0])
  TL2_B1G.clear()
  TL2_B1G.update(saved[1])
 return None
TL2_CHECK_CASES= []
_tl2_prepare_prod=prepare
def prepare(weights):
 state=_tl2_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda:
  for r in (16,32,64,128,256):
   for m in (0,1):
    _TL2_NATIVE[(r,m)]=_tl2_native(r,m)
  cases=sorted({(T,1,G)for T,G in TL2_B2G.items()}| {(T,0,G)for T,G in TL2_B1G.items()}
 |set(TL2_CHECK_CASES))
  cases= [c for c in cases if _TL2_NATIVE.get((c[0],c[1]))]
  if cases and _FXP_RT_EXT:
   bad=_tl2_check(state,weights["qkv_gate"].device,cases)
   if bad:
    pass
    TL2_B2G.clear()
    TL2_B1G.clear()
    TL2_CHECK_CASES.clear()
    _TL2_NATIVE.clear()
  pass
 return state
 # (team AkshitPareek, agent tl2) The 16 / 32-token unpooler (p3's routed sk2: vjeux's sk2 code, Apache-2.0, via the
TL2_UET= {16,32}
_TL2_UET_EXT= []
_TL2_UET_OK= {}
TL2_UET_P3=True
def _tl2_uet_tf(src):
 for a,b in (("float* __restrict__ part, int* __restrict__ rcnt, int pdl) {\n",
 "float* __restrict__ part, int* __restrict__ rcnt, int pdl) {\n  const bool tl_early = pdl >= 256;  // (tl2)\n"
 "  pdl &= 255;\n"),
 ('  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here\n',
 '  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here\n'
 '  if (pdl && tl_early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // (tl2)\n'),
 ('  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue\n',
 '  if (pdl && !tl_early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue\n')):
  assert src.count(a)==1, ("tl2: sk2 source",a[:60])
  src=src.replace(a,b)
 return src
_tl2_p3_sk2_src_prod=_p3_sk2_src
def _p3_sk2_src(items):
 src=_tl2_p3_sk2_src_prod(items)
 return _tl2_uet_tf(src)if TL2_UET_P3 else src
def _tl2_uet_src():
 return _tl2_uet_tf(_tl2_p3_sk2_src_prod(_p3_sk2_list()))
def _tl2_uet_ext():
 if TL2_UET_P3:
  if not _TL2_UET_EXT and _p3_sk2_list():
   _TL2_UET_EXT.append(_p3_sk2_ext())
  return _TL2_UET_EXT[0]if _TL2_UET_EXT else None
 if not _TL2_UET_EXT and _p3_sk2_list():
  import hashlib
  from torch.utils.cpp_extension import load_inline
  src=_tl2_uet_src()
  _TL2_UET_EXT.append(load_inline(name="tl2_uet_"+hashlib.sha256(src.encode()).hexdigest()[:12],
 cpp_sources=_PJ_CPP,cuda_sources=src,functions=["sk2","sk2_set_pdl"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,verbose=False))
 return _TL2_UET_EXT[0]if _TL2_UET_EXT else None
_tl2_uet_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   _tl2_uet_ext()
  except Exception as exc:
   err.append(exc)
 th=None if TL2_UET_P3 else threading.Thread(target=job)
 if th:
  th.start()
 _tl2_uet_prebuild_prod()
 if th:
  th.join()
 if err:
  pass
_tl2_uet_ldense_prod=_ldense
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 m=x.shape[0]
 if layer=="unpooler" and 8<m<=32 and TL2_UET and x.dtype==torch.bfloat16 and _TL2_UET_EXT:
  b=16 if m<=16 else 32
  e=_P3_ST.get((layer,b))if _P3_OVR[0]is None else None
  on=bool(_LOPTS[0]["pdl"])
  if (b in TL2_UET and on and _TL2_UET_OK.get(b)and e is not None and e[0]=="sk2"
 and (n is None or n==e[1][5])and x.shape[1]==e[1][6]):
   return _p3_sk2_launch(_TL2_UET_EXT[0],e[1],x, (PJ_PDL_N if e[2]is None else e[2])+256)
 return _tl2_uet_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
TL2_OET= {('o',32), ('qkv_gate',32)}
_tl2_pj_run_prod=_pj_run
def _pj_run(x,layer,tokr,pdl):
 if pdl and (layer,tokr)in TL2_OET and _P3_OVR[0]is None and (layer,tokr)in _PJ_ST:
  ci,stream,tab,pmax,b4,n_rows,k=_PJ_ST[(layer,tokr)]
  x=x.contiguous()
  out=torch.empty((x.shape[0],n_rows),dtype=torch.bfloat16,device=x.device)
  ext=_pj_ext()
  ext.sk2_set_pdl(P3_PDLN.get((layer,tokr),PJ_PDL_N)+256)
  ext.sk2(stream,x,out,tab,pmax,b4,x.shape[0],n_rows,k,ci,tokr,0,_PJ_ST["dummy"])
  return out
 return _tl2_pj_run_prod(x,layer,tokr,pdl)
_tl2_uet_prepare_prod=prepare
def prepare(weights):
 state=_tl2_uet_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda:
  _TL2_UET_OK.clear()
  log= []
  if TL2_UET_P3:
   try:
    _tl2_uet_ext()
   except Exception as exc:
    log.append(f"p3 ext {type(exc).__name__}")
  if _TL2_UET_EXT:
   g=torch.Generator(device=weights["qkv_gate"].device).manual_seed(4242)
   for b in (16,32):
    e=_P3_ST.get(("unpooler",b))
    if e is None or e[0]!="sk2":
     log.append(f"{b}: not sk2")
     continue
    pd=PJ_PDL_N if e[2]is None else e[2]
    ok=True
    for m in sorted({b//2+1,b}):
     x= (torch.randn((m,e[1][6]),device=weights["qkv_gate"].device,generator=g)).bfloat16()
     r0=_p3_sk2_launch(_p3_sk2_ext(),e[1],x,pd)
     r1=_p3_sk2_launch(_TL2_UET_EXT[0],e[1],x,pd+256)
     torch.cuda.synchronize()
     ok=ok and torch.equal(r0,r1)
    _TL2_UET_OK[b]=ok
    log.append(f"{b}: {'ok' if ok else 'MISMATCH'}")
  for key in (("o",32), ("qkv_gate",32)):
   if key in _PJ_ST:
    x=torch.randn((32,_PJ_ST[key][6]),device=weights["qkv_gate"].device).bfloat16()
    saved=set(TL2_OET)
    TL2_OET.clear()
    r0=_pj_run(x,key[0],key[1],True)
    TL2_OET.add(key)
    r1=_pj_run(x,key[0],key[1],True)
    TL2_OET.clear()
    TL2_OET.update(saved)
    torch.cuda.synchronize()
    if not torch.equal(r0,r1):
     log.append(f"oet {key} MISMATCH: off")
     TL2_OET.discard(key)
    else:
     log.append(f"oet {key} ok")
  pass
 return state
_MG3_CU_DEFAULT=None
_MG3_CPP=_VJ_CPP+r'''
void okc_run_mg(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid, torch::Tensor ssp,
                torch::Tensor pnw, double eps);
'''
_MG3_EXTS= {}
def _mg3_defs(vst,M,v2=False):
 assert 1<=M<=32 and (M<=vst["mid_max"]or "main32" in vst["mods"]),M
 m=vst["mods"]
 b=m["tiny"]if M<=4 else m["tiny2"]if M<=8 else m["mid"]if M<=vst["mid_max"]else m["main32"]
 return tuple(b)+ (("-DOKC_MGNORM2=1",)if v2 else ("-DOKC_MGNORM=1",))
def _mg3_ext(defines):
 defines=tuple(defines)+ ("-DOKC_DQ7=1",)
 if defines not in _MG3_EXTS:
  import hashlib
  from torch.utils.cpp_extension import load_inline
  src=globals().get("_MG3_CU")or _MG3_CU_DEFAULT
  if src is None:
   src=_MO_CU
  assert "OKC_MGNORM" in src,"(mg3) the MoE source is not mg3_moe.cu"
  tag=hashlib.md5("_".join(d.replace("=","").replace("-D","").lower()for d in defines).encode()).hexdigest()[:10]
  _MG3_EXTS[defines]=load_inline(
 name=f"okc_mg3_v1_{tag}",cpp_sources=_MG3_CPP,cuda_sources=src,functions=["okc_run_mg","okc_set_pdl"],
 extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo","-DOKC_NS=3","-DOKC_FNST=4",
 "-DOKC_NSF=3",*defines],verbose=False)
  _MG3_EXTS[defines].okc_set_pdl(1)
 return _MG3_EXTS[defines]
def mg3_run(px,ssp,pnw,eps,ids,tw,ls,vst,out=None,v2=False):
 M=px.shape[0]
 ids=ids.to(torch.int32).contiguous()
 if ids.data_ptr()&15:
  ids=ids.clone()
 tw=tw.to(torch.float32).contiguous()
 if out is None:
  out=torch.empty((M,4096),dtype=torch.bfloat16,device=px.device)
 ext=_mg3_ext(_mg3_defs(vst,M,v2))
 w=vst["w_tiny"]if M<=4 and "w_tiny" in vst else vst["w"]
 ext.okc_run_mg(w,vst["scratch"],px.contiguous(),ids,tw,out,ls,32,vst["grid"],ssp,pnw,float(eps))
 return out
 # (mg) router-first fused pooler (agent mgp; vjeux's sk2 FUSE via agent fh, Apache-2.0: attribution in the .cu)
_MG_POOL_CU = r"""// lo weights x the BF16 input, FP32 accumulation), the top-8 routing (one extra routing warp per CTA, finished under
// THIRD-PARTY CODE, used with attribution: the device helpers and mg_pool_kernel's streaming main loop, escape warps,
// bfp_MBAR_HELPERS, bfp_MAP_SRC, bfp_SK2_SRC), Copyright vjeux, Licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0).
//    NWR == UPW (warps == 64-k units a stage: also pooler32_r144, 4 warps x 4 units).
//    (so every escape is corrected by the same warp, in the same order, as production's sk2: px is bit-identical);
//    counter with 8 loads in flight (every L2 access queues 3-8 us under the saturated stream, so a one-at-a-time
//    route_scale) -> ids int32 [M][8], weights FP32 [M][8]. Every wait is bounded (trap after 2 s);
//  - no norm tail: the pooler epilogue writes px [M][4096] exactly as production's sk2 pooler, plus ssp FP32
//    consumers' empty-barrier arrive address depends on every value they loaded from the slot;
//  - the dependents' trigger point is a launch parameter (0: after the pooler main loop, as production; 1: after the
// Deadlock freedom: routing warps / CTAs wait only for the 128 pooler CTAs' router partials, which every CTA streams
// first; nothing waits on a routing warp; the grid (128 [+ 4] CTAs, 1 / SM) fits the 132 SMs, nothing else waits
// on this kernel, and the dependents can only launch once every CTA has triggered (so all are resident by then).
// output); every counter / partial access is after the wait (the previous launch of this kernel is complete then).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include <cstring>
#ifndef MG_STAMP
#define MG_STAMP 0
#endif
namespace mgp{__device__ __forceinline__ void ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3):"r"(addr));}__device__ __forceinline__ void mma_bf16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){uint32_t d;asm("prmt.b32 %0, %1, %2, %3;":"=r"(d):"r"(a),"r"(b),"r"(sel));
""" + _SHARED_MG_POOL_CU + r"""__device__ __forceinline__ void decode8(uint32_t lw0,uint32_t lw1,uint32_t nw,uint32_t base4,uint32_t*r){uint32_t ha=lop3_sel(nw&0x07070707u,nw<<4,0x80808080u)+base4;uint32_t hb=lop3_sel((nw>>4)&0x07070707u,nw,0x80808080u)+base4;r[0]=prmt(lw0,ha,0x5140);r[1]=prmt(lw0,ha,0x7362);r[2]=prmt(lw1,hb,0x5140);r[3]=prmt(lw1,hb,0x7362);}__device__ __noinline__ void spin_trap(){asm volatile("trap;");}__device__ __forceinline__ void mbar_init(uint32_t bar,int count){asm volatile("mbarrier.init.shared.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");}__device__ __forceinline__ bool mbar_test(uint32_t bar,uint32_t parity){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity):"memory");return ok!=0;}__device__ __forceinline__ void mbar_wait(uint32_t bar,uint32_t parity){for(uint32_t n=0;!mbar_test(bar,parity);)if(++n>=(1u<<26))spin_trap();}__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar,uint32_t parity){uint32_t ok=0,n=0;
  do {
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n":"=r"(ok):"r"(bar),"r"(parity),"r"(0x989680u):"memory");if(!ok&&++n>=1000u)spin_trap();}while(!ok);}__device__ __forceinline__ void mbar_arrive(uint32_t bar){asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n"::"r"(bar):"memory");}__device__ __forceinline__ void named_bar(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ void mbar_expect_tx(uint32_t bar,uint32_t bytes){asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n"::"r"(bar),"r"(bytes):"memory");}__device__ __forceinline__ uint64_t l2_pol_ef(){uint64_t p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p));return p;}__device__ __forceinline__ uint64_t l2_pol_el(){uint64_t p;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(p));return p;}__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(l2_pol_ef()):"memory");}__device__ __forceinline__ void tma_load_3d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,int c2){asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"::"r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"r"(c2),"l"(l2_pol_el()):"memory");}__device__ __forceinline__ uint32_t okey(float f){const uint32_t u=__float_as_uint(f);return(u&0x80000000u)?~u:(u|0x80000000u);}__device__ __forceinline__ float bf_lo(uint32_t u){return __uint_as_float(u<<16);}__device__ __forceinline__ float bf_hi(uint32_t u){return __uint_as_float(u&0xffff0000u);}__device__ __forceinline__ unsigned ld_acquire(const unsigned*p){unsigned v;asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void named_arrive(int id,int n){asm volatile("bar.arrive %0, %1;"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ unsigned long long gtime(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}__device__ __forceinline__ unsigned long long atom_add_u64(unsigned long long*p,unsigned long long v){unsigned long long old;asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;":"=l"(old):"l"(p),"l"(v):"memory");return old;}__device__ __forceinline__ void st_tag(unsigned long long*p,unsigned long long v){asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"::"l"(p),"l"(v):"memory");}__device__ __forceinline__ unsigned long long ld_relaxed_u64(const unsigned long long*p){unsigned long long v;asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");return v;}__device__ __forceinline__ void ld_tag2(const unsigned long long*p,unsigned long long&x,unsigned long long&y){asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];":"=l"(x),"=l"(y):"l"(p):"memory");}
#ifndef MG_NXT
#define MG_NXT 4
#endif
constexpr int NXT=MG_NXT;constexpr unsigned long long GEN_STEP=128+NXT;struct Args{const uint8_t*Ws;const uint8_t*Wsr;
  __nv_bfloat16* out;           // px [M, 4096] BF16 pooler output
float*ssp;const int2*ptab;float*outr;unsigned long long*part;unsigned long long*gcnt;const float*bias;const float*nw;int*topk_ids;float*topk_w;unsigned long long*stamp;int pmax;uint32_t base4;int M;float mult,reps,route_scale;int pdl;int trig;uint32_t zero;
  int nxt;                      // extra routing CTAs (0: CTA c < M routes token c; 4: the grid's 4 last CTAs route)
};constexpr int PN=4096,PK_=8192;template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE>struct Geo{static constexpr int NW=NWR*WSK;static constexpr int NC=NW*32;static constexpr int R=NWR*NT*8;static constexpr int UPS=WSK*UPW;static constexpr int TU=768;static constexpr int WBY=NW*UPW*NT*TU;static constexpr int XT=TOKR*128;static constexpr int XBY=UPS*XT;static constexpr int SST=((XBY+WBY)+1023)&~1023;static constexpr int TOKS=16*MT;static constexpr int RP=R+((40-(R%32))%32);static constexpr int CP=R+1;static constexpr int NESC=NSTAGE>=4?4:NSTAGE;static constexpr int CSZ=(TOKS*CP+3)&~3;static constexpr int NSTR=32/UPS;static constexpr int WBYR=UPS*2048;static constexpr int RW=NW+1+NESC;static constexpr int NTHR=(NW+2+NESC)*32;static constexpr int REDR=NW*TOKS*8;};
// the done counter with 8 loads in flight, ~300 ns apart: under the saturated weight stream every L2 access queues
__device__ __forceinline__ void route_token(const Args&a,int t,unsigned gen,int lane){const unsigned long long tag=(unsigned long long)(gen+1u)<<32;const unsigned long long target=128ull*(gen+1ull);float bv8[8],lv[8];{const float4 b0=__ldg(reinterpret_cast<const float4*>(a.bias)+2*lane);const float4 b1=__ldg(reinterpret_cast<const float4*>(a.bias)+2*lane+1);bv8[0]=b0.x;bv8[1]=b0.y;bv8[2]=b0.z;bv8[3]=b0.w;bv8[4]=b1.x;bv8[5]=b1.y;bv8[6]=b1.z;bv8[7]=b1.w;}const unsigned long long t0=gtime();if(lane==0){
    unsigned long long v[8];
#pragma unroll
for(int k=0;k<8;++k){v[k]=ld_relaxed_u64(a.gcnt+1);__nanosleep(256);}for(bool done=false;!done;){
#pragma unroll
for(int k=0;k<8;++k){if((long long)(v[k]-target)>=0){done=true;break;}v[k]=ld_relaxed_u64(a.gcnt+1);__nanosleep(256);}if(gtime()-t0>2000000000ull)spin_trap();}}
  __syncwarp();
{const unsigned long long*pr=a.part+((size_t)lane*4*32+t)*8;unsigned long long d[4][8];for(;;){
#pragma unroll
for(int qq=0;qq<4;++qq)
#pragma unroll
for(int k=0;k<4;++k)ld_tag2(pr+qq*256+2*k,d[qq][2*k],d[qq][2*k+1]);bool ok=true;
#pragma unroll
for(int qq=0;qq<4;++qq)
#pragma unroll
for(int k=0;k<8;++k)ok=ok&&((d[qq][k]&0xffffffff00000000ull)==tag);if(__all_sync(0xffffffffu,ok))break;__nanosleep(128);if(gtime()-t0>2000000000ull)spin_trap();}
#pragma unroll
for(int k=0;k<8;++k)lv[k]=__uint_as_float((uint32_t)d[0][k])+__uint_as_float((uint32_t)d[1][k])+__uint_as_float((uint32_t)d[2][k])+__uint_as_float((uint32_t)d[3][k]);float4*lo=reinterpret_cast<float4*>(a.outr+(size_t)t*256)+2*lane;__stcg(lo,make_float4(lv[0],lv[1],lv[2],lv[3]));__stcg(lo+1,make_float4(lv[4],lv[5],lv[6],lv[7]));}
float sc[8];uint32_t key[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
sc[j]=1.f/(1.f+__expf(-lv[j]*a.mult));key[j]=(okey(sc[j]+bv8[j])&0xffffff00u)|static_cast<uint32_t>(255-(lane*8+j));}int my_id=0;float my_sc=0.f,total=0.f;
#pragma unroll
for(int r=0;r<8;r++){uint32_t best=0;
#pragma unroll
for(int j=0;j<8;j++)best=max(best,key[j]);best=__reduce_max_sync(0xffffffffu,best);const int bi=255-static_cast<int>(best&0xffu);float s_sel=0.f;
#pragma unroll
for(int j=0;j<8;j++)if(bi==lane*8+j){key[j]=0;s_sel=sc[j];}s_sel=__shfl_sync(0xffffffffu,s_sel,bi>>3);total+=s_sel;if(lane==r){my_id=bi;my_sc=s_sel;}}if(lane<8){a.topk_ids[t*8+lane]=my_id;a.topk_w[t*8+lane]=my_sc/(total+a.reps)*a.route_scale;}
}template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,int NACC,bool PK>__global__ void __launch_bounds__(Geo<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE>::NTHR,1)mg_pool_kernel(const __grid_constant__ CUtensorMap xmap,const Args a){using G=Geo<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE>;constexpr int NW=G::NW,NC=G::NC,R=G::R,UPS=G::UPS,TU=G::TU,WBY=G::WBY,XBY=G::XBY;constexpr int SST=G::SST,TOKS=G::TOKS,RP=G::RP,CP=G::CP,NESC=G::NESC,CSZ=G::CSZ;constexpr int NSTR=G::NSTR,WBYR=G::WBYR,RW=G::RW;static_assert(NW==UPS&&(UPS==4||UPS==8)&&WBYR<=WBY,"mg_pool: router piece needs warps == units a stage");static_assert(PN/R==128&&R==32,"mg_pool: 128 CTAs (32 router tiles x 4 quarters) of 32 rows");extern __shared__ __align__(1024)unsigned char smem_raw[];__shared__ unsigned s_gen;const uint32_t sraw=(uint32_t)__cvta_generic_to_shared(smem_raw);const uint32_t sbase=(sraw+1023u)&~1023u;unsigned char*gbase=smem_raw+(sbase-sraw);const uint32_t bars=sbase+NSTAGE*SST;const uint32_t full0=bars,empty0=bars+8*NSTAGE,pbar=bars+16*NSTAGE,cbar=pbar+8;float*corr=reinterpret_cast<float*>(gbase+NSTAGE*SST+16*NSTAGE+32);int2*ptab_s=reinterpret_cast<int2*>(corr+NESC*CSZ);const int pmax=a.pmax;const uint32_t zrow=(uint32_t)__cvta_generic_to_shared(ptab_s+pmax);float*redr=reinterpret_cast<float*>(ptab_s+pmax)+32;const int M=a.M;const int Mb=PK?M:TOKR;const uint32_t XU=(uint32_t)Mb*128u;const uint32_t XBYr=UPS*XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int cta=blockIdx.x;const int nst=PK_/(UPS*64);const uint8_t*wsrc=a.Ws+(size_t)cta*WBY;const size_t wstride=(size_t)(PN/R)*WBY;const int rt=cta>>2,rq=cta&3;const int nstt=NSTR+nst;const int pdl=a.pdl;const int P=pdl>0?min(pdl,min(NSTAGE,nstt)):1;
if(cta>=PN/R){if(pdl){asm volatile("griddepcontrol.wait;":::"memory");asm volatile("griddepcontrol.launch_dependents;":::"memory");}if(tid==0)s_gen=(unsigned)(atom_add_u64(a.gcnt,1ull)/GEN_STEP);
    __syncthreads();
const int t=(cta-PN/R)*8+warp;if(warp>=8||t>=M)return;route_token(a,t,s_gen,lane);
    return;
}
  // stage st: its weights (router sub-stage st < NSTR: units u0 .. u0 + UPS - 1 of tile rt's quarter rq; else pooler
auto stage_w=[&](int st,uint32_t s0,uint32_t bar){if(st<NSTR){const int u0=rq*32+st*UPS;bulk_g2s(s0+XBY,a.Wsr+((size_t)((u0>>3)*32+rt)*8+(u0&7))*2048,WBYR,bar);
    } else {
bulk_g2s(s0+XBY,wsrc+(size_t)(st-NSTR)*wstride,WBY,bar);}};auto stage_xu=[&](int st){return st<NSTR?rq*32+st*UPS:(st-NSTR)*UPS;};auto stage_tx=[&](int st){return XBYr+(st<NSTR?(uint32_t)WBYR:(uint32_t)WBY);};
  if (tid == 0) {
asm volatile("prefetch.tensormap [%0];"::"l"(&xmap):"memory");mbar_init(full0,1);for(int i=1;i<P;++i)mbar_init(full0+8*i,1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // weights never depend on the previous kernel: under PDL they stream while it finishes; x only after the wait
for(int st=0;st<P;++st){mbar_expect_tx(full0+8*st,stage_tx(st));stage_w(st,sbase+st*SST,full0+8*st);}
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, stage_xu(st));
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), a.ptab + (size_t)cta * pmax, pmax * 8, pbar);
mbar_init(empty0,NW+NESC);for(int i=1;i<NSTAGE;++i){if(i>=P)mbar_init(full0+8*i,1);mbar_init(empty0+8*i,NW+NESC);}mbar_init(cbar,32*NESC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}if(tid>=32&&tid<64)reinterpret_cast<uint32_t*>(ptab_s+pmax)[tid-32]=0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
if(pdl&&a.trig==2)asm volatile("griddepcontrol.launch_dependents;":::"memory");
  // this launch's generation: every launch adds GEN_STEP = 132 to the monotonic 64-bit counter (each CTA 1, after
unsigned long long gen_v=0;if(tid==0)gen_v=atom_add_u64(a.gcnt,(a.nxt==0&&cta==0)?1ull+NXT:1ull);if(warp==NW){if(lane==0){for(int st=P;st<nstt;++st){const int slot=st%NSTAGE;if(st>=NSTAGE)mbar_wait_sleep(empty0+8*slot,((st/NSTAGE)-1)&1);const uint32_t s0=sbase+slot*SST;mbar_expect_tx(full0+8*slot,stage_tx(st));stage_w(st,s0,full0+8*slot);tma_load_3d(s0,&xmap,full0+8*slot,0,0,stage_xu(st));}}
    __syncwarp();
    return;
}if(warp==RW){
    // half (single-copy atomic), so no fence and no flag round trip (every global round trip on this SM waits behind
named_bar(3,NC+32);const unsigned long long tag=(unsigned long long)(s_gen+1u)<<32;unsigned long long*pp=a.part+((size_t)rt*4+rq)*256;for(int i=lane;i<M*8;i+=32){float v=0.f;
#pragma unroll
for(int w=0;w<NW;++w)v+=redr[(w*TOKS+(i>>3))*8+(i&7)];st_tag(pp+i,tag|__float_as_uint(v));}
    __syncwarp();
if(lane==0)asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;"::"l"(a.gcnt+1):"memory");
    if (a.nxt == 0 && cta < M) route_token(a, cta, s_gen, lane);   // (no extra CTAs: CTA c routes token c)
    return;
}if(warp>=NW+1){
    // the pooler stages; every escape warp hands EVERY stage back (the empty barriers count NW + NESC arrivals)
const int ew=warp-(NW+1);float*cr=corr+ew*CSZ;for(int i=lane;i<TOKS*CP;i+=32)cr[i]=0.f;mbar_wait_sleep(pbar,0);const int cnt=ptab_s[0].x;constexpr int KST=UPS*64;int pe=1;for(int st=0;st<nstt;++st){const int slot=st%NSTAGE;
      if (st < NSTR) {   // router stages: nothing to correct, only the slot hand-back (in order)
mbar_wait_sleep(full0+8*slot,(st/NSTAGE)&1);
        __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
        continue;
}
      const int ps = st - NSTR;   // pooler stage: the same turns as production's sk2 (ps % NESC)
const int kbeg=ps*KST,kend=kbeg+KST;mbar_wait_sleep(full0+8*slot,(st/NSTAGE)&1);if((ps%NESC)!=ew){while(pe<=cnt&&(ptab_s[pe].x&0xFFFF)<kend)++pe;
        __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
        continue;
}const unsigned char*xs=gbase+slot*SST;while(pe<=cnt){const int2 e=ptab_s[pe];const int kk=e.x&0xFFFF;if(kk>=kend)break;if(lane<M&&kk>=kbeg){const int kl=kk-kbeg,u=kl>>6,kc=kl&63;const __nv_bfloat16 v=*reinterpret_cast<const __nv_bfloat16*>(xs+u*XU+lane*128+(((kc>>3)^((u*Mb+lane)&7))<<4)+(kc&7)*2);cr[lane*CP+(e.x>>16)]+=__int_as_float(e.y)*__bfloat162float(v);}++pe;}
      __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);}mbar_arrive(cbar);
    __syncwarp();
    return;
}const int wr=warp/WSK,wk=warp%WSK;const int g=lane>>2,t4=lane&3;const int q=lane>>3;const int chi=q>>1;int trow[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)trow[mt]=TOKR>=16?mt*16+(lane&7)+8*(q&1):(lane&7);{float accr[2][MT][4];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int mt=0;mt<MT;++mt)accr[h][mt][0]=accr[h][mt][1]=accr[h][mt][2]=accr[h][mt][3]=0.f;
#pragma unroll 1
for(int st=0;st<NSTR;++st){const int slot=st%NSTAGE;mbar_wait(full0+8*slot,(st/NSTAGE)&1);const uint32_t s0=sbase+slot*SST;const int ui=warp;const uint32_t xt=s0+ui*XU;const uint32_t a0=s0+XBY+warp*2048+lane*32;uint32_t bh[8],bo[8];asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bh[0]),"=r"(bh[1]),"=r"(bh[2]),"=r"(bh[3]):"r"(a0));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bh[4]),"=r"(bh[5]),"=r"(bh[6]),"=r"(bh[7]):"r"(a0+16));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bo[0]),"=r"(bo[1]),"=r"(bo[2]),"=r"(bo[3]):"r"(a0+1024));asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(bo[4]),"=r"(bo[5]),"=r"(bo[6]),"=r"(bo[7]):"r"(a0+1040));uint32_t xa[4][MT][4];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)ldsm_x4((PK&&trow[mt]>=M)?zrow:xt+trow[mt]*128+(((2*j+chi)^((ui*Mb+trow[mt])&7))<<4),xa[j][mt][0],xa[j][mt][1],xa[j][mt][2],xa[j][mt][3]);
      // (mgp) WAR-safe hand-back: the arrive's address depends on every value loaded from the slot, so it cannot
{uint32_t dep=0;
#pragma unroll
for(int i=0;i<8;++i)dep^=bh[i]^bo[i];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)dep^=xa[j][mt][0]^xa[j][mt][1]^xa[j][mt][2]^xa[j][mt][3];dep&=a.zero;
        __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot+dep);}
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt){mma_bf16(accr[0][mt],xa[j][mt][0],xa[j][mt][1],xa[j][mt][2],xa[j][mt][3],bh[2*j],bh[2*j+1]);mma_bf16(accr[1][mt],xa[j][mt][0],xa[j][mt][1],xa[j][mt][2],xa[j][mt][3],bo[2*j],bo[2*j+1]);}}
#pragma unroll
for(int mt=0;mt<MT;++mt){const int row=2*t4,tok=mt*16+g;redr[(warp*TOKS+tok)*8+row]=accr[0][mt][0]+accr[1][mt][0];redr[(warp*TOKS+tok)*8+row+1]=accr[0][mt][1]+accr[1][mt][1];redr[(warp*TOKS+tok+8)*8+row]=accr[0][mt][2]+accr[1][mt][2];redr[(warp*TOKS+tok+8)*8+row+1]=accr[0][mt][3]+accr[1][mt][3];}if(tid==0)s_gen=(unsigned)(gen_v/GEN_STEP);named_arrive(3,NC+32);
if(pdl&&a.trig==1)asm volatile("griddepcontrol.launch_dependents;":::"memory");}float acc[NACC][MT][NT][4];
#pragma unroll
for(int c=0;c<NACC;++c)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt)acc[c][mt][nt][0]=acc[c][mt][nt][1]=acc[c][mt][nt][2]=acc[c][mt][nt][3]=0.f;for(int st=NSTR;st<nstt;++st){const int slot=st%NSTAGE;mbar_wait(full0+8*slot,(st/NSTAGE)&1);const uint32_t s0=sbase+slot*SST;
#pragma unroll
for(int uu=0;uu<UPW;++uu){const int ui=wk*UPW+uu;const uint32_t xt=s0+ui*XU;const uint32_t wb=s0+XBY+(warp*UPW+uu)*NT*TU;uint4 lw[NT];uint2 cw[NT];uint32_t b[NT][8];
#pragma unroll
for(int nt=0;nt<NT;++nt){asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(lw[nt].x),"=r"(lw[nt].y),"=r"(lw[nt].z),"=r"(lw[nt].w):"r"(wb+nt*TU+lane*16));asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];":"=r"(cw[nt].x),"=r"(cw[nt].y):"r"(wb+nt*TU+512+lane*8));}uint32_t xa[4][MT][4];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)ldsm_x4((PK&&trow[mt]>=M)?zrow:xt+trow[mt]*128+(((2*j+chi)^((ui*Mb+trow[mt])&7))<<4),xa[j][mt][0],xa[j][mt][1],xa[j][mt][2],xa[j][mt][3]);
      // ((mgp) WAR-safe: the arrive's address depends on every loaded value, see the router piece above)
if(UPW==1&&uu==0){uint32_t dep=0;
#pragma unroll
for(int nt=0;nt<NT;++nt)dep^=lw[nt].x^lw[nt].y^lw[nt].z^lw[nt].w^cw[nt].x^cw[nt].y;
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)dep^=xa[j][mt][0]^xa[j][mt][1]^xa[j][mt][2]^xa[j][mt][3];dep&=a.zero;
        __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot+dep);}
#pragma unroll
for(int nt=0;nt<NT;++nt){decode8(lw[nt].x,lw[nt].y,cw[nt].x,a.base4,&b[nt][0]);decode8(lw[nt].z,lw[nt].w,cw[nt].y,a.base4,&b[nt][4]);}
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt)mma_bf16(acc[(uu*4+j)%NACC][mt][nt],xa[j][mt][0],xa[j][mt][1],xa[j][mt][2],xa[j][mt][3],b[nt][2*j],b[nt][2*j+1]);}if(UPW>1){
      __syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);}}
  if (pdl && a.trig == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // (production's point)
mbar_wait(cbar,0);named_bar(1,NC);
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){const int row=(wr*NT+nt)*8+2*t4;const int tok=mt*16+g;float*r0=red+(wk*TOKS+tok)*RP+row;float v[4];
#pragma unroll
for(int e=0;e<4;++e){v[e]=acc[0][mt][nt][e];
#pragma unroll
for(int c=1;c<NACC;++c)v[e]+=acc[c][mt][nt][e];}*reinterpret_cast<float2*>(r0)=make_float2(v[0],v[1]);*reinterpret_cast<float2*>(r0+8*RP)=make_float2(v[2],v[3]);}named_bar(1,NC);constexpr int R4=R/4;for(int idx=tid;idx<R4*M;idx+=NC){const int tt=idx/R4,row=(idx-tt*R4)*4;float4 v=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int c=0;c<NESC;++c){v.x+=corr[c*CSZ+tt*CP+row];v.y+=corr[c*CSZ+tt*CP+row+1];v.z+=corr[c*CSZ+tt*CP+row+2];v.w+=corr[c*CSZ+tt*CP+row+3];}
#pragma unroll
for(int w=0;w<WSK;++w){const float4 p=*reinterpret_cast<const float4*>(red+(w*TOKS+tt)*RP+row);v.x+=p.x;v.y+=p.y;v.z+=p.z;v.w+=p.w;}
 __nv_bfloat16*o=a.out+(size_t)tt*PN+cta*R+row;
 __nv_bfloat162 lo=__floats2bfloat162_rn(v.x,v.y),hi=__floats2bfloat162_rn(v.z,v.w);uint2 pk;pk.x=*reinterpret_cast<uint32_t*>(&lo);pk.y=*reinterpret_cast<uint32_t*>(&hi);
    // (ours) p_bf = these BF16 values (production's px); the token's sum of squares of p_bf (below); with a.nw (v2)
const float e0=bf_lo(pk.x),e1=bf_hi(pk.x),e2=bf_lo(pk.y),e3=bf_hi(pk.y);if(a.nw!=nullptr){const float4 nwg=__ldg(reinterpret_cast<const float4*>(a.nw+cta*R+row));
 __nv_bfloat162 q0=__floats2bfloat162_rn(__fmul_rn(e0,nwg.x),__fmul_rn(e1,nwg.y));
 __nv_bfloat162 q1=__floats2bfloat162_rn(__fmul_rn(e2,nwg.z),__fmul_rn(e3,nwg.w));uint2 qk;qk.x=*reinterpret_cast<uint32_t*>(&q0);qk.y=*reinterpret_cast<uint32_t*>(&q1);*reinterpret_cast<uint2*>(o)=qk;
    } else {
*reinterpret_cast<uint2*>(o)=pk;}float s=__fmaf_rn(e3,e3,__fmaf_rn(e2,e2,__fmaf_rn(e1,e1,__fmul_rn(e0,e0))));const unsigned gm=0xffu<<(lane&24);s=__fadd_rn(s,__shfl_xor_sync(gm,s,1));s=__fadd_rn(s,__shfl_xor_sync(gm,s,2));s=__fadd_rn(s,__shfl_xor_sync(gm,s,4));if((lane&7)==0)a.ssp[(size_t)tt*(PN/R)+cta]=s;}
}static PFN_cuTensorMapEncodeTiled_v12000 get_encode(){static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;if(!fn){cudaDriverEntryPointQueryResult q;void*p=nullptr;
#if CUDART_VERSION>=12050
const cudaError_t e=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q);
#else
const cudaError_t e=cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);
#endif
if(e==cudaSuccess&&q==cudaDriverEntryPointSuccess)fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);}return fn;}static bool make_map_x3d(CUtensorMap*mp,const void*ptr,uint64_t m,uint64_t k,uint32_t box_rows,uint32_t units){auto fn=get_encode();if(!fn)return false;cuuint64_t dims[3]={64,m,k/64};cuuint64_t strides[2]={k*2,128};cuuint32_t box[3]={64,box_rows,units};cuuint32_t estr[3]={1,1,1};return fn(mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,estr,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;}template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE>static size_t smem_bytes(int pmax){using G=Geo<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE>;return 1024+(size_t)NSTAGE*G::SST+16*NSTAGE+32+(size_t)G::NESC*G::CSZ*4+(size_t)pmax*8+128+(size_t)G::REDR*4;}template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,int NACC>static int64_t launch_mg(const Args&a,const void*x,cudaStream_t stream,int query){using G=Geo<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE>;const size_t smem=smem_bytes<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE>(a.pmax);if(query==1)return(int64_t)smem;if(query==2)return G::NTHR;if(query==3)return NSTAGE;if(a.M<1||a.M>TOKR)return 2;const bool pk=TOKR==8||a.M<TOKR;auto kern=pk?mg_pool_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,NACC,true>:mg_pool_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,NACC,false>;if(query==4||query==5){cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,query==4?mg_pool_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,NACC,false>:mg_pool_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,NACC,true>)!=cudaSuccess)return-1;return fa.numRegs;}static int optin[2]={-1,-1};int&oi=optin[pk?1:0];if(oi<0){int dev=0,mx=0;cudaGetDevice(&dev);cudaDeviceGetAttribute(&mx,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);cudaFuncAttributes fa;if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess)return 3;oi=mx-(int)fa.sharedSizeBytes;if(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,oi)!=cudaSuccess)return 4;}if((int64_t)smem>oi)return 5;CUtensorMap xm;if(!make_map_x3d(&xm,x,(uint64_t)a.M,(uint64_t)PK_,pk?(uint32_t)a.M:(uint32_t)TOKR,G::UPS))return 6;cudaLaunchConfig_t lc={};lc.gridDim=dim3(PN/G::R+a.nxt);lc.blockDim=dim3(G::NTHR);lc.dynamicSmemBytes=smem;lc.stream=stream;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;lc.attrs=at;lc.numAttrs=a.pdl>0?1:0;const cudaError_t err=cudaLaunchKernelEx(&lc,kern,xm,a);return err==cudaSuccess?0:1000+(int64_t)err;}
}  // namespace mgp
int64_t mg_pool(int64_t cfg,int64_t tokr,int64_t ws,int64_t wsr,int64_t x,int64_t m,int64_t out,int64_t ssp,int64_t outr,int64_t ptab,int64_t pmax,int64_t base4,int64_t part,int64_t nw,int64_t tdone,int64_t bias,int64_t ids,int64_t tw,double mult,double reps,double route_scale,int64_t pdl,int64_t trig,int64_t stamp,int64_t stream,int64_t query){mgp::Args a;a.Ws=reinterpret_cast<const uint8_t*>(ws);a.Wsr=reinterpret_cast<const uint8_t*>(wsr);a.out=reinterpret_cast<__nv_bfloat16*>(out);a.ssp=reinterpret_cast<float*>(ssp);a.ptab=reinterpret_cast<const int2*>(ptab);a.outr=reinterpret_cast<float*>(outr);a.part=reinterpret_cast<unsigned long long*>(part);a.gcnt=reinterpret_cast<unsigned long long*>(tdone);a.nw=reinterpret_cast<const float*>(nw);a.bias=reinterpret_cast<const float*>(bias);a.topk_ids=reinterpret_cast<int*>(ids);a.topk_w=reinterpret_cast<float*>(tw);a.stamp=reinterpret_cast<unsigned long long*>(stamp);a.pmax=static_cast<int>(pmax);a.base4=static_cast<uint32_t>(base4);a.M=static_cast<int>(m);a.mult=static_cast<float>(mult);a.reps=static_cast<float>(reps);a.route_scale=static_cast<float>(route_scale);a.pdl=static_cast<int>(pdl);a.trig=static_cast<int>(trig);const void*xp=reinterpret_cast<const void*>(x);cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);const int q=static_cast<int>(query&255);a.nxt=static_cast<int>(query>>8)&255;const int nsq=static_cast<int>(query>>16)&255;
  a.zero = 0u;   // (bits 16..23: ring depth, 0 = production's)
if(a.nxt!=0&&a.nxt!=mgp::NXT)return 7;
  // @@MG_DISPATCH@@
return 1;}
"""
MG_POOL_ROUTE= {16:"pooler",32:"pooler32_r144"}
MG_POOL_STAGES= {16: (5,4),32: (5,4)}
MG_POOL_NST= {16:4}
MG_POOL_PDL_N=2
MG_POOL_NXT=0
MG_POOL_TRIG= {16:0,32:1}
MG_ROUTE_MULT,MG_ROUTE_EPS,MG_ROUTE_SCALE=0.1767766952966369,1e-15,1.0
_MG_POOL_EXT= {}
_MG_POOL_ST= {}
_MG_POOL_CPP= ("#include <torch/extension.h>\n"
 "int64_t mg_pool(int64_t cfg, int64_t tokr, int64_t ws, int64_t wsr, int64_t x, int64_t m, int64_t out, "
 "int64_t ssp, int64_t outr, int64_t ptab, int64_t pmax, int64_t base4, int64_t part, int64_t nw, "
 "int64_t tdone, int64_t bias, int64_t ids, int64_t tw, double mult, double reps, double route_scale, "
 "int64_t pdl, int64_t trig, int64_t stamp, int64_t stream, int64_t query);\n")
def mg_pool_bucket(m):
 return 16 if 9<=m<=16 else 32 if 17<=m<=32 else None
def _mg_pool_cfg_index(name):
 for ci,cfg in enumerate(bfp_SK2_CONFIGS):
  if cfg[0]==name and cfg[1]=="pooler":
   return ci
 raise KeyError(name)
def mg_pool_src(stamp=False):
 lines= []
 for tokr,name in sorted(MG_POOL_ROUTE.items()):
  ci=_mg_pool_cfg_index(name)
  cfg=bfp_SK2_CONFIGS[ci]
  _,_,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  assert n_rows==4096 and R==32 and NWR==UPW and CL==1,cfg
  _,nprod=bfp__sk2_geom(cfg,tokr)
  mt=2 if tokr==32 else 1
  nacc=1 if (mt==2 and nprod>=4 and NT==4)else NACC
  for nstage in MG_POOL_STAGES.get(tokr, (nprod,)):
   assert 4<=nstage<=nprod
   lines.append(f"if (cfg == {ci} && tokr == {tokr} && (nsq == {nstage} || (nsq == 0 && {nstage} == {nprod}))) "
 f"return mgp::launch_mg<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {nacc}>(a, xp, st, q);")
 src=_MG_POOL_CU
 assert src.count("  // @@MG_DISPATCH@@")==1
 src=src.replace("  // @@MG_DISPATCH@@","  "+"\n  ".join(lines))
 return ("#define MG_STAMP 1\n" if stamp else "")+src
def mg_pool_ext(stamp=False):
 if stamp not in _MG_POOL_EXT:
  from torch.utils.cpp_extension import load_inline
  tag="_".join(f"{t}{n.split('_')[0][:2]}{n.split('_')[0][-2:]}" for t,n in sorted(MG_POOL_ROUTE.items()))
  _MG_POOL_EXT[stamp]=load_inline(name="mg_pool_v1_"+tag+ ("_st" if stamp else ""),cpp_sources=_MG_POOL_CPP,
 cuda_sources=mg_pool_src(stamp),functions=["mg_pool"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,verbose=False)
 return _MG_POOL_EXT[stamp]
def mg_pool_prepare(pooler,router,dev):
 _MG_POOL_ST.clear()
 comp=bfp_sk2_compress(pooler.contiguous())
 if comp is None:
  return False
 streams= {}
 for tokr,name in sorted(MG_POOL_ROUTE.items()):
  ci=_mg_pool_cfg_index(name)
  _,_,n_rows,R,NT,NWR,WSK,UPW,NACC,CL=bfp_SK2_CONFIGS[ci]
  lkey= (n_rows,R,NT,NWR,WSK,UPW)
  if lkey not in streams:
   streams[lkey]= (bfp_sk2_stream(comp["packed"],n_rows,R,NT,NWR,WSK,UPW),)+tuple(
 bfp_sk2_table(comp,n_rows,R))
  _MG_POOL_ST[tokr]= (ci,)+streams[lkey]+ (comp["base4"],)
 w=router.float().contiguous()
 hi=w.to(torch.bfloat16)
 lo= (w-hi.float()).to(torch.bfloat16)
 nt,nu=w.shape[0]//8,w.shape[1]//64
 tub=torch.cat([bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(nt,nu,1024),
 bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(nt,nu,1024)],dim=-1)
 _MG_POOL_ST["rstream"]=bfp_sk2_stream(tub,w.shape[0],8,1,1,8,1)
 _MG_POOL_ST["part"]=torch.zeros(32*4*32*8,dtype=torch.int64,device=dev)
 _MG_POOL_ST["cnt"]=torch.zeros(8,dtype=torch.int64,device=dev)
 return True
def mg_pool_run(x,bias,pdl=1,trig=None,raw=False,stamp=None,out=None,nxt=None,nst=None,nw=None):
 m=x.shape[0]
 tokr=mg_pool_bucket(m)
 ci,stream,tab,pmax,b4=_MG_POOL_ST[tokr]
 x=x.contiguous()
 dev=x.device
 if out is None:
  out= (torch.empty((m,4096),dtype=torch.bfloat16,device=dev),
 torch.empty((m,128),dtype=torch.float32,device=dev),
 torch.empty((m,8),dtype=torch.int32,device=dev),
 torch.empty((m,8),dtype=torch.float32,device=dev),
 torch.empty((m,256),dtype=torch.float32,device=dev))
 px,ssp,ids,w,lg=out
 cnt=_MG_POOL_ST["cnt"]
 rc=mg_pool_ext(stamp is not None).mg_pool(
 ci,tokr,stream.data_ptr(),_MG_POOL_ST["rstream"].data_ptr(),x.data_ptr(),m,px.data_ptr(),ssp.data_ptr(),
 lg.data_ptr(),tab.data_ptr(),pmax,b4,_MG_POOL_ST["part"].data_ptr(),nw.data_ptr()if nw is not None else 0,cnt.data_ptr(),
 bias.data_ptr(),ids.data_ptr(),w.data_ptr(),MG_ROUTE_MULT,MG_ROUTE_EPS,MG_ROUTE_SCALE,
 MG_POOL_PDL_N if pdl else 0,MG_POOL_TRIG.get(tokr,0)if trig is None else trig,
 stamp.data_ptr()if stamp is not None else 0,torch.cuda.current_stream().cuda_stream,
 ((MG_POOL_NXT if nxt is None else nxt)<<8)| ((MG_POOL_NST.get(tokr,0)if nst is None else nst)<<16))
 assert rc==0, f"mg_pool rc={rc} m={m}"
 return (px,ssp,ids,w,lg)if raw else (px,ssp,ids,w)
def mg_pool_check(router,bias,pooler=None,nw=None,ref_pool=None,ref_route=None,cases=(9,12,16,17,25,32),seed=97,log=print,nxts=(0,)):
 dev=bias.device
 gen=torch.Generator(device=dev).manual_seed(seed)
 rw=router.double()
 bad= []
 info= []
 for t in cases:
  if mg_pool_bucket(t)not in _MG_POOL_ST:
   continue
  x= (torch.randn((t,8192),generator=gen,device=dev)* (1.0+0.1*torch.randn(8192,generator=gen,device=dev))).to(torch.bfloat16)
  px,ssp,ids,w,lg=mg_pool_run(x,bias,0,raw=True,nxt=nxts[0])
  again= [mg_pool_run(x,bias,0,raw=True,nxt=n,nst=ns)for n in nxts
 for ns in MG_POOL_STAGES.get(mg_pool_bucket(t), (0,))for _ in range(2)]
  again.append(mg_pool_run(x,bias,1,raw=True,nxt=nxts[-1]))
  ref_l=x.double()@rw.t()
  torch.cuda.synchronize()
  el=float((lg.double()-ref_l).abs().max()/ref_l.abs().max())
  sq=px.float().view(t,128,32).double().pow(2).sum(-1)
  es=float(((ssp.double()-sq).abs()/sq.clamp(min=1e-30)).max())
  if ref_pool is not None:
   rp=ref_pool(x)
   torch.cuda.synchronize()
   epx=int((px.view(torch.int16)!=rp.view(torch.int16)).sum())
   pok=epx==0
  else:
   rp=torch.mm(x,pooler.t())
   epx=float((px.float()-rp.float()).norm()/rp.float().norm())
   pok=epx<1e-2
  rok,rinf=_rpf_route_ok(ids,w,ref_l.float(),bias)
  rok2,rinf2=True,None
  if ref_route is not None:
   rids,rww=ref_route(lg)
   torch.cuda.synchronize()
   rok2=bool((rids==ids).all())and bool((rww==w).all())
   rinf2="rp bitwise" if rok2 else f"rp diff ids {int((rids != ids).sum())} w {float((rww - w).abs().max()):.1e}"
  same=all(all(bool((a_==b_).all())for a_,b_ in zip((px,ssp,ids,w,lg),ag))for ag in again)
  v2="v2 -"
  if nw is not None:
   q,ssp2,ids2,w2,lg2=mg_pool_run(x,bias,0,raw=True,nw=nw)
   ref_px=rp if ref_pool is not None else px
   refq= (ref_px.float()*nw.float()[None,:]).to(torch.bfloat16)
   torch.cuda.synchronize()
   qd=int((q.view(torch.int16)!=refq.view(torch.int16)).sum())
   o2=all(bool((a_==b_).all())for a_,b_ in zip((ssp,ids,w,lg), (ssp2,ids2,w2,lg2)))
   v2= f"v2 q diff {qd} rest {'same' if o2 else 'DIFF'}"
   same=same and qd==0 and o2
  rdiff="" if same else str([[int((a_!=b_).sum())for a_,b_ in zip((px,ssp,ids,w,lg),ag)]for ag in again])
  info.append((t, f"logits {el:.1e}", f"ssp {es:.1e}", f"px diff {epx}",rinf,rinf2, f"repeat {same}{rdiff}",v2))
  if not (el<1e-4 and es<1e-5 and pok and rok and rok2 and same):
   bad.append(info[-1])
 ok=bool(info)and not bad
 log(f"mg_pool: check {'ok' if ok else 'FAILED: ' + str(bad)} {info}")
 return ok,info
MGA_T= (16,)
if tuple(MGA_T)== (16,):
 MG_POOL_ROUTE= {16:"pooler"}
MGA_ON= [True]
MGA_OK= [False]
MGA_MG3X= {"mid": (),"main32": ()}
MGA_TOL=2e-2
_MGA_STASH= [None]
_MGA_V= {}
_MGA_THREADS= []
_mga_ldense_prod=_ldense
_mga_router_prod=_router
_mga_rp_moe_prod=_rp_moe
_mga_prebuild_prod=_prebuild
_mga_prepare_prod=prepare
def _mga_active(t):
 return MGA_ON[0]and MGA_OK[0]and t in MGA_T
def _mga_vst(t):
 if t not in _MGA_V:
  v=_VJ_ST[0]
  vx=dict(v,mods={k:tuple(d)+tuple(MGA_MG3X.get(k, ()))for k,d in v["mods"].items()})
  _MGA_V[t]=m23_pick(vx,t)
 return _MGA_V[t]
def _mga_moe(q,ssp,ids,w,state,ls):
 return mg3_run(q,ssp,state["pre_norm_w"],RMS_EPS,ids,w,ls,_mga_vst(q.shape[0]),v2=True)
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 if layer=="pooler" and _mga_active(x.shape[0]):
  q,ssp,ids,w=mg_pool_run(x,state["rt_bias"],pdl=1 if pdl else 0,nw=state["pre_norm_w"])
  _MGA_STASH[0]= (q,ssp,ids,w)
  return q
 return _mga_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
def _router(x,state,cfg=None):
 if _mga_active(x.shape[0])and _MGA_STASH[0]is not None:
  return _MGA_STASH[0][1]
 return _mga_router_prod(x,state,cfg)if cfg is not None else _mga_router_prod(x,state)
def _rp_moe(logits,pooled,state,local_start,pdl=1):
 st=_MGA_STASH[0]
 if _mga_active(pooled.shape[0])and st is not None and st[0]is pooled:
  _MGA_STASH[0]=None
  q,ssp,ids,w=st
  return _mga_moe(q,ssp,ids,w,state,_vj_ls(local_start,q.device)),ids
 return _mga_rp_moe_prod(logits,pooled,state,local_start,pdl)
def _prebuild():
 import threading
 err= []
 def job():
  try:
   mg_pool_ext()
   if _VJ_ST:
    import concurrent.futures as cf
    ds=list(dict.fromkeys(_mg3_defs(_mga_vst(t),t,True)for t in MGA_T))
    with cf.ThreadPoolExecutor(len(ds))as ex:
     list(ex.map(_mg3_ext,ds))
  except Exception as exc:
   err.append(exc)
 if MGA_ON[0]:
  th=threading.Thread(target=job)
  th.start()
  _MGA_THREADS.append((th,err))
 _mga_prebuild_prod()
def _mga_selftest(weights,state):
 dev=weights["qkv_gate"].device
 for th,err in _MGA_THREADS:
  th.join()
  if err:
   return False, f"build failed: {repr(err[0])[:200]}"
 _MGA_V.clear()
 if not mg_pool_prepare(weights["pooler"],weights["router"],dev):
  return False,"mg_pool_prepare: no 12-bit pooler stream"
 def ref_pool(x):
  return _pj_run(x,"pooler",bfp__sk2_tokr(x.shape[0]),0)
 def ref_route(lg):
  z=torch.zeros((lg.shape[0],D_EXPERT),dtype=torch.bfloat16,device=lg.device)
  ids,w,_=_rp_route_norm(lg,z,state,0)
  return ids,w
 ok,info=mg_pool_check(weights["router"].float(),state["rt_bias"],weights["pooler"],ref_pool=ref_pool,
 ref_route=ref_route,log=lambda s:None,nw=state["pre_norm_w"])
 if not ok:
  return False, f"mg_pool_check failed: {str(info)[:300]}"
 g=torch.Generator(device=dev).manual_seed(4711)
 ls=torch.zeros(1,dtype=torch.int32,device=dev)
 worst,n,skipped=0.0,0,0
 tried=0
 for t in (9,12,16,17,24,32):
  if mg_pool_bucket(t)not in MGA_T or mg_pool_bucket(t)not in _MG_POOL_ST:
   continue
  for scale in (0.05,1.0,20.0):
   tried+=1
   x= (torch.randn((t,HIDDEN),generator=g,device=dev)*scale).to(torch.bfloat16)
   px=ref_pool(x)
   lg=_mga_router_prod(x,state)
   ids0,w0,xn=_rp_route_norm(lg,px,state,0)
   y0=vj_run(xn,ids0,w0,ls,_VJ_ST[0])
   q,ssp,ids1,w1=mg_pool_run(x,state["rt_bias"],pdl=0,nw=state["pre_norm_w"])
   y1=_mga_moe(q,ssp,ids1,w1,state,ls)
   y1b=_mga_moe(q,ssp,ids1,w1,state,ls)
   torch.cuda.synchronize()
   if not (bool(torch.isfinite(y1.float()).all())and bool(torch.isfinite(y1b.float()).all())):
    return False, f"non-finite MoE output at T={t}"
   if not bool((ids0==ids1).all()):
    skipped+=1
    continue
   r=float((y1.float()-y0.float()).norm()/y0.float().norm().clamp(min=1e-30))
   rb=float((y1b.float()-y1.float()).norm()/y1.float().norm().clamp(min=1e-30))
   worst=max(worst,r,rb)
   n+=1
 if n<max(4,tried-2)or worst>MGA_TOL:
  return False, f"MoE path: {n} cases ({skipped} tie-skipped), worst rel L2 {worst:.1e}"
 return True, f"pooler {info if len(str(info)) < 200 else 'ok'}; MoE path {n} cases ({skipped} tie-skipped), worst rel L2 {worst:.1e}"
def prepare(weights):
 state=_mga_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and MGA_ON[0]:
  t0=time.time()
  try:
   ok,msg=_mga_selftest(weights,state)
  except Exception as exc:
   ok,msg=False, f"{type(exc).__name__}: {str(exc)[:300]}"
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
  MGA_OK[0]=ok
  torch.cuda.synchronize()
  pass
 return state
_PJ_CU=r"""// [pooler; router_hi; router_lo] GEMM with FP32 output and the unpooler), which production runs on cuBLASLt without
// memory: every CTA parks its FP32 tile in its own shared memory, one cluster barrier, then CTA r sums tokens
// and stores them; a second cluster barrier keeps the tiles alive until every peer has read them.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>
namespace pjg{namespace{
#define PJD __device__ __forceinline__
PJD uint32_t s_addr(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}PJD void mb_init(uint32_t b,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(n):"memory");}PJD void mb_expect(uint32_t b,int bytes){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(bytes):"memory");}PJD void mb_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}PJD bool mb_try(uint32_t b,int ph){uint32_t ok;asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}":"=r"(ok):"r"(b),"r"(ph):"memory");return ok!=0;}PJD void mb_wait(uint32_t b,int ph){for(int it=0;it<(1<<26);++it)if(mb_try(b,ph))return;__trap();}PJD bool mb_try_cl(uint32_t b,int ph){uint32_t ok;asm volatile("{.reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}":"=r"(ok):"r"(b),"r"(ph):"memory");return ok!=0;}PJD void mb_wait_cl(uint32_t b,int ph){for(int it=0;it<(1<<26);++it)if(mb_try_cl(b,ph))return;__trap();}PJD void tma2(uint32_t dst,const CUtensorMap*tm,int c0,int c1,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"" [%0], [%1, {%2, %3}], [%4], %5;"::"r"(dst),"l"(tm),"r"(c0),"r"(c1),"r"(bar),"l"(pol):"memory");}PJD void bulk1(uint32_t dst,const void*src,int bytes,uint32_t bar,uint64_t pol){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");}PJD uint64_t sdesc(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62);}PJD void gdc_wait(){asm volatile("griddepcontrol.wait;":::"memory");}PJD void gdc_launch(){asm volatile("griddepcontrol.launch_dependents;":::"memory");}PJD uint32_t cl_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}PJD void cl_sync(){asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;":::"memory");}PJD uint32_t cl_map(uint32_t a,uint32_t rank){uint32_t d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(a),"r"(rank));
  return d;
}PJD float4 ld_cl(uint32_t a){float4 v;asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(a):"memory");return v;}PJD void mma128(float*a,uint64_t da,uint64_t db){asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;":"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]):"l"(da),"l"(db));}PJD void push4(uint32_t remote,float4 v,uint32_t rbar){asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"::"r"(remote),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rbar):"memory");}PJD void add4(float4&v,const float4&u){v.x+=u.x;v.y+=u.y;v.z+=u.z;v.w+=u.w;}template<int NWG,int S,int ST,int OF32,int WBLK,int EPI=0,int WGD=1>__global__ void __launch_bounds__(NWG*128+32,1)pj_gemm(const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,void*__restrict__ out,const __nv_bfloat16*__restrict__ wblk,int m,int n,int nkb_all,int pdl){constexpr int R=64*NWG,WB=R*128,XB=128*128,SB=WB+XB,NC=NWG*128,TS=R+4;constexpr int GPR=(16+S-1)/S;static_assert(128*TS*4<=ST*SB,"tile does not fit the ring");extern __shared__ unsigned char sm_raw[];unsigned char*sm=(unsigned char*)(((uintptr_t)sm_raw+1023)&~(uintptr_t)1023);const uint32_t base=s_addr(sm),full=base+ST*SB,empty=full+ST*8,rbar=empty+ST*8;const uint32_t recv=(rbar+8+15)&~15u;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;const int rank=S>1?(int)cl_rank():0;const int tile=blockIdx.x/S,row0=tile*R;const int kb0=nkb_all*rank/S,nkb=nkb_all*(rank+1)/S-kb0;if(pdl&4)gdc_launch();if(tid==NC){for(int i=0;i<ST;++i){mb_init(full+i*8,1);mb_init(empty+i*8,NWG*4);}if constexpr(EPI==1&&S>1){mb_init(rbar,1);int mine=0;for(int j=rank;j<16;j+=S)++mine;mb_expect(rbar,(S-1)*mine*NC*16);}
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;":::"memory");}
  __syncthreads();
if constexpr(EPI==1&&S>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");float a[64];if(warp==NWG*4){if(lane==0){uint64_t pw,px;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));const __nv_bfloat16*wsrc=wblk+((size_t)tile*nkb_all+kb0)*(R*64);auto ldw=[&](int i,int s){if constexpr(WBLK)bulk1(base+s*SB,wsrc+(size_t)i*(R*64),WB,full+s*8,pw);else tma2(base+s*SB,&tw,(kb0+i)*64,row0,full+s*8,pw);};const int npre=nkb<ST?nkb:ST;for(int i=0;i<npre;++i)mb_expect(full+i*8,SB);
      if (pdl & 1) {
int nw=(pdl&16)?1:(pdl&32)?2:npre;nw=nw<npre?nw:npre;for(int i=0;i<nw;++i)ldw(i,i);gdc_wait();for(int i=0;i<nw;++i)tma2(base+i*SB+WB,&tx,(kb0+i)*64,0,full+i*8,px);for(int i=nw;i<npre;++i){ldw(i,i);tma2(base+i*SB+WB,&tx,(kb0+i)*64,0,full+i*8,px);}
      } else {
for(int i=0;i<npre;++i){ldw(i,i);tma2(base+i*SB+WB,&tx,(kb0+i)*64,0,full+i*8,px);}}for(int i=ST;i<nkb;++i){const int s=i%ST;mb_wait(empty+s*8,((i/ST)-1)&1);mb_expect(full+s*8,SB);ldw(i,s);tma2(base+s*SB+WB,&tx,(kb0+i)*64,0,full+s*8,px);}}
    __syncwarp();
} else {
const int g=warp>>2;
#pragma unroll
for(int j=0;j<64;++j)a[j]=0.f;
#pragma unroll 1
for(int i=0;i<nkb;++i){const int s=i%ST;mb_wait(full+s*8,(i/ST)&1);asm volatile("wgmma.fence.sync.aligned;":::"memory");const uint32_t wa=base+s*SB+g*8192,xa=base+s*SB+WB;
#pragma unroll
for(int k=0;k<4;++k)mma128(a,sdesc(wa+k*32),sdesc(xa+k*32));asm volatile("wgmma.commit_group.sync.aligned;":::"memory");asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(WGD):"memory");if(i>=WGD&&lane==0)mb_arrive(empty+((i-WGD)%ST)*8);}asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int j=0;j<64;++j)asm volatile("":"+f"(a[j])::"memory");}if constexpr(EPI==1){if(pdl&8)gdc_launch();if constexpr(S>1)asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");if(warp>=NWG*4)return;const int wr=(warp>>2)*64+(warp&3)*16+(lane>>2);auto emit=[&](int j,float4 v){const int t=j*8+(lane&3)*2;const size_t o=(size_t)t*n+row0+wr;if constexpr(OF32){float*p=(float*)out+o;if(t<m){p[0]=v.x;p[8]=v.z;}if(t+1<m){p[n]=v.y;p[n+8]=v.w;}
      } else {
 __nv_bfloat16*p=(__nv_bfloat16*)out+o;if(t<m){p[0]=__float2bfloat16_rn(v.x);p[8]=__float2bfloat16_rn(v.z);}if(t+1<m){p[n]=__float2bfloat16_rn(v.y);p[n+8]=__float2bfloat16_rn(v.w);}}};if constexpr(S==1){
#pragma unroll
for(int j=0;j<16;++j)emit(j,make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]));
    } else {
#pragma unroll
for(int j=0;j<16;++j){const int dst=j%S;if(dst!=rank){const int slot=rank-(rank>dst);const uint32_t loc=recv+(uint32_t)(((slot*GPR+j/S)*NC+tid)*16);push4(cl_map(loc,dst),make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),cl_map(rbar,dst));}}mb_wait_cl(rbar,0);
#pragma unroll
for(int j=0;j<16;++j){if(j%S!=rank)continue;float4 v=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int q=0;q<S;++q){if(q==rank)add4(v,make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]));else add4(v,*(const float4*)(sm+(recv-base)+((q-(q>rank))*GPR+j/S)*NC*16+tid*16));}emit(j,v);}}
    return;
}
  __syncthreads();  // every wgmma retired and every copy landed: the ring is free for the tile
if(pdl&8)gdc_launch();float*T=(float*)sm;if(warp<NWG*4){const int wr=(warp>>2)*64+(warp&3)*16+(lane>>2);
#pragma unroll
for(int j=0;j<16;++j){const int t=j*8+(lane&3)*2;T[t*TS+wr]=a[4*j];T[(t+1)*TS+wr]=a[4*j+1];T[t*TS+wr+8]=a[4*j+2];T[(t+1)*TS+wr+8]=a[4*j+3];}}
  if constexpr (S > 1) cl_sync();  // (also a CTA barrier) every CTA's tile is parked
else __syncthreads();const int t0=128*rank/S,t1=128*(rank+1)/S;const int tend=t1<m?t1:m;constexpr int CPR=R/8;for(int idx=tid;idx<(tend-t0)*CPR;idx+=NC+32){const int t=t0+idx/CPR,c=(idx%CPR)*8;const uint32_t off=(uint32_t)((t*TS+c)*4);float4 v0,v1;if constexpr(S==1){v0=*(const float4*)(sm+off);v1=*(const float4*)(sm+off+16);
    } else {
v0=make_float4(0.f,0.f,0.f,0.f);v1=v0;
#pragma unroll
for(int q=0;q<S;++q){if(q==rank||(pdl&64)){add4(v0,*(const float4*)(sm+off));add4(v1,*(const float4*)(sm+off+16));
        } else {
add4(v0,ld_cl(cl_map(base+off,q)));add4(v1,ld_cl(cl_map(base+off+16,q)));}}}const size_t o=(size_t)t*n+row0+c;if constexpr(OF32){float4*p=(float4*)((float*)out+o);p[0]=v0;p[1]=v1;
    } else {
 __nv_bfloat162 h0=__floats2bfloat162_rn(v0.x,v0.y),h1=__floats2bfloat162_rn(v0.z,v0.w);
 __nv_bfloat162 h2=__floats2bfloat162_rn(v1.x,v1.y),h3=__floats2bfloat162_rn(v1.z,v1.w);uint4 u;u.x=*(uint32_t*)&h0;u.y=*(uint32_t*)&h1;u.z=*(uint32_t*)&h2;u.w=*(uint32_t*)&h3;*(uint4*)((__nv_bfloat16*)out+o)=u;}}if constexpr(S>1)cl_sync();}__global__ void __launch_bounds__(512)pj_pred(long long ns,int*sink){extern __shared__ int pred_sm[];asm volatile("griddepcontrol.launch_dependents;":::"memory");
  unsigned long long t0, t;
asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t0));for(int it=0;it<(1<<22);++it){asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));if((long long)(t-t0)>=ns)break;}if(threadIdx.x==0&&ns<0){pred_sm[0]=1;sink[blockIdx.x]=pred_sm[0];}}using EncFn=CUresult(*)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);static int pj_map(CUtensorMap*tm,int64_t p,int k,int rows,int box_rows){static EncFn enc=nullptr;if(!enc){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q);if(!enc)return-100;}cuuint64_t dims[2]={(cuuint64_t)k,(cuuint64_t)rows},str[1]={(cuuint64_t)k*2};cuuint32_t box[2]={64,(cuuint32_t)box_rows},es[2]={1,1};return(int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,str,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);}template<int NWG,int S,int ST,int OF32,int WBLK,int EPI=0,int WGD=1>int pj_launch_t(int64_t w,int64_t x,int64_t out,int m,int n,int k,int64_t stream,int pdl,int query){constexpr int R=64*NWG,SB=(R+128)*128,GPR=(16+S-1)/S;constexpr int RECV=(EPI==1&&S>1)?(S-1)*GPR*NWG*128*16:0;constexpr int bytes=ST*SB+ST*16+32+RECV+1024;static_assert(bytes<=232448,"shared memory");auto fn=pj_gemm<NWG,S,ST,OF32,WBLK,EPI,WGD>;static bool ready=false;if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return-(int)e;if(S>1){e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return-(int)e;}ready=true;}if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+(int)fa.localSizeBytes;}if(query==0&&(m<1||m>128||n%R||k%64||k<64*S))return-1;cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((unsigned)((n/R)*S));cfg.blockDim=dim3(NWG*128+32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;cudaLaunchAttribute attr[2]={};
  int na = 0;
if(S>1){
    attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=S;
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    na++;
}
  if (pdl & 1) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
}cfg.attrs=attr;cfg.numAttrs=na;if(query==1){
    int v = 0;
cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,(void*)fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}{cudaError_t pre=cudaPeekAtLastError();if(pre!=cudaSuccess)return 100000+(int)pre;}CUtensorMap tw,tx;int e=0;if(!WBLK){e=pj_map(&tw,w,k,n,R);if(e)return 1000+e;
  } else {
memset(&tw,0,sizeof(tw));}e=pj_map(&tx,x,k,m,128);if(e)return 2000+e;cudaError_t le=cudaLaunchKernelEx(&cfg,fn,tw,tx,(void*)out,(const __nv_bfloat16*)w,m,n,k/64,pdl);if(le!=cudaSuccess){cudaGetLastError();return(int)le+1000*(int)bytes/1024;}return 0;}
}  // namespace
}  // namespace pjg
int pj_launch(int id,int64_t w,int64_t x,int64_t out,int m,int n,int k,int64_t stream,int pdl,int query){using namespace pjg;switch(id){
@@PJ_CASES@@
}return-2;}int pj_pred_launch(int ctas,long long ns,int smem,int64_t sink,int64_t stream){using namespace pjg;if(smem>48*1024){cudaError_t e=cudaFuncSetAttribute(pj_pred,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);if(e!=cudaSuccess)return-(int)e;}pj_pred<<<ctas,512,smem,(cudaStream_t)stream>>>(ns,(int*)sink);return(int)cudaGetLastError();}
"""
PJ_INSTS= {
 "u1s1": (1,1,8,0,0),
 "u1s1b": (1,1,8,0,1),
 "u1s1b9": (1,1,9,0,1),
 "u2s2": (2,2,6,0,0),
 "u2s2b": (2,2,6,0,1),
 "u1s2b": (1,2,8,0,1),
 "u1s3b": (1,3,8,0,1),
 "f2s3": (2,3,6,1,0),
 "f2s3b": (2,3,6,1,1),
 "f2s3b7": (2,3,7,1,1),
 "f1s2b4": (1,2,4,1,1),
 "f2s3be": (2,3,5,1,1,1,1),
 "f2s3be2": (2,3,5,1,1,1,2),
 "u1s1be": (1,1,8,0,1,1,1),
 "u1s1be2": (1,1,8,0,1,1,2),
 "u2s2be2": (2,2,6,0,1,1,2),
 "u1s2be2": (1,2,8,0,1,1,2),
 "u1s3be2": (1,3,8,0,1,1,2),
 "u1s3e2": (1,3,8,0,0,1,2),
 }
PJ_CPP= ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
 "int pj_launch(int id,int64_t w,int64_t x,int64_t out,int m,int n,int k,int64_t stream,int pdl,int query);\n"
 "int pj_pred_launch(int ctas,long long ns,int smem,int64_t sink,int64_t stream);\n")
def pj_src(cu,names):
 cases="\n".join(f"  case {i}: return pj_launch_t<{','.join(map(str, PJ_INSTS[nm]))}>(w,x,out,m,n,k,stream,pdl,query);"
 for i,nm in enumerate(sorted(set(names))))
 return cu.replace("@@PJ_CASES@@",cases)
def pj_build(cu,names,tag="v1"):
 import hashlib
 from torch.utils.cpp_extension import load_inline
 src=pj_src(cu,names)
 return load_inline(name=f"pj128_{tag}_" +hashlib.sha256((PJ_CPP+src).encode()).hexdigest()[:12],
 cpp_sources=PJ_CPP,cuda_sources=src,functions=["pj_launch","pj_pred_launch"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"],
 no_implicit_headers=True,with_pytorch_error_handling=False,
 verbose=False)
def pj_block_w(w,rows):
 n,k=w.shape
 col=torch.arange(64,device=w.device)[None,:]^ ((torch.arange(rows,device=w.device)[:,None]&7)*8)
 v=w.reshape(n//rows,rows,k//64,64).permute(0,2,1,3)
 return v.gather(-1,col.expand(n//rows,k//64,rows,64)).contiguous()
def pj_plan(ext,names,name,w,blocks=None):
 nwg,s,st,of32,wblk=PJ_INSTS[name][:5]
 n,k=w.shape
 if w.dtype!=torch.bfloat16 or n% (64*nwg)or k%64 or k<64*s:
  return None
 idx=sorted(set(names)).index(name)
 wp=w.contiguous()
 if wblk:
  blocks= {}if blocks is None else blocks
  key= (id(w),64*nwg)
  if key not in blocks:
   blocks[key]=pj_block_w(wp,64*nwg)
  wp=blocks[key]
 p=dict(name=name,fn=ext.pj_launch,idx=idx,w=wp,n=n,k=k,f32=bool(of32))
 p["regs"]=ext.pj_launch(idx,0,0,0,128,n,k,0,0,2)
 p["occ"]=ext.pj_launch(idx,0,0,0,128,n,k,0,0,1)
 p["ctas"]= (n// (64*nwg))*s
 return p
def pj_run(p,x,pdl=0,out=None):
 x=x.contiguous()
 m=x.shape[0]
 if out is None:
  out=torch.empty((m,p["n"]),dtype=torch.float32 if p["f32"]else torch.bfloat16,device=x.device)
 rc=p["fn"](p["idx"],p["w"].data_ptr(),x.data_ptr(),out.data_ptr(),m,p["n"],p["k"],
 torch.cuda.current_stream().cuda_stream,pdl,0)
 assert rc==0, f"pj {p['name']} launch rc={rc}"
 return out
def pj_verify(run,w,ms,f32):
 n,k=w.shape
 dev=w.device
 for i in range(0,k,128*8):
  rows=min(128,k-i)
  x=torch.zeros((128,k),dtype=torch.bfloat16,device=dev)
  x[torch.arange(rows,device=dev),i+torch.arange(rows,device=dev)]=1
  got=run(x)[:rows]
  if not torch.equal(got.float(),w[:,i:i+rows].t().float()):
   return f"one-hot at {i}"
 gen=torch.Generator(device=dev).manual_seed(13)
 for m in ms:
  x=torch.randn((m,k),generator=gen,device=dev)
  x[m-1].zero_()
  x[m-1, (11*131+m)%k]=16.0
  x=x.to(torch.bfloat16)
  ref=x.double()@w.double().T
  if not f32:
   ref=ref.to(torch.bfloat16).double()
  out=run(x).double()
  diff=out-ref
  rel=float(diff.norm()/ref.norm())
  rows=diff.norm(dim=1)/torch.maximum(ref.norm(dim=1),0.1*ref.norm(dim=1).mean())
  lim=1e-5 if f32 else 2.5e-3
  if not bool(torch.isfinite(out).all())or rel>lim or float(rows.max())>4*lim:
   return f"random m={m} err {rel:.1e} row {float(rows.max()):.1e}"
 return None
PJ128_ROUTE= {("unpooler",128): ("u1s1be",9), ("fold",128): ("f2s3be",41)}
_PJ128_EXT= []
_PJ128_ST= {}
def _pj128_names():
 return sorted({v[0]for v in PJ128_ROUTE.values()})
def _pj128_ext():
 if not _PJ128_EXT and _pj128_names():
  _PJ128_EXT.append(pj_build(_PJ_CU,_pj128_names(),"l1"))
 return _PJ128_EXT[0]if _PJ128_EXT else None
_pj128_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   _pj128_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)if _pj128_names()else None
 if th:
  th.start()
 _pj128_prebuild_prod()
 if th:
  th.join()
 if err:
  pass
def _pj128_entry(key,x):
 e=_PJ128_ST.get((key,x.shape[0]))
 if e is None or x.dtype!=torch.bfloat16 or x.dim()!=2 or x.shape[1]!=e[0]["k"]:
  return None
 return e
_pj128_ldense_prod=_ldense
def _ldense(x,state,layer,n=None,pdl=0,stream=True,cfg=None,tpdl=0,pf=0,tc=False,wpdl=None,gov=None):
 if layer=="unpooler":
  e=_pj128_entry("unpooler",x)
  if e is not None and (n is None or n==e[0]["n"]):
   x=x.contiguous()
   if x.data_ptr()%16==0:
    return pj_run(e[0],x,e[1]if _LOPTS[0]["pdl"]else 0)
 return _pj128_ldense_prod(x,state,layer,n,pdl,stream,cfg,tpdl,pf,tc,wpdl,gov)
_pj128_rt_pool_route_prod=_rt_pool_route
def _rt_pool_route(x,state,pdl=1,x16=0,local_start=None):
 e=_pj128_entry("fold",x)
 if e is None or not RP_FOLDK[0]or local_start is not None or x16:
  return _pj128_rt_pool_route_prod(x,state,pdl,x16,local_start)
 x=x.contiguous()
 if x.data_ptr()%16:
  return _pj128_rt_pool_route_prod(x,state,pdl,x16,local_start)
 g=pj_run(e[0],x,e[1]if (pdl&1)else 0)
 ids,w,xn=_rp_route_norm(g,None,state,pdl&1)
 return ids,w,xn,None
_pj128_prepare_prod=prepare
def prepare(weights):
 state=_pj128_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and _pj128_names():
  t=time.time()
  _PJ128_ST.clear()
  log= []
  try:
   ext=_pj128_ext()
   ws= {"unpooler":weights["unpooler"].contiguous(),"fold":state.get("rt_wcat")}
   blocks= {}
   for (key,T), (name,bits)in sorted(PJ128_ROUTE.items()):
    w=ws.get(key)
    if w is None or w.dtype!=torch.bfloat16:
     log.append(f"{key} {T}: no weight")
     continue
    p=pj_plan(ext,_pj128_names(),name,w,blocks)
    bad="shape" if p is None else ("dtype" if p["f32"]!= (key=="fold")else None)
    for b in sorted({0,bits}):
     bad=bad or pj_verify(lambda x,p=p,b=b:pj_run(p,x,b),w, [T,T-27],p["f32"])
    log.append(f"{key} {T} {name}/{bits} {bad or 'ok'}")
    if bad is None:
     _PJ128_ST[(key,T)]= (p,bits)
  except Exception as exc:
   _PJ128_ST.clear()
   log.append(f"FAILED {type(exc).__name__}: {str(exc)[:300]}")
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
  torch.cuda.synchronize()
  pass
 return state
RS_RT8=True
RS_OET8=True
RS_QE16=True
RS_O21=True
RS_YBF128=True
RS_G3=True
RS_LOG= []
if RS_G3 and "-DOKC_GATHB=3" not in MO_VSTS[MO_KFN][5]["main32"]:
 MO_VSTS[MO_KFN]=MO_VSTS[MO_KFN][:5]+ (dict(MO_VSTS[MO_KFN][5],main32=tuple(MO_VSTS[MO_KFN][5]["main32"])+ ("-DOKC_GATHB=3",)),)
if RS_RT8:
 FXP_RT[8]=2
if RS_OET8:
 TL2_OET.add(("o",8))
 FXP_B1G[8]=4
if RS_O21 and ("o",128)in N2_ROUTE:
 N2_ROUTE[("o",128)]= (N2_ROUTE[("o",128)][0],21)
_rs_mo_vsts_prod=_mo_vsts
def _mo_vsts(weights,names):
 out=_rs_mo_vsts_prod(weights,names)
 v=out.get(MO_KFN)
 if RS_YBF128 and v is not None and "main160" in v["mods"]and "-DOKC_SWYBF=1" in v["mods"].get("main", ()):
  nv= {k:x for k,x in v.items()if not k.startswith("_m23_")}
  nv["mods"]= {k:d for k,d in v["mods"].items()if k!="main160"}
  nv["dk3"]=tuple(b for b in v.get("dk3", ())if b!="main160")
  out[MO_KFN]=nv
  RS_LOG.append("ybf128: main160 dropped (T > 32 on the SWYBF main)")
 return out
_rs_prepare_prod=prepare
def prepare(weights):
 state=_rs_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and RS_QE16:
  msg="off"
  try:
   st=_NP_ST.get(("qkv_gate",16))
   if st is not None and not st.get("pdl_or"):
    dev=weights["qkv_gate"].device
    g=torch.Generator(device=dev).manual_seed(4243)
    same=True
    for m in (9,16):
     x=torch.randn((m,st["k"]),device=dev,generator=g).bfloat16()
     a=torch.empty((m,st["n"]),dtype=torch.bfloat16,device=dev)
     b=torch.empty_like(a)
     _np_launch(st,x,a,NP_PDL16)
     _np_launch(st,x,b,NP_PDL16|4)
     torch.cuda.synchronize()
     same&=bool(torch.equal(a,b))
    if same:
     st["pdl_or"]=4
    msg="on (equal)" if same else "OFF (outputs differ)"
  except Exception as exc:
   msg= f"OFF ({type(exc).__name__}: {str(exc)[:120]})"
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
  RS_LOG.append(f"qe16: {msg}")
 if weights["qkv_gate"].is_cuda:
  pass
 return state
_V1A_P32_CU = r"""#ifndef V1A_P32
#define V1A_P32 0
#endif
#ifndef V1A_HOIST
#define V1A_HOIST 0
#endif
namespace sli{__device__ __forceinline__ void cp16(uint32_t d,const void*s){asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"::"r"(d),"l"(s):"memory");}__device__ __forceinline__ void bsync(int id,int n){asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");}__device__ __forceinline__ uint32_t ex2e4(float x0,float x1,float x2,float x3){
#if V1A_P32
return e4x4(ex2(x0),ex2(x1),ex2(x2),ex2(x3));
#else
#endif
}
#define SLI2_D16(o)"+f"(d[o]),"+f"(d[o+1]),"+f"(d[o+2]),"+f"(d[o+3]),"+f"(d[o+4]),"+f"(d[o+5]),"+f"(d[o+6]), \
 "+f"(d[o+7]),"+f"(d[o+8]),"+f"(d[o+9]),"+f"(d[o+10]),"+f"(d[o+11]),"+f"(d[o+12]),"+f"(d[o+13]),"+f"(d[o+14]),"+f"(d[o+15])
__device__ __forceinline__ void wg128(float*d,uint64_t da,uint64_t db,int sd){asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {""%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,""%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63""}, %64, %65, p, 1, 1;\n}\n":SLI2_D16(0),SLI2_D16(16),SLI2_D16(32),SLI2_D16(48):"l"(da),"l"(db),"r"(sd));}__device__ __forceinline__ void wg72(float*d,const uint32_t*a,uint64_t desc){asm volatile("{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {""%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,""%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n":SLI2_D16(0),SLI2_D16(16),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));}__device__ __forceinline__ void wg8(float*d,uint64_t da,uint64_t db,int sd){asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n""wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"l"(da),"l"(db),"r"(sd));}__device__ __forceinline__ uint64_t dsc64(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);}__device__ __forceinline__ uint64_t dsc128(uint32_t a){return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);}__device__ __forceinline__ void wgf(){asm volatile("wgmma.fence.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wgc(){asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");}__device__ __forceinline__ void wgw(){asm volatile("wgmma.wait_group.sync.aligned 0;\n":::"memory");}__device__ __forceinline__ void fas(){asm volatile("fence.proxy.async.shared::cta;\n":::"memory");}__device__ __forceinline__ void rf(float*r,int n){
#pragma unroll
for(int e=0;e<n;++e)asm volatile("":"+f"(r[e])::"memory");}__device__ __forceinline__ float sigm(float x){return __fdividef(1.f,1.f+__expf(-x));}constexpr int RPR=2,BS=RPR*128+16;struct __align__(1024)S8{uint8_t q8[64*64];uint8_t vt[72*128];uint8_t vtn[72*128];uint8_t kn[8*64];uint8_t pad_[512];uint8_t kt[128*64];uint8_t vb[128][64];uint8_t recv[CL*BS];unsigned long long bar;};__global__ void __launch_bounds__(160,1)ver8(const P p){extern __shared__ __align__(1024)uint8_t smraw[];S8&S=*reinterpret_cast<S8*>(((uintptr_t)smraw+1023)&~(uintptr_t)1023);const int c=blockIdx.x,h=blockIdx.y&1,hf=blockIdx.y>>1,b=blockIdx.z;const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,q4=lane&3;const int fl=p.fl;if(fl&2)pdl_go();const uint32_t bar=su32(&S.bar);
  if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(CL*(RPR*132)):"memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");const bf*qkv=p.qkv+(size_t)b*8*LD;int seq=p.spec?p.width-8:ldi(p.seq_lens +b);const int seq_real=p.spec?ldi(p.seq_lens +b):seq;const float ksc=ldf(p.ksc),vsc=ldf(p.vsc);const float sc=p.s2*ksc;const bool last=c==CL-1;if(warp<4){int idx=0,sb=0;for(int it=0;it<2;++it){sb=seq-2047+c*CK;idx=ldi(p.pt+(size_t)b*p.width+max(sb+tid,0));if(seq_real==seq)break;seq=seq_real;}float4 fq[2];
#pragma unroll
for(int i=0;i<2;++i)fq[i]=*reinterpret_cast<const float4*>(p.ifr+(((tid+128*i)&7)*4));if(!(fl&4))pdl_wait(fl);{const size_t off=(size_t)(uint32_t)idx*ROWB+h*64;const uint32_t kd=su32(S.kt)+tid*64,vd=su32(&S.vb[tid][0]);const int sw=(tid>>1)&3;
#pragma unroll
for(int c4=0;c4<4;++c4){cp16(kd+((c4^sw)<<4),p.kc+off+16*c4);cp16(vd+((c4^sw)<<4),p.vc+off+16*c4);}asm volatile("cp.async.commit_group;\n":::"memory");}
if(fl&4)pdl_wait(fl);uint32_t gate2=0;if(warp<RPR){const int fR=32*hf+c*RPR+warp;asm volatile("ld.global.b32 %0, [%1];":"=r"(gate2):"l"(qkv+(fR>>3)*LD+1280+(8*h+(fR&7))*64+2*lane):"memory");}uint4 qw[2];
#pragma unroll
for(int i=0;i<2;++i){const int e=tid+128*i,qR=e>>3,qd=(e&7)*8;qw[i]=ld16(qkv+(4*hf+(qR>>3))*LD+(8*h+(qR&7))*64+qd);}
#pragma unroll
for(int i=0;i<2;++i){const int e=tid+128*i,qL=e>>3,qd=(e&7)*8;const int qR=16*(qL>>3)+(qL&7);const __nv_bfloat162*hq=reinterpret_cast<const __nv_bfloat162*>(&qw[i]);float x[8];
#pragma unroll
for(int u=0;u<4;++u){const float2 f=__bfloat1622float2(hq[u]);x[2*u]=f.x;x[2*u+1]=f.y;}float ss=0.f;
#pragma unroll
for(int u=0;u<8;++u)ss=fmaf(x[u],x[u],ss);ss+=__shfl_xor_sync(0xffffffffu,ss,1);ss+=__shfl_xor_sync(0xffffffffu,ss,2);ss+=__shfl_xor_sync(0xffffffffu,ss,4);const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);const float fr[4]={fq[i].x,fq[i].y,fq[i].z,fq[i].w};const float pos=(float)(seq+4*hf+(qL>>3));
#pragma unroll
for(int u=0;u<4;++u){float cs,sn;
#if V1A_HOIST
#else
rope_cs(pos*fr[u],cs,sn);
#endif
const float a0=x[2*u]*rn,a1=x[2*u+1]*rn;x[2*u]=a0*cs-a1*sn;x[2*u+1]=a0*sn+a1*cs;}*reinterpret_cast<uint2*>(S.q8+qR*64+(((qd>>4)^((qR>>1)&3))<<4)+(qd&15))=make_uint2(e4x4(x[0],x[1],x[2],x[3]),e4x4(x[4],x[5],x[6],x[7]));}{const int zr=16*(tid>>5)+8+((tid>>2)&7);*reinterpret_cast<uint4*>(S.q8+zr*64+(tid&3)*16)=make_uint4(0u,0u,0u,0u);}asm volatile("bar.arrive 2, 160;":::"memory");*reinterpret_cast<uint2*>(S.vt+64*128+tid*8)=make_uint2(0x38383838u,0x38383838u);const int jA=4*hf+warp;const int loA=max(0,seq+jA-2047);float ot[32],lt;asm volatile("cp.async.wait_group 0;\n":::"memory");fas();bsync(1,128);{float s[64];wgf();wg128(s,dsc64(su32(S.q8)),dsc64(su32(S.kt)),0);wg128(s,dsc64(su32(S.q8)+32),dsc64(su32(S.kt)+32),1);wgc();{const int m=tid&31,dg=tid>>5;const int base=32*(m>>3)+16*((m>>2)&1)+2*(m&3);const int vch=(dg^((base>>1)&3))<<4;const uint4 r0=*reinterpret_cast<const uint4*>(&S.vb[base][vch]);const uint4 r1=*reinterpret_cast<const uint4*>(&S.vb[base+1][vch]);const uint4 r2=*reinterpret_cast<const uint4*>(&S.vb[base+8][vch]);const uint4 r3=*reinterpret_cast<const uint4*>(&S.vb[base+9][vch]);const uint32_t a[4]={r0.x,r0.y,r0.z,r0.w},bb[4]={r1.x,r1.y,r1.z,r1.w};const uint32_t cc[4]={r2.x,r2.y,r2.z,r2.w},dd[4]={r3.x,r3.y,r3.z,r3.w};
#pragma unroll
for(int w4=0;w4<4;++w4){const uint32_t abl=prmt(a[w4],bb[w4],0x5140),abh=prmt(a[w4],bb[w4],0x7362);const uint32_t cdl=prmt(cc[w4],dd[w4],0x5140),cdh=prmt(cc[w4],dd[w4],0x7362);const uint32_t o4[4]={prmt(abl,cdl,0x5410),prmt(abl,cdl,0x7632),prmt(abh,cdh,0x5410),prmt(abh,cdh,0x7632)};
#pragma unroll
for(int i=0;i<4;++i){const int row=16*dg+4*w4+i;*reinterpret_cast<uint32_t*>(S.vt+row*128+((((m>>2)^(row&7)))<<4)+4*(m&3))=o4[i];}}}fas();wgw();rf(s,64);float mA=-INFINITY;if(sb>=loA&&!last){
#pragma unroll
for(int j=0;j<16;++j)mA=fmaxf(mA,fmaxf(s[4*j],s[4*j+1]));
      } else {
#pragma unroll
for(int j=0;j<16;++j)
#pragma unroll
for(int e=0;e<2;++e){const int pos=sb+8*j+2*q4+e;s[4*j+e]=(pos>=loA&&pos<seq)?s[4*j+e]:-INFINITY;mA=fmaxf(mA,s[4*j+e]);}}mA=fmaxf(mA,__shfl_xor_sync(0xffffffffu,mA,1));mA=fmaxf(mA,__shfl_xor_sync(0xffffffffu,mA,2));mA=mA==-INFINITY?0.f:mA*sc;
#if V1A_P32
const float nmA=8.f-mA;
#else
#endif
uint32_t pa[4][4];
#pragma unroll
for(int ks=0;ks<4;++ks){const int j0=4*ks;pa[ks][0]=ex2e4(fmaf(s[4*j0],sc,nmA),fmaf(s[4*j0+1],sc,nmA),fmaf(s[4*j0+4],sc,nmA),fmaf(s[4*j0+5],sc,nmA));pa[ks][2]=ex2e4(fmaf(s[4*j0+8],sc,nmA),fmaf(s[4*j0+9],sc,nmA),fmaf(s[4*j0+12],sc,nmA),fmaf(s[4*j0+13],sc,nmA));pa[ks][1]=pa[ks][3]=0u;}bsync(1,128);float o[36];
#pragma unroll
for(int e=0;e<36;++e)o[e]=0.f;wgf();
#pragma unroll
for(int ks=0;ks<4;++ks)wg72(o,pa[ks],dsc128(su32(S.vt)+32*ks));wgc();wgw();rf(o,36);if(!(fl&2))pdl_go();
#if V1A_P32
const float fA=ex2(mA-8.f);
#else
#endif
#pragma unroll
for(int e=0;e<32;++e)ot[e]=o[e]*fA;lt=o[32]*fA;}if(last){bsync(3,160);float sn4[4]={0.f,0.f,0.f,0.f};wgf();wg8(sn4,dsc64(su32(S.q8)),dsc64(su32(S.kn)),0);wg8(sn4,dsc64(su32(S.q8)+32),dsc64(su32(S.kn)+32),1);wgc();wgw();rf(sn4,4);const int k0=2*q4;sn4[0]=k0<=jA?sn4[0]*sc:-INFINITY;sn4[1]=k0+1<=jA?sn4[1]*sc:-INFINITY;float nA=fmaxf(sn4[0],sn4[1]);nA=fmaxf(nA,__shfl_xor_sync(0xffffffffu,nA,1));nA=fmaxf(nA,__shfl_xor_sync(0xffffffffu,nA,2));
#if V1A_P32
const uint32_t pn[4]={ex2e4(sn4[0]-nA+8.f,sn4[1]-nA+8.f,-INFINITY,-INFINITY),0u,0u,0u};
#else
#endif
float on[36];
#pragma unroll
for(int e=0;e<36;++e)on[e]=0.f;wgf();wg72(on,pn,dsc128(su32(S.vtn)));wgc();wgw();rf(on,36);
#if V1A_P32
const float gA=ex2(nA-8.f);
#else
#endif
""" + _SHARED_SLI2_CU
V1A_P32=1
V1A_HOIST=0
_V1A_LOG= []
if V1A_P32 or V1A_HOIST:
 assert _SLI2_SRC[0]is _SLI2_CU,"v1a: sli2's source slot moved"
 _SLI2_SRC[0]= f"#define V1A_P32 {V1A_P32}\n#define V1A_HOIST {V1A_HOIST}\n" +_V1A_P32_CU
def _v1a_check(weights,ext_a,ext_b,ctxs=((81,80000), (82,3000), (83,2100))):
 pass
_v1a_prepare_prod=prepare
def prepare(weights):
 state=_v1a_prepare_prod(weights)
 if (V1A_P32 or V1A_HOIST)and weights["qkv_gate"].is_cuda and _SLI_EXT and (1,8,True)in SLI_ROUTE:
  t=time.time()
  ours=_SLI_EXT[0]
  try:
   from torch.utils.cpp_extension import load_inline
   base=load_inline(name=f"v1a_sli2_base_v{len(_SLI2_SRC)}",cpp_sources=_SLI_CPP,
 cuda_sources=_SLI_CU+_SLI2_CU+"".join(_SLI2_SRC[1:]),
 functions=["sli_run",*_SLI2_FN.values()],
 extra_cuda_cflags=["-O3","-std=c++20","--expt-relaxed-constexpr"])if V1A_CHECK else None
   if base is not None:
    res=_v1a_check(weights,base,ours)
    ok=all(r[4]and r[5]and r[2]<=r[1]*1.05+1e-3 for r in res)
    _V1A_LOG.append(res)
    pass
    _SLI_EXT[0]=ours if ok else base
  except Exception as exc:
   _SLI_EXT[0]=ours
   pass
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
  torch.cuda.synchronize()
  pass
 return state
V1A_CHECK=False
FE1_SHARE=True
FE1_RDLY= {8: (0,3,0)}
_FE1_EXT= []
_FE1_SPIN=r"""
DEV void fe1_spin(unsigned ns) {  // fe1: spin ns on %globaltimer (this thread)
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
  do {
    asm volatile("nanosleep.u32 64;" ::: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  } while (t - t0 < ns);
}
"""
_fe1_fxp_src_prod=_fxp_rt_src
def _fe1_patch(s):
 s=_fxp_sub(s,"DEV float bf16_round(float v)",_FE1_SPIN+"\nDEV float bf16_round(float v)")
 s=_fxp_sub(s,"  const int fxp_rm = fxp_pol >> 4;","  const int fxp_rm = (fxp_pol >> 4) & 0xff;")
 loads= ("  uint4 a[SPC][KPW][2];\n#pragma unroll\n  for (int p = 0; p < SPC; p++)\n#pragma unroll\n"
 "    for (int j = 0; j < KPW; j++)\n#pragma unroll\n      for (int h = 0; h < 2; h++)\n"
 "        a[p][j][h] = ldg_nc(wpk + ((static_cast<size_t>(SPC * rg + p) * (RK / 16) + t0 + j) * 2 + h) * 32 + lane);\n")
 paced= ("#pragma unroll\n    for (int j = 0; j < KPW; j++) {\n      if (j) fe1_spin(fe1_pc * 100u);\n"
 "#pragma unroll\n      for (int p = 0; p < SPC; p++) {\n        if (p && fe1_fine) fe1_spin(fe1_pc * 100u);\n"
 "#pragma unroll\n        for (int h = 0; h < 2; h++)\n"
 "          a[p][j][h] = ldg_nc(wpk + ((static_cast<size_t>(SPC * rg + p) * (RK / 16) + t0 + j) * 2 + h) * 32 + lane);\n"
 "      }\n    }\n")
 new= ("  // fe1: weight-load timing (pol bits 12..19 delay x100 ns, 20..27 gap x100 ns between k-step groups, 28 after-wait, 29 fine groups)\n"
 "  const int fe1_d = (fxp_pol >> 12) & 0xff, fe1_pc = (fxp_pol >> 20) & 0xff, fe1_aw = (fxp_pol >> 28) & 1,\n"
 "            fe1_fine = (fxp_pol >> 29) & 1;  // fine: a gap before every (k-step, strip) group, else every k-step\n"
 "  if (fe1_aw && (pdl & 1)) {\n    griddep_wait();\n    griddep_launch_dependents();\n  }\n"
 "  if (fe1_d) fe1_spin(fe1_d * 100u);\n"
 "  uint4 a[SPC][KPW][2];\n  if (fe1_pc) {\n"+paced+"  } else {\n"+loads.replace("  uint4 a[SPC][KPW][2];\n","")
 +"  }\n")
 s=_fxp_sub(s,loads,new)
 return s
def _fe1_ext():
 pass
if FE1_SHARE:
 def _fxp_rt_src():
  return _fe1_patch(_fe1_fxp_src_prod())
 _FE1_EXT=_FXP_RT_EXT
 _fe1_ext=_fxp_rt_ext
_fe1_prebuild_prev=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   if not FE1_SHARE:
    _fe1_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _fe1_prebuild_prev()
 th.join()
 if err:
  pass
def _fe1_pol(mode):
 d,pc,aw=mode[:3]
 fine=mode[3]if len(mode)>3 else 0
 assert 0<=d<256 and 0<=pc<256 and aw in (0,1)and fine in (0,1)
 return (d<<12)| (pc<<20)| (aw<<28)| (fine<<29)
_fe1_lrouter_prev=_lrouter
def _lrouter(x,state,cfg=0,pdl=0,local_start=None):
 rows=x.shape[0]
 mode=FE1_RDLY.get(rows)if pdl else None
 if mode is None or not _FE1_EXT or local_start is not None or FXP_PF.get(rows):
  return _fe1_lrouter_prev(x,state,cfg,pdl,local_start)
 x=x.contiguous()
 dev=x.device
 ids=torch.empty((rows,TOP_K),dtype=torch.int32,device=dev)
 w=torch.empty((rows,TOP_K),dtype=torch.float32,device=dev)
 align= (0,)*5+ (8,0)
 rc=_FE1_EXT[0].layer_router(x.data_ptr(),state["rt_wpk"].data_ptr(),state["rt_bias"].data_ptr(),
 state["rt_logits"].data_ptr(),state["rt_cnt"].data_ptr(),ids.data_ptr(),
 w.data_ptr(),rows,0.1767766952966369,1e-15,1.0,cfg,pdl,*align,
 torch.cuda.current_stream().cuda_stream,0,0,
 _fe1_pol(mode)| (FXP_RT.get(rows,0)<<4),_FXP_PART[0].data_ptr())
 assert rc==0, f"fe1 layer_router rc={rc}"
 return ids,w,None
def _fe1_check(state,dev):
 g=torch.Generator(device=dev).manual_seed(6161)
 saved=dict(FE1_RDLY)
 try:
  for i in range(6):
   T=1 if i<4 else 8
   x= (torch.randn((T,HIDDEN),device=dev,generator=g)* (1.0+i)).bfloat16()
   FE1_RDLY.clear()
   i0,w0,_=_lrouter(x,state,0,1)
   for m in FE1_CHECK_MODES:
    FE1_RDLY.clear()
    FE1_RDLY[T]=m
    i1,w1,_=_lrouter(x,state,0,1)
    torch.cuda.synchronize()
    if not torch.equal(i0.sort(1).values,i1.sort(1).values):
     return f"ids {m}"
    if float((w0.sort(1).values-w1.sort(1).values).abs().max())>1e-5:
     return f"weights {m}"
 except Exception as exc:
  return f"{type(exc).__name__}: {str(exc)[:160]}"
 finally:
  FE1_RDLY.clear()
  FE1_RDLY.update(saved)
 return None
FE1_CHECK_MODES= [(0,0,0), (10,0,0), (0,5,0), (0,3,0,1), (0,0,1)]
_fe1_prepare_prev=prepare
def prepare(weights):
 state=_fe1_prepare_prev(weights)
 if weights["qkv_gate"].is_cuda:
  if not _FE1_EXT:
   try:
    _fe1_ext()
   except Exception as exc:
    pass
  bad=_fe1_check(state,weights["qkv_gate"].device)if _FE1_EXT else "no extension"
  if bad:
   pass
   FE1_RDLY.clear()
   if not FE1_SHARE:
    _FE1_EXT.clear()
 return state
 # (team AkshitPareek, agent rs; idea: agent fs) vjeux's sk2 (Apache-2.0, via the pj / p3 / tl2 blocks) and mg_pool load
RS_PTAB=True
RS_PTAB_AB=False
_RS_PT_EXT= {}
_RS_PT_SK2_A='''    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
'''
_RS_PT_SK2_B='''    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
'''
_RS_PT_MG_A='''    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, stage_xu(st));
'''
_RS_PT_MG_B='''    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), a.ptab + (size_t)cta * pmax, pmax * 8, pbar);
'''
def _rs_pt_move(src,a,b,tag):
 assert src.count(a)==1 and src.count(b)==1 and src.index(a)<src.index(b), ("rs ptab: anchors",tag)
 src=src.replace(b,"",1)
 return src.replace(a,b.replace("\n","  // (rs ptab)\n",1)+a,1)
def _rs_pt_sk2(src):
 return _rs_pt_move(src,_RS_PT_SK2_A,_RS_PT_SK2_B,"sk2")
def _rs_pt_mg(src):
 return _rs_pt_move(src,_RS_PT_MG_A,_RS_PT_MG_B,"mg_pool")
_rs_pt_pj_src_prod=_pj_src
_rs_pt_p3_src_prod=_p3_sk2_src
_rs_pt_mg_src_prod=mg_pool_src
def _pj_src():
 s=_rs_pt_pj_src_prod()
 return _rs_pt_sk2(s)if RS_PTAB else s
def _p3_sk2_src(items):
 s=_rs_pt_p3_src_prod(items)
 return _rs_pt_sk2(s)if RS_PTAB else s
def mg_pool_src(stamp=False):
 s=_rs_pt_mg_src_prod(stamp)
 return _rs_pt_mg(s)if (RS_PTAB and not stamp)else s
def _rs_pt_build():
 pass
_rs_pt_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   _rs_pt_build()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)if RS_PTAB_AB else None
 if th:
  th.start()
 _rs_pt_prebuild_prod()
 if th:
  th.join()
 if err:
  pass
  _RS_PT_EXT.clear()
_U8_CU=r"""// u8 qgp8 (team AkshitPareek, agent u8; rewrite/NOTES_u8.md): the 8-token unpooler slice out[M, 1024] = x[M, 4096] @
// rewrite/u8_qgp8_exp.cu is the experiment copy (shared-memory variants, swizzles, the other k map).
#include <cuda_bf16.h>
#include <cstdint>
namespace okc_u8{__device__ __forceinline__ uint4 ld_w4(const void*p){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}__device__ __forceinline__ uint2 ld_w2(const void*p){uint2 v;asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n":"=r"(v.x),"=r"(v.y):"l"(p));return v;}__device__ __forceinline__ uint4 ld_x4(const void*p){uint4 v;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;}__device__ __forceinline__ float ld_x_bf16(const __nv_bfloat16*p){unsigned short v;asm volatile("ld.global.u16 %0, [%1];\n":"=h"(v):"l"(p):"memory");return __uint_as_float(static_cast<uint32_t>(v)<<16);}__device__ __forceinline__ void mma16816(float*c,uint32_t a0,uint32_t a2,uint32_t b0,uint32_t b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(0u),"r"(a2),"r"(0u),"r"(b0),"r"(b1));}constexpr int K=4096,ROWS=8,NCW=16,NTH=NCW*32+32;constexpr int CTA_BYTES=ROWS*K*3/2;__global__ void __launch_bounds__(NTH,1)qgp8_kernel(const uint8_t*__restrict__ W,const int4*__restrict__ etab,int pmax,const __nv_bfloat16*x, __nv_bfloat16*out,int M,uint32_t rb,float scale,int pdl){__shared__ float red[NCW][ROWS][8];__shared__ float esc[ROWS][8];const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;if(warp==NCW){const int4*tb=etab+static_cast<size_t>(blockIdx.x)*pmax;const int cnt=__ldg(&tb[0].x);const int sub=lane>>3,tok=lane&7;constexpr int NE=4;int4 e[NE];
#pragma unroll
for(int j=0;j<NE;j++){const int i=1+sub+4*j;e[j]=i<pmax?__ldg(&tb[i]):make_int4(-1,0,0,0);}if(pdl&1)asm volatile("griddepcontrol.wait;":::"memory");if(pdl&2)asm volatile("griddepcontrol.launch_dependents;":::"memory");float xv[NE];
#pragma unroll
for(int j=0;j<NE;j++){const bool ok=1+sub+4*j<=cnt&&e[j].x>=0&&tok<M;xv[j]=ok?ld_x_bf16(x+static_cast<size_t>(tok)*K+(e[j].x&0xffff)):0.f;if(!ok)e[j].x=-1;}float ec[ROWS];
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]=0.f;
#pragma unroll
for(int j=0;j<NE;j++){if(e[j].x>=0){const float c=fmaf(xv[j],__int_as_float(e[j].y),-xv[j]*__int_as_float(e[j].z));
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]+=(e[j].x>>16)==r?c:0.f;}}
#pragma unroll 1
for(int i0=4*NE;i0<cnt;i0+=4){const int i=1+i0+sub;const int4 f=i<=cnt&&i<pmax?__ldg(&tb[i]):make_int4(-1,0,0,0);if(f.x>=0&&tok<M){const float v=ld_x_bf16(x+static_cast<size_t>(tok)*K+(f.x&0xffff));const float c=fmaf(v,__int_as_float(f.y),-v*__int_as_float(f.z));
#pragma unroll
for(int r=0;r<ROWS;r++)ec[r]+=(f.x>>16)==r?c:0.f;}}
#pragma unroll
for(int r=0;r<ROWS;r++){float v=ec[r];v+=__shfl_xor_sync(0xffffffffu,v,8);v+=__shfl_xor_sync(0xffffffffu,v,16);if(lane<8)esc[r][lane]=v;}
    __syncthreads();
    return;
}const int g=lane>>2,t4=lane&3;uint4 wl[4];uint2 wq[4];{const uint8_t*wp=W+static_cast<size_t>(blockIdx.x)*CTA_BYTES+warp*4*768;
#pragma unroll
for(int b=0;b<4;b++){wl[b]=ld_w4(wp+b*768+16*lane);wq[b]=ld_w2(wp+b*768+512+8*lane);}}if(pdl&1)asm volatile("griddepcontrol.wait;":::"memory");if(pdl&2)asm volatile("griddepcontrol.launch_dependents;":::"memory");uint4 xa[4],xb[4];{const __nv_bfloat16*xp=x+static_cast<size_t>(g)*K+warp*256+16*t4;
#pragma unroll
for(int b=0;b<4;b++){if(g<M){xa[b]=ld_x4(xp+64*b);xb[b]=ld_x4(xp+64*b+8);
      } else {
xa[b]=make_uint4(0,0,0,0);xb[b]=make_uint4(0,0,0,0);}}}float c[4][4];
#pragma unroll
for(int b=0;b<4;b++){const uint32_t l4[4]={wl[b].x,wl[b].y,wl[b].z,wl[b].w};const uint32_t q2[2]={wq[b].x,wq[b].y};uint32_t p[8];
#pragma unroll
for(int h=0;h<2;h++){const uint32_t qq=q2[h];const uint32_t ha=(qq&0x87878787u)|rb;const uint32_t hb=(__funnelshift_r(qq,qq,4)&0x87878787u)|rb;p[4*h+0]=__byte_perm(l4[2*h],ha,0x5140);p[4*h+1]=__byte_perm(l4[2*h],ha,0x7362);p[4*h+2]=__byte_perm(l4[2*h+1],hb,0x5140);p[4*h+3]=__byte_perm(l4[2*h+1],hb,0x7362);}const uint32_t xw[8]={xa[b].x,xa[b].y,xa[b].z,xa[b].w,xb[b].x,xb[b].y,xb[b].z,xb[b].w};c[b][0]=c[b][1]=c[b][2]=c[b][3]=0.f;
#pragma unroll
for(int s=0;s<4;s++)mma16816(c[b],p[2*s],p[2*s+1],xw[2*s],xw[2*s+1]);}*reinterpret_cast<float2*>(&red[warp][g][2*t4])=make_float2((c[0][0]+c[1][0])+(c[2][0]+c[3][0]),(c[0][1]+c[1][1])+(c[2][1]+c[3][1]));
  __syncthreads();
if(tid<ROWS*8){const int r=tid&7,t=tid>>3;float v=0.f;
#pragma unroll
for(int w=0;w<NCW;w++)v+=red[w][r][t];if(t<M)out[static_cast<size_t>(t)*1024+blockIdx.x*ROWS+r]=__float2bfloat16(v*scale+esc[r][t]);}if(!(pdl&2))asm volatile("griddepcontrol.launch_dependents;":::"memory");}
}  // namespace okc_u8
int64_t qgp8_run(int64_t W,int64_t etab,int64_t pmax,int64_t x,int64_t out,int64_t M,int64_t rb,double scale,int64_t pdl,int64_t stream){if(M<1||M>8)return 2;cudaLaunchConfig_t lc={};lc.gridDim=dim3(128);lc.blockDim=dim3(okc_u8::NTH);lc.stream=reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;
  lc.attrs = attr;
lc.numAttrs=(pdl&1)?1:0;const cudaError_t ce=cudaLaunchKernelEx(&lc,okc_u8::qgp8_kernel,reinterpret_cast<const uint8_t*>(W),reinterpret_cast<const int4*>(etab),static_cast<int>(pmax),reinterpret_cast<const __nv_bfloat16*>(x),reinterpret_cast<__nv_bfloat16*>(out),static_cast<int>(M),static_cast<uint32_t>(rb),static_cast<float>(scale),static_cast<int>(pdl));return ce==cudaSuccess?0:1000+static_cast<int64_t>(ce);}
"""
U8_ON=True
_U8_EXT= []
_U8_ST= {}
def _u8_ext():
 if not _U8_EXT:
  import hashlib
  import re
  from torch.utils.cpp_extension import load_inline
  decl=re.search(r"int64_t qgp8_run\([^)]*\)",_U8_CU).group(0)+";"
  _U8_EXT.append(load_inline(name="u8_qgp8_"+hashlib.sha256(_U8_CU.encode()).hexdigest()[:12],cpp_sources=decl,
 cuda_sources=_U8_CU,functions=["qgp8_run"],
 extra_cuda_cflags=["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a"]))
 return _U8_EXT[0]
def _u8_pack(w):
 p=qg_pack(w,8)
 lr=p["L"].view(128,8,16,4,4,16).permute(0,2,3,1,4,5).reshape(128,16,4,512)
 qr=p["Q"].contiguous().view(torch.uint8).view(128,8,16,4,4,8).permute(0,2,3,1,4,5).reshape(128,16,4,256)
 p["W"]=torch.cat([lr,qr],dim=3).contiguous()
 del p["L"],p["Q"]
 return p
def _u8_run(x,pdl):
 p=_U8_ST["p"]
 x=x.contiguous()
 out=torch.empty((x.shape[0],UNPOOL_SLICE),dtype=torch.bfloat16,device=x.device)
 rc=_u8_ext().qgp8_run(p["W"].data_ptr(),p["tab"].data_ptr(),p["pmax"],x.data_ptr(),out.data_ptr(),x.shape[0],
 p["rb"],p["scale"],pdl,torch.cuda.current_stream().cuda_stream)
 assert rc==0, f"qgp8_run rc={rc}"
 return out
_u8_tl_pj_run_prod=_tl_pj_run
def _tl_pj_run(x,pdl):
 if U8_ON and _U8_ST.get("ok")and x.shape[1]==D_EXPERT and 1<=x.shape[0]<=8:
  return _u8_run(x,3 if pdl else 0)
 return _u8_tl_pj_run_prod(x,pdl)
_u8_prebuild_prod=_prebuild
def _prebuild():
 import threading
 err= []
 def job():
  try:
   if U8_ON:
    _u8_ext()
  except Exception as exc:
   err.append(exc)
 th=threading.Thread(target=job)
 th.start()
 _u8_prebuild_prod()
 th.join()
 if err:
  pass
def _u8_prepare(state):
 w=state["unpooler"][:UNPOOL_SLICE]
 p=_U8_ST["p"]=_u8_pack(w)
 g=torch.Generator(device=w.device).manual_seed(4242)
 worst,det=0.0,True
 for trial in range(6):
  m= (8,8,8,5,2,1)[trial]
  x=torch.randn((m,w.shape[1]),generator=g,device=w.device)
  if trial==1:
   x=x* (torch.rand((m,w.shape[1]),generator=g,device=w.device)<0.01)*30+x*0.01
  if trial==2:
   x=torch.zeros_like(x)
   cols= (p["tab"][:,1:,0]&0xFFFF)[p["tab"][:,1:,1]!=0].long()
   if cols.numel():
    x[:,cols]=1.0+torch.rand((m,cols.numel()),generator=g,device=w.device)
   else:
    x[:,0]=1.0
  xb=x.to(torch.bfloat16)
  ref=xb.float()@w.float().T
  for pdl in (0,3):
   o=_u8_run(xb,pdl)
   det&=bool(torch.equal(o,_u8_run(xb,pdl)))
   worst=max(worst,float((o.float()-ref).norm()/ref.norm().clamp_min(1e-30)))
 torch.cuda.synchronize()
 _U8_ST["ok"]=det and worst<4e-3
 return f"pmax {p['pmax']} n_exc {p['n_exc']} max rel err {worst:.2e} deterministic {det}"
_u8_prepare_prod=prepare
def prepare(weights):
 _U8_ST.pop("ok",None)
 state=_u8_prepare_prod(weights)
 if weights["qkv_gate"].is_cuda and U8_ON:
  try:
   _u8_ext()
   log=_u8_prepare(state)
   pass
  except Exception as exc:
   _U8_ST.pop("ok",None)
   pass
   if "CUDA" in str(exc)or "Accelerator" in type(exc).__name__:
    raise
 return state
