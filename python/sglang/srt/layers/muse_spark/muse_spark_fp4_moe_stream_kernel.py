"""Fused NVFP4 MoE expert kernels for MuseSpark on SM90 (H200).

One call computes, for the 32 experts local to this EP rank,
``out = sum_k w_k * post_norm(down_k(silu(gate_k(x)) * up_k(x)))`` with
H = I = 4096 and top-k 8, directly from the NVFP4 checkpoint weights.

Decode, verify and short prefill (M <= MAX_M tokens): a single persistent kernel
``moe_<RW>_<NT>_<KS2>_<NS>_<MW>`` (one CTA per SM, 384 threads) chosen from
BUCKETS by M. Warps 0-7 are two compute warpgroups; warps 8-11 are producers
(fewer registers via setmaxnreg) that stream weight blocks and activations
into an NS-stage shared-memory ring with bulk async copies and mbarriers. The
kernel routes tokens to experts on chip, runs the gate/up GEMM with a SwiGLU
epilogue into ``inter`` (bf16, as stock), then the down GEMM split KS2 ways
over K with FP32 partial sums (``ypart``/``ykz``), and finally normalises
each expert row (post-expert norm, ``nw1``) and sums the top-k rows weighted
by ``topk_w``. With
MOE_FINALIZE_AR the tensor-parallel all-reduce is fused into that last step.
Small token tiles use mma.sync m16n8k16, larger ones wgmma.

Template parameters: RW = weight rows per work item / 32, NT = token tile / 8,
KS2 = K splits of the down GEMM, NS = pipeline stages, MW = max tokens / 32.

Weights: ``prepare`` repacks the e2m1 codes into the register order the
dequantizer needs and keeps the e4m3 block scales (16 values per scale) and
the FP32 per-expert global scales. FP4 x e4m3 products are exact in bf16, MMA
accumulation is FP32. Two lossless fast paths are enabled only after checking
the scale bytes of the loaded checkpoint: ``fast`` (all bytes in [0x08,0x7E])
builds scales with integer arithmetic, ``s6`` (all in [0x40,0x7F]) stores them
in 6 bits. ``as_stock`` rounds the global scales to bf16 like the stock path.

Prefill (M > MAX_M): the prefill_* kernels count, sort and gather tokens per
expert into 64-token tiles, run the two GEMMs over those tiles and combine,
in groups that fit PREFILL_BUF_BYTES. Under CUDA-graph capture the group list
covers the worst-case tile count; groups past the last tile exit at once.

The CUDA source is compiled once per process by NVRTC (cached on disk by a
hash of the source) and launched through the driver API with programmatic
dependent launch. The schedule flags at the top of ``moe_body`` pick, per
bucket, the code path and schedule measured best on H200.
"""

import contextlib
import ctypes
import hashlib
import os
import struct
import torch


H = 4096
I = 4096
TOPK = 8
NLOCAL = 32
# The persistent stream kernel serves up to MAX_M tokens; larger batches take the wide prefill kernels.
MAX_M = 1536
MAX_PREFILL_M, PREFILL_META_INTS = 16384, 524288
PREFILL_BUF_BYTES, PREFILL_TILE_BYTES = 446 * 1024 * 1024, 64 * H * 2
NS_MAX = 4
CTR_WORDS = 65536 + 16384 + 64
SMEM_MAX = 232448
CUDA_SRC = r"""typedef unsigned int u32;typedef unsigned short u16;typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#if __CUDA_ARCH__ >= 900
#define MOE_PDL_W asm volatile("griddepcontrol.wait;\n\tfence.proxy.async.global;":::"memory");
#define MOE_PDL_L asm volatile("griddepcontrol.launch_dependents;":::"memory");
#else
#define MOE_PDL_W
#define MOE_PDL_L
#endif
struct __align__(16)StageInfo{
  int item,phase,tile,rb,ks,st,last,n,p0,e,pad0,pad1;
};
DEVI u32 smem_addr(const void*p){
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }":"=r"(r):"l"(p));
  return r;
}
DEVI float u2f(u32 x){
  float f;
  asm("mov.b32 %0, %1;":"=f"(f):"r"(x));
  return f;
}
DEVI void mbar_init(u32 bar,u32 count){
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(bar),"r"(count):"memory");
}
DEVI void mbar_arrive_tx(u32 bar,u32 bytes){
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");
}
DEVI void mbar_arrive(u32 bar){
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar):"memory");
}
DEVI void mbar_arrive_n(u32 bar,u32 n){
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(n):"memory");
}
DEVI bool mbar_test(u32 bar,u32 parity){
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),
      "r"(parity):"memory");
  return ok!=0;
}
DEVI bool mbar_try(u32 bar,u32 parity){
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),
      "r"(parity):"memory");
  return ok!=0;
}
#define MOE_SUSPEND 1000000
DEVI void mbar_wait(u32 bar,u32 parity){
  while(!mbar_try(bar,parity)){}
}
template<int HINT>DEVI void mbar_sleep_h(u32 bar,u32 parity){
  u32 ok=0;
  while(!ok)asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }":"=r"(ok):"r"(bar),
      "r"(parity),"n"(HINT):"memory");
}
DEVI void mbar_sleep(u32 bar,u32 parity){
  mbar_sleep_h<MOE_SUSPEND>(bar,parity);
}
DEVI void bulk_g2s(u32 dst,const void*src,u32 bytes,u32 bar,u64 pol){
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),
      "l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");
}
DEVI u64 policy_evict_first(){
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(p));
  return p;
}
DEVI u64 policy_evict_last(){
  u64 p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(p));
  return p;
}
DEVI int ld_acquire(const int*p){
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");
  return v;
}
DEVI int ld_relaxed(const int*p){
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];":"=r"(v):"l"(p):"memory");
  return v;
}
DEVI void red_release_add(int*p,int v){
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;"::"l"(p),"r"(v):"memory");
}
DEVI u32 gtimer(){
  u32 t;
  asm volatile("mov.u32 %0, %globaltimer_lo;":"=r"(t));
  return t;
}
DEVI void nb_arrive(int id,int n){
  asm volatile("bar.arrive %0, %1;"::"r"(id),"r"(n):"memory");
}
DEVI void nb_sync(int id,int n){
  asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");
}
template<bool B,class T,class F>struct wpn_cond{
  using type=T;
};
template<class T,class F>struct wpn_cond<false,T,F>{
  using type=F;
};
DEVI bool elect_one(){
  u32 p;
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }":"=r"(p));
  return p!=0;
}
DEVI void consumer_sync(){
  asm volatile("bar.sync 1, 256;":::"memory");
}
DEVI void group_sync(int id,int n){
  asm volatile("bar.sync %0, %1;"::"r"(id),"r"(n):"memory");
}
DEVI u32 bmul2(u32 a,u32 b){
  u32 d;
  asm("mul.rn.bf16x2 %0, %1, %2;":"=r"(d):"r"(a),"r"(b));
  return d;
}
DEVI u16 f2bf(float f){
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;":"=h"(r):"f"(f));
  return r;
}
DEVI void mma16816(float*c,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1){
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),
      "+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
// NVFP4 -> bf16: e2m1 codes are masked into bf16 bit fields and multiplied by the e4m3 block scale as a bf16 pair
// (exact). scale_of: the pair from scale byte K (MOE_FAST_SCALES: integer arithmetic, bytes checked by prepare).
__constant__ u32 c_s16=16u;
#ifdef MOE_FAST_SCALES
template<int K,bool IM=false>DEVI u32 scale_of(u32 w){
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;":"=r"(x):"r"(w),"n"(0x4040|(K<<8)|K));
  return x*(IM?c_s16:16u)+0x77007700u;
}
#else
DEVI u32 scale_pair(u32 b);
template<int K,bool IM=false>DEVI u32 scale_of(u32 w){
  return scale_pair((w>>(8*K))&0xFF);
}
#endif
DEVI u32 scale_pair(u32 b){
  float f=u2f(((b&0x80u)<<24)|((b&0x7Fu)<<20));
  f=f*6.6461399789245794e35f;
  f=f*6.6461399789245794e35f;
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;":"=r"(r):"f"(f));
  return r;
}
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x,u32 r){
  u32 d;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;":"=r"(d):"r"(x),"r"(r));
  return d;
}
__constant__ u32 c_shl[2]={16u,64u};
DEVI void dequant(u32 q,u32 sg,u32 sg8,u32&a0,u32&a1,u32&a2,u32&a3){
  u32 o0=q&M_BF;
  u32 o1=(q*c_shl[0])&M_BF;
  u32 o2=rotl(q,10)&M_BF;
  u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);
  a0=bmul2(o0,sg);
  a1=bmul2(o1,sg8);
  a2=bmul2(o2,sg);
  a3=bmul2(o3,sg8);
}
template<int H>DEVI u32 bmul2s(u32 a,u32 b){
  u32 d;
  if constexpr(H==0)asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),
      "r"(b));
  else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }":"=r"(d):"r"(a),
      "r"(b));
  return d;
}
#define MOE_DQO(...) do{if constexpr (S6V) dequant_o4(__VA_ARGS__);else dequant(__VA_ARGS__);}while (0)
DEVI u64 wg_desc(u32 saddr){
  return(u64)((saddr&0x3FFFF)>>4)|((u64)1<<16)|((u64)(1024>>4)<<32)|((u64)1<<62);
}
DEVI void wg_fence(){
  asm volatile("wgmma.fence.sync.aligned;":::"memory");
}
DEVI void wg_commit(){
  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
}
template<int N>DEVI void wg_wait(){
  asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(N):"memory");
}
// wgmma m64nNk16, A from registers (a), B from shared memory (desc), FP32 accumulators: WS10(t) lists the operands %t0
// ... %t9, WGRS(n, R, A, outputs...) issues the instruction (R: the N / 2 accumulators, A: the a and desc operands).
#define WS10(t) "%" #t "0,%" #t "1,%" #t "2,%" #t "3,%" #t "4,%" #t "5,%" #t "6,%" #t "7,%" #t "8,%" #t "9,"
#define WGRS(n,R,A,...) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n" #n \
"k16.f32.bf16.bf16 {" R "}, " A ", p, 1, 1, 0; }":__VA_ARGS__:"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc))
#define WGA(i) "+f"(acc[i][0]),"+f"(acc[i][1]),"+f"(acc[i][2]),"+f"(acc[i][3])
template<int NTL,int NT>DEVI void wgmma_nt(float(&acc)[NT][4],const u32*a,u64 desc){
  if constexpr(NTL==3)WGRS(24,WS10() "%10,%11","{%12,%13,%14,%15}, %16",WGA(0),WGA(1),WGA(2));
  else if constexpr(NTL==4)WGRS(32,WS10() "%10,%11,%12,%13,%14,%15","{%16,%17,%18,%19}, %20",WGA(0),WGA(1),WGA(2),WGA(3));
  else if constexpr(NTL==5)
    WGRS(40,WS10() "%10,%11,%12,%13,%14,%15,%16,%17,%18,%19","{%20,%21,%22,%23}, %24",WGA(0),WGA(1),WGA(2),WGA(3),WGA(4));
  else if constexpr(NTL==6)
    WGRS(48,WS10() WS10(1) "%20,%21,%22,%23","{%24,%25,%26,%27}, %28",WGA(0),WGA(1),WGA(2),WGA(3),WGA(4),WGA(5));
  else if constexpr(NTL==7)
    WGRS(56,WS10() WS10(1) "%20,%21,%22,%23,%24,%25,%26,%27","{%28,%29,%30,%31}, %32",WGA(0),WGA(1),WGA(2),WGA(3),WGA(4),WGA(5),
         WGA(6));
  else WGRS(64,WS10() WS10(1) WS10(2) "%30,%31","{%32,%33,%34,%35}, %36",WGA(0),WGA(1),WGA(2),WGA(3),WGA(4),WGA(5),WGA(6),WGA(7));
}
// s6: 6-bit scale codes (three words per 8 scales) unpacked to bf16 pairs.
__constant__ u32 c_s6o[7]={16u,256u,64u,8u,128u,2048u,512u};
__constant__ u32 c_s6oc[2]={0x78007800u,0x40004000u};
DEVI void s6o_bf(u32 w0,u32 w1,u32 w2,u32(&R)[8]){
  constexpr u32 M6=0x03F003F0u,NB=0x00F000F0u;
  const u32 C=c_s6oc[0];
  R[0]=(w0&M6)|C;
  R[4]=((w0>>6)&M6)|C;
  R[1]=(w1&M6)|C;
  R[5]=((w1>>6)&M6)|C;
  R[2]=(w2&M6)|C;
  R[6]=((w2>>6)&M6)|C;
  const u32 vg=((w0*c_s6o[0])&NB)|((w2*c_s6o[1])&~NB);
  R[3]=(vg&M6)|C;
  const u32 vh=((w1*c_s6o[0])&NB)|((w2*c_s6o[2])&~NB);
  R[7]=(vh&M6)|C;
}
DEVI void dequant_o(u32 q,u32 R,u32&a0,u32&a1,u32&a2,u32&a3){
  const u32 o0=q&M_BF;
  const u32 o1=(q*c_shl[0])&M_BF;
  const u32 o2=rotl(q,10)&M_BF;
  const u32 o3=((q*c_shl[1])&0x80C080C0u)|(rotl(q,14)&0x01000100u);
  a0=bmul2s<0>(o0,R);
  a1=bmul2s<1>(o1,R);
  a2=bmul2s<0>(o2,R);
  a3=bmul2s<1>(o3,R);
}
DEVI void dequant_o4(u32 q,u32 R,u32,u32&a0,u32&a1,u32&a2,u32&a3){
  dequant_o(q,R,a0,a1,a2,a3);
}
template<int NT>DEVI void pin_acc(float(&acc)[2][NT][4]){
#pragma unroll
  for(int a=0;a<2;++a)
#pragma unroll
  for(int b=0;b<NT;++b)
#pragma unroll
  for(int c=0;c<4;++c)asm volatile("":"+f"(acc[a][b][c])::"memory");
}
// A ring stage's weight codes (two halves of 16 rows x four k16 steps) and block scales: s6 scales unpacked to bf16
// pairs in R6, else the raw e4m3 bytes in sv0 / sv1.
template<bool S6V>DEVI void stage_load(const unsigned char*wbase,const unsigned char*sclb,uint4(&qw)[2][4],uint2&sv0,
    uint2&sv1,u32(&R6)[8]){
#pragma unroll
  for(int kk=0;kk<4;++kk){
    qw[0][kk]=*reinterpret_cast<const uint4*>(wbase+kk*512);
    qw[1][kk]=*reinterpret_cast<const uint4*>(wbase+2048+kk*512);
  }
  if constexpr(S6V)s6o_bf(*reinterpret_cast<const u32*>(sclb),*reinterpret_cast<const u32*>(sclb+4),
      *reinterpret_cast<const u32*>(sclb+8),R6);
  else{
    sv0=*reinterpret_cast<const uint2*>(sclb);
    sv1=*reinterpret_cast<const uint2*>(sclb+256);
  }
}
template<bool S6V,bool SIM=false>DEVI void stage_dq(const uint4(&qw)[2][4],const uint2&sv0,const uint2&sv1,
    const u32(&R6)[8],int kk,u32(&A)[2][4][4]){
  const uint4 q0=qw[0][kk],q1=qw[1][kk];
  u32 sg0,sg80,sg1,sg81;
  if constexpr(S6V){
    sg0=sg80=R6[kk];
    sg1=sg81=R6[4+kk];
  }else{
    const u32 sw0=kk<2?sv0.x:sv0.y,sw1=kk<2?sv1.x:sv1.y;
    sg0=(kk&1)?scale_of<2,SIM>(sw0):scale_of<0,SIM>(sw0);
    sg80=(kk&1)?scale_of<3,SIM>(sw0):scale_of<1,SIM>(sw0);
    sg1=(kk&1)?scale_of<2,SIM>(sw1):scale_of<0,SIM>(sw1);
    sg81=(kk&1)?scale_of<3,SIM>(sw1):scale_of<1,SIM>(sw1);
  }
  MOE_DQO(q0.x,sg0,sg80,A[0][0][0],A[0][0][1],A[0][0][2],A[0][0][3]);
  MOE_DQO(q0.y,sg0,sg80,A[0][1][0],A[0][1][1],A[0][1][2],A[0][1][3]);
  MOE_DQO(q0.z,sg0,sg80,A[0][2][0],A[0][2][1],A[0][2][2],A[0][2][3]);
  MOE_DQO(q0.w,sg0,sg80,A[0][3][0],A[0][3][1],A[0][3][2],A[0][3][3]);
  MOE_DQO(q1.x,sg1,sg81,A[1][0][0],A[1][0][1],A[1][0][2],A[1][0][3]);
  MOE_DQO(q1.y,sg1,sg81,A[1][1][0],A[1][1][1],A[1][1][2],A[1][1][3]);
  MOE_DQO(q1.z,sg1,sg81,A[1][2][0],A[1][2][1],A[1][2][2],A[1][2][3]);
  MOE_DQO(q1.w,sg1,sg81,A[1][3][0],A[1][3][1],A[1][3][2],A[1][3][3]);
}
// One ring stage (64 k) of a warp's 32 rows x T tokens: wgmma, or mma.sync per 8-token group (stage_compute).
template<int NT,int NTL,bool S6V=false>DEVI void stage_compute_wg(float(&acc)[2][NT][4],
    const unsigned char*wbase,const unsigned char*sclb,u32 xaddr,int T){
  uint4 qw[2][4];
  uint2 sv0,sv1;
  u32 R6[8];
  stage_load<S6V>(wbase,sclb,qw,sv0,sv1,R6);
  u32 A[2][2][4][4];
#pragma unroll
  for(int kk=0;kk<4;++kk){
    stage_dq<S6V>(qw,sv0,sv1,R6,kk,A[kk&1]);
    wg_fence();
    const u64 d0=wg_desc(xaddr+kk*T*128);
#pragma unroll
    for(int jj=0;jj<4;++jj){
#pragma unroll
      for(int r=0;r<2;++r){
        wgmma_nt<NTL>(acc[r],A[kk&1][r][jj],d0+2*jj);
      }
    }
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
  pin_acc<NT>(acc);
}
template<int NT,int NTL,bool S6V=false>DEVI void stage_compute(float(&acc)[2][NT][4],const unsigned char*wbase,
    const unsigned char*sclb,const unsigned char*xbase,int XP){
  uint4 qw[2][4];
  uint2 sv0,sv1;
  u32 R6[8];
  stage_load<S6V>(wbase,sclb,qw,sv0,sv1,R6);
  uint4 bx[2][NTL][2];
#pragma unroll
  for(int nt=0;nt<NTL;++nt){
    const unsigned char*xp=xbase+nt*8*XP;
    bx[0][nt][0]=*reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1]=*reinterpret_cast<const uint4*>(xp+16);
  }
#pragma unroll
  for(int kk=0;kk<4;++kk){
#pragma unroll
    for(int nt=0;nt<NTL;++nt){
      const unsigned char*xp=xbase+nt*8*XP+(kk+1)*128;
      bx[(kk+1)&1][nt][0]=*reinterpret_cast<const uint4*>(xp);
      bx[(kk+1)&1][nt][1]=*reinterpret_cast<const uint4*>(xp+16);
    }
    u32 A[2][4][4];
    stage_dq<S6V,NTL==1>(qw,sv0,sv1,R6,kk,A);
#pragma unroll
    for(int nt=0;nt<NTL;++nt){
      const uint4 b0=bx[kk&1][nt][0],b1=bx[kk&1][nt][1];
      const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
#pragma unroll
      for(int jj=0;jj<4;++jj)
#pragma unroll
      for(int r=0;r<2;++r)mma16816(acc[r][nt],A[r][jj][0],A[r][jj][1],A[r][jj][2],A[r][jj][3],B[2*jj],B[2*jj+1]);
    }
  }
}
// stage_ds: mma.sync for 1-2 token groups; the last k16 step's products are carried into the next stage (DsCarry).
DEVI u32 ds_wd(const uint4&q,int j){
  return j==0?q.x:(j==1?q.y:(j==2?q.z:q.w));
}
DEVI void ds_dec(u32 q,u32 R,u32*a){
  dequant_o(q,R,a[0],a[1],a[2],a[3]);
}
template<int NTL>struct DsCarry{
  u32 A[2][4][4];
  uint4 b[NTL][2];
};
template<int NTL>DEVI void ds_czero(DsCarry<NTL>&c){
#pragma unroll
  for(int r=0;r<2;++r)
#pragma unroll
  for(int j=0;j<4;++j)
#pragma unroll
  for(int e=0;e<4;++e)c.A[r][j][e]=0u;
#pragma unroll
  for(int n=0;n<NTL;++n){
    c.b[n][0]=make_uint4(0u,0u,0u,0u);
    c.b[n][1]=make_uint4(0u,0u,0u,0u);
  }
}
template<int SPL,int NT,int NTL>DEVI void ds_cmma(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const DsCarry<NTL>&c){
  auto m1=[&](int r,int jj,int nt){
    const uint4 b0=c.b[nt][0],b1=c.b[nt][1];
    const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
    if(SPL&&(jj&1))mma16816(acc2[r][nt],c.A[r][jj][0],c.A[r][jj][1],c.A[r][jj][2],c.A[r][jj][3],B[2*jj],B[2*jj+1]);
    else mma16816(acc[r][nt],c.A[r][jj][0],c.A[r][jj][1],c.A[r][jj][2],c.A[r][jj][3],B[2*jj],B[2*jj+1]);
  };
#pragma unroll
  for(int nt=0;nt<NTL;++nt)
#pragma unroll
  for(int jj=2;jj<4;++jj)
#pragma unroll
  for(int r=0;r<2;++r)m1(r,jj,nt);
}
template<int SPL,int NT,int NTL>DEVI void stage_ds(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],
    const unsigned char*wbase,const unsigned char*sclb,const unsigned char*xbase,int XP,DsCarry<NTL>&cr){
  uint4 qw[2][4];
  uint2 sv[2];
  u32 R6[8];
  stage_load<true>(wbase,sclb,qw,sv[0],sv[1],R6);
  uint4 bx[4][NTL][2];
#pragma unroll
  for(int nt=0;nt<NTL;++nt){
    bx[0][nt][0]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP);
    bx[0][nt][1]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+16);
  }
  ds_cmma<SPL,NT,NTL>(acc,acc2,cr);
  u32 A[4][2][4][4];
  auto rsel=[&](int kk,int rg)->u32{
    return R6[rg*4+kk];
  };
  auto mma1=[&](int kk,int rg,int jj,int nt){
    if(kk==3&&jj>=2)return;  // carried into the next stage (ds_cmma)
    const uint4 b0=bx[kk][nt][0],b1=bx[kk][nt][1];
    const u32 B[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
    if(SPL&&(jj&1))mma16816(acc2[rg][nt],
        A[kk][rg][jj][0],A[kk][rg][jj][1],A[kk][rg][jj][2],A[kk][rg][jj][3],B[2*jj],B[2*jj+1]);
    else mma16816(acc[rg][nt],A[kk][rg][jj][0],A[kk][rg][jj][1],A[kk][rg][jj][2],A[kk][rg][jj][3],B[2*jj],B[2*jj+1]);
  };
  auto mmas=[&](int kk){
#pragma unroll
    for(int nt=0;nt<NTL;++nt)
#pragma unroll
    for(int jj=0;jj<4;++jj)
#pragma unroll
    for(int r=0;r<2;++r)mma1(kk,r,jj,nt);
  };
  auto dec=[&](int kk,int rg,int jj){
    ds_dec(ds_wd(qw[rg][kk],jj),rsel(kk,rg),A[kk][rg][jj]);
  };
  auto decall=[&](int kk){
#pragma unroll
    for(int r=0;r<2;++r)
#pragma unroll
    for(int jj=0;jj<4;++jj)dec(kk,r,jj);
  };
  auto pre=[&](int kk){
    const int xn=kk+1;
#pragma unroll
    for(int nt=0;nt<NTL;++nt){
      bx[xn][nt][0]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+xn*128);
      bx[xn][nt][1]=*reinterpret_cast<const uint4*>(xbase+nt*8*XP+xn*128+16);
    }
  };
#pragma unroll
  for(int kk=0;kk<4;++kk){
    pre(kk);
    decall(kk);
    mmas(kk);
  }
#pragma unroll
  for(int r=0;r<2;++r)
#pragma unroll
  for(int j=0;j<4;++j)
#pragma unroll
  for(int e=0;e<4;++e)cr.A[r][j][e]=A[3][r][j][e];
#pragma unroll
  for(int n=0;n<NTL;++n){
    cr.b[n][0]=bx[3][n][0];
    cr.b[n][1]=bx[3][n][1];
  }
}
// Tiles of k = 1 or 2 token groups (8 tokens each) in the one-k-warp configurations take stage_ds by shape (tuned):
// ds_mode() 0 = stage_compute, 1 = stage_ds, 2 = stage_ds with the odd k16 steps summed into acc2 (SPL).
__host__ __device__ constexpr int ds_mode(int rw,int kw,int nt,int k,int mw){
  return(rw!=8||kw!=1||k<1||k>2)?0:(mw==1?(nt==4&&k==2?2:0):(nt==4||nt==8?k:0));
}
template<int SPL,int NT,int NTL>DEVI void ds_flush(float(&acc)[2][NT][4],float(&acc2)[2][NT][4],const DsCarry<NTL>&cr){
  ds_cmma<SPL,NT,NTL>(acc,acc2,cr);
  if constexpr(SPL){
#pragma unroll
    for(int a=0;a<2;++a)
#pragma unroll
    for(int b=0;b<NTL;++b)
#pragma unroll
    for(int c=0;c<4;++c){
      acc[a][b][c]+=acc2[a][b][c];
      acc2[a][b][c]=0.f;
    }
  }
}
// Work item -> phase, tile, row block, k split: gate/up items first, then down items (KS2 or KSX k splits).
DEVI void decode_item2(int item,int ntiles,int tsplit,int NRB1,int NRB2,int KS2,int KSX,int&phase,int&tile,int&rb,
    int&ks,int&kss){
  const int n1=ntiles*NRB1;
  if(item<n1){
    phase=1;
    tile=item/NRB1;
    rb=item-tile*NRB1;
    ks=0;
    kss=1;
    return;
  }
  phase=2;
  int j=item-n1;
  const int na=tsplit*NRB2*KS2;
  if(j<na){
    kss=KS2;
    tile=j/(NRB2*KS2);
    j-=tile*NRB2*KS2;
    rb=j/KS2;
    ks=j-rb*KS2;
  }else{
    kss=KSX;
    j-=na;
    const int t2=j/(NRB2*KSX);
    j-=t2*NRB2*KSX;
    tile=tsplit+t2;
    rb=j/KSX;
    ks=j-rb*KSX;
  }
}
struct Params{
  const u16*x;
  const int*ids;
  const float*topk_w;
  int M;
  int local_start;
  const float*gs13;
  const float*gs2;
  const float*nw1;
  u16*inter;
  float*ypart;
  u16*out;
  int*ctr;
  int pmax;
  u16*xs;
  u16*yh;
  const unsigned char*wc13;
  const unsigned char*wc2;
  float*scr;
  float*ssq;
#ifdef MOE_FINALIZE_AR
  int ar_world,ar_rank,ar_mc,ar_nc;
  unsigned long long ar_slot_u32;
  u32*ar_ctr;
  u32*ar_mc_ptr;
  u32*ar_peers[8];
#endif
};
DEVI u32 f2bf2(float x,float y){
  u32 d;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;":"=r"(d):"f"(x),"f"(y));
  return d;
}
#ifdef MOE_FINALIZE_AR
// Fused all-reduce: push bf16 rows to every peer (0 stored as 0x8000: 0 = not written), wait, sum in rank order.
DEVI void ar_push_uint2(const Params&P,u32 ar_epoch,int t,int n,u32 lo,u32 hi){
  const u32 plo=(lo==0u)?0x8000u:lo,phi=(hi==0u)?0x8000u:hi;
  const size_t off=((size_t)ar_epoch*(size_t)P.ar_world+(size_t)P.ar_rank)*(size_t)P.ar_slot_u32+(size_t)t*2048u+(size_t)(n>>1);
  if(P.ar_mc){
    asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0], {%1, %2};"::"l"(P.ar_mc_ptr+off),"r"(plo),"r"(phi):"memory");
  }else{
#pragma unroll 1
    for(int dst=0;dst<P.ar_world;++dst)asm volatile("st.relaxed.sys.global.v2.b32 [%0], {%1, %2};"::"l"(P.ar_peers[dst]+off),
        "r"(plo),"r"(phi):"memory");
  }
}
DEVI __noinline__ void ar_reduce_epilogue(u16*out,int M,int ar_world,int ar_nc,
    size_t ar_slot_u32,u32*ar_ctr,u32*my_peer,u32 ar_epoch,int tid){
  u32*const my_base=my_peer+(size_t)ar_epoch*(size_t)ar_world*ar_slot_u32;
  for(int u=(int)blockIdx.x;u<M*4;u+=(int)gridDim.x){
    const int t=u>>2,c=u&3,n=c*1024+tid*4;
    const size_t tok_u32=(size_t)t*2048u+(size_t)(n>>1);
    float s0=0.f,s1=0.f,s2=0.f,s3=0.f;
    for(int src=0;src<ar_world;++src){
      u32*const src_ptr=my_base+(size_t)src*ar_slot_u32+tok_u32;
      uint2 v;
      for(;;){
        asm volatile("ld.relaxed.sys.global.v2.b32 {%0, %1}, [%2];":"=r"(v.x),"=r"(v.y):"l"(src_ptr):"memory");
        if(v.x!=0u&&v.y!=0u)break;
      }
      s0+=u2f(v.x<<16);
      s1+=u2f(v.x&0xFFFF0000u);
      s2+=u2f(v.y<<16);
      s3+=u2f(v.y&0xFFFF0000u);
    }
    *reinterpret_cast<uint2*>(out+(size_t)t*4096u+n)=make_uint2(f2bf2(s0,s1),f2bf2(s2,s3));
    for(int src=0;src<ar_world;++src)
        asm volatile("st.global.v2.b32 [%0], {0, 0};"::"l"(my_base+(size_t)src*ar_slot_u32+tok_u32):"memory");
  }
  consumer_sync();
  if(tid==0&&(int)blockIdx.x<ar_nc)ar_ctr[blockIdx.x]=ar_epoch^1u;
  if(blockIdx.x==0){
    for(int i=(int)gridDim.x+tid;i<ar_nc;i+=256)ar_ctr[i]=ar_epoch^1u;
  }
}
#define MOE_OUT_ST(t,n,lo,hi) do{if (P.ar_world > 0) ar_push_uint2(P,(u32)scal[10],t,n,lo,hi);\
else *reinterpret_cast<uint2*>(P.out +(size_t)(t) * 4096 +(n)) = make_uint2(lo,hi);}while (0)
#else
#define MOE_OUT_ST(t,n,lo,hi)(*reinterpret_cast<uint2*>(P.out +(size_t)(t) * 4096 +(n)) = make_uint2(lo,hi))
#endif
// bf16 load / store; sr_* round where the stock bf16 path rounds.
DEVI void red_add4(float*p,float4 v){
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::"l"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
}
DEVI void st_bf4(u16*p,float4 v){
  *reinterpret_cast<uint2*>(p)=make_uint2(f2bf2(v.x,v.y),f2bf2(v.z,v.w));
}
DEVI float4 ld_bf4(const u16*p){
  const uint2 u=__ldcg(reinterpret_cast<const uint2*>(p));
  return make_float4(u2f(u.x<<16),u2f(u.x&0xFFFF0000u),u2f(u.y<<16),u2f(u.y&0xFFFF0000u));
}
template<int NT=8>DEVI float bf_round(float v){
  if constexpr(NT==4)return u2f((u32)f2bf(v)<<16);
  return u2f(f2bf2(0.f,v));
}
template<int NT=8>DEVI float4 bf_round4(float4 v){
  return make_float4(bf_round<NT>(v.x),bf_round<NT>(v.y),bf_round<NT>(v.z),bf_round<NT>(v.w));
}
template<int NT=8>DEVI float sr_scale(float s,float g){
  return bf_round<NT>(bf_round<NT>(s)*g);
}
template<int NT=8>DEVI float4 sr_scale4(float4 v,float g){
  v=bf_round4<NT>(v);
  return bf_round4<NT>(make_float4(v.x*g,v.y*g,v.z*g,v.w*g));
}
template<int NT=8>DEVI float4 sr_down4(float4 v,float g,float pw,bool full_k){
  if(full_k){
    v=bf_round4<NT>(v);
    return make_float4(v.x*g,v.y*g,v.z*g,v.w*g);
  }
  return make_float4(v.x*pw,v.y*pw,v.z*pw,v.w*pw);
}
template<int NT=8>DEVI u32 sr_swiglu2(float g0,float g1,float u0,float u1,float g){
  if constexpr(NT==4){
    g0=sr_scale<NT>(g0,g);
    g1=sr_scale<NT>(g1,g);
    u0=sr_scale<NT>(u0,g);
    u1=sr_scale<NT>(u1,g);
    float e0,e1,r0,r1;
    asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e0):"f"(g0*-1.4426950408889634f));
    asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e1):"f"(g1*-1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r0):"f"(1.f+e0));
    asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r1):"f"(1.f+e1));
    return f2bf2((g0*r0)*u0,(g1*r1)*u1);
  }else{
    g0=sr_scale<NT>(g0,g);
    g1=sr_scale<NT>(g1,g);
    float e0,e1,r0,r1;
    asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e0):"f"(g0*-1.4426950408889634f));
    asm("ex2.approx.ftz.f32 %0, %1;":"=f"(e1):"f"(g1*-1.4426950408889634f));
    u0=sr_scale<NT>(u0,g);
    u1=sr_scale<NT>(u1,g);
    asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r0):"f"(1.f+e0));
    asm("rcp.approx.ftz.f32 %0, %1;":"=f"(r1):"f"(1.f+e1));
    return f2bf2((g0*r0)*u0,(g1*r1)*u1);
  }
}
template<int NT=8>DEVI u32 sr_swiglu2_at(const float*r,float g){
  const float2 gv=*reinterpret_cast<const float2*>(r),uv=*reinterpret_cast<const float2*>(r+8);
  return sr_swiglu2<NT>(gv.x,gv.y,uv.x,uv.y,g);
}
// wc_half: one k half of a stage's weights / scales. wp32_fst (M <= 32): the first stages, issued before routing ends.
DEVI void wc_half(u32 dst,const unsigned char*wc,int nrb,int e,int kc,int rb,int lane,u32 wb,u32 sb,u32 bar,u64 pol){
  const int kw=lane>>1;
  const bool scl=lane&1;
  const unsigned char*blk=wc+((size_t)((e*16+kc+kw)*nrb+(rb>>1)))*(wb+sb);
  bulk_g2s(dst+(scl?wb+kw*(sb/2):kw*(wb/2)),blk+(scl?wb+(rb&1)*(sb/2):(rb&1)*(wb/2)),scl?sb/2:wb/2,bar,pol);
}
__device__ __noinline__ void wp32_fst(const u32*bm,const unsigned char*wc13,const u16*x,
    int M,unsigned char*info,u32 st0,u32 b0,int item,int nrb1,int ns,int stage,int wb,
    int sb,int srg,int rgs,int xp,int cmax,int dry){
  const int lane=threadIdx.x&31;
  const bool live=dry==0;
  const u32 bml=bm[lane];
  const int c=__popc(bml);
  const int tile0=item/nrb1,rb0=item-tile0*nrb1;
  int key=c>0?(c<<5)|(31-lane):-1;
  int p0=0,mx=-1;
#pragma unroll 1
  for(int k=0;k<=tile0;++k){
    mx=__reduce_max_sync(0xffffffffu,key);
    if(mx<0)break;
    if(k<tile0){
      p0+=mx>>5;
      if(lane==31-(mx&31))key=-1;
    }
  }
  if(live&&(mx<0||(mx>>5)>cmax))return;
  const int e0=31-(mx&31);
  const u32 bme=__shfl_sync(0xffffffffu,bml,e0);
  const int n=__popc(bme);
  const int r=(live&&lane<M&&((bme>>lane)&1u))?__popc(bme&((1u<<lane)-1u)):-1;
  const u32 xbytes=n*512;
  const u64 polw=policy_evict_first(),polx=policy_evict_last();
  const unsigned char*wsrc=wc13+((size_t)e0*16*nrb1+rb0)*(wb+sb);
#pragma unroll 1
  for(int st=0;st<ns;++st){
    const u32 full=b0+st*8;
    if(lane==0&&live){
      int4*fi=reinterpret_cast<int4*>(info+st*48);
      fi[0]=make_int4(item,1,tile0,rb0);
      fi[1]=make_int4(0,st,0,n);
      fi[2]=make_int4(p0,e0,0,0);
      mbar_arrive_tx(full,wb+sb+xbytes);
      bulk_g2s(st0+st*stage,wsrc+(size_t)st*nrb1*(wb+sb),wb,full,polw);
      bulk_g2s(st0+st*stage+wb,wsrc+(size_t)st*nrb1*(wb+sb)+wb,sb,full,polw);
    }
    __syncwarp();
    if(r>=0)bulk_g2s(st0+st*stage+wb+sb+r*xp,x+(size_t)lane*4096+st*256,512,full,polx);
  }
  __syncwarp();
}
template<int RW,int NT,int KS2,int NS,int MW>__device__ __forceinline__ void moe_body(const Params&P){
  // Branches that no BUCKETS configuration takes are not kept: CFG = RW, NT, NS, MW of the instantiations.
  constexpr int CFG=RW*10000+NT*1000+NS*100+MW;
  static_assert(KS2==1&&(CFG==41401||CFG==42301||CFG==42401||CFG==84301||CFG==84302||CFG==84401||
      CFG==84402||CFG==88208||CFG==88304||CFG==88308||CFG==88316||CFG==88232||CFG==88264),
      "moe_body: configuration outside BUCKETS as shipped");
  constexpr int KW=8/RW;
  // Schedule flags, chosen per bucket (measured on H200); each is true for the buckets named. RW 4 (KW 2) = the M <= 16
  // kernels: two k-warp sets per stage; EARLY: warp 8 streams while warps 0-7 route; SSQ: the down epilogue writes
  // per-64-column sums of squares; WBLKC: weights copied in two k halves (wc_half); SEPIC: epilogue staging outside the
  // ring; PRE_ROUTE: the first stage is issued from the top-k ids (PREFETCH_FIRST; PRE_ROUTE_P: from warp 8's section);
  // YPAR: split down sums alternate between two ypart halves by call parity; PAR_LATE / LATE9 (M <= 8): warp 9 flips
  // the parity, warps 9-11 back off 1.5 us so warp 8's first copies go first; W0_EARLY (M 9-16): warp 0 frees the stage
  // before it waits for an epilogue buffer.
  constexpr bool EARLY=KW==2,SSQ=KW==2,WBLKC=KW==2,SEPIC=KW==2;
#define PRE_ROUTE (KW == 2)
#define PRE_ROUTE_P (KW == 2 && NT == 2)
#define YPAR (KW == 2)
#define PAR_LATE (KW == 2 && NT == 1)
#define W0_EARLY (KW == 2 && NT == 2)
  constexpr bool LATE9=KW==2&&NT==1;
  constexpr int PRE_STAGES=1;
  // RW 8: AEPI: asynchronous epilogue (warps 10-11 store the FP32 tiles warps 0-7 stage); GATHER: routed rows copied
  // token-sorted into P.xs; HASWG: tiles of >= WGMIN token groups use wgmma. M <= 32 (FSTV): wp32_fst issues the first
  // stages from bm before routing ends; IT2X: tiles of <= 8 tokens stage past x row 8; GS_LATE: the 256x global-scale
  // factor is applied after the routing barrier; END_RO: the finalize takes rows in arrival order. NT 4 (XREL): warp 9
  // releases the gathered rows; RT_WREL (M 33-64): warp 8 waits for that release. M > 32 (WSC = NBC = LEANC): one bulk
  // copy per stage, ring slots freed by named barriers (RING_BAR + slot), lean producer loop. NT 8: GCP: warps 9-11
  // gather; CLAIM_AHEAD: the next item is claimed 3 stages early; ITX (M <= 256): tiles of <= 16 tokens stage past x
  // row 16; HKMV / ILK (M 129-256): column-per-thread epilogue, interleaved compute loop; WARM (M > 128): a throw-away
  // first stage (item -2). ITE: the s6 64x scale is applied in the epilogue.
  constexpr bool AEPI=KW==1,WSC=KW==1&&MW>=2,GCP=NT==8,ITX=NT==8&&MW<=8,WARM=NT==8&&MW>=8;
  constexpr int WGMIN=AEPI?3:99;
  constexpr bool HASWG=AEPI;
#define FSTV (KW == 1 && MW == 1 && NT == 4)
#define IT2X FSTV
#define GS_LATE FSTV
#define END_RO FSTV
#define XREL (KW == 1 && NT == 4)
#define RT_WREL (XREL && MW == 2)
#define NBC WSC
#define LEANC WSC
#define CLAIM_AHEAD (NT == 8)
#define HKMV (NT == 8 && MW == 8)
#define ILK HKMV
#define ITE (ITX || IT2X)
#define EPI_SPILL (MW >= 4)  // epilogue tiles that overflow EPI_BUF go through the P.scr scratch
#define RING_BAR 4  // named barrier RING_BAR + slot frees a ring slot (NBC)
#define EPI_BAR 15  // named barrier of the two epilogue warps
  constexpr int RB=32*RW;
  constexpr int RGS=RB/16;
  constexpr int KST=256*KW;
  constexpr int T=8*NT;
  constexpr int XP=KST*2+16;
  constexpr int WB=RGS*2048*KW;
#ifdef MOE_S6
  constexpr bool S6=true;
#else
  constexpr bool S6=false;
#endif
  constexpr int SRG=S6?192:256;
  constexpr int SB=RGS*SRG*KW;
  constexpr int XB=HASWG?(T*XP>T*512?T*XP:T*512):T*XP;
  constexpr int STAGE=HASWG?(WB+SB+XB+1023)/1024*1024:(WB+SB+XB+127)/128*128;
  constexpr int ITXOFF=WB+SB+16*XP;
#define IT2XOFF (WB + SB + 8 * XP)
  static_assert(!ITX||(ITXOFF%128==0&&ITXOFF+16*(RB+4)*4<=STAGE),"MOE_IT_XS: the staging past row 16 must fit");
  static_assert(!IT2X||(IT2XOFF%128==0&&IT2XOFF+8*(RB+4)*4<=STAGE),"MOE_IT2_XS: the staging past row 8 must fit");
  constexpr int NRB1=8192/RB,NRB2=4096/RB;
#define KC_ITEMS (512 / RB)  // gate/up items per 512-row k chunk of inter
  constexpr int ST1=16/KW;
  constexpr int MAXP=MW*32*8;
  constexpr int MAXT=32+MAXP/T;
  constexpr int KSX=KW==1?4:(NT==1?4:2);  // K splits of the down GEMM's last tiles (tuned)
#define KSMC (KW == 1 ? 1 : KSX)
  constexpr int SEPN=NT==1?2:1;
  constexpr int EPI_BUF=RW==8?(NT==4?(MW==1?16384:15360):(MW<=8?13312:0)):0;
  constexpr int SEPSP=NT==1?RB+4:RB;
  constexpr int SEPB=NT==1?(KW*T*(RB+4)*4+48+127)/128*128:0;
  constexpr int SEPR=NT==1?KW*T*(RB+4)*4:-256;
  constexpr int NSIG=4;
  // a. Shared memory: header (mbarriers, StageInfo records, routing tables), then NS ring stages (WB + SB + XB).
  extern __shared__ __align__(128)unsigned char smem[];
  static_assert(NS<=5,"the header holds at most 5 ring stages");
  static_assert(NS<=4||!AEPI,"5 ring stages: no asynchronous-epilogue queue in the header");
  u64*bars=reinterpret_cast<u64*>(smem);
  u64*epi=reinterpret_cast<u64*>(smem+64);
  u64*sfree=reinterpret_cast<u64*>(smem+96);
  StageInfo*info=reinterpret_cast<StageInfo*>(smem+128);
  int2*sinfo=reinterpret_cast<int2*>(smem+320);
  int*scal=reinterpret_cast<int*>(smem+352);
  int*ftile=reinterpret_cast<int*>(smem+416);
  int*off=reinterpret_cast<int*>(smem+544);
  u64*rdy=reinterpret_cast<u64*>(smem+672);
  u64*rtd=reinterpret_cast<u64*>(smem+688);
  u64*plr=reinterpret_cast<u64*>(smem+752);
  u64*eis=reinterpret_cast<u64*>(smem+696);
  float*gsm=reinterpret_cast<float*>(smem+768);
  u64*aq_full=reinterpret_cast<u64*>(smem+704);
  int*aq_slot=reinterpret_cast<int*>(smem+736);
  u64*xq=aq_full;
  u32*bm=reinterpret_cast<u32*>(smem+1024);
  int*wpre=reinterpret_cast<int*>(bm+32*MW);
  int4*tiles=reinterpret_cast<int4*>(wpre+32*MW);
  u16*pair_tok=reinterpret_cast<u16*>(tiles+MAXT);
  signed char*lid=reinterpret_cast<signed char*>(pair_tok+MAXP);
  constexpr int ROUTE_BYTES=(32*MW*8+MAXT*16+MAXP*3+127)/128*128;
  constexpr int RPAD=(KW-1)*RW*1024*NT;
  unsigned char*stages=smem+(1024+ROUTE_BYTES+(2*RPAD+127)/128*128+1023)/1024*1024;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  const int M=P.M;
  const float hgs=tid<64?(tid<32?P.gs13[tid]:P.gs2[tid-32])*(GS_LATE?1.f:256.f):0.f;
  for(int i=tid;i<32*MW;i+=blockDim.x)bm[i]=0u;
  // Barriers: bars[s] / bars[NS + s] ring slot s full (expect-tx) / free (or named barrier RING_BAR + s); aq_full[q]
  // staged tile q ready for warps 10-11; epi[j] / sfree[j] completion j (sinfo[j]) to warp 9 and back; rtd routing
  // done, plr pair list ready, rdy rows ready, eis first stages issued. scal[]: 0 tiles, 1 gate/up items, 2 items, 3
  // pairs, 4 tsplit, 5 first split pair, 10 AR epoch, 11 ypart parity, 14 counter parity.
  if(tid==((KW==1||PRE_ROUTE)?352:0)){
    for(int s=0;s<NS;++s){
      mbar_init(smem_addr(&bars[s]),1);
      mbar_init(smem_addr(&bars[NS+s]),8);
    }
    for(int s=0;s<NSIG;++s){
      mbar_init(smem_addr(&epi[s]),8);
      mbar_init(smem_addr(&sfree[s]),1);
    }
    if constexpr(AEPI)for(int s=0;s<NS;++s)mbar_init(smem_addr(&aq_full[s]),8);
    if constexpr(EPI_BUF>0)mbar_init(smem_addr(stages+NS*STAGE+EPI_BUF-16),1);
    if constexpr(SEPIC){
      mbar_init(smem_addr(&aq_full[0]),8);
      mbar_init(smem_addr(&aq_full[1]),8);
      mbar_init(smem_addr(&aq_full[2]),2);
      mbar_init(smem_addr(&aq_full[3]),2);
    }
    mbar_init(smem_addr(rdy),1);
    mbar_init(smem_addr(rtd),1);
    mbar_init(smem_addr(eis),1);
    mbar_init(smem_addr(plr),1);
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
  }
  MOE_PDL_W
  constexpr int PAR_OFF=65536,PAR_WORD=PAR_OFF+16384;
  int par_r=0;
  if(tid==0)par_r=__ldcg(P.ctr+PAR_WORD);
#ifdef MOE_FINALIZE_AR
  u32 ar_ep_r=0u;
  if(P.ar_world>0&&tid==0)ar_ep_r=P.ar_ctr[blockIdx.x<(u32)P.ar_nc?blockIdx.x:0u]&1u;
#endif
  int ypar_r=0;
  if(YPAR&&tid==0)ypar_r=__ldcg(P.ctr+PAR_WORD+1);
  // Counters (this call's half; the other half is cleared for the next call): CB[0] next item, CB[3] CTAs done
  // gathering, CB[4..5] finalize claims, CB[6..7] parity votes, CB + 8 gate/up done per (tile, k chunk), CB + 8192 down
  // done per tile.
  int*CB=P.ctr;
  // b. Routing: warps 0-7 build per-expert token bitmasks (bm) and the tile list from the top-k ids; signal rtd.
  int4 hv0=make_int4(0,0,0,0),hv1=hv0;
  {
    const int t=(PRE_ROUTE&&warp==8)?lane:warp*32+lane;
    if(t<M&&(warp<8||!EARLY||(PRE_ROUTE&&warp==8))){
      hv0=reinterpret_cast<const int4*>(P.ids)[t*2];
      hv1=reinterpret_cast<const int4*>(P.ids)[t*2+1];
    }
  }
  __syncthreads();
#define PREFETCH_FIRST() \
  do{ \
    if(warp==8){ \
      static_assert(!PRE_ROUTE||(RW==4&&(NT==1||NT==2)),"PRE_ROUTE: the M <= 16 kernels"); \
      u32 em=0; \
      if(lane<M){ \
        const int ev[8]={hv0.x,hv0.y,hv0.z,hv0.w,hv1.x,hv1.y,hv1.z,hv1.w}; \
        _Pragma("unroll") \
        for(int j=0;j<8;++j){ \
          const int e=ev[j]-P.local_start; \
          em|=(unsigned)e<32u?1u<<e:0u; \
        } \
      } \
      const u32 act=__reduce_or_sync(0xffffffffu,em); \
      const int sitem=(int)blockIdx.x; \
      if(sitem<NRB1*__popc(act)){ \
        const int tile=sitem/NRB1,rb=sitem-tile*NRB1; \
        const u32 own=__ballot_sync(0xffffffffu,((act>>lane)&1u)&&__popc(act&((1u<<lane)-1u))==tile); \
        const int e=__ffs(own)-1; \
        const u32 bme=__ballot_sync(0xffffffffu,(em>>e)&1u); \
        const int n=__popc(bme); \
        const int p0=(int)__reduce_add_sync(0xffffffffu,(u32)__popc(em&((1u<<e)-1u))); \
        const int r=((bme>>lane)&1u)?__popc(bme&((1u<<lane)-1u)):-1; \
        const u64 spol_w=policy_evict_first(); \
        const u64 spol_x=policy_evict_last(); \
        const u32 sstage0=smem_addr(stages),sbars0=smem_addr(bars); \
        constexpr int SUE=PRE_STAGES; \
        for(int st=0;st<SUE;++st){ \
          const u32 full=sbars0+st*8; \
          if(lane==0){ \
            int4*fi=reinterpret_cast<int4*>(&info[st]); \
            fi[0]=make_int4(sitem,1,tile,rb); \
            fi[1]=make_int4(0,st,st==ST1-1,n); \
            fi[2]=make_int4(p0,e,0,0); \
            mbar_arrive_tx(full,WB+SB+n*KST*2); \
          } \
          __syncwarp(); \
          if(lane<4)wc_half(sstage0+st*STAGE,P.wc13,NRB1/2,e,st*KW,rb,lane,WB,SB,full,spol_w); \
          if(r>=0)bulk_g2s(sstage0+st*STAGE+WB+SB+r*XP,P.x+(size_t)lane*4096+st*KW*256,KST*2,full,spol_x); \
        } \
      } \
      __syncwarp(); \
      if(lane==0)mbar_arrive(smem_addr(eis)); \
    } \
  }while(0)
  if constexpr(PRE_ROUTE&&!PRE_ROUTE_P)PREFETCH_FIRST();
  if(warp<8||!EARLY){
    for(int t0=warp*32;t0<MW*32;t0+=(EARLY?8:12)*32){
      const int t=t0+lane;
      u32 em=0;
      if(t<M){
        int4 v0=hv0,v1=hv1;
        if(t0!=warp*32){
          v0=reinterpret_cast<const int4*>(P.ids)[t*2];
          v1=reinterpret_cast<const int4*>(P.ids)[t*2+1];
        }
        const int ev[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
#pragma unroll
        for(int j=0;j<8;++j){
          const int e=ev[j]-P.local_start;
          const bool loc=(unsigned)e<32u;
          lid[t*8+j]=loc?(signed char)e:(signed char)-1;
          em|=loc?1u<<e:0u;
        }
      }
      u32 mine=0;
#pragma unroll
      for(int e=0;e<32;++e){
        const u32 b=__ballot_sync(0xffffffffu,(em>>e)&1u);
        if(lane==e)mine=b;
      }
      bm[lane*MW+(t0>>5)]=mine;
    }
    if(tid<64)gsm[tid]=GS_LATE?hgs*256.f:hgs;
    if(tid==0)scal[14]=par_r;
    if(YPAR&&tid==0)scal[11]=ypar_r;
#ifdef MOE_FINALIZE_AR
    if(P.ar_world>0&&tid==0)scal[10]=(int)ar_ep_r;
#endif
    if constexpr(EARLY)consumer_sync();
    else __syncthreads();
    const int par=scal[14];
    CB=P.ctr+par*PAR_OFF;
    int*OB=P.ctr+(1-par)*PAR_OFF;
    // the other parity's counters: 8192 words, then cnt2 (one word per token tile: MAXT, at least 256)
    for(int i=blockIdx.x*(EARLY?256:(int)blockDim.x)+tid;i<8192+(MAXT>256?MAXT:256);
        i+=(int)gridDim.x*(EARLY?256:(int)blockDim.x))
        OB[i]=0;
    if(!PAR_LATE&&(EARLY?tid==32:(warp==9&&lane==0))){
      if(atomicAdd(CB+6,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD,1-par);
    }
    if constexpr(YPAR){
      if(!PAR_LATE&&(EARLY?tid==33:(warp==9&&lane==1))){
        if(atomicAdd(CB+7,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD+1,1-scal[11]);
      }
    }
    if constexpr(FSTV){
      static_assert(!FSTV||(KST==256&&sizeof(StageInfo)==48&&ST1>NS),
          "wp32_fst: one-k-warp stages, 48-byte records");
      if(warp==8){
        asm volatile("bar.arrive 2, 384;":::"memory");
        wp32_fst(bm,P.wc13,P.x,M,reinterpret_cast<unsigned char*>(info),smem_addr(stages),smem_addr(bars),
            (int)blockIdx.x,NRB1,NS,STAGE,WB,SB,SRG,RGS,XP,HASWG?8*(WGMIN-1):32,0);
      }
    }
    // Warp 0: experts by pair count (largest first; NT 8, MW <= 8: the first nz - 5 interleaved large / small), prefix
    // sums -> off / ftile, tiles of T tokens; the last nspl tiles take the KSX-way down split.
    if(warp==0){
      int c=0;
      for(int w=0;w<MW;++w){
        wpre[lane*MW+w]=c;
        c+=__popc(bm[lane*MW+w]);
      }
      const int nt=(c+T-1)/T;
      int rank=lane;
      if constexpr(NT>1&&!EARLY){
        {
          u32 gtm=0u,eqm=0xffffffffu;
#pragma unroll
          for(int b=9;b>=0;--b){
            const bool one=(c>>b)&1;
            const u32 B=__ballot_sync(0xffffffffu,one);
            if(one)eqm&=B;
            else{
              gtm|=eqm&B;
              eqm&=~B;
            }
          }
          rank=__popc(gtm)+__popc(eqm&((1u<<lane)-1u));
        }
        if constexpr(NT>=8&&MW<=8){
          const int nz=__popc(__ballot_sync(0xffffffffu,c>0));
          const int m=nz-min(5,nz);
          if(rank<m)rank=rank<(m+1)/2?2*rank:2*(m-1-rank)+1;
        }
      }
      int2*rk=reinterpret_cast<int2*>(tiles);
      rk[rank]=make_int2(c,nt);
      __syncwarp();
      const int2 mine=rk[lane];
      int sc=mine.x,st=mine.y;
#pragma unroll
      for(int d=1;d<32;d<<=1){
        const int a=__shfl_up_sync(0xffffffffu,sc,d),b=__shfl_up_sync(0xffffffffu,st,d);
        if(lane>=d){
          sc+=a;
          st+=b;
        }
      }
      __syncwarp();
      rk[lane]=make_int2(sc-mine.x,st-mine.y);
      __syncwarp();
      const int2 ex=rk[rank];
      const int o=ex.x,to=ex.y;
      __syncwarp();
      ftile[lane]=to;
      off[lane]=o;
      for(int k=0;k<nt;++k)tiles[to+k]=make_int4(lane,o+k*T,min(T,c-k*T),YPAR?o+k*T+scal[11]*MAXP:0);
      int tot_t=nt,tot_p=c;
      for(int s=16;s>0;s>>=1){
        tot_t+=__shfl_xor_sync(0xffffffffu,tot_t,s);
        tot_p+=__shfl_xor_sync(0xffffffffu,tot_p,s);
      }
      __syncwarp();
      if(lane==0){
        const int nspl=min(tot_t,(int)ceilf((NT>=8?0.6f:(KW>1?0.75f:1.0f))*gridDim.x/(NRB2*KS2)));
        const int tsplit=tot_t-nspl;
        scal[0]=tot_t;
        scal[1]=NRB1*tot_t;
        scal[2]=NRB1*tot_t+NRB2*KS2*tsplit+NRB2*KSX*nspl;
        scal[3]=tot_p;
        scal[4]=tsplit;
        scal[5]=nspl>0?tiles[tsplit].y:tot_p;
        if(YPAR&&blockIdx.x==0){
          P.ctr[PAR_WORD+2+2*scal[11]]=scal[5];
          P.ctr[PAR_WORD+3+2*scal[11]]=tot_p;
        }
      }
    }
    if constexpr(FSTV){
      if(warp!=8)asm volatile("bar.sync 2, 384;":::"memory");
    }else if constexpr(EARLY)consumer_sync();
    else __syncthreads();
    if(tid==0)mbar_arrive(smem_addr(rtd));
  }
  constexpr bool GATHER=KW==1;
  // c. Per-expert token offsets and, with GATHER, the routed activations copied into P.xs; signal rdy.
  if(warp<8){
    if constexpr(KW==1){
#pragma unroll 1
      for(int i0=tid;i0<M*8;i0+=1024){
        int ev[4],pv[4];
#pragma unroll
        for(int u=0;u<4;++u)ev[u]=i0+256*u<M*8?(int)lid[i0+256*u]:-1;
#pragma unroll
        for(int u=0;u<4;++u){
          const int t=(i0+256*u)>>3;
          pv[u]=0;
          if(ev[u]>=0){
            const u32 word=bm[ev[u]*MW+(t>>5)];
            pv[u]=off[ev[u]]+wpre[ev[u]*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
          }
        }
#pragma unroll
        for(int u=0;u<4;++u)if(ev[u]>=0)pair_tok[pv[u]]=(u16)((i0+256*u)>>3);
      }
    }else for(int i=tid;i<M*8;i+=256){
      const int e=lid[i];
      if(e>=0){
        const int t=i>>3;
        const u32 word=bm[e*MW+(t>>5)];
        const int p=off[e]+wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
        pair_tok[p]=(u16)t;
      }
    }
    consumer_sync();
    if constexpr(GCP){
      if(tid==0)mbar_arrive(smem_addr(plr));
    }else if constexpr(GATHER){
      if(XREL&&tid==0)mbar_arrive(smem_addr(plr));
      const int nz=(scal[3]-scal[5])*1024;
      const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((int)blockIdx.x+1)/(int)gridDim.x;
      float4*yz=reinterpret_cast<float4*>(P.ypart+(size_t)scal[5]*4096);
      for(int i=zb+tid;i<ze;i+=256)yz[i]=make_float4(0.f,0.f,0.f,0.f);
      const int np_all=scal[3];
      const int pb=np_all*(int)blockIdx.x/(int)gridDim.x;
      const int pe=np_all*((int)blockIdx.x+1)/(int)gridDim.x;
      int tile=0;
      for(int pg=pb;pg<pe;pg+=4){
        uint4 val[4][2];
        int tl[4],ri[4];
        bool wg[4];
#pragma unroll
        for(int r=0;r<4;++r){
          const int p=pg+r;
          tl[r]=0;
          ri[r]=0;
          wg[r]=false;
          if(p<pe){
            while(tile+1<scal[0]&&tiles[tile+1].y<=p)++tile;
            tl[r]=tile;
            ri[r]=p-tiles[tile].y;
            wg[r]=HASWG&&(tiles[tile].z+7)/8>=WGMIN;
            const u16*srow=P.x+(size_t)pair_tok[p]*4096;
#pragma unroll
            for(int h=0;h<2;++h){
              const int ch=tid+256*h;
              if(wg[r]){
                const int c64=ch>>3,pc=ch&7,lc=pc^(ri[r]&7);
                u32 v[4];
#pragma unroll
                for(int e2=0;e2<4;++e2){
                  const int qp=lc*8+e2*2;
                  const int jj=qp>>4,pp=qp&15;
                  const int k=c64*64+16*((pp&7)>>1)+4*jj+((pp>>3)<<1);
                  v[e2]=__ldg(reinterpret_cast<const unsigned int*>(srow+k));
                }
                val[r][h]=make_uint4(v[0],v[1],v[2],v[3]);
              }else{
                val[r][h]=__ldg(reinterpret_cast<const uint4*>(srow)+ch);
              }
            }
          }
        }
#pragma unroll
        for(int r=0;r<4;++r){
          if(pg+r<pe){
#pragma unroll
            for(int h=0;h<2;++h){
              const int ch=tid+256*h;
              if(wg[r]){
                const int c64=ch>>3,pc=ch&7;
                u16*dtile=P.xs+(size_t)tl[r]*(16/KW)*T*XP/2;
                uint4 vv=val[r][h];
                *reinterpret_cast<uint4*>(dtile+((size_t)c64*T+ri[r])*64+pc*8)=vv;
              }else{
                unsigned char*dst=reinterpret_cast<unsigned char*>(P.xs)+((size_t)tl[r]*(16/KW)*T+ri[r])*XP;
                const int st=ch/(KST/8),w=ch-st*(KST/8);
                uint4 vv=val[r][h];
                *reinterpret_cast<uint4*>(dst+(size_t)st*T*XP+w*16)=vv;
              }
            }
          }
        }
      }
      consumer_sync();
    }
    if(tid==0)mbar_arrive(smem_addr(rdy));
  }
  int ntiles=0,n1=0,total=0,tsplit=0,psplit=0;
  if constexpr(FSTV){
    if(warp==8){
      if(lane==0)mbar_sleep(smem_addr(rtd),0);
      __syncwarp();
    }
  }
  if(warp<8||!EARLY){
    ntiles=scal[0];
    n1=scal[1];
    total=scal[2];
    tsplit=scal[4];
    psplit=scal[5];
  }
  int*head=CB;
  int*cnt1=CB+8;
  int*cnt2=CB+8192;
  if(warp>=8){
    if constexpr(PRE_ROUTE_P)PREFETCH_FIRST();
#undef PREFETCH_FIRST
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;":::"memory");
    if(LATE9&&warp>=9){
      const u32 t0=gtimer();
      while((int)(gtimer()-t0)<1500){}
    }
    if constexpr(GCP){
      if(warp>=9){
        constexpr int RPS=XB/8192,CAP=RPS*(NS-1);
        static_assert(CAP>=1,"MOE_GCP: no room for a gathered row in the ring's x regions");
        const int gt=tid-288;
        if(lane==0)mbar_sleep(smem_addr(plr),0);
        __syncwarp();
        const int np_all=scal[3];
        const int pb=np_all*(int)blockIdx.x/(int)gridDim.x;
        const int pe=np_all*((int)blockIdx.x+1)/(int)gridDim.x;
        const int ntl_all=scal[0];
        int tile=0;
        for(int q0=pb;q0<pe;q0+=CAP){
          const int nr=min(CAP,pe-q0);
          for(int i=gt;i<nr*512;i+=96){
            const int r=i>>9,ch=i&511;
            const u32 dst=smem_addr(stages+(1+r/RPS)*STAGE+WB+SB+(r%RPS)*8192+ch*16);
            const u16*src=P.x+(size_t)pair_tok[q0+r]*4096+ch*8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
          }
          asm volatile("cp.async.commit_group;":::"memory");
          asm volatile("cp.async.wait_group 0;":::"memory");
          group_sync(3,96);
          for(int r=0;r<nr;++r){
            const int p=q0+r;
            while(tile+1<ntl_all&&tiles[tile+1].y<=p)++tile;
            const int ri=p-tiles[tile].y;
            const bool wg=HASWG&&(tiles[tile].z+7)/8>=WGMIN;
            const unsigned char*srow=stages+(1+r/RPS)*STAGE+WB+SB+(r%RPS)*8192;
            for(int ch=gt;ch<512;ch+=96){
              if(wg){
                const int c64=ch>>3,pc=ch&7,lc=pc^(ri&7);
                u32 v[4];
#pragma unroll
                for(int e2=0;e2<4;++e2){
                  const int qp=lc*8+e2*2;
                  const int jj=qp>>4,pp=qp&15;
                  const int k=c64*64+16*((pp&7)>>1)+4*jj+((pp>>3)<<1);
                  v[e2]=*reinterpret_cast<const u32*>(srow+k*2);
                }
                u16*dtile=P.xs+(size_t)tile*(16/KW)*T*XP/2;
                *reinterpret_cast<uint4*>(dtile+((size_t)c64*T+ri)*64+pc*8)=make_uint4(v[0],v[1],v[2],v[3]);
              }else{
                unsigned char*dst=reinterpret_cast<unsigned char*>(P.xs)+((size_t)tile*(16/KW)*T+ri)*XP;
                const int st=ch/(KST/8),w=ch-st*(KST/8);
                uint4 vv=*reinterpret_cast<const uint4*>(srow+ch*16);
                *reinterpret_cast<uint4*>(dst+(size_t)st*T*XP+w*16)=vv;
              }
            }
          }
          group_sync(3,96);
        }
        const int nz=(scal[3]-scal[5])*1024;
        const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((int)blockIdx.x+1)/(int)gridDim.x;
        float4*yz=reinterpret_cast<float4*>(P.ypart+(size_t)scal[5]*4096);
        for(int i=zb+gt;i<ze;i+=96)yz[i]=make_float4(0.f,0.f,0.f,0.f);
        group_sync(3,96);
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        if(gt==0)red_release_add(CB+3,1);
      }
    }
    // Warps 10-11: epilogue. Store staged FP32 tiles (aq_full) as SwiGLU rows (inter) or down partial sums (ypart).
    if(warp>=10){
      const int et=tid-320;
      int ypar=0;
      auto epi_stores=[&](const StageInfo&f,const float*stg,int t0,int nthr){
        constexpr int SP=SEPIC?SEPSP:RB+4;
        const int ntl=(f.n+7)>>3;
        const int nn=f.n;
        if(f.phase==1){
          const float gsc=gsm[f.e];
          auto swiglu2=[&](int tok,int row)->u32{
            if constexpr(AEPI)return sr_swiglu2_at<NT>(stg+tok*SP+row,gsc);
            float g0=0.f,g1=0.f,u0=0.f,u1=0.f;
#pragma unroll
            for(int k2=0;k2<KW;++k2){
              const float*r=stg+(k2*T+tok)*SP+row;
              const float2 gv=*reinterpret_cast<const float2*>(r),uv=*reinterpret_cast<const float2*>(r+8);
              g0+=gv.x;
              g1+=gv.y;
              u0+=uv.x;
              u1+=uv.y;
            }
            g0=sr_scale<NT>(g0,gsc);
            g1=sr_scale<NT>(g1,gsc);
            u0=sr_scale<NT>(u0,gsc);
            u1=sr_scale<NT>(u1,gsc);
            return(u32)f2bf(__fdividef(g0,1.f+__expf(-g0))*u0)|((u32)f2bf(__fdividef(g1,1.f+__expf(-g1))*u1)<<16);
          };
          if(HASWG&&ntl>=WGMIN){
            u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
            const int nr=nn;
            const int pc=t0&7,rst=nthr>>3;
            int c64l=(t0>>3)/nr,tok=(t0>>3)-((t0>>3)/nr)*nr;
            for(;c64l<RB/128;tok+=rst,c64l+=tok>=nr?1:0,tok-=tok>=nr?nr:0){
              const int lc=pc^(tok&7);
              u32 h[4]={0u,0u,0u,0u};
#pragma unroll
              for(int e2=0;e2<4;++e2){
                const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);
                h[e2]=swiglu2(tok,16*(il>>3)+(il&7));
              }
              const int c64g=(RB/128)*f.rb+c64l;
              *reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);
            }
          }else{
            for(int o=t0;o<nn*(RB/16);o+=nthr){
              const int tok=o/(RB/16),j8=o-tok*(RB/16);
              u32 h[4];
#pragma unroll
              for(int q=0;q<4;++q)h[q]=swiglu2(tok,16*j8+2*q);
              const int ig=(RB/2)*f.rb+8*j8;
              *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+
                  (((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=
                  make_uint4(h[0],h[1],h[2],h[3]);
            }
          }
        }else{
          const float gpw=1.f;
          const float gsc=gsm[32+f.e]*gpw;
          if constexpr(SSQ){
            const bool full_k=(f.tile>=tsplit?KSX:KS2)==1;
            const int lim=nn*(RB/4);
            for(int o0=0;o0<lim;o0+=nthr){
              const int o=o0+t0;
              const bool live=o<lim;
              const int tok=o/(RB/4),r4=o-tok*(RB/4);
              float sq=0.f;
              if(live){
                float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
#pragma unroll
                for(int k2=1;k2<KW;++k2){
                  const float4 w=*reinterpret_cast<const float4*>(stg+(k2*T+tok)*SP+4*r4);
                  v.x+=w.x;
                  v.y+=w.y;
                  v.z+=w.z;
                  v.w+=w.w;
                }
                v=sr_down4<NT>(v,gsc,gpw,full_k);
                if(full_k){
                  v=bf_round4<NT>(v);
                  st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
                }else{
                  red_add4(P.ypart+((size_t)ypar*MAXP+f.p0+tok)*4096+f.rb*RB+4*r4,v);
                }
                if(full_k){
                  const float4 w=NT==2?
                      __ldg(reinterpret_cast<const float4*>(P.nw1+f.rb*RB+4*r4)):
                          *reinterpret_cast<const float4*>(P.nw1+f.rb*RB+4*r4);
                  const float a=v.x*w.x,b=v.y*w.y,c=v.z*w.z,d=v.w*w.w;
                  sq=a*a+b*b+c*c+d*d;
                }
              }
              if(full_k){
#pragma unroll
                for(int s2=8;s2>0;s2>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,s2);
                if(live&&(lane&15)==0)P.ssq[(size_t)(f.p0+tok)*64+(f.rb*RB+4*r4)/64]=sq;
              }
            }
          }else{
            const bool full_k=(f.tile>=tsplit?KSX:KS2)==1;
            if(full_k){
              for(int o=t0;o<nn*(RB/4);o+=nthr){
                const int tok=o/(RB/4),r4=o-tok*(RB/4);
                float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
                v=sr_down4<NT>(v,gsc,gpw,full_k);
                st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
              }
            }else for(int o=t0;o<nn*(RB/4);o+=nthr){
              const int tok=o/(RB/4),r4=o-tok*(RB/4);
              float4 v=*reinterpret_cast<const float4*>(stg+tok*SP+4*r4);
              v=sr_down4<NT>(v,gsc,gpw,full_k);
              red_add4(P.ypart+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
            }
          }
        }
      };
      if constexpr(SEPIC){
        if(lane==0)mbar_sleep(smem_addr(rtd),0);
        __syncwarp();
        tsplit=scal[4];
        ypar=scal[11];
        const int r0=__ldcg(P.ctr+PAR_WORD+2+2*(1-ypar)),r1=__ldcg(P.ctr+PAR_WORD+3+2*(1-ypar));
        if(r1>r0){
          float4*z=reinterpret_cast<float4*>(P.ypart+((size_t)(1-ypar)*MAXP+r0)*4096);
          const int nz=(r1-r0)*1024;
          const int zb=nz*(int)blockIdx.x/(int)gridDim.x,ze=nz*((int)blockIdx.x+1)/(int)gridDim.x;
          for(int i=zb+et;i<ze;i+=64)z[i]=make_float4(0.f,0.f,0.f,0.f);
        }
        unsigned char*sepi0=NT==1?stages+NS*STAGE+16384:stages-16384;
        for(int qe=0;;++qe){
          const int b=qe%SEPN;
          const unsigned char*sb=sepi0+b*SEPB;
          mbar_sleep_h<200>(smem_addr(&aq_full[b]),(qe/SEPN)&1);
          const StageInfo f=*reinterpret_cast<const StageInfo*>(sb+SEPR);
          const int j=qe%NSIG;
          if(f.item>=0){
            epi_stores(f,reinterpret_cast<const float*>(sb),et,64);
            __syncwarp();
            if(lane==0)mbar_arrive(smem_addr(&aq_full[2+b]));
            if(et==0){
              mbar_sleep(smem_addr(&sfree[j]),((qe/NSIG)&1)^1);
              sinfo[j]=make_int2(f.phase,f.phase==1?f.tile*16+f.rb*RB/512:f.tile);
            }
          }else if(et==0){
            mbar_sleep(smem_addr(&sfree[j]),((qe/NSIG)&1)^1);
            sinfo[j]=make_int2(-1,0);
          }
          __syncwarp();
          if(lane==0)mbar_arrive_n(smem_addr(&epi[j]),4);
          if(f.item<0)break;
        }
        return;
      }
      // AEPI: the staged tile is bulk-copied into the epilogue buffer so its ring slot frees at once (EPI_SPILL:
      // overflow via P.scr); wpa_g1 / wpa_g2 store a token range.
      int q_sig=0;
      u32 copy_ph=0u;
      for(int qe=0;;++qe){
        mbar_sleep(smem_addr(&aq_full[qe%NS]),(qe/NS)&1);
        const int sl=aq_slot[qe%NS];
        const int j=q_sig%NSIG;
        if(sl>=0){
          const StageInfo f=info[sl];
          if constexpr(EPI_BUF>0){
            unsigned char*const wbuf=stages+NS*STAGE;
            constexpr int SP=RB+4;
            const float*const stg=reinterpret_cast<const float*>(stages+sl*STAGE+(ITX&&f.n<=16?ITXOFF:0)+(IT2X&&f.n<=8?
                IT2XOFF:0));
            auto wpa_g1=[&](const StageInfo&f,const float*src,int tlo,int thi){
              const int nn=f.n,ntl=(nn+7)>>3;
              if constexpr(HKMV){
                const float gsc=gsm[f.e]*(ITE?64.f:1.f);
                if(HASWG&&ntl>=WGMIN){
                  static_assert(RB/128==2,"MOE_HELP_ED: two 64-k chunks per item");
                  u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
                  const int nr=nn;
                  const int th=min(thi,nr);
                  const int pc=et&7,tk0=tlo+(et>>3);
                  const int lc=pc^(tk0&7);
                  const int rb0=16*(lc>>2)+((2*lc)&7);
#pragma unroll 1
                  for(int c64l=0;c64l<2;++c64l){
                    const float*s=src+tk0*SP+128*c64l+rb0;
                    uint4*d=reinterpret_cast<uint4*>(dt+((size_t)((RB/128)*f.rb+c64l)*T+tk0)*64+pc*8);
                    for(int tok=tk0;tok<th;tok+=8,s+=8*SP,d+=64){
                      u32 h[4]={0u,0u,0u,0u};
#pragma unroll
                      for(int e2=0;e2<4;++e2)h[e2]=sr_swiglu2_at<NT>(s+32*e2,gsc);
                      *d=make_uint4(h[0],h[1],h[2],h[3]);
                    }
                  }
                }else{
                  static_assert(RB/16==16,"MOE_HELP_ED: 16 groups of 8 intermediates per item row");
                  const int te=min(thi,nn);
                  const int j8=et&15,tk0=tlo+(et>>4);
                  const int ig=(RB/2)*f.rb+8*j8;
                  const float*s=src+tk0*SP+16*j8;
                  unsigned char*d=reinterpret_cast<unsigned char*>(P.inter)+
                      (((size_t)f.tile*(16/KW)+ig/KST)*T+tk0)*XP+(ig%KST)*2;
                  for(int tok=tk0;tok<te;tok+=4,s+=4*SP,d+=4*XP){
                    u32 h[4];
#pragma unroll
                    for(int q=0;q<4;++q)h[q]=sr_swiglu2_at<NT>(s+2*q,gsc);
                    *reinterpret_cast<uint4*>(d)=make_uint4(h[0],h[1],h[2],h[3]);
                  }
                }
                return;
              }
              const float gsc=gsm[f.e]*(ITE?64.f:1.f);
              auto ld2=[&](int tok,int row)->u32{
                const float*rr=src+tok*SP+row;
                const float2 gv=*reinterpret_cast<const float2*>(rr),uv=*reinterpret_cast<const float2*>(rr+8);
                const float g0=gv.x,g1=gv.y,u0=uv.x,u1=uv.y;
                return sr_swiglu2<NT>(g0,g1,u0,u1,gsc);
              };
              if(HASWG&&ntl>=WGMIN){
                u16*dt=P.inter+(size_t)f.tile*(16/KW)*T*XP/2;
                const int nr=nn;
                const int len=min(thi,nr)-tlo;
                const int pc=et&7;
                for(int o=et;o<len*(RB/16);o+=64){
                  const int rest=o>>3,c64l=rest>=len?1:0,tok=tlo+rest-(c64l?len:0);
                  const int lc=pc^(tok&7);
                  u32 h[4]={0u,0u,0u,0u};
#pragma unroll
                  for(int e2=0;e2<4;++e2){
                    const int il=64*c64l+16*e2+4*(lc>>1)+2*(lc&1);
                    h[e2]=ld2(tok,16*(il>>3)+(il&7));
                  }
                  const int c64g=(RB/128)*f.rb+c64l;
                  *reinterpret_cast<uint4*>(dt+((size_t)c64g*T+tok)*64+pc*8)=make_uint4(h[0],h[1],h[2],h[3]);
                }
              }else{
                const int te=min(thi,nn);
                for(int o=et+tlo*(RB/16);o<te*(RB/16);o+=64){
                  const int tok=o/(RB/16),j8=o-tok*(RB/16);
                  u32 h[4];
#pragma unroll
                  for(int q=0;q<4;++q)h[q]=ld2(tok,16*j8+2*q);
                  const int ig=(RB/2)*f.rb+8*j8;
                  *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter)+
                      (((size_t)f.tile*(16/KW)+ig/KST)*T+tok)*XP+(ig%KST)*2)=
                      make_uint4(h[0],h[1],h[2],h[3]);
                }
              }
            };
            auto wpa_g2=[&](const StageInfo&f,const float*src,int tlo,int thi){
              const float gpw=ITE?64.f:1.f;
              const float gsc=gsm[32+f.e]*gpw;
              const bool full_k=(f.tile>=tsplit?KSX:KS2)==1;
              const int te=min(thi,f.n);
              if constexpr(HKMV){
                static_assert(RB/4==64,"MOE_HELP_ED: one float4 column per epilogue thread");
                const float*s=src+tlo*SP+4*et;
                if(full_k){
                  u16*d=P.yh+(size_t)(f.p0+tlo)*4096+f.rb*RB+4*et;
                  for(int tok=tlo;tok<te;++tok,s+=SP,d+=4096){
                    float4 v=*reinterpret_cast<const float4*>(s);
                    v=sr_down4<NT>(v,gsc,gpw,full_k);
                    const u32 lo=f2bf2(v.x,v.y),hi=f2bf2(v.z,v.w);
                    asm volatile("st.global.v2.b32 [%0], {%1, %2};"::"l"(d),"r"(lo),"r"(hi):"memory");
                  }
                }else{
                  float*yr=P.ypart+(size_t)(f.p0+tlo)*4096+f.rb*RB+4*et;
                  for(int tok=tlo;tok<te;++tok,s+=SP,yr+=4096){
                    float4 v=*reinterpret_cast<const float4*>(s);
                    v=sr_down4<NT>(v,gsc,gpw,full_k);
                    red_add4(yr,v);
                  }
                }
                return;
              }
              if(full_k){
                for(int o=et+tlo*(RB/4);o<te*(RB/4);o+=64){
                  const int tok=o/(RB/4),r4=o-tok*(RB/4);
                  float4 v=*reinterpret_cast<const float4*>(src+tok*SP+4*r4);
                  v=sr_down4<NT>(v,gsc,gpw,full_k);
                  st_bf4(P.yh+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4,v);
                }
              }else for(int o=et+tlo*(RB/4);o<te*(RB/4);o+=64){
                const int tok=o/(RB/4),r4=o-tok*(RB/4);
                float4 v=*reinterpret_cast<const float4*>(src+tok*SP+4*r4);
                v=sr_down4<NT>(v,gsc,gpw,full_k);
                asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"::
                    "l"(P.ypart+(size_t)(f.p0+tok)*4096+f.rb*RB+4*r4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
              }
            };
            int nn=f.n;
            const int nb=min(nn,(int)((EPI_BUF-16)/((RB+4)*4)));
            const u32 bytes=(u32)(nb*(SP*4));
            const u32 cb=smem_addr(wbuf+EPI_BUF-16);
            group_sync(EPI_BAR,64);
            [[maybe_unused]]float*gscr=P.scr+(size_t)blockIdx.x*(64*1040/4);
            if(et==0){
              mbar_arrive_tx(cb,bytes);
              asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                  ::"r"(smem_addr(wbuf)),"r"(smem_addr(stg)),"r"(bytes),"r"(cb):"memory");
              if(EPI_SPILL&&nn>nb){
                for(int t0=nb;t0<nn;t0+=nb){
                  const u32 cbytes=(u32)(min(nb,nn-t0)*(SP*4));
                  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"::
                      "l"(gscr+(size_t)(t0-nb)*SP),"r"(smem_addr(stg+t0*SP)),"r"(cbytes):"memory");
                }
                asm volatile("cp.async.bulk.commit_group;":::"memory");
                asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
              }
            }
            if constexpr(EPI_SPILL){
              if(nn>nb)group_sync(EPI_BAR,64);
            }else{
              if(nn>nb){
                if(f.phase==1)wpa_g1(f,stg,nb,1<<20);
                else wpa_g2(f,stg,nb,1<<20);
              }
            }
            mbar_wait(cb,copy_ph);
            copy_ph^=1u;
            __syncwarp();
            if constexpr(NBC)nb_arrive(RING_BAR+sl,96);
            else if(lane==0)mbar_arrive_n(smem_addr(&bars[NS+sl]),4);
            const float*cpy=reinterpret_cast<const float*>(wbuf);
            if(f.phase==1)wpa_g1(f,cpy,0,nb);
            else wpa_g2(f,cpy,0,nb);
            if constexpr(EPI_SPILL)if(nn>nb){
              if(et==0)asm volatile("cp.async.bulk.wait_group 0;":::"memory");
              for(int t0=nb;t0<nn;t0+=nb){
                const u32 cbytes=(u32)(min(nb,nn-t0)*(SP*4));
                group_sync(EPI_BAR,64);
                if(et==0){
                  mbar_arrive_tx(cb,cbytes);
                  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                      ::"r"(smem_addr(wbuf)),
                      "l"(gscr+(size_t)(t0-nb)*SP),"r"(cbytes),"r"(cb):"memory");
                }
                mbar_sleep(cb,copy_ph);
                copy_ph^=1u;
                const float*ck=cpy-(size_t)t0*SP;
                if(f.phase==1)wpa_g1(f,ck,t0,t0+nb);
                else wpa_g2(f,ck,t0,t0+nb);
              }
            }
          }else{
            epi_stores(f,reinterpret_cast<const float*>(stages+(sl)*STAGE),et,64);
            __syncwarp();
            nb_arrive(RING_BAR+sl,96);
          }
          if(et==0){
            mbar_sleep(smem_addr(&sfree[j]),((q_sig/NSIG)&1)^1);
            sinfo[j]=make_int2(f.phase,f.phase==1?f.tile*16+f.rb*RB/512:f.tile);
          }
        }else if(et==0){
          mbar_sleep(smem_addr(&sfree[j]),((q_sig/NSIG)&1)^1);
          sinfo[j]=make_int2(-1,0);
        }
        __syncwarp();
        if(lane==0)mbar_arrive_n(smem_addr(&epi[j]),4);
        ++q_sig;
        if(sl<0)break;
      }
      return;
    }
    // Warp 8: producer. Claims work items from the global counter head; bulk-copies weights, scales and
    // activations into a free ring stage (bars[NS + s]) and completes its full mbarrier (bars[s]).
    if(warp==8){
      const u64 pol_w=policy_evict_first();
      const u64 pol_x=policy_evict_last();
      const u32 stage0=smem_addr(stages),bars0=smem_addr(bars);
      int it=0;
      int item=0;
      bool gathered=false,routed=false;
      item=blockIdx.x;
      int early=0;
      int lean_last=-1000;
      if constexpr(EARLY){
        if(lane==0)mbar_sleep(smem_addr(rtd),0);
        __syncwarp();
        ntiles=scal[0];
        n1=scal[1];
        total=scal[2];
        tsplit=scal[4];
        psplit=scal[5];
        constexpr int SUE=PRE_STAGES;
        early=item<n1?SUE:0;
        CB=P.ctr+scal[14]*PAR_OFF;
        head=CB;
        cnt1=CB+8;
        cnt2=CB+8192;
      }
      if constexpr(WARM){
        if(item<total&&early==0){
          int ph2,tl2,rb2,ks2,kss2;
          decode_item2(item,ntiles,tsplit,NRB1,NRB2,KS2,KSX,ph2,tl2,rb2,ks2,kss2);
          if(lane==0){
            int4*fi=reinterpret_cast<int4*>(&info[0]);
            fi[0]=make_int4(-2,1,tl2,0);
            fi[1]=make_int4(0,0,1,tiles[tl2].z);
            fi[2]=make_int4(0,0,0,0);
            mbar_arrive(smem_addr(&bars[0]));
          }
          __syncwarp();
          it=1;
        }
      }
      for(;;){
        if(item>=total){
          const int s=it%NS;
          const u32 ph=(it/NS)&1;
          if constexpr(NBC){
            if(it>=NS)nb_sync(RING_BAR+s,it-NS==lean_last?96:288);
          }
          if(lane==0){
            if constexpr(!NBC)mbar_sleep(smem_addr(&bars[NS+s]),ph^1);
            info[s].item=-1;
            mbar_arrive(smem_addr(&bars[s]));
          }
          break;
        }
        int next;
// Lane 0 claims the next work item: next = head++ (atom.inc; the wrap at 2^31 is never reached).
#define CLAIM_NEXT() \
  asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }" \
      : "=r"(next) : "r"(lane),"l"(head) : "memory")
        if constexpr(!CLAIM_AHEAD){
          if constexpr(KW==2)CLAIM_NEXT();
          else asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }":"=r"(next):
              "r"(lane),"l"(head):"memory");
        }
        int phase,tile,rb,ks,kss;
        decode_item2(item,ntiles,tsplit,NRB1,NRB2,KS2,KSX,phase,tile,rb,ks,kss);
        const int nst=phase==1?ST1:(kss==KSX?16/(KW*KSX):16/(KW*KS2));
        int claim_at=CLAIM_AHEAD&&nst>=8?nst-4:0;
        if constexpr(CLAIM_AHEAD){
          if(claim_at<=0){
            CLAIM_NEXT();
            claim_at=1<<20;
          }
        }
        const int4 tl=tiles[tile];
        const int e=tl.x,p0=tl.y,n=tl.z;
        const int nrg_tot=phase==1?512:256;
        constexpr int WCB=32768+16*SRG;
        const unsigned char*wsrc=nullptr;
        if constexpr(!WSC&&!WBLKC)wsrc=(phase==1?P.wc13:P.wc2)+(size_t)e*nrg_tot*WCB;
        const int kc_item=phase==1?0:ks*(kss==KSX?16/KSX:16/KS2);
        const u16*xrow0=nullptr;
        const u16*xrow1=nullptr;
        u32 rmask=0;
        const int pkw=lane>>1;
        const bool pscl=lane&1;
        const int crg=RGS,ckw=KW,crb=rb*RGS;
        const unsigned char*csrc=nullptr;
        typename wpn_cond<LEANC,u32,size_t>::type cstep=0;
        if constexpr(!WSC&&!WBLKC){
          csrc=wsrc+((size_t)(kc_item+pkw)*(nrg_tot/16)+crb/16)*WCB+(pscl?32768+(crb%16)*SRG:(crb%16)*2048);
          cstep=(typename wpn_cond<LEANC,u32,size_t>::type)ckw*(nrg_tot/16)*WCB;
        }
        u32 cdst=pscl?WB+pkw*crg*SRG:pkw*crg*2048;
        u32 cbytes=pscl?crg*SRG:crg*2048;
        u32 k_ready=0;
        const bool x_direct=XREL&&item==(int)blockIdx.x&&phase==1&&!(HASWG&&(n+7)/8>=WGMIN);
        if(x_direct){
          if(lane==0)mbar_sleep(smem_addr(plr),0);
          __syncwarp();
          if(lane<n)xrow0=P.x+(size_t)pair_tok[p0+lane]*4096;
        }
        if constexpr(LEANC)k_ready=phase==1&&gathered&&!x_direct?0xffffffffu:0u;
        int st_first=0;
        if(FSTV&&XREL&&item==(int)blockIdx.x&&phase==1){
          if(x_direct){
            st_first=NS;
            it+=NS;
            csrc+=NS*cstep;
          }
        }
        for(int st=st_first;st<nst;++st,++it){
          if constexpr(CLAIM_AHEAD){
            if(st>=claim_at){
              CLAIM_NEXT();
              claim_at=1<<20;
            }
          }
          u32 after_lean=0;
          if constexpr(NBC&&LEANC){
            static_assert(!LEANC||(ST1>=NS&&16/(KW*KSX)>=NS&&16/(KW*KS2)>=NS),"LEAN: items of >= NS stages");
            after_lean=it-NS==lean_last;
            if(st==nst-1)lean_last=it;
          }
          if(it<early){
            if constexpr(GATHER){
              if(!gathered){
                if(lane==0){
                  while(ld_acquire(CB+3)<(int)gridDim.x){}
                  asm volatile("fence.proxy.async.global;":::"memory");
                }
                __syncwarp();
                gathered=true;
              }
              const int se=it%NS;
              const u32 fulle=bars0+se*8,sbe=stage0+se*STAGE;
              const unsigned char*xre=reinterpret_cast<const unsigned char*>(P.xs)+(size_t)tile*(16/KW)*T*XP;
              if(HASWG&&(n+7)/8>=WGMIN){
                if(lane<4)bulk_g2s(sbe+WB+SB+lane*T*128,xre+((size_t)(st*KW*4+lane)*T)*128,((n+7)&~7)*128,fulle,pol_x);
              }else if(lane==0){
                bulk_g2s(sbe+WB+SB,xre+(size_t)st*T*XP,n*XP,fulle,pol_x);
              }
            }
            csrc+=cstep;
            continue;
          }
          const int s=it%NS;
          const u32 ph=(it/NS)&1;
          unsigned char*sbase=stages+s*STAGE;
          const u32 full=bars0+s*8;
          const int kc0=kc_item+st*KW;
          if constexpr(LEANC){
            const u32 lrest3=((1u<<(nst-st))-1u)<<kc0;
            if((k_ready&lrest3)==lrest3){
              const bool wgl=HASWG&&(n+7)/8>=WGMIN;
              const int nrx=phase==1?32:16;
              const unsigned char*wq=(phase==1?P.wc13:P.wc2)+((size_t)(e*16+kc0)*nrx+rb)*(WB+SB);
              const u32 wqs=KW*nrx*(WB+SB);
              const unsigned char*xbq=reinterpret_cast<const unsigned char*>(phase==2?P.inter:
                  P.xs)+(size_t)tile*(16/KW)*T*XP;
              const unsigned char*xq=wgl?xbq+((size_t)(kc0*4)*T)*128:xbq+(size_t)(kc0/KW)*T*XP;
              const u32 xqs=wgl?KW*4*T*128:T*XP;
              const u32 xqb=wgl?((n+7)&~7)*128:n*XP;
              const u32 stage_tx=WB+SB+(wgl?4*xqb:xqb);
              int sl=s,stl=st;
              u32 fl=full;
              u32 ph3=ph;
              for(;;){
                const int lean_end=CLAIM_AHEAD&&claim_at<nst-1?claim_at:nst-1;
                if((NT>=8)&&stl>=NS&&stl<lean_end){
                  for(;;){
                    asm volatile("bar.sync %0, 288;"::"r"(RING_BAR+sl):"memory");
                    if(elect_one()){
                      mbar_arrive_tx(fl,stage_tx);
                      const u32 sd=stage0+sl*STAGE;
                      bulk_g2s(sd,wq,WB+SB,fl,pol_w);
                      if(wgl){
#pragma unroll
                        for(int c=0;c<4;++c)bulk_g2s(sd+WB+SB+c*T*128,xq+c*T*128,xqb,fl,pol_x);
                      }else{
                        bulk_g2s(sd+WB+SB,xq,xqb,fl,pol_x);
                      }
                    }
                    __syncwarp();
                    wq+=wqs;
                    xq+=xqs;
                    ++it;
                    ++stl;
                    if(++sl==NS)sl=0;
                    fl=bars0+sl*8;
                    if(stl==lean_end)break;
                  }
                  after_lean=0;
                  lean_last=it;
                }
                if constexpr(CLAIM_AHEAD){
                  if(stl>=claim_at){
                    CLAIM_NEXT();
                    claim_at=1<<20;
                  }
                }
                if(it>=NS)nb_sync(RING_BAR+sl,after_lean?96:288);
                if(elect_one()){
                  if(stl==0||stl==nst-1){
                    int4*fi=reinterpret_cast<int4*>(&info[sl]);
                    fi[0]=make_int4(item,phase,tile,rb);
                    fi[1]=make_int4(ks,stl,stl==nst-1,n);
                    fi[2]=make_int4(p0,e,0,0);
                  }
                  mbar_arrive_tx(fl,stage_tx);
                  const u32 sd=stage0+sl*STAGE;
                  bulk_g2s(sd,wq,WB+SB,fl,pol_w);
                  if(wgl){
#pragma unroll
                    for(int c=0;c<4;++c)bulk_g2s(sd+WB+SB+c*T*128,xq+c*T*128,xqb,fl,pol_x);
                  }else{
                    bulk_g2s(sd+WB+SB,xq,xqb,fl,pol_x);
                  }
                }
                __syncwarp();
                wq+=wqs;
                xq+=xqs;
                ++it;
                if(++stl==nst)break;
                if(++sl==NS){
                  sl=0;
                  ph3^=1;
                }
                fl=bars0+sl*8;
                after_lean=it-NS==lean_last;
                if(stl==nst-1)lean_last=it;
              }
              st=nst-1;
              --it;
              continue;
            }
          }
          if constexpr(NBC){
            if(it>=NS)nb_sync(RING_BAR+s,after_lean?96:288);
          }
          if(lane==0){
            if constexpr(!NBC)mbar_sleep(smem_addr(&bars[NS+s]),ph^1);
            if(RT_WREL&&it==0)mbar_sleep(smem_addr(eis),0);
            {
              int4*fi=reinterpret_cast<int4*>(&info[s]);
              fi[0]=make_int4(item,phase,tile,rb);
              fi[1]=make_int4(ks,st,st==nst-1,n);
              fi[2]=make_int4(p0,e,0,0);
            }
            const bool wgt=HASWG&&(n+7)/8>=WGMIN;
            mbar_arrive_tx(full,WB+SB+(wgt?4*((n+7)&~7)*128:(phase==2||(GATHER&&!x_direct)?n*XP:n*KST*2)));
          }
          __syncwarp();
          if constexpr(WSC){
            static_assert(!WSC||(WB==32768&&(SB==4096||SB==3072)&&RGS==16),
                "combined stage blocks: 16 row groups, one k chunk");
            if(lane==0)bulk_g2s(stage0+s*STAGE,(phase==1?P.wc13+((size_t)(e*16+kc0)*32+rb)*(WB+SB):
                P.wc2+((size_t)(e*16+kc0)*16+rb)*(WB+SB)),WB+SB,full,pol_w);
          }else{
            if constexpr(WBLKC){
              if(lane<4)wc_half(stage0+s*STAGE,phase==1?P.wc13:P.wc2,(phase==1?NRB1:NRB2)/2,e,kc0,rb,lane,WB,SB,full,
                  pol_w);
            }else if(lane<ckw*2)bulk_g2s(stage0+s*STAGE+cdst,csrc,cbytes,full,pol_w);
            csrc+=cstep;
          }
          if(phase==2){
            u32 need=((1u<<KW)-1u)<<kc0;
            if((rmask&need)!=need){
              const bool ok=lane<16&&ld_acquire(&cnt1[tile*16+lane])>=KC_ITEMS;
              rmask=__ballot_sync(0xffffffffu,ok);
              if constexpr(LEANC)k_ready=rmask;
              if(lane==0)asm volatile("fence.proxy.async.global;":::"memory");
            }
            if(lane==0&&(rmask&need)!=need){
              for(int kw=0;kw<KW;++kw)while(ld_acquire(&cnt1[tile*16+kc0+kw])<KC_ITEMS){}
              asm volatile("fence.proxy.async.global;":::"memory");
            }
            __syncwarp();
          }
          if(x_direct){
            if(xrow0)bulk_g2s(smem_addr(sbase+WB+SB+lane*XP),xrow0+kc0*256,KST*2,full,pol_x);
          }else if(phase==2||GATHER){
            if(phase==1&&!gathered){
              if(lane==0){
                while(ld_acquire(CB+3)<(int)gridDim.x){}
                asm volatile("fence.proxy.async.global;":::"memory");
              }
              __syncwarp();
              gathered=true;
              if constexpr(LEANC)k_ready=0xffffffffu;
            }
            const unsigned char*xreg=reinterpret_cast<const unsigned char*>(phase==2?P.inter:
                P.xs)+(size_t)tile*(16/KW)*T*XP;
            if(HASWG&&(n+7)/8>=WGMIN){
              if(lane<4)bulk_g2s(smem_addr(sbase+WB+SB+lane*T*128),xreg+((size_t)(kc0*4+lane)*T)*128,((n+7)&~7)*128,
                  full,pol_x);
            }else if(lane==0){
              bulk_g2s(smem_addr(sbase+WB+SB),xreg+(size_t)(kc0/KW)*T*XP,n*XP,full,pol_x);
            }
          }else{
            if(st==0||(early>0&&it==early)){
              if(!routed){
                if(lane==0)mbar_sleep(smem_addr(rdy),0);
                __syncwarp();
                routed=true;
              }
              if(lane<n)xrow0=P.x+(size_t)pair_tok[p0+lane]*4096;
              if(lane+32<n)xrow1=P.x+(size_t)pair_tok[p0+lane+32]*4096;
            }
            if(xrow0)bulk_g2s(smem_addr(sbase+WB+SB+lane*XP),xrow0+kc0*256,KST*2,full,pol_x);
            if(xrow1)bulk_g2s(smem_addr(sbase+WB+SB+(lane+32)*XP),xrow1+kc0*256,KST*2,full,pol_x);
          }
        }
        if constexpr(CLAIM_AHEAD){
          if(claim_at<(1<<20))CLAIM_NEXT();
        }
        item=(int)gridDim.x+__shfl_sync(0xffffffffu,next,0);
      }
      return;
    }
    // Warp 9: flips the counter parity for the next call; turns epilogue completions into per-tile counters.
    if(warp==9){
      if constexpr(EARLY){
        if(lane==0)mbar_sleep(smem_addr(rtd),0);
        __syncwarp();
        CB=P.ctr+scal[14]*PAR_OFF;
        cnt1=CB+8;
        cnt2=CB+8192;
      }
      if constexpr(XREL){
        if(lane==0){
          mbar_sleep(smem_addr(rdy),0);
          red_release_add(CB+3,1);
          if(RT_WREL)mbar_arrive(smem_addr(eis));
        }
      }
      if constexpr(PAR_LATE){
        if(lane==0){
          if(atomicAdd(CB+6,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD,1-scal[14]);
        }
        if(lane==1){
          if(atomicAdd(CB+7,1)==(int)gridDim.x-1)atomicExch(P.ctr+PAR_WORD+1,1-scal[11]);
        }
      }
      if(lane==0){
        for(int q=0;;++q){
          const int j=q%NSIG;
          mbar_sleep_h<200>(smem_addr(&epi[j]),(q/NSIG)&1);
          const int2 si=sinfo[j];
          mbar_arrive(smem_addr(&sfree[j]));
          if(si.x<0)break;
          red_release_add(si.x==1?&cnt1[si.y]:&cnt2[si.y],1);
        }
      }
      return;
    }
    return;
  }
  // Warps 0-7: two compute warpgroups. Per ring stage: wait full, dequantise, MMA (mma.sync or wgmma), release.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;":::"memory");
  if constexpr(EARLY)mbar_wait(smem_addr(eis),0);
  // Warp (kw, rw): k slice kw, rows 32 rw .. 32 rw + 31 of the item; MOE_*OFF: this lane's operands in a slot.
  const int kw=warp%KW,rw=warp/KW;
  int q_epi=0;
  auto post_signal=[&](int phase,int tile,int rb){
    if(warp==0&&lane==0){}
  };
  const int g=lane>>2,tig=lane&3;
#define MOE_WOFF ((kw * RGS + rw * 2) * 2048 + lane * 16)
#define MOE_SOFF (WB +(kw * RGS + rw * 2) * SRG + lane *(S6 ? 12 : 8))
#define MOE_XOFF (WB + SB + g * XP + kw * 512 + tig * 32)
  float acc[2][NT][4],acc2[2][NT][4];
#pragma unroll
  for(int a=0;a<2;++a)
#pragma unroll
  for(int b=0;b<NT;++b)
#pragma unroll
  for(int c=0;c<4;++c){
    acc[a][b][c]=0.f;
    acc2[a][b][c]=0.f;
  }
  if constexpr(SSQ&&NT==1){
    float4*nw1s4=reinterpret_cast<float4*>(stages+NS*STAGE);
    for(int i=tid;i<1024;i+=256)nw1s4[i]=reinterpret_cast<const float4*>(P.nw1)[i];
  }
  int it=0;
  if constexpr(ILK){
    static_assert(!ILK||(KW==1&&NT==8&&AEPI&&HASWG&&WGMIN==3&&EPI_BUF>0&&ITE),
        "IL: the (8,8,1) MW 4 / 8 kernels");
    int s=0,qm=0;
    u32 ph=0;
    StageInfo f;
    mbar_wait(smem_addr(&bars[0]),0);
    f=info[0];
    int nst=(WARM&&f.item==-2)?1:(f.phase==1?ST1:(f.tile>=tsplit?16/(KW*KSX):16/(KW*KS2)));
#define IL_STAGES(K) \
  DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr; \
  if constexpr((K)<100)ds_czero(ds_cr); \
  for(int st=0;st<nst;++st){ \
    if(st>0){ \
      nb_arrive(RING_BAR+s,288); \
      if(++s==NS){ \
        s=0; \
        ph^=1; \
      } \
      mbar_wait(smem_addr(&bars[s]),ph); \
    } \
    const unsigned char*sbase=stages+s*STAGE; \
    const unsigned char*wbase=sbase+MOE_WOFF; \
    const unsigned char*sclb=sbase+MOE_SOFF; \
    if constexpr((K)>=100)stage_compute_wg<NT,(K)-100,S6>(acc,wbase,sclb,smem_addr(sbase+WB+SB),T); \
    else stage_ds<ds_mode(RW,KW,NT,(K),MW)==2,NT,(K)>(acc,acc2,wbase,sclb,sbase+MOE_XOFF,XP,ds_cr); \
    __syncwarp(); \
  } \
  if constexpr((K)<100)ds_flush<ds_mode(RW,KW,NT,(K),MW)==2,NT,(K)>(acc,acc2,ds_cr);
#define IL_ZERO(KN) \
  _Pragma("unroll") \
  for(int a=0;a<2;++a) \
  _Pragma("unroll") \
  for(int b=0;b<NT;++b) \
  _Pragma("unroll") \
  for(int c=0;c<4;++c)acc[a][b][c]=0.f;
#define IL_END(KN) \
  { \
    constexpr int SP=RB+4; \
    float*stg=reinterpret_cast<float*>(stages+s*STAGE+((KN)<=2?ITXOFF:0)); \
    if constexpr((KN)>2)consumer_sync(); \
    _Pragma("unroll") \
    for(int b=0;b<(KN);++b) \
    _Pragma("unroll") \
    for(int a=0;a<2;++a) \
    _Pragma("unroll") \
    for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c]; \
    asm volatile("fence.proxy.async.shared::cta;":::"memory"); \
    __syncwarp(); \
    if(warp==0&&lane==0)aq_slot[qm]=s; \
    if(lane==0)mbar_arrive(smem_addr(&aq_full[qm])); \
    if(++qm==NS)qm=0; \
  }
#define IL_NST()(f.phase == 1 ? ST1 :(f.tile >= tsplit ? 16 /(KW * KSX) : 16 /(KW * KS2)))
#define IL_SAME(KN)(f.item >= 0 &&((f.n + 7) >> 3) ==(KN))
#define IL_NEXT() \
  if(++s==NS){ \
    s=0; \
    ph^=1; \
  } \
  mbar_wait(smem_addr(&bars[s]),ph); \
  f=info[s];
#define IL_PATH(K) \
  { \
    constexpr int KN=(K)>=100?(K)-100:(K); \
    bool wm=warm; \
    for(;;){ \
      IL_STAGES(K) \
      if(wm){ \
        _Pragma("unroll") \
        for(int a=0;a<2;++a) \
        _Pragma("unroll") \
        for(int b=0;b<NT;++b) \
        _Pragma("unroll") \
        for(int c=0;c<4;++c){ \
          acc[a][b][c]=0.f; \
          acc2[a][b][c]=0.f; \
        } \
        __syncwarp(); \
        IL_NEXT() \
      }else{ \
        int sn=s+1; \
        u32 phn=ph; \
        if(sn==NS){ \
          sn=0; \
          phn^=1; \
        } \
        StageInfo fn; \
        const bool rd=mbar_test(smem_addr(&bars[sn]),phn); \
        if(rd)fn=info[sn]; \
        IL_END(KN) \
        IL_ZERO(KN) \
        if(!rd){ \
          mbar_wait(smem_addr(&bars[sn]),phn); \
          fn=info[sn]; \
        } \
        s=sn; \
        ph=phn; \
        f=fn; \
      } \
      wm=false; \
      nst=IL_NST(); \
      if(!IL_SAME(KN))break; \
    } \
  }
    for(;;){
      const bool warm=WARM&&f.item==-2;
      if(f.item<0&&!warm){
        __syncwarp();
        if(warp==0&&lane==0)aq_slot[qm]=-1;
        if(lane==0)mbar_arrive(smem_addr(&aq_full[qm]));
        break;
      }
      if(warm)nb_arrive(RING_BAR+s,288);
      const int ntl=(f.n+7)>>3;
      if(ntl>=WGMIN){
        switch(ntl){
          case 3:
          IL_PATH(103)break;
          case 4:
          IL_PATH(104)break;
          case 5:
          IL_PATH(105)break;
          case 6:
          IL_PATH(106)break;
          case 7:
          IL_PATH(107)break;
          default:
          IL_PATH(108)break;
        }
      }else{
        switch(ntl){
          case 1:
          IL_PATH(1)break;
          default:
          IL_PATH(2)break;
        }
      }
    }
#undef IL_STAGES
#undef IL_ZERO
#undef IL_END
#undef IL_NST
#undef IL_SAME
#undef IL_NEXT
#undef IL_PATH
  }else for(;;){
    int s,ntl;
    u32 ph;
    StageInfo f;
    s=it%NS;
    ph=(it/NS)&1;
    mbar_wait(smem_addr(&bars[s]),ph);
    f=info[s];
    const bool warm=WARM&&f.item==-2;
    if(f.item<0&&!warm){
      if constexpr(SEPIC){
        const int b=q_epi%SEPN;
        unsigned char*sb=(NT==1?stages+NS*STAGE+16384:stages-16384)+b*SEPB;
        mbar_wait(smem_addr(&aq_full[2+b]),((q_epi/SEPN)&1)^1);
        if(warp==0&&lane==0)(reinterpret_cast<StageInfo*>(sb+SEPR))->item=-1;
        __syncwarp();
        if(lane==0)mbar_arrive(smem_addr(&aq_full[b]));
      }else{
        __syncwarp();
        if(warp==0&&lane==0)aq_slot[q_epi%NS]=-1;
        if(lane==0)mbar_arrive(smem_addr(&aq_full[q_epi%NS]));
      }
      break;
    }
    if constexpr(NBC){
      if(warm)nb_arrive(RING_BAR+s,288);
    }
    ntl=(f.n+7)>>3;
    const int nst=warm?1:(f.phase==1?ST1:(f.tile>=tsplit?16/(KW*KSX):16/(KW*KS2)));
#define MOE_DSKV(K)((K) < 100 && ds_mode(RW,KW,NT,(K),MW) != 0 && S6)
#define MOE_RUN_ITEM(K) \
  if constexpr(NT==1){ \
    MOE_RUN_ITEM_BOT(K) \
  }else{ \
    MOE_RUN_ITEM_TOP(K) \
  }
#define MOE_RUN_ITEM_BOT(K) \
  DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr; \
  static_assert(!MOE_DSKV(K),"stage_ds: not on the NT 1 path"); \
  for(int st=0;;){ \
    const unsigned char*sbase=stages+s*STAGE; \
    const unsigned char*wbase=sbase+MOE_WOFF; \
    const unsigned char*sclb=sbase+MOE_SOFF; \
    stage_compute<NT,(K),S6>(acc,wbase,sclb,(sbase)+MOE_XOFF,XP); \
    __syncwarp(); \
    if(++st==nst)break; \
    if(lane==0)mbar_arrive(smem_addr(&bars[NS+s])); \
    if(++s==NS){ \
      s=0; \
      ph^=1; \
    } \
    mbar_wait(smem_addr(&bars[s]),ph); \
  }
#define MOE_RUN_ITEM_TOP(K) \
  DsCarry<((K)>=1&&(K)<=4)?(K):1>ds_cr; \
  if constexpr(MOE_DSKV(K))ds_czero(ds_cr); \
  for(int st=0;st<nst;++st){ \
    if(st>0){ \
      if constexpr(NBC)nb_arrive(RING_BAR+s,288); \
      else if(lane==0)mbar_arrive(smem_addr(&bars[NS+s])); \
      if(++s==NS){ \
        s=0; \
        ph^=1; \
      } \
      mbar_wait(smem_addr(&bars[s]),ph); \
    } \
    const unsigned char*sbase=stages+s*STAGE; \
    const unsigned char*wbase=sbase+MOE_WOFF; \
    const unsigned char*sclb=sbase+MOE_SOFF; \
    if constexpr((K)>=100){ \
      stage_compute_wg<NT,(K)-100,S6>(acc,wbase,sclb,smem_addr((sbase)+WB+SB),T); \
    }else if constexpr(MOE_DSKV(K)){ \
      stage_ds<ds_mode(RW,KW,NT,(K),MW)==2,NT,(K)>(acc,acc2,wbase,sclb,sbase+MOE_XOFF,XP,ds_cr); \
    }else{ \
      stage_compute<NT,(K),S6>(acc,wbase,sclb,(sbase)+MOE_XOFF,XP); \
    } \
    __syncwarp(); \
  } \
  if constexpr(MOE_DSKV(K))ds_flush<ds_mode(RW,KW,NT,(K),MW)==2,NT,((K)>=1&&(K)<=4)?(K):1>(acc,acc2,ds_cr);
    if(HASWG&&ntl>=WGMIN){
      switch(ntl){
        case 2:{}
        break;
        case 3:{
          MOE_RUN_ITEM(103)
        }
        break;
        case 4:{
          MOE_RUN_ITEM(104)
        }
        break;
        case 5:
        if constexpr(NT>=5){
          MOE_RUN_ITEM(105)
        }
        break;
        case 6:
        if constexpr(NT>=6){
          MOE_RUN_ITEM(106)
        }
        break;
        case 7:
        if constexpr(NT>=7){
          MOE_RUN_ITEM(107)
        }
        break;
        default:
        if constexpr(NT>=8){
          MOE_RUN_ITEM(108)
        }
        break;
      }
    }else{
#define MOE_DEAD_ABOVE(K) \
  if constexpr((K)<NT){ \
    _Pragma("unroll") \
    for(int a=0;a<2;++a) \
    _Pragma("unroll") \
    for(int b=(K);b<NT;++b) \
    _Pragma("unroll") \
    for(int c=0;c<4;++c){ \
      acc[a][b][c]=0.f; \
      acc2[a][b][c]=0.f; \
    } \
  }
      switch(ntl){
        case 1:
        MOE_RUN_ITEM(1)
        MOE_DEAD_ABOVE(1)
        break;
        case 2:
        if constexpr(NT>=2){
          MOE_RUN_ITEM(2)
          MOE_DEAD_ABOVE(2)
        }
        break;
      }
#undef MOE_DEAD_ABOVE
    }
#undef MOE_RUN_ITEM
#undef MOE_RUN_ITEM_BOT
#undef MOE_RUN_ITEM_TOP
#undef MOE_DSKV
    // Stage the FP32 accumulators for warps 10-11 (SEPIC: an epilogue buffer, else the ring slot).
    it+=nst;
    if constexpr(S6&&!ITE){
#pragma unroll
      for(int a=0;a<2;++a)
#pragma unroll
      for(int b=0;b<NT;++b)
#pragma unroll
      for(int c=0;c<4;++c)acc[a][b][c]*=64.f;
    }
    if(warm){
#pragma unroll
      for(int a=0;a<2;++a)
#pragma unroll
      for(int b=0;b<NT;++b)
#pragma unroll
      for(int c=0;c<4;++c){
        acc[a][b][c]=0.f;
        acc2[a][b][c]=0.f;
      }
      __syncwarp();
      continue;
    }
    if constexpr(SEPIC){
      const int b=q_epi%SEPN;
      unsigned char*sb=(NT==1?stages+NS*STAGE+16384:stages-16384)+b*SEPB;
      if constexpr(W0_EARLY){
        const u32 wb=smem_addr(&aq_full[2+b]);
        const u32 wp=((q_epi/SEPN)&1)^1;
        bool fr=mbar_try(wb,wp);
        __syncwarp();
        if(lane==0)mbar_arrive(smem_addr(&bars[NS+s]));
        if(!fr)mbar_wait(wb,wp);
      }else{
        __syncwarp();
        if(lane==0)mbar_arrive(smem_addr(&bars[NS+s]));
        mbar_wait(smem_addr(&aq_full[2+b]),((q_epi/SEPN)&1)^1);
      }
      {
        float*stg=reinterpret_cast<float*>(sb);
#pragma unroll
        for(int a=0;a<2;++a)
#pragma unroll
        for(int b2=0;b2<NT;++b2)if(b2==0||b2<ntl)
#pragma unroll
        for(int c=0;c<4;++c)stg[(kw*T+b2*8+2*tig+(c&1))*SEPSP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b2][c];
      }
      if(warp==0&&lane==0){
        if constexpr(W0_EARLY){
          const u32 ra=(u32)__cvta_generic_to_shared(sb+SEPR);
          const int4*fp=reinterpret_cast<const int4*>(&f);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"::"r"(ra),"r"(fp[0].x),"r"(fp[0].y),"r"(fp[0].z),
              "r"(fp[0].w):"memory");
          asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};"::"r"(ra),"r"(fp[1].x),"r"(fp[1].y),"r"(fp[1].z),
              "r"(fp[1].w):"memory");
          asm volatile("st.shared.v4.b32 [%0 + 32], {%1, %2, %3, %4};"::"r"(ra),"r"(fp[2].x),"r"(fp[2].y),"r"(fp[2].z),
              "r"(fp[2].w):"memory");
        }else*reinterpret_cast<StageInfo*>(sb+SEPR)=f;
      }
      __syncwarp();
      if(lane==0)mbar_arrive(smem_addr(&aq_full[b]));
      ++q_epi;
#pragma unroll
      for(int a=0;a<2;++a)
#pragma unroll
      for(int b2=0;b2<NT;++b2)
#pragma unroll
      for(int c=0;c<4;++c)acc[a][b2][c]=0.f;
      continue;
    }
    {
      constexpr int SP=RB+4;
      static_assert(KW*T*SP*4<=STAGE,"epilogue staging must fit in one stage slot");
      const bool itxs=ITX&&ntl<=2;
      const bool it2xs=IT2X&&ntl==1;
      float*stg=reinterpret_cast<float*>(stages+((s))*STAGE+(itxs?ITXOFF:0)+(it2xs?IT2XOFF:0));
      if(!(itxs||it2xs))consumer_sync();
      if constexpr(ITX||IT2X){
        constexpr int XG=ITX?2:1;
#pragma unroll
        for(int b=0;b<XG;++b)if(b<ntl)
#pragma unroll
        for(int a=0;a<2;++a)
#pragma unroll
        for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];
        if(!(itxs||it2xs)){
#pragma unroll
          for(int b=XG;b<NT;++b)if(b<ntl)
#pragma unroll
          for(int a=0;a<2;++a)
#pragma unroll
          for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];
        }
      }else
#pragma unroll
      for(int a=0;a<2;++a)
#pragma unroll
      for(int b=0;b<NT;++b)if(NT==1||b<ntl)
#pragma unroll
      for(int c=0;c<4;++c)stg[(kw*T+b*8+2*tig+(c&1))*SP+16*(2*rw+a)+g+8*(c>>1)]=acc[a][b][c];
      if constexpr(EPI_BUF>0)asm volatile("fence.proxy.async.shared::cta;":::"memory");
      __syncwarp();
      if(warp==0&&lane==0)aq_slot[q_epi%NS]=s;
      if(lane==0)mbar_arrive(smem_addr(&aq_full[q_epi%NS]));
      ++q_epi;
    }
#pragma unroll
    for(int a=0;a<2;++a)
#pragma unroll
    for(int b=0;b<NT;++b)
#pragma unroll
    for(int c=0;c<4;++c)acc[a][b][c]=0.f;
  }
  {
    float*rbuf=reinterpret_cast<float*>(stages+(AEPI?((NS-1)*STAGE)+(KW*T*(RB+4)*4+127)/128*128:0));
    static_assert(!AEPI||(KW*T*(RB+4)*4+127)/128*128+256<=STAGE,"combine scratch past the staging bytes");
    constexpr bool DYN=!SSQ;
    auto claim=[&](int*ctr_word,int static_first,int static_step,int&prev)->int{
      if constexpr(!DYN){
        prev=prev<0?static_first:prev+static_step;
        return prev;
      }
      if(tid==0)scal[8]=atomicAdd(ctr_word,1);
      consumer_sync();
      const int v=scal[8];
      consumer_sync();
      return v;
    };
    int tprev=-1;
    float4 w4s[4];
#pragma unroll
    for(int k=0;k<4;++k)w4s[k]=*reinterpret_cast<const float4*>(P.nw1+(tid+256*k)*4);
    int*cbl=CB;
    int*const cnt2l=cbl+8192;
    // Finalize: per token (claim(): atomic counter, or striding when !DYN), wait for its down tiles (cnt2), normalise
    // each expert row (nw1), sum weighted by topk_w.
    int ci=SSQ?blockIdx.x:claim(cbl+4,blockIdx.x,gridDim.x,tprev);
    for(int epar=0;ci<M;epar^=1){
      const int t=ci;
      if constexpr(SSQ){
        ci+=(int)gridDim.x;
        continue;
      }
      int np,pl=0,tile_q=-1;
      float wq=0.f;
      [[maybe_unused]]float gsq=0.f;
      {
        const int e=lane<8?(int)lid[t*8+lane]:-1;
        const u32 vm=__ballot_sync(0xffffffffu,e>=0);
        np=__popc(vm);
        int pv=0,tv=-1;
        float wv=0.f;
        gsq=__shfl_sync(0xffffffffu,e>=0?gsm[32+e]:0.f,lane<np?(int)__fns(vm,0,lane+1):0);
        if(e>=0){
          const u32 word=bm[e*MW+(t>>5)];
          const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
          pv=off[e]+pr;
          wv=P.topk_w[t*8+lane];
          tv=ftile[e]+pr/T;
        }
        const int src=lane<np?(int)__fns(vm,0,lane+1):0;
        pl=__shfl_sync(0xffffffffu,pv,src);
        wq=__shfl_sync(0xffffffffu,wv,src);
        tile_q=__shfl_sync(0xffffffffu,tv,src);
        if(lane>=np)tile_q=-1;
      }
      if(!END_RO&&warp==0&&tile_q>=0){
        const int want=NRB2*(tile_q>=tsplit?KSX:KS2);
        while(ld_relaxed(&cnt2l[tile_q])<want){}
        (void)ld_acquire(&cnt2l[tile_q]);
      }
      if constexpr(!END_RO)consumer_sync();
      int next_tok=M;
      if(!SSQ&&DYN&&!END_RO&&tid==0)next_tok=atomicAdd(cbl+4,1);
      float accv[16];
#pragma unroll
      for(int k=0;k<16;++k)accv[k]=0.f;
// FIN_LOAD_ROW: expert row p of the token (live: it exists) into v[gq]: the down output (bf16 yh, or the split-k FP32
// ypart sums scaled by the gs of lane src) times nw1 (W, at column n); its sum of squares into ss[gq].
#define FIN_LOAD_ROW(p,live,src,W)\
  ss[gq]=0.f;\
  const int kp=p>=psplit?KSX:KS2;\
  _Pragma("unroll")\
  for(int k=0;k<4;++k){\
    const int n=(tid+256*k)*4;\
    float4 y=make_float4(0.f,0.f,0.f,0.f);\
    if(live&&kp==1)y=ld_bf4(P.yh+(size_t)p*4096+n);\
    _Pragma("unroll")\
    for(int k2=0;k2<KSMC;++k2)if(live&&kp>1&&k2<kp){\
      const float4 u=__ldcg(reinterpret_cast<const float4*>(P.ypart+((size_t)k2*P.pmax+p)*4096+n));\
      y.x+=u.x;\
      y.y+=u.y;\
      y.z+=u.z;\
      y.w+=u.w;\
    }\
    if(live&&kp>1)y=sr_scale4<NT>(y,__shfl_sync(0xffffffffu,gsq,src));\
    const float4 w=W;\
    v[gq][4*k+0]=y.x*w.x;\
    v[gq][4*k+1]=y.y*w.y;\
    v[gq][4*k+2]=y.z*w.z;\
    v[gq][4*k+3]=y.w*w.w;\
    ss[gq]+=v[gq][4*k]*v[gq][4*k]+v[gq][4*k+1]*v[gq][4*k+1]+v[gq][4*k+2]*v[gq][4*k+2]+v[gq][4*k+3]*v[gq][4*k+3];\
  }
// FIN_ADD_ROWS: the two rows' sums of squares reduced over the CTA (rbuf); each live row normalised and added to accv
// with the top-k weight of lane src (live, src: expressions of the row index gq).
#define FIN_ADD_ROWS(live,src)\
  _Pragma("unroll")\
  for(int s2=16;s2>0;s2>>=1)\
  _Pragma("unroll")\
  for(int gq=0;gq<2;++gq)ss[gq]+=__shfl_xor_sync(0xffffffffu,ss[gq],s2);\
  if(lane==0)\
  _Pragma("unroll")\
  for(int gq=0;gq<2;++gq)rbuf[(rnd&1)*32+gq*8+warp]=ss[gq];\
  consumer_sync();\
  _Pragma("unroll")\
  for(int gq=0;gq<2;++gq){\
    if(live){\
      float tot=0.f;\
      _Pragma("unroll")\
      for(int w=0;w<8;++w)tot+=rbuf[(rnd&1)*32+gq*8+w];\
      const float gw=__shfl_sync(0xffffffffu,wq,src);\
      float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*gw;\
      _Pragma("unroll")\
      for(int k=0;k<16;++k)accv[k]+=r*v[gq][k];\
    }\
  }
      if constexpr(END_RO){
        static_assert(!END_RO||(KW==1&&KS2==1),"MOE_END_RO: one-k-warp full-k configs");
        u32 left=(1u<<np)-1u;
        int rnd=0;
        if(np==0&&tid==0)next_tok=atomicAdd(cbl+4,1);
        int lnr=lane;
        for(;;){
          if(warp==0){
            const bool mine=((left>>lnr)&1u)!=0u;
            const int want=NRB2*(tile_q>=tsplit?KSX:KS2);
            const int*pa= &cnt2l[tile_q];
            u32 rm;
            do{
              rm=__ballot_sync(0xffffffffu,mine&&ld_relaxed(pa)>=want);
            }while(rm==0u&&left!=0u);
            if((rm>>lnr)&1u)(void)ld_acquire(pa);
            if(lane==0)scal[15]=(int)rm;
          }
          consumer_sync();
          u32 rmask=(u32)scal[15];
          left&=~rmask;
          if(left==0u&&rmask!=0u&&tid==0)next_tok=atomicAdd(cbl+4,1);
          u32 mq=rmask;
          while(mq!=0u){
            int qv[2];
            qv[0]=__ffs(mq)-1;
            mq&=mq-1u;
            qv[1]=mq!=0u?__ffs(mq)-1:-1;
            if(mq!=0u)mq&=mq-1u;
            float v[2][16];
            float ss[2];
#pragma unroll
            for(int gq=0;gq<2;++gq){
              const bool live=qv[gq]>=0;
              const int p=__shfl_sync(0xffffffffu,pl,live?qv[gq]:0);
              FIN_LOAD_ROW(p,live,live?qv[gq]:0,*reinterpret_cast<const float4*>(P.nw1+n));
            }
            FIN_ADD_ROWS(qv[gq]>=0,qv[gq]);
            ++rnd;
          }
          if(left==0u)break;
        }
      }else{
        constexpr int CG=2;
        int rnd=0;
        for(int q0=0;q0<np;q0+=CG,++rnd){
          float v[CG][16];
          float ss[CG];
#pragma unroll
          for(int gq=0;gq<CG;++gq){
            const int p=__shfl_sync(0xffffffffu,pl,(q0+gq)&31);
            const bool live=q0+gq<np;
            FIN_LOAD_ROW(p,live,(q0+gq)&31,w4s[k]);
          }
          FIN_ADD_ROWS(q0+gq<np,(q0+gq)&31);
        }
      }
#pragma unroll
      for(int k=0;k<4;++k){
        const int n=(tid+256*k)*4;
        const u32 lo=(u32)f2bf(accv[4*k])|((u32)f2bf(accv[4*k+1])<<16);
        const u32 hi=(u32)f2bf(accv[4*k+2])|((u32)f2bf(accv[4*k+3])<<16);
        MOE_OUT_ST(t,n,lo,hi);
      }
      if(tid==0)scal[12+epar]=next_tok;
      consumer_sync();
      ci=scal[12+epar];
    }
    if constexpr(SSQ){
      // SSQ: per (token, 1024 columns); split-k rows are summed from ypart and normalised here.
      int uprev=-1;
      for(int u=claim(CB+5,blockIdx.x,gridDim.x,uprev);u<M*4;u=claim(CB+5,blockIdx.x,gridDim.x,uprev)){
        const int t=u>>2,c=u&3;
        int pp[8];
        float ww[8];
        int tl_l=-1;
#pragma unroll
        for(int sl=0;sl<8;++sl){
          const int e=lid[t*8+sl];
          pp[sl]=-1;
          ww[sl]=0.f;
          if(e>=0){
            const u32 word=bm[e*MW+(t>>5)];
            const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
            const int tls=ftile[e]+pr/T;
            if(tls<tsplit){
              pp[sl]=off[e]+pr;
              ww[sl]=P.topk_w[t*8+sl];
            }
            if(lane==sl)tl_l=tls;
          }
        }
        int ns=0,spl_p=0;
        float spl_w=0.f,spl_g=0.f;
        float4 wf[4];
        const int e=lane<8?(int)lid[t*8+lane]:-1;
        int pv=0,ok=0;
        float wv=0.f,gv=0.f;
        if(e>=0){
          const u32 word=bm[e*MW+(t>>5)];
          const int pr=wpre[e*MW+(t>>5)]+__popc(word&((1u<<(t&31))-1u));
          if(ftile[e]+pr/T>=tsplit){
            ok=1;
            pv=tiles[ftile[e]+pr/T].w+pr%T;
            wv=P.topk_w[t*8+lane];
            gv=gsm[32+e];
          }
        }
        const u32 vm=__ballot_sync(0xffffffffu,ok);
        ns=__popc(vm);
        const int src=lane<ns?(int)__fns(vm,0,lane+1):0;
        spl_p=__shfl_sync(0xffffffffu,pv,src);
        spl_w=__shfl_sync(0xffffffffu,wv,src);
        spl_g=__shfl_sync(0xffffffffu,gv,src);
#pragma unroll
        for(int k=0;k<4;++k)wf[k]=*reinterpret_cast<const float4*>(P.nw1+k*1024+tid*4);
        if(warp==0&&tl_l>=0){
          const int want=NRB2*(tl_l>=tsplit?KSX:KS2);
          while(ld_relaxed(&cnt2[tl_l])<want){}
          (void)ld_acquire(&cnt2[tl_l]);
        }
        consumer_sync();
        const int n=c*1024+tid*4;
        float4 ya[4],yb[4];
        const int sp0=__shfl_sync(0xffffffffu,spl_p,0),sp1=__shfl_sync(0xffffffffu,spl_p,1);
#pragma unroll
        for(int k=0;k<4;++k){
          ya[k]=ns>0?__ldcg(reinterpret_cast<const float4*>(P.ypart+(size_t)sp0*4096+k*1024+tid*4)):make_float4(0.f,0.f,
              0.f,0.f);
          yb[k]=ns>1?__ldcg(reinterpret_cast<const float4*>(P.ypart+(size_t)sp1*4096+k*1024+tid*4)):make_float4(0.f,0.f,
              0.f,0.f);
        }
        uint2 yv[8];
        float sv[8],sv2[8];
#pragma unroll
        for(int sl=0;sl<8;++sl){
          yv[sl]=make_uint2(0u,0u);
          sv[sl]=0.f;
          sv2[sl]=0.f;
          if(pp[sl]>=0){
            yv[sl]=__ldcg(reinterpret_cast<const uint2*>(P.yh+(size_t)pp[sl]*4096+n));
            sv[sl]=__ldcg(P.ssq+(size_t)pp[sl]*64+lane);
            sv2[sl]=__ldcg(P.ssq+(size_t)pp[sl]*64+32+lane);
          }
        }
        const float4 w=*reinterpret_cast<const float4*>(P.nw1+n);
#pragma unroll
        for(int sl=0;sl<8;++sl)sv[sl]+=sv2[sl];
#pragma unroll
        for(int s2=16;s2>0;s2>>=1)
#pragma unroll
        for(int sl=0;sl<8;++sl)sv[sl]+=__shfl_xor_sync(0xffffffffu,sv[sl],s2);
        float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
        for(int sl=0;sl<8;++sl){
          if(pp[sl]>=0){
            const float r=rsqrtf(sv[sl]*(1.f/4096.f)+1e-8f)*ww[sl];
            a.x+=r*(u2f(yv[sl].x<<16)*w.x);
            a.y+=r*(u2f(yv[sl].x&0xFFFF0000u)*w.y);
            a.z+=r*(u2f(yv[sl].y<<16)*w.z);
            a.w+=r*(u2f(yv[sl].y&0xFFFF0000u)*w.w);
          }
        }
        if(ns>0){
          static_assert(1024+8*256*16<=STAGE,"MOE_E2_SPLF scratch in ring slot 0");
          float*rb2=reinterpret_cast<float*>(stages);
          float4*yb4=reinterpret_cast<float4*>(stages+1024);
          {
            float ssa=0.f,ssb=0.f;
            [[maybe_unused]]const float spg0=__shfl_sync(0xffffffffu,spl_g,0),spg1=__shfl_sync(0xffffffffu,spl_g,1);
            float4 yca=ya[0],ycb=yb[0];
#pragma unroll
            for(int k=0;k<4;++k){
              const float4 y=sr_scale4<NT>(ya[k],spg0),z=sr_scale4<NT>(yb[k],spg1);
              if(k==c){
                yca=y;
                ycb=z;
              }
              const float a0=y.x*wf[k].x,a1=y.y*wf[k].y,a2=y.z*wf[k].z,a3=y.w*wf[k].w;
              ssa+=a0*a0+a1*a1+a2*a2+a3*a3;
              const float b0=z.x*wf[k].x,b1=z.y*wf[k].y,b2=z.z*wf[k].z,b3=z.w*wf[k].w;
              ssb+=b0*b0+b1*b1+b2*b2+b3*b3;
            }
            yb4[tid]=yca;
            yb4[256+tid]=ycb;
#pragma unroll
            for(int s2=16;s2>0;s2>>=1){
              ssa+=__shfl_xor_sync(0xffffffffu,ssa,s2);
              ssb+=__shfl_xor_sync(0xffffffffu,ssb,s2);
            }
            if(lane==0){
              rb2[warp]=ssa;
              rb2[8+warp]=ssb;
            }
          }
#pragma unroll 1
          for(int q=2;q<ns;++q){
            const int p=__shfl_sync(0xffffffffu,spl_p,q);
            float4 yk[4];
#pragma unroll
            for(int k=0;k<4;++k)yk[k]=__ldcg(reinterpret_cast<const float4*>(P.ypart+(size_t)p*4096+k*1024+tid*4));
            float ssp=0.f;
            [[maybe_unused]]const float spgq=__shfl_sync(0xffffffffu,spl_g,q);
            float4 yc=yk[0];
#pragma unroll
            for(int k=0;k<4;++k){
              const float4 y=sr_scale4<NT>(yk[k],spgq);
              if(k==c)yc=y;
              const float a0=y.x*wf[k].x,a1=y.y*wf[k].y,a2=y.z*wf[k].z,a3=y.w*wf[k].w;
              ssp+=a0*a0+a1*a1+a2*a2+a3*a3;
            }
            yb4[q*256+tid]=yc;
#pragma unroll
            for(int s2=16;s2>0;s2>>=1)ssp+=__shfl_xor_sync(0xffffffffu,ssp,s2);
            if(lane==0)rb2[q*8+warp]=ssp;
          }
          consumer_sync();
#pragma unroll 1
          for(int q=0;q<ns;++q){
            float tot=0.f;
#pragma unroll
            for(int w2=0;w2<8;++w2)tot+=rb2[q*8+w2];
            const float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*__shfl_sync(0xffffffffu,spl_w,q);
            const float4 y=yb4[q*256+tid];
            a.x+=r*(y.x*w.x);
            a.y+=r*(y.y*w.y);
            a.z+=r*(y.z*w.z);
            a.w+=r*(y.w*w.w);
          }
        }
        const u32 lo=(u32)f2bf(a.x)|((u32)f2bf(a.y)<<16);
        const u32 hi=(u32)f2bf(a.z)|((u32)f2bf(a.w)<<16);
        MOE_OUT_ST(t,n,lo,hi);
      }
    }
#ifdef MOE_FINALIZE_AR
    if(P.ar_world>0)ar_reduce_epilogue(P.out,P.M,P.ar_world,P.ar_nc,(size_t)P.ar_slot_u32,P.ar_ctr,
        P.ar_peers[P.ar_rank],(u32)scal[10],tid);
#endif
    consumer_sync();
    MOE_PDL_L
  }
}
#define MOE_CLU_8 __cluster_dims__(1,1,1)
#define MOE_CLU_4
#define INST(RW,NT,KS2,NS,MW)\
extern "C" __global__ void __launch_bounds__(384,1) MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p){\
moe_body<RW,NT,KS2,NS,MW>(p);\
}
"""
S6 = True


def _stage_bytes(rw, nt, s6):
    kw = 8 // rw
    wb, sb = 32768, 16 * (192 if s6 else 256)
    xb = 8 * nt * (512 * kw + 16)
    if rw == 8:
        return (wb + sb + xb + 1023) // 1024 * 1024
    return (wb + sb + xb + 127) // 128 * 128


def _epi_room(rw, nt, mw):
    if rw != 8:
        return 0
    if nt == 4:
        return 16384 if mw == 1 else 15360
    return 13312 if mw <= 8 else 0


def _smem_bytes(rw, nt, ns, mw, s6):
    kw = 8 // rw
    maxp = mw * 32 * 8
    maxt = 32 + maxp // (8 * nt)
    route = (32 * mw * 8 + maxt * 16 + maxp * 3 + 127) // 128 * 128
    red = (kw - 1) * rw * 1024 * nt
    extra = 0
    if nt == 1:
        extra = 16384 + 2 * ((2 * 8 * 132 * 4 + 48 + 127) // 128 * 128)
    return ((1024 + route + (2 * red + 127) // 128 * 128 + 1023) // 1024 * 1024 + ns * _stage_bytes(rw, nt, s6) + extra
        + _epi_room(rw, nt, mw))


BUCKETS = [(8, (4, 1, 1)), (16, (4, 2, 1)), (64, (8, 4, 1)), (MAX_M, (8, 8, 1))]


def _kernel_cfg(M, s6):
    for bound, (rw, nt, ks2) in BUCKETS:
        if M <= bound:
            break
    # MW = routing-table capacity / 32 tokens: M / 32 rounded up to a power of two
    mw = 1 << max(0, (M - 1).bit_length() - 5)
    ns = NS_MAX
    while ns > 2 and _smem_bytes(rw, nt, ns, mw, s6) > SMEM_MAX:
        ns -= 1
    return rw, nt, ks2, ns, mw


def _all_cfgs(s6):
    return sorted({_kernel_cfg(M, s6) for M in (8, 16, 32, 64, 128, 256, 512, 1024, MAX_M)})


PREFILL_CUDA_SRC = r"""typedef unsigned char u8;
struct PrefillParams{
  const u16*x;
  const int*ids;
  const float*topk_w;
  int M,ls;
  const float*gs13,*gs2,*nw1;
  const u8*wc13,*wc2;
  u16*xs,*inter,*yh;
  float*fp32;
  u16*out;
  int*meta;
  int ts,te,gi,ng;
  const int*rep;
  int nrep;
};
// Expert copies (rep[i] = expert | holder rank << 8 | slot << 11): every rank counts all 256 experts and, from the same
// counts, splits each copied expert's tokens at the same token index between its owner and the holder of its copy, so
// each (token, expert) pair runs on exactly one rank. Lanes 0-31 are the rank's experts, lane 32 + j its copy in slot j.
extern "C" __global__ void prefill_count(PrefillParams P){
  __shared__ int cnt[256];
  int tid=threadIdx.x,stride=(int)gridDim.x*(int)blockDim.x;
  cnt[tid]=0;
  MOE_PDL_W
  __syncthreads();
  for(int t=(int)blockIdx.x*(int)blockDim.x+tid;t<P.M;t+=stride){
    int4 v0=((const int4*)P.ids)[t*2],v1=((const int4*)P.ids)[t*2+1];
    int ev[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
#pragma unroll
    for(int j=0;j<8;++j)
      if((unsigned)ev[j]<256u)atomicAdd(&cnt[ev[j]],1);
  }
  __syncthreads();
  if(cnt[tid]>0)atomicAdd(P.meta+256+tid,cnt[tid]);
  // tokens of each copied expert per 256-token block (the block's tokens: M <= 16384 = 64 blocks)
  if(tid<P.nrep)P.meta[522240+32*blockIdx.x+tid]=cnt[P.rep[tid]&255];
  __syncthreads();
  MOE_PDL_L
}
extern "C" __global__ void prefill_prefix(PrefillParams P){
  __shared__ int cs[256],ld[8],xo[32],nl[65],eoff[65],toff[65],bk[2048];
  int tid=threadIdx.x,me=P.ls>>5;
  MOE_PDL_W
  int c=cs[tid]=P.meta[256+tid];
  P.meta[256+tid]=0;
  for(int k=tid;k<2048;k+=256)bk[k]=P.meta[522240+k];
  if(tid>>5==me)nl[tid&31]=c;
  if(tid<33)nl[32+tid]=0;
  // lane of expert tid for prefill_scatter: own experts always local (until token 32767), others never
  P.meta[768+tid]=tid>>5==me?(32767<<7)|(tid&31):0;
  c=__reduce_add_sync(~0u,c);
  if((tid&31)==0)ld[tid>>5]=c;
  __syncthreads();
  if(tid==0){
    // copy i keeps xo[i] of its n tokens on its owner a and moves the rest to its holder b, leveling the two ranks'
    // token counts; eight sweeps over the table
    for(int i=0;i<P.nrep;++i)xo[i]=cs[P.rep[i]&255];
    for(int s=0;s<8*P.nrep;++s){
      const int i=s%P.nrep,v=P.rep[i],n=cs[v&255],a=(v&255)>>5,b=v>>8&7,la=ld[a]-xo[i],lb=ld[b]-n+xo[i];
      xo[i]=min(max((lb+n-la)/2,0),n);
      ld[a]=la+xo[i];
      ld[b]=lb+n-xo[i];
    }
  }
  __syncthreads();
  if(tid<P.nrep){
    // split at the 256-token block boundary nearest to xo: the owner takes the tokens below it, the holder the rest
    const int v=P.rep[tid],g=v&255,j=v>>11;
    int s=0,b=0;
    for(;b<(P.M+255)>>8&&2*s+bk[32*b+tid]<=2*xo[tid];++b)s+=bk[32*b+tid];
    if(g>>5==me){
      nl[g&31]=s;
      P.meta[768+g]=(b<<15)|(g&31);
    }
    if((v>>8&7)==me){
      nl[32+j]=cs[g]-s;
      P.meta[768+g]=(b<<15)|64|(32+j);
    }
  }
  __syncthreads();
  if(tid==0){
    for(int l=0,pc=0,pt=0;l<65;++l){
      eoff[l]=P.meta[600+l]=pc;
      toff[l]=P.meta[520+l]=pt;
      pc+=nl[l];
      pt+=(nl[l]+63)>>6;
    }
    P.meta[130]=eoff[64];
    P.meta[131]=toff[64];
    // prefill_wide's work counters: gemm1 items, gemm2 items, gathered-row claims, last tile entered by an item
    P.meta[135]=0;
    P.meta[134]=0;
    P.meta[133]=0;
    P.meta[132]=0;
  }
  __syncthreads();
  int ntot=toff[64];
  int4*tinfo=(int4*)(P.meta+394240);
  for(int t=tid;t<ntot;t+=(int)blockDim.x){
    int lo=0,hi=63;
#pragma unroll
    for(int s=0;s<6;++s){
      int mid=(lo+hi)>>1;
      if(toff[mid+1]<=t)lo=mid+1;
      else hi=mid;
    }
    int p0=eoff[lo]+(t-toff[lo])*64;
    tinfo[t]=int4{
      lo,p0,min(64,eoff[lo+1]-p0),0
    };
  }
  __syncthreads();
  MOE_PDL_L
}
extern "C" __global__ void prefill_scatter(PrefillParams P){
  __shared__ int lut[256];
  int tid=threadIdx.x,lane=tid&31,stride=(int)gridDim.x*(int)blockDim.x;
  int*ptok=P.meta+1024,*tpl=P.meta+263168;
  float*pw=(float*)(P.meta+132096);
  MOE_PDL_W
  lut[tid]=P.meta[768+tid];
  __syncthreads();
  for(int t0=(int)blockIdx.x*(int)blockDim.x;t0<P.M;t0+=stride){
    int t=t0+tid;
    bool valid=t<P.M;
    int4 v0=int4{},v1=int4{};
    float4 w0=float4{},w1=float4{};
    if(valid){
      v0=((const int4*)P.ids)[t*2];
      v1=((const int4*)P.ids)[t*2+1];
      w0=((const float4*)P.topk_w)[t*2];
      w1=((const float4*)P.topk_w)[t*2+1];
    }
    int ev[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
    float wv[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
#pragma unroll
    for(int j=0;j<8;++j){
      // lut: lane | 64 if local from token q >> 7 on, lane if local below it
      const int q=lut[ev[j]&255],e=q&63;
      int pos=-1;
      bool loc=valid&&(unsigned)ev[j]<256u&&(t<q>>7)!=(q>>6&1);
      u32 active=__ballot_sync(~0u,loc);
      if(loc){
        u32 peers=__match_any_sync(active,(u32)e);
        int ldr=__ffs(peers)-1,cnt=__popc(peers),rnk=__popc(peers&((1u<<lane)-1u)),base=0;
        if(lane==ldr)base=atomicAdd(P.meta+600+e,cnt);
        pos=__shfl_sync(peers,base,ldr)+rnk;
        ptok[pos]=t;
        pw[pos]=wv[j];
      }
      if(valid)tpl[t*8+j]=pos;
    }
  }
  __syncthreads();
  MOE_PDL_L
}
#ifdef MOE_S6
constexpr bool PREFILL_S6V=true;
#else
constexpr bool PREFILL_S6V=false;
#endif
// Expert GEMMs (prefill_gemm1: gate/up + SwiGLU -> inter, prefill_gemm2: down -> yh), persistent, after vjeux/okc-2026's
// muse_prefill_layer.py (Apache-2.0). A work item is 256 weight rows times one or two 64-token tiles of an expert
// (cls 0/1), or 128 rows times four tiles (cls 2) or three tiles (cls 3). The tokens of a tile group lie K-chunk-major
// (gemm1's warps 9-11), so warp 8 moves an item's 64-wide K stage with one bulk copy and prefetches its weights two
// K chunks ahead into L2; the consumer warpgroups load their NVFP4 codes and scales from global memory two stages
// ahead and feed every decoded fragment to one RS-wgmma m64nN per 64 rows (N = 64, 128, 192 or 256 tokens).
#define WF4(i) "+f"(d[i]),"+f"(d[i+1]),"+f"(d[i+2]),"+f"(d[i+3])
#define WF32(i) WF4(i),WF4(i+4),WF4(i+8),WF4(i+12),WF4(i+16),WF4(i+20),WF4(i+24),WF4(i+28)
#define WS60 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9," WS10(1) WS10(2) WS10(3) WS10(4) WS10(5)
template<int N>DEVI void wg_rs(float(&d)[N/2],const u32(&a)[4],u64 desc){
  if constexpr(N==64)WGRS(64,"%0,%1,%2,%3,%4,%5,%6,%7,%8,%9," WS10(1) WS10(2) "%30,%31","{%32,%33,%34,%35}, %36",WF32(0));
  else if constexpr(N==128)WGRS(128,WS60 "%60,%61,%62,%63","{%64,%65,%66,%67}, %68",WF32(0),WF32(32));
  else if constexpr(N==192)
    WGRS(192,WS60 WS10(6) WS10(7) WS10(8) "%90,%91,%92,%93,%94,%95","{%96,%97,%98,%99}, %100",WF32(0),WF32(32),WF32(64));
  else WGRS(256,WS60 WS10(6) WS10(7) WS10(8) WS10(9) WS10(10) WS10(11) "%120,%121,%122,%123,%124,%125,%126,%127",
            "{%128,%129,%130,%131}, %132",WF32(0),WF32(32),WF32(64),WF32(96));
}
DEVI void l2_prefetch(const void*p,u32 bytes){
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"::"l"(p),"r"(bytes):"memory");
}
DEVI u32 lane_id(){
  u32 l;
  asm("mov.u32 %0, %%laneid;":"=r"(l));
  return l;
}
DEVI uint4 ldg_na(const void*p){
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
  return v;
}
struct __align__(16)WItem{
  int item,e,rb,h,t0,ntl,n,cls;
};
constexpr int PW_ST=32768;
// One item on the consumer warpgroups: R2 blocks of 64 rows per warpgroup (rows 128 h2 + 32 w + 16 wg + {g, g + 8}
// of the expert's 256-row block, slice rw = 4 h2 + w, r = wg of prepare's layout) times N tokens. Stage s (its
// first) is already waited for.
template<int N,int R2,int PHASE>DEVI void wide_item(const PrefillParams&P,const WItem&f,u8*ring,u8*stg,u32 bar0,
    int&s,u32&ph,float gsc,int pf){
  constexpr int NS=PHASE==1?6:4,NRB=PHASE==1?32:16,SBK=PREFILL_S6V?3072:4096,BLK=32768+SBK;
  constexpr size_t KCB=(size_t)NRB*BLK;
  const int tid=threadIdx.x,lane=lane_id(),w=(tid>>5)&3,wg=tid>>7,g=lane>>2,t=lane&3;
  // this lane's codes (16 bytes per 64-wide K stage) and scales (per K chunk) of slice rw = 4 h2 + w, r = wg
  const int rw=4*(R2==2?0:f.h)+w,so=32768+(PREFILL_S6V?(rw*32+lane)*12:((rw*2+wg)*32+lane)*8)-(rw*4096+wg*2048+lane*16);
  const u8*wq=(PHASE==1?P.wc13:P.wc2)+((size_t)f.e*16*NRB+f.rb)*BLK+rw*4096+wg*2048+lane*16;
  uint4 qb[2][R2];
  u32 sn[R2][3];
#pragma unroll
  for(int h=0;h<R2;++h){
    qb[0][h]=ldg_na(wq+h*16384);
    qb[1][h]=ldg_na(wq+h*16384+512);
  }
  float acc[R2][N/2];
#pragma unroll
  for(int h=0;h<R2;++h)
#pragma unroll
    for(int i=0;i<N/2;++i)acc[h][i]=0.f;
  u32 af[2][R2][4],sc[R2][4];
  int ps=s;
#pragma unroll 1
  for(int kc=0;kc<16;++kc){
#pragma unroll
    for(int kk=0;kk<4;++kk){
      if(kc|kk){
        if(++s==NS){s=0;ph^=1;}
        mbar_wait(bar0+8*s,ph);
      }
#pragma unroll
      for(int h=0;h<R2;++h){
        if(kk==0){
          // this K chunk's scales (loaded a chunk ahead; the first one here), then the next chunk's
          if(kc==0)
#pragma unroll
            for(int i=0;i<(PREFILL_S6V?3:2);++i)sn[h][i]=__ldg((const u32*)(wq+so+h*(SBK/2))+i);
          if constexpr(PREFILL_S6V){
            u32 R6[8];
            s6o_bf(sn[h][0],sn[h][1],sn[h][2],R6);
#pragma unroll
            for(int k=0;k<4;++k)sc[h][k]=wg?R6[4+k]:R6[k];
          }else{
            sc[h][0]=sn[h][0];
            sc[h][1]=sn[h][1];
          }
          if(kc<15)
#pragma unroll
            for(int i=0;i<(PREFILL_S6V?3:2);++i)sn[h][i]=__ldg((const u32*)(wq+so+h*(SBK/2)+(kc+1)*KCB)+i);
        }
      }
      const u64 desc=wg_desc(smem_addr(ring+s*PW_ST));
#pragma unroll
      for(int j=0;j<4;++j){
#pragma unroll
        for(int h=0;h<R2;++h){
          const uint4&q=qb[kk&1][h];
          const u32 qq=j==0?q.x:j==1?q.y:j==2?q.z:q.w;
          if constexpr(PREFILL_S6V)dequant_o(qq,sc[h][kk],af[j&1][h][0],af[j&1][h][1],af[j&1][h][2],af[j&1][h][3]);
          else{
            const u32 sw=sc[h][kk>>1];
            dequant(qq,(kk&1)?scale_of<2>(sw):scale_of<0>(sw),(kk&1)?scale_of<3>(sw):scale_of<1>(sw),af[j&1][h][0],
                    af[j&1][h][1],af[j&1][h][2],af[j&1][h][3]);
          }
        }
        wg_fence();
#pragma unroll
        for(int h=0;h<R2;++h)wg_rs<N>(acc[h],af[j&1][h],desc+2*j);
        wg_commit();
        wg_wait<1>();
        if(j==0&&(kc|kk)){
          __syncwarp();
          if(lane==0)mbar_arrive(bar0+8*(NS+ps));
        }
      }
      // this stage's codes are decoded: load those of the stage after next into their registers
#pragma unroll
      for(int h=0;h<R2;++h)
        if(kk<2||kc<15)qb[kk&1][h]=ldg_na(wq+h*16384+(kc+((kk+2)>>2))*KCB+((kk+2)&3)*512);
      ps=s;
    }
  }
  wg_wait<0>();
  __syncwarp();
  if(lane==0)mbar_arrive(bar0+8*(NS+s));
  consumer_sync();
  if constexpr(PHASE==1){
    // staging = the inter image of the item: [64-column chunk h][token][128 B, 16-byte pieces swizzled by token & 7]
    const int lc=4*wg+2*(g>>2)+((g>>1)&1),np=64*(f.ntl-1)+((f.n+7)&~7);
#pragma unroll
    for(int h=0;h<R2;++h)
#pragma unroll
      for(int nb=0;nb<N/8;++nb){
        const u32 v=sr_swiglu2<8>(acc[h][4*nb],acc[h][4*nb+1],acc[h][4*nb+2],acc[h][4*nb+3],gsc);
        const int tok=8*nb+2*t;
        u16*r=(u16*)(stg+h*16384+tok*128)+w*2+(g&1);
        r[(lc^(tok&7))*8]=(u16)v;
        r[64+(lc^((tok+1)&7))*8]=(u16)(v>>16);
      }
    consumer_sync();
    for(int o=tid;o<R2*np*8;o+=256){
      const int h=R2==2&&o>=np*8,tok=(o>>3)-h*np;
      *(uint4*)((u8*)P.inter+(((size_t)(2*f.rb+(R2==2?h:f.h))*(P.te-P.ts)+f.t0-P.ts)*64+tok)*128+(o&7)*16)=
          *(const uint4*)(stg+h*16384+tok*128+(o&7)*16);
    }
  }else{
    // staging: [token][R2 * 128 output columns + 8] bf16
    constexpr int RS=R2*128+8;
    u16*sg=(u16*)stg;
#pragma unroll
    for(int h=0;h<R2;++h)
#pragma unroll
      for(int nb=0;nb<N/8;++nb)
#pragma unroll
        for(int c=0;c<4;++c)
          sg[(8*nb+2*t+(c&1))*RS+128*h+32*w+16*wg+g+8*(c>>1)]=f2bf(bf_round<8>(acc[h][4*nb+c])*gsc);
    consumer_sync();
    const int nt=64*(f.ntl-1)+f.n;
    for(int o=tid;o<nt*R2*16;o+=256){
      const int tok=o/(R2*16),c=o-tok*R2*16;
      *(uint4*)(P.yh+(size_t)(pf+tok)*4096+f.rb*256+(R2==2?0:f.h*128)+c*8)=*(const uint4*)(sg+tok*RS+c*8);
    }
  }
}
template<int PHASE>__device__ __forceinline__ void prefill_wide(const PrefillParams&P){
  MOE_PDL_W
  const int ntot=P.meta[131],ts=P.ts,te=min(P.te,ntot);
  if(ts>=te){MOE_PDL_L return;}
  constexpr int NRB=PHASE==1?32:16,NS=PHASE==1?6:4,SBK=PREFILL_S6V?3072:4096,BLK=32768+SBK;
  extern __shared__ __align__(1024)u8 smem[];
  WItem*info=(WItem*)(smem+128);
  int*s_et0=(int*)(smem+230400),*s_et1=s_et0+64,*s_io=s_et0+128;
  float*gsm=(float*)(s_et0+258);
  const int4*tinfo=(const int4*)(P.meta+394240);
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  const u32 bar0=smem_addr(smem);
  u8*ring=smem+1024;
  if(tid<32){
    // items of a lane (lanes 2 tid and 2 tid + 1 here): its full groups of four tiles (two 128-row items per row
    // block) first, its last one to three tiles after every lane's full groups (one 256-row item per block for one or
    // two tiles, else two)
    int v[4];
#pragma unroll
    for(int k=0;k<2;++k){
      const int l=2*tid+k,et0=max(ts,P.meta[520+l]),et1=min(te,P.meta[521+l]),ec=max(et1-et0,0),r=ec&3;
      v[k]=(ec>>2)*2*NRB;
      v[2+k]=r?(r<3?NRB:2*NRB):0;
      s_et0[l]=et0;
      s_et1[l]=et1;
      gsm[l]=(PHASE==1?P.gs13[l]:P.gs2[l])*256.f;
    }
    int pv[2]={v[0]+v[1],v[2]+v[3]};
#pragma unroll
    for(int d=1;d<32;d<<=1)
#pragma unroll
      for(int i=0;i<2;++i){
        const int o=__shfl_up_sync(~0u,pv[i],d);
        if(tid>=d)pv[i]+=o;
      }
#pragma unroll
    for(int i=0;i<2;++i){
      s_io[65*i+2*tid]=pv[i]-v[2*i]-v[2*i+1];
      s_io[65*i+2*tid+1]=pv[i]-v[2*i+1];
      if(tid==31)s_io[65*i+64]=pv[i];
    }
  }
  if(tid==32)((int*)smem)[244]=tinfo[ts].y;
  if(tid==352){
    for(int s=0;s<NS;++s){mbar_init(bar0+8*s,1);mbar_init(bar0+8*(NS+s),8);}
    asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async.shared::cta;":::"memory");
  }
  __syncthreads();
  const int I1=s_io[64],nitems=I1+s_io[129];
  if(nitems==0){MOE_PDL_L return;}
  if(warp>=8){
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;":::"memory");
    // tinfo[t].w (int 4 t + 3): rows of tile t already gathered into xs; prefill_prefix writes it as 0
    int*rows_ready=P.meta+394243;
    if(warp==8){
      const u64 pol_x=policy_evict_last();
      const u8*xsrc=(const u8*)(PHASE==1?P.xs:P.inter);
      int s=0;
      u32 ph=0;
      for(int item=(int)blockIdx.x;item<nitems;){
        int next=0;
        if(lane==0)next=atomicAdd(P.meta+(PHASE==1?132:133),1);
        const bool p2=item>=I1;
        const int*io=s_io+(p2?65:0);
        int rel=p2?item-I1:item;
        int e=2*__ffs(__ballot_sync(~0u,rel<io[2*lane+2]))-2;
        e+=rel>=io[e+1];
        const int et0=s_et0[e],ec=s_et1[e]-et0;
        rel-=io[e];
        int t0=et0+(ec&~3),ntl=ec&3;
        if(!p2){
          const int gi=rel/(2*NRB);
          t0=et0+4*gi;
          ntl=4;
          rel-=gi*2*NRB;
        }
        // class: one or two tiles -> cls 0 / 1 (256 rows), four -> cls 2, three -> cls 3 (128 rows, no empty 4th tile)
        const int cls=ntl<3?ntl-1:ntl==4?2:3,R2=cls<2?2:1,rb=cls<2?rel:rel>>1,h=cls<2?0:rel&1,nl=tinfo[t0+ntl-1].z;
        const int np=(nl+7)&~7;
        const u32 xb=128u*(64*(ntl-1)+np);
        const u8*wb=(PHASE==1?P.wc13:P.wc2)+((size_t)e*16*NRB+rb)*BLK,*xi=xsrc+(size_t)(t0-ts)*8192;
        if(lane==0){
          if(PHASE==1){
            // the item's tiles enter the gather window (meta[135]); its copies start when all their rows are in xs
            atomicMax(P.meta+135,t0+ntl-1);
            int min_rows=0;
            while(min_rows<64){
              min_rows=64;
              for(int t=t0;t<t0+ntl;++t){
                min_rows=min(min_rows,ld_relaxed(rows_ready+4*t));
              }
            }
            // the gather warps' generic-proxy stores become visible to the bulk copies (async proxy)
            asm volatile("fence.acq_rel.gpu;\n\tfence.proxy.async.global;":::"memory");
          }
          mbar_sleep(bar0+8*(NS+s),ph^1);
          info[s]=WItem{item,e,rb,h,t0,ntl,nl,cls};
#pragma unroll 1
          for(int st=0;;xi+=(size_t)(P.te-ts)*8192){
            const u32 full=bar0+8*s;
            mbar_arrive_tx(full,xb);
            bulk_g2s(smem_addr(ring+s*PW_ST),xi,xb,full,pol_x);
            // the consumers read the weights of K chunk c from L2: chunks 0-2 at the item's start, then two ahead
            if(!(st&3))
              for(int c=st?st/4+2:0;c<=st/4+2&&c<16;++c){
                const u8*pb=wb+(size_t)c*NRB*BLK;
                if(R2==2)l2_prefetch(pb,BLK);
                else{l2_prefetch(pb+h*16384,16384);l2_prefetch(pb+32768+h*SBK/2,SBK/2);}
              }
            if(++s==NS){s=0;ph^=1;}
            if(++st==64)break;
            mbar_sleep(bar0+8*(NS+s),ph^1);
          }
        }
        item=(int)gridDim.x+__shfl_sync(~0u,next,0);
      }
      if(lane==0){
        mbar_sleep(bar0+8*(NS+s),ph^1);
        info[s].item=-1;
        mbar_arrive(bar0+8*s);
      }
    }else if(PHASE==1){
      // Warps 9-11 gather the group's tiles into xs as the GEMM runs: a row per claim (meta[134]) in tile order, at
      // most 16 tiles past the last tile an item has entered. Row ri of tile t is token row ptok[p] of x, each 64-wide
      // K chunk in the order of the dequantised weights: 16-byte piece pc holds elements 2 lc and 2 lc + 1 of the
      // chunk's four 16-wide blocks, lc = pc ^ (ri & 7). Rows n..n_pad-1 of a tile are zero.
      // A row is 4096 bf16 = 512 16-byte pieces: gather lane l moves piece l & 7 of K chunks l / 8, l / 8 + 4, ...
      constexpr int GATHER_WINDOW_TILES=16;
      const int gather_lane=lane_id();
      const int group_row_end=64*te;
      for(;;){
        int claim=0;
        if(gather_lane==0){
          claim=atomicAdd(P.meta+134,1);
        }
        const int row=64*ts+__shfl_sync(~0u,claim,0);
        if(row>=group_row_end){
          break;
        }
        const int t=row>>6;
        const int ri=row&63;
        const int n=tinfo[t].z;
        while(t>ld_relaxed(P.meta+135)+GATHER_WINDOW_TILES){
          __nanosleep(256);
        }
        if(ri<((n+7)&~7)){
          // padding rows (ri >= n) read nothing and store zeros; token 0 only keeps their source address valid
          const int token=ri<n?P.meta[1024+tinfo[t].y+ri]:0;
          const u32*src=(const u32*)P.x+token*2048+((gather_lane&7)^(ri&7));
          uint4*dst=(uint4*)P.xs+(t-ts)*512+ri*8+(gather_lane&7);
#pragma unroll 4
          for(int i=0;i<16;++i){
            // K chunk c: four 32-bit words of x, one from each 16-wide block, form the 16-byte piece
            const int c=(gather_lane>>3)+4*i;
            const uint4 piece=ri<n?uint4{__ldg(src+32*c),__ldg(src+32*c+8),__ldg(src+32*c+16),__ldg(src+32*c+24)}:uint4{};
            dst[c*(P.te-ts)*512]=piece;
          }
        }
        // the row's stores reach the bulk copies (async proxy) before its count is released
        asm volatile("fence.proxy.async.global;":::"memory");
        __syncwarp();
        if(gather_lane==0){
          red_release_add(rows_ready+4*t,1);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;":::"memory");
  u8*stg=ring+NS*PW_ST;
  int s=0;
  u32 ph=0;
  for(;;){
    mbar_wait(bar0+8*s,ph);
    const WItem f=info[s];
    if(f.item<0)break;
    const float gsc=gsm[f.e]*(PREFILL_S6V?64.f:1.f);
    const int pf=PHASE==2?tinfo[f.t0].y-((int*)smem)[244]:0;
    // three tiles (cls 3) on m64n192; tested first, so the other classes compile as before (only address arithmetic moves)
    if(f.cls==3)wide_item<192,1,PHASE>(P,f,ring,stg,bar0,s,ph,gsc,pf);
    else if(f.cls==0)wide_item<64,2,PHASE>(P,f,ring,stg,bar0,s,ph,gsc,pf);
    else if(f.cls==1)wide_item<128,2,PHASE>(P,f,ring,stg,bar0,s,ph,gsc,pf);
    else wide_item<256,1,PHASE>(P,f,ring,stg,bar0,s,ph,gsc,pf);
    if(++s==NS){s=0;ph^=1;}
  }
  consumer_sync();
  MOE_PDL_L
}
extern "C" __global__ void __launch_bounds__(384,1)prefill_gemm1(PrefillParams P){
  prefill_wide<1>(P);
}
extern "C" __global__ void __launch_bounds__(384,1)prefill_gemm2(PrefillParams P){
  prefill_wide<2>(P);
}
extern "C" __global__ void __launch_bounds__(256,4)prefill_combine(PrefillParams P){
  __shared__ __align__(128)u8 s_yh[4][8192];
  __shared__ __align__(16)u64 s_bar[4];
  __shared__ int s_p[256],s_woff[8],s_nrows;
  __shared__ float s_gw[256],rbuf[2][8];
  __shared__ u8 s_cnt[32];
  int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  float4 w4s[4];
#pragma unroll
  for(int k=0;k<4;++k)w4s[k]=((const float4*)P.nw1)[tid+256*k];
  MOE_PDL_W
  // the next group's work counters (meta[135] only grows within a chunk)
  if(blockIdx.x==0&&tid==0){
    P.meta[134]=0;
    P.meta[133]=0;
    P.meta[132]=0;
  }
  // The host sizes the group list for the worst-case tile count when it cannot read the real one (CUDA-graph
  // capture). A group past the last tile has nothing to add; the group holding the last tile writes `out`, and
  // only the groups before it pass FP32 partial sums on through P.fp32.
  int ntot=P.meta[131],np_tot=P.meta[130],ps=0,pe=0;
  if(P.gi>0&&P.ts>=ntot){
    __syncthreads();
    MOE_PDL_L
    return;
  }
  bool acc_in=P.gi>0,acc_out=P.te<ntot;
  if(P.ts<ntot){
    int te=min(P.te,ntot);
    const int4*tinfo=(const int4*)(P.meta+394240);
    ps=tinfo[P.ts].y;
    pe=(te<ntot)?tinfo[te].y:np_tot;
  }
  // Partition [0, M) across CTAs; load 32 tokens' routing metadata per coalesced pass and stream yh via 4-stage TMA.
  const u32 bar0=smem_addr(s_bar),yh0=smem_addr(s_yh);
  if(tid==0){
#pragma unroll
    for(int s=0;s<4;++s)mbar_init(bar0+8*s,1);
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  }
  __syncthreads();
  const int t0=(int)(((u32)P.M*blockIdx.x)/gridDim.x),t1=(int)(((u32)P.M*(blockIdx.x+1u))/gridDim.x);
  const int*tpl=P.meta+263168;
  const u64 pol=policy_evict_first();
  for(int t=t0,q=0,n_rows=0,seq=0;t<t1;++t){
    if(!((t-t0)&31)){
      if(t>t0)__syncthreads();
      const int nb=min(32,t1-t),dt=tid>>3,idx=(t+dt)*8+(tid&7);
      const bool valid=dt<nb;
      const int loc=valid?tpl[idx]:-1;
      const float tw=valid?P.topk_w[idx]:0.f;
      const bool mine=valid&&(loc>=ps&&loc<pe);
      const u32 wm=__ballot_sync(~0u,mine);
      if(lane==0)s_woff[warp]=__popc(wm);
      if(!(tid&7)&&valid)s_cnt[dt]=(u8)__popc((wm>>(8*(lane>>3)))&0xffu);
      __syncthreads();
      int wb=0;
#pragma unroll
      for(int w=0;w<8;++w)
        if(w<warp)wb+=s_woff[w];
      if(warp==7&&lane==0)s_nrows=wb+s_woff[7];
      if(mine){
        const int pos=wb+__popc(wm&((1u<<lane)-1u));
        s_p[pos]=loc-ps;
        s_gw[pos]=tw;
      }
      __syncthreads();
      q=0;
      n_rows=s_nrows;
      if(tid==0&&n_rows>0){
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        for(int i=0;i<n_rows&&i<4;++i){
          const int s=(seq+i)&3;
          mbar_arrive_tx(bar0+8*s,8192);
          bulk_g2s(yh0+s*8192,P.yh+(size_t)s_p[i]*4096,8192,bar0+8*s,pol);
        }
      }
    }
    float accv[16];
    if(acc_in){
#pragma unroll
      for(int k=0;k<4;++k){
        float4 pv=((const float4*)(P.fp32+(size_t)t*4096))[tid+256*k];
        accv[4*k]=pv.x;
        accv[4*k+1]=pv.y;
        accv[4*k+2]=pv.z;
        accv[4*k+3]=pv.w;
      }
    }else{
#pragma unroll
      for(int k=0;k<16;++k)accv[k]=0.f;
    }
    const int np=(int)s_cnt[(t-t0)&31];
    for(int r=0;r<np;++r,++q,++seq){
      const int s=seq&3,rb=seq&1;
      if(lane==0)mbar_sleep(bar0+8*s,(seq>>2)&1);
      __syncwarp();
      float v[16],ss=0.f;
#pragma unroll
      for(int k=0;k<4;++k){
        const uint2 u=*(const uint2*)(s_yh[s]+((tid+256*k)*4)*2);
        v[4*k]=u2f(u.x<<16)*w4s[k].x;
        v[4*k+1]=u2f(u.x&0xFFFF0000u)*w4s[k].y;
        v[4*k+2]=u2f(u.y<<16)*w4s[k].z;
        v[4*k+3]=u2f(u.y&0xFFFF0000u)*w4s[k].w;
#pragma unroll
        for(int i=0;i<4;++i)ss+=v[4*k+i]*v[4*k+i];
      }
#pragma unroll
      for(int s2=16;s2>0;s2>>=1)ss+=__shfl_xor_sync(~0u,ss,s2);
      if(lane==0)rbuf[rb][warp]=ss;
      __syncthreads();
      if(tid==0&&q+4<n_rows){
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        mbar_arrive_tx(bar0+8*s,8192);
        bulk_g2s(yh0+s*8192,P.yh+(size_t)s_p[q+4]*4096,8192,bar0+8*s,pol);
      }
      float tot=0.f;
#pragma unroll
      for(int w=0;w<8;++w)tot+=rbuf[rb][w];
      const float gw=s_gw[q],rinv=rsqrtf(tot*(1.f/4096.f)+1e-8f);
#pragma unroll
      for(int k=0;k<16;++k)accv[k]+=(v[k]*rinv)*gw;
    }
    if(acc_out){
#pragma unroll
      for(int k=0;k<4;++k)((float4*)(P.fp32+(size_t)t*4096))[tid+256*k]=float4{
        accv[4*k],accv[4*k+1],accv[4*k+2],accv[4*k+3]
      };
    }else{
#pragma unroll
      for(int k=0;k<4;++k){
        u32 lo=(u32)f2bf(accv[4*k])|((u32)f2bf(accv[4*k+1])<<16);
        u32 hi=(u32)f2bf(accv[4*k+2])|((u32)f2bf(accv[4*k+3])<<16);
        *(uint2*)(P.out+(size_t)t*4096+(tid+256*k)*4)=uint2{
          lo,hi
        };
      }
    }
  }
  __syncthreads();
  MOE_PDL_L
}
"""


_PTR, _INT, _UINT = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint


def _fields(*groups):
    """ctypes ``_fields_`` from (ctype, "name name ...") groups, in declaration order."""
    return [(name, ctype) for ctype, names in groups for name in names.split()]


_HEAD = ((_PTR, "x ids topk_w"), (_INT, "M local_start"), (_PTR, "gs13 gs2 nw1"))


class _PrefillParamsC(ctypes.Structure):
    _fields_ = _fields(*_HEAD, (_PTR, "wc13 wc2 xs inter yh out_fp32 out meta"),
        (_INT, "t_start t_end group_idx n_groups"), (_PTR, "rep"), (_INT, "nrep"))


def _prefill_smem_bytes():
    return 1024 + 6 * 32768 + 32768 + 2048


_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
try:
    _libcuda = ctypes.CDLL("libcuda.so.1")
    _CU_LAUNCH = _libcuda.cuLaunchKernel
    _CU_LAUNCH.argtypes = (_PTR,) + (_UINT,) * 7 + (_PTR,) * 3
    _CU_LAUNCH.restype = ctypes.c_int
    _CU_LAUNCH_EX = getattr(_libcuda, "cuLaunchKernelEx", None)
    if _CU_LAUNCH_EX is not None:
        _CU_LAUNCH_EX.argtypes = (_PTR,) * 4
        _CU_LAUNCH_EX.restype = ctypes.c_int
except (OSError, AttributeError):
    _CU_LAUNCH = None
    _CU_LAUNCH_EX = None


class _CULaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("val", ctypes.c_int), ("pad2", ctypes.c_uint * 15)]


class _CULaunchCfg(ctypes.Structure):
    _fields_ = _fields((_UINT, "gx gy gz bx by bz smem pad"), (_PTR, "stream attrs"), (_UINT, "num_attrs pad2"))


class _Cuda:
    def __init__(self, src):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        self.dev_idx = torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode()
        key = hashlib.sha256(arch + b"\0" + src.encode()).hexdigest()
        cache_dir = os.path.expanduser("~/.cache/sglang/muse_moe")
        cache_path = os.path.join(cache_dir, f"{key}.bin")
        cubin = None
        try:
            with open(cache_path, "rb") as f:
                cubin = f.read()
        except OSError:
            pass
        loaded = driver.cuModuleLoadData(cubin) if cubin else None
        if loaded is None or int(loaded[0]):
            err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
            self._check(err, "nvrtcCreateProgram")
            opts = [arch, b"-std=c++17"]
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, size = nvrtc.nvrtcGetProgramLogSize(prog)
                log = b" " * size
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
            err, size = nvrtc.nvrtcGetCUBINSize(prog)
            self._check(err, "nvrtcGetCUBINSize")
            buf = b" " * size
            (err,) = nvrtc.nvrtcGetCUBIN(prog, buf)
            self._check(err, "nvrtcGetCUBIN")
            cubin = buf
            try:
                os.makedirs(cache_dir, exist_ok=True)
                tmp_path = f"{cache_path}.{os.getpid()}.tmp"
                with open(tmp_path, "wb") as f:
                    f.write(cubin)
                os.replace(tmp_path, cache_path)
            except OSError:
                pass
            loaded = driver.cuModuleLoadData(cubin)
        err, self.module = loaded
        self._check(err, "cuModuleLoadData")
        self.funcs = {}
        if major >= 9 and _CU_LAUNCH_EX is not None:
            self._pdl_attr = _CULaunchAttr(
                id=int(getattr(driver.CUlaunchAttributeID, "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION", 6)),
                val=1)
            self._pdl_cfg = _CULaunchCfg(
                gx=1, gy=1, gz=1, bx=1, by=1, bz=1, attrs=ctypes.addressof(self._pdl_attr), num_attrs=1)
            self._pdl_cfg_addr = ctypes.addressof(self._pdl_cfg)
        else:
            self._pdl_cfg_addr = 0

    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")

    def func(self, name, smem=0):
        f = self.funcs.get(name)
        if f is None:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            self._check(err, f"cuModuleGetFunction({name})")
            if smem > 48 * 1024:
                (err,) = d.cuFuncSetAttribute(
                    f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                self._check(err, "cuFuncSetAttribute")
            f = self.funcs[name] = int(f)
        return f

    def launch_pdl(self, fn, grid, block, smem, argv_addr):
        if self._pdl_cfg_addr:
            cfg = self._pdl_cfg
            cfg.gx, cfg.bx, cfg.smem, cfg.stream = grid, block, smem, _raw_stream(self.dev_idx)
            err = _CU_LAUNCH_EX(self._pdl_cfg_addr, fn, argv_addr, None)
            if err:
                raise RuntimeError(f"launch failed: {err}")
            return
        self.launch_fn(fn, grid, block, smem, argv_addr)

    def launch_fn(self, fn, grid, block, smem, argv_addr):
        err = _CU_LAUNCH(fn, grid, 1, 1, block, 1, 1, smem, _raw_stream(self.dev_idx), argv_addr, None)
        if err:
            raise RuntimeError(f"launch failed: {err}")


class _ParamsBaseC(ctypes.Structure):
    _fields_ = _fields(*_HEAD, (_PTR, "inter ypart out ctr"), (_INT, "pmax"), (_PTR, "xs yh wc13 wc2 scr ssq"))


class _ParamsArC(ctypes.Structure):
    _fields_ = (_ParamsBaseC._fields_
        + _fields((_INT, "ar_world ar_rank ar_mc ar_nc"), (ctypes.c_uint64, "ar_slot_u32"), (_PTR, "ar_ctr ar_mc_ptr"))
        + [("ar_peers", _PTR * 8)])


_POS = [[(15, 8, 7, 6), (31, 24, 23, 22)], [(11, 4, 3, 2), (27, 20, 19, 18)], [(5, 30, 29, 28), (21, 14, 13, 12)],
    [(9, 26, 1, 0), (25, 10, 17, 16)]]


def _gate_up_rows(device):
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()


def _repack(packed, sf, rows=None):
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    c = codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
    c = c.reshape(-1, 8).to(torch.int64)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = v // 2, v % 2
        sgn, m2, m1, m0 = _POS[o][h]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sgn
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    words = q.view(_i32).view(-1, 2)[:, 0].contiguous()
    s = sb.reshape(R // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
    return words, s


_MODS = {}


def _module(fast, s6, ar=False):
    key = (bool(fast), bool(s6), bool(ar))
    if key not in _MODS:
        src = (("#define MOE_FAST_SCALES\n" if fast else "") + ("#define MOE_S6\n" if s6 else "")
            + ("#define MOE_FINALIZE_AR\n" if ar else "") + CUDA_SRC)
        src += "".join(f"INST({rw}, {nt}, {ks2}, {ns}, {mw})\n" for rw, nt, ks2, ns, mw in _all_cfgs(s6))
        if not ar:
            src += PREFILL_CUDA_SRC
        _MODS[key] = _Cuda(src)
    return _MODS[key]


def _pack_s6o(s):
    b = s.view(torch.uint8)
    if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
        return None
    count = b.shape[0]
    v = b.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    P = lambda rg, kk: (f[..., rg, 2 * kk], f[..., rg, 2 * kk + 1])
    (al, ah), (bl, bh), (cl, ch), (dl, dh) = P(0, 0), P(1, 0), P(0, 1), P(1, 1)
    (el, eh), (fl, fh), (gl, gh), (hl, hh) = P(0, 2), P(1, 2), P(0, 3), P(1, 3)
    w0 = (al << 4) | (ah << 20) | (bl << 10) | (bh << 26) | (gl & 15) | ((gh & 15) << 16)
    w1 = (cl << 4) | (ch << 20) | (dl << 10) | (dh << 26) | (hl & 15) | ((hh & 15) << 16)
    w2 = ((el << 4) | (eh << 20) | (fl << 10) | (fh << 26) | (gl >> 4) | ((hl >> 4) << 2) | ((gh >> 4) << 16)
        | ((hh >> 4) << 18))
    words = torch.stack((w0, w1, w2), -1)
    words = torch.where(words >= 2**31, words - 2**32, words).to(_i32)
    return words.contiguous().view(count, -1).view(torch.uint8)


def _scale_bytes_in(sf, lo, hi):
    b = sf.contiguous().view(torch.uint8)
    return bool((((b >= lo) & (b <= hi)) | (b == 0)).all())


def _name(cfg):
    return "moe_" + "_".join(str(v) for v in cfg)


def prepare(weights, local_start=0, _consume=False, rep=()):
    """``rep``: expert copies (``muse_spark._expert_copies``), whose weights follow the 32 local experts; prefill uses them."""
    dev = weights["w13"].device
    start, count = int(local_start), weights["w13"].shape[0]
    count = count if count <= NLOCAL + 4 else NLOCAL
    if len(rep) != 8 * (count - NLOCAL):
        raise ValueError(f"{count} local weight blocks for {len(rep)} expert copies")
    off = 0 if weights["w13"].shape[0] == count else start
    sl = slice(off, off + count)
    fast = all(_scale_bytes_in(weights[k][sl], 0x08, 0x7E) for k in ("w13_sf", "w2_sf"))
    s6 = bool(S6) and fast and all(_scale_bytes_in(weights[k][sl], 0x40, 0x7F) for k in ("w13_sf", "w2_sf"))
    sb = 3072 if s6 else 4096
    w13_bytes = count * 16 * 32 * (32768 + sb)
    w2_bytes = count * 16 * 16 * (32768 + sb)
    torch.cuda.empty_cache()
    wc_buf = torch.empty(w13_bytes + w2_bytes, dtype=torch.uint8, device=dev)
    wc13 = wc_buf[:w13_bytes].view(count, 16, 32, 32768 + sb)
    wc2 = wc_buf[w13_bytes:].view(count, 16, 16, 32768 + sb)
    rows13 = _gate_up_rows(dev)
    for key, dst, nrb, rows in (("w13", wc13, 32, rows13), ("w2", wc2, 16, None)):
        w_src = weights.pop(key) if _consume else weights[key]
        sf_src = weights.pop(key + "_sf") if _consume else weights[key + "_sf"]
        for e in range(count):
            w, s = _repack(w_src[off + e], sf_src[off + e], rows)
            dst[e, :, :, :32768] = w.view(torch.uint8).view(16, nrb, 32768)
            dst[e, :, :, 32768:] = (_pack_s6o(s.view(1, -1)) if s6 else s).view(16, nrb, sb)
            del w, s
        del w_src, sf_src
    del rows13
    torch.cuda.empty_cache()
    mod = _module(fast, s6)
    cfgs = _all_cfgs(s6)
    psmem = _prefill_smem_bytes()
    p_fns = (
        mod.func("prefill_count", 0),
        mod.func("prefill_prefix", 0),
        mod.func("prefill_scatter", 0),
        mod.func("prefill_gemm1", psmem),
        mod.func("prefill_gemm2", psmem),
        mod.func("prefill_combine", 0),
    )
    ar_mod = None
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        ar_mod = _module(fast, s6, ar=True)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    work = _static_work(dev, sms)
    ids_pad2 = work[10].clone()
    ids_pad2[1].fill_((start + 128) % 256)
    torch.cuda.synchronize()
    as_stock = lambda v: v.to(_bf16).float().contiguous()
    gs13, gs2 = (torch.nn.functional.pad(as_stock(weights[k][sl].float()), (0, 64 - count)) for k in ("w13_gs", "w2_gs"))
    rep_t = torch.tensor([*rep, 0], dtype=_i32, device=dev)
    nw1 = as_stock(1.0 + weights["post_norm_w"].float())
    ctr = torch.zeros(CTR_WORDS, dtype=_i32, device=dev)
    ykz = torch.zeros(2 * 256 * H, dtype=_f32, device=dev)
    inter, xs, ypart, yh, ssq, scr = work[:6]
    inter_ptr, xs_ptr, ypart_ptr, ykz_ptr = inter.data_ptr(), xs.data_ptr(), ypart.data_ptr(), ykz.data_ptr()
    shared = dict(local_start=start, gs13=gs13.data_ptr(), gs2=gs2.data_ptr(), nw1=nw1.data_ptr())
    shared.update(wc13=wc13.data_ptr(), wc2=wc2.data_ptr())
    decode = dict(shared, inter=inter_ptr, ctr=ctr.data_ptr(), yh=yh.data_ptr(), ssq=ssq.data_ptr(), scr=scr.data_ptr())
    p_base = _ParamsBaseC(**decode)
    argv_base = (ctypes.c_void_p * 1)(ctypes.addressof(p_base))
    p_pre = _PrefillParamsC(**shared, rep=rep_t.data_ptr(), nrep=len(rep))
    argv_pre = (ctypes.c_void_p * 1)(ctypes.addressof(p_pre))
    fn_table = {}
    for kc in cfgs:
        smem = _smem_bytes(kc[0], kc[1], kc[3], kc[4], s6)
        fn_table[kc] = (
            mod.func(_name(kc), smem), smem, ykz_ptr if kc[0] == 4 else ypart_ptr, inter_ptr if kc[1] < 4 else xs_ptr)
    m_table = tuple((None, 0, 0, 0) if m == 0 else fn_table[_kernel_cfg(m, s6)] for m in range(MAX_M + 1))
    p_ar = argv_ar = ar_m_table = None
    if ar_mod is not None:
        p_ar = _ParamsArC(**decode)
        argv_ar = (ctypes.c_void_p * 1)(ctypes.addressof(p_ar))
        ar_fn = {kc: ar_mod.func(_name(kc), fn_table[kc][1]) for kc in cfgs}
        ar_m_table = tuple(((None, 0, 0, 0) if m == 0
                else (ar_fn[(kc := _kernel_cfg(m, s6))], fn_table[kc][1], fn_table[kc][2], fn_table[kc][3]))
            for m in range(MAX_M + 1))
    return {"start": start, "dev_idx": dev.index if dev.index is not None else torch.cuda.current_device(), "sms": sms,
        "fast": fast, "s6": s6, "wc13": wc13, "wc2": wc2, "gs13": gs13, "gs2": gs2, "rep": rep_t, "nw1": nw1,
        "ctr": ctr, "ykz": ykz, "mod": mod, "ar_mod": ar_mod, "work": work, "ids_pad2": ids_pad2,
        "x_norm_ptr": work[8].data_ptr(), "x_pad2_ptr": work[9].data_ptr(), "ids_pad2_ptr": ids_pad2.data_ptr(),
        "tw_pad2_ptr": work[11].data_ptr(), "p_base": p_base, "p_base_addr": ctypes.addressof(p_base),
        "argv_base": argv_base, "argv_base_addr": ctypes.addressof(argv_base), "p_pre": p_pre, "argv_pre": argv_pre,
        "argv_pre_addr": ctypes.addressof(argv_pre), "p_fns": p_fns, "psmem": psmem, "m_table": m_table, "p_ar": p_ar,
        "argv_ar": argv_ar, "argv_ar_addr": 0 if argv_ar is None else ctypes.addressof(argv_ar),
        "ar_m_table": ar_m_table, "_ar_ws_key": None}


_STATIC_WORK = {}
_INTER_MAX = max(
    (NLOCAL + (b_m * TOPK + 8 * nt - 1) // (8 * nt)) * (16 // (8 // rw)) * (8 * nt) * (512 * (8 // rw) + 16) // 2
    for b_m, (rw, nt, _) in BUCKETS)


def _static_work(dev, sms=None):
    key = (dev.type, dev.index)
    w = _STATIC_WORK.get(key)
    if w is None:
        if sms is None:
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
        inter = torch.empty(_INTER_MAX, dtype=_bf16, device=dev)
        xs = torch.empty(_INTER_MAX, dtype=_bf16, device=dev)
        ypart = torch.empty((1, MAX_M * TOPK, H), dtype=_f32, device=dev)
        yh = torch.empty((MAX_M * TOPK, H), dtype=_bf16, device=dev)
        ssq = torch.empty(MAX_M * TOPK * 64, dtype=_f32, device=dev)
        scr = torch.empty(sms * 128 * 1040 // 4, dtype=_i32, device=dev)
        prefill_meta = torch.zeros(PREFILL_META_INTS, dtype=_i32, device=dev)
        prefill_buf = torch.empty(PREFILL_BUF_BYTES, dtype=torch.uint8, device=dev)
        x_norm = torch.empty((MAX_M, H), dtype=_bf16, device=dev)
        x_pad2 = torch.zeros((2, H), dtype=_bf16, device=dev)
        ids_pad2 = torch.empty((2, TOPK), dtype=_i32, device=dev)
        tw_pad2 = torch.zeros((2, TOPK), dtype=_f32, device=dev)
        w = (inter, xs, ypart, yh, ssq, scr, prefill_meta, prefill_buf, x_norm, x_pad2, ids_pad2, tw_pad2)
        _STATIC_WORK[key] = w
    return w


_bf16 = torch.bfloat16
_i32 = torch.int32
_f32 = torch.float32
_P_HEAD = struct.Struct("<3Qi").pack_into
_P_YPO = struct.Struct("<2Q").pack_into
_P_PMX = struct.Struct("<i4xQ").pack_into
_P_PRE_TAIL = struct.Struct("<6Q4i").pack_into


def _launch(state, M, x_ptr, ids_ptr, tw_ptr, out_ptr, ar_workspace=None):
    ar = ar_workspace is not None
    if ar and state["ar_m_table"] is None:
        raise ValueError(f"fused AR launch unavailable for M={M}")
    fn, smem, yp, xs_p = state["ar_m_table" if ar else "m_table"][M]
    p = state["p_ar" if ar else "p_base"]
    _P_HEAD(p, 0, x_ptr, ids_ptr, tw_ptr, M)
    _P_YPO(p, 64, yp, out_ptr)
    _P_PMX(p, 88, M * TOPK, xs_p)
    if ar:
        ctr_ptr = ar_workspace.counter.data_ptr()
        ws_key = (id(ar_workspace), ctr_ptr)
        if state.get("_ar_ws_key") != ws_key:
            w = int(ar_workspace.world_size)
            p.ar_world, p.ar_rank = w, int(ar_workspace.rank)
            p.ar_mc, p.ar_nc, p.ar_slot_u32 = (
                int(bool(ar_workspace.multicast)), int(ar_workspace.controller_count), int(ar_workspace.slot_bytes // 4))
            p.ar_ctr, p.ar_mc_ptr = ctr_ptr, int(ar_workspace.multicast_ptr or 0)
            peers = ar_workspace.peers
            for i in range(8):
                p.ar_peers[i] = peers[i].data_ptr() if i < w else 0
            state["_ar_ws_key"] = ws_key
    state["ar_mod" if ar else "mod"].launch_pdl(fn, state["sms"], 384, smem, state["argv_ar_addr" if ar else "argv_base_addr"])


# Eager callers that must not wait for the GPU (an eager region between graph segments) launch the captured
# graph's static tile count; the tiles past the real count exit early, as in every captured prefill graph.
STATIC_GRID = False


@contextlib.contextmanager
def static_grid():
    global STATIC_GRID
    prior, STATIC_GRID = STATIC_GRID, True
    try:
        yield
    finally:
        STATIC_GRID = prior


def _launch_prefill(state, M, x_ptr, ids_ptr, tw_ptr, out_slice, work):
    sms, mod = state["sms"], state["mod"]
    f_cnt, f_pfx, f_sct, f_g1, f_g2, f_cmb = state["p_fns"]
    p_pre, argv_pre_addr, psmem = state["p_pre"], state["argv_pre_addr"], state["psmem"]
    prefill_meta, prefill_buf = work[6], work[7]
    meta_ptr, buf_ptr, out_ptr = prefill_meta.data_ptr(), prefill_buf.data_ptr(), out_slice.data_ptr()
    _P_HEAD(p_pre, 0, x_ptr, ids_ptr, tw_ptr, M)
    _P_PRE_TAIL(p_pre, 72, 0, 0, 0, 0, out_ptr, meta_ptr, 0, 0, 0, 0)
    grid_tok = min((M + 255) // 256, sms * 4)
    mod.launch_pdl(f_cnt, grid_tok, 256, 0, argv_pre_addr)
    mod.launch_pdl(f_pfx, 1, 256, 0, argv_pre_addr)
    mod.launch_pdl(f_sct, grid_tok, 256, 0, argv_pre_addr)
    cap_1, worst = PREFILL_BUF_BYTES // (2 * PREFILL_TILE_BYTES), 36 + (M * TOPK) // 64
    capturing = torch.cuda.is_current_stream_capturing() or STATIC_GRID
    total_tiles = worst if capturing else int(prefill_meta[131].item())
    if not capturing and total_tiles == 0:
        out_slice.zero_()
        return
    if worst <= cap_1:
        cap0, cap, out_fp32_ptr = cap_1, 1, 0
    else:
        # The tiles may need several groups: FP32 partial sums then live at the end of the buffer and the
        # rest holds one group's xs/inter tiles. The first group can still use the whole buffer for
        # xs/inter, because the partial sums are first written by its combine; only its yh rows (64 * H bf16
        # per tile, at the start of the buffer) have to end below them. A typical tile count is then one
        # group that never touches the partial sums, however large the worst case of a captured graph is.
        avail = (PREFILL_BUF_BYTES - M * H * 4) & ~15
        cap = avail // (2 * PREFILL_TILE_BYTES)
        cap0, out_fp32_ptr = min(cap_1, avail // (64 * H * 2)), buf_ptr + avail
    n_groups = 1 + max(0, total_tiles - cap0 + cap - 1) // cap
    grid_c, t_start = min(M, sms * 4), 0
    for g in range(n_groups):
        n = cap0 if g == 0 else cap
        t_end = min(total_tiles, t_start + n)
        inter_ptr = buf_ptr + n * PREFILL_TILE_BYTES
        _P_PRE_TAIL(
            p_pre, 72, buf_ptr, inter_ptr, buf_ptr, out_fp32_ptr, out_ptr, meta_ptr, t_start, t_end, g, n_groups
        )
        mod.launch_pdl(f_g1, sms, 384, psmem, argv_pre_addr)
        mod.launch_pdl(f_g2, sms, 384, psmem, argv_pre_addr)
        mod.launch_pdl(f_cmb, grid_c, 256, 0, argv_pre_addr)
        t_start = t_end


def kernel_fn_fast(x, ids, tw, state, ar_workspace=None, out=None):
    if not x.is_contiguous():
        x = x.contiguous()
    if ids.dtype != _i32 or not ids.is_contiguous():
        ids = ids.to(_i32).contiguous()
    if tw.dtype != _f32 or not tw.is_contiguous():
        tw = tw.to(_f32).contiguous()
    M, dev = x.size(0), x.device
    work = state["work"]
    if M == 1:
        if ar_workspace is not None and ar_workspace.max_tokens < 2:
            raise ValueError("M=1 AR requires max_tokens >= 2")
        x_pad2, ids_pad2, tw_pad2 = work[9], state["ids_pad2"], work[11]
        x_pad2[0].copy_(x[0])
        ids_pad2[0].copy_(ids[0])
        tw_pad2[0].copy_(tw[0])
        out = torch.empty((2, H), dtype=_bf16, device=dev)
        _launch(state, 2, state["x_pad2_ptr"], state["ids_pad2_ptr"], state["tw_pad2_ptr"], out.data_ptr(), ar_workspace)
        return out[:1]
    if out is None:
        out = torch.empty((M, H), dtype=_bf16, device=dev)
    if M == 0:
        return out
    if ar_workspace is not None:
        if M > min(MAX_M, ar_workspace.max_tokens):
            raise ValueError(f"AR M={M} > {min(MAX_M, ar_workspace.max_tokens)}")
        _launch(state, M, x.data_ptr(), ids.data_ptr(), tw.data_ptr(), out.data_ptr(), ar_workspace)
        return out
    if M > MAX_M:
        for a in range(0, M, MAX_PREFILL_M):
            m = min(MAX_PREFILL_M, M - a)
            _launch_prefill(state, m, x.data_ptr() + a * H * 2, ids.data_ptr() + a * TOPK * 4,
                tw.data_ptr() + a * TOPK * 4, out[a : a + m], work)
        return out
    _launch(state, M, x.data_ptr(), ids.data_ptr(), tw.data_ptr(), out.data_ptr())
    return out


def kernel_fn_norm_and_run(x, ids, tw, state, pre_expert_norm, ar_workspace=None, out=None):
    if (pre_expert_norm is not None
        and not (pre_expert_norm._forward_hooks or pre_expert_norm._forward_pre_hooks)
        and (fwd_into := getattr(pre_expert_norm, "forward_into", None)) is not None
        and x.ndim == 2 and 1 <= (M := x.size(0)) <= MAX_M and x.size(1) == H and x.get_device() == state["dev_idx"]
        and x.dtype == _bf16 and x.is_contiguous() and (x.data_ptr() & 15) == 0
        and ids.shape == (M, TOPK) and ids.dtype == _i32 and ids.is_contiguous()
        and tw.shape == (M, TOPK) and tw.dtype == _f32 and tw.is_contiguous()):
        if M == 1:
            if ar_workspace is not None and ar_workspace.max_tokens < 2:
                raise ValueError("M=1 AR requires max_tokens >= 2")
            x_pad2_ptr = state["x_pad2_ptr"]
            if fwd_into(x, x_pad2_ptr, 1):
                state["ids_pad2"][0].copy_(ids[0])
                state["work"][11][0].copy_(tw[0])
                out = x.new_empty((2, H))
                _launch(state, 2, x_pad2_ptr, state["ids_pad2_ptr"], state["tw_pad2_ptr"], out.data_ptr(), ar_workspace)
                return out[:1]
        else:
            if ar_workspace is not None and M > min(MAX_M, ar_workspace.max_tokens):
                raise ValueError(f"AR M={M} > {min(MAX_M, ar_workspace.max_tokens)}")
            x_norm_ptr = state["x_norm_ptr"]
            if fwd_into(x, x_norm_ptr, M):
                out = x.new_empty((M, H))
                _launch(state, M, x_norm_ptr, ids.data_ptr(), tw.data_ptr(), out.data_ptr(), ar_workspace)
                return out
    if pre_expert_norm is not None:
        x = (pre_expert_norm(x) if (pre_expert_norm._forward_hooks or pre_expert_norm._forward_pre_hooks)
            else pre_expert_norm.forward(x))
    return kernel_fn_fast(x, ids, tw, state, ar_workspace, out)
