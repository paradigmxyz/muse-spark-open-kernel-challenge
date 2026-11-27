"""Register-fed GEMV kernels for the Muse Spark dense projections. They read the model's own BF16 weights (the FP32 router weight for the router);
nothing is repacked or copied. Rows r and r+8 of a 16-row tile are loaded 2 x 16 B per thread, and the 16 columns a thread owns in a 64-column
unit are the same 16 columns of x it loads, so the K order inside the MMA differs from the stock GEMM only by a permutation."""
import hashlib

import torch
from torch.utils.cpp_extension import load_inline

_NOTICE_LINES = [
    'Router and register-fed GEMV kernels adapted from Nathen Fernandes, muse-bf16-proj',
    'commit 86aff75e6aca72511bf9b41b6dc190bf1e763373 (https://github.com/NathenFernandes/muse-bf16-proj).',
    '',
    'MIT License',
    'Copyright (c) 2026 Nathen Fernandes',
    'Permission is hereby granted, free of charge, to any person obtaining a copy',
    'of this software and associated documentation files (the "Software"), to deal',
    'in the Software without restriction, including without limitation the rights',
    'to use, copy, modify, merge, publish, distribute, sublicense, and/or sell',
    'copies of the Software, and to permit persons to whom the Software is',
    'furnished to do so, subject to the following conditions:',
    'The above copyright notice and this permission notice shall be included in all',
    'copies or substantial portions of the Software.',
    'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR',
    'IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,',
    'FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE',
    'AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER',
    'LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,',
    'OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE',
    'SOFTWARE.',
]
_NOTICE = "\n".join(_NOTICE_LINES) + "\n"

# projection -> ((first m, last m, kernel instance), ...). Instances are the cases of r20_launch; "unpooler_slice" is this rank's 1024 rows.
ROUTES = {
    'qkv_gate': ((1, 16, 14), (17, 32, 16)),
    'o': ((1, 16, 24),),
    'pooler': ((1, 8, 4), (9, 32, 34)),
    'unpooler_slice': ((1, 8, 12),),
}
# router: m = 1 reads the FP32 weight (exact products); the BF16 hi + lo split with FP32 accumulation (the stock split GEMM) serves ROUTER_TAIL_MS.
ROUTER_TAIL_MS = (9, 32)
_FUNCS = ["r20_launch", "rr_scalar", "routertail_small"]
_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int r20_launch(int, int64_t, int64_t, int64_t, int, int64_t);
int rr_scalar(int64_t, int64_t, int64_t, int, int64_t, int);
int routertail_small(int64_t, int64_t, int64_t, int, int, int, int64_t, int);
"""
_CUDA = r'''#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 routertail_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}

// The router weight split of the stock path: hi = bf16(w), lo = bf16(w - hi), packed as two BF16 (first value in the low half).
RD uint32_t rt_bits(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
RD uint32_t rt_bf2(float a, float b) { return rt_bits(__floats2bfloat162_rn(a, b)); }
RD uint32_t rt_res(float a, float b, uint32_t hi) {
  const __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&hi);
  return rt_bits(__floats2bfloat162_rn(a - __low2float(h), b - __high2float(h)));
}
template<int MT,int S,int WK,int CM=0>
__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const float* wf,const __nv_bfloat16* x,float* out,int m_) {
  const int m=CM?CM:m_;
  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=reinterpret_cast<const int4*>(wf+(size_t)(row+(lane>>2)+8*(j>>2))*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16)+(j&3);
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int q=0;q<4;q++) {
      const int4 r0=w[k][q],r1=w[k][q+4];
      const float a0=__int_as_float(r0.x),a1=__int_as_float(r0.y),a2=__int_as_float(r0.z),a3=__int_as_float(r0.w);
      const float b0=__int_as_float(r1.x),b1=__int_as_float(r1.y),b2=__int_as_float(r1.z),b3=__int_as_float(r1.w);
      const uint32_t hi[4]={rt_bf2(a0,a1),rt_bf2(b0,b1),rt_bf2(a2,a3),rt_bf2(b2,b3)};
      const uint32_t lo[4]={rt_res(a0,a1,hi[0]),rt_res(b0,b1,hi[1]),rt_res(a2,a3,hi[2]),rt_res(b2,b3,hi[3])};
#pragma unroll
      for(int n=0;n<MT;n++) {
        const uint4 u=xx[k][n][q>>1];
        const uint32_t xb0=(q&1)?u.z:u.x,xb1=(q&1)?u.w:u.y;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     :"+f"(c[0][n][0]),"+f"(c[0][n][1]),"+f"(c[0][n][2]),"+f"(c[0][n][3]):"r"(hi[0]),"r"(hi[1]),"r"(hi[2]),"r"(hi[3]),"r"(xb0),"r"(xb1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     :"+f"(c[1][n][0]),"+f"(c[1][n][1]),"+f"(c[1][n][2]),"+f"(c[1][n][3]):"r"(lo[0]),"r"(lo[1]),"r"(lo[2]),"r"(lo[3]),"r"(xb0),"r"(xb1));
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    routertail_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }

}

template<int MT,int S,int WK,int CM=0>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=routertail_small_kernel<MT,S,WK,CM>;
  constexpr int bytes=(S*1/4+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=24)return routertail_small_t<3,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8)
return -99;
}



template<int M, int NT, int ST>
__global__ void rr_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m_) {
  constexpr int m=1;
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int rr_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rr_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}

// ---- r20 flat register-fed GEMV: a stripped port of the public small-m kernel (see notice) ----
#define R20D __device__ __forceinline__
R20D int4 r20_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
R20D uint4 r20_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
R20D void r20_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __noinline__ void r20_never(void* p) { asm volatile("trap;"); }
// Never taken, but the assembler cannot prove it: ends the basic block so loads issue where written.
R20D void r20_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %1;" : "=r"(t) : "r"(m));
  if (t >> 31) r20_never(p);
}
R20D uint32_t r20_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
R20D uint32_t r20_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
R20D uint32_t r20_mapa(uint32_t a, uint32_t rank) { uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
R20D void r20_bar_init(uint32_t bar, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(c) : "memory"); }
R20D void r20_bar_expect(uint32_t bar, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory"); }
R20D void r20_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
R20D void r20_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
R20D void r20_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
R20D void r20_push4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
R20D void r20_bar_wait(uint32_t bar) {
  asm volatile("{ .reg .pred p; r20w: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra r20w; }" ::"r"(bar) : "memory");
}
R20D void r20_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
template <class Emit>
R20D void r20_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) r20_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
// A fragments of one 16x64 unit from rows r and r+8 (cur[l]: l & 1 selects the row, l >> 1 the 16 B half of the thread's 16 columns).
R20D void r20_decode(const int4 (&w)[4], uint32_t (&A)[16]) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int4 lo = w[(q >> 1) * 2], hi = w[(q >> 1) * 2 + 1];
    A[4 * q] = (q & 1) ? lo.z : lo.x; A[4 * q + 1] = (q & 1) ? hi.z : hi.x;
    A[4 * q + 2] = (q & 1) ? lo.w : lo.y; A[4 * q + 3] = (q & 1) ? hi.w : hi.y;
  }
}

// MT n8 token tiles; ST register units in flight; RED 0 CTA-local, 2 push to cluster rank 0, 5 push to per-output owners.
// OPT: 1 reduction setup after the first loads, 2 x loaded at use, 4 no order points, 8 owner reduction in full slots, 32 next unit loads before x, 64 stage next weights before decode. CM: m known at compile time.
// CP > 0: weights arrive through CP stages of cp.async into shared memory rather than register loads.
template <int MT, int ST, int RED, int NTMAX, int N, int K, int WR, int WK, int KU, int S, int OPT, int CP, int BMIN, int CM>
__global__ void __launch_bounds__(NTMAX) r20_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int m_arg) {
  const int m = CM ? CM : m_arg;
  constexpr int NL = 4, NW = WR * WK, NT = NW * 32, GX = N / (WR * 16), G = GX * S * NW;
  constexpr bool PUSH = RED == 2 || RED == 5;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp % WR, wk = warp / WR;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int TV = min(4 * MT, (m + 1) >> 1);
  const int rawbytes = CP * NW * NL * 512;
  const uint32_t bar = r20_smem(&s_bar);
  uint32_t rank = 0;
  auto setup = [&]() {
    if constexpr (PUSH) {
      rank = r20_rank();
      if constexpr (RED == 5) {
        if (tid == 0) r20_bar_init(bar, 1);
        __syncthreads();
        if (tid == 0) {
          r20_bar_expect(bar, (OPT & 8) ? (uint32_t)(S - 1) * NW * MT * 512u / S : (uint32_t)(S - 1) * NW * TV * 128u / S);
          r20_fence_init();
        }
      } else if (rank == 0 && tid == 0) {
        r20_bar_init(bar, 1);
        r20_bar_expect(bar, (uint32_t)(S - 1) * NW * TV * 128u);
        r20_fence_init();
      }
      r20_cl_arrive();
    }
  };
  if constexpr (!(OPT & 1)) setup();
  const int4* wq = wp + (size_t)((blockIdx.x * WR + wr) * 16 + (lane >> 2)) * (K / 8) + (size_t)c0 * 8 + (lane & 3) * 2;
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  int4* rawring = reinterpret_cast<int4*>(smem);
  auto stage_weights = [&](int slot, int si) {
    if constexpr (CP > 0) {
      if (si < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = r20_smem(rawring + ((slot * NW + warp) * NL + l) * 32 + lane);
          const int4* src = wq + (size_t)si * 8 + (l & 1) * K + (l >> 1);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage_weights(q, q);
  int4 w[ST][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][l] = r20_ldw(wq + (size_t)s * 8 + (l & 1) * K + (l >> 1));
    if constexpr (!(OPT & 2)) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = r20_ldx(xp);
        xv[slot][n][1] = r20_ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  if constexpr (!(OPT & 4)) r20_order_point(m_arg, out);
  if constexpr (OPT & 1) setup();
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      int4 cur[NL];
#pragma unroll
      for (int l = 0; l < NL; ++l) cur[l] = w[s][l];
      if constexpr (OPT & 32) { if (si + ST < KU) load(s, si + ST); }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        if constexpr (OPT & 2) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          const uint4 u = r20_ldx(xp), v = r20_ldx(xp + 8);
          b[n][0] = u.x; b[n][1] = u.y; b[n][2] = u.z; b[n][3] = u.w;
          b[n][4] = v.x; b[n][5] = v.y; b[n][6] = v.z; b[n][7] = v.w;
          if constexpr (!(OPT & 4)) r20_order_point(m_arg, out);
        } else {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
      }
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t src = r20_smem(rawring + (((si % CP) * NW + warp) * NL + l) * 32 + lane);
          int4& v = cur[l];
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(src) : "memory");
        }
      }
      if constexpr (OPT & 64) stage_weights(si % CP, si + CP);
      uint32_t A[16];
      r20_decode(cur, A);
      if constexpr (CP > 0 && !(OPT & 64)) stage_weights(si % CP, si + CP);
      if constexpr (!(OPT & 32)) { if (si + ST < KU) load(s, si + ST); }
      if constexpr (!(OPT & 4)) r20_order_point(m_arg, out);
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) r20_mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  const int RB = WR * 16, row0 = blockIdx.x * RB, rt0 = blockIdx.x * WR + wr;
  if constexpr (RED == 0 && WK == 1) {
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = n * 8 + 2 * (lane & 3) + (c & 1), row = rt0 * 16 + (lane >> 2) + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(acc[n][c]);
      }
    return;
  } else {
    auto emit_full = [&](int idx, float4 v) {
      const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = n * 8 + 2 * (ln & 3) + (c & 1), row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    };
    auto emit_compact = [&](int idx, float4 v) {
      const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 2 * t + (c & 1), row = row0 + tile * 16 + g + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    };
    if constexpr (RED == 0) {
      float4* part = reinterpret_cast<float4*>(smem + rawbytes);
      const int NI = WR * MT * 32;
#pragma unroll
      for (int n = 0; n < MT; ++n)
        part[((size_t)warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
      __syncthreads();
      r20_reduce(part, NI, WK, NI, tid, NT, emit_full);
    } else if constexpr (RED == 2) {
      const int NIc = WR * TV * 8, t = lane & 3, g = lane >> 2;
      float4* recv = reinterpret_cast<float4*>(smem);
      r20_cl_wait();
      if (t < TV) {
        const uint32_t rbar = r20_mapa(bar, 0);
        const int idx = (wr * TV + t) * 8 + g;
        float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
        const float4 v = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        if (rank == 0) *dst = v;
        else r20_push4(r20_mapa(r20_smem(dst), 0), v, rbar);
      }
      if (rank != 0) return;
      __syncthreads();
      r20_bar_wait(bar);
      r20_reduce(recv, NIc, S * WK, NIc, tid, NT, emit_compact);
    } else if constexpr (OPT & 8) {
      const int NI = WR * MT * 32, OWN = NI / S;
      float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
      r20_cl_wait();
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const int gi = (wr * MT + n) * 32 + lane, owner = gi / OWN, local = gi % OWN;
        float4* dst = recv + (size_t)(rank * WK + wk) * OWN + local;
        const float4 v = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        if ((int)rank == owner) *dst = v;
        else r20_push4(r20_mapa(r20_smem(dst), owner), v, r20_mapa(bar, owner));
      }
      __syncthreads();
      r20_bar_wait(bar);
      r20_reduce(recv, OWN, S * WK, OWN, tid, NT, [&](int idx, float4 v) { emit_full((int)rank * OWN + idx, v); });
    } else {
      const int NIc = WR * TV * 8, OWN = NIc / S, t = lane & 3, g = lane >> 2;
      float4* recv = reinterpret_cast<float4*>(smem);
      r20_cl_wait();
      if (t < TV) {
        const int idx = (wr * TV + t) * 8 + g, owner = idx / OWN, local = idx % OWN;
        float4* dst = recv + (size_t)(rank * WK + wk) * OWN + local;
        const float4 v = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        if ((int)rank == owner) *dst = v;
        else r20_push4(r20_mapa(r20_smem(dst), owner), v, r20_mapa(bar, owner));
      }
      __syncthreads();
      r20_bar_wait(bar);
      r20_reduce(recv, OWN, S * WK, OWN, tid, NT, [&](int idx, float4 v) { emit_compact((int)rank * OWN + idx, v); });
    }
  }
}

template <int MT, int ST, int RED, int NTMAX, int N, int K, int WR, int WK, int KU, int S, int OPT, int CP, int BMIN, int CM>
__global__ void __launch_bounds__(NTMAX, BMIN) r20_gemvb(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int m_arg) {
  const int m = CM ? CM : m_arg;
  constexpr int NL = 4, NW = WR * WK, NT = NW * 32, GX = N / (WR * 16), G = GX * S * NW;
  constexpr bool PUSH = RED == 2 || RED == 5;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp % WR, wk = warp / WR;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int TV = min(4 * MT, (m + 1) >> 1);
  const int rawbytes = CP * NW * NL * 512;
  const uint32_t bar = r20_smem(&s_bar);
  uint32_t rank = 0;
  auto setup = [&]() {
    if constexpr (PUSH) {
      rank = r20_rank();
      if constexpr (RED == 5) {
        if (tid == 0) r20_bar_init(bar, 1);
        __syncthreads();
        if (tid == 0) {
          r20_bar_expect(bar, (OPT & 8) ? (uint32_t)(S - 1) * NW * MT * 512u / S : (uint32_t)(S - 1) * NW * TV * 128u / S);
          r20_fence_init();
        }
      } else if (rank == 0 && tid == 0) {
        r20_bar_init(bar, 1);
        r20_bar_expect(bar, (uint32_t)(S - 1) * NW * TV * 128u);
        r20_fence_init();
      }
      r20_cl_arrive();
    }
  };
  if constexpr (!(OPT & 1)) setup();
  const int4* wq = wp + (size_t)((blockIdx.x * WR + wr) * 16 + (lane >> 2)) * (K / 8) + (size_t)c0 * 8 + (lane & 3) * 2;
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  int4* rawring = reinterpret_cast<int4*>(smem);
  auto stage_weights = [&](int slot, int si) {
    if constexpr (CP > 0) {
      if (si < KU) {
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = r20_smem(rawring + ((slot * NW + warp) * NL + l) * 32 + lane);
          const int4* src = wq + (size_t)si * 8 + (l & 1) * K + (l >> 1);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage_weights(q, q);
  int4 w[ST][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][l] = r20_ldw(wq + (size_t)s * 8 + (l & 1) * K + (l >> 1));
    if constexpr (!(OPT & 2)) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = r20_ldx(xp);
        xv[slot][n][1] = r20_ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  if constexpr (!(OPT & 4)) r20_order_point(m_arg, out);
  if constexpr (OPT & 1) setup();
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      int4 cur[NL];
#pragma unroll
      for (int l = 0; l < NL; ++l) cur[l] = w[s][l];
      if constexpr (OPT & 32) { if (si + ST < KU) load(s, si + ST); }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        if constexpr (OPT & 2) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          const uint4 u = r20_ldx(xp), v = r20_ldx(xp + 8);
          b[n][0] = u.x; b[n][1] = u.y; b[n][2] = u.z; b[n][3] = u.w;
          b[n][4] = v.x; b[n][5] = v.y; b[n][6] = v.z; b[n][7] = v.w;
          if constexpr (!(OPT & 4)) r20_order_point(m_arg, out);
        } else {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
      }
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t src = r20_smem(rawring + (((si % CP) * NW + warp) * NL + l) * 32 + lane);
          int4& v = cur[l];
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(src) : "memory");
        }
      }
      if constexpr (OPT & 64) stage_weights(si % CP, si + CP);
      uint32_t A[16];
      r20_decode(cur, A);
      if constexpr (CP > 0 && !(OPT & 64)) stage_weights(si % CP, si + CP);
      if constexpr (!(OPT & 32)) { if (si + ST < KU) load(s, si + ST); }
      if constexpr (!(OPT & 4)) r20_order_point(m_arg, out);
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) r20_mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  const int RB = WR * 16, row0 = blockIdx.x * RB, rt0 = blockIdx.x * WR + wr;
  if constexpr (RED == 0 && WK == 1) {
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = n * 8 + 2 * (lane & 3) + (c & 1), row = rt0 * 16 + (lane >> 2) + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(acc[n][c]);
      }
    return;
  } else {
    auto emit_full = [&](int idx, float4 v) {
      const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = n * 8 + 2 * (ln & 3) + (c & 1), row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    };
    auto emit_compact = [&](int idx, float4 v) {
      const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int tok = 2 * t + (c & 1), row = row0 + tile * 16 + g + 8 * (c >> 1);
        if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
      }
    };
    if constexpr (RED == 0) {
      float4* part = reinterpret_cast<float4*>(smem + rawbytes);
      const int NI = WR * MT * 32;
#pragma unroll
      for (int n = 0; n < MT; ++n)
        part[((size_t)warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
      __syncthreads();
      r20_reduce(part, NI, WK, NI, tid, NT, emit_full);
    } else if constexpr (RED == 2) {
      const int NIc = WR * TV * 8, t = lane & 3, g = lane >> 2;
      float4* recv = reinterpret_cast<float4*>(smem);
      r20_cl_wait();
      if (t < TV) {
        const uint32_t rbar = r20_mapa(bar, 0);
        const int idx = (wr * TV + t) * 8 + g;
        float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
        const float4 v = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        if (rank == 0) *dst = v;
        else r20_push4(r20_mapa(r20_smem(dst), 0), v, rbar);
      }
      if (rank != 0) return;
      __syncthreads();
      r20_bar_wait(bar);
      r20_reduce(recv, NIc, S * WK, NIc, tid, NT, emit_compact);
    } else if constexpr (OPT & 8) {
      const int NI = WR * MT * 32, OWN = NI / S;
      float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
      r20_cl_wait();
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const int gi = (wr * MT + n) * 32 + lane, owner = gi / OWN, local = gi % OWN;
        float4* dst = recv + (size_t)(rank * WK + wk) * OWN + local;
        const float4 v = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        if ((int)rank == owner) *dst = v;
        else r20_push4(r20_mapa(r20_smem(dst), owner), v, r20_mapa(bar, owner));
      }
      __syncthreads();
      r20_bar_wait(bar);
      r20_reduce(recv, OWN, S * WK, OWN, tid, NT, [&](int idx, float4 v) { emit_full((int)rank * OWN + idx, v); });
    } else {
      const int NIc = WR * TV * 8, OWN = NIc / S, t = lane & 3, g = lane >> 2;
      float4* recv = reinterpret_cast<float4*>(smem);
      r20_cl_wait();
      if (t < TV) {
        const int idx = (wr * TV + t) * 8 + g, owner = idx / OWN, local = idx % OWN;
        float4* dst = recv + (size_t)(rank * WK + wk) * OWN + local;
        const float4 v = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        if ((int)rank == owner) *dst = v;
        else r20_push4(r20_mapa(r20_smem(dst), owner), v, r20_mapa(bar, owner));
      }
      __syncthreads();
      r20_bar_wait(bar);
      r20_reduce(recv, OWN, S * WK, OWN, tid, NT, [&](int idx, float4 v) { emit_compact((int)rank * OWN + idx, v); });
    }
  }
}

static int r20_dyn_max() {
  static int v = -1;
  if (v < 0) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev); }
  return v;
}
template <int MT, int ST, int RED, int NTMAX, int N, int K, int WR, int WK, int KU, int S, int OPT, int CP, int BMIN, int CM>
static int r20_launch_t(int64_t wp, int64_t x, int64_t out, int m, int64_t stream) {
  auto kern = [] {
    if constexpr (BMIN == 0) return r20_gemv<MT, ST, RED, NTMAX, N, K, WR, WK, KU, S, OPT, CP, BMIN, CM>;
    else return r20_gemvb<MT, ST, RED, NTMAX, N, K, WR, WK, KU, S, OPT, CP, BMIN, CM>;
  }();
  constexpr int NW = WR * WK, NT = NW * 32, RB = WR * 16;
  static_assert(RED != 2 || MT == 1);
  static_assert(NT <= NTMAX && N % RB == 0 && S * WK * KU * 64 == K && KU % ST == 0 && (CP == 0 || RED == 0));
  if (m < 1 || m > MT * 8 || (CM && m != CM)) return -5;
  const bool cl = RED != 0;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (RED == 0) sm = WK > 1 ? (size_t)NW * MT * 512 : 0;
  else if (RED == 2) sm = (size_t)S * NW * TV * 128;
  else sm = (OPT & 8) ? (size_t)NW * MT * 512 : (size_t)NW * TV * 128;
  sm += (size_t)CP * NW * 4 * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = r20_dyn_max() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(NT, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = S; at[0].val.clusterDim.z = 1;
    lc.attrs = at; lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), m);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int r20_launch(int inst, int64_t wp, int64_t x, int64_t out, int m, int64_t stream) {
  switch (inst) {
    case 4: return r20_launch_t<1,1,0,1024,4096,8192,2,16,8,1,6,0,0,0>(wp, x, out, m, stream);
    case 12: return r20_launch_t<1,2,2,512,1024,4096,1,16,2,2,0,0,0,0>(wp, x, out, m, stream);
    case 14: return r20_launch_t<2,1,5,128,2304,8192,1,4,8,4,10,0,6,0>(wp, x, out, m, stream);
    case 16: return r20_launch_t<4,1,5,128,2304,8192,1,4,8,4,10,0,5,0>(wp, x, out, m, stream);
    case 24: return r20_launch_t<2,1,0,256,8192,1024,2,4,4,1,34,0,0,0>(wp, x, out, m, stream);
    case 34: return r20_launch_t<4,1,5,256,4096,8192,1,8,8,2,10,0,2,0>(wp, x, out, m, stream);
    default: return -99;
  }
}

'''
_EXT = None


def extension():
    global _EXT
    if _EXT is None:
        flags = ["-std=c++20", "-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"]
        tag = hashlib.sha256(_CUDA.encode()).hexdigest()[:14]
        _EXT = load_inline("muse_dense_proj_" + tag, cpp_sources=_CPP, cuda_sources=_CUDA, functions=_FUNCS, extra_cflags=["-std=c++17"],
                           extra_cuda_cflags=flags, no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    return _EXT


def tail_stages() -> int:
    # A 16-CTA cluster does not fit a GPC off Hopper; the same kernel at 8 keeps local tests on the real path.
    return 16 if torch.cuda.get_device_capability()[0] == 9 else 8


def launch(ext, kind, w_ptr, inst, x, out, m) -> int:
    """Launch one route over the weight at w_ptr; returns the kernel's status (0 = launched)."""
    s = torch.cuda.current_stream(x.device).cuda_stream
    if kind == "scalar":
        return ext.rr_scalar(w_ptr, x.data_ptr(), out.data_ptr(), m, s, 0)
    if kind == "tail":
        return ext.routertail_small(w_ptr, x.data_ptr(), out.data_ptr(), m, tail_stages(), 8, s, 0)
    return ext.r20_launch(inst, w_ptr, x.data_ptr(), out.data_ptr(), m, s)


def column_mismatches(ext, kind, w_ptr, inst, want, m, stride=1):
    """Every stride-th column of the weight read through the real kernel (one-hot x, m rows at a time) against the exact values; -1 on a launch failure."""
    n, k = want.shape
    dev = want.device
    idx = torch.arange(0, k, stride, device=dev)
    bad = 0
    for i in range(0, len(idx), m):
        c = idx[i:i + m]
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
        x[torch.arange(len(c), device=dev), c] = 1.0
        out = torch.empty((m, n), dtype=want.dtype, device=dev)
        if launch(ext, kind, w_ptr, inst, x, out, m) != 0:
            return -1
        got, ref = out[:len(c)], want[:, c].T
        bad += int((got != ref).sum()) if want.dtype != torch.float32 else int((~((got - ref).abs() <= 3e-7 * ref.abs())).sum())
    return bad
