// MIT License
//
// Copyright (c) 2026 Nathen Fernandes
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Derived from Nathen Fernandes's v18 dense-projection kernels (MIT), by way of team maxgrev's submission v078 to the
// Open Kernel Challenge's muse_bf16_proj problem (muse_bf16_proj/experiments/v078.py, whose header carries the notice
// above). Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): the router kernel alone, its
// one configuration written out, for SGLang's Muse Spark router on SM90; it reads the router's own BF16 hi and lo tensors
// through two TMA maps (no packed copy).
//
// Muse's router logits [m, 256] as stock's MuseSpark1xRouter.forward_split2 forms them: the FP32 weight [256, 8192] split into
// BF16 hi and lo parts, x (BF16) times both with FP32 sums. One launch: a cluster splits K and adds in rank order.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t rr_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void rr_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
#define RR_D8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
RD void rr_mma_32(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
               "}, %16, %17, 1, 1, 1, 0, 0;"
               : RR_D8(0), RR_D8(8)
               : "l"(a), "l"(b));
}
constexpr int S = 16;
constexpr int NR = 64;
constexpr int WB = NR * 128;
template<int BN,int ST> __global__ __launch_bounds__(128) void rr_kernel(const __grid_constant__ CUtensorMap th,
                                                 const __grid_constant__ CUtensorMap tl,
                                                 const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int TM=BN, SB=WB*2+TM*128, OWN=16*BN/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rr_smem(sm), bars=base+ST*SB, bars_end=bars+ST*8, rb=(bars_end+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rr_expect(b,SB);
    rr_tma(d,&th,(kb+i)*64,row,b);
    rr_tma(d+WB,&tl,(kb+i)*64,row,b);
    rr_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==0) {
#pragma unroll
    for(int i=0;i<ST;i++) rr_init(bars+i*8,1);
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
    asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rr_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      for(int h=0;h<BN/32;h++) {
        const uint64_t dx=rr_desc(x+h*4096+q*32),dh=rr_desc(w+q*32),dl=rr_desc(w+WB+q*32);
        rr_mma_32(acc+16*h, dh, dx);
        rr_mma_32(acc+16*h, dl, dx);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+b, wc=row+a;
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
  for(int j=0;j<BN/8;j++) {
    const int v=j*128+tid, dst=v/OWN, local=v%OWN;
    const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    const uint32_t addr=recv+(rank*OWN+local)*16;
    if(dst==rank) *(float4*)(sm+(addr-base))=val;
    else rr_push(rr_map(addr,dst),val,rr_map(rb,dst));
  }
  __syncthreads();
  rr_wait(rb,0);
  for(int t=tid;t<OWN;t+=128) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int r=0;r<S;r++) rr_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
    emit(rank*OWN+t,sum);
  }
}
typedef CUresult (*RR_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rr_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box) {
  static RR_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template<int BN,int ST> int rr_go(int64_t hi,int64_t lo,int64_t x,int64_t out,int m,int64_t stream) {
  constexpr int TM=BN, bytes=ST*(2*NR+TM)*128+ST*8+48+64*BN*4;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(rr_kernel<BN,ST>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(rr_kernel<BN,ST>,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  cfg.attrs=attr;cfg.numAttrs=1;
  CUtensorMap th,tl,tx;
  int e=rr_map_host(&th,hi,8192,256,NR);if(e)return e;
  e=rr_map_host(&tl,lo,8192,256,NR);if(e)return e;
  e=rr_map_host(&tx,x,8192,m,TM);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,rr_kernel<BN,ST>,th,tl,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
#define RR_G(b,s) rr_go<b,s>(hi,lo,x,out,m,stream)
int rr_launch(int64_t hi,int64_t lo,int64_t x,int64_t out,int m,int64_t stream) { return m<33?RR_G(32,8):m<104?RR_G(32,4):m<193?RR_G(64,4):RR_G(96,3); }
