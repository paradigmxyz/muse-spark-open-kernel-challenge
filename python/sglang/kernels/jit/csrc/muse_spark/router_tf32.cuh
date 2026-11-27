#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cooperative_groups.h>
namespace sglang{
constexpr int kRanks=8,kWarps=8,kExperts=16,kStepK=16,kTile=kExperts*8;
__device__ __forceinline__ uint32_t to_tf32(float v){
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;":"=r"(r):"f"(v));
  return r;
}
__device__ __forceinline__ float4 load_weight(const float*p){
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(p));
  return v;
}
__device__ __forceinline__ void mma_tf32(float c[4],const uint32_t a[4],uint32_t b0,uint32_t b1){
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
struct RouterTf32Params{
  const float*__restrict__ x;
  const float*__restrict__ w;
  float*__restrict__ out;
  int num_tokens;
  int64_t n;
};
template<int kHidden,bool kUsePDL>__global__ void __launch_bounds__(kWarps*32,1)muse_spark_router_tf32_kernel(const __grid_constant__ RouterTf32Params params){
  using namespace device;
  constexpr int kWarpK=kHidden/(kRanks*kWarps);
  constexpr int kSteps=kWarpK/kStepK;
  namespace cg=cooperative_groups;
  cg::cluster_group cluster=cg::this_cluster();
  const int rank=cluster.block_rank();
  const int warp=threadIdx.x/32;
  const int lane=threadIdx.x%32;
  const int g=lane/4;
  const int t=lane%4;
  const int expert0=blockIdx.y*kExperts;
  const int64_t k0=int64_t(rank*kWarps+warp)*kWarpK+t*4;
  float4 w_lo[kSteps],w_hi[kSteps];
  const float*w_row=params.w+int64_t(expert0+g)*kHidden+k0;
#pragma unroll
  for(int s=0;s<kSteps;++s){
    w_lo[s]=load_weight(w_row+s*kStepK);
    w_hi[s]=load_weight(w_row+8*kHidden+s*kStepK);
  }
  PDLWaitPrimary<kUsePDL>();
  float4 xv[kSteps];
  const bool has_token=g<params.num_tokens;
  const float*x_row=params.x+int64_t(has_token?g:0)*kHidden+k0;
#pragma unroll
  for(int s=0;s<kSteps;++s){
    xv[s]=has_token?*reinterpret_cast<const float4*>(x_row+s*kStepK):make_float4(0.f,0.f,0.f,0.f);
  }
  float c[4]={0.f,0.f,0.f,0.f};
#pragma unroll
  for(int s=0;s<kSteps;++s){
    const uint32_t a0[4]={to_tf32(w_lo[s].x),to_tf32(w_hi[s].x),to_tf32(w_lo[s].y),to_tf32(w_hi[s].y)};
    mma_tf32(c,a0,to_tf32(xv[s].x),to_tf32(xv[s].y));
    const uint32_t a1[4]={to_tf32(w_lo[s].z),to_tf32(w_hi[s].z),to_tf32(w_lo[s].w),to_tf32(w_hi[s].w)};
    mma_tf32(c,a1,to_tf32(xv[s].z),to_tf32(xv[s].w));
  }
  __shared__ __align__(16)float warp_part[kWarps*kTile];
  __shared__ __align__(16)float rank_part[kRanks*kTile];
  *reinterpret_cast<float4*>(warp_part+warp*kTile+lane*4)=make_float4(c[0],c[1],c[2],c[3]);
  __syncthreads();
  if(threadIdx.x<kTile){
    float sum=warp_part[threadIdx.x];
#pragma unroll
    for(int w=1;w<kWarps;++w)sum+=warp_part[w*kTile+threadIdx.x];
    cluster.map_shared_rank(rank_part,0)[rank*kTile+threadIdx.x]=sum;
  }
  cluster.sync();
  if(rank==0&&threadIdx.x<kTile){
    float sum=rank_part[threadIdx.x];
#pragma unroll
    for(int r=1;r<kRanks;++r)sum+=rank_part[r*kTile+threadIdx.x];
    const int frag_lane=threadIdx.x/4,i=threadIdx.x%4;
    const int expert=expert0+frag_lane/4+8*(i/2);
    const int token=2*(frag_lane%4)+i%2;
    if(token<params.num_tokens)params.out[int64_t(token)*params.n+expert]=sum;
  }
  PDLTriggerSecondary<kUsePDL>();
}
template<int kHidden,bool kUsePDL>struct MuseSparkRouterTf32{
  static void run(const tvm::ffi::TensorView x,const tvm::ffi::TensorView w,const tvm::ffi::TensorView out){
    const int64_t n=w.size(0);
    const RouterTf32Params params{
        static_cast<const float*>(x.data_ptr()),static_cast<const float*>(w.data_ptr()),static_cast<float*>(out.data_ptr()),static_cast<int>(x.size(0)),n};
    host::LaunchKernel(dim3(kRanks,n/kExperts),kWarps*32,x.device()).config({.use_pdl=kUsePDL,.cluster_dim=dim3(kRanks,1,1)})(
            muse_spark_router_tf32_kernel<kHidden,kUsePDL>,params);
  }
};
}
