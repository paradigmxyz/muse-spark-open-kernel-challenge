#include "../kvcacheio/hicache_tma.cuh"
#include <cooperative_groups.h>
namespace sglang{
namespace device::ptx{
SGL_DEVICE void wgmma_fence(){
  asm volatile("wgmma.fence.sync.aligned;":::"memory");
}
SGL_DEVICE void wgmma_commit(){
  asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
}
template<int kPending>SGL_DEVICE void wgmma_wait(){
  asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(kPending):"memory");
}
SGL_DEVICE uint64_t wgmma_desc(const void*tile,int byte_offset){
  const uint32_t addr=to_shared(tile)+byte_offset;
  return static_cast<uint64_t>((addr&0x3FFFF)>>4)|(uint64_t{1024>>4}<<32)|(uint64_t{1}<<62);
}
SGL_DEVICE void wgmma_m64n64k16(float*d,uint64_t desc_a,uint64_t desc_b){
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),
        "+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),
        "+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),
        "+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"l"(desc_a),"l"(desc_b));
}
template<int kCount>SGL_DEVICE void pin(float(&acc)[kCount]){
#pragma unroll
  for(int i=0;i<kCount;++i)asm volatile("":"+f"(acc[i])::"memory");
}
}
inline constexpr int kRows=64;
inline constexpr int kBlockK=64;
inline constexpr int kStepK=16;
inline constexpr int kTileTokens=64;
inline constexpr int kBlockTokens=8;
inline constexpr int kMathThreads=128;
inline constexpr int kThreads=kMathThreads+32;
inline constexpr int kWBytes=kRows*kBlockK*sizeof(bf16_t);
template<int kTokenTiles,int kSplit>struct Layout{
  static constexpr int kTokens=kTileTokens*kTokenTiles;
  static constexpr int kXBytes=kTokens*kBlockK*sizeof(bf16_t);
  static constexpr int kStageBytes=kWBytes+kXBytes;
  static constexpr int kStages=kTokenTiles==1?8:kTokenTiles==2?6:4;
  static constexpr int kBlocks=kTokens/kBlockTokens;
  static constexpr int kOwned=(kBlocks+kSplit-1)/kSplit;
  static constexpr int kRingBytes=kStages*kStageBytes;
  static constexpr int kRecvBytes=(kSplit-1)*kOwned*kMathThreads*sizeof(float4);
  static constexpr int kSmemBytes=kRingBytes+kRecvBytes+2*kStages*sizeof(uint64_t);
};
struct Bf16GemmSplitKParams{
  CUtensorMap w_map;
  CUtensorMap x_map;
  bf16_t*__restrict__ out;
  int num_tokens;
  int n;
  int k_blocks;
};
template<int kTokenTiles,int kSplit,bool kUsePDL>__global__ void __launch_bounds__(kThreads,1)
    bf16_gemm_splitk_sm90_kernel(const __grid_constant__ Bf16GemmSplitKParams params){
  using namespace device;
  using L=Layout<kTokenTiles,kSplit>;
  extern __shared__ __align__(1024)uint8_t smem[];
  float4*recv=reinterpret_cast<float4*>(smem+L::kRingBytes);
  uint64_t*full=reinterpret_cast<uint64_t*>(smem+L::kRingBytes+L::kRecvBytes);
  uint64_t*empty=full+L::kStages;
  const int tid=threadIdx.x;
  const int lane=tid%32;
  const int rank=blockIdx.x;
  const int row0=blockIdx.y*kRows;
  const int k_block0=params.k_blocks*rank/kSplit;
  const int num_k_blocks=params.k_blocks*(rank+1)/kSplit-k_block0;
  if(tid==kMathThreads){
#pragma unroll
    for(int s=0;s<L::kStages;++s){
      ptx::mbar_init(full+s,1);
      ptx::mbar_init(empty+s,kMathThreads/32);
    }
    ptx::fence_mbarrier_init();
  }
  __syncthreads();
  float acc[32*kTokenTiles];
#pragma unroll
  for(int i=0;i<32*kTokenTiles;++i)acc[i]=0.f;
  if(tid>=kMathThreads){
    if(tid==kMathThreads){
      const auto load_w=[&](int i){
        ptx::bulk_tensor_2d_g2s(smem+(i%L::kStages)*L::kStageBytes,&params.w_map,(k_block0+i)*kBlockK,row0,full+i%L::kStages);
      };
      const auto load_x=[&](int i){
        ptx::bulk_tensor_2d_g2s(smem+(i%L::kStages)*L::kStageBytes+kWBytes,&params.x_map,(k_block0+i)*kBlockK,0,full+i%L::kStages);
      };
      const int first_pass=num_k_blocks<L::kStages?num_k_blocks:L::kStages;
      for(int i=0;i<first_pass;++i){
        ptx::mbar_arrive_expect_tx(full+i,L::kStageBytes);
        load_w(i);
      }
      PDLWaitPrimary<kUsePDL>();
      for(int i=0;i<first_pass;++i)load_x(i);
      for(int i=first_pass;i<num_k_blocks;++i){
        const int s=i%L::kStages;
        ptx::mbar_wait_parity(empty+s,((i/L::kStages)&1)^1);
        ptx::mbar_arrive_expect_tx(full+s,L::kStageBytes);
        load_w(i);
        load_x(i);
      }
    }
  }else{
#pragma unroll 1
    for(int i=0;i<num_k_blocks;++i){
      const int s=i%L::kStages;
      const uint8_t*w_tile=smem+s*L::kStageBytes;
      ptx::mbar_wait_parity(full+s,(i/L::kStages)&1);
      ptx::pin(acc);
      ptx::wgmma_fence();
#pragma unroll
      for(int step=0;step<kBlockK/kStepK;++step){
        const int offset=step*kStepK*sizeof(bf16_t);
#pragma unroll
        for(int t=0;t<kTokenTiles;++t){
          ptx::wgmma_m64n64k16(acc+32*t,ptx::wgmma_desc(w_tile,offset),ptx::wgmma_desc(w_tile+kWBytes+t*kTileTokens*kBlockK*sizeof(bf16_t),offset));
        }
      }
      ptx::wgmma_commit();
      ptx::wgmma_wait<1>();
      ptx::pin(acc);
      if(i>0&&lane==0)ptx::mbar_arrive(empty+(i-1)%L::kStages);
    }
    ptx::wgmma_wait<0>();
    ptx::pin(acc);
  }
  if constexpr(kSplit>1){
    namespace cg=cooperative_groups;
    cg::cluster_group cluster=cg::this_cluster();
    if(tid<kMathThreads){
#pragma unroll
      for(int b=0;b<L::kBlocks;++b){
        const int owner=b%kSplit;
        if(owner!=rank){
          const int sender=rank-(rank>owner);
          cluster.map_shared_rank(recv,owner)[(sender*L::kOwned+b/kSplit)*kMathThreads+tid]=make_float4(acc[4*b],acc[4*b+1],acc[4*b+2],acc[4*b+3]);
        }
      }
    }
    cluster.sync();
  }
  if(tid<kMathThreads){
    const int64_t n=params.n;
    bf16_t*out=params.out+row0+(tid/32)*16+lane/4;
#pragma unroll
    for(int b=0;b<L::kBlocks;++b){
      if(b%kSplit!=rank)continue;
      float4 sum=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
      for(int r=0;r<kSplit;++r){
        float4 part=make_float4(acc[4*b],acc[4*b+1],acc[4*b+2],acc[4*b+3]);
        if(r!=rank)part=recv[((r-(r>rank))*L::kOwned+b/kSplit)*kMathThreads+tid];
        sum.x+=part.x;
        sum.y+=part.y;
        sum.z+=part.z;
        sum.w+=part.w;
      }
      const int token=b*kBlockTokens+2*(lane%4);
      if(token<params.num_tokens){
        out[token*n]=__float2bfloat16_rn(sum.x);
        out[token*n+8]=__float2bfloat16_rn(sum.z);
      }
      if(token+1<params.num_tokens){
        out[(token+1)*n]=__float2bfloat16_rn(sum.y);
        out[(token+1)*n+8]=__float2bfloat16_rn(sum.w);
      }
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}
template<int kTokenTiles,int kSplit,bool kUsePDL>struct Bf16GemmSplitKSm90{
  static void encode_map(CUtensorMap*map,const void*base,int64_t k,int64_t rows,uint32_t box_rows){
    const cuuint64_t gdim[2]={static_cast<cuuint64_t>(k),static_cast<cuuint64_t>(rows)};
    const cuuint64_t gstride[1]={static_cast<cuuint64_t>(k)*sizeof(bf16_t)};
    const cuuint32_t box[2]={kBlockK,box_rows};
    const cuuint32_t estride[2]={1,1};
    HiCacheTmaKernel<128,3,1,1>::encode_tiled_fn()(map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(base),gdim,gstride,box,estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  }
  static void run(const tvm::ffi::TensorView x,const tvm::ffi::TensorView w,const tvm::ffi::TensorView out){
    using L=Layout<kTokenTiles,kSplit>;
    const int64_t m=x.size(0),n=w.size(0),k=w.size(1);
    auto params=Bf16GemmSplitKParams{
        .out=static_cast<bf16_t*>(out.data_ptr()),.num_tokens=static_cast<int>(m),.n=static_cast<int>(n),.k_blocks=static_cast<int>(k/kBlockK),};
    encode_map(&params.w_map,w.data_ptr(),k,n,kRows);
    encode_map(&params.x_map,x.data_ptr(),k,m,L::kTokens);
    const auto kernel=bf16_gemm_splitk_sm90_kernel<kTokenTiles,kSplit,kUsePDL>;
    cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,L::kSmemBytes);
    host::LaunchKernel(dim3(kSplit,n/kRows),kThreads,x.device(),L::kSmemBytes).config({.use_pdl=kUsePDL,
                 .cluster_dim=kSplit>1?std::optional<dim3>(dim3(kSplit,1,1)):std::optional<dim3>()})(kernel,params);
  }
};
}
