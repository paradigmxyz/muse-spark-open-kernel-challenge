// Pinned Torch radix selection and its 32-slot bitonic tie order.
// Uses Torch's installed BSD-licensed helpers; no relaxed floating point flags.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/ScanUtils.cuh>
#include <ATen/native/cuda/SortingRadixSelect.cuh>
// Equivalent comparison/swap semantics to Torch SortUtils.cuh (BSD-3-Clause).
// License is retained in muse_official_dflash_topk.py. No CUB header required.
__device__ void pinned_swap(float& a, int64_t& ia, bool& va,
                            float& b, int64_t& ib, bool& vb, bool dir) {
  bool greater=(isnan(a) && !isnan(b)) || a>b;
  bool exchange=(greater && va) || !vb;
  if(exchange==dir) {
    float f=a; a=b; b=f;
    int64_t i=ia; ia=ib; ib=i;
    bool v=va; va=vb; vb=v;
  }
}
struct SumUnsigned {
  __device__ unsigned operator()(unsigned a, unsigned b) const { return a+b; }
};
template <bool PACKED>
__global__ void dflash_global_topk128_16(const float* scores, const int64_t* ids,
                                       float* out, int64_t* out_ids) {
  const unsigned t=threadIdx.x;
  const int64_t row=static_cast<int64_t>(blockIdx.x);
  scores+=row*128*(PACKED ? 2 : 1); ids+=row*128;
  __shared__ unsigned scratch[32];
  __shared__ float values[32];
  __shared__ int64_t indices[32];
  __shared__ bool valid[32];
  if(t<32) { values[t]=0; indices[t]=0; valid[t]=t<16; }
  float threshold=0;
  at::native::radixSelect<float,unsigned,unsigned>(scores,16u,true,128u,PACKED ? 2u : 1u,scratch,&threshold);
  float v=scores[t*(PACKED ? 2 : 1)];
  int64_t index=PACKED ? static_cast<uint32_t>(static_cast<uint64_t>(ids[t])) : ids[t];
  unsigned key=at::native::TopKTypeConfig<float>::convert(v);
  unsigned kth=at::native::TopKTypeConfig<float>::convert(threshold);
  unsigned offset,count;
  bool strict=key>kth;
  at::cuda::exclusiveBinaryPrefixScan<unsigned,true>(scratch,strict,&offset,&count,SumUnsigned{});
  if(strict) { values[offset]=v; indices[offset]=index; }
  const unsigned strict_count=count;
  bool equal=key==kth;
  at::cuda::exclusiveBinaryPrefixScan<unsigned,true>(scratch,equal,&offset,&count,SumUnsigned{});
  if(equal && offset<16-strict_count) { values[strict_count+offset]=v; indices[strict_count+offset]=index; }
  // The 16 compare workers follow the pinned Torch sort's exact network,
  // while all 128 selection workers participate in the block barriers.
  #pragma unroll
  for(unsigned size=2;size<32;size*=2) {
    bool direction=(t&(size/2))!=0;
    #pragma unroll
    for(unsigned stride=size/2;stride;stride/=2) {
      __syncthreads();
      if(t<16) {
        unsigned p=2*t-(t&(stride-1));
        pinned_swap(values[p],indices[p],valid[p],values[p+stride],indices[p+stride],valid[p+stride],direction);
      }
    }
  }
  #pragma unroll
  for(unsigned stride=16;stride;stride/=2) {
    __syncthreads();
    if(t<16) {
      unsigned p=2*t-(t&(stride-1));
      pinned_swap(values[p],indices[p],valid[p],values[p+stride],indices[p+stride],valid[p+stride],false);
    }
  }
  __syncthreads();
  if(t<16) { out[row*16+t]=values[t]; out_ids[row*16+t]=indices[t]; }
}
std::vector<torch::Tensor> fused_global_topk(torch::Tensor scores, torch::Tensor ids) {
  TORCH_CHECK(scores.is_cuda() && ids.is_cuda() && scores.device()==ids.device());
  TORCH_CHECK(scores.scalar_type()==torch::kFloat32 && ids.scalar_type()==torch::kInt64);
  TORCH_CHECK(scores.dim()==2 && scores.size(1)==128 && scores.size(0)>0);
  TORCH_CHECK(scores.is_contiguous() && ids.is_contiguous() && ids.sizes()==scores.sizes());
  c10::cuda::CUDAGuard guard(scores.device());
  auto out=torch::empty({scores.size(0),16},scores.options());
  auto out_ids=torch::empty({scores.size(0),16},ids.options());
  dflash_global_topk128_16<false><<<scores.size(0),128,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),ids.data_ptr<int64_t>(),out.data_ptr<float>(),out_ids.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out,out_ids};
}

// High32 bits are the unchanged FP32 score; low32 are the vocabulary ID.
std::vector<torch::Tensor> fused_global_topk_packed(torch::Tensor pairs) {
  TORCH_CHECK(pairs.is_cuda() && pairs.scalar_type()==torch::kInt64);
  TORCH_CHECK(pairs.dim()==2 && pairs.size(1)==128 && pairs.size(0)>0);
  TORCH_CHECK(pairs.is_contiguous());
  c10::cuda::CUDAGuard guard(pairs.device());
  auto out=torch::empty({pairs.size(0),16},pairs.options().dtype(torch::kFloat32));
  auto out_ids=torch::empty({pairs.size(0),16},pairs.options());
  auto packet=pairs.data_ptr<int64_t>();
  auto scores=reinterpret_cast<const float*>(packet)+1;
  dflash_global_topk128_16<true><<<pairs.size(0),128,0,at::cuda::getCurrentCUDAStream()>>>(
      scores,packet,out.data_ptr<float>(),out_ids.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out,out_ids};
}
