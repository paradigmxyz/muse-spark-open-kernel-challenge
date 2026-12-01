#pragma once  // Large all-reduce over a multicast mapping: each rank reduces and publishes its own shard in place.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/distributed/communicator.cuh>

namespace sglang{
using tvm::ffi::TensorView;
using TV=TensorView;
struct LargeMulticastParams{
 const uint64_t*address;
 device::distributed::Semaphore* local;
 device::distributed::Semaphore* multicast;
 uint32_t num_vecs,rank;
};

// Reduce vectors and publish completion to peer ranks.
template<typename T,uint32_t kWorldSize,bool kUsePDL> __global__ void __launch_bounds__(512,1) large_all_reduce_multicast_kernel( const __grid_constant__ LargeMulticastParams p){
 using V=device::AlignedVector<packed_t<T>,16/(sizeof(T)*2)>;
 const auto barrier=device::distributed::McBarrier(p.local,p.multicast,kWorldSize,2);
 device::PDLWaitPrimary<kUsePDL>();
 barrier.arrive_relaxed(0);
 __syncthreads();
 auto*mc=reinterpret_cast<V*>(*p.address);
 const uint32_t shard=p.num_vecs/kWorldSize + (p.num_vecs%kWorldSize!=0),first=p.rank*shard;
 const uint32_t count=first<p.num_vecs?min(shard,p.num_vecs - first):0,stride=gridDim.x*blockDim.x;
 for(uint32_t j=blockIdx.x*blockDim.x + threadIdx.x;j<count;j+=stride){
  if(mc!=nullptr){
   V value;
   device::ptx::ld_multimem_16B(value,mc + first,j);
   device::ptx::st_multimem_16B(value,mc + first,j);
  }else{
   V partials[kWorldSize];
#pragma unroll
   for(uint32_t r=0;r<kWorldSize;++r) partials[r].load(reinterpret_cast<const V*>(p.address[r + 1]) + first,j);
   const auto value=device::reduce_vec(partials);
#pragma unroll
   for(uint32_t r=0;r<kWorldSize;++r) value.store(reinterpret_cast<V*>(p.address[r + 1]) + first,j);
  }
 }
 device::PDLTriggerSecondary<kUsePDL>();
 __syncthreads();
 barrier.arrive_rel_acq(1);
}

template<typename T,uint32_t kWorldSize,bool kUsePDL>struct LargeMulticastKernel{
 static void run(host::distributed::CommunicatorRef ref,TV input,TV address, TV semaphores,int64_t semaphore_mc,int64_t num_blocks){
  using namespace host;
  const auto& comm=*ref.get();
  const auto& plane=comm.get_pull_obj();
  CHECK_HOST(semaphore_mc != 0 && num_blocks > 0);
  CHECK_HOST(semaphores.numel() >= num_blocks * sizeof(device::distributed::Semaphore));
  CHECK_HOST(plane.world_size == kWorldSize);
  CHECK_HOST(input.numel() * sizeof(T) % 16 == 0);
  CHECK_HOST(address.numel() == kWorldSize + 1 && address.dtype().bits == 64);
  CHECK_HOST(input.numel() * sizeof(T) / 16 <= UINT32_MAX);
  LargeMulticastParams p{static_cast<const uint64_t*>(address.data_ptr()),static_cast<device::distributed::Semaphore*>(semaphores.data_ptr()), reinterpret_cast<device::distributed::Semaphore*>(semaphore_mc),static_cast<uint32_t>(input.numel()*sizeof(T)/16),plane.rank};
  LaunchKernel(static_cast<uint32_t>(num_blocks),512u,input.device()) .enable_pdl(kUsePDL)(large_all_reduce_multicast_kernel<T,kWorldSize,kUsePDL>,p);
 }
};
}
