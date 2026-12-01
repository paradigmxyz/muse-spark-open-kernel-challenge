#include <sgl_kernel/tma_utils.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <tvm/ffi/container/tensor.h>
#include <algorithm>

namespace sglang{

namespace lossless_gather{
struct Params{
 u8*local_ws,*multicast;
 device::distributed::Counter* counter;
 u32 counters,half_bytes,rank,rows;
 const bf16_t*input;
 bf16_t*output;
};
// Gather projection output slices.
template<u32 N,u32 World>__global__ __launch_bounds__(128) void kernel(const __grid_constant__ Params p){
 using namespace device;
 const u32 Local=N/World;
 PDLWaitPrimary<true>();
 const u32 phase=p.counter[blockIdx.x].get()&1;
 if(blockIdx.x==gridDim.x-1){
  PDLTriggerSecondary<true>();__syncthreads();
  for(u32 i=gridDim.x-1+threadIdx.x;i<p.counters;i+=128)p.counter[i].set(phase^1);
  return;
 }
 const u32 tid=blockIdx.x*128+threadIdx.x,stride=(gridDim.x-1)*128,local_vecs=p.rows*Local/8,total_vecs=p.rows*N/8,half=phase*p.half_bytes;
 auto flags_mc=((u32*)(p.multicast+half+total_vecs*16));
 auto flags_local=((u32*)(p.local_ws+half+total_vecs*16));
 static_assert(N % (World*256) == 0);
 for(u32 i=tid;i<local_vecs;i+=stride){
  const uint4 raw=*((const uint4*)(p.input+i*8));
  const u32 packed=p.rank*local_vecs+i;
  ptx::st_multimem_16B(raw,p.multicast+half,packed);
  // Each flag has one producer: the release fence publishes the whole warp payload before its ready flag.
  ptx::fence_release_sys();
  __syncwarp();
  if(threadIdx.x%32==0){
   const u32 ready=1;
   asm volatile("multimem.st.release.sys.global.u32 [%0],%1;" ::"l"(flags_mc+packed/32),"r"(ready):"memory");
  }
 }
 PDLTriggerSecondary<true>();
 for(u32 out=tid;out<total_vecs;out+=stride){
  const u32 row=out/(N/8),col=out%(N/8),source=(col/(Local/8))*local_vecs+row*(Local/8)+col%(Local/8);

  if(threadIdx.x%32==0)while(ptx::load_acquire_sys(flags_local+source/32)==0){}
  __syncwarp();
  uint4 raw;ptx::ld_relaxed_16B(raw,p.local_ws+half,source);
  *((uint4*)(p.output+out*8))=raw;
  AlignedVector<u32,4>zero;zero.fill(0);
  ptx::st_global_16B(zero,p.local_ws+half,source);
  __syncwarp();
  if(threadIdx.x%32==0)flags_local[source/32]=0;
 }
 __syncthreads();
 if(threadIdx.x==0)p.counter[blockIdx.x].set(phase^1);
}
}
template<u32 N,u32 World>struct LosslessGather{
 static void run(host::distributed::CommunicatorRef ref,TensorView input,TensorView output){
 using namespace host;
 auto M=SymbolicSize{"m"};auto device=SymbolicDevice{};device.set_options<kDLCUDA>();
 SGL_CHECK_TENSOR(bf16_t, input, device, M,N/World);
 SGL_CHECK_TENSOR(bf16_t, output, device, M,N);
 const auto& push=ref.get()->get_push_obj();
 const u32 rows=M.unwrap(),vectors=rows*N/8;
 RuntimeCheck(World>=2&&push.world_size==World&&push.mc_workspace,"multicast gather unavailable");
 RuntimeCheck(rows>0&&i64(rows)*N*2<=push.slot_bytes,"gather capacity exceeded");
 RuntimeCheck(i64(vectors)*20<=push.slot_bytes*World,"gather flags exceed phase half");
 const auto p=lossless_gather::Params{push.workspaces[push.rank],push.mc_workspace,push.counter, push.num_blocks,u32(push.slot_bytes*World),push.rank,rows, static_cast<const bf16_t*>(input.data_ptr()),static_cast<bf16_t*>(output.data_ptr())};
 const u32 blocks=std::min((vectors+127)/128,push.num_blocks-1)+1;
 LaunchKernel(blocks,128,device.unwrap()).enable_pdl(true)(lossless_gather::kernel<N,World>,p);
 }
};
}
