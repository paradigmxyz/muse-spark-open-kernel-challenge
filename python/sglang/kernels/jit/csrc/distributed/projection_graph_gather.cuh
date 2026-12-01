#include <sgl_kernel/tma_utils.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <tvm/ffi/container/tensor.h>
namespace sglang{

template<u32 World>struct GraphGatherParams{
 device::distributed::PullWorkSpace<World>workspace;
 void*const*inputs;
 bf16_t*output;
 u32 rows,rank;
};
// Gather projection output slices.
template<u32 N,u32 World>__global__ __launch_bounds__(256) void graph_gather_kernel(const __grid_constant__ GraphGatherParams<World>p){
 using namespace device;
 const u32 Local=N/World;
 PDLWaitPrimary<true>();
 const auto barrier=distributed::Barrier<World>{p.workspace.semaphores.data(),p.rank,2};
 barrier.arrive_relaxed(0);__syncthreads();
 for(u32 v=blockIdx.x*256+threadIdx.x;v<p.rows*(N/8);v+=gridDim.x*256){
  const u32 row=v/(N/8),column=v%(N/8),peer=column/(Local/8),source=row*(Local/8)+column%(Local/8);
  uint4 raw;ptx::ld_relaxed_16B(raw,p.inputs[peer],source);
  *((uint4*)(p.output+v*8))=raw;
 }
 PDLTriggerSecondary<true>();__syncthreads();barrier.arrive_relaxed(1);
}
template<u32 N,u32 World>struct GraphGather{
 static void run(host::distributed::CommunicatorRef ref,TensorView table,TensorView output){
  using namespace host;
  auto M=SymbolicSize{"m"};auto device=SymbolicDevice{};device.set_options<kDLCUDA>();
  SGL_CHECK_TENSOR(bf16_t, output, device, M,N);
  SGL_CHECK_TENSOR(uint64_t, table, device, World);
  const auto& comm=*ref.get();const auto& pull=comm.get_pull_obj();
  RuntimeCheck(pull.world_size==World,"incorrect gather group");
  const auto blocks=comm.get_pull_blocks();
  RuntimeCheck(blocks>0&&blocks<=132,"unsupported pull barrier grid");
  GraphGatherParams<World>p{pull.template get_workspace<World>(0),static_cast<void*const*>(table.data_ptr()), static_cast<bf16_t*>(output.data_ptr()),u32(M.unwrap()),pull.rank};
  LaunchKernel(blocks,256,device.unwrap()).enable_pdl(true)(graph_gather_kernel<N,World>,p);
 }
};
}
