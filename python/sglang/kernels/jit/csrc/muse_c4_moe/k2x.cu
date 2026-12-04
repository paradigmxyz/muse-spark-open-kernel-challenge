#include "moe_x.cuh"
#if !MOE_UNI
__global__ void __launch_bounds__(okx::XNTHREADS, 1) moe_k2x(const okx::ParamsX p) {
  extern __shared__ __align__(128) uint8_t okx_smem[];
  okx::gemm_body_x<1>(*reinterpret_cast<okx::SmemX*>(okx_smem), p);
}
namespace okx {
int k2x_setup() {
  return (int)rc_clear(cudaFuncSetAttribute(moe_k2x, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SmemX)));
}
long long k2x_attr(long long which) {
  cudaFuncAttributes a;
  if (rc_clear(cudaFuncGetAttributes(&a, moe_k2x))) return -1;
  return pick_attr(a, which);
}
int k2x_occupancy() {
  int nb = 0;
  if (rc_clear(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, moe_k2x, XNTHREADS, sizeof(SmemX)))) return -1;
  return nb;
}
int launch_k2x(const ParamsX& p, int grid, int pdl, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)XNTHREADS);
  cfg.dynamicSmemBytes = sizeof(SmemX);
  cfg.stream = st;
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)rc_clear(cudaLaunchKernelEx(&cfg, moe_k2x, p));
}
}
#endif
