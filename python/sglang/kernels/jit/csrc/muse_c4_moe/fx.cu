#include "moe_x.cuh"
#if MOE_M3
__global__ void __launch_bounds__(okx::XNTHREADS, 1) moe_fx(const okx::ParamsX p) {
  extern __shared__ __align__(128) uint8_t okx_smem[];
  okx::fused_body_x(*reinterpret_cast<okx::SmemX*>(okx_smem), p);
}
#endif
namespace okx {
int fx_setup() {
#if MOE_M3
  return (int)rc_clear(cudaFuncSetAttribute(moe_fx, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SmemX)));
#else
  return 0;
#endif
}
int fx_occupancy() {
#if MOE_M3
  int nb = 0;
  if (rc_clear(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, moe_fx, XNTHREADS, sizeof(SmemX)))) return -1;
  return nb;
#else
  return 1;
#endif
}
long long fx_attr(long long which) {
#if MOE_M3
  cudaFuncAttributes a;
  if (rc_clear(cudaFuncGetAttributes(&a, moe_fx))) return -1;
  return pick_attr(a, which);
#else
  (void)which;
  return -1;
#endif
}
int launch_fx(const ParamsX& p, int grid, cudaStream_t st) {
#if MOE_M3
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)XNTHREADS);
  cfg.dynamicSmemBytes = sizeof(SmemX);
  cfg.stream = st;
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int)rc_clear(cudaLaunchKernelEx(&cfg, moe_fx, p));
#else
  (void)p; (void)grid; (void)st;
  return -1;
#endif
}
}
