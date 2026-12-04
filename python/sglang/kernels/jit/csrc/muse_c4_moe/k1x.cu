#include "moe_x.cuh"
#if MOE_UNI
__global__ void __launch_bounds__(okx::XNTHREADS, 1) moe_kux(const okx::ParamsX p) {
  extern __shared__ __align__(128) uint8_t okx_smem[];
  okx::gemm_body_x<2>(*reinterpret_cast<okx::SmemX*>(okx_smem), p);
}
namespace okx {
int k1x_setup() {
  return (int)rc_clear(cudaFuncSetAttribute(moe_kux, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SmemX)));
}
int k2x_setup() { return 0; }
long long k1x_attr(long long which) {
  cudaFuncAttributes a;
  if (rc_clear(cudaFuncGetAttributes(&a, moe_kux))) return -1;
  return pick_attr(a, which);
}
long long k2x_attr(long long which) { return k1x_attr(which); }
int k1x_occupancy() {
  int nb = 0;
  if (rc_clear(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, moe_kux, XNTHREADS, sizeof(SmemX)))) return -1;
  return nb;
}
int k2x_occupancy() { return k1x_occupancy(); }
static int launch_kux(const ParamsX& p, int gemm, int grid, int coop, int pdl, cudaStream_t st) {
  ParamsX q = p;
  q.gemm = gemm;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)XNTHREADS);
  cfg.dynamicSmemBytes = sizeof(SmemX);
  cfg.stream = st;
  cudaLaunchAttribute at[1] = {};
  if (coop) {
    at[0].id = cudaLaunchAttributeCooperative;
    at[0].val.cooperative = 1;
  } else {
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = at;
  cfg.numAttrs = (coop || pdl) ? 1 : 0;
  return (int)rc_clear(cudaLaunchKernelEx(&cfg, moe_kux, q));
}
int launch_k1x(const ParamsX& p, int grid, int coop, cudaStream_t st) { return launch_kux(p, 0, grid, coop, 0, st); }
int launch_k2x(const ParamsX& p, int grid, int pdl, cudaStream_t st) { return launch_kux(p, 1, grid, 0, pdl, st); }
}
#else
__global__ void __launch_bounds__(okx::XNTHREADS, 1) moe_k1x(const okx::ParamsX p) {
  extern __shared__ __align__(128) uint8_t okx_smem[];
  okx::gemm_body_x<0>(*reinterpret_cast<okx::SmemX*>(okx_smem), p);
}
namespace okx {
int k1x_setup() {
  return (int)rc_clear(cudaFuncSetAttribute(moe_k1x, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SmemX)));
}
long long k1x_attr(long long which) {
  cudaFuncAttributes a;
  if (rc_clear(cudaFuncGetAttributes(&a, moe_k1x))) return -1;
  return pick_attr(a, which);
}
int k1x_occupancy() {
  int nb = 0;
  if (rc_clear(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, moe_k1x, XNTHREADS, sizeof(SmemX)))) return -1;
  return nb;
}
int launch_k1x(const ParamsX& p, int grid, int coop, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)XNTHREADS);
  cfg.dynamicSmemBytes = sizeof(SmemX);
  cfg.stream = st;
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  cfg.attrs = at;
  cfg.numAttrs = coop ? 1 : 0;
  return (int)rc_clear(cudaLaunchKernelEx(&cfg, moe_k1x, p));
}
}
#endif
