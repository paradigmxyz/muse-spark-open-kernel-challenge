#include "moe_x.cuh"
__global__ void __launch_bounds__(256) moe_finx(const okx::ParamsX p) {
  okc::griddep_wait();
#if MOE_DYN
  if (blockIdx.x == 0 && threadIdx.x == 0) { p.sync[5] = 0; p.sync[6] = 0; }
#endif
  __shared__ float ssq[8];
  const int item = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
  if (item < p.M * 16) okx::fin_item_x<MOE_DSS != 0>(p, item, threadIdx.x & 31, ssq);
}
#if MOE_WGK
template <int NT>
__global__ void __launch_bounds__(128, 1) wg_probe_k(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
                                                     float* __restrict__ D) {
  extern __shared__ __align__(128) uint8_t wsm[];
  constexpr int N = 8 * NT;
  uint8_t* bs = wsm + 32768;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  for (int i = tid; i < N * 16; i += 128) {
    const int n = i >> 4, k = i & 15;
    *reinterpret_cast<uint16_t*>(bs + (k >> 3) * 16 * N + n * 16 + (k & 7) * 2) = B[n * 16 + k];
  }
  okc::fence_proxy_async_smem();
  __syncthreads();
  const int r0 = 16 * warp + g, r1 = r0 + 8;
  const uint32_t a[4] = {(uint32_t)A[r0 * 16 + 2 * t] | ((uint32_t)A[r0 * 16 + 2 * t + 1] << 16),
                         (uint32_t)A[r1 * 16 + 2 * t] | ((uint32_t)A[r1 * 16 + 2 * t + 1] << 16),
                         (uint32_t)A[r0 * 16 + 2 * t + 8] | ((uint32_t)A[r0 * 16 + 2 * t + 9] << 16),
                         (uint32_t)A[r1 * 16 + 2 * t + 8] | ((uint32_t)A[r1 * 16 + 2 * t + 9] << 16)};
  float d[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) { d[j][0] = 0.f; d[j][1] = 0.f; d[j][2] = 0.f; d[j][3] = 0.f; }
  okx::wg_fence_acc<NT>(d);
  okx::wgmma_fence();
  okx::wgmma_tile<N>(d, a, okx::wg_desc(okc::smem_u32(bs), 16u * N, 128u));
  okx::wgmma_commit();
  okx::wgmma_wait0();
  okx::wg_fence_acc<NT>(d);
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    D[r0 * N + 8 * j + 2 * t] = d[j][0];
    D[r0 * N + 8 * j + 2 * t + 1] = d[j][1];
    D[r1 * N + 8 * j + 2 * t] = d[j][2];
    D[r1 * N + 8 * j + 2 * t + 1] = d[j][3];
  }
}
constexpr int WG_PROBE_SMEM = 32768 + 65536;
#define OKX_WG_NTS(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)
template <int NT>
static int wg_probe_setup_one() {
  return (int)okc::rc_clear(cudaFuncSetAttribute(wg_probe_k<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, WG_PROBE_SMEM));
}
template <int NT>
static int wg_probe_launch_one(long long a, long long b, long long d, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1u);
  cfg.blockDim = dim3(128u);
  cfg.dynamicSmemBytes = WG_PROBE_SMEM;
  cfg.stream = st;
  cfg.attrs = nullptr;
  cfg.numAttrs = 0;
  return (int)okc::rc_clear(cudaLaunchKernelEx(&cfg, wg_probe_k<NT>, reinterpret_cast<const uint16_t*>(a),
                                               reinterpret_cast<const uint16_t*>(b), reinterpret_cast<float*>(d)));
}
#endif
namespace okx {
int k1x_setup();
int k2x_setup();
int fx_setup();
long long k1x_attr(long long which);
long long k2x_attr(long long which);
long long fx_attr(long long which);
int k1x_occupancy();
int k2x_occupancy();
int fx_occupancy();
int launch_k1x(const ParamsX& p, int grid, int coop, cudaStream_t st);
int launch_k2x(const ParamsX& p, int grid, int pdl, cudaStream_t st);
int launch_fx(const ParamsX& p, int grid, cudaStream_t st);
static int launch_finx(const ParamsX& p, int pdl, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((p.M * 16 + 7) / 8));
  cfg.blockDim = dim3(256u);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)okc::rc_clear(cudaLaunchKernelEx(&cfg, moe_finx, p));
}
}
extern "C" long long okx_setup() {
  int rc = okx::k1x_setup();
  if (rc) return rc;
  rc = okx::k2x_setup();
  if (rc) return rc;
  rc = okx::fx_setup();
  if (rc) return rc;
#if MOE_WGK
#define OKX_WG_SETUP(nt) if (rc == 0) rc = wg_probe_setup_one<nt>();
  OKX_WG_NTS(OKX_WG_SETUP)
#undef OKX_WG_SETUP
#endif
  return rc;
}
extern "C" long long okx_smem_bytes() { return (long long)sizeof(okx::SmemX); }
extern "C" long long okx_attr(long long kernel, long long which) {
  if (kernel == 0) return okx::k1x_attr(which);
  if (kernel == 1) return okx::k2x_attr(which);
  if (kernel == 3) return okx::fx_attr(which);
  cudaFuncAttributes a;
  if (okc::rc_clear(cudaFuncGetAttributes(&a, moe_finx))) return -1;
  return okc::pick_attr(a, which);
}
extern "C" long long okx_occupancy() {
  const int a = okx::k1x_occupancy(), b = okx::k2x_occupancy(), c = okx::fx_occupancy();
  const int ab = a < b ? a : b;
  return ab < c ? ab : c;
}
extern "C" long long okx_clear_error() { return (long long)cudaGetLastError(); }
extern "C" long long okx_build_flags() {
  return (long long)(MOE_WGK ? 1 : 0) | (long long)(MOE_STAMP ? 2 : 0) | (long long)(MOE_CHECK ? 4 : 0) |
         (long long)(MOE_M3 ? 8 : 0);
}
extern "C" long long okx_wg_probe(long long nt, long long a, long long b, long long d, long long stream) {
#if MOE_WGK
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (nt) {
#define OKX_WG_LAUNCH(n) case n: return wg_probe_launch_one<n>(a, b, d, st);
    OKX_WG_NTS(OKX_WG_LAUNCH)
#undef OKX_WG_LAUNCH
    default: break;
  }
#else
  (void)nt; (void)a; (void)b; (void)d; (void)stream;
#endif
  return -1;
}
extern "C" long long okx_forward(long long x, long long ids, long long tw, long long out, long long w13p, long long w2p,
                                 long long w13c, long long w2c,
                                 long long gs13, long long gs2, long long normw, long long xg, long long ig, long long z,
                                 long long ss, long long err, long long sync, long long stamps, long long M,
                                 long long local_start, long long local_count, long long c0, long long c1, long long c2,
                                 long long c3, long long gmin, long long ffin, long long coop, long long pf,
                                 long long opts, long long grid, long long pdl, long long stream) {
  okx::ParamsX p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.ids = reinterpret_cast<const int*>(ids);
  p.tw = reinterpret_cast<const float*>(tw);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.w13p = reinterpret_cast<const uint8_t*>(w13p);
  p.w2p = reinterpret_cast<const uint8_t*>(w2p);
#if MOE_XCM
  p.w13c = reinterpret_cast<const uint8_t*>(w13c);
  p.w2c = reinterpret_cast<const uint8_t*>(w2c);
  if (w13c == 0 || w2c == 0) return -1;
#else
  (void)w13c; (void)w2c;
#endif
  p.gs13 = reinterpret_cast<const float*>(gs13);
  p.gs2 = reinterpret_cast<const float*>(gs2);
  p.normw = reinterpret_cast<const __nv_bfloat16*>(normw);
  p.xg = reinterpret_cast<uint8_t*>(xg);
  p.ig = reinterpret_cast<uint8_t*>(ig);
  p.z = reinterpret_cast<float*>(z);
  p.ss = reinterpret_cast<float*>(ss);
  p.err = reinterpret_cast<int*>(err);
  p.sync = reinterpret_cast<int*>(sync);
  p.stamps = reinterpret_cast<unsigned*>(stamps);
  p.M = (int)M;
  p.local_start = (int)local_start;
  p.local_count = (int)local_count;
  p.gmin = (int)gmin;
  p.ffin = ffin ? 1 : 0;
#if MOE_UNI
  p.gemm = 0;
  if (p.ffin) return -1;
#endif
#if MOE_TMW
  if (pf < 0 || (pf >> 21) != 0) return -1;
  p.tmw = (int)((pf >> 20) & 1);
  pf &= (1ll << 20) - 1;
#endif
#if MOE_TW
  if (pf < 0 || (pf >> 20) != 0) return -1;
  p.twarm = (int)((pf >> 19) & 1);
  pf &= (1ll << 19) - 1;
#endif
#if MOE_X2PF || MOE_ST1
  if (pf < 0 || (pf >> 19) != 0) return -1;
#if MOE_X2PF
  p.x2pf = (int)((pf >> 8) & 255);
#else
  if (((pf >> 8) & 255) != 0) return -1;
#endif
#if MOE_ST1
  p.pa = (int)((pf >> 16) & 7);
  if (p.pa > okc::NST) return -1;
#else
  if (((pf >> 16) & 7) != 0) return -1;
#endif
  pf &= 255;
#endif
  if (pf < 0 || pf > 64) return -1;
  p.pf = (int)pf;
  const long long cw[4] = {c0, c1, c2, c3};
  for (int i = 0; i < 16; ++i) {
    p.cost[i] = (unsigned short)((cw[i >> 2] >> (16 * (i & 3))) & 0xFFFF);
    if (p.cost[i] < 1) return -1;
  }
  if (p.M <= 0 || p.M > okc::MCAP || p.local_count < 1 || p.local_count > okc::MAXE) return -1;
  if (p.gmin < 1 || p.gmin > 9) return -1;
  if (opts < 0 || opts >= (1ll << 16)) return -1;
  p.ks = (int)(opts & 15);
  p.pplo = (int)((opts >> 4) & 31);
  p.pphi = (int)((opts >> 9) & 31);
  p.gorder = (int)((opts >> 14) & 1);
  const bool fused = ((opts >> 15) & 1) != 0;
  if (p.ks > 8) return -1;
#if !MOE_M3
  if (opts != 0) return -1;
#endif
#if MOE_UNI
  const int grid1 = (int)(grid & 0xFFFF), grid2r = (int)((grid >> 16) & 0xFFFF);
  const int grid2 = grid2r ? grid2r : grid1;
  if ((grid >> 32) != 0) return -1;
#else
  const int grid1 = (int)grid, grid2 = (int)grid;
#endif
  if (grid1 < 1 || grid2 < 1 || grid2 > grid1) return -1;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  if (fused) return okx::launch_fx(p, grid1, st);
  int rc = okx::launch_k1x(p, grid1, coop ? 1 : 0, st);
  if (rc) return rc;
  rc = okx::launch_k2x(p, grid2, (int)pdl, st);
  if (rc || p.ffin) return rc;
  return okx::launch_finx(p, (int)pdl, st);
}
