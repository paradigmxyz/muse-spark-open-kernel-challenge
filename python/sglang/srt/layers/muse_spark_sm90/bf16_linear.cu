// Muse Spark BF16 dense projections for small M on SM90: cluster split-K swap-AB wgmma, TMA for weights (row-major,
// no repack) and activations.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "sm90_ptx.cuh"

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void tma3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ void wgmma8(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3"
    "}, %4, %5, p, 1, 1, 0, 0;\n}\n"
    : ACC4(d, 0)
    : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma16(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7"
    "}, %8, %9, p, 1, 1, 0, 0;\n}\n"
    : ACC4(d, 0), ACC4(d, 4)
    : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma32(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
    "}, %16, %17, p, 1, 1, 0, 0;\n}\n"
    : ACC16(d, 0)
    : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
    "}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : ACC16(d, 0), ACC16(d, 16)
    : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
    "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
    "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
    "}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : ACC16(d, 0), ACC16(d, 16), ACC16(d, 32), ACC16(d, 48)
    : "l"(da), "l"(db), "r"(1));
}
template <int TN> struct WG;
#define WGS(T) template <> struct WG<T> { static __device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b) { wgmma##T(d, a, b); } };
WGS(8) WGS(16) WGS(32) WGS(64) WGS(128)
// wider token tiles: two MMAs on adjacent activation rows (row A of the tile starts A * 128 B later); their accumulator
// fragments concatenate in token order, so the epilogue is the TN-wide one
#define WGC(T, A, B) template <> struct WG<T> { static __device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b) { \
  WG<A>::mma(d, a, b); WG<B>::mma(d + A / 2, a, b + A * 8); } };
WGC(24, 16, 8) WGC(48, 32, 16) WGC(96, 64, 32) WGC(112, 64, 48) WGC(160, 128, 32)
WGC(176, 128, 48) WGC(192, 128, 64) WGC(224, 128, 96) WGC(256, 128, 128)

__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async4(uint32_t a, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}

// W tiles come in by TMA from the row-major weight: per stage, KS k-tiles of [64 rows][128 B, 128-B swizzled].
// CTA = one consumer warpgroup (warps 0-3) + one producer warp (warp 4), (row block rb, k split sp).
// The S splits of a row block form a cluster; non-leaders st.async their FP32 partial into the
// leader's smem (signalling its mbarrier) and exit; the leader sums and stores.
template <int TN, int KS, bool F32, bool RS, int NWG>
__global__ void __launch_bounds__(NWG * 128 + 32) ck2_kernel(const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap wmap2, void* __restrict__ out,
    float* __restrict__ out2, int nA, int M, int N, int K, int KT, int S, int NS, int al) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int SB = (8192 * NWG + 128 * TN) * KS;
  constexpr int RB = 256 * TN * NWG;
  constexpr int NT = NWG * 128;
  __shared__ __align__(8) uint64_t bars[33];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023) & ~1023u;
  uint8_t* sgen = smem_raw + (sbase - sraw);
  const uint32_t fullb = (uint32_t)__cvta_generic_to_shared(&bars[0]);
  const uint32_t emptyb = fullb + 8 * 16;
  const uint32_t redb = fullb + 8 * 32;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rb = blockIdx.x / S, sp = blockIdx.x - rb * S;
  const int k0 = (sp * KT) / S, k1 = ((sp + 1) * KT) / S;
  const int nk = k1 - k0;
  const int KX = K / 64;
  uint64_t pol = 0;
  auto issue = [&](int i, int s) {
    const uint32_t st = sbase + s * SB;
    mbar_expect_tx(fullb + 8 * s, SB);
#pragma unroll
    for (int h = 0; h < NWG; h++)
    {
      const int r = (rb * NWG + h) * 64;
      if (r < nA) tma3d_h(st + h * 8192 * KS, &wmap, 0, r, (k0 + i) * KS, fullb + 8 * s, pol);
      else tma3d_h(st + h * 8192 * KS, &wmap2, 0, r - nA, (k0 + i) * KS, fullb + 8 * s, pol);
    }
    tma3d(st + 8192 * KS * NWG, &xmap, 0, 0, ((k0 + i) * KS) % KX, fullb + 8 * s);
  };
  const int npre = nk < NS ? nk : NS;
  if (tid == NT) {
    // producer first: init the barriers and put the first stages in flight before anything else
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    if (nA < N) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap2) : "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int s = 0; s < NS; s++) { mbar_init(fullb + 8 * s, 1); mbar_init(emptyb + 8 * s, 4 * NWG); }
    mbar_init(redb, 1);
    if (S > 1 && !RS && sp == 0) mbar_expect_tx(redb, (S - 1) * RB);
    if (S > 1 && RS) {
      const int U = 16 * TN * NWG, CU = (U + S - 1) / S;
      const int cnt = min(U, (sp + 1) * CU) - sp * CU;
      mbar_expect_tx(redb, S * cnt * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < npre; i++) issue(i, i);
  }
  __syncthreads();
  if (S > 1 && !(al & 1)) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 4 * NWG) {
    if (tid == NT) {
      int s = 0, use = 1;
      for (int i = npre; i < nk; i++) {
        mbar_wait(emptyb + 8 * s, (use - 1) & 1);
        issue(i, s);
        if (++s == NS) { s = 0; use++; }
      }
    }
    return;
  }
  const int lane = tid & 31, g = lane >> 2, q = lane & 3, hh = tid >> 7, wq = warp & 3;
  constexpr int NA = TN <= 32 ? 4 : (TN <= 64 ? 2 : 1);
  float ax[NA][TN / 2];
#pragma unroll
  for (int a = 0; a < NA; a++)
#pragma unroll
    for (int i = 0; i < TN / 2; i++) ax[a][i] = 0.f;
  {
    int s = 0, use = 0, ps = 0;
    for (int i = 0; i < nk; i++) {
      mbar_wait(fullb + 8 * s, use & 1);
      const uint32_t st = sbase + s * SB;
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < KS; ks++) {
        const uint64_t da = make_desc(st + hh * 8192 * KS + ks * 8192);
        const uint64_t db = make_desc(st + 8192 * KS * NWG + ks * TN * 128);
#pragma unroll
        for (int j = 0; j < 4; j++) WG<TN>::mma(ax[(ks * 4 + j) % NA], da + 2 * j, db + 2 * j);
      }
      wg_commit();
      if (i > 0) { wg_wait<1>(); if (lane == 0) mbar_arrive(emptyb + 8 * ps); }
      ps = s;
      if (++s == NS) { s = 0; use++; }
    }
    wg_wait<0>();
  }
  if (al & 2) return;
  float acc[TN / 2];
#pragma unroll
  for (int i = 0; i < TN / 2; i++) {
    float v = ax[0][i];
#pragma unroll
    for (int a = 1; a < NA; a++) v += ax[a][i];
    acc[i] = v;
  }
  if (S > 1 && RS) {
    // reduce-scatter: float4 unit u = j*128 + tid of the 64 x TN tile goes to peer u / CU.
    constexpr int U = 16 * TN * NWG;
    const int CU = (U + S - 1) / S;
    if (al & 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    else asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    const uint32_t recv = (al & 1) ? sbase : sbase + NS * SB;
#pragma unroll
    for (int j = 0; j < TN / 8; j++) {
      const int u = j * NT + tid;
      const int pp = u / CU, off = u - pp * CU;
      st_async4(mapa(recv + (sp * CU + off) * 16, pp), make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]), mapa(redb, pp));
    }
    mbar_wait(redb, 0);
    const float4* rv = (const float4*)(sgen + ((al & 1) ? 0 : NS * SB));
    const int u0 = sp * CU, u1 = min(U, u0 + CU);
    for (int u = u0 + tid; u < u1; u += NT) {
      float4 v = rv[u - u0];
      for (int r = 1; r < S; r++) {
        const float4 w = rv[r * CU + u - u0];
        v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
      }
      const int j = u / NT, t2 = u - j * NT, l2 = t2 & 127;
      const int row = (rb * NWG + (t2 >> 7)) * 64 + (l2 >> 5) * 16 + ((l2 & 31) >> 2);
      const int tok = 8 * j + 2 * (l2 & 3);
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int tk = tok + (e & 1), rw = row + (e >> 1) * 8;
        if (tk < M) {
          if (rw >= nA) out2[(size_t)tk * (N - nA) + rw - nA] = vv[e];
          else if (F32) ((float*)out)[(size_t)tk * nA + rw] = vv[e];
          else ((__nv_bfloat16*)out)[(size_t)tk * nA + rw] = __float2bfloat16_rn(vv[e]);
        }
      }
    }
    return;
  }
  if (S > 1) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    const uint32_t slots = sbase + NS * SB;
    if (sp != 0) {
      const uint32_t rem = mapa(slots + (sp - 1) * RB, 0);
      const uint32_t rbar = mapa(redb, 0);
#pragma unroll
      for (int j = 0; j < TN / 8; j++)
        st_async4(rem + (j * NT + tid) * 16, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]), rbar);
      return;
    }
    mbar_wait(redb, 0);
    const float* sl = (const float*)(sgen + NS * SB);
    for (int r = 0; r < S - 1; r++) {
#pragma unroll
      for (int j = 0; j < TN / 8; j++) {
        const float4 v = *(const float4*)(sl + r * (RB / 4) + (j * NT + tid) * 4);
        acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
      }
    }
  }
  const int r0 = (rb * NWG + hh) * 64 + wq * 16 + g;
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
    const int tk = 8 * j + 2 * q;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int tok = tk + (e & 1), row = r0 + (e >> 1) * 8;
      if (tok < M) {
        if (row >= nA) out2[(size_t)tok * (N - nA) + row - nA] = acc[4 * j + e];
        else if (F32) ((float*)out)[(size_t)tok * nA + row] = acc[4 * j + e];
        else ((__nv_bfloat16*)out)[(size_t)tok * nA + row] = __float2bfloat16_rn(acc[4 * j + e]);
      }
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

template <int TN, int KS, bool F32, bool RS, int NWG>
static void launch_t(const torch::Tensor& x, const torch::Tensor& w, int64_t ws, torch::Tensor& out, int N, int Kp, int S, int NS, int al,
                     const torch::Tensor& w2, int nA, float* out2) {
  const int M = x.size(0), K = x.size(1);
  CUtensorMap map;
  cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)TN, (cuuint32_t)KS};
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
  // W [rows, K] row-major (row stride ws elements): box = KS k-tiles of 64 x 64 rows, 128-B swizzle. Rows [0, nA) come
  // from w, rows [nA, N) from w2 (contiguous, K columns), whose outputs go to out2 in FP32.
  CUtensorMap wmap, wmap2;
  auto wenc = [&](CUtensorMap* m, const torch::Tensor& t, int64_t rows, int64_t stride) {
    cuuint64_t wdims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(K / 64)};
    cuuint64_t wstrides[2] = {(cuuint64_t)stride * 2, 128};
    cuuint32_t wbox[3] = {64, 64, (cuuint32_t)KS};
    TORCH_CHECK(g_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), wdims, wstrides, wbox, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "weight tensor map encode failed");
  };
  wenc(&wmap, w, nA, ws);
  if (nA < N) wenc(&wmap2, w2, N - nA, K); else wmap2 = wmap;
  const int KT = Kp / (64 * KS);
  const int red = S > 1 ? (RS ? 16 * S * ((16 * TN * NWG + S - 1) / S) : 256 * TN * NWG * (S - 1)) : 0;
  const int smem = ((al & 1) ? std::max(NS * (8192 * NWG + 128 * TN) * KS, red) : NS * (8192 * NWG + 128 * TN) * KS + red) + 1024;
  TORCH_CHECK(!(al & 1) || RS, "alias needs RS");
  TORCH_CHECK(!RS || S == 1 || (S - 1) * ((16 * TN * NWG + S - 1) / S) < 16 * TN * NWG, "ck2: every split needs a reduce-scatter share");
  TORCH_CHECK(smem <= 226 * 1024 && NS <= 16 && NS >= 2 && S <= 16, "ck2: bad config");
  auto kern = ck2_kernel<TN, KS, F32, RS, NWG>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 226 * 1024);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N / (64 * NWG)) * S);
  cfg.blockDim = dim3(NWG * 128 + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, map, wmap, wmap2, out.data_ptr(), out2, nA, M, N, K, KT, S, NS, al);
  TORCH_CHECK(e == cudaSuccess, "ck2 launch: ", cudaGetErrorString(e));
}

void ck_init() {
  if (!g_encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
    g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
  }
}

// x @ [w; w2].T with tuned (TN, KS, S, NS, rs, nwg, al): rows [0, nA) of the result -> out (its dtype), rows [nA, N) -> out2
// (FP32); nA == N (ck) is the plain GEMM.
static void ck_any(torch::Tensor x, torch::Tensor w, int64_t ws, torch::Tensor out, int64_t N, int64_t Kp, int64_t TN, int64_t KS,
                   int64_t S, int64_t NS, int64_t rs, int64_t nwg, int64_t al, const torch::Tensor& w2, int64_t nA, float* out2) {
  const bool f32 = out.scalar_type() == torch::kFloat32;
#define L2(tn, ks, f, r, nw_) if (TN == tn && KS == ks && f32 == f && (rs != 0) == r && nwg == nw_) { launch_t<tn, ks, f, r, nw_>(x, w, ws, out, N, Kp, S, NS, (int)al, w2, (int)nA, out2); return; }
  // the configurations of bf16_linear.CFG (bf16 output)
  L2(8, 2, false, false, 1) L2(8, 2, false, false, 2) L2(8, 2, false, true, 1) L2(16, 2, false, false, 1)
  L2(16, 2, false, true, 1) L2(16, 2, false, true, 2) L2(24, 2, false, true, 1) L2(32, 2, false, false, 1)
  L2(32, 2, false, true, 1) L2(32, 2, false, true, 2) L2(48, 2, false, true, 1) L2(64, 1, false, true, 1)
  L2(64, 2, false, false, 1) L2(64, 2, false, true, 1) L2(96, 1, false, true, 1) L2(96, 2, false, true, 1)
  L2(112, 2, false, true, 1) L2(128, 2, false, false, 1) L2(128, 2, false, true, 1) L2(160, 1, false, true, 2)
  L2(160, 2, false, true, 1)
  L2(160, 1, false, true, 1) L2(176, 1, false, true, 1) L2(192, 1, false, true, 1) L2(224, 1, false, true, 1) L2(256, 1, false, true, 1)
#undef L2
  TORCH_CHECK(false, "ck: unsupported TN/KS");
}

void ck(torch::Tensor x, torch::Tensor w, int64_t ws, torch::Tensor out, int64_t N, int64_t Kp, int64_t TN, int64_t KS, int64_t S, int64_t NS, int64_t rs, int64_t nwg, int64_t al) {
  ck_any(x, w, ws, out, N, Kp, TN, KS, S, NS, rs, nwg, al, w, N, nullptr);
}

void ckpr(torch::Tensor x, torch::Tensor w, int64_t ws, torch::Tensor w2, torch::Tensor out, torch::Tensor out2, int64_t TN, int64_t KS, int64_t S, int64_t NS, int64_t rs, int64_t nwg, int64_t al) {
  const int64_t nA = w.size(0), nB = w2.size(0);
  TORCH_CHECK(out2.scalar_type() == torch::kFloat32 && w2.is_contiguous() && w2.size(1) == x.size(1) && nA % (64 * nwg) == 0 && nB % (64 * nwg) == 0, "ckpr: bad operands");
  ck_any(x, w, ws, out, nA + nB, x.size(1), TN, KS, S, NS, rs, nwg, al, w2, nA, out2.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  PY_DEF(ck_init);
  PY_DEF(ck);
  PY_DEF(ckpr);
}
