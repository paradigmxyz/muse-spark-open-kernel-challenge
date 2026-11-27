/**
 * \brief Split-K bf16 hi+lo router GEMM for MuseSpark v1.2 decode above the fp32 skinny kernel's token cap.
 *
 * out[M, N] fp32 = x[M, K] bf16 . W[N, K]^T with the fp32 router weight carried as the bf16 pair hi + lo
 * (lo = W - hi), fp32 accumulate: the same arithmetic as the two-GEMM split path in MuseSpark1xRouter.forward_split2,
 * in one launch that reads the weight once.
 *
 * wp: the packed weight pair [N/8 n-frags][2 (hi, lo)][K/32 chunks][8 (g)][4 (tq)][8 bf16]: lane (g, tq) of a warp
 *     holds row g of its n-frag at k = 32c + 8tq .. 32c + 8tq + 7, so every B fragment is one 16-byte load. The same
 *     in-chunk k-permutation is applied to the A rows (x is read 8 bf16 at a time at the same offsets), so the dot
 *     products are unchanged.
 * Warp w of CTA (bx, by, bz) owns n-frag nf = 4 bx + w (8 columns), both the hi and lo streams, rows
 * 16 MF bz .. 16 MF bz + 16 MF - 1 and k-chunks [by * chunks, (by + 1) * chunks). With gridDim.y > 1 each CTA writes
 * its fp32 partial to part[by][M][N]; the last CTA of an (n-block, m-block) pair (ticket counter, reset afterwards)
 * sums the partials in a fixed order into out, so the result is deterministic, needs no second launch and is
 * graph-replayable. With gridDim.y == 1 the accumulators go straight to out.
 *
 * MF: 16-row m-frags per warp (rows per m-block = 16 MF); U: k-chunks per register stage; HALF: only rows 0..7 of
 * the single m-frag exist (M <= 8), halving the A loads.
 */

#include <cuda_bf16.h>
#include <stdint.h>

namespace sglang {
namespace muse_spark_router_bf16 {

typedef unsigned short u16;

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MF, int U, bool HALF>
__global__ void __launch_bounds__(128) router_gemm_bf16_kernel(const u16* __restrict__ x, int M, int K,
                                                              const uint4* __restrict__ wp, float* __restrict__ part,
                                                              float* __restrict__ out, int* __restrict__ counters,
                                                              int N, int chunks) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, tq = lane & 3;
  const int nf = blockIdx.x * 4 + warp;
  const int KC = K >> 5;
  const int c0 = blockIdx.y * chunks;
  const int ksplit = gridDim.y;
  const int mbase = blockIdx.z * 16 * MF;
  const uint4* wb[2];
  wb[0] = wp + ((long long)(nf * 2 + 0) * KC + c0) * 32 + lane;
  wb[1] = wp + ((long long)(nf * 2 + 1) * KC + c0) * 32 + lane;
  const uint4* xa[MF][2];
  bool va[MF][2];
#pragma unroll
  for (int m = 0; m < MF; m++) {
    const int r0 = mbase + m * 16 + g, r1 = r0 + 8;
    va[m][0] = r0 < M;
    va[m][1] = HALF ? false : (r1 < M);
    xa[m][0] = reinterpret_cast<const uint4*>(x + (long long)(va[m][0] ? r0 : 0) * K + c0 * 32 + 8 * tq);
    xa[m][1] = reinterpret_cast<const uint4*>(x + (long long)(va[m][1] ? r1 : 0) * K + c0 * 32 + 8 * tq);
  }
  float acc[MF][4];
#pragma unroll
  for (int m = 0; m < MF; m++)
#pragma unroll
    for (int q = 0; q < 4; q++) acc[m][q] = 0.f;
  uint4 wr[2][U][2];
  uint4 ar[2][U][MF][2];
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  auto load = [&](int buf, int cbase) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      wr[buf][u][0] = __ldg(wb[0] + (cbase + u) * 32);
      wr[buf][u][1] = __ldg(wb[1] + (cbase + u) * 32);
#pragma unroll
      for (int m = 0; m < MF; m++) {
        ar[buf][u][m][0] = va[m][0] ? __ldg(xa[m][0] + (cbase + u) * 4) : z4;
        ar[buf][u][m][1] = (!HALF && va[m][1]) ? __ldg(xa[m][1] + (cbase + u) * 4) : z4;
      }
    }
  };
  auto compute = [&](int buf) {
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const uint4 w = wr[buf][u][j];
#pragma unroll
        for (int m = 0; m < MF; m++) {
          const uint4 p = ar[buf][u][m][0], q = ar[buf][u][m][1];
          mma16816(acc[m], p.x, q.x, p.y, q.y, w.x, w.y);
          mma16816(acc[m], p.z, q.z, p.w, q.w, w.z, w.w);
        }
      }
  };
  const int groups = chunks / U;
  load(0, 0);
  for (int gi = 0; gi < groups; gi += 2) {
    if (gi + 1 < groups) load(1, (gi + 1) * U);
    compute(0);
    if (gi + 1 < groups) {
      if (gi + 2 < groups) load(0, (gi + 2) * U);
      compute(1);
    }
  }
  const int n = nf * 8 + 2 * tq;
  if (ksplit == 1) {
#pragma unroll
    for (int m = 0; m < MF; m++) {
      const int r0 = mbase + m * 16 + g;
      if (va[m][0]) *reinterpret_cast<float2*>(out + (long long)r0 * N + n) = make_float2(acc[m][0], acc[m][1]);
      if (va[m][1]) *reinterpret_cast<float2*>(out + (long long)(r0 + 8) * N + n) = make_float2(acc[m][2], acc[m][3]);
    }
    return;
  }
  float* pb = part + (long long)blockIdx.y * M * N;
#pragma unroll
  for (int m = 0; m < MF; m++) {
    const int r0 = mbase + m * 16 + g;
    if (va[m][0]) *reinterpret_cast<float2*>(pb + (long long)r0 * N + n) = make_float2(acc[m][0], acc[m][1]);
    if (va[m][1]) *reinterpret_cast<float2*>(pb + (long long)(r0 + 8) * N + n) = make_float2(acc[m][2], acc[m][3]);
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_ticket;
  const int cidx = blockIdx.x + gridDim.x * blockIdx.z;
  if (threadIdx.x == 0) s_ticket = atomicAdd(counters + cidx, 1);
  __syncthreads();
  if (s_ticket != ksplit - 1) return;
  __threadfence();
  const int nb = blockIdx.x * 32;
  const int rows = (M - mbase) < 16 * MF ? (M - mbase) : 16 * MF;
  for (int i = threadIdx.x; i < rows * 16; i += 128) {
    const int r = i >> 4, p = i & 15;
    const long long off = (long long)(mbase + r) * N + nb + 2 * p;
    float2 s = make_float2(0.f, 0.f);
    for (int zz = 0; zz < ksplit; zz++) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(part + (long long)zz * M * N + off));
      s.x += v.x;
      s.y += v.y;
    }
    *reinterpret_cast<float2*>(out + off) = s;
  }
  if (threadIdx.x == 0) counters[cidx] = 0;
}

/** Variant ids, in the order of ROUTER_GEMM_BF16_VARIANTS in router_gemm_bf16.py: (MF, U, HALF). */
template <int MF, int U, bool HALF>
inline void launch_variant(dim3 grid, cudaStream_t stream, const u16* x, int M, int K, const uint4* wp, float* part,
                           float* out, int* counters, int N, int chunks) {
  router_gemm_bf16_kernel<MF, U, HALF><<<grid, 128, 0, stream>>>(x, M, K, wp, part, out, counters, N, chunks);
}

inline bool launch(int variant, dim3 grid, cudaStream_t stream, const u16* x, int M, int K, const uint4* wp,
                   float* part, float* out, int* counters, int N, int chunks) {
  switch (variant) {
    case 0: launch_variant<1, 8, true>(grid, stream, x, M, K, wp, part, out, counters, N, chunks); return true;
    case 1: launch_variant<1, 4, false>(grid, stream, x, M, K, wp, part, out, counters, N, chunks); return true;
    case 2: launch_variant<2, 4, false>(grid, stream, x, M, K, wp, part, out, counters, N, chunks); return true;
    case 3: launch_variant<4, 2, false>(grid, stream, x, M, K, wp, part, out, counters, N, chunks); return true;
    default: return false;
  }
}

}  // namespace muse_spark_router_bf16
}  // namespace sglang
