// Verify-layer kernels for Muse Spark TARGET_VERIFY batches (sm_90a): lossless 12-bit dense GEMVs (skc and rr, one
// grouped weight bank per projection), the router's K-slice sum and the two residual boundaries.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>
#include <set>

#include "moe_common.cuh"

namespace okc_layer {
using namespace okc_moe;

OKC_DEV uint8_t* align1024(uint8_t* p) { return p + ((1024u - (smem_u32(p) & 1023u)) & 1023u); }
OKC_DEV void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
OKC_DEV void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
OKC_DEV void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
OKC_DEV void cl_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
OKC_DEV void cl_sync() { cl_arrive_release(); cl_wait_acquire(); }
// Loads of a predecessor's output after griddepcontrol.wait: volatile, so neither nvcc nor ptxas hoists them.
OKC_DEV uint4 ld_cg4(const void* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
OKC_DEV float4 ld_cg4f(const void* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
  return r;
}

// ---- skc: x [m <= 32, K] bf16 times a 12-bit weight [N, K] -> out [m, N] bf16 ----
// The weight is a lossless 12-bit format in skc order: units of 16 rows x 64 columns, 1536 B = byte plane [2 step
// pairs][32 lanes][2 steps][8] ((c0 << 7) | mantissa) + code words [32 lanes][4 steps] (sign, c3, c2, c1 of the lane's
// 8 mma A-fragment weights); grouped [G = N / (16 TPC)][CS][cpc = K / (64 CS)][TPC][1536]. A weight decodes in
// registers to the bf16 with exponent field 112 + c; sums are scaled by p.scale = 2^(e0 - 112). Weights outside the
// 16-binade window are corrected by the escape warp from the CTA's escape block (16-int header: entry count; then
// (word0, word1) entries sorted by ring stage: word0 = col in chunk | row in group << 6 | chunk in stage << 14 |
// stage << 18, word1 = BF16 pair (original / scale, clamped decode / scale)).
// grid (CS, G), cluster CS along K. The producer warp bulk-copies each ring stage (CPS chunks x TPC units,
// evict-first) and TMA-loads the stage's x boxes (8 NT rows x 64, 128B swizzle; rows past m read as zero) after
// griddepcontrol.wait; consumer warp w owns tiles w % TG + i TG (TG = 8 / WK) and chunks with index % WK == w / TG.
// Partial units go to their owner CTA (unit % CS) by st.async; the owner sums, stages bf16, stores rows < m.
struct SkP {
  const uint8_t* W;
  __nv_bfloat16* out;
  const uint8_t* eblk;
  int ebytes;
  float scale;
  int m, N, cpc, pdl;
};
constexpr int SKC_NWC = 8, SKC_MAXST = 16, SKC_NTHR = 320;  // 8 consumer warps, the producer, the escape warp
OKC_DEV uint32_t skz_dec(uint32_t w, uint32_t cw, int j) {
  uint32_t p;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(p) : "r"(w), "r"(0x38003800u), "r"((j & 1) ? 0x7352u : 0x7150u));
  return p | (__funnelshift_l(cw, cw, 4 * j) & 0x87008700u);
}

template <int NT, int TPC, int CS, int WK, int ST, int CPS>
__global__ void __launch_bounds__(SKC_NTHR, (CS >= 4 ? 2 : 1)) skc_kernel(const __grid_constant__ Tmap tmx, const SkP p) {
  constexpr int TG = SKC_NWC / WK, TPW = (TPC + TG - 1) / TG, UB = 1536;
  constexpr int XBOX = NT * 1024, XBS = CPS * XBOX, WBS = CPS * TPC * UB, SB = XBS + WBS;
  constexpr int NU = TPC * NT, UPO = (NU + CS - 1) / CS, NSL = CS * WK;
  constexpr bool STA = CS > 1;
  static_assert(SKC_NWC % WK == 0 && ST <= SKC_MAXST && CS <= 8 && SB % 1024 == 0 && TPW <= 16 && CPS <= 16 &&
                    NT * 8 <= 32, "skc plan");
  extern __shared__ uint8_t smem_raw[];
  __shared__ __align__(8) uint64_t bars[2 * SKC_MAXST + 1];
  uint8_t* smem = align1024(smem_raw);
  const uint32_t sb = smem_u32(smem), fullb = smem_u32(bars), emptyb = fullb + 8 * SKC_MAXST;
  const uint32_t rbar = fullb + 16 * SKC_MAXST, rbuf = sb + ST * SB, eoff = NSL * UPO * 512;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int z = blockIdx.x, grp = blockIdx.y, ns = p.cpc / CPS, m = p.m;
  const int nown = (NU - z + CS - 1) / CS;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mbar_init(fullb + 8 * s, 1);
      mbar_init(emptyb + 8 * s, SKC_NWC + 1);
    }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
  }
  __syncthreads();
  if (STA && tid == 0) mbar_expect_tx(rbar, (uint32_t)nown * NSL * 512);
  if (CS > 1) cl_arrive_relaxed();  // peers must have started before the DSMEM pushes (waited on below)
  float acc[TPW][NT][4];
#pragma unroll
  for (int a = 0; a < TPW; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const int tl = warp % TG, kp = warp / TG;
  if (warp == SKC_NWC) {
    if (lane == 0) {
      const uint8_t* wsrc = p.W + (size_t)(grp * CS + z) * p.cpc * (TPC * UB);
      const int pre = min(ST, ns), c0 = z * p.cpc;
      const uint32_t eby = (uint32_t)p.ebytes;
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      mbar_expect_tx(fullb, (uint32_t)SB + eby);
      bulk_g2s(rbuf + eoff, p.eblk + (size_t)(grp * CS + z) * eby, eby, fullb);  // prepare-time data
      bulk_g2s_hint(sb + XBS, wsrc, WBS, fullb, pol);
      for (int i = 1; i < pre; ++i) {
        mbar_expect_tx(fullb + 8 * i, (uint32_t)SB);
        bulk_g2s_hint(sb + i * SB + XBS, wsrc + (size_t)i * WBS, WBS, fullb + 8 * i, pol);
      }
      pdl_wait();
      // The previous grid wrote x through the generic proxy; the TMA loads below use the async proxy.
      asm volatile("fence.proxy.async.global;" ::: "memory");
      for (int i = 0; i < ns; ++i) {
        const int s = i % ST;
        const uint32_t fb = fullb + 8 * s, base = sb + s * SB;
        if (i >= pre) {
          mbar_wait(emptyb + 8 * s, ((i / ST) + 1) & 1);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // consumers read the slot with generic ld.shared
          mbar_expect_tx(fb, (uint32_t)SB);
          bulk_g2s_hint(base + XBS, wsrc + (size_t)i * WBS, WBS, fb, pol);
        }
#pragma unroll
        for (int cc = 0; cc < CPS; ++cc) tma_2d(base + cc * XBOX, &tmx, fb, (c0 + i * CPS + cc) * 64, 0);
      }
    }
    __syncwarp();
  } else if (warp == SKC_NWC + 1) {
    // Escape warp: eacc += (original / scale - clamped / scale) x; lane = token.
    float* eacc = reinterpret_cast<float*>(smem + ST * SB + eoff + p.ebytes);
    for (int e = lane; e < NU * 128; e += 32) eacc[e] = 0.f;
    const int2* ent = reinterpret_cast<const int2*>(smem + ST * SB + eoff + 64);
    int ec = 0, en = 0, enext = -1;
    for (int i = 0; i < ns; ++i) {
      const int s = i % ST;
      mbar_wait(fullb + 8 * s, (i / ST) & 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (i == 0) {
        en = *reinterpret_cast<const int*>(smem + ST * SB + eoff);
        enext = en > 0 ? (ent[0].x >> 18) : -1;
      }
      const uint8_t* xst = smem + s * SB;
      while (enext == i) {
        const int2 ee = ent[ec];
        const int w0 = ee.x, cl = w0 & 63, rr = (w0 >> 6) & 255, ecc = (w0 >> 14) & 15;
        if (lane < 8 * NT) {
          const int tk = lane & 7, r = rr & 15, u = (rr >> 4) * NT + (lane >> 3);
          const float xv = __uint_as_float((uint32_t)(*reinterpret_cast<const uint16_t*>(
                               xst + ecc * XBOX + lane * 128 + (((cl >> 3) ^ tk) << 4) + ((cl & 7) << 1))) << 16);
          const float delta = __uint_as_float((uint32_t)ee.y & 0xFFFF0000u) -
                              __uint_as_float((uint32_t)ee.y << 16);
          eacc[(u * 32 + (r & 7) * 4 + (tk >> 1)) * 4 + (r >> 3) * 2 + (tk & 1)] += delta * xv;
        }
        ++ec;
        enext = ec < en ? (ent[ec].x >> 18) : -1;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(emptyb + 8 * s);
    }
  } else if (warp < SKC_NWC) {
    const int g = lane >> 2, t = lane & 3;
    // x row 8 nb + g of a box: 16-byte chunks 2t, 2t + 1 at (chunk ^ g) under the 128B swizzle.
    const int xo0 = ((2 * t) ^ g) * 16 + g * 128, xo1 = ((2 * t + 1) ^ g) * 16 + g * 128;
    for (int i = 0; i < ns; ++i) {
      const int s = i % ST;
      mbar_wait(fullb + 8 * s, (i / ST) & 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();  // lanes leave the spin loop independently: reconverge before the .aligned mma
      const uint8_t* xst = smem + s * SB;
      const uint8_t* wst = xst + XBS;
      uint4 xa[CPS][NT][2], wa[CPS][TPW][3];
#pragma unroll
      for (int cc = 0; cc < CPS; ++cc) {
        if (WK > 1 && ((i * CPS + cc) % WK) != kp) continue;
#pragma unroll
        for (int nb = 0; nb < NT; ++nb) {
          const uint8_t* xb = xst + cc * XBOX + nb * 1024;
          xa[cc][nb][0] = *reinterpret_cast<const uint4*>(xb + xo0);
          xa[cc][nb][1] = *reinterpret_cast<const uint4*>(xb + xo1);
        }
#pragma unroll
        for (int jt = 0; jt < TPW; ++jt) {
          const int j = tl + jt * TG;
          if (TPC % TG == 0 || j < TPC) {
            const uint4* ap = reinterpret_cast<const uint4*>(wst + (cc * TPC + j) * UB) + lane;
#pragma unroll
            for (int q = 0; q < 3; ++q) wa[cc][jt][q] = ap[q * 32];
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(emptyb + 8 * s);
#pragma unroll
      for (int cc = 0; cc < CPS; ++cc) {
        if (WK > 1 && ((i * CPS + cc) % WK) != kp) continue;
#pragma unroll
        for (int jt = 0; jt < TPW; ++jt) {
          const int j = tl + jt * TG;
          if (TPC % TG == 0 || j < TPC) {
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4) {
              const uint4 bp = wa[cc][jt][s4 >> 1], cv = wa[cc][jt][2];
              const uint32_t w0 = (s4 & 1) ? bp.z : bp.x, w1 = (s4 & 1) ? bp.w : bp.y;
              const uint32_t cw = s4 == 0 ? cv.x : s4 == 1 ? cv.y : s4 == 2 ? cv.z : cv.w;
              const uint32_t a[4] = {skz_dec(w0, cw, 0), skz_dec(w0, cw, 1), skz_dec(w1, cw, 2), skz_dec(w1, cw, 3)};
#pragma unroll
              for (int nb = 0; nb < NT; ++nb) {
                const uint4& b = xa[cc][nb][s4 >> 1];
                mma16816(acc[jt][nb], a, (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
              }
            }
          }
        }
      }
    }
  }
  __syncwarp();
  if (CS > 1) cl_wait_acquire();
  if (warp <= SKC_NWC + 1 && warp != SKC_NWC)
    asm volatile("bar.sync 1, %0;" ::"n"(32 * (SKC_NWC + 1)) : "memory");  // the escape warp's eacc is complete
  // Push every partial unit (+ the escape corrections, by the kp 0 warps) to its owner's receive buffer [CS * WK
  // slots][UPO units][32 lanes] float4.
  if (warp < SKC_NWC) {
    const float4* eacc4 = reinterpret_cast<const float4*>(smem + ST * SB + eoff + p.ebytes);
#pragma unroll
    for (int jt = 0; jt < TPW; ++jt) {
      const int j = tl + jt * TG;
      if (TPC % TG == 0 || j < TPC) {
#pragma unroll
        for (int nb = 0; nb < NT; ++nb) {
          const int u = j * NT + nb, own = u % CS, lu = u / CS, sl = z * WK + kp;
          const uint32_t dst = rbuf + (uint32_t)(((sl * UPO + lu) * 32 + lane) * 16);
          float4 v = make_float4(acc[jt][nb][0], acc[jt][nb][1], acc[jt][nb][2], acc[jt][nb][3]);
          if (kp == 0) {
            const float4 e = eacc4[u * 32 + lane];
            v.x += e.x;
            v.y += e.y;
            v.z += e.z;
            v.w += e.w;
          }
          if (STA) {
            asm volatile(
                "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, %0, %1;\nmapa.shared::cluster.u32 rb, %2, %1;\n"
                "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [ra], {%3, %4, %5, %6}, [rb];\n}\n"
                ::"r"(dst), "r"((uint32_t)own), "r"(rbar), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
          } else {
            *reinterpret_cast<float4*>(smem + (dst - sb)) = v;
          }
        }
      }
    }
  }
  if (STA) {
    mbar_wait(rbar, 0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();  // own warps are past the ring (staging reuses it)
  } else {
    __syncthreads();
  }
  if (p.pdl) pdl_trigger();
  __nv_bfloat16* stile = reinterpret_cast<__nv_bfloat16*>(smem);  // the drained ring: [UPO][8 tokens][16 rows]
  const float4* rb = reinterpret_cast<const float4*>(smem + ST * SB);
  for (int e = tid; e < nown * 32; e += SKC_NTHR) {
    const int lu = e >> 5, ln = e & 31;
    float4 a = rb[lu * 32 + ln];
#pragma unroll
    for (int sl = 1; sl < NSL; ++sl) {
      const float4 v = rb[(sl * UPO + lu) * 32 + ln];
      a.x += v.x;
      a.y += v.y;
      a.z += v.z;
      a.w += v.w;
    }
    const int gg = ln >> 2, tt = ln & 3;
    const int i0 = lu * 128 + (2 * tt) * 16 + gg, i1 = i0 + 16;
    stile[i0] = __float2bfloat16_rn(a.x * p.scale);
    stile[i1] = __float2bfloat16_rn(a.y * p.scale);
    stile[i0 + 8] = __float2bfloat16_rn(a.z * p.scale);
    stile[i1 + 8] = __float2bfloat16_rn(a.w * p.scale);
  }
  __syncthreads();
  const int n0 = grp * TPC * 16;
  for (int e = tid; e < nown * 16; e += SKC_NTHR) {
    const int lu = e >> 4, r = e & 15, tk = r >> 1, h = r & 1;
    const int u = lu * CS + z, j = u / NT, nb = u % NT, tok = 8 * nb + tk;
    if (tok < m)
      *reinterpret_cast<uint4*>(p.out + (size_t)tok * p.N + n0 + j * 16 + h * 8) =
          *reinterpret_cast<const uint4*>(stile + lu * 128 + tk * 16 + h * 8);
  }
}

// (NT 8-token blocks, TPC row tiles per CTA, CS CTAs per cluster along K, WK warps per tile along K, ST ring stages,
// CPS chunks per stage): the plans srt/okc/layer.py dispatches.
#define OKC_SKC_PLANS(X)                                                                                         \
  X(1, 6, 8, 1, 3, 1) X(2, 6, 8, 1, 3, 1) X(4, 6, 8, 1, 3, 1) X(1, 4, 2, 2, 6, 2) X(2, 4, 2, 1, 6, 2)              \
  X(4, 4, 2, 2, 6, 2)

// ---- the router above the side stream's batched GEMM: part [S, m, 2 NO] FP32 K-slice partials of x . [hi | lo]^T
// -> out [m, NO] FP32 (PDL launch: its predecessor is the batched GEMM on the same stream) ----
template <int S>
__global__ void __launch_bounds__(256) rsum_kernel(const float4* __restrict__ part, float4* __restrict__ out, int m,
                                                   int no4) {
  pdl_wait();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= m * no4) return;
  const int t = i / no4, o = i - t * no4;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float4* p = part + ((size_t)s * m + t) * (2 * no4) + o;
    const float4 v0 = ld_cg4f(p), v1 = ld_cg4f(p + no4);
    a.x += v0.x + v1.x;
    a.y += v0.y + v1.y;
    a.z += v0.z + v1.z;
    a.w += v0.w + v1.w;
  }
  out[i] = a;
}

// ---- residual boundaries ----
OKC_DEV void st_peer(float* p, uint32_t rank, float v) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(r), "f"(v) : "memory");
}
OKC_DEV void ld8(const float* p, float* d) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
  d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w; d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
}

// One token's 8192 channels over a cluster of CS CTAs:
//   b = bf16(branch * gb) if GB, else branch; zero past bcols (the column-slice contract);
//   s' = alpha * s + beta * bf16(b * rsqrt(mean(b^2) + 1e-8));
//   h = bf16(s' * rsqrt(mean(s'^2) + 1e-5) * gh).
// Two cluster reductions preserve the stock SM90 BF16 phase boundaries and square the actual FP32 s'.
// Each phase has separate receive slots: no peer can overwrite a first-phase value still being read.
// PDL: it releases its dependents at entry; s_in (complete before the kernel's predecessor began: the layer input,
// or the attention boundary's output), alpha, beta and the gains load before griddepcontrol.wait, the branch after.
template <bool GB, int CS>
__global__ void __launch_bounds__(CS == 8 ? 128 : 256) boundary_kernel(
    const float* __restrict__ s_in, const __nv_bfloat16* branch, int bcols, const float* __restrict__ alpha,
    const float* __restrict__ beta, const float* __restrict__ gb, const float* __restrict__ gh,
    float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out) {
  constexpr int NT = CS == 8 ? 128 : 256;
  constexpr int NW = NT / 32;
  constexpr int KC = 1024 / CS / NT;  // 8-channel chunks per thread
  __shared__ float red[NW];
  __shared__ float slot[2][CS];
  const int t = blockIdx.x / CS, rank = blockIdx.x % CS, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q0 = rank * (1024 / CS) + tid;
  pdl_trigger();
  if (CS > 1) cl_arrive_relaxed();
  float a[8 * KC], be[8 * KC], gg[8 * KC], gbv[GB ? 8 * KC : 1];
#pragma unroll
  for (int k = 0; k < KC; ++k) {
    const int q = q0 + k * NT;
    float s[8];
    const float4* sp = reinterpret_cast<const float4*>(s_in + (size_t)t * 8192) + 2 * q;
    const float4 s0 = __ldcg(sp), s1 = __ldcg(sp + 1);
    s[0] = s0.x; s[1] = s0.y; s[2] = s0.z; s[3] = s0.w; s[4] = s1.x; s[5] = s1.y; s[6] = s1.z; s[7] = s1.w;
    ld8(alpha + 8 * q, a + 8 * k);
    ld8(beta + 8 * q, be + 8 * k);
    ld8(gh + 8 * q, gg + 8 * k);
    if (GB) ld8(gb + 8 * q, gbv + 8 * k);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[8 * k + i] *= s[i];
  }
  float p0 = 0.f;
  pdl_wait();
  float u[8 * KC];
#pragma unroll
  for (int k = 0; k < KC; ++k) {
    const int q = q0 + k * NT;
    if (8 * q < bcols) {
      const uint4 v = ld_cg4(reinterpret_cast<const uint4*>(branch + (size_t)t * bcols) + q);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        const float b0 = GB ? __bfloat162float(__float2bfloat16_rn(f.x * gbv[8 * k + 2 * i])) : f.x;
        const float b1 = GB ? __bfloat162float(__float2bfloat16_rn(f.y * gbv[8 * k + 2 * i + 1])) : f.y;
        p0 = fmaf(b0, b0, p0);
        p0 = fmaf(b1, b1, p0);
        u[8 * k + 2 * i] = b0;
        u[8 * k + 2 * i + 1] = b1;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) u[8 * k + i] = 0.f;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) p0 += __shfl_xor_sync(0xffffffffu, p0, o);
  if (lane == 0) red[warp] = p0;
  __syncthreads();
  cl_wait_acquire();  // every CTA of the cluster has started: its shared memory is live
  if (tid < CS) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += red[w];
    st_peer(&slot[0][rank], (uint32_t)tid, v);
  }
  cl_sync();  // all first-phase red reads / remote stores complete before red is reused
  float sum_b2 = 0.f;
#pragma unroll
  for (int r = 0; r < CS; ++r) sum_b2 += slot[0][r];
  const float rb = rsqrtf(sum_b2 * (1.f / 8192.f) + 1e-8f);
  float p1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8 * KC; ++i) {
    const float normed_b = __bfloat162float(__float2bfloat16_rn(u[i] * rb));
    u[i] = a[i] + be[i] * normed_b;
    p1 = fmaf(u[i], u[i], p1);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) p1 += __shfl_xor_sync(0xffffffffu, p1, o);
  if (lane == 0) red[warp] = p1;
  __syncthreads();
  if (tid < CS) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += red[w];
    st_peer(&slot[1][rank], (uint32_t)tid, v);
  }
  cl_sync();  // all remote accesses complete; remaining slot reads are CTA-local, safe across peer exits
  float sum_s2 = 0.f;
#pragma unroll
  for (int r = 0; r < CS; ++r) sum_s2 += slot[1][r];
  const float rs = rsqrtf(sum_s2 * (1.f / 8192.f) + 1e-5f);
#pragma unroll
  for (int k = 0; k < KC; ++k) {
    const int q = q0 + k * NT;
    const float* sn = u + 8 * k;
    float4* so = reinterpret_cast<float4*>(s_out + (size_t)t * 8192) + 2 * q;
    so[0] = make_float4(sn[0], sn[1], sn[2], sn[3]);
    so[1] = make_float4(sn[4], sn[5], sn[6], sn[7]);
    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      op[i] = __floats2bfloat162_rn(sn[2 * i] * rs * gg[8 * k + 2 * i], sn[2 * i + 1] * rs * gg[8 * k + 2 * i + 1]);
    reinterpret_cast<uint4*>(h_out + (size_t)t * 8192)[q] = o;
  }
}

// ---- host ----
template <typename Kern, typename... Args>
void launch(Kern kern, dim3 grid, int block, size_t smem, int cluster_x, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(block, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (cluster_x > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = cluster_x;
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// x [m, K] bf16 as a TMA map: boxes of box_rows x 64 columns, 128B swizzle; rows past m read as zero.
Tmap make_xmap(const at::Tensor& x, int box_rows) {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<EncodeTiledFn>(p);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)x.size(1) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  Tmap t;
  static_assert(sizeof(CUtensorMap) == sizeof(Tmap), "tensor map size");
  memcpy(&t, &m, sizeof(t));
  return t;
}

typedef void (*SkcFn)(const Tmap, const SkP);
SkcFn skc_pick(int nt, int tpc, int cs, int wk, int st, int cps) {
#define OKC_X(A, B, C, D, E, F) \
  if (nt == A && tpc == B && cs == C && wk == D && st == E && cps == F) return skc_kernel<A, B, C, D, E, F>;
  OKC_SKC_PLANS(OKC_X)
#undef OKC_X
  return nullptr;
}
size_t skc_smem(int nt, int tpc, int cs, int wk, int st, int cps, int ebytes) {
  const int nu = tpc * nt, upo = (nu + cs - 1) / cs;
  return (size_t)st * (cps * nt * 1024 + cps * tpc * 1536) + (size_t)cs * wk * upo * 512 + ebytes + nu * 512 + 1024;
}

}  // namespace okc_layer

// Plan check for the host: dynamic shared memory the skc plan needs, or -1 if it is not compiled in.
int64_t skc_plan_smem(int64_t m, int64_t tpc, int64_t cs, int64_t wk, int64_t st, int64_t cps, int64_t ebytes) {
  using namespace okc_layer;
  const int nt = m <= 8 ? 1 : m <= 16 ? 2 : 4;
  if (skc_pick(nt, (int)tpc, (int)cs, (int)wk, (int)st, (int)cps) == nullptr) return -1;
  return (int64_t)skc_smem(nt, (int)tpc, (int)cs, (int)wk, (int)st, (int)cps, (int)ebytes);
}

// out [m, N] = x [m <= 32, K] W^T for W in skc's 12-bit packing (W: uint8, the rows' groups [G][cs][K / 64 cs][tpc]
// [1536]; esc: int32 [G * cs, >= 16] escape blocks; scale 2^(e0 - 112)). pdl: launch programmatically dependent
// (same-stream chains only), releasing dependents once x is no longer read.
void skc_forward(at::Tensor W, at::Tensor esc, double scale, at::Tensor x, at::Tensor out, int64_t tpc, int64_t cs,
                 int64_t wk, int64_t st, int64_t cps, bool pdl) {
  const c10::cuda::OptionalCUDAGuard device_guard(W.device());
  using namespace okc_layer;
  const int m = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  const int nt = m <= 8 ? 1 : m <= 16 ? 2 : 4;
  const int chunks = K / 64, cpc = chunks / (int)cs, G = N / (16 * (int)tpc);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && W.is_contiguous() && out.size(0) == m && m >= 1 && m <= 32 &&
                  out.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16 &&
                  W.scalar_type() == at::kByte && K % 64 == 0 && chunks % cs == 0 && cpc % cps == 0 &&
                  N % (16 * tpc) == 0 && W.numel() >= (int64_t)N * K * 3 / 2 && esc.scalar_type() == at::kInt &&
                  esc.dim() == 2 && esc.is_contiguous() && esc.size(0) >= (int64_t)G * cs && esc.size(1) >= 16 &&
                  esc.size(1) % 4 == 0,
              "skc layout");
  const SkcFn kern = skc_pick(nt, (int)tpc, (int)cs, (int)wk, (int)st, (int)cps);
  TORCH_CHECK(kern != nullptr, "unsupported skc plan");
  static std::set<const void*> ready;
  if (!ready.count((const void*)kern)) {
    cudaFuncAttributes fa;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, (const void*)kern));
    int dev, max_smem;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)(max_smem - fa.sharedSizeBytes)));
    ready.insert((const void*)kern);
  }
  SkP p;
  p.W = reinterpret_cast<const uint8_t*>(W.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.eblk = reinterpret_cast<const uint8_t*>(esc.data_ptr());
  p.ebytes = (int)esc.size(1) * 4;
  p.scale = (float)scale;
  p.m = m;
  p.N = N;
  p.cpc = cpc;
  p.pdl = pdl ? 1 : 0;
  const Tmap tm = make_xmap(x, nt * 8);
  launch(kern, dim3((int)cs, G, 1), SKC_NTHR, skc_smem(nt, (int)tpc, (int)cs, (int)wk, (int)st, (int)cps, p.ebytes),
         (int)cs, pdl, tm, p);
}

void rsum_forward(at::Tensor part, at::Tensor out) {
  const c10::cuda::OptionalCUDAGuard device_guard(part.device());
  using namespace okc_layer;
  const int S = (int)part.size(0), m = (int)part.size(1), no4 = (int)out.size(1) / 4;
  TORCH_CHECK(part.is_contiguous() && out.is_contiguous() && part.scalar_type() == at::kFloat &&
                  out.scalar_type() == at::kFloat && out.size(0) == m && part.size(2) == 8 * no4 && no4 * 4 == out.size(1),
              "rsum layout");
  void (*kern)(const float4*, float4*, int, int) = S == 4 ? rsum_kernel<4> : S == 8 ? rsum_kernel<8> : nullptr;
  TORCH_CHECK(kern != nullptr, "rsum: S must be 4 or 8");
  launch(kern, dim3((m * no4 + 255) / 256), 256, 0, 1, true, reinterpret_cast<const float4*>(part.data_ptr<float>()),
         reinterpret_cast<float4*>(out.data_ptr<float>()), m, no4);
}

// s_out = alpha * s + beta * rmsnorm(branch [* gb]) (eps 1e-8), h = bf16(rmsnorm(s_out) * gh) (eps 1e-5); branch
// [T, bcols] with bcols = 8192 or a column slice (zeros beyond); gb may be empty. A cluster of 8 CTAs per token up
// to cs8_max tokens, of 4 above (srt/okc/layer.py uses it up to 56 tokens). PDL launch.
void boundary(at::Tensor s, at::Tensor branch, at::Tensor alpha, at::Tensor beta, at::Tensor gb, at::Tensor gh,
              at::Tensor s_out, at::Tensor h_out, int64_t cs8_max) {
  const c10::cuda::OptionalCUDAGuard device_guard(s.device());
  using namespace okc_layer;
  const int T = (int)s.size(0);
  TORCH_CHECK(s.size(1) == 8192 && s.is_contiguous() && branch.is_contiguous() && branch.size(1) % 8 == 0 &&
                  branch.size(0) == T && branch.scalar_type() == at::kBFloat16 && s.scalar_type() == at::kFloat &&
                  alpha.numel() == 8192 && beta.numel() == 8192 && gh.numel() == 8192 &&
                  (gb.numel() == 0 || gb.numel() == 8192) && s_out.is_contiguous() && h_out.is_contiguous(),
              "boundary: unexpected inputs");
  if (T == 0) return;
  auto run = [&](auto kern, int cs, int nt) {
    launch(kern, dim3(T * cs), nt, 0, cs, true, (const float*)s.data_ptr<float>(),
           reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)branch.size(1),
           (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
           gb.numel() ? (const float*)gb.data_ptr<float>() : (const float*)nullptr, (const float*)gh.data_ptr<float>(),
           s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()));
  };
  const bool g = gb.numel() > 0;
  if (T <= cs8_max) g ? run(boundary_kernel<true, 8>, 8, 128) : run(boundary_kernel<false, 8>, 8, 128);
  else g ? run(boundary_kernel<true, 4>, 4, 256) : run(boundary_kernel<false, 4>, 4, 256);
}

// rr_kernel: register-ring streaming of the lossless 12-bit weight (skc units: 1536 B = 16 rows x 64 cols in mma
// A-fragment order, decoded in registers) for m <= 32 tokens. No mbarriers and no shared memory on the weight path:
// every warp streams its own contiguous unit range with ld.global.nc into a register ring of D units; x uses coherent
// global loads after the PDL wait and feeds mma.sync m16n8k16 as B.
// CTA (grp, z): R x WK warps; warp (r, kq) owns MT row tiles (rows 16 ((grp R + r) MT + mt) ..) over NCH chunks of 64
// cols starting at chunk z (WK NCH) + kq NCH. Cluster (1, S, 1) along K. Reduction: every warp pushes its
// (tile, 8-token block) units (32 lanes x float4) by st.async into the owner rank's receive buffer (owner = unit % S)
// on that rank's mbarrier; owners sum the slots and store BF16. A plan with S == 1, WK == 8, NCH == 16 (CTA1) has no
// cluster: warps write their units to shared memory and the CTA sums them after __syncthreads.
// One extra warp applies the escapes (weights outside the 16-binade window), see below.

namespace rr {
using okc_layer::cl_arrive_relaxed;
using okc_layer::cl_wait_acquire;
using okc_layer::skz_dec;
using okc_moe::mbar_expect_tx;
using okc_moe::mbar_init;
using okc_moe::mma16816;
using okc_moe::pdl_trigger;
using okc_moe::pdl_wait;
using okc_moe::smem_u32;

// Weight stream loads: read once, no L1 allocation.
OKC_DEV uint4 ldw(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
// Coherent L1 loads after griddepcontrol.wait and its acquire/release fence. Immutable weights alone use .nc.
OKC_DEV uint4 ldx(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
OKC_DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}
OKC_DEV void push(uint32_t dst, uint32_t own, uint32_t bar, float4 v) {
  asm volatile(
      "{\n.reg .b32 ra, rb;\nmapa.shared::cluster.u32 ra, %0, %1;\nmapa.shared::cluster.u32 rb, %2, %1;\n"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [ra], {%3, %4, %5, %6}, [rb];\n}\n" ::"r"(dst),
      "r"(own), "r"(bar), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
      : "memory");
}

struct RrP {
  const uint8_t* W;        // the SKC bank [N / (16 PTPC)][PCS][C / PCS][PTPC][1536]
  const __nv_bfloat16* x;  // [m][K]
  __nv_bfloat16* out;      // [m][N]
  const int* eblk;         // [G * S][estride] int32 escape blocks (see rr_kernel)
  unsigned long long* ts;  // reserved, unused: keeps the kernel parameter layout
  float scale;
  int m, N, K, C, pdl, estride;
};
OKC_DEV float ldx_bf16(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return __uint_as_float((uint32_t)v << 16);
}

// Escape warp (warp R WK). Its CTA's block (int32: [0] entry count, entries from [16]: (col in the CTA's K range |
// row in group << 14, BF16 pair (w / scale) << 16 | (clamped decode / scale))) is prepare-time data: lane l loads
// entry l together with the count at entry, so after the x wait one round of x loads covers the first 32 entries
// (later ones, rare, take a second round). eacc[unit][fragment lane] += (hi - lo) x with lane = token, pushed to the
// owners as S extra slots (one per rank).
template <int NT, int R, int WK, int MT, int S, int NCH, int D, int XD, int MB, int PTPC, int PCS>
__global__ void __launch_bounds__(32 * R * WK + 32, MB) rr_kernel(const RrP p) {
  constexpr int NTHR = 32 * R * WK, NU = R * MT * NT, UPO = (NU + S - 1) / S, NSL = S * WK;
  constexpr int NSLT = NSL + S;
  constexpr bool CTA1 = S == 1 && WK == 8 && NCH == 16;
  static_assert(D >= 2 && XD >= 2 && S <= 8, "plan");
  // [NSLT][UPO][32] receive slots; eacc [NU][32] float4, then xe [cap][32] float
  extern __shared__ float4 rbuf[];
  __shared__ __align__(8) uint64_t rbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r = warp % R, kq = warp / R, grp = blockIdx.x, z = blockIdx.y;
  const int nown = (NU - z + S - 1) / S;
  const int m = p.m, N = p.N;
  const uint32_t rb0 = smem_u32(rbuf), bar = smem_u32(&rbar);
  if (!CTA1 && tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp == R * WK) {
    const int* eb = p.eblk + (size_t)(grp * S + z) * p.estride;
    const int2* ent = reinterpret_cast<const int2*>(eb + 16);
    const int cap = (p.estride - 16) >> 1;
    const int2 mine = lane < cap ? ent[lane] : make_int2(0, 0);
    const int en = eb[0];
    float* eacc = reinterpret_cast<float*>(rbuf + NSLT * UPO * 32);
    float* xe = eacc + NU * 128;
    for (int e = lane; e < NU * 128; e += 32) eacc[e] = 0.f;
    __syncthreads();
    if (S > 1) cl_arrive_relaxed();
    pdl_wait();
    const int k0 = z * (WK * NCH * 64);
    for (int e0 = 0; e0 < en; e0 += 32) {
      const int e = e0 + lane;
      if (e < en) {
        const int col = k0 + ((e0 == 0 ? mine.x : ent[e].x) & 16383);
#pragma unroll
        for (int tk = 0; tk < 8 * NT; ++tk) xe[e * 32 + tk] = tk < m ? ldx_bf16(p.x + (size_t)tk * p.K + col) : 0.f;
      }
    }
    __syncwarp();
    if (lane < 8 * NT) {
      const int tk = lane & 7;
      for (int e = 0; e < en; ++e) {
        const int2 ee = ent[e];
        const int rr = ee.x >> 14, rw = rr & 15, u = (rr >> 4) * NT + (lane >> 3);
        eacc[(u * 32 + (rw & 7) * 4 + (tk >> 1)) * 4 + (rw >> 3) * 2 + (tk & 1)] +=
            (__uint_as_float((uint32_t)ee.y & 0xFFFF0000u) - __uint_as_float((uint32_t)ee.y << 16)) * xe[e * 32 + lane];
      }
    }
    __syncwarp();
    if (S > 1) cl_wait_acquire();
    const float4* eacc4 = reinterpret_cast<const float4*>(eacc);
    for (int u = 0; u < NU; ++u) {
      if constexpr (CTA1) rbuf[((NSL + z) * UPO + u / S) * 32 + lane] = eacc4[u * 32 + lane];
      else push(rb0 + (uint32_t)((((NSL + z) * UPO + u / S) * 32 + lane) * 16), (uint32_t)(u % S), bar, eacc4[u * 32 + lane]);
    }
    if constexpr (CTA1) __syncthreads();
    return;
  }
  const int ch0 = z * (WK * NCH) + kq * NCH;
  // Read the existing SKC bank directly: no second canonical RR copy per layer.
  auto unit = [&](int mt, int c) {
    const int tile = (grp * R + r) * MT + mt, ch = ch0 + c, cpc = p.C / PCS;
    const size_t u = ((size_t)(tile / PTPC) * PCS + ch / cpc) * cpc * PTPC +
                     (ch % cpc) * PTPC + tile % PTPC;
    return reinterpret_cast<const uint4*>(p.W) + u * 96 + lane;
  };
  uint4 wr[D][MT][3];
#pragma unroll
  for (int i = 0; i < D - 1; ++i)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int q = 0; q < 3; ++q) wr[i][mt][q] = ldw(unit(mt, i) + q * 32);
  __syncthreads();
  if (!CTA1 && tid == 0) mbar_expect_tx(bar, (uint32_t)nown * NSLT * 512);
  if (S > 1) cl_arrive_relaxed();
  pdl_wait();
  if (p.pdl) asm volatile("fence.acq_rel.gpu;" ::: "memory");  // no stale L1 lines of x
  const uint4* xp[NT];
#pragma unroll
  for (int nb = 0; nb < NT; ++nb)
    xp[nb] = reinterpret_cast<const uint4*>(p.x + (size_t)min(8 * nb + g, m - 1) * p.K + ch0 * 64 + 16 * t);
  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nb = 0; nb < NT; ++nb)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nb][i] = 0.f;
  uint4 xr[XD][NT][2];
#pragma unroll
  for (int i = 0; i < XD - 1; ++i)
#pragma unroll
    for (int nb = 0; nb < NT; ++nb) {
      xr[i][nb][0] = ldx(xp[nb] + i * 8);
      xr[i][nb][1] = ldx(xp[nb] + i * 8 + 1);
    }
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    if (c + D - 1 < NCH) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 3; ++q) wr[(c + D - 1) % D][mt][q] = ldw(unit(mt, c + D - 1) + q * 32);
    }
    if (c + XD - 1 < NCH) {
#pragma unroll
      for (int nb = 0; nb < NT; ++nb) {
        xr[(c + XD - 1) % XD][nb][0] = ldx(xp[nb] + (c + XD - 1) * 8);
        xr[(c + XD - 1) % XD][nb][1] = ldx(xp[nb] + (c + XD - 1) * 8 + 1);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint4 cv = wr[c % D][mt][2];
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint4 bp = wr[c % D][mt][s4 >> 1];
        const uint32_t w0 = (s4 & 1) ? bp.z : bp.x, w1 = (s4 & 1) ? bp.w : bp.y;
        const uint32_t cw = s4 == 0 ? cv.x : s4 == 1 ? cv.y : s4 == 2 ? cv.z : cv.w;
        const uint32_t a[4] = {skz_dec(w0, cw, 0), skz_dec(w0, cw, 1), skz_dec(w1, cw, 2), skz_dec(w1, cw, 3)};
#pragma unroll
        for (int nb = 0; nb < NT; ++nb) {
          const uint4& b = xr[c % XD][nb][s4 >> 1];
          mma16816(acc[mt][nb], a, (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
        }
      }
    }
  }
  if (S > 1) cl_wait_acquire();
  const int sl = z * WK + kq;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nb = 0; nb < NT; ++nb) {
      const int u = (r * MT + mt) * NT + nb;
      if constexpr (CTA1) {
        rbuf[(sl * UPO + u / S) * 32 + lane] =
            make_float4(acc[mt][nb][0], acc[mt][nb][1], acc[mt][nb][2], acc[mt][nb][3]);
      } else {
        push(rb0 + (uint32_t)(((sl * UPO + u / S) * 32 + lane) * 16), (uint32_t)(u % S), bar,
             make_float4(acc[mt][nb][0], acc[mt][nb][1], acc[mt][nb][2], acc[mt][nb][3]));
      }
    }
  if constexpr (CTA1) __syncthreads();
  if (tid >= nown * 32) return;
  if constexpr (!CTA1) mbar_wait(bar, 0);
  for (int e = tid; e < nown * 32; e += NTHR) {
    const int lu = e >> 5;
    float4 a = rbuf[lu * 32 + lane];
#pragma unroll
    for (int s = 1; s < NSLT; ++s) {
      const float4 v = rbuf[(s * UPO + lu) * 32 + lane];
      a.x += v.x;
      a.y += v.y;
      a.z += v.z;
      a.w += v.w;
    }
    const int u = lu * S + z, jj = u / NT, nb = u % NT, tk = 8 * nb + 2 * t;
    __nv_bfloat16* o = p.out + (size_t)tk * N + (grp * R * MT + jj) * 16 + g;
    if (tk < m) {
      o[0] = __float2bfloat16_rn(a.x * p.scale);
      o[8] = __float2bfloat16_rn(a.z * p.scale);
    }
    if (tk + 1 < m) {
      o[N] = __float2bfloat16_rn(a.y * p.scale);
      o[N + 8] = __float2bfloat16_rn(a.w * p.scale);
    }
  }
  if (p.pdl) pdl_trigger();
}

}  // namespace rr

// RR plans (variant, NT, R, WK, MT, S, NCH, D, XD, MB, PTPC, PCS); PTPC / PCS describe the shared SKC bank.
#define OKC_RR_PLANS(X) \
  X(0, 1,1,8,1,1,16,4,2,0,6,8) \
  X(1, 2,2,2,1,8,8,4,2,0,6,8) \
  X(2, 1,1,8,1,1,16,4,2,0,4,2) \
  X(3, 2,2,8,1,1,16,4,2,0,4,2)

int64_t device_smem() {
  int dev, bytes;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  return bytes - 1024;  // reserve static barriers and alignment
}

int64_t rr_plan_smem(int64_t var, int64_t stride) {
  if (stride < 20 || stride % 4) return -1;
#define RR_SIZE(I,NT,R,WK,MT,S,NCH,D,XD,MB,PTPC,PCS) \
  if (var == I) return (S * WK + S) * ((R * MT * NT + S - 1) / S) * 512 + \
                       R * MT * NT * 512 + ((stride - 16) / 2) * 128;
  OKC_RR_PLANS(RR_SIZE)
#undef RR_SIZE
  return -1;
}

namespace rr {
template <int NT, int R, int WK, int MT, int S, int NCH, int D, int XD, int MB, int PTPC, int PCS>
void run(const RrP& p, int smem) {
  constexpr bool CTA1 = S == 1 && WK == 8 && NCH == 16;
  TORCH_CHECK(p.m == NT * 8 && p.K == S * WK * NCH * 64 && p.N % (16 * R * MT) == 0,
              "rr: shape does not match the selected plan");
  auto kern = rr_kernel<NT,R,WK,MT,S,NCH,D,XD,MB,PTPC,PCS>;
  static bool ready = false;
  if (!ready) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)device_smem()));
    ready = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.N / (16 * R * MT), S, 1);
  cfg.blockDim = dim3(32 * R * WK + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (!CTA1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 1;
    attr[na].val.clusterDim.y = S;
    attr[na++].val.clusterDim.z = 1;
  }
  if (p.pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, p));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace rr

void rr_forward(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor esc,
                double scale, int64_t var, bool pdl) {
  const c10::cuda::OptionalCUDAGuard device_guard(W.device());
  TORCH_CHECK(x.is_cuda() && W.device() == x.device() && out.device() == x.device() && esc.device() == x.device() &&
              x.dim() == 2 && out.dim() == 2 && esc.dim() == 2 && W.dim() == 5 &&
              x.is_contiguous() && W.is_contiguous() && out.is_contiguous() && esc.is_contiguous() &&
              x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
              W.scalar_type() == at::kByte && esc.scalar_type() == at::kInt &&
              out.size(0) == x.size(0) && W.numel() == out.size(1) * x.size(1) * 3 / 2,
              "rr layout");
  const int64_t smem = rr_plan_smem(var, esc.size(1));
  TORCH_CHECK(smem > 0 && smem <= device_smem(), "rr: unsupported plan or escape shared-memory overflow");
  rr::RrP p{};
  p.W = W.data_ptr<uint8_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.eblk = esc.data_ptr<int>();
  p.scale = (float)scale;
  p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1);
  p.C = p.K / 64; p.pdl = pdl; p.estride = (int)esc.size(1);
#define RR_RUN(I,NT,R,WK,MT,S,NCH,D,XD,MB,PTPC,PCS) \
  if (var == I) { \
    TORCH_CHECK(W.size(0) == p.N / (16 * PTPC) && W.size(1) == PCS && W.size(2) == p.C / PCS && \
                W.size(3) == PTPC && W.size(4) == 1536 && esc.size(0) == p.N / (16 * R * MT) * S, "rr bank layout"); \
    rr::run<NT,R,WK,MT,S,NCH,D,XD,MB,PTPC,PCS>(p, (int)smem); return; \
  }
  OKC_RR_PLANS(RR_RUN)
#undef RR_RUN
  TORCH_CHECK(false, "unsupported rr plan");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("device_smem", &device_smem, "okc layer: current device shared-memory plan limit");
  m.def("rr_plan_smem", &rr_plan_smem, "okc layer: RR escape-aware shared memory");
  m.def("rr_forward", &rr_forward, "okc layer: RR streaming from the shared SKC bank");
  m.def("skc_plan_smem", &skc_plan_smem, "okc layer: skc plan shared memory (-1: not compiled)");
  m.def("skc_forward", &skc_forward, "okc layer: 12-bit compressed weight GEMM, m <= 32");
  m.def("rsum_forward", &rsum_forward, "okc layer: router K-slice sum");
  m.def("boundary", &boundary, "okc layer: residual boundary");
}
