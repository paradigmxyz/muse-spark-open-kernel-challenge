// r3p: NVFP4 W4A16 grouped GEMM for the Muse Spark prefill MoE, reading the expert bank that
// muse_spark_bank_moe.py packs at load (the decode kernels' bank, bank_decode.cu) directly.
//
// Swap AB: out^T = W x^T. The packed weights are the MMA A operand, dequantized into registers
// (each warp owns one bank stream = 32 rows; its per-lane uint4 words are exactly the m16n8k16 /
// wgmma register-A fragments, so the decode bank is consumed unchanged). Tokens are N, taken
// from shared memory (TMA, 128B swizzle, K-major) in the logical K order the bank fragments imply:
//   logical L = 16 s + 8 h + 2 t + e  <->  physical K offset 32 t + 4 s + 2 h + e (per 128-K chunk).
// The gather kernel writes the GEMM1 input in that order, GEMM1's epilogue writes its output
// (GEMM2's K) in that order too.
//
// CTA = 2 consumer warpgroups (8 warps, 8 streams = 256 W rows) + 1 producer warpgroup (1 thread issues).
// Token tiles have a per-expert N (16..128, step 16): ceil(count / 128) balanced tiles per expert, so each
// expert's weights are dequantized once per tile and MMA padding stays below 16 columns; tiles of different
// N run in separate group kernels (one wgmma shape set per kernel) on forked streams.
// sm_90a: producer = TMA into a D-stage mbarrier ring, consumers = wgmma.m64nNk16 (A registers).
// Other GPUs (R3P_SM90 == 0, tests only): the same data flow with cp.async and mma.sync, N <= 32.
//
// Rounding points as the Marlin MoE path: gate/up FP32 accumulators * global scale -> BF16,
// SiLU(gate) * up in FP32 -> BF16; down FP32 accumulator * global scale -> BF16.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

#ifndef R3P_SM90
#define R3P_SM90 0
#endif
#ifndef R3P_CONSUMER_REGS
#define R3P_CONSUMER_REGS 232
#endif
#ifndef R3P_PRODUCER_REGS
#define R3P_PRODUCER_REGS 40
#endif

#define DEVI __device__ __forceinline__

namespace r3p {

constexpr int KD = 4096;       // K of both GEMMs (hidden 4096, expert width 4096)
constexpr int NCH = 32;        // 128-wide K chunks
constexpr int E = 32;          // local experts
constexpr int NS = 8;          // bank streams per CTA (one per consumer warp)
constexpr int NCW = 8;         // consumer warps
constexpr int NTH = 32 * (NCW + 4);   // 2 consumer warpgroups + 1 producer warpgroup
constexpr int STAGE_W = NS * 2048;
constexpr int STAGE_S = NS * 256;
constexpr int EST = 136;       // epilogue staging row stride (bf16 elements, 272 B)

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}" :: "r"(smem_u32(bar)) : "memory");
}
DEVI bool mbar_test(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
#if __CUDA_ARCH__ >= 900
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
#else
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
  return ok != 0;
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  // bounded: a protocol bug fails the launch instead of hanging the server
  for (uint32_t n = 0; !mbar_test(bar, parity); ++n)
    if (n > (1u << 26)) __trap();
}
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_async_arrive_noinc(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t r;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r) : "r"(addr));
  return r;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// One packed bank word -> four BF16 pairs (E2M1 * 2^-126).
DEVI void dq4(uint32_t q, uint32_t (&r)[4]) {
  r[0] = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  r[1] = __funnelshift_l(q, q, 14) & 0x81C081C0u;
  r[2] = __funnelshift_l(q, q, 20) & 0x81C081C0u;
  r[3] = (q & 0x80C080C0u) | (__funnelshift_l(q, q, 24) & 0x01000100u);
}
// E5M3 scale code in byte b of w -> BF16 pair of (scale * 2^100); selector 0x4040 + 0x0101 * b.
DEVI uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0u, sel) * 16u + 0x6C806C80u; }
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
DEVI uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
DEVI float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Marlin's epilogue rounding (marlin_moe/marlin_template.h write_result): the FP32 accumulator is
// rounded to BF16, then multiplied by the BF16 global scale and rounded again. 0: one rounding.
#ifndef MUSE_MARLIN_ROUNDING
#define MUSE_MARLIN_ROUNDING 1
#endif
DEVI float bf16_scaled(float acc, float gs) {
#if MUSE_MARLIN_ROUNDING
  return bf16r(bf16r(acc) * gs);
#else
  return bf16r(acc * gs);
#endif
}
// The same, ending in the BF16 value (stores); 0 keeps the single conversion of the plain product.
DEVI __nv_bfloat16 bf16_scaled_h(float acc, float gs) {
#if MUSE_MARLIN_ROUNDING
  return __float2bfloat16_rn(bf16r(acc) * gs);
#else
  return __float2bfloat16_rn(acc * gs);
#endif
}
DEVI void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// logical position of physical K offset p (0..127) inside a 128-K chunk
DEVI int lpos(int p) { return 16 * ((p >> 2) & 7) + 8 * ((p >> 1) & 1) + 2 * (p >> 5) + (p & 1); }

#if R3P_SM90
DEVI void mbar_arrive_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}"
               :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEVI void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(smem_u32(bar))
               : "memory");
}
DEVI void tma3d(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar))
               : "memory");
}
DEVI void tma2d_h(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}
DEVI void tma3d_h(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)),
                  "l"(pol)
               : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// K-major, 128B swizzle, 8-row groups 1024 B apart
DEVI uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N> DEVI void wgmma_rs(float* d, const uint32_t* a, uint64_t desc, int scale_d);
//@@WGMMA_WRAPPERS@@
#endif

DEVI void acc_fence(float& x) { asm volatile("" : "+f"(x) :: "memory"); }

// ---------------------------------------------------------------------------------------------
// GEMM kernel. tasks: int4 {expert | N class << 8, m tile (8 streams), first sorted row, valid tokens};
// N class k = a token tile of N = 16 (k + 1) columns (wgmma m64nNk16), chosen per task by the plan.
// One kernel instantiation holds only the classes of its group (CMASK): ptxas serializes every wgmma of a
// kernel that mixes a large N class with any other class (ptxas warning C7512), so tile classes
// are split into group kernels {16,32} {48,64} {80} {96} {112} {128} launched side by side on forked streams.
struct XMaps { CUtensorMap m[8]; };   // activation maps per N class (box rows 16 (k + 1))

DEVI int snake_task(int w, int b, int G) { return w * G + ((w & 1) ? (G - 1 - b) : b); }

template <int N, int NMAX, int D, bool GATED>
DEVI void consume_task(const int4 tk, uint8_t* smem, uint64_t* full, uint64_t* empty, __nv_bfloat16* epi,
                       const float* __restrict__ G, const int* __restrict__ rowroute,
                       __nv_bfloat16* __restrict__ out, uint32_t& st, uint32_t& ph, int warp, int lane) {
  constexpr int STAGE = STAGE_W + STAGE_S + NMAX * 256;
  constexpr int NA = N / 2;
  const int g = lane >> 2, t = lane & 3;
  const int sidx = warp, wg = warp >> 2, wl = warp & 3;
  float acc0[NA], acc1[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc0[j] = acc1[j] = 0.f;
  int pend = -1;
#pragma unroll 1
  for (int c = 0; c < NCH; ++c) {
#if R3P_SM90
    wg_wait<0>();   // A-register sets are reused across this loop's back edge (ptxas C7513 otherwise)
#endif
    mbar_wait(&full[st], ph);
    const uint8_t* stg = smem + st * STAGE;
    const uint4* wsm = reinterpret_cast<const uint4*>(stg) + sidx * 128;
    uint4 wv[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) wv[v] = wsm[v * 32 + lane];
    const uint2 sw = reinterpret_cast<const uint2*>(stg + STAGE_W)[sidx * 32 + lane];
    uint32_t sv[2][2][2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      sv[0][0][b] = sc2(sw.x, 0x4040u + 0x0101u * b);
      sv[0][1][b] = sc2(sw.x, 0x4242u + 0x0101u * b);
      sv[1][0][b] = sc2(sw.y, 0x4040u + 0x0101u * b);
      sv[1][1][b] = sc2(sw.y, 0x4242u + 0x0101u * b);
    }
    const uint32_t xs = smem_u32(stg + STAGE_W + STAGE_S);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t q0g[4], q0h[4], q1g[4], q1h[4];
      dq4(word_of(wv[0], i), q0g);
      dq4(word_of(wv[1], i), q0h);
      dq4(word_of(wv[2], i), q1g);
      dq4(word_of(wv[3], i), q1h);
      const int b = i >> 1;
      uint32_t a[2][2][4];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        a[sub][0][0] = bmul2(q0g[2 * sub], sv[0][0][b]);
        a[sub][0][1] = bmul2(q0h[2 * sub], sv[0][1][b]);
        a[sub][0][2] = bmul2(q0g[2 * sub + 1], sv[0][0][b]);
        a[sub][0][3] = bmul2(q0h[2 * sub + 1], sv[0][1][b]);
        a[sub][1][0] = bmul2(q1g[2 * sub], sv[1][0][b]);
        a[sub][1][1] = bmul2(q1h[2 * sub], sv[1][1][b]);
        a[sub][1][2] = bmul2(q1g[2 * sub + 1], sv[1][0][b]);
        a[sub][1][3] = bmul2(q1h[2 * sub + 1], sv[1][1][b]);
      }
#if R3P_SM90
      wg_wait<1>();   // at most one older group in flight: frees its A registers, orders releases
#endif
      if (i == 1 && pend >= 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[pend]);
        pend = -1;
      }
#if R3P_SM90
      wg_fence();
#endif
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int s = 2 * i + sub;
        const int scale_d = (c | i | sub) ? 1 : 0;
        const uint32_t xa = xs + (s >> 2) * (N * 128);
#if R3P_SM90
        const uint64_t desc = wg_desc(xa + (s & 3) * 32);
        wgmma_rs<N>(acc0, a[sub][0], desc, scale_d);
        wgmma_rs<N>(acc1, a[sub][1], desc, scale_d);
#else
        if (!scale_d) {
#pragma unroll
          for (int j = 0; j < NA; ++j) acc0[j] = acc1[j] = 0.f;
        }
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          const int n = 8 * nb + g;
          const uint32_t rb = xa + n * 128 + 4 * t;
          const uint32_t b0 = lds32(rb + (((2 * (s & 3)) ^ (n & 7)) << 4));
          const uint32_t b1 = lds32(rb + (((2 * (s & 3) + 1) ^ (n & 7)) << 4));
          mma16816(&acc0[4 * nb], a[sub][0], b0, b1);
          mma16816(&acc1[4 * nb], a[sub][1], b0, b1);
        }
#endif
      }
#if R3P_SM90
      wg_commit();
#endif
    }
    pend = st;
    if (++st == D) { st = 0; ph ^= 1; }
  }
#if R3P_SM90
  wg_wait<0>();
#endif
#pragma unroll
  for (int j = 0; j < NA; ++j) { acc_fence(acc0[j]); acc_fence(acc1[j]); }
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[pend]);

  // ---------------- epilogue ----------------
  const float gs = G[tk.x & 255];
  const int row0 = tk.z, ntok = tk.w;
  if constexpr (GATED) {
#pragma unroll
    for (int j = 0; j < NA; ++j) {
      const int h = (j >> 1) & 1;
      const int col = 8 * (j >> 2) + 2 * t + (j & 1);
      const int L = lpos(16 * sidx + 8 * h + g);
      const float gt = bf16_scaled(acc0[j], gs), up = bf16_scaled(acc1[j], gs);
      epi[col * EST + L] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
    }
    named_bar(1, 32 * NCW);
    for (int k = threadIdx.x; k < ntok * 16; k += 32 * NCW) {
      const int col = k >> 4, q = k & 15;
      const uint4 v = *reinterpret_cast<const uint4*>(epi + col * EST + q * 8);
      *reinterpret_cast<uint4*>(out + (size_t)(row0 + col) * KD + tk.y * 128 + q * 8) = v;
    }
  } else {
    __nv_bfloat16* wepi = epi + wg * (NMAX * EST);
#pragma unroll
    for (int j = 0; j < NA; ++j) {
      const int h = (j >> 1) & 1;
      const int col = 8 * (j >> 2) + 2 * t + (j & 1);
      const int cw = 32 * wl + 8 * h + g;
      wepi[col * EST + cw] = bf16_scaled_h(acc0[j], gs);
      wepi[col * EST + cw + 16] = bf16_scaled_h(acc1[j], gs);
    }
    named_bar(2 + wg, 128);
    for (int k = threadIdx.x & 127; k < ntok * 16; k += 128) {
      const int col = k >> 4, q = k & 15;
      const int route = rowroute[row0 + col];
      const uint4 v = *reinterpret_cast<const uint4*>(wepi + col * EST + q * 8);
      *reinterpret_cast<uint4*>(out + (size_t)route * KD + tk.y * 256 + wg * 128 + q * 8) = v;
    }
  }
}

template <int NMAX, int D, bool GATED, int CMASK>
__global__ void __launch_bounds__(NTH, 1)
gemm_kernel(const uint4* __restrict__ Aw, const uint4* __restrict__ Sw, const float* __restrict__ G,
            const __nv_bfloat16* __restrict__ X, int xrows,
            const int4* __restrict__ tasks, const int* __restrict__ ntask_p,
            const int* __restrict__ rowroute, __nv_bfloat16* __restrict__ out,
            const __grid_constant__ CUtensorMap tW, const __grid_constant__ CUtensorMap tS,
            const __grid_constant__ XMaps tX, int xmode, int hints) {
  constexpr int GW = GATED ? 256 : 128;
  constexpr int STAGE = STAGE_W + STAGE_S + NMAX * 256;
  constexpr int EPI = (GATED ? 1 : 2) * NMAX * EST * 2;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  __nv_bfloat16* epi = reinterpret_cast<__nv_bfloat16*>(smem + D * STAGE);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + D * STAGE + EPI);
  uint64_t* empty = full + D;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < D; ++i) {
      mbar_init(&full[i], R3P_SM90 ? 1 : 32);
      mbar_init(&empty[i], NCW);
    }
#if R3P_SM90
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  // (no early exit before setmaxnreg: an exit path there makes ptxas drop the setmaxnreg register budget and
  // serialize the wgmmas; CTAs without tasks just fall through the empty task loops)
  const int ntask = *ntask_p;

  if (warp >= NCW) {
    // ---------------- producer (warp NCW, lane 0 on sm_90; whole warp NCW below) ----------------
#if R3P_SM90
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R3P_PRODUCER_REGS) : "memory");
#endif
    if (warp != NCW) return;
    uint32_t st = 0, ph = 0;
#if R3P_SM90
    if (lane == 0) {
      uint64_t pol_w = 0, pol_x = 0;
      if (hints) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      }
      for (int w = 0;; ++w) {
        const int ti = snake_task(w, blockIdx.x, gridDim.x);
        if (ti >= ntask) break;
        const int4 tk = tasks[ti];
        const int cls = tk.x >> 8, n = 16 * (cls + 1);
        const int srow = (tk.x & 255) * GW + NS * tk.y;
        const CUtensorMap* xmap = &tX.m[cls];
        for (int c = 0; c < NCH; ++c) {
          mbar_wait(&empty[st], ph ^ 1);
          uint8_t* stg = smem + st * STAGE;
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive_tx(&full[st], STAGE_W + STAGE_S + n * 256);
          if (hints) {
            tma2d_h(stg, &tW, c * 256, srow, &full[st], pol_w);
            tma2d_h(stg + STAGE_W, &tS, c * 32, srow, &full[st], pol_w);
            tma3d_h(stg + STAGE_W + STAGE_S, xmap, 0, tk.z, 2 * c, &full[st], pol_x);
          } else {
          tma2d(stg, &tW, c * 256, srow, &full[st]);
          tma2d(stg + STAGE_W, &tS, c * 32, srow, &full[st]);
          if (xmode == 1) {
            tma3d(stg + STAGE_W + STAGE_S, xmap, 0, tk.z, 2 * c, &full[st]);
          } else {
            tma2d(stg + STAGE_W + STAGE_S, xmap, 128 * c, tk.z, &full[st]);
            tma2d(stg + STAGE_W + STAGE_S + n * 128, xmap, 128 * c + 64, tk.z, &full[st]);
          }
          }
          if (++st == D) { st = 0; ph ^= 1; }
        }
      }
    }
#else
    for (int w = 0;; ++w) {
      const int ti = snake_task(w, blockIdx.x, gridDim.x);
      if (ti >= ntask) break;
      const int4 tk = tasks[ti];
      const int n = 16 * ((tk.x >> 8) + 1);
      const int srow = (tk.x & 255) * GW + NS * tk.y;
      for (int c = 0; c < NCH; ++c) {
        mbar_wait(&empty[st], ph ^ 1);
        const uint32_t stg = smem_u32(smem + st * STAGE);
        for (int k = lane; k < NS * 128; k += 32) {
          const int s = k >> 7, q = k & 127;
          cp_async16(stg + k * 16, Aw + ((size_t)(srow + s) * NCH + c) * 128 + q, true);
        }
        for (int k = lane; k < NS * 16; k += 32) {
          const int s = k >> 4, q = k & 15;
          cp_async16(stg + STAGE_W + k * 16, Sw + ((size_t)(srow + s) * NCH + c) * 16 + q, true);
        }
        for (int k = lane; k < n * 16; k += 32) {
          const int r = k >> 4, cc = k & 15, half = cc >> 3, ch = cc & 7;
          const int row = tk.z + r;
          const bool ok = row < xrows;
          const uint32_t dst = stg + STAGE_W + STAGE_S + half * (n * 128) + r * 128 + ((ch ^ (r & 7)) << 4);
          cp_async16(dst, X + (size_t)(ok ? row : 0) * KD + 128 * c + 64 * half + 8 * ch, ok);
        }
        cp_async_arrive_noinc(&full[st]);
        if (++st == D) { st = 0; ph ^= 1; }
      }
    }
#endif
    return;
  }

  // ---------------- consumers ----------------
#if R3P_SM90
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R3P_CONSUMER_REGS) : "memory");
#endif
  uint32_t st = 0, ph = 0;
  for (int w = 0;; ++w) {
    const int ti = snake_task(w, blockIdx.x, gridDim.x);
    if (ti >= ntask) break;
    const int4 tk = tasks[ti];
#define R3P_CASE(K)                                                                                    \
  case K:                                                                                              \
    if constexpr (16 * (K + 1) <= NMAX && ((CMASK >> K) & 1))                                          \
      consume_task<16 * (K + 1), NMAX, D, GATED>(tk, smem, full, empty, epi, G, rowroute, out, st, ph, warp, lane); \
    break;
    switch (tk.x >> 8) {
      R3P_CASE(0) R3P_CASE(1) R3P_CASE(2) R3P_CASE(3) R3P_CASE(4) R3P_CASE(5) R3P_CASE(6) R3P_CASE(7)
      default: break;
    }
#undef R3P_CASE
  }
}

// ---------------------------------------------------------------------------------------------
// Routing tables. ws (int32): [0,32) per-expert counters (zero on entry, reset by plan_kernel),
// [32,64) first sorted row per expert, [64] total local routes, [96 + g] / [112 + g] task counts (plan_kernel).
__global__ void count_kernel(const int* __restrict__ lids, int R, int* __restrict__ ws, int* __restrict__ rpos) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < R) {
    const int l = lids[r];
    rpos[r] = (l >= 0 && l < E) ? atomicAdd(ws + l, 1) : -1;
  }
}

// Group kernel of each N class (sm_90): {16,32} {48,64} {80} {96} {112} {128}; emulation build:
// {16} {32}, so that it also runs two group kernels on forked streams.
DEVI int class_group(int k) {
#if R3P_SM90
  return k <= 1 ? 0 : (k <= 3 ? 1 : k - 2);
#else
  return k;
#endif
}
constexpr int NGROUPS = R3P_SM90 ? 6 : 2;
// Largest token tile: the widest wgmma N class (sm_90), the emulation's two classes otherwise.
constexpr int TILE_MAX = R3P_SM90 ? 128 : 32;

// ws (int32): [0,32) per-expert counters (zero on entry, reset here), [32,64) first sorted row per expert,
// [64] local routes, [96 + g] GEMM1 tasks of group g, [112 + g] GEMM2 tasks of group g.
// Tiles: ceil(c / tmax) balanced tiles per expert; every tile of an expert gets the class of its largest
// tile (smallest 16-multiple >= tile), so an expert's tiles share one group kernel.
// Task lists: group g at tasks1 + g * cap1 (tasks2 + g * cap2), heaviest experts first, n tiles innermost.
__global__ void __launch_bounds__(1024) plan_kernel(int* __restrict__ ws, int tmax, int cap1, int cap2,
                                                    int4* __restrict__ tasks1, int4* __restrict__ tasks2) {
  __shared__ int cnt[E], nt[E], order[E], cls[E], base1[E], base2[E], off[E];
  const int tid = threadIdx.x;
  if (tid < E) cnt[tid] = ws[tid];
  __syncthreads();
  if (tid < E) {
    ws[tid] = 0;
    const int c = cnt[tid];
    int rank = 0;
    for (int e = 0; e < E; ++e) rank += (cnt[e] > c) || (cnt[e] == c && e < tid);
    order[rank] = tid;
    const int n = (c + tmax - 1) / tmax;
    nt[tid] = n;
    const int big = n == 0 ? 0 : (c + n - 1) / n;
    cls[tid] = big == 0 ? 0 : (big + 15) / 16 - 1;
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0;
    for (int e = 0; e < E; ++e) { off[e] = o; ws[32 + e] = o; o += cnt[e]; }
    ws[64] = o;
    int g1[8] = {0, 0, 0, 0, 0, 0, 0, 0}, g2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < E; ++r) {
      const int e = order[r], g = class_group(cls[e]);
      base1[r] = g1[g]; base2[r] = g2[g];
      g1[g] += 32 * nt[e]; g2[g] += 16 * nt[e];
    }
    for (int g = 0; g < 8; ++g) { ws[96 + g] = g1[g]; ws[112 + g] = g2[g]; }
  }
  __syncthreads();
  const int r = tid >> 5, m = tid & 31;
  const int e = order[r], n = nt[e], c = cnt[e];
  if (n == 0) return;
  const int k = cls[e], g = class_group(k);
  const int q = c / n, rem = c % n;
  for (int j = 0; j < n; ++j) {
    const int tok = q + (j < rem ? 1 : 0), row = off[e] + j * q + min(j, rem);
    const int4 v = make_int4(e | (k << 8), m, row, tok);
    tasks1[(size_t)g * cap1 + base1[r] + m * n + j] = v;
    if (m < 16) tasks2[(size_t)g * cap2 + base2[r] + m * n + j] = v;
  }
}

// One warp per route: copy the token's normalized row into its sorted row, K permuted per chunk
// to the logical order (output pair P <- input pair 16 (P & 3) + 2 (P >> 3) + ((P >> 2) & 1)).
__global__ void __launch_bounds__(256) gather_kernel(const __nv_bfloat16* __restrict__ xm, const int* __restrict__ lids,
                                                     const int* __restrict__ rpos, const int* __restrict__ ws, int R,
                                                     __nv_bfloat16* __restrict__ Xg, int* __restrict__ rowroute) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= R) return;
  const int p = rpos[r];
  if (p < 0) return;
  const int row = ws[32 + lids[r]] + p;
  if (lane == 0) rowroute[row] = r;
  const uint2* src = reinterpret_cast<const uint2*>(xm + (size_t)(r >> 3) * KD);
  uint2* dst = reinterpret_cast<uint2*>(Xg + (size_t)row * KD);
  const int P0 = 2 * lane, P1 = 2 * lane + 1;
  const int i0 = 16 * (P0 & 3) + 2 * (P0 >> 3) + ((P0 >> 2) & 1);
  const int i1 = 16 * (P1 & 3) + 2 * (P1 >> 3) + ((P1 >> 2) & 1);
#pragma unroll 1
  for (int c = 0; c < NCH; c += 4) {
    uint2 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = src[(c + u) * 32 + lane];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t ax = __shfl_sync(0xffffffffu, v[u].x, i0 >> 1), ay = __shfl_sync(0xffffffffu, v[u].y, i0 >> 1);
      const uint32_t bx = __shfl_sync(0xffffffffu, v[u].x, i1 >> 1), by = __shfl_sync(0xffffffffu, v[u].y, i1 >> 1);
      dst[(c + u) * 32 + lane] = make_uint2((i0 & 1) ? ay : ax, (i1 & 1) ? by : bx);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// host side
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess)
      encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    cudaGetLastError();
  }
  return encode;
}

// Weight/scale maps and one activation map per N class in cmask (box rows 16 (k + 1)); returns the activation
// mode actually encoded: 1 = one 3-D box {64, N, 2} per stage, 0 = two 2-D boxes {64, N}.
static int make_maps(CUtensorMap* mw, CUtensorMap* ms, XMaps* mx, const void* A, const void* S, const void* X,
                     int GW, int xrows, int cmask, int xmode) {
  memset(mw, 0, sizeof(CUtensorMap));
  memset(ms, 0, sizeof(CUtensorMap));
  memset(mx, 0, sizeof(XMaps));
#if R3P_SM90
  auto encode = get_encode();
  TORCH_CHECK(encode != nullptr, "cuTensorMapEncodeTiled unavailable");
  {
    cuuint64_t dims[2] = {(cuuint64_t)NCH * 256, (cuuint64_t)E * GW};
    cuuint64_t strides[1] = {(cuuint64_t)NCH * 2048};
    cuuint32_t box[2] = {256, (cuuint32_t)NS};
    cuuint32_t es[2] = {1, 1};
    TORCH_CHECK(encode(mw, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void*>(A), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "weight map");
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)NCH * 32, (cuuint64_t)E * GW};
    cuuint64_t strides[1] = {(cuuint64_t)NCH * 256};
    cuuint32_t box[2] = {32, (cuuint32_t)NS};
    cuuint32_t es[2] = {1, 1};
    TORCH_CHECK(encode(ms, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void*>(S), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "scale map");
  }
  for (int k = 0; k < 8; ++k) {
    if (!((cmask >> k) & 1)) continue;
    const cuuint32_t rows = 16 * (k + 1);
    if (xmode == 1) {
      // the half stride (128 B) is below the row stride: one box covers both 64-K halves of a chunk
      cuuint64_t dims[3] = {64, (cuuint64_t)xrows, (cuuint64_t)(KD / 64)};
      cuuint64_t strides[2] = {(cuuint64_t)KD * 2, 128};
      cuuint32_t box[3] = {64, rows, 2};
      cuuint32_t es[3] = {1, 1, 1};
      if (encode(&mx->m[k], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(X), dims, strides, box, es,
                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS)
        continue;
      xmode = 0;   // not encodable on this driver: two 2-D copies per stage for every class
      k = -1;
      continue;
    }
    cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)xrows};
    cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
    cuuint32_t box[2] = {64, rows};
    cuuint32_t es[2] = {1, 1};
    TORCH_CHECK(encode(&mx->m[k], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(X), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "activation map (2d)");
  }
#endif
  return xmode;
}

struct GemmArgs {
  const void* A; const void* S; const float* G; const __nv_bfloat16* X; int xrows;
  const int4* tasks; const int* ntask; const int* rowroute; __nv_bfloat16* out; int xmode; int grid; int hints;
};

template <int NMAX, int D, bool GATED, int CMASK>
static void launch_group(const GemmArgs& a, cudaStream_t stream) {
  constexpr int STAGE = STAGE_W + STAGE_S + NMAX * 256;
  constexpr int SMEM = 1024 + D * STAGE + (GATED ? 1 : 2) * NMAX * EST * 2 + 2 * D * 8;
  static_assert(SMEM <= 232448, "shared memory");
  auto kern = gemm_kernel<NMAX, D, GATED, CMASK>;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess,
                "smem attribute");
    attr = true;
  }
  CUtensorMap mw, ms;
  XMaps mx;
  const int xm = make_maps(&mw, &ms, &mx, a.A, a.S, a.X, GATED ? 256 : 128, a.xrows, CMASK, a.xmode);
  kern<<<a.grid, NTH, SMEM, stream>>>(reinterpret_cast<const uint4*>(a.A), reinterpret_cast<const uint4*>(a.S), a.G,
                                      a.X, a.xrows, a.tasks, a.ntask, a.rowroute, a.out, mw, ms, mx, xm,
                                      xm == 1 ? a.hints : 0);
}

// side streams for the group kernels (fork/join with events also works under CUDA-graph capture)
struct Side {
  cudaStream_t s[NGROUPS - 1];
  cudaEvent_t fork, join[NGROUPS - 1];
  bool ok = false;
};
static Side& side() {
  static Side sd;
  if (!sd.ok) {
    for (int i = 0; i < NGROUPS - 1; ++i) {
      TORCH_CHECK(cudaStreamCreateWithFlags(&sd.s[i], cudaStreamNonBlocking) == cudaSuccess, "side stream");
      TORCH_CHECK(cudaEventCreateWithFlags(&sd.join[i], cudaEventDisableTiming) == cudaSuccess, "event");
    }
    TORCH_CHECK(cudaEventCreateWithFlags(&sd.fork, cudaEventDisableTiming) == cudaSuccess, "event");
    sd.ok = true;
  }
  return sd;
}

// Launch every group kernel of one GEMM (largest class first on the main stream, the others on side streams).
template <bool GATED>
static void launch_gemm_groups(GemmArgs a, int cap, int ntask_base, int* wsp, cudaStream_t stream) {
  auto args_for = [&](int g) { GemmArgs b = a; b.tasks = a.tasks + (size_t)g * cap; b.ntask = wsp + ntask_base + g; return b; };
  Side& sd = side();
  TORCH_CHECK(cudaEventRecord(sd.fork, stream) == cudaSuccess, "fork");
  for (int i = 0; i < NGROUPS - 1; ++i) TORCH_CHECK(cudaStreamWaitEvent(sd.s[i], sd.fork, 0) == cudaSuccess, "fork wait");
#if R3P_SM90
  launch_group<128, 3, GATED, 0x80>(args_for(5), stream);
  launch_group<112, 3, GATED, 0x40>(args_for(4), sd.s[0]);
  launch_group<96, 4, GATED, 0x20>(args_for(3), sd.s[1]);
  launch_group<80, 4, GATED, 0x10>(args_for(2), sd.s[2]);
  launch_group<64, 5, GATED, 0x0C>(args_for(1), sd.s[3]);
  launch_group<32, 7, GATED, 0x03>(args_for(0), sd.s[4]);
#else
  launch_group<32, 2, GATED, 0x02>(args_for(1), stream);
  launch_group<32, 2, GATED, 0x01>(args_for(0), sd.s[0]);
#endif
  for (int i = 0; i < NGROUPS - 1; ++i) {
    TORCH_CHECK(cudaEventRecord(sd.join[i], sd.s[i]) == cudaSuccess, "join");
    TORCH_CHECK(cudaStreamWaitEvent(stream, sd.join[i], 0) == cudaSuccess, "join wait");
  }
}

// Chained mode: every expert lives in exactly one group kernel (all its tiles share one N class), and GEMM2 of an
// expert reads only rows GEMM1 of the same expert wrote (rows past a tile's tokens are read but their columns are
// discarded). So each group runs GEMM1 then GEMM2 in its own stream: no join between the two GEMM phases.
template <int NMAX, int D, int CMASK>
static void launch_pair(const GemmArgs& a1, const GemmArgs& a2, cudaStream_t s) {
  launch_group<NMAX, D, true, CMASK>(a1, s);
  launch_group<NMAX, D, false, CMASK>(a2, s);
}

static void launch_chained(GemmArgs a1, int cap1, GemmArgs a2, int cap2, int* wsp, cudaStream_t stream) {
  auto g1 = [&](int g) { GemmArgs b = a1; b.tasks = a1.tasks + (size_t)g * cap1; b.ntask = wsp + 96 + g; return b; };
  auto g2 = [&](int g) { GemmArgs b = a2; b.tasks = a2.tasks + (size_t)g * cap2; b.ntask = wsp + 112 + g; return b; };
  Side& sd = side();
  TORCH_CHECK(cudaEventRecord(sd.fork, stream) == cudaSuccess, "fork");
  for (int i = 0; i < NGROUPS - 1; ++i) TORCH_CHECK(cudaStreamWaitEvent(sd.s[i], sd.fork, 0) == cudaSuccess, "fork wait");
#if R3P_SM90
  launch_pair<128, 3, 0x80>(g1(5), g2(5), stream);
  launch_pair<112, 3, 0x40>(g1(4), g2(4), sd.s[0]);
  launch_pair<96, 4, 0x20>(g1(3), g2(3), sd.s[1]);
  launch_pair<80, 4, 0x10>(g1(2), g2(2), sd.s[2]);
  launch_pair<64, 5, 0x0C>(g1(1), g2(1), sd.s[3]);
  launch_pair<32, 7, 0x03>(g1(0), g2(0), sd.s[4]);
#else
  launch_pair<32, 2, 0x02>(g1(1), g2(1), stream);
  launch_pair<32, 2, 0x01>(g1(0), g2(0), sd.s[0]);
#endif
  for (int i = 0; i < NGROUPS - 1; ++i) {
    TORCH_CHECK(cudaEventRecord(sd.join[i], sd.s[i]) == cudaSuccess, "join");
    TORCH_CHECK(cudaStreamWaitEvent(stream, sd.join[i], 0) == cudaSuccess, "join wait");
  }
}

}  // namespace r3p

// Routes the T * 8 (token, slot) pairs of xm through both expert GEMMs: out[route] = the BF16 down
// output of every local route (rows of remote routes are left unwritten). ws: int32 [128] zero on entry
// (reset by plan_kernel); rpos / rowroute: int32 [R]; Xg / Ig: BF16 [R, 4096] gathered GEMM1 / GEMM2
// inputs; tasks1 / tasks2: int32 [NGROUPS * cap, 4]. chained: each group kernel runs GEMM1 then GEMM2
// in its own stream (out must not alias Xg); otherwise all GEMM1 groups are joined before GEMM2.
void r3p_forward(at::Tensor xm, at::Tensor lids, at::Tensor A1, at::Tensor S1, at::Tensor g1, at::Tensor A2,
                 at::Tensor S2, at::Tensor g2, at::Tensor ws, at::Tensor rpos, at::Tensor rowroute, at::Tensor Xg,
                 at::Tensor Ig, at::Tensor out, at::Tensor tasks1, at::Tensor tasks2, int64_t grid, bool chained) {
  using namespace r3p;
  const at::cuda::CUDAGuard guard(xm.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int R = (int)lids.numel();
  int* wsp = ws.data_ptr<int>();
  const int cap1 = (int)(tasks1.numel() / 4 / NGROUPS), cap2 = (int)(tasks2.numel() / 4 / NGROUPS);
  auto t1 = reinterpret_cast<int4*>(tasks1.data_ptr<int>());
  auto t2 = reinterpret_cast<int4*>(tasks2.data_ptr<int>());
  count_kernel<<<(R + 255) / 256, 256, 0, stream>>>(lids.data_ptr<int>(), R, wsp, rpos.data_ptr<int>());
  plan_kernel<<<1, 1024, 0, stream>>>(wsp, TILE_MAX, cap1, cap2, t1, t2);
  gather_kernel<<<(R + 7) / 8, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(xm.data_ptr()),
                                                 lids.data_ptr<int>(), rpos.data_ptr<int>(), wsp, R,
                                                 reinterpret_cast<__nv_bfloat16*>(Xg.data_ptr()),
                                                 rowroute.data_ptr<int>());
  // Activations as one 3-D TMA box per stage (two 2-D boxes if the driver cannot encode it), with L2
  // hints: weights evict-first, activations evict-last.
  const int xmode = 1, hints = 1;
  GemmArgs a1{A1.data_ptr(), S1.data_ptr(), g1.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(Xg.data_ptr()),
              R, t1, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(Ig.data_ptr()), xmode, (int)grid, hints};
  GemmArgs a2{A2.data_ptr(), S2.data_ptr(), g2.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(Ig.data_ptr()),
              R, t2, nullptr, rowroute.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), xmode,
              (int)grid, hints};
  if (chained) {
    // GEMM2 of one group may run while another group's GEMM1 still reads Xg: the output must not alias Xg
    TORCH_CHECK(out.data_ptr() != Xg.data_ptr(), "chained mode needs a separate route output buffer");
    launch_chained(a1, cap1, a2, cap2, wsp, stream);
  } else {
    launch_gemm_groups<true>(a1, cap1, 96, wsp, stream);
    launch_gemm_groups<false>(a2, cap2, 112, wsp, stream);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "r3p launch");
}
