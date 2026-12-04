// Muse Spark routed experts (NVFP4 weights, BF16 activations) on Hopper: one persistent kernel per MoE layer for
// decode and target-verify batches of up to 384 tokens.
//
// It reads the experts exactly as `prepare_moe_nvfp4_layer_for_marlin` left them: Marlin-tiled E2M1 codes
// (`gptq_marlin_repack`), Marlin-permuted processed FP8 block scales (`marlin_permute_scales` +
// `nvfp4_marlin_process_scales`) and one processed BF16 global scale per expert. So it needs no second copy of the
// weights, and prefill keeps running Marlin. One launch does what `_marlin_expert_outputs` +
// `fused_post_expert_norm_weighted_sum` do in five: route the tokens to this rank's experts, GEMM1 with SwiGLU,
// GEMM2, the post-expert RMSNorm (weight first) and the top-k weighted sum. It rounds where that path rounds: the
// GEMM outputs to BF16 before the BF16 global-scale multiply, gate and up to BF16 before SwiGLU, SwiGLU to BF16, the
// expert outputs to BF16 before the norm.
//
// Work: a job is up to 64 tokens of one expert. A unit is 256 weight rows of one job (GEMM1: the gate and up rows of
// 128 intermediate columns; GEMM2: 256 output rows) and is streamed through shared memory in 16 stages of 256 K by a
// TMA producer warp. Four consumer warpgroups (64 rows each) dequantize the codes into registers and run RS-wgmma
// (A = weights, B = the job's tokens). Units are split across CTAs by modeled cost (stream-K); a unit cut between
// CTAs adds partial sums in a global buffer and the last share runs the epilogue.
//
// Derived from the routed-experts kernel of alygg77/okc-muse-spark-kernels (kernels/muse_moe_w4a16.py, commit
// 6cae49a), which includes portions from vjeux/okc-2026 (commit f35a41e); both under the Apache License 2.0.
// Changed here: the Marlin weight and scale layout, the Marlin-equivalent rounding points, the SGLang interface.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang {
namespace device::muse_wgs {

constexpr int HD = 4096;  // expert hidden size: K of GEMM1, N of GEMM2
constexpr int ID = 4096;  // expert intermediate size: N of GEMM1 is 2 * ID (gate | up), K of GEMM2
constexpr int TOPK = 8;
constexpr int NW = 16, NT = NW * 32;  // consumer warps (4 warpgroups)
constexpr int NTL = NT + 64;          // + the weight producer warp and the x producer warp
constexpr int SK_T = 8, FT_T = 64;    // jobs: an expert's tokens, one job if <= SK_T, else chunks of FT_T
constexpr int MMAX = 384, EMAX = MMAX * TOPK, JMAX = 32 + EMAX / FT_T + 8;
constexpr int WGS_NS = 3;              // weight ring slots
constexpr int WGS_NX = 3;              // x ring slots
constexpr int WGS_NT = FT_T / 8;       // max n-tiles (8 tokens each) of a job
constexpr int STAGE_CODES = 32768;     // a stage: 16 k16 rows x 4 Marlin tiles (64 rows) x 512 B of codes
constexpr int STAGE_BYTES = 36864;     // + 16 x 4 x 64 B of scales
constexpr int WGS_XS = WGS_NT * 4096;  // an x slot: up to 64 tokens x 256 K, wgmma B core matrices
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // mbarrier indices
constexpr int WGS_SLOTS = 160;                                  // stream-K fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;      // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
// flag region (ints): per-expert completion counters, launch counter, x-ready and phase-A-done flags, two parities
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "flag region");
static_assert(BX_E + WGS_NX <= 24, "mbarriers");
static_assert(HD == NT * 8, "final pass: 8 columns per thread");

struct Params {
  const unsigned char* wA;           // GEMM1 codes, Marlin tiles [E][HD / 16][2 ID / 64][512 B]
  const unsigned char* sA;           // GEMM1 scales [E][HD / 16][2 ID], Marlin-permuted per 64 columns
  const unsigned char* wB;           // GEMM2 codes [E][ID / 16][HD / 64][512 B]
  const unsigned char* sB;           // GEMM2 scales [E][ID / 16][HD]
  long long wA_e, sA_e, wB_e, sB_e;  // bytes per expert
  const __nv_bfloat16* gsA;          // Marlin-processed global scales [E]
  const __nv_bfloat16* gsB;
  const __nv_bfloat16* normw;  // post-expert RMSNorm weight [HD]
  float eps;
  const __nv_bfloat16* x;  // [M, HD]
  const int* topk_ids;     // [M, 8], global expert ids
  const float* topk_w;     // [M, 8]
  int M, lo, nloc;
  __nv_bfloat16* xA;    // per job, per stage: x in wgmma B layout
  __nv_bfloat16* xB;    // per job, per stage: SwiGLU output in wgmma B layout
  __nv_bfloat16* ybuf;  // [EMAX, HD]: GEMM2 output per (token, route)
  float* fix;           // [2][WGS_SLOTS][4][WGS_FIXW] stream-K partial sums
  int* fcnt;            // [2][WGS_SLOTS][4] stream-K stage counts
  int* mfl;             // [MF_INTS] flags
  __nv_bfloat16* out;   // [M, HD]
};

struct Smem {
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1], wcpB[JMAX + 1];  // cost prefix per job, phase A / B
  int jrow[JMAX + 1];                 // first padded row of each job in xA / xB
  uint32_t wtot, wtotB;
  int wgr[4];  // this CTA's stage ranges, phase A and B
  int cnt[64], off[64];
  union {
    int wc[NW][32];           // routing: per-warp expert counts
    uint32_t xch[2][4][128];  // GEMM1 epilogue: gate / up halves traded between warpgroups wg and wg ^ 2
  };
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int njF, njS;
  int gen;  // launch parity
  signed char eid[EMAX];
  short ent[EMAX];  // entries (token * 8 + slot) sorted by expert
  short pos[EMAX];  // entry -> position in ent, -1 if not local
};

constexpr size_t smem_bytes() {
  return ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * STAGE_BYTES + (size_t)WGS_NX * WGS_XS;
}
static_assert(smem_bytes() <= 232448, "shared memory");

extern __shared__ __align__(128) unsigned char smem_raw[];

#define MUSE_WGS_WARP(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)  // warp index in a uniform register
#define MUSE_WGS_CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define MUSE_WGS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")

__device__ __forceinline__ void bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// global -> shared bulk copy; the weights stream through once (L2 evict-first)
__device__ __forceinline__ void bulk_w(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
          "r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar)),
      "l"(0x12F0000000000000ull)
      : "memory");
}
__device__ __forceinline__ void bulk_x(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
// stores re-read later in the same launch (L2 evict-last)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
               "h"(*reinterpret_cast<unsigned short*>(&v)),
               "l"(0x14F0000000000000ull)
               : "memory");
}
__device__ __forceinline__ uint32_t lds32(const unsigned char* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

// floor(a * c / G) without an integer divide routine: a * c < 2^24, rG ~ 1 / G, then an exact fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p)
    --q;
  else if ((q + 1) * G <= p)
    ++q;
  return q;
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// One Marlin word: the 8 E2M1 codes of one lane's 16 x 16 fragment of a 16-row slab (gptq_marlin_repack, 4 bits:
// nibble i = (row, k) with rows g / g + 8 and k = 2t / 2t + 1 / 2t + 8 / 2t + 9 as
// 0: (g, 2t)  1: (g, 2t+8)  2: (g+8, 2t)  3: (g+8, 2t+8)  4: (g, 2t+1)  5: (g, 2t+9)  6: (g+8, 2t+1)  7: (g+8, 2t+9)).
// Out: the wgmma A registers a0 = (g, 2t | 2t+1), a1 = (g+8, 2t | 2t+1), a2 = (g, 2t+8 | 2t+9), a3 = (g+8, 2t+8 |
// 2t+9), each bf16 value e2m1 * 2^-126 like Marlin's dequant (sign to bit 15, exponent and mantissa to bits 8..6); the
// scale and the global scale carry the rest. The left shifts are written as multiplies (IMAD, FMA pipe).
__device__ __forceinline__ void dq_marlin(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t S = 0x80008000u, E = 0x01C001C0u;
  a0 = ((q * 4096u) & S) | ((q * 64u) & E);  // nibbles 0 / 4
  a1 = ((q * 16u) & S) | ((q >> 2) & E);     // nibbles 2 / 6
  a2 = ((q * 256u) & S) | ((q * 4u) & E);    // nibbles 1 / 5
  a3 = (q & S) | ((q >> 6) & E);             // nibbles 3 / 7
}
// Marlin's processed scale bytes for rows g (low half) and g + 8 (high half), at bytes 1 and 3 of w: the conversion of
// Marlin's dequant_fp8_scales (BF16 value scale * 2^7 for the bytes it is exact for, Marlin's value otherwise)
__device__ __forceinline__ uint32_t sc_marlin(uint32_t w) {
  return ((w >> 1) & 0x40004000u) | ((w >> 4) & 0x07F007F0u);
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

// wgmma m64nNk16, f32 += bf16 x bf16, A from registers, B (x) K-major from shared memory; N = 8 * NTT
template <int NTT>
struct WGSMMA;
#define MUSE_WGS_D1(i) "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
#define MUSE_WGS_D0(i) "=f"(d[i][0]), "=f"(d[i][1]), "=f"(d[i][2]), "=f"(d[i][3])
#define MUSE_WGS_A "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)
template <>
struct WGSMMA<1> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<2> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "%12, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0), MUSE_WGS_D0(1)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "%12, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0), MUSE_WGS_D1(1)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<3> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0), MUSE_WGS_D0(1), MUSE_WGS_D0(2)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0), MUSE_WGS_D1(1), MUSE_WGS_D1(2)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<4> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0), MUSE_WGS_D0(1), MUSE_WGS_D0(2), MUSE_WGS_D0(3)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0), MUSE_WGS_D1(1), MUSE_WGS_D1(2), MUSE_WGS_D1(3)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<5> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0), MUSE_WGS_D0(1), MUSE_WGS_D0(2), MUSE_WGS_D0(3), MUSE_WGS_D0(4)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0), MUSE_WGS_D1(1), MUSE_WGS_D1(2), MUSE_WGS_D1(3), MUSE_WGS_D1(4)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<6> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0), MUSE_WGS_D0(1), MUSE_WGS_D0(2), MUSE_WGS_D0(3), MUSE_WGS_D0(4), MUSE_WGS_D0(5)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0), MUSE_WGS_D1(1), MUSE_WGS_D1(2), MUSE_WGS_D1(3), MUSE_WGS_D1(4), MUSE_WGS_D1(5)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<7> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, "
        "1, 0;\n"
        : MUSE_WGS_D0(0), MUSE_WGS_D0(1), MUSE_WGS_D0(2), MUSE_WGS_D0(3), MUSE_WGS_D0(4), MUSE_WGS_D0(5), MUSE_WGS_D0(6)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, "
        "1, 0;\n"
        : MUSE_WGS_D1(0), MUSE_WGS_D1(1), MUSE_WGS_D1(2), MUSE_WGS_D1(3), MUSE_WGS_D1(4), MUSE_WGS_D1(5), MUSE_WGS_D1(6)
        : MUSE_WGS_A);
  }
};
template <>
struct WGSMMA<8> {
  static __device__ __forceinline__ void
  mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, "
        "%34, %35}, %36, 0, 1, 1, 0;\n"
        : MUSE_WGS_D0(0),
          MUSE_WGS_D0(1),
          MUSE_WGS_D0(2),
          MUSE_WGS_D0(3),
          MUSE_WGS_D0(4),
          MUSE_WGS_D0(5),
          MUSE_WGS_D0(6),
          MUSE_WGS_D0(7)
        : MUSE_WGS_A);
  }
  static __device__ __forceinline__ void
  mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, "
        "%34, %35}, %36, 1, 1, 1, 0;\n"
        : MUSE_WGS_D1(0),
          MUSE_WGS_D1(1),
          MUSE_WGS_D1(2),
          MUSE_WGS_D1(3),
          MUSE_WGS_D1(4),
          MUSE_WGS_D1(5),
          MUSE_WGS_D1(6),
          MUSE_WGS_D1(7)
        : MUSE_WGS_A);
  }
};
#undef MUSE_WGS_D1
#undef MUSE_WGS_D0
#undef MUSE_WGS_A

// ------------------------------------------------------------------ routing (every CTA, identical result)
// Local entries sorted by expert; jobs: experts with more than SK_T tokens first (chunks of FT_T), then the others.
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = MUSE_WGS_WARP(tid);
  const int E = p.M * TOPK;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  S.wc[tid >> 5][tid & 31] = 0;
  {  // 16 B loads (the launcher checks the alignment), all issued before the stores
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  MUSE_WGS_CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  MUSE_WGS_CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    const int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) {
        fi += v1;
        si += v2;
      }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    const int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane;
      S.jS[fj + q] = off + q * FT_T;
      S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) {
      S.jE[sj] = lane;
      S.jS[sj] = off;
      S.jC[sj] = tot;
    }
    if (lane == 0) {
      S.njF = nfTot;
      S.njS = nsTot;
    }
    __syncwarp();
  }
  MUSE_WGS_CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  MUSE_WGS_CTA_SYNC();
}

// ------------------------------------------------------------------ stream-K schedule
// a launch parity's flags (volatile shared load: a hoisted S.gen would stay live in a register across the loops)
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) {
  return p.mfl + MF_XR + mf_gen(S) * MF_XRS;
}
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) {
  return p.mfl + MF_DA + mf_gen(S) * (JMAX * 16);
}
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.fix + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return p.fcnt + pb * WGS_SLOTS * 4;
}

// per-stage cost by n-tiles (1..8), phase A and B, relative units fit on per-CTA phase times; a per-unit cost
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr int WGS_UA = 80, WGS_UB = 70;
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i)
    r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ int wgs_unitc(int pb) {
  return pb ? WGS_UB : WGS_UA;
}
// all 32-bit (tot * c < 2^32): no 64-bit divide routine
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc;
    S.wcpB[j] = (int)accB;
    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + WGS_UA) << 5;  // 32 units x (16 stages + unit cost)
    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + WGS_UB) << 4;
  }
  S.wcp[nj] = (int)acc;
  S.wcpB[nj] = (int)accB;
  S.wtot = acc;
  S.wtotB = accB;
}
// the stage whose cost interval holds x (phase pb)
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if ((uint32_t)pre[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);  // the unit cost sits before its stage 0
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  (void)p;
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (a split unit's fixup slot is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]),
                 U = (uint32_t)wgs_unitc(pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);  // largest c with floor(tot * c / G) < xe
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe)
    ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe)
    --c;
  return c;
}
// Phase A runs a CTA's trailing partial unit first, then the rest of its range in order (the CTA holding a unit's
// first stages otherwise reaches them last and pays the unit's epilogue exposed). Returns where the first sub-range
// starts: [sp, g1) then [g0, sp). Phase B keeps the order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}

// ------------------------------------------------------------------ producers
// Weight producer warp: one stage = 16 k16 rows; per row the unit's 4 Marlin tiles of codes (2 KB) and scales
// (256 B). GEMM1's unit is the gate tiles and the up tiles of 128 intermediate columns (two 1 KB / 128 B runs per
// row), GEMM2's 4 adjacent tiles (one run). Shared layout: codes [row][tile][512 B], scales [row][tile][64 B], with
// GEMM1 tiles in the order gate 0, gate 1, up 0, up 1.
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  MUSE_WGS_JOIN();  // routing tables and this CTA's stage ranges are ready
  const int lane = threadIdx.x & 31;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1), e = S.jE[j];
      uint64_t* bar = S.bars + BW_F + ws;
      if (lane == 0) {
        if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
        // at M <= 64 stage n is issued only once stage n - 2 has landed (no 3-stage burst)
        if (n >= 2 && p.M <= 64) {
          const int pn = n - 2;
          mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u);
        }
        mbar_expect(bar, STAGE_BYTES);
      }
      __syncwarp();
      unsigned char* dst = ring + ws * STAGE_BYTES;
      if (pb == 0) {
        const int r = lane >> 1, h = lane & 1;  // k16 row of the stage, gate (0) / up (1) half
        const long long kr = st * 16 + r;
        bulk_w(dst + r * 2048 + h * 1024, p.wA + e * p.wA_e + kr * (2 * ID * 8) + h * (ID * 8) + ub * 1024, 1024, bar);
        bulk_w(dst + STAGE_CODES + r * 256 + h * 128, p.sA + e * p.sA_e + kr * (2 * ID) + h * ID + ub * 128, 128, bar);
      } else if (lane < 16) {
        const long long kr = st * 16 + lane;
        bulk_w(dst + lane * 2048, p.wB + e * p.wB_e + kr * (HD * 8) + ub * 2048, 2048, bar);
        bulk_w(dst + STAGE_CODES + lane * 256, p.sB + e * p.sB_e + kr * HD + ub * 256, 256, bar);
      }
      if (++ws == WGS_NS) {
        ws = 0;
        wph ^= 1;
      }
    }
  }
}
// x producer warp: one bulk copy per stage, the job's x slice of the stage (contiguous in xA, gathered at the start;
// or in xB, written by the phase-A epilogues), N_pad x 512 B
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready: this idle warp computes the stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  MUSE_WGS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * STAGE_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) {
          while (ld_acquire(mf_xr(p, S) + j) < npad)
            __nanosleep(32);  // every row gathered
        }
      }
      // phase B stage st reads intermediate columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote
      // them
      if (pb) {
        while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8)
          __nanosleep(32);
      }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      mbar_expect(bar, bytes);
      bulk_x(xring + xs * WGS_XS, jb + (size_t)st * npad * 256, bytes, bar);
      if (++xs == WGS_NX) {
        xs = 0;
        xph ^= 1;
      }
    }
  }
}
// phase A's x gather (every consumer thread of every CTA, once): this CTA's share of the jobs' padded rows copied
// into xA's per-stage wgmma B layout [stage][n-tile][k8 (32)][8 rows][8], then counted into the x-ready flags
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // a batch's row loads first, then its stores (a load cannot move above an earlier store that may alias)
  constexpr int GB = 8;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q)
          ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          // thread: stage tid >> 5, k8 group tid & 31 (K = 256 stage + 8 group .. + 7)
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
                 ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  MUSE_WGS_CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q)
        ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      red_release_add(mf_xr(p, S) + jj, e - q);
      q = e;
    }
  }
}

// ------------------------------------------------------------------ epilogues (one n-tile of one warp's 16 rows)
// d4: rows g (tokens 2t, 2t + 1) and g + 8, as Marlin's epilogue rounds them: bf16(acc) x global scale in bf16
__device__ __forceinline__ void round_gs(const float* d4, __nv_bfloat16 gs, __nv_bfloat16 (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __hmul(__float2bfloat16(d4[i]), gs);
}
// GEMM1: warpgroups 0 / 1 hold gate rows, 2 / 3 the up rows of the same 64 columns each. The gate warpgroup keeps
// rows g, the up warpgroup rows g + 8; each trades the other rows through shared memory (slot: n-tile parity) and
// stores SwiGLU(gate) * up (silu_and_mul's math) for its rows into xB, phase B's per-stage wgmma B layout.
__device__ __forceinline__ void
wgs_epi_a(const Params& p, Smem& S, int j, int ub, int wg, int wp, int nt, const float* d4) {
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, wt = tid & 127;
  const int cnt = S.jC[j], e = S.jE[j];
  const bool gate = wg < 2;
  __nv_bfloat16 v[4];
  round_gs(d4, p.gsA[e], v);
  const __nv_bfloat162 snd = gate ? __halves2bfloat162(v[2], v[3]) : __halves2bfloat162(v[0], v[1]);
  S.xch[nt & 1][wg][wt] = *reinterpret_cast<const uint32_t*>(&snd);
  bar_sync(8 + (wg & 1), 256);
  const uint32_t rw = S.xch[nt & 1][wg ^ 2][wt];
  const __nv_bfloat162 rcv = *reinterpret_cast<const __nv_bfloat162*>(&rw);
  const int col = ub * 128 + (wg & 1) * 64 + wp * 16 + g + (gate ? 0 : 8), ntt = (cnt + 7) >> 3;
  __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tk = nt * 8 + 2 * t + h;
    if (tk < cnt) {
      const __nv_bfloat16 rh = h ? __high2bfloat16(rcv) : __low2bfloat16(rcv);
      const float gt = __bfloat162float(gate ? v[h] : rh), up = __bfloat162float(gate ? rh : v[2 + h]);
      const float a = __fdividef(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(
          xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
          __float2bfloat16(a));
    }
  }
}
// GEMM2: the expert output rows (bf16, as Marlin writes them); the final pass forms the norm from them
__device__ __forceinline__ void
wgs_epi_b(const Params& p, const Smem& S, int j, int ub, int wg, int wp, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  __nv_bfloat16 v[4];
  round_gs(d4, p.gsB[e], v);
  const int n0 = ub * 256 + wg * 64 + wp * 16 + g;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tk = nt * 8 + 2 * t + h;
    if (tk < cnt) {
      st_keep_bf16(p.ybuf + (size_t)(jst + tk) * HD + n0, v[h]);
      st_keep_bf16(p.ybuf + (size_t)(jst + tk) * HD + n0 + 8, v[2 + h]);
    }
  }
}

// Work left from the previous segment, run after the next segment's first wgmma groups (the stores and atomics it
// waits on have completed by then): kind 1 = release phase A's done flag of unit u, 4 = count a finished phase-B
// unit into its expert's counter, 2 / 3 = add the stage count of a split unit's share and, if the unit is complete,
// read the summed partials back and run its epilogue (3: the designated finisher of phase B).
struct WgsPend {
  int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = MUSE_WGS_WARP(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  bar_sync(3 + wg, 128);
  if (pd.kind == 4) {
    if (wt == 0) red_release_add(p.mfl + MF_CE + pd.slot, 1);
    pd.kind = 0;
    return;
  }
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier): unit ub wrote intermediate
    // columns ub * 128 .. +127, half of phase B stage ub / 2
    if (wt == 0) red_release_add(mf_da(p, S) + j * 16 + (ub >> 1), 1);
    pd.kind = 0;
    return;
  }
  int* fcp = wgs_cnt(p, PB) + pd.slot * 4;
  const int pr = wg & 1;  // GEMM1: warpgroups wg and wg ^ 2 finish a unit together (they trade gate / up)
  if constexpr (PB) {
    // designated finisher: the share holding stage 0, processed last by construction; the others only count
    if (pd.kind == 2) {
      if (wt == 0) red_release_add(fcp + wg, pd.nst);
      pd.kind = 0;
      return;
    }
    if (wt == 0) {
      while (ld_acquire(fcp + wg) < 16 - pd.nst)
        __nanosleep(32);
    }
    bar_sync(3 + wg, 128);
    pd.kind = 0;
  } else {
    // the last share to count finishes the unit, decided once per warpgroup pair so both halves agree
    bar_sync(8 + pr, 256);
    if (wt == 0 && wg < 2) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                   : "=r"(old)
                   : "l"(fcp + pr), "r"(pd.nst)
                   : "memory");
      S.wglast[pr] = old + pd.nst == 16;
    }
    bar_sync(8 + pr, 256);
    const bool last = S.wglast[pr];
    pd.kind = 0;
    if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3;
  // two n-tiles' loads in flight before their zeroing stores and epilogues
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        if (PB)
          wgs_epi_b(p, S, j, ub, wg, wp, nt0 + k, d4);
        else
          wgs_epi_a(p, S, j, ub, wg, wp, nt0 + k, d4);
      }
  }
  if (PB) {
    if (wt == 0) fcp[wg] = 0;
    bar_sync(3 + wg, 128);
    if (wt == 0) red_release_add(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j], 1);
  } else {
    bar_sync(8 + pr, 256);  // the exchange slots are free again; both halves read the count
    if (wt == 0 && wg < 2) fcp[pr] = 0;
    if (wt == 0) red_release_add(mf_da(p, S) + j * 16 + (ub >> 1), 1);
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void
wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = MUSE_WGS_WARP(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * STAGE_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma
  // k16 steps per commit group: the function shares one register budget, and ptxas serializes every wgmma if any
  // pipeline does not fit, so the wide-N variants commit 2 steps at a time
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  // this warp's 16 rows are slab wp of tile wg: its code word of k16 step s at s * 2048 + cofs, its scale word (the
  // tile's 64 B, Marlin-permuted: rows g / g + 8 of slab w at bytes 8 g + 4 (w >> 1) + (w & 1) + {0, 2}) at
  // STAGE_CODES + s * 256 + sofs, shifted so the two bytes sit at 1 and 3
  const int cofs = wg * 512 + lane * 16 + wp * 4;
  const int sofs = STAGE_CODES + wg * 64 + g * 8 + (wp >> 1) * 4;
  const uint32_t ssh = (wp & 1) ? 0u : 8u;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = ring + ws * STAGE_BYTES;
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group ahead (fewer live registers than the whole stage)
    uint32_t cn[4], sn[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      cn[s] = lds32(pc + s * 2048 + cofs);
      sn[s] = lds32(pc + s * 256 + sofs);
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      uint32_t cg[4], sg[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        cg[s] = cn[s];
        sg[s] = sn[s];
      }
      if (lg < 3) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          cn[s] = lds32(pc + ((lg + 1) * 4 + s) * 2048 + cofs);
          sn[s] = lds32(pc + ((lg + 1) * 4 + s) * 256 + sofs);
        }
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // this warp's last reads of the stage are issued: the slot may refill
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;  // k16 step within the 4-step load group
          uint32_t a0, a1, a2, a3;
          dq_marlin(cg[js], a0, a1, a2, a3);
          const uint32_t sgp = sc_marlin(sg[js] << ssh);
          af[ci & 1][jj][0] = bmul2l(a0, sgp);
          af[ci & 1][jj][1] = bmul2h(a1, sgp);
          af[ci & 1][jj][2] = bmul2l(a2, sgp);
          af[ci & 1][jj][3] = bmul2h(a3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(
                d,
                af[ci & 1][jj][0],
                af[ci & 1][jj][1],
                af[ci & 1][jj][2],
                af[ci & 1][jj][3],
                xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind commit group 4 of the first stage
        if (FIRST && ci == 4 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st)
    stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512),
                   "f"(d[nt][0]),
                   "f"(d[nt][1]),
                   "f"(d[nt][2]),
                   "f"(d[nt][3])
                   : "memory");
    // kind 3: phase B's designated finisher, the share holding stage 0
    pd = WgsPend{(PB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, ub = u & ((1 << UBL) - 1);
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) {
    if (PB)
      wgs_epi_b(p, S, j, ub, wg, wp, nt, d[nt]);
    else
      wgs_epi_a(p, S, j, ub, wg, wp, nt, d[nt]);
  }
  if (!PB) {
    bar_sync(8 + (wg & 1), 256);  // the exchange slots are free again
    pd = WgsPend{1, u, -1, 0};    // the done release waits until the stores are done: deferred
  } else {
    pd = WgsPend{4, u, mf_gen(S) * 32 + S.jE[j], 0};  // the expert counter, same deferral
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) {
        gs = a0;
        ge = sp;
      } else {
        break;
      }
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1:
        wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 2:
        wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 3:
        wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 4:
        wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 5:
        wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 6:
        wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 7:
        wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      default:
        wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}

// ------------------------------------------------------------------ the kernel
__global__ void __launch_bounds__(NTL, 1) muse_wgs_moe_kernel(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
  // programmatic dependent launch: everything below reads the previous kernel's outputs or writes scratch
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32)
      wgs_wproducer(p, S, ring);
    else
      wgs_xproducer(p, S, ring);
    return;
  }
  // pull every token row of x into L2 now (one 128 B line per thread-iteration)
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  if (tid == 0) {
    // weights full (TMA tx), weights empty (one arrival per consumer warp), x full (TMA tx), x empty (per warp)
    for (int k = 0; k < BX_E + WGS_NX; ++k)
      mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // launch parity: the exit counter wraps at 2 G and every CTA bumps it once at its start, so it reads G n (mod 2 G)
    // plus the CTAs of this launch that got here first (< G): >= G exactly in odd launches
    S.gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
  }
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
  {  // the other parity's counters and flags belong to the next launch (the previous launch is over): zero them
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32)
        p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS)
        p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else
        p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
  }
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int dd = 1; dd < 32; dd <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, dd);
        if (tid >= dd) incl += t;
      }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  MUSE_WGS_CTA_SYNC();
  wgs_gather(p, S);  // before the producers start: its x reads do not queue behind every CTA's first weight stages
  MUSE_WGS_JOIN();
  {
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  // final pass, item = one token's row (thread = 8 columns): wait until the token's local experts are complete, then
  // the post-expert RMSNorm (weight first) of each local route and the weighted sum over the routes, in the order and
  // precision fused_post_expert_norm_weighted_sum uses
  {
    float* red = reinterpret_cast<float*>(ring);  // the rings are idle now
    const int lane = tid & 31, warp = MUSE_WGS_WARP(tid);
    float w8[8];
    {
      const uint4 wr = __ldg(reinterpret_cast<const uint4*>(p.normw) + tid);
      const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wr);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(wh[i]);
        w8[2 * i] = f.x;
        w8[2 * i + 1] = f.y;
      }
    }
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      if (tid < 8) {  // complete when all the expert's jobs' units were counted by all 4 warpgroups
        if (S.pos[tk * 8 + tid] >= 0) {
          const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
          for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) {
          }
        }
      }
      MUSE_WGS_CTA_SYNC();
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        qv[sl] = S.pos[tk * 8 + sl];
      // weight * y of route sl at this thread's 8 columns (computed again in the second pass: L2 hits, no registers
      // held)
      auto wy = [&](int sl, float (&f)[8]) {
        const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(p.ybuf + (size_t)qv[sl] * HD) + tid);
        const __nv_bfloat162* yh = reinterpret_cast<const __nv_bfloat162*>(&yr);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 y = __bfloat1622float2(yh[i]);
          f[2 * i] = y.x * w8[2 * i];
          f[2 * i + 1] = y.y * w8[2 * i + 1];
        }
      };
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          float f[8];
          wy(sl, f);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            ps[sl] += f[i] * f[i];
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1)
            ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          red[warp * 8 + sl] = ps[sl];
      }
      MUSE_WGS_CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w)
          tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      MUSE_WGS_CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float rs = rsqrtf(red[NW * 8 + sl] / (float)HD + p.eps), s = p.topk_w[tk * 8 + sl];
          float f[8];
          wy(sl, f);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            acc[i] += (f[i] * rs) * s;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      MUSE_WGS_CTA_SYNC();  // red is reused by the next token
    }
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

#undef MUSE_WGS_WARP
#undef MUSE_WGS_CTA_SYNC
#undef MUSE_WGS_JOIN

}  // namespace device::muse_wgs

// ------------------------------------------------------------------ host
// out[M, HD] = sum over the token's local routes of topk_w * RMSNorm_w(expert(x)), for M <= 384 tokens.
// flags: int32, MF_INTS + 2 * WGS_SLOTS * 4, zero before the first launch (the kernel keeps it consistent after);
// fix: fp32, 2 * WGS_SLOTS * 4 * WGS_FIXW, zero before the first launch; act: bf16, (EMAX + 2 * WGS_XROWS) * HD.
struct MuseSparkWgsMoe {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_w,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_gs,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_gs,
      const tvm::ffi::TensorView norm_w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView flags,
      const tvm::ffi::TensorView fix,
      const tvm::ffi::TensorView act,
      int64_t local_start,
      double eps) {
    using namespace host;
    namespace d = device::muse_wgs;
    auto M_ = SymbolicSize{"num_tokens"};
    auto E_ = SymbolicSize{"num_local_experts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M_, d::HD}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M_, d::TOPK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, d::TOPK}).with_dtype<fp32_t>().with_device(device).verify(topk_w);
    TensorMatcher({E_, d::HD / 16, 2 * d::ID * 2}).with_dtype<int32_t>().with_device(device).verify(w13);
    TensorMatcher({E_, d::HD / 16, 2 * d::ID}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w13_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w13_gs);
    TensorMatcher({E_, d::ID / 16, d::HD * 2}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({E_, d::ID / 16, d::HD}).with_dtype<fp8_e4m3_t>().with_device(device).verify(w2_scale);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_gs);
    TensorMatcher({d::HD}).with_dtype<bf16_t>().with_device(device).verify(norm_w);
    TensorMatcher({M_, d::HD}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({d::MF_INTS + 2 * d::WGS_SLOTS * 4}).with_dtype<int32_t>().with_device(device).verify(flags);
    TensorMatcher({(int64_t)2 * d::WGS_SLOTS * 4 * d::WGS_FIXW}).with_dtype<fp32_t>().with_device(device).verify(fix);
    TensorMatcher({((int64_t)d::EMAX + 2 * d::WGS_XROWS) * d::HD}).with_dtype<bf16_t>().with_device(device).verify(act);
    const auto M = static_cast<int>(M_.unwrap());
    const auto nloc = static_cast<int>(E_.unwrap());
    RuntimeCheck(M <= d::MMAX, "at most 384 tokens per launch");
    RuntimeCheck(nloc >= 1 && nloc <= 32, "1..32 local experts");
    RuntimeCheck((reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) & 15) == 0, "topk_ids must be 16 B aligned");
    if (M == 0) return;

    const DLDevice dev = device.unwrap();
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device_id));
    RuntimeCheck(sms + 1 <= d::WGS_SLOTS, "more SMs than stream-K fixup slots");
    static bool attr_set = false;  // one process, one kind of device (Hopper) in a launch's lifetime
    if (!attr_set) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          d::muse_wgs_moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(d::smem_bytes())));
      attr_set = true;
    }
    auto* ib = static_cast<int*>(flags.data_ptr());
    auto* ab = static_cast<__nv_bfloat16*>(act.data_ptr());
    d::Params p{};
    p.wA = static_cast<const unsigned char*>(w13.data_ptr());
    p.sA = static_cast<const unsigned char*>(w13_scale.data_ptr());
    p.wB = static_cast<const unsigned char*>(w2.data_ptr());
    p.sB = static_cast<const unsigned char*>(w2_scale.data_ptr());
    p.wA_e = (long long)(d::HD / 16) * (2 * d::ID * 8);
    p.sA_e = (long long)(d::HD / 16) * (2 * d::ID);
    p.wB_e = (long long)(d::ID / 16) * (d::HD * 8);
    p.sB_e = (long long)(d::ID / 16) * d::HD;
    p.gsA = static_cast<const __nv_bfloat16*>(w13_gs.data_ptr());
    p.gsB = static_cast<const __nv_bfloat16*>(w2_gs.data_ptr());
    p.normw = static_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    p.eps = static_cast<float>(eps);
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
    p.topk_w = static_cast<const float*>(topk_w.data_ptr());
    p.M = M;
    p.lo = static_cast<int>(local_start);
    p.nloc = nloc;
    p.ybuf = ab;
    p.xA = ab + (size_t)d::EMAX * d::HD;
    p.xB = p.xA + (size_t)d::WGS_XROWS * d::HD;
    p.fix = static_cast<float*>(fix.data_ptr());
    p.mfl = ib;
    p.fcnt = ib + d::MF_INTS;
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    LaunchKernel(sms, d::NTL, dev, d::smem_bytes())(d::muse_wgs_moe_kernel, p);
  }
};

}  // namespace sglang
