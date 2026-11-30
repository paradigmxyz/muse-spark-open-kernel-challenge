// Routed NVFP4 experts of Muse Spark as one persistent kernel: routing, GEMM1 + SwiGLU, GEMM2, post-expert norm and
// weighted sum. One CTA per SM streams each active expert's weights once through the TMA at close to the HBM rate;
// four warpgroups consume them with RS-wgmma, split over K of 64-row units.
//
// Derived from muse_moe_w4a16.py (the build its authors call WGS) of https://github.com/vjeux/okc-2026, commit f35a41e.
// Copyright vjeux. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
// compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
// an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.
// Modified for SGLang, from an earlier SGLang port of this kernel: only the wgmma build is kept, ported to tvm-ffi
// and load_jit; it reads the bank Marlin uses, not a contiguous copy (in the bit order of scatter_marlin_words,
// which Marlin's scattered-word build also reads); the post-expert norm uses SGLang's effective weight and eps;
// global scales arrive already combined; expert replicas are removed; the launch is cooperative.
//
// Determinism: a unit of work whose K stages are split between CTAs is summed with float atomics
// (red.global.add.v4.f32) in a fix-up buffer, in arrival order. Those outputs can differ in their last bits from run
// to run, and between a CUDA-graph replay and an eager launch; units that one CTA runs whole are deterministic.
//
// Residency: CTAs wait on each other (gathered x rows, finished phase A stages, fix-up counts, the grid barrier), so
// all of them must be resident at once. The launcher runs one CTA per SM as a cooperative launch: it starts only when
// every CTA fits, else it fails (cudaErrorCooperativeLaunchTooLarge); it never waits on a CTA that cannot run.
// Cooperative kernel nodes are valid in CUDA graphs (cudaLaunchAttributeCooperative).
//
// Bank layout (K / 16 = 256 rows of 16 K; one 32-bit word = one thread's 8 codes in one k16 step, in the scattered word
// format of decode_scattered_word): moe_wna16_marlin's own tensors, so Marlin keeps running at any other T.
//   codes [expert][k16 row][n / 64][lane * 4 + (n / 16) % 4] words; one word holds rows n, n + 8 at the 8 K positions
//     2t + {0, 1, 8, 9}, where lane = (n % 8) * 4 + t. See gptq_marlin_repack, and scatter_marlin_words for the bit
//     order.
//   scales [expert][k16 row][n] bytes, reordered inside each 64 rows so that block j = (n / 16) % 4 and b = (n / 8) % 2
//   of
//     row group g = n % 8 sit at byte g * 8 + (j >> 1) * 4 + (j & 1) + 2 * b. A byte's value is half(scale * 128) >> 7,
//     see nvfp4_marlin_process_scales.
//   Stock's [gate; up] row order keeps a gate column 4096 rows from its up column. A phase A stage fetches 128 rows of
//   each half as one 4D TMA box; a warpgroup's warps 0, 1 run gate rows and warps 2, 3 the same up rows, and the phase
//   A epilogue exchanges half of each thread's results through shared memory before the SwiGLU.
// A thread's K slot t = lane & 3 is fixed by the wgmma fragment, its rows are free: each warp takes 32 consecutive
// words of a tile, so that one word load of all its lanes touches 2 lines of shared memory, not 8.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <type_traits>

#define SZ(x) static_cast<std::size_t>(x)
#define U32(x) static_cast<uint32_t>(x)
#define U64(x) static_cast<uint64_t>(x)
#define I32(x) static_cast<int>(x)
#define UNROLL _Pragma("unroll")

namespace sglang {

namespace device::expert_stream {

inline constexpr int
    kHidden = 4096,
    kWarps = 16, kConsumerThreads = kWarps * 32,
    // Consumers plus the weights producer warp and the x producer warp.
    kThreads = kConsumerThreads + 64,
    // Longer jobs are split: a job's tokens fill at most this many rows of a wgmma C operand.
    kMaxJobTokens = 64, kSkinnyTokens = 8,
    // (token, slot) routes per launch: the route table (eid, ent, pos: 5 B a route) fits in shared memory next to the
    // weight and x rings (227,200 B a CTA of the 227 KB SM90 allows), and ybuf holds one FP32 row per route. At top-8
    // that is 256 tokens.
    kMaxRoutes = 2048, kMaxTokens = kMaxRoutes / 8, kMaxJobs = 32 + kMaxRoutes / kMaxJobTokens + 8,
    kMaxNTiles = kMaxJobTokens / 8,
    // One stage = 256 K of one unit: 32 KB of codes, then 4 KB of scales.
    kStageCodes = 32768, kStageScales = 4096, kStageBytes = kStageCodes + kStageScales, kWeightSlots = 3, kXSlots = 3,
    kXSlotBytes = kMaxNTiles * 4096,
    // Barrier indices in Smem::bars: weight slots full / empty, x slots full / empty.
    kBarWFull = 0, kBarWEmpty = 3, kBarXFull = 6, kBarXEmpty = 6 + kXSlots,
    // Fixup slots per phase (one per CTA that can hold the first stage of a unit it shares), must exceed the SM count.
    kFixupSlots = 160, kFixupFloats = kMaxNTiles * 512;
inline constexpr std::size_t kFixupArea = SZ(2) * kFixupSlots * 4 * kFixupFloats + 2 * kFixupSlots * 4 + kMaxJobs * 16;
// Padded rows of all jobs, upper bound: every job rounds up to 8 rows.
inline constexpr int
    kXRows = kMaxRoutes + 8 * kMaxJobs,
    // CTA-wide wgmma groups per k16 pair. 4 steps per group make ptxas serialize the wide variants at this register
    // budget.
    kStepsPerGroup = 2,
    // Up to this many n-tiles a group has 4 steps: 0 spills and no C75xx at these widths, fewer fences and waits per
    // word.
    kMaxNTilesLongGroups = 4,
    // Commit group of a segment's first stage behind which the previous segment's deferred work runs (upstream tuning).
    kFlushGroup = 3, kGatherBatch = 8;
// CacheHintSm90: weights stream through once (evict first); phase B and the final pass re-read their stores (evict
// last).
inline constexpr unsigned long long kL2EvictFirst = 0x12F0000000000000ull;
inline constexpr unsigned long long kL2EvictLast = 0x14F0000000000000ull;
// Added to a scale byte * 16 in each half of a word: rebiases the byte's exponent field to BF16's, so the half reads
// scale * 2^64.
inline constexpr uint32_t kScaleByteToBf16 = 0x54805480u;

struct Params {
  // Marlin bank views as 8-byte elements; global scales times 2^62, see the launcher.
  CUtensorMap map_codes_a, map_scales_a, map_codes_b, map_scales_b;
  const float* gs_a;
  const float* gs_b;
  const __nv_bfloat16* norm_weight;  // effective post-expert RMSNorm weight
  __nv_bfloat16* x_a;                // per job, per stage x in the wgmma B layout [stage][n8][k8][8][8]
  __nv_bfloat16* x_b;                // the same for phase B: SwiGLU output, written by the phase A epilogues
  int* x_ready;                      // per job: rows of x_a written
  int* done_a;                       // per (job, phase B stage): phase A warpgroup epilogues done (8 = ready)
  uint32_t zero;                     // always 0, opaque to the compiler
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  // Per-stage cost by n-tiles (1..8), one byte each from the lowest, 1..255, relative units.
  uint64_t stage_cost_a;
  uint64_t stage_cost_b;
  int num_tokens;
  int local_start;
  int num_local;
  float eps;
  int* ctr;     // [3]: generation; [4], [5]: grid barrier counter by generation parity
  float* ybuf;  // [kMaxRoutes, kHidden] phase B output, then the fixup area
  __nv_bfloat16* out;
};

struct Smem {
  uint64_t bars[kBarXEmpty + kXSlots];
  int wglast[4];
  int wcp[kMaxJobs + 1];   // phase A cost prefix per job
  int wcpb[kMaxJobs + 1];  // phase B cost prefix per job
  int jrow[kMaxJobs + 1];  // first padded row of each job in x_a / x_b
  uint32_t wtot, wtotb;
  int wgr[4];  // this CTA's phase A and phase B stage ranges
  int wc[kWarps][32];
  int je[kMaxJobs], js[kMaxJobs], jc[kMaxJobs];  // job: expert, first entry, token count
  int nj_fat, nj_skinny;
  int gen;
  signed char eid[kMaxRoutes];
  short ent[kMaxRoutes];        // sorted entries (token * 8 + slot) by expert
  short pos[kMaxRoutes];        // entry -> position in ybuf, -1 if the route is not local
  float exchange[4][2][32][4];  // Marlin bank, phase A epilogue: [warpgroup][block][lane][2 halves of 2 values]
};

extern __shared__ __align__(16) unsigned char smem_raw[];

SGL_DEVICE int warp_index(int tid) {
  // Through a shuffle, so ptxas can keep warp-derived values in uniform registers.
  return __shfl_sync(0xffffffffu, tid >> 5, 0);
}

// CTA barrier over the consumer threads only: the producers sync with them through mbarriers and barrier 2.
SGL_DEVICE void cta_sync() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
}
SGL_DEVICE void join_producers() {
  asm volatile("bar.sync 2, %0;\n" ::"n"(kThreads) : "memory");
}

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return U32(__cvta_generic_to_shared(p));
}

SGL_DEVICE void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
               "h"(*reinterpret_cast<unsigned short*>(&v)),
               "l"(kL2EvictLast)
               : "memory");
}
SGL_DEVICE void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(kL2EvictLast) : "memory");
}

SGL_DEVICE void wg_bar(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}

SGL_DEVICE void red_release_add(int* p, int n) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(n) : "memory");
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// floor(a * c / g) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost about 1 us): a * c < 2^24, r_g about 1 / g, then an exact +-1 fix-up.
SGL_DEVICE int muldiv_g(int a, int c, int g, float r_g) {
  const int p = a * c;
  int q = __float2int_rz(static_cast<float>(p) * r_g);
  if (q * g > p) {
    --q;
  } else if ((q + 1) * g <= p) {
    ++q;
  }
  return q;
}

// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1).
SGL_DEVICE uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
SGL_DEVICE uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// One word (8 E2M1 codes) into the 4 bf16x2 A registers of value * 2^-126: r0, r1 k + {0, 1} of rows h = 0, 1 and r2,
// r3 k + {8, 9}. The bits are scattered at repack so that the decode is 7 ALU + 2 IMAD.SHL per word: the multiplies run
// on the FMA pipe, not the ALU pipe the decode saturates.
SGL_DEVICE void decode_scattered_word(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t kMask = 0x81C081C0u;
  r0 = q & kMask;
  r1 = (q * 16u) & kMask;
  r2 = __funnelshift_l(q, q, 10) & kMask;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

SGL_DEVICE void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
SGL_DEVICE void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_expect(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void bulk_copy(void* slot, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(slot)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}
SGL_DEVICE void bulk_box_3d(void* slot, const CUtensorMap* map, int x, int y, int z, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4}], [%5], %6;\n" ::"r"(smem_u32(slot)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(z),
      "r"(smem_u32(bar)),
      "l"(kL2EvictFirst)
      : "memory");
}
SGL_DEVICE void bulk_box_4d(void* slot, const CUtensorMap* map, int x, int y, int z, int w, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n" ::"r"(smem_u32(slot)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(z),
      "r"(w),
      "r"(smem_u32(bar)),
      "l"(kL2EvictFirst)
      : "memory");
}

SGL_DEVICE uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return U64((saddr >> 4) & 0x3FFF) | (U64((lbo >> 4) & 0x3FFF) << 16) | (U64((sbo >> 4) & 0x3FFF) << 32);
}
SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

// wgmma of N n-tiles: FP32 accumulators, BF16 A (4 registers of bf16x2) and B (shared memory).
#define WG_T(c, i) c(d[i][0]), c(d[i][1]), c(d[i][2]), c(d[i][3])
#define WG_D1(c) WG_T(c, 0)
#define WG_D2(c) WG_D1(c), WG_T(c, 1)
#define WG_D3(c) WG_D2(c), WG_T(c, 2)
#define WG_D4(c) WG_D3(c), WG_T(c, 3)
#define WG_D5(c) WG_D4(c), WG_T(c, 4)
#define WG_D6(c) WG_D5(c), WG_T(c, 5)
#define WG_D7(c) WG_D6(c), WG_T(c, 6)
#define WG_D8(c) WG_D7(c), WG_T(c, 7)
#define WG_R1 "%0, %1, %2, %3"
#define WG_R2 WG_R1 ", %4, %5, %6, %7"
#define WG_R3 WG_R2 ", %8, %9, %10, %11"
#define WG_R4 WG_R3 ", %12, %13, %14, %15"
#define WG_R5 WG_R4 ", %16, %17, %18, %19"
#define WG_R6 WG_R5 ", %20, %21, %22, %23"
#define WG_R7 WG_R6 ", %24, %25, %26, %27"
#define WG_R8 WG_R7 ", %28, %29, %30, %31"
#define WG_FN(name, ncols, N, a_desc, scale_d, c)                                                                  \
  static SGL_DEVICE void name(                                                                                     \
      float (&d)[kMaxNTiles][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {              \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" ncols "k16.f32.bf16.bf16 {" WG_R##N "}, " a_desc ", " scale_d \
                                                                                         ", 1, 1, 0;\n"            \
                 : WG_D##N(c)                                                                                      \
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                                 \
  }
#define WG_NTILES(N, ncols, a_desc)          \
  template <>                                \
  struct WgMma<N> {                          \
    WG_FN(mma0, ncols, N, a_desc, "0", "=f") \
    WG_FN(mma, ncols, N, a_desc, "1", "+f")  \
  };
template <int kNTiles>
struct WgMma;
WG_NTILES(1, "8", "{%4, %5, %6, %7}, %8")
WG_NTILES(2, "16", "{%8, %9, %10, %11}, %12")
WG_NTILES(3, "24", "{%12, %13, %14, %15}, %16")
WG_NTILES(4, "32", "{%16, %17, %18, %19}, %20")
WG_NTILES(5, "40", "{%20, %21, %22, %23}, %24")
WG_NTILES(6, "48", "{%24, %25, %26, %27}, %28")
WG_NTILES(7, "56", "{%28, %29, %30, %31}, %32")
WG_NTILES(8, "64", "{%32, %33, %34, %35}, %36")
#undef WG_NTILES
#undef WG_FN
#undef WG_R8
#undef WG_R7
#undef WG_R6
#undef WG_R5
#undef WG_R4
#undef WG_R3
#undef WG_R2
#undef WG_R1
#undef WG_D8
#undef WG_D7
#undef WG_D6
#undef WG_D5
#undef WG_D4
#undef WG_D3
#undef WG_D2
#undef WG_D1
#undef WG_T

// The routing prologue's table, in S.exchange, which phase A writes before it reads.
struct RouteTables {
  signed char lane[256];  // global expert id: lane (= bank slot) on this rank, or -1
};
static_assert(sizeof(RouteTables) <= sizeof(Smem::exchange));

SGL_DEVICE int route_lane(const RouteTables& R, int id) {
  return static_cast<unsigned>(id) < 256u ? R.lane[id] : -1;
}

// Routing prologue: every CTA redundantly builds the same per-expert token lists and job list from topk_ids.
SGL_DEVICE void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = warp_index(tid);
  const int routes = p.num_tokens * 8;
  const int chunk = ((routes + kConsumerThreads - 1) / kConsumerThreads) * 32;
  const int i0 = warp * chunk, i1 = min(routes, i0 + chunk);
  S.wc[tid >> 5][tid & 31] = 0;
  RouteTables& R = *reinterpret_cast<RouteTables*>(S.exchange);
  if (tid < 256) {
    const int v = tid - p.local_start;
    R.lane[tid] = (v >= 0 && v < p.num_local) ? v : -1;
  }
  cta_sync();
  {  // 16 B loads, all issued before the stores (the launcher checks the alignment).
    constexpr int kLoadsPerThread = (kMaxRoutes / 4 + kConsumerThreads - 1) / kConsumerThreads;
    int4 ev[kLoadsPerThread];
    const int routes4 = routes >> 2;
    UNROLL for (int k = 0; k < kLoadsPerThread; ++k) {
      const int i4 = tid + k * kConsumerThreads;
      ev[k] = i4 < routes4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(-1, -1, -1, -1);
    }
    UNROLL for (int k = 0; k < kLoadsPerThread; ++k) {
      const int i4 = tid + k * kConsumerThreads;
      if (i4 < routes4) {
        char4 c;
        c.x = route_lane(R, ev[k].x);
        c.y = route_lane(R, ev[k].y);
        c.z = route_lane(R, ev[k].z);
        c.w = route_lane(R, ev[k].w);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  cta_sync();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? I32(S.eid[i]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  cta_sync();
  if (warp == 0) {
    int c[kWarps];
    int tot = 0;
    UNROLL for (int w = 0; w < kWarps; ++w) {
      c[w] = (lane < p.num_local) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
    UNROLL for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    const int off = incl - tot;
    int o2 = off;
    UNROLL for (int w = 0; w < kWarps; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    // Jobs: fat (more than 8 tokens, chunks of kMaxJobTokens) first, then skinny; expert order within each.
    const int nfj = tot > kSkinnyTokens ? (tot + kMaxJobTokens - 1) / kMaxJobTokens : 0;
    const int nsj = (tot > 0 && tot <= kSkinnyTokens) ? 1 : 0;
    int fi = nfj, si = nsj;
    UNROLL for (int d = 1; d < 32; d <<= 1) {
      const int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) {
        fi += v1;
        si += v2;
      }
    }
    const int nf_tot = __shfl_sync(0xffffffffu, fi, 31), ns_tot = __shfl_sync(0xffffffffu, si, 31);
    const int fj = fi - nfj, sj = nf_tot + si - nsj;
    const int slot = lane;
    for (int q = 0; q < nfj; ++q) {
      S.je[fj + q] = slot;
      S.js[fj + q] = off + q * kMaxJobTokens;
      S.jc[fj + q] = min(kMaxJobTokens, tot - q * kMaxJobTokens);
    }
    if (nsj) {
      S.je[sj] = slot;
      S.js[sj] = off;
      S.jc[sj] = tot;
    }
    if (lane == 0) {
      S.nj_fat = nf_tot;
      S.nj_skinny = ns_tot;
    }
    __syncwarp();
  }
  cta_sync();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? I32(S.eid[i]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = static_cast<short>(i);
      S.pos[i] = static_cast<short>(q);
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  cta_sync();
}

SGL_DEVICE float* fixups(const Params& p, int pb) {
  return p.ybuf + SZ(kMaxRoutes) * kHidden + SZ(pb) * kFixupSlots * 4 * kFixupFloats;
}
SGL_DEVICE int* fixup_counts(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + SZ(kMaxRoutes) * kHidden + SZ(2) * kFixupSlots * 4 * kFixupFloats) +
         pb * kFixupSlots * 4;
}

SGL_DEVICE int stage_cost(uint64_t costs, int cnt) {
  return I32((costs >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}

// Phase A runs a CTA's trailing partial unit first, then the rest of its range in order: the CTA holding a unit's first
// stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase end.
// Returns where the first sub-range starts: [sp, g1) then [g0, sp). Phase B keeps the order (its first stages wait for
// phase A's units in order).
SGL_DEVICE int first_stage(int pb, int g0, int g1) {
  const int last_unit = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && last_unit > g0) ? last_unit : g0;
}

// Producer: streams every stage's weights through the weight ring, so the weights run ahead even while x waits.
SGL_DEVICE void weights_producer(const Params& p, Smem& S, unsigned char* ring) {
  join_producers();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = first_stage(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= kWeightSlots) mbar_wait(S.bars + kBarWEmpty + ws, wph ^ 1);
      uint64_t* bar = S.bars + kBarWFull + ws;
      unsigned char* slot = ring + ws * kStageBytes;
      mbar_expect(bar, kStageBytes);
      if (pb) {
        bulk_box_3d(slot, &p.map_codes_b, ub * 256, st * 16, S.je[j], bar);
        bulk_box_3d(slot + kStageCodes, &p.map_scales_b, ub * 32, st * 16, S.je[j], bar);
      } else {
        bulk_box_4d(slot, &p.map_codes_a, ub * 128, 0, st * 16, S.je[j], bar);
        bulk_box_4d(slot + kStageCodes, &p.map_scales_a, ub * 16, 0, st * 16, S.je[j], bar);
      }
      if (++ws == kWeightSlots) {
        ws = 0;
        wph ^= 1;
      }
    }
  }
}

SGL_DEVICE void compute_stage_ranges(const Params& p, Smem& S);

// Producer: one bulk copy per stage. The job's x slice for the stage is contiguous in x_a (phase A, written by every
// CTA's gather pass) or x_b (phase B, written by the phase A epilogues), n_pad x 512 B.
SGL_DEVICE void x_producer(const Params& p, Smem& S, unsigned char* ring) {
  // The routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x.
  asm volatile("bar.sync 7, %0;\n" ::"n"(kConsumerThreads + 32) : "memory");
  if ((threadIdx.x & 31) == 0) compute_stage_ranges(p, S);
  __syncwarp();
  join_producers();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + kWeightSlots * kStageBytes;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = first_stage(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.x_b : p.x_a;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= kXSlots) mbar_wait(S.bars + kBarXEmpty + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jc[j] + 7) >> 3) << 3;
        jb = xsrc + SZ(S.jrow[j]) * kHidden;
        if (!pb) {
          while (ld_acquire(p.x_ready + j) < npad)
            __nanosleep(32);  // every row gathered
        }
      }
      // Phase B stage st reads inter columns 256 st .. +255: the 2 phase A units (x 4 warpgroups) that wrote them.
      if (pb) {
        while (ld_acquire(p.done_a + j * 16 + st) < 8)
          __nanosleep(32);
      }
      uint64_t* bar = S.bars + kBarXFull + xs;
      const int bytes = npad * 512;
      mbar_expect(bar, bytes);
      bulk_copy(xring + xs * kXSlotBytes, jb + SZ(st) * npad * 256, bytes, bar);
      if (++xs == kXSlots) {
        xs = 0;
        xph ^= 1;
      }
    }
  }
}

// Phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into x_a's per-stage wgmma layout, then counted into x_ready (padding rows are counted, not written).
SGL_DEVICE void gather_x(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.nj_fat + S.nj_skinny;
  const int rows = S.jrow[nj];  // rows * grid < 2^24: exact float muldiv, no divide routine
  const float r_g = __fdividef(1.f, static_cast<float>(gridDim.x));
  const int q0 = muldiv_g(rows, blockIdx.x, gridDim.x, r_g), q1 = muldiv_g(rows, blockIdx.x + 1, gridDim.x, r_g);
  int j = 0;
  // All of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row.
  for (int qb = q0; qb < q1; qb += kGatherBatch) {
    uint4 v[kGatherBatch];
    uint4* d[kGatherBatch];
    UNROLL for (int k = 0; k < kGatherBatch; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q)
          ++j;
        const int r = q - S.jrow[j], cnt = S.jc[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.x_a + SZ(S.jrow[j]) * kHidden) +
                 (((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7);
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + SZ(S.ent[S.js[j] + r] >> 3) * kHidden) + tid);
        }
      }
    }
    UNROLL for (int k = 0; k < kGatherBatch; ++k) if (d[k]) * d[k] = v[k];
  }
  cta_sync();
  if (tid == 0) {  // Count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier).
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q)
        ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      red_release_add(p.x_ready + jj, e - q);
      q = e;
    }
  }
}

// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release done_a for job j (phase A), kind 2 = add the stage count of a split
// unit's share, kind 3 = that and, this share being the designated finisher, read the summed partials back and run the
// unit's epilogue.
struct Pending {
  int kind, u, slot, nst;
};

template <bool kPhaseB>
SGL_DEVICE void epilogue_tile(const Params& p, Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jc[j], jst = S.js[j], e = S.je[j];
  if constexpr (!kPhaseB) {
    // SwiGLU straight into x_b (phase B's per-stage wgmma B layout). Stock's single rounded gate scale serves gate and
    // up rows: the post-expert norm cancels the gain.
    const int ntt = (cnt + 7) >> 3;
    const float gsc = __ldg(p.gs_a + e);
    float gate[2], up[2];
    int col;
    // A gate warp holds columns n and n + 8 of the gate rows, the up warp the same of the up rows. Each sends the
    // other half, then the gate warp finishes column n and the up warp column n + 8. Only one barrier per n-tile: this
    // n-tile's reads overlap the peer's writes of the next one, so the pair swaps halves of the cell every n-tile and
    // between two barriers each thread touches its own half only. Units are separated by flush_pending's barrier.
    const int ub = r16 >> 4, wg = (r16 >> 2) & 3, wp = r16 & 3;
    const int n = ub * 128 + (wg >> 1) * 64 + (g & 3) * 16 + ((wg & 1) * 2 + (wp & 1)) * 2 + (g >> 2);
    float* ex = S.exchange[wg][wp & 1][lane];
    const int ga = (nt & 1) * 2, ua = ga ^ 2;  // the half that the gate warp, the up warp writes at this n-tile
    if (wp < 2) {
      ex[ga] = d4[2];
      ex[ga + 1] = d4[3];
    } else {
      ex[ua] = d4[0];
      ex[ua + 1] = d4[1];
    }
    wg_bar(wg);
    if (wp < 2) {
      gate[0] = d4[0];
      gate[1] = d4[1];
      up[0] = ex[ua];
      up[1] = ex[ua + 1];
      col = n;
    } else {
      gate[0] = ex[ga];
      gate[1] = ex[ga + 1];
      up[0] = d4[2];
      up[1] = d4[3];
      col = n + 8;
    }
    __nv_bfloat16* xb = p.x_b + SZ(S.jrow[j]) * kHidden + (col & 7);
    UNROLL for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = gate[h] * gsc, upv = up[h] * gsc;
        const float v = __fdividef(gt, 1.f + __expf(-gt)) * upv;
        st_keep_bf16(
            xb + SZ((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
            __float2bfloat16(v));
      }
    }
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows.
    const int n0 = (r16 >> 2) * 64 + (g & 3) * 16 + (r16 & 3) * 2 + (g >> 2), tok0 = nt * 8 + 2 * t;
    const float gsc = __ldg(p.gs_b + e);
    const float w0 = __bfloat162float(__ldg(p.norm_weight + n0)) * gsc;
    const float w1 = __bfloat162float(__ldg(p.norm_weight + n0 + 8)) * gsc;
    UNROLL for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + (SZ(jst + tk) * kHidden + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + (SZ(jst + tk) * kHidden + n0 + 8), d4[2 + h] * w1);
      }
    }
  }
}

template <bool kPhaseB>
SGL_DEVICE void flush_pending(const Params& p, Smem& S, Pending& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = warp_index(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int kUnitLog = kPhaseB ? 4 : 5;
  const int j = pd.u >> kUnitLog, ub = pd.u & ((1 << kUnitLog) - 1);
  wg_bar(wg);
  if (pd.kind == 1) {
    // Release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2.
    if (wt == 0) {
      red_release_add(p.done_a + j * 16 + (ub >> 1), 1);
    }
    pd.kind = 0;
    return;
  }
  int* fc = fixup_counts(p, kPhaseB) + pd.slot * 4 + wg;
  // Designated finisher in phase B (the share holding stage 0, at its CTA's end): the others just count with a
  // fire-and-forget release, the finisher waits for their counts. Phase A: whoever completes the count finishes.
  if constexpr (kPhaseB) {
    if (pd.kind == 2) {
      if (wt == 0) red_release_add(fc, pd.nst);
      pd.kind = 0;
      return;
    }
    if (wt == 0) {
      while (ld_acquire(fc) < 16 - pd.nst)
        __nanosleep(32);
    }
    wg_bar(wg);
    pd.kind = 0;
  } else {
    if (wt == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
      S.wglast[wg] = old + pd.nst == 16;
    }
    wg_bar(wg);
    const bool last = S.wglast[wg];
    pd.kind = 0;
    if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = fixups(p, kPhaseB) + SZ(pd.slot * 4 + wg) * kFixupFloats + wt * 4;
  const int ntt = (S.jc[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // Two n-tiles' loads in flight before their zeroing stores and epilogues: one at a time, each load waits behind the
  // previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load.
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
    UNROLL for (int k = 0; k < 2; ++k) if (nt0 + k < ntt) v[k] =
        __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
    UNROLL for (int k = 0; k < 2; ++k) if (nt0 + k < ntt) {
      *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
      epilogue_tile<kPhaseB>(p, S, j, r16, nt0 + k, d4);
    }
  }
  if (wt == 0) *fc = 0;
  if constexpr (!kPhaseB) {
    wg_bar(wg);
    if (wt == 0) {
      red_release_add(p.done_a + j * 16 + (ub >> 1), 1);
    }
  }
}

// One segment (stages [s0, s1) of unit u) on kNTiles n-tiles: accumulate, then finish (whole unit) or hand off (split).
template <bool kPhaseB, int kNTiles>
SGL_DEVICE void
run_segment(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq, Pending& pd) {
  constexpr int kSteps = kNTiles <= kMaxNTilesLongGroups ? 4 : kStepsPerGroup;
  constexpr int kGroups = 16 / kSteps;
  constexpr int kFlushAt = (kFlushGroup + 1) * kStepsPerGroup / kSteps - 1;
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = warp_index(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int kUnitLog = kPhaseB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the multiplies stay IMADs (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + kWeightSlots * kStageBytes);
  float d[kMaxNTiles][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  uint32_t af[2][kSteps][4];
  int prev = -1;  // x slot the last committed group may still read
  // Slot-0 descriptor, once per segment: a stage adds its slot's offset (the address field cannot carry: shared
  // addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (about 8 uniform ops per stage).
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  // Where this thread's words sit in a weight slot: tile, 16-row block and half of the unit by warpgroup and warp;
  // phase A's unit is 128 gate rows and the same 128 up rows, with warps 2, 3 on the up half.
  const int m_tile = kPhaseB ? wg : wg >> 1;
  const int m_block = kPhaseB ? wp : (wg & 1) * 2 + (wp & 1);
  const int m_half = kPhaseB ? 0 : wp >> 1;
  // Lane group g holds row block g & 3 of row group m_block * 2 + (g >> 2), rows n and n + 8; m_block picks the warp's
  // 32 words of the tile. The epilogues compute the same row.
  const uint32_t m_byte = U32(g & 1);
  const int m_code = m_half * 1024 + m_tile * 512 + (m_block * 32 + (g >> 2) * 16 + (lane & 3) * 4 + (g & 3)) * 4;
  const int m_scale = kStageCodes + m_half * 128 + m_tile * 64 + (m_block * 2 + (g >> 2)) * 8 + ((g & 3) >> 1) * 4;
  const uint32_t m_sel = 0x4040u | m_byte | ((m_byte + 2u) << 8);
  auto stage = [&](auto first) {
    constexpr bool kFirst = decltype(first)::value;
    const int ws = seq % kWeightSlots, xs = seq % kXSlots;
    mbar_wait(S.bars + kBarWFull + ws, U32(seq / kWeightSlots) & 1u);
    const unsigned char* pc = ring + ws * kStageBytes;
    mbar_wait(S.bars + kBarXFull + xs, U32(seq / kXSlots) & 1u);
    const uint64_t xd = xd0 + U64(U32(xs * (kXSlotBytes >> 4)));
    UNROLL for (int lg = 0; lg < 4; ++lg) {
      UNROLL for (int h = 0; h < 4 / kSteps; ++h) {
        const int ci = lg * (4 / kSteps) + h;  // commit group index in the stage
        UNROLL for (int jj = 0; jj < kSteps; ++jj) {
          const int js = h * kSteps + jj;  // k16 step within the 4-step load group
          const int step = lg * 4 + js;
          const uint32_t q = *reinterpret_cast<const uint32_t*>(pc + step * 2048 + m_code);
          const uint32_t sw = *reinterpret_cast<const uint32_t*>(pc + step * 256 + m_scale);
          // The scales of rows h = 0, 1 side by side in one bf16x2, value * 2^64: exact for the bytes of positive
          // normal E4M3 scales. A subnormal scale, which stock's BF16 product flushes, stays its small true value.
          const uint32_t scale_bf16x2 = __byte_perm(sw, 0u, m_sel) * k16c + kScaleByteToBf16;
          uint32_t r0, r1, r2, r3;
          decode_scattered_word(q, r0, r1, r2, r3);
          af[ci & 1][jj][0] = bmul2l(r0, scale_bf16x2);
          af[ci & 1][jj][1] = bmul2h(r1, scale_bf16x2);
          af[ci & 1][jj][2] = bmul2l(r2, scale_bf16x2);
          af[ci & 1][jj][3] = bmul2h(r3, scale_bf16x2);
        }
        // Every code and scale of this stage is in registers: slot free.
        if (ci == kGroups - 1 && lane == 0) mbar_arrive1(S.bars + kBarWEmpty + ws);
        wg_fence();
        UNROLL for (int jj = 0; jj < kSteps; ++jj) {
          if (kFirst && ci == 0 && jj == 0) {
            WgMma<kNTiles>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          } else {
            WgMma<kNTiles>::mma(
                d,
                af[ci & 1][jj][0],
                af[ci & 1][jj][1],
                af[ci & 1][jj][2],
                af[ci & 1][jj][3],
                xd + U64((lg * 4 + h * kSteps + jj) * 16));
          }
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0 && prev >= 0) {  // The previous stage's last group just retired: its x slot is free.
          if (lane == 0) mbar_arrive1(S.bars + kBarXEmpty + prev);
          prev = -1;
        }
        // The previous segment's deferred work, behind this group of the first stage, so that this warpgroup's own
        // adds and epilogue stores drain a little longer before the count and release atomics.
        if (kFirst && ci == kFlushAt && pd.kind) flush_pending<kPhaseB>(p, S, pd);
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
  if (lane == 0) mbar_arrive1(S.bars + kBarXEmpty + prev);
  if (slot >= 0) {  // A share of a unit split between CTAs: add it now, count it later (deferred).
    // Float atomics: the shares land in arrival order, so the unit's sum can vary in its last bits.
    float* fb = fixups(p, kPhaseB) + SZ(slot * 4 + wg) * kFixupFloats + wt * 4;
    UNROLL for (int nt = 0; nt < kNTiles; ++nt) {
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512),
                   "f"(d[nt][0]),
                   "f"(d[nt][1]),
                   "f"(d[nt][2]),
                   "f"(d[nt][3])
                   : "memory");
    }
    // Kind 3: this share finishes the unit in phase B, the one holding stage 0.
    pd = Pending{(kPhaseB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> kUnitLog, r16 = (u & ((1 << kUnitLog) - 1)) * 16 + wg * 4 + wp;
  UNROLL for (int nt = 0; nt < kNTiles; ++nt) epilogue_tile<kPhaseB>(p, S, j, r16, nt, d[nt]);
  if constexpr (!kPhaseB) pd = Pending{1, u, -1, 0};  // the done_a release waits until the stores are done: deferred
}

// Cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase. All 32-bit
// (tot * c < 2^32): no 64-bit divide subroutine calls, which run from a cold instruction cache at every launch start.
SGL_DEVICE void cost_prefix(Smem& S, int nj, uint64_t cost_a, uint64_t cost_b) {
  uint32_t acc = 0, accb = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = I32(acc);
    S.wcpb[j] = I32(accb);
    acc += U32(stage_cost(cost_a, S.jc[j])) << 9;
    accb += U32(stage_cost(cost_b, S.jc[j])) << 8;
  }
  S.wcp[nj] = I32(acc);
  S.wcpb[nj] = I32(accb);
  S.wtot = acc;
  S.wtotb = accb;
}

// The stage whose cost interval holds cost position x.
SGL_DEVICE int stage_at(const Smem& S, int nj, int pb, uint32_t x, uint64_t costs) {
  const int* pre = pb ? S.wcpb : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (U32(pre[mid]) <= x) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const uint32_t cs = U32(stage_cost(costs, S.jc[lo]));
  return (lo << (9 - pb)) + I32((x - U32(pre[lo])) / cs);
}

SGL_DEVICE void stage_range(const Smem& S, int nj, int pb, int c, int grid, uint64_t costs, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotb : S.wtot;
  g0 = stage_at(S, nj, pb, tot * U32(c) / U32(grid), costs);
  g1 = c == grid - 1 ? (nj << (9 - pb)) : stage_at(S, nj, pb, tot * U32(c + 1) / U32(grid), costs);
}

// This CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same.
__device__ __noinline__ void compute_stage_ranges_impl(Smem& S, uint64_t cost_a, uint64_t cost_b) {
  const int nj = S.nj_fat + S.nj_skinny;
  if (nj == 0) {  // This rank owns no route: at small T that is common.
    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;
    return;
  }
  cost_prefix(S, nj, cost_a, cost_b);
  stage_range(S, nj, 0, blockIdx.x, gridDim.x, cost_a, S.wgr[0], S.wgr[1]);
  stage_range(S, nj, 1, blockIdx.x, gridDim.x, cost_b, S.wgr[2], S.wgr[3]);
}
SGL_DEVICE void compute_stage_ranges(const Params& p, Smem& S) {
  compute_stage_ranges_impl(S, p.stage_cost_a, p.stage_cost_b);
}

// The CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage).
SGL_DEVICE int cta_of_stage(const Smem& S, int pb, int s, int grid, uint64_t costs) {
  const uint32_t tot = pb ? S.wtotb : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe =
      U32((pb ? S.wcpb : S.wcp)[j]) + U32((s & ((1 << (9 - pb)) - 1)) + 1) * U32(stage_cost(costs, S.jc[j]));
  // Largest c with floor(tot * c / grid) < xe.
  int c = I32(((xe - 1) * static_cast<unsigned long long>(grid)) / tot);
  if (c > grid - 1) c = grid - 1;
  while (c + 1 < grid && tot * U32(c + 1) / U32(grid) < xe)
    ++c;
  while (c > 0 && tot * U32(c) / U32(grid) >= xe)
    --c;
  return c;
}

template <bool kPhaseB>
SGL_DEVICE void run_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // Forced inline: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma (C7510).
  constexpr int kUnitLog = kPhaseB ? 4 : 5;
  constexpr int kPb = kPhaseB ? 1 : 0;
  Pending pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = first_stage(kPb, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * kPb], a1 = S.wgr[2 * kPb + 1], sp = first_stage(kPb, a0, a1);
      if (ge == a1 && sp > a0) {
        gs = a0;
        ge = sp;
      } else {
        break;
      }
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // A unit split between CTAs: its fixup slot is the CTA holding its first stage.
    const int slot =
        (s1 - s0 == 16)
            ? -1
            : (s0 == 0 ? I32(blockIdx.x)
                       : cta_of_stage(S, kPb, u << 4, gridDim.x, kPhaseB ? p.stage_cost_b : p.stage_cost_a));
    const int ntt = (S.jc[u >> kUnitLog] + 7) >> 3;
    switch (ntt) {
#define SEG(n)                                                   \
  run_segment<kPhaseB, n>(p, S, ring, u, s0, s1, slot, seq, pd); \
  break;
      case 1:
        SEG(1)
      case 2:
        SEG(2)
      case 3:
        SEG(3)
      case 4:
        SEG(4)
      case 5:
        SEG(5)
      case 6:
        SEG(6)
      case 7:
        SEG(7)
      default:
        SEG(8)
#undef SEG
    }
    gs += s1 - s0;
  }
  flush_pending<kPhaseB>(p, S, pd);
}

__global__ void __launch_bounds__(kThreads, 1) expert_stream_kernel(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
  if (tid >= kConsumerThreads) {
    if (tid < kConsumerThreads + 32) {
      weights_producer(p, S, ring);
    } else {
      x_producer(p, S, ring);
    }
    return;
  }
  // Pull every token row of x into L2 now (one 128 B line per thread-iteration).
  for (int li = blockIdx.x * kConsumerThreads + tid; li < p.num_tokens * (kHidden * 2 / 128);
       li += gridDim.x * kConsumerThreads) {
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + SZ(li) * 128));
  }
  if (tid == 0) {
    // Weight slots full (TMA tx), empty (one arrival per consumer warp); x slots full (TMA tx), empty (the same).
    for (int k = 0; k < kBarXEmpty + kXSlots; ++k) {
      mbar_init(S.bars + k, k < kBarWEmpty ? 1 : k < kBarXFull ? kWarps : k < kBarXEmpty ? 1 : kWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // The generation can only change at this launch's grid barrier, which every CTA reaches after this point.
    S.gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
  }
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(kConsumerThreads + 32) : "memory");  // the x producer computes the ranges
  // The other barrier counter is the next launch's: zero it now.
  if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  if (tid < 32) {  // Padded-row base of every job in x_a / x_b (warp scan).
    const int nj = S.nj_fat + S.nj_skinny;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jc[j] + 7) >> 3) << 3) : 0;
      int incl = v;
      UNROLL for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, d);
        if (tid >= d) incl += t;
      }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  cta_sync();
  // Phase A's x into x_a (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages.
  gather_x(p, S);
  join_producers();
  {
    int seq = 0;
    run_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    run_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  // Grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again.
  cta_sync();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == I32(gridDim.x) - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < I32(gridDim.x))
      __nanosleep(64);
  }
  cta_sync();
  // Phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share).
  {
    const int grid = gridDim.x, i0 = blockIdx.x * kConsumerThreads + tid;
    for (int i = i0; i < kMaxJobs; i += grid * kConsumerThreads)
      p.x_ready[i] = 0;
    for (int i = i0; i < kMaxJobs * 16; i += grid * kConsumerThreads)
      p.done_a[i] = 0;
  }
  // Final pass: out[t] = sum_s w * rsqrt(ss / H + eps) * ybuf[pos]. An item is one token's whole row (thread = 8
  // columns): pass 1 sums each local route's y^2 over the row (warp shuffles, then the 16 warps' partials through smem:
  // the ring is free now), pass 2 re-reads the rows (L2 hits).
  {
    float* red = reinterpret_cast<float*>(ring);
    const int lane = tid & 31, warp = warp_index(tid);
    for (int tk = blockIdx.x; tk < p.num_tokens; tk += gridDim.x) {
      int qv[8];
      UNROLL for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
      UNROLL for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + SZ(qv[sl]) * kHidden) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
      UNROLL for (int sl = 0; sl < 8; ++sl) if (qv[sl] >= 0) {  // uniform over the CTA (one token)
        UNROLL for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
      }
      if (lane == 0) {
        UNROLL for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      cta_sync();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < kWarps; ++w)
          tsum += red[w * 8 + tid];
        red[kWarps * 8 + tid] = tsum;
      }
      cta_sync();
      float acc[8];
      UNROLL for (int i = 0; i < 8; ++i) acc[i] = 0.f;
      UNROLL for (int sl = 0; sl < 8; ++sl) if (qv[sl] >= 0) {
        const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[kWarps * 8 + sl] * (1.f / kHidden) + p.eps);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + SZ(qv[sl]) * kHidden) + tid * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        acc[0] += r * a.x;
        acc[1] += r * a.y;
        acc[2] += r * a.z;
        acc[3] += r * a.w;
        acc[4] += r * b.x;
        acc[5] += r * b.y;
        acc[6] += r * b.z;
        acc[7] += r * b.w;
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
      UNROLL for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + SZ(tk) * kHidden + tid * 8) = o;
      cta_sync();  // red is reused by the next token
    }
  }
}

}  // namespace device::expert_stream

namespace host::expert_stream {

using namespace device::expert_stream;

// A failed CUDA call also leaves its error as this thread's last error, which the next launch anywhere (PyTorch's
// included) reports as its own: clear it before throwing, so a caller that catches the failure (the startup check,
// which then keeps Marlin) can go on. Only a non-sticky error can be cleared: a sticky one (an illegal address, say)
// leaves the context unusable, and the process fails whatever the caller does.
inline void check_cuda(cudaError_t error, DebugInfo location = {}) {
  if (error != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    RuntimeDeviceCheck(error, location);
  }
}

// 8-byte elements, so that a box row can reach 2048 B: tensor-map boxes cap at 256 elements per dimension. No swizzle:
// the consumers address single words.
inline CUtensorMap encode_box(
    const void* base,
    std::initializer_list<uint64_t> dims,
    std::initializer_list<uint64_t> strides,
    std::initializer_list<uint32_t> box) {
  CUtensorMap map;
  uint32_t elem_stride[5] = {1, 1, 1, 1, 1};
  const CUresult status = cuTensorMapEncodeTiled(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_UINT64,
      static_cast<cuuint32_t>(dims.size()),
      const_cast<void*>(base),
      dims.begin(),
      strides.begin(),
      box.begin(),
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) static_cast<void>(cudaGetLastError());  // see check_cuda
  CHECK_HOST(status == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed: " << I32(status);
  return map;
}

// Dynamic shared memory of one CTA: the routing state, then the weight and x rings.
constexpr std::size_t smem_bytes() {
  return ((sizeof(Smem) + 127) / 128) * 128 + SZ(kWeightSlots) * kStageBytes + SZ(kXSlots) * kXSlotBytes;
}

// CTAs of expert_stream_kernel that a cooperative launch can hold at once on this device; 0 if it cannot launch
// cooperatively. The launcher needs one per SM.
inline int cooperative_capacity(int device_id) {
  int supported = 0, sms = 0, per_sm = 0;
  check_cuda(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device_id));
  if (!supported) return 0;
  check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id));
  check_cuda(
      cudaFuncSetAttribute(expert_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, I32(smem_bytes())));
  check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, expert_stream_kernel, kThreads, smem_bytes()));
  return per_sm * sms;
}

}  // namespace host::expert_stream

/**
 * \brief Run one layer's routed experts: out[t] = sum over local routes of w * rms_norm(weight * expert(x[t])).
 *
 * \param x             [T, 4096] bf16, the pre-expert-norm output, T <= kMaxTokens
 * \param topk_ids      [T, 8] int32 global expert ids, 16 B aligned
 * \param topk_weights  [T, 8] fp32 routing weights
 * \param out           [T, 4096] bf16; tokens without a local route get zeros
 * \param bank_a        [E, 256, 16384] int32 gate/up codes of the Marlin bank
 * \param scales_a      [E, 256, 8192] scale bytes
 * \param gs_a          [E] fp32 gate/up global scale * 2^62
 * \param bank_b        [E, 256, 8192] int32 down codes of the Marlin bank
 * \param scales_b      [E, 256, 4096] scale bytes
 * \param gs_b          [E] fp32 down global scale * 2^62
 * \param norm_weight   [4096] bf16 effective post-expert norm weight (weight-first form)
 * \param counters      int32 workspace, zero before the first launch
 * \param ybuf          fp32 workspace, zero before the first launch
 * \param xbuf          bf16 workspace
 * \param local_start   first global expert id of this rank
 * \param eps           post-expert norm eps
 * \param stage_cost_a  phase A cost per stage by n-tiles (1..8), one byte each from the lowest
 * \param stage_cost_b  the same for phase B
 */
using TV = tvm::ffi::TensorView;

void muse_spark_expert_stream(
    TV x,
    TV topk_ids,
    TV topk_weights,
    TV out,
    TV bank_a,
    TV scales_a,
    TV gs_a,
    TV bank_b,
    TV scales_b,
    TV gs_b,
    TV norm_weight,
    TV counters,
    TV ybuf,
    TV xbuf,
    int64_t local_start,
    double eps,
    int64_t stage_cost_a,
    int64_t stage_cost_b) {
  using namespace host;
  using namespace device::expert_stream;
  using namespace host::expert_stream;

  auto T = SymbolicSize{"num_tokens"};
  auto E = SymbolicSize{"num_local_experts"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x).verify(out);
  TensorMatcher({T, int64_t{8}}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(topk_ids);
  TensorMatcher({T, int64_t{8}}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(gs_a).verify(gs_b);
  TensorMatcher({int64_t{kHidden}}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);
  const int64_t num_tokens = T.unwrap();
  const int64_t num_local = E.unwrap();
  CHECK_HOST(num_tokens >= 1 && num_tokens <= kMaxTokens) << "unsupported token count " << num_tokens;
  CHECK_HOST(num_local >= 1 && num_local <= 32) << "unsupported expert bank " << num_local;
  CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) << "x must be 16 B aligned";
  CHECK_HOST(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) << "out must be 16 B aligned";
  CHECK_HOST(counters.size(0) >= 8 + kMaxJobs) << "counters workspace too small";
  CHECK_HOST(SZ(ybuf.size(0)) >= SZ(kMaxRoutes) * kHidden + kFixupArea) << "ybuf workspace too small";
  CHECK_HOST(SZ(xbuf.size(0)) >= SZ(2) * kXRows * kHidden) << "xbuf workspace too small";
  const DLDevice device = device_.unwrap();
  const int grid = runtime::get_sm_count(device.device_id);
  CHECK_HOST(grid < kFixupSlots) << "more SMs than fixup slots: " << grid;

  Params p{};
  // The driver-API encoder below needs this thread's context current, which a runtime call guarantees.
  int current_device;
  check_cuda(cudaGetDevice(&current_device));
  TensorMatcher({E, int64_t{256}, int64_t{16384}}).with_device(device_).verify(bank_a);
  TensorMatcher({E, int64_t{256}, int64_t{8192}}).with_device(device_).verify(bank_b);
  TensorMatcher({E, int64_t{256}, int64_t{8192}}).with_device(device_).verify(scales_a);
  TensorMatcher({E, int64_t{256}, int64_t{4096}}).with_device(device_).verify(scales_b);
  // Phase A boxes: [expert][k16 row][gate, up][128 rows]; phase B: [expert][k16 row][256 rows].
  constexpr uint64_t kRowA = 65536, kRowB = 32768, kScaleA = 8192, kScaleB = 4096;
  const uint64_t e = U64(E.unwrap());
  p.map_codes_a =
      encode_box(bank_a.data_ptr(), {kRowA / 16, 2, 256, e}, {kRowA / 2, kRowA, kRowA * 256}, {128, 2, 16, 1});
  p.map_scales_a =
      encode_box(scales_a.data_ptr(), {kScaleA / 16, 2, 256, e}, {kScaleA / 2, kScaleA, kScaleA * 256}, {16, 2, 16, 1});
  p.map_codes_b = encode_box(bank_b.data_ptr(), {kRowB / 8, 256, e}, {kRowB, kRowB * 256}, {256, 16, 1});
  p.map_scales_b = encode_box(scales_b.data_ptr(), {kScaleB / 8, 256, e}, {kScaleB, kScaleB * 256}, {32, 16, 1});
  auto* ctr = static_cast<int*>(counters.data_ptr());
  auto* y = static_cast<float*>(ybuf.data_ptr());
  auto* xb = static_cast<__nv_bfloat16*>(xbuf.data_ptr());
  p.gs_a = static_cast<const float*>(gs_a.data_ptr());
  p.gs_b = static_cast<const float*>(gs_b.data_ptr());
  p.norm_weight = static_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
  p.x_a = xb;
  p.x_b = xb + SZ(kXRows) * kHidden;
  p.x_ready = ctr + 8;
  p.done_a = reinterpret_cast<int*>(y + SZ(kMaxRoutes) * kHidden + SZ(2) * kFixupSlots * 4 * kFixupFloats) +
             2 * kFixupSlots * 4;
  p.zero = 0;
  p.stage_cost_a = U64(stage_cost_a);
  p.stage_cost_b = U64(stage_cost_b);
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
  p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
  p.num_tokens = I32(num_tokens);
  p.local_start = I32(local_start);
  p.num_local = I32(num_local);
  p.eps = static_cast<float>(eps);
  p.ctr = ctr;
  p.ybuf = y;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());

  constexpr std::size_t kSmem = smem_bytes();
  check_cuda(cudaFuncSetAttribute(expert_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, I32(kSmem)));
  // Cooperative (see Residency above): every CTA resident at once, or a launch error.
  cudaLaunchAttribute cooperative{};
  cooperative.id = cudaLaunchAttributeCooperative;
  cooperative.val.cooperative = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned int>(grid));
  config.blockDim = dim3(static_cast<unsigned int>(kThreads));
  config.dynamicSmemBytes = kSmem;
  config.stream = LaunchKernel::resolve_device(device);
  config.attrs = &cooperative;
  config.numAttrs = 1;
  check_cuda(cudaLaunchKernelEx(&config, expert_stream_kernel, p));
}

/**
 * \brief CTAs of the kernel that a cooperative launch can hold at once on the current device; 0 if the device
 * cannot launch it cooperatively. muse_spark_expert_stream launches one per SM.
 */
int64_t muse_spark_expert_stream_capacity() {
  int device_id = 0;
  host::expert_stream::check_cuda(cudaGetDevice(&device_id));
  return host::expert_stream::cooperative_capacity(device_id);
}

}  // namespace sglang

#undef UNROLL
#undef I32
#undef U64
#undef U32
#undef SZ
