#pragma once

#include <sgl_kernel/runtime.cuh>

#include "routed_fp4_common.cuh"

namespace sglang {

namespace device::marlin_wgmma {

using namespace marlin_routed;

constexpr int kUnitTiles = 4, kConsumerWarps = kUnitTiles * 4, kProducerThreads = 128;
constexpr int kNumThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kLaunchRegs = (65536 / kNumThreads) / 8 * 8;
// setmaxnreg.inc draws only on what .dec freed: a split over the launch allocation hangs the consumers.
constexpr int kConsumerRegs = 112, kProducerRegs = 32;
static_assert(kConsumerWarps * 32 * kConsumerRegs + kProducerThreads * kProducerRegs <= kNumThreads * kLaunchRegs);
constexpr int kMaxRoutes = 128;
constexpr int kStageKSteps = 8, kBSubTiles = kStageKSteps / 4, kStages = 3;
constexpr int kJobWidths[] = {8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128}, kNumJobWidths = 12;
constexpr int job_width(int i) {
  return kJobWidths[i];
}
constexpr int kMaxScatterRanks = 8;

constexpr int kBSubTileBytes = kMaxRoutes * 128, kStageBBytes = kBSubTiles * kBSubTileBytes;
constexpr int kStageWBytes = kUnitTiles * kStageKSteps * kTileBytes;
constexpr int kStageSBytes = kUnitTiles * kStageKSteps * kScaleBytes;
constexpr int kPairMaxN = 64, kPairBSub = kPairMaxN * 128, kPairW1 = kBSubTiles * kPairBSub;
constexpr int kStageBytes = kStageBBytes + kStageWBytes + 2 * kStageSBytes;
constexpr int kPairS1 = kStageBBytes + kStageWBytes + kStageSBytes;
constexpr int64_t kPairMaxSlots = 18432;
constexpr int kExchangeBytes = kUnitTiles * kTileRows * kMaxRoutes * 2;
constexpr int kSmemBytes = 1024 + kStages * kStageBytes + kExchangeBytes + 2 * kStages * 8 + 4 * (kStages + 2);
constexpr uint32_t kNoItem = ~0u;

static_assert(kStageBytes % 1024 == 0);
static_assert(kStageWBytes % (16 * kProducerThreads) == 0);
static_assert(kStageSBytes / 16 <= kProducerThreads);
static_assert(kProducerThreads == 16 * 8);
static_assert(kSmemBytes <= 227 * 1024);
static_assert(job_width(kNumJobWidths - 1) == kMaxRoutes);
static_assert([] {
  for (int i = 0; i < kNumJobWidths; ++i)
    if (job_width(i) % 8 != 0 || (i > 0 && job_width(i) <= job_width(i - 1))) return false;
  return true;
}());

struct GemmParams {
  const uint32_t* __restrict__ weight;
  const uint8_t* __restrict__ scale;
  const bf16_t* __restrict__ global_scale;
  const bf16_t* __restrict__ input;
  bf16_t* __restrict__ output;
  const int* __restrict__ route_slots;
  const Job* __restrict__ jobs;
  const int* __restrict__ num_jobs;
  uint32_t k_size, n_size, top_k, num_owned;
  const uint32_t* __restrict__ stage_weight;
  const uint8_t* __restrict__ stage_scale;
  const bf16_t* __restrict__ stage_global_scale;
  uint32_t scatter_slots;
  bf16_t* scatter_out[kMaxScatterRanks];
  int* __restrict__ next_item;
  bool lent_wait;  // the PDL primary copies the stages: only lent items and the end wait
};

template <int kU>
SGL_DEVICE uint64_t b_step_descriptor(uint64_t desc, int s) {
  return desc + (s / 4) * ((kU == 2 ? kPairBSub : kBSubTileBytes) >> 4) + 2 * (s % 4);
}

SGL_DEVICE uint32_t pack_bf16x2(bf16_t lo, bf16_t hi) {
  const bf16x2_t v = __halves2bfloat162(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Pins the accumulators in registers across the async wgmmas (CUTLASS's warpgroup_fence_operand idiom).
template <int kAcc>
SGL_DEVICE void fence_operands(float (&acc)[kAcc]) {
#pragma unroll
  for (int i = 0; i < kAcc; ++i)
    asm volatile("" : "+f"(acc[i])::"memory");
}

// The same for an A fragment: pinned from before its wgmma.fence to the wait that retires its wgmma.
SGL_DEVICE void fence_fragment(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    asm volatile("" : "+r"(a[i])::"memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kPending) : "memory");
}

template <int kN>
SGL_DEVICE void wgmma_rs(float (&d)[kN / 2], const uint32_t (&a)[4], uint64_t desc, int accumulate);

#define SGL_WGMMA_ACC4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define SGL_WGMMA_ACC8(i) SGL_WGMMA_ACC4(i), SGL_WGMMA_ACC4(i + 4)
#define SGL_WGMMA_R4 "%0, %1, %2, %3"
#define SGL_WGMMA_R8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define SGL_WGMMA_R12 SGL_WGMMA_R8 ", %8, %9, %10, %11"
#define SGL_WGMMA_R16 SGL_WGMMA_R8 ", %8, %9, %10, %11, %12, %13, %14, %15"
#define SGL_WGMMA_R20 SGL_WGMMA_R16 ", %16, %17, %18, %19"
#define SGL_WGMMA_R24 SGL_WGMMA_R16 ", %16, %17, %18, %19, %20, %21, %22, %23"
#define SGL_WGMMA_R28 SGL_WGMMA_R24 ", %24, %25, %26, %27"
#define SGL_WGMMA_R32 SGL_WGMMA_R24 ", %24, %25, %26, %27, %28, %29, %30, %31"
#define SGL_WGMMA_R40 SGL_WGMMA_R32 ", %32, %33, %34, %35, %36, %37, %38, %39"
#define SGL_WGMMA_R48 SGL_WGMMA_R40 ", %40, %41, %42, %43, %44, %45, %46, %47"
#define SGL_WGMMA_R56 SGL_WGMMA_R48 ", %48, %49, %50, %51, %52, %53, %54, %55"
#define SGL_WGMMA_R64 SGL_WGMMA_R56 ", %56, %57, %58, %59, %60, %61, %62, %63"
#define SGL_WGMMA_D4 SGL_WGMMA_ACC4(0)
#define SGL_WGMMA_D8 SGL_WGMMA_ACC8(0)
#define SGL_WGMMA_D12 SGL_WGMMA_D8, SGL_WGMMA_ACC4(8)
#define SGL_WGMMA_D16 SGL_WGMMA_D8, SGL_WGMMA_ACC8(8)
#define SGL_WGMMA_D20 SGL_WGMMA_D16, SGL_WGMMA_ACC4(16)
#define SGL_WGMMA_D24 SGL_WGMMA_D16, SGL_WGMMA_ACC8(16)
#define SGL_WGMMA_D28 SGL_WGMMA_D24, SGL_WGMMA_ACC4(24)
#define SGL_WGMMA_D32 SGL_WGMMA_D24, SGL_WGMMA_ACC8(24)
#define SGL_WGMMA_D40 SGL_WGMMA_D32, SGL_WGMMA_ACC8(32)
#define SGL_WGMMA_D48 SGL_WGMMA_D40, SGL_WGMMA_ACC8(40)
#define SGL_WGMMA_D56 SGL_WGMMA_D48, SGL_WGMMA_ACC8(48)
#define SGL_WGMMA_D64 SGL_WGMMA_D56, SGL_WGMMA_ACC8(56)
#define SGL_WGMMA_RS(N, K, A1, A2, A3, P, D)                                                          \
  template <>                                                                                         \
  SGL_DEVICE void wgmma_rs<N>(float (&d)[K], const uint32_t (&a)[4], uint64_t desc, int accumulate) { \
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #P                                              \
                 ", 0;\n"                                                                             \
                 "wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" SGL_WGMMA_R##K          \
                 "}, "                                                                                \
                 "{%" #K ", %" #A1 ", %" #A2 ", %" #A3 "}, %" #D ", p, 1, 1, 0;\n}\n"                 \
                 : SGL_WGMMA_D##K                                                                     \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(accumulate), "l"(desc));           \
  }
SGL_WGMMA_RS(32, 16, 17, 18, 19, 20, 21)
SGL_WGMMA_RS(64, 32, 33, 34, 35, 36, 37)
SGL_WGMMA_RS(96, 48, 49, 50, 51, 52, 53)
SGL_WGMMA_RS(128, 64, 65, 66, 67, 68, 69)
SGL_WGMMA_RS(8, 4, 5, 6, 7, 8, 9)
SGL_WGMMA_RS(16, 8, 9, 10, 11, 12, 13)
SGL_WGMMA_RS(48, 24, 25, 26, 27, 28, 29)
SGL_WGMMA_RS(80, 40, 41, 42, 43, 44, 45)
SGL_WGMMA_RS(112, 56, 57, 58, 59, 60, 61)
SGL_WGMMA_RS(24, 12, 13, 14, 15, 16, 17)
SGL_WGMMA_RS(40, 20, 21, 22, 23, 24, 25)
SGL_WGMMA_RS(56, 28, 29, 30, 31, 32, 33)

template <int kI = 0>
SGL_DEVICE int job_n(int count) {
  constexpr int kWidth = job_width(kI);
  if constexpr (kI + 1 == kNumJobWidths) {
    return kWidth;
  } else {
    return count <= kWidth ? kWidth : job_n<kI + 1>(count);
  }
}

template <bool kGemm1>
constexpr int kOutCols = (kGemm1 ? kUnitTiles / 2 : kUnitTiles) * kTileRows;
template <bool kGemm1>
constexpr int kGroupThreads = kGemm1 ? 2 * 128 : 128;
template <bool kGemm1>
constexpr int kRowStride = kGroupThreads<kGemm1> / 8;
template <bool kGemm1>
constexpr int kPasses = kMaxRoutes / kRowStride<kGemm1>;

template <bool kGemm1>
SGL_DEVICE int epilogue_group() {
  const int wg = threadIdx.x / 128;
  return kGemm1 ? (wg & 1) : wg;
}
template <bool kGemm1>
SGL_DEVICE int epilogue_gtid() {
  return (kGemm1 ? (threadIdx.x / 256) * 128 : 0) + int(threadIdx.x % 128);
}
template <bool kGemm1>
SGL_DEVICE void group_barrier(int group) {
  asm volatile("bar.sync %0, %1;" ::"r"(3 + group), "n"(kGroupThreads<kGemm1>) : "memory");
}
template <bool kGemm1>
SGL_DEVICE int tile_chunk(int tile, int t, int c) {
  const int swizzled = (c ^ (t & 7)) << 3;
  if constexpr (kGemm1) {
    return (tile * kMaxRoutes + t) * kTileRows + swizzled;
  } else {
    return t * kOutCols<false> + tile * kTileRows + swizzled;
  }
}

template <bool kGemm1>
SGL_DEVICE void store_unit(
    const GemmParams& p,
    const uint8_t* exchange,
    const Job& job,
    uint32_t block,
    uint32_t stages_per_unit,
    bf16_t gscale,
    const int (&out_slot)[kGemm1 ? 1 : kPasses<false>]) {
  const int group = epilogue_group<kGemm1>(), gtid = epilogue_gtid<kGemm1>(), chunk = gtid % 8;
  const bf16_t* tiles = reinterpret_cast<const bf16_t*>(exchange);
  const int col = int(block) * kOutCols<kGemm1> + group * kTileRows + chunk * 8;
  if constexpr (kGemm1) {
    auto finish = [gscale](bf16_t g_acc, bf16_t u_acc) {
      const bf16_t g = __hmul(g_acc, gscale), u = __hmul(u_acc, gscale);
      return __float2bfloat16_rn(silu_mul(__bfloat162float(g), __bfloat162float(u)));
    };
#pragma unroll 1
    for (int token = gtid / 8; token < job.count; token += kRowStride<true>) {
      const uint4 gv = *reinterpret_cast<const uint4*>(tiles + tile_chunk<true>(2 * group, token, chunk));
      const uint4 uv = *reinterpret_cast<const uint4*>(tiles + tile_chunk<true>(2 * group + 1, token, chunk));
      const bf16_t* g8 = reinterpret_cast<const bf16_t*>(&gv);
      const bf16_t* u8 = reinterpret_cast<const bf16_t*>(&uv);
      uint4 v;
      uint32_t* v4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        v4[e] = pack_bf16x2(finish(g8[2 * e], u8[2 * e]), finish(g8[2 * e + 1], u8[2 * e + 1]));
      *reinterpret_cast<uint4*>(p.output + size_t(job.begin + token) * (p.n_size / 2) + col) = v;
    }
  } else {
#pragma unroll
    for (int k = 0; k < kPasses<false>; ++k) {
      const int token = gtid / 8 + k * kRowStride<false>;
      if (token < job.count) {
        const uint4 v = *reinterpret_cast<const uint4*>(tiles + tile_chunk<false>(group, token, chunk));
        bf16_t* dst;
        if (p.scatter_slots != 0) {
          const uint32_t s = uint32_t(out_slot[k]), owner = s / p.scatter_slots;
          dst = p.scatter_out[owner] + size_t(s - owner * p.scatter_slots) * p.n_size;
        } else {
          dst = p.output + size_t(out_slot[k]) * p.n_size;
        }
        *reinterpret_cast<uint4*>(dst + col) = v;
      }
    }
  }
  // The next unit writes the exchange after its mainloop, which past kStages stages waits on every warp's release.
  if (stages_per_unit <= kStages) group_barrier<kGemm1>(group);
}

#define WGMMA_PARAMS                                                                                              \
  const GemmParams &p, uint8_t *ring, uint8_t *exchange, uint64_t *full_bar, uint64_t *empty_bar, const Job &job, \
      uint32_t block, uint32_t stages_per_unit, uint32_t &stage, uint32_t &phase, bf16_t gscale,                  \
      int (&out_slot)[kGemm1 ? 1 : kPasses<false>]
template <bool kGemm1, int kN, int kU>
SGL_DEVICE void consume_unit(WGMMA_PARAMS) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, wg = warp / 4, row_block = warp % 4;
  constexpr int kAcc = kN / 2;

  float acc[kU][kAcc];
#pragma unroll
  for (int u = 0; u < kU; ++u) {
#pragma unroll
    for (int i = 0; i < kAcc; ++i)
      acc[u][i] = 0.0f;
    fence_operands(acc[u]);
  }

  const uint32_t ring_u32 = __shfl_sync(~0u, smem_u32(ring), lane);
  constexpr uint32_t kChunkWordBytes = kUnitTiles * 4 * kTileBytes, kChunkScaleBytes = kUnitTiles * 4 * kScaleBytes;
  constexpr uint32_t kParityWordBytes = 2 * 32 * 16;
  const uint32_t word_off = __shfl_sync(
      ~0u, kStageBBytes + wg * 4 * kTileBytes + ((row_block / 2 * 32 + lane) * 2 + (row_block & 1)) * 8, lane);
  const uint32_t scale_off =
      __shfl_sync(~0u, kStageBBytes + kStageWBytes + wg * 4 * kScaleBytes + 8 * lane + 4 * (row_block / 2), lane);
  const uint32_t scale_shift = 8 * (row_block & 1);

  // Fragments drain before the next group rewrites them: rewriting one an in-flight wgmma reads serializes.
  // Narrow pairs are issue-bound: one wgmma.fence a group.
  constexpr int kSets = kU == 2 ? 2 : 4;
  constexpr bool kBatch = kU == 2 && kN <= 40;
  for (uint32_t st = 0; st < stages_per_unit; ++st) {
    mbar_wait(&full_bar[stage], phase);
    // B came by cp.async (generic proxy), wgmma reads it via the async proxy: an mbarrier wait is no fence.
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    const uint32_t stage_addr = ring_u32 + stage * kStageBytes;
    const uint64_t desc = (stage_addr & 0x3FFFFu) >> 4 | 1ull << 16 | uint64_t(1024 >> 4) << 32 | 1ull << 62;
#pragma unroll
    for (int c = 0; c < kStageKSteps / 4; ++c) {
      uint32_t word[kU][4];
      bf16x2_t sc[kU];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t wa = stage_addr + word_off + (u ? kPairW1 - kStageBBytes : 0u) + c * kChunkWordBytes;
        uint32_t q;
        asm volatile(
            "ld.shared.u32 %0, [%1];"
            : "=r"(q)
            : "r"(stage_addr + scale_off + (u ? kPairS1 - kStageBBytes - kStageWBytes : 0u) + c * kChunkScaleBytes)
            : "memory");
        const uint32_t t = (q >> scale_shift) & 0x00FF00FFu, r = (t << 4) + (t & 0x00800080u) * 0x70u;
        sc[u] = *reinterpret_cast<const bf16x2_t*>(&r);
#pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                       : "=r"(word[u][parity]), "=r"(word[u][parity + 2])
                       : "r"(wa + parity * kParityWordBytes)
                       : "memory");
        }
      }
#pragma unroll
      for (int g = 0; g < 4 / kSets; ++g) {
        uint32_t a[kSets][kU][4];
#pragma unroll
        for (int i = 0; i < kSets; ++i) {
          const int ks = 4 * c + kSets * g + i;
#pragma unroll
          for (int u = 0; u < kU; ++u) {
            make_a_fragment(word[u][kSets * g + i], sc[u], a[i][u]);
            // NVVM sinks register writes past a fence that names no registers: pin the fragment first.
            fence_fragment(a[i][u]);
            if (!kBatch) {
              wgmma_fence();
              wgmma_rs<kN>(acc[u], a[i][u], b_step_descriptor<kU>(desc, ks), st > 0 || ks > 0);
              wgmma_commit();
            }
          }
        }
        if (kBatch) {
          wgmma_fence();
#pragma unroll
          for (int i = 0; i < kSets * kU; ++i) {
            const int ks = 4 * c + kSets * g + i / kU;
            wgmma_rs<kN>(acc[i % kU], a[i / kU][i % kU], b_step_descriptor<kU>(desc, ks), st > 0 || ks > 0);
            wgmma_commit();
          }
        }
        wgmma_wait<0>();
#pragma unroll
        for (int i = 0; i < kSets; ++i)
#pragma unroll
          for (int u = 0; u < kU; ++u)
            fence_fragment(a[i][u]);
#pragma unroll
        for (int u = 0; u < kU; ++u)
          fence_operands(acc[u]);
      }
    }
    release_slot(&empty_bar[stage], lane);
    if (++stage == kStages) {
      stage = 0;
      phase ^= 1;
    }
  }

  const int group = epilogue_group<kGemm1>();
#pragma unroll
  for (int u = 0; u < kU; ++u) {
    if (u > 0) group_barrier<kGemm1>(group);
    if constexpr (!kGemm1) {
      const int gtid = epilogue_gtid<false>();
#pragma unroll
      for (int k = 0; k < kPasses<false>; ++k) {
        const int token = gtid / 8 + k * kRowStride<false>;
        out_slot[k] = token < job.count ? p.route_slots[job.begin + token] : 0;
      }
    }
    const int tile = kGemm1 ? 2 * group + (wg >> 1) : group;
    const uint32_t exchange_u32 = smem_u32(exchange);
    auto stm_addr = [&](int q0) {
      const int m = lane / 8;
      return exchange_u32 +
             2 * uint32_t(tile_chunk<kGemm1>(tile, 8 * (q0 + (m >> 1)) + lane % 8, 2 * row_block + (m & 1)));
    };
#pragma unroll
    for (int q0 = 0; q0 < kN / 8; q0 += 2) {
      uint32_t r[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int i = 4 * (q0 + (m >> 1)) + 2 * (m & 1);
        if (i >= kAcc) {
        } else if constexpr (kGemm1) {
          r[m] = pack_bf16x2(__float2bfloat16_rn(acc[u][i]), __float2bfloat16_rn(acc[u][i + 1]));
        } else {
          r[m] = pack_bf16x2(
              __hmul(__float2bfloat16_rn(acc[u][i]), gscale), __hmul(__float2bfloat16_rn(acc[u][i + 1]), gscale));
        }
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :
                   : "r"(stm_addr(q0)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
                   : "memory");
    }
    group_barrier<kGemm1>(group);
    if constexpr (kU == 2) store_unit<kGemm1>(p, exchange, job, block + u, stages_per_unit, gscale, out_slot);
  }
}

#define WGMMA_ARGS(b) p, ring, exchange, full_bar, empty_bar, job, b, stages_per_unit, stage, phase, gscale, out_slot

template <bool kGemm1, int kU, int kI = 0>
SGL_DEVICE void consume_job(int n, WGMMA_PARAMS) {
  constexpr int kWidth = job_width(kNumJobWidths - 1 - kI);
  if constexpr (kU == 2 && kWidth > kPairMaxN) {
    consume_job<kGemm1, kU, kI + 1>(n, WGMMA_ARGS(block));
  } else if constexpr (kI + 1 == kNumJobWidths) {
    consume_unit<kGemm1, kWidth, kU>(WGMMA_ARGS(block));
  } else if (n == kWidth) {
    consume_unit<kGemm1, kWidth, kU>(WGMMA_ARGS(block));
  } else {
    consume_job<kGemm1, kU, kI + 1>(n, WGMMA_ARGS(block));
  }
}

template <bool kGemm1, int kU>
SGL_DEVICE void produce(
    const GemmParams& p,
    uint8_t* ring,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    uint32_t* mailbox,
    uint32_t num_items,
    uint32_t units_per_job,
    uint32_t stages_per_unit) {
  constexpr uint32_t kClaimLead = 2;
  constexpr int kRowGroups = kMaxRoutes / 16;
  const int ptid = threadIdx.x - kConsumerWarps * 32, chunk = ptid % 8, row0 = ptid / 8;
  const uint32_t b_dst = row0 * 128 + (chunk ^ (row0 & 7)) * 16;
  const uint32_t k_steps = p.k_size / 16, n_tiles = p.n_size / kTileRows;
  const uint8_t* input = reinterpret_cast<const uint8_t*>(p.input);
  const uint8_t* weight = reinterpret_cast<const uint8_t*>(p.weight);
  uint32_t stage = 0, phase = 0, claims = 0;
  uint32_t* next_slot = mailbox + kStages;
  const uint32_t per_job = units_per_job / kU;
  for (uint32_t item = blockIdx.x; item < num_items; item = next_slot[claims++ & 1]) {
    const Job job = p.jobs[item / per_job];
    const bool pair = kU == 2 && job_n(job.count) <= kPairMaxN;
    uint32_t row_offset[kRowGroups];
#pragma unroll
    for (int g = 0; g < kRowGroups; ++g) {
      const int r = row0 + 16 * g < job.count ? row0 + 16 * g : 0;
      const uint32_t row = kGemm1 ? uint32_t(p.route_slots[job.begin + r]) / p.top_k : uint32_t(job.begin + r);
      row_offset[g] = row * p.k_size * 2;
    }
    const bool lent = job.expert >= p.num_owned;
    if (lent && p.lent_wait) PDLWaitPrimary<true>();
    const auto wait_job = [&] {
      if (ptid == 0) {
        while (ld_acquire_gpu(p.next_item + 1 + item / per_job) < int(4 * p.k_size / (kTileRows * kUnitTiles)))
          __nanosleep(64);
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      asm volatile("bar.sync 2, %0;" ::"n"(kProducerThreads) : "memory");
    };
    if (!kGemm1 && lent) wait_job();
    const uint8_t* wbase = lent ? reinterpret_cast<const uint8_t*>(p.stage_weight) : weight;
    const uint8_t* sbase = lent ? p.stage_scale : p.scale;
    const size_t expert_tile0 = size_t(lent ? job.expert - p.num_owned : job.expert) * k_steps * n_tiles;
    const int row_groups = (job_n(job.count) + 15) / 16;
    const uint32_t item_stages = (pair ? 1u : kU) * stages_per_unit;
    for (uint32_t u = 0; u < (pair ? 1u : kU); ++u) {
      const size_t unit_steps = size_t(k_steps) * kUnitTiles;
      const size_t tile0 = expert_tile0 + (kU * (item % per_job) + u) * unit_steps;
      const uint8_t* wunit = wbase + tile0 * kTileBytes;
      const uint8_t* sunit = sbase + tile0 * kScaleBytes;
      const uint32_t b_sub = pair ? kPairBSub : kBSubTileBytes;
      for (uint32_t st = 0; st < stages_per_unit; ++st) {
        mbar_wait(&empty_bar[stage], phase ^ 1);
        uint8_t* sb = ring + stage * kStageBytes;
        uint8_t* sw = sb + kStageBBytes;
        uint8_t* ss = sw + kStageWBytes;
        if (ptid == 0) {
          const size_t kt0 = size_t(st) * kStageKSteps * kUnitTiles;
          // The consumers read the item off its first stage's slot; the arrive below releases the write.
          if (u == 0 && st == 0) mailbox[stage] = item;
          mbar_arrive_expect_tx(&full_bar[stage], (pair ? 2 : 1) * (kStageWBytes + kStageSBytes));
          bulk_copy_g2s(sw, wunit + kt0 * kTileBytes, kStageWBytes, &full_bar[stage]);
          bulk_copy_g2s(ss, sunit + kt0 * kScaleBytes, kStageSBytes, &full_bar[stage]);
          if (pair) {
            bulk_copy_g2s(sb + kPairW1, wunit + (unit_steps + kt0) * kTileBytes, kStageWBytes, &full_bar[stage]);
            bulk_copy_g2s(sb + kPairS1, sunit + (unit_steps + kt0) * kScaleBytes, kStageSBytes, &full_bar[stage]);
          }
        }
        if (!kGemm1 && !lent && u == 0 && st == 0) wait_job();
        const uint32_t k_byte = st * kStageKSteps * 32 + chunk * 16;
#pragma unroll
        for (int g = 0; g < kRowGroups; ++g) {
          if (g < row_groups) {
#pragma unroll
            for (int b = 0; b < kBSubTiles; ++b)
              cp_async16(sb + b * b_sub + b_dst + g * 16 * 128, input + row_offset[g] + k_byte + b * 128);
          }
        }
        cp_async_arrive(&full_bar[stage]);
        if (++stage == kStages) {
          stage = 0;
          phase ^= 1;
        }
        const uint32_t done = u * stages_per_unit + st + 1;
        if (ptid == 0 && done + kClaimLead == max(item_stages, kClaimLead + 1))
          next_slot[claims & 1] = gridDim.x + uint32_t(atomicAdd(p.next_item, 1));
      }
    }
    asm volatile("bar.sync 2, %0;" ::"n"(kProducerThreads) : "memory");
  }
  mbar_wait(&empty_bar[stage], phase ^ 1);
  if (ptid == 0) mailbox[stage] = kNoItem;
  mbar_arrive(&full_bar[stage]);
  if (ptid == 0) mbar_arrive(&full_bar[stage]);
}

template <bool kGemm1, bool kUsePDL, int kU>
__global__ void __launch_bounds__(kNumThreads, 1) gemm_kernel(const __grid_constant__ GemmParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* ring = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
  uint8_t* exchange = ring + kStages * kStageBytes;
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(exchange + kExchangeBytes);
  uint64_t* empty_bar = full_bar + kStages;
  uint32_t* mailbox = reinterpret_cast<uint32_t*>(empty_bar + kStages);

  const int warp = threadIdx.x / 32;
  const uint32_t k_steps = p.k_size / 16, n_tiles = p.n_size / kTileRows;
  const uint32_t stages_per_unit = k_steps / kStageKSteps, units_per_job = n_tiles / kUnitTiles;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&full_bar[s], kProducerThreads + 1);
      mbar_init(&empty_bar[s], kConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (kGemm1 && !p.lent_wait) PDLWaitPrimary<kUsePDL>();
  const uint32_t num_items = uint32_t(*p.num_jobs) * units_per_job / kU;
  if (kGemm1 && num_items != ~0u) PDLTriggerSecondary<kUsePDL>();

  if (warp < kConsumerWarps) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
    uint32_t stage = 0, phase = 0;
    for (;;) {
      mbar_wait(&full_bar[stage], phase);
      const uint32_t item = mailbox[stage];
      if (item == kNoItem) break;
      const Job job = p.jobs[item / (units_per_job / kU)];
      const uint32_t block = kU * (item % (units_per_job / kU));
      if (job.expert >= p.num_owned && p.lent_wait) PDLWaitPrimary<true>();
      const bf16_t gscale =
          job.expert < p.num_owned ? p.global_scale[job.expert] : p.stage_global_scale[job.expert - p.num_owned];
      int out_slot[kGemm1 ? 1 : kPasses<false>];
      const int n = job_n(job.count);
      if (kU == 2 && n <= kPairMaxN) {
        consume_job<kGemm1, 2>(n, WGMMA_ARGS(block));
      } else {
        for (uint32_t u = 0; u < kU; ++u) {
          consume_job<kGemm1, 1>(n, WGMMA_ARGS(block + u));
          store_unit<kGemm1>(p, exchange, job, block + u, stages_per_unit, gscale, out_slot);
        }
      }
      if constexpr (kGemm1) {
        group_barrier<true>(epilogue_group<true>());
        if (epilogue_gtid<true>() == 0) {
          __threadfence();
          atomicAdd(p.next_item + 2 + item / (units_per_job / kU), int(kU));
        }
      }
    }
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
    produce<kGemm1, kU>(p, ring, full_bar, empty_bar, mailbox, num_items, units_per_job, stages_per_unit);
  }
  // PTX: a launch_dependents dependent waits. GEMM2 ends after GEMM1, GEMM1 after the copy.
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();
}

#undef WGMMA_ARGS
#undef WGMMA_PARAMS

}  // namespace device::marlin_wgmma

namespace host::marlin_wgmma {

using namespace marlin_routed;

template <bool kGemm1, bool kUsePDL>
void gemm(
    TV input,
    Optional<TV> output,
    TV weight,
    TV scale,
    TV global_scale,
    TV route_slots,
    TV jobs,
    TV num_jobs,
    TV next_item,
    int64_t top_k,
    int64_t k_size,
    int64_t n_size,
    Optional<TV> stage_weight,
    Optional<TV> stage_scale,
    Optional<TV> stage_global_scale,
    Optional<TV> scatter_out,
    int64_t scatter_slots,
    bool lent_wait) {
  using namespace device::marlin_wgmma;
  CHECK_HOST(k_size % (16 * kStageKSteps) == 0) << "k_size % " << 16 * kStageKSteps;
  CHECK_HOST(n_size % (kTileRows * kUnitTiles * (kGemm1 ? 2 : 1)) == 0)
      << "n_size % " << kTileRows * kUnitTiles * (kGemm1 ? 2 : 1);
  SymbolicSize E{"experts"}, R{"in_rows"}, O{"out_rows"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  verify_cuda<bf16_t>({R, k_size}, device, input);
  CHECK_HOST(output.has_value() != scatter_out.has_value()) << "output / scatter_out";
  if (output.has_value()) verify_cuda<bf16_t>({O, kGemm1 ? n_size / 2 : n_size}, device, output.value());
  verify_experts(E, k_size, n_size, device, weight, scale, global_scale);
  const bool staged = stage_weight.has_value();
  CHECK_HOST(staged == stage_scale.has_value() && staged == stage_global_scale.has_value()) << "stage_*";
  if (staged) {
    SymbolicSize S{"stage_slots"};
    verify_experts(S, k_size, n_size, device, stage_weight.value(), stage_scale.value(), stage_global_scale.value());
  }
  GemmParams params{
      ptr<const uint32_t>(weight),
      ptr<const uint8_t>(scale),
      ptr<const bf16_t>(global_scale),
      ptr<const bf16_t>(input),
      output.has_value() ? ptr<bf16_t>(output.value()) : nullptr,
      ptr<const int>(route_slots),
      ptr<const Job>(jobs),
      ptr<const int>(num_jobs),
      uint32_t(k_size),
      uint32_t(n_size),
      uint32_t(top_k),
      uint32_t(E.unwrap()),
      staged ? ptr<const uint32_t>(stage_weight.value()) : nullptr,
      staged ? ptr<const uint8_t>(stage_scale.value()) : nullptr,
      staged ? ptr<const bf16_t>(stage_global_scale.value()) : nullptr};
  if (scatter_out.has_value()) {
    SymbolicSize W{"scatter_ranks"};
    TensorMatcher({W}).with_dtype<int64_t>().with_device<kDLCPU>().verify(scatter_out.value());
    CHECK_HOST(!kGemm1 && W.unwrap() <= kMaxScatterRanks && scatter_slots > 0) << "<= " << kMaxScatterRanks << " ranks";
    const auto* ptrs = ptr<const int64_t>(scatter_out.value());
    for (int64_t r = 0; r < W.unwrap(); ++r)
      params.scatter_out[r] = reinterpret_cast<bf16_t*>(ptrs[r]);
    params.scatter_slots = uint32_t(scatter_slots);
  }
  verify_cuda<int>({1}, device, next_item);
  params.next_item = ptr<int>(next_item);
  params.lent_wait = lent_wait && kUsePDL;
  const auto dev = device.unwrap();
  const bool pairs = route_slots.size(0) <= kPairMaxSlots && n_size / (kTileRows * kUnitTiles) % 2 == 0;
  auto kernel = pairs ? gemm_kernel<kGemm1, kUsePDL, 2> : gemm_kernel<kGemm1, kUsePDL, 1>;
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  const uint32_t grid = runtime::get_sm_count(dev.device_id);
  LaunchKernel(grid, kNumThreads, dev, kSmemBytes).enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace host::marlin_wgmma

}  // namespace sglang
