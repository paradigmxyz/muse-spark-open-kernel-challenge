/// \brief NVFP4 x BF16 MoE experts for decode-size batches on SM90: both expert GEMMs in one persistent launch.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/optional.h>

// The wgmma build's N = 24.
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include <cutlass/arch/reg_reconfig.h>

#include "nvfp4_decode_layout.cuh"
#include "nvfp4_moe_wgmma.cuh"
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang {

template <>
struct device::nvfp4_moe_wgmma::Gmma<24> {
  using Op = gmma_sm90::MMA_64x24x16_F32BF16BF16_RS<gmma_sm90::Major::K, gmma_sm90::Major::K>;
};

namespace device::nvfp4_moe_decode {

using nvfp4_decode_layout::dequant_dq6;
using nvfp4_moe_wgmma::fence_accumulators;
using nvfp4_moe_wgmma::gmma;
using nvfp4_moe_wgmma::named_barrier;
using nvfp4_moe_wgmma::silu_and_mul_x8;
using nvfp4_moe_wgmma::stage_out;
using ptx::to_shared;

constexpr int kBlockCols = 16;
constexpr int kGroupK = 64;               // K per lane word group: 4 k16 steps
constexpr int kGroupCodeBytes = 32 * 16;  // one group of a block: 32 lanes x 4 words
constexpr int kGroupScaleBytes = 8 * 8;   // 8 lane groups x 8 bytes
constexpr int kConsumerWarps = 16;
// Warp 0 issues the weights, 1 reduces and stores, 2-17 consume, 18 issues the rows.
constexpr int kThreads = 32 * (3 + kConsumerWarps);
constexpr int kGroupRoutes = 8;  // the n8 operand of one mma
constexpr int kMaxRoutes = 2048;
constexpr int kMaxLocalExperts = 256;
constexpr int kMaxGlobalExperts = 1024;
// One float4 per consumer lane and route group.
constexpr uint32_t kPartialFloat4s = kConsumerWarps * 32;
// Workspace ints: launch epoch, CTAs past routing, then per-job published gate/up items for both parities.
constexpr int kWorkspaceJobs = kMaxLocalExperts + kMaxRoutes / kGroupRoutes;
constexpr int kWorkspaceInts = 2 + 2 * kWorkspaceJobs;

struct Params {
  const uint8_t* w13;         // decode layout [E, 2 * I / 16, H / 64, 32, 4] 32-bit words
  const uint8_t* w13_scales;  // [E, 2 * I / 16, H / 64, 8, 8] bytes
  const uint8_t* w2;          // [E, H / 16, I / 64, 32, 4]
  const uint8_t* w2_scales;   // [E, H / 16, I / 64, 8, 8]
  const bf16_t* w13_gs;       // [E], as nvfp4_marlin_process_global_scale leaves them
  const bf16_t* w2_gs;        // [E]
  const bf16_t* x;            // [num_tokens, H]
  bf16_t* inter;              // [num_routes, I]
  bf16_t* y;                  // [num_routes, H]
  const int32_t* topk_ids;    // [num_routes] global expert ids; ids outside [0, num_global_experts) are not local
  const int32_t* expert_map;  // [num_global_experts] global -> local id, or -1 (or any id outside [0, num_experts))
  int32_t* local_ids;         // [num_routes] local id or -1, written by CTA 0
  int32_t* workspace;         // [kWorkspaceInts], zero-initialized once; one launch at a time
  int32_t num_routes;
  int32_t top_k;
  int32_t num_experts;  // local experts
  int32_t num_global_experts;
  uint32_t zero;  // 0, opaque to the compiler: keeps the decode's shifts as multiplies on the FMA pipe
  // Decode replicas, planned per launch (plan_replicas); null => expert_map as given.
  const int2* replica_pairs;  // [num_replicas] (home slot, spare slot) in plan order, -1 pads; their range is unchecked
  int32_t num_replicas;
  int32_t experts_per_rank;  // home slots per rank; spare slots follow all home slots
  int32_t spares_per_rank;
  int32_t ep_rank;
  // wgmma build: [blocks, K / 64, 64] views of the codes (uint64) and scales (bytes), boxes of 4 K groups of 8 blocks.
  CUtensorMap w13_map, s13_map, w2_map, s2_map;
  float4* hand;  // [num_ctas, 512, 4]: a group's sums on their way from one CTA to the next
};

// The wgmma build: warps 0-15 are four consumer warpgroups and one thread of warp 16 issues the copies.
constexpr int kWgThreads = 32 * (kConsumerWarps + 4);
constexpr int kWgJobRoutes = 32;  // the wgmma N of a full job
constexpr int kWgStageGroups = 4;
constexpr int kWgStageK = kWgStageGroups * kGroupK;
constexpr uint32_t kWgBlockCodeBytes = kWgStageGroups * kGroupCodeBytes;
constexpr uint32_t kWgBlockScaleBytes = kWgStageGroups * kGroupScaleBytes;
constexpr uint32_t kWgCodeBytes = kConsumerWarps * kWgBlockCodeBytes;
constexpr uint32_t kWgWeightBytes = kWgCodeBytes + kConsumerWarps * kWgBlockScaleBytes;
// One stage of 8 routes: [32 k8][8 routes][16 B].
constexpr uint32_t kWgXGroupBytes = (kWgStageK / 8) * 128;
constexpr uint32_t kWgSlotBytes = kWgWeightBytes + (kWgJobRoutes / 8) * kWgXGroupBytes;
// Staged output rows are padded by 16 bytes, so the 8 rows of an stmatrix fall in distinct banks.
constexpr int kWgOutStride = 4 * kBlockCols + 8;
// A launch's workspace counters (the 8-route build's are per job): per CTA and GEMM a flag for the group it finishes,
// then the CTAs that gathered their rows and the CTAs that stored their intermediate rows.
constexpr int kWgMaxCtas = 254;
constexpr int kWgSyncGathered = 2 * kWgMaxCtas;
constexpr int kWgAllBar = 5;
static_assert(kWgSyncGathered + 2 <= kWorkspaceJobs);

// `count` routes rounded up to 8s: a job's wgmma N, an expert's slots.
constexpr int wg_job_n(int count) {
  return (count + 7) & -8;
}
// A job's time by its wgmma N = 8 : 16 : 24 : 32, in twelfths of the N = 8 job (6.6 : 7.4 : 8.7 : 9.4 us on H200).
constexpr int wg_job_weight(int count) {
  constexpr int kWeights[] = {0, 12, 13, 15, 17};
  return kWeights[wg_job_n(count) / 8];
}

constexpr int ilog2(int v) {
  return v <= 1 ? 0 : 1 + ilog2(v / 2);
}

// plan_replicas: one lane per replica; a plan key packs two 3-bit rank ids.
constexpr int kMaxReplicaRanks = 8;
constexpr int kMaxReplicas = 32;

struct Job {
  int16_t expert;
  int16_t count;  // routes, 1..8 (wgmma build: 1..32)
  int32_t first;  // index into the route list
};

// One expert GEMM: N output columns (gate/up: 2 * I, gate block b paired with up block b + I / 16), K inputs.
template <int kN, int kK, bool kGateUp>
struct Gemm {
  static constexpr int kNumBlocks = kN / kBlockCols;
  static constexpr int kSlotsPerItem = kGateUp ? 2 : 1;
  static constexpr int kItemsPerJob = kNumBlocks / kSlotsPerItem;
  static constexpr int kGroups = kK / kGroupK;
  static constexpr int kGroupsPerWarp = kGroups / kConsumerWarps;
  static constexpr int kStepsPerWarp = kGroupsPerWarp * 4;
  static constexpr uint32_t kSlotCodeBytes = kGroups * kGroupCodeBytes;
  static constexpr uint32_t kSlotScaleBytes = kGroups * kGroupScaleBytes;
  static_assert(kK % (kGroupK * kConsumerWarps) == 0 && kNumBlocks % kSlotsPerItem == 0);
};

// Shared memory of the 8-route build.
template <int kH, int kI, int kStages>
struct Config {
  using GateUp = Gemm<2 * kI, kH, true>;
  using Down = Gemm<kH, kI, false>;
  static constexpr bool kWgmma = false;
  static constexpr int kCtaThreads = kThreads;
  static constexpr int kJobRoutes = kGroupRoutes;
  static constexpr int kMaxJobs = kMaxLocalExperts + kMaxRoutes / kGroupRoutes;
  static constexpr int kPartialBufs = 3;
  static constexpr int kMaxK = kH > kI ? kH : kI;
  static constexpr uint32_t kSlotBytes = (kMaxK / kGroupK) * (kGroupCodeBytes + kGroupScaleBytes);
  // Activation row stride: 16 bytes of padding keep the 8 rows of an ldmatrix in distinct banks.
  static constexpr uint32_t kXRowBytes = kMaxK * 2 + 16;
  static constexpr uint32_t kRingOffset = 0;
  static constexpr uint32_t kXOffset = kRingOffset + kStages * kSlotBytes;
  static constexpr uint32_t kPartialOffset = kXOffset + kGroupRoutes * kXRowBytes;
  static constexpr uint32_t kEmapOffset = kPartialOffset + 4 * kPartialFloat4s * 16;
  static constexpr uint32_t kRouteOffset = kEmapOffset + kMaxGlobalExperts * 2;
  static constexpr uint32_t kExpertOffset = kRouteOffset + kMaxRoutes * 2 * 2;
  static constexpr uint32_t kJobOffset = kExpertOffset + kMaxLocalExperts * 4 * 3;
  static constexpr uint32_t kPlanOffset = kJobOffset + kMaxJobs * sizeof(Job);
  // Replica plan: int32 routes per global expert, then jobs per rank.
  static constexpr uint32_t kBarOffset = kPlanOffset + (kMaxGlobalExperts + kMaxReplicaRanks) * 4;
  static constexpr uint32_t kSmemBytes = kBarOffset + 256 + 128;  // 128: alignment slack
  static_assert(kSlotBytes % 128 == 0 && kXRowBytes % 16 == 0 && kPartialOffset % 16 == 0 && kPartialBufs <= 4);
  static_assert(kSmemBytes <= 227 * 1024, "shared memory budget");
};

// Shared memory of the wgmma build.
template <int kH, int kI, int kStages>
struct WgConfig {
  static constexpr bool kWgmma = true;
  static constexpr int kHidden = kH;
  static constexpr int kInter = kI;
  static constexpr int kCtaThreads = kWgThreads;
  static constexpr int kJobRoutes = kWgJobRoutes;
  // log2 of H / 256 and of I / 256: a group is 256 weight columns of a job, a stage 256 of K of a group.
  static constexpr int kHShift = ilog2(kH / 256);
  static constexpr int kIShift = ilog2(kI / 256);
  static constexpr int kMaxJobs = kMaxLocalExperts + kMaxRoutes / kWgJobRoutes;
  static constexpr uint32_t kStagingOffset = kStages * kWgSlotBytes;
  static constexpr uint32_t kEmapOffset = kStagingOffset + 4 * kWgJobRoutes * kWgOutStride * 2;
  static constexpr uint32_t kRouteOffset = kEmapOffset + kMaxGlobalExperts * 2;
  // Route slots: an expert's last job is padded to its wgmma N, at most 7 slots per expert.
  static constexpr uint32_t kExpertOffset = kRouteOffset + (2 * kMaxRoutes + 7 * kMaxLocalExperts) * 2;
  static constexpr uint32_t kJobOffset = kExpertOffset + kMaxLocalExperts * 4 * 3;
  // Per job, the weight of the jobs before it; then the total.
  static constexpr uint32_t kCostOffset = kJobOffset + kMaxJobs * sizeof(Job);
  static constexpr uint32_t kPlanOffset = kCostOffset + kMaxJobs * 2 + 16;
  static constexpr uint32_t kBarOffset = kPlanOffset + (kMaxGlobalExperts + kMaxReplicaRanks) * 4;
  static constexpr uint32_t kSmemBytes = kBarOffset + 256 + 128;  // 128: alignment slack
  // Powers of two: groups and stages are found by shifts, and a K segment (K / 16) is 1, 2 or 4 K groups.
  static_assert((kH & (kH - 1)) == 0 && (kI & (kI - 1)) == 0 && kH >= 1024 && kI >= 1024, "wgmma build shape");
  // A warpgroup rereads its epilogue tile with no barrier: no warp may finish the next group before all left the tile,
  // which holds while a group has more stages than the ring has slots.
  static_assert(kStages < kH / kWgStageK && kStages < kI / kWgStageK, "ring deeper than a group");
  static_assert(kEmapOffset % 16 == 0 && kExpertOffset % 8 == 0 && kBarOffset % 8 == 0);
  static_assert(kSmemBytes <= 227 * 1024, "shared memory budget");
};

SGL_DEVICE uint64_t evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

SGL_DEVICE void bulk_copy_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(to_shared(smem)),
      "l"(gmem),
      "r"(bytes),
      "r"(to_shared(bar))
      : "memory");
}

// Weights are read once per layer: evict them first so activations and code stay in L2.
SGL_DEVICE void bulk_copy_g2s_evict_first(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(to_shared(smem)),
      "l"(gmem),
      "r"(bytes),
      "r"(to_shared(bar)),
      "l"(pol)
      : "memory");
}

SGL_DEVICE int load_acquire(const int32_t* counter) {
  int value;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(value) : "l"(counter) : "memory");
  return value;
}

SGL_DEVICE void add_release(int32_t* counter, int value) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(counter), "r"(value) : "memory");
}

SGL_DEVICE void ldmatrix_x4(const void* smem, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(to_shared(smem)));
}

// c[16 x 8] += a[16 x 16] * b[16 x 8]: weights as a, routes as b.
SGL_DEVICE void mma_bf16(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Marlin's bf16x2 scales (rows g, g + 8) of two k16 steps; exact when every byte has bit 7 set (checked at repack).
SGL_DEVICE void scale_pairs(uint32_t w, uint32_t k16, uint32_t k_or, uint32_t& s0, uint32_t& s1) {
  s0 = ((w * k16) & 0x07F007F0u) | k_or;
  s1 = (__umulhi(w, k16 << 24) & 0x07F007F0u) | k_or;
}

// The A fragments of one k16 step: its code word decoded, times its scale pair.
SGL_DEVICE void decode_step(uint32_t q, uint32_t sp, uint32_t k8, uint32_t (&a)[4]) {
  dequant_dq6(q, k8, a);
  const bf16x2_t sc = reinterpret_cast<const bf16x2_t&>(sp);
  const bf16x2_t s0 = __low2bfloat162(sc);
  const bf16x2_t s1 = __high2bfloat162(sc);
  bf16x2_t* av = reinterpret_cast<bf16x2_t*>(a);
  av[0] = __hmul2(av[0], s0);
  av[1] = __hmul2(av[1], s1);
  av[2] = __hmul2(av[2], s0);
  av[3] = __hmul2(av[3], s1);
}

// silu_and_mul's fast-math flags flush fp32 subnormals; the Marlin-scaled (2^-119) partial sums must keep them.
SGL_DEVICE float add_keep_subnormals(float a, float b) {
  float c;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
  return c;
}

SGL_DEVICE float4 add_keep_subnormals(float4 a, float4 b) {
  return make_float4(
      add_keep_subnormals(a.x, b.x),
      add_keep_subnormals(a.y, b.y),
      add_keep_subnormals(a.z, b.z),
      add_keep_subnormals(a.w, b.w));
}

struct Shared {
  uint8_t* ring;
  uint8_t* xbuf;
  float4* partials;
  int16_t* route_list;
  Job* jobs;
  uint64_t* full;   // [kStages]
  uint64_t* empty;  // [kStages]
  uint64_t* x_full;
  uint64_t* x_empty;
  uint64_t* p_full;   // [Config::kPartialBufs]
  uint64_t* p_empty;  // [Config::kPartialBufs]
  bf16_t* staging;    // wgmma build
  int16_t* job_cost;  // wgmma build
};

struct Pipe {
  int index = 0;
  uint32_t phase = 0;
  SGL_DEVICE void advance(int size) {
    if (++index == size) {
      index = 0;
      phase ^= 1;
    }
  }
};

// A CTA's items [first, last) of one part of the jobs.
struct Items {
  int first;
  int last;
};

// ---- Weight producer (one thread): the items' slots into the ring.
template <class Cfg, class G, int kStages, bool kDown>
SGL_DEVICE void produce(const Params& p, const Shared& s, Items range, Pipe& ring, uint64_t policy) {
  const uint8_t* codes = kDown ? p.w2 : p.w13;
  const uint8_t* scales = kDown ? p.w2_scales : p.w13_scales;
  for (int it = range.first; it < range.last; ++it) {
    const int job = it / G::kItemsPerJob;
    const int blk = it - job * G::kItemsPerJob;
    const int64_t expert = s.jobs[job].expert;
#pragma unroll
    for (int h = 0; h < G::kSlotsPerItem; ++h) {
      const int64_t block = expert * G::kNumBlocks + blk + h * G::kItemsPerJob;
      ptx::mbar_wait_parity(&s.empty[ring.index], ring.phase ^ 1);
      uint64_t* bar = &s.full[ring.index];
      uint8_t* dst = s.ring + ring.index * Cfg::kSlotBytes;
      ptx::mbar_arrive_expect_tx(bar, G::kSlotCodeBytes + G::kSlotScaleBytes);
      bulk_copy_g2s_evict_first(dst, codes + block * G::kSlotCodeBytes, G::kSlotCodeBytes, bar, policy);
      bulk_copy_g2s_evict_first(
          dst + G::kSlotCodeBytes, scales + block * G::kSlotScaleBytes, G::kSlotScaleBytes, bar, policy);
      ring.advance(kStages);
    }
  }
}

// ---- Row producer (one thread): each job's activation rows into the x buffer.
template <class Cfg, class G, bool kDown>
SGL_DEVICE void produce_rows(const Params& p, const Shared& s, Items range, int& x_loads, const int32_t* published) {
  constexpr int kK = G::kGroups * kGroupK;
  const bf16_t* a = kDown ? p.inter : p.x;
  const int a_row_div = kDown ? 1 : p.top_k;
  for (int it = range.first; it < range.last;) {
    const int job = it / G::kItemsPerJob;
    it = (job + 1) * G::kItemsPerJob;
    if (x_loads > 0) ptx::mbar_wait_parity(s.x_empty, (x_loads - 1) & 1);
    if constexpr (kDown) {
      // Every gate/up item of this job, on every CTA, has stored its intermediate rows.
      while (load_acquire(published + job) < Cfg::GateUp::kItemsPerJob) {
      }
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    const Job jb = s.jobs[job];
    ptx::mbar_arrive_expect_tx(s.x_full, jb.count * kK * 2);
    for (int n = 0; n < jb.count; ++n) {
      const int route = s.route_list[jb.first + n];
      bulk_copy_g2s(s.xbuf + n * Cfg::kXRowBytes, a + int64_t(route / a_row_div) * kK, kK * 2, s.x_full);
    }
    ++x_loads;
  }
}

// ---- Consumers: warp cw owns the cw-th sixteenth of every item's K.
struct ConsumerState {
  int cw;
  int lane;
  uint32_t k8;
  uint32_t k16;
  uint32_t k_or;
  Pipe ring;
  Pipe pbuf;
  int x_loads;
};

// One item slot; the job's route fragments are in `b`.
template <class Cfg, class G, int kStages>
SGL_DEVICE void consume_slot(const Shared& s, ConsumerState& c, const uint32_t (&b)[G::kStepsPerWarp / 2][4]) {
  const uint32_t code_off = (c.cw * G::kGroupsPerWarp * 32 + c.lane) * 16;
  const uint32_t scale_off = G::kSlotCodeBytes + (c.cw * G::kGroupsPerWarp * 8 + c.lane / 4) * 8;
  ptx::mbar_wait_parity(&s.full[c.ring.index], c.ring.phase);
  const uint8_t* stage = s.ring + c.ring.index * Cfg::kSlotBytes;
  int4 q[G::kGroupsPerWarp];
  uint2 sw[G::kGroupsPerWarp];
#pragma unroll
  for (int gi = 0; gi < G::kGroupsPerWarp; ++gi) {
    q[gi] = *reinterpret_cast<const int4*>(stage + code_off + gi * kGroupCodeBytes);
    sw[gi] = *reinterpret_cast<const uint2*>(stage + scale_off + gi * kGroupScaleBytes);
  }
  // Two accumulator chains (even and odd k16 steps) halve the dependent mma latency.
  float acc[2][4] = {};
#pragma unroll
  for (int gi = 0; gi < G::kGroupsPerWarp; ++gi) {
    uint32_t sp[4];
    scale_pairs(sw[gi].x, c.k16, c.k_or, sp[0], sp[1]);
    scale_pairs(sw[gi].y, c.k16, c.k_or, sp[2], sp[3]);
    const uint32_t* qw = reinterpret_cast<const uint32_t*>(&q[gi]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int step = gi * 4 + i;
      uint32_t a[4];
      decode_step(qw[i], sp[i], c.k8, a);
      mma_bf16(a, b[step / 2][2 * (step % 2)], b[step / 2][2 * (step % 2) + 1], acc[step % 2]);
    }
  }
  __syncwarp();
  if (c.lane == 0) ptx::mbar_arrive(&s.empty[c.ring.index]);
  c.ring.advance(kStages);
  ptx::mbar_wait_parity(&s.p_empty[c.pbuf.index], c.pbuf.phase ^ 1);
  s.partials[c.pbuf.index * kPartialFloat4s + c.cw * 32 + c.lane] = add_keep_subnormals(
      make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]), make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]));
  __syncwarp();
  if (c.lane == 0) ptx::mbar_arrive(&s.p_full[c.pbuf.index]);
  c.pbuf.advance(Cfg::kPartialBufs);
}

template <class Cfg, class G, int kStages>
SGL_DEVICE void consume(const Shared& s, Items range, ConsumerState& c) {
  // b0/b1 of steps 2i, 2i + 1 per ldmatrix; x rows past a short job's routes are stale, but never stored.
  const uint8_t* x_rows =
      s.xbuf + (c.lane % 8) * Cfg::kXRowBytes + (c.cw * G::kStepsPerWarp * 16 + 8 * (c.lane / 8)) * 2;
  uint32_t b[G::kStepsPerWarp / 2][4];
  int cur_job = -1;
  for (int it = range.first; it < range.last; ++it) {
    const int job = it / G::kItemsPerJob;
    if (job != cur_job) {
      cur_job = job;
      ptx::mbar_wait_parity(s.x_full, c.x_loads & 1);
      ++c.x_loads;
#pragma unroll
      for (int i = 0; i < G::kStepsPerWarp / 2; ++i)
        ldmatrix_x4(x_rows + i * 64, b[i]);
      __syncwarp();
      if (c.lane == 0) ptx::mbar_arrive(s.x_empty);
    }
#pragma unroll
    for (int h = 0; h < G::kSlotsPerItem; ++h)
      consume_slot<Cfg, G, kStages>(s, c, b);
  }
}

// Partial sums of one item slot, warps in a fixed order.
template <class Cfg>
SGL_DEVICE float4 take_partials(const Shared& s, Pipe& pbuf) {
  const int lane = threadIdx.x % 32;
  ptx::mbar_wait_parity(&s.p_full[pbuf.index], pbuf.phase);
  const float4* src = s.partials + pbuf.index * kPartialFloat4s + lane;
  float4 r[kConsumerWarps];
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    r[w] = src[w * 32];
  float4 v = r[0];
#pragma unroll
  for (int w = 1; w < kConsumerWarps; ++w)
    v = add_keep_subnormals(v, r[w]);
  __syncwarp();
  if (lane == 0) ptx::mbar_arrive(&s.p_empty[pbuf.index]);
  pbuf.advance(Cfg::kPartialBufs);
  return v;
}

// ---- Reduction warp: sums each item's partials, stores as Marlin's epilogue does, and publishes gate/up jobs.
template <class Cfg, class G, bool kDown>
SGL_DEVICE void reduce(const Params& p, const Shared& s, Items range, Pipe& pbuf, int32_t* published) {
  constexpr int kOutCols = kDown ? G::kNumBlocks * kBlockCols : G::kItemsPerJob * kBlockCols;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;
  const int t = lane % 4;
  bf16_t* out = kDown ? p.y : p.inter;
  const bf16_t* global_scale = kDown ? p.w2_gs : p.w13_gs;
  int cur_job = -1;
  int done_items = 0;
  bf16_t gs = __float2bfloat16_rn(0.0f);
  int route[2] = {-1, -1};
  auto publish = [&]() {
    // Every lane's intermediate stores must be visible GPU-wide before the count that releases them.
    __threadfence();
    __syncwarp();
    if (lane == 0) add_release(published + cur_job, done_items);
  };
  for (int it = range.first; it < range.last; ++it) {
    const int job = it / G::kItemsPerJob;
    const int blk = it - job * G::kItemsPerJob;
    if (job != cur_job) {
      if (!kDown && cur_job >= 0) publish();
      cur_job = job;
      done_items = 0;
      const Job jb = s.jobs[job];
      gs = global_scale[jb.expert];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int n = 2 * t + i;
        route[i] = n < jb.count ? s.route_list[jb.first + n] : -1;
      }
    }
    float4 gate = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (!kDown) gate = take_partials<Cfg>(s, pbuf);
    const float4 v = take_partials<Cfg>(s, pbuf);
    ++done_items;
    const float vals[4] = {v.x, v.y, v.z, v.w};
    const float gates[4] = {gate.x, gate.y, gate.z, gate.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = route[i & 1];
      if (r < 0) continue;
      const int col = blk * kBlockCols + g + 8 * (i >> 1);
      const bf16_t up = __hmul(__float2bfloat16_rn(vals[i]), gs);
      if constexpr (kDown) {
        out[int64_t(r) * kOutCols + col] = up;
      } else {
        const bf16_t gt = __hmul(__float2bfloat16_rn(gates[i]), gs);
        out[int64_t(r) * kOutCols + col] = __float2bfloat16_rn(
            apply_activation_f32<ActivationKind::kSiLU>(__bfloat162float(gt)) * __bfloat162float(up));
      }
    }
  }
  if (!kDown && cur_job >= 0) publish();
}

// One warp plans which rank runs each replicated home slot: heaviest first by its jobs' weight (ties in plan order),
// each on the lighter of its home and spare ranks; all ranks see the same routes, so the same plan. Consumes rank_jobs.
template <bool kWg>
SGL_DEVICE void
plan_replicas(const Params& p, int2 pair, const int32_t* slot_routes, int32_t* rank_jobs, int16_t* emap, int lane) {
  static_assert(kMaxReplicas == 32 && kMaxReplicaRanks == 8, "plan key layout");
  const int num_home = p.num_global_experts;
  const int per_rank = p.experts_per_rank;
  const int spares = p.spares_per_rank;
  // A replica with no home slot or no route to it has no job and stays out of the plan.
  const bool has_home = pair.x >= 0 && pair.x < num_home;
  const int routes = has_home ? slot_routes[pair.x] : 0;
  const int cost = kWg ? routes / kWgJobRoutes * wg_job_weight(kWgJobRoutes) + wg_job_weight(routes % kWgJobRoutes)
                       : (routes + kGroupRoutes - 1) / kGroupRoutes;
  const int home_rank = pair.x / per_rank;
  const int spare_rank = (pair.y - num_home) / spares;
  // Lane r holds the load of rank r: to begin with, the jobs of its home slots that the plan cannot move.
  if (cost > 0) atomicSub(&rank_jobs[home_rank], cost);
  __syncwarp();
  int load = lane < kMaxReplicaRanks ? rank_jobs[lane] : 0;
  // The largest key is the next replica to place: heaviest, then first in plan order; it names both of its ranks.
  uint32_t key = cost > 0 ? cost << 11 | (31 - lane) << 6 | home_rank << 3 | spare_rank : 0;
  bool moved = false;
  while (true) {
    const uint32_t next = __reduce_max_sync(0xffffffffu, key);
    if (next == 0u) break;
    const int home = (next >> 3) & 7;
    const int spare = next & 7;
    const bool to_spare = __shfl_sync(0xffffffffu, load, spare) < __shfl_sync(0xffffffffu, load, home);
    if (lane == (to_spare ? spare : home)) load += next >> 11;
    if (key == next) {
      moved = to_spare;
      key = 0u;
    }
  }
  // Repair: while the busiest rank (the lowest of equals) runs a replicated slot whose other rank would end below
  // it, the one that leaves that other rank lightest (the first in plan order of equals) moves there.
#pragma unroll 1
  for (int pass = 0; pass < kMaxReplicas; ++pass) {
    const uint32_t top =
        __reduce_max_sync(0xffffffffu, lane < kMaxReplicaRanks ? uint32_t(load) << 3 | (7 - lane) : 0u);
    const int other = moved ? home_rank : spare_rank;
    const uint32_t there = __shfl_sync(0xffffffffu, load, other) + cost;
    const bool here = cost > 0 && (moved ? spare_rank : home_rank) == 7 - int(top & 7);
    const uint32_t best = __reduce_min_sync(0xffffffffu, here && there < top >> 3 ? there << 5 | lane : ~0u);
    if (best == ~0u) break;
    // The mover's other rank and weight.
    const uint32_t mover = __shfl_sync(0xffffffffu, uint32_t(other) << 16 | cost, best & 31);
    if (lane == 7 - int(top & 7)) load -= mover & 0xffff;
    if (lane == int(mover >> 16)) load += mover & 0xffff;
    if (lane == int(best & 31)) moved = !moved;
  }
  if (moved) {
    emap[pair.x] = static_cast<int16_t>(spare_rank == p.ep_rank ? per_rank + (pair.y - num_home) % spares : -1);
  }
}

// The last CTA to get here advances the epoch: every CTA has read it (route), and none reads it again.
SGL_DEVICE void advance_epoch(const Params& p) {
  if (atomicAdd(p.workspace + 1, 1) == static_cast<int>(gridDim.x) - 1) {
    p.workspace[1] = 0;
    atomicAdd(p.workspace, 1);
  }
}

// Routing, identical on every CTA; the job count is left in scalars[0].
// The builds weigh replicas differently (plan_replicas), so every rank of a launch must run the same build.
template <class Cfg>
SGL_DEVICE void route(const Params& p, const Shared& s, uint8_t* smem, int32_t* scalars, int32_t*& published) {
  int16_t* emap = reinterpret_cast<int16_t*>(smem + Cfg::kEmapOffset);
  int16_t* route_eid = reinterpret_cast<int16_t*>(smem + Cfg::kRouteOffset);
  int32_t* counts = reinterpret_cast<int32_t*>(smem + Cfg::kExpertOffset);
  int32_t* bases = counts + kMaxLocalExperts;
  // Route lists: [32-route chunk][expert] routes, then the expert's routes in the chunks before.
  // In the ring and the buffers behind it, idle until the first copy.
  uint16_t* seen = reinterpret_cast<uint16_t*>(s.ring);
  static_assert(kMaxRoutes / 32 * kMaxLocalExperts * 2 <= Cfg::kEmapOffset);
  static_assert(kMaxLocalExperts <= 256 && kMaxLocalExperts <= Cfg::kCtaThreads - 32);  // id in 8 bits
  int32_t* slot_routes = reinterpret_cast<int32_t*>(smem + Cfg::kPlanOffset);
  int32_t* rank_jobs = slot_routes + kMaxGlobalExperts;
  constexpr int kJobRoutes = Cfg::kJobRoutes;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int num_routes = p.num_routes;
  const int num_experts = p.num_experts;
  const int num_global = p.num_global_experts;
  const bool planned = p.replica_pairs != nullptr;
  // Cold loads go out before anything waits for one.
  const int32_t epoch = tid == 0 ? p.workspace[0] : 0;
  const int2 replica = planned && tid < p.num_replicas ? p.replica_pairs[tid] : make_int2(-1, -1);
  const int32_t map0 = tid < num_global ? p.expert_map[tid] : -1;
  const int32_t id0 = tid < num_routes ? p.topk_ids[tid] : -1;
  for (int e = tid; e < num_experts; e += Cfg::kCtaThreads)
    counts[e] = 0;
  const int chunks = (num_routes + 31) / 32;
  for (int j = tid; j < chunks * num_experts; j += Cfg::kCtaThreads)
    seen[j] = 0;
  for (int g = tid; g < num_global; g += Cfg::kCtaThreads)
    slot_routes[g] = 0;
  if (tid < kMaxReplicaRanks) rank_jobs[tid] = 0;
  __syncthreads();
  if (tid == 0) scalars[1] = epoch;
  // Ids out of range become -1 before they are narrowed to 16 bits.
  for (int g = tid; g < num_global; g += Cfg::kCtaThreads) {
    const int32_t e = g == tid ? map0 : p.expert_map[g];
    emap[g] = static_cast<int16_t>(e >= 0 && e < num_experts ? e : -1);
  }
  for (int i = tid; i < num_routes; i += Cfg::kCtaThreads) {
    int32_t g = i == tid ? id0 : p.topk_ids[i];
    if (g < 0 || g >= num_global) g = -1;
    route_eid[i] = static_cast<int16_t>(g);
    if constexpr (Cfg::kWgmma) {
      if (g >= 0) {
        // A route adds the step its place in its job brings to the job's weight.
        const int at = atomicAdd(&slot_routes[g], 1) % kWgJobRoutes;
        const int more = wg_job_weight(at + 1) - wg_job_weight(at);
        if (more != 0 && planned) atomicAdd(&rank_jobs[g / p.experts_per_rank], more);
      }
    } else if (g >= 0 && atomicAdd(&slot_routes[g], 1) % kGroupRoutes == 0 && planned) {
      // Every kGroupRoutes-th route of a slot opens a job.
      atomicAdd(&rank_jobs[g / p.experts_per_rank], 1);
    }
  }
  __syncthreads();
  const int parity = scalars[1] & 1;
  published = p.workspace + 2 + parity * kWorkspaceJobs;
  // The other parity's counters are the next launch's: nothing reads them during this one.
  for (int j = blockIdx.x * Cfg::kCtaThreads + tid; j < kWorkspaceJobs; j += gridDim.x * Cfg::kCtaThreads) {
    p.workspace[2 + (parity ^ 1) * kWorkspaceJobs + j] = 0;
  }
  if (planned && warp == 0) plan_replicas<Cfg::kWgmma>(p, replica, slot_routes, rank_jobs, emap, lane);
  __syncthreads();
  // Routes per expert from its slots' counts.
  for (int g = tid; g < num_global; g += Cfg::kCtaThreads) {
    const int e = emap[g];
    if (e >= 0) atomicAdd(&counts[e], slot_routes[g]);
  }
  // A warp's lanes hold one 32-route chunk a turn: a route's rank among the chunk's routes of its expert rides in
  // the high byte of its id, and the first of them leaves the count.
  for (int i = tid; i - lane < num_routes; i += Cfg::kCtaThreads) {
    const int g = i < num_routes ? route_eid[i] : -1;
    const int e = g >= 0 ? emap[g] : -1;
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(peers & ((1u << lane) - 1));
    if (i < num_routes) {
      route_eid[i] = static_cast<int16_t>(e < 0 ? -1 : rank << 8 | e);
      if (blockIdx.x == 0) p.local_ids[i] = e;
      if (e >= 0 && rank == 0) seen[i / 32 * num_experts + e] = static_cast<uint16_t>(__popc(peers));
    }
  }
  __syncthreads();
  if (warp == 0) {
    int route_run = 0;
    int job_run = 0;
    int cost_run = 0;
    for (int e0 = 0; e0 < num_experts; e0 += 32) {
      const int e = e0 + lane;
      const int c = e < num_experts ? counts[e] : 0;
      const int nj = (c + kJobRoutes - 1) / kJobRoutes;
      // wgmma build: the padding starts every job's rows on a core matrix; `cost` is the weight of the expert's jobs.
      const int slots = Cfg::kWgmma ? wg_job_n(c) : c;
      const int cost = Cfg::kWgmma ? c / kJobRoutes * wg_job_weight(kJobRoutes) + wg_job_weight(c % kJobRoutes) : 0;
      int c_incl = slots, nj_incl = nj, cost_incl = cost;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const int c_up = __shfl_up_sync(0xffffffffu, c_incl, d);
        const int nj_up = __shfl_up_sync(0xffffffffu, nj_incl, d);
        const int cost_up = Cfg::kWgmma ? __shfl_up_sync(0xffffffffu, cost_incl, d) : 0;
        if (lane >= d) {
          c_incl += c_up;
          nj_incl += nj_up;
          cost_incl += cost_up;
        }
      }
      const int base = route_run + c_incl - slots;
      const int job_base = job_run + nj_incl - nj;
      if (e < num_experts) bases[e] = base;
      for (int k = 0; k < nj; ++k) {
        s.jobs[job_base + k] = Job{int16_t(e), int16_t(min(kJobRoutes, c - k * kJobRoutes)), base + k * kJobRoutes};
        if constexpr (Cfg::kWgmma) {
          s.job_cost[job_base + k] = static_cast<int16_t>(cost_run + cost_incl - cost + k * wg_job_weight(kJobRoutes));
        }
      }
      route_run += __shfl_sync(0xffffffffu, c_incl, 31);
      job_run += __shfl_sync(0xffffffffu, nj_incl, 31);
      if constexpr (Cfg::kWgmma) cost_run += __shfl_sync(0xffffffffu, cost_incl, 31);
    }
    if (lane == 0) {
      scalars[0] = job_run;
      if constexpr (Cfg::kWgmma) s.job_cost[job_run] = static_cast<int16_t>(cost_run);
    }
    __syncwarp();
    if constexpr (Cfg::kWgmma) {
      // This CTA's stages [scalars[2 + 2 g], scalars[3 + 2 g]) of GEMM g: an even share of its time,
      // a job's stages weighing as its wgmma N costs, and none past the last stage.
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        // log2 of a job's stages: gate/up has twice the down GEMM's
        const int shift = Cfg::kHShift + Cfg::kIShift + (i < 2);
        const uint32_t total = static_cast<uint32_t>(cost_run) << shift;
        // A share holds a stage of the heaviest job, so consecutive CTAs run consecutive stages (none is skipped).
        const uint32_t ctas = max(1u, min(gridDim.x, total / wg_job_weight(kJobRoutes)));
        const uint32_t cut = total * min(blockIdx.x + (i & 1), ctas) / ctas;
        int at = job_run << shift;
        for (int j0 = 0; j0 < job_run; j0 += 32) {
          const int j = min(j0 + lane, job_run - 1);
          const uint32_t first = static_cast<uint32_t>(s.job_cost[j]) << shift;
          const uint32_t end = static_cast<uint32_t>(s.job_cost[j + 1]) << shift;
          const uint32_t holds = __ballot_sync(0xffffffffu, first <= cut && cut < end);
          if (holds != 0) {
            const int src = __ffs(holds) - 1;
            const uint32_t job_first = __shfl_sync(0xffffffffu, first, src);
            const uint32_t weight = __shfl_sync(0xffffffffu, end - first, src) >> shift;
            at = (__shfl_sync(0xffffffffu, j, src) << shift) + (cut - job_first) / weight;
            break;
          }
        }
        if (lane == 0) scalars[2 + i] = at;
      }
    } else {
      // Lane 0: the first items of this CTA's four ranges, lane 1: their ends. 32-bit: under 10,000 CTAs.
      constexpr uint32_t kUp = Cfg::GateUp::kItemsPerJob;
      constexpr uint32_t kDown = Cfg::Down::kItemsPerJob;
      const uint32_t jobs = job_run;
      // Two thirds: part 1's down items then take as long as part 2's gate/up items.
      const uint32_t part = (2 * jobs + 1) / 3;
      const uint32_t cta = blockIdx.x + lane;
      const uint32_t up = jobs * kUp * cta / gridDim.x;
      // Even slots per CTA (two per gate/up item, one per down item); not monotone under 3 down items per CTA.
      const uint32_t down = jobs * kDown >= 3 * gridDim.x ? jobs * (2 * kUp + kDown) * cta / gridDim.x - 2 * up
                                                          : jobs * kDown * cta / gridDim.x;
      const uint32_t up1 = up * part / max(jobs, 1u);
      const uint32_t down1 = down * part / max(jobs, 1u);
      if (lane < 2) {
        int32_t* share = scalars + 2 + 4 * lane;
        share[0] = up1;
        share[1] = part * kUp + up - up1;
        share[2] = down1;
        share[3] = part * kDown + down - down1;
      }
      __syncwarp();
    }
  } else if (tid - 32 < num_experts) {
    // Meanwhile a thread per expert: its routes in each chunk become its routes in the chunks before.
    int before = 0;
    for (int c = 0; c < chunks; ++c) {
      uint16_t& n = seen[c * num_experts + tid - 32];
      before += n;
      n = static_cast<uint16_t>(before - n);
    }
  }
  __syncthreads();
  // Route lists in route order.
  for (int i = tid; i < num_routes; i += Cfg::kCtaThreads) {
    const int e = route_eid[i];
    if (e >= 0)
      s.route_list[bases[e & 255] + seen[i / 32 * num_experts + (e & 255)] + (e >> 8)] = static_cast<int16_t>(i);
  }
  // `seen` lies where the ring's first copies land: its generic-proxy accesses are ordered before the async proxy's.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
}

// ---- The wgmma build. A group is 256 weight columns of a job, a stage 256 of K of a group;
// a warpgroup sums 64 columns over K in its registers. A group two CTAs share goes between them as its running sums.

SGL_DEVICE void
tensor_copy_g2s(void* smem, const CUtensorMap* map, int32_t stage, int32_t block, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], "
      "[%1, {%2, %3, %4}], [%5], %6;" ::"r"(to_shared(smem)),
      "l"(map),
      "r"(0),
      "r"(stage * kWgStageGroups),
      "r"(block),
      "r"(to_shared(bar)),
      "l"(policy)
      : "memory");
}

// This CTA's pieces of a GEMM's stages [lo, end), last group first: the group it starts and hands on,
// the groups it runs whole, and last the group the CTA before it started (handed over by then).
template <class Cfg>
struct WgGemm {
  bool down;
  int job_shift;    // log2 of a job's groups
  int stage_shift;  // log2 of a group's stages
  int lo;
  int end;
  // The piece: stages [s0, s1) of `group`, a group of job `job`.
  int group;
  int job;
  int s0;
  int s1;
  SGL_DEVICE explicit WgGemm(bool down)
      : down(down),
        job_shift(down ? Cfg::kHShift : Cfg::kIShift + 1),
        stage_shift(down ? Cfg::kIShift : Cfg::kHShift) {}
  SGL_DEVICE void start(const int32_t* range) {
    lo = range[2 * down];
    end = range[2 * down + 1];
  }
  SGL_DEVICE bool next() {
    if (end <= lo) return false;
    group = (end - 1) >> stage_shift;
    const int base = group << stage_shift;
    s0 = max(lo, base) - base;
    s1 = end - base;
    end = base + s0;
    job = group >> job_shift;
    return true;
  }
};

// ---- Every thread: the gate/up rows of every job as its stages' core matrices,
// in the output buffer (free until the down GEMM stores). A warp moves 8 rows x 32 of K: four 128-byte core matrices.
template <class Cfg>
SGL_DEVICE void wg_gather(const Params& p, const Shared& s, int num_jobs, int32_t* sync) {
  constexpr int kK = Cfg::kHidden;
  constexpr int kPieces = kK / 32;  // per 8 routes
  const int lane = threadIdx.x % 32;
  const int warps = Cfg::kCtaThreads / 32;
  const int stride = gridDim.x * warps;
  int piece = blockIdx.x * warps + threadIdx.x / 32;
  for (int j = 0; j < num_jobs; ++j) {
    const Job jb = s.jobs[j];
    const int n8 = wg_job_n(jb.count) / 8;
    const int first = (jb.first / 8) * kPieces;
    for (; piece < first + n8 * kPieces; piece += stride) {
      const int local = piece - first;
      const int n = (local / kPieces) * 8 + lane % 8;
      const int k8 = (local % kPieces) * 4 + lane / 8;
      if (n < jb.count) {
        const int route = s.route_list[jb.first + n];
        const int4 v = *reinterpret_cast<const int4*>(p.x + int64_t(route / p.top_k) * kK + k8 * 8);
        bf16_t* stage = p.y + int64_t(jb.first) * kK + (k8 / 32) * (n8 * (kWgXGroupBytes / 2));
        *reinterpret_cast<int4*>(stage + (n / 8) * (kWgXGroupBytes / 2) + (k8 % 32) * 64 + (n % 8) * 8) = v;
      }
    }
  }
  // Every CTA's rows must be visible GPU-wide before the count that releases them.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) add_release(sync + kWgSyncGathered, 1);
}

// ---- Producer (one thread): a stage per ring slot: block b of the group at slot position b, then the job's rows.
template <class Cfg, int kStages>
SGL_DEVICE void wg_produce(const Params& p, const Shared& s, const int32_t* range, const int32_t* sync) {
  const uint64_t policy = evict_first_policy();
  Pipe ring;
#pragma unroll 1
  for (int ph = 0; ph < 2; ++ph) {
    WgGemm<Cfg> g(ph != 0);
    bool rows_ready = false;
    const CUtensorMap* w_map = g.down ? &p.w2_map : &p.w13_map;
    const CUtensorMap* s_map = g.down ? &p.s2_map : &p.s13_map;
    const bf16_t* rows = g.down ? p.inter : p.y;
    const int k = g.down ? Cfg::kInter : Cfg::kHidden;
    const int job_blocks = g.down ? Cfg::kHidden / kBlockCols : 2 * Cfg::kInter / kBlockCols;
    const int group_blocks = g.down ? kConsumerWarps : kConsumerWarps / 2;
    // A group's second box: the next 8 down blocks, or the up blocks of its 8 gate blocks.
    const int half = g.down ? kConsumerWarps / 2 : Cfg::kInter / kBlockCols;
    g.start(range);
    while (g.next()) {
      const Job jb = s.jobs[g.job];
      const int block = jb.expert * job_blocks + (g.group - (g.job << g.job_shift)) * group_blocks;
      const uint32_t x_bytes = wg_job_n(jb.count) * (kWgXGroupBytes / 8);
      const uint8_t* x = reinterpret_cast<const uint8_t*>(rows + int64_t(jb.first) * k);
#pragma unroll 1
      for (int st = g.s0; st < g.s1; ++st) {
        ptx::mbar_wait_parity(&s.empty[ring.index], ring.phase ^ 1);
        uint64_t* bar = &s.full[ring.index];
        uint8_t* slot = s.ring + ring.index * kWgSlotBytes;
        ptx::mbar_arrive_expect_tx(bar, kWgWeightBytes + x_bytes);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          tensor_copy_g2s(slot + h * (8 * kWgBlockCodeBytes), w_map, st, block + h * half, bar, policy);
          tensor_copy_g2s(slot + kWgCodeBytes + h * (8 * kWgBlockScaleBytes), s_map, st, block + h * half, bar, policy);
        }
        if (!rows_ready) {
          // The first weights are in flight while the rows are not there yet:
          // every CTA has stored its gathered rows (then: its intermediate rows).
          while (load_acquire(sync + kWgSyncGathered + ph) < static_cast<int>(gridDim.x)) {
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
          rows_ready = true;
        }
        bulk_copy_g2s(slot + kWgWeightBytes, x + int64_t(st) * x_bytes, x_bytes, bar);
        ring.advance(kStages);
      }
    }
  }
}

// ---- Consumers.
struct WgState {
  int wg;  // warpgroup: which 64 columns of each group it sums
  int r;   // warp within the warpgroup: the block
  int lane;
  uint32_t k8;
  uint32_t k16;
  uint32_t k_or;
  uint32_t desc_hi;   // the route stride of the wgmma descriptor
  uint32_t code_off;  // this lane's codes and scales in a slot, per GEMM
  uint32_t scale_off;
  Pipe ring;
};

// `stages` stages of one group added to `sum` in the 8-route build's order: per K segment (a sixteenth of K),
// a chain over its even k16 steps and one over its odd steps, chain 0 + chain 1 onto the sum, segments in K order.
template <int kN, int kSeg, int kStages>
SGL_DEVICE void wg_sum(const Shared& s, WgState& c, int stages, float (&sum)[kN / 2]) {
  static_assert(kWgStageGroups % kSeg == 0, "a K segment must not straddle stages");
  float acc[2][kN / 2];
  uint32_t a[2][4][4];
  // wgmma descriptor of unswizzled K-major core matrices (8 routes x 8 K, 128 B): 128 B apart along K,
  // one stage of 8 routes apart along the routes. Low word: the first matrix's shared address / 16, K stride above it.
  const uint32_t desc0 = (to_shared(s.ring + kWgWeightBytes) >> 4) | ((128 >> 4) << 16);
#pragma unroll 1
  for (int st = 0; st < stages; ++st) {
    ptx::mbar_wait_parity(&s.full[c.ring.index], c.ring.phase);
    const uint8_t* stage = s.ring + c.ring.index * kWgSlotBytes;
    // Warp-wide votes on the slot and a running descriptor: ptxas then keeps it in uniform registers.
    static_assert(kStages <= 3, "the votes cover ring slots 0 to 2");
    const uint32_t lo = desc0 + (__any_sync(0xffffffffu, c.ring.index == 1) ? kWgSlotBytes >> 4 : 0u) +
                        (__any_sync(0xffffffffu, c.ring.index == 2) ? 2 * (kWgSlotBytes >> 4) : 0u);
    uint64_t desc = uint64_t(c.desc_hi) << 32 | lo;
#pragma unroll
    for (int lg = 0; lg < kWgStageGroups; ++lg) {
      const int4 q = *reinterpret_cast<const int4*>(stage + c.code_off + lg * kGroupCodeBytes);
      const uint2 sw = *reinterpret_cast<const uint2*>(stage + c.scale_off + lg * kGroupScaleBytes);
      uint32_t sp[4];
      scale_pairs(sw.x, c.k16, c.k_or, sp[0], sp[1]);
      scale_pairs(sw.y, c.k16, c.k_or, sp[2], sp[3]);
      const uint32_t* qw = reinterpret_cast<const uint32_t*>(&q);
      // A fragments are double-buffered: a buffer is rewritten only after its wgmma group retired.
      uint32_t (&ab)[4][4] = a[lg % 2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        decode_step(qw[i], sp[i], c.k8, ab[i]);
      fence_accumulators(acc);
      cute::warpgroup_arrive();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gmma<kN>(ab[i], desc, acc[i % 2], lg % kSeg != 0 || i >= 2);
        desc += 16;
      }
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<1>();
      fence_accumulators(acc);
      if ((lg + 1) % kSeg == 0) {
        cute::warpgroup_wait<0>();
        fence_accumulators(acc);
#pragma unroll
        for (int i = 0; i < kN / 2; ++i)
          sum[i] = add_keep_subnormals(sum[i], add_keep_subnormals(acc[0][i], acc[1][i]));
      }
    }
    // Every wgmma that reads this slot's rows has retired.
    if (c.lane == 0) ptx::mbar_arrive(&s.empty[c.ring.index]);
    c.ring.advance(kStages);
  }
}

template <class Cfg, int kStages, int kN>
SGL_DEVICE void wg_piece(const Params& p, const Shared& s, WgState& c, WgGemm<Cfg> g, Job jb, int gi, int32_t* sync) {
  constexpr int kSegUp = Cfg::kHidden / (kConsumerWarps * kGroupK);
  constexpr int kSegDown = Cfg::kInter / (kConsumerWarps * kGroupK);
  constexpr int kConsumers = kConsumerWarps * 32;
  const int tid = threadIdx.x;
  alignas(16) float sum[kN / 2] = {};
  float4* hand = p.hand + (int64_t(blockIdx.x) * kConsumers + tid) * (kWgJobRoutes / 8);
  int32_t* flag = sync + (g.down ? kWgMaxCtas : 0) + blockIdx.x;
  if (g.s0 > 0) {
    if (tid == 0) {
      while (load_acquire(flag) == 0) {
      }
    }
    named_barrier(kWgAllBar, kConsumers);
    // Another CTA's stores: not through this SM's L1.
#pragma unroll
    for (int i = 0; i < kN / 8; ++i)
      reinterpret_cast<float4*>(sum)[i] = __ldcg(hand + i);
  }
  if (kSegUp != kSegDown && g.down) {
    wg_sum<kN, kSegDown, kStages>(s, c, g.s1 - g.s0, sum);
  } else {
    wg_sum<kN, kSegUp, kStages>(s, c, g.s1 - g.s0, sum);
  }
  if (g.s1 < 1 << g.stage_shift) {
    // The next CTA finishes this group from these sums.
#pragma unroll
    for (int i = 0; i < kN / 8; ++i)
      hand[kConsumers * (kWgJobRoutes / 8) + i] = reinterpret_cast<const float4*>(sum)[i];
    __threadfence();
    named_barrier(kWgAllBar, kConsumers);
    if (tid == 0) add_release(flag + 1, 1);
    return;
  }
  const int unit = gi * 4 + c.wg;
  const bf16x2_t gs = __bfloat162bfloat162((g.down ? p.w2_gs : p.w13_gs)[jb.expert]);
  bf16_t* tile = s.staging + c.wg * (kWgJobRoutes * kWgOutStride);
  stage_out<kN>(sum, gs, tile + kBlockCols * c.r, kWgOutStride, c.lane);
  named_barrier(1 + c.wg, 128);
  const int t128 = c.r * 32 + c.lane;
  if (g.down) {
    for (int i = t128; i < kN * 8; i += 128) {
      const int n = i >> 3;
      const int ch = i & 7;
      if (n < jb.count) {
        *reinterpret_cast<int4*>(p.y + int64_t(s.route_list[jb.first + n]) * Cfg::kHidden + unit * 64 + ch * 8) =
            *reinterpret_cast<const int4*>(tile + n * kWgOutStride + ch * 8);
      }
    }
  } else {
    // 32 gate columns, then their up columns: silu_and_mul into the down GEMM's core matrices (K = unit * 32 on).
    for (int i = t128; i < kN * 4; i += 128) {
      const int n = i >> 2;
      const int ch = i & 3;
      const int4 gate_v = *reinterpret_cast<const int4*>(tile + n * kWgOutStride + ch * 8);
      const int4 up_v = *reinterpret_cast<const int4*>(tile + n * kWgOutStride + 32 + ch * 8);
      int4 res_v;
      silu_and_mul_x8(gate_v, up_v, res_v);
      bf16_t* stage = p.inter + int64_t(jb.first) * Cfg::kInter + (unit / 8) * (kN / 8 * (kWgXGroupBytes / 2));
      *reinterpret_cast<int4*>(stage + (n / 8) * (kWgXGroupBytes / 2) + ((unit % 8) * 4 + ch) * 64 + (n % 8) * 8) =
          res_v;
    }
  }
}

template <class Cfg, int kStages>
SGL_DEVICE void wg_consume(const Params& p, const Shared& s, const int32_t* range, WgState& c, int32_t* sync) {
#pragma unroll 1
  for (int ph = 0; ph < 2; ++ph) {
    WgGemm<Cfg> g(ph != 0);
    // Slot position of this warp's block: down 4 per warpgroup; gate/up 2 gate blocks, then 8 on, their up blocks.
    const int pos = g.down ? 4 * c.wg + c.r : (kConsumerWarps / 2) * (c.r / 2) + 2 * c.wg + c.r % 2;
    c.code_off = pos * kWgBlockCodeBytes + c.lane * 16;
    c.scale_off = kWgCodeBytes + pos * kWgBlockScaleBytes + (c.lane / 4) * 8;
    g.start(range);
    while (g.next()) {
      const int gi = g.group - (g.job << g.job_shift);
      const Job jb = s.jobs[g.job];
      // Instantiated per width: ptxas serializes wgmmas whose width is picked at run time.
      if (jb.count <= 8) {
        wg_piece<Cfg, kStages, 8>(p, s, c, g, jb, gi, sync);
      } else if (jb.count <= 16) {
        wg_piece<Cfg, kStages, 16>(p, s, c, g, jb, gi, sync);
      } else if (jb.count <= 24) {
        wg_piece<Cfg, kStages, 24>(p, s, c, g, jb, gi, sync);
      } else {
        wg_piece<Cfg, kStages, 32>(p, s, c, g, jb, gi, sync);
      }
    }
    if (!g.down) {
      // Every consumer's intermediate stores must be visible GPU-wide before the count that releases them.
      __threadfence();
      named_barrier(kWgAllBar, kConsumerWarps * 32);
      if (threadIdx.x == 0) add_release(sync + kWgSyncGathered + 1, 1);
    }
  }
}

template <int kH, int kI, int kStages>
__global__ __launch_bounds__(kWgThreads, 1) void nvfp4_moe_decode_wgmma_kernel(const __grid_constant__ Params p) {
  using Cfg = WgConfig<kH, kI, kStages>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128 - (to_shared(smem_raw) & 127)) & 127);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + Cfg::kBarOffset);
  Shared s{};
  s.ring = smem;
  s.route_list = reinterpret_cast<int16_t*>(smem + Cfg::kRouteOffset) + kMaxRoutes;
  s.jobs = reinterpret_cast<Job*>(smem + Cfg::kJobOffset);
  s.full = bars;
  s.empty = bars + kStages;
  s.staging = reinterpret_cast<bf16_t*>(smem + Cfg::kStagingOffset);
  s.job_cost = reinterpret_cast<int16_t*>(smem + Cfg::kCostOffset);
  int32_t* scalars = reinterpret_cast<int32_t*>(bars + 2 * kStages);
  if (threadIdx.x == 0) {
    for (int i = 0; i < kStages; ++i) {
      ptx::mbar_init(&s.full[i], 1);
      ptx::mbar_init(&s.empty[i], kConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  int32_t* sync = nullptr;
  route<Cfg>(p, s, smem, scalars, sync);
  PDLTriggerSecondary<true>();
  wg_gather<Cfg>(p, s, scalars[0], sync);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  // setmaxnreg: 640 threads launch with 96 registers each; warps 16-19 give theirs up for the consumers.
  if (warp >= kConsumerWarps) {
    cutlass::arch::warpgroup_reg_dealloc<24>();
    if (threadIdx.x == kWgThreads - 1) advance_epoch(p);
    if (warp == kConsumerWarps && lane == 0) wg_produce<Cfg, kStages>(p, s, scalars + 2, sync);
    return;
  }
  cutlass::arch::warpgroup_reg_alloc<112>();
  WgState c{warp / 4, warp % 4, lane, 8u + p.zero, 16u + p.zero, 0x40004000u + p.zero, (kWgXGroupBytes >> 4) + p.zero};
  wg_consume<Cfg, kStages>(p, s, scalars + 2, c, sync);
}

// The 8-route build.
template <int kH, int kI, int kStages>
__global__ __launch_bounds__(kThreads, 1) void nvfp4_moe_decode_kernel(const __grid_constant__ Params p) {
  using Cfg = Config<kH, kI, kStages>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((128 - (to_shared(smem_raw) & 127)) & 127);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + Cfg::kBarOffset);
  const Shared s{
      .ring = smem + Cfg::kRingOffset,
      .xbuf = smem + Cfg::kXOffset,
      .partials = reinterpret_cast<float4*>(smem + Cfg::kPartialOffset),
      .route_list = reinterpret_cast<int16_t*>(smem + Cfg::kRouteOffset) + kMaxRoutes,
      .jobs = reinterpret_cast<Job*>(smem + Cfg::kJobOffset),
      .full = bars,
      .empty = bars + kStages,
      .x_full = bars + 2 * kStages,
      .x_empty = bars + 2 * kStages + 1,
      .p_full = bars + 2 * kStages + 2,
      .p_empty = bars + 2 * kStages + 2 + Cfg::kPartialBufs,
  };
  int32_t* scalars = reinterpret_cast<int32_t*>(bars + 2 * kStages + 2 + 2 * Cfg::kPartialBufs);
  if (threadIdx.x == 0) {
    for (int i = 0; i < kStages; ++i) {
      ptx::mbar_init(&s.full[i], 1);
      ptx::mbar_init(&s.empty[i], kConsumerWarps);
    }
    ptx::mbar_init(s.x_full, 1);
    ptx::mbar_init(s.x_empty, kConsumerWarps);
    for (int i = 0; i < Cfg::kPartialBufs; ++i) {
      ptx::mbar_init(&s.p_full[i], kConsumerWarps);
      ptx::mbar_init(&s.p_empty[i], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  int32_t* published = nullptr;
  route<Cfg>(p, s, smem, scalars, published);
  // A programmatic dependent (the finalize) may take an SM once this CTA exits; it waits for the whole grid.
  PDLTriggerSecondary<true>();
  // The jobs in two parts, to store a part's rows before its down weights arrive.
  using Up = typename Cfg::GateUp;
  using Down = typename Cfg::Down;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const Items up1{scalars[2], scalars[6]};
  const Items up2{scalars[3], scalars[7]};
  const Items down1{scalars[4], scalars[8]};
  const Items down2{scalars[5], scalars[9]};
  if (warp == 0) {
    if (lane == 0) {
      const uint64_t policy = evict_first_policy();
      Pipe ring;
      produce<Cfg, Up, kStages, false>(p, s, up1, ring, policy);
      produce<Cfg, Up, kStages, false>(p, s, up2, ring, policy);
      produce<Cfg, Down, kStages, true>(p, s, down1, ring, policy);
      produce<Cfg, Down, kStages, true>(p, s, down2, ring, policy);
    }
  } else if (warp == 1) {
    if (lane == 0) advance_epoch(p);
    Pipe pbuf;
    reduce<Cfg, Up, false>(p, s, up1, pbuf, published);
    reduce<Cfg, Up, false>(p, s, up2, pbuf, published);
    reduce<Cfg, Down, true>(p, s, down1, pbuf, published);
    reduce<Cfg, Down, true>(p, s, down2, pbuf, published);
  } else if (warp < 2 + kConsumerWarps) {
    ConsumerState c{
        .cw = warp - 2,
        .lane = lane,
        .k8 = 8u + p.zero,
        .k16 = 16u + p.zero,
        .k_or = 0x40004000u + p.zero,
        .ring = {},
        .pbuf = {},
        .x_loads = 0};
    consume<Cfg, Up, kStages>(s, up1, c);
    consume<Cfg, Up, kStages>(s, up2, c);
    consume<Cfg, Down, kStages>(s, down1, c);
    consume<Cfg, Down, kStages>(s, down2, c);
  } else if (threadIdx.x == 32 * (2 + kConsumerWarps)) {
    int x_loads = 0;
    produce_rows<Cfg, Up, false>(p, s, up1, x_loads, published);
    produce_rows<Cfg, Up, false>(p, s, up2, x_loads, published);
    produce_rows<Cfg, Down, true>(p, s, down1, x_loads, published);
    produce_rows<Cfg, Down, true>(p, s, down2, x_loads, published);
  }
}

}  // namespace device::nvfp4_moe_decode

/// \tparam kWgmma  the wgmma build (jobs of up to 32 routes) instead of the 8-route build
template <int kH, int kI, int kStages, bool kWgmma>
struct Nvfp4MoeDecode {
  using TensorView = tvm::ffi::TensorView;
  using Cfg = std::conditional_t<
      kWgmma,
      device::nvfp4_moe_decode::WgConfig<kH, kI, kStages>,
      device::nvfp4_moe_decode::Config<kH, kI, kStages>>;
  // Only this build's kernel is instantiated.
  static constexpr auto kernel = [] {
    if constexpr (kWgmma) {
      return &device::nvfp4_moe_decode::nvfp4_moe_decode_wgmma_kernel<kH, kI, kStages>;
    } else {
      return &device::nvfp4_moe_decode::nvfp4_moe_decode_kernel<kH, kI, kStages>;
    }
  }();

  template <class T>
  static T* data(TensorView t) {
    return static_cast<T*>(t.data_ptr());
  }

  /// \brief Most co-resident CTAs on `device_id`, after raising the shared-memory limit there (once per device).
  static int64_t max_resident_ctas(int device_id) {
    using namespace host;
    static runtime::DeviceCacheMap<int64_t, 0> cache;
    return cache.get_cached(device_id, /*use_cache=*/true, [](int32_t device_id) {
      tvm::ffi::CUDADeviceGuard guard(device_id);
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSmemBytes));
      const auto blocks_per_sm = runtime::get_blocks_per_sm(kernel, Cfg::kCtaThreads, Cfg::kSmemBytes);
      return int64_t(blocks_per_sm) * runtime::get_sm_count(device_id);
    });
  }

  /// \brief Both expert GEMMs of one EP rank's routes, in one cooperative launch.
  static void
  run(TensorView x,
      TensorView inter,
      TensorView y,
      TensorView w13,
      TensorView w13_scales,
      TensorView w13_gs,
      TensorView w2,
      TensorView w2_scales,
      TensorView w2_gs,
      TensorView topk_ids,
      TensorView expert_map,
      TensorView local_ids,
      TensorView workspace,
      int64_t num_ctas,
      tvm::ffi::Optional<TensorView> replica_pairs,
      int64_t experts_per_rank,
      int64_t spares_per_rank,
      int64_t ep_rank) {
    using namespace host;
    namespace dev = device::nvfp4_moe_decode;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto tokens = SymbolicSize{"num_tokens"};
    auto routes = SymbolicSize{"num_routes"};
    auto experts = SymbolicSize{"experts"};
    TensorMatcher({tokens, kH}).with_dtype<bf16_t>().with_device(device).verify(x);
    auto inter_rows = SymbolicSize{"inter_rows"};
    auto y_rows = SymbolicSize{"y_rows"};
    TensorMatcher({kWgmma ? inter_rows : routes, kI}).with_dtype<bf16_t>().with_device(device).verify(inter);
    TensorMatcher({kWgmma ? y_rows : routes, kH}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({experts, 2 * kI / 16, kH / 64, 32, 4}).with_dtype<int32_t>().with_device(device).verify(w13);
    TensorMatcher({experts, 2 * kI / 16, kH / 64, 8, 8}).with_device(device).verify(w13_scales);
    TensorMatcher({experts, kH / 16, kI / 64, 32, 4}).with_dtype<int32_t>().with_device(device).verify(w2);
    TensorMatcher({experts, kH / 16, kI / 64, 8, 8}).with_device(device).verify(w2_scales);
    TensorMatcher({experts}).with_dtype<bf16_t>().with_device(device).verify(w13_gs);
    TensorMatcher({experts}).with_dtype<bf16_t>().with_device(device).verify(w2_gs);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_map);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    TensorMatcher({dev::kWorkspaceInts}).with_dtype<int32_t>().with_device(device).verify(workspace);
    RuntimeCheck(tokens.unwrap() > 0, "the decode MoE kernel needs at least one token");
    RuntimeCheck(routes.unwrap() <= dev::kMaxRoutes, "too many routes for the decode MoE kernel");
    RuntimeCheck(routes.unwrap() % tokens.unwrap() == 0, "routes must be tokens x top_k");
    RuntimeCheck(experts.unwrap() <= dev::kMaxLocalExperts, "too many local experts");
    RuntimeCheck(expert_map.size(0) <= dev::kMaxGlobalExperts, "too many experts");
    const int64_t max_ctas = max_resident_ctas(device.unwrap().device_id);
    RuntimeCheck(
        num_ctas >= 1 && num_ctas <= max_ctas,
        "the decode MoE kernel's ",
        num_ctas,
        " CTAs must all be resident at once; at most ",
        max_ctas);

    auto params = dev::Params{
        .w13 = data<const uint8_t>(w13),
        .w13_scales = data<const uint8_t>(w13_scales),
        .w2 = data<const uint8_t>(w2),
        .w2_scales = data<const uint8_t>(w2_scales),
        .w13_gs = data<const bf16_t>(w13_gs),
        .w2_gs = data<const bf16_t>(w2_gs),
        .x = data<const bf16_t>(x),
        .inter = data<bf16_t>(inter),
        .y = data<bf16_t>(y),
        .topk_ids = data<const int32_t>(topk_ids),
        .expert_map = data<const int32_t>(expert_map),
        .local_ids = data<int32_t>(local_ids),
        .workspace = data<int32_t>(workspace),
        .num_routes = static_cast<int32_t>(routes.unwrap()),
        .top_k = static_cast<int32_t>(routes.unwrap() / tokens.unwrap()),
        .num_experts = static_cast<int32_t>(experts.unwrap()),
        .num_global_experts = static_cast<int32_t>(expert_map.size(0)),
        .zero = 0,
        .replica_pairs = nullptr,
        .num_replicas = 0,
        .experts_per_rank = static_cast<int32_t>(experts_per_rank),
        .spares_per_rank = static_cast<int32_t>(spares_per_rank),
        .ep_rank = static_cast<int32_t>(ep_rank),
    };
    if constexpr (kWgmma) {
      const auto view = [](TensorView w, bool codes) {
        const auto type = codes ? CU_TENSOR_MAP_DATA_TYPE_UINT64 : CU_TENSOR_MAP_DATA_TYPE_UINT8;
        const int64_t n = w.size(0) * w.size(1);
        return nvfp4_wgmma::encode_3d(
            w.data_ptr(), type, n, w.size(2), 64, codes ? 8 : 1, 8, CU_TENSOR_MAP_SWIZZLE_NONE, dev::kWgStageGroups);
      };
      params.w13_map = view(w13, true);
      params.s13_map = view(w13_scales, false);
      params.w2_map = view(w2, true);
      params.s2_map = view(w2_scales, false);
      // Padded route slots index both buffers; inter ends with the CTAs' hand-over sums.
      const int64_t slots = routes.unwrap() + 7 * std::min(experts.unwrap(), routes.unwrap());
      const int64_t hand_bytes = num_ctas * dev::kConsumerWarps * 32 * (dev::kWgJobRoutes / 2) * 4;
      RuntimeCheck(num_ctas <= dev::kWgMaxCtas, "too many CTAs for the wgmma build");
      RuntimeCheck(y.size(0) >= slots, "y must hold ", slots, " rows");
      RuntimeCheck(inter.size(0) * kI * 2 >= slots * kI * 2 + hand_bytes, "inter must hold the slots and the sums");
      params.hand = reinterpret_cast<float4*>(params.inter + slots * kI);
    }
    if (replica_pairs.has_value()) {
      const int64_t num_home = expert_map.size(0);
      RuntimeCheck(
          experts_per_rank > 0 && spares_per_rank > 0 && num_home % experts_per_rank == 0 &&
              num_home / experts_per_rank <= dev::kMaxReplicaRanks &&
              experts_per_rank + spares_per_rank <= experts.unwrap(),
          "bad replica geometry");
      auto num_replicas = SymbolicSize{"num_replicas"};
      TensorMatcher({num_replicas, 2}).with_dtype<int32_t>().with_device(device).verify(replica_pairs.value());
      RuntimeCheck(num_replicas.unwrap() <= dev::kMaxReplicas, "at most 32 replica pairs");
      params.replica_pairs = data<const int2>(replica_pairs.value());
      params.num_replicas = static_cast<int32_t>(num_replicas.unwrap());
    }
    // Cooperative: a grid that cannot be resident at once fails to launch rather than hang (also when captured).
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(num_ctas));
    config.blockDim = dim3(Cfg::kCtaThreads);
    config.dynamicSmemBytes = Cfg::kSmemBytes;
    config.stream = LaunchKernel::resolve_device(device.unwrap());
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    config.attrs = &cooperative;
    config.numAttrs = 1;
    RuntimeDeviceCheck(cudaLaunchKernelEx(&config, kernel, params));
  }
};

}  // namespace sglang
