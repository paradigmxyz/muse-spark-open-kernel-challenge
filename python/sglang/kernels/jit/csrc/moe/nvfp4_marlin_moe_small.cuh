// Modified by EdDiboi, 2026-11-05: new file. Small-batch NVFP4 MoE engine (GEMM1 + SiLU-mul, GEMM2) that reads
// the experts in the Marlin layout produced by prepare_moe_nvfp4_layer_for_marlin.
// Modified by EdDiboi, 2026-11-14: run() takes use_pdl, so the startup check can launch K2 without PDL (device
// code unchanged).
// Modified by EdDiboi, 2026-11-18: UnitWalker carries the next segment's start instead of reloading seg_start
// after each step (works around a ptxas 13.0 miscompile of that load).
// Modified by EdDiboi, 2026-11-19: one producer thread loads each stage as two tensor-map boxes (codes, scales)
// instead of 64 per-lane bulk copies; the stage loop is compiled once per token-tile count.
//
// Weights are decoded with Marlin's own bit operations (gemm/marlin/dequant.h) and fed to mma.m16n8k16 in
// Marlin's mma_trans operand order (gemm/marlin_moe/marlin_template.h, Apache-2.0, Copyright (C) Marlin.2024
// Elias Frantar, modified by Neural Magic), so the operand values equal those of moe_wna16_marlin_gemm. Every
// GEMM output is bf16(bf16(acc) * global_scale) as in Marlin's write_result, and the SiLU-mul is the
// expression of elementwise/activation.cuh compiled with the same flags. Only the FP32 summation order differs.
//
// Launches, one stream, no cross-CTA waits:
//   K1 (plain launch): routing plan from topk_ids, GEMM1 units, SiLU-mul epilogue -> inter [routes, I]
//                      in expert-sorted route order; CTA 0 also writes slot_ids [routes] (local id or -1).
//   K2 (PDL on K1):    the same plan, weight prefetch, griddepcontrol.wait, GEMM2 units -> y [routes, H] in
//                      (token, slot) order, the layout Marlin's GEMM2 writes.
// Split-K partials are summed by the last arriving CTA in ks order 0..KS-1 (deterministic, no spinning).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../elementwise/activation.cuh"
#include "../gemm/marlin_moe/marlin_template.h"
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>

namespace sglang {

namespace nvfp4_moe_small {

inline constexpr int kComputeWarps = 8;  // 2 Marlin n64 tiles x 4 k-quarters
inline constexpr int kComputeThreads = kComputeWarps * 32;
inline constexpr int kNumWarps = kComputeWarps + 1;  // + 1 weight producer warp
inline constexpr int kThreads = kNumWarps * 32;

inline constexpr int kMaxRoutes = 2048;  // tokens * top_k
inline constexpr int kMaxExperts = 64;   // local experts
inline constexpr int kMaxChunks = kMaxRoutes / 32;
inline constexpr int kJobTokens = 32;  // tokens per job before the partial-budget split
inline constexpr int kSmallJobTokens = 8;
// Plan bounds for R = kMaxRoutes routes over at most kMaxExperts experts:
// - pre-jobs: an expert with c routes gives ceil(c / 32) <= c / 32 + 1 pre-jobs, so <= R/32 + 64 = 128.
// - final jobs: a pre-job of t routes stays one job or becomes ceil(t / 8) <= t / 8 + 7/8 jobs, so
//   <= R/8 + 7/8 * 128 = 368 <= 384.
// - segments: a pre-job gives one segment per k-split (KS <= 4) or <= ceil(32 / 8) = 4 KS-1 jobs, so
//   <= 4 * 128 = 512.
inline constexpr int kMaxPreJobs = 128;
inline constexpr int kMaxJobs = 384;
inline constexpr int kMaxSegs = 512;
inline constexpr int kMaxRowBlocks = 64;  // 128-channel row blocks per GEMM
inline constexpr int kMaxKSplit = 4;
inline constexpr int kMaxStages = 8;
inline constexpr int kSegKsShift = 12;
inline constexpr int kSegJobMask = (1 << kSegKsShift) - 1;

// One pipeline stage: 16 k16 rows x 2 tiles of codes (512 B per tile and row) and scales (64 B).
inline constexpr int kStageK16 = 16;
inline constexpr int kStageK = kStageK16 * 16;
inline constexpr int kStageCodeBytes = kStageK16 * 2 * 512;
inline constexpr int kStageScaleBytes = kStageK16 * 2 * 64;
inline constexpr int kStageBytes = kStageCodeBytes + kStageScaleBytes;
// Both boxes of a stage are tensor-map (TMA) destinations, which must be 128 B aligned.
static_assert(kStageCodeBytes % 128 == 0 && kStageBytes % 128 == 0);

// Activations of the current (job, k-slice): rows * (klen * 2 B) <= 64 KiB, plus a 16 B pad per row so
// the 8 rows of one ldmatrix land in different banks.
inline constexpr int kXsDataBytes = 64 * 1024;
inline constexpr int kXsBytes = kXsDataBytes + kJobTokens * 16;
// Cross-warp reduction: 2 tiles x 4 n8 tiles x 4 j x 32 lanes x 4 floats; reused by the epilogues.
inline constexpr int kRedBytes = 2 * 4 * 4 * 32 * 4 * 4;
inline constexpr int kHPitch = 64 + 8;   // GEMM1 epilogue transpose row pitch (bf16)
inline constexpr int kYPitch = 128 + 8;  // GEMM2 epilogue transpose row pitch (bf16)
inline constexpr int kUWords = 4 * 4 * 2 * 32;

struct alignas(16) Plan {
  uint64_t full[kMaxStages];
  uint64_t empty[kMaxStages];
  int32_t seg_start[kMaxSegs];  // cost prefix of the segment's first unit
  int32_t job_poff[kMaxJobs];   // float offset of the job's split-K partials
  int16_t ent[kMaxRoutes];      // sorted position q -> route index (token * top_k + slot)
  int16_t job_e[kMaxJobs];
  int16_t job_q0[kMaxJobs];
  uint16_t seg_code[kMaxSegs];  // job | ks << kSegKsShift
  uint8_t job_t[kMaxJobs];
  uint8_t job_ks[kMaxJobs];
  int32_t num_segs;
  int32_t num_jobs;
  int32_t lo;  // this CTA owns the units whose cost-prefix start lies in [lo, hi)
  int32_t hi;
  int32_t flag;
};

// Planner scratch, overlaid on the activation buffer (unused until the plan is done).
struct PlanTemp {
  uint16_t chunk_cnt[kMaxChunks * kMaxExperts];  // per 32-route chunk and expert; then exclusive prefix
  int16_t eid[kMaxRoutes];
  uint8_t rank[kMaxRoutes];
  int32_t cnt[kMaxExperts];
  int32_t eoff[kMaxExperts];
  int16_t pj_e[kMaxPreJobs];
  int16_t pj_q0[kMaxPreJobs];
  uint8_t pj_t[kMaxPreJobs];
  int32_t num_pre_jobs;
};
static_assert(sizeof(PlanTemp) <= kXsBytes);

template <int kStages>
struct SmemLayout {
  static_assert(kStages >= 2 && kStages <= kMaxStages);
  static constexpr int kRing = 0;
  static constexpr int kXs = kRing + kStages * kStageBytes;
  static constexpr int kRed = kXs + kXsBytes;
  static constexpr int kPlan = kRed + kRedBytes;
  static constexpr int kTotal = kPlan + static_cast<int>(sizeof(Plan));
  static_assert(kRing % 128 == 0 && kXs % 128 == 0 && kRed % 16 == 0 && kPlan % 16 == 0);
};

struct GemmParams {
  // Marlin codes [E, k/16, 2n] int32 and scale bytes [E, k/16, n] as tensor maps whose box is one stage of one
  // unit (stage_map); the TMA unit reads them from the kernel parameters.
  CUtensorMap w_map;
  CUtensorMap s_map;
  const int32_t* __restrict__ topk_ids;  // [routes]
  int32_t* __restrict__ slot_ids;        // [routes], written by K1 CTA 0
  const bf16_t* __restrict__ act;        // GEMM1: x [tokens, k]; GEMM2: inter [routes, k]
  const bf16_t* __restrict__ gs;         // [E], already x 2^119
  bf16_t* __restrict__ out;              // GEMM1: inter [routes, n/2]; GEMM2: y [routes, n]
  float* __restrict__ partials;
  int32_t* __restrict__ counters;  // [kMaxJobs, kMaxRowBlocks], zero between launches
  int32_t num_routes;
  int32_t top_k;
  int32_t num_tokens;
  int32_t expert_lo;
  int32_t num_local;
  int32_t n;                 // output channels of this GEMM (GEMM1: 2 * I, gate then up)
  int32_t k;                 // reduction length
  int32_t partial_capacity;  // floats
};
// TMA descriptors must be 64 B aligned; the type carries that alignment into the kernel parameters.
static_assert(alignof(CUtensorMap) >= 64);

// ---------------------------------------------------------------------------------------------------------
// Small device helpers

SGL_DEVICE uint32_t lanemask_lt() {
  uint32_t m;
  asm volatile("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

// IEEE add without the flush-to-zero that --use_fast_math (needed for the SiLU expression) would add; the
// split-K and cross-warp sums then round like Marlin's non-fast-math reduction.
SGL_DEVICE float add_rn(float a, float b) {
  float c;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
  return c;
}

SGL_DEVICE void bar_compute() {
  asm volatile("bar.sync 1, %0;" ::"n"(kComputeThreads) : "memory");
}

// Ring wait and release with a "memory" clobber, so the compiler cannot move the plain C++ loads of a stage
// across them (device::ptx::mbar_wait_parity / mbar_arrive carry no clobber). The PTX is the same.
SGL_DEVICE void ring_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n" ::"r"(device::ptx::to_shared(bar)),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void ring_release(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(device::ptx::to_shared(bar)) : "memory");
}

SGL_DEVICE int warp_incl_scan(int v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += t;
  }
  return v;
}

SGL_DEVICE int64_t warp_incl_scan64(int64_t v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int64_t t = __shfl_up_sync(0xffffffffu, v, d);
    if (lane >= d) v += t;
  }
  return v;
}

SGL_DEVICE int64_t warp_sum64(int64_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

SGL_DEVICE int warp_max(int v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

SGL_DEVICE void cp_async16_zfill(void* smem, const void* gmem, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(device::ptx::to_shared(smem)),
               "l"(gmem),
               "r"(valid ? 16 : 0)
               : "memory");
}

SGL_DEVICE void cp_async_commit_wait_all() {
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

SGL_DEVICE uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// One 5D tensor-map box at element coordinates {0, c1, c2, c3, c4} -> smem, completion counted on `bar`.
SGL_DEVICE void bulk_tensor_5d_load(
    void* smem, const CUtensorMap* map, int c1, int c2, int c3, int c4, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(device::ptx::to_shared(smem)),
      "l"(map),
      "r"(0),
      "r"(c1),
      "r"(c2),
      "r"(c3),
      "r"(c4),
      "r"(device::ptx::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE int round_up8(int t) {
  return (t + 7) & ~7;
}

// Smallest k-split whose activation slice fits the buffer (K <= 4096, so at most 4 for 32 tokens).
SGL_DEVICE int ks_for_capacity(int t_pad, int k) {
  int ks = 1;
  while (ks < kMaxKSplit && t_pad * (k / ks) * 2 > kXsDataBytes)
    ks *= 2;
  return ks;
}

// Cost of one unit: weight stages times (fixed decode work + per-n8-tile work). Tunable model.
SGL_DEVICE int unit_cost(int k, int ks, int t) {
  return (k / (ks * kStageK)) * (8 + round_up8(t) / 8);
}

// ---------------------------------------------------------------------------------------------------------
// Routing plan. Every CTA computes the same plan from topk_ids (integer math only, fixed loop orders).

SGL_DEVICE void write_pre_jobs(PlanTemp& tmp, int e, int cnt, int off, int nj, int start) {
  if (nj == 0) return;
  const int base = cnt / nj, rem = cnt % nj;
  for (int j = 0; j < nj; ++j) {
    const int idx = start + j;
    if (idx >= kMaxPreJobs) return;
    tmp.pj_e[idx] = static_cast<int16_t>(e);
    tmp.pj_q0[idx] = static_cast<int16_t>(off + j * base + min(j, rem));
    tmp.pj_t[idx] = static_cast<uint8_t>(base + (j < rem ? 1 : 0));
  }
}

// Warp 0: expert offsets and the pre-job list (experts ascending, <= kJobTokens routes per job).
SGL_DEVICE void plan_offsets(const GemmParams& p, PlanTemp& tmp, int lane) {
  const int e0 = lane, e1 = lane + 32;
  const int c0 = e0 < p.num_local ? tmp.cnt[e0] : 0;
  const int c1 = e1 < p.num_local ? tmp.cnt[e1] : 0;
  const int x0 = warp_incl_scan(c0, lane);
  const int tot0 = __shfl_sync(0xffffffffu, x0, 31);
  const int x1 = warp_incl_scan(c1, lane);
  const int off0 = x0 - c0, off1 = tot0 + x1 - c1;
  if (e0 < p.num_local) tmp.eoff[e0] = off0;
  if (e1 < p.num_local) tmp.eoff[e1] = off1;
  const int nj0 = (c0 + kJobTokens - 1) / kJobTokens;
  const int nj1 = (c1 + kJobTokens - 1) / kJobTokens;
  const int y0 = warp_incl_scan(nj0, lane);
  const int njt0 = __shfl_sync(0xffffffffu, y0, 31);
  const int y1 = warp_incl_scan(nj1, lane);
  write_pre_jobs(tmp, e0, c0, off0, nj0, y0 - nj0);
  write_pre_jobs(tmp, e1, c1, off1, nj1, njt0 + y1 - nj1);
  if (lane == 31) tmp.num_pre_jobs = min(njt0 + y1, kMaxPreJobs);
}

// Balance multiplier for the k-split (1, 2 or 4), then lowered while the split-K partials exceed the buffer.
// CTAs take contiguous cost ranges of whole units, so a plan of total cost C and largest unit cost c has the
// makespan estimate span = c * ceil(C / (grid * c)) (exact when every unit costs the same). A larger multiplier
// is taken only if it cuts span by >= 8%: the margin stands for the split-K work the cost leaves out (partial
// stores, fence, counter atomic, last-arriver sum, more units). As span >= C / grid and C is the same for every
// multiplier, a plan whose fill C / span is >= 92% is never split further.
SGL_DEVICE int choose_ks_shift(const GemmParams& p, const PlanTemp& tmp, int lane, int64_t& budget_out) {
  const int npj = tmp.num_pre_jobs;
  const int rb = p.n / 128, grid = static_cast<int>(gridDim.x);
  int64_t cost[3] = {0, 0, 0}, budget[3] = {0, 0, 0};
  int cmax[3] = {0, 0, 0};
  for (int j = lane; j < npj; j += 32) {
    const int t = tmp.pj_t[j], t_pad = round_up8(t);
    const int ksx = ks_for_capacity(t_pad, p.k);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const int ks = min(kMaxKSplit, ksx << s);
      const int c = unit_cost(p.k, ks, t);
      cost[s] += static_cast<int64_t>(ks) * c;
      cmax[s] = max(cmax[s], c);
      if (ks > 1) budget[s] += static_cast<int64_t>(ks) * p.n * t_pad;
    }
  }
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    cost[s] = warp_sum64(cost[s]) * rb;
    budget[s] = warp_sum64(budget[s]);
    cmax[s] = warp_max(cmax[s]);
  }
  // Fully unrolled with register selects so the per-shift sums never go to local memory. Span in cost / grid.
  int chosen = 0;
  int64_t chosen_span = 0;
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const int64_t span =
        cmax[s] > 0 ? (cost[s] + int64_t{grid} * cmax[s] - 1) / (int64_t{grid} * cmax[s]) * cmax[s] : 0;
    if (s == 0) {
      chosen_span = span;
    } else if (span < chosen_span && 100 * span <= 92 * chosen_span) {
      chosen = s;
      chosen_span = span;
    }
  }
  if (chosen == 2 && budget[2] > p.partial_capacity) chosen = 1;
  if (chosen == 1 && budget[1] > p.partial_capacity) chosen = 0;
  budget_out = chosen == 2 ? budget[2] : (chosen == 1 ? budget[1] : budget[0]);
  return chosen;
}

SGL_DEVICE void write_job(Plan& plan, int idx, int e, int q0, int t, int ks) {
  if (idx >= kMaxJobs) return;
  plan.job_e[idx] = static_cast<int16_t>(e);
  plan.job_q0[idx] = static_cast<int16_t>(q0);
  plan.job_t[idx] = static_cast<uint8_t>(t);
  plan.job_ks[idx] = static_cast<uint8_t>(ks);
}

// Final jobs: a pre-job keeps its k-split while the running partial total fits the buffer, otherwise it is
// split into <= kSmallJobTokens-token jobs without k-split (no partials). The op sizes the buffer for the
// largest possible multiplier-1 total, so this split only guards smaller buffers.
SGL_DEVICE void plan_jobs(const GemmParams& p, Plan& plan, const PlanTemp& tmp, int lane, int shift, bool over) {
  const int npj = tmp.num_pre_jobs;
  int64_t carry_p = 0;
  int carry_n = 0;
  for (int base = 0; base < npj; base += 32) {
    const int j = base + lane;
    const bool valid = j < npj;
    const int t = valid ? tmp.pj_t[j] : 0;
    const int t_pad = round_up8(t);
    const int ks = valid ? min(kMaxKSplit, ks_for_capacity(t_pad, p.k) << shift) : 1;
    const int64_t pj = (valid && ks > 1) ? static_cast<int64_t>(ks) * p.n * t_pad : 0;
    const int64_t scan_p = warp_incl_scan64(pj, lane);
    const int64_t incl_p = carry_p + scan_p;
    const bool keep = !over || pj == 0 || incl_p <= p.partial_capacity;
    const int nout = valid ? (keep ? 1 : (t + kSmallJobTokens - 1) / kSmallJobTokens) : 0;
    const int incl_n = warp_incl_scan(nout, lane);
    const int start = carry_n + incl_n - nout;
    if (valid) {
      const int e = tmp.pj_e[j], q0 = tmp.pj_q0[j];
      if (keep) {
        write_job(plan, start, e, q0, t, ks);
      } else {
        const int b = t / nout, r = t % nout;
        for (int i = 0; i < nout; ++i)
          write_job(plan, start + i, e, q0 + i * b + min(i, r), b + (i < r ? 1 : 0), 1);
      }
    }
    carry_p += __shfl_sync(0xffffffffu, scan_p, 31);
    carry_n += __shfl_sync(0xffffffffu, incl_n, 31);
  }
  if (lane == 0) plan.num_jobs = min(carry_n, kMaxJobs);
}

// Partial offsets, then segments in ks-major order (layer ks holds the jobs with KS > ks), and this CTA's
// cost range.
SGL_DEVICE void plan_segments(const GemmParams& p, Plan& plan, int lane) {
  __syncwarp();
  const int nj = plan.num_jobs;
  const int rb = p.n / 128;
  int64_t carry_p = 0;
  for (int base = 0; base < nj; base += 32) {
    const int j = base + lane;
    const int ks = j < nj ? plan.job_ks[j] : 1;
    const int64_t pj = (j < nj && ks > 1) ? static_cast<int64_t>(ks) * p.n * round_up8(plan.job_t[j]) : 0;
    const int64_t incl = warp_incl_scan64(pj, lane);
    if (j < nj) plan.job_poff[j] = static_cast<int32_t>(carry_p + incl - pj);
    carry_p += __shfl_sync(0xffffffffu, incl, 31);
  }
  int nseg = 0, cost = 0;
  for (int layer = 0; layer < kMaxKSplit; ++layer) {
    for (int base = 0; base < nj; base += 32) {
      const int j = base + lane;
      const bool in = j < nj && plan.job_ks[j] > layer;
      const int v = in ? rb * unit_cost(p.k, plan.job_ks[j], plan.job_t[j]) : 0;
      const uint32_t ballot = __ballot_sync(0xffffffffu, in);
      const int pos = nseg + __popc(ballot & lanemask_lt());
      const int incl = warp_incl_scan(v, lane);
      if (in && pos < kMaxSegs) {
        plan.seg_start[pos] = cost + incl - v;
        plan.seg_code[pos] = static_cast<uint16_t>(j | (layer << kSegKsShift));
      }
      nseg += __popc(ballot);
      cost += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  if (lane == 0) {
    const int64_t grid = gridDim.x, b = blockIdx.x;
    plan.num_segs = min(nseg, kMaxSegs);
    plan.lo = static_cast<int32_t>(b * cost / grid);
    plan.hi = static_cast<int32_t>((b + 1) * cost / grid);
  }
}

template <bool kWriteSlots>
SGL_DEVICE void build_plan(const GemmParams& p, Plan& plan, PlanTemp& tmp) {
  const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
  const int routes = p.num_routes;
  const int nchunks = (routes + 31) / 32;
  for (int i = tid; i < nchunks * kMaxExperts; i += kThreads)
    tmp.chunk_cnt[i] = 0;
  __syncthreads();
  // Local id per route, and per-chunk counts and ranks (ascending route index inside a chunk).
  for (int c = warp; c < nchunks; c += kNumWarps) {
    const int i = c * 32 + lane;
    int e = -1;
    if (i < routes) {
      const uint32_t d = static_cast<uint32_t>(p.topk_ids[i]) - static_cast<uint32_t>(p.expert_lo);
      e = d < static_cast<uint32_t>(p.num_local) ? static_cast<int>(d) : -1;
      tmp.eid[i] = static_cast<int16_t>(e);
      if (kWriteSlots && blockIdx.x == 0) p.slot_ids[i] = e;
    }
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(peers & lanemask_lt());
    if (i < routes) tmp.rank[i] = static_cast<uint8_t>(rank);
    if (e >= 0 && rank == 0) tmp.chunk_cnt[c * kMaxExperts + e] = static_cast<uint16_t>(__popc(peers));
  }
  __syncthreads();
  if (tid < p.num_local) {
    int run = 0;
    for (int c = 0; c < nchunks; ++c) {
      const int v = tmp.chunk_cnt[c * kMaxExperts + tid];
      tmp.chunk_cnt[c * kMaxExperts + tid] = static_cast<uint16_t>(run);
      run += v;
    }
    tmp.cnt[tid] = run;
  }
  __syncthreads();
  if (warp == 0) plan_offsets(p, tmp, lane);
  __syncthreads();
  if (warp != 0) {
    // Stable counting sort: q = expert offset + earlier chunks + rank inside the chunk.
    for (int i = tid - 32; i < routes; i += kThreads - 32) {
      const int e = tmp.eid[i];
      if (e < 0) continue;
      const int q = tmp.eoff[e] + tmp.chunk_cnt[(i / 32) * kMaxExperts + e] + tmp.rank[i];
      if (q < routes) plan.ent[q] = static_cast<int16_t>(i);
    }
  } else {
    int64_t budget = 0;
    const int shift = choose_ks_shift(p, tmp, lane, budget);
    plan_jobs(p, plan, tmp, lane, shift, budget > p.partial_capacity);
    plan_segments(p, plan, lane);
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------
// Walk over this CTA's units: segments in plan order, row blocks ascending.

struct Unit {
  int job;
  int ks;
  int rb;
};

struct UnitWalker {
  int seg;
  int rb;
  int rb_end;
  int start;  // seg_start[seg] when open() is entered; open() advances it to the next segment's start

  SGL_DEVICE void open(const Plan& plan, int k, int num_rb) {
    rb = rb_end = 0;
    if (seg >= plan.num_segs) return;
    if (start >= plan.hi) {
      seg = plan.num_segs;
      return;
    }
    const int job = plan.seg_code[seg] & kSegJobMask;
    const int c = unit_cost(k, plan.job_ks[job], plan.job_t[job]);
    rb = min(num_rb, (max(plan.lo - start, 0) + c - 1) / c);
    rb_end = min(num_rb, (plan.hi - start + c - 1) / c);
    // Segments are contiguous on the cost line (plan_segments), so the next one starts where this one ends.
    // Carrying it avoids reloading seg_start right after ++seg: ptxas 13.0 at -O1 and above turns that load
    // into seg_start[seg + 1], which ends the walk one segment early.
    start += num_rb * c;
  }

  SGL_DEVICE void init(const Plan& plan, int k, int num_rb) {
    int a = 0, b = plan.num_segs;
    while (a < b) {
      const int mid = (a + b) / 2;
      if (plan.seg_start[mid] <= plan.lo) {
        a = mid + 1;
      } else {
        b = mid;
      }
    }
    seg = max(a - 1, 0);
    start = seg < plan.num_segs ? plan.seg_start[seg] : 0;
    open(plan, k, num_rb);
  }

  SGL_DEVICE bool next(const Plan& plan, int k, int num_rb, Unit& u) {
    while (seg < plan.num_segs) {
      if (rb < rb_end) {
        const int code = plan.seg_code[seg];
        u = Unit{code & kSegJobMask, code >> kSegKsShift, rb++};
        return true;
      }
      ++seg;
      open(plan, k, num_rb);
    }
    return false;
  }
};

// ---------------------------------------------------------------------------------------------------------
// Producer: one thread streams the two Marlin tiles of each unit, 16 k16 rows per stage, as one tensor-map box
// of codes and one of scales.

template <bool kGemm1, int kStages>
SGL_DEVICE void produce(const GemmParams& p, Plan& plan, uint8_t* smem, int lane) {
  // Lane 0 alone from here on, so nothing below may be warp-collective.
  if (lane != 0) return;
  const uint64_t policy = make_evict_first_policy();
  const int num_rb = p.n / 128;
  int slot = 0;
  uint32_t phase = 0;
  UnitWalker walk;
  walk.init(plan, p.k, num_rb);
  Unit u;
  while (walk.next(plan, p.k, num_rb, u)) {
    const int e = plan.job_e[u.job], ks = plan.job_ks[u.job];
    const int klen = p.k / ks;
    // Box coordinates {0, c1, c2, k16 row, expert} (stage_map): GEMM1 takes row block rb of the gate and up
    // halves, GEMM2 the tile pair rb.
    const int c1 = kGemm1 ? u.rb : 0, c2 = kGemm1 ? 0 : u.rb;
    int kt = u.ks * klen / 16;
    for (int st = 0; st < klen / kStageK; ++st, kt += kStageK16) {
      ring_wait(&plan.empty[slot], phase ^ 1);
      device::ptx::mbar_arrive_expect_tx(&plan.full[slot], kStageBytes);
      uint8_t* ring = smem + slot * kStageBytes;
      bulk_tensor_5d_load(ring, &p.w_map, c1, c2, kt, e, &plan.full[slot], policy);
      bulk_tensor_5d_load(ring + kStageCodeBytes, &p.s_map, c1, c2, kt, e, &plan.full[slot], policy);
      if (++slot == kStages) {
        slot = 0;
        phase ^= 1;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// Compute warps.

using MarlinDtype = device::marlin::ScalarType<bf16_t>;
using FragA = MarlinDtype::FragA;
using FragB = MarlinDtype::FragB;
using FragC = MarlinDtype::FragC;
using FragS = MarlinDtype::FragS;

struct JobInfo {
  int e;
  int q0;
  int t;
  int nt8;  // n8 token tiles
  int ks_count;
  int klen;
};

SGL_DEVICE JobInfo job_info(const GemmParams& p, const Plan& plan, int job) {
  JobInfo j;
  j.e = plan.job_e[job];
  j.q0 = plan.job_q0[job];
  j.t = plan.job_t[job];
  j.nt8 = round_up8(j.t) / 8;
  j.ks_count = plan.job_ks[job];
  j.klen = p.k / j.ks_count;
  return j;
}

// Load x rows of the job (GEMM1: gathered tokens; GEMM2: contiguous inter rows) for one k-slice. Rows past
// the job's tokens are zero-filled.
template <bool kGemm1>
SGL_DEVICE void
stage_activations(const GemmParams& p, const Plan& plan, const JobInfo& j, int ks, bf16_t* xs, int ctid) {
  bar_compute();
  const int chunks = j.klen / 8;
  const int pitch = j.klen + 8;
  const int total = round_up8(j.t) * chunks;
  const int kbeg = ks * j.klen;
  for (int idx = ctid; idx < total; idx += kComputeThreads) {
    const int r = idx / chunks, c = idx - r * chunks;
    const bool valid = r < j.t;
    int64_t src_row = 0;
    if (valid) {
      if constexpr (kGemm1) {
        src_row = min(plan.ent[j.q0 + r] / p.top_k, p.num_tokens - 1);
      } else {
        src_row = j.q0 + r;
      }
    }
    const bf16_t* src = valid ? p.act + src_row * p.k + kbeg + c * 8 : p.act;
    cp_async16_zfill(xs + r * pitch + c * 8, src, valid);
  }
  cp_async_commit_wait_all();
  bar_compute();
}

// One stage: this warp's 4 k16 rows of its tile against the job's kNt8 n8 token tiles. A compile-time tile
// count leaves no predicated-off ldmatrix or mma (and no warp syncs around them).
template <int kNt8>
SGL_DEVICE void
mma_stage(const uint8_t* ring, const bf16_t* xs, int pitch, int kst, int kq, int tile, int lane, FragC (&acc)[4][4]) {
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int kk0 = kq * 4 + pair * 2;
    FragA bx[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (n < kNt8) {
        device::marlin_moe::ldsm<4, bf16_t>(
            bx[n], xs + (n * 8 + (lane & 7)) * pitch + kst + kk0 * 16 + (lane >> 3) * 8);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int kk = kk0 + h;
      const int4 code = *reinterpret_cast<const int4*>(ring + kk * 1024 + tile * 512 + lane * 16);
      const int2 sraw = *reinterpret_cast<const int2*>(ring + kStageCodeBytes + kk * 128 + tile * 64 + (lane >> 2) * 8);
      FragS fs[4];
      device::marlin::dequant_fp8_scales<bf16x2_t, host::kFE4M3fn.id()>(sraw.x, reinterpret_cast<bf16x2_t*>(&fs[0]));
      device::marlin::dequant_fp8_scales<bf16x2_t, host::kFE4M3fn.id()>(
          sraw.y, reinterpret_cast<bf16x2_t*>(&fs[0]) + 2);
      const int words[4] = {code.x, code.y, code.z, code.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        FragB b0, b1;
        device::marlin::dequant<bf16x2_t, host::kFE2M1f.id(), true>(words[jj] << 8, reinterpret_cast<bf16x2_t*>(&b0));
        device::marlin::dequant<bf16x2_t, host::kFE2M1f.id(), true>(words[jj], reinterpret_cast<bf16x2_t*>(&b1));
        device::marlin_moe::scale<bf16_t>(b0, fs[jj], 0);
        device::marlin_moe::scale<bf16_t>(b1, fs[jj], 1);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          if (n < kNt8) {
            FragA tok;
            tok[0] = bx[n][2 * h];
            tok[1] = bx[n][2 * h + 1];
            device::marlin_moe::mma_trans<bf16_t>(tok, b0, b1, acc[jj][n]);
          }
        }
      }
    }
  }
}

SGL_DEVICE int red_index(int tile, int n, int jj, int lane) {
  return ((tile * 4 + n) * 4 + jj) * 128 + lane * 4;
}

// Fixed-order reduction over the 4 k-quarters: kq0 + (kq1 + (kq2 + kq3)), result in the kq = 0 warps.
SGL_DEVICE void reduce_k_quarters(float* red, int kq, int tile, int lane, int nt8, FragC (&acc)[4][4]) {
  bar_compute();
#pragma unroll
  for (int step = 3; step >= 0; --step) {
    if (kq == step) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if (n < nt8) {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            float4* slot = reinterpret_cast<float4*>(red + red_index(tile, n, jj, lane));
            if (step < 3) {
              const float4 v = *slot;
              acc[jj][n][0] = add_rn(acc[jj][n][0], v.x);
              acc[jj][n][1] = add_rn(acc[jj][n][1], v.y);
              acc[jj][n][2] = add_rn(acc[jj][n][2], v.z);
              acc[jj][n][3] = add_rn(acc[jj][n][3], v.w);
            }
            if (step > 0) *slot = make_float4(acc[jj][n][0], acc[jj][n][1], acc[jj][n][2], acc[jj][n][3]);
          }
        }
      }
    }
    bar_compute();
  }
}

// Split-K: kq = 0 warps publish their partial; the last arriving CTA sums all KS partials in ks order.
// Returns true in the CTA that must run the epilogue.
SGL_DEVICE bool split_k_finish(
    const GemmParams& p,
    Plan& plan,
    const Unit& u,
    const JobInfo& j,
    int kq,
    int tile,
    int lane,
    int ctid,
    FragC (&acc)[4][4]) {
  const int64_t slot_floats = static_cast<int64_t>(round_up8(j.t)) * 128;
  float* base = p.partials + plan.job_poff[u.job] + static_cast<int64_t>(u.rb) * j.ks_count * slot_floats;
  auto frag = [&](int n, int jj) { return ((tile * j.nt8 + n) * 4 + jj) * 128 + lane * 4; };
  if (kq == 0) {
    float* mine = base + u.ks * slot_floats;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (n < j.nt8) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          __stcg(
              reinterpret_cast<float4*>(mine + frag(n, jj)),
              make_float4(acc[jj][n][0], acc[jj][n][1], acc[jj][n][2], acc[jj][n][3]));
        }
      }
    }
    __threadfence();
  }
  bar_compute();
  if (ctid == 0) {
    int32_t* counter = p.counters + u.job * kMaxRowBlocks + u.rb;
    const int old = atomicAdd(counter, 1);
    const bool last = old == j.ks_count - 1;
    if (last) *counter = 0;  // every KS partner has arrived; the next launch starts from zero
    plan.flag = last;
  }
  bar_compute();
  if (!plan.flag) return false;
  if (kq == 0) {
    __threadfence();
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (n < j.nt8) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          float4 s = __ldcg(reinterpret_cast<const float4*>(base + frag(n, jj)));
          for (int ks = 1; ks < j.ks_count; ++ks) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(base + ks * slot_floats + frag(n, jj)));
            s = make_float4(add_rn(s.x, v.x), add_rn(s.y, v.y), add_rn(s.z, v.z), add_rn(s.w, v.w));
          }
          acc[jj][n][0] = s.x;
          acc[jj][n][1] = s.y;
          acc[jj][n][2] = s.z;
          acc[jj][n][3] = s.w;
        }
      }
    }
  }
  return true;
}

// Marlin's write_result for NVFP4: bf16_rn(bf16_rn(acc) * global_scale), on a (c0, c1) or (c2, c3) pair.
SGL_DEVICE bf16x2_t round_and_scale(float a, float b, bf16x2_t gs2) {
  const bf16x2_t r = MarlinDtype::nums2num2(MarlinDtype::float2num(a), MarlinDtype::float2num(b));
  return __hmul2(r, gs2);
}

// GEMM1: gate tile (warp tile 0) and up tile (warp tile 1) hold the same 64 channels of one expert.
SGL_DEVICE void epilogue_gemm1(
    const GemmParams& p,
    const Unit& u,
    const JobInfo& j,
    uint8_t* red_bytes,
    int kq,
    int tile,
    int lane,
    int ctid,
    FragC (&acc)[4][4]) {
  uint32_t* uw = reinterpret_cast<uint32_t*>(red_bytes);
  bf16_t* hs = reinterpret_cast<bf16_t*>(red_bytes + kUWords * 4 * 2);
  const bf16x2_t gs2 = MarlinDtype::num2num2(p.gs[j.e]);
  if (kq == 0 && tile == 1) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (n < j.nt8) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const bf16x2_t v = round_and_scale(acc[jj][n][2 * half], acc[jj][n][2 * half + 1], gs2);
            uw[((n * 4 + jj) * 2 + half) * 32 + lane] = *reinterpret_cast<const uint32_t*>(&v);
          }
        }
      }
    }
  }
  bar_compute();
  if (kq == 0 && tile == 0) {
    const int g8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (n < j.nt8) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const bf16x2_t g = round_and_scale(acc[jj][n][2 * half], acc[jj][n][2 * half + 1], gs2);
            const uint32_t ubits = uw[((n * 4 + jj) * 2 + half) * 32 + lane];
            const bf16x2_t up = *reinterpret_cast<const bf16x2_t*>(&ubits);
            const int ch = 16 * jj + g8 + 8 * half, tok = 8 * n + t2;
            hs[tok * kHPitch + ch] = device::cast<bf16_t>(
                apply_activation_f32<ActivationKind::kSiLU>(device::cast<fp32_t>(g.x)) * device::cast<fp32_t>(up.x));
            hs[(tok + 1) * kHPitch + ch] = device::cast<bf16_t>(
                apply_activation_f32<ActivationKind::kSiLU>(device::cast<fp32_t>(g.y)) * device::cast<fp32_t>(up.y));
          }
        }
      }
    }
  }
  bar_compute();
  const int r = ctid >> 3, v = ctid & 7;
  if (r < j.t) {
    const int64_t width = p.n / 2;
    *reinterpret_cast<int4*>(p.out + static_cast<int64_t>(j.q0 + r) * width + u.rb * 64 + v * 8) =
        *reinterpret_cast<const int4*>(hs + r * kHPitch + v * 8);
  }
}

// GEMM2: channels 128 rb .. 128 rb + 127 of each token, stored at its (token, slot) row.
SGL_DEVICE void epilogue_gemm2(
    const GemmParams& p,
    const Plan& plan,
    const Unit& u,
    const JobInfo& j,
    uint8_t* red_bytes,
    int kq,
    int tile,
    int lane,
    int ctid,
    FragC (&acc)[4][4]) {
  bf16_t* ys = reinterpret_cast<bf16_t*>(red_bytes);
  const bf16x2_t gs2 = MarlinDtype::num2num2(p.gs[j.e]);
  if (kq == 0) {
    const int g8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (n < j.nt8) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const bf16x2_t y = round_and_scale(acc[jj][n][2 * half], acc[jj][n][2 * half + 1], gs2);
            const int ch = tile * 64 + 16 * jj + g8 + 8 * half, tok = 8 * n + t2;
            ys[tok * kYPitch + ch] = y.x;
            ys[(tok + 1) * kYPitch + ch] = y.y;
          }
        }
      }
    }
  }
  bar_compute();
  for (int idx = ctid; idx < j.t * 16; idx += kComputeThreads) {
    const int r = idx >> 4, v = idx & 15;
    const int64_t route = min(static_cast<int>(plan.ent[j.q0 + r]), p.num_routes - 1);
    *reinterpret_cast<int4*>(p.out + route * p.n + u.rb * 128 + v * 8) =
        *reinterpret_cast<const int4*>(ys + r * kYPitch + v * 8);
  }
}

// The weight stages of one unit, consumed from the ring in order.
template <int kNt8, int kStages>
SGL_DEVICE void stream_unit(
    Plan& plan,
    uint8_t* smem,
    const bf16_t* xs,
    int pitch,
    int num_stages,
    int kq,
    int tile,
    int lane,
    int& slot,
    uint32_t& phase,
    FragC (&acc)[4][4]) {
  for (int st = 0; st < num_stages; ++st) {
    ring_wait(&plan.full[slot], phase);
    mma_stage<kNt8>(smem + slot * kStageBytes, xs, pitch, st * kStageK, kq, tile, lane, acc);
    __syncwarp();
    if (lane == 0) ring_release(&plan.empty[slot]);
    if (++slot == kStages) {
      slot = 0;
      phase ^= 1;
    }
  }
}

template <bool kGemm1, int kStages>
SGL_DEVICE void consume(const GemmParams& p, Plan& plan, uint8_t* smem, int warp, int lane) {
  using Layout = SmemLayout<kStages>;
  bf16_t* xs = reinterpret_cast<bf16_t*>(smem + Layout::kXs);
  uint8_t* red_bytes = smem + Layout::kRed;
  float* red = reinterpret_cast<float*>(red_bytes);
  const int tile = warp & 1, kq = warp >> 1, ctid = warp * 32 + lane;
  const int num_rb = p.n / 128;
  int slot = 0;
  uint32_t phase = 0;
  int cur_job = -1, cur_ks = -1;
  UnitWalker walk;
  walk.init(plan, p.k, num_rb);
  Unit u;
  while (walk.next(plan, p.k, num_rb, u)) {
    const JobInfo j = job_info(p, plan, u.job);
    if (u.job != cur_job || u.ks != cur_ks) {
      stage_activations<kGemm1>(p, plan, j, u.ks, xs, ctid);
      cur_job = u.job;
      cur_ks = u.ks;
    }
    FragC acc[4][4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          acc[jj][n][c] = 0.0f;
      }
    }
    const int pitch = j.klen + 8;
    const int num_stages = j.klen / kStageK;
    // Jobs hold 1..kJobTokens routes (plan_offsets, plan_jobs), so nt8 is 1..4.
    switch (j.nt8) {
      case 1:
        stream_unit<1, kStages>(plan, smem, xs, pitch, num_stages, kq, tile, lane, slot, phase, acc);
        break;
      case 2:
        stream_unit<2, kStages>(plan, smem, xs, pitch, num_stages, kq, tile, lane, slot, phase, acc);
        break;
      case 3:
        stream_unit<3, kStages>(plan, smem, xs, pitch, num_stages, kq, tile, lane, slot, phase, acc);
        break;
      default:
        stream_unit<4, kStages>(plan, smem, xs, pitch, num_stages, kq, tile, lane, slot, phase, acc);
        break;
    }
    reduce_k_quarters(red, kq, tile, lane, j.nt8, acc);
    if (j.ks_count > 1 && !split_k_finish(p, plan, u, j, kq, tile, lane, ctid, acc)) continue;
    if constexpr (kGemm1) {
      epilogue_gemm1(p, u, j, red_bytes, kq, tile, lane, ctid, acc);
    } else {
      epilogue_gemm2(p, plan, u, j, red_bytes, kq, tile, lane, ctid, acc);
    }
  }
}

template <bool kGemm1, int kStages, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1) nvfp4_moe_gemm_kernel(const __grid_constant__ GemmParams p) {
  using Layout = SmemLayout<kStages>;
  extern __shared__ __align__(128) uint8_t smem[];
  Plan& plan = *reinterpret_cast<Plan*>(smem + Layout::kPlan);
  PlanTemp& tmp = *reinterpret_cast<PlanTemp*>(smem + Layout::kXs);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      device::ptx::mbar_init(&plan.full[s], 1);
      device::ptx::mbar_init(&plan.empty[s], kComputeWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // topk_ids and the weights were written before K1 started (K1 is a plain launch), so K2 may plan and
  // prefetch before griddepcontrol.wait; only inter, the partials and the counters come from K1.
  build_plan<kGemm1>(p, plan, tmp);
  if constexpr (kGemm1) device::PDLTriggerSecondary<kUsePDL>();
  if (warp == kComputeWarps) {
    produce<kGemm1, kStages>(p, plan, smem, lane);
  } else {
    if constexpr (!kGemm1) device::PDLWaitPrimary<kUsePDL>();
    consume<kGemm1, kStages>(p, plan, smem, warp, lane);
  }
}

}  // namespace nvfp4_moe_small

/// \brief Small-batch NVFP4 MoE on Marlin-layout weights: K1 = GEMM1 + SiLU-mul, K2 = GEMM2 (PDL on K1).
/// \tparam kStages Weight pipeline stages (18 KiB each).
/// \tparam kUsePDL Chain K2 to K1 with programmatic dependent launch.
template <int kStages, bool kUsePDL>
struct Nvfp4MarlinMoeSmall {
  static constexpr auto kGemm1Kernel = nvfp4_moe_small::nvfp4_moe_gemm_kernel<true, kStages, kUsePDL>;
  static constexpr auto kGemm2Kernel = nvfp4_moe_small::nvfp4_moe_gemm_kernel<false, kStages, kUsePDL>;
  static constexpr int kSmemBytes = nvfp4_moe_small::SmemLayout<kStages>::kTotal;

  // The driver's encoder through the runtime, so the module does not link libcuda.
  static auto encode_tiled_fn() -> PFN_cuTensorMapEncodeTiled_v12000 {
    static const auto fn = [] {
      void* sym = nullptr;
      cudaDriverEntryPointQueryResult status;
      host::RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
      host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
      return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    }();
    return fn;
  }

  // One GEMM's Marlin codes (UINT64, 8 B per channel and k16 row) or scales (UINT8), [E, k/16, n], as a packed 5D
  // view {64 channels of an n64 tile, ., ., k16 row, expert} whose box is one stage of one unit, landing in smem
  // as [16 rows][2 tiles][64]. GEMM1 splits the n/64 tiles as [gate|up][n/128] and takes row block rb of both
  // halves; GEMM2 splits them as [n/128][2] and takes the pair rb (box coordinates in produce()).
  template <bool kGemm1>
  static CUtensorMap stage_map(const void* base, CUtensorMapDataType dtype, int64_t num_experts, int64_t n, int64_t k) {
    using nvfp4_moe_small::kStageK16;
    // The code box and the scale box fill one stage, the byte count the producer arms the full barrier with.
    static_assert(64 * 8 * 2 * kStageK16 == nvfp4_moe_small::kStageCodeBytes);
    static_assert(64 * 1 * 2 * kStageK16 == nvfp4_moe_small::kStageScaleBytes);
    const cuuint64_t elem_bytes = dtype == CU_TENSOR_MAP_DATA_TYPE_UINT64 ? 8 : 1, num_rb = n / 128;
    const cuuint64_t dims[5] = {
        64,
        kGemm1 ? num_rb : 2,
        kGemm1 ? 2 : num_rb,
        static_cast<cuuint64_t>(k / 16),
        static_cast<cuuint64_t>(num_experts)};
    cuuint64_t strides[4] = {elem_bytes * dims[0]};  // bytes of dims 1..4
    for (int d = 1; d < 4; ++d)
      strides[d] = strides[d - 1] * dims[d];
    const cuuint32_t box[5] = {64, kGemm1 ? 1u : 2u, kGemm1 ? 2u : 1u, kStageK16, 1};
    const cuuint32_t elem_strides[5] = {1, 1, 1, 1, 1};
    CUtensorMap map{};
    const CUresult res = encode_tiled_fn()(
        &map,
        dtype,
        5,
        const_cast<void*>(base),
        dims,
        strides,
        box,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
    return map;
  }

  /// \param x          [M, H] bf16, the pre-expert-normed activations.
  /// \param topk_ids   [M, top_k] int32 global expert ids; ids outside the local range are skipped.
  /// \param w13        [E, H/16, 4I] int32 Marlin codes; w13_s [E, H/16, 2I] scale bytes; w13_gs [E] bf16.
  /// \param w2         [E, I/16, 2H] int32 Marlin codes; w2_s [E, I/16, H] scale bytes; w2_gs [E] bf16.
  /// \param inter      [>= M*top_k, I] bf16 scratch (expert-sorted route order).
  /// \param y          [>= M*top_k, H] bf16 output in (token, slot) order; rows of non-local routes untouched.
  /// \param slot_ids   [>= M*top_k] int32 output: local expert id per route, or -1.
  /// \param partials   fp32 split-K scratch. \param counters [2, 384, 64] int32, zero, left zero.
  /// \param num_ctas   Grid size (the SM count); the plan depends on it.
  /// \param use_pdl    0 launches K2 without the PDL attribute (K2 then starts after K1 has finished).
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_s,
      const tvm::ffi::TensorView w13_gs,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_s,
      const tvm::ffi::TensorView w2_gs,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView slot_ids,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters,
      int64_t expert_offset,
      int64_t num_ctas,
      int64_t use_pdl) {
    using namespace host;
    using namespace nvfp4_moe_small;
    auto M = SymbolicSize{"num_tokens"};
    auto TK = SymbolicSize{"top_k"};
    auto H = SymbolicSize{"hidden_size"};
    auto E = SymbolicSize{"num_local_experts"};
    auto HG = SymbolicSize{"hidden_groups"};
    auto IG = SymbolicSize{"inter_groups"};
    auto N1W = SymbolicSize{"w13_words"};
    auto N1 = SymbolicSize{"w13_n"};
    auto N2W = SymbolicSize{"w2_words"};
    auto I = SymbolicSize{"intermediate_size"};
    auto RI = SymbolicSize{"inter_rows"};
    auto RY = SymbolicSize{"y_rows"};
    auto RS = SymbolicSize{"slot_rows"};
    auto P = SymbolicSize{"partial_floats"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({M, TK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({E, HG, N1W}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w13);
    TensorMatcher({E, HG, N1}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w13_s);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(w13_gs);
    TensorMatcher({E, IG, N2W}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E, IG, H}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w2_s);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(w2_gs);
    TensorMatcher({RI, I}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(inter);
    TensorMatcher({RY, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(y);
    TensorMatcher({RS}).with_dtype<int32_t>().with_device(device).verify(slot_ids);
    TensorMatcher({P}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(partials);
    TensorMatcher({2, kMaxJobs, kMaxRowBlocks}).with_dtype<int32_t>().with_device(device).verify(counters);

    const int64_t m = M.unwrap(), top_k = TK.unwrap(), hidden = H.unwrap(), inter_size = I.unwrap();
    const int64_t routes = m * top_k, num_local = E.unwrap();
    RuntimeCheck(hidden % 1024 == 0 && hidden <= 4096, "hidden size must be a multiple of 1024, <= 4096");
    RuntimeCheck(inter_size % 1024 == 0 && inter_size <= 4096, "intermediate size must be a multiple of 1024, <= 4096");
    RuntimeCheck(HG.unwrap() * 16 == hidden && IG.unwrap() * 16 == inter_size, "group size must be 16");
    RuntimeCheck(N1.unwrap() == 2 * inter_size && N1W.unwrap() == 4 * inter_size, "w13 must be [E, H/16, 4I]");
    RuntimeCheck(N2W.unwrap() == 2 * hidden, "w2 must be [E, I/16, 2H]");
    RuntimeCheck(num_local >= 1 && num_local <= kMaxExperts, "at most 64 local experts");
    RuntimeCheck(routes >= 1 && routes <= kMaxRoutes, "tokens * top_k must be in [1, 2048]");
    RuntimeCheck(RI.unwrap() >= routes && RY.unwrap() >= routes && RS.unwrap() >= routes, "scratch too small");
    RuntimeCheck(P.unwrap() < (int64_t{1} << 31), "partial buffer too large");
    RuntimeCheck(num_ctas >= 1 && num_ctas <= 1024, "num_ctas must be in [1, 1024]");
    RuntimeCheck(expert_offset >= 0 && expert_offset < (int64_t{1} << 30), "bad expert offset");

    static const bool kSmemConfigured = [] {
      for (auto fn : {kGemm1Kernel, kGemm2Kernel}) {
        RuntimeDeviceCheck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      }
      return true;
    }();
    (void)kSmemConfigured;

    auto params = GemmParams{
        .w_map = stage_map<true>(w13.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, num_local, 2 * inter_size, hidden),
        .s_map = stage_map<true>(w13_s.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, num_local, 2 * inter_size, hidden),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .slot_ids = static_cast<int32_t*>(slot_ids.data_ptr()),
        .act = static_cast<const bf16_t*>(x.data_ptr()),
        .gs = static_cast<const bf16_t*>(w13_gs.data_ptr()),
        .out = static_cast<bf16_t*>(inter.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .counters = static_cast<int32_t*>(counters.data_ptr()),
        .num_routes = static_cast<int32_t>(routes),
        .top_k = static_cast<int32_t>(top_k),
        .num_tokens = static_cast<int32_t>(m),
        .expert_lo = static_cast<int32_t>(expert_offset),
        .num_local = static_cast<int32_t>(num_local),
        .n = static_cast<int32_t>(2 * inter_size),
        .k = static_cast<int32_t>(hidden),
        .partial_capacity = static_cast<int32_t>(P.unwrap()),
    };
    // Encoded before the first launch, so an encode error leaves nothing queued.
    const auto w2_map = stage_map<false>(w2.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, num_local, hidden, inter_size);
    const auto s2_map = stage_map<false>(w2_s.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, num_local, hidden, inter_size);
    const auto grid = dim3(static_cast<uint32_t>(num_ctas));
    LaunchKernel(grid, kThreads, device.unwrap(), kSmemBytes)(kGemm1Kernel, params);

    params.w_map = w2_map;
    params.s_map = s2_map;
    params.act = static_cast<const bf16_t*>(inter.data_ptr());
    params.gs = static_cast<const bf16_t*>(w2_gs.data_ptr());
    params.out = static_cast<bf16_t*>(y.data_ptr());
    params.counters += kMaxJobs * kMaxRowBlocks;
    params.n = static_cast<int32_t>(hidden);
    params.k = static_cast<int32_t>(inter_size);
    LaunchKernel(grid, kThreads, device.unwrap(), kSmemBytes)
        .enable_pdl(kUsePDL && use_pdl != 0)(kGemm2Kernel, params);
  }
};

}  // namespace sglang
