/**
 * \file fp4_moe.cuh
 * \brief Muse Spark routed experts on Hopper, in one kernel.
 *
 * Replaces, for one rank's 32 NVFP4 experts and up to kMaxTokens tokens: pre-expert norm, align,
 * GEMM1, SiLU, GEMM2, post-expert norm and the weighted sum. Output is the rank's [T, 4096] BF16
 * partial sum, same as the Marlin path.
 *
 * Portions (the warpgroup MMA streaming, the stream-K partition, the unit fixups and the final
 * pass) derive from vjeux/okc-2026, Copyright 2026 Christopher Chedeau, Apache License 2.0
 * (http://www.apache.org/licenses/LICENSE-2.0); modified by raulkr: reads Marlin's weight bytes,
 * coherent loads under PDL, and the fused pre-expert norm and final pass.
 *
 * Weights stay in Marlin's layout (on Hopper with BF16 params the words are re-encoded at load for
 * fp4_words.h, a form Marlin reads too), so Marlin can run the same layer at any other token count:
 *  - A tile is 16 K x 64 N, 512 B, at (k16 * n_tiles + n64) * 512 from the expert's base. Its word
 *    at lane * 4 + warp holds rows (g, g + 8) x K (2t, 2t + 1, 2t + 8, 2t + 9) with g = lane / 4
 *    and t = lane % 4: the wgmma A fragment of that lane, see fp4_words.h.
 *  - GEMM1 is stored gate/up interleaved: N = 16b + g is gate column 8b + g, N = 16b + 8 + g is up
 *    column 8b + g. Each lane holds a gate and its up.
 *  - Block scales keep Marlin's encoding, half(scale * 128) >> 7, one byte per (16 K, N).
 *
 * Jobs: up to 64 tokens in 8-token tiles; units: 16 K-stages (256 K) x 256 N per GEMM.
 * Each CTA owns contiguous cost-weighted stages per phase;
 * two producer warps, 16 consumer warps (four warpgroups, 64 N each). Last contributors sum split units.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "../gemm/marlin/fp4_words.h"
#include "../gemm/marlin/wgmma_ptx.h"
#include <cstdint>
#include <limits>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>

namespace sglang {

namespace device::fp4_moe {

inline constexpr int kHidden = 4096;      // K of GEMM1, N of GEMM2, width of x and of the output
inline constexpr int kTopK = 8;           // routes per token
inline constexpr int kLocalExperts = 32;  // experts on this rank
inline constexpr int kMaxTokens = 384;    // 768 would need 232,832 B of shared memory, over the 232,448 B limit
inline constexpr int kMaxRoutes = kMaxTokens * kTopK;

inline constexpr int kJobTiles = 8;  // a job holds up to 8 tiles of 8 tokens
inline constexpr int kJobTokens = kJobTiles * 8;
inline constexpr int kSmallJobTokens = 8;  // an expert at or below this gets one job, placed last
inline constexpr int kMaxJobs = kLocalExperts + kMaxRoutes / kJobTokens + 8;
inline constexpr int kXRows = kMaxRoutes + 8 * kMaxJobs;

inline constexpr int kConsumerWarps = 16;
inline constexpr int kConsumerThreads = kConsumerWarps * 32;
inline constexpr int kBlockThreads = kConsumerThreads + 64;  // + weight and x producer warps

inline constexpr int kStagesPerUnit = 16;
inline constexpr int kStageK16 = 16;        // K-16 steps per stage
inline constexpr int kUnitsLog2Gemm1 = 5;   // 32 units of 256 N
inline constexpr int kUnitsLog2Gemm2 = 4;   // 16 units of 256 N
inline constexpr int kCodeRowBytes = 2048;  // 256 N x 16 K
inline constexpr int kScaleRowBytes = 256;
inline constexpr int kSlotCodeBytes = kStageK16 * kCodeRowBytes;
inline constexpr int kSlotBytes = kSlotCodeBytes + kStageK16 * kScaleRowBytes;
inline constexpr int kXSlotBytes = kJobTiles * 4096;
inline constexpr int kWeightSlots = 3;
inline constexpr int kXSlots = 3;

// Mbarriers: weight slot full / empty, x slot full / empty.
inline constexpr int kBarWeightFull = 0;
inline constexpr int kBarWeightEmpty = kBarWeightFull + kWeightSlots;
inline constexpr int kBarXFull = kBarWeightEmpty + kWeightSlots;
inline constexpr int kBarXEmpty = kBarXFull + kXSlots;
inline constexpr int kNumBars = kBarXEmpty + kXSlots;

// Unit fixups: one row per (owner CTA, warpgroup) of the partial accumulators of 8 tiles.
inline constexpr int kFixSlots = 160;
inline constexpr int kFixRowFloats = kJobTiles * 512;

struct MoeParams {
  CUtensorMap code_map[2];   // GEMM1, GEMM2: one box is one stage's codes
  CUtensorMap scale_map[2];  // same, block scales
  const __nv_bfloat16* x;    // [T, 4096]
  const int32_t* topk_ids;   // [T, 8], global ids
  const float* topk_weights;
  const __nv_bfloat16* global_scale[2];  // [32], times 2^62; the gate's for all of GEMM1
  const float* pre_weight;               // [4096]
  const __nv_bfloat16* post_weight;
  __nv_bfloat16* out;
  // Workspace.
  __nv_bfloat16* x1;  // jobs' tokens in stage order
  __nv_bfloat16* x2;
  float* y;    // [route, 4096] GEMM2 output
  float* fix;  // [2, kFixSlots * 4, kFixRowFloats]
  int* fix_count;
  int* x_ready;            // x1 rows scattered, per job
  int* stage_done;         // GEMM1 warpgroups done, per (job, GEMM2 stage)
  int* generation;         // calls finished
  int* grid_arrive;        // [2] CTAs past GEMM2, by generation parity
  uint64_t stage_cost[2];  // 8 packed bytes, by tiles in the job
  int num_tokens;
  int local_start;
  float pre_eps;
  float post_eps;
  uint32_t zero;  // 0, opaque to the compiler: keeps the IMADs of word and scale decode
};

struct Smem {
  uint64_t bars[kNumBars];
  uint64_t stage_cost[2];
  int segment_last[4];  // per warpgroup
  int cost_before[2][kMaxJobs + 1];
  int job_row[kMaxJobs + 1];
  uint32_t cost_total[2];
  int range[4];  // this CTA's [begin, end) in stages, per phase
  int generation;
  int warp_count[kConsumerWarps][32];
  int job_expert[kMaxJobs], job_start[kMaxJobs], job_tokens[kMaxJobs];
  int num_large_jobs, num_small_jobs;
  signed char route_expert[kMaxRoutes];
  short route_pos[kMaxRoutes];
};

extern __shared__ __align__(16) unsigned char smem_raw[];

namespace ptx = marlin::ptx;

SGL_DEVICE void cta_sync() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(kConsumerThreads) : "memory");
}

SGL_DEVICE void block_sync() {
  asm volatile("bar.sync 2, %0;\n" ::"n"(kBlockThreads) : "memory");
}

SGL_DEVICE void warpgroup_sync(int warpgroup) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + warpgroup) : "memory");
}

SGL_DEVICE void routes_ready_arrive() {
  asm volatile("bar.arrive 7, %0;\n" ::"n"(kConsumerThreads + 32) : "memory");
}

SGL_DEVICE void routes_ready_sync() {
  asm volatile("bar.sync 7, %0;\n" ::"n"(kConsumerThreads + 32) : "memory");
}

// One TMA box of a tensor map, x in elements, y in rows. The hint marks weights evict-first in L2.
SGL_DEVICE void tma_box(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(ptx::to_shared(dst)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(ptx::to_shared(bar)),
      "l"(0x12F0000000000000ull)
      : "memory");
}

SGL_DEVICE void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   ptx::to_shared(dst)),
               "l"(src),
               "r"(bytes),
               "r"(ptx::to_shared(bar))
               : "memory");
}

SGL_DEVICE int load_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

SGL_DEVICE void add_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

SGL_DEVICE int add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

SGL_DEVICE void add_float4(float* p, const float (&v)[4]) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3])
               : "memory");
}

// Keep this stream's activations in L2: the reader follows soon.
SGL_DEVICE void store_keep(__nv_bfloat16* p, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(p),
               "h"(*reinterpret_cast<unsigned short*>(&v)),
               "l"(0x14F0000000000000ull)
               : "memory");
}

SGL_DEVICE void store_keep(float* p, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(p), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}

SGL_DEVICE void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}

SGL_DEVICE uint32_t bf16_mul_lo(uint32_t a, uint32_t b) {
  auto r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

SGL_DEVICE uint32_t bf16_mul_hi(uint32_t a, uint32_t b) {
  auto r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

SGL_DEVICE int warp_index() {
  return __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);
}

SGL_DEVICE int tiles_of(int tokens) {
  return (tokens + 7) >> 3;
}

/// \brief Local expert of each route, then per-expert counts, then the job list.
SGL_DEVICE void route_tokens(const MoeParams& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = warp_index();
  const int routes = p.num_tokens * kTopK;
  const int per_warp = ((routes + kConsumerThreads - 1) / kConsumerThreads) * 32;
  const int i0 = warp * per_warp, i1 = min(routes, i0 + per_warp);
  if (tid < kConsumerThreads) S.warp_count[tid >> 5][tid & 31] = 0;
  {
    constexpr int kLoads = (kMaxRoutes / 4 + kConsumerThreads - 1) / kConsumerThreads;
    int4 ids[kLoads];
    const int vecs = routes >> 2;
#pragma unroll
    for (int k = 0; k < kLoads; ++k) {
      const int i4 = tid + k * kConsumerThreads;
      ids[k] = i4 < vecs ? __ldcg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < kLoads; ++k) {
      const int i4 = tid + k * kConsumerThreads;
      if (i4 < vecs) {
        const int v[4] = {
            ids[k].x - p.local_start, ids[k].y - p.local_start, ids[k].z - p.local_start, ids[k].w - p.local_start};
        char4 c;
        c.x = static_cast<signed char>((v[0] >= 0 && v[0] < kLocalExperts) ? v[0] : -1);
        c.y = static_cast<signed char>((v[1] >= 0 && v[1] < kLocalExperts) ? v[1] : -1);
        c.z = static_cast<signed char>((v[2] >= 0 && v[2] < kLocalExperts) ? v[2] : -1);
        c.w = static_cast<signed char>((v[3] >= 0 && v[3] < kLocalExperts) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.route_expert[i4 * 4]) = c;
      }
    }
  }
  cta_sync();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = i < i1 ? static_cast<int>(S.route_expert[i]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.warp_count[warp][e] += __popc(peers);
  }
  cta_sync();
  if (warp == 0) {
    int c[kConsumerWarps];
    int total = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      c[w] = S.warp_count[w][lane];
      total += c[w];
    }
    int inclusive = total;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inclusive, d);
      if (lane >= d) inclusive += v;
    }
    const int before = inclusive - total;
    int offset = before;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      S.warp_count[w][lane] = offset;
      offset += c[w];
    }
    const int large = total > kSmallJobTokens ? (total + kJobTokens - 1) / kJobTokens : 0;
    const int small = (total > 0 && total <= kSmallJobTokens) ? 1 : 0;
    int large_end = large, small_end = small;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v1 = __shfl_up_sync(0xffffffffu, large_end, d), v2 = __shfl_up_sync(0xffffffffu, small_end, d);
      if (lane >= d) {
        large_end += v1;
        small_end += v2;
      }
    }
    const int all_large = __shfl_sync(0xffffffffu, large_end, 31), all_small = __shfl_sync(0xffffffffu, small_end, 31);
    const int first_large = large_end - large, first_small = all_large + small_end - small;
    for (int q = 0; q < large; ++q) {
      S.job_expert[first_large + q] = lane;
      S.job_start[first_large + q] = before + q * kJobTokens;
      S.job_tokens[first_large + q] = min(kJobTokens, total - q * kJobTokens);
    }
    if (small) {
      S.job_expert[first_small] = lane;
      S.job_start[first_small] = before;
      S.job_tokens[first_small] = total;
    }
    if (lane == 0) {
      S.num_large_jobs = all_large;
      S.num_small_jobs = all_small;
    }
    __syncwarp();
  }
  cta_sync();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = i < i1 ? static_cast<int>(S.route_expert[i]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      S.route_pos[i] = static_cast<short>(S.warp_count[warp][e] + __popc(peers & ((1u << lane) - 1u)));
    } else if (i < i1) {
      S.route_pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.warp_count[warp][e] += __popc(peers);
    __syncwarp();
  }
  cta_sync();
}

SGL_DEVICE int stage_cost(const Smem& S, int phase, int tokens) {
  return static_cast<int>((S.stage_cost[phase] >> (8 * (tiles_of(tokens) - 1))) & 255ull);
}

SGL_DEVICE int snap_to_unit(int stage) {
  const int r = stage & 15;
  return r <= 2 ? stage - r : r >= 14 ? stage + 16 - r : stage;
}

/// \brief Cuts both phases into this CTA's stage ranges. Lanes of one warp share the job scan.
__device__ __noinline__ void plan_stage_ranges(Smem& S) {
  const int lane = threadIdx.x & 31, num_jobs = S.num_large_jobs + S.num_small_jobs;
  uint32_t carry1 = 0, carry2 = 0;
  for (int j0 = 0; j0 < num_jobs; j0 += 32) {
    const int j = j0 + lane;
    uint32_t v1 = 0, v2 = 0;
    if (j < num_jobs) {
      const int tokens = S.job_tokens[j];
      v1 = static_cast<uint32_t>(stage_cost(S, 0, tokens)) << 9;
      v2 = static_cast<uint32_t>(stage_cost(S, 1, tokens)) << 8;
    }
    uint32_t i1 = v1, i2 = v2;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t t1 = __shfl_up_sync(0xffffffffu, i1, d), t2 = __shfl_up_sync(0xffffffffu, i2, d);
      if (lane >= d) {
        i1 += t1;
        i2 += t2;
      }
    }
    if (j < num_jobs) {
      S.cost_before[0][j] = static_cast<int>(carry1 + (i1 - v1));
      S.cost_before[1][j] = static_cast<int>(carry2 + (i2 - v2));
    }
    carry1 += __shfl_sync(0xffffffffu, i1, 31);
    carry2 += __shfl_sync(0xffffffffu, i2, 31);
  }
  if (lane == 0) {
    S.cost_before[0][num_jobs] = static_cast<int>(carry1);
    S.cost_before[1][num_jobs] = static_cast<int>(carry2);
    S.cost_total[0] = carry1;
    S.cost_total[1] = carry2;
  }
  __syncwarp();
  const int c = blockIdx.x, grid = gridDim.x, q = lane & 3, phase = q >> 1;
  const uint32_t total = phase ? carry2 : carry1;
  const uint32_t target = (q & 1) ? total * static_cast<uint32_t>(c + 1) / static_cast<uint32_t>(grid)
                                  : total * static_cast<uint32_t>(c) / static_cast<uint32_t>(grid);
  int n = 0;
  for (int j0 = 0; j0 < num_jobs; j0 += 32) {
    const int j = j0 + lane;
    const uint32_t before1 = j < num_jobs ? static_cast<uint32_t>(S.cost_before[0][j]) : 0u;
    const uint32_t before2 = j < num_jobs ? static_cast<uint32_t>(S.cost_before[1][j]) : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t tk = __shfl_sync(0xffffffffu, target, k);
      const unsigned b = __ballot_sync(0xffffffffu, j < num_jobs && ((k >> 1) ? before2 : before1) <= tk);
      if (q == k) n += __popc(b);
    }
  }
  if (lane < 4) {
    const int job = n > 0 ? n - 1 : 0;
    const uint32_t cost = max(static_cast<uint32_t>(stage_cost(S, phase, S.job_tokens[job])), 1u);
    const uint32_t past_job = target - static_cast<uint32_t>(S.cost_before[phase][job]);
    const int stage = (job << (9 - phase)) + static_cast<int>(past_job / cost);
    S.range[q] = ((q & 1) && c == grid - 1) ? (num_jobs << (9 - phase)) : snap_to_unit(stage);
  }
}

/// \brief A CTA runs a partial trailing unit of GEMM1 first, so its stage feeds GEMM2 sooner.
SGL_DEVICE int first_stage(int phase, int begin, int end) {
  const int last_unit = ((end - 1) >> 4) << 4;
  return (phase == 0 && (end & 15) != 0 && last_unit > begin) ? last_unit : begin;
}

/// \brief Lane 0 streams this CTA's weight stages through the ring.
SGL_DEVICE void weight_producer(const MoeParams& p, Smem& S, unsigned char* ring) {
  block_sync();
  if ((threadIdx.x & 31) != 0) return;
  int slot = 0, issued = 0;
  uint32_t parity = 0;
#pragma unroll 1
  for (int phase = 0; phase < 2; ++phase) {
    const int begin = S.range[2 * phase], end = S.range[2 * phase + 1], start = first_stage(phase, begin, end);
    const int units_log2 = phase ? kUnitsLog2Gemm2 : kUnitsLog2Gemm1;
#pragma unroll 1
    for (int i = 0, s = start; i < end - begin; ++i, ++s, ++issued) {
      if (s == end) s = begin;
      const int unit = s >> 4, stage = s & 15;
      const int job = unit >> units_log2, unit_in_job = unit & ((1 << units_log2) - 1);
      if (issued >= kWeightSlots) ptx::mbar_wait_parity(S.bars + kBarWeightEmpty + slot, parity ^ 1);
      uint64_t* bar = S.bars + kBarWeightFull + slot;
      unsigned char* dst = ring + slot * kSlotBytes;
      const int row = S.job_expert[job] * 256 + stage * kStageK16;
      ptx::mbar_arrive_expect_tx(bar, kSlotBytes);
      tma_box(dst, &p.code_map[phase], unit_in_job * (kCodeRowBytes / 8), row, bar);
      tma_box(dst + kSlotCodeBytes, &p.scale_map[phase], unit_in_job * kScaleRowBytes, row, bar);
      if (++slot == kWeightSlots) {
        slot = 0;
        parity ^= 1;
      }
    }
  }
}

/// \brief Lane 0 streams x stages through the ring once they exist.
SGL_DEVICE void x_producer(const MoeParams& p, Smem& S, unsigned char* ring) {
  routes_ready_sync();
  plan_stage_ranges(S);
  __syncwarp();
  block_sync();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* x_ring = ring + kWeightSlots * kSlotBytes;
  int slot = 0, issued = 0;
  uint32_t parity = 0;
#pragma unroll 1
  for (int phase = 0; phase < 2; ++phase) {
    const int begin = S.range[2 * phase], end = S.range[2 * phase + 1], start = first_stage(phase, begin, end);
    const int units_log2 = phase ? kUnitsLog2Gemm2 : kUnitsLog2Gemm1;
    const __nv_bfloat16* x_base = phase ? p.x2 : p.x1;
    int job_now = -1, rows = 8;
    const __nv_bfloat16* job_x = x_base;
#pragma unroll 1
    for (int i = 0, s = start; i < end - begin; ++i, ++s, ++issued) {
      if (s == end) s = begin;
      const int unit = s >> 4, stage = s & 15;
      const int job = unit >> units_log2;
      if (issued >= kXSlots) ptx::mbar_wait_parity(S.bars + kBarXEmpty + slot, parity ^ 1);
      if (job != job_now) {
        job_now = job;
        rows = tiles_of(S.job_tokens[job]) << 3;
        job_x = x_base + static_cast<size_t>(S.job_row[job]) * kHidden;
        if (phase == 0) {
          while (load_acquire(p.x_ready + job) < S.job_tokens[job])
            __nanosleep(32);
        }
      }
      if (phase == 1) {
        while (load_acquire(p.stage_done + job * kStagesPerUnit + stage) < 8)
          __nanosleep(32);
      }
      uint64_t* bar = S.bars + kBarXFull + slot;
      const uint32_t bytes = static_cast<uint32_t>(rows) * 512u;
      ptx::mbar_arrive_expect_tx(bar, bytes);
      bulk_load(x_ring + slot * kXSlotBytes, job_x + static_cast<size_t>(stage) * rows * 256, bytes, bar);
      if (++slot == kXSlots) {
        slot = 0;
        parity ^= 1;
      }
    }
  }
}

SGL_DEVICE void load_token(const MoeParams& p, int token, float (&v)[8]) {
  const uint4 w = __ldcg(reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(token) * kHidden) + threadIdx.x);
  const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(u[i] << 16);
    v[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
  }
}

SGL_DEVICE void load_pre_weight(const MoeParams& p, float (&w)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p.pre_weight + threadIdx.x * 8));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p.pre_weight + threadIdx.x * 8 + 4));
  w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w;
  w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
}

// The token's row as torch's RMSNorm kernel reads it for the sum of squares: thread t < 128 owns
// the 4-element vectors t, t + 128, ..., t + 896.
SGL_DEVICE void load_norm_vectors(const MoeParams& p, int token, uint2 (&tv)[8]) {
  if (threadIdx.x < 128) {
    const uint2* row = reinterpret_cast<const uint2*>(p.x + static_cast<size_t>(token) * kHidden);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      tv[k] = __ldcg(row + threadIdx.x + 128 * k);
  }
}

/// \brief Matches torch RMSNorm bitwise: per-thread vector sums, shfl_down,
/// then four warps reduced as (w3 + w1) + (w2 + w0).
SGL_DEVICE float sum_squares_norm_order(const uint2 (&tv)[8], float* red) {
  const int tid = threadIdx.x;
  float ss = 0.f;
  if (tid < 128) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const unsigned u[2] = {tv[k].x, tv[k].y};
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float lo = __uint_as_float(u[i] << 16), hi = __uint_as_float(u[i] & 0xffff0000u);
        ss = fmaf(lo, lo, ss);
        ss = fmaf(hi, hi, ss);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      ss = __shfl_down_sync(0xffffffffu, ss, o) + ss;
    if ((tid & 31) == 0) red[tid >> 5] = ss;
  }
  cta_sync();
  return (red[3] + red[1]) + (red[2] + red[0]);
}

/// \brief Pre-expert norm of one token, then its copies into the x1 rows of its jobs.
SGL_DEVICE void norm_and_scatter_token(
    const MoeParams& p, Smem& S, int token, const float (&v)[8], const float (&w)[8], const uint2 (&tv)[8]) {
  const int tid = threadIdx.x;
  float* red = reinterpret_cast<float*>(&S.warp_count[0][0]);
  const float total = sum_squares_norm_order(tv, red);
  const float r = rsqrtf(total * (1.f / kHidden) + p.pre_eps);
  uint4 o4;
  unsigned* ow = reinterpret_cast<unsigned*>(&o4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * i] * r * w[2 * i], v[2 * i + 1] * r * w[2 * i + 1]);
    ow[i] = *reinterpret_cast<const unsigned*>(&h);
  }
  const int num_jobs = S.num_large_jobs + S.num_small_jobs;
  int my_job = -1;
#pragma unroll 1
  for (int s = 0; s < kTopK; ++s) {
    const int q = S.route_pos[token * kTopK + s];
    if (q < 0) continue;
    static_assert(kMaxJobs <= 96, "three chunks of 32 jobs");
    const int lane = tid & 31;
    int job = num_jobs;
#pragma unroll
    for (int k = 2; k >= 0; --k) {
      const int jj = 32 * k + lane;
      const unsigned b =
          __ballot_sync(0xffffffffu, jj < num_jobs && q >= S.job_start[jj] && q < S.job_start[jj] + S.job_tokens[jj]);
      if (b) job = 32 * k + __ffs(b) - 1;
    }
    if (tid == s) my_job = job;
    const int r_in_job = q - S.job_start[job], tiles = tiles_of(S.job_tokens[job]);
    *(reinterpret_cast<uint4*>(p.x1 + static_cast<size_t>(S.job_row[job]) * kHidden) +
      ((((tid >> 5) * tiles + (r_in_job >> 3)) * 32 + (tid & 31)) * 8 + (r_in_job & 7))) = o4;
  }
  cta_sync();
  if (my_job >= 0) add_release(p.x_ready + my_job, 1);
}

struct PendingUnit {
  int kind, unit, slot, stages;
};
inline constexpr int kPendingNone = 0;
inline constexpr int kPendingDone = 1;     // finished here: publish after the group's stores
inline constexpr int kPendingPartial = 2;  // partial accumulators are on their way to the fix row
inline constexpr int kPendingOwner = 3;    // GEMM2's first contributor finishes the unit

/// \brief Rounds a lane's four accumulators the way Marlin writes them out: to BF16, then BF16 times
/// the BF16 global scale.
SGL_DEVICE void round_tile(__nv_bfloat16 scale, const float* d4, float (&v)[4]) {
  __nv_bfloat162 s;
  s.x = s.y = scale;
  const __nv_bfloat162 r0 = __hmul2(__floats2bfloat162_rn(d4[0], d4[1]), s);
  const __nv_bfloat162 r1 = __hmul2(__floats2bfloat162_rn(d4[2], d4[3]), s);
  v[0] = __bfloat162float(r0.x), v[1] = __bfloat162float(r0.y);
  v[2] = __bfloat162float(r1.x), v[3] = __bfloat162float(r1.y);
}

/// \brief SiLU(gate) * up with the instructions of the activation kernel's --use_fast_math build,
/// flush-to-zero included; spelled out because the flag would also flush this kernel's sums.
SGL_DEVICE float silu_mul_fast_math(float gate, float up) {
  float r;
  asm("{\n.reg .f32 t;\nmul.ftz.f32 t, %1, 0fBFB8AA3B;\nex2.approx.ftz.f32 t, t;\nadd.ftz.f32 t, t, 0f3F800000;\n"
      "div.approx.ftz.f32 t, %1, t;\nmul.ftz.f32 %0, %2, t;\n}\n"
      : "=f"(r)
      : "f"(gate), "f"(up));
  return r;
}

/// \brief Stores one tile of a finished unit: SiLU product into x2, or GEMM2 output into y.
template <bool kGemm2>
SGL_DEVICE void store_unit_tile(const MoeParams& p, const Smem& S, int job, int row16, int tile, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tokens = S.job_tokens[job], job_start = S.job_start[job], expert = S.job_expert[job];
  float v[4];
  round_tile(p.global_scale[kGemm2 ? 1 : 0][expert], d4, v);
  if constexpr (!kGemm2) {
    const int col = row16 * 8 + g, tiles = tiles_of(tokens);
    __nv_bfloat16* x2 = p.x2 + static_cast<size_t>(S.job_row[job]) * kHidden + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int token = tile * 8 + 2 * t + h;
      if (token < tokens) {
        const int chunk = ((col >> 8) * tiles + (token >> 3)) * 32 + ((col & 255) >> 3);
        store_keep(x2 + static_cast<size_t>(chunk * 64 + (token & 7) * 8),
                   __float2bfloat16(silu_mul_fast_math(v[h], v[2 + h])));
      }
    }
  } else {
    const int n0 = row16 * 16 + g, token0 = tile * 8 + 2 * t;
    const float w0 = __bfloat162float(__ldcg(p.post_weight + n0));
    const float w1 = __bfloat162float(__ldcg(p.post_weight + n0 + 8));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int token = token0 + h;
      if (token < tokens) {
        store_keep(p.y + (static_cast<size_t>(job_start + token) * kHidden + n0), v[h] * w0);
        store_keep(p.y + (static_cast<size_t>(job_start + token) * kHidden + n0 + 8), v[2 + h] * w1);
      }
    }
  }
}

/// \brief Completes the previous segment's unit once its stores and sums have landed.
template <bool kGemm2>
SGL_DEVICE void finish_pending_unit(const MoeParams& p, Smem& S, PendingUnit& pending) {
  if (pending.kind == kPendingNone) return;
  const int tid = threadIdx.x, warp = warp_index(), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int kUnitsLog2 = kGemm2 ? kUnitsLog2Gemm2 : kUnitsLog2Gemm1;
  const int job = pending.unit >> kUnitsLog2, unit_in_job = pending.unit & ((1 << kUnitsLog2) - 1);
  warpgroup_sync(wg);
  if (pending.kind == kPendingDone) {
    if (wt == 0) add_release(p.stage_done + job * kStagesPerUnit + (unit_in_job >> 1), 1);
    pending.kind = kPendingNone;
    return;
  }
  int* count = p.fix_count + (kGemm2 ? kFixSlots * 4 : 0) + pending.slot * 4 + wg;
  if constexpr (kGemm2) {
    if (pending.kind == kPendingPartial) {
      if (wt == 0) add_release(count, pending.stages);
      pending.kind = kPendingNone;
      return;
    }
    if (wt == 0) {
      while (load_acquire(count) < kStagesPerUnit - pending.stages)
        __nanosleep(32);
    }
    warpgroup_sync(wg);
    pending.kind = kPendingNone;
  } else {
    if (wt == 0) {
      const int old = add_acq_rel(count, pending.stages);
      S.segment_last[wg] = old + pending.stages == kStagesPerUnit;
    }
    warpgroup_sync(wg);
    const bool last = S.segment_last[wg];
    pending.kind = kPendingNone;
    if (!last) return;
  }
  float* fix = p.fix + (kGemm2 ? static_cast<size_t>(kFixSlots) * 4 * kFixRowFloats : 0) +
               static_cast<size_t>(pending.slot * 4 + wg) * kFixRowFloats + wt * 4;
  const int tiles = tiles_of(S.job_tokens[job]), row16 = unit_in_job * 16 + wg * 4 + wp;
  for (int t0 = 0; t0 < tiles; t0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (t0 + k < tiles) v[k] = __ldcg(reinterpret_cast<const float4*>(fix + (t0 + k) * 512));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (t0 + k < tiles) {
        *reinterpret_cast<float4*>(fix + (t0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        store_unit_tile<kGemm2>(p, S, job, row16, t0 + k, d4);
      }
    }
  }
  if (wt == 0) *count = 0;
  if constexpr (!kGemm2) {
    warpgroup_sync(wg);
    if (wt == 0) add_release(p.stage_done + job * kStagesPerUnit + (unit_in_job >> 1), 1);
  }
}

/// \brief Runs stages [s0, s1) of one unit on one warpgroup.
template <bool kEncodedWords, bool kGemm2, int kTiles>
SGL_DEVICE void run_segment(
    const MoeParams& p,
    Smem& S,
    unsigned char* ring,
    int unit,
    int s0,
    int s1,
    int fix_slot,
    int& seq,
    PendingUnit& pending) {
  const int tid = threadIdx.x, lane = tid & 31, warp = warp_index();
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int kUnitsLog2 = kGemm2 ? kUnitsLog2Gemm2 : kUnitsLog2Gemm1;
  const uint32_t scale_mul = 16u + p.zero;
  const uint32_t mul0 = marlin::kFp4MulNibble0 + p.zero, mul1 = marlin::kFp4MulNibble1 + p.zero;
  const uint32_t scale_select = 0x4240u + (wp & 1) * 0x0101u;
  float d[kJobTiles][4];
  uint32_t a[2][2][4];
  int release_x = -1;
  const uint64_t x_desc0 = static_cast<uint64_t>((ptx::to_shared(ring + kWeightSlots * kSlotBytes) >> 4) & 0x3FFF) |
                           (static_cast<uint64_t>(128 >> 4) << 16) | (static_cast<uint64_t>(4096 >> 4) << 32);
  const unsigned char* code0 = ring + wg * 512 + (lane * 4 + wp) * 4;
  const unsigned char* scale0 = ring + kSlotCodeBytes + wg * 64 + g * 8 + (wp >> 1) * 4;

  auto stage = [&](auto first) {
    constexpr bool kFirst = decltype(first)::value;
    const int ws = seq % kWeightSlots, xs = seq % kXSlots;
    ptx::mbar_wait_parity(S.bars + kBarWeightFull + ws, static_cast<uint32_t>(seq / kWeightSlots) & 1u);
    ptx::mbar_wait_parity(S.bars + kBarXFull + xs, static_cast<uint32_t>(seq / kXSlots) & 1u);
    const uint64_t x_desc = x_desc0 + static_cast<uint64_t>(static_cast<uint32_t>(xs * (kXSlotBytes >> 4)));
    const unsigned char* code = code0 + ws * kSlotBytes;
    const unsigned char* scale = scale0 + ws * kSlotBytes;
    uint32_t words[4], scales[4];
#pragma unroll
    for (int group = 0; group < 4; ++group) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        words[i] = *reinterpret_cast<const uint32_t*>(code + (group * 4 + i) * kCodeRowBytes);
        scales[i] = *reinterpret_cast<const uint32_t*>(scale + (group * 4 + i) * kScaleRowBytes);
      }
      if (group == 3 && lane == 0) ptx::mbar_arrive(S.bars + kBarWeightEmpty + ws);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int step = group * 2 + h;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int k16 = h * 2 + i;
          uint32_t r[4];
          marlin::fp4_word_unpack<kEncodedWords>(words[k16], r, mul0, mul1);
          const uint32_t sg = __byte_perm(scales[k16], 0u, scale_select) * scale_mul + 0x54805480u;
          a[step & 1][i][0] = bf16_mul_lo(r[0], sg);
          a[step & 1][i][1] = bf16_mul_hi(r[1], sg);
          a[step & 1][i][2] = bf16_mul_lo(r[2], sg);
          a[step & 1][i][3] = bf16_mul_hi(r[3], sg);
        }
        ptx::wgmma_fence();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint64_t desc = x_desc + static_cast<uint64_t>((group * 4 + h * 2 + i) * 16);
          if (kFirst && step == 0 && i == 0) {
            ptx::wgmma_rs_f32_bf16<kTiles * 8, true>(&d[0][0], a[step & 1][i], desc);
          } else {
            ptx::wgmma_rs_f32_bf16<kTiles * 8>(&d[0][0], a[step & 1][i], desc);
          }
        }
        ptx::wgmma_commit_group();
        ptx::wgmma_wait_group<1>();
        if (step == 0 && release_x >= 0) {
          if (lane == 0) ptx::mbar_arrive(S.bars + kBarXEmpty + release_x);
          release_x = -1;
        }
        if (kFirst && step == 3 && pending.kind != kPendingNone) finish_pending_unit<kGemm2>(p, S, pending);
      }
    }
    release_x = xs;
    ++seq;
  };

  stage(std::true_type{});
#pragma unroll 1
  for (int s = s0 + 1; s < s1; ++s)
    stage(std::false_type{});
  ptx::wgmma_wait_group<0>();
  if (lane == 0) ptx::mbar_arrive(S.bars + kBarXEmpty + release_x);
  if (fix_slot >= 0) {
    float* fix = p.fix + (kGemm2 ? static_cast<size_t>(kFixSlots) * 4 * kFixRowFloats : 0) +
                 static_cast<size_t>(fix_slot * 4 + wg) * kFixRowFloats + wt * 4;
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
      add_float4(fix + t * 512, d[t]);
    const bool owner = kGemm2 ? s0 == 0 : false;
    pending = PendingUnit{owner ? kPendingOwner : kPendingPartial, unit, fix_slot, s1 - s0};
    return;
  }
  const int job = unit >> kUnitsLog2, row16 = (unit & ((1 << kUnitsLog2) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int t = 0; t < kTiles; ++t)
    store_unit_tile<kGemm2>(p, S, job, row16, t, d[t]);
  if constexpr (!kGemm2) pending = PendingUnit{kPendingDone, unit, -1, 0};
}

/// \brief The CTA that owns a partial unit starting at `stage`: where its stage 2 falls.
SGL_DEVICE int owner_cta(const Smem& S, int phase, int stage, int grid) {
  const uint32_t total = S.cost_total[phase];
  const int job = stage >> (9 - phase);
  const uint32_t x = static_cast<uint32_t>(S.cost_before[phase][job]) +
                     static_cast<uint32_t>((stage & ((1 << (9 - phase)) - 1)) + 3) *
                         static_cast<uint32_t>(stage_cost(S, phase, S.job_tokens[job]));
  int c = static_cast<int>(((x - 1) * static_cast<unsigned long long>(grid)) / total);
  if (c > grid - 1) c = grid - 1;
  while (c + 1 < grid && total * static_cast<uint32_t>(c + 1) / static_cast<uint32_t>(grid) < x)
    ++c;
  while (c > 0 && total * static_cast<uint32_t>(c) / static_cast<uint32_t>(grid) >= x)
    --c;
  return c;
}

/// \brief All of this CTA's stages of one GEMM; ring order matches the producers' loops.
template <bool kEncodedWords, bool kGemm2>
SGL_DEVICE void run_phase(const MoeParams& p, Smem& S, unsigned char* ring, int& seq) {
  constexpr int kPhase = kGemm2 ? 1 : 0;
  constexpr int kUnitsLog2 = kGemm2 ? kUnitsLog2Gemm2 : kUnitsLog2Gemm1;
  PendingUnit pending{kPendingNone, 0, 0, 0};
  const int begin = S.range[2 * kPhase], end = S.range[2 * kPhase + 1];
#pragma unroll 1
  for (int s = first_stage(kPhase, begin, end), stop = end;;) {
    if (s >= stop) {
      const int start = first_stage(kPhase, begin, end);
      if (stop == end && start > begin) {
        s = begin;
        stop = start;
      } else {
        break;
      }
    }
    const int unit = s >> 4, s0 = s & 15, s1 = min(kStagesPerUnit, s0 + (stop - s));
    const int fix_slot = (s1 - s0 == kStagesPerUnit)
                             ? -1
                             : (s0 == 0 ? static_cast<int>(blockIdx.x) : owner_cta(S, kPhase, unit << 4, gridDim.x));
    switch (tiles_of(S.job_tokens[unit >> kUnitsLog2])) {
      case 1:
        run_segment<kEncodedWords, kGemm2, 1>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      case 2:
        run_segment<kEncodedWords, kGemm2, 2>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      case 3:
        run_segment<kEncodedWords, kGemm2, 3>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      case 4:
        run_segment<kEncodedWords, kGemm2, 4>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      case 5:
        run_segment<kEncodedWords, kGemm2, 5>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      case 6:
        run_segment<kEncodedWords, kGemm2, 6>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      case 7:
        run_segment<kEncodedWords, kGemm2, 7>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
      default:
        run_segment<kEncodedWords, kGemm2, 8>(p, S, ring, unit, s0, s1, fix_slot, seq, pending);
        break;
    }
    s += s1 - s0;
  }
  finish_pending_unit<kGemm2>(p, S, pending);
}

/// \brief Unfused finalize order: row * rstd, round, then FMA by route weight.
SGL_DEVICE void add_weighted(float (&acc)[8], float rstd, float w, bool use, const float4& a, const float4& b) {
  acc[0] = use ? fmaf(a.x * rstd, w, acc[0]) : acc[0], acc[1] = use ? fmaf(a.y * rstd, w, acc[1]) : acc[1];
  acc[2] = use ? fmaf(a.z * rstd, w, acc[2]) : acc[2], acc[3] = use ? fmaf(a.w * rstd, w, acc[3]) : acc[3];
  acc[4] = use ? fmaf(b.x * rstd, w, acc[4]) : acc[4], acc[5] = use ? fmaf(b.y * rstd, w, acc[5]) : acc[5];
  acc[6] = use ? fmaf(b.z * rstd, w, acc[6]) : acc[6], acc[7] = use ? fmaf(b.w * rstd, w, acc[7]) : acc[7];
}

SGL_DEVICE void store_output(const MoeParams& p, int token, const float (&acc)[8]) {
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
  *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(token) * kHidden + threadIdx.x * 8) = o;
}

/// \brief Post-expert norm and weighted sum; at T > grid,
/// use two tokens per round if their routes fit eight register entries, otherwise one.
SGL_DEVICE void weighted_sum_pass(const MoeParams& p, const Smem& S, unsigned char* ring) {
  static_assert(kHidden == kConsumerThreads * 8, "8 columns per thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = warp_index(), grid = gridDim.x;
  float* const red = reinterpret_cast<float*>(ring);
  const int pair_token = (lane >> 3) & 1, pair_slot = lane & 7;
  int red_buffer = 0;
  for (int t0 = blockIdx.x; t0 < p.num_tokens; t0 += 2 * grid) {
    const int t1 = t0 + grid;
    const bool has_t1 = t1 < p.num_tokens;
    const bool lane_used = pair_token == 0 || has_t1;
    const int route = (lane_used && pair_token ? t1 : t0) * kTopK + pair_slot;
    const int route_q = lane_used ? S.route_pos[route] : -1;
    const float route_w = route_q >= 0 ? p.topk_weights[route] : 0.f;
    const unsigned mask = __ballot_sync(0xffffffffu, route_q >= 0) & 0xffffu;
    const int n = __popc(mask), n0 = __popc(mask & 0xffu);
    int e0 = 0, e1 = n <= kTopK ? n : n0;
    for (;;) {
      // Lane i of each 8 receives the (e0 + i)-th set bit of mask.
      const int want = e0 + (lane & 7);
      int k = want, c = __popc(mask & 0xffu);
      int sp = k >= c ? 8 : 0;
      k = k >= c ? k - c : k;
      c = __popc((mask >> sp) & 0xfu);
      const bool b4 = k >= c;
      sp += b4 ? 4 : 0;
      k = b4 ? k - c : k;
      c = __popc((mask >> sp) & 0x3u);
      const bool b2 = k >= c;
      sp += b2 ? 2 : 0;
      k = b2 ? k - c : k;
      sp += k >= static_cast<int>((mask >> sp) & 1u) ? 1 : 0;
      const bool in_entry = want < e1;
      const int picked_q = __shfl_sync(0xffffffffu, route_q, sp);
      const float picked_w = __shfl_sync(0xffffffffu, route_w, sp);
      const int entry_q = in_entry ? picked_q : -1;
      const float entry_w = in_entry ? picked_w : 0.f;
      float4 ya[kTopK], yb[kTopK];
#pragma unroll
      for (int j = 0; j < kTopK; ++j) {
        const int q = __shfl_sync(0xffffffffu, entry_q, j);
        ya[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        yb[j] = ya[j];
        if (q >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.y + static_cast<size_t>(q) * kHidden) + tid * 2;
          ya[j] = __ldcg(src);
          yb[j] = __ldcg(src + 1);
        }
      }
      float ps[kTopK];
#pragma unroll
      for (int j = 0; j < kTopK; ++j) {
        const float4 a = ya[j], b = yb[j];
        ps[j] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      }
      // Reduce-scatter across the warp: lane i of each 8 ends with entry i's warp total.
      float s1[4], s2[2], s3;
      {
        const bool high = lane & 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float keep = high ? ps[4 + i] : ps[i], send = high ? ps[i] : ps[4 + i];
          s1[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
        }
      }
      {
        const bool high = lane & 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float keep = high ? s1[2 + i] : s1[i], send = high ? s1[i] : s1[2 + i];
          s2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }
      }
      {
        const bool high = lane & 4;
        const float keep = high ? s2[1] : s2[0], send = high ? s2[0] : s2[1];
        s3 = keep + __shfl_xor_sync(0xffffffffu, send, 4);
      }
      s3 += __shfl_xor_sync(0xffffffffu, s3, 2);
      s3 += __shfl_xor_sync(0xffffffffu, s3, 1);
      float* const rr = red + red_buffer * 160;
      if ((lane & 3) == 0) rr[(lane >> 2) * 20 + warp] = s3;
      cta_sync();
      float my_rstd;
      {
        const float4* t4 = reinterpret_cast<const float4*>(rr + (lane & 7) * 20);
        const float4 v0 = t4[0], v1 = t4[1], v2 = t4[2], v3 = t4[3];
        const float t[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kConsumerWarps; ++w)
          sum += t[w];
        my_rstd = rsqrtf(sum * (1.f / kHidden) + p.post_eps);
      }
      red_buffer ^= 1;
      if (e0 == 0) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          add_weighted(acc, __shfl_sync(0xffffffffu, my_rstd, j), __shfl_sync(0xffffffffu, entry_w, j), j < n0,
                       ya[j], yb[j]);
        store_output(p, t0, acc);
      }
      if (has_t1 && e1 == n) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < kTopK; ++j) {
          add_weighted(acc, __shfl_sync(0xffffffffu, my_rstd, j), __shfl_sync(0xffffffffu, entry_w, j),
                       e0 + j >= n0 && e0 + j < e1, ya[j], yb[j]);
        }
        store_output(p, t1, acc);
      }
      if (e1 == n) break;
      e0 = e1;
      e1 = n;
    }
  }
}

template <bool kEncodedWords>
__global__ void __launch_bounds__(kBlockThreads, 1) fp4_moe_kernel(const __grid_constant__ MoeParams p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x, block = blockIdx.x, grid = gridDim.x;
  PDLWaitPrimary<true>();
  if (tid >= kConsumerThreads) {
    if (tid < kConsumerThreads + 32) {
      weight_producer(p, S, ring);
    } else {
      x_producer(p, S, ring);
    }
    return;
  }
  const int x_lines = p.num_tokens * (kHidden * 2 / 128);
  for (int line = block * kConsumerThreads + tid; line < x_lines; line += grid * kConsumerThreads) {
    prefetch_l2(reinterpret_cast<const char*>(p.x) + static_cast<size_t>(line) * 128);
  }
  int generation = 0;
  if (tid == 0) {
    for (int k = 0; k < kNumBars; ++k) {
      const bool empty_bar = (k >= kBarWeightEmpty && k < kBarXFull) || k >= kBarXEmpty;
      ptx::mbar_init(S.bars + k, empty_bar ? kConsumerWarps : 1);
    }
    ptx::fence_barrier_init();
    S.stage_cost[0] = p.stage_cost[0];
    S.stage_cost[1] = p.stage_cost[1];
    generation = *reinterpret_cast<volatile const int*>(p.generation);
  }
  float token_x[8], second_x[8], pre_w[8];
  uint2 norm_v[8];
  if (block < p.num_tokens) {
    load_token(p, block, token_x);
    load_norm_vectors(p, block, norm_v);
    load_pre_weight(p, pre_w);
  }
  if (block + grid < p.num_tokens) load_token(p, block + grid, second_x);
  route_tokens(p, S);
  __threadfence_block();
  routes_ready_arrive();
  if (tid == 0) S.generation = generation;
  if (tid < 32) {
    const int num_jobs = S.num_large_jobs + S.num_small_jobs;
    int carry = 0;
    for (int j0 = 0; j0 < num_jobs; j0 += 32) {
      const int j = j0 + tid;
      const int rows = j < num_jobs ? tiles_of(S.job_tokens[j]) << 3 : 0;
      int inclusive = rows;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, inclusive, d);
        if (tid >= d) inclusive += t;
      }
      if (j < num_jobs) S.job_row[j] = carry + inclusive - rows;
      carry += __shfl_sync(0xffffffffu, inclusive, 31);
    }
    if (tid == 0) S.job_row[num_jobs] = carry;
  }
  cta_sync();
  if (block == 0 && tid == 0) p.grid_arrive[(S.generation + 1) & 1] = 0;
  for (int t = block; t < p.num_tokens; t += grid) {
    if (t == block + grid) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        token_x[i] = second_x[i];
    } else if (t != block) {
      load_token(p, t, token_x);
    }
    if (t != block) load_norm_vectors(p, t, norm_v);
    norm_and_scatter_token(p, S, t, token_x, pre_w, norm_v);
  }
  block_sync();
  {
    int seq = 0;
    run_phase<kEncodedWords, false>(p, S, ring, seq);
    run_phase<kEncodedWords, true>(p, S, ring, seq);
  }
  PDLTriggerSecondary<true>();
  cta_sync();
  if (tid == 0) {
    // Every CTA's GEMM2 stores must land before any CTA reads y. The other parity's counter is
    // cleared by the next call, so nobody can still be spinning on it.
    int* arrive = p.grid_arrive + (S.generation & 1);
    __threadfence();
    const int old = atomicAdd(arrive, 1);
    if (old == grid - 1) atomicAdd(p.generation, 1);
    while (load_acquire(arrive) < grid)
      __nanosleep(64);
  }
  cta_sync();
  {
    const int i = block * kConsumerThreads + tid;
    if (i < kMaxJobs) p.x_ready[i] = 0;
    if (i < kMaxJobs * kStagesPerUnit) p.stage_done[i] = 0;
  }
  weighted_sum_pass(p, S, ring);
}

}  // namespace device::fp4_moe

namespace fp4 = device::fp4_moe;

constexpr uint64_t packed_costs(int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7) {
  uint64_t packed = 0;
  int shift = 0;
  for (int c : {c0, c1, c2, c3, c4, c5, c6, c7}) {
    packed |= static_cast<uint64_t>(c) << shift;
    shift += 8;
  }
  return packed;
}

struct Fp4MoeKernel {
  using MoeParams = fp4::MoeParams;

  static constexpr int kHidden = fp4::kHidden;
  static constexpr int kTopK = fp4::kTopK;
  static constexpr uint64_t kK16Rows = fp4::kLocalExperts * kHidden / 16;
  static constexpr int kCounters = 2 * fp4::kFixSlots * 4;
  static constexpr size_t kXBytes = static_cast<size_t>(fp4::kXRows) * kHidden * 2;
  static constexpr size_t kYBytes = static_cast<size_t>(fp4::kMaxRoutes) * kHidden * 4;
  static constexpr size_t kFixBytes = static_cast<size_t>(kCounters) * fp4::kFixRowFloats * 4;
  static constexpr size_t kCounterBytes = (kCounters + fp4::kMaxJobs * (1 + fp4::kStagesPerUnit) + 16) * sizeof(int);

  static size_t smem_bytes() {
    return ((sizeof(fp4::Smem) + 127) / 128) * 128 + fp4::kWeightSlots * fp4::kSlotBytes +
           fp4::kXSlots * fp4::kXSlotBytes;
  }

  static int64_t workspace_bytes() {
    return static_cast<int64_t>(2 * kXBytes + kYBytes + kFixBytes + kCounterBytes);
  }

  static bool fits_device(int64_t device_id) {
    const auto device = static_cast<int>(device_id);
    const int sms = static_cast<int>(host::runtime::get_sm_count(device));
    // The end-of-call counter reset needs one thread per counter.
    return host::runtime::get_max_smem_per_block(device) >= smem_bytes() && sms <= fp4::kFixSlots &&
           sms * fp4::kConsumerThreads >= fp4::kMaxJobs * fp4::kStagesPerUnit;
  }

  /// \brief One box of the map is one stage of one unit: [K / 16 rows of all experts, row_bytes].
  static CUtensorMap
  make_map(const void* base, CUtensorMapDataType type, uint32_t element_bytes, uint64_t row_bytes, uint32_t box_bytes) {
    return host::marlin::make_2d_map(
        base,
        type,
        row_bytes / element_bytes,
        kK16Rows,
        row_bytes,
        box_bytes / element_bytes,
        fp4::kStageK16,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  }

  template <bool kEncodedWords>
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView global_scale1,
      const tvm::ffi::TensorView global_scale2,
      const tvm::ffi::TensorView pre_weight,
      const tvm::ffi::TensorView post_weight,
      const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView out,
      int64_t local_start,
      double pre_eps,
      double post_eps) {
    using namespace host;

    constexpr int kExperts = fp4::kLocalExperts;
    constexpr int kK16 = kHidden / 16;
    auto T = SymbolicSize{"num_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(x)
        .verify(out);
    TensorMatcher({T, kTopK})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(topk_ids);
    TensorMatcher({T, kTopK})  //
        .with_dtype<float>()
        .with_device(device_)
        .verify(topk_weights);
    // Expert weights in Marlin's layout: words [experts, K / 16, 2 * N], scale bytes [experts, K / 16, N].
    TensorMatcher({kExperts, kK16, 4 * kHidden})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(w13);
    TensorMatcher({kExperts, kK16, 2 * kHidden})  //
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(w2);
    TensorMatcher({kExperts, kK16, 2 * kHidden})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(w13_scale);
    TensorMatcher({kExperts, kK16, kHidden})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(w2_scale);
    TensorMatcher({kExperts})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(global_scale1)
        .verify(global_scale2);
    TensorMatcher({kHidden})  //
        .with_dtype<float>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(pre_weight);
    TensorMatcher({kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(post_weight);
    // The workspace holds counters that persist across calls: it must live on the device of this call.
    TensorMatcher({-1})  //
        .with_dtype<uint8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(workspace);
    const int num_tokens = static_cast<int>(T.unwrap());
    CHECK_HOST(num_tokens > 0 && num_tokens <= fp4::kMaxTokens) << "num_tokens = " << num_tokens;
    CHECK_HOST(workspace.size(0) >= workspace_bytes()) << "workspace is " << workspace.size(0) << " bytes";
    CHECK_HOST(local_start >= 0 && local_start <= std::numeric_limits<int32_t>::max() - kExperts)
        << "local_start = " << local_start;

    auto* ws = static_cast<char*>(workspace.data_ptr());
    auto* counters = reinterpret_cast<int*>(ws + 2 * kXBytes + kYBytes + kFixBytes);
    int* stage_done = counters + kCounters + fp4::kMaxJobs;
    int* generation = stage_done + fp4::kMaxJobs * fp4::kStagesPerUnit;
    // Stage cost by tiles in the job. Small batches want hot jobs started earlier: a steeper table.
    // Both come from the standalone kernel this one is ported from, swept there at 32-256 tokens.
    const bool few_tokens = num_tokens < 64;
    constexpr uint64_t kSteep1 = packed_costs(112, 150, 170, 190, 205, 220, 235, 250);
    constexpr uint64_t kSteep2 = packed_costs(100, 115, 130, 145, 160, 175, 190, 205);
    constexpr uint64_t kBase1 = packed_costs(112, 135, 140, 158, 173, 185, 200, 207);
    constexpr uint64_t kBase2 = packed_costs(100, 116, 124, 132, 141, 152, 169, 185);

    constexpr auto kWords = CU_TENSOR_MAP_DATA_TYPE_UINT64;
    constexpr auto kBytes = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    constexpr int kCodeBytesPerN = 8;  // 16 K x 4 bits
    auto params = MoeParams{
        .code_map =
            {make_map(w13.data_ptr(), kWords, 8, 2 * kHidden * kCodeBytesPerN, fp4::kCodeRowBytes),
             make_map(w2.data_ptr(), kWords, 8, kHidden * kCodeBytesPerN, fp4::kCodeRowBytes)},
        .scale_map =
            {make_map(w13_scale.data_ptr(), kBytes, 1, 2 * kHidden, fp4::kScaleRowBytes),
             make_map(w2_scale.data_ptr(), kBytes, 1, kHidden, fp4::kScaleRowBytes)},
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = static_cast<const float*>(topk_weights.data_ptr()),
        .global_scale =
            {static_cast<const bf16_t*>(global_scale1.data_ptr()),
             static_cast<const bf16_t*>(global_scale2.data_ptr())},
        .pre_weight = static_cast<const float*>(pre_weight.data_ptr()),
        .post_weight = static_cast<const bf16_t*>(post_weight.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .x1 = reinterpret_cast<bf16_t*>(ws),
        .x2 = reinterpret_cast<bf16_t*>(ws + kXBytes),
        .y = reinterpret_cast<float*>(ws + 2 * kXBytes),
        .fix = reinterpret_cast<float*>(ws + 2 * kXBytes + kYBytes),
        .fix_count = counters,
        .x_ready = counters + kCounters,
        .stage_done = stage_done,
        .generation = generation,
        .grid_arrive = generation + 1,
        .stage_cost = {few_tokens ? kSteep1 : kBase1, few_tokens ? kSteep2 : kBase2},
        .num_tokens = num_tokens,
        .local_start = static_cast<int>(local_start),
        .pre_eps = static_cast<float>(pre_eps),
        .post_eps = static_cast<float>(post_eps),
        .zero = 0,
    };

    constexpr auto kernel = fp4::fp4_moe_kernel<kEncodedWords>;
    const DLDevice dev = device_.unwrap();
    const size_t smem = smem_bytes();
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, smem);
    LaunchKernel(runtime::get_sm_count(dev.device_id), fp4::kBlockThreads, dev, smem).enable_pdl(true)(kernel, params);
  }
};

}  // namespace sglang
