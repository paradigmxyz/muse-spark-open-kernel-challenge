// Fused NVFP4 W4A16 MoE expert GEMMs on SM90 for batches with few routes per expert, on job-major weights
// (nvfp4_moe_job_major.cuh). One persistent launch computes, for the routes of this rank's local expert slots,
//   h = bf16(silu(g) * u), g|u = bf16(bf16(x @ W13^T) * gs13);   y = bf16(bf16(h @ W2^T) * gs2)   (y by route id)
// with the Marlin path's operands and rounding points (Marlin GEMM1, silu_and_mul, Marlin GEMM2) and fp32
// accumulation; only the fp32 summation order differs.
// Every CTA builds the same per-slot route tiles (<= kTileM routes). One global queue hands out gather jobs (above
// kBoxTokens tokens: a tile's x rows copied into tile order), GEMM1 jobs (tile, 64 gate + 64 up columns) and GEMM2
// jobs (tile, 64 columns, K as two halves); a job waits for the jobs of its tile it reads from, which are earlier
// in the queue. Per CTA a producer warp streams a claimed job into a shared-memory ring, 8 consumer warps decode in
// registers and run mma.sync m16n8k16 (weights = A, tokens = n), and a publisher warp makes finished jobs visible.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "nvfp4_moe_job_major.cuh"

namespace sglang {

namespace nvfp4_moe {

using namespace nvfp4_moe_job_major;  // layout, decode, PTX helpers

constexpr int kConsumerWarps = 8;
constexpr int kProducerWarp = kConsumerWarps, kPublisherWarp = kConsumerWarps + 1;
constexpr int kThreads = (kConsumerWarps + 2) * 32;
constexpr int kPubSlots = 4;  // consumer -> publisher hand-off queue
constexpr int kMaxTokens = 512;
constexpr int kMaxRoutes = 4096;  // tokens * top_k
constexpr int kBoxTokens = 16;  // up to here a GEMM1 stage loads all tokens' rows as one box (measured crossover, H200)
constexpr int kMaxLocalExperts = 64;
constexpr int kMaxTiles = 512;
constexpr int kRedStride = 68;  // floats per token row of the reduction buffer (64 + 4: conflict-free)

// counters[]: [kQueue] queue, [kExit] finished CTAs, [kDone1 + tile] published gather/GEMM1 jobs of a tile. Zero
// between launches.
constexpr int kQueue = 0, kExit = 1, kDone1 = 4;
constexpr int kNumCounters = kDone1 + kMaxTiles;

enum JobKind : int { kGather = 0, kGemm1 = 1, kGemm2 = 2, kStop = 3 };

struct Params {
  // Activations as 2-D boxes with a padded pitch (kStageRows*32 + 16 B rows: conflict-free ldmatrix; the extra
  // 16 B read past a row end come back zero-filled): x = all tokens of a stage, h = 8 sorted rows.
  CUtensorMap x_map, h_map;
  const uint8_t* __restrict__ w13;       // job-major codes  [E][2I/64 tiles][H/16 rows][512 B]
  const uint8_t* __restrict__ s13;       // job-major scales [E][2I/64 tiles][H/16 rows][64 B]
  const uint8_t* __restrict__ w2;        // [E][H/64][I/16][512 B]
  const uint8_t* __restrict__ s2;        // [E][H/64][I/16][64 B]
  const bf16_t* __restrict__ x;          // [M, H] expert input (after the pre-expert norm)
  const int32_t* __restrict__ topk_ids;  // [M, top_k] local expert slots; outside [0, E) = another rank's
  const uint16_t* __restrict__ gs13;     // [E] bf16 global scale (x 2^119), gate column
  const uint16_t* __restrict__ gs2;      // [E]
  bf16_t* __restrict__ xs;               // [M*top_k + 8, H] workspace (gather): x rows in route_list order
  bf16_t* __restrict__ h;                // [M*top_k + 8, I] workspace, expert-sorted order (route_list positions)
  bf16_t* __restrict__ y;                // [M*top_k, H] expert outputs by route id
  int* __restrict__ counters;            // [kNumCounters], zero between launches (self-resetting)
  int num_tokens, top_k, hidden, inter;
  int num_local_experts;
  int gather;  // 1: more tokens than one activation box holds: GEMM1 reads xs (filled by the gather jobs)
};

// ---- PTX helpers

SGL_DEVICE uint64_t evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

// 1-D bulk copy with an L2 evict-first hint (weights are streamed once per launch).
SGL_DEVICE void bulk_copy_evict_first(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
          "r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar)),
      "l"(policy)
      : "memory");
}

// The producer and publisher warps wait asleep: a warp spinning in try_wait takes issue slots from the consumer
// warps on its sub-core (~1 % of the launch).
SGL_DEVICE void idle() {
  asm volatile("nanosleep.u32 200;" ::: "memory");
}

SGL_DEVICE void mbar_wait_idle(uint64_t* bar, uint32_t parity) {
  for (uint32_t done = 0;; idle()) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(done)
                 : "r"(smem_u32(bar)), "r"(parity)
                 : "memory");
    if (done) return;
  }
}

SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void consumer_sync() {  // named barrier 1 over the 8 consumer warps
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerWarps * 32) : "memory");
}

SGL_DEVICE void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

// Marlin's epilogue for one pair of outputs: bf16(acc) then bf16 * global scale (both round to nearest).
SGL_DEVICE bf16x2_t marlin_epilogue(float a0, float a1, bf16x2_t gs2) {
  return __hmul2(__floats2bfloat162_rn(a0, a1), gs2);
}

// ---- shared memory

template <int kTileM, int kStageRows, int kSlots>
struct Layout {
  // One ring slot: [2 panels x kStageRows x 512 B codes][2 x kStageRows x 64 B scales]
  //                [2 activation panels x kTileM rows x (kStageRows*32 + 16) B][header].
  // Panels: GEMM1 = (gate tile, up tile) over the same k rows (activation panel 0 serves both);
  //         GEMM2 = (first K half, second K half) of one output tile.
  static constexpr int kActRowBytes = kStageRows * 32 + 16;  // +16 B: conflict-free ldmatrix
  static constexpr int kWeightBytes = 2 * kStageRows * kRowBytes;
  static constexpr int kScaleBytes = 2 * kStageRows * kScaleRowBytes;
  static constexpr int kActBytes = 2 * kTileM * kActRowBytes;
  static constexpr int kScaleOff = kWeightBytes;
  static constexpr int kActOff = kScaleOff + kScaleBytes;
  static constexpr int kHeaderOff = kActOff + kActBytes;
  static constexpr int kSlotBytes = (kHeaderOff + 32 + 127) / 128 * 128;

  static constexpr int kBarOff = 0;  // full[kSlots], empty[kSlots], pub_full[kPubSlots], pub_empty[kPubSlots]
  static constexpr int kPubQueueOff = 8 * (2 * kSlots + 2 * kPubSlots);
  static constexpr int kRouteOff = 256;
  static_assert(kPubQueueOff + 4 * kPubSlots <= kRouteOff);
  static constexpr int kTileOff = kRouteOff + kMaxRoutes * 2;         // int16 route list
  static constexpr int kExpertOff = kTileOff + kMaxTiles * 8;         // tile records
  static constexpr int kMiscOff = kExpertOff + kMaxLocalExperts * 8;  // expert count/offset
  static constexpr int kScratchOff = (kMiscOff + 64 + 127) / 128 * 128;  // 256 B per consumer warp (scale exchange)
  static constexpr int kRingOff = (kScratchOff + kConsumerWarps * 256 + 127) / 128 * 128;
  static constexpr int kSmemBytes = kRingOff + kSlots * kSlotBytes;
  static_assert(kSmemBytes <= 227 * 1024, "shared memory budget");
  static_assert(kWeightBytes + kScaleBytes >= kConsumerWarps * 8 * kRedStride * 4, "reduction buffer = a used slot");
  static_assert(kSlots * kSlotBytes >= (kMaxRoutes / 32) * kMaxLocalExperts * 4, "the prologue's scratch is the ring");
};

struct Tile {
  int16_t expert, start, count, pad;  // routes route_list[start, start + count) of local expert `expert`
};

struct Misc {
  int num_tiles, num_gemm1, num_gemm2, total_jobs;
};

// ---- routing prologue

// Stable counting sort of the local routes by expert (deterministic), then tiles of <= kTileM routes.
template <int kTileM>
__device__ void build_routing(const Params& p, int16_t* route_list, Tile* tiles, int* expert_info, Misc* misc,
                              int* scratch) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int num_routes = p.num_tokens * p.top_k;
  const int num_chunks = (num_routes + 31) / 32;
  const int nl = p.num_local_experts;
  for (int i = tid; i < num_chunks * nl; i += kThreads) scratch[i] = 0;
  __syncthreads();
  // per chunk of 32 routes: how many routes of each expert
  for (int c = warp; c < num_chunks; c += kThreads / 32) {
    const int r = c * 32 + lane;
    int e = -1;
    if (r < num_routes) {
      e = __ldg(p.topk_ids + r);
      if (e < 0 || e >= nl) e = -1;
    }
    const uint32_t same = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(same) - 1) scratch[c * nl + e] = __popc(same);
  }
  __syncthreads();
  // per expert: exclusive prefix over chunks; totals
  for (int e = tid; e < nl; e += kThreads) {
    int run = 0;
    for (int c = 0; c < num_chunks; ++c) {
      const int v = scratch[c * nl + e];
      scratch[c * nl + e] = run;
      run += v;
    }
    expert_info[2 * e] = run;
  }
  __syncthreads();
  if (warp == 0) {
    // Expert offsets and the tile list: one warp scans the (<= 64) experts, lane l holding experts l and l + 32.
    int route_base = 0, tile_base = 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int e = lane + 32 * half;
      const int cnt = e < nl ? expert_info[2 * e] : 0;
      const int ntl = (cnt + kTileM - 1) / kTileM;
      int r = cnt, t = ntl;  // inclusive warp scans
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int r_up = __shfl_up_sync(0xffffffffu, r, o), t_up = __shfl_up_sync(0xffffffffu, t, o);
        if (lane >= o) {
          r += r_up;
          t += t_up;
        }
      }
      const int off = route_base + r - cnt, toff = tile_base + t - ntl;
      if (e < nl) {
        expert_info[2 * e + 1] = off;
        for (int s = 0; s < ntl; ++s) {
          tiles[toff + s].expert = static_cast<int16_t>(e);
          tiles[toff + s].start = static_cast<int16_t>(off + s * kTileM);
          tiles[toff + s].count = static_cast<int16_t>(min(kTileM, cnt - s * kTileM));
        }
      }
      route_base += __shfl_sync(0xffffffffu, r, 31);
      tile_base += __shfl_sync(0xffffffffu, t, 31);
    }
    if (lane == 0) {
      misc->num_tiles = tile_base;
      misc->num_gemm1 = tile_base * (p.inter / 64);
      misc->num_gemm2 = tile_base * (p.hidden / 64);
      misc->total_jobs = misc->num_gemm1 + misc->num_gemm2;
    }
  }
  __syncthreads();
  for (int c = warp; c < num_chunks; c += kThreads / 32) {
    const int r = c * 32 + lane;
    int e = -1;
    if (r < num_routes) {
      e = __ldg(p.topk_ids + r);
      if (e < 0 || e >= nl) e = -1;
    }
    const uint32_t same = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int rank = __popc(same & ((1u << lane) - 1u));
      route_list[expert_info[2 * e + 1] + scratch[c * nl + e] + rank] = static_cast<int16_t>(r);
    }
  }
  __syncthreads();
}

// ---- stage compute (one warp)

// One ring stage for one consumer warp: its kStageRows/4 k16 rows of its panel, 4 column groups of 16 columns,
// kNG token groups of 8. acc[j][g] = mma D fragment of column group j, token group g.
template <int kNG, int kGroups, int kStageRows, int kScaleOff>
struct StageCompute {
  // row_addr[j]: this lane's ldmatrix.x4 row address for token-group pair j (matrix lane/8: bit0 = k half,
  // bit1 = second group of the pair), already pointing at the stage's activation row of that token.
  static SGL_DEVICE void run(int ngroups, float (&acc)[4][kGroups][4], const uint8_t* sbase,
                             const uint32_t (&row_addr)[(kGroups + 1) / 2], int panel, int quarter, int lane,
                             uint32_t* scratch) {
    if constexpr (kNG > 1) {
      if (ngroups < kNG) {
        StageCompute<kNG - 1, kGroups, kStageRows, kScaleOff>::run(ngroups, acc, sbase, row_addr, panel, quarter,
                                                                   lane, scratch);
        return;
      }
    }
    static_assert((kStageRows / 4) % 2 == 0, "scale rows are decoded in pairs");
#pragma unroll
    for (int i = 0; i < kStageRows / 4; ++i) {
      const int r = quarter + 4 * i;
      const uint4 wq = *reinterpret_cast<const uint4*>(sbase + (panel * kStageRows + r) * kRowBytes + lane * 16);
      // The 4 lanes of a column pair need the same 8 scale bytes. Every other row, the warp decodes the 16 scale
      // words of this row (lanes 0-15) and the next (lanes 16-31) once and exchanges them through a warp-private
      // 256 B scratch: 6 instead of 24 integer ops per lane per two rows.
      if (i % 2 == 0) {
        __syncwarp();  // the previous pair's reads are done
        const int rr = r + 4 * (lane >> 4);
        const uint32_t q = *reinterpret_cast<const uint32_t*>(sbase + kScaleOff + (panel * kStageRows + rr) * kScaleRowBytes +
                                                              (lane & 15) * 4);
        uint32_t lo, hi;
        decode_scales(q, lo, hi);
        *reinterpret_cast<uint2*>(scratch + lane * 2) = make_uint2(lo, hi);
        __syncwarp();
      }
      // bf16x2 (s[cur_n], s[cur_n + 8]) for column groups 0..3
      const uint4 s4 = *reinterpret_cast<const uint4*>(scratch + (i % 2) * 32 + (lane >> 2) * 4);
      const uint32_t sc[4] = {s4.x, s4.y, s4.z, s4.w};
      uint32_t b[(kNG + 1) / 2 * 2][2];
#pragma unroll
      for (int g2 = 0; g2 < kNG; g2 += 2) {
        ldmatrix_x4(b[g2][0], b[g2][1], b[g2 + 1][0], b[g2 + 1][1], row_addr[g2 / 2] + r * 32);
      }
      const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // A = {a0, a1, a2, a3} = (row n, k lo), (row n + 8, k lo), (row n, k hi), (row n + 8, k hi); every
        // product with the column's scale is exact (as Marlin's __hmul2 with the broadcast scale).
        uint32_t a0, a1, a2, a3;
        decode_word(words[j], a0, a1, a2, a3);
        const bf16x2_t s2 = *reinterpret_cast<const bf16x2_t*>(&sc[j]);
        const bf16x2_t blo = __low2bfloat162(s2), bhi = __high2bfloat162(s2);
        const uint32_t slo = *reinterpret_cast<const uint32_t*>(&blo), shi = *reinterpret_cast<const uint32_t*>(&bhi);
        a0 = hmul2_u32(a0, slo);
        a1 = hmul2_u32(a1, shi);
        a2 = hmul2_u32(a2, slo);
        a3 = hmul2_u32(a3, shi);
#pragma unroll
        for (int g = 0; g < kNG; ++g) mma_bf16(acc[j][g], a0, a1, a2, a3, b[g][0], b[g][1]);
      }
    }
  }
};

// ---- kernel

template <int kTileM, int kStageRows, int kSlots>
__global__ void __launch_bounds__(kThreads, 1) nvfp4_moe_kernel(const __grid_constant__ Params p) {
  using L = Layout<kTileM, kStageRows, kSlots>;
  constexpr int kGroups = kTileM / 8;  // token groups of 8 (the mma n side)
  static_assert(kTileM % 16 == 0 && kStageRows % 8 == 0);

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::kBarOff);
  uint64_t* empty = full + kSlots;
  int16_t* route_list = reinterpret_cast<int16_t*>(smem + L::kRouteOff);
  Tile* tiles = reinterpret_cast<Tile*>(smem + L::kTileOff);
  int* expert_info = reinterpret_cast<int*>(smem + L::kExpertOff);
  Misc* misc = reinterpret_cast<Misc*>(smem + L::kMiscOff);
  uint8_t* ring = smem + L::kRingOff;
  uint32_t* scale_scratch = reinterpret_cast<uint32_t*>(smem + L::kScratchOff) + (threadIdx.x >> 5) * 64;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    for (int s = 0; s < kSlots; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], kConsumerWarps);
    }
    for (int s = 0; s < kPubSlots; ++s) {
      mbar_init(&full[2 * kSlots + s], 1);              // pub_full: a finished job to publish
      mbar_init(&full[2 * kSlots + kPubSlots + s], 1);  // pub_empty: queue entry free again
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  build_routing<kTileM>(p, route_list, tiles, expert_info, misc, reinterpret_cast<int*>(ring));

  const int num_gather = p.gather ? misc->num_tiles : 0, num_gemm1 = misc->num_gemm1;  // gather jobs lead the queue
  const int total_jobs = num_gather + misc->total_jobs;
  const int cb1_per_tile = p.inter / 64, cb2_per_tile = p.hidden / 64;
  const int k16_1 = p.hidden / 16, k16_2 = p.inter / 16;  // k16 rows of a GEMM1 / GEMM2 tile
  const int stages1 = p.hidden / (16 * kStageRows);       // GEMM1: K = hidden
  const int stages2 = p.inter / (32 * kStageRows);        // GEMM2: each panel covers half of K = inter
  int* counters = p.counters;

  uint64_t* pub_full = full + 2 * kSlots;
  uint64_t* pub_empty = pub_full + kPubSlots;
  int* pub_queue = reinterpret_cast<int*>(smem + L::kPubQueueOff);

  if (warp == kPublisherWarp) {
    // ---- publisher warp
    // Publishes finished GEMM1 jobs (fence + counter add) so the fence latency never stalls the consumers or the
    // ring. Ordering: consumer stores -> consumer bar.sync -> thread 0's mbarrier arrive (release, CTA) -> this
    // thread's wait (acquire, CTA) -> fence (GPU, cumulative) -> counter add, read with ld.acquire.gpu.
    if (lane == 0) {
      for (int q = 0;; ++q) {
        const int e = q % kPubSlots;
        mbar_wait_idle(&pub_full[e], (q / kPubSlots) & 1);
        const int tile_idx = pub_queue[e];
        mbar_arrive(&pub_empty[e]);
        if (tile_idx < 0) break;
        asm volatile("fence.proxy.async;" ::: "memory");  // generic writes -> other CTAs' TMA (async-proxy) reads
        __threadfence();
        atomicAdd(&counters[kDone1 + tile_idx], 1);
      }
    }
  } else if (warp == kProducerWarp) {
    // ---- producer warp
    const uint64_t policy = evict_first_policy();
    int it = 0;
    while (true) {
      // Claim the next job only now that it can be streamed: a job claimed one ahead would wait behind the
      // current one, which at the end of the launch leaves some CTAs idle while others still hold two jobs.
      int job = 0;
      if (lane == 0) job = atomicAdd(&counters[kQueue], 1);
      job = __shfl_sync(0xffffffffu, job, 0);
      const int j1 = job - num_gather, j2 = j1 - num_gemm1;  // index among the GEMM1 / GEMM2 jobs
      const int kind = job >= total_jobs ? kStop : j1 < 0 ? kGather : j2 < 0 ? kGemm1 : kGemm2;
      int tile_idx = j1 < 0 ? job : 0, cb = 0, nstages = 1, need = 0;  // need: published jobs of the tile to wait for
      const uint8_t* wsrc[2] = {nullptr, nullptr};  // per panel: first code row of the job
      const uint8_t* ssrc[2] = {nullptr, nullptr};  // per panel: first scale row
      if (kind == kGemm1) {
        tile_idx = j1 / cb1_per_tile;
        cb = j1 % cb1_per_tile;
        nstages = stages1;
        need = p.gather;  // its rows of xs
        const int e = tiles[tile_idx].expert;
#pragma unroll
        for (int panel = 0; panel < 2; ++panel) {  // gate tile cb, up tile I/64 + cb
          const int64_t row = row_index(e, 2 * cb1_per_tile, k16_1, panel * cb1_per_tile + cb, 0);
          wsrc[panel] = p.w13 + row * kRowBytes;
          ssrc[panel] = p.s13 + row * kScaleRowBytes;
        }
      } else if (kind == kGemm2) {
        tile_idx = j2 / cb2_per_tile;
        cb = j2 % cb2_per_tile;
        nstages = stages2;
        need = p.gather + cb1_per_tile;  // h of this tile: all of its GEMM1 jobs
        const int e = tiles[tile_idx].expert;
#pragma unroll
        for (int panel = 0; panel < 2; ++panel) {  // first / second half of K
          const int64_t row = row_index(e, cb2_per_tile, k16_2, cb, panel * (k16_2 / 2));
          wsrc[panel] = p.w2 + row * kRowBytes;
          ssrc[panel] = p.s2 + row * kScaleRowBytes;
        }
      }
      if (lane == 0 && need > 0) {
        while (ld_acquire(&counters[kDone1 + tile_idx]) < need) idle();
        asm volatile("fence.proxy.async;" ::: "memory");  // generic-proxy writes of xs / h -> our TMA reads
      }
      __syncwarp();
      const Tile tile = tiles[tile_idx];
      for (int s = 0; s < nstages; ++s, ++it) {
        const int slot = it % kSlots;
        uint8_t* sbase = ring + slot * L::kSlotBytes;
        if (lane == 0) {
          mbar_wait_idle(&empty[slot], ((it / kSlots) & 1) ^ 1);
          int* hdr = reinterpret_cast<int*>(sbase + L::kHeaderOff);
          hdr[0] = job;
          hdr[1] = s;
          hdr[2] = nstages;
          hdr[3] = kind;
          hdr[4] = tile_idx;
          hdr[5] = cb;
          if (kind == kGemm1 || kind == kGemm2) {
            const bool g1 = kind == kGemm1;
            const int act_boxes = (tile.count + 7) / 8;  // 8 sorted rows per box (GEMM2: per panel)
            const uint32_t act_bytes =
                (!g1 ? 2 * act_boxes * 8 : p.gather ? act_boxes * 8 : p.num_tokens) * L::kActRowBytes;
            mbar_arrive_expect_tx(&full[slot], L::kWeightBytes + L::kScaleBytes + act_bytes);
            // codes + scales: one contiguous bulk copy per panel each (kStageRows job-major rows)
#pragma unroll
            for (int panel = 0; panel < 2; ++panel) {
              bulk_copy_evict_first(sbase + panel * kStageRows * kRowBytes, wsrc[panel] + s * kStageRows * kRowBytes,
                                    kStageRows * kRowBytes, &full[slot], policy);
              bulk_copy_evict_first(sbase + L::kScaleOff + panel * kStageRows * kScaleRowBytes,
                                    ssrc[panel] + s * kStageRows * kScaleRowBytes, kStageRows * kScaleRowBytes,
                                    &full[slot], policy);
            }
            // activations
            if (!g1) {
              for (int panel = 0; panel < 2; ++panel) {
                for (int b = 0; b < act_boxes; ++b) {
                  tma_load_2d(sbase + L::kActOff + (panel * kTileM + 8 * b) * L::kActRowBytes, &p.h_map,
                              (panel * (p.inter / 2) + s * kStageRows * 16) / 4, tile.start + 8 * b, &full[slot]);
                }
              }
            } else if (p.gather) {
              for (int b = 0; b < act_boxes; ++b) {
                tma_load_2d(sbase + L::kActOff + 8 * b * L::kActRowBytes, &p.x_map, s * kStageRows * 4,
                            tile.start + 8 * b, &full[slot]);
              }
            } else {
              tma_load_2d(sbase + L::kActOff, &p.x_map, s * kStageRows * 4, 0, &full[slot]);
            }
          } else {
            mbar_arrive(&full[slot]);
          }
        }
        __syncwarp();
      }
      if (kind == kStop) break;
    }
  } else {
    // ---- consumer warps
    const int panel = warp >> 2;   // weight panel this warp reads
    const int quarter = warp & 3;  // k16 rows quarter, quarter + 4, ...
    float acc[4][kGroups][4];
    uint32_t row_off[(kGroups + 1) / 2];  // per job: this lane's ldmatrix row offsets within a ring slot
    int it = 0, pub_count = 0;            // pub_count: thread 0 only
    auto publish = [&](int entry) {       // thread 0: hand a finished job's tile (or -1: stop) to the publisher
      const int e = pub_count % kPubSlots;
      mbar_wait(&pub_empty[e], ((pub_count / kPubSlots) & 1) ^ 1);
      pub_queue[e] = entry;
      mbar_arrive(&pub_full[e]);
      ++pub_count;
    };
    while (true) {
      const int slot = it % kSlots;
      uint8_t* sbase = ring + slot * L::kSlotBytes;
      mbar_wait(&full[slot], (it / kSlots) & 1);
      const int* hdr = reinterpret_cast<const int*>(sbase + L::kHeaderOff);
      const int s = hdr[1], nstages = hdr[2], kind = hdr[3], tile_idx = hdr[4], cb = hdr[5];
      ++it;
      if (kind == kStop) {
        if (tid == 0) publish(-1);  // stop the publisher (after every queued publish)
        break;
      }
      if (kind == kGather) {  // this tile's x rows -> xs, in tile order (16 B per thread and step)
        const Tile tile = tiles[tile_idx];
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
        for (int r = 0; r < tile.count; ++r) {
          const int token = route_list[tile.start + r] / p.top_k;
          const int4* src = reinterpret_cast<const int4*>(p.x + static_cast<int64_t>(token) * p.hidden);
          int4* dst = reinterpret_cast<int4*>(p.xs + static_cast<int64_t>(tile.start + r) * p.hidden);
          for (int v = tid; v < p.hidden / 8; v += kConsumerWarps * 32) dst[v] = __ldg(src + v);
        }
        consumer_sync();  // every consumer's stores precede the publish
        if (tid == 0) publish(tile_idx);
        continue;
      }
      // ---- GEMM stage
      const bool gemm1 = kind == kGemm1;
      const Tile tile = tiles[tile_idx];
      const int ngroups = (tile.count + 7) / 8;
      if (s == 0) {  // per-job setup: zero the accumulators, ldmatrix row offsets
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int g = 0; g < kGroups; ++g)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[j][g][v] = 0.0f;
        const int act_panel = gemm1 ? 0 : panel;
#pragma unroll
        for (int j = 0; j < (kGroups + 1) / 2; ++j) {
          const int i = 16 * j + (lane & 7) + ((lane >> 4) & 1) * 8;  // tile row this lane addresses
          // GEMM1 (all-token box): smem row = the token itself; GEMM2: the tile row.
          const int srow = gemm1 && !p.gather ? route_list[tile.start + min(i, tile.count - 1)] / p.top_k : i;
          row_off[j] = L::kActOff + (act_panel * kTileM + srow) * L::kActRowBytes + ((lane >> 3) & 1) * 16;
        }
      }
      uint32_t row_addr[(kGroups + 1) / 2];
      const uint32_t slot_addr = smem_u32(sbase);
#pragma unroll
      for (int j = 0; j < (kGroups + 1) / 2; ++j) row_addr[j] = slot_addr + row_off[j];
      // Token-group count as a template argument: no per-MMA guards (ngroups is warp-uniform, but the
      // compiler cannot prove it and would serialize the .aligned instructions behind warp syncs).
      StageCompute<kGroups, kGroups, kStageRows, L::kScaleOff>::run(ngroups, acc, sbase, row_addr, panel, quarter,
                                                                    lane, scale_scratch);
      __syncwarp();
      if (lane == 0 && s != nstages - 1) mbar_arrive(&empty[slot]);
      if (s != nstages - 1) continue;

      // ---- job epilogue (all consumers). Reduction buffer: the last stage's weights, once every warp has used
      // them; that slot is released after the epilogue.
      consumer_sync();
      float* red = reinterpret_cast<float*>(sbase);
      const int e = tile.expert;
      const uint16_t gs_bits = gemm1 ? __ldg(p.gs13 + e) : __ldg(p.gs2 + e);
      const bf16x2_t gs2v = __bfloat162bfloat162(*reinterpret_cast<const bf16_t*>(&gs_bits));
      const int g_ = lane >> 2, t_ = lane & 3;
#pragma unroll
      for (int g = 0; g < kGroups; ++g) {
        if (g >= ngroups) break;  // ngroups is the same in every consumer warp (same tile)
        // this warp's partial sums for token group g -> red[warp][token][col]
        float* rw = red + warp * 8 * kRedStride;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = 16 * j + g_;
          rw[(2 * t_) * kRedStride + col] = acc[j][g][0];
          rw[(2 * t_ + 1) * kRedStride + col] = acc[j][g][1];
          rw[(2 * t_) * kRedStride + col + 8] = acc[j][g][2];
          rw[(2 * t_ + 1) * kRedStride + col + 8] = acc[j][g][3];
        }
        consumer_sync();
        // warp w finishes token 8g + w: lane owns columns 2*lane, 2*lane + 1
        const int row = 8 * g + warp;
        if (row < tile.count) {
          const int route = route_list[tile.start + row];
          float s0[2], s1[2];  // panel 0 / panel 1 sums, fixed order over the 4 warps of each panel
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int col = 2 * lane + c;
            s0[c] = red[(0 * 8 + warp) * kRedStride + col];
            s1[c] = red[(4 * 8 + warp) * kRedStride + col];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
              s0[c] = __fadd_rn(s0[c], red[(w * 8 + warp) * kRedStride + col]);
              s1[c] = __fadd_rn(s1[c], red[((4 + w) * 8 + warp) * kRedStride + col]);
            }
          }
          if (gemm1) {
            const bf16x2_t gate = marlin_epilogue(s0[0], s0[1], gs2v);
            const bf16x2_t up = marlin_epilogue(s1[0], s1[1], gs2v);
            const float h0 = silu_mul(__low2float(gate), __low2float(up));
            const float h1 = silu_mul(__high2float(gate), __high2float(up));
            *reinterpret_cast<bf16x2_t*>(p.h + static_cast<int64_t>(tile.start + row) * p.inter + cb * 64 + 2 * lane) =
                __floats2bfloat162_rn(h0, h1);
          } else {
            const bf16x2_t yv = marlin_epilogue(__fadd_rn(s0[0], s1[0]), __fadd_rn(s0[1], s1[1]), gs2v);
            *reinterpret_cast<bf16x2_t*>(p.y + static_cast<int64_t>(route) * p.hidden + cb * 64 + 2 * lane) = yv;
          }
        }
        consumer_sync();  // red is reused by the next token group
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // our red stores -> the slot's next TMA refill
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[slot]);
      // Hand a GEMM1 job to the publisher (every consumer's stores precede this: consumer_sync above); its tile's
      // GEMM2 jobs wait for it. GEMM2 outputs are only read after the launch.
      if (tid == 0 && gemm1) publish(tile_idx);
    }
  }

  // ---- teardown: last CTA resets the counters
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&counters[kExit], 1) == static_cast<int>(gridDim.x) - 1) {
      const int nt = misc->num_tiles;
      for (int i = 0; i < nt; ++i) counters[kDone1 + i] = 0;
      counters[kQueue] = 0;
      counters[kExit] = 0;
      __threadfence();
    }
  }
}

}  // namespace nvfp4_moe

// ---- host entry

template <int kTileM, int kStageRows, int kSlots>
void nvfp4_marlin_moe_fused(
    tvm::ffi::TensorView x,         // [M, H] bf16
    tvm::ffi::TensorView topk_ids,  // [M, top_k] int32 local expert slots (-1 = another rank's)
    tvm::ffi::TensorView w13,       // [E, H/16, 4I] int32, job-major
    tvm::ffi::TensorView s13,       // [E, H/16, 2I] uint8 (Marlin-processed fp8 scales), job-major
    tvm::ffi::TensorView gs13,      // [E] bf16
    tvm::ffi::TensorView w2,        // [E, I/16, 2H] int32, job-major
    tvm::ffi::TensorView s2,        // [E, I/16, H] uint8, job-major
    tvm::ffi::TensorView gs2,       // [E] bf16
    tvm::ffi::TensorView xs,        // [M*top_k + 8, H] bf16 workspace (only used above kBoxTokens tokens)
    tvm::ffi::TensorView h,         // [M*top_k + 8, I] bf16 workspace
    tvm::ffi::TensorView y,         // [M*top_k, H] bf16 expert outputs by route
    tvm::ffi::TensorView counters   // [>= kNumCounters] int32, zeroed once
) {
  using namespace host;
  using namespace nvfp4_moe;
  using L = Layout<kTileM, kStageRows, kSlots>;

  SymbolicSize M{"num_tokens"}, K{"top_k"}, H{"hidden"}, I{"inter"}, E{"num_local_experts"};
  SymbolicSize HW{"hidden_words"}, I2W{"inter2_words"}, HK{"hidden_k16"}, IK{"inter_k16"}, I2{"inter2"};
  SymbolicSize R{"routes"}, C{"counters"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({E, HK, I2W}).with_dtype<int32_t>().with_device(device_).verify(w13);
  TensorMatcher({E, HK, I2}).with_dtype<uint8_t>().with_device(device_).verify(s13);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs13);
  TensorMatcher({E, IK, HW}).with_dtype<int32_t>().with_device(device_).verify(w2);
  TensorMatcher({E, IK, H}).with_dtype<uint8_t>().with_device(device_).verify(s2);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(gs2);
  SymbolicSize RH{"h_rows"};
  TensorMatcher({RH, I}).with_dtype<bf16_t>().with_device(device_).verify(h);
  TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device_).verify(y);
  TensorMatcher({C}).with_dtype<int32_t>().with_device(device_).verify(counters);

  const int num_tokens = static_cast<int>(M.unwrap()), top_k = static_cast<int>(K.unwrap());
  const int hidden = static_cast<int>(H.unwrap()), inter = static_cast<int>(I.unwrap());
  const int num_local = static_cast<int>(E.unwrap());
  RuntimeCheck(I2.unwrap() == 2 * inter && I2W.unwrap() == 4 * inter, "w13 must be [E, H/16, 4I] int32");
  RuntimeCheck(HK.unwrap() == hidden / 16 && IK.unwrap() == inter / 16 && HW.unwrap() == 2 * hidden, "bad shapes");
  RuntimeCheck(R.unwrap() == M.unwrap() * K.unwrap(), "bad workspace shapes");
  RuntimeCheck(RH.unwrap() == R.unwrap() + 8, "h needs num_tokens * top_k + 8 rows (8-row boxes)");
  RuntimeCheck(C.unwrap() >= kNumCounters, "counters too small");
  RuntimeCheck(hidden % (16 * kStageRows) == 0 && inter % (32 * kStageRows) == 0, "K must be a stage multiple");
  RuntimeCheck(hidden % 64 == 0 && inter % 64 == 0, "N must be a multiple of the 64-column Marlin tile");
  RuntimeCheck(num_local <= kMaxLocalExperts, "too many experts");
  RuntimeCheck(num_tokens <= kMaxTokens && num_tokens * top_k <= kMaxRoutes, "too many tokens / routes");
  RuntimeCheck(num_tokens * top_k / kTileM + num_local <= kMaxTiles, "too many tiles");
  if (num_tokens == 0) return;

  Params params{
      .w13 = static_cast<const uint8_t*>(w13.data_ptr()),
      .s13 = static_cast<const uint8_t*>(s13.data_ptr()),
      .w2 = static_cast<const uint8_t*>(w2.data_ptr()),
      .s2 = static_cast<const uint8_t*>(s2.data_ptr()),
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
      .gs13 = static_cast<const uint16_t*>(gs13.data_ptr()),
      .gs2 = static_cast<const uint16_t*>(gs2.data_ptr()),
      .xs = static_cast<bf16_t*>(xs.data_ptr()),
      .h = static_cast<bf16_t*>(h.data_ptr()),
      .y = static_cast<bf16_t*>(y.data_ptr()),
      .counters = static_cast<int*>(counters.data_ptr()),
      .num_tokens = num_tokens,
      .top_k = top_k,
      .hidden = hidden,
      .inter = inter,
      .num_local_experts = num_local,
  };

  // Activation boxes over 8-byte elements (a box is at most 256 elements wide): box width = padded smem pitch,
  // rows = all tokens (x) or 8 (xs, h).
  const auto act_map = [](const void* base, uint64_t width, uint64_t rows, uint32_t box_rows) {
    return make_tensor_map_2d(
        CU_TENSOR_MAP_DATA_TYPE_UINT64, base, width / 4, rows, 2 * width, L::kActRowBytes / 8, box_rows,
        CU_TENSOR_MAP_SWIZZLE_NONE);
  };
  params.gather = num_tokens > kBoxTokens;
  if (params.gather) {
    TensorMatcher({RH, H}).with_dtype<bf16_t>().with_device(device_).verify(xs);
    params.x_map = act_map(xs.data_ptr(), hidden, RH.unwrap(), 8);
  } else {
    params.x_map = act_map(x.data_ptr(), hidden, num_tokens, num_tokens);
  }
  params.h_map = act_map(h.data_ptr(), inter, RH.unwrap(), 8);

  const DLDevice device = device_.unwrap();
  int dev = device.device_id, sms = 0;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  auto kernel = nvfp4_moe_kernel<kTileM, kStageRows, kSlots>;
  // Set on every call (host-only, not captured into graphs): a cached "already set" flag would be shared by every
  // JIT module that instantiates this template in the process, while each module has its own kernel.
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes));
  LaunchKernel(sms, kThreads, device, L::kSmemBytes)(kernel, params);
}

}  // namespace sglang
