// Persistent W4A16 routed-experts kernel for Muse Spark (sm_90a). Derived from keell0renz/muse-open-kernel-challenge
// kernels/muse_moe_w4a16.py, commit 8e30e1be994db4310794b8d04e90d18d895deb84 (Apache License 2.0; NOTICE: Copyright 2026
// team keell0renz (Bohdan Agarkov)). That file carries, and this one keeps: 'Portions Copyright vjeux, from
// https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.' and 'Submitted by alygg77
// under the Apache License 2.0 with this notice retained.' (alygg77/okc-muse-spark-kernels, commit 6cae49a); portions follow
// code posted by Matsvei (kernarc user 'matvey', Apache License 2.0). Serving form: local expert ids in, per-route BF16
// expert outputs out, stock-Marlin rounding in the epilogues.
//
// What it computes. For every route (token t, slot k) whose expert id e = topk_ids[t][k] is local, i.e. in
// [expert_lo, expert_lo + num_local) (the serving form passes local ids with expert_lo = 0, and -1 for other ranks' routes):
//     out[t * 8 + k] = down_e( silu(gate_e(x_t)) * up_e(x_t) )          (BF16, one row of kHidden per route)
// Weights are NVFP4: 4-bit e2m1 codes, one e4m3 scale per 16 K, one fp32 global scale per expert and projection. Rows of
// `out` of non-local routes are not written. Phase A is the fused gate/up GEMM with a SwiGLU epilogue, phase B the down GEMM.
//
// How. Both GEMMs are RS-wgmma (wgmma.m64nNk16, bf16): the weights are the M operand, dequantized FP4 -> BF16 in registers,
// and the activations (N = 8 * n-tiles tokens, at most kChunkTokens per job) are the shared-memory operand. A CTA is 4
// consumer warpgroups, each owning 64 rows of a 256-row unit, plus two producer warps that stream the operands through
// shared-memory rings with TMA bulk copies (weights) and per-stage x slices (activations).
//   job   = (expert, at most kChunkTokens of its tokens);   unit = (job, 256 weight rows): 32 per job in phase A, 16 in phase B
//   stage = one 256-wide K slice of a unit (16 per unit): 36 KB of weights = 4 warpgroup pieces of 8 KB codes + 1 KB scales
// Stream-K: the stages of all units are cut into one contiguous range per CTA with equal modeled cost; a unit cut between CTAs
// accumulates its partial sums in a fix-up slot (red.global.add) and the share that finishes last runs the epilogue.
// Every CTA derives the same job table from topk_ids (routing prologue), so no table is exchanged. What CTAs do exchange
// through global memory (gathered x rows, SwiGLU rows, fix-up partial sums) is published with release / acquire flags
// (see the note at x_producer on the async proxy).
//
// Host contract (see Params, the workspace constants and smem_bytes() below):
//   grid = the SMs that can each hold one CTA at once (the CTAs wait for each other, so all must be resident), below
//   kFixupSlots; the same grid for every launch that shares a `flags` region (the launch parity assumes it); block = kThreads;
//   dynamic shared memory = smem_bytes() (set MaxDynamicSharedMemorySize); one launch at a time per workspace (programmatic
//   dependent launch is supported);
//   x [num_tokens <= kMaxTokens, kHidden] bf16; topk_ids [num_tokens, 8] int32; out [num_tokens * 8, kHidden] bf16;
//   weights packed as described at Params::gate_up_w, with block-scale bytes that are positive normal e4m3 values
//   (0x08..0x7E: the scale decode in run_segment is exact only there); `flags` and the fix-up area zero before the first
//   launch; 16-byte alignment for topk_ids, gate_up_w, down_w, gate_up_x, down_x and workspace, 4-byte for x.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace sglang::expert_wgmma {

// ------------------------------------------------------------------------------------------------ launch constants

constexpr int kHidden = 4096;                         // hidden size == intermediate size
constexpr int kTopK = 8;                              // routes per token
constexpr int kWarpgroups = 4;                        // consumer warpgroups, 4 warps each
constexpr int kConsumerWarps = kWarpgroups * 4;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kThreads = kConsumerThreads + 64;       // + weight-producer warp + x-producer warp
constexpr int kMaxTokens = 384;                       // tokens per launch
constexpr int kMaxRoutes = kMaxTokens * kTopK;
constexpr int kSmallJobTokens = 8;                    // experts with 1..this many tokens make 'small' jobs, placed after the others
constexpr int kChunkTokens = 64;                      // at most this many tokens per job: a larger expert is cut into several
constexpr int kMaxLocalExperts = 32;                  // the routing scan maps one expert to each lane
constexpr int kMaxJobs = kMaxLocalExperts + kMaxRoutes / kChunkTokens + 8;  // one job per expert, one more per full chunk, slack
constexpr int kMaxNTiles = kChunkTokens / 8;          // wgmma N = 8 * n-tiles
constexpr int kStagesPerUnit = 16;                    // K = 4096 in 256-wide stages
constexpr int kUnitRows = 256;                        // weight rows per unit
constexpr int kGateUpUnits = 2 * kHidden / kUnitRows; // gate and up rows of one expert
constexpr int kDownUnits = kHidden / kUnitRows;

// ------------------------------------------------------------------------------------------------ pipeline constants

constexpr int kWeightSlots = 3;                       // weight ring slots (one stage each)
constexpr int kXSlots = 3;                            // x ring slots (one stage's token rows each)
constexpr int kStageBytes = 36864;                    // one stage of weights: 4 pieces x (8192 B codes + 1024 B scales)
constexpr int kPieceBytes = 9216;                     // one warpgroup's piece of a stage
constexpr int kXSlotBytes = kMaxNTiles * 4096;        // an x slot: up to kChunkTokens rows x 256 K x 2 B
// Bytes of one expert's weights in Params::gate_up_w / Params::down_w.
constexpr int64_t gate_up_expert_bytes() { return int64_t(kGateUpUnits) * kStagesPerUnit * kStageBytes; }
constexpr int64_t down_expert_bytes() { return int64_t(kDownUnits) * kStagesPerUnit * kStageBytes; }
// mbarrier indices: full = bytes landed (one arrival with expect_tx), empty = consumers done (one arrival per consumer warp)
constexpr int kBarWeightFull = 0, kBarWeightEmpty = kBarWeightFull + kWeightSlots;
constexpr int kBarXFull = kBarWeightEmpty + kWeightSlots, kBarXEmpty = kBarXFull + kXSlots;
constexpr int kNumBars = kBarXEmpty + kXSlots;
// named barriers (bar.sync / bar.arrive ids)
constexpr int kNamedBarConsumers = 1;     // the consumer threads
constexpr int kNamedBarAll = 2;           // every thread of the CTA
constexpr int kNamedBarWarpgroup0 = 3;    // 3 + warpgroup: the 128 threads of one consumer warpgroup
constexpr int kNamedBarRoutingReady = 7;  // consumers arrive after routing, the x-producer warp waits

// L2 cache-eviction policies (CUTLASS CacheHintSm90): weights are streamed (evict first); the SwiGLU rows stored into down_x
// are re-read by phase B (evict last)
constexpr uint64_t kEvictFirst = 0x12F0000000000000ull;
constexpr uint64_t kEvictLast = 0x14F0000000000000ull;

// ------------------------------------------------------------------------------------------------ workspace constants

// Cross-CTA flag region `Params::flags` (ints), two sets selected by the launch parity (see moe_fused):
//   [kFlagExpertDone, +64)   per expert (2 x 32): phase-B unit completions (4 warpgroups x 16 units per job); written, and read
//                            by nothing in this serving form
//   kFlagLaunchCounter       launch counter, wraps at 2 * grid: its value tells the launch parity
//   [kFlagXReady, +192)      2 x kXReadyStride: rows of the job's x gathered into Params::gate_up_x
//   [kFlagGateUpDone, ...)   2 x (kMaxJobs * 16): per (job, phase-B stage), phase-A warpgroup epilogues finished (8 = ready)
constexpr int kFlagExpertDone = 0, kFlagLaunchCounter = 64, kFlagXReady = 128, kXReadyStride = 96, kFlagGateUpDone = 384;
constexpr int kFlagInts = 4096;
static_assert(kMaxJobs <= kXReadyStride && kFlagGateUpDone + 2 * kMaxJobs * 16 <= kFlagInts, "flag region");

// Stream-K fix-up area, in floats, kMaxRoutes * kHidden floats into Params::workspace (the part before it is not used by this
// kernel): per phase kFixupSlots slots (a slot is a CTA index; the original sizing keeps one spare beyond the grid) x 4 warpgroups
// x kFixupSlotWords partial sums [n-tile][128 threads][4], then per phase kFixupSlots x 4 counters (ints). kFixupFloats is the
// size the host provides (its last 136 * 16 floats are unused slack).
constexpr int kFixupSlots = 160;
constexpr int kFixupSlotWords = kMaxNTiles * 512;
constexpr size_t kFixupFloats = (size_t)2 * kFixupSlots * kWarpgroups * kFixupSlotWords + 2 * kFixupSlots * kWarpgroups + 136 * 16;
// Padded rows (8 per job) of all jobs, upper bound: Params::gate_up_x and Params::down_x hold kXRows * kHidden bf16 each.
constexpr int kXRows = kMaxRoutes + 8 * kMaxJobs;
static_assert(kFixupFloats > 0 && kXRows >= kMaxRoutes, "workspace sizes");

// ------------------------------------------------------------------------------------------------ launch parameters

struct Params {
  const float* gate_up_scale;  // [num_local] fp32 global scale of each expert's fused gate/up projection
  const float* down_scale;     // [num_local] fp32 global scale of each expert's down projection
  // Weights: [local expert][256-row unit][stage 0..15][warpgroup 0..3][8192 B codes, 1024 B scales], i.e. one 36864 B block per
  // (unit, stage); 32 units per expert for gate/up, 16 for down. Inside every 256-wide stage K is permuted (the packer applies the
  // same permutation as gather_x): position p = 16 (4 lg + j) + c holds natural column 16 (4 t + j) + 4 lg + i of the stage, with
  // t = (c >> 1) & 3 and i = (c & 1) | ((c >> 3) << 1), so that a lane's k16 step j of all four load groups uses scale block
  // 4 t + j. The rows of a gate/up unit are gate and up interleaved in groups of 8 (a 16-row block: 8 gate rows, then the 8 up
  // rows), ordered so that SwiGLU column P = 8 r16 + g (block r16, lane row g) is intermediate channel 256 (P >> 8) + kperm(P & 255),
  // kperm being that stage permutation: phase A stores column P at position P of down_x, which is phase B's K order.
  const unsigned char* gate_up_w;
  const unsigned char* down_w;
  __nv_bfloat16* gate_up_x;    // [kXRows rows][kHidden] x gathered per job, per stage, in the wgmma B layout [stage][n8][k8][8][8]
  __nv_bfloat16* down_x;       // the same for phase B: the SwiGLU output
  int* x_ready;                // must be flags + kFlagXReady (the per-launch reset of the other parity writes through `flags`)
  int* gate_up_done;           // must be flags + kFlagGateUpDone
  int* flags;                  // kFlagInts ints
  uint32_t zero;               // always 0, opaque to the compiler (keeps a multiply on the FMA pipe, see run_segment)
  const __nv_bfloat16* x;      // [num_tokens, kHidden]
  const int* topk_ids;         // [num_tokens, kTopK] expert ids; ids outside the local range (e.g. -1) are skipped
  int num_tokens, expert_lo, num_local;  // local experts are [expert_lo, expert_lo + num_local), num_local <= kMaxLocalExperts
  float* workspace;            // kMaxRoutes * kHidden + kFixupFloats floats
  float* ss0;                  // only copied into shared memory (Smem::ss_ptr), never dereferenced: any value
  float* ss1;
  __nv_bfloat16* out;          // [num_tokens * kTopK, kHidden]
};

// The static part of the dynamic shared memory; the weight and x rings follow it (128-byte aligned).
// The fields named sink_*, and ss_ptr, are write-only here (in the original kernel only its combine pass and small-batch paths,
// since removed, read some of them). They are kept because deleting any of these stores makes ptxas reallocate registers and
// reschedule the whole kernel, and the code that was tuned and tested on H200 would no longer be the code that runs. Remove
// them only together with a new measurement.
struct Smem {
  uint64_t bars[kNumBars];
  int last_arriver[kWarpgroups];       // per warpgroup: this warpgroup completed a split unit
  int cost_prefix_a[kMaxJobs + 1];     // stream-K: modeled cost before each job, phase A
  int cost_prefix_b[kMaxJobs + 1];     // phase B
  int job_row[kMaxJobs + 1];           // first padded row of each job in gate_up_x / down_x (8 rows per n-tile)
  uint32_t cost_total_a;
  uint32_t cost_total_b;
  int stage_range[4];                  // this CTA's [begin, end) stages: phase A, phase B
  int sink_a, sink_b, sink_c, sink_d;
  void* sink_ptr;
  int sink_count[64], sink_offset[64];
  int warp_count[kConsumerWarps][kMaxLocalExperts];  // routing: per warp and expert, routes counted, then their start
  int job_expert[kMaxJobs], job_start[kMaxJobs], job_count[kMaxJobs];  // job table: expert, first sorted entry, tokens
  int num_chunk_jobs, num_small_jobs;  // chunk jobs (experts above kSmallJobTokens) come first
  int parity;                          // launch parity: which flag set this launch uses
  float* ss_ptr;                       // sink
  int sink_dync[kMaxJobs];
  signed char route_expert[kMaxRoutes];  // local expert of route t * 8 + k, or -1
  short entry[kMaxRoutes];               // routes sorted by expert: t * 8 + k
  short sink_pos[kMaxRoutes];
};

// The fix-up partial sums and counters of phase `pb` inside Params::workspace.
__device__ __forceinline__ float* fixup_buffer(const Params& p, int pb) {
  return p.workspace + (size_t)kMaxRoutes * kHidden + (size_t)pb * kFixupSlots * kWarpgroups * kFixupSlotWords;
}
__device__ __forceinline__ int* fixup_counters(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.workspace + (size_t)kMaxRoutes * kHidden +
                                (size_t)2 * kFixupSlots * kWarpgroups * kFixupSlotWords) +
         pb * kFixupSlots * kWarpgroups;
}

constexpr size_t kRingOffset = (sizeof(Smem) + 127) / 128 * 128;
constexpr size_t smem_bytes() { return kRingOffset + (size_t)kWeightSlots * kStageBytes + (size_t)kXSlots * kXSlotBytes; }

// ------------------------------------------------------------------------------------------------ small PTX helpers

extern __shared__ __align__(16) unsigned char smem_raw[];

__device__ __forceinline__ int uniform_warp(int tid) { return __shfl_sync(0xffffffffu, tid >> 5, 0); }
__device__ __forceinline__ void sync_consumers() {
  asm volatile("bar.sync %0, %1;\n" ::"n"(kNamedBarConsumers), "n"(kConsumerThreads) : "memory");
}
__device__ __forceinline__ void sync_all() { asm volatile("bar.sync %0, %1;\n" ::"n"(kNamedBarAll), "n"(kThreads) : "memory"); }
__device__ __forceinline__ void sync_warpgroup(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(kNamedBarWarpgroup0 + wg) : "memory");
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_addr(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_addr(bar)), "r"(parity) : "memory");
}
// Arm `bar` for `bytes` (arrive + expect_tx) and start a TMA bulk copy global -> shared that completes on it; one thread.
__device__ __forceinline__ void bulk_copy_weights(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_addr(dst)), "l"(src), "r"(bytes), "r"(smem_addr(bar)), "l"(kEvictFirst) : "memory");
}
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
// Cross-proxy fence for global memory: orders this thread's earlier generic-proxy writes before later async-proxy accesses (the
// bulk copies of x_producer read rows that other threads and CTAs wrote with plain stores, see the x_producer note).
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ void st_global_bf16_evict_last(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n"
               ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(kEvictLast) : "memory");
}

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up.
__device__ __forceinline__ int mul_div_floor(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}

// ------------------------------------------------------------------------------------------------ dequantization

// a x (b.lo, b.lo) and a x (b.hi, b.hi) on packed bf16x2: the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1).
__device__ __forceinline__ uint32_t mul_bf16x2_lo(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t mul_bf16x2_hi(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Dequantize one 32-bit word of 8 e2m1 codes into the 4 bf16x2 registers of a wgmma A fragment. Every 16-bit half of a result
// is a bf16 whose sign is bit 15, whose exponent field (bits 8..7) holds the code's two exponent bits and whose top mantissa
// bit (bit 6) holds its mantissa bit: as a bf16 that is exactly e2m1 * 2^-126. The packer stores the codes at the bit positions
// these extractions read: r0 = word, r1 = word << 4, r2 = rotl(word, 10), r3 = 6 bits of word << 6 plus the two high exponent
// bits from rotl(word, 14). 7 ALU + 2 IMAD.SHL per 8 weights (the left shifts are multiplies, which run on the FMA pipe).
__device__ __forceinline__ void dequant_e2m1x8(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

// ------------------------------------------------------------------------------------------------ routing prologue

// Every CTA runs this and gets the same result: route_expert[t * 8 + k] = local expert or -1; a counting sort of the routes by
// expert (entry[]); the job table (job_expert / job_start / job_count). Experts above kSmallJobTokens tokens become
// ceil(tokens / kChunkTokens) jobs first, in expert order, then one job per remaining expert.
__device__ void route_tokens(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = uniform_warp(tid);
  const int E = p.num_tokens * kTopK;
  const int CH = ((E + kConsumerWarps * 32 - 1) / (kConsumerWarps * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < kConsumerWarps * 32) S.warp_count[tid >> 5][tid & 31] = 0;
  {  // 16-byte loads of topk_ids (E is a multiple of 8): one or two per thread, all issued before the stores
    constexpr int LPT = (kMaxRoutes / 4 + kConsumerThreads - 1) / kConsumerThreads;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * kConsumerThreads;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * kConsumerThreads;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.expert_lo, ev[k].y - p.expert_lo, ev[k].z - p.expert_lo, ev[k].w - p.expert_lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.num_local) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.num_local) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.num_local) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.num_local) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.route_expert[i4 * 4]) = c;
      }
    }
  }
  sync_consumers();
  // each warp counts its slice of the routes per expert
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.route_expert[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.warp_count[warp][e] += __popc(peers);
  }
  sync_consumers();
  if (warp == 0) {  // lane = expert: totals, offsets into the sorted list, and the job table
    int c[kConsumerWarps];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) { c[w] = (lane < p.num_local) ? S.warp_count[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.sink_count[lane] = tot;  // sink: write-only (see Smem)
    S.sink_offset[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) { S.warp_count[w][lane] = o2; o2 += c[w]; }
    // jobs: chunk jobs (tokens > kSmallJobTokens, chunks of kChunkTokens) first, then small jobs (0 < tokens <= kSmallJobTokens)
    const int nfj = tot > kSmallJobTokens ? (tot + kChunkTokens - 1) / kChunkTokens : 0;
    const int nsj = (tot > 0 && tot <= kSmallJobTokens) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.job_expert[fj + q] = lane;
      S.job_start[fj + q] = off + q * kChunkTokens;
      S.job_count[fj + q] = min(kChunkTokens, tot - q * kChunkTokens);
    }
    if (nsj) { S.job_expert[sj] = lane; S.job_start[sj] = off; S.job_count[sj] = tot; }
    if (lane == 0) { S.num_chunk_jobs = nfTot; S.num_small_jobs = nsTot; }
    __syncwarp();
  }
  sync_consumers();
  // each warp places its routes into the sorted list
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.route_expert[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.warp_count[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.entry[q] = (short)i;
      S.sink_pos[i] = (short)q;  // sink
    } else if (i < i1) {
      S.sink_pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.warp_count[warp][e] += __popc(peers);
    __syncwarp();
  }
  sync_consumers();
}

// ------------------------------------------------------------------------------------------------ wgmma

// wgmma.m64n{8N}k16 (bf16 in, f32 accumulate) with A (the dequantized weights) in registers and B (x) in shared memory behind
// `desc`: D[64 x 8N] (+)= A[64 x 16] * B[16 x 8N]. The accumulators d[0..N-1][0..3] are the asm operands %0 .. %(4N-1)
// (4 floats per 8-token tile), then come A's 4 registers and the descriptor. first() starts an accumulation (scale-d = 0, d is
// write-only), accumulate() continues it.
__device__ __forceinline__ uint64_t smem_matrix_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

#define WGMMA_REGS4(c, i) c(d[i][0]), c(d[i][1]), c(d[i][2]), c(d[i][3])
#define WGMMA_OUT_1(c) WGMMA_REGS4(c, 0)
#define WGMMA_OUT_2(c) WGMMA_OUT_1(c), WGMMA_REGS4(c, 1)
#define WGMMA_OUT_3(c) WGMMA_OUT_2(c), WGMMA_REGS4(c, 2)
#define WGMMA_OUT_4(c) WGMMA_OUT_3(c), WGMMA_REGS4(c, 3)
#define WGMMA_OUT_5(c) WGMMA_OUT_4(c), WGMMA_REGS4(c, 4)
#define WGMMA_OUT_6(c) WGMMA_OUT_5(c), WGMMA_REGS4(c, 5)
#define WGMMA_OUT_7(c) WGMMA_OUT_6(c), WGMMA_REGS4(c, 6)
#define WGMMA_OUT_8(c) WGMMA_OUT_7(c), WGMMA_REGS4(c, 7)
#define WGMMA_WRITE(x) "=f"(x)
#define WGMMA_UPDATE(x) "+f"(x)
#define WGMMA_LIST_1 "%0, %1, %2, %3"
#define WGMMA_LIST_2 WGMMA_LIST_1 ", %4, %5, %6, %7"
#define WGMMA_LIST_3 WGMMA_LIST_2 ", %8, %9, %10, %11"
#define WGMMA_LIST_4 WGMMA_LIST_3 ", %12, %13, %14, %15"
#define WGMMA_LIST_5 WGMMA_LIST_4 ", %16, %17, %18, %19"
#define WGMMA_LIST_6 WGMMA_LIST_5 ", %20, %21, %22, %23"
#define WGMMA_LIST_7 WGMMA_LIST_6 ", %24, %25, %26, %27"
#define WGMMA_LIST_8 WGMMA_LIST_7 ", %28, %29, %30, %31"

template <int NTT>
struct Wgmma;

#define WGMMA_SPEC(N, COLS, A_REGS, DESC_REG)                                                                          \
  template <>                                                                                                          \
  struct Wgmma<N> {                                                                                                    \
    static __device__ __forceinline__ void first(float (&d)[kMaxNTiles][4], uint32_t a0, uint32_t a1, uint32_t a2,    \
                                                 uint32_t a3, uint64_t desc) {                                         \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #COLS "k16.f32.bf16.bf16 {" WGMMA_LIST_##N "}, {" A_REGS       \
                   "}, " DESC_REG ", 0, 1, 1, 0;\n"                                                                    \
                   : WGMMA_OUT_##N(WGMMA_WRITE)                                                                        \
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                                   \
    }                                                                                                                  \
    static __device__ __forceinline__ void accumulate(float (&d)[kMaxNTiles][4], uint32_t a0, uint32_t a1,            \
                                                      uint32_t a2, uint32_t a3, uint64_t desc) {                       \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #COLS "k16.f32.bf16.bf16 {" WGMMA_LIST_##N "}, {" A_REGS       \
                   "}, " DESC_REG ", 1, 1, 1, 0;\n"                                                                    \
                   : WGMMA_OUT_##N(WGMMA_UPDATE)                                                                       \
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                                   \
    }                                                                                                                  \
  };
WGMMA_SPEC(1, 8, "%4, %5, %6, %7", "%8")
WGMMA_SPEC(2, 16, "%8, %9, %10, %11", "%12")
WGMMA_SPEC(3, 24, "%12, %13, %14, %15", "%16")
WGMMA_SPEC(4, 32, "%16, %17, %18, %19", "%20")
WGMMA_SPEC(5, 40, "%20, %21, %22, %23", "%24")
WGMMA_SPEC(6, 48, "%24, %25, %26, %27", "%28")
WGMMA_SPEC(7, 56, "%28, %29, %30, %31", "%32")
WGMMA_SPEC(8, 64, "%32, %33, %34, %35", "%36")
#undef WGMMA_SPEC
#undef WGMMA_REGS4
#undef WGMMA_OUT_1
#undef WGMMA_OUT_2
#undef WGMMA_OUT_3
#undef WGMMA_OUT_4
#undef WGMMA_OUT_5
#undef WGMMA_OUT_6
#undef WGMMA_OUT_7
#undef WGMMA_OUT_8
#undef WGMMA_WRITE
#undef WGMMA_UPDATE
#undef WGMMA_LIST_1
#undef WGMMA_LIST_2
#undef WGMMA_LIST_3
#undef WGMMA_LIST_4
#undef WGMMA_LIST_5
#undef WGMMA_LIST_6
#undef WGMMA_LIST_7
#undef WGMMA_LIST_8

// ------------------------------------------------------------------------------------------------ stream-K stage ranges

// Stage ids of a phase: (job << (9 - phase)) + unit * 16 + stage, i.e. 512 per job in phase A (32 units) and 256 in phase B
// (16 units). The stages are split between the CTAs by modeled cost: stage_cost() per stage by the job's n-tiles (relative
// units, fitted per phase) plus unit_cost() per unit for its epilogue. The cost arithmetic of the prologue is 32-bit, so that no
// 64-bit divide subroutine runs from the cold instruction cache: tot * G < 2^31 since tot <= 88 jobs x 32 units x (16 x 255 + 80)
// and G <= 160. cta_holding_stage, which runs per split unit in the main loop, starts from one 64-bit divide and corrects it.
constexpr unsigned long long pack_costs(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int kStageCostA[8] = {112, 135, 140, 158, 173, 185, 200, 207};  // by n-tiles 1..8, phase A / phase B
constexpr int kStageCostB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long kStageCostPackedA = pack_costs(kStageCostA), kStageCostPackedB = pack_costs(kStageCostB);
static_assert(kStageCostA[0] > 0 && kStageCostA[7] < 256 && kStageCostB[0] > 0 && kStageCostB[7] < 256, "stage costs: 1..255");

__device__ __forceinline__ int stage_cost(int pb, int cnt) {
  return (int)(((pb ? kStageCostPackedB : kStageCostPackedA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ int unit_cost(int pb) { return pb ? 70 : 80; }

__device__ __forceinline__ void cost_prefix_sums(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.cost_prefix_a[j] = (int)acc;
    S.cost_prefix_b[j] = (int)accB;
    // (80 and 70 are unit_cost(0) and unit_cost(1))
    acc += ((uint32_t)stage_cost(0, S.job_count[j]) * 16u + 80) << 5;   // 32 units x (16 stages + the unit's epilogue)
    accB += ((uint32_t)stage_cost(1, S.job_count[j]) * 16u + 70) << 4;  // 16 units
  }
  S.cost_prefix_a[nj] = (int)acc;
  S.cost_prefix_b[nj] = (int)accB;
  S.cost_total_a = acc;
  S.cost_total_b = accB;
}

// The stage whose cost interval holds cost position x (the unit's epilogue cost sits before its stage 0).
__device__ __forceinline__ int stage_at_cost(const Smem& S, int nj, int pb, uint32_t x) {
  if (nj <= 0) return 0;  // no local routes: no jobs
  const int* pre = pb ? S.cost_prefix_b : S.cost_prefix_a;
  int lo = 0, hi = nj;  // job: the last j with prefix(j) <= x
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid;
  }
  const uint32_t cs = (uint32_t)stage_cost(pb, S.job_count[lo]), U = (uint32_t)unit_cost(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}

// CTA c of G owns the stages [g0, g1) of phase pb.
__device__ __forceinline__ void cta_stage_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.cost_total_b : S.cost_total_a;
  g0 = stage_at_cost(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : stage_at_cost(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}

// This CTA's ranges, computed by one thread of the x-producer warp while the consumers gather x; the producers and the consumers
// stream the same ranges. (The Params argument is unused; it only keeps the code generated around the call identical to the
// original kernel's.)
__device__ __noinline__ void compute_stage_ranges(const Params&, Smem& S) {
  const int nj = S.num_chunk_jobs + S.num_small_jobs;
  cost_prefix_sums(S, nj);
  cta_stage_range(S, nj, 0, blockIdx.x, gridDim.x, S.stage_range[0], S.stage_range[1]);
  cta_stage_range(S, nj, 1, blockIdx.x, gridDim.x, S.stage_range[2], S.stage_range[3]);
}

// The CTA whose range holds stage s: a unit cut between CTAs keeps its fix-up slot at the CTA holding its first stage.
__device__ __forceinline__ int cta_holding_stage(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.cost_total_b : S.cost_total_a;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1));  // stage within the job
  const uint32_t cs = (uint32_t)stage_cost(pb, S.job_count[j]), U = (uint32_t)unit_cost(pb);
  // the cost position at the end of stage s
  const uint32_t xe =
      (uint32_t)(pb ? S.cost_prefix_b : S.cost_prefix_a)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
  // the largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}

// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: otherwise the CTA that holds a unit's
// first stages reaches them last, and pays the unit's read-back and epilogue exposed at the phase end. Returns where the first
// sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the order (its first stages wait for phase
// A's units in order).
__device__ __forceinline__ int phase_start_stage(int pb, int g0, int g1) {
  if (g1 <= g0) return g0;
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}

// ------------------------------------------------------------------------------------------------ producers and x gather

// Flag accessors: the flags of this launch's parity.
__device__ __forceinline__ int launch_parity(const Smem& S) {
  int v;  // volatile: a plain load of S.parity is loop-invariant and would stay live in a register across the stage loops
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_addr(&S.parity)));
  return v;
}
__device__ __forceinline__ int* x_ready_flags(const Params& p, const Smem& S) {
  return p.x_ready + launch_parity(S) * kXReadyStride;
}
__device__ __forceinline__ int* gate_up_done_flags(const Params& p, const Smem& S) {
  return p.gate_up_done + launch_parity(S) * (kMaxJobs * 16);
}

// Weight producer (lane 0 of the warp after the consumers): streams every stage of this CTA's ranges through the weight ring,
// in the order the consumers use (phase_start_stage). A slot is refilled once the consumers released it; for launches of at
// most 64 tokens stage n is issued only after stage n - 2 landed (no 3-stage burst).
__device__ void weight_producer(const Params& p, Smem& S, unsigned char* ring) {
  sync_all();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.stage_range[2 * pb], g1 = S.stage_range[2 * pb + 1], sp = phase_start_stage(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of the 256-row units per job
    const unsigned char* base = pb ? p.down_w : p.gate_up_w;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= kWeightSlots) mbar_wait(S.bars + kBarWeightEmpty + ws, wph ^ 1);
      if (n >= 2 && p.num_tokens <= 64) {
        const int pn = n - 2;
        mbar_wait(S.bars + kBarWeightFull + pn % kWeightSlots, (uint32_t)(pn / kWeightSlots) & 1u);
      }
      uint64_t* bar = S.bars + kBarWeightFull + ws;
      const unsigned char* src = base + ((size_t)(((S.job_expert[j] << ubl) + ub) * kStagesPerUnit + st)) * (size_t)kStageBytes;
      bulk_copy_weights(ring + ws * kStageBytes, src, kStageBytes, bar);
      if (++ws == kWeightSlots) { ws = 0; wph ^= 1; }
    }
  }
}

// x producer (lane 0 of the last warp): one bulk copy per stage of the job's x slice, which is contiguous in gate_up_x (phase A,
// written by every CTA's gather pass at the start) or down_x (phase B, written by the phase-A epilogues): npad rows x 512 B.
// Before that, this idle warp computes the stage ranges while the consumers gather phase A's x. The bulk copy reads through the
// async proxy rows that other threads wrote through the generic proxy, so a proxy fence is needed (PTX ISA, cp.async.bulk, "Async
// Proxy"). It is issued on both sides: by every writing thread after its stores and before the barrier that precedes the release
// (gather_x, flush_pending: the CUDA programming guide's pattern for bulk copies), and here after the acquire poll, before the copy.
__device__ void x_producer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync %0, %1;\n" ::"n"(kNamedBarRoutingReady), "n"(kConsumerThreads + 32) : "memory");  // routing is done
  if ((threadIdx.x & 31) == 0) compute_stage_ranges(p, S);
  __syncwarp();
  sync_all();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + kWeightSlots * kStageBytes;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.stage_range[2 * pb], g1 = S.stage_range[2 * pb + 1], sp = phase_start_stage(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.down_x : p.gate_up_x;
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
        npad = ((S.job_count[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.job_row[j] * kHidden;
        if (!pb) {  // every row of the job gathered
          while (ld_acquire_gpu(x_ready_flags(p, S) + j) < npad) __nanosleep(32);
          fence_proxy_async_global();
        }
      }
      // phase-B stage st reads SwiGLU columns 256 st .. +255: written by 2 phase-A units (4 warpgroups each)
      if (pb) {
        while (ld_acquire_gpu(gate_up_done_flags(p, S) + j * 16 + st) < 8) __nanosleep(32);
        fence_proxy_async_global();
      }
      uint64_t* bar = S.bars + kBarXFull + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_addr(xring + xs * kXSlotBytes)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_addr(bar))
                   : "memory");
      if (++xs == kXSlots) { xs = 0; xph ^= 1; }
    }
  }
}

// Phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows is copied
// into gate_up_x in the per-stage wgmma B layout [stage][n8][k8][8 rows][16 B], then counted into x_ready (padding rows are
// counted, not written). Within a stage K is permuted (the same permutation as the weight pieces, see run_segment): k8 group
// G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t, t = 0..3, with
// B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1).
__device__ void gather_x(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.num_chunk_jobs + S.num_small_jobs;
  const int R = S.job_row[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = mul_div_floor(R, blockIdx.x, gridDim.x, rG), q1 = mul_div_floor(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  static_assert(kConsumerThreads * 8 == kHidden, "one 16 B chunk per thread per row");
  // all of a batch's row loads first, then the stores: one row at a time is a dependent HBM round trip per row (the next
  // load cannot move above the previous store, they may alias)
  constexpr int GB = 8;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.job_row[j + 1] <= q) ++j;
        const int r = q - S.job_row[j], cnt = S.job_count[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.gate_up_x + (size_t)S.job_row[j] * kHidden) +
                 ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          const int G = tid & 31;
          const unsigned* xs32 =
              reinterpret_cast<const unsigned*>(p.x + (size_t)(S.entry[S.job_start[j] + r] >> 3) * kHidden + (tid >> 5) * 256) +
              (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
          v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  fence_proxy_async_global();  // the x producers read these rows with bulk copies (async proxy)
  sync_consumers();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.job_row[jj + 1] <= q) ++jj;
      const int e = min(q1, S.job_row[jj + 1]);
      red_release_add(x_ready_flags(p, S) + jj, e - q);
      q = e;
    }
  }
}

// ------------------------------------------------------------------------------------------------ epilogues

// Stock Marlin keeps its FP32 accumulator as A * 2^-119 (A = sum of x * e2m1 * block scale); this kernel's holds A * 2^-62
// (e2m1 * 2^-126 times the scale decoded as scale * 2^64). The epilogues reproduce Marlin's roundings: the accumulator
// (scaled by 2^-57) is rounded to BF16 and multiplied in BF16 by gsm = bf16(bf16(global scale) * 2^119). Explicit non-FTZ PTX
// for the scalings and conversions.
__device__ __forceinline__ __nv_bfloat16 bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return __ushort_as_bfloat16(r);
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ __nv_bfloat16 marlin_global_scale(float gs) {
  return bf16_rn(mul_rn(__bfloat162float(bf16_rn(gs)), 0x1p119f));
}
__device__ __forceinline__ __nv_bfloat16 marlin_round_out(float acc, __nv_bfloat16 gsm) {
  return __hmul(bf16_rn(mul_rn(acc, 0x1p-57f)), gsm);
}
// SGLang's act_and_mul SiLU as its fast-math build compiles it on sm_90: x / (1 + expf(-x)) * up
__device__ __forceinline__ float stock_silu_mul(float g, float u) {
  float t, e, d, q, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(u), "f"(q));
  return r;
}

// One 8-token tile of one 16-row block (r16) of unit rows: d4 are this thread's accumulators, d4[0..1] row g (lane >> 2) for
// tokens 2t, 2t + 1 (t = lane & 3) and d4[2..3] row g + 8. Phase A: rows g are gate and rows g + 8 up (8 gate / 8 up rows per
// block), the SwiGLU result goes straight into down_x in phase B's wgmma B layout [stage = col >> 8][n8][k8][8][8]. Phase B: rows
// are output columns n0 = r16 * 16 + g and n0 + 8 of out[route, :], each rounded as stock Marlin does (BF16 of acc * 2^-57, then
// a BF16 multiply by the global scale); local routes only.
template <bool PB>
__device__ __forceinline__ void epilogue_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.job_count[j], jst = S.job_start[j], e = S.job_expert[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    __nv_bfloat16* xb = p.down_x + (size_t)S.job_row[j] * kHidden + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {  // Marlin's BF16 gate / up, then SGLang's fast-math act_and_mul
        const __nv_bfloat16 gsm = marlin_global_scale(p.gate_up_scale[e]);
        const float g16 = __bfloat162float(marlin_round_out(d4[h], gsm)), u16 = __bfloat162float(marlin_round_out(d4[2 + h], gsm));
        st_global_bf16_evict_last(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                                  bf16_rn(stock_silu_mul(g16, u16)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const __nv_bfloat16 gsm = marlin_global_scale(p.down_scale[e]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        __nv_bfloat16* o = p.out + (size_t)S.entry[jst + tk] * kHidden;
        o[n0] = marlin_round_out(d4[h], gsm);
        o[n0 + 8] = marlin_round_out(d4[2 + h], gsm);
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ consumers

// Work left over from the previous segment, done behind the next segment's first wgmma groups so that the stores and atomics
// it waits for have long completed.
enum PendingKind : int {
  kPendNone = 0,
  kPendGateUpDone = 1,   // phase A, whole unit: publish its SwiGLU columns (gate_up_done)
  kPendShare = 2,        // a share of a unit split between CTAs. Phase A: add its stage count with acq_rel and, if that completes
                         // the unit, finish it. Phase B: add the count with a fire-and-forget release (the finisher waits)
  kPendFinisher = 3,     // phase B: the share holding stage 0 finishes the unit once the others' counts are in
  kPendExpertDone = 4    // phase B, whole unit: count it for its expert
};
struct Pending {
  int kind, u, slot, nst;  // kind, unit, fix-up slot (or flag index), stages of the share
};

// Run the deferred work of `pd`. For a split unit: the last share to arrive (phase A: the last atomic arrival; phase B: the
// designated finisher, the share holding stage 0, which runs last in time by construction and waits for the others' fire-and-
// forget counts) reads the summed partial sums back, zeroes them, and runs the epilogue.
template <bool PB>
__device__ __forceinline__ void flush_pending(const Params& p, Smem& S, Pending& pd) {
  if (pd.kind == kPendNone) return;
  const int tid = threadIdx.x, warp = uniform_warp(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  if (!PB && pd.kind == kPendGateUpDone) fence_proxy_async_global();  // the epilogue stores into down_x (phase-B x)
  sync_warpgroup(wg);
  if (pd.kind == kPendExpertDone) {
    if (wt == 0) red_release_add(p.flags + kFlagExpertDone + pd.slot, 1);
    pd.kind = kPendNone;
    return;
  }
  if (pd.kind == kPendGateUpDone) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier), pairs with the x producer's acquire: unit
    // ub wrote SwiGLU columns ub * 128 .. +127, i.e. half of phase-B stage ub / 2
    if (wt == 0) red_release_add(gate_up_done_flags(p, S) + j * 16 + (ub >> 1), 1);
    pd.kind = kPendNone;
    return;
  }
  int* fc = fixup_counters(p, PB) + pd.slot * kWarpgroups + wg;
  if constexpr (PB) {
    if (pd.kind == kPendShare) {
      if (wt == 0) red_release_add(fc, pd.nst);
      pd.kind = kPendNone;
      return;
    }
    if (wt == 0) { while (ld_acquire_gpu(fc) < kStagesPerUnit - pd.nst) __nanosleep(32); }
    sync_warpgroup(wg);
    pd.kind = kPendNone;
  } else {
    if (wt == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
      S.last_arriver[wg] = old + pd.nst == kStagesPerUnit;
    }
    sync_warpgroup(wg);
    const bool last = S.last_arriver[wg];
    pd.kind = kPendNone;
    if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = fixup_buffer(p, PB) + (size_t)(pd.slot * kWarpgroups + wg) * kFixupSlotWords + wt * 4;
  const int ntt = (S.job_count[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight before their zeroing stores and epilogues: one at a time, each load waits behind the previous
  // tile's stores (they may alias), i.e. ntt serialized L2 round trips under full HBM load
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
        epilogue_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (PB) {
    sync_warpgroup(wg);
    if (wt == 0) red_release_add(p.flags + kFlagExpertDone + launch_parity(S) * 32 + S.job_expert[j], 1);
  }
  if (!PB) {
    fence_proxy_async_global();  // the epilogue stores into down_x (phase-B x)
    sync_warpgroup(wg);
    if (wt == 0) red_release_add(gate_up_done_flags(p, S) + j * 16 + (ub >> 1), 1);
  }
}

// One segment of a CTA's range: stages [s0, s1) of unit u on NTT n-tiles. The warpgroup accumulates its 64 rows over the stages
// (A from registers, B = the stage's x slice), then either finishes the unit (epilogue) or, when the unit is split between CTAs
// (slot >= 0), adds its partial sums to the unit's fix-up slot and leaves the count / epilogue to flush_pending.
template <bool PB, int NTT>
__device__ __forceinline__ void run_segment(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq,
                                            Pending& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = uniform_warp(tid);
  const int wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // an opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_addr(ring + kWeightSlots * kStageBytes);
  float d[kMaxNTiles][4];  // first written by a scale-d = 0 wgmma (zeroing it instead makes ptxas serialize the wgmmas)
  // k16 steps per commit group. The kernel is register-bound (96 registers per thread) and ptxas serializes every wgmma when a
  // pipeline does not fit, so a group is 2 steps.
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // x descriptor of slot 0 and this warpgroup's code pointer, once per segment: a stage adds its slot's offset (the address field
  // cannot carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor. B is K-major without swizzle:
  // 8-token groups are 4096 B apart, the 8-wide k core matrices 128 B.
  const uint64_t xd0 = smem_matrix_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * kPieceBytes;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % kWeightSlots, xs = seq % kXSlots;
    mbar_wait(S.bars + kBarWeightFull + ws, (uint32_t)(seq / kWeightSlots) & 1u);
    const unsigned char* pc = pc0 + ws * kStageBytes;
    mbar_wait(S.bars + kBarXFull + xs, (uint32_t)(seq / kXSlots) & 1u);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (kXSlotBytes >> 4));
    // This lane's piece of the stage: 4 load groups of 16 B of codes ([group][warp][lane][4 words], natural mma k order) and one
    // 8-byte load of scales. K is permuted inside the stage so that k16 step j of every load group uses scale block 4 t + j of
    // this lane: the four scale pairs ([j][row g, g + 8] bytes) come from the one load and are built per step.
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scs;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive(S.bars + kBarWeightEmpty + ws);  // every code and scale of this stage is in registers: the slot is free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;  // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dequant_e2m1x8(q, r0, r1, r2, r3);
          // The e4m3 scale bytes of rows g and g + 8 become one bf16x2 (scale * 2^64 in each half) with one PRMT and one IMAD:
          // (byte << 4) puts the exponent and mantissa into the bf16 fields and + 184 << 7 rebiases the exponent; exact for
          // positive normal bytes 0x08..0x7E. The multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1).
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = mul_bf16x2_lo(r0, sgp);
          af[ci & 1][jj][1] = mul_bf16x2_hi(r1, sgp);
          af[ci & 1][jj][2] = mul_bf16x2_lo(r2, sgp);
          af[ci & 1][jj][3] = mul_bf16x2_hi(r3, sgp);
        }
        wgmma_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            Wgmma<NTT>::first(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            Wgmma<NTT>::accumulate(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                                   xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wgmma_commit();
        wgmma_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive(S.bars + kBarXEmpty + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind commit group 4 of the first stage: its own red.adds and epilogue stores
        // have drained a little longer before the count / release atomics
        if (FIRST && ci == 4 && pd.kind) flush_pending<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wgmma_wait<0>();
  if (lane == 0) mbar_arrive(S.bars + kBarXEmpty + prev);
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = fixup_buffer(p, PB) + (size_t)(slot * kWarpgroups + wg) * kFixupSlotWords + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = Pending{(PB && s0 == 0) ? kPendFinisher : kPendShare, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) epilogue_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = Pending{kPendGateUpDone, u, -1, 0};  // the release waits until the stores are done: deferred
  else pd = Pending{kPendExpertDone, u, (int)(launch_parity(S) * 32 + S.job_expert[j]), 0};
}

// A phase on one CTA: its stage range as consecutive segments (cut at unit boundaries), each on the wgmma variant of its job's
// n-tile count. (__forceinline__: when NVVM outlines this, the call makes ptxas serialize every wgmma.)
template <bool PB>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  Pending pd{kPendNone, 0, 0, 0};
#pragma unroll 1
  for (int gs = phase_start_stage(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from shared memory (no extra live state)
      const int a0 = S.stage_range[2 * PB], a1 = S.stage_range[2 * PB + 1], sp = phase_start_stage(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(kStagesPerUnit, s0 + (ge - gs));
    // a unit split between CTAs keeps its fix-up slot at the CTA holding its first stage
    const int slot = (s1 - s0 == kStagesPerUnit) ? -1 : (s0 == 0 ? (int)blockIdx.x : cta_holding_stage(S, PB, u << 4, gridDim.x));
    const int ntt = (S.job_count[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: run_segment<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: run_segment<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: run_segment<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: run_segment<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: run_segment<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: run_segment<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: run_segment<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: run_segment<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  flush_pending<PB>(p, S, pd);
}

// ------------------------------------------------------------------------------------------------ kernel

// Warps 0..15: consumers (routing, x gather, both phases). Warp 16: weight producer. Warp 17: x producer.
__global__ void __launch_bounds__(kThreads, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + kRingOffset);
  const int tid = threadIdx.x;
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes scratch, so
  // wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= kConsumerThreads) {
    if (tid < kConsumerThreads + 32) weight_producer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else x_producer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  // pull every token row of x into L2 now (one 128 B line per thread-iteration)
  for (int li = blockIdx.x * kConsumerThreads + tid; li < p.num_tokens * (kHidden * 2 / 128); li += gridDim.x * kConsumerThreads)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  if (tid == 0) {
    // full slots complete on the TMA transaction count, empty slots take one arrival per consumer warp
    for (int k = 0; k < kBarXEmpty + kXSlots; ++k)
      mbar_init(S.bars + k, k < kBarWeightEmpty ? 1 : k < kBarXFull ? kConsumerWarps : k < kBarXEmpty ? 1 : kConsumerWarps);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.sink_c = 0;  // the sink_* stores: write-only scratch (see Smem)
    S.sink_a = 0;
    S.sink_b = 0;
    S.sink_d = 0;
    S.sink_ptr = xbuf;
    // Launch parity. The launch counter wraps at 2 * grid and every CTA increments it once per launch, so the value each CTA
    // reads is (grid * launch number) mod 2 * grid plus the CTAs that got here first (< grid): >= grid exactly in odd launches.
    // This needs the same grid in every launch that shares `flags`.
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.flags + kFlagLaunchCounter), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.parity = gen;
    S.ss_ptr = (gen & 1) ? p.ss1 : p.ss0;
  }
  for (int i = tid; i < kMaxJobs; i += kConsumerThreads) S.sink_dync[i] = 0;
  route_tokens(p, S);
  __threadfence_block();
  asm volatile("bar.arrive %0, %1;\n" ::"n"(kNamedBarRoutingReady), "n"(kConsumerThreads + 32) : "memory");  // x producer: go
  {  // the other parity's counters and hand-off flags belong to the next launch (the previous launch is over): zero them
    const int o = 1 - S.parity;
    for (int i = blockIdx.x * kConsumerThreads + tid; i < 32 + kXReadyStride + kMaxJobs * 16; i += gridDim.x * kConsumerThreads) {
      if (i < 32) p.flags[kFlagExpertDone + o * 32 + i] = 0;
      else if (i < 32 + kXReadyStride) p.flags[kFlagXReady + o * kXReadyStride + (i - 32)] = 0;
      else p.flags[kFlagGateUpDone + o * (kMaxJobs * 16) + (i - 32 - kXReadyStride)] = 0;
    }
  }
  if (tid < 32) {  // padded-row base of every job in gate_up_x / down_x (warp scan)
    const int nj = S.num_chunk_jobs + S.num_small_jobs;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.job_count[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, d);
        if (tid >= d) incl += t;
      }
      if (j < nj) S.job_row[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.job_row[nj] = carry;
  }
  sync_consumers();
  // phase A's x into gate_up_x (this CTA's share of the rows), before the producers start: its x reads do not queue behind every
  // CTA's first weight stages
  gather_x(p, S);
  sync_all();
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    run_phase<false>(p, S, ring, S.stage_range[0], S.stage_range[1], seq);
    run_phase<true>(p, S, ring, S.stage_range[2], S.stage_range[3], seq);
  }
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still waits for this
  // whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

}  // namespace sglang::expert_wgmma

namespace sglang {

// Host entry: one launch of up to kMaxTokens tokens of one layer. All tensors are checked here; the kernel trusts them.
struct MuseSparkExpertWgmma {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView gate_up_w,
      const tvm::ffi::TensorView down_w,
      const tvm::ffi::TensorView gate_up_scale,
      const tvm::ffi::TensorView down_scale,
      const tvm::ffi::TensorView flags,
      const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView x_staging,
      int64_t grid) {
    using namespace host;
    namespace ew = expert_wgmma;

    auto T = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"num_routes"};
    auto W1 = SymbolicSize{"gate_up_bytes"};
    auto W2 = SymbolicSize{"down_bytes"};
    auto FL = SymbolicSize{"flag_ints"};
    auto WS = SymbolicSize{"workspace_floats"};
    auto XS = SymbolicSize{"x_staging_elems"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, ew::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({T, ew::kTopK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({R, ew::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({W1}).with_dtype<uint8_t>().with_device(device_).verify(gate_up_w);
    TensorMatcher({W2}).with_dtype<uint8_t>().with_device(device_).verify(down_w);
    TensorMatcher({ew::kMaxLocalExperts}).with_dtype<fp32_t>().with_device(device_).verify(gate_up_scale).verify(down_scale);
    TensorMatcher({FL}).with_dtype<int32_t>().with_device(device_).verify(flags);
    TensorMatcher({WS}).with_dtype<fp32_t>().with_device(device_).verify(workspace);
    TensorMatcher({XS}).with_dtype<bf16_t>().with_device(device_).verify(x_staging);

    const auto num_tokens = static_cast<int>(T.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= ew::kMaxTokens, "num_tokens must be in [1, ", ew::kMaxTokens, "]");
    RuntimeCheck(R.unwrap() == static_cast<int64_t>(num_tokens) * ew::kTopK, "out must have num_tokens * 8 rows");
    RuntimeCheck(W1.unwrap() == ew::kMaxLocalExperts * ew::gate_up_expert_bytes(), "gate_up_w has the wrong size");
    RuntimeCheck(W2.unwrap() == ew::kMaxLocalExperts * ew::down_expert_bytes(), "down_w has the wrong size");
    RuntimeCheck(FL.unwrap() >= ew::kFlagInts, "flags needs ", ew::kFlagInts, " ints");
    RuntimeCheck(
        WS.unwrap() >= static_cast<int64_t>(ew::kMaxRoutes) * ew::kHidden + static_cast<int64_t>(ew::kFixupFloats),
        "workspace is too small");
    RuntimeCheck(XS.unwrap() >= 2 * static_cast<int64_t>(ew::kXRows) * ew::kHidden, "x_staging is too small");
    RuntimeCheck(grid >= 1 && grid < ew::kFixupSlots, "grid must be in [1, ", ew::kFixupSlots, ")");
    for (const void* p : {topk_ids.data_ptr(), gate_up_w.data_ptr(), down_w.data_ptr(), workspace.data_ptr(),
                          x_staging.data_ptr()}) {
      RuntimeCheck(reinterpret_cast<uintptr_t>(p) % 16 == 0, "tensors must be 16-byte aligned");
    }
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 4 == 0, "x must be 4-byte aligned");

    auto* flag_ints = static_cast<int*>(flags.data_ptr());
    auto* staging = static_cast<bf16_t*>(x_staging.data_ptr());
    const auto params = ew::Params{
        .gate_up_scale = static_cast<const float*>(gate_up_scale.data_ptr()),
        .down_scale = static_cast<const float*>(down_scale.data_ptr()),
        .gate_up_w = static_cast<const unsigned char*>(gate_up_w.data_ptr()),
        .down_w = static_cast<const unsigned char*>(down_w.data_ptr()),
        .gate_up_x = staging,
        .down_x = staging + static_cast<size_t>(ew::kXRows) * ew::kHidden,
        .x_ready = flag_ints + ew::kFlagXReady,
        .gate_up_done = flag_ints + ew::kFlagGateUpDone,
        .flags = flag_ints,
        .zero = 0,
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .topk_ids = static_cast<const int*>(topk_ids.data_ptr()),
        .num_tokens = num_tokens,
        .expert_lo = 0,
        .num_local = ew::kMaxLocalExperts,
        .workspace = static_cast<float*>(workspace.data_ptr()),
        .ss0 = static_cast<float*>(workspace.data_ptr()),
        .ss1 = static_cast<float*>(workspace.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
    };

    // The kernel needs more than the default 48 KB of dynamic shared memory; opt in once per device.
    static bool opted_in[64] = {};
    const auto device = device_.unwrap();
    RuntimeCheck(device.device_id >= 0 && device.device_id < 64, "device index out of range");
    if (!opted_in[device.device_id]) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          ew::moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(ew::smem_bytes())));
      opted_in[device.device_id] = true;
    }
    LaunchKernel(dim3(static_cast<unsigned>(grid)), dim3(ew::kThreads), device, ew::smem_bytes())(ew::moe_fused, params);
  }
};

}  // namespace sglang
