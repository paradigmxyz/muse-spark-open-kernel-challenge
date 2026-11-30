// SPDX-License-Identifier: Apache-2.0
// 2026 Tyler Corbett

// Persistent fused NVFP4 expert kernel for decode and verify sizes (M <= 256).
//
// One launch computes, for every local route of the call, the expert output
//   out[route] = bf16(bf16(W2 . z) * gs2),  z = bf16(silu(g) * u),
//   [g | u] = bf16(bf16(W13 . x[token]) * gs1)
// with the stock-prepared Marlin NVFP4 tensors read in place. The rounding
// points are those of the stock Marlin path (FP32 accumulation, round to BF16,
// BF16 multiply by the global scale, BF16 activation).
//
// Operands are swapped against stock: weights are the MMA A operand (output
// channels along M), the routed tokens of one expert are the B operand (n = 8
// per MMA). The Marlin layout already holds, per lane, one m16k16 A fragment
// per 32-bit word.
//
// Work: a stage is 128 k (8 k-tile rows) of one 512-channel block of one
// expert chunk q (at most 32 tokens). Phase 1 blocks are 256 gate + 256 up
// channels (16 per chunk), phase 2 blocks 512 output channels (8 per chunk);
// a unit is the 32 stages of one block. Each phase's stages are split into
// equal contiguous ranges, one per CTA (stream-K). A unit cut by range
// boundaries is summed by its last arriving contributor from per-CTA partial
// slots, in contributor order. A CTA runs its trailing partial unit first.
// A weight producer warp streams weight rows and block scales into a
// shared-memory ring with bulk async copies; an activation producer warp
// gathers token rows with cp.async, and for phase 2 waits on per-(chunk, block)
// flags set by phase-1 epilogues, so weights run ahead of that wait. Sixteen
// consumer warps (two per 64-channel strip, 32 channels each) run the MMAs.
// The last CTA to finish clears the flags.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/scalar_type.hpp>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "../marlin/dequant.h"
#include "../marlin/marlin.cuh"

#include <cuda_bf16.h>
#include <cstdint>

// Timing-only diagnostics (wrong results): 11 no phase-2 output stores, 12 no phase-1 SiLU / z
// stores, 13 no cut-unit partial stores or sums, 14 all three, 15 launch and tables only,
// 17 launch only.
#ifndef OKC_DEC_EXP
#define OKC_DEC_EXP 0
#endif
// OKC_DEC_RP 1: w13 / w2 are the stage-block tensors of okc_moe_repack.py (one
// 36,864-byte bulk copy per stage, cheap decode); s13 / s2 are not read.
#ifndef OKC_DEC_RP
#define OKC_DEC_RP 0
#endif
#ifndef OKC_DEC_BAL
#define OKC_DEC_BAL 0
#endif
// OKC_DEC_FENCE 1: cut-unit hand-offs order the CTA's stores with one barrier
// and a single acq_rel atomic (or release store) by thread 0, the usual
// cumulative release / acquire pattern, instead of a GPU-scope fence in every
// consumer thread. Arithmetic unchanged.
#ifndef OKC_DEC_FENCE
#define OKC_DEC_FENCE 0
#endif
// OKC_DEC_EVF 1: stage-block weight copies carry an L2 evict-first hint. Each
// weight byte is read once per call, so it should not push out the partial
// slots and z rows that other CTAs read back through L2. Arithmetic unchanged.
#ifndef OKC_DEC_EVF
#define OKC_DEC_EVF 0
#endif
// OKC_DEC_TBL 1: warp 0 builds the chunk table and the cost prefix with shuffle
// scans (one lane per expert, then one lane per chunk) instead of a serial loop
// in thread 0. The tables are identical; arithmetic unchanged.
#ifndef OKC_DEC_TBL
#define OKC_DEC_TBL 0
#endif

namespace sglang {

namespace okc_moe_decode {

constexpr int kExperts = 32;
constexpr int kHidden = 4096;   // K of phase 1, N of phase 2
constexpr int kInter = 4096;    // gate width = up width = K of phase 2
constexpr int kConsumerWarps = 16;  // two per 64-channel strip, 32 channels each
constexpr int kThreads = (kConsumerWarps + 2) * 32;  // 576: 16 consumers, weight producer, activation producer
constexpr int kKts = 8;          // 16-row k tiles per stage
constexpr int kStageK = kKts * 16;  // 128
constexpr int kStages = 4;
constexpr int kTokMax = 32;      // tokens per expert chunk
constexpr int kMaxRoutes = 2048; // M <= 256, top 8
constexpr int kMaxQ = kExperts + kMaxRoutes / kTokMax;  // 96 chunks
constexpr int kNb1 = 16;         // phase-1 blocks per chunk (256 gate + 256 up)
constexpr int kNb2 = 8;          // phase-2 blocks per chunk
constexpr int kUnitStages = kHidden / kStageK;  // 32
constexpr int kMaxGrid = kNb2 * kUnitStages;     // 256: every phase-2 range holds a stage
constexpr int kSlotFloats = 512 * kTokMax;      // one partial slot

// Shared stage layout.
constexpr int kCodeBytes = kKts * 8 * 512;          // 8 strips x 128 words per kt
constexpr int kScaleBytes = kKts * 512;             // 512 channels per kt
constexpr int kStageWeightBytes = kCodeBytes + kScaleBytes;  // 36,864
constexpr int kActStride = kStageK + 8;             // bf16 elements per token row (pad 16 B)
constexpr int kActBytes = kTokMax * kActStride * 2;
constexpr int kStageBytes = kCodeBytes + kScaleBytes + kActBytes;
constexpr int kFullArrivals = 1 + 32;  // producer expect_tx + one cp.async arrival per lane
constexpr int kXchgBytes = 4 * 32 * (kTokMax / 8) * 16 * 2;  // up values for gate warps

// Control block (int32 offsets).
constexpr int kCtlFinished = 1;
constexpr int kCtlError = 2;
constexpr int kCtlCnt1 = 64;
constexpr int kCtlCnt2 = kCtlCnt1 + kMaxQ * kNb1;
constexpr int kCtlFlags = kCtlCnt2 + kMaxQ * kNb2;
constexpr int kCtlInts = kCtlFlags + kMaxQ * kNb1;

struct Params {
  const uint32_t* w13;      // [E][256][16384] int32 words
  const uint8_t* s13;       // [E][256][8192]
  const uint16_t* g13;      // [E] bf16 bits
  const uint32_t* w2;       // [E][256][8192]
  const uint8_t* s2;        // [E][256][4096]
  const uint16_t* g2;       // [E]
  const __nv_bfloat16* x;   // [M][4096]
  const int32_t* ids;       // [M*8] expert ids, local after subtracting id_base; others are not local
  int32_t* local_out;       // [M*8] local ids or -1, written by CTA 0 for the finalize
  int id_base;              // first global expert id of this rank (0 when ids are already local)
  __nv_bfloat16* out;       // [M*8][4096]
  __nv_bfloat16* z;         // [kMaxRoutes][4096]
  float* part;              // [2 phases][grid][2 slots][kSlotFloats]
  int32_t* ctl;             // control block, zero on first use
  int numel;                // M * 8
  int mode;                 // 0 full; diagnostics: 1 copies only, 3 compute only, 4 no epilogue,
                            // 5 epilogue without the phase-2 flag wait
};

struct Shared {
  alignas(16) uint8_t stage[kStages][kStageBytes];
  alignas(16) uint8_t xchg[kXchgBytes];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  int16_t sorted[kMaxRoutes];
  int8_t eid[kMaxRoutes];
  int16_t wcnt[kConsumerWarps][kExperts];
  int16_t wpre[kConsumerWarps][kExperts];
  int16_t cnt[kExperts];
  int16_t off[kExperts];
  int8_t q_e[kMaxQ];
  int16_t q_off[kMaxQ];
  int8_t q_cnt[kMaxQ];
  int n_q;
  int last_flag;
  int starts[2][kMaxGrid + 1];  // first stage of each CTA's range, per phase
#if OKC_DEC_BAL
  int wpre_q[kMaxQ + 1];  // cost prefix over chunks, stage cost 100 + OKC_DEC_BAL * (tiles - 1)
  int bal;                // 1 when every cost-weighted range holds at least one stage
#endif
};

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbar_arrive_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_n(uint64_t* bar, uint32_t n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(n) : "memory");
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

// Arrive on bar once all prior cp.async of this thread have landed (counted in kFullArrivals).
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void fail(int32_t* ctl, int code) {
  atomicExch(ctl + kCtlError, code);
  __threadfence_system();
  __trap();
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity, int32_t* ctl) {
  uint32_t addr = smem_u32(bar);
  long long start = clock64();
  while (true) {
    uint32_t done;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(addr), "r"(parity)
        : "memory");
    if (done) return;
    if (clock64() - start > 8000000000LL) fail(ctl, 1);
  }
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

__device__ __forceinline__ void bulk_g2s_evict_first(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}

__device__ __forceinline__ int ld_acquire(const int32_t* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release(int32_t* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ int atom_add_acq_rel(int32_t* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerWarps * 32) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// SiLU(x) * y with the instruction sequence of the stock activation kernel
// (ftz multiply, approximate base-2 exponential, ftz add, approximate divide).
__device__ __forceinline__ float silu_mul(float x, float y) {
  float t, e, d, q, r;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(x), "f"(d));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(y), "f"(q));
  return r;
}


// ---------------------------------------------------------------- stream-K ranges
// Phase stages are numbered s = unit * 32 + st, unit = q * blocks + nb.
__device__ __forceinline__ int phase_stages(int phase, int n_q) {
  return n_q * (phase == 1 ? kNb1 : kNb2) * kUnitStages;
}

__device__ __forceinline__ int stages_per_q(int phase) {
  return (phase == 1 ? kNb1 : kNb2) * kUnitStages;
}

// First stage of CTA c. Equal stage counts by default. With OKC_DEC_BAL the split
// is equal in modelled cost instead: a stage of a chunk with more 8-token tiles
// costs more, so CTAs holding wide chunks get fewer stages.
__device__ __forceinline__ int range_start_calc(const Shared& sh, int phase, int c, int grid) {
  const int total = phase_stages(phase, sh.n_q);
#if OKC_DEC_BAL
  if (sh.bal) {
    const int per = stages_per_q(phase);
    const long long target = static_cast<long long>(c) * sh.wpre_q[sh.n_q] * per / grid;
    int lo = 0, hi = sh.n_q;  // last chunk whose cost prefix is at or below target
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (static_cast<long long>(sh.wpre_q[mid]) * per <= target) lo = mid;
      else hi = mid - 1;
    }
    if (lo == sh.n_q) return total;
    const int w = sh.wpre_q[lo + 1] - sh.wpre_q[lo];
    return lo * per + static_cast<int>((target - static_cast<long long>(sh.wpre_q[lo]) * per) / w);
  }
#endif
  return static_cast<int>(static_cast<long long>(c) * total / grid);
}

// First stage of CTA c, from the table build_tables fills once per launch.
__device__ __forceinline__ int range_start(const Shared& sh, int phase, int c, int grid) {
  return sh.starts[phase - 1][c];
}

// CTA whose range holds stage s (ranges are never empty).
__device__ __forceinline__ int range_owner(const Shared& sh, int phase, int s, int grid) {
  const int* st = sh.starts[phase - 1];
  int lo = 0, hi = grid - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (st[mid] <= s) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

struct Range {
  int lo, hi, cut;  // stages [lo, hi); [cut, hi) is the trailing partial unit, run first
  __device__ __forceinline__ int count() const {
    return hi - lo;
  }
  __device__ __forceinline__ int item(int i) const {
    const int tail = hi - cut;
    return i < tail ? cut + i : lo + (i - tail);
  }
};

__device__ __forceinline__ Range cta_range(const Shared& sh, int phase, int c, int grid) {
  Range r;
  r.lo = range_start(sh, phase, c, grid);
  r.hi = range_start(sh, phase, c + 1, grid);
  r.cut = r.hi;
  if (r.hi > r.lo && (r.hi % kUnitStages) != 0 && (r.hi - 1) / kUnitStages > r.lo / kUnitStages) {
    r.cut = (r.hi - 1) / kUnitStages * kUnitStages;
  }
  return r;
}

// ---------------------------------------------------------------- routing tables
__device__ void build_tables(const Params& p, Shared& sh) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < p.numel; i += kThreads) {
    const int e = p.ids[i] - p.id_base;
    const int local = (e >= 0 && e < kExperts) ? e : -1;
    sh.eid[i] = static_cast<int8_t>(local);
    if (blockIdx.x == 0) p.local_out[i] = local;
  }
  for (int i = tid; i < kConsumerWarps * kExperts; i += kThreads) {
    (&sh.wcnt[0][0])[i] = 0;
  }
  __syncthreads();
  const int seg = ((p.numel + kConsumerWarps - 1) / kConsumerWarps + 31) / 32 * 32;
  if (warp < kConsumerWarps) {
    const int begin = warp * seg, end = min(begin + seg, p.numel);
    for (int base = begin; base < end; base += 32) {
      const int i = base + lane;
      const int e = i < end ? sh.eid[i] : -1;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(m) - 1) sh.wcnt[warp][e] += __popc(m);
      __syncwarp();
    }
  }
  __syncthreads();
  if (tid < kExperts) {
    int acc = 0;
    for (int w = 0; w < kConsumerWarps; ++w) {
      sh.wpre[w][tid] = acc;
      acc += sh.wcnt[w][tid];
    }
    sh.cnt[tid] = acc;
  }
  __syncthreads();
#if OKC_DEC_TBL
  static_assert(kExperts == 32 && kMaxQ <= 3 * 32, "one lane per expert, three chunk passes");
  if (warp == 0) {
    // lane e: expert e's route offset and first chunk index, by inclusive shuffle scans
    const int c = sh.cnt[lane];
    const int nch = (c + kTokMax - 1) / kTokMax;
    int off_i = c, q_i = nch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, off_i, d);
      const int qv = __shfl_up_sync(0xffffffffu, q_i, d);
      if (lane >= d) {
        off_i += o;
        q_i += qv;
      }
    }
    const int off = off_i - c, q0 = q_i - nch;
    sh.off[lane] = off;
    for (int k = 0; k < nch; ++k) {
      sh.q_e[q0 + k] = lane;
      sh.q_off[q0 + k] = off + k * kTokMax;
      sh.q_cnt[q0 + k] = min(kTokMax, c - k * kTokMax);
    }
    const int nq = __shfl_sync(0xffffffffu, q_i, 31);
    if (lane == 0) sh.n_q = nq;
    __syncwarp();
#if OKC_DEC_BAL
    int carry = 0;
#pragma unroll
    for (int base = 0; base < 3 * 32; base += 32) {
      const int i = base + lane;
      const int w = i < nq ? 100 + OKC_DEC_BAL * ((sh.q_cnt[i] + 7) / 8 - 1) : 0;
      int inc = w;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += o;
      }
      if (i < nq) sh.wpre_q[i] = carry + inc - w;
      carry += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) {
      sh.wpre_q[nq] = carry;
      // A range spans 1/grid of the cost; it holds a stage when that is at least the largest stage cost.
      sh.bal = static_cast<long long>(carry) * stages_per_q(2) >=
               static_cast<long long>(gridDim.x) * (100 + 3 * OKC_DEC_BAL);
    }
#endif
  }
#else
  if (tid == 0) {
    int off = 0, nq = 0;
    for (int e = 0; e < kExperts; ++e) {
      sh.off[e] = off;
      const int c = sh.cnt[e];
      for (int t = 0; t < c; t += kTokMax) {
        sh.q_e[nq] = e;
        sh.q_off[nq] = off + t;
        sh.q_cnt[nq] = min(kTokMax, c - t);
        ++nq;
      }
      off += c;
    }
    sh.n_q = nq;
#if OKC_DEC_BAL
    int wsum = 0;
    for (int i = 0; i < nq; ++i) {
      sh.wpre_q[i] = wsum;
      wsum += 100 + OKC_DEC_BAL * ((sh.q_cnt[i] + 7) / 8 - 1);
    }
    sh.wpre_q[nq] = wsum;
    // A range spans 1/grid of the cost; it holds a stage when that is at least the largest stage cost.
    sh.bal = static_cast<long long>(wsum) * stages_per_q(2) >=
             static_cast<long long>(gridDim.x) * (100 + 3 * OKC_DEC_BAL);
#endif
  }
#endif
  // per-warp running counters reuse wcnt
  for (int i = tid; i < kConsumerWarps * kExperts; i += kThreads) {
    (&sh.wcnt[0][0])[i] = 0;
  }
  __syncthreads();
  if (warp < kConsumerWarps) {
    const int begin = warp * seg, end = min(begin + seg, p.numel);
    for (int base = begin; base < end; base += 32) {
      const int i = base + lane;
      const int e = i < end ? sh.eid[i] : -1;
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        const int rank = sh.wpre[warp][e] + sh.wcnt[warp][e] + __popc(m & ((1u << lane) - 1u));
        sh.sorted[sh.off[e] + rank] = static_cast<int16_t>(i);
      }
      __syncwarp();
      if (e >= 0 && lane == __ffs(m) - 1) sh.wcnt[warp][e] += __popc(m);
      __syncwarp();
    }
  }
  for (int c = tid; c <= static_cast<int>(gridDim.x); c += kThreads) {
    sh.starts[0][c] = range_start_calc(sh, 1, c, gridDim.x);
    sh.starts[1][c] = range_start_calc(sh, 2, c, gridDim.x);
  }
  __syncthreads();
}


// ---------------------------------------------------------------- producer
struct StageRef {
  int q, nb, st;
};

__device__ __forceinline__ StageRef stage_ref(int phase, int s, int n_q) {
  int unit = s / kUnitStages;

  StageRef r;
  r.st = s % kUnitStages;
  if (phase == 1) {
    r.q = unit / kNb1;
    r.nb = unit % kNb1;
  } else {
    r.q = unit / kNb2;
    r.nb = unit % kNb2;
  }
  return r;
}

__device__ __forceinline__ void issue_weights(const Params& p, const Shared& sh, int phase, const StageRef& r,
                                              uint8_t* stg, uint64_t* bar, int lane) {
  const int e = sh.q_e[r.q];
#if OKC_DEC_RP
  if (lane == 0) {
    const size_t blk = phase == 1 ? (static_cast<size_t>(e) * kNb1 + r.nb) : (static_cast<size_t>(e) * kNb2 + r.nb);
    const uint32_t* src = (phase == 1 ? p.w13 : p.w2) + (blk * kUnitStages + r.st) * (kStageWeightBytes / 4);
#if OKC_DEC_EVF
    bulk_g2s_evict_first(stg, src, kStageWeightBytes, bar);
#else
    bulk_g2s(stg, src, kStageWeightBytes, bar);
#endif
  }
  return;
#endif
  const int kt0 = r.st * kKts;
  uint8_t* codes = stg;
  uint8_t* scales = stg + kCodeBytes;
  if (phase == 1) {
    // lane -> (kt, part): part 0 gate codes, 1 up codes, 2 gate scales, 3 up scales
    const int kt = lane >> 2, part = lane & 3, half = part & 1;
    if (part < 2) {
      const uint32_t* src = p.w13 + (static_cast<size_t>(e) * 256 + kt0 + kt) * 16384 + (half * 64 + r.nb * 4) * 128;
      bulk_g2s(codes + kt * 4096 + half * 2048, src, 2048, bar);
    } else {
      const uint8_t* src = p.s13 + (static_cast<size_t>(e) * 256 + kt0 + kt) * 8192 + half * 4096 + r.nb * 256;
      bulk_g2s(scales + kt * 512 + half * 256, src, 256, bar);
    }
  } else if (lane < 2 * kKts) {
    const int kt = lane >> 1;
    if ((lane & 1) == 0) {
      const uint32_t* src = p.w2 + (static_cast<size_t>(e) * 256 + kt0 + kt) * 8192 + r.nb * 1024;
      bulk_g2s(codes + kt * 4096, src, 4096, bar);
    } else {
      const uint8_t* src = p.s2 + (static_cast<size_t>(e) * 256 + kt0 + kt) * 4096 + r.nb * 512;
      bulk_g2s(scales + kt * 512, src, 512, bar);
    }
  }
}

// Weight producer: streams code and scale rows of every stage of this CTA's
// ranges (phase 1, then phase 2) into the ring as soon as a slot frees. It
// never waits on phase-1 results, so phase-2 weights arrive ahead of the
// activation rows.
__device__ void weight_producer(const Params& p, Shared& sh) {
  const int lane = threadIdx.x & 31;
  uint32_t it = 0;
  for (int phase = 1; phase <= 2; ++phase) {
    const Range rg = cta_range(sh, phase, blockIdx.x, gridDim.x);
    const int n = rg.count();
    for (int i = 0; i < n; ++i, ++it) {
      const int slot = it % kStages;
      if (lane == 0) mbar_wait(&sh.empty[slot], ((it / kStages) & 1) ^ 1, p.ctl);
      __syncwarp();
      if (p.mode == 3) {  // diagnostic: compute only, no copies
        if (lane == 0) mbar_arrive(&sh.full[slot]);
        continue;
      }
      const StageRef r = stage_ref(phase, rg.item(i), sh.n_q);
      if (lane == 0) mbar_arrive_tx(&sh.full[slot], kKts * (4096 + 512));
      __syncwarp();
      issue_weights(p, sh, phase, r, sh.stage[slot], &sh.full[slot], lane);
    }
  }
}

// Activation producer: gathers the chunk's token rows (128 k each) with 16-byte
// cp.async; lane l copies part l % 16 of tokens l / 16, l / 16 + 2, ... Phase-2
// rows wait for the (chunk, block) flag of the phase-1 epilogue that wrote them.
// Each lane arrives on the stage barrier once its copies land.
__device__ void act_producer(const Params& p, Shared& sh) {
  const int lane = threadIdx.x & 31;
  const int part = lane & 15, tok0 = lane >> 4;
  uint32_t it = 0;
  for (int phase = 1; phase <= 2; ++phase) {
    const Range rg = cta_range(sh, phase, blockIdx.x, gridDim.x);
    const int n = rg.count();
    int cur_q = -1, nact = 0, cur_qoff = 0;
    const __nv_bfloat16* rows[kTokMax / 2];
    for (int i = 0; i < n; ++i, ++it) {
      const int slot = it % kStages;
      const StageRef r = stage_ref(phase, rg.item(i), sh.n_q);
      if (r.q != cur_q) {
        cur_q = r.q;
        nact = sh.q_cnt[r.q];
        const int qoff = sh.q_off[r.q];
        cur_qoff = qoff;
#pragma unroll
        for (int j = 0; j < kTokMax / 2; ++j) {
          const int tok = min(tok0 + 2 * j, nact - 1);
          rows[j] = phase == 1 ? p.x + static_cast<size_t>(sh.sorted[qoff + tok] >> 3) * kHidden + part * 8
                               : p.z + static_cast<size_t>(qoff + tok) * kInter + part * 8;
        }
      }
      if (lane == 0) mbar_wait(&sh.empty[slot], ((it / kStages) & 1) ^ 1, p.ctl);
      if (phase == 2 && p.mode == 0 && lane == 0) {
        // z columns [k0, k0 + 128) come from phase-1 block k0 / 256 of this chunk.
        const int32_t* flag = p.ctl + kCtlFlags + r.q * kNb1 + (r.st * kStageK) / 256;
        const long long start = clock64();
        while (ld_acquire(flag) == 0) {
          if (clock64() - start > 8000000000LL) fail(p.ctl, 2);
        }
      }
      __syncwarp();
      uint8_t* act = sh.stage[slot] + kCodeBytes + kScaleBytes + tok0 * kActStride * 2 + part * 16;
      if (p.mode != 3) {
        const int k0 = r.st * kStageK;
#pragma unroll
        for (int j = 0; j < kTokMax / 2; ++j) {
          if (tok0 + 2 * j < nact) cp_async16(act + 2 * j * kActStride * 2, rows[j] + k0);
        }
        cp_async_arrive(&sh.full[slot]);
      } else {
        mbar_arrive(&sh.full[slot]);
      }
    }
  }
}

// ---------------------------------------------------------------- consumers
#if OKC_DEC_RP
// Bit order of okc_moe_repack.py: four bf16x2 registers of E2M1 * 2^-126 from
// one code word (see design/LAYOUT-decode.md for the derivation).
__device__ __forceinline__ void rp_decode(uint32_t w, uint32_t s, uint32_t* a) {
  constexpr uint32_t kT = 0x81C081C0u;
  const uint32_t r0 = (w << 2) & kT;
  const uint32_t r1 = (w << 6) & kT;
  const uint32_t r2 = __funnelshift_l(w, w, 12) & kT;
  const uint32_t r3 = __umulhi(w & 0x40004000u, 1u << 24) + (w & 0x81808180u);
  const nv_bfloat162 sv = *reinterpret_cast<const nv_bfloat162*>(&s);
  const nv_bfloat162 s0 = __low2bfloat162(sv);   // row g
  const nv_bfloat162 s1 = __high2bfloat162(sv);  // row g + 8
  nv_bfloat162 f[4];
  f[0] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r0), s0);
  f[1] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r1), s1);
  f[2] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r2), s0);
  f[3] = __hmul2(*reinterpret_cast<const nv_bfloat162*>(&r3), s1);
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = *reinterpret_cast<uint32_t*>(&f[i]);
}

// Scale bytes (row g, row g + 8) of k tile 2v + hb to bf16x2 E4M3 * 2^7.
__device__ __forceinline__ uint32_t rp_scale(uint32_t x, int hb) {
  constexpr uint32_t kBias = (112u << 7) | (112u << 23);
  return hb == 0 ? (x & 0x00FF00FFu) * 16u + kBias : __umulhi(x & 0xFF00FF00u, 1u << 28) + kBias;
}

__device__ __forceinline__ uint32_t i4get(const int4& v, int i) {
  return static_cast<uint32_t>(i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)));
}
#endif


__device__ __forceinline__ float* part_slot(const Params& p, int phase, int c, int slot) {
  return p.part + ((static_cast<size_t>(phase - 1) * gridDim.x + c) * 2 + slot) * kSlotFloats;
}

template <int NT>
__device__ void consume_segment(const Params& p, Shared& sh, int phase, int s_begin, int s_end, uint32_t& it) {
  using namespace device::marlin;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, tq = lane & 3;
  const int strip = warp >> 1, jh = warp & 1;  // 64-channel strip; this warp's 16-row tiles 2 jh, 2 jh + 1
  float acc[2][NT][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][t][c] = 0.f;

  const int lrow = lane & 7, lsel = lane >> 3;
  for (int s = s_begin; s < s_end; ++s, ++it) {
    const int slot = it % kStages;
    mbar_wait(&sh.full[slot], (it / kStages) & 1, p.ctl);
    if (p.mode == 0 || p.mode == 3 || p.mode == 4 || p.mode == 5) {
      const uint8_t* stg = sh.stage[slot];
      const int4* codes = reinterpret_cast<const int4*>(stg);
      const uint8_t* scales = stg + kCodeBytes;
      const __nv_bfloat16* act = reinterpret_cast<const __nv_bfloat16*>(stg + kCodeBytes + kScaleBytes);
      // All of the stage's codes and scales for this thread first, so their
      // shared-memory loads overlap each other and the math below.
#if OKC_DEC_RP
      int4 wq4[4], sq4[2];
#pragma unroll
      for (int v = 0; v < 4; ++v) wq4[v] = codes[(warp * 4 + v) * 32 + lane];
      {
        const int4* sb4 = reinterpret_cast<const int4*>(scales) + (warp * 8 + g) * 2;
        sq4[0] = sb4[0];
        sq4[1] = sb4[1];
      }
#else
      const int2* cbase = reinterpret_cast<const int2*>(codes + strip * 32 + lane) + jh;
      const uint32_t* sbase = reinterpret_cast<const uint32_t*>(scales + strip * 64 + g * 8) + jh;
      int2 wq[kKts];
      uint32_t sq[kKts];
#pragma unroll
      for (int kt = 0; kt < kKts; ++kt) {
        wq[kt] = cbase[kt * 8 * 32 * 2];
        sq[kt] = sbase[kt * 128];
      }
#endif
#pragma unroll
      for (int kt = 0; kt < kKts; ++kt) {
        uint32_t bf[NT][2];
#pragma unroll
        for (int t = 0; t + 1 < NT; t += 2) {
          uint32_t r[4];
          const int row = (t + (lsel >> 1)) * 8 + lrow;
          ldsm_x4(r, act + row * kActStride + kt * 16 + (lsel & 1) * 8);
          bf[t][0] = r[0];
          bf[t][1] = r[1];
          bf[t + 1][0] = r[2];
          bf[t + 1][1] = r[3];
        }
        if constexpr (NT % 2 == 1) {
          uint32_t r[2];
          const int row = (NT - 1) * 8 + lrow;
          ldsm_x2(r, act + row * kActStride + kt * 16 + (lsel & 1) * 8);
          bf[NT - 1][0] = r[0];
          bf[NT - 1][1] = r[1];
        }
#if OKC_DEC_RP
        const int v4 = kt >> 1, hb = kt & 1;
        const int wv[2] = {static_cast<int>(i4get(wq4[v4], hb * 2)), static_cast<int>(i4get(wq4[v4], hb * 2 + 1))};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t a[4];
          rp_decode(static_cast<uint32_t>(wv[j]), rp_scale(i4get(sq4[v4 >> 1], (v4 & 1) * 2 + j), hb), a);
#else
        nv_bfloat162 fs[2];
        dequant_fp8_scales<nv_bfloat162, host::kFE4M3fn.id()>(static_cast<int>(sq[kt]), fs);
        const int wv[2] = {wq[kt].x, wq[kt].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          nv_bfloat162 f0[2], f1[2];
          dequant<nv_bfloat162, host::kFE2M1f.id(), true>(wv[j] << 8, f0);
          dequant<nv_bfloat162, host::kFE2M1f.id(), true>(wv[j], f1);
          const nv_bfloat162 s0 = __bfloat162bfloat162(fs[j].x);
          const nv_bfloat162 s1 = __bfloat162bfloat162(fs[j].y);
          f0[0] = __hmul2(f0[0], s0);
          f0[1] = __hmul2(f0[1], s0);
          f1[0] = __hmul2(f1[0], s1);
          f1[1] = __hmul2(f1[1], s1);
          uint32_t a[4];
          a[0] = *reinterpret_cast<uint32_t*>(&f0[0]);
          a[1] = *reinterpret_cast<uint32_t*>(&f1[0]);
          a[2] = *reinterpret_cast<uint32_t*>(&f0[1]);
          a[3] = *reinterpret_cast<uint32_t*>(&f1[1]);
#endif
#if OKC_DEC_EXP == 1  // diagnostic: no dequant
          a[0] = wv[j]; a[1] = wv[j] ^ 1; a[2] = wv[j] ^ 2; a[3] = wv[j] ^ 3;
#endif
#if OKC_DEC_EXP == 2  // diagnostic: no MMA
          acc[j][0][0] += __int_as_float((a[0] ^ a[1] ^ a[2] ^ a[3] ^ bf[0][0]) & 0x3f00ffff);
#else
#pragma unroll
          for (int t = 0; t < NT; ++t) mma_bf16(acc[j][t], a, bf[t]);
#endif
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&sh.empty[slot]);
  }
  if (p.mode != 0 && p.mode != 5) return;

  const int unit = s_begin / kUnitStages;
  const StageRef ref = stage_ref(phase, s_begin, sh.n_q);
  const int q = ref.q, nb = ref.nb;
  const int cnt = sh.q_cnt[q];
  const int tid = threadIdx.x;

  // ------------------------------------------------ cut unit: fixed-order sum over contributors
  if (s_end - s_begin != kUnitStages) {
    const int grid = gridDim.x;
    const int me = blockIdx.x;
    const int unit_lo = unit * kUnitStages;
    float4* mine = reinterpret_cast<float4*>(part_slot(p, phase, me, range_start(sh, phase, me, grid) >= unit_lo ? 0 : 1));
#pragma unroll
    for (int t = 0; t < ((OKC_DEC_EXP == 13 || OKC_DEC_EXP == 14) ? 0 : NT); ++t)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        mine[(t * 2 + j) * 512 + tid] = make_float4(acc[j][t][0], acc[j][t][1], acc[j][t][2], acc[j][t][3]);
#if !OKC_DEC_FENCE
    __threadfence();
#endif
    consumer_sync();  // with OKC_DEC_FENCE: every partial store precedes thread 0's release below
    const int c_lo = range_owner(sh, phase, unit_lo, grid);
    const int c_hi = range_owner(sh, phase, unit_lo + kUnitStages - 1, grid);
    if (tid == 0) {
      int32_t* counter = p.ctl + (phase == 1 ? kCtlCnt1 + q * kNb1 : kCtlCnt2 + q * kNb2) + nb;
#if OKC_DEC_FENCE
      const int old = atom_add_acq_rel(counter, 1);
#else
      const int old = atomicAdd(counter, 1);
#endif
      const int last = old == c_hi - c_lo;
      if (last) *counter = 0;
      sh.last_flag = last;
    }
    consumer_sync();
    if (!sh.last_flag) return;
#if !OKC_DEC_FENCE
    __threadfence();
#endif
    // Sum contributors in index order; loads of a batch of contributors are
    // issued together so the L2 round trips overlap.
    constexpr int kBatch = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
    for (int c0 = c_lo; c0 <= ((OKC_DEC_EXP == 13 || OKC_DEC_EXP == 14) ? c_lo - 1 : c_hi); c0 += kBatch) {
      const float4* src[kBatch];
#pragma unroll
      for (int u = 0; u < kBatch; ++u) {
        const int c = min(c0 + u, c_hi);
        src[u] = reinterpret_cast<const float4*>(part_slot(p, phase, c, range_start(sh, phase, c, grid) >= unit_lo ? 0 : 1));
      }
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float4 v[kBatch];
#pragma unroll
          for (int u = 0; u < kBatch; ++u) v[u] = __ldcg(src[u] + (t * 2 + j) * 512 + tid);
#pragma unroll
          for (int u = 0; u < kBatch; ++u) {
            if (c0 + u > c_hi) break;
            if (c0 + u == c_lo) {
              acc[j][t][0] = v[u].x;
              acc[j][t][1] = v[u].y;
              acc[j][t][2] = v[u].z;
              acc[j][t][3] = v[u].w;
            } else {
              acc[j][t][0] += v[u].x;
              acc[j][t][1] += v[u].y;
              acc[j][t][2] += v[u].z;
              acc[j][t][3] += v[u].w;
            }
          }
        }
    }
  }

  // ------------------------------------------------ epilogue
  const int e = sh.q_e[q];
  const int qoff = sh.q_off[q];
  if (phase == 1) {
    const uint16_t gbits = p.g13[e];
    const nv_bfloat162 gs = __bfloat162bfloat162(*reinterpret_cast<const __nv_bfloat16*>(&gbits));
    nv_bfloat162* xchg = reinterpret_cast<nv_bfloat162*>(sh.xchg);
    // up warps publish their values in fragment order, gate warps consume them
    constexpr int kHalf = kConsumerWarps / 2;  // warps [kHalf, 2 kHalf) hold the up rows of warps [0, kHalf)
    if (warp >= kHalf && OKC_DEC_EXP != 12 && OKC_DEC_EXP != 14) {
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          nv_bfloat162 lo = __hmul2(__floats2bfloat162_rn(acc[j][t][0], acc[j][t][1]), gs);
          nv_bfloat162 hi = __hmul2(__floats2bfloat162_rn(acc[j][t][2], acc[j][t][3]), gs);
          xchg[(((warp - kHalf) * (kTokMax / 8 * 4) + (t * 2 + j) * 2 + 0) * 32) + lane] = lo;
          xchg[(((warp - kHalf) * (kTokMax / 8 * 4) + (t * 2 + j) * 2 + 1) * 32) + lane] = hi;
        }
    }
    consumer_sync();
    if (warp < kHalf && OKC_DEC_EXP != 12 && OKC_DEC_EXP != 14) {
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const nv_bfloat162 gv = __hmul2(__floats2bfloat162_rn(acc[j][t][2 * h], acc[j][t][2 * h + 1]), gs);
            const nv_bfloat162 uv = xchg[((warp * (kTokMax / 8 * 4) + (t * 2 + j) * 2 + h) * 32) + lane];
            const int ch = nb * 256 + strip * 64 + 16 * (2 * jh + j) + 8 * h + g;
            const int tok = t * 8 + 2 * tq;
            if (tok < cnt) {
              p.z[static_cast<size_t>(qoff + tok) * kInter + ch] =
                  __float2bfloat16_rn(silu_mul(__bfloat162float(gv.x), __bfloat162float(uv.x)));
            }
            if (tok + 1 < cnt) {
              p.z[static_cast<size_t>(qoff + tok + 1) * kInter + ch] =
                  __float2bfloat16_rn(silu_mul(__bfloat162float(gv.y), __bfloat162float(uv.y)));
            }
          }
    }
#if !OKC_DEC_FENCE
    __threadfence();
#endif
    consumer_sync();
    if (tid == 0) st_release(p.ctl + kCtlFlags + q * kNb1 + nb, 1);
  } else {
    const uint16_t gbits = p.g2[e];
    const nv_bfloat162 gs = __bfloat162bfloat162(*reinterpret_cast<const __nv_bfloat16*>(&gbits));
#pragma unroll
    for (int t = 0; t < ((OKC_DEC_EXP == 11 || OKC_DEC_EXP == 14) ? 0 : NT); ++t)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const nv_bfloat162 v = __hmul2(__floats2bfloat162_rn(acc[j][t][2 * h], acc[j][t][2 * h + 1]), gs);
          const int ch = nb * 512 + strip * 64 + 16 * (2 * jh + j) + 8 * h + g;
          const int tok = t * 8 + 2 * tq;
          if (tok < cnt) p.out[static_cast<size_t>(sh.sorted[qoff + tok]) * kHidden + ch] = v.x;
          if (tok + 1 < cnt) p.out[static_cast<size_t>(sh.sorted[qoff + tok + 1]) * kHidden + ch] = v.y;
        }
  }
}

__device__ void run_segment(const Params& p, Shared& sh, int phase, int s_begin, int s_end, uint32_t& it) {
  const int q = stage_ref(phase, s_begin, sh.n_q).q;
  switch ((sh.q_cnt[q] + 7) / 8) {
    case 1: consume_segment<1>(p, sh, phase, s_begin, s_end, it); break;
    case 2: consume_segment<2>(p, sh, phase, s_begin, s_end, it); break;
    case 3: consume_segment<3>(p, sh, phase, s_begin, s_end, it); break;
    default: consume_segment<4>(p, sh, phase, s_begin, s_end, it); break;
  }
}

__device__ void consumers(const Params& p, Shared& sh) {
  uint32_t it = 0;
  for (int phase = 1; phase <= 2; ++phase) {
    const Range rg = cta_range(sh, phase, blockIdx.x, gridDim.x);
    if (rg.cut < rg.hi) run_segment(p, sh, phase, rg.cut, rg.hi, it);
    for (int s = rg.lo; s < rg.cut;) {
      const int e = min(rg.cut, (s / kUnitStages + 1) * kUnitStages);
      run_segment(p, sh, phase, s, e, it);
      s = e;
    }
  }
}


__global__ void __launch_bounds__(kThreads, 1) okc_moe_decode_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Shared& sh = *reinterpret_cast<Shared*>(smem_raw);
  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
      mbar_init(&sh.full[s], kFullArrivals);
      mbar_init(&sh.empty[s], kConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if OKC_DEC_EXP == 17  // diagnostic: launch only
  return;
#endif
  build_tables(p, sh);  // ends with __syncthreads
#if OKC_DEC_EXP == 15  // diagnostic: launch, tables and nothing else
  return;
#endif
  if (threadIdx.x >= (kConsumerWarps + 1) * 32) {
    act_producer(p, sh);
  } else if (threadIdx.x >= kConsumerWarps * 32) {
    weight_producer(p, sh);
  } else {
    consumers(p, sh);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const int done = atomicAdd(p.ctl + kCtlFinished, 1);
    sh.last_flag = done == static_cast<int>(gridDim.x) - 1;
  }
  __syncthreads();
  if (sh.last_flag) {
    __threadfence();
    for (int i = threadIdx.x; i < kMaxQ * kNb1; i += kThreads) p.ctl[kCtlFlags + i] = 0;
    if (threadIdx.x == 0) p.ctl[kCtlFinished] = 0;
    __threadfence();
  }
}

}  // namespace okc_moe_decode

struct OkcMoeDecode {
  static int64_t control_ints() {
    return okc_moe_decode::kCtlInts;
  }
  static int64_t slot_floats() {
    return okc_moe_decode::kSlotFloats;
  }

  static void
  run(const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView s13,
      const tvm::ffi::TensorView g13,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView s2,
      const tvm::ffi::TensorView g2,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView local_out,
      int64_t id_base,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView ctl,
      int64_t grid,
      int64_t mode) {
    using namespace host;
    namespace k = okc_moe_decode;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
#if OKC_DEC_RP
    TensorMatcher({k::kExperts, k::kNb1 * k::kUnitStages, k::kStageWeightBytes / 4}).with_dtype<int32_t>().with_device(device).verify(w13);
    TensorMatcher({k::kExperts, k::kNb2 * k::kUnitStages, k::kStageWeightBytes / 4}).with_dtype<int32_t>().with_device(device).verify(w2);
#else
    TensorMatcher({k::kExperts, 256, 16384}).with_dtype<int32_t>().with_device(device).verify(w13);
    TensorMatcher({k::kExperts, 256, 8192}).with_dtype<int32_t>().with_device(device).verify(w2);
#endif
#if !OKC_DEC_RP  // the stage blocks carry their own scales; s13 / s2 are not read
    TensorMatcher({k::kExperts, 256, 8192}).with_device(device).verify(s13);
    TensorMatcher({k::kExperts, 256, 4096}).with_device(device).verify(s2);
#endif
    TensorMatcher({k::kExperts}).with_device(device).verify(g13);
    TensorMatcher({k::kExperts}).with_device(device).verify(g2);
    auto M = SymbolicSize{"M"};
    TensorMatcher({M, 4096}).with_dtype<bf16_t>().with_device(device).verify(x);
    auto R = SymbolicSize{"R"};
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(local_out);
    RuntimeCheck(id_base >= 0 && id_base < (1 << 20), "id_base out of range");
    TensorMatcher({R, 4096}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({k::kMaxRoutes, 4096}).with_dtype<bf16_t>().with_device(device).verify(z);
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(part);
    TensorMatcher({k::kCtlInts}).with_dtype<int32_t>().with_device(device).verify(ctl);
    const int64_t numel = R.unwrap();
    RuntimeCheck(numel == M.unwrap() * 8, "ids must be [M*8]");
    RuntimeCheck(numel >= 1 && numel <= k::kMaxRoutes, "decode kernel takes 1 <= M <= 256");
    RuntimeCheck(grid <= k::kMaxGrid, "grid must not exceed the smallest phase stage count");
    RuntimeCheck(grid >= 1 && part.size(0) >= grid * 4 * k::kSlotFloats, "partial workspace too small for grid");
    const auto params = k::Params{
        .w13 = static_cast<const uint32_t*>(w13.data_ptr()),
        .s13 = static_cast<const uint8_t*>(s13.data_ptr()),
        .g13 = static_cast<const uint16_t*>(g13.data_ptr()),
        .w2 = static_cast<const uint32_t*>(w2.data_ptr()),
        .s2 = static_cast<const uint8_t*>(s2.data_ptr()),
        .g2 = static_cast<const uint16_t*>(g2.data_ptr()),
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .local_out = static_cast<int32_t*>(local_out.data_ptr()),
        .id_base = static_cast<int>(id_base),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .z = static_cast<__nv_bfloat16*>(z.data_ptr()),
        .part = static_cast<float*>(part.data_ptr()),
        .ctl = static_cast<int32_t*>(ctl.data_ptr()),
        .numel = static_cast<int>(numel),
        .mode = static_cast<int>(mode),
    };
    const size_t smem = sizeof(k::Shared);
    static bool attr_set = false;
    if (!attr_set) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          k::okc_moe_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      attr_set = true;
    }
    LaunchKernel(dim3(static_cast<unsigned>(grid)), k::kThreads, device.unwrap(), smem)(
        k::okc_moe_decode_kernel, params);
  }
};

}  // namespace sglang
