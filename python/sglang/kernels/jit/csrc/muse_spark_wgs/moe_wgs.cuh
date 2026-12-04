// Adapted from AshishKumar4/open-kernel-challenge (commit 103ca7b9a016e2e518b69213a1eee51aa74c9a5a,
// kernels/decode_layer_src/src/moe.cu, its "big" WGS (warpgroup MMA) build), Copyright 2026 Ashish Kumar
// Singh, Apache License 2.0, a modified version of team keell0renz's
// https://github.com/keell0renz/muse-open-kernel-challenge, Copyright 2026 team keell0renz (Bohdan Agarkov),
// Apache License 2.0. Their NOTICE credits vjeux/okc-2026 (commit f35a41e), alygg77/okc-muse-spark-kernels
// (commit 6cae49a), chenwainuo/okc, ZhimaoL/sglang, Madhavan113/ParadigmKernelChallenge and Matsvei under the
// Apache License 2.0, and NathenFernandes/muse-bf16-proj under the MIT License (none of its code is used here).
// "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the
// Apache License 2.0." "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
// Modified for SGLang: only the warpgroup matrix multiply-accumulate (MMA) build, block scales in a buffer
// separate from the codes (the original six-bit format, or 8-bit bytes for checkpoints outside its range), the
// norm weight and epsilon passed in, cooperative launch without programmatic dependent launch, and an unpack
// kernel back to the checkpoint layout.

/**
 * \file
 * \brief Fused NVFP4 W4A16 routed experts for Muse Spark on Hopper (sm_90a).
 *
 * One persistent cooperative launch over every streaming multiprocessor computes, for up to MMAX tokens and
 * this GPU's local experts, out[t] = sum over local routes s of w[t, s] * rmsnorm(norm_w * down(silu(gate(x)) *
 * up(x))). Phase A runs gate/up and SwiGLU, phase B runs down, both as warpgroup MMAs (A = weights dequantized
 * in registers, B = token rows in shared memory) over 256-row units split across thread blocks (CTAs) by
 * modeled cost (stream-K). CTAs hand work to each other through counters in the workspace, so every CTA of the
 * grid must be resident at once: hence the cooperative launch. Weights use the layout of
 * sglang/srt/layers/moe/muse_spark_wgs/layout.py.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sglang {

namespace muse_spark_wgs {

constexpr int HD = 4096;  // expert input and output width
constexpr int ID = 4096;  // expert intermediate width
constexpr int TOPK = 8;
constexpr int MAX_LOCAL_EXPERTS = 32;
constexpr int NW = 16;            // consumer warps (4 warpgroups)
constexpr int NT = NW * 32;       // consumer threads
constexpr int NTL = NT + 64;      // + the weights producer warp and the x producer warp
constexpr int SK_T = 8;           // experts with more tokens are listed first, in FT_T-token jobs
constexpr int FT_T = 64;          // max tokens of a job (wgmma N <= 64)
constexpr int MMAX = 384;         // max tokens per launch: the workspace and shared tables are sized for it
constexpr int EMAX = MMAX * TOPK;
constexpr int JMAX = MAX_LOCAL_EXPERTS + EMAX / FT_T + 8;
constexpr float TWO62 = 4.611686018427388e18f;  // undoes the 2^-62 of (E2M1 * 2^-126) x (scale * 2^64)

// Block-scale formats, numbered as layout.py's SCALE_FORMATS. Six-bit: every E4M3 byte is 0x40 + a six-bit value,
// stored in 3/4 of the bytes. Byte: positive normal E4M3 bytes, decoded arithmetically. Table: any non-negative
// E4M3 byte, decoded through Smem::lut.
constexpr int kScaleSixBit = 0;
constexpr int kScaleByte = 1;
constexpr int kScaleTable = 2;
// Bytes of one stage's block scales (4 warpgroups x 128 threads x 8 scales) in global memory.
constexpr int stage_scale_bytes(int format) {
  return format == kScaleSixBit ? 3072 : 4096;
}

struct Params {
  const unsigned char* codes_a;   // gate/up codes [expert][unit 32][stage 16][warpgroup 4][8192 B]
  const unsigned char* scales_a;  // gate/up scales [expert][unit 32][stage 16][warpgroup 4][768 or 1024 B]
  const unsigned char* codes_b;   // down codes [expert][unit 16][stage 16][warpgroup 4][8192 B]
  const unsigned char* scales_b;  // down scales [expert][unit 16][stage 16][warpgroup 4][768 or 1024 B]
  const float* gs_a;              // [local expert] gate global scale, applied to gate and up
  const float* gs_b;              // [local expert] down global scale
  const __nv_bfloat16* norm_w;    // [HD] post-expert norm weight as the model applies it
  float norm_eps;
  uint32_t zero;                  // always 0, opaque to the compiler
  const __nv_bfloat16* x;         // [M, HD]
  const int* topk_ids;            // [M, TOPK] global expert ids
  const float* topk_w;            // [M, TOPK]
  __nv_bfloat16* out;             // [M, HD]
  int M, lo, nloc;                // tokens; local experts are ids [lo, lo + nloc)
  __nv_bfloat16* xA;              // per job and stage: x rows in wgmma B layout
  __nv_bfloat16* xB;              // per job and stage: SwiGLU output rows in wgmma B layout
  __nv_bfloat16* ybuf;            // [EMAX, HD] normed-weighted down outputs per route
  float* fix;                     // stream-K partial sums of units split between CTAs
  int* fix_cnt;                   // stages counted into each split unit
  int* mfl;                       // hand-off flags and counters, two launch parities
};

struct Smem {
  uint32_t lut[256];  // E4M3 byte -> bf16x2 (value * 2^64), lookup-table scale decode only
  uint64_t bars[12];  // weights full 0..2, weights empty 3..5, x full 6..8, x empty 9..11
  int wglast[4];      // this warpgroup completed a split unit
  int wcp[JMAX + 1];  // phase-A cost prefix per job
  int wcpB[JMAX + 1]; // phase-B cost prefix per job
  int jrow[JMAX + 1]; // first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // phase-A total cost
  uint32_t wtotB;     // phase-B total cost
  int wgr[4];         // this CTA's phase-A and phase-B stage ranges
  int cnt[64];        // routes per local expert
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];  // job: local expert, first sorted route, routes
  int njF, njS;       // jobs of experts with more / at most SK_T routes
  int gen;            // launch parity: picks this launch's flag set
  int finisher;       // this CTA finished its launch last, and the launch gave up
  int* abort;         // this launch's abort word, p.mfl + MF_LAUNCH_ABORT + gen (see abort_slot)
  signed char eid[EMAX];  // route (token * 8 + slot) -> local expert, -1 if not local
  short ent[EMAX];        // routes sorted by expert
  short pos[EMAX];        // route -> sorted position, -1 if not local
};

extern __shared__ __align__(128) unsigned char smem_raw[];

__device__ __forceinline__ int warp_index() {
  // A shuffle makes the warp index provably uniform, so role branches stay convergent.
  return __shfl_sync(0xffffffffu, static_cast<int>(threadIdx.x) >> 5, 0);
}
// Barrier 1 spans the consumer threads only; barrier 2 the whole CTA; 3..6 one warpgroup each; 7 the x producer
// and the consumers.
__device__ __forceinline__ void cta_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory"); }
__device__ __forceinline__ void ws_join() { asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
// L2 policy (CUTLASS CacheHintSm90): weights stream through once, evict first. A hint only.
constexpr uint64_t kL2EvictFirst = 0x12F0000000000000ull;
constexpr uint64_t kL2EvictLast = 0x14F0000000000000ull;
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
               "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(kL2EvictLast)
               : "memory");
}
__device__ __forceinline__ float silu_mul(float gate, float up) {
  return __fdividef(gate, 1.f + __expf(-gate)) * up;
}

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p)
    --q;
  else if (((q + 1) * G) <= p)
    ++q;
  return q;
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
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

// One stored 32-bit word (8 E2M1 codes) -> the 4 bf16x2 A-fragment registers, values E2M1 * 2^-126: 7 ALU + 2
// IMAD.SHL per 8 weights. The bit layout is layout.py's _CODE_BIT_IMAGES.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t R = __funnelshift_r(q, q, 6);
  r0 = q & M;
  r1 = (q ^ (R * 4u)) & M;
  r2 = (R ^ (q * 16u)) & M;
  r3 = (R ^ (q * 64u)) & M;
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_relaxed(uint64_t* bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(done)
      : "r"(smem_u32(bar)), "r"(parity)
      : "memory");
  return done != 0;
}

// ---------------------------------------------------------------- hang protection
// Every wait on another thread or CTA is bounded (the prefill kernel's item hand-off by its producer instead, see
// wait_item there): a wait still pending after kWaitBudgetNs sets the launch's abort word, and a waiter that finds
// the word set gives up too, so a hand-off bug ends the launch with garbage output instead of hanging the GPU. Each
// launch has its own word (zeroed by the next launch here, by the plan kernel in the prefill kernel), so a give-up
// never carries over to later launches; a sticky copy for the host's checks records that one happened. Waiters look at the word and the clock only every kWaitCheckEvery
// polls, so a wait that succeeds sooner runs as it did without the bound. The word's address sits in shared memory at
// abort_slot and is loaded only then, so it takes no register in the hot loops.
constexpr uint32_t kWaitBudgetNs = 1500000000u;  // arbitrary: correct waits take microseconds, a launch < 10 ms
constexpr uint32_t kWaitCheckEvery = 64;          // arbitrary
constexpr uint32_t kDrainBudgetNs = 10000000u;    // arbitrary: a bulk copy lands within microseconds
static_assert(kWaitBudgetNs <= 0x7FFFFFFFu, "timer differences are signed 32-bit");
static_assert((kWaitCheckEvery & (kWaitCheckEvery - 1)) == 0, "mbar_wait masks the poll count");

__device__ __forceinline__ uint32_t global_timer_ns() {  // low 32 bits: differences are exact up to 4.29 s
  uint32_t t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;\n" : "=r"(t));
  return t;
}
__device__ __forceinline__ int* abort_word(uint32_t abort_slot) {
  uint64_t word;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(word) : "r"(abort_slot));
  return reinterpret_cast<int*>(word);
}
// Whether the launch has given up (the abort word is set).
__device__ __forceinline__ bool aborted(uint32_t abort_slot) {
  int set;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(set) : "l"(abort_word(abort_slot)));
  return set != 0;
}
// True once the launch gives up: the abort word is set, or this wait (started at t0) ran out, and then sets it.
__device__ __forceinline__ bool give_up(uint32_t abort_slot, uint32_t t0) {
  if (aborted(abort_slot)) return true;
  if ((int32_t)(global_timer_ns() - t0) <= (int32_t)kWaitBudgetNs) return false;
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(abort_word(abort_slot)), "r"(1));
  return true;
}
// A bounded wait after its first failed poll: true once poll() succeeds, false once the launch gives up. Its one
// register of state is the start time plus the polls so far: a poll takes several nanoseconds, so the budget
// stretches by a fraction of itself, and the signed difference never fires early.
template <typename Poll>
__device__ __forceinline__ bool wait_slow(uint32_t abort_slot, Poll poll) {
#pragma unroll 1
  for (uint32_t t0_plus_polls = global_timer_ns();; ++t0_plus_polls) {
    if (poll()) return true;
    if (t0_plus_polls % kWaitCheckEvery == 0 && give_up(abort_slot, t0_plus_polls)) return false;
  }
}
// Waits for the mbarrier phase of this parity; false if the launch gave up first (the phase may still be pending).
// wait_slow written out in PTX: one asm statement, like the unbounded wait it replaces, leaves the compiler nothing
// to restructure around the consumers' MMA loops (the C++ loop made the prefill kernel spill there).
__device__ __forceinline__ bool mbar_wait(uint64_t* bar, uint32_t parity, uint32_t abort_slot) {
  uint32_t done;
  asm volatile(
      "{\n"
      " .reg .pred p;\n"
      " .reg .b32 n, t;\n"
      " .reg .b64 w;\n"
      " mov.u32 %0, 1;\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      " @p bra DONE_%=;\n"
      " mov.u32 n, %%globaltimer_lo;\n"  // start time plus polls, as in wait_slow
      "POLL_%=:\n"
      " mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      " @p bra DONE_%=;\n"
      " add.u32 n, n, 1;\n"
      " and.b32 t, n, %4;\n"
      " setp.ne.u32 p, t, 0;\n"
      " @p bra POLL_%=;\n"
      " ld.volatile.shared.u64 w, [%3];\n"
      " ld.relaxed.gpu.global.b32 t, [w];\n"
      " setp.ne.u32 p, t, 0;\n"
      " @p bra GAVE_UP_%=;\n"
      " mov.u32 t, %%globaltimer_lo;\n"
      " sub.u32 t, t, n;\n"
      " setp.le.s32 p, t, %5;\n"
      " @p bra POLL_%=;\n"
      " st.relaxed.gpu.global.b32 [w], 1;\n"
      "GAVE_UP_%=:\n"
      " mov.u32 %0, 0;\n"
      "DONE_%=:\n"
      "}\n"
      : "=r"(done)
      : "r"(smem_u32(bar)), "r"(parity), "r"(abort_slot), "n"(kWaitCheckEvery - 1), "n"(kWaitBudgetNs)
      : "memory");
  return done != 0;
}
// Waits until *flag >= target (acquire), sleeping kSleepNs between polls; false if the launch gave up first.
template <int kSleepNs>
__device__ __forceinline__ bool wait_at_least(const int* flag, int target, uint32_t abort_slot) {
  return ld_acquire(flag) >= target || wait_slow(abort_slot, [&] {
           if (kSleepNs > 0) __nanosleep(kSleepNs);
           return ld_acquire(flag) >= target;
         });
}
// Waits for the mbarrier phase of this parity for at most budget_ns, whatever the abort word says: for the clean-up
// after giving up. False if the phase is still pending.
__device__ __forceinline__ bool mbar_wait_for(uint64_t* bar, uint32_t parity, uint32_t budget_ns) {
  const uint32_t t0 = global_timer_ns();
  while (!mbar_try_wait(bar, parity)) {
    if (global_timer_ns() - t0 >= budget_ns) return false;
  }
  return true;
}
// Before a producer thread exits: the last bulk copy it issued into each slot of its ring (next slot pos, phase
// parity phase; a copy completes on full[slot]) has landed, so none outlives the CTA when an aborted launch skipped the
// consumers' waits. A slot never filled passes at once (parity 1 of a fresh barrier). Bounded by kDrainBudgetNs in case
// a barrier never completes (a byte-count bug): the copies have landed by then.
template <int kSlots>
__device__ __forceinline__ void drain_copies(uint64_t* full, int pos, uint32_t phase) {
#pragma unroll 1
  for (int s = 0; s < kSlots; ++s) {
    mbar_wait_for(full + s, s < pos ? phase : phase ^ 1, kDrainBudgetNs);
  }
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void bulk_load_evict_first(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
          "r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(kL2EvictFirst)
      : "memory");
}

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = warp_index();
  const int E = p.M * TOPK;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH;
  const int i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {  // 16 B loads (the launcher checks the alignment): one or two per thread, all issued before the stores
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldcg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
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
  cta_sync();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == (__ffs(peers) - 1)) S.wc[warp][e] += __popc(peers);
  }
  cta_sync();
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
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    // jobs: experts with more than SK_T routes (in FT_T-route chunks) first, then the others; expert order within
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
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31);
    const int nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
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
  cta_sync();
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
    if (e >= 0 && lane == (__ffs(peers) - 1)) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  cta_sync();
}

// ---------------------------------------------------------------- warpgroup MMA (RS: A from registers)
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
constexpr int WGS_NT = FT_T / 8;  // max n-tiles of a job
// m64nNk16 bf16 -> f32 with N = 8 * NTT; mma0 overwrites d (scale-d = 0), mma accumulates.
template <int NTT>
struct WGSMMA;
template <>
struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "%12, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "%12, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
          "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
          "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, "
        "1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
          "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, "
        "1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
          "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, "
        "%34, %35}, %36, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
          "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]),
          "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, "
        "%34, %35}, %36, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
          "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};

// ---------------------------------------------------------------- WGS: warpgroup MMA for every job (stream-K)
// Unit = (job, 256-row block): phase A has 32 per job, phase B 16, each 16 stages of 256 K. A stage is 32 KB of codes
// and 4 KB of scales: for each warpgroup q its 64 rows, 8 KB of codes [grp][warp][lane][4 words] and 1 KB of
// scales [warp][lane][j][h] (six-bit: 768 B, see wgs_seg). The stage's x slice (the job's token rows, rounded up
// to 8, x 256 K as wgmma B core matrices [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates
// its 64 rows over K with wgmma m64nNk16 (N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 of a 16-row
// block are gate / up). Work is split by cost-weighted stage ranges: a unit cut between two CTAs adds its partial
// sums into a global buffer and one contributor runs the epilogue.
constexpr int STAGE_CODES = 32768;
constexpr int STAGE_SCALES = 4096;                       // the largest format's; a six-bit stage uses 3 KB of it
constexpr int STAGE_BYTES = STAGE_CODES + STAGE_SCALES;  // one weight ring slot
constexpr int WGS_NS = 3;                  // weight ring slots (freed as soon as the codes are in registers)
constexpr int WGS_NX = 3;                  // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_XS = WGS_NT * 4096;      // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0;
constexpr int BW_E = BW_F + WGS_NS;
constexpr int BX_F = BW_E + WGS_NS;
constexpr int BX_E = BX_F + WGS_NX;
static_assert(BX_E + WGS_NX <= 12, "Smem::bars");
constexpr int WGS_SLOTS = 160;             // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;     // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr int WGS_XROWS = EMAX + 8 * JMAX; // padded rows of all jobs, upper bound
// Flag region (ints): per-expert phase-B completion counts, the launch counter, rows gathered per job, phase-A
// epilogues done per (job, phase-B stage); each set twice, one per launch parity.
constexpr int MF_CE = 0;
constexpr int MF_EXIT = 64;
constexpr int MF_XR = 128;
constexpr int MF_XRS = 96;
constexpr int MF_DA = 384;
// Hang protection: MF_ABORT is the sticky word (some launch gave up; cleared by the host only), MF_LAUNCH_ABORT + gen
// each launch's own abort word (zeroed by the next launch), MF_DONE counts the CTAs that finished the launch.
constexpr int MF_ABORT = 4064;
constexpr int MF_LAUNCH_ABORT = MF_ABORT + 1;
constexpr int MF_DONE = MF_LAUNCH_ABORT + 2;
constexpr int MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_XR + 2 * MF_XRS <= MF_DA && MF_DA + 2 * JMAX * 16 <= MF_ABORT && MF_DONE < MF_INTS,
              "flag region");
// The stream-K counters and partial sums, adjacent in the workspace (see kFixCntBytes, kFixBytes).
constexpr size_t kStreamKBytes = (size_t)2 * WGS_SLOTS * 4 * (1 + WGS_FIXW) * sizeof(int);

__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.fix + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) { return p.fix_cnt + pb * WGS_SLOTS * 4; }
// (volatile shared load: a plain S.gen load is loop-invariant and would stay live in a register across the stage loops)
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
// Shared-memory address of the abort word's address (hang protection), a constant.
__device__ __forceinline__ uint32_t abort_slot(const Smem& S) { return smem_u32(&S.abort); }
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.mfl + MF_XR + mf_gen(S) * MF_XRS; }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) {
  return p.mfl + MF_DA + mf_gen(S) * (JMAX * 16);
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit by AshishKumar4 on per-CTA
// phase times at 96..256 tokens)
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
// a unit's fixed cost (its epilogue), in the same units, before its stage 0
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? 140 : 160; }

// ---------------------------------------------------------------- stage ranges (stream-K)
// stage at cost position x (phase pb): the stage whose cost interval holds x. All 32-bit (tot * c < 2^32: <= 136
// jobs x 512 stages x 255 x 132), so no 64-bit divide subroutine runs from a cold instruction cache.
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if ((uint32_t)pre[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  const uint32_t U = (uint32_t)wgs_unitc(pb);
  const uint32_t cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo];
  const uint32_t un = (uint32_t)muldiv_g((int)r, 1, (int)cu, __fdividef(1.f, (float)cu));
  const uint32_t rem = r - un * cu;
  const uint32_t st =
      rem < U ? 0u : min(15u, (uint32_t)muldiv_g((int)(rem - U), 1, (int)cs, __fdividef(1.f, (float)cs)));
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
// this CTA's stage ranges, warp-parallel on the 32 lanes of the x-producer warp: the job-cost prefix as a shuffle scan
// over 32-job chunks, then the four stage_at searches on lanes 0..3 (lane = 2 pb + k)
__device__ __noinline__ void wgs_ranges(Smem& S) {
  const int lane = threadIdx.x & 31;
  const int nj = S.njF + S.njS;
  const int G = gridDim.x;
  const int c = blockIdx.x;
  uint32_t carryA = 0, carryB = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    uint32_t ia = 0, ib = 0;
    if (j < nj) {
      ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + 160) << 5;
      ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + 140) << 4;
    }
    uint32_t sa = ia, sb = ib;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d);
      const uint32_t vb = __shfl_up_sync(0xffffffffu, sb, d);
      if (lane >= d) {
        sa += va;
        sb += vb;
      }
    }
    if (j < nj) {
      S.wcp[j] = (int)(carryA + sa - ia);
      S.wcpB[j] = (int)(carryB + sb - ib);
    }
    carryA += __shfl_sync(0xffffffffu, sa, 31);
    carryB += __shfl_sync(0xffffffffu, sb, 31);
  }
  if (lane == 0) {
    S.wcp[nj] = (int)carryA;
    S.wcpB[nj] = (int)carryB;
    S.wtot = carryA;
    S.wtotB = carryB;
  }
  __syncwarp();
  const int l4 = lane & 3;
  const int pbl = l4 >> 1, kk = l4 & 1;
  const uint32_t tot = pbl ? carryB : carryA;
  int res;
  if (kk == 1 && c == (G - 1))
    res = nj << (9 - pbl);
  else
    res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
  if (lane < 4) S.wgr[lane] = res;
  __syncwarp();
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]),
                 U = (uint32_t)wgs_unitc(pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
  // largest c with floor(tot * c / G) < xe
  return min(G - 1, (int)((xe * (uint32_t)G - 1u) / tot));
}

// ---------------------------------------------------------------- producers
// The weights warp streams every stage's codes and scales through the weight ring (bulk copies, lane 0); the x warp
// copies every stage's x slice into the x ring and, in phase B, first waits for the phase-A units that wrote it. So
// the weights run ahead by the whole ring even while x waits.
template <int kScaleFormat>
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  constexpr int kStageScales = stage_scale_bytes(kScaleFormat);
  ws_join();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  const uint32_t abort_at = abort_slot(S);
  int ws = 0, n = 0;
  uint32_t wph = 0;
  auto issue_stages = [&] {  // returns early, issuing nothing more, once the launch gives up
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.wgr[2 * pb];
      const int g1 = S.wgr[2 * pb + 1];
      const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
      const unsigned char* codes = pb ? p.codes_b : p.codes_a;
      const unsigned char* scales = pb ? p.scales_b : p.scales_a;
#pragma unroll 1
      for (int gs = g0; gs < g1; ++gs, ++n) {
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS && !mbar_wait(S.bars + BW_E + ws, wph ^ 1, abort_at)) return;
        // at <= 64 tokens stage n is issued only once stage n - 2 has landed (no 3-stage burst; measured upstream)
        if (n >= 2 && p.M <= 64) {
          const int pn = n - 2;
          if (!mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, abort_at)) return;
        }
        uint64_t* bar = S.bars + BW_F + ws;
        const size_t stage = ((size_t)((S.jE[j] << ubl) + ub)) * 16 + st;
        unsigned char* slot = ring + ws * STAGE_BYTES;
        mbar_expect_tx(bar, STAGE_CODES + kStageScales);
        bulk_load_evict_first(slot, codes + stage * STAGE_CODES, STAGE_CODES, bar);
        bulk_load_evict_first(slot + STAGE_CODES, scales + stage * kStageScales, kStageScales, bar);
        if (++ws == WGS_NS) {
          ws = 0;
          wph ^= 1;
        }
      }
    }
  };
  issue_stages();
  drain_copies<WGS_NS>(S.bars + BW_F, ws, wph);
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges(S);  // all 32 lanes
  __syncwarp();
  ws_join();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * STAGE_BYTES;
  int* const xr_flags = mf_xr(p, S);
  int* const da_flags = mf_da(p, S);
  const uint32_t abort_at = abort_slot(S);
  int xs = 0, n = 0;
  uint32_t xph = 0;
  auto issue_stages = [&] {  // returns early, issuing nothing more, once the launch gives up
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.wgr[2 * pb];
      const int g1 = S.wgr[2 * pb + 1];
      const int ubl = pb ? 4 : 5;
      const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
      int curj = -1, npad = 8;
      const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
      for (int gs = g0; gs < g1; ++gs, ++n) {
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl;
        if (n >= WGS_NX && !mbar_wait(S.bars + BX_E + xs, xph ^ 1, abort_at)) return;
        if (j != curj) {
          curj = j;
          npad = ((S.jC[j] + 7) >> 3) << 3;
          jb = xsrc + (size_t)S.jrow[j] * HD;
          if (!pb && !wait_at_least<32>(xr_flags + j, npad, abort_at)) return;  // every row gathered
        }
        // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
        if (pb && !wait_at_least<32>(da_flags + j * 16 + st, 8, abort_at)) return;
        uint64_t* bar = S.bars + BX_F + xs;
        const uint32_t bytes = (uint32_t)npad * 512u;
        mbar_expect_tx(bar, bytes);
        bulk_load(xring + xs * WGS_XS, jb + (size_t)st * npad * 256, bytes, bar);
        if (++xs == WGS_NX) {
          xs = 0;
          xph ^= 1;
        }
      }
    }
  };
  issue_stages();
  drain_copies<WGS_NX>(S.bars + BX_F, xs, xph);
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x;
  const int nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG);
  const int q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  for (int qb = q0; qb < q1; qb += 8) {
    uint4 v[8];
    uint4* d[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j];
        const int cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
                 ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          // k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
          // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1): the K permutation of layout.py's _stage_kperm
          const int G = tid & 31;
          const unsigned* xs32 =
              reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256) +
              (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
          v[k] = make_uint4(__ldcg(xs32), __ldcg(xs32 + 32), __ldcg(xs32 + 64), __ldcg(xs32 + 96));
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (d[k]) *d[k] = v[k];
  }
  cta_sync();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      red_release_add(mf_xr(p, S) + jj, e - q);
      q = e;
    }
  }
}

// ---------------------------------------------------------------- epilogues and deferred hand-offs
// Work left from the previous segment, done after the next segment's first wgmma groups (so the stores and atomics it
// waits for have long completed): kind 1 = release phase-A completion of job j, kind 2 / 3 = count a split unit's
// share (3: the designated finisher, which then reads the summed partials back and runs the epilogue), kind 4 =
// count a finished phase-B unit for its expert.
struct WgsPend {
  int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j];
  const int jst = S.jS[j];
  const int e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout); column col is phase B's permuted K position
    const int col = r16 * 8 + g;
    const int ntt = (cnt + 7) >> 3;
    const float gsc = p.gs_a[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float v = silu_mul(d4[h] * gsc, d4[2 + h] * gsc);
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
      }
    }
  } else {
    // y rows only: the final pass forms each route's sum of squares from these rows
    const int n0 = r16 * 16 + g;
    const int tok0 = nt * 8 + 2 * t;
    const float gsc = p.gs_b[e] * TWO62;
    const float w0 = __bfloat162float(__ldg(p.norm_w + n0)) * gsc;
    const float w1 = __bfloat162float(__ldg(p.norm_w + n0 + 8)) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_bf16(p.ybuf + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));
        st_keep_bf16(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x;
  const int warp = warp_index();
  const int wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 4) {
    if (wt == 0) red_release_add(p.mfl + MF_CE + pd.slot, 1);
    pd.kind = 0;
    return;
  }
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the x producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) red_release_add(mf_da(p, S) + j * 16 + (ub >> 1), 1);
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  if constexpr (PB) {
    // designated finisher (kind 3): the share holding stage 0, run last in time at its CTA's end. The others just
    // count with a fire-and-forget release; the finisher waits for their counts
    if (pd.kind == 2) {
      if (wt == 0) red_release_add(fc, pd.nst);
      pd.kind = 0;
      return;
    }
    if (wt == 0) {
      wait_at_least<32>(fc, 16 - pd.nst, abort_slot(S));  // gave up: garbage output, same barriers
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    pd.kind = 0;
  } else {
    if (wt == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
      S.wglast[wg] = old + pd.nst == 16;
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    const bool last = S.wglast[wg];
    pd.kind = 0;
    if (!last) return;
  }
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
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
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (wt == 0) {
    if (PB)
      red_release_add(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j], 1);
    else
      red_release_add(mf_da(p, S) + j * 16 + (ub >> 1), 1);
  }
}

// ---------------------------------------------------------------- the consumers' stage loop
// One segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split).
template <bool PB, int NTT, int kScaleFormat>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = warp_index();
  const int wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  // opaque 16 (4 for six-bit bytes, already shifted left by 2): the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t k16c = (kScaleFormat == kScaleSixBit ? 4u : 16u) + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * STAGE_BYTES);
  const uint32_t abort_at = abort_slot(S);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  uint32_t af[2][2][4];
  // x slot the last committed group may still read; -1 also when its wait gave up, so the slot is never released and
  // the producer, finding it busy, gives up too instead of refilling a slot with a copy maybe still in flight
  int prev = -1;
  // slot-0 descriptor and pointers, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * (STAGE_CODES / 4);
  const unsigned char* ps0 = ring + STAGE_CODES + wg * (stage_scale_bytes(kScaleFormat) / 4);
  const int wt_scale = wp * 32 + lane;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS;
    const int xs = seq % WGS_NX;
    // a wait that gave up falls through: garbage values, same addresses and barriers (bounded, deadlock-free)
    const bool w_ok = mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, abort_at);
    const unsigned char* pc = pc0 + ws * STAGE_BYTES;
    const bool x_ok = mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, abort_at);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes one 4-step load group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // the K permutation makes step j of every load group scale block 4 t + j for this lane: the thread's 8 [j][h]
    // scale bytes give the 4 (row g, row g + 8) scale pairs as bf16x2 (value * 2^64), built once per stage
    uint32_t sgs[4];
    const unsigned char* ps = ps0 + ws * STAGE_BYTES;
    if constexpr (kScaleFormat == kScaleSixBit) {
      // 768 B per warpgroup: plane W (uint32 per thread) | plane H (uint16 per thread); byte n of a plane is
      // (v_n << 2) | two bits of v_6 or v_7, v = scale byte - 0x40 (layout.py's _to_six_bit)
      const uint32_t W = *reinterpret_cast<const uint32_t*>(ps + wt_scale * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(ps + 512 + wt_scale * 2));
      const uint32_t X = W & 0xFCFCFCFCu;
      const uint32_t Hm = H & 0xFCFCu;
      // the multiplies gather the 2-bit pieces of v_6 (W bytes 0..2) and v_7 (W byte 3, H bytes 0..1) as
      // (v << 2) into byte 3 of p6 and p7
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      // (v << 4) + 192 << 7 is the bf16 of (0x40 + v as E4M3) * 2^64
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
    } else {
      const uint2 sc = *reinterpret_cast<const uint2*>(ps + wt_scale * 8);
      if constexpr (kScaleFormat == kScaleTable) {
        sgs[0] = __byte_perm(S.lut[sc.x & 0xFFu], S.lut[(sc.x >> 8) & 0xFFu], 0x5410u);
        sgs[1] = __byte_perm(S.lut[(sc.x >> 16) & 0xFFu], S.lut[sc.x >> 24], 0x5410u);
        sgs[2] = __byte_perm(S.lut[sc.y & 0xFFu], S.lut[(sc.y >> 8) & 0xFFu], 0x5410u);
        sgs[3] = __byte_perm(S.lut[(sc.y >> 16) & 0xFFu], S.lut[sc.y >> 24], 0x5410u);
      } else {
        // (byte << 4) puts a positive normal E4M3's exponent and mantissa in the bf16 fields; + 184 << 7 rebiases
        sgs[0] = __byte_perm(sc.x, 0u, 0x4140u) * k16c + 0x5C005C00u;
        sgs[1] = __byte_perm(sc.x, 0u, 0x4342u) * k16c + 0x5C005C00u;
        sgs[2] = __byte_perm(sc.y, 0u, 0x4140u) * k16c + 0x5C005C00u;
        sgs[3] = __byte_perm(sc.y, 0u, 0x4342u) * k16c + 0x5C005C00u;
      }
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0 && w_ok) {
        mbar_arrive(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ci = lg * 2 + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int js = h * 2 + jj;  // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = sgs[js];
          af[ci & 1][jj][0] = bmul2l(r0, sgp);
          af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp);
          af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * 2 + jj) * 16));
        }
        wg_commit();
        if (!FIRST || ci != 0) wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive_relaxed(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group 4 of the first stage (lets this warpgroup's own
        // reductions and epilogue stores drain a little longer before the count / release atomics)
        if (FIRST && ci == 4 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = x_ok ? xs : -1;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0 && prev >= 0) mbar_arrive_relaxed(S.bars + BX_E + prev);

  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]),
                   "f"(d[nt][1]), "f"(d[nt][2]), "f"(d[nt][3])
                   : "memory");
    // kind 3: this share finishes the unit (phase B only: the share holding stage 0)
    pd = WgsPend{(PB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  // the release waits until the epilogue stores are done: deferred
  if (!PB)
    pd = WgsPend{1, u, -1, 0};
  else
    pd = WgsPend{4, u, mf_gen(S) * 32 + S.jE[j], 0};
}
template <bool PB, int kScaleFormat>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = g0; gs < g1;) {
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (g1 - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1:
        wgs_seg<PB, 1, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 2:
        wgs_seg<PB, 2, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 3:
        wgs_seg<PB, 3, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 4:
        wgs_seg<PB, 4, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 5:
        wgs_seg<PB, 5, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 6:
        wgs_seg<PB, 6, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 7:
        wgs_seg<PB, 7, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      default:
        wgs_seg<PB, 8, kScaleFormat>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}

// ---------------------------------------------------------------- final pass: norm and top-k weighted sum
// out[t] = sum_s w[t, s] * rsqrt(mean(y_s^2) + eps) * y_s; one token per CTA iteration, 8 columns per thread. A
// token's local experts are complete when every unit of their jobs was counted by all 4 warpgroups.
__device__ __forceinline__ void final_pass(const Params& p, Smem& S, float* red) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = warp_index();
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    if (tid < TOPK) {
      if (S.pos[tk * TOPK + tid] >= 0) {
        const int e = S.eid[tk * TOPK + tid];
        const int target = 64 * ((S.cnt[e] + FT_T - 1) / FT_T);
        wait_at_least<0>(p.mfl + MF_CE + S.gen * 32 + e, target, abort_slot(S));  // gave up: garbage output
      }
    }
    cta_sync();
    int qv[TOPK];
#pragma unroll
    for (int sl = 0; sl < TOPK; ++sl) qv[sl] = S.pos[tk * TOPK + sl];
    float ps[TOPK];
#pragma unroll
    for (int sl = 0; sl < TOPK; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0) {
        const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(p.ybuf + (size_t)qv[sl] * HD) + tid);
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yr);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(y2[i]);
          ps[sl] += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int sl = 0; sl < TOPK; ++sl)
      if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
      }
    if (lane == 0) {
#pragma unroll
      for (int sl = 0; sl < TOPK; ++sl) red[warp * TOPK + sl] = ps[sl];
    }
    cta_sync();
    if (tid < TOPK) {
      float tsum = 0.f;
      for (int w = 0; w < NW; ++w) tsum += red[w * TOPK + tid];
      red[NW * TOPK + tid] = tsum;
    }
    cta_sync();
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int sl = 0; sl < TOPK; ++sl)
      if (qv[sl] >= 0) {
        const float r = __ldcg(p.topk_w + tk * TOPK + sl) * rsqrtf(red[NW * TOPK + sl] * (1.f / HD) + p.norm_eps);
        const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(p.ybuf + (size_t)qv[sl] * HD) + tid);
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yr);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(y2[i]);
          acc[2 * i] += r * f.x;
          acc[2 * i + 1] += r * f.y;
        }
      }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
    if (tk + (int)gridDim.x < p.M) cta_sync();  // red is reused by the next token
  }
}

// Hang protection, after the final pass. A finisher that gave up its wait reset its stream-K count before late shares
// were counted, leaving counts and partial sums that would corrupt a later launch silently; once every CTA of the
// launch has finished, the last one re-zeroes them all if the launch gave up, and sets the sticky word.
__device__ __forceinline__ void finish_launch(const Params& p, Smem& S) {
  cta_sync();  // this CTA's consumers are done; the producers wrote no global memory
  if (threadIdx.x == 0) {
    // release this CTA's writes (cumulative through the barrier), acquire every earlier CTA's; the count wraps to 0
    // at the last CTA, ready for the next launch. One round trip on the common path.
    uint32_t done;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;\n"
                 : "=r"(done)
                 : "l"(p.mfl + MF_DONE), "r"(gridDim.x - 1u)
                 : "memory");
    S.finisher = done == gridDim.x - 1u && aborted(abort_slot(S));
  }
  cta_sync();
  if (!S.finisher) return;
  int4* state = reinterpret_cast<int4*>(p.fix_cnt);
  for (size_t i = threadIdx.x; i < kStreamKBytes / sizeof(int4); i += NT) state[i] = make_int4(0, 0, 0, 0);
  if (threadIdx.x == 0) p.mfl[MF_ABORT] = 1;
}

// ---------------------------------------------------------------- the persistent kernel
template <int kScaleFormat>
__global__ void __launch_bounds__(NTL, 1) moe_wgs_kernel(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
  if (tid >= NT) {
    if (tid < NT + 32)
      wgs_wproducer<kScaleFormat>(p, S, ring);
    else
      wgs_xproducer(p, S, ring);
    return;
  }
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the gather reads them next
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  if constexpr (kScaleFormat == kScaleTable) {
    for (int i = tid; i < 256; i += NT) {  // E4M3 byte -> bf16x2 (value * 2^64), computed (no global load)
      const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
      uint32_t b;
      if (ex == 15 && mt == 7) {
        b = 0xFFFFu;
      } else {
        float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
        v *= 0x1p64f;
        b = __float_as_uint(sgn ? -v : v) >> 16;
      }
      S.lut[i] = b | (b << 16);
    }
  }
  if (tid == 0) {
    // weights full (one bulk-copy arrival), weights empty (one per consumer warp), x full, x empty (per warp)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // launch parity: the counter wraps at 2 G and every CTA bumps it once at its start, so it reads G * n (mod 2 G)
    // plus the CTAs of this launch that got here first (< G): >= G exactly in odd launches
    S.gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.abort = p.mfl + MF_LAUNCH_ABORT + S.gen;
  }
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
  {  // the other parity's counters and hand-off flags belong to the next launch (the previous one is over): zero them
    const int o = 1 - S.gen;
    if (blockIdx.x == 0 && tid == 0) p.mfl[MF_LAUNCH_ABORT + o] = 0;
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
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, d);
        if (tid >= d) incl += t;
      }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  cta_sync();
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
  ws_join();
  int seq = 0;
  wgs_phase<false, kScaleFormat>(p, S, ring, S.wgr[0], S.wgr[1], seq);
  wgs_phase<true, kScaleFormat>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  // the rings are free now: the final pass reduces through them
  final_pass(p, S, reinterpret_cast<float*>(ring));
  finish_launch(p, S);
}

constexpr size_t kSmemBytes =
    ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * STAGE_BYTES + (size_t)WGS_NX * WGS_XS;
static_assert(kSmemBytes <= 232448, "exceeds the 227 KB of shared memory a Hopper block may use");

// Workspace carve-up (bytes; every part 256-byte aligned). Zero it once before the first launch: the flags and the
// stream-K partial sums are reset by the launches that use them, also after a launch gave up (finish_launch). The
// int at MF_ABORT records that some launch gave up a wait and is never cleared by the kernel.
constexpr size_t kFlagBytes = MF_INTS * sizeof(int);
constexpr size_t kFixCntBytes = 2 * WGS_SLOTS * 4 * sizeof(int);
constexpr size_t kFixBytes = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW * sizeof(float);
constexpr size_t kYBytes = (size_t)EMAX * HD * sizeof(__nv_bfloat16);
constexpr size_t kXBytes = (size_t)WGS_XROWS * HD * sizeof(__nv_bfloat16);
constexpr size_t kWorkspaceBytes = kFlagBytes + kFixCntBytes + kFixBytes + kYBytes + 2 * kXBytes;
static_assert(kFixCntBytes + kFixBytes == kStreamKBytes, "finish_launch zeroes both");
static_assert(kFlagBytes % 256 == 0 && kFixCntBytes % 256 == 0 && kFixBytes % 256 == 0 && kYBytes % 256 == 0 &&
                  kXBytes % 256 == 0,
              "workspace parts stay 256-byte aligned");

// ---------------------------------------------------------------- unpack to the checkpoint layout
// Codes: one thread per (expert, unit, stage, warpgroup, warp, lane, k16 step j); its 4 load-group words hold 8
// consecutive checkpoint bytes of 2 rows. Inverse of layout.py's pack_codes.
__global__ void wgs_unpack_codes_kernel(const uint32_t* __restrict__ packed, const int32_t* __restrict__ rows,
                                        const uint32_t* __restrict__ masks, uint8_t* __restrict__ out,
                                        int64_t num_threads, int units, int stages, int num_rows, int row_bytes) {
  __shared__ uint32_t smask[32];
  if (threadIdx.x < 32) smask[threadIdx.x] = masks[threadIdx.x];
  __syncthreads();
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < num_threads;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int j = (int)(i & 3), lane = (int)((i >> 2) & 31), warp = (int)((i >> 7) & 3), q = (int)((i >> 9) & 3);
    int64_t rest = i >> 11;
    const int st = (int)(rest % stages);
    rest /= stages;
    const int ub = (int)(rest % units);
    const int64_t e = rest / units;
    const int64_t base = (((e * units + ub) * stages + st) * 4 + q) * 16;  // (grp, warp) = (0, 0), in 128-word steps
    uint32_t half[2][4];
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      const uint32_t w = packed[((base + grp * 4 + warp) * 32 + lane) * 4 + j];
      uint32_t cv = 0;
#pragma unroll
      for (int b = 0; b < 32; ++b) cv |= (uint32_t)(__popc(w & smask[b]) & 1) << b;
      // byte r of cv is the checkpoint byte of row half r & 1, k half r >> 1
      half[0][grp] = __byte_perm(cv, 0u, 0x4420u);
      half[1][grp] = __byte_perm(cv, 0u, 0x4431u);
    }
    const int g = lane >> 2, t = lane & 3;
    const int64_t col = (int64_t)st * 128 + t * 32 + j * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = rows[((ub * 16 + q * 4 + warp) * 2 + h) * 8 + g];
      *reinterpret_cast<uint2*>(out + (e * num_rows + row) * (int64_t)row_bytes + col) =
          make_uint2(half[h][0] | (half[h][1] << 16), half[h][2] | (half[h][3] << 16));
    }
  }
}
// Scales: one thread per (expert, unit, stage, warpgroup, warp, lane): its 8 bytes [j][h] are 4 consecutive
// checkpoint scales of 2 rows. Inverse of layout.py's pack_scales.
template <bool kSixBit>
__global__ void wgs_unpack_scales_kernel(const unsigned char* __restrict__ packed, const int32_t* __restrict__ rows,
                                         uint8_t* __restrict__ out, int64_t num_threads, int units, int stages,
                                         int num_rows, int row_bytes) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < num_threads;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int lane = (int)(i & 31), warp = (int)((i >> 5) & 3), q = (int)((i >> 7) & 3);
    int64_t rest = i >> 9;
    const int st = (int)(rest % stages);
    rest /= stages;
    const int ub = (int)(rest % units);
    const int64_t e = rest / units;
    uint2 v;
    if constexpr (kSixBit) {
      // inverse of layout.py's _to_six_bit: a 768-byte warpgroup piece holds 128 threads' planes W | H
      const unsigned char* piece = packed + (i >> 7) * 768;
      const int tt = (int)(i & 127);
      const uint32_t w = *reinterpret_cast<const uint32_t*>(piece + tt * 4);
      const uint32_t hb = *reinterpret_cast<const unsigned short*>(piece + 512 + tt * 2);
      const uint32_t v6 = (w & 3u) | ((w >> 6) & 0xCu) | ((w >> 12) & 0x30u);
      const uint32_t v7 = ((w >> 24) & 3u) | ((hb << 2) & 0xCu) | ((hb >> 4) & 0x30u);
      const uint32_t hi = ((hb >> 2) & 0x3Fu) | (((hb >> 10) & 0x3Fu) << 8) | (v6 << 16) | (v7 << 24);
      v = make_uint2(((w >> 2) & 0x3F3F3F3Fu) + 0x40404040u, hi + 0x40404040u);
    } else {
      v = reinterpret_cast<const uint2*>(packed)[i];
    }
    const int g = lane >> 2, t = lane & 3;
    const int64_t col = (int64_t)st * 16 + t * 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = rows[ub * 256 + q * 64 + warp * 16 + h * 8 + g];
      *reinterpret_cast<uint32_t*>(out + (e * num_rows + row) * (int64_t)row_bytes + col) =
          __byte_perm(v.x, v.y, h ? 0x7531u : 0x6420u);
    }
  }
}

}  // namespace muse_spark_wgs

/**
 * \brief Launcher of the fused expert kernel (see the file comment).
 *
 * \tparam kScaleFormat Block-scale format of `scales_a` and `scales_b`: muse_spark_wgs::kScaleSixBit, kScaleByte or
 *                      kScaleTable (layout.py's SCALE_FORMATS, chosen per layer by layout.py's scale_format).
 */
template <int kScaleFormat>
struct MuseSparkWgsMoe {
  static_assert(kScaleFormat >= muse_spark_wgs::kScaleSixBit && kScaleFormat <= muse_spark_wgs::kScaleTable);

  /// \brief Bytes of the workspace `run` needs; zero it once before the first launch.
  static int64_t workspace_bytes() {
    return static_cast<int64_t>(muse_spark_wgs::kWorkspaceBytes);
  }

  /**
   * \param codes_a       Gate/up codes in the kernel layout, uint8 [E, 2 * 4096 * 4096 / 2].
   * \param scales_a      Gate/up block scales in the kernel layout, uint8 [E, 2 * 4096 * 4096 / 16] (six-bit: 3/4).
   * \param codes_b       Down codes in the kernel layout, uint8 [E, 4096 * 4096 / 2].
   * \param scales_b      Down block scales in the kernel layout, uint8 [E, 4096 * 4096 / 16] (six-bit: 3/4).
   * \param gs_a          Per-expert gate global scale, fp32 [E]; it also scales up.
   * \param gs_b          Per-expert down global scale, fp32 [E].
   * \param norm_w        Post-expert RMSNorm weight as applied (weight first), bf16 [4096].
   * \param x             Normalized expert input, bf16 [M, 4096], M <= 384.
   * \param topk_ids      Global expert ids, int32 [M, 8]; ids outside [expert_offset, expert_offset + E) are skipped.
   * \param topk_weights  Routing weights, fp32 [M, 8].
   * \param out           Weighted sum of this GPU's routes, bf16 [M, 4096]; rows without a local route are zero.
   * \param workspace     uint8 [workspace_bytes()], zeroed once, then owned by this kernel and one stream; its int at
   *                      index muse_spark_wgs::MF_ABORT becomes nonzero once a launch gave up a wait (that launch's
   *                      output is garbage; later launches are unaffected).
   * \param expert_offset Global id of local expert 0.
   * \param norm_eps      Post-expert RMSNorm epsilon.
   */
  static void
  run(tvm::ffi::TensorView codes_a,
      tvm::ffi::TensorView scales_a,
      tvm::ffi::TensorView codes_b,
      tvm::ffi::TensorView scales_b,
      tvm::ffi::TensorView gs_a,
      tvm::ffi::TensorView gs_b,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView workspace,
      int64_t expert_offset,
      double norm_eps) {
    using namespace host;
    using namespace muse_spark_wgs;
    constexpr int64_t kStageScales = stage_scale_bytes(kScaleFormat);
    constexpr int64_t kCodesA = 2LL * ID * HD / 2, kScalesA = (2LL * ID / 256) * (HD / 256) * kStageScales;
    constexpr int64_t kCodesB = 1LL * HD * ID / 2, kScalesB = (1LL * HD / 256) * (ID / 256) * kStageScales;

    auto M = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_local_experts"};
    auto W = SymbolicSize{"workspace_bytes"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x).verify(out);
    TensorMatcher({M, TOPK}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(topk_ids);
    TensorMatcher({M, TOPK}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
    TensorMatcher({E, kCodesA}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(codes_a);
    TensorMatcher({E, kScalesA}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(scales_a);
    TensorMatcher({E, kCodesB}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(codes_b);
    TensorMatcher({E, kScalesB}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(scales_b);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(gs_a).verify(gs_b);
    TensorMatcher({HD}).with_dtype<bf16_t>().with_device(device_).verify(norm_w);
    TensorMatcher({W}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(256).verify(workspace);

    const int64_t num_tokens = M.unwrap();
    const int64_t num_experts = E.unwrap();
    CHECK_HOST(num_tokens >= 1 && num_tokens <= MMAX) << "muse_spark_wgs: num_tokens must be in [1, " << MMAX
                                                      << "], got " << num_tokens;
    CHECK_HOST(num_experts <= MAX_LOCAL_EXPERTS) << "muse_spark_wgs: at most " << MAX_LOCAL_EXPERTS
                                                 << " local experts, got " << num_experts;
    CHECK_HOST(W.unwrap() >= static_cast<int64_t>(kWorkspaceBytes))
        << "muse_spark_wgs: workspace needs " << kWorkspaceBytes << " bytes";
    const DLDevice device = device_.unwrap();
    const auto grid = static_cast<int>(runtime::get_sm_count(device.device_id));
    CHECK_HOST(grid + 1 <= WGS_SLOTS) << "muse_spark_wgs: " << grid << " SMs exceed the stream-K fixup slots";

    auto* ws = static_cast<unsigned char*>(workspace.data_ptr());
    Params p{};
    p.codes_a = static_cast<const unsigned char*>(codes_a.data_ptr());
    p.scales_a = static_cast<const unsigned char*>(scales_a.data_ptr());
    p.codes_b = static_cast<const unsigned char*>(codes_b.data_ptr());
    p.scales_b = static_cast<const unsigned char*>(scales_b.data_ptr());
    p.gs_a = static_cast<const float*>(gs_a.data_ptr());
    p.gs_b = static_cast<const float*>(gs_b.data_ptr());
    p.norm_w = static_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    p.norm_eps = static_cast<float>(norm_eps);
    p.zero = 0;
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr());
    p.topk_w = static_cast<const float*>(topk_weights.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.M = static_cast<int>(num_tokens);
    p.lo = static_cast<int>(expert_offset);
    p.nloc = static_cast<int>(num_experts);
    p.mfl = reinterpret_cast<int*>(ws);
    p.fix_cnt = reinterpret_cast<int*>(ws + kFlagBytes);
    p.fix = reinterpret_cast<float*>(ws + kFlagBytes + kFixCntBytes);
    p.ybuf = reinterpret_cast<__nv_bfloat16*>(ws + kFlagBytes + kFixCntBytes + kFixBytes);
    p.xA = reinterpret_cast<__nv_bfloat16*>(ws + kFlagBytes + kFixCntBytes + kFixBytes + kYBytes);
    p.xB = p.xA + static_cast<size_t>(WGS_XROWS) * HD;

    const auto kernel = moe_wgs_kernel<kScaleFormat>;
    static bool smem_configured[64] = {};
    const bool cacheable = device.device_id >= 0 && device.device_id < 64;
    if (!cacheable || !smem_configured[device.device_id]) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemBytes));
      if (cacheable) smem_configured[device.device_id] = true;
    }
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(static_cast<unsigned>(grid));
    config.blockDim = dim3(NTL);
    config.dynamicSmemBytes = kSmemBytes;
    config.stream = LaunchKernel::resolve_device(device);
    // CTAs spin on flags set by other CTAs, so all of them must be resident; LaunchKernel cannot set this attribute.
    cudaLaunchAttribute attribute = {};
    attribute.id = cudaLaunchAttributeCooperative;
    attribute.val.cooperative = 1;
    config.attrs = &attribute;
    config.numAttrs = 1;
    CHECK_CUDA(cudaLaunchKernelEx(&config, kernel, p)) << "muse_spark_wgs: fused expert kernel launch";
  }
};

/**
 * \brief Writes kernel-layout codes and scales back in checkpoint layout (layout.py's unpack_codes / unpack_scales).
 *
 * \tparam kScaleFormat  Block-scale format of `packed_scales` (see MuseSparkWgsMoe).
 * \param packed_codes  uint8 [E, R * K / 2] in the kernel layout.
 * \param packed_scales uint8 [E, R * K / 16] in the kernel layout (six-bit: 3/4 of that).
 * \param rows          int32 [R]: checkpoint row of each kernel row (layout.py's row orders).
 * \param masks         int32 [32]: layout.py's code_decode_masks().
 * \param codes         uint8 [E, R, K / 2] output, low nibble first.
 * \param scales        uint8 [E, R, K / 16] output, E4M3 bytes.
 */
template <int kScaleFormat>
struct MuseSparkWgsUnpack {
  static void
  run(tvm::ffi::TensorView packed_codes,
      tvm::ffi::TensorView packed_scales,
      tvm::ffi::TensorView rows,
      tvm::ffi::TensorView masks,
      tvm::ffi::TensorView codes,
      tvm::ffi::TensorView scales) {
    using namespace host;
    using namespace muse_spark_wgs;
    auto E = SymbolicSize{"num_experts"};
    auto R = SymbolicSize{"num_rows"};
    auto KC = SymbolicSize{"code_bytes_per_row"};
    auto KS = SymbolicSize{"scale_bytes_per_row"};
    auto PC = SymbolicSize{"packed_code_bytes"};
    auto PS = SymbolicSize{"packed_scale_bytes"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({E, R, KC}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(codes);
    TensorMatcher({E, R, KS}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(scales);
    TensorMatcher({E, PC}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(packed_codes);
    TensorMatcher({E, PS}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(packed_scales);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(rows);
    TensorMatcher({32}).with_dtype<int32_t>().with_device(device_).verify(masks);

    const int64_t num_experts = E.unwrap(), num_rows = R.unwrap();
    const int64_t code_bytes = KC.unwrap(), scale_bytes = KS.unwrap();
    const int64_t k = 2 * code_bytes;
    CHECK_HOST(num_rows % 256 == 0 && k % 256 == 0 && scale_bytes * 16 == k)
        << "muse_spark_wgs unpack: bad matrix shape [" << num_rows << ", " << k << "]";
    constexpr bool kSixBit = kScaleFormat == kScaleSixBit;
    const int64_t packed_scale_bytes = kSixBit ? num_rows * scale_bytes / 4 * 3 : num_rows * scale_bytes;
    CHECK_HOST(PC.unwrap() == num_rows * code_bytes && PS.unwrap() == packed_scale_bytes)
        << "muse_spark_wgs unpack: packed sizes do not match the output";
    const auto units = static_cast<int>(num_rows / 256);
    const auto stages = static_cast<int>(k / 256);
    const int64_t code_threads = num_experts * units * stages * 2048;
    const int64_t scale_threads = num_experts * units * stages * 512;
    const DLDevice device = device_.unwrap();
    const auto grid = runtime::get_sm_count(device.device_id) * 8;
    constexpr int kBlock = 256;
    LaunchKernel(grid, kBlock, device)(
        wgs_unpack_codes_kernel,
        static_cast<const uint32_t*>(packed_codes.data_ptr()),
        static_cast<const int32_t*>(rows.data_ptr()),
        static_cast<const uint32_t*>(masks.data_ptr()),
        static_cast<uint8_t*>(codes.data_ptr()),
        code_threads,
        units,
        stages,
        static_cast<int>(num_rows),
        static_cast<int>(code_bytes));
    LaunchKernel(grid, kBlock, device)(
        wgs_unpack_scales_kernel<kSixBit>,
        static_cast<const unsigned char*>(packed_scales.data_ptr()),
        static_cast<const int32_t*>(rows.data_ptr()),
        static_cast<uint8_t*>(scales.data_ptr()),
        scale_threads,
        units,
        stages,
        static_cast<int>(num_rows),
        static_cast<int>(scale_bytes));
  }
};

}  // namespace sglang
