// Muse Spark NVFP4 W4A16 routed-expert kernel (WGS), part 1 of 4: configuration, shared types, helpers and routing.
// Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0); see
// srt/layers/moe/muse_spark_wgs/__init__.py for the retained NOTICE and the list of changes.
// build.py compiles the four parts as one translation unit, in this order: wgs_common.cuh, wgs_pipeline.cuh,
// wgs_kernel.cuh, wgs_launch.cu. Each part opens and closes its own namespace block.
// clang-format off

// One persistent cooperative kernel per launch: routing (every CTA builds the same job table), phase A (gate/up GEMM
// + SwiGLU), phase B (down GEMM, times the post-expert norm gain), then the final pass (per-route RMS norm and the
// top-k weighted sum). Both GEMMs run on sm_90a wgmma with the dequantized NVFP4 weights as the register A operand.
//
// Build-time switches (build.py passes them; every other choice is fixed in the source):
//   WGS_PRMT_SCALES=1  decode e4m3 block scales arithmetically (exact for bytes 0x08..0x7E); 0: through a LUT
//   WGS_SC6_SCALES=1   the bank stores block scales as 6-bit values (byte - 0x40; needs every byte in 0x40..0x7F)
//
// Waits. Every wait in this kernel spins without a timeout:
//   1. mbarrier waits (mbar_wait): the producer warps on free ring slots, the consumer warps on landed TMA stages;
//   2. flag spins between CTAs (with __nanosleep): phase-A rows gathered (xready) and phase-A units done (doneAs)
//      before a stage's x copy, and phase B's designated finisher on a split unit's share count;
//   3. the final pass, on the completion counters of each token's local experts;
//   4. named barriers inside a CTA (bar.sync / bar.arrive).
// The cross-CTA waits (2, 3) need every CTA of the grid resident at once. The launcher guarantees it: a cooperative
// launch with grid = SM count after a 1-CTA-per-SM occupancy check, so a grid that cannot be co-resident fails to
// launch instead of waiting. There is no timeout because a timer read and compare would run in every poll,
// including the mbarrier loops inside the wgmma pipeline (96-register budget), and could only end in a trap that
// loses the CUDA context anyway: a wait that never completes is a bug, not a transient. A hang is still bounded
// outside the kernel: during model load the admission watchdog exits the process (admission.py, _hang_exit);
// after load, SGLang's scheduler watchdog (--watchdog-timeout, default 300 s) crashes the server when a forward
// batch takes longer than that.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
// warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#define WGS_WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#ifndef WGS_PRMT_SCALES
#define WGS_PRMT_SCALES 0
#endif
#ifndef WGS_SC6_SCALES
#define WGS_SC6_SCALES 0
#endif

namespace muse_wgs {

// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); xB and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096, ID = 4096;  // hidden size, intermediate size
constexpr int NW = 16, NT = NW * 32;  // consumer warps (4 warpgroups) and threads
constexpr int NTL = NT + 64;          // launched threads: the consumers plus the weights and x producer warps
// barrier 1: the NT consumer threads; barrier 2: every launched thread (producers included)
#define WGS_SYNC_CONSUMERS() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WGS_SYNC_ALL() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int SK_T = 8;    // an expert with at most SK_T routed tokens is one job
constexpr int FT_T = 64;   // max tokens of a job (an expert with more is split into jobs of at most FT_T)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;  // tokens, (token, slot) entries and jobs per launch
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int WEIGHT_SLOT_BYTES = 32768 + 4096;  // one weight ring slot: a stage, 4 warpgroup pieces of 8 KB codes + 1 KB scales

// Kernel arguments. Fields named unused_* are not read by this kernel: they keep the argument layout, and with it
// every argument offset in the generated code, unchanged by this cleanup.
struct Params {
  const void* unused_w13[2];
  const float* gsA;                 // gate/up global scale per local expert (stock's BF16 value, as FP32)
  const void* unused_w2[2];
  const float* gsB;                 // down global scale per local expert
  const void* unused_lut;
  const __nv_bfloat16* normw;       // post-expert norm w' as given (bf16); its gain 1 + w' is formed in FP32 here
  const void* unused_copies[6];
  const unsigned char* wAs; const unsigned char* wBs;  // gate/up and down banks: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // per job, per stage x / SwiGLU output in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // per job (two launch parities): rows of xA written
  int* doneAs;                           // per (job, phase-B stage), two parities: phase-A epilogues done (8 = ready)
  int* mfl;                              // flag region: expert counters, exit counter, xready, doneAs
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  const void* unused_scratch[3];
  float* ybuf;     // [EMAX, HD]: phase-B output rows (FP32), then the stream-K fixup area
  float* ss;       // ss / ss1: only S.ssp is derived from them (no reader)
  float* ss1;
  __nv_bfloat16* out;
  const void* unused_debug;
};

// Shared memory. Fields named unused_* and those marked "no reader" are left from code paths this kernel no longer
// has; they keep the shared-memory layout (and every offset in the generated code) unchanged by this cleanup.
struct Smem {
  uint32_t lut[256];  // LUT builds: e4m3 scale byte -> bf16x2(scale x 2^64), built at launch start
  float unused_red[4];
  uint64_t bars[24];  // mbarriers: weight slots full 0..2 / empty 3..5, x slots full 6..8 / empty 9..11 (12..23 unused)
  int wglast[4];      // per warpgroup: the middle-share mask a split unit's finisher reads
  int wcp[JMAX + 1];  // phase-A cost prefix per job
  int wcpB[JMAX + 1]; // phase-B cost prefix per job
  int jrow[JMAX + 1]; // first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // phase-A total cost
  uint32_t wtotB;     // phase-B total cost
  int wgr[4];         // this CTA's phase-A and phase-B stage ranges
  int seq, fseq, preissued, preissuedB;  // no reader (zeroed at launch start)
  int unused_fcnt[32];
  void* xbuf_ptr;     // no reader (set at launch start)
  int cnt[64], off[64];  // per local expert: routed entries, first sorted entry (off: no reader)
  int wc[NW][32];     // routing: per-warp expert counts, then per-warp write offsets
  int jE[JMAX], jS[JMAX], jC[JMAX], unused_forder[JMAX];  // per job: expert, first sorted entry, token count
  int njF, njS;       // jobs of experts with more than / at most SK_T tokens (the first njF jobs are the former)
  int gen;            // launch parity (0 / 1): picks this launch's flag set
  float* ssp;         // no reader (set at launch start)
  int unused_uslot[8];
  int dync[JMAX];     // no reader (zeroed at launch start)
  signed char eid[EMAX];  // per (token, slot) entry: local expert, -1 if not local
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> its position in the sorted order (its ybuf row), -1 if not local
};

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Bit layout (packing.py, _stored_pos): register sources partition the word: r0 bits as stored, r1 = word << 4,
// r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits); 7 ALU + 2 IMAD.SHL per 8 weights.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  // The next two values are overwritten below. They stay because removing them changes nvcc 13.0's instruction
  // schedule of the whole kernel (same instruction count, different order); this cleanup keeps the compiled code.
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}


// ---------------------------------------------------------------- routing (every CTA, identical result)
// Entries (token, slot) of this rank's experts are sorted by expert (S.ent, S.pos). Jobs: an expert with more than
// SK_T entries becomes ceil(n / FT_T) jobs of at most FT_T tokens, listed first; an expert with 1..SK_T entries is
// one job, listed after them; expert order within each group.
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WGS_WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores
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
  WGS_SYNC_CONSUMERS();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  WGS_SYNC_CONSUMERS();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // jobs: experts with more than SK_T entries (chunks of FT_T) first, then the others; expert order within each
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
  }
  WGS_SYNC_CONSUMERS();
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
  WGS_SYNC_CONSUMERS();
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// Spins until the barrier's phase with this parity completes; no timeout (see "Waits" at the top of this file).
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

}  // namespace muse_wgs
