// Routed NVFP4 experts of Muse Spark for decode / verify batches (1-256 tokens) on Hopper, as one persistent kernel.
// Adapted from the OKC kernel-track MoE (stack v29 "K10", itself adapted from vjeux/okc-2026, Apache-2.0).
//
// One launch computes, for this rank's local experts, x @ W13^T -> SwiGLU -> @ W2^T, the post-expert RMS norm
// (weight first: y * w, then normalized) and the top-k weighted sum, in FP32 accumulation with BF16 intermediates as
// the Marlin path keeps them. Weights are the checkpoint's NVFP4 codes and scales, permuted (never requantized) into
// 256-row units of 16 K stages (see muse_spark_nvfp4_decode_moe.py): each stage is one bulk copy into a 3-slot ring.
//   items, claimed at run time by each CTA's weights producer from one global counter, in this order:
//     A  W13 units (job, 256-row unit), full K (16 stages), round robin over jobs: hot (tensor-bound) and cold
//        (HBM-bound) units run side by side; the chunks of an expert of more than 96 tokens are adjacent jobs, so their
//        units are claimed together and their weights share L2
//     B  W2 units of the jobs of more than 8 tokens, full K
//     C  W2 64-row quarter units of the jobs of <= 8 tokens: the 4 warpgroups split K, partials summed in shared memory
//   then the final pass (per token: rows of its routes, their sums of squares, RMS norm, weighted sum), gated per job.
// Three instances by batch size: up to 16 tokens, 17-32 (small classes) and 33-256.
// Launch state (item counters, flags) lives in a scratch buffer that every launch leaves ready for the next one.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#ifndef K10_BIG
// 1: the large build, one launch per 257-1024 tokens; 2: per 1025-2048 tokens, its route-slot rows in global memory
// (both large class only)
#define K10_BIG 0
#endif
#define K10_GTAB (K10_BIG == 2)
// The builds load into one process, so their symbols differ (inline namespace, struct name).
#if K10_BIG == 2
#define K10_VARIANT big2
#define K10_ENTRY MuseSparkNvfp4MoeK10Big2
#elif K10_BIG
#define K10_VARIANT big
#define K10_ENTRY MuseSparkNvfp4MoeK10Big
#else
#define K10_VARIANT decode
#define K10_ENTRY MuseSparkNvfp4MoeK10
#endif

namespace k10 {
inline namespace K10_VARIANT {
// Tuned schedule knobs (kernel-track stack v29), compile-time constants.
constexpr int K10S_AORD = 1;
constexpr int K10S_BORD = 1;
constexpr int K10S_CHO = 0;
constexpr int K10S_EARLY = 1;
constexpr int K10S_FCI = 3;
constexpr int K10S_FONE = 1;
constexpr int K10S_FPS = 2;
constexpr int K10S_FW = 0;
constexpr int K10S_MAXM = 32;
constexpr int K10S_NG = 64;
constexpr int K10S_UNI32 = 0;
constexpr int K10S_W4 = 0;
constexpr int K10S_XFIRST = 0;
constexpr int K10S_XSELF = 1;
constexpr int K10_BORD = 0;
constexpr int K10_CH96 = 1;
constexpr int K10_CHO = 1;
constexpr int K10_CREG = 112;
constexpr int K10_EPB = 1;
constexpr int K10_EPF = 1;
constexpr int K10_FBF = 1;
constexpr int K10_FCI = 1;
constexpr int K10_FEC = 0;
constexpr int K10_FINP = 1;
constexpr int K10_FSS = 1;
constexpr int K10_FTMAX = 96;
constexpr int K10_FW = 3;
constexpr int K10_FWARM = 0;
constexpr int K10_FWG = 0;
constexpr int K10_FWL = 1;
constexpr int K10_FWS = 0;
constexpr int K10_GS = 2;
constexpr int K10_HREL = 1;
constexpr int K10_LATE = 2;
constexpr int K10_LATEB = 2;
constexpr int K10_NS = 3;
constexpr int K10_NX = K10_BIG ? 2 : 3;  // (K10_BIG: 2 x slots leave room for the 1024- / 2048-token tables)
constexpr int K10_PAIRHINT = 1;
constexpr int K10_PFA = 0;
constexpr int K10_PREW = 1;
constexpr int K10_QMAX = 8;
constexpr int K10_RPAR = 0;
constexpr int K10_SFI = 1;
constexpr int K10_SYNCN = 1;
constexpr int K10_W0F = 0;
constexpr int K10_WD = 1;
constexpr int K10_WDMAX = 8;
constexpr int K10_WEARLY = 1;
constexpr int K10_WSET = 2;
constexpr int K10_XFIRST = 1;
constexpr int K10_XSL = 1;
constexpr int K10_XSLF = 0;
constexpr int K10_XSLN = K10_NX;
constexpr int K10_YBF = 1;
constexpr int HD = 4096, ID = 4096;
constexpr int NWC = 16, NTC = NWC * 32;  // consumer warps / threads (4 warpgroups)
// + one producer warpgroup: warp 16 streams weights, warp 17 x, warp 18 releases item completions (K10_HREL), warp 19
// only gives its registers back
// (setmaxnreg: producers drop to 32 registers, the consumer warpgroups rise to K10_CREG)
constexpr int NTL = NTC + 128;
// barrier 2: consumers + the two working producer warps (+ the release helper warp with K10_HREL)
constexpr int NTB2 = NTC + (K10_HREL ? 96 : 64);
constexpr int CQ = 8;  // K10_HREL: item completions queued to the helper warp
static_assert(4 * (K10_CREG - 96) <= 96 - 32, "setmaxnreg: the consumers take only what the producers release");
constexpr int MMAX = K10_GTAB ? 2048 : K10_BIG ? 1024 : 256, EMAX = MMAX * 8, FT = 64, FTX = K10_FTMAX;
// K10_GTAB: each CTA keeps its route-slot rows (pos) in its own global slice of the flag scratch, past both flag
// copies, and reads route experts from topk_ids; only ent (the x gather's index) stays in shared memory
constexpr int TBLB = K10_GTAB ? 2 * EMAX : 0;  // bytes per CTA
// a class's job width limit (the small classes' jobs have at most 32 tokens: their kernels are built as for FTX 64)
template <bool SMALL>
__host__ __device__ constexpr int ftx_of() { return SMALL ? FT : FTX; }
static_assert(FTX == 64 || FTX == 72 || FTX == 80 || FTX == 88 || FTX == 96, "K10_FTMAX: 64 .. 96, step 8");
static_assert(!K10_CH96 || FTX == 96, "K10_CH96: 96-token chunks need the 96-token jobs (K10_FTMAX 96)");
// wide (> 8 n-tile) instantiations: FTX / 8, and t = 9 .. FTX / 8 - 1 where bit t - 9 of K10_WSET is set. ptxas
// serializes every wgmma of the kernel (C7512, "insufficient register resources") with three wide widths (any three
// of 9..12 tried), not with two: at FTX 96 widths 10 and 12 (65..80 tokens: 10 tiles, 81..96: 12)
__host__ __device__ constexpr bool wide_has(int t) {
  return t == FTX / 8 || (t >= 9 && t < FTX / 8 && ((K10_WSET >> (t - 9)) & 1));
}
// n-tiles of a job of cnt tokens (its x rows are padded to 8 * ntiles): the smallest instantiated width (W: the large
// class's wide widths; else at most 8)
template <bool W>
__device__ __forceinline__ int ntiles(int cnt) {
  const int t = (cnt + 7) >> 3;
  if (t <= 8) return t;
  if (!W) return FT / 8;
  return wide_has(9) && t <= 9 ? 9 : wide_has(10) && t <= 10 ? 10 : wide_has(11) && t <= 11 ? 11 : FTX / 8;
}
// chunk width of an expert of cnt tokens above its class's FTX: 64, or with K10_CH96 (large class, FTX 96) 96 above 128
// tokens (129..192: [96, rest], 193..256: [96, 96, rest] instead of three / four 64-token chunks, one weight decode less)
template <bool SMALL>
__device__ __forceinline__ int chunk_w(int cnt) { return !SMALL && K10_CH96 && cnt > 2 * FT ? FTX : FT; }
// the chunk holding position r (0 .. cnt - 1) of a chunked expert's routes (r < 1024: (r / 32) * 11 / 32 = r / 96;
// K10_GTAB's experts can hold 2048 routes)
template <bool SMALL>
__device__ __forceinline__ int chunk_of(int r, int cnt) {
  return !SMALL && K10_CH96 && cnt > 2 * FT ? (MMAX <= 1024 ? ((r >> 5) * 11) >> 5 : r / FTX) : r >> 6;
}
constexpr int JMAX = 32 + EMAX / FT + 8;
using jix_t = std::conditional_t<(JMAX > 256), unsigned short, unsigned char>;  // a job index
constexpr int JMASK = JMAX > 256 ? 0xFFFF : 0xFF;  // an item descriptor's job bits (kind << 24 | job << 8 | unit)
constexpr int NS = K10_NS, NX = K10_NX, FD = 8;
// one 256-row unit stage: 4 warpgroup pieces of 8 KB codes + scales (1 KB of bytes, or 768 B of 6-bit codes)
constexpr int UB = 36864, PIECE = UB / 4, XS = 32768;
constexpr int XROWS = EMAX + 8 * JMAX + 24 * 32;  // padded rows (up to 31 for the < 32 jobs of more than 64 tokens)
constexpr int NFLAG = 17 * JMAX;  // flags: [0, JMAX) W2 64-row blocks done per job (64 = done), then doneAs [JMAX][16]
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int END = -1;
static_assert(NS + NX <= 8, "barriers");
static_assert(!K10_FW || (K10_SFI && K10_FW <= NS), "K10_FW: static first items (first_w; full-stage jobs only)");
static_assert(!K10S_FW || (K10_SFI && K10S_AORD && K10S_FW <= NS), "K10S_FW: static job-major first items (first_w)");
static_assert(!K10_FINP || 8 * HD * 2 <= NX * XS, "K10_FINP: a token's 8 route rows fit the x slots");
static_assert(!K10_RPAR || K10_WEARLY, "K10_RPAR: route() releases the producers (barrier 2)");

struct Params {
  const unsigned char* wAs; const unsigned char* wBs;  // unit copies: [256-row unit][stage][warpgroup][PIECE]
  const float* gsA; const float* gsB;
  const __nv_bfloat16* normw;  // the post-expert norm's effective weight (y * normw, then normalized)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  float eps;  // the post-expert norm's epsilon
  // launch state in two copies by generation parity (gen = start ticket / grid: every CTA of a launch gets the same
  // one, with no end-of-launch bookkeeping); a launch zeroes the other copy for the next one at its start
  int* ctr;      // [8]: 0 / 1 item counters, 2 / 3 final-pass token counters (by parity), 4 start tickets
  int* flags;    // [2][NFLAG + JMAX]: per copy the flags, then xready
  int* xready;   // [JMAX] in the flags copy: phase-A x rows gathered per job
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  float* ybuf;   // bf16 y rows [EMAX][HD] in an fp32-sized buffer
  unsigned char* tbl;  // K10_GTAB: the CTAs' route-slot tables, TBLB bytes each
  __nv_bfloat16* out;
  uint32_t zero;
  float* ssp;    // small classes: [8 * K10S_MAXM][HD / 16] each y row's 16-row block sums of squares
};

struct Smem {
  uint64_t wfull[NS], wempty[NS], xfull[NX], xempty[NX], ffull[FD], xgo;
  int fifo[FD];
  int cnt[32], off[32], efirst[32];
  int wc[NWC][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], jrow[JMAX + 1];
  jix_t lB[JMAX], lC[JMAX];
  int tn[32], te[32];
  int nj, nB, nC, gen, tok, rank;
  int gq0, gq1, xself;  // small class: this CTA's gathered rows (released by the x producer), first stages self-filled
  int fq[8];
  uint64_t fful, femp;  // K10_FINP: a token's rows in the x slots / taken by every consumer warp
  int ftk;              // K10_FINP: that token (>= M: the end)
  float fr[8];
  uint64_t cfull[CQ], cempty[CQ];  // K10_HREL completion queue
  uint64_t rfull, rempty;          // K10_CHO: quarter-item partials handed to the reducing warpgroup
  int2 cq[CQ];                     // (flags index, increment); index -1 ends the queue
  float red2[NWC][8];              // K10_FSS: per-warp sums of squares of the token's routes
  alignas(16) float red[3][NTC / 4 * 4];  // quarter items: three warpgroups' partials (128 threads x 4 floats each)
#if !K10_GTAB
  signed char eid[EMAX];
#endif
  short ent[EMAX];
#if !K10_GTAB
  short pos[EMAX];
#endif
};
static_assert((sizeof(Smem) + 1023) / 1024 * 1024 + NS * UB + NX * XS <= 232448, "sm_90: 227 KB of shared memory");

// route slot i's local expert (-1: another rank's); K10_GTAB has no eid table and reads the router's id through L2
__device__ __forceinline__ int route_eid(const Params& p, const Smem& S, int i) {
#if K10_GTAB
  const int v = __ldcg(p.topk_ids + i) - p.lo;
  return (v >= 0 && v < p.nloc) ? v : -1;
#else
  return S.eid[i];
#endif
}
// route slot i's row among its expert's routes (-1: not local); K10_GTAB keeps them in this CTA's global slice
__device__ __forceinline__ short* pos_tab(const Params& p, Smem& S) {
#if K10_GTAB
  return reinterpret_cast<short*>(p.tbl + (size_t)blockIdx.x * TBLB);
#else
  return S.pos;
#endif
}

extern __shared__ __align__(1024) unsigned char smem_raw[];

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// bulk global -> shared copy completing on an mbarrier; hint = evict-first L2 policy (streamed weights)
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s_ef(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(bytes) : "memory");
}
// 16 B global load through L2 under a predicate (zeros when off): no branch
__device__ __forceinline__ uint4 ldcg_if(const void* p, bool on) {
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %5, 0;\n @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"((unsigned)on));
  return v;
}
__device__ __forceinline__ void st_f32_if(float* a, float v, bool on) {
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.f32 [%0], %1;\n}\n"
               ::"l"(a), "f"(v), "r"((unsigned)on) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
// predicated L2::evict_last stores: no branch around them
__device__ __forceinline__ void st_keep_b32_if(void* a, uint32_t v, bool on) {
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q st.global.L2::cache_hint.b32 [%0], %1, %3;\n}\n"
               ::"l"(a), "r"(v), "r"((unsigned)on), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_b64_if(void* a, uint32_t lo, uint32_t hi, bool on) {
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.global.L2::cache_hint.v2.b32 [%0], {%1, %2}, %4;\n}\n"
               ::"l"(a), "r"(lo), "r"(hi), "r"((unsigned)on), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
// one XOR-coded word (8 E2M1 codes) -> four bf16x2 A registers (e2m1 * 2^-126), as the WGS consumers
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t a = q * 64u, b = q >> 2;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;\n" : "=r"(r3) : "r"(a), "r"(b), "r"(M));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// a / b for 0 <= a < 2^20, b >= 1 (rb ~ 1 / b): no integer divide subroutine (a CALL serializes the wgmmas)
__device__ __forceinline__ int udiv(int a, int b, float rb) {
  int q = __float2int_rz((float)a * rb);
  if (q * b > a) --q;
  else if ((q + 1) * b <= a) ++q;
  return q;
}
#define SILU_DIV(a, b) __fdividef((a), (b))

// wgmma m64n(8 NTT)k16, A from registers, B by descriptor: mma0 overwrites d, mma accumulates into it
template <int NTT> struct WGSMMA;
#define K10_D4(c, i) c(d[i][0]), c(d[i][1]), c(d[i][2]), c(d[i][3])
#define K10_DL1(c) K10_D4(c, 0)
#define K10_DL2(c) K10_DL1(c), K10_D4(c, 1)
#define K10_DL3(c) K10_DL2(c), K10_D4(c, 2)
#define K10_DL4(c) K10_DL3(c), K10_D4(c, 3)
#define K10_DL5(c) K10_DL4(c), K10_D4(c, 4)
#define K10_DL6(c) K10_DL5(c), K10_D4(c, 5)
#define K10_DL7(c) K10_DL6(c), K10_D4(c, 6)
#define K10_DL8(c) K10_DL7(c), K10_D4(c, 7)
#define K10_DL9(c) K10_DL8(c), K10_D4(c, 8)
#define K10_DL10(c) K10_DL9(c), K10_D4(c, 9)
#define K10_DL11(c) K10_DL10(c), K10_D4(c, 10)
#define K10_DL12(c) K10_DL11(c), K10_D4(c, 11)
#define K10_WO(x) "=f"(x)
#define K10_WA(x) "+f"(x)
#define K10_WGSMMA(n, shape, operands)                                                                       \
  template <>                                                                                              \
  struct WGSMMA<n> {                                                                                       \
    template <int D>                                                                                       \
    static __device__ __forceinline__ void mma0(float (&d)[D][4], uint32_t a0, uint32_t a1, uint32_t a2,  \
                                                uint32_t a3, uint64_t desc) {                              \
      asm volatile("wgmma.mma_async.sync.aligned." shape ".f32.bf16.bf16 " operands ", 0, 1, 1, 0;\n"       \
                   : K10_DL##n(K10_WO) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                    \
    }                                                                                                      \
    template <int D>                                                                                       \
    static __device__ __forceinline__ void mma(float (&d)[D][4], uint32_t a0, uint32_t a1, uint32_t a2,   \
                                               uint32_t a3, uint64_t desc) {                               \
      asm volatile("wgmma.mma_async.sync.aligned." shape ".f32.bf16.bf16 " operands ", 1, 1, 1, 0;\n"       \
                   : K10_DL##n(K10_WA) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                    \
    }                                                                                                      \
  };
K10_WGSMMA(2, "m64n16k16", "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12")
K10_WGSMMA(3, "m64n24k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16")
K10_WGSMMA(4, "m64n32k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20")
K10_WGSMMA(5, "m64n40k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24")
K10_WGSMMA(6, "m64n48k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28")
K10_WGSMMA(7, "m64n56k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32")
K10_WGSMMA(8, "m64n64k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36")
K10_WGSMMA(10, "m64n80k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44")
K10_WGSMMA(12, "m64n96k16", "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52")

// K10_FW: the first item of CTA b (SFI: item b) is a W13 unit (item_desc's round robin: unit b / nj of job b % nj) when
// b < 32 nj; its first NS weight stages are issued by the routing warp (arrive + expect_tx on wfull[0..NS), the
// copies); the weight producer skips them (wprod). Small class (K10S_FW): its first item is job b >> 5's unit b & 31
// (job-major, K10S_AORD), issued before the dependency wait (the producer's own first copy came ~1 us after the tables).
template <bool SMALL>
__device__ __forceinline__ void first_w(const Params& p, Smem& S, unsigned char* ring, int nj) {
  constexpr int FWN = SMALL ? K10S_FW : K10_FW;
  const int it = (int)blockIdx.x;
  if (it >= 32 * nj) return;
  const int u = SMALL ? (it & 31) : udiv(it, nj, __fdividef(1.f, (float)max(nj, 1)));
  const int j = SMALL ? (it >> 5) : it - u * nj, e = S.jE[j];
  // (K10_FTMAX without K10_FWS: a job of half stages; wprod issues them, see its FW skip)
  if (ftx_of<SMALL>() > FT && !K10_FWS && S.jC[j] > FT) return;
  const unsigned char* src = p.wAs + (size_t)(((e << 5) + u) * 16) * UB;
  const bool keep = K10_PAIRHINT && S.cnt[e] > ftx_of<SMALL>();
#pragma unroll
  for (int st = 0; st < FWN; ++st) {
    mbar_expect(S.wfull + st, UB);
    if (keep) bulk_g2s(ring + st * UB, src + (size_t)st * UB, UB, S.wfull + st);
    else bulk_g2s_ef(ring + st * UB, src + (size_t)st * UB, UB, S.wfull + st);
  }
  // K10_PFA: the first item's next stages into L2 (HBM otherwise idles until the consumers free a slot)
#pragma unroll
  for (int a = 0; a < K10_PFA; ++a) prefetch_l2(src + (size_t)(FWN + a) * UB, UB);
}

// ---------------------------------------------------------------- routing (every CTA, identical result)
// eid / cnt / off / ent / pos as the WGS build; jobs = experts (descending token count, ties by expert) cut into
// 64-token chunks (adjacent); part lists lB (jobs of > 8 tokens) and lC (<= 8); padded row bases jrow.
// Arrives on barrier 2 for the producers as soon as the job tables are ready (before the entry lists).
// Large classes (K10_RPAR): warps 1.. count and list the entries while warp 0 builds the job tables (it hands over the
// per-warp entry offsets on barrier 11 first); the small class keeps the serial order.
template <bool SMALL>
__device__ void route(const Params& p, Smem& S, unsigned char* ring) {
  constexpr bool PAR = !SMALL && K10_RPAR;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int E = p.M * 8;
  constexpr int NWE = PAR ? NWC - 1 : NWC;  // warps that count / list entries (PAR: 1..NWC-1)
  const int CH = ((E + NWE * 32 - 1) / (NWE * 32)) * 32;
  const int i0 = (PAR ? warp - 1 : warp) * CH, i1 = PAR && warp == 0 ? i0 : min(E, i0 + CH);
  S.wc[warp][lane] = 0;
  short* const pos = pos_tab(p, S);
#if K10_GTAB
  // the warp's ids, read once through L2 (all in flight) and kept for both passes, packed four per register: local
  // expert + 1 per byte (0: another rank's); at most RW rows of 32 per warp
  constexpr int RW = (EMAX + NWE * 32 - 1) / (NWE * 32);
  uint32_t ep[(RW + 3) / 4];
#pragma unroll
  for (int k = 0; k < (RW + 3) / 4; ++k) ep[k] = 0u;
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int i = i0 + 32 * r + lane;
    if (i < i1) ep[r >> 2] |= (uint32_t)(route_eid(p, S, i) + 1) << (8 * (r & 3));
  }
  auto eid_at = [&](int r) { return (int)((ep[r >> 2] >> (8 * (r & 3))) & 0xFFu) - 1; };
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    if (i0 + 32 * r >= i1) break;
    const int e = eid_at(r);
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
#else
  {
    const int E4 = E >> 2;
    // through L2 (the small class reads them before its dependency wait: not the non-coherent path)
    for (int i4 = tid; i4 < E4; i4 += NTC) {
      const int4 ev = __ldcg(reinterpret_cast<const int4*>(p.topk_ids) + i4);
      const int v[4] = {ev.x - p.lo, ev.y - p.lo, ev.z - p.lo, ev.w - p.lo};
      char4 c;
      c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
      c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
      c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
      c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
      *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
    }
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
#endif
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
  if (warp == 0) {
    int c[NWC];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NWC; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    const int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NWC; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    if constexpr (PAR) {
      __syncwarp();
      asm volatile("bar.arrive 11, %0;\n" ::"n"(NTC) : "memory");  // the entry offsets: warps 1.. list the entries
    }
    // expert order: token count descending, ties by expert index (unique keys)
    const uint32_t key = ((uint32_t)tot << 5) | (uint32_t)(31 - lane);
    int rank = 0;
#pragma unroll
    for (int k = 0; k < 32; ++k) rank += __shfl_sync(0xffffffffu, key, k) > key;
    const int cw = chunk_w<SMALL>(tot);
    S.tn[rank] = tot <= ftx_of<SMALL>() ? (tot > 0) : (tot + cw - 1) / cw;  // jobs: one up to FTX tokens, else chunks
    S.te[rank] = lane;
    __syncwarp();
    const int ch = S.tn[lane], ee = S.te[lane];
    int jin = ch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jin, d); if (lane >= d) jin += v; }
    const int j0 = jin - ch, nj = __shfl_sync(0xffffffffu, jin, 31);
    S.efirst[ee] = j0;
    for (int q = 0; q < ch; ++q) {
      const int cq = chunk_w<SMALL>(S.cnt[ee]);
      S.jE[j0 + q] = ee; S.jS[j0 + q] = S.off[ee] + q * cq; S.jC[j0 + q] = ch == 1 ? S.cnt[ee] : min(cq, S.cnt[ee] - q * cq);
    }
    __syncwarp();
    // the first item's first K10_FW (K10S_FW) weight stages from here (lane 0), as soon as its expert is known: the
    // weight producer's own path to its first copy is ~1-2 us of cold instruction fetches in the layer
    if ((SMALL ? K10S_FW : K10_FW && !K10_FWG) && lane == 0) first_w<SMALL>(p, S, ring, nj);
    int nb = 0, nc = 0, carry = 0;
    for (int jb = 0; jb < nj; jb += 32) {
      const int j = jb + lane;
      const int cj = j < nj ? S.jC[j] : 0;
      const bool big = j < nj && cj > K10_QMAX, small = j < nj && cj <= K10_QMAX;
      const unsigned bb = __ballot_sync(0xffffffffu, big), bs = __ballot_sync(0xffffffffu, small);
      const unsigned lt = (1u << lane) - 1u;
      if (big) S.lB[nb + __popc(bb & lt)] = (jix_t)j;
      if (small) S.lC[nc + __popc(bs & lt)] = (jix_t)j;
      nb += __popc(bb); nc += __popc(bs);
      const int v = ntiles<!SMALL>(cj) << 3;
      int vin = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, vin, d); if (lane >= d) vin += t; }
      if (j < nj) S.jrow[j] = carry + vin - v;
      carry += __shfl_sync(0xffffffffu, vin, 31);
    }
    if (lane == 0) { S.nj = nj; S.nB = nb; S.nC = nc; S.jrow[nj] = carry; }
    if constexpr (PAR) {
      __threadfence_block();
      asm volatile("bar.arrive 2, %0;\n" ::"n"(NTB2) : "memory");  // job tables ready: the producers start
    }
  } else if constexpr (PAR) {
    asm volatile("bar.sync 11, %0;\n" ::"n"(NTC) : "memory");  // warp 0's entry offsets
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTB2) : "memory");  // (the producers start on warp 0's arrival)
  }
  if constexpr (!PAR) {
    asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
    __threadfence_block();
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTB2) : "memory");  // job tables ready: the producers start
  }
  auto list = [&](int i, int e) {
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      pos[i] = (short)q;
    } else if (i < i1) {
      pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  };
#if K10_GTAB
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    if (i0 + 32 * r >= i1) break;
    list(i0 + 32 * r + lane, eid_at(r));
  }
#else
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    list(i, (i < i1) ? (int)S.eid[i] : -1);
  }
#endif
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
}

// item index -> descriptor (kind << 24 | job << 8 | unit), END past the last item. Part B is job-major (K10_BORD 1:
// the jobs are in descending token count, so the longest W2 units go first) or round robin (K10_BORD 0). Part C is
// job-major: its jobs complete one after another, their 64 items share the job's x rows in L2 (okc3 MoE A/B vs
// round robin: verify 16 / 32 +1.1%).
__device__ __forceinline__ int item_desc(const Smem& S, int it, int nj, int nB, int nC, float rj, float rb, bool amaj,
                                         bool bmaj) {
  const int qA = 32 * nj, qB = qA + 16 * nB, qC = qB + 64 * nC;
  if (it < qA) {
    if (amaj) return (it & 31) | ((it >> 5) << 8);  // job-major (small class, K10S_AORD)
    const int u = udiv(it, nj, rj);
    return (u) | ((it - u * nj) << 8);
  }
  if (it < qB) {
    const int i = it - qA;
    if (bmaj) return (1 << 24) | ((int)S.lB[i >> 4] << 8) | (i & 15);
    const int v = udiv(i, nB, rb);
    return (1 << 24) | ((int)S.lB[i - v * nB] << 8) | v;
  }
  if (it < qC) { const int i = it - qB; return (2 << 24) | ((int)S.lC[i >> 6] << 8) | (i & 63); }
  return END;
}

// K10_XSL: the job whose first NX x stages this CTA's consumers load into its x slots (its first item, item blockIdx.x
// with SFI, when that is a W13 unit (round robin, item_desc) of a job of at most 64 tokens), else -1. Large classes.
__device__ __forceinline__ int xsl_job(const Smem& S) {
  if (!K10_XSL || !K10_SFI) return -1;
  const int nj = S.nj, it = (int)blockIdx.x;
  if (it >= 32 * nj) return -1;
  const int u = udiv(it, nj, __fdividef(1.f, (float)max(nj, 1)));
  const int j = it - u * nj;
  return S.jC[j] <= FT ? j : -1;
}

// this launch's copy of the counters, flags and xready (Params comment): p is the thread's own copy
__device__ __forceinline__ void gen_view(Params& p, int gen) {
  p.ctr += gen & 1;
  p.flags += (gen & 1) * (NFLAG + JMAX);
  p.xready = p.flags + NFLAG;
}

// weights producer (one lane): claims items, publishes them through the smem fifo, streams their stages. The next
// claim goes out K10_LATE stages before the end of the current item (late enough that a CTA does not hold work it
// will not start for a whole item, early enough that the atomic's round trip hides under the ring).
template <bool SMALL>
__device__ void wprod(const Params& p, Smem& S, unsigned char* ring) {
  if ((threadIdx.x & 31) != 0) return;
  const int nj = S.nj, nB = S.nB, nC = S.nC;
  const int qC = 32 * nj + 16 * nB + 64 * nC;
  const float rj = __fdividef(1.f, (float)max(nj, 1)), rb = __fdividef(1.f, (float)max(nB, 1));
  constexpr bool small = SMALL;
  const bool amaj = K10S_AORD && small;
  constexpr bool bmaj = small ? K10S_BORD : K10_BORD;
  // (K10_XSL: the first x stages are self-filled; K10_XSLF 1: the weight stages after the first still wait for them)
  const int xfirst = small ? K10S_XFIRST : K10_XSL ? K10_XSLF : K10_XFIRST;
  int it = blockIdx.x;  // static first item; the claims count from the grid on
  int n = 0, ws = 0, sq = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (;;) {
    const int desc = it < qC ? item_desc(S, it, nj, nB, nC, rj, rb, amaj, bmaj) : END;
    S.fifo[n & (FD - 1)] = desc;
    mbar_arrive1(S.ffull + (n & (FD - 1)));
    ++n;
    if (desc == END) { break; }
    const int kind = desc >> 24, j = (desc >> 8) & JMASK, u = desc & 0xFF;
    const int e = S.jE[j];
    const bool keep = K10_PAIRHINT && S.cnt[e] > ftx_of<SMALL>();
    // jobs of more than 64 tokens (K10_FTMAX): 32 half stages (K 128: their 4 KB of codes per piece, at the piece's
    // offset, and the piece's scales), each with its own x slot (96 tokens x K 128 = 24 KB); K10_FWS (large class):
    // their weights as 16 full stages instead (hs: the x side's half stages, hw: the weight side's)
    const int hs = kind < 2 && S.jC[j] > FT ? 1 : 0;
    const int hw = K10_FWS && !SMALL ? 0 : hs;
    const int nst = (kind < 2 ? 16 : 4) << hw, claim_at = max(0, nst - ((kind == 1 ? K10_LATEB : K10_LATE) << hw));
    int nxt = 0;
    const unsigned char* src = kind < 2 ? (kind ? p.wBs : p.wAs) + (size_t)(((e << (kind ? 4 : 5)) + u) * 16) * UB
                                        : p.wBs + (size_t)(((e << 4) + (u >> 2)) * 16) * UB + (u & 3) * PIECE;
    // K10_FW: the first item's first NS stages were issued by route() (first_w); its ring slots wrap to 0, phase 1
    int k = 0;
    constexpr int FWN = small ? K10S_FW : K10_FW;  // (first_w)
    if (FWN && K10_SFI && n == 1 && kind == 0 && (ftx_of<SMALL>() == FT || !hw)) { k = FWN; sq = FWN; ws = FWN % NS; wph = FWN / NS; }
#pragma unroll 1
    for (; k < nst; ++k, ++sq) {
      const int st = k >> hw;
      if (k == claim_at) nxt = atomicAdd(p.ctr, 1) + (K10_SFI ? (int)gridDim.x : 0);
      // K10_XFIRST: the second weight stage waits until the first item's x stages are out (one TMA queue per SM: the
      // weight burst would queue ahead of them)
      if (xfirst && sq == xfirst) mbar_wait(&S.xgo, 0);
      // K10_W0F: the first stage lands before the next ones go out (all SMs' first bursts share HBM and their L2 -> SM
      // paths: stage 0 alone arrives sooner)
      if (K10_W0F && sq == 1) mbar_wait(S.wfull, 0);
      if (sq >= NS) mbar_wait(S.wempty + ws, wph ^ 1);
      if (hw) {
        const int hf = k & 1;
        mbar_expect(S.wfull + ws, 4 * (PIECE - 4096));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const unsigned char* sp = src + (size_t)st * UB + q * PIECE;
          unsigned char* dp = ring + ws * UB + q * PIECE;
          bulk_g2s_ef(dp + hf * 4096, sp + hf * 4096, 4096, S.wfull + ws);
          bulk_g2s_ef(dp + 8192, sp + 8192, PIECE - 8192, S.wfull + ws);
        }
      } else if (kind < 2) {
        mbar_expect(S.wfull + ws, UB);
        if (keep) bulk_g2s(ring + ws * UB, src + (size_t)st * UB, UB, S.wfull + ws);
        else bulk_g2s_ef(ring + ws * UB, src + (size_t)st * UB, UB, S.wfull + ws);
        // K10_PFA (small class, before its dependency wait): the first item's next stages into L2 once its ring is full
        if (K10_PFA && small && sq == NS - 1) {
#pragma unroll 1
          for (int a = 1; a <= K10_PFA; ++a) prefetch_l2(src + (size_t)(st + a) * UB, UB);
        }
      } else {
        // quarter item: 64-row block u of W2; warpgroup q takes K stage 4q + st
        mbar_expect(S.wfull + ws, UB);
#pragma unroll
        for (int q = 0; q < 4; ++q) bulk_g2s_ef(ring + ws * UB + q * PIECE, src + (size_t)(4 * q + st) * UB, PIECE, S.wfull + ws);
      }
      if (++ws == NS) { ws = 0; wph ^= 1; }
    }
    it = nxt;
  }
}

// x producer (one warp; lane 0 issues the copies): every item's x stages into the x ring (xA: gathered at the start;
// xB: phase-A epilogues). Flag checks are warp-parallel (one L2 round trip for up to 32 flags).
template <bool W>
__device__ __forceinline__ void xready_all(const Params& p, const Smem& S, int lane) {
  for (int j0 = 0; j0 < S.nj; j0 += 32) {  // every job's rows gathered (all CTAs gather at the start)
    const int j = j0 + lane;
    if (j < S.nj) {
      const int npad = ntiles<W>(S.jC[j]) << 3;
      while (ld_acquire(p.xready + j) < npad) __nanosleep(32);
    }
  }
  __syncwarp();
}
template <bool SMALL>
__device__ void xprod(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  unsigned char* xring = ring + NS * UB;
  // the first item waits for its own job's rows only (gathered by a few CTAs), the second one for every job
  bool allx = false;
  int n = 0, xs = 0, sq = 0;
  uint32_t xph = 0;
  uint64_t bdone = 0;  // jobs (the first 64) whose 16 phase-B stages were seen ready
  const int* doneAs = p.flags + JMAX;
  // the first item's leading stages the consumers put in the slots (K10S_XSELF, K10_XSL); the x producer then releases
  // this CTA's gathered rows into xready (a release there would stall a consumer warp for the stores' acks)
  int selfn = 0;
  if (SMALL || K10_XSL) {
    asm volatile("bar.sync 10, %0;\n" ::"n"(NTC + 32) : "memory");  // the consumers' gather is stored
    selfn = S.xself;
    if (lane == 0) {  // this CTA's gathered rows into xready (gather())
      const int q0 = S.gq0, q1 = S.gq1;
      int jj = 0;
      for (int q = q0; q < q1;) {
        while (S.jrow[jj + 1] <= q) ++jj;
        const int e = min(q1, S.jrow[jj + 1]);
        red_release(p.xready + jj, e - q);
        q = e;
      }
    }
    __syncwarp();
  }
#pragma unroll 1
  for (;;) {
    mbar_wait(S.ffull + (n & (FD - 1)), (uint32_t)(n / FD) & 1u);
    const int desc = *reinterpret_cast<volatile int*>(&S.fifo[n & (FD - 1)]);
    ++n;
    if (desc == END) break;
    const int kind = desc >> 24, j = (desc >> 8) & JMASK;
    const int npad = ntiles<!SMALL>(S.jC[j]) << 3;
    const __nv_bfloat16* jb = (kind ? p.xB : p.xA) + (size_t)S.jrow[j] * HD;
    if (kind == 0 && !allx) {
      if (n > 1) {
        xready_all<!SMALL>(p, S, lane);
        allx = true;
      } else {  // (self-filled leading stages, K10S_XSELF / K10_XSL: the stage after them is the first to need them)
        if (lane == 0) while (ld_acquire(p.xready + j) < npad) __nanosleep(32);
        __syncwarp();
      }
    }
    // phase B: which of the job's 16 inter stages are complete (lanes 0..15, one round trip)
    uint32_t rdy = 0xFFFFu;
    if (kind && !(j < 64 && ((bdone >> j) & 1ull))) {
      const bool ok = lane >= 16 || ld_acquire(doneAs + j * 16 + lane) >= 8;
      rdy = __ballot_sync(0xffffffffu, ok) & 0xFFFFu;
      if (kind == 2) {  // a quarter item reads every stage at once: wait for all 16
        while (rdy != 0xFFFFu) {
          __nanosleep(64);
          const bool ok2 = lane >= 16 || ((rdy >> lane) & 1u) || ld_acquire(doneAs + j * 16 + lane) >= 8;
          rdy = __ballot_sync(0xffffffffu, ok2) & 0xFFFFu;
        }
      }
    }
    if (kind < 2) {
      // jobs of more than 64 tokens (K10_FTMAX): 32 half stages, K columns 0..127 / 128..255 of a stage (npad * 256 B)
      const int hs = npad > FT ? 1 : 0;
      const uint32_t bytes = (uint32_t)npad * (512u >> hs);
#pragma unroll 1
      for (int k = 0; k < (16 << hs); ++k, ++sq) {
        const int st = k >> hs;
        if (lane == 0 && sq < selfn) {  // in the slot already (first item)
          if (K10_XFIRST && sq == NX - 1) mbar_arrive1(&S.xgo);
        } else if (lane == 0) {
          if (sq >= NX) mbar_wait(S.xempty + xs, xph ^ 1);
          if (!((rdy >> st) & 1u)) { while (ld_acquire(doneAs + j * 16 + st) < 8) __nanosleep(32); }
          mbar_expect(S.xfull + xs, bytes);
          bulk_g2s(xring + xs * XS, jb + (size_t)st * npad * 256 + (size_t)(k & hs) * npad * 128, bytes, S.xfull + xs);
          if (K10_XFIRST && sq == NX - 1) mbar_arrive1(&S.xgo);
        }
        if (++xs == NX) { xs = 0; xph ^= 1; }
      }
      if (K10_FWS && !SMALL && hs) {
        // K10_FWS: two dummy x positions (no bytes; the consumers wait for and release them as well), so that this
        // item's 34 x positions and 16 weight positions leave the two rings in step mod 6 (slot and phase parity)
#pragma unroll 1
        for (int d = 0; d < 2; ++d, ++sq) {
          if (lane == 0) {
            if (sq >= NX) mbar_wait(S.xempty + xs, xph ^ 1);
            mbar_arrive1(S.xfull + xs);
          }
          if (++xs == NX) { xs = 0; xph ^= 1; }
        }
      }
    } else {
#pragma unroll 1
      for (int s = 0; s < 4; ++s, ++sq) {
        if (lane == 0) {
          if (sq >= NX) mbar_wait(S.xempty + xs, xph ^ 1);
          mbar_expect(S.xfull + xs, 4u * 4096u);
#pragma unroll
          for (int q = 0; q < 4; ++q) bulk_g2s(xring + xs * XS + q * 4096, jb + (size_t)(4 * q + s) * 8 * 256, 4096u, S.xfull + xs);
          if (K10_XFIRST && sq == NX - 1) mbar_arrive1(&S.xgo);
        }
        if (++xs == NX) { xs = 0; xph ^= 1; }
      }
    }
    __syncwarp();
    if (kind && j < 64) bdone |= 1ull << j;
  }
  // large classes: the final pass's producer. Once the consumers released the last NX x stages, the x slots hold the
  // claimed token's route rows: claim (ctr[2]), the routes' W2-done flags (lanes 0..7, acquire), then one bulk copy
  // per local route row (bf16, 8 KB) into slot bytes [8 KB s, 8 KB (s + 1)) on fful, with the token, rows and route
  // weights in S.ftk / S.fq / S.fr; the next token goes in once every consumer warp has taken its rows (femp).
  if constexpr (!SMALL) {
    const __nv_bfloat16* yrows = reinterpret_cast<const __nv_bfloat16*>(p.ybuf);
    int tk = 0, q8 = -1;
    float w = 0.f;
    auto claim = [&]() {  // a token, its rows (lanes 0..7) and route weights, once its routes' W2 flags are done
      tk = 0;
      if (lane == 0) tk = atomicAdd(p.ctr + 2, 1);
      tk = __shfl_sync(0xffffffffu, tk, 0);
      q8 = -1;
      w = 0.f;
      if (tk < p.M && lane < 8) {
        q8 = pos_tab(p, S)[tk * 8 + lane];
        // (K10_GTAB: the row, expert and weight are L2 reads there; they go out together)
        const int eg = K10_GTAB ? route_eid(p, S, tk * 8 + lane) : 0;
        const float wg = K10_GTAB ? __ldg(p.topk_w + tk * 8 + lane) : 0.f;
        if (q8 >= 0) {
          const int e = K10_GTAB ? eg : route_eid(p, S, tk * 8 + lane);
          const int j = S.efirst[e] + (S.cnt[e] > FTX ? chunk_of<false>(q8 - S.off[e], S.cnt[e]) : 0);
          w = K10_GTAB ? wg : __ldg(p.topk_w + tk * 8 + lane);
          while (ld_acquire(p.flags + j) < 64) __nanosleep(32);
        }
      }
    };
    // K10_FEC: the first token's claim and flag round trips while the consumers still run this CTA's last item
    if (K10_FEC) claim();
#pragma unroll 1
    for (int r = 0; r < NX; ++r, ++sq) {
      if (lane == 0 && sq >= NX) mbar_wait(S.xempty + xs, xph ^ 1);
      if (++xs == NX) { xs = 0; xph ^= 1; }
    }
    __syncwarp();
#pragma unroll 1
    for (int k = 0;; ++k) {
      if (!K10_FEC || k > 0) claim();
      const unsigned rows = __ballot_sync(0xffffffffu, q8 >= 0);
      if (k > 0) mbar_wait(&S.femp, (uint32_t)(k - 1) & 1u);  // every consumer warp took the previous token's rows
      if (lane < 8) { S.fq[lane] = q8; S.fr[lane] = w; }
      if (lane == 0) S.ftk = tk;
      __syncwarp();
      if (lane == 0) mbar_expect(&S.fful, (uint32_t)__popc(rows) * (HD * 2));
      if (q8 >= 0) bulk_g2s(xring + lane * (HD * 2), yrows + (size_t)q8 * HD, HD * 2, &S.fful);
      if (tk >= p.M) break;
    }
  }
}

// phase A's x into xA (this CTA's share of every job's padded rows), then counted into xready. One instance per class
// (SMALL: launches of at most K10S_MAXM tokens), so the large classes' start-up changes leave the small one's code alone.
template <bool SMALL>
__device__ void gather(const Params& p, Smem& S, unsigned char* ring) {
  constexpr bool small = SMALL;
  const int tid = threadIdx.x, nj = S.nj;
  const int R = S.jrow[nj];
  // small class (K10S_NG): the first K10S_NG CTAs to start share the rows (by start rank); the others gather none
  const bool byrank = K10S_NG > 0 && small;
  const int ng = byrank ? min(K10S_NG, (int)gridDim.x) : (int)gridDim.x;
  const int c = byrank ? min(S.rank, ng) : (int)blockIdx.x;
  const float rG = __fdividef(1.f, (float)ng);
  auto share = [&](int c) {
    const int a = R * c;
    int q = __float2int_rz((float)a * rG);
    if (q * ng > a) --q;
    else if ((q + 1) * ng <= a) ++q;
    return q;
  };
  const int q0 = share(c), q1 = share(min(c + 1, ng));
  static_assert(NTC * 8 == HD, "one 16 B chunk per thread per row");
  // the 16 B chunk of x row r, column chunk g (8 columns), within one K stage of a job block (ntt n-tiles): xA's layout
  auto xoff = [](int g, int r, int ntt) {
    const int row = r & 7, kc = ((g & 1) << 5) | (g & 6);
    return (((g >> 3) & 3) * ntt + (r >> 3)) * 512 + row * 64 + ((kc >> 3) ^ row) * 8 + (kc & 7);
  };
  // this CTA's first item reads its first NX x stages from these slots: small class (K10S_XSELF): job blockIdx.x >> 5
  // (job-major W13 units, jobs of up to 32 tokens); large classes (K10_XSL): xsl_job() (jobs of up to 64 tokens)
  static_assert(!K10S_XSELF || (K10S_AORD && K10_SFI), "K10S_XSELF: the first item is static and job-major");
  constexpr int XH = (!small && K10_XSL ? 64 : 32) * 32 / NTC;  // per stage and thread: chunks of the job's rows
  constexpr int XN = small ? NX : K10_XSLN;  // self-filled stages (the x producer copies the first item's others)
  const int sj = small ? (K10S_XSELF && (int)blockIdx.x < 32 * nj ? (int)blockIdx.x >> 5 : -1) : xsl_job(S);
  const bool self = sj >= 0;
  const int scnt = self ? S.jC[sj] : 0, sntt = (scnt + 7) >> 3, snc = sntt * 8 * 32;  // chunks per stage
  const int sbase = self ? S.jS[sj] : 0;
  uint4 sv[XN][XH];
#pragma unroll
  for (int st = 0; st < XN; ++st)
#pragma unroll
    for (int h = 0; h < XH; ++h) {
      const int idx = tid + h * NTC, r = idx >> 5;
      sv[st][h] = make_uint4(0u, 0u, 0u, 0u);
      if (idx < snc && r < scnt)
        sv[st][h] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[sbase + r] >> 3) * HD) + st * 32 + (idx & 31));
    }
  // the job of row q0 (large classes: binary search, jrow ascends; the small class scans from job 0 below)
  int j = 0;
  if (!small)
    for (int hi = nj; hi - j > 1;) {
      const int mid = (j + hi) >> 1;
      if (S.jrow[mid] <= q0) j = mid; else hi = mid;
    }
  // (small class: at most 4 rows per CTA on most draws, see K10S_NG; fewer live registers beside the self-filled rows)
  constexpr int GB = small ? 4 : 8;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint32_t* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = ntiles<!SMALL>(cnt);
          const size_t dst = (size_t)(tid >> 5) * ntt * 2048 + xoff(tid, r, ntt);
          d[k] = reinterpret_cast<uint32_t*>(p.xA + (size_t)S.jrow[j] * HD + dst);
          const int tok = S.ent[S.jS[j] + r] >> 3;
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)tok * HD) + tid);
        }
      }
    }
    // K10_FWG: the first weight stages go out once this CTA's x loads are issued (their responses return ahead of the
    // 3-stage weight burst on the SM's L2 path)
    if (K10_FWG && !small && qb == q0 && tid == 0) first_w<false>(p, S, ring, nj);
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
#pragma unroll
        for (int pair = 0; pair < 4; ++pair)
          *reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(d[k]) ^ (pair * 16)) = (&v[k].x)[pair];
      }
  }
  if (K10_FWG && !small && q0 >= q1 && tid == 0) first_w<false>(p, S, ring, nj);
  if (self) {
    unsigned char* xring = ring + NS * UB;
#pragma unroll
    for (int st = 0; st < XN; ++st)
#pragma unroll
      for (int h = 0; h < XH; ++h) {
        const int idx = tid + h * NTC;
        if (idx < snc) {  // (padding rows get zeros)
          uint32_t* d = reinterpret_cast<uint32_t*>(xring + st * XS + 2 * xoff(st * 32 + (idx & 31), idx >> 5, sntt));
#pragma unroll
          for (int pair = 0; pair < 4; ++pair)
            *reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(d) ^ (pair * 16)) = (&sv[st][h].x)[pair];
        }
      }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // (the wgmma paths read the slots via the async proxy)
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
  if (small || K10_XSL) {
    // the x producer releases this CTA's rows into xready (its release fence would stall a consumer warp); the
    // first item's first NX x stages are in the slots
    if (tid == 0) {
      S.gq0 = q0; S.gq1 = q1;
      S.xself = self ? XN : 0;
      if (self)
        for (int k = 0; k < XN; ++k) mbar_arrive1(S.xfull + k);
    }
    asm volatile("bar.arrive 10, %0;\n" ::"n"(NTC + 32) : "memory");
  } else if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      red_release(p.xready + jj, e - q);
      q = e;
    }
  }
}

// epilogue of one 16-row block x one n-tile: W13 -> SwiGLU into xB (phase B's x layout), W2 -> bf16 y rows.
// sc0 / sc1: W13: gsA[e] * 2^62 / -; W2: the row factors normw[n0] * gsB[e] * 2^62 for rows n0 / n0 + 8
// (epi_scales(); loaded at the item start, so their L2 latency hides under the stages)
// SSP (small classes' W2): also the 16-row block's sum of squares of each token's bf16 rows into p.ssp
template <bool PB, bool W, bool SSP = false>
__device__ __forceinline__ void epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4,
                                         float sc0, float sc1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j];
  if (!PB) {
    // the W13 copy's row order (gate row g, up row g + 8 of inter column 8 r16 + g) puts the inter column the W2
    // copy expects at xB column 8 r16 + g. The 8 x 8 block (inter columns g x tokens 2t, 2t + 1) is transposed
    // across the warp (movmatrix): lane (g', t') then holds token g''s columns 2t', 2t' + 1 and the 4 lanes of a
    // token store its 16 B chunk; no branch (the store is predicated), so ptxas interleaves the tiles' SiLU chains
    const int ntt = ntiles<W>(cnt);
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = d4[h] * sc0, up = d4[2 + h] * sc0;
      v[h] = SILU_DIV(gt, 1.f + __expf(-gt)) * up;  // SGLang's silu_and_mul (fast-math build)
    }
    __nv_bfloat162 pr = __floats2bfloat162_rn(v[0], v[1]);
    uint32_t tr;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(tr) : "r"(*reinterpret_cast<uint32_t*>(&pr)));
    const int c2 = r16 * 8 + 2 * t;  // this lane's first column after the transpose; its token row: g
    __nv_bfloat16* xt = p.xB + (size_t)S.jrow[j] * HD + ((c2 >> 8) * 4 + ((c2 & 255) >> 6)) * ntt * 512 + nt * 512
                      + g * 64 + ((((c2 >> 3) & 7) ^ g) * 8) + (c2 & 7);
    st_keep_b32_if(xt, tr, nt * 8 + g < cnt);
  } else {
    // movmatrix: rows n0 (block 0) / n0 + 8 (block 1) x tokens 2t, 2t + 1 transposed, so lane (g', t') holds token
    // g''s rows 16 r16 + 2t', + 1 (t0) and + 8 (t1); lanes t, t ^ 1 then swap halves (odd lanes send t0, even lanes
    // t1): even t holds rows 2t .. 2t + 3, odd t rows 2t + 6 .. 2t + 9, and the 4 lanes of a token store its 32 B
    __nv_bfloat162 b0 = __floats2bfloat162_rn(d4[0] * sc0, d4[1] * sc0), b1 = __floats2bfloat162_rn(d4[2] * sc1, d4[3] * sc1);
    uint32_t t0, t1;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(t0) : "r"(*reinterpret_cast<uint32_t*>(&b0)));
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(t1) : "r"(*reinterpret_cast<uint32_t*>(&b1)));
    const uint32_t rcv = __shfl_xor_sync(0xffffffffu, (t & 1) ? t0 : t1, 1);
    const uint32_t lo = (t & 1) ? rcv : t0, hi = (t & 1) ? t1 : rcv;
    __nv_bfloat16* yr = reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(jst + nt * 8 + g) * HD + r16 * 16
                      + ((t & 1) ? 2 * t + 6 : 2 * t);
    st_keep_b64_if(yr, lo, hi, nt * 8 + g < cnt);
    if constexpr (SSP) {  // (lanes t of token g hold its 16 rows of this block, 4 each)
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo));
      const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi));
      float q2 = (a.x * a.x + a.y * a.y) + (b.x * b.x + b.y * b.y);
      q2 += __shfl_xor_sync(0xffffffffu, q2, 1);
      q2 += __shfl_xor_sync(0xffffffffu, q2, 2);
      st_f32_if(p.ssp + (size_t)(jst + nt * 8 + g) * (HD / 16) + r16, q2, t == 0 && nt * 8 + g < cnt);
    }
  }
}
template <bool PB>
__device__ __forceinline__ void epi_scales(const Params& p, const Smem& S, int j, int r16, float& sc0, float& sc1) {
  const int e = S.jE[j];
  if (!PB) {
    sc0 = p.gsA[e] * TWO62;
    sc1 = 0.f;
  } else {
    const int n0 = r16 * 16 + ((threadIdx.x & 31) >> 2);
    const float gsc = p.gsB[e] * TWO62;
    sc0 = __bfloat162float(__ldg(p.normw + n0)) * gsc;
    sc1 = __bfloat162float(__ldg(p.normw + n0 + 8)) * gsc;
  }
}

// the previous item's completion count (flags index + 1; 0 = none), released after its epilogue stores (K10_HREL:
// pend counts the completions posted to the helper warp instead, and there is nothing to flush)
__device__ __forceinline__ void flush(const Params& p, int& pend) {
  if (K10_HREL || pend == 0) return;
  const int tid = threadIdx.x, wg = tid >> 7;
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if ((tid & 127) == 0) red_release(p.flags + pend - 1, 1);
  pend = 0;
}

// K10_HREL: every consumer warp posts the item's completion (flags index, increment) once its epilogue stores are
// issued; the helper warp releases it at gpu scope once all 16 warps posted. The release has to wait for those
// stores to be acknowledged (~1000 cycles under the weight stream), which stalled a consumer warpgroup per item.
// Ordering: the warp's stores -> __syncwarp -> lane 0's mbarrier arrive (release, CTA) -> the helper's wait
// (acquire, CTA) -> its red.release.gpu (cumulative), as the bar.sync + red.release of flush().
__device__ __forceinline__ void hpost(Smem& S, int& nc, int idx, int inc) {
  const int k = nc & (CQ - 1);
  if (nc >= CQ) mbar_wait(S.cempty + k, (uint32_t)(nc / CQ - 1) & 1u);
  __syncwarp();
  const unsigned lane0 = (threadIdx.x & 31) == 0;  // predicated, no branch (keeps the stage loops uniform)
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q st.shared.v2.s32 [%0], {%1, %2};\n"
               " @q mbarrier.arrive.shared::cta.b64 _, [%4];\n}\n"
               ::"r"(smem_u32(&S.cq[k])), "r"(idx), "r"(inc), "r"(lane0), "r"(smem_u32(S.cfull + k)) : "memory");
  ++nc;
}
__device__ void helper(Params p, Smem& S) {
  if ((threadIdx.x & 31) != 0) return;
  gen_view(p, S.gen);
#pragma unroll 1
  for (int n = 0;; ++n) {
    const int k = n & (CQ - 1);
    mbar_wait(S.cfull + k, (uint32_t)(n / CQ) & 1u);
    const int cx = reinterpret_cast<volatile int*>(&S.cq[k])[0], cy = reinterpret_cast<volatile int*>(&S.cq[k])[1];
    if (cx < 0) break;
    red_release(p.flags + cx, cy);
    mbar_arrive1(S.cempty + k);
  }
}

// one item on NTT n-tiles: W13 / W2 full unit (16 stages, warpgroup = 64 rows) or W2 quarter (Q: 4 stages,
// warpgroup = K quarter of the same 64 rows, x sub-slice per warpgroup, partials summed by warpgroup red_wg).
// More than 8 n-tiles (K10_FTMAX): 32 half stages (K columns 0..127, 128..255 of a stage: their own weight and x
// slots; an x slot holds 32 KB, a 96-token K stage 48 KB)
// RT (9-16-token class, K26): the kind (0 W13 unit, 1 W2 unit, 2 W2 quarter) at run time instead (PB / Q unused), so
// that every item of one n-tile count runs the same code: a CTA's first W2 item no longer starts on cold code (its
// first quarter item took 9-11 us instead of 4.4 at the A -> C switch, where ~108 CTAs start quarter items at once)
template <bool PB, int NTT, bool Q, bool RT = false, bool SMC = false>
__device__ __forceinline__ void seg(const Params& p, Smem& S, unsigned char* ring, int j, int u, int red_n, int& seq,
                                    int& pend, int kind = 0) {
  static_assert(!Q || (PB && NTT == 1), "quarter items: W2, one n-tile");
  static_assert(!RT || (!PB && !Q && NTT <= 4), "RT: one to four n-tiles, the kind at run time");
  // warp index through a shuffle: ptxas keeps the warp-derived addressing in uniform registers (as WGS OKC_UWARP)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  const bool pb = RT ? kind != 0 : PB, q = RT ? kind == 2 : Q;
  const int nst = q ? 4 : 16;
  constexpr int KFCI = SMC ? K10S_FCI : K10_FCI;
  constexpr bool KCHO = SMC ? K10S_CHO : K10_CHO;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + NS * UB) + (q ? wg * 4096 : 0);
  float d[NTT > 8 ? NTT : 8][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas)
  // narrow jobs on mma.sync (B fragments by ldmatrix from the x slot), wider ones on RS wgmma
  constexpr bool SYNC_MMA = NTT <= K10_SYNCN;
  constexpr bool DODD = NTT == 1;  // one n-tile: the odd k16 steps into a second accumulator (two MMA chains)
  float dodd[1][4];
  if constexpr (SYNC_MMA) {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) d[nt][q] = 0.f;
    if constexpr (DODD) {
#pragma unroll
      for (int q = 0; q < 4; ++q) dodd[0][q] = 0.f;
    }
  }
  constexpr int GS = SYNC_MMA ? 2 : K10_GS;
  // K10_WD 2: four A banks and wait_group 2 after every commit (up to three groups in flight) for wgmma jobs of at
  // most K10_WDMAX n-tiles; else pair retire (three banks, wait_group 1 after every second commit)
  constexpr bool DEEP = !SYNC_MMA && GS == 2 && K10_WD == 2 && NTT <= K10_WDMAX;
  constexpr bool PAIR_RETIRE = !SYNC_MMA && GS == 2 && !DEEP;
  constexpr int ABANKS = DEEP ? 4 : PAIR_RETIRE ? 3 : 2;
  static_assert(!(PAIR_RETIRE || DEEP) || (16 / GS) % 4 == 0, "A-bank schedule must survive stage boundaries");
  constexpr bool HALF = NTT > 8;
  static_assert(!HALF || (PAIR_RETIRE && NTT <= 12), "half stages: pair retire (4 commit groups each), <= 12 n-tiles");
  uint32_t af[ABANKS][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc_sw128(xring_s);
  const unsigned char* pc0 = ring + wg * PIECE;
  // K10_FWS (large class): a wide item's weights are 16 full stages, one slot read by both half stages (wseq: the
  // weight ring position; seq counts the x positions, two per stage, plus the x producer's two dummies at the end)
  constexpr bool FW2 = HALF && K10_FWS && !SMC;
  int wseq = seq;
  auto stage = [&](auto first, auto half) {
    constexpr bool FIRST = decltype(first)::value;
    constexpr int H = decltype(half)::value;
    constexpr int LG0 = HALF ? 2 * H : 0, LGE = HALF ? LG0 + 2 : 4;  // K groups of 64 (global)
    const int wq = FW2 ? wseq : seq;
    const int ws = wq % NS, xs = seq % NX;
    if constexpr (!FW2 || H == 0) mbar_wait(S.wfull + ws, (uint32_t)(wq / NS) & 1u);
    const unsigned char* pc = pc0 + ws * UB;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + ((LG0 * 4 + wp) * 32 + lane) * 16);
    uint32_t scn = *reinterpret_cast<const uint16_t*>(pc + 8192 + ((LG0 * 4 + wp) * 32 + lane) * 2);
#pragma unroll
    for (int lg = LG0; lg < LGE; ++lg) {
      const uint4 cwg = cwn;
      // rows g / g + 8's scale bytes (Marlin's e5m3 code of s * 2^7) -> bf16x2 of s * 2^64, exact for every s > 0
      const uint32_t sgp = __byte_perm(scn, 0u, 0x4140u) * k16c + 0x54805480u;
      if (lg < LGE - 1) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        scn = *reinterpret_cast<const uint16_t*>(pc + 8192 + (((lg + 1) * 4 + wp) * 32 + lane) * 2);
      }
      if (lg == LGE - 1 && (!FW2 || H == 1)) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (lane == 0) mbar_arrive1(S.wempty + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = (lg - LG0) * (4 / GS) + h;
        const int ab = DEEP ? (ci & 3) : PAIR_RETIRE ? ((ci & 1) ? 1 + ((ci >> 1) & 1) : 0) : (ci & 1);
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          af[ab][jj][0] = bmul2l(r0, sgp); af[ab][jj][1] = bmul2h(r1, sgp);
          af[ab][jj][2] = bmul2l(r2, sgp); af[ab][jj][3] = bmul2h(r3, sgp);
        }
        if (ci == 0) mbar_wait(S.xfull + xs, (uint32_t)(seq / NX) & 1u);
        if constexpr (!SYNC_MMA) wg_fence();
        uint32_t bp[SYNC_MMA ? NTT : 1][4];
        if constexpr (SYNC_MMA) {
          const int row = lane & 7, matrix = lane >> 3;
#pragma unroll
          for (int nt = 0; nt < NTT; ++nt) {
            const uint32_t off = (lg * NTT + nt) * 1024 + row * 128 + ((h * 4 + matrix) ^ row) * 16;
            const uint32_t addr = xring_s + xs * XS + off;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(bp[nt][0]), "=r"(bp[nt][1]), "=r"(bp[nt][2]), "=r"(bp[nt][3]) : "r"(addr) : "memory");
          }
        }
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if constexpr (SYNC_MMA) {
#pragma unroll
            for (int nt = 0; nt < NTT; ++nt)
              mma_bf16(DODD && jj ? dodd[0] : d[nt], af[ab][jj][0], af[ab][jj][1], af[ab][jj][2], af[ab][jj][3],
                       bp[nt][2 * jj], bp[nt][2 * jj + 1]);
          } else {
            if (FIRST && ci == 0 && jj == 0)
              WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
            else
              WGSMMA<NTT>::mma(d, af[ab][jj][0], af[ab][jj][1], af[ab][jj][2], af[ab][jj][3],
                               xd + (uint64_t)((lg - LG0) * NTT * 64 + (h * GS + jj) * 2));
          }
        }
        if constexpr (!SYNC_MMA) {
          wg_commit();
          if constexpr (DEEP) {
            wg_wait<2>();
          } else if constexpr (PAIR_RETIRE) {
            if (ci & 1) wg_wait<1>();
          } else {
            wg_wait<1>();
          }
        }
        if (ci == (PAIR_RETIRE || DEEP ? 1 : 0)) {
          if (prev >= 0) {
            if constexpr (SYNC_MMA) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            if (lane == 0) mbar_arrive1(S.xempty + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == KFCI && pend) flush(p, pend);
      }
    }
    prev = xs;
    ++seq;
    if (FW2 && H == 1) ++wseq;
  };
  // the epilogue's scales (global loads): issued at the item start with K10_EPF
  const int r16 = q ? u * 4 + wp : u * 16 + wg * 4 + wp;
  float esc0 = 0.f, esc1 = 0.f;
  if (K10_EPF) {
    if (pb) epi_scales<true>(p, S, j, r16, esc0, esc1);
    else epi_scales<false>(p, S, j, r16, esc0, esc1);
  }
  stage(std::true_type{}, std::integral_constant<int, 0>{});
  if constexpr (HALF) stage(std::false_type{}, std::integral_constant<int, 1>{});
#pragma unroll 1
  for (int st = 1; st < nst; ++st) {
    stage(std::false_type{}, std::integral_constant<int, 0>{});
    if constexpr (HALF) stage(std::false_type{}, std::integral_constant<int, 1>{});
  }
  if constexpr (!SYNC_MMA) wg_wait<0>();
  else {
    if constexpr (DODD) {
#pragma unroll
      for (int q = 0; q < 4; ++q) d[0][q] += dodd[0][q];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (lane == 0 && prev >= 0) mbar_arrive1(S.xempty + prev);
  if constexpr (FW2) {
#pragma unroll
    for (int dd = 0; dd < 2; ++dd) {  // the x producer's two dummy positions (no bytes)
      const int xs = seq % NX;
      mbar_wait(S.xfull + xs, (uint32_t)(seq / NX) & 1u);
      if (lane == 0) mbar_arrive1(S.xempty + xs);
      ++seq;
    }
  }
  if constexpr (Q || RT) if (q) {
    // the three other warpgroups' partials in slots by warpgroup order; the reducer sums warpgroups 0..3 in order
    // (the result does not depend on which warpgroup reduces). K10_CHO: handed over through mbarriers (rfull: the 12
    // writer warps, rempty: the 4 reducer warps), so only the reducer waits; else one CTA-wide barrier per item.
    const int red_wg = red_n & 3;
    if (wg != red_wg) {
      if (KCHO && red_n > 0) mbar_wait(&S.rempty, (uint32_t)(red_n - 1) & 1u);
      *reinterpret_cast<float4*>(&S.red[wg - (wg > red_wg)][wt * 4]) = make_float4(d[0][0], d[0][1], d[0][2], d[0][3]);
      if (KCHO) {
        __syncwarp();
        if (lane == 0) mbar_arrive1(&S.rfull);
      }
    }
    if (!KCHO) asm volatile("bar.sync 9, %0;\n" ::"n"(NTC) : "memory");
    if (wg == red_wg) {
      if (KCHO) mbar_wait(&S.rfull, (uint32_t)red_n & 1u);
      float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float4 v = make_float4(d[0][0], d[0][1], d[0][2], d[0][3]);
        if (k != red_wg) v = *reinterpret_cast<const float4*>(&S.red[k - (k > red_wg)][wt * 4]);
        s[0] += v.x; s[1] += v.y; s[2] += v.z; s[3] += v.w;
      }
      if (KCHO) {
        __syncwarp();
        if (lane == 0) mbar_arrive1(&S.rempty);
      }
      if (!K10_EPF) epi_scales<true>(p, S, j, r16, esc0, esc1);
      epi_tile<true, !SMC, SMC && K10S_FPS && (K10S_FPS == 1 || !RT)>(p, S, j, r16, 0, s, esc0, esc1);
      if (!K10_HREL) pend = 1 + j;
    }
    if (K10_HREL) hpost(S, pend, j, 1);  // one warpgroup's rows: +1 (64 quarter items = done)
    return;
  }
  if (!K10_EPF) {
    if (pb) epi_scales<true>(p, S, j, r16, esc0, esc1);
    else epi_scales<false>(p, S, j, r16, esc0, esc1);
  }
  if (pb) {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) epi_tile<true, !SMC, SMC && K10S_FPS && (K10S_FPS == 1 || !RT)>(p, S, j, r16, nt, d[nt], esc0, esc1);
  } else {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) epi_tile<false, !SMC>(p, S, j, r16, nt, d[nt], esc0, esc1);
  }
  if (K10_HREL) hpost(S, pend, pb ? j : JMAX + j * 16 + (u >> 1), 4);  // four warpgroups' rows: +4
  else pend = 1 + (pb ? j : JMAX + j * 16 + (u >> 1));
}

__device__ __forceinline__ int pop(const Params& p, Smem& S, int& n) {
  mbar_wait(S.ffull + (n & (FD - 1)), (uint32_t)(n / FD) & 1u);
  // broadcast lane 0's copy: the descriptor is then provably warp-uniform, so the item loops' control flow and the
  // stage addressing stay in uniform registers (a plain shared load would leave them per-thread)
  const int d = __shfl_sync(0xffffffffu, *reinterpret_cast<volatile int*>(&S.fifo[n & (FD - 1)]), 0);
  ++n;
  return d;
}
__device__ __forceinline__ int kind_of(int desc) { return desc < 0 ? 3 : desc >> 24; }

// SMALL with K10S_W4: launches of at most K10S_MAXM tokens have jobs of at most K10S_MAXM tokens (topk ids are distinct
// per token), so the small kernel holds only widths 1..4 (18k -> 10k SASS instructions; in-layer nsys: no change)
template <bool SMALL, bool PB>
__device__ __forceinline__ void run_full(const Params& p, Smem& S, unsigned char* ring, int desc, int& seq, int& pend) {
  const int j = (desc >> 8) & JMASK, u = desc & 0xFF;
  if constexpr (SMALL && K10S_W4) {
    static_assert(K10S_MAXM <= 32, "small class: n-tile widths 1..4");
    switch (ntiles<false>(S.jC[j])) {
      case 1: seg<PB, 1, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 2: seg<PB, 2, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 3: seg<PB, 3, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      default: seg<PB, 4, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
    }
  } else if constexpr (SMALL || FTX == FT) {  // (the small classes' jobs: at most 32 tokens; K10_FTMAX: large class)
    switch (ntiles<false>(S.jC[j])) {
      case 1: seg<PB, 1, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 2: seg<PB, 2, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 3: seg<PB, 3, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 4: seg<PB, 4, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 5: seg<PB, 5, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 6: seg<PB, 6, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 7: seg<PB, 7, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      default: seg<PB, 8, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
    }
  } else {
    switch (ntiles<true>(S.jC[j])) {
      case 1: seg<PB, 1, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 2: seg<PB, 2, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 3: seg<PB, 3, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 4: seg<PB, 4, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 5: seg<PB, 5, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 6: seg<PB, 6, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 7: seg<PB, 7, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 8: seg<PB, 8, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      case 10: seg<PB, 10, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;
      default: seg<PB, FTX / 8, false, false, SMALL>(p, S, ring, j, u, 0, seq, pend); break;  // ntiles(): an instantiated width
    }
  }
}

// one kernel per class (SMALL: launches of at most K10S_MAXM tokens; UNI: of at most 16, K26): each holds only its
// class's start-up, item loop and final pass code (in the layer, kernel code size costs time: instruction fetches miss
// to DRAM behind the weight stream)
template <bool SMALL, bool UNI = false>
__global__ void __launch_bounds__(NTL, 1) k10_moe(Params p) {
  static_assert(!UNI || SMALL, "UNI: the small class's start-up and final pass");
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 1023) / 1024) * 1024;
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) { mbar_init(S.wfull + k, 1); mbar_init(S.wempty + k, NWC); }
    for (int k = 0; k < NX; ++k) { mbar_init(S.xfull + k, 1); mbar_init(S.xempty + k, NWC); }
    for (int k = 0; k < FD; ++k) mbar_init(S.ffull + k, 1);
    mbar_init(&S.xgo, 1);
    mbar_init(&S.fful, 1); mbar_init(&S.femp, NWC);
    for (int k = 0; k < CQ; ++k) { mbar_init(S.cfull + k, NWC); mbar_init(S.cempty + k, 1); }
    mbar_init(&S.rfull, NWC - 4); mbar_init(&S.rempty, 4);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // this launch's generation: the CTAs of launch g take tickets g * grid .. g * grid + grid - 1 (the previous
    // launch's CTAs all took theirs before it let its dependents start), before the dependency wait
    const int tk = atomicAdd(p.ctr + 4, 1);
    S.gen = tk / (int)gridDim.x;
    S.rank = tk - S.gen * (int)gridDim.x;  // this CTA's start order within its launch
  }
  // small class (K10S_EARLY): routing, the next launch's zeroing and the weight stream run before the dependency
  // wait (weights are constant; the ids must be complete when the grid starts); the consumers wait before the gather
  constexpr bool early = K10S_EARLY && SMALL;
  // large classes (K10_PREW): only the consumers wait, after the register split
  constexpr bool cwait = K10_PREW && !SMALL;
  if constexpr (!cwait) {
    if (!early) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
  if (tid >= NTC) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid < NTC + 64) {
      asm volatile("bar.sync 2, %0;\n" ::"n"(NTB2) : "memory");  // the job tables (and S.gen) are ready
      gen_view(p, S.gen);
      if (tid < NTC + 32) wprod<SMALL>(p, S, ring);
      else xprod<SMALL>(p, S, ring);
    } else if (K10_HREL && tid < NTC + 96) {
      asm volatile("bar.sync 2, %0;\n" ::"n"(NTB2) : "memory");
      helper(p, S);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(K10_CREG) : "memory");
  if constexpr (cwait) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
  route<SMALL>(p, S, ring);
  {  // the next launch's copy (this launch never touches it): item / token counters, flags, xready
    const int og = (S.gen + 1) & 1;
    if (blockIdx.x == 0 && tid < 2) p.ctr[og + 2 * tid] = 0;
    int* const of = p.flags + og * (NFLAG + JMAX);
    for (int i = blockIdx.x * NTC + tid; i < NFLAG + JMAX; i += gridDim.x * NTC) of[i] = 0;
  }
  gen_view(p, S.gen);
  if constexpr (early) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    // the CTAs exit one by one after the items (no grid barrier): the next launch's CTAs may take freed SMs now
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  }
  gather<SMALL>(p, S, ring);
  {
    int n = 0, seq = 0, nq = 0, pend = 0;
    int desc = pop(p, S, n);
    if constexpr (UNI || (SMALL && K10S_UNI32)) {
      // launches of at most 16 tokens (jobs of 1-16 tokens; K10S_UNI32: also 17-32, jobs of 1-32 tokens): one item
      // loop over all parts, every item of one n-tile count on the same seg RT code (jobs of more than 8 tokens run
      // their W2 as full units)
      static_assert(K10_HREL, "UNI: completions released by the helper warp (no flush between the parts)");
#pragma unroll 1
      while (desc != END) {
        const int kind = desc >> 24, j = (desc >> 8) & JMASK, u = desc & 0xFF;
        if constexpr (UNI) {
          if (S.jC[j] <= 8) seg<false, 1, false, true, true>(p, S, ring, j, u, nq, seq, pend, kind);
          else seg<false, 2, false, true, true>(p, S, ring, j, u, nq, seq, pend, kind);
        } else {
          switch (ntiles<false>(S.jC[j])) {
            case 1: seg<false, 1, false, true, true>(p, S, ring, j, u, nq, seq, pend, kind); break;
            case 2: seg<false, 2, false, true, true>(p, S, ring, j, u, nq, seq, pend, kind); break;
            case 3: seg<false, 3, false, true, true>(p, S, ring, j, u, nq, seq, pend, kind); break;
            default: seg<false, 4, false, true, true>(p, S, ring, j, u, nq, seq, pend, kind); break;
          }
        }
        nq += kind == 2;  // (quarter items: reducer warpgroup nq & 3)
        desc = pop(p, S, n);
      }
    } else {
#pragma unroll 1
      while (kind_of(desc) == 0) { run_full<SMALL, false>(p, S, ring, desc, seq, pend); desc = pop(p, S, n); }
      flush(p, pend);  // phase B's x waits on these releases: never defer them into a W2 item
#pragma unroll 1
      while (kind_of(desc) == 1) { run_full<SMALL, true>(p, S, ring, desc, seq, pend); desc = pop(p, S, n); }
#pragma unroll 1
      while (kind_of(desc) == 2) {
        seg<true, 1, true, false, SMALL>(p, S, ring, (desc >> 8) & JMASK, desc & 0xFF, nq, seq, pend);  // reducer: warpgroup nq & 3
        ++nq;
        desc = pop(p, S, n);
      }
    }
    flush(p, pend);
    if (K10_HREL) hpost(S, pend, -1, 0);  // ends the helper's queue
  }
  if constexpr (!early) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // final: tokens claimed from ctr[2] (the next claim in flight while one is combined). Per token, threads 0..7
  // wait for their route's job and form its factor w * rsqrt(ss / HD + eps); then every thread combines 8 columns
  // over the token's local routes straight from ybuf (L2).
  // large classes: tokens with their route rows in the x slots (xprod's final-pass producer, fful / femp)
  if constexpr (!SMALL) {
    const int lane = tid & 31, warp = tid >> 5;
    const unsigned char* xring = ring + NS * UB;
#pragma unroll 1
    // K10_FWARM: one warm-up pass first (its code is cold on this SM: ~0.5 us of instruction fetches behind the last
    // token's rows): the same body on stale slot bytes, no femp arrive, no store, while the x producer claims
    for (int k = K10_FWARM ? -1 : 0;; ++k) {
      const bool warm = k < 0;
      if (!warm) mbar_wait(&S.fful, (uint32_t)k & 1u);
      const int tk = warm ? 0 : S.ftk;
      if (tk >= p.M) break;
      if (!warm) {
      }
      int fq[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) fq[s] = warm ? 0 : S.fq[s];
      const float fw = warm ? 0.f : S.fr[lane & 7];
      float4 ya[8], yb[8];
      float sq[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        sq[s] = 0.f;
        ya[s] = yb[s] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (K10_FBF || fq[s] >= 0) {  // (K10_FBF: straight-line code, zeros for the token's non-local routes)
          const uint4 raw0 = *reinterpret_cast<const uint4*>(xring + s * (HD * 2) + tid * 16);
          const uint4 raw = K10_FBF && fq[s] < 0 ? make_uint4(0u, 0u, 0u, 0u) : raw0;
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
          ya[s] = make_float4(f0.x, f0.y, f1.x, f1.y); yb[s] = make_float4(f2.x, f2.y, f3.x, f3.y);
          const float4 a = ya[s], b = yb[s];
          sq[s] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
      __syncwarp();
      asm volatile("{\n .reg .pred q;\n setp.eq.u32 q, %1, 0;\n @q mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
                   ::"r"(smem_u32(&S.femp)), "r"((unsigned)lane | (unsigned)warm) : "memory");  // this warp took the rows
      {
        const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
        float v4[4], v2[2];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v4[i] = (b4 ? sq[i + 4] : sq[i]) + __shfl_xor_sync(0xffffffffu, b4 ? sq[i] : sq[i + 4], 16);
#pragma unroll
        for (int i = 0; i < 2; ++i)
          v2[i] = (b3 ? v4[i + 2] : v4[i]) + __shfl_xor_sync(0xffffffffu, b3 ? v4[i] : v4[i + 2], 8);
        float v = (b2 ? v2[1] : v2[0]) + __shfl_xor_sync(0xffffffffu, b2 ? v2[0] : v2[1], 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (K10_FBF || (lane & 3) == 0) S.red2[warp][lane >> 2] = v;  // (FBF: the quad's lanes hold the same sum)
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
      float f = 0.f;
      if (K10_FBF || lane < 8) {  // (FBF: every lane, route lane & 7; lanes 0..7 are the ones read below)
        float s2 = 0.f;
#pragma unroll
        for (int w = 0; w < NWC; ++w) s2 += S.red2[w][K10_FBF ? (lane & 7) : lane];
        f = fw * rsqrtf(s2 * (1.f / HD) + p.eps);
      }
      float acc[8] = {};
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const float r = __shfl_sync(0xffffffffu, f, s);
        if (K10_FBF || fq[s] >= 0) {  // (FBF: a non-local route adds 0 * 0)
          const float4 a = ya[s], b = yb[s];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (!warm) {
        *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");  // (red2: the next token's sums)
    }
  } else
  // K10S_FPS (small classes): each warp combines its 256 columns of the token on its own, route by route in slot
  // order: lane 0 waits for the route's job (unless a first look found it done), then the warp loads its y chunk and
  // the route's 256 block sums of squares (the W2 epilogues' p.ssp), sums them (8 per lane, then a 5-step xor tree),
  // and adds w * rsqrt(ss / HD + eps) * y. No CTA barrier after the claim and only the route's own work after its flag
  // (the FBF pass loaded and reduced all 8 slots CTA-wide after the last flag: ~1.2-2.4 us of MoE end when ablated).
  if constexpr (SMALL && (K10S_FPS == 1 || !UNI)) {  // (K10S_FPS 2: the 17-32-token kernel only)
    static_assert(K10_EPB && K10_YBF && K10_FSS, "K10S_FPS: the movmatrix W2 epilogue, bf16 y rows");
    const int lane = tid & 31;
    if (tid == 0) S.tok = atomicAdd(p.ctr + 2, 1);
    asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
    int tk = S.tok;
    const bool fone = K10S_FONE && p.M <= (int)gridDim.x;
    float* const fj = &S.red2[0][0];  // (red2 is unused here) the routes' jobs, as float bits
    const __nv_bfloat16* const yrows = reinterpret_cast<const __nv_bfloat16*>(p.ybuf);
#pragma unroll 1
    while (tk < p.M) {
      int nxt = p.M;
      if (tid == 0 && !fone) nxt = atomicAdd(p.ctr + 2, 1);
      if (tid < 8) {
        const int q8 = pos_tab(p, S)[tk * 8 + tid];
        float w = 0.f;
        int j = 0;
        if (q8 >= 0) {
          const int e = route_eid(p, S, tk * 8 + tid);
          j = S.efirst[e] + (S.cnt[e] > ftx_of<SMALL>() ? chunk_of<SMALL>(q8 - S.off[e], S.cnt[e]) : 0);
          w = __ldg(p.topk_w + tk * 8 + tid);
        }
        S.fq[tid] = q8;
        S.fr[tid] = w;
        fj[tid] = __int_as_float(j);
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
      // first look (lanes 0..7 of every warp): the routes already done need no wait in the loop
      const int ql = S.fq[lane & 7];
      const unsigned done0 = __ballot_sync(0xffffffffu, lane < 8 && ql >= 0 && ld_acquire(p.flags + __float_as_int(fj[lane & 7])) >= 64);
      float acc[8] = {};
#pragma unroll 1
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.fq[sl];
        if (q < 0) continue;
        if (!((done0 >> sl) & 1u) && lane == 0) {
          const int j = __float_as_int(fj[sl]);
          while (ld_acquire(p.flags + j) < 64) __nanosleep(32);
        }
        __syncwarp();
        const float4* sp = reinterpret_cast<const float4*>(p.ssp + (size_t)q * (HD / 16) + lane * 8);
        const float4 p0 = __ldcg(sp), p1 = __ldcg(sp + 1);
        const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(yrows + (size_t)q * HD + tid * 8));
        float ss = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
        const float f = S.fr[sl] * rsqrtf(ss * (1.f / HD) + p.eps);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        acc[0] += f * f0.x; acc[1] += f * f0.y; acc[2] += f * f1.x; acc[3] += f * f1.y;
        acc[4] += f * f2.x; acc[5] += f * f2.y; acc[6] += f * f3.x; acc[7] += f * f3.y;
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      if (tid == 0) S.tok = nxt;
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");  // (S.fq / fr / fj: the next token's)
      tk = S.tok;
    }
  } else
  {
    if (tid == 0) S.tok = atomicAdd(p.ctr + 2, 1);
    asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
    int tk = S.tok;
    const bool fone = K10S_FONE && SMALL && p.M <= (int)gridDim.x;
    // K10_FWARM (with K10_FSS): a first warm-up pass of the same body (rows of ybuf row 0, no flag waits, no store) runs
    // its cold code while the token's routes may still be in flight; then the claimed token for real
    bool warm = K10_FWARM && K10_FSS && tk < p.M;
#pragma unroll 1
    while (tk < p.M) {
      int nxt = p.M;
      if (tid == 0 && !fone && !warm) nxt = atomicAdd(p.ctr + 2, 1);
      // the routes' flags first (threads 0..7, with the route weights); then every thread loads its 8 columns of
      // each route's row and the CTA sums the squares per route: lane l of each warp ends with route (l >> 2) & 7
      // (a 9-shuffle transpose-reduce), the warps' sums meet in shared memory, and lanes 0..7 of every warp form
      // the 8 factors w * rsqrt(ss / HD + eps) (no float atomics: the result does not depend on timing)
      if (tid < 8) {
        const int q8 = warm ? 0 : pos_tab(p, S)[tk * 8 + tid];
        // (K10_GTAB: the row and the expert are L2 reads there; they go out together)
        const int eb = K10_GTAB && !warm ? route_eid(p, S, tk * 8 + tid) : 0;
        float w = 0.f;
        if (q8 >= 0 && !warm) {
          const int e = K10_GTAB ? eb : route_eid(p, S, tk * 8 + tid);
          const int j = S.efirst[e] + (S.cnt[e] > ftx_of<SMALL>() ? chunk_of<SMALL>(q8 - S.off[e], S.cnt[e]) : 0);
          if (K10_FWL) w = __ldg(p.topk_w + tk * 8 + tid);  // (its round trip under the flag wait, as FINP's)
          while (ld_acquire(p.flags + j) < 64) __nanosleep(32);
          if (!K10_FWL) w = __ldg(p.topk_w + tk * 8 + tid);
        }
        S.fq[tid] = q8;
        S.fr[tid] = w;
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
      const int lane = tid & 31, warp = tid >> 5;
      float4 ya[8], yb[8];
      float sq[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int q = S.fq[s];
        sq[s] = 0.f;
        if (K10_FBF && K10_YBF) {
          // K10_FBF: straight-line code (a predicated load, zeros for the token's non-local routes): this code runs
          // once per SM, at the end, cold; every taken branch into it waited an L2 round trip for its instructions
          const uint4 raw = ldcg_if(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)max(q, 0) * HD + tid * 8,
                                    q >= 0);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
          ya[s] = make_float4(f0.x, f0.y, f1.x, f1.y); yb[s] = make_float4(f2.x, f2.y, f3.x, f3.y);
          const float4 a = ya[s], b = yb[s];
          sq[s] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        } else if (q >= 0) {
          if (K10_YBF) {
            const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) +
                                                                    (size_t)q * HD + tid * 8));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            ya[s] = make_float4(f0.x, f0.y, f1.x, f1.y); yb[s] = make_float4(f2.x, f2.y, f3.x, f3.y);
          } else {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + tid * 8);
            ya[s] = __ldcg(src); yb[s] = __ldcg(src + 1);
          }
          const float4 a = ya[s], b = yb[s];
          sq[s] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
      {
        const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
        float v4[4], v2[2];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v4[i] = (b4 ? sq[i + 4] : sq[i]) + __shfl_xor_sync(0xffffffffu, b4 ? sq[i] : sq[i + 4], 16);
#pragma unroll
        for (int i = 0; i < 2; ++i)
          v2[i] = (b3 ? v4[i + 2] : v4[i]) + __shfl_xor_sync(0xffffffffu, b3 ? v4[i] : v4[i + 2], 8);
        float v = (b2 ? v2[1] : v2[0]) + __shfl_xor_sync(0xffffffffu, b2 ? v2[0] : v2[1], 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (K10_FBF || (lane & 3) == 0) S.red2[warp][lane >> 2] = v;  // (FBF: the quad's lanes hold the same sum)
      }
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
      float f = 0.f;
      if (K10_FBF) {  // every lane: the factor of route lane & 7 (lanes 0..7 are the ones read below)
        float s2 = 0.f;
#pragma unroll
        for (int w = 0; w < NWC; ++w) s2 += S.red2[w][lane & 7];
        f = S.fr[lane & 7] * rsqrtf(s2 * (1.f / HD) + p.eps);
      } else if (lane < 8) {
        float s2 = 0.f;
#pragma unroll
        for (int w = 0; w < NWC; ++w) s2 += S.red2[w][lane];
        f = S.fr[lane] * rsqrtf(s2 * (1.f / HD) + p.eps);
      }
      float acc[8] = {};
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const float r = __shfl_sync(0xffffffffu, f, s);
        if (K10_FBF || S.fq[s] >= 0) {  // (FBF: a non-local route adds 0 * 0)
          const float4 a = ya[s], b = yb[s];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (!warm) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      if (tid == 0) S.tok = warm ? tk : nxt;
      asm volatile("bar.sync 1, %0;\n" ::"n"(NTC) : "memory");
      tk = S.tok;
      warm = false;
    }
  }
}

template __global__ void k10_moe<true, true>(Params);
template __global__ void k10_moe<true, false>(Params);
template __global__ void k10_moe<false, false>(Params);

// Prefill: one slab of every expert's operands as BF16 rows [E][rows][K] for the grouped GEMM, with Marlin's values
// (E2M1 * 2^-126 times the scale byte decoded as (b & 128) << 7 | (b & 127) << 4, i.e. scale * 2^7, by
// mul.rn.bf16x2). A slab is 8 units (2048 rows); W13's (GATED) slab s holds inter columns
// 1024 s .. 1024 s + 1023. PAIRED interleaves each gate/up pair for the fused GEMM epilogue;
// otherwise the gate rows precede the up rows. A CTA expands one 64-row piece over all 16
// stages through a shared tile, then stores whole 512 B row pieces in either layout.
template <bool GATED, bool PAIRED = false, bool WINDOWED = false>
__global__ void __launch_bounds__(512) expand_slab(const unsigned char* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                   int slab, int64_t expert_bytes, const int32_t* bounds) {
  if constexpr (WINDOWED) {
    if (bounds[0] == bounds[1]) return;
  }
  constexpr int TROW = 256 + 8;  // tile row: one stage's 256 K columns (+ 16 B against bank conflicts)
  __shared__ __align__(16) __nv_bfloat16 tile[64 * TROW];
  __shared__ int rows[64];
  const int tid = threadIdx.x, grp = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int ub = slab * 8 + (blockIdx.x >> 2), q = blockIdx.x & 3, e = blockIdx.y;
  if (tid < 64) {  // the output row of tile row r = 16 w + 8 h + g
    const int rb = ub * 16 + q * 4 + (tid >> 4), h = (tid >> 3) & 1, gg = tid & 7;
    if constexpr (GATED) {
      const int lc = rb * 8 + gg, c = (lc & ~63) | ((lc & 56) >> 2) | ((lc & 6) << 3) | (lc & 1);
      const int col = c - slab * 1024;
      rows[tid] = PAIRED ? 2 * col + h : col + h * 1024;
    } else {
      rows[tid] = rb * 16 + h * 8 + gg - slab * 2048;
    }
  }
  const unsigned char* base = w + e * expert_bytes + (size_t)ub * 16 * UB + q * PIECE;
  __nv_bfloat16* t0 = tile + (warp * 16 + g) * TROW + grp * 64 + t * 16;
  __nv_bfloat16* t1 = t0 + 8 * TROW;
  __nv_bfloat16* dst = out + (size_t)e * 2048 * HD;
  uint4 cw[16];
  uint32_t sb[16];
#pragma unroll
  for (int st = 0; st < 16; ++st) {  // every stage's loads first
    const unsigned char* piece = base + (size_t)st * UB;
    cw[st] = __ldg(reinterpret_cast<const uint4*>(piece + (((grp * 4 + warp) * 32 + lane) * 16)));
    sb[st] = __ldg(reinterpret_cast<const uint16_t*>(piece + 8192 + (((grp * 4 + warp) * 8 + g) * 4 + t) * 2));
  }
#pragma unroll
  for (int st = 0; st < 16; ++st) {
    const uint32_t s0 = ((sb[st] & 0x80u) << 7) | ((sb[st] & 0x7Fu) << 4);
    const uint32_t s1 = ((sb[st] & 0x8000u) >> 1) | ((sb[st] & 0x7F00u) >> 4);
    const uint32_t lo = s0 | (s0 << 16), hi = s1 | (s1 << 16);
    uint32_t row0[8], row1[8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t r0, r1, r2, r3;
      dq4(s == 0 ? cw[st].x : s == 1 ? cw[st].y : s == 2 ? cw[st].z : cw[st].w, r0, r1, r2, r3);
      asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(row0[2 * s]) : "r"(r0), "r"(lo));
      asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(row0[2 * s + 1]) : "r"(r2), "r"(lo));
      asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(row1[2 * s]) : "r"(r1), "r"(hi));
      asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(row1[2 * s + 1]) : "r"(r3), "r"(hi));
    }
    __syncthreads();  // the previous stage's tile is stored
    reinterpret_cast<uint4*>(t0)[0] = make_uint4(row0[0], row0[1], row0[2], row0[3]);
    reinterpret_cast<uint4*>(t0)[1] = make_uint4(row0[4], row0[5], row0[6], row0[7]);
    reinterpret_cast<uint4*>(t1)[0] = make_uint4(row1[0], row1[1], row1[2], row1[3]);
    reinterpret_cast<uint4*>(t1)[1] = make_uint4(row1[4], row1[5], row1[6], row1[7]);
    __syncthreads();
    const int k = (st >> 1) * 512 + (st & 1) * 256;
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // 64 rows x 32 chunks of 16 B: consecutive threads, consecutive chunks of a row
      const int c = tid + 512 * j, r = c >> 5, col = (c & 31) * 8;
      *reinterpret_cast<uint4*>(dst + (size_t)rows[r] * HD + k + col) =
          *reinterpret_cast<const uint4*>(tile + r * TROW + col);
    }
  }
}

}  // namespace K10_VARIANT
}  // namespace k10

namespace sglang {

struct K10_ENTRY {
  // w13 / w2: the experts' unit copies (uint8 [E, 2I / 256 or H / 256 units x 16 stages x UB]); gs13 / gs2: the
  // per-expert global scales (FP32 [E]); norm_w: the post-expert norm's effective weight (BF16 [H]); ids: the
  // router's local expert per route (-1: another rank's); flags / ybuf / xbuf: the scratch of k10_scratch_sizes().
  static void
  run(tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView gs13,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView topk_w,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView flags,
      tvm::ffi::TensorView ybuf,
      tvm::ffi::TensorView xbuf,
      double eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_local_experts"};
    auto NF = SymbolicSize{"flag_words"};
    auto NY = SymbolicSize{"ybuf_floats"};
    auto NB = SymbolicSize{"xbuf_elems"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, k10::HD}).with_strides({k10::HD, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M, k10::HD}).with_strides({k10::HD, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({M, 8}).with_strides({8, 1}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({M, 8}).with_strides({8, 1}).with_dtype<float>().with_device(device).verify(topk_w);
    TensorMatcher({E, 2 * k10::ID / 256 * 16 * k10::UB}).with_dtype<uint8_t>().with_device(device).verify(w13);
    TensorMatcher({E, k10::HD / 256 * 16 * k10::UB}).with_dtype<uint8_t>().with_device(device).verify(w2);
    TensorMatcher({E}).with_dtype<float>().with_device(device).verify(gs13);
    TensorMatcher({E}).with_dtype<float>().with_device(device).verify(gs2);
    TensorMatcher({k10::HD}).with_dtype<bf16_t>().with_device(device).verify(norm_w);
    TensorMatcher({NF}).with_dtype<int32_t>().with_device(device).verify(flags);
    TensorMatcher({NY}).with_dtype<float>().with_device(device).verify(ybuf);
    TensorMatcher({NB}).with_dtype<bf16_t>().with_device(device).verify(xbuf);
    const int m = static_cast<int>(M.unwrap());
    RuntimeCheck(m >= 1 && m <= k10::MMAX && E.unwrap() <= 32, "K10 MoE: too many tokens or local experts");
    RuntimeCheck(!K10_BIG || m > k10::K10S_MAXM, "K10 MoE: the large build runs the large class only");
    RuntimeCheck(NF.unwrap() >= 8 + 2 * (k10::NFLAG + k10::JMAX), "K10 MoE: flag scratch too small");
    // (the large class keeps bf16 y rows only; the small classes' block sums of squares follow them)
    RuntimeCheck(NY.unwrap() >= int64_t{k10::EMAX} * k10::HD / (K10_BIG ? 2 : 1) + (K10_BIG ? 0 : 2 * k10::EMAX),
                 "K10 MoE: ybuf scratch too small");
    RuntimeCheck(NB.unwrap() >= int64_t{2} * k10::XROWS * k10::HD, "K10 MoE: xbuf scratch too small");
    RuntimeCheck(reinterpret_cast<uintptr_t>(ids.data_ptr()) % 16 == 0, "K10 MoE: topk ids must be 16-byte aligned");

    k10::Params p{};
    p.wAs = static_cast<const unsigned char*>(w13.data_ptr());
    p.wBs = static_cast<const unsigned char*>(w2.data_ptr());
    p.gsA = static_cast<const float*>(gs13.data_ptr());
    p.gsB = static_cast<const float*>(gs2.data_ptr());
    p.normw = static_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int*>(ids.data_ptr());
    p.topk_w = static_cast<const float*>(topk_w.data_ptr());
    p.M = m;
    p.lo = 0;
    p.nloc = static_cast<int>(E.unwrap());
    p.eps = static_cast<float>(eps);
    int* ib = static_cast<int*>(flags.data_ptr());
    p.ctr = ib;  // copy 0; each launch picks its generation's copy
    p.flags = ib + 8;
    p.xready = ib + 8 + k10::NFLAG;
    p.ybuf = static_cast<float*>(ybuf.data_ptr());
    p.ssp = p.ybuf + int64_t{k10::EMAX} * k10::HD / 2;  // the small classes' block sums of squares (bf16 rows below)
    p.xA = static_cast<__nv_bfloat16*>(xbuf.data_ptr());
    p.xB = p.xA + int64_t{k10::XROWS} * k10::HD;
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.zero = 0;

    const DLDevice dev = device.unwrap();
    const size_t smem = ((sizeof(k10::Smem) + 1023) / 1024) * 1024 + size_t{k10::NS} * k10::UB +
                        size_t{k10::NX} * k10::XS;
    static int grid = 0;  // every persistent CTA must be resident: one per SM
    if (grid == 0) {
      int sms = 0;
      RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev.device_id));
      auto setup = [&](auto kern) {
        int resident = 0;
        RuntimeDeviceCheck(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, k10::NTL, smem));
        RuntimeCheck(resident >= 1, "K10 MoE: a CTA does not fit on an SM");
      };
      if constexpr (!K10_BIG) {
        setup(k10::k10_moe<true, true>);
        setup(k10::k10_moe<true, false>);
      }
      setup(k10::k10_moe<false, false>);
      grid = sms;
    }
    // (K10_GTAB: each CTA's route-slot rows follow both flag copies)
    RuntimeCheck(NF.unwrap() >= 8 + 2 * (k10::NFLAG + k10::JMAX) + int64_t{grid} * k10::TBLB / 4,
                 "K10 MoE: flag scratch too small for the route tables");
    p.tbl = reinterpret_cast<unsigned char*>(ib + 8 + 2 * (k10::NFLAG + k10::JMAX));
    auto launch = LaunchKernel(grid, k10::NTL, dev, smem);
    if (!K10_BIG && m <= 16) {
      launch(k10::k10_moe<true, true>, p);
    } else if (!K10_BIG && m <= k10::K10S_MAXM) {
      launch(k10::k10_moe<true, false>, p);
    } else {
      launch(k10::k10_moe<false, false>, p);
    }
  }

  // w: one weight copy (uint8 [E, bytes]); out: BF16 [E, 2048, K] operand rows of slab `slab`.
  template <bool Windowed>
  static void expand_impl(tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t slab, bool gated, bool paired, const int32_t* bounds) {
    using namespace host;
    auto E = SymbolicSize{"num_local_experts"};
    auto NB = SymbolicSize{"expert_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({E, NB}).with_dtype<uint8_t>().with_device(device).verify(w);
    TensorMatcher({E, 2048, k10::HD}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int units = static_cast<int>(NB.unwrap() / (16 * k10::UB));
    RuntimeCheck(NB.unwrap() == int64_t{units} * 16 * k10::UB && slab >= 0 && (slab + 1) * 8 <= units,
                 "K10 expand: slab outside the weight copy");
    RuntimeCheck(!paired || gated, "K10 expand: paired layout requires gate/up weights");
    const dim3 grid(8 * 4, static_cast<unsigned>(E.unwrap()));  // the slab's 8 units x 4 pieces, per expert
    if (paired) {
      LaunchKernel(grid, 512, device.unwrap())(k10::expand_slab<true, true, Windowed>,
                                              static_cast<const unsigned char*>(w.data_ptr()),
                                              static_cast<__nv_bfloat16*>(out.data_ptr()), int(slab), NB.unwrap(), bounds);
    } else if (gated) {
      LaunchKernel(grid, 512, device.unwrap())(k10::expand_slab<true, false, Windowed>, static_cast<const unsigned char*>(w.data_ptr()),
                                              static_cast<__nv_bfloat16*>(out.data_ptr()), int(slab), NB.unwrap(), bounds);
    } else {
      LaunchKernel(grid, 512, device.unwrap())(k10::expand_slab<false, false, Windowed>, static_cast<const unsigned char*>(w.data_ptr()),
                                              static_cast<__nv_bfloat16*>(out.data_ptr()), int(slab), NB.unwrap(), bounds);
    }
  }

  static void expand(tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t slab, bool gated, bool paired) {
    expand_impl<false>(w, out, slab, gated, paired, nullptr);
  }

  static void expand_window(tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t slab, bool gated, bool paired,
                            tvm::ffi::TensorView bounds) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).verify(bounds);
    RuntimeCheck(bounds.device().device_id == w.device().device_id, "K10 window bounds must be on the weight device");
    expand_impl<true>(w, out, slab, gated, paired, static_cast<const int32_t*>(bounds.data_ptr()));
  }
};

}  // namespace sglang
