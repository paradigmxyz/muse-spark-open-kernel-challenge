// Dense BF16 projections at 33..256 tokens on Hopper, from the same lossless 12-bit weight code as bf16_cw.cuh.
//
// Derived from adrian's Muse Spark open kernels (Apache-2.0), muse_bf16_proj. Changes: the kernel-track w12 kernel
// moved into an SGLang JIT header; host side takes TVM FFI tensors and the caller's stream; a token-split mode (TS,
// configs 4..7) for 129..256 tokens on the same encoded streams.
// Changes (row 27, 2026-11-18): the SPLIT configs (1, 3) run 8 stages instead of 9. With SPLIT the warpgroups take
// alternate steps, so an odd stage count hands a slot's successive fills to alternate warpgroups, and a warpgroup's
// try_wait.parity on round r passes at once while round r - 1 (the other warpgroup's fill) is still landing (parity
// aliasing). It then releases the slot early and the producer arrives twice in one full-barrier phase
// (CUDBG_EXCEPTION_WARP_ARRIVE, the serving 'unspecified launch failure'). With an even count every slot belongs to
// one warpgroup, whose own wait on round r - 1 precedes its wait on round r.
//
// Each CTA streams 64-row chunks of the 12-bit weight (nch per stage) over its part of K, decodes them in registers
// into RS wgmma m64n128k16 A operands (tokens are the B operand), restores the rare out-of-window exponents from
// per-lane (or per-warp) escape records, and the K parts of a tile are added inside a cluster.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {
namespace bf16_w12 {


constexpr int kChunk = 6144;   // cw: 12-bit bytes per (64-row tile, k64 block)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_release(uint32_t bar) {   // this thread's LDS reads of the slot
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // ordered before the bulk copy that refills it
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {   // non-blocking (acquire), this thread's view
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
__device__ __forceinline__ uint32_t rotr4(uint32_t x) { return __funnelshift_r(x, x, 4); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory");
}
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0, laneid = 0;
  asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %2;\n @px mov.s32 %1, 1;\n mov.s32 %0, rx;\n}\n"
               : "+r"(laneid), "+r"(pred) : "r"(0xFFFFFFFFu));
  return pred != 0;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float a, float b, float c, float d, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ long long clk_dep(uint32_t v) {   // %clock64 once v has arrived (predicated on a test of v)
  long long t = 0;
  asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0x9E3779B9;\n @p mov.u64 %0, %%clock64;\n}" : "+l"(t) : "r"(v));
  return t;
}
__device__ __forceinline__ long long gtimer() {
  long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
  return g;
}

template <int MT> struct Rs;   // RS wgmma m64 n MT k16, A (16 rows of this warp) from registers, B = tokens
template <int MT> struct Ss;   // SS wgmma (MODE 6 diagnostic only)
template <> struct Rs<128> {
  static __device__ __forceinline__ void run(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                     "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
                     "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
                     "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
                     "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
                     "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]),
                     "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
  }
};

template <int MT, int NWG, int CS, int ST, int MODE, int TR, int KGR, int SPLIT, int OPT>
__global__ void __launch_bounds__(128 * NWG + ((OPT & 768) ? 64 : 32), 1)
w12_gemm(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const uint8_t* __restrict__ rbase,
         const uint32_t* __restrict__ recs, __nv_bfloat16* __restrict__ out, int M, int N, int K,
         long long* __restrict__ trace, float* __restrict__ scratch, unsigned long long* __restrict__ tick) {
  // SPLIT = 0: warpgroup g owns rows 64 g .. of a 64 NWG-row tile and consumes every stage.
  // SPLIT = 1: a 64-row tile; the NWG = 2 warpgroups consume alternate stages (each a full 64-row accumulator) and
  //            add their partials in shared memory at the end (warpgroup g keeps token tiles j with (j / CS) % 2 == g).
  // KGR = KG + 10 ROLE. ROLE (KG > 1, research): 0 = ticket taken after the entry barrier, 1 = ticket taken before the
  // first copy, 2 = fixed roles (the odd cluster group publishes; assumes co-residency).
  // EF (KGR / 100): the weight copies carry an L2::evict_first policy, so the re-read token slabs (and KG's scratch,
  // prefetched into L2 at entry) stay in L2 behind the 50 MB stream.
  constexpr int KG = KGR % 10, ROLE = (KGR / 10) % 10, EF = KGR / 100;
  static_assert(!SPLIT || ST % 2 == 0, "SPLIT: an odd stage count aliases barrier parity across the two warpgroups");
  // OPT (w12b): 1 = A3 (three A register sets, decode two groups ahead, wait_group 2); 2 = NOESC (diagnostic: escapes
  // ignored, wrong values where they occur); 4 = NOFENCE (diagnostic: slot release without the proxy fence);
  // 8 = EPF (no proxy fence before the staging writes into the drained ring: its last async-proxy accesses completed
  // before them, by the full-barrier waits and wgmma.wait_group 0); 16 = EPI (no proxy fence after the inbox reads: the
  // inbox is never rewritten within a launch; the proxy audit cannot tell it from a ring and flags it).
  constexpr bool A3 = (OPT & 1) != 0, NOESC = (OPT & 2) != 0, NOFENCE = (OPT & 4) != 0, EPF = (OPT & 8) != 0;
  constexpr bool EPI = (OPT & 16) != 0;
  // 32 = CMP (compact epilogue, CS 2 only): the rank's peer-owned and owned token tiles are picked by selects from
  // compile-time accumulator indices, one mapa base with constant offsets, one staging copy: about half the
  // post-mainloop code of the per-tile branches (tests whether instruction fetch behind the stream costs the tail).
  constexpr bool CMP = (OPT & 32) != 0;
  // 64 = PLE (per-lane escapes): `recs` holds each lane's own escape records of this CTA's K part, LMAX per lane, sorted
  // by k block ([part][N / 16 warps][LMAX][32 lanes], 0xFF000000 = none; prepare() refuses weights with more). A lane
  // whose next record names this k block builds its hi-byte corrections alone (divergent, rare: no vote, ballot or
  // shuffle), before the full-barrier wait, so the work overlaps the landing and the LDS latency.
  constexpr bool PLE = (OPT & 64) != 0;
  // 2048 = PLB (with PLE): the lane's first pending record is applied branch-free by selects every block; only a second
  // record of the same block takes the divergent loop
  constexpr bool PLB = (OPT & 2048) != 0;
  // 4096 = PLL (with PLE): block step + 1's corrections (step + 2 under SPLIT: the warpgroup's next block) are built
  // right after block step's wgmmas are issued, in the shadow of the wgmma wait, not between the full-barrier wait and
  // the next issue (run 6: each instruction there costs the mainloop ~4 cycles a stage)
  constexpr bool PLL = (OPT & 4096) != 0;
  // 8192 = BST: the staged BF16 rows of each owned token leave by one bulk copy (TMA, shared -> global) per token,
  // issued by one thread each, instead of 16-B thread stores (the staging writes are fenced to the async proxy first)
  constexpr bool BST = (OPT & 8192) != 0;
  static_assert(!PLL || PLE, "PLL: per-lane records");
  // w12l (paradigm-98's narrow-loop mechanism: a block's code-word LDS issued while a wgmma group reads its B operand
  // from shared memory queues behind those reads, and the decode waits for it):
  // 32768 = LB2: the code words of two consecutive blocks of this warpgroup are loaded in one burst after both full
  //         barriers, so the second block's decode does not wait for an LDS;
  // 65536 = LA: one block ahead: block i + 1's code words are loaded before block i's group is issued (behind the
  //         group in flight before it, which has finished by the time block i + 1 decodes);
  // 131072 = LW (TR builds): per-block clocks of warpgroup thread 0 into tr[20..29]: full-barrier wait, code-word wait
  //         (from ready-to-load / dec entry to the words' arrival), decode + issue, group wait + release, blocks.
  constexpr bool LB2 = (OPT & 32768) != 0, LA = (OPT & 65536) != 0, LWB = (OPT & 131072) != 0;
  static_assert(!(LB2 && LA), "one code-word schedule");
  static_assert(!LWB || TR, "LW: stamped builds");
  // 262144, 524288: copy tags, no effect (separate instances of one config, to average code placement in A/B timing)
  // 1048576 = LS (SPLIT): the warpgroup's next block's code words are loaded right after this block's group is issued,
  //   behind this group's own B reads (wait_group 0 waits for them anyway), but only if that block has already landed
  //   (a non-blocking test agreed by the whole warp); otherwise after this block's slot is released, as production
  //   does. Unlike LA, a slot is never held waiting for a later landing.
  constexpr bool LS = (OPT & 1048576) != 0;
  static_assert(!LS || (SPLIT && !LB2 && !LA), "LS: SPLIT, one code-word schedule");
  constexpr int LMAX = 6;
  // 128 = STSM (with CMP): the BF16 staging by 4 stmatrix.x4.trans per thread instead of 32 2-byte stores.
  constexpr bool STSM = (OPT & 128) != 0;
  static_assert(!STSM || CMP, "STSM: compact epilogue only");
  // 256 = SR (split rings): weights in their own ring of NWR = (OPT >> 12) & 15 slots, released right after each
  // thread's LDS (+ proxy fence), so a consumer's decode / escape / MMA time no longer holds a weight slot; tokens in
  // an ST-slot ring released when the wgmma group that read it has completed (wgmma reads only: no proxy fence). Two
  // producer warps, one per ring.
  constexpr bool SR = (OPT & 256) != 0;
  constexpr int NWR = SR ? ((OPT >> 12) & 15) : ST;
  static_assert(!SR || (MODE == 0 && KG == 1 && NWR >= 2), "SR: the GEMM, no global combine");
  // 512 = EFX (escape fix-up off the mainloop): the decoder ignores escapes (an escaped weight decodes as w_c, its row
  // base with the stored low byte); a helper warp copies, while each token slab is resident, the x columns this CTA's
  // escapes need into `bcorr` (one 256-B row per distinct k, NEMAX of them), and after the mainloop each quad of lanes
  // adds delta x (delta = w - w_c in FP32, exact whenever w_c + delta represents w) into the accumulators of the escape's
  // row, before the K-split exchange. `recs` is then the per-CTA table (efx_tables): NEMAX helper entries
  // (kb << 8 | k % 64) and per (warp, quad) QMAX (info, delta) pairs. 1024: NEMAX 96 instead of 64.
  constexpr bool EFX = (OPT & 512) != 0;
  constexpr int NEMAX = (OPT & 1024) ? 96 : 64, QMAX = 8, NWV = SPLIT ? 4 : 4 * NWG;
  constexpr int TABW = NEMAX + NWV * 8 * QMAX * 2;   // int32 per CTA
  static_assert(!EFX || (!PLE && !SR && MODE == 0 && KG == 1 && !NOESC), "EFX: the GEMM with the in-loop escapes off");
  static_assert(!(LB2 || LA || LS) || (MODE == 0 && !SR && !EFX && !(OPT & 1) && PLE), "LB2 / LA / LS: the production paths");
  static_assert(!CMP || (CS == 2 && !SPLIT && KG == 1), "CMP: cluster pairs, one warpgroup per 64 rows, no KG");
  static_assert(!A3 || !SPLIT, "A3: every warpgroup consumes every stage");
  static_assert(!SPLIT || (NWG == 2 && KG == 1), "SPLIT: two warpgroups, no global combine");
  // 2097152 = TS (token split, up to 2 MT tokens): a 64-row chunk per stage that both warpgroups decode, each running
  // its own MT-token half of the slab, so the weight is read once for 2 MT tokens. 4194304 = TS2: the stream holds two
  // 64-row chunks per stage (an NWG = 2 encoding) and this CTA takes one of them.
  constexpr bool TS = (OPT & 2097152) != 0;
  constexpr int SNC = (OPT & 4194304) ? 2 : 1;
  static_assert(!TS || (NWG == 2 && !SPLIT && KG == 1 && !CMP && !STSM && !EFX && !SR && !A3 && !LB2 && !LA && !LS && !BST &&
                        MODE == 0 && TR == 0), "TS: the plain GEMM path");
  constexpr int MTT = TS ? 2 * MT : MT;      // tokens per slab
  constexpr int NACC = MT / 2;
  constexpr int X_ST = MTT * 128;
  constexpr int NCH = (SPLIT || TS) ? 1 : NWG;   // 64-row chunks per stage
  constexpr int W_ST = NCH * kChunk;
  constexpr int R = 64 * NCH;                 // rows per CTA
  constexpr int NG = SPLIT ? 1 : NWG;         // warpgroup index space of the exchange slots
  constexpr int NJ = MT / 8;                  // n8 token tiles
  constexpr int JJ = (NJ + CS - 1) / CS;      // token tiles a rank owns (at most)
  constexpr int NCT = 128 * NWG;              // consumer threads
  constexpr int ECNT = SPLIT ? 128 : NCT;     // threads that release one slot
  constexpr int PR = R + 8;                   // staging pitch (bf16)
  constexpr int XOFF = SPLIT ? NJ * 2048 : 0; // SPLIT's exchange buffer precedes the staging
  static_assert(XOFF + MTT * PR * 2 <= ST * X_ST + NWR * W_ST, "the exchange and the staging fit the drained ring");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = (raw + 1023u) & ~1023u;
  uint8_t* gbase = smem_raw + (sbase - raw);
  const uint32_t bars = sbase;                // full[s] at 8 s, empty[s] at 8 (ST + s), inbox at 8 (2 ST)
  // SR: token full / empty at 8 s / 8 (ST + s) as above; weight full / empty at 8 (2 ST + s) / 8 (2 ST + NWR + s)
  constexpr int NB = SR ? 2 * ST + 2 * NWR : 2 * ST;
  const uint32_t wfull = bars + 8 * (2 * ST), wempty = bars + 8 * (2 * ST + NWR);
  const uint32_t xring = sbase + 1024;
  const uint32_t wring = xring + ST * X_ST;
  const uint32_t inbox = wring + NWR * W_ST;
  constexpr int INB = CS > 1 ? (CS - 1) * NG * JJ * 128 * 16 : 0;
  const uint32_t bcorr = inbox + INB;               // EFX: NEMAX x 256 B of x columns
  const uint32_t apply = bcorr + NEMAX * 256;       // EFX: NWV x 8 quads x QMAX x 8 B
  const uint32_t inbar = bars + 8 * NB;
  const uint32_t tkbar = bars + 8 * (NB + 1);   // KG > 1: the ticket is in smem
  const uint32_t zero = bars + 8 * (NB + 2);    // a shared 0 (the accumulator laundering below)
  const uint32_t tkval = bars + 8 * (NB + 3);
  static_assert(8 * (NB + 4) <= 1024, "barriers");

  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int tid = threadIdx.x, lane = tid & 31;
  constexpr int P = KG * CS;   // K parts per tile: KG cluster groups (combined through global memory) x CS ranks
  const int tile = blockIdx.x / P;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0;
  const int part = (int)(blockIdx.x % P);
  const int KU = K >> 7;   // K is split in units of two k64 blocks: every part's block count is even (no loop tail)
  const int kb_lo = 2 * ((part * KU) / P), nst = 2 * (((part + 1) * KU) / P) - kb_lo;
  // MODE 7: weights only; MODE 8: tokens only (stream diagnostics, consumers as in MODE 1)
  const uint32_t sbytes = (uint32_t)((MODE == 8 ? 0 : W_ST) + (MODE == 7 ? 0 : M * 128));
  long long* tr = TR ? trace + 32 * blockIdx.x : nullptr;   // 32 stamps per CTA
  uint64_t pol = 0;
  if constexpr (EF != 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  auto wsrc = [&](int step) -> const uint8_t* {   // TS: this CTA's 64-row chunk of the stream's stage `step`
    if constexpr (TS)
      return wq + (((size_t)step * (gridDim.x / SNC) + (size_t)(tile / SNC) * P + part) * SNC + tile % SNC) * kChunk;
    else
      return wq + ((size_t)step * gridDim.x + blockIdx.x) * W_ST;
  };
  auto issue = [&](int step, int s) {
    mbar_expect(bars + 8 * s, sbytes);
    if constexpr (MODE == 8) {
    } else if constexpr (EF != 0)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(wring + s * W_ST), "l"(wsrc(step)), "r"((uint32_t)W_ST),
                      "r"(bars + 8 * s), "l"(pol) : "memory");
    else
      bulk_g2s(wring + s * W_ST, wsrc(step), W_ST, bars + 8 * s);
    if constexpr (MODE != 7) tma_3d(xring + s * X_ST, &xmap, 0, 0, kb_lo + step, bars + 8 * s);
  };

  auto issue_w = [&](int step, int s) {
    mbar_expect(wfull + 8 * s, (uint32_t)W_ST);
    bulk_g2s(wring + s * W_ST, wsrc(step), W_ST, wfull + 8 * s);
  };
  auto issue_x = [&](int step, int s) {
    mbar_expect(bars + 8 * s, (uint32_t)(M * 128));
    tma_3d(xring + s * X_ST, &xmap, 0, 0, kb_lo + step, bars + 8 * s);
  };

  // EFX helper: its column list and the apply table are requested now (loads do not block the CTA barrier below);
  // the column list is first used at stage 0, the apply table is stored to shared memory after the last stage
  constexpr int NAV = EFX ? NWV * 8 * QMAX * 2 / 4 / 32 : 1;   // uint4 per lane
  uint32_t he[EFX ? NEMAX / 32 : 1];
  uint4 av[NAV];
  if (EFX && wi == 4 * NWG + 1) {
    const uint32_t* tb = recs + (size_t)blockIdx.x * TABW;
#pragma unroll
    for (int i = 0; i < (EFX ? NEMAX / 32 : 1); ++i) he[i] = tb[32 * i + lane];
#pragma unroll
    for (int i = 0; i < NAV; ++i) av[i] = reinterpret_cast<const uint4*>(tb + NEMAX)[32 * i + lane];
  }
  unsigned long long tk_first = 0;
  if (SR && wi == 4 * NWG + 1) {   // SR: the token producer's prologue
    if (elect_one()) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
#pragma unroll 1
      for (int s = 0; s < ST && s < nst; ++s) {
        mbar_init(bars + 8 * s, 1);
        fence_init();
        issue_x(s, s);
      }
#pragma unroll 1
      for (int s = 0; s < ST; ++s) mbar_init(bars + 8 * (ST + s), ECNT);
    }
    __syncwarp();
  }
  if (wi == 4 * NWG) {
    if constexpr (KG > 1 && ROLE == 1) {   // the ticket is this CTA's first memory request
      if (lane == 1) tk_first = atomicAdd(tick + tile * CS + rank, 1ull);
      __syncwarp();
    }
    if (elect_one()) {
      if constexpr (TR != 0) {
        tr[0] = gtimer();
        tr[1] = clock64();
      }
      if constexpr (!SR) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
      if constexpr (CS > 1) mbar_init(inbar, 1);   // published by the first fence below
      if constexpr (KG > 1 && ROLE != 2) mbar_init(tkbar, 1);
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(zero), "r"(0u) : "memory");
      if constexpr (SR) {
#pragma unroll 1
        for (int s = 0; s < NWR && s < nst; ++s) {
          mbar_init(wfull + 8 * s, 1);
          fence_init();
          issue_w(s, s);
        }
#pragma unroll 1
        for (int s = 0; s < NWR; ++s) mbar_init(wempty + 8 * s, ECNT);
      } else {
#pragma unroll 1
        for (int s = 0; s < ST && s < nst; ++s) {   // init + fence per stage: the first copy leaves sooner (cw)
          mbar_init(bars + 8 * s, 1);
          fence_init();
          issue(s, s);
        }
#pragma unroll 1
        for (int s = 0; s < ST; ++s) mbar_init(bars + 8 * (ST + s), ECNT + (EFX ? 1 : 0));
      }
      if constexpr (CS > 1) {   // my owned live token tiles, from each of the CS - 1 peers (NG fragments each)
        int own = 0;
#pragma unroll
        for (int j = 0; j < NJ; ++j) own += (j % CS == rank) && (8 * j < M);
        if constexpr (TS) {   // warpgroup 1's tiles start at MT tokens
#pragma unroll
          for (int j = 0; j < NJ; ++j) own += (j % CS == rank) && (MT + 8 * j < M);
          mbar_expect(inbar, (uint32_t)((CS - 1) * own * 128 * 16));
        } else {
          mbar_expect(inbar, (uint32_t)((CS - 1) * NG * own * 128 * 16));
        }
      }
    }
    __syncwarp();
  }
  if constexpr (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const int w4 = wi & 3, g = wi >> 2;
  uint32_t BB = 0, rec0 = 0xFF000000u, rec1 = 0xFF000000u;
  uint32_t lr[PLE ? LMAX : 1];
#pragma unroll
  for (int i = 0; i < (PLE ? LMAX : 1); ++i) lr[i] = 0xFF000000u;
  if (wi < 4 * NWG) {
    const int t64 = (SPLIT || TS) ? tile : tile * NWG + g;
    const int row = t64 * 64 + w4 * 16 + (lane >> 2);
    const uint32_t bg = rbase[row], bg8 = rbase[row + 8];
    BB = bg | (bg << 8) | (bg8 << 16) | (bg8 << 24);
    if constexpr (PLE) {
      const uint32_t* rp = recs + ((size_t)part * (N / 16) + t64 * 4 + w4) * (LMAX * 32) + lane;
#pragma unroll
      for (int i = 0; i < LMAX; ++i) lr[i] = rp[i * 32];
    } else {
      const uint32_t* rp = recs + (size_t)(t64 * 4 + w4) * 64;
      rec0 = rp[lane];
      rec1 = rp[32 + lane];
    }
  }
  __syncthreads();

  if (EFX && wi == 4 * NWG + 1) {   // EFX helper: copy the escape columns of each landed token slab
#pragma unroll 1
    for (int step = 0; step < nst; ++step) {
      const int s = step % ST;
      mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));
      const uint32_t kbu = (uint32_t)(kb_lo + step);
      bool copied = false;
#pragma unroll
      for (int i = 0; i < NEMAX / 32; ++i) {
        uint32_t m = __ballot_sync(0xFFFFFFFFu, (he[i] >> 8) == kbu);
        while (m) {
          const int b = __ffs(m) - 1;
          m &= m - 1u;
          const uint32_t kk2 = (__shfl_sync(0xFFFFFFFFu, he[i], b) & 0xFFu) * 2u;   // byte of k within the 128-B row
          const uint32_t dst = bcorr + (uint32_t)(32 * i + b) * 256u;
#pragma unroll
          for (int tt = 0; tt < 4; ++tt) {
            const uint32_t tok = (uint32_t)(lane + 32 * tt);
            if ((int)tok < M) {
              const uint32_t off = tok * 128u + ((((kk2 >> 4) ^ (tok & 7u)) << 4) | (kk2 & 15u));
              uint16_t v;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xring + s * X_ST + off) : "memory");
              asm volatile("st.shared.u16 [%0], %1;" :: "r"(dst + tok * 2u), "h"(v) : "memory");
            }
          }
          copied = true;
        }
      }
      if (copied) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // my reads of the slot, before its refill
      __syncwarp();
      if (step + ST < nst && lane == 0) mbar_arrive(bars + 8 * (ST + s));
    }
#pragma unroll
    for (int i = 0; i < NAV; ++i)
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "r"(apply + 16 * (32 * i + lane)), "r"(av[i].x), "r"(av[i].y), "r"(av[i].z), "r"(av[i].w) : "memory");
    asm volatile("bar.arrive 5, %0;" :: "r"(NCT + 32) : "memory");   // the columns and the apply table are in place
    return;
  }
  if (SR && wi == 4 * NWG + 1) {   // SR: token producer
    if (elect_one()) {
#pragma unroll 1
      for (int step = ST; step < nst; ++step) {
        const int s = step % ST;
        mbar_wait(bars + 8 * (ST + s), ((step / ST) - 1) & 1);
        issue_x(step, s);
      }
    }
    return;
  }
  if (wi == 4 * NWG) {   // producer: refill each slot once every consumer thread released it
    const bool leader = elect_one();
    if constexpr (KG > 1 && ROLE == 0) {   // another lane takes the ticket: an even ticket publishes, an odd one combines
      const uint32_t lm = __ballot_sync(0xFFFFFFFFu, leader);
      if (lane == ((__ffs(lm)) & 31)) {
        const unsigned long long tk = atomicAdd(tick + tile * CS + rank, 1ull);
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(tkval), "l"(tk) : "memory");
        mbar_arrive(tkbar);
      }
    }
    if constexpr (KG > 1 && ROLE == 1) {   // the whole warp waits for it (before the first refill is due)
      if (lane == 1) {
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(tkval), "l"(tk_first) : "memory");
        mbar_arrive(tkbar);
      }
      __syncwarp();
    }
    if (MODE == 5 || MODE == 6) return;   // MMA-only diagnostics: no refills
    // KG with EF: stage the pair's scratch into L2 with real reads (prefetch instructions barely stage: stagemech.py),
    // one 4-B read per 32-B sector, issued now and consumed after the refill loop, so the end-of-kernel publish and
    // poll hit L2 instead of queueing behind the weight stream in DRAM (run 7: +4.4 us). The evict_first weights keep
    // the lines resident.
    constexpr int NSEC = (KG > 1 && EF != 0) ? JJ * NWG * 128 * 16 / 32 / 32 : 1;   // sectors per lane
    uint32_t stv[NSEC];
    if constexpr (KG > 1 && EF != 0) {
      const char* sb = reinterpret_cast<const char*>(scratch + (size_t)(tile * CS + rank) * (JJ * NWG * 128 * 4));
#pragma unroll
      for (int i = 0; i < NSEC; ++i)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(stv[i]) : "l"(sb + (size_t)(i * 32 + lane) * 32) : "memory");
    }
    if (leader) {
      if constexpr (SR) {
#pragma unroll 1
        for (int step = NWR; step < nst; ++step) {
          const int s = step % NWR;
          mbar_wait(wempty + 8 * s, ((step / NWR) - 1) & 1);
          issue_w(step, s);
        }
      } else {
#pragma unroll 1
        for (int step = ST; step < nst; ++step) {
          const int s = step % ST;
          mbar_wait(bars + 8 * (ST + s), ((step / ST) - 1) & 1);
          issue(step, s);
        }
      }
    }
    if constexpr (KG > 1 && EF != 0) {   // keep the staging reads (a never-true store consumes them)
      uint32_t o = 0;
#pragma unroll
      for (int i = 0; i < NSEC; ++i) o |= stv[i] ^ 0xFFFFFFFFu;
      if (o == 0x5A5AA5A5u && M < 0) tick[0] = o;
    }
    return;
  }

  const int t = tid & 127;
  const int rk0 = (int)(rec0 >> 24), rk1 = (int)(rec1 >> 24);
  bool dirty = false;
  uint32_t adj[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) adj[q] = 0u;
  const uint32_t wlane = (uint32_t)(((SPLIT || TS) ? 0 : g * kChunk) + w4 * 3 * 512 + lane * 16);
  auto held = [&](int j) { return SPLIT ? ((j / CS) % 2 == g) : true; };   // token tiles this warpgroup finishes
  const int gi = SPLIT ? 0 : g;
  const int tb = TS ? MT * g : 0;   // TS: this warpgroup's first token
  if constexpr (TR != 0) {
    mbar_wait(bars, 0);
    if constexpr (SR) mbar_wait(wfull, 0);
    if (g == 0 && t == 0) tr[2] = clock64();
  }

  auto rel = [&](uint32_t bar) {
    if constexpr (NOFENCE) mbar_arrive(bar);
    else mbar_release(bar);
  };
  // this lane's hi-byte corrections of k block kbu (PLE); records of earlier blocks are dropped (under SPLIT they are
  // the other warpgroup's blocks; every warpgroup holds its own copy of the lane's records)
  auto esc_adj = [&](uint32_t kbu) {
#pragma unroll
    for (int q = 0; q < 8; ++q) adj[q] = 0u;
    if constexpr (PLB) {
      const uint32_t r = lr[0];
      const bool h = (r >> 24) == kbu;
      const uint32_t q = (r >> 16) & 7u;
      const uint32_t add = h ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << (8u * ((r >> 14) & 3u))) : 0u;
#pragma unroll
      for (int qq = 0; qq < 8; ++qq) adj[qq] = (q == (uint32_t)qq) ? add : 0u;
#pragma unroll
      for (int i = 0; i + 1 < LMAX; ++i) lr[i] = h ? lr[i + 1] : lr[i];
      lr[LMAX - 1] = h ? 0xFF000000u : lr[LMAX - 1];
    }
    // warp-uniform loop (ballot), each pass pops at most one record per lane with selects: no divergence, so no
    // convergence region (PLL places this call between the wgmma issue and the wait; the SASS gate refuses regions
    // spanning the issue)
    while (__any_sync(0xFFFFFFFFu, (lr[0] >> 24) <= kbu)) {   // rare
      const uint32_t r = lr[0];
      const bool pop = (r >> 24) <= kbu, app = (r >> 24) == kbu;
      const uint32_t q = (r >> 16) & 7u;
      const uint32_t add = app ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << (8u * ((r >> 14) & 3u))) : 0u;
#pragma unroll
      for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
#pragma unroll
      for (int i = 0; i + 1 < LMAX; ++i) lr[i] = pop ? lr[i + 1] : lr[i];
      lr[LMAX - 1] = pop ? 0xFF000000u : lr[LMAX - 1];
    }
  };
  if constexpr (PLL && MODE == 0 && !NOESC) esc_adj((uint32_t)(kb_lo + (SPLIT ? g : 0)));
  long long lwF = 0, lwL = 0, lwD = 0, lwW = 0, lwN = 0;   // LW
  // one k64 block: wait, decode this warpgroup's chunk into a, 4 RS wgmmas, retire the previous block and free its slot
  auto body = [&](uint32_t (&a)[16], const int step) {
    const int s = step % ST;
    if constexpr (PLE && !PLL && MODE != 1 && MODE != 7 && MODE != 8 && !NOESC) esc_adj((uint32_t)(kb_lo + step));
    const int sw = SR ? step % NWR : s;
    long long c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if constexpr (LWB) c0 = clock64();
    if constexpr (SR) mbar_wait(wfull + 8 * sw, (uint32_t)((step / NWR) & 1));
    else mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));
    if constexpr (LWB) c1 = clock64();
    if constexpr (MODE == 1 || MODE == 7 || MODE == 8) {
      if (step + ST < nst) mbar_arrive(bars + 8 * (ST + s));   // nothing read
      return;
    }
    const int kb = kb_lo + step;
    const uint32_t wb = wring + sw * W_ST + wlane;
    uint32_t la[4], lb[4], nb[4];
    lds128(la, wb);
    lds128(lb, wb + 512);
    lds128(nb, wb + 1024);
    if constexpr (LWB) c2 = clk_dep(la[0] ^ lb[0] ^ nb[0]);
    if constexpr (SR) {   // the weight slot is free once every consumer thread's reads are done (fence: async refill)
      if (step + NWR < nst) rel(wempty + 8 * sw);
    }
    if constexpr (MODE == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = la[i];
        a[4 + i] = lb[i];
        a[8 + i] = nb[i];
        a[12 + i] = la[i] ^ nb[i];
      }
    } else {
      const bool hit = (NOESC || PLE || EFX) ? false : __any_sync(0xFFFFFFFFu, (rk0 == kb) | (rk1 == kb));
      if (hit | dirty) {   // escapes of this chunk (rare): records -> additive hi-byte corrections
#pragma unroll
        for (int q = 0; q < 8; ++q) adj[q] = 0u;
        uint32_t m0 = __ballot_sync(0xFFFFFFFFu, rk0 == kb), m1 = __ballot_sync(0xFFFFFFFFu, rk1 == kb);
        while (m0 | m1) {
          const bool first = m0 != 0u;
          const int src = __ffs(first ? m0 : m1) - 1;
          const uint32_t r = __shfl_sync(0xFFFFFFFFu, first ? rec0 : rec1, src);
          if (first) m0 &= m0 - 1u; else m1 &= m1 - 1u;
          const uint32_t sh = 8u * ((r >> 14) & 3u), q = (r >> 16) & 7u;
          const uint32_t add = (lane == (int)((r >> 19) & 31u)) ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << sh) : 0u;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
        }
      }
      dirty = hit;
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        const uint32_t n = nb[s4];
        const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
        const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
        const uint32_t l0 = s4 < 2 ? la[2 * (s4 & 1)] : lb[2 * (s4 & 1)];
        const uint32_t l1 = s4 < 2 ? la[2 * (s4 & 1) + 1] : lb[2 * (s4 & 1) + 1];
        a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
        a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
        a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
        a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
      }
    }
    if constexpr (MODE == 3) {
#pragma unroll
      for (int i = 0; i < 16; ++i) asm volatile("" :: "r"(a[i]));
      if (step + ST < nst) mbar_release(bars + 8 * (ST + s));
      return;
    }
    if constexpr (SR) mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));   // tokens: after the decode
    wg_fence();
    fence_acc(acc);
    const uint64_t dx = desc_sw128(xring + s * X_ST + (uint32_t)(tb * 128));
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) Rs<MT>::run(acc, a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3], dx + (uint64_t)(2 * s4));
    wg_commit();
    fence_acc(acc);
    if constexpr (LWB) c3 = clock64();
    if constexpr (PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step + (SPLIT ? 2 : 1)));   // the next block's escapes
    // SR: the token slot was read only by wgmma (async proxy): a bare arrive frees it
    auto relx = [&](uint32_t bar) {
      if constexpr (SR) mbar_arrive(bar);
      else rel(bar);
    };
    if constexpr (SPLIT) {   // the other warpgroup's group keeps the tensor core busy while this one decodes
      wg_wait<0>();
      fence_acc(acc);
      if (step + ST < nst) relx(bars + 8 * (ST + s));
    } else if constexpr (A3) {
      wg_wait<2>();   // the group two blocks back is done: its A registers and its slot are free
      fence_acc(acc);
      if (step >= 2 && step - 2 + ST < nst) relx(bars + 8 * (ST + (step - 2) % ST));
    } else {
      wg_wait<1>();   // the previous block's group is done: its A registers and its slot are free
      fence_acc(acc);
      if (step >= 1 && step - 1 + ST < nst) relx(bars + 8 * (ST + (step - 1) % ST));
    }
    if constexpr (LWB) {
      const long long c4 = clock64();
      if (t == 0 && c2) {
        lwF += c1 - c0;
        lwL += c2 - c1;
        lwD += c3 - c2;
        lwW += c4 - c3;
        ++lwN;
      }
    }
  };
  // LB2 / LA: wait for a block's full barrier and load its code words (la | lb | nb) into cw
  auto ldcw = [&](uint32_t (&cw)[12], const int step, long long& cf) {
    const int s = step % ST;
    long long c0 = 0;
    if constexpr (LWB) c0 = clock64();
    mbar_wait(bars + 8 * s, (uint32_t)((step / ST) & 1));
    if constexpr (LWB) cf = clock64() - c0;
    const uint32_t wb = wring + s * W_ST + wlane;
    uint32_t q0[4], q1[4], q2[4];
    lds128(q0, wb);
    lds128(q1, wb + 512);
    lds128(q2, wb + 1024);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      cw[i] = q0[i];
      cw[4 + i] = q1[i];
      cw[8 + i] = q2[i];
    }
  };
  // LB2 / LA: decode block step from its loaded code words, issue its group, retire the previous one, free its slot
  auto dec = [&](uint32_t (&a)[16], const int step, const uint32_t (&cw)[12], const long long cf) {
    const int s = step % ST;
    if constexpr (!PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step));
    long long c1 = 0, c2 = 0, c3 = 0;
    if constexpr (LWB) {
      c1 = clock64();
      c2 = clk_dep(cw[0] ^ cw[4] ^ cw[8]);
    }
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      const uint32_t n = cw[8 + s4];
      const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
      const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
      const uint32_t l0 = s4 < 2 ? cw[2 * (s4 & 1)] : cw[4 + 2 * (s4 & 1)];
      const uint32_t l1 = s4 < 2 ? cw[2 * (s4 & 1) + 1] : cw[4 + 2 * (s4 & 1) + 1];
      a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
      a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
      a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
      a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
    }
    wg_fence();
    fence_acc(acc);
    const uint64_t dx = desc_sw128(xring + s * X_ST);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) Rs<MT>::run(acc, a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3], dx + (uint64_t)(2 * s4));
    wg_commit();
    fence_acc(acc);
    if constexpr (LWB) c3 = clock64();
    if constexpr (PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step + (SPLIT ? 2 : 1)));   // the next block's escapes
    if constexpr (SPLIT) {
      wg_wait<0>();
      fence_acc(acc);
      if (step + ST < nst) rel(bars + 8 * (ST + s));
    } else {
      wg_wait<1>();
      fence_acc(acc);
      if (step >= 1 && step - 1 + ST < nst) rel(bars + 8 * (ST + (step - 1) % ST));
    }
    if constexpr (LWB) {
      const long long c4 = clock64();
      if (t == 0 && c2) {
        lwF += cf;
        lwL += c2 - c1;
        lwD += c3 - c2;
        lwW += c4 - c3;
        ++lwN;
      }
    }
  };

  // LS: one block: decode + issue from cur, then the next block's words into nxt (now if landed, else after the release)
  auto lsblk = [&](uint32_t (&a)[16], uint32_t (&cur)[12], uint32_t (&nxt)[12], const int step) {
    const int s = step % ST;
    if constexpr (!PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step));
    long long c1 = 0, c2 = 0, c3 = 0;
    if constexpr (LWB) {
      c1 = clock64();
      c2 = clk_dep(cur[0] ^ cur[4] ^ cur[8]);
    }
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      const uint32_t n = cur[8 + s4];
      const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
      const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
      const uint32_t l0 = s4 < 2 ? cur[2 * (s4 & 1)] : cur[4 + 2 * (s4 & 1)];
      const uint32_t l1 = s4 < 2 ? cur[2 * (s4 & 1) + 1] : cur[4 + 2 * (s4 & 1) + 1];
      a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
      a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
      a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
      a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
    }
    wg_fence();
    fence_acc(acc);
    const uint64_t dx = desc_sw128(xring + s * X_ST);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) Rs<MT>::run(acc, a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3], dx + (uint64_t)(2 * s4));
    wg_commit();
    fence_acc(acc);
    if constexpr (LWB) c3 = clock64();
    if constexpr (PLL && !NOESC) esc_adj((uint32_t)(kb_lo + step + 2));   // the next block's escapes
    const int sn = step + 2, s2 = sn % ST;
    const uint32_t ph2 = (uint32_t)((sn / ST) & 1);
    const uint32_t wb2 = wring + s2 * W_ST + wlane;
    auto lds3 = [&]() {
      uint32_t q0[4], q1[4], q2[4];
      lds128(q0, wb2);
      lds128(q1, wb2 + 512);
      lds128(q2, wb2 + 1024);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        nxt[i] = q0[i];
        nxt[4 + i] = q1[i];
        nxt[8 + i] = q2[i];
      }
    };
    const bool pre = sn < nst && __all_sync(0xFFFFFFFFu, mbar_test(bars + 8 * s2, ph2));
    if (pre) lds3();
    wg_wait<0>();
    fence_acc(acc);
    if (step + ST < nst) rel(bars + 8 * (ST + s));
    if (sn < nst && !pre) {
      mbar_wait(bars + 8 * s2, ph2);
      lds3();
    }
    if constexpr (LWB) {
      const long long c4 = clock64();
      if (t == 0 && c2) {
        lwL += c2 - c1;
        lwD += c3 - c2;
        lwW += c4 - c3;
        lwF += pre ? 1 : 0;   // LS: lwF counts the blocks whose next words were loaded early
        ++lwN;
      }
    }
  };

  uint32_t A0[16], A1[16], A2[A3 ? 16 : 1];
  if constexpr (MODE == 5 || MODE == 6) {   // MMA-only throughput on slot 0 (5: RS, A = registers; 6: SS, A = the token slab)
#pragma unroll 1
    for (int s = 0; s < ST && s < nst; ++s) mbar_wait(bars + 8 * s, 0);   // every issued copy has landed
#pragma unroll
    for (int i = 0; i < 16; ++i) A0[i] = 0x3F803F80u ^ (uint32_t)(i * 0x00010001u);
    const uint64_t dx = desc_sw128(xring);
#pragma unroll 1
    for (int step = 0; step < nst; ++step) {
      wg_fence();
      fence_acc(acc);
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        if constexpr (MODE == 5) Rs<MT>::run(acc, A0[4 * s4], A0[4 * s4 + 1], A0[4 * s4 + 2], A0[4 * s4 + 3], dx + (uint64_t)(2 * s4));
        else Ss<MT>::run(acc, dx + (uint64_t)(2 * s4), dx + (uint64_t)(2 * s4));
      }
      wg_commit();
      fence_acc(acc);
      wg_wait<1>();
      fence_acc(acc);
    }
  } else if constexpr (LS) {
    uint32_t CA[12], CB[12];
    long long fa = 0;
    ldcw(CA, g, fa);
#pragma unroll 1
    for (int step = g; step < nst; step += 4) {
      lsblk(A0, CA, CB, step);
      if (step + 2 < nst) lsblk(A0, CB, CA, step + 2);
    }
    // Every slot this thread read is released (fenced) by the block that consumes it, or is one of the last ST, never
    // refilled. This fence (once per kernel, nothing in flight) closes the address-order window that the proxy audit
    // draws from the loop's late-path LDS to the epilogue barrier.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  } else if constexpr (LB2 || LA) {
    constexpr int INC = SPLIT ? 2 : 1;   // this warpgroup's consecutive blocks
    uint32_t CA[12], CB[12];
    long long fa = 0, fb = 0;
    int step = SPLIT ? g : 0;
    if constexpr (LA) ldcw(CA, step, fa);
#pragma unroll 1
    for (; step + INC < nst; step += 2 * INC) {
      if constexpr (LB2) ldcw(CA, step, fa);
      ldcw(CB, step + INC, fb);
      dec(A0, step, CA, fa);
      if constexpr (LA) {
        if (step + 2 * INC < nst) ldcw(CA, step + 2 * INC, fa);
      }
      if constexpr (SPLIT) dec(A0, step + INC, CB, fb);
      else dec(A1, step + INC, CB, fb);
    }
    if (step < nst) {   // SPLIT, an odd block count per warpgroup (non-SPLIT block counts are even)
      if constexpr (LB2) ldcw(CA, step, fa);
      dec(A0, step, CA, fa);
    }
  } else if constexpr (SPLIT) {
#pragma unroll 1
    for (int step = g; step < nst; step += 2) body(A0, step);
  } else if constexpr (A3) {
    int step = 0;
#pragma unroll 1
    for (; step + 3 <= nst; step += 3) {
      body(A0, step);
      body(A1, step + 1);
      body(A2, step + 2);
    }
    if (step < nst) body(A0, step);
    if (step + 1 < nst) body(A1, step + 1);
  } else {
#pragma unroll 1
    for (int step = 0; step < nst; step += 2) {
      body(A0, step);
      body(A1, step + 1);
    }
  }
  wg_wait<0>();
  fence_acc(acc);
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[3] = clock64();
    if (g == 1 && t == 0) tr[12] = clock64();
  }
  if constexpr (LWB) {
    if (t == 0) {
      tr[20 + 5 * g] = lwF;
      tr[21 + 5 * g] = lwL;
      tr[22 + 5 * g] = lwD;
      tr[23 + 5 * g] = lwW;
      tr[24 + 5 * g] = lwN;
    }
  }
  // Every epilogue read of the accumulators depends on a shared load placed after a barrier that follows the wait.
  // Without it ptxas scheduled the BF16 conversions above WARPGROUP.DEPBAR.LE gsb0, 0x0 (CS = 1 build of run 1:
  // the last group's contribution was read before it landed).
  // CS > 1: the cluster wait is that barrier (its acquire keeps the load below it); otherwise a per-warpgroup one.
  if constexpr (CS > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer's inbox is armed
  else bar_named(2 + g, 128);
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[13] = clock64();
  }
  {
    uint32_t z;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(z) : "r"(zero) : "memory");
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = __uint_as_float(__float_as_uint(acc[i]) ^ z);
  }
  if constexpr (EFX) {   // escape corrections (SPLIT: warpgroup 0's partial carries them for every token)
    asm volatile("bar.sync 5, %0;" :: "r"(NCT + 32) : "memory");
    if (!SPLIT || g == 0) {
      const int wv = SPLIT ? w4 : g * 4 + w4;
      const uint32_t ap = apply + (uint32_t)((wv * 8 + (lane >> 2)) * QMAX * 8);
      const uint32_t t4b = (uint32_t)(lane & 3) * 4u;
#pragma unroll 1
      for (int e = 0; e < QMAX; ++e) {
        uint32_t info, dbits;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(info), "=r"(dbits) : "r"(ap + 8 * e) : "memory");
        if (!(info >> 31)) break;
        const float d = __uint_as_float(dbits);
        const float d0 = (info & 0x100u) ? 0.f : d, d1 = (info & 0x100u) ? d : 0.f;
        const uint32_t cb = bcorr + (info & 0xFFu) * 256u + t4b;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          uint32_t xv;
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(xv) : "r"(cb + 16u * j) : "memory");
          const float x0 = __uint_as_float(xv << 16), x1 = __uint_as_float(xv & 0xFFFF0000u);
          acc[4 * j] = fmaf(d0, x0, acc[4 * j]);
          acc[4 * j + 1] = fmaf(d0, x1, acc[4 * j + 1]);
          acc[4 * j + 2] = fmaf(d1, x0, acc[4 * j + 2]);
          acc[4 * j + 3] = fmaf(d1, x1, acc[4 * j + 3]);
        }
      }
    }
  }
  if constexpr (SPLIT) {   // add the two warpgroups' partials: each keeps the tiles it holds, in a fixed order
    bar_named(1, NCT);   // both warpgroups are past their last stage: the ring is drained
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float4* xb = reinterpret_cast<float4*>(gbase + 1024);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      if (!held(j) && 8 * j < M) xb[j * 128 + t] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    bar_named(1, NCT);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (held(j) && 8 * j < M) {
        const float4 v = xb[j * 128 + t];
        acc[4 * j] += v.x;
        acc[4 * j + 1] += v.y;
        acc[4 * j + 2] += v.z;
        acc[4 * j + 3] += v.w;
      }
    }
  }

  float own[CMP ? 4 * JJ : 1];
  if constexpr (CMP) {
    const int pr = rank ^ 1;
    const bool r1 = rank != 0;
    const uint32_t rb = mapa(inbox + (uint32_t)((gi * JJ * 128 + t) * 16), (uint32_t)pr);
    const uint32_t rbar = mapa(inbar, (uint32_t)pr);
#pragma unroll
    for (int i = 0; i < JJ; ++i) {   // the peer's tile j = 2 i + pr
      const float v0 = r1 ? acc[8 * i] : acc[8 * i + 4], v1 = r1 ? acc[8 * i + 1] : acc[8 * i + 5];
      const float v2 = r1 ? acc[8 * i + 2] : acc[8 * i + 6], v3 = r1 ? acc[8 * i + 3] : acc[8 * i + 7];
      if (8 * (2 * i + pr) < M) st_async4(rb + (uint32_t)(i * 2048), v0, v1, v2, v3, rbar);
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[4] = clock64();
      if (g == 1 && t == 0) tr[18] = clock64();
    }
    mbar_wait_cluster(inbar, 0);
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[5] = clock64();
      if (g == 1 && t == 0) tr[19] = clock64();
    }
    const float4* ib = reinterpret_cast<const float4*>(gbase + (inbox - sbase)) + gi * JJ * 128 + t;
#pragma unroll
    for (int i = 0; i < JJ; ++i) {   // my tile j = 2 i + rank
      own[4 * i] = r1 ? acc[8 * i + 4] : acc[8 * i];
      own[4 * i + 1] = r1 ? acc[8 * i + 5] : acc[8 * i + 1];
      own[4 * i + 2] = r1 ? acc[8 * i + 6] : acc[8 * i + 2];
      own[4 * i + 3] = r1 ? acc[8 * i + 7] : acc[8 * i + 3];
      if (8 * (2 * i + rank) < M) {
        const float4 v = ib[i * 128];
        own[4 * i] += v.x;
        own[4 * i + 1] += v.y;
        own[4 * i + 2] += v.z;
        own[4 * i + 3] += v.w;
      }
    }
    if constexpr (!EPI) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[14] = clock64();
    }
  } else if constexpr (CS > 1) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {   // my fragments of the live token tiles other ranks own
      const int q = j % CS;
      if (held(j) && q != rank && tb + 8 * j < M) {
        const int sidx = rank < q ? rank : rank - 1;
        const uint32_t slot = (uint32_t)((((sidx * NG + gi) * JJ + j / CS) * 128 + t) * 16);
        st_async4(mapa(inbox + slot, (uint32_t)q), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3],
                  mapa(inbar, (uint32_t)q));
      }
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[4] = clock64();
      if (g == 1 && t == 0) tr[18] = clock64();
    }
    mbar_wait_cluster(inbar, 0);
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[5] = clock64();
      if (g == 1 && t == 0) tr[19] = clock64();
    }
    const float4* ib = reinterpret_cast<const float4*>(gbase + (inbox - sbase));
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (held(j) && j % CS == rank && tb + 8 * j < M) {
#pragma unroll
        for (int sidx = 0; sidx < CS - 1; ++sidx) {
          const float4 v = ib[((sidx * NG + gi) * JJ + j / CS) * 128 + t];
          acc[4 * j] += v.x;
          acc[4 * j + 1] += v.y;
          acc[4 * j + 2] += v.z;
          acc[4 * j + 3] += v.w;
        }
      }
    }
    if constexpr (!EPI) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the inbox's last reads
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[14] = clock64();
    }
  }

  if constexpr (KG > 1) {   // the other cluster group of this (tile, rank): the even ticket publishes, the odd one adds
    unsigned long long tkv;
    if constexpr (ROLE == 2) {
      tkv = (unsigned long long)(((int)(blockIdx.x / CS) % KG) == 1 ? 0 : 1);   // the odd group publishes
    } else {
      mbar_wait(tkbar, 0);
      asm volatile("ld.shared.u64 %0, [%1];" : "=l"(tkv) : "r"(tkval) : "memory");
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) {
        tr[8] = clock64();
        tr[10] = (long long)(tkv & 1ull);
      }
    }
    float* sp = scratch + (size_t)(tile * CS + rank) * (JJ * NWG * 128 * 4);
    if ((tkv & 1ull) == 0ull) {
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j % CS == rank && 8 * j < M) {
          float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
          asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
                       :: "l"(q), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
        }
      }
      if constexpr (TR != 0) {
        if (g == 0 && t == 0) {
          tr[9] = clock64();
          tr[6] = clock64();
          tr[7] = gtimer();
        }
      }
      return;
    }
    // all owned tiles' loads in flight at once, then re-poll only the ones still holding the sentinel (compile-time j:
    // a runtime index into acc would put it in local memory)
    uint32_t v[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j % CS == rank && 8 * j < M) {
        const float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
        asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]) : "l"(q) : "memory");
      }
    }
    bool pend = true;
    while (pend) {   // back off between rounds: 64 CTAs x 256 threads spinning flood L2 (run 3: +3.8 us p50)
      pend = false;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        if (j % CS == rank && 8 * j < M &&
            ((v[j][0] == 0xFFFFFFFFu) | (v[j][1] == 0xFFFFFFFFu) | (v[j][2] == 0xFFFFFFFFu) | (v[j][3] == 0xFFFFFFFFu))) {
          const float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
          asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(v[j][0]), "=r"(v[j][1]), "=r"(v[j][2]), "=r"(v[j][3]) : "l"(q) : "memory");
          pend = true;
        }
      }
      if (pend) __nanosleep(256);
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      if (j % CS == rank && 8 * j < M) {
        acc[4 * j] += __uint_as_float(v[j][0]);
        acc[4 * j + 1] += __uint_as_float(v[j][1]);
        acc[4 * j + 2] += __uint_as_float(v[j][2]);
        acc[4 * j + 3] += __uint_as_float(v[j][3]);
        float* q = sp + (size_t)(((j / CS) * NWG + g) * 128 + t) * 4;
        asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(q), "r"(0xFFFFFFFFu) : "memory");
      }
    }
    if constexpr (TR != 0) {
      if (g == 0 && t == 0) tr[9] = clock64();
    }
  }

  // every consumer warpgroup is past its last stage: the ring is drained (each full barrier was waited on)
  bar_named(1, NCT);
  if constexpr (!EPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the ring's async-proxy accesses
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[15] = clock64();
  }
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase + 1024 + XOFF);
  const int rr = ((SPLIT || TS) ? 0 : 64 * g) + 16 * w4 + (lane >> 2);
  if constexpr (STSM) {   // matrix k of instruction u: owned tile i = 2 u + k / 2, row half h = k % 2; thread 8 k + c names
                          // token row c of matrix k (transposed: 8 weight rows of one token per 16-B row)
    const int mk = lane >> 3, c = lane & 7;
#pragma unroll
    for (int u = 0; u < JJ / 2; ++u) {
      const int tok = 8 * (2 * (2 * u + (mk >> 1)) + rank) + c;
      const uint32_t addr = smem_u32(stg + tok * PR + 64 * g + 16 * w4 + 8 * (mk & 1));
      uint32_t rg[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(own[4 * (2 * u + (k >> 1)) + 2 * (k & 1)],
                                                       own[4 * (2 * u + (k >> 1)) + 2 * (k & 1) + 1]);
        rg[k] = *reinterpret_cast<const uint32_t*>(&v);
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
    }
  } else if constexpr (CMP) {
#pragma unroll
    for (int i = 0; i < JJ; ++i) {
      const int tok = 8 * (2 * i + rank) + 2 * (lane & 3);
      stg[tok * PR + rr] = __float2bfloat16_rn(own[4 * i]);
      stg[(tok + 1) * PR + rr] = __float2bfloat16_rn(own[4 * i + 1]);
      stg[tok * PR + rr + 8] = __float2bfloat16_rn(own[4 * i + 2]);
      stg[(tok + 1) * PR + rr + 8] = __float2bfloat16_rn(own[4 * i + 3]);
    }
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    if (!CMP && held(j) && j % CS == rank) {
      const int tok = tb + 8 * j + 2 * (lane & 3);
      stg[tok * PR + rr] = __float2bfloat16_rn(acc[4 * j]);
      stg[(tok + 1) * PR + rr] = __float2bfloat16_rn(acc[4 * j + 1]);
      stg[tok * PR + rr + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
      stg[(tok + 1) * PR + rr + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
    }
  }
  if constexpr (BST) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // staging -> bulk-copy reads
  bar_named(1, NCT);
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[16] = clock64();
  }
  const int row0 = tile * R;
  if constexpr (BST) {
    if (tid < JJ * 8) {   // token c of my owned tile i: one R * 2-byte row
      const int j = rank + CS * (tid >> 3), tok = 8 * j + (tid & 7);
      if (j < NJ && tok < M) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                     :: "l"(out + (size_t)tok * N + row0), "r"(smem_u32(stg + tok * PR)), "r"((uint32_t)(R * 2))
                     : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // the staging stays until it is read
      }
    }
  } else {
#pragma unroll 1
    for (int e = tid; e < (MTT / MT) * JJ * R; e += NCT) {   // 16-B row pieces of my owned tokens
      const int i = e / R, rem = e % R, c = rem / (R / 8), p = rem % (R / 8);
      const int j = rank + CS * i, tok = 8 * j + c;
      if (j < (MTT / 8) && tok < M)
        *reinterpret_cast<uint4*>(out + (size_t)tok * N + row0 + 8 * p) =
            *reinterpret_cast<const uint4*>(stg + tok * PR + 8 * p);
    }
  }
  if constexpr (TR != 0) {
    if (g == 0 && t == 0) tr[17] = clock64();
    bar_named(1, NCT);
    if (g == 0 && t == 0) {
      tr[6] = clock64();
      tr[7] = gtimer();
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int encode_x(CUtensorMap* map, const void* x, int M, int K) {   // {64, M, K / 64}: one k64 block of M rows
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  const cuuint32_t box[3] = {64u, (cuuint32_t)M, 1u};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}

template <int MT, int NWG, int CS, int ST, int MODE, int TR, int KGR, int SPLIT, int OPT>
static int launch(const void* x, const void* wq, const void* rbase, const void* recs, void* out, int M, int N, int K,
                  cudaStream_t st, void* trace, void* scratch, void* tick) {
  constexpr int JJ = (MT / 8 + CS - 1) / CS;
  constexpr bool TS = (OPT & 2097152) != 0;
  constexpr int MTT = TS ? 2 * MT : MT;
  constexpr int NCH = (SPLIT || TS) ? 1 : NWG, R = 64 * NCH, NG = SPLIT ? 1 : NWG;
  constexpr int INBOX = CS > 1 ? (CS - 1) * NG * JJ * 128 * 16 : 0;
  constexpr int NWR = (OPT & 256) ? ((OPT >> 12) & 15) : ST;
  constexpr int EFXB = (OPT & 512) ? ((OPT & 1024) ? 96 : 64) * 256 + (SPLIT ? 4 : 4 * NWG) * 8 * 8 * 8 : 0;
  constexpr int SMEM = 2048 + ST * MTT * 128 + NWR * NCH * kChunk + INBOX + EFXB;
  static_assert(SMEM <= 232448, "shared memory");
  constexpr int KG = KGR % 10;
  auto kern = w12_gemm<MT, NWG, CS, ST, MODE, TR, KGR, SPLIT, OPT>;
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 10;
    configured = true;
  }
  const int KB = K / 64;
  if (M < 1 || M > MTT || M > 256 || N % R || K % 128 || KB / 2 < KG * CS || KB > 254 || (TR && !trace) ||
      (KG > 1 && (!scratch || !tick)))
    return 11;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wq) | reinterpret_cast<uintptr_t>(out)) % 16)
    return 14;
  CUtensorMap map;
  if (int rc = encode_x(&map, x, M, K)) return rc;
  (void)cudaGetLastError();
  const dim3 grid((N / R) * KG * CS), block(128 * NWG + ((OPT & 768) ? 64 : 32));
  const uint8_t* w8 = static_cast<const uint8_t*>(wq);
  const uint8_t* b8 = static_cast<const uint8_t*>(rbase);
  const uint32_t* r32 = static_cast<const uint32_t*>(recs);
  __nv_bfloat16* o16 = static_cast<__nv_bfloat16*>(out);
  long long* t64 = static_cast<long long*>(trace);
  float* sc = static_cast<float*>(scratch);
  unsigned long long* tk = static_cast<unsigned long long*>(tick);
  if constexpr (CS == 1) {
    kern<<<grid, block, SMEM, st>>>(map, w8, b8, r32, o16, M, N, K, t64, sc, tk);
  } else {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kern, map, w8, b8, r32, o16, M, N, K, t64, sc, tk) != cudaSuccess) return 12;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}

template <int MT, int NWG, int CS, int ST, int MODE, int TR, int KGR, int SPLIT, int OPT>
static int occupancy() {   // co-resident clusters of CS for this footprint (one CTA per SM)
  constexpr int JJ = (MT / 8 + CS - 1) / CS;
  constexpr int NCH = SPLIT ? 1 : NWG;
  constexpr int INBOX = CS > 1 ? (CS - 1) * NCH * JJ * 128 * 16 : 0;
  constexpr int NWR = (OPT & 256) ? ((OPT >> 12) & 15) : ST;
  constexpr int EFXB = (OPT & 512) ? ((OPT & 1024) ? 96 : 64) * 256 + (SPLIT ? 4 : 4 * NWG) * 8 * 8 * 8 : 0;
  constexpr int SMEM = 2048 + ST * MT * 128 + NWR * NCH * kChunk + INBOX + EFXB;
  auto kern = w12_gemm<MT, NWG, CS, ST, MODE, TR, KGR, SPLIT, OPT>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return -1;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(CS * 64);
  c.blockDim = dim3(128 * NWG + ((OPT & 768) ? 64 : 32));
  c.dynamicSmemBytes = SMEM;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = CS;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  c.attrs = a;
  c.numAttrs = 1;
  int n = -1;
  if (cudaOccupancyMaxActiveClusters(&n, kern, &c) != cudaSuccess) return -2;
  return n;
}
}  // namespace bf16_w12

// cfg: 0 unpooler, per-lane escape records; 1 pooler, per-lane; 2 unpooler, per-warp; 3 pooler, per-warp.
inline void bf16_w12_run(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView wq,
    const tvm::ffi::TensorView rbase,
    const tvm::ffi::TensorView recs,
    const tvm::ffi::TensorView out,
    const int64_t cfg) {
  using namespace host;
  auto M = SymbolicSize{"m"}, K = SymbolicSize{"k"}, N = SymbolicSize{"n"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
  CHECK_HOST(rbase.numel() >= n && recs.numel() >= static_cast<int64_t>(n / 16) * 64) << "bf16_w12: encoded weight";
  const DLDevice dev = device.unwrap();
  auto s = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
  const void *xp = x.data_ptr(), *wp = wq.data_ptr(), *bp = rbase.data_ptr(), *rp = recs.data_ptr();
  void* op = out.data_ptr();
  int rc = 99;
  if (cfg == 0) rc = bf16_w12::launch<128, 2, 2, 6, 0, 0, 1, 0, 232>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  if (cfg == 1) rc = bf16_w12::launch<128, 2, 2, 8, 0, 0, 1, 1, 69704>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  if (cfg == 2) rc = bf16_w12::launch<128, 2, 2, 6, 0, 0, 1, 0, 0>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  if (cfg == 3) rc = bf16_w12::launch<128, 2, 2, 8, 0, 0, 1, 1, 0>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  // 4..7: token split (TS), one launch up to 256 tokens, on the streams of configs 1, 3 (one chunk a stage), 0, 2 (two)
  if (cfg == 4) rc = bf16_w12::launch<128, 2, 2, 5, 0, 0, 1, 0, 2097224>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  if (cfg == 5) rc = bf16_w12::launch<128, 2, 2, 5, 0, 0, 1, 0, 2097152>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  if (cfg == 6) rc = bf16_w12::launch<128, 2, 2, 5, 0, 0, 1, 0, 6291528>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  if (cfg == 7) rc = bf16_w12::launch<128, 2, 2, 5, 0, 0, 1, 0, 6291456>(xp, wp, bp, rp, op, m, n, k, s, nullptr, nullptr, nullptr);
  CHECK_HOST(rc == 0) << "bf16_w12 launch failed, code " << rc;
}

}  // namespace sglang
