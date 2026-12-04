// Routed experts for Muse Spark decode / verify batches: NVFP4 weights, BF16 activations, one persistent kernel.
//
// Each CTA's TMA producer warp streams 18 KB weight stages (128 rows x 256 k, losslessly repacked at load by
// sglang/kernels/ops/moe/muse_spark_w4a16_stream.py) through an mbarrier ring; 8 consumer warps decode them in
// registers and run swap-AB mma.sync (wgmma m64n64 for 33-64-token tiles). Work items (expert, row block, token tile)
// come from a global queue, largest experts first; GEMM2 waits on per-expert GEMM1 completion counters; the kernel
// ends with the post-expert RMSNorm, the routing-weighted sum and a self-reset of its counters.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#define MOE_NODIV 1
#define MOE_FINHOIST 1
#define MOE_CPS3 8
#define TT64_BS_V 128
#define MOE_SPEC 2

#define DEV __device__ __forceinline__

namespace moe {

constexpr int KS = 16;            // k stages per tile (4096 / 256)
constexpr int STAGE_W = 18432;    // packed bytes per weight stage (128 rows x 256 k)
constexpr int CODE_BYTES = 16384;
constexpr int XROWB = 512;        // activation row bytes per stage (swizzled layout)
constexpr int XROWP = 528;        // padded row stride for directly copied rows
constexpr int TTMAX = 32;         // tokens per token tile (64 for batches of TT64_BS and more)
constexpr int TT64_BS = TT64_BS_V;
constexpr int NCW = 8;            // consumer warps
constexpr int NT = (NCW + 1) * 32;
constexpr int MAXS = 8;
constexpr int CPS = 2;            // CTAs per SM (small batches: 3, see MOE_CPS3)
constexpr int MAXG = 320;
constexpr int KMAXP = 16;
constexpr int TPMAX = 4;          // most pieces per tail tile         // most pieces per tile (split-tile ready flags per tile)
constexpr int HDIM = 4096;
constexpr int NCB = 128;          // fused items per expert (32 inter columns each)
constexpr int XROWF = 1040;       // fused GEMM1 activation row stride (512 k per stage + 16 B pad)
constexpr int SIS = 80;           // fused inter tile row stride (32 bf16 + 16 B pad)
constexpr int FUSED_SMEM = 2816;  // fused launches: k-half partials (2 KB) + inter tile (8 x 80 B)


struct RouteSmem {
  int cnt[32];
  int ntt[32];
  int off[33];      // slot offsets
  int offp[33];     // slot offsets with each expert padded to a multiple of 8 (partial-sum blocks)
  int cp[2][33];    // queue item prefix per phase (chunks)
  int tb[2][33];    // tile id prefix per phase (by queue rank: LPT launches order experts by size)
  int order[32];    // queue rank -> local expert (identity unless LPT)
  int nitems[3];    // chunk counts per phase, then total incl. finalize items
  int kch[2];       // pieces per tile (GEMM1, GEMM2) for this call
  int tails[2];     // tiles at the end of each phase split in tp[ph] pieces (the critical tail)
  int tp[2];
};

struct Params {
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const int* ids;
  const float* topw;
  const __nv_bfloat16* x;
  __nv_bfloat16* xs;         // gathered activations, [KS][maxslots][256], chunks swizzled by slot & 7
  __nv_bfloat16* inter;      // GEMM1 output, same layout
  __nv_bfloat16* y;          // [slots][4096] expert outputs (bf16: half the write + re-read traffic)
  float* ss;                 // [slots] post-norm sum of squares (self-resetting)
  const float* nw;           // 1 + post_norm_w
  __nv_bfloat16* out;
  float* acc1;               // GEMM1 split-tile partial sums: [piece-1][8-token block][row block][warp][lane]
  float* acc2;               // GEMM2 split-tile partial sums
  int* tcnt;                 // [2][maxtiles][4] split-piece ready flags (self-resetting)
  int* done;                 // [2][32] finished tiles per expert (self-resetting)
  int* sync;                 // [0] exit count, [1] gather barrier, [2] work queue (self-resetting)
  int bs, ls, nstages, slot_bytes, slot_base, tt, maxslots, gather, kch1, kch2, maxtiles, blocks;
  int nfmax;                 // wide launches: n-frags of the activation slot (segment stride nfmax KB)
  uint32_t nsmagic;          // floor((2^32 - 1) / nstages) + 1: it / nstages == umulhi(it, nsmagic) for it < 2^29
  const uint8_t* w1f;        // fused: GEMM1 [expert][NCB column blocks][8 stages] (64 rows x 512 k per stage)
  const uint8_t* w2s;        // fused: W2 slices [expert][NCB column blocks][4 stages] (1024 rows x 32 k)
  float* yacc;               // fused: [slots][4096] fp32 GEMM2 sums, positions permuted (self-resetting)
  int fstatic;               // fused: CTA b takes queue items b, b + G, ... (no atomics)
  int tailmode;              // critical-tail splitting: 0 off, 1 GEMM1 + GEMM2 tails, 2 GEMM2 tail
  int g2r;                   // GEMM2 pieces red.add-ed into yacc (0: v55's tiles / split protocol)
  int efence;                // tile epilogues: 1 = one thread fences after the barrier
  int fpace;                 // 1: the producer holds at most one finalize item at a time
  int g2tail;                // owner-less GEMM2 launches: the last g2tail x G / 8 tiles in g2p pieces (0: none)
  int g2p;                   // pieces per owner-less GEMM2 tail tile (<= KS)
  int* smcnt;                // fused ranked claims: CTAs per SM id [256], rank queues [256 + r], tail [264]
};

// ring use count -> lap (slot = it - lap * nstages, parity = lap & 1) without an integer division
DEV int ring_q(const Params& p, int it) {
  return (int)__umulhi((uint32_t)it, p.nsmagic);
}

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory");
}
DEV void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
DEV bool mbar_try(uint64_t* b, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(b)), "r"(par) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint64_t* b, uint32_t par) { while (!mbar_try(b, par)) {} }
DEV void tma_1d(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEV void tma_1d_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
DEV uint64_t policy_evict_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
DEV uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
DEV void bar_consumers() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

DEV void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t mul_lo(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.lo.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t mad_lo(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
DEV uint32_t mad_hi(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// wgmma (wide launches): activations as [k stage][64-k segment][padded slot][64 bf16], 16 B chunks
// XOR-swizzled by slot & 7 -- the 128 B-swizzled K-major B layout (8-row atoms of 1 KB)
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void fence_a4(uint32_t (&a)[4][4]) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[j][0]), "+r"(a[j][1]), "+r"(a[j][2]), "+r"(a[j][3]) :: "memory");
}
DEV void fence_acc32(float (&a)[32]) {
  #pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// The four bf16x2 operands of a code word, sign + 3 magnitude bits per half at {6, 7, 8, 15} (see _TERMS_ENC)
DEV void dec4(uint32_t w, uint32_t& a0r, uint32_t& a1r, uint32_t& a2r, uint32_t& a3r) {
  a0r = w & 0x81C081C0u;
  a1r = mul_lo(w, 64u) & 0x81C081C0u;
  a2r = (mul_lo(w, 4u) ^ (w >> 6)) & 0x81C081C0u;
  a3r = __funnelshift_l(w, w, 12) & 0x81C081C0u;   // rotate (SHF.L.W)
}
// bf16x2 {scale(row g), scale(row g + 8)} of k-block j (jodd = j & 1) from its scale word
DEV uint32_t scale_pair(uint32_t swd, int jodd) {
  // one LOP3 ((x & mask) | bias): a SASS LOP3 holds one immediate, so the bias comes from a register
  uint32_t bias, r;
  asm("mov.b32 %0, 0x70007000;" : "=r"(bias));
  asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;" : "=r"(r) : "r"(jodd ? __funnelshift_l(swd, swd, 8) : swd), "r"(bias));
  return r;
}
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128 B swizzle, 8-row atoms 1 KB apart
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wg_mma64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {   // m64n64k16, A from registers
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
DEV __nv_bfloat162 u2bf(uint32_t x) { return *reinterpret_cast<__nv_bfloat162*>(&x); }
DEV uint32_t bf2u(__nv_bfloat162 x) { return *reinterpret_cast<uint32_t*>(&x); }

// Routing and the work queue layout; every CTA computes the same result. Slots of
// expert e are [off[e], off[e] + cnt[e]), tokens ascending. Queue items: GEMM1 chunks
// (expert, row block, token tile, k chunk), GEMM2 chunks, then one finalize item per token.
DEV void compute_routing(RouteSmem& rs, uint32_t* mask, int* pp, uint16_t* tok, const int* ids,
                         int bs, int ls, int TT, int kch1, int kch2, int tid, bool padded, bool fused = false,
                         int tailmode = 0, int g2r = 0, bool split = false, int g2tail = 0, int g2p = TPMAX,
                         bool lpt = false) {
  const int MW = (bs + 31) >> 5;
  // split (fused launches): the 8 consumer warps route (named barrier) while the producer warp claims its first item
  const int nthr = split ? NCW * 32 : NT;
  if (split && tid >= nthr) return;
  for (int i = tid; i < 32 * MW; i += nthr) mask[i] = 0;
  if (split) bar_consumers(); else __syncthreads();
  const int P = bs * 8;
  for (int r = tid; r < P; r += nthr) {
    const int e = __ldg(ids + r) - ls;
    if (e >= 0 && e < 32) atomicOr(&mask[e * MW + (r >> 8)], 1u << ((r >> 3) & 31));
  }
  if (split) bar_consumers(); else __syncthreads();
  if (tid < 32) {
    int run = 0;
    for (int w = 0; w < MW; ++w) {
      pp[tid * MW + w] = run;
      run += __popc(mask[tid * MW + w]);
    }
    rs.cnt[tid] = run;
    const int ntt = (run + TT - 1) / TT;
    rs.ntt[tid] = ntt;
    int v[4] = {run, (run + 7) & ~7, (fused ? NCB : 64) * ntt, fused ? 0 : 32 * ntt};
    int rank = tid;
    if (lpt) {
      rank = 0;
      #pragma unroll 8
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, run, j);
        rank += (cj > run || (cj == run && j < tid)) ? 1 : 0;
      }
    }
    rs.order[rank] = tid;
    __syncwarp();
    const int er = rs.order[tid];   // the expert at queue rank tid
    int vr[2] = {__shfl_sync(0xffffffffu, v[2], er), __shfl_sync(0xffffffffu, v[3], er)};
    int inclr[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      int a = vr[q];
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int b = __shfl_up_sync(0xffffffffu, a, d);
        if (tid >= d) a += b;
      }
      inclr[q] = a;
    }
    int incl[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      int a = v[q];
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int b = __shfl_up_sync(0xffffffffu, a, d);
        if (tid >= d) a += b;
      }
      incl[q] = a;
    }
    // pieces per tile: fixed (kch > 0) or, for kch = -kmax, the fewest (up to kmax) that give ~7/8 of
    // the CTAs an item -- at small batches each CTA's chain of k stages, not DRAM, is the critical path
    const int T1 = __shfl_sync(0xffffffffu, incl[2], 31), T2 = __shfl_sync(0xffffffffu, incl[3], 31);
    const int thr = (int)gridDim.x - ((int)gridDim.x >> 3);
    int k1 = kch1, k2 = kch2;
    // auto: as many pieces as fit one item per CTA (pieces may differ by a stage), so the longest
    // chain of k stages on any CTA is ~16 * tiles / CTAs instead of a power-of-2 multiple of it
    if (k1 < 0) k1 = max(1, min(-k1, (int)gridDim.x / max(T1, 1)));
    if (k2 < 0) k2 = max(1, min(-k2, (int)gridDim.x / max(T2, 1)));
    if (fused) { k1 = 1; k2 = 1; }
    if (g2r > 1 && !fused && !padded && k2 == 1) k2 = g2r;   // GEMM2 pieces without an owner (red.add)
    rs.off[tid] = incl[0] - v[0];
    rs.offp[tid] = incl[1] - v[1];
    rs.tb[0][tid] = inclr[0] - vr[0];   // by rank
    rs.tb[1][tid] = inclr[1] - vr[1];
    rs.cp[0][tid] = (incl[2] - v[2]) * k1;
    rs.cp[1][tid] = (incl[3] - v[3]) * k2;
    __syncwarp();
    if (tid == 31) {
      rs.off[32] = incl[0]; rs.offp[32] = incl[1];
      rs.cp[0][32] = T1 * k1; rs.cp[1][32] = T2 * k2;
      rs.tb[0][32] = T1; rs.tb[1][32] = T2;
      // the critical tail: GEMM1's last partial wave, then the GEMM2 tiles of the experts it holds
      int S1 = 0, P1 = 1, S2 = 0, P2 = 1;
      if (tailmode && !fused && !padded && k1 == 1 && k2 == 1 && T1 > 0) {
        const int G = (int)gridDim.x;
        const int r1 = T1 > G ? T1 % G : T1;
        if (T1 > G && r1 > 0 && tailmode == 1) { P1 = min(TPMAX, G / r1); S1 = P1 >= 2 ? r1 : 0; if (!S1) P1 = 1; }
        int el = 0;
        while (el < 31 && rs.tb[0][el + 1] <= T1 - r1) ++el;
        S2 = T2 - rs.tb[1][el];
        P2 = S2 > 0 ? min(TPMAX, G / S2) : 1;
        if (P2 < 2) { P2 = 1; S2 = 0; }
      }
      if (g2tail > 0 && g2r > 1 && !fused && !padded && k2 == g2r && T2 > 0) {
        // owner-less GEMM2 pieces: the last S2 tiles in queue order (the last wave) in TPMAX pieces
        S2 = min(T2, (g2tail * (int)gridDim.x) >> 3);
        P2 = g2p;
      }
      const int n1 = (T1 - S1) * k1 + S1 * P1, n2 = (T2 - S2) * k2 + S2 * P2;
      rs.tails[0] = S1; rs.tails[1] = S2; rs.tp[0] = P1; rs.tp[1] = P2;
      rs.nitems[0] = n1;
      rs.nitems[1] = n1 + n2;
      rs.nitems[2] = n1 + n2 + bs;
      rs.kch[0] = k1; rs.kch[1] = k2;
    }
  }
  if (padded) for (int i = tid; i < P + 256; i += nthr) tok[i] = 0xFFFF;   // pad slots: no token
  if (split) bar_consumers(); else __syncthreads();
  for (int r = tid; r < P; r += nthr) {
    const int e = __ldg(ids + r) - ls;
    if (e >= 0 && e < 32) {
      const int t = r >> 3, w = t >> 5;
      tok[(padded ? rs.offp[e] : rs.off[e]) + pp[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u))] = (uint16_t)t;
    }
  }
  if (split) bar_consumers(); else __syncthreads();
}

// Work item decoded from the queue index.
struct Item { int type, e, rb, tt, kc, npc; };   // type 1/2 GEMM1/2 chunk, 3 finalize (e = token), 0 end

DEV Item decode_item(const RouteSmem& rs, int idx, int kch1, int kch2) {
  Item it{0, 0, 0, 0, 0, 1};
  if (idx >= rs.nitems[2]) return it;
  if (idx >= rs.nitems[1]) { it.type = 3; it.e = idx - rs.nitems[1]; return it; }
  const int ph = idx >= rs.nitems[0] ? 1 : 0;
  const int x = idx - (ph ? rs.nitems[0] : 0);
  // whole tiles (npc0 pieces each), then the phase tail (tp pieces each), in tile order; within a tile
  // pieces npc-1 .. 1 first, the owner piece 0 last, so an owner never waits on a piece queued behind it
  const int npc0 = ph ? kch2 : kch1;
  const int T = rs.tb[ph][32], S = rs.tails[ph], P = rs.tp[ph], nb = (T - S) * npc0;
  int tile, npc, r;
  if (x < nb) { tile = x / npc0; npc = npc0; r = x - tile * npc0; }
  else { const int y = x - nb; tile = T - S + y / P; npc = P; r = y - (y / P) * P; }
  int e = 0;
  while (rs.tb[ph][e + 1] <= tile) ++e;
  const int local = tile - rs.tb[ph][e];
  e = rs.order[e];
  const int ntt = rs.ntt[e];
  it.type = ph + 1; it.e = e; it.kc = npc - 1 - r; it.npc = npc; it.rb = local / ntt; it.tt = local % ntt;
  return it;
}

template <int NF>
struct AccSplit { static constexpr int value = NF == 1 ? 4 : (NF == 2 ? 2 : 1); };

// One stage for one warp: 16 rows x 256 k, NF n-frags of 8 tokens.
template <int NF, int AS>
DEV void compute_stage(const uint8_t* st, int warp, int lane, uint32_t xrow, uint32_t xstride8, int sw, bool seg,
                       float (&acc)[AS][NF][4]) {
  const int mat = lane >> 3;
  const uint8_t* cbase = st + warp * 4 * 512 + lane * 16;
  const uint8_t* sbase = st + CODE_BYTES + warp * 4 * 64 + (lane >> 2) * 8;
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 q = *reinterpret_cast<const uint4*>(cbase + kb * 512);
    const uint2 s = *reinterpret_cast<const uint2*>(sbase + kb * 64);
    constexpr bool WIDE = NF > 4;   // 64-token tiles: B fragments one n-frag at a time
    uint32_t b[WIDE ? 1 : NF][8];
    // seg (wide launches): xrow = activation base, xstride8 = 64-k segment stride, rows 128 B with
    // chunks swizzled by row & 7; else 512 B rows (padded or swizzled by sw)
    const uint32_t c0 = seg ? kb * xstride8 + (lane & 7) * 128 + ((mat ^ (lane & 7)) << 4)
                            : (uint32_t)(((kb * 8 + mat) ^ sw) * 16);
    const uint32_t c1 = seg ? kb * xstride8 + (lane & 7) * 128 + (((4 + mat) ^ (lane & 7)) << 4)
                            : (uint32_t)(((kb * 8 + 4 + mat) ^ sw) * 16);
    const uint32_t fstride = seg ? 8 * 128 : xstride8;   // n-frag (8 rows) stride
    if constexpr (!WIDE) {
      #pragma unroll
      for (int i = 0; i < NF; ++i) {
        ldsm_x4(b[i][0], b[i][1], b[i][2], b[i][3], xrow + i * fstride + c0);
        ldsm_x4(b[i][4], b[i][5], b[i][6], b[i][7], xrow + i * fstride + c1);
      }
    }
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    uint32_t A[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = qw[j];
      uint32_t a0r, a1r, a2r, a3r;
      dec4(w, a0r, a1r, a2r, a3r);   // see _TERMS_ENC in prepare
      const uint32_t swd = (j < 2) ? s.x : s.y;
      // bf16x2 {scale(row g), scale(row g+8)} for this k16 group
      const uint32_t sc = scale_pair(swd, j & 1);
      const __nv_bfloat162 S2 = u2bf(sc);
      const __nv_bfloat162 slo = __low2bfloat162(S2), shi = __high2bfloat162(S2);
      const uint32_t a0 = bf2u(__hmul2(u2bf(a0r), slo));
      const uint32_t a1 = bf2u(__hmul2(u2bf(a1r), shi));
      const uint32_t a2 = bf2u(__hmul2(u2bf(a2r), slo));
      const uint32_t a3 = bf2u(__hmul2(u2bf(a3r), shi));
      if constexpr (WIDE) {
        A[j][0] = a0; A[j][1] = a1; A[j][2] = a2; A[j][3] = a3;
      } else {
        const int bi = (j >> 1) * 4 + (j & 1) * 2;
        #pragma unroll
        for (int i = 0; i < NF; ++i) mma16816(acc[j % AS][i], a0, a1, a2, a3, b[i][bi], b[i][bi + 1]);
      }
    }
    if constexpr (WIDE) {
      #pragma unroll
      for (int i = 0; i < NF; ++i) {
        ldsm_x4(b[0][0], b[0][1], b[0][2], b[0][3], xrow + i * fstride + c0);
        ldsm_x4(b[0][4], b[0][5], b[0][6], b[0][7], xrow + i * fstride + c1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int bi = (j >> 1) * 4 + (j & 1) * 2;
          mma16816(acc[j % AS][i], A[j][0], A[j][1], A[j][2], A[j][3], b[0][bi], b[0][bi + 1]);
        }
      }
    }
  }
}


// One stage for one warp of a 64-token tile (wide launches): the warp's 16 rows x 256 k of
// dequantized weights are the register A operand of its warpgroup's m64n64k16 wgmmas; the
// activation tile (64 tokens) is B straight from shared memory. A is double-buffered across the
// four 64-k blocks so decoding block kb+1 overlaps the wgmmas of block kb.
DEV void compute_stage_wg(const uint8_t* st, int warp, int lane, uint32_t xbase, uint32_t kseg, float (&acc)[32]) {
  const uint8_t* cbase = st + warp * 4 * 512 + lane * 16;
  const uint8_t* sbase = st + CODE_BYTES + warp * 4 * 64 + (lane >> 2) * 8;
  uint32_t A[2][4][4];
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 q = *reinterpret_cast<const uint4*>(cbase + kb * 512);
    const uint2 s = *reinterpret_cast<const uint2*>(sbase + kb * 64);
    const int bf = kb & 1;
    if (kb >= 2) { wg_wait<1>(); fence_a4(A[bf]); }   // the group that read A[bf] is done
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = qw[j];
      uint32_t a0r, a1r, a2r, a3r;
      dec4(w, a0r, a1r, a2r, a3r);   // see _TERMS_ENC in prepare
      const uint32_t swd = (j < 2) ? s.x : s.y;
      // bf16x2 {scale(row g), scale(row g+8)} for this k16 group
      const uint32_t sc = scale_pair(swd, j & 1);
      const __nv_bfloat162 S2 = u2bf(sc);
      const __nv_bfloat162 slo = __low2bfloat162(S2), shi = __high2bfloat162(S2);
      const uint32_t a0 = bf2u(__hmul2(u2bf(a0r), slo));
      const uint32_t a1 = bf2u(__hmul2(u2bf(a1r), shi));
      const uint32_t a2 = bf2u(__hmul2(u2bf(a2r), slo));
      const uint32_t a3 = bf2u(__hmul2(u2bf(a3r), shi));
      A[bf][j][0] = a0; A[bf][j][1] = a1; A[bf][j][2] = a2; A[bf][j][3] = a3;
    }
    wg_fence();
    #pragma unroll
    for (int j = 0; j < 4; ++j) wg_mma64(acc, A[bf][j], make_desc(xbase + kb * kseg + j * 32));
    wg_commit();
  }
  wg_wait<0>();
  fence_a4(A[0]); fence_a4(A[1]);
  fence_acc32(acc);
}

template <int PH, int NF, bool W>
DEV void tile_epilogue(const Params& p, const RouteSmem& rs, float (&acc)[NF][4], int e, int rb, int Tt, int slot0,
                       int nfa, int warp, int lane, int tid) {
  if (PH == 1) {
    const float sc = __ldg(p.gs1 + e) * 128.f;
    const int j = rb * 64 + warp * 8 + (lane >> 2);
    const int jks = j >> 8, jkk = j & 255, jch = jkk >> 3, jwi = jkk & 7;
    // W: [64-k segment][slot][64] with 16 B chunks ^ (slot & 7); else [k stage][slot][256]
    const int jch2 = (j >> 3) & 7;
    __nv_bfloat16* ibase = W ? p.inter + (size_t)(j >> 6) * p.maxslots * 64 + jwi
                             : p.inter + (size_t)jks * p.maxslots * 256 + jwi;
    #pragma unroll
    for (int i = 0; i < NF; ++i) {
      if (i < nfa) {
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
          const int n = i * 8 + 2 * (lane & 3) + d;
          if (n < Tt) {
            const int slot = slot0 + n;
            const float g = acc[i][d] * sc, u = acc[i][2 + d] * sc;
            const float v = g / (1.f + __expf(-g)) * u;
            if (W) ibase[(size_t)slot * 64 + ((jch2 ^ (slot & 7)) << 3)] = __float2bfloat16_rn(v);
            else ibase[(size_t)slot * 256 + ((jch ^ (slot & 7)) << 3)] = __float2bfloat16_rn(v);
          }
        }
      }
    }
  } else {
    const float sc = __ldg(p.gs2 + e) * 128.f;
    const int o = rb * 128 + warp * 16 + (lane >> 2);
    const float n_lo = __ldg(p.nw + o), n_hi = __ldg(p.nw + o + 8);
    #pragma unroll
    for (int i = 0; i < NF; ++i) {
      if (i < nfa) {
        float part[2];
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
          const int n = i * 8 + 2 * (lane & 3) + d;
          const float ylo = acc[i][d] * sc, yhi = acc[i][2 + d] * sc;
          part[d] = 0.f;
          if (n < Tt) {
            __nv_bfloat16* yr = p.y + (size_t)(slot0 + n) * HDIM;
            yr[o] = __float2bfloat16_rn(ylo);
            yr[o + 8] = __float2bfloat16_rn(yhi);
            const float a = ylo * n_lo, b = yhi * n_hi;
            part[d] = a * a + b * b;
          }
        }
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
          float v = part[d];
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          v += __shfl_xor_sync(0xffffffffu, v, 16);
          const int n = i * 8 + 2 * (lane & 3) + d;
          if (lane < 4 && n < Tt) atomicAdd(p.ss + slot0 + n, v);
        }
      }
    }
  }
  // tile complete: publish for GEMM2's activation loads (PH 1) or the finalize (PH 2)
  if (p.efence) {   // one fence after the barrier: cumulative over the CTA's writes (as cooperative groups' grid sync)
    bar_consumers();
    if (tid == 0) { __threadfence(); atomicAdd(p.done + (PH - 1) * 32 + e, 1); }
  } else {
    __threadfence();
    bar_consumers();
    if (tid == 0) atomicAdd(p.done + (PH - 1) * 32 + e, 1);
  }
}

// GEMM2 piece without an owner (g2r): red.add the raw partial outputs into yacc [slot][4096] (gs2 * 128 is
// applied by the finalize), then count the piece.
template <int NF>
DEV void tile_epilogue_red(const Params& p, float (&acc)[NF][4], int e, int rb, int Tt, int slot0, int nfa, int warp,
                           int lane, int tid, int nst) {   // nst: this piece's k stages (the counter's increment)
  const int o = rb * 128 + warp * 16 + (lane >> 2);
  #pragma unroll
  for (int i = 0; i < NF; ++i) {
    if (i < nfa) {
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        const int n = i * 8 + 2 * (lane & 3) + d;
        if (n < Tt) {
          float* yr = p.yacc + (size_t)(slot0 + n) * HDIM + o;
          atomicAdd(yr, acc[i][d]);
          atomicAdd(yr + 8, acc[i][2 + d]);
        }
      }
    }
  }
  if (p.efence) {
    bar_consumers();
    if (tid == 0) { __threadfence(); atomicAdd(p.done + 32 + e, nst); }
  } else {
    __threadfence();
    bar_consumers();
    if (tid == 0) atomicAdd(p.done + 32 + e, nst);
  }
}

DEV void red_add_v4(float4* addr, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// One queue chunk: kch k-stages of one tile. Whole-tile chunks finish in registers; split
// tiles accumulate into a fragment-ordered buffer and the last chunk runs the epilogue.
template <int PH, int NF, bool W, bool G2 = false, bool NS = false>
DEV void run_chunk(const Params& p, const RouteSmem& rs, uint8_t* slots, uint64_t* full, uint64_t* empty,
                   int* s_flag, int& it, int e, int rb, int tt, int kc, int npc, int warp, int lane, int tid) {
  const int kch = (kc + 1) * KS / npc - kc * KS / npc;   // pieces may differ by one k stage
  const int Te = rs.cnt[e];
  const int Tt = min(p.tt, Te - tt * p.tt);
  const int nfa = (Tt + 7) >> 3;
  const int slot0 = (W ? rs.offp[e] : rs.off[e]) + tt * p.tt;
  const bool direct = (PH == 1) && !p.gather;
  constexpr bool WG = W && NF == 8;   // 64-token tile: wgmma
  float accw[WG ? 32 : 1];
  #pragma unroll
  for (int i = 0; i < (WG ? 32 : 1); ++i) accw[i] = 0.f;
  const int sw = direct ? 0 : ((slot0 + lane) & 7);
  const uint32_t xstride = direct ? XROWP : XROWB;
  constexpr int AS = AccSplit<NF>::value;
  float accs[AS][NF][4];
  #pragma unroll
  for (int a = 0; a < AS; ++a)
    #pragma unroll
    for (int i = 0; i < NF; ++i) { accs[a][i][0] = accs[a][i][1] = accs[a][i][2] = accs[a][i][3] = 0.f; }
  for (int k = 0; k < kch; ++k) {
    const int q = ring_q(p, it);
    const int s = it - q * p.nstages;
    const uint32_t par = q & 1;
    mbar_wait(&full[s], par);
    const uint8_t* st = slots + (size_t)s * p.slot_bytes;
    if constexpr (WG) compute_stage_wg(st, warp, lane, smem_u32(st + STAGE_W), p.nfmax * 1024, accw);
    else if constexpr (W) compute_stage<NF, AS>(st, warp, lane, smem_u32(st + STAGE_W), p.nfmax * 1024, 0, true, accs);
    else compute_stage<NF, AS>(st, warp, lane, smem_u32(st + STAGE_W) + (lane & 7) * xstride, 8 * xstride, sw, false, accs);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    ++it;
  }
  float acc[NF][4];
  #pragma unroll
  for (int i = 0; i < NF; ++i)
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      float v = accs[0][i][c];
      #pragma unroll
      for (int a = 1; a < AS; ++a) v += accs[a][i][c];
      acc[i][c] = WG ? accw[(i * 4 + c) % (WG ? 32 : 1)] : v;
    }
  if constexpr (G2) {   // g2r-only instance: GEMM2 pieces red.add, GEMM1 tiles are whole
    if constexpr (PH == 2) tile_epilogue_red<NF>(p, acc, e, rb, Tt, slot0, nfa, warp, lane, tid, kch);
    else tile_epilogue<1, NF, W>(p, rs, acc, e, rb, Tt, slot0, nfa, warp, lane, tid);
    return;
  }
  if (PH == 2 && !W && p.g2r) {
    tile_epilogue_red<NF>(p, acc, e, rb, Tt, slot0, nfa, warp, lane, tid, kch);
    return;
  }
  if (!NS && npc > 1) {   // NS: an instance whose launches never split tiles
    const int rbc = PH == 1 ? 64 : 32;
    const int blk = (rs.offp[e] + tt * p.tt) >> 3;
    const size_t piece_stride = (size_t)p.blocks * rbc * NCW * 32;
    float4* buf = reinterpret_cast<float4*>(PH == 1 ? p.acc1 : p.acc2);
    const int tile = rs.tb[PH - 1][e] + rb * rs.ntt[e] + tt;
    int* flg = p.tcnt + ((PH - 1) * p.maxtiles + tile) * KMAXP;
    if (kc != 0) {
      // non-owner piece: publish partial sums, then a ready flag
      float4* dst = buf + (size_t)(kc - 1) * piece_stride;
      #pragma unroll
      for (int i = 0; i < NF; ++i)
        if (i < nfa) __stcg(dst + (((size_t)(blk + i) * rbc + rb) * NCW + warp) * 32 + lane,
                            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]));
      __threadfence();
      bar_consumers();
      if (tid == 0) atomicExch(flg + kc, 1);
      return;
    }
    // owner: wait for all other pieces at once (one thread per flag), then load their partial
    // sums together -- one L2 round trip instead of one per piece
    if (tid < npc - 1) {
      while (ld_acquire(flg + 1 + tid) == 0) {}
      flg[1 + tid] = 0;
    }
    bar_consumers();
    for (int q = 1; q < npc; ++q) {
      const float4* src = buf + (size_t)(q - 1) * piece_stride;
      #pragma unroll
      for (int i = 0; i < NF; ++i) {
        if (i < nfa) {
          const float4 v = __ldcg(src + (((size_t)(blk + i) * rbc + rb) * NCW + warp) * 32 + lane);
          acc[i][0] += v.x; acc[i][1] += v.y; acc[i][2] += v.z; acc[i][3] += v.w;
        }
      }
    }
  }
  tile_epilogue<PH, NF, W>(p, rs, acc, e, rb, Tt, slot0, nfa, warp, lane, tid);
}


// ---- fused GEMM1 + GEMM2 items (tiny batches: every expert has <= 8 tokens) ----
// One k16 block's A fragments (decode as in compute_stage); jodd = j & 1 picks the scale byte pair.
DEV void decode_frag(uint32_t w, uint32_t swd, int jodd, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  uint32_t a0r, a1r, a2r, a3r;
  dec4(w, a0r, a1r, a2r, a3r);   // see _TERMS_ENC in prepare
  const uint32_t sc = scale_pair(swd, jodd);
  const __nv_bfloat162 S2 = u2bf(sc);
  const __nv_bfloat162 slo = __low2bfloat162(S2), shi = __high2bfloat162(S2);
  a0 = bf2u(__hmul2(u2bf(a0r), slo));
  a1 = bf2u(__hmul2(u2bf(a1r), shi));
  a2 = bf2u(__hmul2(u2bf(a2r), slo));
  a3 = bf2u(__hmul2(u2bf(a3r), shi));
}

// W2-slice stage: the warp's 16 x 256 block holds 8 row groups x the item's 2 inter k16 steps -- k16
// block (kb, j) is row group kb * 2 + (j >> 1), inter k16 step j & 1. H: kb in {2H, 2H + 1}, i.e. row
// groups 4H .. 4H + 3 (ar[r]: row group 4H + r). bI: the inter tile's B fragments (k 0-31).
template <int H>
DEV void compute_stage_rows(const uint8_t* st, int warp, int lane, const uint32_t (&bI)[4], float (&ar)[4][4]) {
  const uint8_t* cbase = st + warp * 4 * 512 + lane * 16;
  const uint8_t* sbase = st + CODE_BYTES + warp * 4 * 64 + (lane >> 2) * 8;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int kb = 2 * H + kk;
    const uint4 q = *reinterpret_cast<const uint4*>(cbase + kb * 512);
    const uint2 s = *reinterpret_cast<const uint2*>(sbase + kb * 64);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t a0, a1, a2, a3;
      decode_frag(qw[j], (j < 2) ? s.x : s.y, j & 1, a0, a1, a2, a3);
      mma16816(ar[kk * 2 + (j >> 1)], a0, a1, a2, a3, bI[(j & 1) * 2], bI[(j & 1) * 2 + 1]);
    }
  }
}

// red.add one half stage of partial outputs: yacc position s * 1024 + warp * 128 + g * 16 + h * 8 + row group
// (output row s * 1024 + warp * 128 + row group * 16 + h * 8 + g); yb already holds the s / warp / g / half part.
DEV void red_h2(void* a, uint32_t x, uint32_t y) {
  asm volatile("red.global.add.noftz.v2.f16x2 [%0], {%1, %2};" :: "l"(a), "r"(x), "r"(y) : "memory");
}
DEV uint32_t pack_h2f(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
// v118: fused partial outputs, scaled to y, as f16 (positions as red_rows, in halves)
DEV void red_rows_h(__half* yb, const float (&ar)[4][4], int n0, int Tt, float sc) {
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (n0 + d < Tt) {
      __half* yr = yb + (size_t)(n0 + d) * HDIM;
      red_h2(yr, pack_h2f(ar[0][d] * sc, ar[1][d] * sc), pack_h2f(ar[2][d] * sc, ar[3][d] * sc));
      red_h2(yr + 8, pack_h2f(ar[0][2 + d] * sc, ar[1][2 + d] * sc), pack_h2f(ar[2][2 + d] * sc, ar[3][2 + d] * sc));
    }
  }
}
DEV void red_h4(void* a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("red.global.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4};" :: "l"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// v119: a half-stage's 8 values of token n0 + d contiguous: [ar[0..3][d], ar[0..3][2 + d]]
DEV void red_rows_h8(__half* yb, const float (&ar)[4][4], int n0, int Tt, float sc) {
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (n0 + d < Tt)
      red_h4(yb + (size_t)(n0 + d) * HDIM, pack_h2f(ar[0][d] * sc, ar[1][d] * sc), pack_h2f(ar[2][d] * sc, ar[3][d] * sc),
             pack_h2f(ar[0][2 + d] * sc, ar[1][2 + d] * sc), pack_h2f(ar[2][2 + d] * sc, ar[3][2 + d] * sc));
  }
}
DEV void red_rows(float* yb, const float (&ar)[4][4], int n0, int Tt) {
  #pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (n0 + d < Tt) {
      float* yr = yb + (size_t)(n0 + d) * HDIM;
      red_add_v4(reinterpret_cast<float4*>(yr), make_float4(ar[0][d], ar[1][d], ar[2][d], ar[3][d]));
      red_add_v4(reinterpret_cast<float4*>(yr + 8), make_float4(ar[0][2 + d], ar[1][2 + d], ar[2][2 + d], ar[3][2 + d]));
    }
  }
}

// Fused item: expert e, inter columns cb * 32 .. + 32 for all of e's tokens (<= 8). 8 GEMM1 stages (64 rows
// = 32 gate + 32 up, 512 k each; warp w: rows (w & 3) x 16 = 8 gate + 8 up, k half w >> 2), the k halves
// combined through shared memory and SiLU * up written to a bf16 tile; then 4 W2-slice stages whose
// partial outputs are red.add-ed into yacc. sfu: [0, 2 KB) k-half partials, [2 KB, +640) the inter tile.
DEV void run_fused(const Params& p, const RouteSmem& rs, uint8_t* slots, uint64_t* full, uint64_t* empty, int& it,
                   int e, int cb, float* sfu, int warp, int lane, int tid) {
  const int Tt = min(8, rs.cnt[e]);
  const int slot0 = rs.off[e];
  const float sc2 = __ldg(p.gs2 + e) * 128.f;   // v118: yacc holds y (f16)
  float accs[4][1][4];
  #pragma unroll
  for (int a = 0; a < 4; ++a) { accs[a][0][0] = accs[a][0][1] = accs[a][0][2] = accs[a][0][3] = 0.f; }
  for (int k = 0; k < 8; ++k) {
    const int q = ring_q(p, it);
    const int s = it - q * p.nstages;
    mbar_wait(&full[s], q & 1);
    const uint8_t* st = slots + (size_t)s * p.slot_bytes;
    // token rows past Tt are not in the slot (it holds <= 4 rows of 1040 B): re-read row Tt - 1 (ignored columns)
    compute_stage<1, 4>(st, warp, lane, smem_u32(st + STAGE_W) + (warp >> 2) * 512 + min(lane & 7, Tt - 1) * XROWF,
                        8 * XROWF, 0, false, accs);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    ++it;
  }
  float acc[4];
  #pragma unroll
  for (int c = 0; c < 4; ++c) acc[c] = (accs[0][0][c] + accs[1][0][c]) + (accs[2][0][c] + accs[3][0][c]);
  float4* sred = reinterpret_cast<float4*>(sfu);
  uint8_t* sI = reinterpret_cast<uint8_t*>(sfu) + 2048;
  if (warp >= 4) sred[(warp - 4) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  bar_consumers();
  const int n0 = 2 * (lane & 3);
  if (warp < 4) {
    const float4 o = sred[warp * 32 + lane];
    const float sc = __ldg(p.gs1 + e) * 128.f;
    const int jl = warp * 8 + (lane >> 2);
    const float g0 = (acc[0] + o.x) * sc, g1 = (acc[1] + o.y) * sc;
    const float u0 = (acc[2] + o.z) * sc, u1 = (acc[3] + o.w) * sc;
    const float v0 = n0 < Tt ? g0 / (1.f + __expf(-g0)) * u0 : 0.f;
    const float v1 = n0 + 1 < Tt ? g1 / (1.f + __expf(-g1)) * u1 : 0.f;
    reinterpret_cast<__nv_bfloat16*>(sI + n0 * SIS)[jl] = __float2bfloat16_rn(v0);
    reinterpret_cast<__nv_bfloat16*>(sI + (n0 + 1) * SIS)[jl] = __float2bfloat16_rn(v1);
  }
  bar_consumers();
  uint32_t bI[4];
  ldsm_x4(bI[0], bI[1], bI[2], bI[3], smem_u32(sI) + (lane & 7) * SIS + (lane >> 3) * 16);
  for (int k = 0; k < 4; ++k) {
    const int q = ring_q(p, it);
    const int s = it - q * p.nstages;
    mbar_wait(&full[s], q & 1);
    const uint8_t* st = slots + (size_t)s * p.slot_bytes;
    __half* yb = reinterpret_cast<__half*>(p.yacc) + (size_t)slot0 * HDIM + k * 1024 + warp * 128 + (lane >> 2) * 16;
    {
      float ar[4][4] = {};
      compute_stage_rows<0>(st, warp, lane, bI, ar);
      red_rows_h8(yb, ar, n0, Tt, sc2);
    }
    {
      float ar[4][4] = {};
      compute_stage_rows<1>(st, warp, lane, bI, ar);
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
      red_rows_h8(yb + 8, ar, n0, Tt, sc2);
    }
    ++it;
  }
  // item complete: publish for the finalize (the barrier also guards sfu against the next item); the barrier makes the
  // CTA's red.adds visible to thread 0, whose fence is cumulative (v78's epilogue)
  bar_consumers();
  if (tid == 0) { __threadfence(); atomicAdd(p.done + 32 + e, 1); }
}

// Fused finalize for token t: wait for its experts' items; y = yacc * gs2 * 128; RMSNorm each route (sums of
// squares by a block reduction), weight, sum; zero the yacc rows read. Thread tid reads yacc positions
// qd * 1024 + tid * 4 + c (coalesced), output column qd * 1024 + ob + c * 16 with
// ob = (tid >> 5) * 128 + (tid & 1) * 64 + ((tid >> 1) & 1) * 8 + ((tid >> 2) & 7) (see run_fused).
DEV void fin_load_h(const float* yacc, int slot, int tid, float4 (&v)[4]) {   // v118: f16 rows
  const uint2* yr = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(yacc) + (size_t)slot * HDIM) + tid;
  #pragma unroll
  for (int qd = 0; qd < 4; ++qd) {
    const uint2 u = __ldcg(yr + qd * 256);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v[qd] = make_float4(a.x, a.y, b.x, b.y);
  }
}
DEV void fin_load(const float* yacc, int slot, int tid, float4 (&v)[4]) {
  const float4* yr = reinterpret_cast<const float4*>(yacc + (size_t)slot * HDIM) + tid;
  #pragma unroll
  for (int qd = 0; qd < 4; ++qd) v[qd] = __ldcg(yr + qd * 256);
}
DEV float fin_sq(const float4 (&v)[4], const float (&nwv)[16]) {
  float part = 0.f;
  #pragma unroll
  for (int qd = 0; qd < 4; ++qd) {
    const float a = v[qd].x * nwv[4 * qd], b = v[qd].y * nwv[4 * qd + 1];
    const float c = v[qd].z * nwv[4 * qd + 2], d = v[qd].w * nwv[4 * qd + 3];
    part += a * a + b * b + c * c + d * d;
  }
  return part;
}
DEV void fin_acc(float (&acc)[16], const float4 (&v)[4], float f) {
  #pragma unroll
  for (int qd = 0; qd < 4; ++qd) {
    acc[4 * qd] += v[qd].x * f; acc[4 * qd + 1] += v[qd].y * f;
    acc[4 * qd + 2] += v[qd].z * f; acc[4 * qd + 3] += v[qd].w * f;
  }
}
DEV float warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}
DEV void finalize_fused(const Params& p, const RouteSmem& rs, const uint32_t* mask, const int* pp, int t, float* sfu,
                        int warp, int lane, int tid) {
  const int MW = (p.bs + 31) >> 5;
  const int ob = (tid >> 5) * 128 + (tid & 1) * 8 + ((tid >> 1) & 1) * 64 + ((tid >> 2) & 7);   // v119 layout
  float nwv[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) nwv[i] = __ldg(p.nw + (i >> 2) * 1024 + ob + (i & 3) * 16);
  // route list (sfu[64..]: slots, gs2 * 128, top-k weights, count) by warp 0; lane k polls its expert
  int* rslot = reinterpret_cast<int*>(sfu + 64);
  float* rsc = sfu + 72;
  float* rw = sfu + 80;
  int* rn = reinterpret_cast<int*>(sfu + 88);
  if (warp == 0) {
    int e = -1;
    if (lane < 8) e = __ldg(p.ids + t * 8 + lane) - p.ls;
    const bool loc = lane < 8 && e >= 0 && e < 32;
    const unsigned m = __ballot_sync(0xffffffffu, loc);
    if (loc) {
      const int pos = __popc(m & ((1u << lane) - 1u));
      const int w = t >> 5;
      rslot[pos] = rs.off[e] + pp[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
      rsc[pos] = 1.f;   // v118: yacc holds y
      rw[pos] = __ldg(p.topw + t * 8 + lane);
      while (ld_acquire(p.done + 32 + e) < NCB * rs.ntt[e]) {}
    }
    if (lane == 0) *rn = __popc(m);
  }
  bar_consumers();
  const int nloc = *rn;
  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  if (nloc <= 2) {
    // one load per route, kept across the reduction
    float4 a[4], b[4];
    const int sa = nloc > 0 ? rslot[0] : 0;   // no local route: read row 0 (valid memory, values unused)
    fin_load_h(p.yacc, sa, tid, a);
    fin_load_h(p.yacc, nloc == 2 ? rslot[1] : sa, tid, b);
    const float pa = warp_sum(fin_sq(a, nwv)), pb = warp_sum(fin_sq(b, nwv));
    if (lane == 0) { sfu[warp * 8] = pa; sfu[warp * 8 + 1] = pb; }
    if (tid == 0) { asm volatile("" :: "f"(pa)); }
    bar_consumers();
    if (nloc > 0) {
      float ssa = 0.f, ssb = 0.f;
      #pragma unroll
      for (int w = 0; w < NCW; ++w) { ssa += sfu[w * 8]; ssb += sfu[w * 8 + 1]; }
      const float ca = rsc[0], cb = rsc[1];
      fin_acc(acc, a, rw[0] * ca * rsqrtf(ssa * ca * ca * (1.f / 4096.f) + 1e-8f));
      if (nloc == 2) fin_acc(acc, b, rw[1] * cb * rsqrtf(ssb * cb * cb * (1.f / 4096.f) + 1e-8f));
    }
  } else {
    // pass 1: sums of squares, two routes per round trip
    #pragma unroll 1
    for (int jp = 0; jp < nloc; jp += 2) {
      const bool two = jp + 1 < nloc;
      float4 a[4], b[4];
      fin_load_h(p.yacc, rslot[jp], tid, a);
      fin_load_h(p.yacc, rslot[two ? jp + 1 : jp], tid, b);
      const float pa = warp_sum(fin_sq(a, nwv));
      const float pb = warp_sum(fin_sq(b, nwv));
      if (lane == 0) { sfu[warp * 8 + jp] = pa; if (two) sfu[warp * 8 + jp + 1] = pb; }
    }
    bar_consumers();
    // pass 2: weighted sum, two routes per round trip
    #pragma unroll 1
    for (int jp = 0; jp < nloc; jp += 2) {
      const bool two = jp + 1 < nloc;
      float4 a[4], b[4];
      fin_load_h(p.yacc, rslot[jp], tid, a);
      fin_load_h(p.yacc, rslot[two ? jp + 1 : jp], tid, b);
      float ssa = 0.f, ssb = 0.f;
      #pragma unroll
      for (int w = 0; w < NCW; ++w) { ssa += sfu[w * 8 + jp]; ssb += two ? sfu[w * 8 + jp + 1] : 0.f; }
      const float ca = rsc[jp], cb = two ? rsc[jp + 1] : 0.f;
      fin_acc(acc, a, rw[jp] * ca * rsqrtf(ssa * ca * ca * (1.f / 4096.f) + 1e-8f));
      fin_acc(acc, b, two ? rw[jp + 1] * cb * rsqrtf(ssb * cb * cb * (1.f / 4096.f) + 1e-8f) : 0.f);
      if (tid == 0 && jp == 0) { asm volatile("" :: "f"(acc[0])); }
    }
  }
  if (tid == 0) { asm volatile("" :: "f"(acc[0])); }
  __nv_bfloat16* orow = p.out + (size_t)t * HDIM + ob;
  #pragma unroll
  for (int i = 0; i < 16; ++i) orow[(i >> 2) * 1024 + (i & 3) * 16] = __float2bfloat16_rn(acc[i] * nwv[i]);
  // zero the rows read (after every load: stores ahead of loads delayed them)
  #pragma unroll 1
  for (int j = 0; j < nloc; ++j) {
    uint2* yr = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(p.yacc) + (size_t)rslot[j] * HDIM) + tid;
    #pragma unroll
    for (int qd = 0; qd < 4; ++qd) __stcg(yr + qd * 256, make_uint2(0u, 0u));
  }
  bar_consumers();   // sfu reuse by the next finalize on this CTA
}

// Combine token t's routes: RMSNorm each expert output, weight, sum; leave ss zeroed.
DEV void finalize_token(const Params& p, const RouteSmem& rs, const uint32_t* mask, const int* pp, int t, int tid, bool padded) {
  const int MW = (p.bs + 31) >> 5;
  int slots_t[8];
  float f[8];
  // slot addresses and top-k weights before the wait for this token's GEMM2 tiles; only the
  // ss reads wait (route from the muse-opt-routes branch, finalize-fuse)
  int eid[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int e = __ldg(p.ids + t * 8 + k) - p.ls;
    eid[k] = e; slots_t[k] = -1; f[k] = 0.f;
    if (e >= 0 && e < 32) {
      const int w = t >> 5;
      slots_t[k] = (padded ? rs.offp[e] : rs.off[e]) + pp[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
      f[k] = __ldg(p.topw + t * 8 + k);
    }
  }
  if (tid == 0) {
    for (int k = 0; k < 8; ++k)
      if (slots_t[k] >= 0) while (ld_acquire(p.done + 32 + eid[k]) < 32 * rs.ntt[eid[k]]) {}
  }
  bar_consumers();
  #pragma unroll
  for (int k = 0; k < 8; ++k)
    if (slots_t[k] >= 0) f[k] *= rsqrtf(__ldcg(p.ss + slots_t[k]) * (1.f / 4096.f) + 1e-8f);
  const int c = tid * 16;
  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (slots_t[k] < 0) continue;
    const uint4* yr = reinterpret_cast<const uint4*>(p.y + (size_t)slots_t[k] * HDIM + c);
    const uint4 y0 = __ldcg(yr), y1 = __ldcg(yr + 1);
    const uint32_t yw[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
    const float4* nr = reinterpret_cast<const float4*>(p.nw + c);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 w = __ldg(nr + q);
      const float2 v01 = __bfloat1622float2(u2bf(yw[2 * q])), v23 = __bfloat1622float2(u2bf(yw[2 * q + 1]));
      acc[q * 4 + 0] += v01.x * w.x * f[k]; acc[q * 4 + 1] += v01.y * w.y * f[k];
      acc[q * 4 + 2] += v23.x * w.z * f[k]; acc[q * 4 + 3] += v23.y * w.w * f[k];
    }
  }
  uint4 o[2];
  uint32_t* ow = reinterpret_cast<uint32_t*>(o);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)t * HDIM + c);
  dst[0] = o[0]; dst[1] = o[1];
  bar_consumers();
  if (tid < 8 && slots_t[tid] >= 0) p.ss[slots_t[tid]] = 0.f;
}

// Finalize, compact: warp 0 lists token t's local routes in shared memory (rl: slots [0, 8), top-k weights
// [8, 16), count [16]) and each of its lanes polls its own expert's GEMM2 counter; routes are then read two
// at a time (y rows and their ss in the same round trip); leaves ss zeroed.
DEV void finalize_token2(const Params& p, const RouteSmem& rs, const uint32_t* mask, const int* pp, int t, int* rl,
                         int warp, int lane, int tid, bool padded) {
  const int MW = (p.bs + 31) >> 5;
  const int c = tid * 16;
  float nwv[16];
  {
    const float4* nr = reinterpret_cast<const float4*>(p.nw + c);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 w = __ldg(nr + q);
      nwv[4 * q] = w.x; nwv[4 * q + 1] = w.y; nwv[4 * q + 2] = w.z; nwv[4 * q + 3] = w.w;
    }
  }
  if (warp == 0) {
    int e = -1;
    if (lane < 8) e = __ldg(p.ids + t * 8 + lane) - p.ls;
    const bool loc = lane < 8 && e >= 0 && e < 32;
    const unsigned m = __ballot_sync(0xffffffffu, loc);
    if (loc) {
      const int pos = __popc(m & ((1u << lane) - 1u));
      const int w = t >> 5;
      rl[pos] = (padded ? rs.offp[e] : rs.off[e]) + pp[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
      rl[8 + pos] = __float_as_int(__ldg(p.topw + t * 8 + lane));
      while (ld_acquire(p.done + 32 + e) < 32 * rs.ntt[e]) {}
    }
    if (lane == 0) rl[16] = __popc(m);
  }
  bar_consumers();
  const int n = rl[16];
  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  #pragma unroll 1
  for (int j = 0; j < n; j += 2) {
    const bool two = j + 1 < n;
    const int sa = rl[j], sb = rl[two ? j + 1 : j];
    const uint4* ya = reinterpret_cast<const uint4*>(p.y + (size_t)sa * HDIM + c);
    const uint4* yb = reinterpret_cast<const uint4*>(p.y + (size_t)sb * HDIM + c);
    const uint4 a0 = __ldcg(ya), a1 = __ldcg(ya + 1), b0 = __ldcg(yb), b1 = __ldcg(yb + 1);
    const float ssa = __ldcg(p.ss + sa), ssb = __ldcg(p.ss + sb);
    const float fa = __int_as_float(rl[8 + j]) * rsqrtf(ssa * (1.f / 4096.f) + 1e-8f);
    const float fb = two ? __int_as_float(rl[9 + j]) * rsqrtf(ssb * (1.f / 4096.f) + 1e-8f) : 0.f;
    const uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const uint32_t bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float2 va = __bfloat1622float2(u2bf(aw[q])), vb = __bfloat1622float2(u2bf(bw[q]));
      acc[2 * q] += va.x * fa + vb.x * fb;
      acc[2 * q + 1] += va.y * fa + vb.y * fb;
    }
  }
  uint4 o[2];
  uint32_t* ow = reinterpret_cast<uint32_t*>(o);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i] * nwv[2 * i], acc[2 * i + 1] * nwv[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)t * HDIM + c);
  dst[0] = o[0]; dst[1] = o[1];
  bar_consumers();
  if (tid < n) p.ss[rl[tid]] = 0.f;   // warp 0 only (n <= 8): program order keeps rl valid until here
}

// Finalize for g2r launches: y = yacc * gs2 * 128 (pieces summed by red.add); RMSNorm each route (sum of squares
// by a block reduction), weight, sum; zero the yacc rows read. Thread tid reads float4 at columns qd * 1024 + tid * 4.
// sc: scratch in the finalize item's ring slot (routes [0, 32) words, warp partials [64, 128)).
DEV void finalize_red(const Params& p, const RouteSmem& rs, const uint32_t* mask, const int* pp, int t, float* sc,
                      int warp, int lane, int tid) {
  const int MW = (p.bs + 31) >> 5;
  float nwv[16];
  #pragma unroll
  for (int qd = 0; qd < 4; ++qd) {
    const float4 w = __ldg(reinterpret_cast<const float4*>(p.nw) + qd * 256 + tid);
    nwv[4 * qd] = w.x; nwv[4 * qd + 1] = w.y; nwv[4 * qd + 2] = w.z; nwv[4 * qd + 3] = w.w;
  }
  int* rl = reinterpret_cast<int*>(sc);   // slots [0, 8), top-k weights [8, 16), gs2 * 128 [16, 24), count [24]
  float* part = sc + 64;
  if (warp == 0) {
    int e = -1;
    if (lane < 8) e = __ldg(p.ids + t * 8 + lane) - p.ls;
    const bool loc = lane < 8 && e >= 0 && e < 32;
    const unsigned m = __ballot_sync(0xffffffffu, loc);
    if (loc) {
      const int pos = __popc(m & ((1u << lane) - 1u));
      const int w = t >> 5;
      rl[pos] = rs.off[e] + pp[e * MW + w] + __popc(mask[e * MW + w] & ((1u << (t & 31)) - 1u));
      rl[8 + pos] = __float_as_int(__ldg(p.topw + t * 8 + lane));
      rl[16 + pos] = __float_as_int(__ldg(p.gs2 + e) * 128.f);
      while (ld_acquire(p.done + 32 + e) < 32 * rs.ntt[e] * KS) {}   // stage-weighted
    }
    if (lane == 0) rl[24] = __popc(m);
  }
  bar_consumers();
  const int n = rl[24];
  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  if (n <= 2) {
    float4 a[4], b[4];
    const int sa = n > 0 ? rl[0] : 0;   // no local route: read row 0 (valid memory, values unused)
    fin_load(p.yacc, sa, tid, a);
    fin_load(p.yacc, n == 2 ? rl[1] : sa, tid, b);
    const float pa = warp_sum(fin_sq(a, nwv)), pb = warp_sum(fin_sq(b, nwv));
    if (lane == 0) { part[warp * 8] = pa; part[warp * 8 + 1] = pb; }
    bar_consumers();
    if (n > 0) {
      float ssa = 0.f, ssb = 0.f;
      #pragma unroll
      for (int w = 0; w < NCW; ++w) { ssa += part[w * 8]; ssb += part[w * 8 + 1]; }
      const float ca = __int_as_float(rl[16]), cb = __int_as_float(rl[17]);
      fin_acc(acc, a, __int_as_float(rl[8]) * ca * rsqrtf(ssa * ca * ca * (1.f / 4096.f) + 1e-8f));
      if (n == 2) fin_acc(acc, b, __int_as_float(rl[9]) * cb * rsqrtf(ssb * cb * cb * (1.f / 4096.f) + 1e-8f));
    }
  } else {
    #pragma unroll 1
    for (int jp = 0; jp < n; jp += 2) {
      const bool two = jp + 1 < n;
      float4 a[4], b[4];
      fin_load(p.yacc, rl[jp], tid, a);
      fin_load(p.yacc, rl[two ? jp + 1 : jp], tid, b);
      const float pa = warp_sum(fin_sq(a, nwv)), pb = warp_sum(fin_sq(b, nwv));
      if (lane == 0) { part[warp * 8 + jp] = pa; if (two) part[warp * 8 + jp + 1] = pb; }
    }
    bar_consumers();
    #pragma unroll 1
    for (int jp = 0; jp < n; jp += 2) {
      const bool two = jp + 1 < n;
      float4 a[4], b[4];
      fin_load(p.yacc, rl[jp], tid, a);
      fin_load(p.yacc, rl[two ? jp + 1 : jp], tid, b);
      float ssa = 0.f, ssb = 0.f;
      #pragma unroll
      for (int w = 0; w < NCW; ++w) { ssa += part[w * 8 + jp]; ssb += two ? part[w * 8 + jp + 1] : 0.f; }
      const float ca = __int_as_float(rl[16 + jp]), cb = two ? __int_as_float(rl[17 + jp]) : 0.f;
      fin_acc(acc, a, __int_as_float(rl[8 + jp]) * ca * rsqrtf(ssa * ca * ca * (1.f / 4096.f) + 1e-8f));
      fin_acc(acc, b, two ? __int_as_float(rl[9 + jp]) * cb * rsqrtf(ssb * cb * cb * (1.f / 4096.f) + 1e-8f) : 0.f);
    }
  }
  __nv_bfloat16* orow = p.out + (size_t)t * HDIM + tid * 4;
  #pragma unroll
  for (int qd = 0; qd < 4; ++qd) {
    __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[4 * qd] * nwv[4 * qd], acc[4 * qd + 1] * nwv[4 * qd + 1]);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[4 * qd + 2] * nwv[4 * qd + 2], acc[4 * qd + 3] * nwv[4 * qd + 3]);
    uint2 v;
    v.x = *reinterpret_cast<uint32_t*>(&h0); v.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(orow + qd * 1024) = v;
  }
  #pragma unroll 1
  for (int j = 0; j < n; ++j) {
    float4* yr = reinterpret_cast<float4*>(p.yacc + (size_t)rl[j] * HDIM) + tid;
    #pragma unroll
    for (int qd = 0; qd < 4; ++qd) __stcg(yr + qd * 256, make_float4(0.f, 0.f, 0.f, 0.f));
  }
  bar_consumers();   // rl / part reuse
}

// WIDE: 64-token tiles (NF = 8) exist; a separate instance so small batches keep the lean kernel.
// CPSK = 3: small batches (tiles of <= 16 tokens, NF <= 2) with 3 CTAs per SM -- the consumers are
// issue-latency bound at ~4.4 warps per scheduler; 3 CTAs give 6.75 (registers capped at 72)
template <bool WIDE, int CPSK, bool FUSED = false, bool LEAN = false>
__global__ void __launch_bounds__(NT, CPSK) moe_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + MAXS;
  int4* hdr = reinterpret_cast<int4*>(smem + 128);                 // per-slot work header
  int* s_flag = reinterpret_cast<int*>(smem + 128 + MAXS * 16);
  RouteSmem& rs = *reinterpret_cast<RouteSmem*>(smem + 256 + MAXS * 16);
  const int MW = (p.bs + 31) >> 5;
  uint32_t* mask = reinterpret_cast<uint32_t*>(smem + 256 + MAXS * 16 + sizeof(RouteSmem));
  int* pp = reinterpret_cast<int*>(mask + 32 * MW);
  uint16_t* tok = reinterpret_cast<uint16_t*>(pp + 32 * MW);
  // wide launches: slot_base reserves 1 KB of slack to align the ring to 1 KB (wgmma swizzle atoms)
  uint8_t* slots = WIDE ? smem + (((smem_u32(smem) + p.slot_base - 1024 + 1023) & ~1023u) - smem_u32(smem))
                        : smem + p.slot_base;
  float* sfu = reinterpret_cast<float*>(smem + p.slot_base - FUSED_SMEM);   // fused launches only
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, bid = blockIdx.x;
  int first_idx_k = -1;   // fused: the producer's first item (ranked claim), taken while the consumers route
  int pre_k = 0;          // fused: stages of that item issued before the routing finished
  // split: the 8 consumer warps route while the producer warp claims (and starts) its first item. Fused launches;
  // narrow non-gathered launches with one token tile per expert (bs <= tt)
  const bool split = FUSED || (!WIDE && !p.gather && p.bs <= p.tt);
  if (tid == (split ? NCW * 32 : 0)) {   // split: the producer initializes the ring (consumers wait for the join)
    for (int s = 0; s < p.nstages; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (FUSED) {
    if (split && warp == NCW) {
      const int el = lane < p.bs * 8 && p.bs * 8 <= 32 ? __ldg(p.ids + lane) - p.ls : -1;   // in flight across the claim
      if (lane == 0 && p.fstatic == 2) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        // rank on this SM; the first item comes from rank r's queue: r x SMs + (order among rank r)
        const int r = atomicAdd(p.smcnt + (smid & 255), 1);
        unsigned nsm;
        asm("mov.u32 %0, %%nsmid;" : "=r"(nsm));
        if ((int)nsm == G / CPSK) first_idx_k = r < CPSK ? r * (G / CPSK) + (int)smid : -1;   // dense
        else first_idx_k = r < CPSK ? r * (G / CPSK) + atomicAdd(p.smcnt + 256 + r, 1) : -1;
      }
      first_idx_k = __shfl_sync(0xffffffffu, first_idx_k, 0);
      if (first_idx_k >= 0 && p.bs * 8 <= 32) {
        // the item order needs only the ids: NCB items per hit local expert, experts ascending
        const bool loc = el >= 0 && el < 32;
        const unsigned hit = __reduce_or_sync(0xffffffffu, loc ? 1u << el : 0u);
        const int ke = first_idx_k / NCB;
        if (ke < __popc(hit)) {
          const int e = (int)__fns(hit, 0, ke + 1), cb = first_idx_k - ke * NCB;
          const unsigned m = __ballot_sync(0xffffffffu, loc && el == e);   // lane r = token r >> 3, ascending
          const int Tt = min(8, __popc(m));
          const int t = lane < Tt ? (int)(__fns(m, 0, lane + 1) >> 3) : 0;
          const uint64_t pol = policy_evict_first(), apol = policy_evict_last();
          pre_k = min(p.nstages, 8);
          if (lane == 0) fence_proxy_async();
          for (int k = 0; k < pre_k; ++k) {
            uint8_t* st = slots + (size_t)k * p.slot_bytes;
            if (lane == 0) {
              hdr[k] = make_int4(1, e, cb, 0);
              mbar_expect_tx(&full[k], STAGE_W + Tt * 1024);
              tma_1d_hint(st, p.w1f + ((size_t)(e * NCB + cb) * 8 + k) * STAGE_W, STAGE_W, &full[k], pol);
            }
            __syncwarp();
            if (lane < Tt)
              tma_1d_hint(st + STAGE_W + lane * XROWF,
                          reinterpret_cast<const uint8_t*>(p.x) + (size_t)t * (HDIM * 2) + k * 1024, 1024, &full[k], apol);
          }
        }
      }
    }
  } else if constexpr (!WIDE) {
    if (split && warp == NCW) {
      const int P = p.bs * 8, nch = (P + 31) >> 5;   // ids in chunks of 32 (<= 8 at bs <= 32)
      int elc[8];   // loaded before the claim atomic, so both are in flight together
      #pragma unroll
      for (int c = 0; c < 8; ++c) elc[c] = c < nch && c * 32 + lane < P ? __ldg(p.ids + c * 32 + lane) - p.ls : -1;
      if (lane == 0) first_idx_k = atomicAdd(p.sync + 2, 1);
      first_idx_k = __shfl_sync(0xffffffffu, first_idx_k, 0);
      if (p.kch1 == 1 && nch <= 8) {
        // GEMM1 tiles first, expert-major, one token tile per expert: tile i = row block i & 63 of the (i >> 6)-th hit
        // local expert
        unsigned hit = 0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int el = elc[c];
          if (c < nch) hit |= __reduce_or_sync(0xffffffffu, (el >= 0 && el < 32) ? 1u << el : 0u);
        }
        const int T1 = 64 * __popc(hit);
        const int whole = T1 > G ? T1 - T1 % G : T1;   // tiles ahead of any critical-tail split
        if (first_idx_k < whole) {
          const int e = (int)__fns(hit, 0, (first_idx_k >> 6) + 1), rb = first_idx_k & 63;
          int Tt = 0, t = 0;   // e's tokens ascending; lane n < Tt copies the n-th
          #pragma unroll
          for (int c = 0; c < 8; ++c) {
            if (c < nch) {
              const unsigned m = __ballot_sync(0xffffffffu, elc[c] == e);
              const int nm = __popc(m);
              if (lane >= Tt && lane < Tt + nm) t = (c * 32 + (int)__fns(m, 0, lane - Tt + 1)) >> 3;
              Tt += nm;
            }
          }
          const uint64_t pol = policy_evict_first(), apol = policy_evict_last();
          pre_k = min(p.nstages, KS);
          for (int k = 0; k < pre_k; ++k) {
            uint8_t* st = slots + (size_t)k * p.slot_bytes;
            if (lane == 0) {
              hdr[k] = make_int4(1, e, rb, 1 << 24);   // GEMM1, token tile 0, piece 0 of 1
              mbar_expect_tx(&full[k], STAGE_W + Tt * XROWB);
              tma_1d_hint(st, p.w1 + ((size_t)(e * 64 + rb) * KS + k) * STAGE_W, STAGE_W, &full[k], pol);
            }
            __syncwarp();
            if (lane < Tt)
              tma_1d_hint(st + STAGE_W + lane * XROWP,
                          reinterpret_cast<const uint8_t*>(p.x) + (size_t)t * (HDIM * 2) + k * 512, 512, &full[k], apol);
          }
        }
      }
    }
  }
  compute_routing(rs, mask, pp, tok, p.ids, p.bs, p.ls, p.tt, p.kch1, p.kch2, tid, WIDE, FUSED, p.tailmode, p.g2r, split,
                  p.g2r ? p.g2tail : 0, p.g2p, WIDE);
  if (split) __syncthreads();   // join the producer warp
  const int nslots = rs.off[32];

  if (p.gather) {
    // all CTAs gather the routed rows into the swizzled k-stage-major layout, then a grid barrier
    const long total = (long)(WIDE ? rs.offp[32] : nslots) * 512;
    for (long i = (long)bid * NT + tid; i < total; i += (long)G * NT) {
      const int slot = (int)(i >> 9), c = (int)(i & 511);
      const int t = tok[slot];
      if (WIDE && t == 0xFFFF) continue;   // pad slot
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)t * HDIM) + c);
      if (WIDE) {   // [64-k segment][slot][64]
        const int sg = c >> 3, cc = c & 7;
        *(reinterpret_cast<uint4*>(p.xs + ((size_t)sg * p.maxslots + slot) * 64) + (cc ^ (slot & 7))) = v;
      } else {
        const int ks = c >> 5, cc = c & 31;
        *(reinterpret_cast<uint4*>(p.xs + ((size_t)ks * p.maxslots + slot) * 256) + (cc ^ (slot & 7))) = v;
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      atomicAdd(p.sync + 1, 1);
      while (ld_acquire(p.sync + 1) < G) {}
    }
    __syncthreads();
  }

  if (warp == NCW) {
    // producer warp: pulls work from the global queue and streams its stages
    const uint64_t pol = policy_evict_first();
    const uint64_t apol = policy_evict_last();   // activations: re-read by every row block of a tile
    if (p.gather) fence_proxy_async();
    int it = pre_k;   // fused: stages issued during the routing
    int ready_e = -1;
    int nclaim = 0;
    int first_idx = -1;
    bool drained = false;   // lane 0: the queue is known to be empty (no claim needed)
    if constexpr (FUSED) {
      if (split) {
        first_idx = first_idx_k;   // claimed during the routing
      } else if (lane == 0 && p.fstatic == 2) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        const int r = atomicAdd(p.smcnt + (smid & 255), 1);
        unsigned nsm;
        asm("mov.u32 %0, %%nsmid;" : "=r"(nsm));
        if ((int)nsm == G / CPSK) first_idx = r < CPSK ? r * (G / CPSK) + (int)smid : -1;
        else first_idx = r < CPSK ? r * (G / CPSK) + atomicAdd(p.smcnt + 256 + r, 1) : -1;
      }
      __syncwarp();
    } else {
      if (split) first_idx = first_idx_k;   // claimed during the routing
    }
    const bool sfirst = !FUSED && p.gather;   // v125: first item = blockIdx.x
    if (sfirst) first_idx = bid;
    for (;;) {
      int idx = 0;
      if (lane == 0) {
        if (FUSED && p.fstatic == 1) idx = bid + nclaim * G;
        else if (FUSED && p.fstatic == 2)
          idx = (nclaim == 0 && first_idx >= 0) ? first_idx
              : (drained || rs.nitems[2] <= G) ? max(G, rs.nitems[2])   // every later index is the end
              : G + atomicAdd(p.smcnt + 264, 1);
        else idx = (nclaim == 0 && first_idx >= 0) ? first_idx : drained ? rs.nitems[2] : (sfirst ? G : 0) + atomicAdd(p.sync + 2, 1);
      }
      ++nclaim;
      idx = __shfl_sync(0xffffffffu, idx, 0);
      const Item item = decode_item(rs, idx, rs.kch[0], rs.kch[1]);
      if (item.type == 0 || item.type == 3) {
        const int q = ring_q(p, it);
        const int s = it - q * p.nstages;
        if (lane == 0) {
          if (it >= p.nstages) mbar_wait(&empty[s], (q - 1) & 1);
          hdr[s] = make_int4(item.type, item.e, 0, 0);
          mbar_arrive(&full[s]);
          // finalize pacing: claim nothing more until the consumers have run this finalize, so finalize items
          // spread over CTAs instead of queueing behind each other in one ring
          if (item.type == 3 && p.fpace) {
            // the queue counter, loaded while the finalize runs: if every item is claimed, the next claim is the end
            const bool chk = !FUSED || p.fstatic == 2;
            const int qv = chk ? (FUSED ? G + ld_relaxed(p.smcnt + 264) : (sfirst ? G : 0) + ld_relaxed(p.sync + 2)) : 0;
            mbar_wait(&empty[s], q & 1);
            if (chk && qv >= rs.nitems[2]) drained = true;
          }
        }
        __syncwarp();
        if (item.type == 0) break;
        ++it;
        continue;
      }
      if constexpr (FUSED) {
        // fused item (e, column block cb): 8 GEMM1 stages (+ the expert's token rows, 512 k each), then 4
        // W2-slice stages (weights only)
        const int e = item.e, cb = item.rb;
        const int Tt = min(8, rs.cnt[e]);
        const int slot0 = rs.off[e];
        for (int k = nclaim == 1 ? pre_k : 0; k < 12; ++k) {
          const int q = ring_q(p, it);
          const int s = it - q * p.nstages;
          uint8_t* st = slots + (size_t)s * p.slot_bytes;
          if (lane == 0) {
            if (it >= p.nstages) mbar_wait(&empty[s], (q - 1) & 1);
            hdr[s] = make_int4(1, e, cb, 0);
            mbar_expect_tx(&full[s], STAGE_W + (k < 8 ? Tt * 1024 : 0));
            const uint8_t* src = k < 8 ? p.w1f + ((size_t)(e * NCB + cb) * 8 + k) * STAGE_W
                                       : p.w2s + ((size_t)(e * NCB + cb) * 4 + (k - 8)) * STAGE_W;
            tma_1d_hint(st, src, STAGE_W, &full[s], pol);
          }
          __syncwarp();
          if (k < 8 && lane < Tt) {
            const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(p.x) + (size_t)tok[slot0 + lane] * (HDIM * 2) + k * 1024;
            tma_1d_hint(st + STAGE_W + lane * XROWF, xsrc, 1024, &full[s], apol);
          }
          ++it;
        }
        continue;
      }
      const int ph = item.type - 1;
      const int e = item.e, rb = item.rb, tt = item.tt;
      const int npc = item.npc;
      const int ks0 = item.kc * KS / npc, kch = (item.kc + 1) * KS / npc - ks0;   // this piece's k stages
      const uint8_t* wbase = ph ? p.w2 : p.w1;
      const int rbc = ph ? 32 : 64;
      const int Tt = min(p.tt, rs.cnt[e] - tt * p.tt);
      const int slot0 = (WIDE ? rs.offp[e] : rs.off[e]) + tt * p.tt;
      const bool direct = (ph == 0) && !p.gather;
      const int r8 = ((Tt + 7) >> 3) * 8;   // wide: rows copied per segment (pad rows stay inside the expert)
      for (int k = nclaim == 1 ? pre_k : 0; k < kch; ++k) {   // pre_k: issued during the routing
        const int ks = ks0 + k;
        const int q = ring_q(p, it);
        const int s = it - q * p.nstages;
        uint8_t* st = slots + (size_t)s * p.slot_bytes;
        if (lane == 0) {
          if (it >= p.nstages) mbar_wait(&empty[s], (q - 1) & 1);
          hdr[s] = make_int4(item.type, e, rb, tt | (item.kc << 16) | (item.npc << 24));
          mbar_expect_tx(&full[s], STAGE_W + (WIDE ? 4 * r8 * 128 : Tt * XROWB));
          const uint8_t* src = wbase + ((size_t)(e * rbc + rb) * KS + ks) * STAGE_W;
          tma_1d_hint(st, src, STAGE_W, &full[s], pol);
          if (ph == 1 && e != ready_e) {
            // GEMM2 reads expert e's GEMM1 output: wait until all of its tiles are written
            const int need = 64 * rs.ntt[e];
            while (ld_acquire(p.done + e) < need) {}
            fence_proxy_async();
            ready_e = e;
          }
        }
        __syncwarp();
        if (WIDE) {
          if (lane < 4) {   // one copy per 64-k segment
            const __nv_bfloat16* xb = ph ? p.inter : p.xs;
            const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(xb) + ((size_t)(ks * 4 + lane) * p.maxslots + slot0) * 128;
            tma_1d_hint(st + STAGE_W + lane * p.nfmax * 1024, xsrc, r8 * 128, &full[s], apol);
          }
        } else if (direct) {
          for (int n = lane; n < Tt; n += 32) {
            const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(p.x) + (size_t)tok[slot0 + n] * (HDIM * 2) + ks * 512;
            tma_1d_hint(st + STAGE_W + n * XROWP, xsrc, 512, &full[s], apol);
          }
        } else if (lane == 0) {
          const __nv_bfloat16* xb = ph ? p.inter : p.xs;
          const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(xb) + ((size_t)ks * p.maxslots + slot0) * XROWB;
          tma_1d_hint(st + STAGE_W, xsrc, Tt * XROWB, &full[s], apol);
        }
        ++it;
      }
    }
    return;
  }

  // consumer warps: follow the ring's work headers
  constexpr bool G2I = MOE_SPEC && !WIDE && !FUSED && CPSK == CPS;   // narrow2 / lean2: bs 9-127, always g2r
  constexpr bool NSI = MOE_SPEC >= 2 && WIDE;                         // wide: bs >= 128, whole tiles
  int it = 0;
  for (;;) {
    const int q = ring_q(p, it);
    const int s = it - q * p.nstages;
    mbar_wait(&full[s], q & 1);
    const int4 h = hdr[s];
    if (h.x == 0) break;
    if (h.x == 3) {
      if constexpr (FUSED) finalize_fused(p, rs, mask, pp, h.y, sfu, warp, lane, tid);
      else if constexpr (G2I) finalize_red(p, rs, mask, pp, h.y, reinterpret_cast<float*>(slots + (size_t)s * p.slot_bytes), warp, lane, tid);
      else {
        if constexpr (!WIDE && CPSK == CPS) {   // g2r launches (bs 9-127) only
          if (p.g2r) {
            finalize_red(p, rs, mask, pp, h.y, reinterpret_cast<float*>(slots + (size_t)s * p.slot_bytes), warp, lane, tid);
          } else {
            finalize_token2(p, rs, mask, pp, h.y, s_flag, warp, lane, tid, WIDE);
          }
        } else {
          finalize_token2(p, rs, mask, pp, h.y, s_flag, warp, lane, tid, WIDE);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
      ++it;
      continue;
    }
    if constexpr (FUSED) {
      run_fused(p, rs, slots, full, empty, it, h.y, h.z, sfu, warp, lane, tid);
      continue;
    }
    const int e = h.y, rb = h.z, tt = h.w & 0xffff, kc = (h.w >> 16) & 0xff, npc = h.w >> 24;
    const int Tt = min(p.tt, rs.cnt[e] - tt * p.tt);
    const int nfa = (Tt + 7) >> 3;
    if (h.x == 1) {
      if (nfa <= 1)      run_chunk<1, 1, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if constexpr (CPSK == 3 || LEAN) run_chunk<1, 2, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if (nfa == 2) run_chunk<1, 2, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if (nfa == 3) run_chunk<1, 3, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if (!WIDE || nfa == 4) run_chunk<1, 4, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else               run_chunk<1, WIDE ? 8 : 4, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
    } else {
      if (nfa <= 1)      run_chunk<2, 1, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if constexpr (CPSK == 3 || LEAN) run_chunk<2, 2, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if (nfa == 2) run_chunk<2, 2, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if (nfa == 3) run_chunk<2, 3, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else if (!WIDE || nfa == 4) run_chunk<2, 4, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
      else               run_chunk<2, WIDE ? 8 : 4, WIDE, G2I, NSI>(p, rs, slots, full, empty, s_flag, it, e, rb, tt, kc, npc, warp, lane, tid);
    }
  }

  // exit: the last CTA out resets the shared counters for the next call
  __threadfence();
  bar_consumers();
  if (tid == 0) {
    const int prev = atomicAdd(p.sync, 1);
    if (prev == G - 1) {
      __threadfence();
      for (int i = 0; i < 64; ++i) p.done[i] = 0;
      if (p.smcnt) for (int i = 0; i < 272; ++i) p.smcnt[i] = 0;
      p.sync[1] = 0;
      p.sync[2] = 0;
      __threadfence();
      p.sync[0] = 0;
    }
  }
}

// ---- prefill: experts back to BF16 for dense GEMMs ----
// One CTA per 18 KB stage; warp w decodes its 16 rows x 256 k as compute_stage does into shared memory (rows
// padded to 132 words: the 8 rows a store touches land in distinct banks), then writes them as 512 B rows. Values
// are W / 128 (e2m1 * block scale / 128, exact in BF16); gated: GEMM1 rows go back to [gate rows | up rows].
constexpr int DQ_ROW_WORDS = 132;
constexpr int DQ_SMEM = 8 * 16 * DQ_ROW_WORDS * 4;
__global__ void __launch_bounds__(256) dequant_kernel(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                      int row_blocks, int gated) {
  extern __shared__ __align__(16) uint32_t dq[];
  const int st_id = blockIdx.x;                 // (expert, rb, ks)
  const int ks = st_id % 16, rb = (st_id / 16) % row_blocks, e = st_id / (16 * row_blocks);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, qd = lane & 3;
  const uint8_t* st = w + (size_t)st_id * STAGE_W;
  const uint8_t* cbase = st + warp * 4 * 512 + lane * 16;
  const uint8_t* sbase = st + CODE_BYTES + warp * 4 * 64 + (lane >> 2) * 8;
  uint32_t* t = dq + warp * 16 * DQ_ROW_WORDS;
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint4 q = *reinterpret_cast<const uint4*>(cbase + kb * 512);
    const uint2 s = *reinterpret_cast<const uint2*>(sbase + kb * 64);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t a0, a1, a2, a3;
      decode_frag(qw[j], (j < 2) ? s.x : s.y, j & 1, a0, a1, a2, a3);
      const int c = kb * 32 + j * 8 + qd;   // word column within the 256 k
      t[g * DQ_ROW_WORDS + c] = a0;
      t[(g + 8) * DQ_ROW_WORDS + c] = a1;
      t[g * DQ_ROW_WORDS + c + 4] = a2;
      t[(g + 8) * DQ_ROW_WORDS + c + 4] = a3;
    }
  }
  __syncwarp();
  const int nrows = row_blocks * 128;
  __nv_bfloat16* o = out + (size_t)e * nrows * HDIM + ks * 256;
  #pragma unroll 4
  for (int r = 0; r < 16; ++r) {
    // permuted row (rb, warp, r): gated, r < 8 is gate row rb * 64 + warp * 8 + r, else the up row of r - 8
    const int row = gated ? rb * 64 + warp * 8 + (r & 7) + (r >> 3) * 4096 : rb * 128 + warp * 16 + r;
    const uint4 v = *reinterpret_cast<const uint4*>(t + r * DQ_ROW_WORDS + lane * 4);
    *reinterpret_cast<uint4*>(o + (size_t)row * HDIM + lane * 8) = v;
  }
}

}  // namespace moe

namespace sglang {

// w: [E, row_blocks, 16, 18432] uint8 (repacked experts); out: [E, row_blocks * 128, 4096] bf16, W / 128.
inline void muse_spark_w4a16_dequant(tvm::ffi::TensorView w, tvm::ffi::TensorView out, int64_t gated) {
  using namespace host;
  using namespace moe;
  const int64_t row_blocks = w.size(1);
  const int64_t stages = w.size(0) * row_blocks * 16;
  RuntimeCheck(w.size(2) == 16 && w.size(3) == STAGE_W && out.numel() == stages * 128 * 256, "bad dequant shapes");
  static bool smem_set = false;
  if (!smem_set) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(dequant_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DQ_SMEM));
    smem_set = true;
  }
  const cudaStream_t stream = LaunchKernel::resolve_device(w.device());
  dequant_kernel<<<static_cast<unsigned>(stages), 256, DQ_SMEM, stream>>>(static_cast<const uint8_t*>(w.data_ptr()),
                                                     static_cast<__nv_bfloat16*>(out.data_ptr()),
                                                     static_cast<int>(row_blocks), static_cast<int>(gated));
  RuntimeDeviceCheck(cudaGetLastError());
}

// tokens: [T, 4096] bf16 (after the pre-expert norm); topk_ids [T, 8] int32 global expert ids; topk_weights
// [T, 8] fp32. w1 [32, 64, 16, 18432] / w2 [32, 32, 16, 18432] uint8: this rank's experts, repacked; gs1 / gs2
// [32] fp32 global scales; norm_weight [4096] fp32: the post-expert norm's effective weight. The rest is
// scratch sized by muse_spark_w4a16_stream.py; done / sync / tcnt reset themselves.
inline void muse_spark_w4a16_stream_forward(
    tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView topw, tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2, tvm::ffi::TensorView gs1, tvm::ffi::TensorView gs2, tvm::ffi::TensorView nw,
    tvm::ffi::TensorView out, tvm::ffi::TensorView xs, tvm::ffi::TensorView inter, tvm::ffi::TensorView y,
    tvm::ffi::TensorView ss, tvm::ffi::TensorView acc1, tvm::ffi::TensorView acc2, tvm::ffi::TensorView tcnt,
    tvm::ffi::TensorView done, tvm::ffi::TensorView sync, tvm::ffi::TensorView yacc, int64_t local_start,
    int64_t num_sms, int64_t gather, int64_t maxtiles) {
  using namespace host;
  using namespace moe;
  const DLDevice device = x.device();
  const int bs = static_cast<int>(x.size(0));
  if (bs == 0) return;
  RuntimeCheck(x.size(1) == HDIM && ids.numel() == bs * 8 && topw.numel() == bs * 8, "bad MoE input shapes");
  const int tt0 = bs >= TT64_BS ? 2 * TTMAX : TTMAX;
  const bool wide = tt0 > TTMAX;
  const int cps = (!wide && bs <= MOE_CPS3) ? 3 : CPS;
  // bs 9-16: the lean instance (1-2 n-fragment paths) with 16-token tiles
  const bool lean = !wide && cps == CPS && bs <= 16;
  const int tt = lean ? 16 : tt0;
  const int grid = static_cast<int>(num_sms) * cps;
  RuntimeCheck(!wide || gather, "wide launches use the gathered activation layout");
  const int maxslots = wide ? bs * 8 + 256 : bs * 8;   // wide: expert slot ranges padded to 8
  const int mw = (bs + 31) / 32;
  const int route_bytes =
      ((256 + MAXS * 16 + static_cast<int>(sizeof(RouteSmem)) + 32 * mw * 8 + 2 * maxslots) + 127) / 128 * 128 +
      (wide ? 1024 : 0);
  const int max_smem = 233472 / cps - 1024;
  int nf = (std::min(tt, bs) + 7) / 8;
  if (nf == 3) nf = 4;
  if (nf > 4) nf = 8;
  const int slot_bytes = wide ? STAGE_W + 4 * nf * 1024 : ((STAGE_W + nf * 8 * XROWP) + 127) / 128 * 128;
  int ns = (max_smem - route_bytes) / slot_bytes;
  if (ns > MAXS) ns = MAXS;
  RuntimeCheck(ns >= 2, "not enough shared memory");
  const int smem = route_bytes + ns * slot_bytes;
  RuntimeCheck(ss.numel() >= maxslots && xs.numel() >= (gather ? int64_t(maxslots) * HDIM : 0) &&
                   inter.numel() >= int64_t(maxslots) * HDIM && y.numel() >= int64_t(maxslots) * HDIM,
               "MoE scratch too small");
  static bool smem_set = false;
  if (!smem_set) {
    RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel<false, CPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 233472 / CPS - 1024));
    RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel<true, CPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 233472 / CPS - 1024));
    RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel<false, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 233472 / 3 - 1024));
    RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel<false, CPS, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 233472 / CPS - 1024));
    smem_set = true;
  }
  Params p{};
  p.w1 = static_cast<const uint8_t*>(w1.data_ptr());
  p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
  p.gs1 = static_cast<const float*>(gs1.data_ptr());
  p.gs2 = static_cast<const float*>(gs2.data_ptr());
  p.ids = static_cast<const int*>(ids.data_ptr());
  p.topw = static_cast<const float*>(topw.data_ptr());
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xs = static_cast<__nv_bfloat16*>(xs.data_ptr());
  p.inter = static_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = static_cast<__nv_bfloat16*>(y.data_ptr());
  p.ss = static_cast<float*>(ss.data_ptr());
  p.nw = static_cast<const float*>(nw.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.acc1 = static_cast<float*>(acc1.data_ptr());
  p.acc2 = static_cast<float*>(acc2.data_ptr());
  p.tcnt = static_cast<int*>(tcnt.data_ptr());
  p.done = static_cast<int*>(done.data_ptr());
  p.sync = static_cast<int*>(sync.data_ptr());
  p.bs = bs;
  p.ls = static_cast<int>(local_start);
  p.nstages = ns;
  p.slot_bytes = slot_bytes;
  p.slot_base = route_bytes;
  p.tt = tt;
  p.maxslots = maxslots;
  p.gather = static_cast<int>(gather);
  p.kch1 = 1;
  p.kch2 = 1;
  p.maxtiles = static_cast<int>(maxtiles);
  p.blocks = (maxslots + 32 * 8) / 8;
  p.nfmax = nf;
  p.nsmagic = 0xFFFFFFFFu / static_cast<uint32_t>(ns) + 1u;
  p.w1f = nullptr;
  p.w2s = nullptr;
  p.yacc = nullptr;
  p.fstatic = 1;
  p.tailmode = cps == 3 ? 1 : 0;              // bs 5-8: the critical tail's tiles in pieces
  p.g2r = (!wide && cps == 2) ? 2 : 0;        // bs 9-127: GEMM2 pieces red.add-ed into yacc
  p.efence = 1;
  p.fpace = 1;
  p.g2tail = 2;   // the last G / 4 GEMM2 tiles of 9-127-token launches in g2p pieces
  p.g2p = 4;
  if (p.g2r) {
    RuntimeCheck(yacc.numel() >= int64_t(maxslots) * HDIM, "MoE yacc too small");
    p.yacc = static_cast<float*>(yacc.data_ptr());
  }
  p.smcnt = nullptr;
  const cudaStream_t stream = LaunchKernel::resolve_device(device);
  if (wide) moe_kernel<true, CPS><<<grid, NT, smem, stream>>>(p);
  else if (cps == 3) moe_kernel<false, 3><<<grid, NT, smem, stream>>>(p);
  else if (lean) moe_kernel<false, CPS, false, true><<<grid, NT, smem, stream>>>(p);
  else moe_kernel<false, CPS><<<grid, NT, smem, stream>>>(p);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace sglang
