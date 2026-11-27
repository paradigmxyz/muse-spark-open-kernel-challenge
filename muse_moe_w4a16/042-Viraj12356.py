# okc: problem=muse_moe_w4a16
# Hybrid: bs <= 56 -> our m1 MoE (below); bs > 56 -> keell0renz's WGS stream-K MoE (github.com/keell0renz/muse-open-kernel-challenge, kernels/muse_moe_w4a16.py,
# Apache-2.0; his file keeps its upstream attribution lines inside the second part). Module-level names that clashed were renamed _m1_* / _kl_*.

# =================== part 1: our m1 (bs <= 56) ===================
"""Routed NVFP4 experts (W4A16 MoE) as weight-streaming kernels: round 2, r63h.

INTERFACE (stable, for reuse): state = prepare(weights)  [TASK.md Weights dict, all 256 experts, ~1.5 s, +7 GB];
kernel_fn(data, state) -> bf16 [M, 4096]  [TASK.md Inputs];  moe_forward(x bf16 [M,4096], topk_ids int32 [M,8] global ids,
topk_weights fp32 [M,8], state, local_start=0) -> bf16 [M, 4096].  Graph-capturable, no host sync, M <= ~1100.

prepare(): lossless repack. Each 16-row x 4096 tile = 32 KB of E2M1 codes, bit-permuted so one 32-bit word decodes into one
m16n8k16 A fragment in 9 integer ops + 4 bf16 multiplies (the 2^-126 bias and the block scale fold in exactly; per 64-K group
one byte_perm + one lea build the scale pair of rows g and g+8, broadcast into the multiplies by operand selection), and 4 KB of
block scales re-encoded to 8 bits with a 5-bit exponent (bias 9): normal and subnormal E4M3 scales decode exactly by the same
bit placement; a negative scale moves its sign into the block's codes, a zero scale zeroes them; NaN scales are rejected.
w13 tiles pair 8 gate + 8 up rows so SwiGLU runs in-lane.

M < 64: D2 kernel. Work = groups (expert, pass of 8 tokens), 512 w13 + 256 w2 tiles each; every CTA takes a static share of
four sections in the order [w13 of groups A][w13 of groups B][w2 of A][w2 of B] (A = first half), so w2 tiles never wait on
w13 tiles in practice. Three template instances against per-SM DRAM-service spread: M <= 3 static; 4 <= M <= 8: the w2 B
section goes out dynamically one tile per grab (the M <= 8 weight producer runs it after a tables-ready barrier); M > 8 with
at least ~3 chunks per CTA: all w2 tiles dynamic, 4-tile chunks of one group (the last ~2 tiles per CTA one by one). Grabs
come from a counter in the call's alternating counter set; the weight producer stages a group's inter rows when its group
changes and tags each ring slot with its tile; consumers and epilogue warps follow the tags, w2 counters are published per
chunk, two end tags close the sequence. Warps: 8 consumers (512-wide K slice of every tile, activations in registers, mma.sync), a weight
producer (TMA ring of 4 x 36 KB; a slot is refilled once the epilogue has read its partials, which implies every consumer is
done with it, so a full slot also means its partial set is free; consumers test the next slot while a tile computes),
an activation producer (stages the 8 token rows
of the next run in smem; w2 runs wait on the group's w13 counter there). The weight producer leaves the prologue right
after the routing scan (it needs only the section ranges and the group -> expert table) and stages the first run's token
rows itself before its weight burst; for M <= 8 (every active expert is one group) it derives its schedule from the
routing ids with warp reductions and skips the mask build and scan barriers (the other warps use a named barrier there),
two epilogue warps (items alternate; 8-way reduction of per-slot partials, SwiGLU -> bf16 inter, y*(1+w) -> fp32 z + sum
of squares). Activations are prefetched into L2 at kernel start. No grid barrier and no w2 counters: each w2 tile epilogue writes its z values and its
per-token sum of squares as tagged 8-byte words {fp32 value, call tag} (one relaxed 64-bit store each, so value and validity land
together: no fence), and the combine (token-blocked on the first 16 CTAs of each token's CTA range) polls exactly the tagged words
it needs (call tag = start ticket / G + 1; the tagged buffers start zeroed, tag 0 never matches). Counters come in two sets used by alternate calls (call index = the CTA's start ticket on a
monotonic counter / G); CTA 0 zeroes the other set at its start. Each group's sum-of-squares entries are zeroed by the
epilogue of its first w13 tile before that run's counter is published (so before any w2 atomic on them).

M >= 64: one launch (gd_kernel) with per-CTA roles. Every CTA builds the routing; a cost model of it (G item ~20-29 D tiles
by route count, plus start costs) picks nG so both groups finish together. CTAs [0, nG): G program for experts with > 8
tokens: activations gathered into a core-matrix-tiled, k-permuted layout; 256-row x 256-K stages (weights by TMA tensor maps
in a 4-slot ring, activations by bulk copies in a 2-slot ring, one producer warp each). G experts are ordered by decreasing
token count (largest items first); the G CTAs take all but the last round of items round-robin, the last round is handed
out dynamically (global counter, 2-entry smem queue filled by the weight producer) to G CTAs and to D CTAs that have finished
their D work; 4 consumer
warpgroups issue wgmma m64nNk16 (N = 16/32/64) with A = the dequantized weights from registers (each stage loads its
codes and scales into registers first and hands the weight slot back before its MMAs). CTAs [nG, 132): D program
for the other experts with 16 consumer warps (256-wide K slices). One grid barrier, then the combine.
Self-cleaning counters; nothing derived from the inputs survives a call. inter is BF16 (as SGLang), y fp32.

D2 ring depth per mode (measured on the pod, one module per process, 12 rounds x 16 random seeds, A/A control per round): the M <= 3
kernel (d1) runs a 3-slot weight ring (191,488 B smem): d1 -2.1%, M = 2 -2.4%, M = 3 -1.2%; M >= 4 keep 4 slots (232,448 B smem), where 3
slots cost +1.0% (v8), +1.1% (d16), +1.4% (d32). Keeping 4 slots but staging only 3 token rows (the same smem as 3 slots) gains nothing: the
ring depth is what matters, not the smem footprint."""
import torch
from torch.utils.cpp_extension import load_inline

_BSL = chr(92) + "n"   # backslash-n inside C string literals of generated asm


def _wgmma_fn(N):
    nd = N // 2
    d = ", ".join(f"%{i}" for i in range(nd))
    a = ", ".join(f"%{nd + i}" for i in range(4))
    asm = ('"{' + _BSL + '.reg .pred p;' + _BSL + f'setp.ne.b32 p, %{nd + 5}, 0;' + _BSL +
           f'wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0;' + _BSL + '}' + _BSL + '"')
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    asm2 = ('"{' + _BSL + '.reg .pred p;' + _BSL + '.reg .b64 dd;' + _BSL + f'setp.ne.b32 p, %{nd + 6}, 0;' + _BSL +
            f'mov.b64 dd, {{%{nd + 4}, %{nd + 5}}};' + _BSL +
            f'wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, dd, p, 1, 1, 0;' + _BSL + '}' + _BSL + '"')
    return (f"__device__ __forceinline__ void wgmma_rs_{N}(float* d, const uint32_t* a, uint64_t desc, int acc) {{\n"
            f"  asm volatile({asm}\n    : {outs}\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(acc));\n}}\n"
            f"__device__ __forceinline__ void wgmma_rs2_{N}(float* d, const uint32_t* a, uint32_t dlo, uint32_t dhi, int acc) {{\n"
            f"  asm volatile({asm2}\n    : {outs}\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(dlo), \"r\"(dhi), \"r\"(acc));\n}}\n")


G_SRC = "".join(_wgmma_fn(n) for n in (16, 32, 64)) + r"""
// ============ G kernel: experts with T > TH. wgmma m64nNk16, A = dequantized weights (registers), B = activations (smem) ============
#define G_NCW 16
#define G_NTH 576            // 16 consumer warps, weight producer warp, activation producer warp
#define G_NWS 4              // weight ring slots
#define G_NBS 4              // activation ring slots (16 KB; an NB64 stage takes a pair)
#define G_WST 40960          // weights per stage: 16 tiles x (2 KB codes + 512 B scale row of the 512-K slice) = 256 rows x 256 K
#define G_BST 16384          // activation slot: up to 32 routes x 256 K bf16 (P layout core matrices)
#define G_BBAR 1984          // smem offset of the activation barriers bfull[4], bempty[4]
#define G_RING 2048
#define G_SMEM (G_RING + G_NWS * G_WST + G_NBS * G_BST)

__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void st_f32h(float* a, float v, uint64_t p) { asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(p) : "memory"); }
__device__ __forceinline__ void st_bf16h(__nv_bfloat16* a, float v, uint64_t p) {
  const unsigned short u = __bfloat16_as_ushort(__float2bfloat16(v));
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(u), "l"(p) : "memory"); }
__device__ __forceinline__ void st_v4h(void* a, uint4 v, uint64_t p) {
  asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p) : "memory"); }
__device__ __forceinline__ void tma2dh(void* dst, const CUtensorMap* tm, int x, int y, uint64_t* bar, uint64_t p) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(su32(dst)), "l"(tm), "r"(x), "r"(y), "r"(su32(bar)), "l"(p) : "memory");
}
__device__ __forceinline__ void bulkh(void* dst, const void* src, uint32_t n, uint64_t* b, uint64_t p) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(su32(dst)), "l"(src), "r"(n), "r"(su32(b)), "l"(p) : "memory");
}
#define G_SSQ G_SMEM                 // [64] floats after the rings: per-route sums of squares of the current w2 item

#ifdef MOE_TS
#define OPC_TSD (528 + 132 * 96)
#define TSDECL , long long* ts = nullptr, int stg = 0
#define TSDECL_ITEM , long long* ts = nullptr
#define TSCALL(s_) , ts, (s_)
#define TSS(k_) do { if (ts && stg < 4) ts[3 * stg + (k_)] = clock64(); } while (0)
#else
#define OPC_TSD 528
#define TSDECL
#define TSDECL_ITEM
#define TSCALL(s_)
#define TSS(k_) do {} while (0)
#endif
struct GPrm {
  const __nv_bfloat16* x; const int* ids;
  const float* gs13; const float* gs2; const float* nw1;
  long long* dbg;
  __nv_bfloat16* xg; __nv_bfloat16* gin; float* z; float* ss; int* cnt;   // xg, gin: G route slots, core-matrix tiled P layout
  int M, lo, MW, TH;
};
// tiled offset (bf16 elements) of (G route slot gr, P position pos): [gr/8][pos/8][gr%8][pos%8]
__device__ __forceinline__ size_t toff(int gr, int pos) { return ((size_t)((gr >> 3) * 512 + (pos >> 3)) << 6) + ((gr & 7) << 3) + (pos & 7); }
struct __align__(64) GMaps { CUtensorMap w13c, w13s, w2c, w2s; };

__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* tm, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(su32(dst)), "l"(tm), "r"(x), "r"(y), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void tma3d(void* dst, const CUtensorMap* tm, int x, int y, int zz, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su32(dst)), "l"(tm), "r"(x), "r"(y), "r"(zz), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) {   // B: [route group][kg][8 routes][8 k]: K-adjacent 128 B, N-adjacent 4 KB
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
__device__ __forceinline__ void dec4(uint32_t x, uint32_t sg, uint32_t sg8, uint32_t* a) {
  const uint32_t r0 = x & 0x81C081C0u, r1 = (x << 4) & 0x81C081C0u, r2 = __funnelshift_r(x, x, 6) & 0x81C081C0u;
  const uint32_t r3 = (__funnelshift_r(x, x, 2) & 0x81808180u) | ((x << 6) & 0x00400040u);
  a[0] = bmul(r0, sg); a[1] = bmul(r1, sg8); a[2] = bmul(r2, sg); a[3] = bmul(r3, sg8);
}
template <int NB> __device__ __forceinline__ void wg_rs2(float* d, const uint32_t* a, uint32_t dlo, uint32_t dhi, int acc) {
  if (NB == 16) wgmma_rs2_16(d, a, dlo, dhi, acc); else if (NB == 32) wgmma_rs2_32(d, a, dlo, dhi, acc); else wgmma_rs2_64(d, a, dlo, dhi, acc);
}
template <int NB> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t desc, int acc) {
  if (NB == 16) wgmma_rs_16(d, a, desc, acc); else if (NB == 32) wgmma_rs_32(d, a, desc, acc); else wgmma_rs_64(d, a, desc, acc);
}
__device__ __forceinline__ uint64_t pin64(uint64_t v) { asm volatile("mov.b64 %0, %0;" : "+l"(v)); return v; }
__device__ __forceinline__ void keep4(const uint32_t* a) { asm volatile("" :: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory"); }

// One item: 256 rows (16 tiles) x 4096 K, NB routes. This warp owns tiles ta and tb (rows of m64 #0 and #1 of its warpgroup).
// Item context passed to the epilogue
struct GItem { int ph, e, rb, k, np, rbase, gbase; };

// One item: 256 rows (16 tiles) x 4096 K, NB routes, then its epilogue. This warp owns tiles ta and tb
// (m64 #0 and #1 of its warpgroup). Accumulators are local so the wgmma pipeline sees no foreign definitions.
// One 256-row x 256-K stage in ring slot SLOT (compile-time, so the B descriptors are uniform: no R2UR per wgmma).
// This warp owns tile ta (16 rows) = rows 16*(ta%4).. of m64 tile ta/4 of its warpgroup.
template <int NB, int BS, int H>
__device__ __forceinline__ void g_stage(uint8_t* wring, uint8_t* bring, uint64_t* bars, int ws, uint32_t wpar, uint32_t bpar, int ta, int lane, float* dA TSDECL) {
  uint64_t* wfull = bars; uint64_t* wempty = bars + G_NWS;
  uint64_t* bfull = (uint64_t*)((uint8_t*)bars + G_BBAR); uint64_t* bempty = bfull + G_NBS;
  mbar_wait(wfull + ws, wpar);
  TSS(0);
  mbar_wait(bfull + BS, bpar);
  TSS(1);
  const uint8_t* st = wring + ws * G_WST;
  const uint4* ca = (const uint4*)(st + ta * 2048) + lane;
  const uint2 sa = *((const uint2*)(st + 32768 + ta * 512 + H * 8) + 2 * lane);   // stage half H == stage & 1
  const uint32_t bbase = su32(bring + BS * G_BST);
  const uint32_t dlo0 = ((bbase >> 4) & 0x3FFFu) | (8u << 16);   // gdesc(bbase) low word; + (offset >> 4) never carries (< 228 KB)
  uint4 qv[4];
#pragma unroll
  for (int kk = 0; kk < 4; kk++) qv[kk] = ca[kk * 32];
  asm volatile("" :: "r"(qv[0].x), "r"(qv[0].w), "r"(qv[1].x), "r"(qv[1].w), "r"(qv[2].x), "r"(qv[2].w), "r"(qv[3].x), "r"(qv[3].w), "r"(sa.x), "r"(sa.y) : "memory");
  asm volatile("" :: "r"(qv[0].y), "r"(qv[0].z), "r"(qv[1].y), "r"(qv[1].z), "r"(qv[2].y), "r"(qv[2].z), "r"(qv[3].y), "r"(qv[3].z) : "memory");
  mbar_arrive(wempty + ws);   // the stage's codes and scales are in registers: the weight slot can be refilled
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    uint32_t Q[4][4];
    const uint4 qa = qv[kk];
    const uint32_t wa = kk < 2 ? sa.x : sa.y;
    uint32_t sga, sg8a;
    scale_pair(wa, kk & 1, sga, sg8a);
    const uint32_t xa[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
    for (int jj = 0; jj < 4; jj++) dec4(xa[jj], sga, sg8a, Q[jj]);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int jj = 0; jj < 4; jj++) wg_rs2<NB>(dA, Q[jj], dlo0 + (uint32_t)(8 * kk + 2 * jj) * 8u, 256u, 1);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int jj = 0; jj < 4; jj++) keep4(Q[jj]);
  }
  TSS(2);
  mbar_arrive(bempty + BS);   // every consumer thread arrives (no divergence)
  if (NB > 32) mbar_arrive(bempty + BS + 1);
}

// One item: 256 rows (16 tiles) x 4096 K (16 stages, slots 0,1,0,1,...), NB routes, then its epilogue.
template <int NB>
__device__ __forceinline__ void g_item(const GPrm& P, uint8_t* wring, uint8_t* bring, uint64_t* bars, int ta, int lane, const GItem& it TSDECL_ITEM) {
  float dA[NB / 2];
#pragma unroll
  for (int i = 0; i < NB / 2; i++) dA[i] = 0.f;
  // stage 4q+r: weight slot r (used 4x per item). NB <= 32: activation slot r (4x per item, parity q & 1); NB64: activation
  // pair 2 (stage & 1) (8x per item, parity (stage >> 1) & 1). Every barrier sees an even number of phases per item.
  if (NB <= 32) {
    for (int u = 0; u < 4; u++) {
      g_stage<NB, 0, 0>(wring, bring, bars, 0, u & 1, u & 1, ta, lane, dA TSCALL(4 * u + 0));
      g_stage<NB, 1, 1>(wring, bring, bars, 1, u & 1, u & 1, ta, lane, dA TSCALL(4 * u + 1));
      g_stage<NB, 2, 0>(wring, bring, bars, 2, u & 1, u & 1, ta, lane, dA TSCALL(4 * u + 2));
      g_stage<NB, 3, 1>(wring, bring, bars, 3, u & 1, u & 1, ta, lane, dA TSCALL(4 * u + 3));
    }
  } else {
    for (int u = 0; u < 8; u++) {
      g_stage<NB, 0, 0>(wring, bring, bars, (2 * u) & 3, (u >> 1) & 1, u & 1, ta, lane, dA TSCALL(2 * u));
      g_stage<NB, 2, 1>(wring, bring, bars, (2 * u + 1) & 3, (u >> 1) & 1, u & 1, ta, lane, dA TSCALL(2 * u + 1));
    }
  }
#pragma unroll
  for (int i = 0; i < NB / 2; i++) asm volatile("" : "+f"(dA[i]) :: "memory");
  // ---- epilogue: D fragment n8 chunk ii: [4ii],[4ii+1] = row g, routes 8ii+2t, +1; [4ii+2],[4ii+3] = row g+8 ----
  const int g = lane >> 2, t = lane & 3, np = it.np;
  float* const s_ssq = (float*)((uint8_t*)bars + G_SSQ);
  if (it.ph == 0) {
    const float gsc = __ldg(P.gs13 + P.lo + it.e) * 128.f;
    const int pa = ppos(8 * (it.rb * 16 + ta) + g);
#pragma unroll
    for (int ii = 0; ii < NB / 8; ii++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int j = 8 * ii + 2 * t + h;
        if (j < np) {
          const float gt = dA[4 * ii + h] * gsc, up = dA[4 * ii + 2 + h] * gsc;
          P.gin[toff(it.gbase + j, pa)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
        }
      }
  } else {
    const float gsc = __ldg(P.gs2 + P.lo + it.e) * 128.f;
    const int na = 16 * (it.rb * 16 + ta) + g;
    const float wa0 = __ldg(P.nw1 + na) * gsc, wa1 = __ldg(P.nw1 + na + 8) * gsc;
    float sqv[NB / 4];
#pragma unroll
    for (int ii = 0; ii < NB / 8; ii++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int j = 8 * ii + 2 * t + h;
        const bool valid = j < np;
        const float z0 = dA[4 * ii + h] * wa0, z1 = dA[4 * ii + 2 + h] * wa1;
        if (valid) { float* zr = P.z + (size_t)(it.rbase + j) * HD; zr[na] = z0; zr[na + 8] = z1; }
        sqv[2 * ii + h] = valid ? z0 * z0 + z1 * z1 : 0.f;
      }
    // butterfly over lane bits 4, 3, 2 (= g bits 2, 1, 0): each round keeps the half of the values selected by this lane's bit
    constexpr int V = NB / 4;
    const bool b2 = lane & 16, b1 = lane & 8, b0 = lane & 4;
#pragma unroll
    for (int k = 0; k < V / 2; k++) {
      const float r = __shfl_xor_sync(0xffffffffu, b2 ? sqv[k] : sqv[k + V / 2], 16);
      sqv[k] = (b2 ? sqv[k + V / 2] : sqv[k]) + r;
    }
#pragma unroll
    for (int k = 0; k < V / 4; k++) {
      const float r = __shfl_xor_sync(0xffffffffu, b1 ? sqv[k] : sqv[k + V / 4], 8);
      sqv[k] = (b1 ? sqv[k + V / 4] : sqv[k]) + r;
    }
    if (V >= 8) {
#pragma unroll
      for (int k = 0; k < V / 8; k++) {
        const float r = __shfl_xor_sync(0xffffffffu, b0 ? sqv[k] : sqv[k + V / 8], 4);
        sqv[k] = (b0 ? sqv[k + V / 8] : sqv[k]) + r;
      }
      // kept: i = (8 b2 + 4 b1 + 2 b0) * V / 16 + k, k < V / 8  (V = 16: i = 2 g + k; V = 8: i = g)
#pragma unroll
      for (int k = 0; k < V / 8; k++) {
        const int i = g * (V / 8) + k, jr = 8 * (i >> 1) + 2 * t + (i & 1);
        if (jr < np) atomicAdd(s_ssq + jr, sqv[k]);
      }
    } else {
      sqv[0] += __shfl_xor_sync(0xffffffffu, sqv[0], 4);
      const int i = g >> 1, jr = 8 * (i >> 1) + 2 * t + (i & 1);   // V = 4: i = 2 b2 + b1
      if (!b0 && jr < np) atomicAdd(s_ssq + jr, sqv[0]);
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");   // every consumer warp's shared adds are in
    if (ta == 0) {
      if (lane < np) { atomicAdd(P.ss + it.rbase + lane, s_ssq[lane]); s_ssq[lane] = 0.f; }
      if (lane + 32 < np) { atomicAdd(P.ss + it.rbase + lane + 32, s_ssq[lane + 32]); s_ssq[lane + 32] = 0.f; }
    }
  }
}

__global__ void __launch_bounds__(G_NTH, 1) g_kernel(const GPrm P, const __grid_constant__ GMaps T) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* bars = (uint64_t*)smem;   // wfull[4] wempty[4] bfull[2] bempty[2]
  int* s_cnt = (int*)(smem + 128);
  int* s_off = s_cnt + 32;
  int* s_geid = s_off + 32;   // 33
  int* s_gp = s_geid + 33;    // 33 passes of 64 routes
  int* s_c1 = s_gp + 33;      // 33
  int* s_c2 = s_c1 + 33;      // 33
  int* s_gr = s_c2 + 33;      // 33 route prefix over G experts
  int* s_gb = s_gr + 33;      // 33 8-aligned G route slot base
  int* s_misc = s_gb + 33;    // [0]=nG [1..4]=b1 e1 b2 e2 [5]=RG [6]=last
  uint8_t* wring = smem + G_RING;
  uint8_t* bring = wring + G_NWS * G_WST;
  uint32_t* s_mask = (uint32_t*)wring;                 // routing scratch, dead before the first weight load
  uint16_t* s_tok = (uint16_t*)(s_mask + 32 * P.MW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = P.M, MW = P.MW, G = gridDim.x;

  if (tid == 0) {
    for (int s = 0; s < G_NWS; s++) { mbar_init(bars + s, 1); mbar_init(bars + G_NWS + s, G_NCW * 32); }
    for (int s = 0; s < G_NBS; s++) { mbar_init((uint64_t*)(smem + G_BBAR) + s, 1); mbar_init((uint64_t*)(smem + G_BBAR) + G_NBS + s, G_NCW * 32); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 32 * MW; i += G_NTH) s_mask[i] = 0;
  if (tid < 64) ((float*)(smem + G_SSQ))[tid] = 0.f;
  __syncthreads();
  for (int t = tid; t < M; t += G_NTH) {
    const int4 a = __ldg((const int4*)(P.ids + t * 8)), b = __ldg((const int4*)(P.ids + t * 8) + 1);
    const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int s = 0; s < 8; s++) {
      const unsigned e = (unsigned)(v[s] - P.lo);
      if (e < 32u) atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
    }
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
    const bool gx = c > P.TH;
    const int ps = gx ? (c + 63) / 64 : 0;
    int off = c, n1 = ps * 32, n2 = ps * 16, gr = gx ? c : 0, gb = gx ? (c + 7) & ~7 : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, off, d), a1 = __shfl_up_sync(0xffffffffu, n1, d), a2 = __shfl_up_sync(0xffffffffu, n2, d);
      const int a3 = __shfl_up_sync(0xffffffffu, gr, d), a4 = __shfl_up_sync(0xffffffffu, gb, d);
      if (lane >= d) { off += o; n1 += a1; n2 += a2; gr += a3; gb += a4; }
    }
    s_cnt[lane] = c; s_off[lane] = off - c;
    const unsigned bal = __ballot_sync(0xffffffffu, gx);
    const int k = __popc(bal & ((1u << lane) - 1));
    if (gx) { s_geid[k] = lane; s_gp[k] = ps; s_c1[k] = n1 - ps * 32; s_c2[k] = n2 - ps * 16; s_gr[k] = gr - c; s_gb[k] = gb - ((c + 7) & ~7); }
    const int N1 = __shfl_sync(0xffffffffu, n1, 31), N2 = __shfl_sync(0xffffffffu, n2, 31), RG = __shfl_sync(0xffffffffu, gr, 31);
    if (lane == 0) {
      const int ng = __popc(bal);
      s_c1[ng] = N1; s_c2[ng] = N2; s_gr[ng] = RG; s_geid[ng] = 0; s_gp[ng] = 1;
      s_misc[0] = ng; s_misc[5] = RG; s_misc[6] = 0;
      s_misc[1] = (int)(((long long)N1 * blockIdx.x) / G); s_misc[2] = (int)(((long long)N1 * (blockIdx.x + 1)) / G);
      s_misc[3] = (int)(((long long)N2 * blockIdx.x) / G); s_misc[4] = (int)(((long long)N2 * (blockIdx.x + 1)) / G);
    }
  }
  __syncthreads();
  for (int i = tid; i < 32 * MW; i += G_NTH) {
    const int e = i / MW, w = i - e * MW;
    uint32_t bits = s_mask[i];
    if (!bits) continue;
    int base = s_off[e];
    for (int u = 0; u < w; u++) base += __popc(s_mask[e * MW + u]);
    while (bits) { const int b = __ffs(bits) - 1; s_tok[base++] = (uint16_t)(32 * w + b); bits &= bits - 1; }
  }
  __syncthreads();
  const int ng = s_misc[0];
  // gather the G routes' activations into xg (P layout), split over all CTAs, then publish
  {
    const int RG = s_misc[5];
    const int r0 = (int)(((long long)RG * blockIdx.x) / G), r1 = (int)(((long long)RG * (blockIdx.x + 1)) / G);
    for (int it = r0 * 512 + tid; it < r1 * 512; it += G_NTH) {
      const int gi = it >> 9, q = it & 511;
      int k = 0; while (gi >= s_gr[k + 1]) k++;
      const int jj0 = gi - s_gr[k], route = s_off[s_geid[k]] + jj0, gsl = s_gb[k] + jj0;
      const uint32_t* xr = (const uint32_t*)(P.x + (size_t)s_tok[route] * HD);
      const int kk = q >> 3, jj = (q >> 1) & 3, h = q & 1;
      const int base = 32 * kk + 2 * jj + h;
      uint4 v; v.x = __ldg(xr + base); v.y = __ldg(xr + base + 8); v.z = __ldg(xr + base + 16); v.w = __ldg(xr + base + 24);
      *(uint4*)(P.xg + toff(gsl, 8 * q)) = v;
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // routing scratch in the weight ring: generic writes before TMA
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(P.cnt + 32, 1);
  }
  // Round-robin over the global G item list [w13 items of every G expert][w2 items]: CTA c takes items c, c+G, ...
  // Each expert's w13 items finish in the first rounds, so its w2 items (later rounds) do not wait; CTAs differ by <= 1 item.
  const int N1 = s_c1[ng], NI = N1 + s_c2[ng];
  const int nIt = NI > (int)blockIdx.x ? (NI - (int)blockIdx.x + G - 1) / G : 0;
  auto gitem = [&](int idx, int& k1, int& k2, GItem& it) {
    int k, loc;
    if (idx < N1) { while (idx >= s_c1[k1 + 1]) k1++; k = k1; loc = idx - s_c1[k1]; it.ph = 0; }
    else { const int i2 = idx - N1; while (i2 >= s_c2[k2 + 1]) k2++; k = k2; loc = i2 - s_c2[k2]; it.ph = 1; }
    const int Pk = s_gp[k];
    it.k = k; it.e = s_geid[k]; it.rb = loc / Pk;
    const int pp = loc - it.rb * Pk;
    it.np = min(64, s_cnt[it.e] - 64 * pp);
    it.rbase = s_off[it.e] + 64 * pp; it.gbase = s_gb[k] + 64 * pp;
    return pp;
  };

  if (warp == G_NCW) {
    // ---- weight producer: never waits on other CTAs (weights do not depend on inter) ----
    if (lane == 0 && ng > 0 && nIt > 0) {
      uint64_t* wfull = bars; uint64_t* wempty = bars + G_NWS;
      // no grid wait: the weights do not depend on the gather, and this CTA's routing scratch is dead after its barrier
      int k1 = 0, k2 = 0;
      for (int j = 0; j < nIt; j++) {
        GItem it;
        gitem(blockIdx.x + j * G, k1, k2, it);
        const int tile0 = (P.lo + it.e) * (it.ph ? 256 : 512) + it.rb * 16;
        const CUtensorMap* mc = it.ph ? &T.w2c : &T.w13c;
        const CUtensorMap* ms = it.ph ? &T.w2s : &T.w13s;
        for (int c = 0; c < 16; c++) {
          const int ws = c & 3;
          while (!mbar_try(wempty + ws, ((c >> 2) & 1) ^ 1)) __nanosleep(32);
          uint8_t* st = wring + ws * G_WST;
          mbar_expect(wfull + ws, G_WST);
          tma2d(st, mc, (c >> 1) * 512 + (c & 1) * 256, tile0, wfull + ws);
          tma2d(st + 32768, ms, 4096 + (c >> 1) * 64, tile0, wfull + ws);   // whole 512 B scale row of the K slice
        }
      }
    }
  } else if (warp == G_NCW + 1) {
    // ---- activation producer: x gather (w13) or SwiGLU output (w2, after the expert's w13 items are published) ----
    if (lane == 0 && ng > 0 && nIt > 0) {
      uint64_t* bfull = (uint64_t*)(smem + G_BBAR); uint64_t* bempty = bfull + G_NBS;
      while (ld_acq(P.cnt + 32) < G) __nanosleep(64);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      int k1 = 0, k2 = 0, waited = -1;
      for (int j = 0; j < nIt; j++) {
        GItem it;
        const int p = gitem(blockIdx.x + j * G, k1, k2, it);
        const int e = it.e, nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
        if (it.ph == 1 && waited != e) {
          while (ld_acq(P.cnt + e) < 32 * s_gp[it.k]) __nanosleep(64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
          waited = e;
        }
        const __nv_bfloat16* bsrc = (it.ph ? P.gin : P.xg) + toff(s_gb[it.k] + 64 * p, 0);   // 8-aligned slot, k-group 0
        for (int c = 0; c < 16; c++) {
          const int bs = nb <= 32 ? (c & 3) : ((2 * c) & 3), bp = (nb <= 32 ? (c >> 2) : (c >> 1)) & 1;
          while (!mbar_try(bempty + bs, bp ^ 1)) __nanosleep(32);
          if (nb > 32) while (!mbar_try(bempty + bs + 1, bp ^ 1)) __nanosleep(32);
          uint8_t* bst = bring + bs * G_BST;
          mbar_expect(bfull + bs, nb * 512);
          for (int rg = 0; rg < (nb >> 3); rg++) bulk_g2s(bst + rg * 4096, bsrc + (size_t)rg * 512 * 64 + 32 * c * 64, 4096, bfull + bs);
        }
      }
    }
  }
  if (warp < G_NCW && ng > 0) {
    // ---- consumers: 4 warpgroups; warpgroup wg = warp / 4 owns m64 tile wg (tiles 4wg..4wg+3) of the 256-row block ----
    const int ta = warp;
    int k1 = 0, k2 = 0;
    for (int j = 0; j < nIt; j++) {
      GItem it;
      gitem(blockIdx.x + j * G, k1, k2, it);
      const int nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
      if (nb == 16) g_item<16>(P, wring, bring, bars, ta, lane, it);
      else if (nb == 32) g_item<32>(P, wring, bring, bars, ta, lane, it);
      else g_item<64>(P, wring, bring, bars, ta, lane, it);
      if (it.ph == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __threadfence();
        asm volatile("bar.sync 1, 512;" ::: "memory");
        if (tid == 0) atomicAdd(P.cnt + it.e, 1);
      }
    }
  }
  __syncthreads();
  if (tid == 0) { __threadfence(); const int old = atomicAdd(P.cnt + 33, 1); s_misc[6] = (old == G - 1); }
  __syncthreads();
  if (s_misc[6] && tid < 34) P.cnt[tid] = 0;
}
"""

D2_SRC = r"""
// ============ D2 kernel (M < 64): one persistent CTA per SM ============
// Work = groups (expert e, pass p of 8 tokens), 512 w13 tiles + 256 w2 tiles each. Order per CTA (static contiguous share
// of each section): [w13 of groups A][w13 of groups B][w2 of A][w2 of B], A = the first half of the groups, so a CTA reaches
// the w2 tiles of a group long after every CTA finished that group's w13 tiles: w2 never waits in practice.
// Warps: 0-7 consumers (512-K slice each, activations in registers), 8 weight producer (TMA ring of 4 x 36 KB),
// 9 epilogue (reduces the 8 partials the consumers leave in the ring slot, then releases the slot),
// 10 activation producer (stages the 8 token rows of the next run in smem; w2 runs wait on the group's w13 counter there).
#define D2_NST 4
#define D2_RING 2944
#define D2_ROW 8208                                  // staged token row (8 KB + 16 B: conflict-free 16-B lane reads)
#define D2_STG (D2_RING + D2_NST * TILE)
#define D2_RED (D2_STG + 8 * D2_ROW)                 // partials [D2_NST][NCW][32] float4, one set per ring slot
#define D2_SMEM (D2_RED + D2_NST * NCW * 32 * 16)
// ring depth per mode: slot count NSTM, smem = control + NSTM tiles + 8 staged token rows + NSTM partial sets
#define D2_SMEM_N(n) (D2_RING + (n) * TILE + 8 * D2_ROW + (n) * NCW * 32 * 16)
#define D2_NST_M0 3
#define D2_NST_M1 4
#define D2_NST_M2 4
#define D2_NEPI 2                                   // epilogue warps
#define D2_NTH (32 * (NCW + 2 + D2_NEPI))
#define D2_CBAR 128
// weight tiles in flight per SM: before a tile goes into slot s, the tile infl_ ring positions back must have landed (an unused slot
// passes at once by the parity rule): fewer bytes in flight = shorter DRAM / L2 queues for the dependency traffic
#define INFL_WAIT() do { if (infl_ < NSTM) { const int sb_ = (int)((unsigned)(s + NSTM - infl_) % (unsigned)NSTM); mbar_wait(full + sb_, s >= infl_ ? par : par ^ 1); } } while (0)                                  // counters: [0..127] w13 tiles done per group, [128] grid barrier, [129] end

// Cursor over this CTA's 4 section ranges; (g, r) are kept incrementally (no division per item).
struct D2Cur { int k, i, en, g, r, sh; };
struct D2Item { int g, ph, r; };
__device__ __forceinline__ void d2_sec(D2Cur& c, const int* rg, int gA) {
  while (c.k < 4) {
    c.i = rg[2 * c.k]; c.en = rg[2 * c.k + 1];
    if (c.i < c.en) { c.sh = c.k < 2 ? 9 : 8; c.g = ((c.k & 1) ? gA : 0) + (c.i >> c.sh); c.r = c.i & ((1 << c.sh) - 1); return; }
    c.k++;
  }
}
__device__ __forceinline__ void d2_first(D2Cur& c, const int* rg, int gA) { c.k = 0; d2_sec(c, rg, gA); }
__device__ __forceinline__ void d2_next(D2Cur& c, const int* rg, int gA) {
  if (++c.i < c.en) { if (++c.r == (1 << c.sh)) { c.r = 0; c.g++; } return; }
  c.k++; d2_sec(c, rg, gA);
}
__device__ __forceinline__ D2Item d2_item(const D2Cur& c, int) {
  D2Item it; it.g = c.g; it.ph = c.k >= 2; it.r = c.r; return it;
}

__device__ __forceinline__ bool mbar_test(uint64_t* b, uint32_t ph) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(su32(b)), "r"(ph) : "memory"); return ok; }
template <int MODE>
__global__ void __launch_bounds__(D2_NTH, 1) d2_kernel(const Prm P) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int NSTM = MODE == 0 ? D2_NST_M0 : (MODE == 1 ? D2_NST_M1 : D2_NST_M2);   // ring slots of this mode
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + NSTM;
  uint64_t* done = empty + NSTM;
  uint64_t* bfull = done + NSTM;
  uint64_t* bempty = bfull + 1;
  uint64_t* rfree = bempty + 1;       // [NSTM] the epilogue has read the partials of the slot's last use
  constexpr bool DYN = MODE == 1;     // mode 1 (M > 8): all w2 tiles dynamic; mode 2 (M <= 8): the w2 B section dynamic
  uint64_t* tready = rfree + NSTM;  // dynamic modes: routing tables and the counter-set pick are complete
  int* s_cnt = (int*)(smem + 256);   // [32]
  int* s_off = s_cnt + 32;            // [32]
  int* s_ge = s_off + 32;             // [97] group -> expert
  int* s_gp = s_ge + 97;              // [97] group -> pass
  int* s_misc = s_gp + 97;            // [0] NG [1] gA [2] NR [3] last, [4..11] section ranges of this CTA
  uint32_t* s_mask = (uint32_t*)(smem + 1344);   // [32][MW], MW <= 2
  int* s_pre = (int*)(smem + 1600);               // [32][MW]
  uint16_t* s_tok = (uint16_t*)(smem + 1856);     // [8M] <= 504
  uint8_t* ring = smem + D2_RING;
  uint8_t* stg = smem + (D2_RING + NSTM * TILE);
  float4* red = (float4*)(smem + (D2_RING + NSTM * TILE + 8 * D2_ROW));
  int* cnt = P.cnt;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = P.M, MW = P.MW, G = gridDim.x;
  int ticket = 0;   // this CTA's start ticket: call index = ticket / G (cnt[500] only grows, by G per call)
  const bool fastw = M <= 8;   // every active expert is a single group: the weight producer schedules itself from the ids
  int fid0 = -1, fid1 = -1;
  if (fastw && warp == NCW) {
    if (2 * lane < 8 * M) fid0 = __ldg(P.ids + 2 * lane) - P.lo;
    if (2 * lane + 1 < 8 * M) fid1 = __ldg(P.ids + 2 * lane + 1) - P.lo;
  }
  constexpr int TKT = MODE == 1 ? 32 * (NCW + 1) : 0;   // mode 1: the ticket thread is warp 9 lane 0 (the consumers skip the role setup)
  constexpr int NSET = D2_NTH - 32 * (NCW + 1);         // mode 1: threads of the role setup (warps 9-11)
  if (tid == TKT) ticket = atomicAdd(P.cnt + 500, 1);
  int4 sia = make_int4(0, 0, 0, 0), sib = sia;   // mode 1: this scan thread's ids, loaded at entry (the loads overlap the setup)
  if (MODE == 1 && tid < M) { sia = __ldg((const int4*)(P.ids + tid * 8)); sib = __ldg((const int4*)(P.ids + tid * 8) + 1); }
  int pf_n = 0;   // mode 1: first-run tiles the weight producer issued before the tables barrier
  {
    const unsigned nline = (unsigned)M * (HD * 2 / 128);   // 128-B lines of x (M < 64: < 4096)
    for (unsigned l = blockIdx.x + (unsigned)G * tid; l < nline; l += (unsigned)G * D2_NTH)   // strided: no division at entry
      asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)P.x + (size_t)l * 128));
  }

  if (tid == 0) {
    for (int s = 0; s < NSTM; s++) { mbar_init(full + s, 1); mbar_init(empty + s, NCW); mbar_init(done + s, NCW); mbar_init(rfree + s, 1); }
    mbar_init(bfull, 1); mbar_init(bempty, NCW);
    if (MODE >= 1) mbar_init(tready, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 32 * MW; i += D2_NTH) s_mask[i] = 0;
  __syncthreads();
  int cp = 0;   // this call's counter set (known to the weight producer warp only from the combine on)
  if (fastw && warp == NCW) {
    // ---- weight producer, M <= 8: schedule from the ids (same sections, groups and token order as the tables) ----
    uint32_t m = 0;
    if ((unsigned)fid0 < 32u) m |= 1u << fid0;
    if ((unsigned)fid1 < 32u) m |= 1u << fid1;
    const uint32_t act = __reduce_or_sync(0xffffffffu, m);
    const int NG = __popc(act), gA = (NG + 1) >> 1;
    const int infl_ = (MODE == 2 || NG == 2) ? 2 : NSTM;   // tight slack for the last w2 group (2 groups; dynamic tail): 2 in flight
    const bool fdyn = MODE == 2 && (NG - gA) * 256 >= G;   // as the scan decides it
    int* fr = (int*)(smem + 2048);   // [0..7] section bounds, [8..39] group -> expert (this warp only; s_tok needs < 128 B here)
    if (lane < 8) {
      const int k = lane >> 1;
      const unsigned Sk = (unsigned)((k & 1) ? NG - gA : gA) * (k < 2 ? 512u : 256u);
      fr[lane] = (fdyn && k == 3) ? 0 : (int)((Sk * (blockIdx.x + (lane & 1))) / (unsigned)G);
    }
    if (lane < NG) {
      uint32_t a = act;
      for (int q = 0; q < lane; q++) a &= a - 1;
      fr[8 + lane] = __ffs(a) - 1;
    }
    __syncwarp();
    D2Cur c; d2_first(c, fr, gA);
    uint32_t tmask = 0;
    if (c.k < 2) {   // first run is a w13 run: the tokens of its expert, in increasing order (as the token lists)
      const int e = fr[8 + d2_item(c, gA).g];
      uint32_t tb = 0;
      if (fid0 == e) tb |= 1u << ((2 * lane) >> 3);
      if (fid1 == e) tb |= 1u << ((2 * lane + 1) >> 3);
      tmask = __reduce_or_sync(0xffffffffu, tb);
    }
    if (lane == 0) {
      if (c.k < 2) {
        mbar_expect(bfull, __popc(tmask) * 8192);
        int jl = 0;
        for (uint32_t b = tmask; b; b &= b - 1, jl++) bulk_g2s(stg + jl * D2_ROW, P.x + (size_t)(__ffs(b) - 1) * HD, 8192, bfull);
      }
      int s = 0; uint32_t par = 0;
      int nrun = 0, lastg = -1, lastph = -1;
      for (; c.k < 4; d2_next(c, fr, gA)) {
        const D2Item it = d2_item(c, gA);
        if (MODE == 2 && (it.g != lastg || it.ph != lastph)) { lastg = it.g; lastph = it.ph; nrun++; }
        const int e = fr[8 + it.g];
        INFL_WAIT(); mbar_wait(rfree + s, par ^ 1);
        mbar_expect(full + s, TILE);
        bulk_w(ring + s * TILE, (it.ph ? P.w2p : P.w13p) + ((size_t)(P.lo + e) * (it.ph ? 256 : 512) + it.r) * TILE, TILE, full + s);
        if (++s == NSTM) { s = 0; par ^= 1; }
      }
      if (fdyn) {
        // ---- mode 2 dynamic tail: the w2 tiles of groups B one at a time (consecutive grabs mostly share a group) ----
        mbar_wait(tready, 0);   // shared tables and the counter-set pick are complete
        const int cpw = s_misc[13] * 240, T0 = gA * 256, NT = (NG - gA) * 256;
        int* s_meta = (int*)(smem + 2928);
        int v = atomicAdd(cnt + cpw + 230, 1), curg = -1;
        while (v < NT) {
          const int vn = atomicAdd(cnt + cpw + 230, 1);   // the next grab is in flight while this tile is issued
          const int t0 = T0 + v, g2 = t0 >> 8, r = t0 & 255, e = s_ge[g2];
          if (g2 != curg) {   // new run: stage the group's inter rows once its w13 tiles are done everywhere
            curg = g2;
            const int p = s_gp[g2], tp = min(8, s_cnt[e] - 8 * p);
            while (!mbar_try(bempty, (nrun & 1) ^ 1)) __nanosleep(32);
            while (ld_acq(cnt + cpw + g2) < 512) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            mbar_expect(bfull, tp * 8192);
            const int route0 = s_off[e] + 8 * p;
            for (int jl = 0; jl < tp; jl++) bulk_g2s(stg + jl * D2_ROW, P.inter + (size_t)(route0 + jl) * HD, 8192, bfull);
            nrun++;
          }
          INFL_WAIT(); mbar_wait(rfree + s, par ^ 1);
          s_meta[s] = g2 | (r << 8) | (1 << 16);   // group, tile, one tile left in its chunk
          mbar_expect(full + s, TILE);
          bulk_w(ring + s * TILE, P.w2p + ((size_t)(P.lo + e) * 256 + r) * TILE, TILE, full + s);
          if (++s == NSTM) { s = 0; par ^= 1; }
          v = vn;
        }
        for (int q = 0; q < 2; q++) {   // two end marks, one for each epilogue warp
          mbar_wait(rfree + s, par ^ 1);
          s_meta[s] = -1;
          mbar_arrive(full + s);
          if (++s == NSTM) { s = 0; par ^= 1; }
        }
      }
    }
  } else {
  for (int t = tid; t < M; t += D2_NTH) {
    const int4 a = MODE == 1 ? sia : __ldg((const int4*)(P.ids + t * 8)), b = MODE == 1 ? sib : __ldg((const int4*)(P.ids + t * 8) + 1);
    const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int s = 0; s < 8; s++) {
      const unsigned e = (unsigned)(v[s] - P.lo);
      if (e < 32u) atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
    }
  }
  if (fastw) asm volatile("bar.sync 1, %0;" :: "n"(D2_NTH - 32) : "memory"); else __syncthreads();
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
    const int ps = (c + 7) >> 3;
    int off = c, gb = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, off, d), a1 = __shfl_up_sync(0xffffffffu, gb, d);
      if (lane >= d) { off += o; gb += a1; }
    }
    s_cnt[lane] = c; s_off[lane] = off - c;
    ((uint16_t*)(smem + 2864))[lane] = (uint16_t)(gb - ps);   // first group of this expert
    for (int p = 0; p < ps; p++) { s_ge[gb - ps + p] = lane; s_gp[gb - ps + p] = p; }
    const int NG = __shfl_sync(0xffffffffu, gb, 31), NR = __shfl_sync(0xffffffffu, off, 31);
    {
      const int gA = (NG + 1) >> 1;
      const bool dyn = (DYN && NG * 64 >= 3 * G) || (MODE == 2 && (NG - gA) * 256 >= G);   // mode 1: all w2 tiles; mode 2: w2 B
      if (lane == 0) { s_misc[0] = NG; s_misc[1] = gA; s_misc[2] = NR; s_misc[3] = 0; s_misc[12] = dyn; }
      // the 8 section bounds of this CTA, one division per lane (was 8 dependent divisions on lane 0)
      if (lane < 8) {
        const int k = lane >> 1;
        const unsigned Sk = (unsigned)((k & 1) ? NG - gA : gA) * (k < 2 ? 512u : 256u);
        s_misc[4 + lane] = (dyn && (DYN ? k >= 2 : k == 3)) ? 0 : (int)((Sk * (blockIdx.x + (lane & 1))) / (unsigned)G);
      }
    }
  }
  if (MODE == 1 && warp == NCW) {
    // ---- mode 1 fast start: the first run from the scan masks (as warp 0 numbers the groups), issued before the tables ----
    int c = 0;
    for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
    const int ps = (c + 7) >> 3;   // passes of expert lane: 0..8
    const uint32_t le = 0xffffffffu >> (31 - lane);
    const uint32_t q0 = __ballot_sync(0xffffffffu, ps & 1), q1 = __ballot_sync(0xffffffffu, ps & 2);
    const uint32_t q2 = __ballot_sync(0xffffffffu, ps & 4), q3 = __ballot_sync(0xffffffffu, ps & 8);
    const int incl = __popc(q0 & le) + 2 * __popc(q1 & le) + 4 * __popc(q2 & le) + 8 * __popc(q3 & le);   // groups of experts <= lane
    const int NG = __popc(q0) + 2 * __popc(q1) + 4 * __popc(q2) + 8 * __popc(q3);
    const unsigned S0 = (unsigned)((NG + 1) >> 1) * 512u;   // section 0: w13 tiles of groups A
    const int i0 = (int)((S0 * blockIdx.x) / (unsigned)G), i1 = (int)((S0 * (blockIdx.x + 1)) / (unsigned)G);
    if (i0 < i1) {   // always when NG > 0 (at least 512 / G tiles per CTA)
      const int g0 = i0 >> 9;
      const int e0 = __ffs(__ballot_sync(0xffffffffu, incl > g0)) - 1;
      const int p0 = g0 - __shfl_sync(0xffffffffu, incl - ps, e0);
      const int tp = min(8, __shfl_sync(0xffffffffu, c, e0) - 8 * p0);
      const int nf = min(NSTM, min(i1, (g0 + 1) << 9) - i0);   // tiles of the first run that fit the ring
      if (lane == 0) {
        const uint8_t* wb = P.w13p + ((size_t)(P.lo + e0) * 512 + (i0 & 511)) * TILE;
        mbar_expect(full, TILE);
        bulk_w(ring, wb, TILE, full);   // the first weight tile before the token rows: its latency is the longer one
        mbar_expect(bfull, tp * 8192);
        int rk = 8 * p0, jl = 0;
        for (int wd = 0; wd < MW && jl < tp; wd++) {
          uint32_t bits = s_mask[e0 * MW + wd];
          const int pc = __popc(bits);
          if (rk >= pc) { rk -= pc; continue; }
          for (int q = 0; q < rk; q++) bits &= bits - 1;
          rk = 0;
          while (bits && jl < tp) {
            const int bb = __ffs(bits) - 1; bits &= bits - 1;
            bulk_g2s(stg + jl * D2_ROW, P.x + (size_t)(32 * wd + bb) * HD, 8192, bfull);
            jl++;
          }
        }
        for (int q = 1; q < nf; q++) {   // fresh slots: their rfree waits pass at once
          mbar_expect(full + q, TILE);
          bulk_w(ring + q * TILE, wb + (size_t)q * TILE, TILE, full + q);
        }
      }
      pf_n = nf;
    }
  }
  if (fastw) asm volatile("bar.sync 1, %0;" :: "n"(D2_NTH - 32) : "memory"); else __syncthreads();
  if (warp == NCW) {
    // the weight producer starts right after the scan: it needs only the section ranges and the group -> expert table
    const int gA = s_misc[1];
    const int* rg = s_misc + 4;
    // ---- weight producer: tiles in sequence order, never waits on other CTAs ----
    if (lane == 0) {
      D2Cur c; d2_first(c, rg, gA);
      if (c.k < 2 && (MODE != 1 || pf_n == 0)) {   // first run is a w13 run: stage its token rows (from the expert's mask) before the weight burst
        const D2Item it0 = d2_item(c, gA);
        const int e = s_ge[it0.g], p = s_gp[it0.g];
        const int tp = min(8, s_cnt[e] - 8 * p);
        mbar_expect(bfull, tp * 8192);
        int rk = 8 * p, jl = 0;
        for (int wd = 0; wd < MW && jl < tp; wd++) {
          uint32_t bits = s_mask[e * MW + wd];
          const int pc = __popc(bits);
          if (rk >= pc) { rk -= pc; continue; }
          for (int q = 0; q < rk; q++) bits &= bits - 1;
          rk = 0;
          while (bits && jl < tp) {
            const int b = __ffs(bits) - 1; bits &= bits - 1;
            bulk_g2s(stg + jl * D2_ROW, P.x + (size_t)(32 * wd + b) * HD, 8192, bfull);
            jl++;
          }
        }
      }
      int s = 0; uint32_t par = 0;
      int nrun = 0, lastg = -1, lastph = -1;   // runs (staging uses) of the static part, as the consumers count them
      for (; c.k < 4; d2_next(c, rg, gA)) {
        const D2Item it = d2_item(c, gA);
        if (DYN && (it.g != lastg || it.ph != lastph)) { lastg = it.g; lastph = it.ph; nrun++; }
        if (MODE == 1 && pf_n > 0) { pf_n--; if (++s == NSTM) { s = 0; par ^= 1; } continue; }   // issued by the fast start
        const int e = s_ge[it.g];
        mbar_wait(rfree + s, par ^ 1);   // the epilogue has read this slot's last partials: every consumer is done with it
        mbar_expect(full + s, TILE);
        bulk_w(ring + s * TILE, (it.ph ? P.w2p : P.w13p) + ((size_t)(P.lo + e) * (it.ph ? 256 : 512) + it.r) * TILE, TILE, full + s);
        if (++s == NSTM) { s = 0; par ^= 1; }
      }
      if (DYN && s_misc[12]) {
        // ---- dynamic w2 tail: 4-tile chunks of one group, w2 A groups first ----
        mbar_wait(tready, 0);   // the counter-set pick (s_misc[13]) is published with the tables-ready barrier
        // tiles [0, T - TL) in 4-tile chunks, the last TL (about 2 per CTA) one by one: the end granularity is one tile
        const int cpw = s_misc[13] * 240, T = s_misc[0] * 256;
        const int TL = min(2 * G, T / 2) & ~3, NB4 = (T - TL) >> 2, NCH = NB4 + TL;
        int* s_meta = (int*)(smem + 2928);
        int v = atomicAdd(cnt + cpw + 230, 1), curg = -1;
        while (v < NCH) {
          const int vn = atomicAdd(cnt + cpw + 230, 1);   // the next grab is in flight while this chunk is issued
          const int t0 = v < NB4 ? 4 * v : (T - TL) + (v - NB4), csz = v < NB4 ? 4 : 1;
          const int g = t0 >> 8, r0 = t0 & 255, e = s_ge[g];
          if (g != curg) {   // new run: stage the group's inter rows once its w13 tiles are done everywhere
            curg = g;
            const int p = s_gp[g], tp = min(8, s_cnt[e] - 8 * p);
            while (!mbar_try(bempty, (nrun & 1) ^ 1)) __nanosleep(32);
            while (ld_acq(cnt + cpw + g) < 512) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            mbar_expect(bfull, tp * 8192);
            const int route0 = s_off[e] + 8 * p;
            for (int jl = 0; jl < tp; jl++) bulk_g2s(stg + jl * D2_ROW, P.inter + (size_t)(route0 + jl) * HD, 8192, bfull);
            nrun++;
          }
          for (int r = r0; r < r0 + csz; r++) {
            mbar_wait(rfree + s, par ^ 1);
            s_meta[s] = g | (r << 8) | ((r0 + csz - r) << 16);   // group, tile, tiles left in the chunk (consumers: after full[s], epilogue: after done[s])
            mbar_expect(full + s, TILE);
            bulk_w(ring + s * TILE, P.w2p + ((size_t)(P.lo + e) * 256 + r) * TILE, TILE, full + s);
            if (++s == NSTM) { s = 0; par ^= 1; }
          }
          v = vn;
        }
        for (int q = 0; q < 2; q++) {   // two end marks, one for each epilogue warp
          mbar_wait(rfree + s, par ^ 1);
          s_meta[s] = -1;
          mbar_arrive(full + s);
          if (++s == NSTM) { s = 0; par ^= 1; }
        }
      }
    }
  } else {
  if (MODE != 1 || warp > NCW) {   // mode 1: the consumers go straight to their loop (they need only the tables)
  {
    const int ti = MODE == 1 ? tid - 32 * (NCW + 1) : (tid < 32 * NCW ? tid : tid - 32);   // threads without the weight producer warp
    for (int i = ti; i < 32 * MW; i += (MODE == 1 ? NSET : D2_NTH - 32)) {
      const int e = i / MW, w = i - e * MW;
      uint32_t bits = s_mask[i];
      if (!bits) continue;
      int base = s_off[e];
      for (int u = 0; u < w; u++) base += __popc(s_mask[e * MW + u]);
      s_pre[i] = base;
      while (bits) { const int b = __ffs(bits) - 1; s_tok[base++] = (uint16_t)(32 * w + b); bits &= bits - 1; }
    }
  }
  if (tid == TKT) { s_misc[13] = (ticket / G) & 1; *(int*)(smem + 160) = ticket / G + 1; }   // smem + 160: the call tag
  asm volatile("bar.sync 1, %0;" :: "n"(MODE == 1 ? NSET : D2_NTH - 32) : "memory");
  if (MODE >= 1 && tid == TKT) mbar_arrive(tready);
  cp = s_misc[13] * 240;   // this call's counter set: [cp + g] w13 tiles of group g, [cp + 120 + g] w2 tiles
  if (blockIdx.x == 0)   // the other set, for the next call (not the producer warp)
    for (int i = MODE == 1 ? tid - 32 * (NCW + 1) : tid; i < 240; i += (MODE == 1 ? NSET : D2_NTH)) cnt[240 - cp + i] = 0;
  }
  const int gA = s_misc[1];
  const int* rg = s_misc + 4;

  if (warp == NCW + 2) {
    // ---- activation producer: one staging per run (group, phase); w2 runs wait for the group's w13 tiles here ----
    if (lane == 0) {
      D2Cur c; d2_first(c, rg, gA);
      int curG = -1, curPh = -1, n = 0;
      for (; c.k < 4; d2_next(c, rg, gA)) {
        const D2Item it = d2_item(c, gA);
        if (it.g == curG && it.ph == curPh) continue;
        curG = it.g; curPh = it.ph;
        if (n == 0 && c.k < 2) { n++; continue; }   // staged by the weight producer before its first tile
        const int e = s_ge[it.g], p = s_gp[it.g];
        const int tp = min(8, s_cnt[e] - 8 * p);
        while (!mbar_try(bempty, (n & 1) ^ 1)) __nanosleep(32);
        if (it.ph == 1) {
          while (ld_acq(cnt + cp + it.g) < 512) __nanosleep(64);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        mbar_expect(bfull, tp * 8192);
        const int route0 = s_off[e] + 8 * p;
        for (int jl = 0; jl < tp; jl++) {
          const __nv_bfloat16* src = it.ph ? P.inter + (size_t)(route0 + jl) * HD : P.x + (size_t)s_tok[route0 + jl] * HD;
          bulk_g2s(stg + jl * D2_ROW, src, 8192, bfull);
        }
        n++;
      }
    }
  } else if (warp < NCW) {
    // ---- consumers ----
    const int w = warp, g = lane >> 2, t = lane & 3;
    uint32_t B[1][8][4][2];
    int curG = -1, curPh = -1, n = 0, s = 0;
    uint32_t par = 0;
    bool rdy = false;
    if constexpr (MODE == 2) {
    D2Cur c; d2_first(c, rg, gA);
    const bool dynm = s_misc[12] != 0;
    const int* s_meta = (const int*)(smem + 2928);
    int ends = 0;
    for (;;) {
      int ig, iph;
      if (c.k < 4) {   // static sections
        const D2Item it = d2_item(c, gA);
        ig = it.g; iph = it.ph;
        d2_next(c, rg, gA);
      } else {         // dynamic tail: tiles as the weight producer grabbed them (slot tags), until two end marks
        if (!dynm || ends == 2) break;
        if (!rdy) mbar_wait(full + s, par);
        rdy = true;
        const int mv = s_meta[s];
        if (mv < 0) {   // end mark: hand it to this slot's epilogue warp
          __syncwarp();
          if (lane == 0) mbar_arrive(done + s);
          ends++;
          rdy = false;
          if (++s == NSTM) { s = 0; par ^= 1; }
          continue;
        }
        ig = mv & 255; iph = 1;
      }
      if (ig != curG || iph != curPh) {
        curG = ig; curPh = iph;
        const int e = s_ge[ig], p = s_gp[ig];
        const int tp = min(8, s_cnt[e] - 8 * p);
        mbar_wait(bfull, n & 1);
        const uint8_t* row = stg + g * D2_ROW + 1024 * w + 32 * t;
        const bool valid = g < tp;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
          uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
          if (valid) { v0 = *(const uint4*)(row + 128 * kk); v1 = *(const uint4*)(row + 128 * kk + 16); }
          B[0][kk][0][0] = v0.x; B[0][kk][0][1] = v0.y;
          B[0][kk][1][0] = v0.z; B[0][kk][1][1] = v0.w;
          B[0][kk][2][0] = v1.x; B[0][kk][2][1] = v1.y;
          B[0][kk][3][0] = v1.z; B[0][kk][3][1] = v1.w;
        }
        uint32_t dep = 0;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) dep |= B[0][kk][0][0] | B[0][kk][3][1];
        asm volatile("" :: "r"(dep) : "memory");   // staging read before its release
        __syncwarp();
        if (lane == 0) mbar_arrive(bempty);
        n++;
      }
      if (!rdy) mbar_wait(full + s, par);   // also implies the slot's partial set is free (the producer waited for rfree)
      const int sn = s + 1 == NSTM ? 0 : s + 1;
      rdy = mbar_test(full + sn, s + 1 == NSTM ? par ^ 1 : par);   // next slot, tested while this tile computes
      float acc[1][4];
      tile_compute<1, 1>(ring + s * TILE, w, lane, B, acc, P.m20);
      red[(s * NCW + w) * 32 + lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
      __syncwarp();
      if (lane == 0) mbar_arrive(done + s);
      if (++s == NSTM) { s = 0; par ^= 1; }
    }
    } else {
    D2Cur c; d2_first(c, rg, gA);
    for (; c.k < 4; d2_next(c, rg, gA)) {
      const D2Item it = d2_item(c, gA);
      if (it.g != curG || it.ph != curPh) {
        curG = it.g; curPh = it.ph;
        const int e = s_ge[it.g], p = s_gp[it.g];
        const int tp = min(8, s_cnt[e] - 8 * p);
        mbar_wait(bfull, n & 1);
        const uint8_t* row = stg + g * D2_ROW + 1024 * w + 32 * t;
        const bool valid = g < tp;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
          uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
          if (valid) { v0 = *(const uint4*)(row + 128 * kk); v1 = *(const uint4*)(row + 128 * kk + 16); }
          B[0][kk][0][0] = v0.x; B[0][kk][0][1] = v0.y;
          B[0][kk][1][0] = v0.z; B[0][kk][1][1] = v0.w;
          B[0][kk][2][0] = v1.x; B[0][kk][2][1] = v1.y;
          B[0][kk][3][0] = v1.z; B[0][kk][3][1] = v1.w;
        }
        uint32_t dep = 0;
#pragma unroll
        for (int kk = 0; kk < 8; kk++) dep |= B[0][kk][0][0] | B[0][kk][3][1];
        asm volatile("" :: "r"(dep) : "memory");   // staging read before its release
        __syncwarp();
        if (lane == 0) mbar_arrive(bempty);
        n++;
      }
      if (!rdy) mbar_wait(full + s, par);   // also implies the slot's partial set is free (the producer waited for rfree)
      const int sn = s + 1 == NSTM ? 0 : s + 1;
      rdy = mbar_test(full + sn, s + 1 == NSTM ? par ^ 1 : par);   // next slot, tested while this tile computes
      float acc[1][4];
      tile_compute<1, 1>(ring + s * TILE, w, lane, B, acc, P.m20);
      red[(s * NCW + w) * 32 + lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
      __syncwarp();
      if (lane == 0) mbar_arrive(done + s);
      if (++s == NSTM) { s = 0; par ^= 1; }
    }
    if (DYN && s_misc[12]) {
      // ---- dynamic w2 tail: tiles as the weight producer grabbed them (slot metadata), until two end marks ----
      const int* s_meta = (const int*)(smem + 2928);
      for (int ends = 0; ends < 2;) {
        if (!rdy) mbar_wait(full + s, par);
        const int mv = s_meta[s];
        if (mv < 0) {   // end mark: hand it to this slot's epilogue warp
          __syncwarp();
          if (lane == 0) mbar_arrive(done + s);
          ends++;
          rdy = false;
          if (++s == NSTM) { s = 0; par ^= 1; }
          continue;
        }
        const int g2 = mv & 255;
        if (g2 != curG || curPh != 1) {
          curG = g2; curPh = 1;
          const int e = s_ge[g2], p = s_gp[g2];
          const int tp = min(8, s_cnt[e] - 8 * p);
          mbar_wait(bfull, n & 1);
          const uint8_t* row = stg + g * D2_ROW + 1024 * w + 32 * t;
          const bool valid = g < tp;
#pragma unroll
          for (int kk = 0; kk < 8; kk++) {
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            if (valid) { v0 = *(const uint4*)(row + 128 * kk); v1 = *(const uint4*)(row + 128 * kk + 16); }
            B[0][kk][0][0] = v0.x; B[0][kk][0][1] = v0.y;
            B[0][kk][1][0] = v0.z; B[0][kk][1][1] = v0.w;
            B[0][kk][2][0] = v1.x; B[0][kk][2][1] = v1.y;
            B[0][kk][3][0] = v1.z; B[0][kk][3][1] = v1.w;
          }
          uint32_t dep = 0;
#pragma unroll
          for (int kk = 0; kk < 8; kk++) dep |= B[0][kk][0][0] | B[0][kk][3][1];
          asm volatile("" :: "r"(dep) : "memory");   // staging read before its release
          __syncwarp();
          if (lane == 0) mbar_arrive(bempty);
          n++;
        }
        const int sn = s + 1 == NSTM ? 0 : s + 1;
        rdy = mbar_test(full + sn, s + 1 == NSTM ? par ^ 1 : par);
        float acc[1][4];
        tile_compute<1, 1>(ring + s * TILE, w, lane, B, acc, P.m20);
        red[(s * NCW + w) * 32 + lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        __syncwarp();
        if (lane == 0) mbar_arrive(done + s);
        if (++s == NSTM) { s = 0; par ^= 1; }
      }
    }
    }
  } else {
    // ---- epilogue warps: item idx goes to warp idx % D2_NEPI (slot idx % 4 has a single owner) ----
    const int ei = warp == NCW + 1 ? 0 : warp - (NCW + 2);
    const int g = lane >> 2, t = lane & 3;
    int pend = 0, idx = 0;
    const uint32_t lltag = *(const int*)(smem + 160);
    D2Cur c; d2_first(c, rg, gA);
    for (; c.k < 4; d2_next(c, rg, gA), idx++) {
      if ((idx % D2_NEPI) != ei) continue;
      const int es = (int)((unsigned)idx % (unsigned)NSTM);
      const uint32_t epar = ((unsigned)idx / (unsigned)NSTM) & 1u;
      const D2Item it = d2_item(c, gA);
      const int e = s_ge[it.g], p = s_gp[it.g], r = it.r;
      const int tp = min(8, s_cnt[e] - 8 * p);
      const float gsc = __ldg((it.ph == 0 ? P.gs13 : P.gs2) + P.lo + e) * 128.f;
      float nwa = 0.f, nwb = 0.f;
      if (it.ph == 1) { nwa = __ldg(P.nw1 + 16 * r + g); nwb = __ldg(P.nw1 + 16 * r + g + 8); }
      mbar_wait(done + es, epar);
      float cv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 v = red[(es * NCW + w) * 32 + lane];
        cv[0] += v.x; cv[1] += v.y; cv[2] += v.z; cv[3] += v.w;
      }
      asm volatile("" :: "f"(cv[0]), "f"(cv[1]), "f"(cv[2]), "f"(cv[3]) : "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(rfree + es);
      const int rbase = s_off[e] + 8 * p;
      if (it.ph == 0) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int jl = 2 * t + h;
          if (jl < tp) {
            const float gt = cv[h] * gsc, up = cv[2 + h] * gsc;
            P.inter[(size_t)(rbase + jl) * HD + 8 * r + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
          }
        }
        pend++;
        // publish this warp's w13 tiles of the run once it has no further item in it (items left in the run: rem)
        const int rem = min(c.en - c.i, (1 << c.sh) - c.r);
        if (rem <= D2_NEPI) { __syncwarp(); if (lane == 0) red_rel_add(cnt + cp + it.g, pend); pend = 0; }
      } else {
        const int n0 = 16 * r + g, n1 = n0 + 8;
        const float w0 = nwa * gsc, w1 = nwb * gsc;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int jl = 2 * t + h;
          const bool valid = jl < tp;
          const float z0 = cv[h] * w0, z1 = cv[2 + h] * w1;
          if (valid) { unsigned long long* zr = P.zl + (size_t)(rbase + jl) * HD; st_rlx64(zr + n0, llw(z0, lltag)); st_rlx64(zr + n1, llw(z1, lltag)); }
          float sq = valid ? z0 * z0 + z1 * z1 : 0.f;
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (g == 0 && valid) st_rlx64(P.ssl + (size_t)(rbase + jl) * 256 + r, llw(sq, lltag));
        }
      }
    }
    if (MODE >= 1 && s_misc[12]) {
      // ---- dynamic w2 tail: tile identity from the slot metadata; publish per chunk ----
      const int* s_meta = (const int*)(smem + 2928);
      for (;; idx++) {
        if ((idx % D2_NEPI) != ei) continue;
        const int es = (int)((unsigned)idx % (unsigned)NSTM);
        const uint32_t epar = ((unsigned)idx / (unsigned)NSTM) & 1u;
        mbar_wait(done + es, epar);
        const int mv = s_meta[es];
        if (mv < 0) break;
        const int g2 = mv & 255, r = (mv >> 8) & 255;
        float cv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < NCW; w++) {
          const float4 v = red[(es * NCW + w) * 32 + lane];
          cv[0] += v.x; cv[1] += v.y; cv[2] += v.z; cv[3] += v.w;
        }
        asm volatile("" :: "f"(cv[0]), "f"(cv[1]), "f"(cv[2]), "f"(cv[3]) : "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(rfree + es);
        const int e = s_ge[g2], p = s_gp[g2];
        const int tp = min(8, s_cnt[e] - 8 * p);
        const float gsc = __ldg(P.gs2 + P.lo + e) * 128.f;
        const float nwa = __ldg(P.nw1 + 16 * r + g), nwb = __ldg(P.nw1 + 16 * r + g + 8);
        const int rbase = s_off[e] + 8 * p;
        const int n0 = 16 * r + g, n1 = n0 + 8;
        const float w0 = nwa * gsc, w1 = nwb * gsc;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int jl = 2 * t + h;
          const bool valid = jl < tp;
          const float z0 = cv[h] * w0, z1 = cv[2 + h] * w1;
          if (valid) { unsigned long long* zr = P.zl + (size_t)(rbase + jl) * HD; st_rlx64(zr + n0, llw(z0, lltag)); st_rlx64(zr + n1, llw(z1, lltag)); }
          float sq = valid ? z0 * z0 + z1 * z1 : 0.f;
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (g == 0 && valid) st_rlx64(P.ssl + (size_t)(rbase + jl) * 256 + r, llw(sq, lltag));
        }
      }
    }
  }
  }
  }
  // ---- combine: out[t] = sum_r g_r * z_r * rsqrt(ss_r / H + eps) from tagged words; token-blocked, 16 CTAs per token ----
  __syncthreads();
  {
    const uint32_t tag = *(const int*)(smem + 160);
    float* s_f = (float*)(smem + 192);   // [8] factor per slot of the token (0: not local)
    const int tk = (int)(((unsigned)blockIdx.x * (unsigned)M) / (unsigned)G);   // this CTA's token; >= 2 CTAs per token (M < 64)
    const int c0 = (tk * G + M - 1) / M, c1 = ((tk + 1) * G + M - 1) / M;
    const int nb = min(c1 - c0, 16), jb = blockIdx.x - c0;   // the first 16 CTAs of the token's range combine it
    if (jb >= nb) return;
    const int ca = ((HD * jb) / nb) & ~7, cb = jb == nb - 1 ? HD : ((HD * (jb + 1)) / nb) & ~7;
    const int4 ia = __ldg((const int4*)(P.ids + tk * 8)), ib = __ldg((const int4*)(P.ids + tk * 8) + 1);
    const int iv[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
    int rt[8];
    const int wd = tk >> 5;
    const uint32_t lowm = (1u << (tk & 31)) - 1u;
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const unsigned e = (unsigned)(iv[q] - P.lo);
      rt[q] = e < 32u ? s_pre[e * MW + wd] + __popc(s_mask[e * MW + wd] & lowm) : -1;
    }
    // column threads: the first column pair's z words of every local route, all loads in flight before the ss poll
    const int col0 = ca + 2 * tid;
    unsigned long long zw[8][2];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      zw[q][0] = zw[q][1] = 0ull;
      if (rt[q] >= 0 && col0 < cb) ld_rlx64x2(P.zl + (size_t)rt[q] * HD + col0, zw[q][0], zw[q][1]);
    }
    if (warp < 8) {   // warp q: slot q's factor from the 256 tagged per-tile sums of squares of its route
      int rq = -1;
#pragma unroll
      for (int q = 0; q < 8; q++) if (q == warp) rq = rt[q];
      float f = 0.f;
      if (rq >= 0) {
        const unsigned long long* base = P.ssl + (size_t)rq * 256 + lane;
        float v[8];
        uint32_t need = 0xFFu;
        for (;;) {
          unsigned long long w[8];
#pragma unroll
          for (int i = 0; i < 8; i++) if (need & (1u << i)) w[i] = ld_rlx64(base + 32 * i);
#pragma unroll
          for (int i = 0; i < 8; i++)
            if ((need & (1u << i)) && (uint32_t)(w[i] >> 32) == tag) { v[i] = __uint_as_float((uint32_t)w[i]); need &= ~(1u << i); }
          if (__all_sync(0xffffffffu, need == 0)) break;
          __nanosleep(64);
        }
        float sm = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
        sm += __shfl_xor_sync(0xffffffffu, sm, 16);
        sm += __shfl_xor_sync(0xffffffffu, sm, 8);
        sm += __shfl_xor_sync(0xffffffffu, sm, 4);
        sm += __shfl_xor_sync(0xffffffffu, sm, 2);
        sm += __shfl_xor_sync(0xffffffffu, sm, 1);
        f = __ldg(P.tw + tk * 8 + warp) * rsqrtf(sm * (1.f / HD) + 1e-8f);
      }
      if (lane == 0) s_f[warp] = f;
    }
    // first pair: re-poll stale z words (usually none: a tile's z stores precede its sum-of-squares word)
    if (col0 < cb) {
#pragma unroll
      for (int q = 0; q < 8; q++) {
        if (rt[q] >= 0) {
          const unsigned long long* zp = P.zl + (size_t)rt[q] * HD + col0;
          while ((uint32_t)(zw[q][0] >> 32) != tag || (uint32_t)(zw[q][1] >> 32) != tag) { __nanosleep(64); ld_rlx64x2(zp, zw[q][0], zw[q][1]); }
        }
      }
    }
    __syncthreads();
    float fq[8];
#pragma unroll
    for (int q = 0; q < 8; q++) fq[q] = s_f[q];
    for (int col = col0; col < cb; col += 2 * D2_NTH) {
      if (col != col0) {   // later pairs (M > ~5): the words are final by now, still checked
#pragma unroll
        for (int q = 0; q < 8; q++) {
          zw[q][0] = zw[q][1] = 0ull;
          if (rt[q] >= 0) ld_rlx64x2(P.zl + (size_t)rt[q] * HD + col, zw[q][0], zw[q][1]);
        }
#pragma unroll
        for (int q = 0; q < 8; q++) {
          if (rt[q] >= 0) {
            const unsigned long long* zp = P.zl + (size_t)rt[q] * HD + col;
            while ((uint32_t)(zw[q][0] >> 32) != tag || (uint32_t)(zw[q][1] >> 32) != tag) { __nanosleep(64); ld_rlx64x2(zp, zw[q][0], zw[q][1]); }
          }
        }
      }
      float o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int q = 0; q < 8; q++)
        if (rt[q] >= 0) { o0 += fq[q] * __uint_as_float((uint32_t)zw[q][0]); o1 += fq[q] * __uint_as_float((uint32_t)zw[q][1]); }
      *(__nv_bfloat162*)(P.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(o0, o1);
    }
  }
}
"""

GD_SRC = r"""
// ============ GD kernel (M >= 64): one launch with per-CTA roles. CTAs [0, nG) run the G program (wgmma, experts with
// more than TH tokens), CTAs [nG, G) the D program (mma.sync, the other experts); nG comes from a cost model of the routing,
// so both groups finish together. Then one grid barrier and the combine. 576 threads: 16 consumer warps + 2 role warps. ====
#ifndef OPC_NS
#define OPC_NS 0
#endif
#define OPC_KD 2                                 // D weight tiles in flight per SM (5 = the whole ring)
#define OPC_KG 2                                 // G weight stages in flight per SM (4 = the whole ring)
#define GD_NTH 608                                // + publisher warp 18 (G); idle in the D role
#define D16 16                                   // D role consumer warps, each owns a 256-K slice of every tile
#define GD_TOK (2048 + NST * TILE)               // token lists [8M] uint16 (both roles; G is done with it before its B ring fills)
#define GC_G 0                                   // counter regions: [0..31] G w13 items per expert, [32] G gather
#define GC_D 64                                  // [64..95] D w13 tiles per expert
#define GC_BAR 96
#define GC_END 97
#define GC_GQ 98                                 // G items handed out so far (dynamic, every CTA in G mode grabs)

#ifndef OPC_K1
#define OPC_K1 0      // prefetch.tensormap of the four weight maps + parameter-line touches at kernel entry
#endif
#ifndef OPC_K2
#define OPC_K2 1      // the ids loads are issued before the mbarrier init / zeroing / first barrier
#endif
#ifndef OPC_K3
#define OPC_K3 1      // fast warp-0 scan (unrolled counts, ballot ranking, closed-form cost, rank-order prefix)
#endif
#ifndef OPC_K4
#define OPC_K4 1      // token lists and route indices built per token by all threads (needs K3's local prefix)
#endif
#ifndef OPC_K5
#define OPC_K5 2      // pipelined gather (OPC_GB items per thread in flight, ballot route lookup)
#endif
#ifndef OPC_GB
#define OPC_GB 4
#endif
#ifndef OPC_GT
#define OPC_GT 2      // K5 == 2: tasks in flight per warp
#endif
#ifndef OPC_K6
#define OPC_K6 0      // the weight-producer warp (16) and the publisher warp (18) skip the token-list/gather phases; scratch behind s_tok
#endif
#ifndef OPC_K6S
#define OPC_K6S 0     // the first G item of a G CTA is static (no atomic before the first weight TMA)
#endif
#ifndef OPC_K7
#define OPC_K7 0      // the D producer issues the first K7 tiles before the consumers' activation loads are in (go); needs the K6 prologue
#endif
#ifndef OPC_K8
#define OPC_K8 0      // this CTA's 1/G slice of x is prefetched into L2 at kernel entry (the gather and the D runs read x right after the routing)
#endif
#ifndef OPC_CG
#define OPC_CG 12     // cost model: G start cost in D-tile units
#endif
#ifndef OPC_CD
#define OPC_CD 9      // cost model: D start cost in D-tile units
#endif
#ifndef OPC_DG
#define OPC_DG 0      // experiment: ns every G-role CTA sleeps after the routing is known
#endif
#ifndef OPC_DD
#define OPC_DD 0      // experiment: ns every D-role CTA sleeps after the routing is known
#endif
#ifndef OPC_K15
#define OPC_K15 0
#endif
#ifndef OPC_GATE
#define OPC_GATE 0
#endif
#if OPC_K15 && !(OPC_K6 && OPC_K6S)
#error "K15 needs K6 and K6S"
#endif
#ifndef OPC_K9
#define OPC_K9 0
#endif
#ifndef OPC_K11
#define OPC_K11 0
#endif
#ifndef OPC_K13
#define OPC_K13 0
#endif
#if OPC_K4 && !OPC_K3
#error "K4 needs K3"
#endif
struct GDPrm { Prm d; GPrm g; int* rt; int* cnt; int fast; };

// One 16-row x 256-K quarter of a D tile for warp w (256-K half of the 512-K slice w/2): 4 groups x 4 mma steps.
__device__ __forceinline__ void tile_compute16(const uint8_t* st, int w, int lane, const uint32_t (&B)[4][4][2], float (&acc)[4]) {
  const uint4* cw = (const uint4*)(st + (w >> 1) * 4096 + (w & 1) * 2048) + lane;
  const uint2 sc = *(const uint2*)(st + CODEB + (w >> 1) * 512 + lane * 16 + (w & 1) * 8);
  float cc[2][4];
#pragma unroll
  for (int h = 0; h < 2; h++) cc[h][0] = cc[h][1] = cc[h][2] = cc[h][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    const uint4 q = cw[kk * 32];
    const uint32_t sw = (kk < 2) ? sc.x : sc.y;
    uint32_t sg, sg8;
    scale_pair(sw, kk & 1, sg, sg8);
    const uint32_t qa[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const uint32_t x = qa[jj];
      const uint32_t r0 = x & 0x81C081C0u;
      const uint32_t r1 = (x << 4) & 0x81C081C0u;
      const uint32_t r2 = __funnelshift_r(x, x, 6) & 0x81C081C0u;
      const uint32_t r3 = (__funnelshift_r(x, x, 2) & 0x81808180u) | ((x << 6) & 0x00400040u);
      const uint32_t a0 = bmul(r0, sg), a1 = bmul(r1, sg8), a2 = bmul(r2, sg), a3 = bmul(r3, sg8);
      mma16816(cc[jj & 1], a0, a1, a2, a3, B[kk][jj][0], B[kk][jj][1]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) acc[i] = cc[0][i] + cc[1][i];
}


// ---- start-phase stamps (compile to nothing without -DMOE_TS) ----
enum { T_GT0 = 0, T_C0 = 1, T_IDS = 2, T_MASK = 3, T_POPC = 4, T_PREF = 5, T_RANK = 6, T_NG = 7, T_TAB = 8, T_TOK = 9, T_ROLE = 10,
       T_DGO = 11, T_DP0 = 12, T_DCGO = 13, T_DP1 = 14, T_GGAT0 = 15, T_GGAT1 = 16, T_GBAR = 17, T_GGRAB = 18, T_GI0 = 19,
       T_WP0 = 20, T_WP1 = 21, T_WP2 = 22, T_WP3 = 23, T_DBI = 24, T_DFI = 28,
       T_ROLEF = 32, T_NGC = 33, T_NGE = 34, T_NDE = 35, T_N1 = 36, T_N2 = 37, T_RG = 38, T_NI = 39,
       T_GWI = 40, T_GBI = 44, T_BP0 = 48, T_BP1 = 49, T_GS = 50, T_GT1 = 62, T_C1 = 63,
       T_INIT = 64, T_FENCE = 65, T_SYNC1 = 66, T_DC0 = 67, T_BARP = 68, T_BP2 = 69, T_X0 = 70 };
#ifdef MOE_TS
#define TSP(i) do { if (TS) TS[i] = clock64(); } while (0)
#define TSV(i, v) do { if (TS) { asm volatile("" :: "r"((int)(v)) : "memory"); TS[i] = clock64(); } } while (0)
#define TSI(b, k) do { if (TS && (k) < 4) TS[(b) + (k)] = clock64(); } while (0)
#define TSDECLARE long long* TS = P.dbg ? P.dbg + 528 + 96 * blockIdx.x : nullptr; if (TS && threadIdx.x == 0) { TS[T_GT0] = gtime(); TS[T_C0] = clock64(); }
#else
#define TSP(i) do {} while (0)
#define TSV(i, v) do {} while (0)
#define TSI(b, k) do {} while (0)
#define TSDECLARE long long* const TS = nullptr;
#endif
__global__ void __launch_bounds__(GD_NTH, 1) gd_kernel(const GDPrm Q, const __grid_constant__ GMaps T) {
  const Prm& P = Q.d;
  const GPrm& PG = Q.g;
  int* const cnt = Q.cnt;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* gbars = (uint64_t*)smem;          // G: wfull[4] wempty[4] bfull[2] bempty[2]
  uint64_t* dfull = gbars + 12;               // D: full[NST] empty[NST] (released by the epilogue) done[NST] go
  uint64_t* dempty = dfull + NST;
  uint64_t* ddone = dempty + NST;
  uint64_t* go = ddone + NST;
  uint64_t* qfull = go + 1;                   // G item queue [2]: filled by the weight producer
  uint64_t* qempty = qfull + 2;               // [2]: read by the 16 consumer warps and the activation producer
  uint64_t* pfull = (uint64_t*)(smem + 1920);  // publisher mailbox [2]: 16 consumer warps arrive after a w13 item's stores
  uint64_t* pempty = pfull + 2;                // [2]: the publisher took the entry
  int* s_pub = (int*)(smem + 1952);            // [2]: expert of the finished w13 item, -1 = end
  int* s_cnt = (int*)(smem + 256);
  int* s_off = s_cnt + 32;
  int* s_pass = s_off + 32;      // D: passes of 8 tokens
  int* s_eid = s_pass + 32;      // 33 D experts
  int* s_c1 = s_eid + 33;        // 33 D w13 tile prefix
  int* s_c2 = s_c1 + 33;         // 33 D w2 tile prefix
  int* s_geid = s_c2 + 33;       // 33 G experts
  int* s_gp = s_geid + 33;       // 33 G passes of 64 routes
  int* s_gc1 = s_gp + 33;        // 33 G w13 item prefix
  int* s_gc2 = s_gc1 + 33;       // 33 G w2 item prefix
  int* s_gr = s_gc2 + 33;        // 33 G route prefix
  int* s_gb = s_gr + 33;         // 33 G 8-aligned route slot base
  int* s_misc = s_gb + 33;       // [0]=nG CTAs [1]=ngx experts [2]=ndx experts [3]=N1 [4]=N2 [5]=NR [6]=last [7]=RG
  uint8_t* body = smem + 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = P.M, MW = P.MW, G = gridDim.x;
  // fast prologue (K6 / K7): the weight-producer warp (16) and the publisher warp (18) skip the token-list and gather phases (the other 17
  // warps number themselves 0..543 and use named barrier 2), and the routing scratch moves behind s_tok so that the first weight tiles
  // cannot overlap it. Q.fast = 0 (M too large for that layout) runs the original structure.
  const bool fast = (OPC_K6 || OPC_K7) && Q.fast != 0;
  uint32_t* s_mask = (uint32_t*)(fast ? smem + GD_TOK + ((16 * M + 15) / 16) * 16 : body);   // routing scratch (prologue only)
  int* s_pre = (int*)(s_mask + 32 * MW);
  uint16_t* s_tok = (uint16_t*)(smem + GD_TOK);
  const bool skipw = fast && (warp == G_NCW || warp == G_NCW + 2);
  const int NPB = fast ? GD_NTH - 64 : GD_NTH;
  const int bt = fast ? (warp < G_NCW ? tid : tid - 32) : tid;
#define PBAR() do { if (fast) asm volatile("bar.sync 2, %0;" :: "r"(NPB) : "memory"); else __syncthreads(); } while (0)
  TSDECLARE

#if OPC_K1
  if (tid < 4) {   // the four weight tensor maps: descriptor fetch off the first TMA's critical path
    const CUtensorMap* mp = tid == 0 ? &T.w13c : (tid == 1 ? &T.w13s : (tid == 2 ? &T.w2c : &T.w2s));
    asm volatile("prefetch.tensormap [%0];" :: "l"(mp) : "memory");
  }
  if (tid == 32) {   // parameter lines the producers read later (constant-cache misses go to memory)
    asm volatile("" :: "l"(PG.xg), "l"(PG.gin), "l"(Q.rt), "l"(Q.cnt), "l"(P.w13p), "l"(P.w2p), "l"(PG.x), "l"(P.x));
  }
#endif
#if OPC_K2
  int4 pa, pb;   // the ids of this thread's first token: requested before the init / zeroing / first barrier
  if (!skipw && bt < M) { pa = __ldg((const int4*)(P.ids + bt * 8)); pb = __ldg((const int4*)(P.ids + bt * 8) + 1); }
#endif
#if OPC_K8
  if (tid == 0) {
    const unsigned long long tot = (unsigned long long)M * HD * 2, per = ((tot / G + 15) / 16) * 16, b0 = per * blockIdx.x;
    if (b0 < tot) {
      const unsigned nbp = (unsigned)(tot - b0 < per ? tot - b0 : per);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)P.x + b0), "r"(nbp) : "memory");
    }
  }
#endif
  // ---------------- prologue: routing tables (every CTA builds the same ones) ----------------
  if (tid == 0) {
    for (int s = 0; s < G_NWS; s++) { mbar_init(gbars + s, 1); mbar_init(gbars + G_NWS + s, G_NCW * 32); }
    for (int s = 0; s < G_NBS; s++) { mbar_init((uint64_t*)(smem + G_BBAR) + s, 1); mbar_init((uint64_t*)(smem + G_BBAR) + G_NBS + s, G_NCW * 32); }
    for (int s = 0; s < NST; s++) { mbar_init(dfull + s, 1); mbar_init(dempty + s, 1); mbar_init(ddone + s, D16); }
    mbar_init(go, D16);
    mbar_init((uint64_t*)(smem + 1960), (GD_NTH - 64) / 32);   // gdone: one arrival per gather warp (fast prologue)
    for (int s = 0; s < 2; s++) { mbar_init(qfull + s, 1); mbar_init(qempty + s, G_NCW + 1); mbar_init(pfull + s, G_NCW); mbar_init(pempty + s, 1); }
    TSP(T_INIT);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    TSP(T_FENCE);
  }
  for (int i = tid; i < 32 * MW; i += GD_NTH) s_mask[i] = 0;
  if (tid < 64) ((float*)(smem + G_SSQ))[tid] = 0.f;
  __syncthreads();
  if (tid == 0) TSP(T_SYNC1);
  if (!skipw) {
    for (int t = bt; t < M; t += NPB) {
      int4 a, b;
#if OPC_K2
      if (t == bt) { a = pa; b = pb; } else { a = __ldg((const int4*)(P.ids + t * 8)); b = __ldg((const int4*)(P.ids + t * 8) + 1); }
#else
      a = __ldg((const int4*)(P.ids + t * 8)); b = __ldg((const int4*)(P.ids + t * 8) + 1);
#endif
      const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const unsigned e = (unsigned)(v[s] - P.lo);
        if (e < 32u) atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
      }
      if (t == 0) TSV(T_IDS, v[7]);
#if OPC_K9
      if ((t % G) == (int)blockIdx.x) {   // this CTA owns the prefetch of token t's row (only rows that some local expert reads)
        bool anyl = false;
#pragma unroll
        for (int s = 0; s < 8; s++) anyl |= ((unsigned)(v[s] - P.lo) < 32u);
        if (anyl) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)P.x + (size_t)t * (HD * 2)), "r"(HD * 2) : "memory");
      }
#endif
    }
  }
  __syncthreads();
  if (tid == 0) TSP(T_MASK);
#if OPC_K3
  if (warp == 0) {
    int c;
    if (MW == 4) {
      const uint4 x = *(const uint4*)(s_mask + lane * 4);
      const int p0 = __popc(x.x), p1 = __popc(x.y), p2 = __popc(x.z), p3 = __popc(x.w);
      *(int4*)(s_pre + lane * 4) = make_int4(0, p0, p0 + p1, p0 + p1 + p2);
      c = p0 + p1 + p2 + p3;
    } else if (MW == 8) {
      const uint4 x = *(const uint4*)(s_mask + lane * 8), y = *(const uint4*)(s_mask + lane * 8 + 4);
      const int p0 = __popc(x.x), p1 = __popc(x.y), p2 = __popc(x.z), p3 = __popc(x.w), p4 = __popc(y.x), p5 = __popc(y.y), p6 = __popc(y.z), p7 = __popc(y.w);
      const int a1 = p0, a2 = a1 + p1, a3 = a2 + p2, a4 = a3 + p3, a5 = a4 + p4, a6 = a5 + p5, a7 = a6 + p6;
      *(int4*)(s_pre + lane * 8) = make_int4(0, a1, a2, a3);
      *(int4*)(s_pre + lane * 8 + 4) = make_int4(a4, a5, a6, a7);
      c = a7 + p7;
    } else {
      int run = 0;
      for (int w = 0; w < MW; w++) { s_pre[lane * MW + w] = run; run += __popc(s_mask[lane * MW + w]); }
      c = run;
    }
    if (lane == 0) TSV(T_POPC, c);
    const bool gx = c > P.TH, dx = c > 0 && !gx;
    const int ps = dx ? (c + 7) / 8 : 0, gp = gx ? (c + 63) / 64 : 0;
    const int cg = gx ? c : 0, cbk = gx ? ((c + 7) & ~7) : 0;
    int gcost = 0;   // G cost of this expert in D-tile units (closed form of the per-pass sum)
    if (gx) { const int q_ = (c - 1) >> 6, rm = ((c - 1) & 63) + 1; gcost = 48 * (31 * q_ + (rm <= 16 ? 18 : (rm <= 32 ? 21 : 31))); }
    int off = c, psi = ps, gpi = gp, gri = cg, gbi = cbk;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o0 = __shfl_up_sync(0xffffffffu, off, d), o1 = __shfl_up_sync(0xffffffffu, psi, d), o2 = __shfl_up_sync(0xffffffffu, gpi, d);
      const int o3 = __shfl_up_sync(0xffffffffu, gri, d), o4 = __shfl_up_sync(0xffffffffu, gbi, d);
      if (lane >= d) { off += o0; psi += o1; gpi += o2; gri += o3; gbi += o4; }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) gcost += __shfl_xor_sync(0xffffffffu, gcost, d);
    const unsigned dbal = __ballot_sync(0xffffffffu, dx), gbal = __ballot_sync(0xffffffffu, gx);
    uint32_t gtm = 0;   // G lanes with a strictly larger key (count, then lower lane) = experts ranked before this one
    {
      const uint32_t key = gx ? (((uint32_t)c << 5) | (31u - (uint32_t)lane)) : 0u;
      uint32_t eq = 0xffffffffu;
#pragma unroll
      for (int b = 17; b >= 0; b--) {
        const uint32_t Bm = __ballot_sync(0xffffffffu, (key >> b) & 1u);
        if ((key >> b) & 1u) eq &= Bm; else { gtm |= eq & Bm; eq &= ~Bm; }
      }
    }
    const int rk = __popc(gtm & gbal);
    const int nd = __popc(dbal), ng = __popc(gbal);
    const int PS = __shfl_sync(0xffffffffu, psi, 31), GP = __shfl_sync(0xffffffffu, gpi, 31);
    const int N1 = PS * 512, N2 = PS * 256, NR = __shfl_sync(0xffffffffu, off, 31);
    const int NG1 = GP * 32, NG2 = GP * 16, RG = __shfl_sync(0xffffffffu, gri, 31);
    if (lane == 0) TSV(T_PREF, gcost + off + psi + gpi + gri + gbi);
    s_cnt[lane] = c; s_off[lane] = off - c; s_pass[lane] = ps;
    const int kd = __popc(dbal & ((1u << lane) - 1));
    if (dx) { s_eid[kd] = lane; s_c1[kd] = (psi - ps) * 512; s_c2[kd] = (psi - ps) * 256; }
    if (gx) { s_geid[rk] = lane; s_gp[rk] = gp; s_gr[rk] = c; }   // rank order (raw counts; replaced by their prefix below)
    __syncwarp();
    int GBT;
    {
      const int rgp = lane < ng ? s_gp[lane] : 0, rc = lane < ng ? s_gr[lane] : 0, rcb = (rc + 7) & ~7;
      int sgp = rgp, sc = rc, scb = rcb;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int u0 = __shfl_up_sync(0xffffffffu, sgp, d), u1 = __shfl_up_sync(0xffffffffu, sc, d), u2 = __shfl_up_sync(0xffffffffu, scb, d);
        if (lane >= d) { sgp += u0; sc += u1; scb += u2; }
      }
      if (lane < ng) { const int eg = sgp - rgp; s_gc1[lane] = eg * 32; s_gc2[lane] = eg * 16; s_gr[lane] = sc - rc; s_gb[lane] = scb - rcb; }
      GBT = __shfl_sync(0xffffffffu, scb, 31);
      if (lane == 0) TSV(T_RANK, sgp + sc + scb);
    }
    // role split: minimise max(G group time, D group time) in D-tile units (fixed start costs ~10 and ~4);
    // lane l evaluates n = l + 1, l + 33, ...; ties go to the smallest n (as a serial scan with a strict <)
    int nG = 0;
    if (ng > 0 && nd == 0) nG = G;
    else if (ng > 0) {
      const int NI = NG1 + NG2;
      const float ic = (float)gcost / (float)NI;
      float best = 1e30f;
      int bn = 0x7fffffff;
#pragma unroll
      for (int k5 = 0; k5 < 5; k5++) {
        const int n = lane + 1 + 32 * k5;
        if (n < G) {
          const float tg = (float)OPC_CG + (float)NI / (float)n * ic, td = (float)OPC_CD + 1.04f * (float)(N1 + N2) / (float)(G - n);
          const float tm = fmaxf(tg, td);
          if (tm < best) { best = tm; bn = n; }
        }
      }
      for (int n = lane + 161; n < G; n += 32) {
        const float tg = (float)OPC_CG + (float)NI / (float)n * ic, td = (float)OPC_CD + 1.04f * (float)(N1 + N2) / (float)(G - n);
        const float tm = fmaxf(tg, td);
        if (tm < best) { best = tm; bn = n; }
      }
#pragma unroll
      for (int dd = 16; dd > 0; dd >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, dd);
        const int on = __shfl_xor_sync(0xffffffffu, bn, dd);
        if (ob < best || (ob == best && on < bn)) { best = ob; bn = on; }
      }
      nG = bn == 0x7fffffff ? 0 : bn;
    }
    if (lane == 0) TSV(T_NG, nG);
    if (lane == 0) {
      s_c1[nd] = N1; s_c2[nd] = N2; s_eid[nd] = 0;
      s_gc1[ng] = NG1; s_gc2[ng] = NG2; s_gr[ng] = RG; s_geid[ng] = 0; s_gp[ng] = 1; s_gb[ng] = GBT;
      s_misc[0] = nG; s_misc[1] = ng; s_misc[2] = nd; s_misc[3] = N1; s_misc[4] = N2; s_misc[5] = NR; s_misc[6] = 0; s_misc[10] = 0; s_misc[7] = RG;
    }
  }
#else
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
    if (lane == 0) TSV(T_POPC, c);
    const bool gx = c > P.TH, dx = c > 0 && !gx;
    const int ps = dx ? (c + 7) / 8 : 0, gp = gx ? (c + 63) / 64 : 0;
    int off = c, n1 = ps * 512, n2 = ps * 256, g1 = gp * 32, g2 = gp * 16, gr = gx ? c : 0, gb = gx ? (c + 7) & ~7 : 0;
    // G cost of this expert in D-tile units: a 256-row item costs ~20 / 25 / 29 tiles for 16 / 32 / 64 routes
    int gcost = 0;
    for (int p = 0; p < gp; p++) { const int np = min(64, c - 64 * p); gcost += 48 * (np <= 16 ? 18 : (np <= 32 ? 21 : 31)); }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, off, d), a1 = __shfl_up_sync(0xffffffffu, n1, d), a2 = __shfl_up_sync(0xffffffffu, n2, d);
      const int a3 = __shfl_up_sync(0xffffffffu, g1, d), a4 = __shfl_up_sync(0xffffffffu, g2, d);
      const int a5 = __shfl_up_sync(0xffffffffu, gr, d), a6 = __shfl_up_sync(0xffffffffu, gb, d);
      if (lane >= d) { off += o; n1 += a1; n2 += a2; g1 += a3; g2 += a4; gr += a5; gb += a6; }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) gcost += __shfl_xor_sync(0xffffffffu, gcost, d);
    if (lane == 0) TSV(T_PREF, gcost + off + n1 + n2 + g1 + g2 + gr + gb);
    s_cnt[lane] = c; s_off[lane] = off - c; s_pass[lane] = ps;
    const unsigned dbal = __ballot_sync(0xffffffffu, dx), gbal = __ballot_sync(0xffffffffu, gx);
    const int kd = __popc(dbal & ((1u << lane) - 1));
    if (dx) { s_eid[kd] = lane; s_c1[kd] = n1 - ps * 512; s_c2[kd] = n2 - ps * 256; }
    {   // G experts in order of decreasing token count: rank and exclusive prefix sums in that order
      int rk = 0, pg1 = 0, pg2 = 0, pgr = 0, pgb = 0;
      const int TH_ = P.TH;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        const int cj = __shfl_sync(0xffffffffu, c, j);
        const int bf = (cj > TH_ && (cj > c || (cj == c && j < lane))) ? 1 : 0;   // expert j ranks before this lane's expert
        const int gpj = (cj + 63) >> 6;                                            // cj >= 0
        rk += bf; pg1 += bf * (gpj << 5); pg2 += bf * (gpj << 4); pgr += bf * cj; pgb += bf * ((cj + 7) & ~7);
      }
      if (gx) { s_geid[rk] = lane; s_gp[rk] = gp; s_gc1[rk] = pg1; s_gc2[rk] = pg2; s_gr[rk] = pgr; s_gb[rk] = pgb; }
      if (lane == 0) TSV(T_RANK, rk + pg1 + pg2 + pgr + pgb);
    }
    const int N1 = __shfl_sync(0xffffffffu, n1, 31), N2 = __shfl_sync(0xffffffffu, n2, 31), NR = __shfl_sync(0xffffffffu, off, 31);
    const int NG1 = __shfl_sync(0xffffffffu, g1, 31), NG2 = __shfl_sync(0xffffffffu, g2, 31), RG = __shfl_sync(0xffffffffu, gr, 31);
    const int GBT = __shfl_sync(0xffffffffu, gb, 31);
    const int nd = __popc(dbal), ng = __popc(gbal);
    // role split: minimise max(G group time, D group time) in D-tile units (fixed start costs ~10 and ~4);
    // lane l evaluates n = l + 1, l + 33, ...; ties go to the smallest n (as a serial scan with a strict <)
    int nG = 0;
    if (ng > 0 && nd == 0) nG = G;
    else if (ng > 0) {
      const int NI = NG1 + NG2;
      const float ic = (float)gcost / (float)NI;
      float best = 1e30f;
      int bn = 0x7fffffff;
      for (int n = lane + 1; n < G; n += 32) {
        const float tg = (float)OPC_CG + (float)NI / (float)n * ic, td = (float)OPC_CD + 1.04f * (float)(N1 + N2) / (float)(G - n);
        const float tm = fmaxf(tg, td);
        if (tm < best) { best = tm; bn = n; }
      }
#pragma unroll
      for (int dd = 16; dd > 0; dd >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, dd);
        const int on = __shfl_xor_sync(0xffffffffu, bn, dd);
        if (ob < best || (ob == best && on < bn)) { best = ob; bn = on; }
      }
      nG = bn == 0x7fffffff ? 0 : bn;
    }
    if (lane == 0) TSV(T_NG, nG);
    if (lane == 0) {
      s_c1[nd] = N1; s_c2[nd] = N2; s_eid[nd] = 0;
      s_gc1[ng] = NG1; s_gc2[ng] = NG2; s_gr[ng] = RG; s_geid[ng] = 0; s_gp[ng] = 1; s_gb[ng] = GBT;
      s_misc[0] = nG; s_misc[1] = ng; s_misc[2] = nd; s_misc[3] = N1; s_misc[4] = N2; s_misc[5] = NR; s_misc[6] = 0; s_misc[10] = 0; s_misc[7] = RG;
    }
  }
#endif
  __syncthreads();
  if (tid == 0) TSP(T_TAB);
  const int nG = s_misc[0];
  if (!skipw) {
#if OPC_K4
    // token lists and route indices: every thread builds the entries of its own token(s) (position = expert offset + words before + bits below)
    for (int t = bt; t < M; t += NPB) {
      int4 a, b;
#if OPC_K2
      if (t == bt) { a = pa; b = pb; } else { a = __ldg((const int4*)(P.ids + t * 8)); b = __ldg((const int4*)(P.ids + t * 8) + 1); }
#else
      a = __ldg((const int4*)(P.ids + t * 8)); b = __ldg((const int4*)(P.ids + t * 8) + 1);
#endif
      const int vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      const int wd = t >> 5;
      const uint32_t lowm = (1u << (t & 31)) - 1u;
      const bool mine = (t % G) == (int)blockIdx.x;
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const unsigned e = (unsigned)(vv[s] - P.lo);
        int pos = -1;
        if (e < 32u) { pos = s_off[e] + s_pre[e * MW + wd] + __popc(s_mask[e * MW + wd] & lowm); s_tok[pos] = (uint16_t)t; }
        if (mine) Q.rt[t * 8 + s] = pos;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the scratch / token lists lie where TMA data lands later
    PBAR();
#else
    for (int i = bt; i < 32 * MW; i += NPB) {
      const int e = i / MW, w = i - e * MW;
      uint32_t bits = s_mask[i];
      if (!bits) continue;
      int base = s_off[e];
      for (int u = 0; u < w; u++) base += __popc(s_mask[e * MW + u]);
      s_pre[i] = base;
      while (bits) { const int b = __ffs(bits) - 1; s_tok[base++] = (uint16_t)(32 * w + b); bits &= bits - 1; }
    }
    PBAR();
    if (tid == 0) TSP(T_TOK);
    // route index of every (token, slot) for the combine (this CTA's token slice), then the scratch is dead
    for (int t = blockIdx.x; t < M; t += G) {
      if (tid < 8) {
        const unsigned e = (unsigned)(__ldg(P.ids + t * 8 + tid) - P.lo);
        const int wd = t >> 5;
        Q.rt[t * 8 + tid] = e < 32u ? s_pre[e * MW + wd] + __popc(s_mask[e * MW + wd] & ((1u << (t & 31)) - 1u)) : -1;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // routing scratch lies in the rings: generic writes before TMA
    PBAR();
#endif
  }
#if OPC_DG || OPC_DD
  { const int dly = (int)blockIdx.x >= nG ? OPC_DD : OPC_DG; if (dly > 0) __nanosleep(dly); }
#endif
#ifdef MOE_TS
  if (TS && tid == 0) {
    TSP(T_ROLE); TS[T_ROLEF] = (int)blockIdx.x >= nG; TS[T_NGC] = nG; TS[T_NGE] = s_misc[1]; TS[T_NDE] = s_misc[2];
    TS[T_N1] = s_misc[3]; TS[T_N2] = s_misc[4]; TS[T_RG] = s_misc[7]; TS[T_NI] = s_gc1[s_misc[1]] + s_gc2[s_misc[1]];
  }
#endif

  if ((int)blockIdx.x >= nG) {
    // ======================= D role =======================
    const int cI = blockIdx.x - nG, nC = G - nG;
    uint8_t* ring = body;
    const int N1 = s_misc[3], N2 = s_misc[4];
    const int b1 = (int)(((long long)N1 * cI) / nC), e1 = (int)(((long long)N1 * (cI + 1)) / nC);
    const int b2 = (int)(((long long)N2 * cI) / nC), e2 = (int)(((long long)N2 * (cI + 1)) / nC);
    if (warp == D16) {
      // ---- producer ----
      if (lane == 0) {
        TSP(T_DP0);
        constexpr int RK = OPC_K7;
        if (!(fast && RK > 0)) { if (b1 < e1 || b2 < e2) mbar_wait(go, 0); }
        TSP(T_DGO);
        int s = 0, jt = 0; uint32_t par = 0;
        for (int ph = 0; ph < 2; ph++) {
          const int b = ph ? b2 : b1, en = ph ? e2 : e1;
          if (b >= en) continue;
          Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
          const uint8_t* wb = ph ? P.w2p : P.w13p;
          if (jt == 0) TSP(T_DP1);
          for (int i = b; i < en; i++, jt++) {
            const int e = s_eid[c.k];
            if (fast && RK > 0 && jt == RK) { mbar_wait(go, 0); TSP(T_DGO); }   // the first RK tiles go out before the activation loads are in
            if (OPC_KD < NST && jt >= OPC_KD) {   // tile jt - KD has landed: at most KD tiles requested and not yet in smem
              const int jo = jt - OPC_KD;
              while (!mbar_try(dfull + jo % NST, (jo / NST) & 1)) __nanosleep(20);
            }
            mbar_wait(dempty + s, par ^ 1);
            mbar_expect(dfull + s, TILE);
            TSI(T_DBI, jt);
            bulkh(ring + s * TILE, wb + ((size_t)(P.lo + e) * c.R + c.r) * TILE, TILE, dfull + s, pol_first());
            if (++s == NST) { s = 0; par ^= 1; }
            cur_next(c, s_eid, s_pass);
          }
        }
      }
    } else if (warp < D16) {
      // ---- consumers: warp w owns the 256-K slice w of every tile ----
      const int w = warp, g = lane >> 2, t = lane & 3;
      uint32_t B[4][4][2];
      int curE = -1, curP = -1, curPh = -1;
      int j = 0, s = 0; uint32_t par = 0;
      for (int ph = 0; ph < 2; ph++) {
        const int b = ph ? b2 : b1, en = ph ? e2 : e1;
        if (b >= en) continue;
        Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
        for (int i = b; i < en; i++, j++) {
          const int e = s_eid[c.k], p = c.p;
          if (e != curE || p != curP || ph != curPh) {
            const int Te = s_cnt[e];
            if (ph == 1) {
              if (lane == 0) { while (ld_acq(cnt + GC_D + e) < 512 * s_pass[e]) __nanosleep(64); }
              __syncwarp();
            }
            const int tp = min(8, Te - p * 8);
            const bool valid = g < tp;
            const int route = s_off[e] + p * 8 + g;
            const __nv_bfloat16* row = ph == 0 ? P.x + (size_t)(valid ? s_tok[route] : 0) * HD : P.inter + (size_t)route * HD;
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
              uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
              if (valid) {
                const uint4* pp = (const uint4*)(row + 256 * w + 64 * kk + 16 * t);
                if (ph == 0) { v0 = __ldg(pp); v1 = __ldg(pp + 1); } else { v0 = __ldcg(pp); v1 = __ldcg(pp + 1); }
              }
              B[kk][0][0] = v0.x; B[kk][0][1] = v0.y;
              B[kk][1][0] = v0.z; B[kk][1][1] = v0.w;
              B[kk][2][0] = v1.x; B[kk][2][1] = v1.y;
              B[kk][3][0] = v1.z; B[kk][3][1] = v1.w;
            }
            curE = e; curP = p; curPh = ph;
            if (j == 0) {
              uint32_t dep = 0;
#pragma unroll
              for (int kk = 0; kk < 4; kk++) dep |= B[kk][0][0] | B[kk][3][1];
              asm volatile("" :: "r"(dep));
              __syncwarp();
              if (lane == 0) { if (w == 0) TSP(T_DCGO); mbar_arrive(go); }
            }
          }
          mbar_wait(dfull + s, par);
          if (w == 0 && lane == 0) TSI(T_DFI, j);
          float acc[4];
          tile_compute16(ring + s * TILE, w, lane, B, acc);
          if (w == 0 && lane == 0 && j == 0) TSV(T_DC0, acc[0]);
          // the partial goes over this warp's own (consumed) codes in the slot; the epilogue releases the slot
          *((float4*)(ring + s * TILE + (w >> 1) * 4096 + (w & 1) * 2048) + lane) = make_float4(acc[0], acc[1], acc[2], acc[3]);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the TMA refill of this slot comes later
          __syncwarp();
          if (lane == 0) mbar_arrive(ddone + s);
          if (++s == NST) { s = 0; par ^= 1; }
          cur_next(c, s_eid, s_pass);
        }
      }
    } else if (warp == D16 + 1) {
      // ---- epilogue warp: 16-way reduction, SwiGLU -> inter (w13) or z + sum of squares (w2) ----
      const int g = lane >> 2, t = lane & 3;
      int j = 0, pendE = -1, pend = 0, es = 0;
      uint32_t epar = 0;
      for (int ph = 0; ph < 2; ph++) {
        const int b = ph ? b2 : b1, en = ph ? e2 : e1;
        if (b >= en) continue;
        Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
        for (int i = b; i < en; i++, j++) {
          const int e = s_eid[c.k], p = c.p, r = c.r;
          const int tp = min(8, s_cnt[e] - p * 8);
          const float gsc = __ldg((ph == 0 ? P.gs13 : P.gs2) + P.lo + e) * 128.f;
          float nwa = 0.f, nwb = 0.f;
          if (ph == 1) { nwa = __ldg(P.nw1 + 16 * r + g); nwb = __ldg(P.nw1 + 16 * r + g + 8); }
          mbar_wait(ddone + es, epar);
          float cv[4] = {0.f, 0.f, 0.f, 0.f};
          const uint8_t* rst = ring + es * TILE;
#pragma unroll
          for (int w = 0; w < D16; w++) {
            const float4 v = *((const float4*)(rst + (w >> 1) * 4096 + (w & 1) * 2048) + lane);
            cv[0] += v.x; cv[1] += v.y; cv[2] += v.z; cv[3] += v.w;
          }
          asm volatile("" :: "f"(cv[0]), "f"(cv[1]), "f"(cv[2]), "f"(cv[3]) : "memory");   // reads done before the release
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(dempty + es);
          if (++es == NST) { es = 0; epar ^= 1; }
          const int rbase = s_off[e] + p * 8;
          if (ph == 0) {
            if (e != pendE) {
              if (pend) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(cnt + GC_D + pendE, pend); }
              pendE = e; pend = 0;
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const int jl = 2 * t + h;
              if (jl < tp) {
                const float gt = cv[h] * gsc, up = cv[2 + h] * gsc;
                P.inter[(size_t)(rbase + jl) * HD + 8 * r + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
              }
            }
            pend++;
            if (i + 1 == en) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(cnt + GC_D + pendE, pend); pend = 0; pendE = -1; }
          } else {
            const int n0 = 16 * r + g, n1 = n0 + 8;
            const float w0 = nwa * gsc, w1 = nwb * gsc;
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const int jl = 2 * t + h;
              const bool valid = jl < tp;
              const float z0 = cv[h] * w0, z1 = cv[2 + h] * w1;
              if (valid) { float* zr = P.z + (size_t)(rbase + jl) * HD; zr[n0] = z0; zr[n1] = z1; }
              float sq = valid ? z0 * z0 + z1 * z1 : 0.f;
              sq += __shfl_xor_sync(0xffffffffu, sq, 4);
              sq += __shfl_xor_sync(0xffffffffu, sq, 8);
              sq += __shfl_xor_sync(0xffffffffu, sq, 16);
              if (g == 0 && valid) atomicAdd(P.ss + rbase + jl, sq);
            }
          }
          cur_next(c, s_eid, s_pass);
        }
      }
      __threadfence();
    }
    __syncthreads();   // this CTA's D work is done: it joins the G items
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the D areas become the G rings
  }
  {
    // ======================= G program (every CTA: G-role CTAs from the start, D-role CTAs after their D work) =======================
    const int cI = blockIdx.x, nC = nG, ng = s_misc[1];
    uint8_t* wring = body;
    uint8_t* bring = wring + G_NWS * G_WST;
    const int N1g = s_gc1[ng], NI = ng > 0 ? N1g + s_gc2[ng] : 0;
    auto gitem = [&](int idx, int& k1, int& k2, GItem& it) {
      int k, loc;
      if (idx < N1g) { while (idx >= s_gc1[k1 + 1]) k1++; k = k1; loc = idx - s_gc1[k1]; it.ph = 0; }
      else { const int i2 = idx - N1g; while (i2 >= s_gc2[k2 + 1]) k2++; k = k2; loc = i2 - s_gc2[k2]; it.ph = 1; }
      const int Pk = s_gp[k];
      it.k = k; it.e = s_geid[k]; it.rb = loc / Pk;
      const int pp = loc - it.rb * Pk;
      it.np = min(64, s_cnt[it.e] - 64 * pp);
      it.rbase = s_off[it.e] + 64 * pp; it.gbase = s_gb[k] + 64 * pp;
      return pp;
    };
    uint64_t* const gdone = (uint64_t*)(smem + 1960);
    // direct activation tiles for the first item (static item cI, must be a w13 item)
    const bool dirB = OPC_K15 && fast && cI < nC && cI < N1g;
    if (cI < nC && !skipw) {
      if (tid == 0) TSP(T_GGAT0);
      const int RG = s_misc[7];
      const int r0 = (int)(((long long)RG * cI) / nC), r1 = (int)(((long long)RG * (cI + 1)) / nC);
#if OPC_K5 == 1
      {
        const int nit = (r1 - r0) * 512;
        const int nj = (nit - bt + NPB - 1) / NPB;     // this thread's items bt + j * NPB < nit (uniform within a warp)
        for (int j0 = 0; j0 < nj; j0 += OPC_GB) {
          uint4 vq[OPC_GB];
          size_t dq[OPC_GB];
#pragma unroll
          for (int u = 0; u < OPC_GB; u++) {
            const int itl = bt + (j0 + u) * NPB;
            const int gi = r0 + (itl >> 9);              // warp-uniform
            const int k = __popc(__ballot_sync(0xffffffffu, lane < ng && gi >= s_gr[lane + 1]));   // expert rank of route gi
            dq[u] = ~(size_t)0;
            if (itl < nit) {
              const int q = itl & 511;
              const int jj0 = gi - s_gr[k], route = s_off[s_geid[k]] + jj0, gsl = s_gb[k] + jj0;
              const uint32_t* xr = (const uint32_t*)(P.x + (size_t)s_tok[route] * HD);
              const int kk = q >> 3, jj = (q >> 1) & 3, h = q & 1;
              const int base = 32 * kk + 2 * jj + h;
              vq[u].x = __ldg(xr + base); vq[u].y = __ldg(xr + base + 8); vq[u].z = __ldg(xr + base + 16); vq[u].w = __ldg(xr + base + 24);
              dq[u] = toff(gsl, 8 * q);
            }
          }
          if (bt == 0 && j0 == 0) TSP(T_X0);
          if (bt == 0 && j0 == 0) TSV(T_X0 + 1, vq[0].x);
#pragma unroll
          for (int u = 0; u < OPC_GB; u++) if (dq[u] != ~(size_t)0) *(uint4*)(PG.xg + dq[u]) = vq[u];
        }
      }
#elif OPC_K5 == 2
      {   // coalesced gather: tasks = (group of 8 route slots, k-chunk octet) = 1 KB; a warp's lanes are (route slot, k-chunk): 4 full 128-B lines per store
        const int NGR = s_gb[ng] >> 3;
        const int T = NGR * 64;
        const int t0 = (int)(((long long)T * cI) / nC), t1 = (int)(((long long)T * (cI + 1)) / nC);
        const int wsl = bt >> 5, NW = NPB >> 5;
        const int r8 = lane & 7, kc = lane >> 3;
        for (int tb = t0 + wsl; tb < t1; tb += NW * OPC_GT) {
          uint4 vq[OPC_GT][2];
          size_t dq[OPC_GT][2];
          bool okq[OPC_GT];
#pragma unroll
          for (int u = 0; u < OPC_GT; u++) {
            const int tau = tb + u * NW;
            okq[u] = false;
            if (tau < t1) {   // warp-uniform
              const int g = tau >> 6, kk = tau & 63;
              const int k = __popc(__ballot_sync(0xffffffffu, lane < ng && 8 * g >= s_gb[lane])) - 1;
              const int e = s_geid[k];
              const int jj0 = 8 * g + r8 - s_gb[k];
              if (jj0 < s_cnt[e]) {
                okq[u] = true;
                const uint32_t* xr = (const uint32_t*)(P.x + (size_t)s_tok[s_off[e] + jj0] * HD);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                  const int q = 8 * kk + 4 * i + kc, base = 32 * kk + 4 * i + kc;
                  vq[u][i].x = __ldg(xr + base); vq[u][i].y = __ldg(xr + base + 8); vq[u][i].z = __ldg(xr + base + 16); vq[u][i].w = __ldg(xr + base + 24);
                  dq[u][i] = toff(8 * g + r8, 8 * q);
                }
              }
            }
          }
#pragma unroll
          for (int u = 0; u < OPC_GT; u++) if (okq[u]) { *(uint4*)(PG.xg + dq[u][0]) = vq[u][0]; *(uint4*)(PG.xg + dq[u][1]) = vq[u][1]; }
        }
      }
#else
      for (int it = r0 * 512 + bt; it < r1 * 512; it += NPB) {
        const int gi = it >> 9, q = it & 511;
        int k = 0; while (gi >= s_gr[k + 1]) k++;
        const int jj0 = gi - s_gr[k], route = s_off[s_geid[k]] + jj0, gsl = s_gb[k] + jj0;
        const uint32_t* xr = (const uint32_t*)(P.x + (size_t)s_tok[route] * HD);
        const int kk = q >> 3, jj = (q >> 1) & 3, h = q & 1;
        const int base = 32 * kk + 2 * jj + h;
        uint4 v; v.x = __ldg(xr + base); v.y = __ldg(xr + base + 8); v.z = __ldg(xr + base + 16); v.w = __ldg(xr + base + 24);
        *(uint4*)(PG.xg + toff(gsl, 8 * q)) = v;
      }
#endif
      if (bt == 0) TSP(T_X0 + 2);
#if OPC_GATE == 2
      if (fast && lane == 0) mbar_arrive(gdone);
#endif
#if OPC_K15
      uint4 dv[8];
      int dofs[8];
      int nb0 = 16;
      if (dirB) {
        GItem it0; int a1_ = 0, a2_ = 0;
        gitem(cI, a1_, a2_, it0);
        nb0 = it0.np <= 16 ? 16 : (it0.np <= 32 ? 32 : 64);
        const int tot = 2 * nb0 * 32;                       // chunks of 16 B: 2 stages x nb0 routes x 32 k-chunks
#pragma unroll
        for (int u = 0; u < 8; u++) {
          const int ch = bt + u * NPB;
          dofs[u] = -1;
          if (ch < tot) {
            const int c0 = ch / (nb0 * 32), rem = ch - c0 * (nb0 * 32);
            const int rg = rem >> 8, kg = (rem >> 3) & 31, r = rem & 7;
            const int jj = 8 * rg + r;
            if (jj < it0.np) {
              const int q = 32 * c0 + kg, base = 32 * (q >> 3) + (q & 7);
              const uint32_t* xr = (const uint32_t*)(P.x + (size_t)s_tok[it0.rbase + jj] * HD);
              dv[u].x = __ldg(xr + base); dv[u].y = __ldg(xr + base + 8); dv[u].z = __ldg(xr + base + 16); dv[u].w = __ldg(xr + base + 24);
              dofs[u] = (nb0 <= 32 ? c0 : 2 * c0) * G_BST + rg * 4096 + kg * 128 + r * 16;
            }
          }
        }
        if (bt == 0) TSP(T_X0 + 5);
      }
      PBAR();   // every thread has read s_tok (it lies in the B ring); the direct tiles may overwrite it
      if (dirB) {
#pragma unroll
        for (int u = 0; u < 8; u++) if (dofs[u] >= 0) *(uint4*)(bring + dofs[u]) = dv[u];
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (bt == 0) TSP(T_X0 + 6);
      }
#endif
      asm volatile("fence.proxy.async.global;" ::: "memory");
      if (bt == 0) TSP(T_X0 + 3);
      __threadfence();
      if (bt == 0) TSP(T_X0 + 4);
      PBAR();
#if OPC_K15
      if (bt == 0 && dirB) {   // stages 0 and 1 of the first item are in smem
        uint64_t* bfull0 = (uint64_t*)(smem + G_BBAR);
        mbar_arrive(bfull0 + 0);
        mbar_arrive(bfull0 + (nb0 <= 32 ? 1 : 2));
      }
#endif
#if OPC_GATE == 1
      if (fast && lane == 0) mbar_arrive(gdone);
#endif
      if (bt == 0) { TSP(T_GGAT1); atomicAdd(cnt + GC_G + 32, 1); }
    }
    if (warp == G_NCW) {
      if (lane == 0 && NI > 0) {
        uint64_t* wfull = gbars; uint64_t* wempty = gbars + G_NWS;
        int k1 = 0, k2 = 0, gs = 0;
        TSP(T_WP0);
        const int q = (NI + nC - 1) / nC;                    // rounds of the G CTAs
#if OPC_K6S
        const int NS = nC;                                        // item cI first (static), then dynamic from nC on
        const int nst = cI < nC ? 1 : 0;
#else
        const int NS = OPC_NS ? (q > 1 ? nC * (q - 1) : 0) : 0;   // items [0, NS): static; [NS, NI): dynamic
        const int nst = OPC_NS ? (cI < nC && q > 1 ? q - 1 : 0) : 0;
#endif
        for (int n = 0;; n++) {
          while (!mbar_try(qempty + (n & 1), ((n >> 1) & 1) ^ 1)) __nanosleep(32);
          const int idx = n < nst ? cI + n * nC : NS + atomicAdd(cnt + GC_GQ, 1);
          s_misc[8 + (n & 1)] = idx < NI ? idx : -1;
          if (n == 0) TSV(T_GGRAB, idx);
          mbar_arrive(qfull + (n & 1));
          if (n == 0) TSP(T_WP1);
          if (idx >= NI) break;
          GItem it;
          gitem(idx, k1, k2, it);
          if (n == 0) TSP(T_WP2);
          const int tile0 = (P.lo + it.e) * (it.ph ? 256 : 512) + it.rb * 16;
          const CUtensorMap* mc = it.ph ? &T.w2c : &T.w13c;
          const CUtensorMap* ms = it.ph ? &T.w2s : &T.w13s;
          for (int c = 0; c < 16; c++, gs++) {
            const int ws = c & 3;
#if OPC_GATE
            if (n == 0 && c == 0 && cI < nC && fast) mbar_wait(gdone, 0);
#endif
#if OPC_K13
            if (n == 0 && c == 1 && cI < nC) { while (*(volatile int*)&s_misc[10] == 0) __nanosleep(16); }   // the first activation copy goes out before the second weight stage
#endif
            if (OPC_KG < G_NWS && gs >= OPC_KG) {   // stage gs - KG has landed
              const int go_ = gs - OPC_KG;
              while (!mbar_try(wfull + (go_ & 3), (go_ >> 2) & 1)) __nanosleep(20);
            }
            while (!mbar_try(wempty + ws, ((c >> 2) & 1) ^ 1)) __nanosleep(32);
            uint8_t* st = wring + ws * G_WST;
            mbar_expect(wfull + ws, G_WST);
            if (n == 0) TSI(T_GWI, c);
            tma2dh(st, mc, (c >> 1) * 512 + (c & 1) * 256, tile0, wfull + ws, pol_first());
            tma2dh(st + 32768, ms, 4096 + (c >> 1) * 64, tile0, wfull + ws, pol_first());
            if (n == 0 && c == 0) TSP(T_WP3);
          }
        }
      }
    } else if (warp == G_NCW + 1) {
      if (lane == 0 && NI > 0) {
        uint64_t* bfull = (uint64_t*)(smem + G_BBAR); uint64_t* bempty = bfull + G_NBS;
        int k1 = 0, k2 = 0, waited = -1;
        bool gathered = false;
        for (int n = 0;; n++) {
          mbar_wait(qfull + (n & 1), (n >> 1) & 1);
          const int idx = s_misc[8 + (n & 1)];
          mbar_arrive(qempty + (n & 1));
          if (n == 0) TSP(T_BP0);
          if (idx < 0) break;
#if OPC_K11
          GItem it;
          const int p = gitem(idx, k1, k2, it);
          if (n == 0) TSP(T_BP1);
          const int e = it.e, nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
          const __nv_bfloat16* bsrc = (it.ph ? PG.gin : PG.xg) + toff(s_gb[it.k] + 64 * p, 0);
          if (n == 0) TSP(T_BP2);
          if (!gathered) {
            while (ld_acq(cnt + GC_G + 32) < nC) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            gathered = true;
            TSP(T_GBAR);
          }
          if (it.ph == 1 && waited != e) {
            while (ld_acq(cnt + GC_G + e) < 32 * s_gp[it.k]) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            waited = e;
          }
#else
          if (!gathered) {
            while (ld_acq(cnt + GC_G + 32) < nC) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            gathered = true;
            TSP(T_GBAR);
          }
          GItem it;
          const int p = gitem(idx, k1, k2, it);
          if (n == 0) TSP(T_BP1);
          const int e = it.e, nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
          if (it.ph == 1 && waited != e) {
            while (ld_acq(cnt + GC_G + e) < 32 * s_gp[it.k]) __nanosleep(64);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            waited = e;
          }
          const __nv_bfloat16* bsrc = (it.ph ? PG.gin : PG.xg) + toff(s_gb[it.k] + 64 * p, 0);
          if (n == 0) TSP(T_BP2);
#endif
          for (int c = (dirB && n == 0) ? 2 : 0; c < 16; c++) {
            const int bs = nb <= 32 ? (c & 3) : ((2 * c) & 3), bp = (nb <= 32 ? (c >> 2) : (c >> 1)) & 1;
            while (!mbar_try(bempty + bs, bp ^ 1)) __nanosleep(32);
            if (nb > 32) while (!mbar_try(bempty + bs + 1, bp ^ 1)) __nanosleep(32);
            uint8_t* bst = bring + bs * G_BST;
            mbar_expect(bfull + bs, nb * 512);
            if (n == 0) TSI(T_GBI, c);
            for (int rg = 0; rg < (nb >> 3); rg++) bulk_g2s(bst + rg * 4096, bsrc + (size_t)rg * 512 * 64 + 32 * c * 64, 4096, bfull + bs);
#if OPC_K13
            if (n == 0 && c == 0) { __threadfence_block(); *(volatile int*)&s_misc[10] = 1; }
#endif
          }
        }
      }
    } else if (warp < G_NCW && NI > 0) {
      const int ta = warp;
      int k1 = 0, k2 = 0, pj = 0;
      for (int n = 0;; n++) {
        mbar_wait(qfull + (n & 1), (n >> 1) & 1);
        const int idx = s_misc[8 + (n & 1)];
        __syncwarp();
        if (lane == 0) mbar_arrive(qempty + (n & 1));
        if (idx < 0) {
          if (lane == 0) {
            mbar_wait(pempty + (pj & 1), ((pj >> 1) & 1) ^ 1);
            if (warp == 0) s_pub[pj & 1] = -1;
            mbar_arrive(pfull + (pj & 1));
          }
          break;
        }
        GItem it;
        gitem(idx, k1, k2, it);
        const int nb = it.np <= 16 ? 16 : (it.np <= 32 ? 32 : 64);
#ifdef MOE_TS
        long long* const tsi = (TS && n == 0 && ta == 0 && lane == 0) ? TS + T_GS : nullptr;
        if (tsi) TSP(T_GI0);
#define TSITEM , tsi
#else
#define TSITEM
#endif
        if (nb == 16) g_item<16>(PG, wring, bring, gbars, ta, lane, it TSITEM);
        else if (nb == 32) g_item<32>(PG, wring, bring, gbars, ta, lane, it TSITEM);
        else g_item<64>(PG, wring, bring, gbars, ta, lane, it TSITEM);
        if (it.ph == 0) {
          
          __syncwarp();
          if (lane == 0) {
            mbar_wait(pempty + (pj & 1), ((pj >> 1) & 1) ^ 1);
            if (warp == 0) s_pub[pj & 1] = it.e;
            mbar_arrive(pfull + (pj & 1));
          }
          pj++;
        }
      }
    } else if (warp == G_NCW + 2 && NI > 0) {
      // ---- publisher: a w13 item's gin rows become visible GPU-wide, then its expert's counter goes up ----
      if (lane == 0) {
        for (int j = 0;; j++) {
          while (!mbar_try(pfull + (j & 1), (j >> 1) & 1)) __nanosleep(20);
          const int e = s_pub[j & 1];
          mbar_arrive(pempty + (j & 1));
          if (e < 0) break;
          __threadfence();
          atomicAdd(cnt + GC_G + e, 1);
        }
      }
    }
  }
  // ---------------- grid barrier, then combine: out[t] = sum_r g_r * z_r * rsqrt(ss_r / H + eps) ----------------
  __threadfence();   // every thread's z / ss / route-table writes are visible GPU-wide before this CTA arrives
  __syncthreads();
#ifdef MOE_TS
  if (TS && tid == 0) { TS[T_GT1] = gtime(); TS[T_C1] = clock64(); }
#endif
  if (tid == 0) {
    __threadfence();
    atomicAdd(cnt + GC_BAR, 1);
    while (ld_acq(cnt + GC_BAR) < G) __nanosleep(32);
  }
  __syncthreads();
  if (tid == 0) TSP(T_BARP);
  {
    constexpr int NGRP = GD_NTH / 64;
    const int grp = tid >> 6, gl = tid & 63;
    const int nitems = M * 16;
    for (int it = blockIdx.x * NGRP + grp; grp < NGRP && it < nitems; it += G * NGRP) {
      const int tk = it >> 4, col = (it & 15) * 256 + gl * 4;
      const int4 ia = __ldcg((const int4*)(Q.rt + tk * 8)), ib = __ldcg((const int4*)(Q.rt + tk * 8) + 1);
      const float4 fa = __ldg((const float4*)(P.tw + tk * 8)), fb = __ldg((const float4*)(P.tw + tk * 8) + 1);
      const int rt[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
      const float fv[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
      float ssv[8];
      float4 zv[8];
#pragma unroll
      for (int s = 0; s < 8; s++) {
        ssv[s] = 0.f; zv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (rt[s] >= 0) { ssv[s] = __ldcg(P.ss + rt[s]); zv[s] = __ldcg((const float4*)(P.z + (size_t)rt[s] * HD + col)); }
      }
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int s = 0; s < 8; s++) {
        if (rt[s] >= 0) {
          const float f = fv[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
          a.x += f * zv[s].x; a.y += f * zv[s].y; a.z += f * zv[s].z; a.w += f * zv[s].w;
        }
      }
      __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x, a.y), o1 = __floats2bfloat162_rn(a.z, a.w);
      uint2 pk; pk.x = *(uint32_t*)&o0; pk.y = *(uint32_t*)&o1;
      *(uint2*)(P.out + (size_t)tk * HD + col) = pk;
    }
  }
  __syncthreads();
  if (tid == 0) { __threadfence(); const int old = atomicAdd(cnt + GC_END, 1); s_misc[6] = (old == G - 1); }
  __syncthreads();
  if (s_misc[6]) {
    if (tid < 128) cnt[tid] = 0;
    for (int r = tid; r < s_misc[5]; r += GD_NTH) P.ss[r] = 0.f;
  }
}
"""

_m1_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

#define NCW 8
#define NTH 320
#define TILE 36864
#define CODEB 32768
#define NST 5
#define HD 4096
#define RING_OFF 1024
#define B_SCALE 0x71807180u   // bf16x2 (2^100, 2^100)
#define F_BIAS 0x49000000u    // fp32 exponent bias for scale * 2^26

struct Prm {
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const uint8_t* w13p; const uint8_t* w2p; const float* gs13; const float* gs2; const float* nw1;
  __nv_bfloat16* inter; float* z; float* ss; int* cnt; __nv_bfloat16* out;
  long long* dbg;
  unsigned long long* zl; unsigned long long* ssl;   // D2: tagged z [R][HD], tagged per-(route, w2 tile) sums of squares [R][256]
  int M, lo, MW, TH;
  uint32_t m20;
};

// P layout of a 64-wide k group: physical k = 64kk + 16t + 4jj + q sits at 64kk + 16jj + 8(q>>1) + 2t + (q&1), so that
// the 16 logical k of mma step jj are contiguous (the wgmma B operand) while matching the A fragments of the repack.
__device__ __forceinline__ int ppos(int f) {
  const int kk = f >> 6, t = (f >> 4) & 3, jj = (f >> 2) & 3, q = f & 3;
  return (kk << 6) | (jj << 4) | ((q >> 1) << 3) | (t << 1) | (q & 1);
}

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ bool mbar_try(uint64_t* b, uint32_t ph) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(su32(b)), "r"(ph) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) { while (!mbar_try(b, ph)); }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t n, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(su32(dst)), "l"(src), "r"(n), "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void bulk_w(void* dst, const void* src, uint32_t n, uint64_t* b) {   // D2 weight tiles: L2 evict_first
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(su32(dst)), "l"(src), "r"(n), "r"(su32(b)), "l"(p) : "memory");
}
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx64(unsigned long long* p, unsigned long long v) { asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ unsigned long long ld_rlx64(const unsigned long long* p) { unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void ld_rlx64x2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory"); }
__device__ __forceinline__ unsigned long long llw(float v, uint32_t tag) { return ((unsigned long long)tag << 32) | __float_as_uint(v); }
__device__ __forceinline__ void red_rel_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void scale_pair(uint32_t sw, int odd, uint32_t& sg, uint32_t& sg8) {
  // (row g scale, row g+8 scale) as one bf16x2; the replicated halves fold into the HMUL2 operands
  const uint32_t pr = __byte_perm(sw, 0, odd ? 0x4342 : 0x4140) * 16u + 0x76807680u;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }" : "=r"(sg), "=r"(sg8) : "r"(pr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifdef MOE_PROF
#define DBG(i, v) do { if (P.dbg) P.dbg[blockIdx.x * 32 + (i)] = (long long)(v); } while (0)
#define PCLK(v) const long long v = clock64()
#define PACC(a, v) a += clock64() - v
#else
#define DBG(i, v) do { } while (0)
#define PCLK(v) do { } while (0)
#define PACC(a, v) do { } while (0)
#endif

// One 16-row x 512-K slice of a tile for this warp: 8 groups x 4 mma steps, NT n8 token tiles.
template <int NT, int NTMAX>
__device__ __forceinline__ void tile_compute(const uint8_t* st, int w, int lane, const uint32_t (&B)[NTMAX][8][4][2], float (&acc)[NTMAX][4], uint32_t m20) {
  const uint4* cw = (const uint4*)(st + w * 4096) + lane;
  const uint4 sc = *((const uint4*)(st + CODEB + w * 512) + lane);
  float cc[NT][2][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int h = 0; h < 2; h++) cc[n][h][0] = cc[n][h][1] = cc[n][h][2] = cc[n][h][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    const uint4 q = cw[kk * 32];
    const uint32_t sw = (kk < 2) ? sc.x : (kk < 4) ? sc.y : (kk < 6) ? sc.z : sc.w;
    uint32_t sg, sg8;
    scale_pair(sw, kk & 1, sg, sg8);
    const uint32_t qa[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const uint32_t x = qa[jj];
      const uint32_t r0 = x & 0x81C081C0u;
      const uint32_t r1 = (x << 4) & 0x81C081C0u;
      const uint32_t r2 = __funnelshift_r(x, x, 6) & 0x81C081C0u;
      const uint32_t r3 = (__funnelshift_r(x, x, 2) & 0x81808180u) | ((x << 6) & 0x00400040u);
      const uint32_t a0 = bmul(r0, sg), a1 = bmul(r1, sg8), a2 = bmul(r2, sg), a3 = bmul(r3, sg8);
#pragma unroll
      for (int n = 0; n < NT; n++) mma16816(cc[n][jj & 1], a0, a1, a2, a3, B[n][kk][jj][0], B[n][kk][jj][1]);
    }
  }
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[n][i] = cc[n][0][i] + cc[n][1][i];
}

// Item cursor: per phase, touched experts in index order; per expert, passes (token chunks) outer, tiles inner.
struct Cur { int k, r, p, R, P; };
__device__ __forceinline__ void cur_init(Cur& c, int R, int start, const int* cc, const int* s_eid, const int* s_pass) {
  c.R = R; int k = 0; while (start >= cc[k + 1]) k++;
  c.k = k; c.P = s_pass[s_eid[k]]; const int loc = start - cc[k]; c.p = loc / R; c.r = loc - c.p * R;
}
__device__ __forceinline__ void cur_next(Cur& c, const int* s_eid, const int* s_pass) {
  if (++c.r == c.R) { c.r = 0; if (++c.p == c.P) { c.p = 0; c.k++; c.P = s_pass[s_eid[c.k]]; } }
}

template <int NTMAX>
__global__ void __launch_bounds__(NTH, 1) moe_kernel(const Prm P) {
  constexpr int TPP = 8 * NTMAX;   // tokens per pass
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)smem;
  uint64_t* empty = full + NST;
  uint64_t* done = empty + NST;
  uint64_t* go = done + NST;
  int* s_cnt = (int*)(smem + 128);
  int* s_off = s_cnt + 32;
  int* s_pass = s_off + 32;
  int* s_eid = s_pass + 32;   // 33 (sentinel)
  int* s_c1 = s_eid + 33;     // 33
  int* s_c2 = s_c1 + 33;      // 33
  int* s_misc = s_c2 + 33;    // [0]=ntouched [1]=b1 [2]=e1 [3]=b2 [4]=e2 [5]=nroutes [6]=last
  uint8_t* ring = smem + RING_OFF;
  float4* red = (float4*)(ring + NST * TILE);                       // [NST][NCW][NTMAX][32]: partials of ring slot s
  uint32_t* s_mask = (uint32_t*)(red + NST * NCW * NTMAX * 32);     // [32][MW]
  int* s_pre = (int*)(s_mask + 32 * P.MW);                          // [32][MW] route index of the first token of word w
  uint16_t* s_tok = (uint16_t*)(s_pre + 32 * P.MW);                 // [8M]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = P.M, MW = P.MW, G = gridDim.x;
#ifdef MOE_PROF
  const long long T0 = gtime(), C0 = clock64();
#endif

  // ---- prologue: routing tables (every CTA builds the same ones) ----
  if (tid == 0) {
    for (int s = 0; s < NST; s++) { mbar_init(full + s, 1); mbar_init(empty + s, 1); mbar_init(done + s, NCW); }
    mbar_init(go, NCW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 32 * MW; i += NTH) s_mask[i] = 0;
  __syncthreads();
  for (int t = tid; t < M; t += NTH) {
    const int4 a = __ldg((const int4*)(P.ids + t * 8)), b = __ldg((const int4*)(P.ids + t * 8) + 1);
    const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int s = 0; s < 8; s++) {
      const unsigned e = (unsigned)(v[s] - P.lo);
      if (e < 32u) atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
    }
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < MW; w++) c += __popc(s_mask[lane * MW + w]);
    const bool dexp = c > 0 && c <= P.TH;      // experts with more tokens go to the wgmma (G) kernel
    const int ps = dexp ? (c + TPP - 1) / TPP : 0;
    int off = c, n1 = ps * 512, n2 = ps * 256;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, off, d), a1 = __shfl_up_sync(0xffffffffu, n1, d), a2 = __shfl_up_sync(0xffffffffu, n2, d);
      if (lane >= d) { off += o; n1 += a1; n2 += a2; }
    }
    s_cnt[lane] = c; s_off[lane] = off - c; s_pass[lane] = ps;
    const unsigned bal = __ballot_sync(0xffffffffu, dexp);
    const int k = __popc(bal & ((1u << lane) - 1));
    if (dexp) { s_eid[k] = lane; s_c1[k] = n1 - ps * 512; s_c2[k] = n2 - ps * 256; }
    const int N1 = __shfl_sync(0xffffffffu, n1, 31), N2 = __shfl_sync(0xffffffffu, n2, 31), NR = __shfl_sync(0xffffffffu, off, 31);
    if (lane == 0) {
      const int nt = __popc(bal);
      s_c1[nt] = N1; s_c2[nt] = N2; s_eid[nt] = 0;
      s_misc[0] = nt;
      s_misc[1] = (int)(((long long)N1 * blockIdx.x) / G); s_misc[2] = (int)(((long long)N1 * (blockIdx.x + 1)) / G);
      s_misc[3] = (int)(((long long)N2 * blockIdx.x) / G); s_misc[4] = (int)(((long long)N2 * (blockIdx.x + 1)) / G);
      s_misc[5] = NR; s_misc[6] = 0;
    }
  }
  __syncthreads();
  for (int i = tid; i < 32 * MW; i += NTH) {
    const int e = i / MW, w = i - e * MW;
    uint32_t bits = s_mask[i];
    if (!bits) continue;
    int base = s_off[e];
    for (int u = 0; u < w; u++) base += __popc(s_mask[e * MW + u]);
    s_pre[i] = base;
    while (bits) { const int b = __ffs(bits) - 1; s_tok[base++] = (uint16_t)(32 * w + b); bits &= bits - 1; }
  }
  __syncthreads();

  const int b1 = s_misc[1], e1 = s_misc[2], b2 = s_misc[3], e2 = s_misc[4];
#ifdef MOE_PROF
  if (tid == 0) { DBG(0, T0); DBG(1, gtime()); DBG(15, (e1 - b1) + (e2 - b2)); DBG(16, e1 - b1); }
#endif

  if (warp == NCW) {
    // ---- producer ----
    if (lane == 0) {
      if (b1 < e1 || b2 < e2) mbar_wait(go, 0);   // let the consumers' first activation loads go out ahead of the weight burst
      int j = 0, s = 0; uint32_t par = 0;
      for (int ph = 0; ph < 2; ph++) {
        const int b = ph ? b2 : b1, en = ph ? e2 : e1;
        if (b >= en) continue;
        Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
        const uint8_t* wb = ph ? P.w2p : P.w13p;
        for (int i = b; i < en; i++, j++) {
          const int e = s_eid[c.k];
          mbar_wait(empty + s, par ^ 1);
          mbar_expect(full + s, TILE);
          bulk_g2s(ring + s * TILE, wb + ((size_t)(P.lo + e) * c.R + c.r) * TILE, TILE, full + s);
          if (++s == NST) { s = 0; par ^= 1; }
          cur_next(c, s_eid, s_pass);
        }
      }
    }
  } else if (warp < NCW) {
    // ---- consumers ----
    const int w = warp, g = lane >> 2, t = lane & 3;
    uint32_t B[NTMAX][8][4][2];
    int curE = -1, curP = -1, curPh = -1, ntc = 1;
    int j = 0, s = 0; uint32_t par = 0;
#ifdef MOE_PROF
    long long wfull = 0, wcomp = 0, wrem = 0, wsw = 0;
#endif
    for (int ph = 0; ph < 2; ph++) {
      const int b = ph ? b2 : b1, en = ph ? e2 : e1;
      if (b >= en) continue;
      Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
      for (int i = b; i < en; i++, j++) {
        const int e = s_eid[c.k], p = c.p;
        if (e != curE || p != curP || ph != curPh) {
          PCLK(cs0);
          const int Te = s_cnt[e];
          if (ph == 1) {
            const int target = 512 * s_pass[e];
            if (lane == 0) { while (ld_acq(P.cnt + e) < target) __nanosleep(64); }
            __syncwarp();
          }
          const int tp = min(TPP, Te - p * TPP);
          ntc = (tp + 7) >> 3;
#pragma unroll
          for (int n = 0; n < NTMAX; n++) {
            const int jl = n * 8 + g;
            const bool valid = jl < tp;
            const int route = s_off[e] + p * TPP + jl;
            const __nv_bfloat16* row = ph == 0 ? P.x + (size_t)(valid ? s_tok[route] : 0) * HD : P.inter + (size_t)route * HD;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
              {   // x rows (phase 0) or inter rows of D experts (phase 1), natural k order
                uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
                if (valid) {
                  const uint4* pp = (const uint4*)(row + 512 * w + 64 * kk + 16 * t);
                  if (ph == 0) { v0 = __ldg(pp); v1 = __ldg(pp + 1); } else { v0 = __ldcg(pp); v1 = __ldcg(pp + 1); }
                }
                B[n][kk][0][0] = v0.x; B[n][kk][0][1] = v0.y;
                B[n][kk][1][0] = v0.z; B[n][kk][1][1] = v0.w;
                B[n][kk][2][0] = v1.x; B[n][kk][2][1] = v1.y;
                B[n][kk][3][0] = v1.z; B[n][kk][3][1] = v1.w;
              }
            }
          }
          curE = e; curP = p; curPh = ph;
          if (j == 0) {   // wait for the first activations, then release the producer
            uint32_t dep = 0;
#pragma unroll
            for (int n = 0; n < NTMAX; n++)
#pragma unroll
              for (int kk = 0; kk < 8; kk++) dep |= B[n][kk][0][0] | B[n][kk][3][1];
            asm volatile("" :: "r"(dep));
            __syncwarp();
            if (lane == 0) mbar_arrive(go);
          }
          PACC(wsw, cs0);
#ifdef MOE_PROF
          if (ph == 1 && i == b && w == 0 && lane == 0) DBG(4, gtime());
#endif
        }
        PCLK(cf0);
        mbar_wait(full + s, par);
        PACC(wfull, cf0);
#ifdef MOE_PROF
        if (j == 0 && w == 0 && lane == 0) DBG(2, gtime());
        PCLK(cc0);
#endif
        float acc[NTMAX][4];
        if (NTMAX == 1 || ntc == 1) tile_compute<1, NTMAX>(ring + s * TILE, w, lane, B, acc, P.m20);
        else tile_compute<NTMAX, NTMAX>(ring + s * TILE, w, lane, B, acc, P.m20);
        PACC(wcomp, cc0);
#pragma unroll
        for (int n = 0; n < NTMAX; n++)
          if (n < ntc) red[((s * NCW + w) * NTMAX + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        __syncwarp();
        if (lane == 0) mbar_arrive(done + s);
        if (++s == NST) { s = 0; par ^= 1; }
        cur_next(c, s_eid, s_pass);
      }
#ifdef MOE_PROF
      if (ph == 0 && w == 0 && lane == 0) DBG(3, gtime());
#endif
    }
#ifdef MOE_PROF
    if (w == 0 && lane == 0) { DBG(5, gtime()); DBG(9, wfull); DBG(10, wcomp); DBG(11, wrem); DBG(12, wsw); }
    if (lane == 0) DBG(18 + w, wcomp);
#endif
  } else {
    // ---- epilogue warp ----
    const int g = lane >> 2, t = lane & 3;
    int j = 0, pendE = -1, pend = 0, es = 0;
    uint32_t epar = 0;
#ifdef MOE_PROF
    long long wrf = 0;
#endif
    for (int ph = 0; ph < 2; ph++) {
      const int b = ph ? b2 : b1, en = ph ? e2 : e1;
      if (b >= en) continue;
      Cur c; cur_init(c, ph ? 256 : 512, b, ph ? s_c2 : s_c1, s_eid, s_pass);
      for (int i = b; i < en; i++, j++) {
        const int e = s_eid[c.k], p = c.p, r = c.r;
        const int Te = s_cnt[e];
        const int tp = min(TPP, Te - p * TPP);
        const int ntc = (tp + 7) >> 3;
        // per-item constants loaded before the wait, so their latency hides behind it
        const float gsc = __ldg((ph == 0 ? P.gs13 : P.gs2) + P.lo + e) * 128.f;
        float nwa = 0.f, nwb = 0.f;
        if (ph == 1) { nwa = __ldg(P.nw1 + 16 * r + g); nwb = __ldg(P.nw1 + 16 * r + g + 8); }
        PCLK(ce0);
        mbar_wait(done + es, epar);
        PACC(wrf, ce0);
        float cv[NTMAX][4];
#pragma unroll
        for (int n = 0; n < NTMAX; n++) {
          cv[n][0] = cv[n][1] = cv[n][2] = cv[n][3] = 0.f;
          if (n < ntc) {
#pragma unroll
            for (int w = 0; w < NCW; w++) {
              const float4 v = red[((es * NCW + w) * NTMAX + n) * 32 + lane];
              cv[n][0] += v.x; cv[n][1] += v.y; cv[n][2] += v.z; cv[n][3] += v.w;
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + es);
        if (++es == NST) { es = 0; epar ^= 1; }
        const int rbase = s_off[e] + p * TPP;
        if (ph == 0) {
          if (e != pendE) {
            if (pend) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(P.cnt + pendE, pend); }
            pendE = e; pend = 0;
          }
#pragma unroll
          for (int n = 0; n < NTMAX; n++) {
            if (n < ntc) {
#pragma unroll
              for (int h = 0; h < 2; h++) {
                const int jl = n * 8 + 2 * t + h;
                if (jl < tp) {
                  const float gt = cv[n][h] * gsc, up = cv[n][2 + h] * gsc;
                  P.inter[(size_t)(rbase + jl) * HD + 8 * r + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
                }
              }
            }
          }
          pend++;
          if (i + 1 == en) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(P.cnt + pendE, pend); pend = 0; pendE = -1; }
        } else {
          const int n0 = 16 * r + g, n1 = n0 + 8;
          const float w0 = nwa * gsc, w1 = nwb * gsc;
#pragma unroll
          for (int n = 0; n < NTMAX; n++) {
            if (n < ntc) {
#pragma unroll
              for (int h = 0; h < 2; h++) {
                const int jl = n * 8 + 2 * t + h;
                const bool valid = jl < tp;
                const float z0 = cv[n][h] * w0, z1 = cv[n][2 + h] * w1;
                if (valid) { float* zr = P.z + (size_t)(rbase + jl) * HD; zr[n0] = z0; zr[n1] = z1; }
                float sq = valid ? z0 * z0 + z1 * z1 : 0.f;
                sq += __shfl_xor_sync(0xffffffffu, sq, 4);
                sq += __shfl_xor_sync(0xffffffffu, sq, 8);
                sq += __shfl_xor_sync(0xffffffffu, sq, 16);
                if (g == 0 && valid) atomicAdd(P.ss + rbase + jl, sq);
              }
            }
          }
        }
        cur_next(c, s_eid, s_pass);
      }
    }
    __threadfence();
#ifdef MOE_PROF
    if (lane == 0) { DBG(14, wrf); DBG(6, gtime()); }
#endif
  }
  // ---- grid barrier, then combine: out[t] = sum_r g_r * z_r * rsqrt(ss_r / H + eps) ----
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    atomicAdd(P.cnt + 32, 1);
    while (ld_acq(P.cnt + 32) < G) __nanosleep(32);
#ifdef MOE_PROF
    DBG(7, gtime());
#endif
  }
  __syncthreads();
  {
    const int grp = tid >> 6, gl = tid & 63;    // 5 groups of 64 threads, 4 columns each = 256 columns per item
    const int nitems = M * 16;
    for (int it = blockIdx.x * 5 + grp; it < nitems; it += G * 5) {
      const int tk = it >> 4, col = (it & 15) * 256 + gl * 4;
      const int4 ia = __ldg((const int4*)(P.ids + tk * 8)), ib = __ldg((const int4*)(P.ids + tk * 8) + 1);
      const float4 fa = __ldg((const float4*)(P.tw + tk * 8)), fb = __ldg((const float4*)(P.tw + tk * 8) + 1);
      const int iv[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
      const float fv[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
      int rt[8];
      float ssv[8];
      float4 zv[8];
      const int wd = tk >> 5;
      const uint32_t lowm = (1u << (tk & 31)) - 1u;
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const unsigned e = (unsigned)(iv[s] - P.lo);
        rt[s] = e < 32u ? s_pre[e * MW + wd] + __popc(s_mask[e * MW + wd] & lowm) : -1;
      }
#pragma unroll
      for (int s = 0; s < 8; s++) {
        ssv[s] = 0.f; zv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (rt[s] >= 0) { ssv[s] = __ldcg(P.ss + rt[s]); zv[s] = __ldcg((const float4*)(P.z + (size_t)rt[s] * HD + col)); }
      }
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int s = 0; s < 8; s++) {
        if (rt[s] >= 0) {
          const float f = fv[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
          a.x += f * zv[s].x; a.y += f * zv[s].y; a.z += f * zv[s].z; a.w += f * zv[s].w;
        }
      }
      __nv_bfloat162 o0 = __floats2bfloat162_rn(a.x, a.y), o1 = __floats2bfloat162_rn(a.z, a.w);
      uint2 pk; pk.x = *(uint32_t*)&o0; pk.y = *(uint32_t*)&o1;
      *(uint2*)(P.out + (size_t)tk * HD + col) = pk;
    }
  }
  __syncthreads();
#ifdef MOE_PROF
  if (tid == 0) { DBG(8, gtime()); DBG(17, clock64() - C0); }
#endif
  if (tid == 0) { __threadfence(); const int old = atomicAdd(P.cnt + 33, 1); s_misc[6] = (old == G - 1); }
  __syncthreads();
  if (s_misc[6]) {
    if (tid < 34) P.cnt[tid] = 0;
    for (int r = tid; r < s_misc[5]; r += NTH) P.ss[r] = 0.f;
  }
}

""" + G_SRC + GD_SRC + D2_SRC + r"""
static int g_nsm = 0;
static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
static void get_enc() {
  if (g_enc) return;
  cudaDriverEntryPointQueryResult q;
  void* fn = nullptr;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
  TORCH_CHECK(fn && q == cudaDriverEntryPointSuccess, "moe: no cuTensorMapEncodeTiled");
  g_enc = (PFN_cuTensorMapEncodeTiled_v12000)fn;
}
static void mk_w(CUtensorMap* tm, void* base, uint64_t tiles, uint32_t boxx) {
  cuuint64_t dims[2] = {4608, tiles}; cuuint64_t strides[1] = {36864}; cuuint32_t box[2] = {boxx, 16}; cuuint32_t es[2] = {1, 1};
  CUresult r = g_enc(tm, CU_TENSOR_MAP_DATA_TYPE_INT64, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "moe: weight tensor map failed ", (int)r);
}
static void mk_b(CUtensorMap* tm, void* base, uint64_t rows, uint32_t nb) {
  cuuint64_t dims[3] = {8, rows, 512}; cuuint64_t strides[2] = {8192, 16}; cuuint32_t box[3] = {8, nb, 32}; cuuint32_t es[3] = {1, 1, 1};
  CUresult r = g_enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "moe: activation tensor map failed ", (int)r);
}
void moe_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13,
             torch::Tensor gs2, torch::Tensor nw1, torch::Tensor inter, torch::Tensor z, torch::Tensor ss, torch::Tensor cnt,
             torch::Tensor out, int64_t lo, int64_t ntmax, torch::Tensor dbg, int64_t th, torch::Tensor xg, torch::Tensor cntg,
             torch::Tensor rt, torch::Tensor zl, torch::Tensor ssl) {
  Prm p;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.w13p = w13p.data_ptr<uint8_t>(); p.w2p = w2p.data_ptr<uint8_t>(); p.gs13 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>();
  p.nw1 = nw1.data_ptr<float>(); p.inter = (__nv_bfloat16*)inter.data_ptr(); p.z = z.data_ptr<float>(); p.ss = ss.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = dbg.numel() > 2 ? (long long*)dbg.data_ptr() : nullptr;
  p.zl = (unsigned long long*)zl.data_ptr(); p.ssl = (unsigned long long*)ssl.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.MW = (p.M + 31) / 32; p.m20 = 1u << 20; p.TH = (int)th;
  if (!g_nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev); }
  auto st = at::cuda::getCurrentCUDAStream();
  if (th < 1000000 && (dbg.numel() == 0 || dbg.numel() == OPC_TSD)) {   // one launch, per-CTA roles: G (experts with more than th tokens) and D
    get_enc();
    GDPrm q;
    q.d = p; q.d.dbg = dbg.numel() == OPC_TSD ? (long long*)dbg.data_ptr() : nullptr;
    q.g.x = p.x; q.g.ids = p.ids; q.g.gs13 = p.gs13; q.g.gs2 = p.gs2; q.g.nw1 = p.nw1;
    q.g.xg = (__nv_bfloat16*)xg.data_ptr(); q.g.gin = (__nv_bfloat16*)xg.data_ptr() + (size_t)(xg.size(0) / 2) * HD; q.g.z = p.z; q.g.ss = p.ss;
    q.g.cnt = cntg.data_ptr<int>(); q.g.M = p.M; q.g.lo = p.lo; q.g.MW = p.MW; q.g.TH = p.TH; q.g.dbg = nullptr;
    q.rt = rt.data_ptr<int>(); q.cnt = cntg.data_ptr<int>();
    const size_t scr_end = (size_t)GD_TOK + (((size_t)16 * p.M + 15) / 16) * 16 + (size_t)256 * p.MW;   // routing scratch behind s_tok (fast prologue)
    q.fast = scr_end <= 232448 ? 1 : 0;
    GMaps maps;
    const uint64_t E = w13p.size(0);
    mk_w(&maps.w13c, w13p.data_ptr(), E * 512, 256); mk_w(&maps.w13s, w13p.data_ptr(), E * 512, 64);
    mk_w(&maps.w2c, w2p.data_ptr(), E * 256, 256); mk_w(&maps.w2s, w2p.data_ptr(), E * 256, 64);
    const size_t dsm = GD_TOK + ((16 * p.M + 15) / 16) * 16;
    size_t gdsm = dsm > (size_t)(G_SSQ + 256) ? dsm : (size_t)(G_SSQ + 256);
    if (q.fast && scr_end > gdsm) gdsm = scr_end;
    TORCH_CHECK(gdsm <= 232448 && 2 * 32 * p.MW * 4 <= G_NWS * G_WST, "moe: M too large for smem (GD)");
    cudaFuncSetAttribute(gd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    gd_kernel<<<g_nsm, GD_NTH, gdsm, st>>>(q, maps);
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "moe gd launch failed: ", cudaGetErrorString(err));
    return;
  }
  if (th >= 1000000 && dbg.numel() == 0) {   // M < 64: the D2 kernel
    TORCH_CHECK(p.M < 64, "moe: D2 path needs M < 64");
    if (p.M > 8) {   // dynamic w2 tail possible (decided per call from the routing); M <= 8: the static kernel
      cudaFuncSetAttribute(d2_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, D2_SMEM_N(D2_NST_M1));
      d2_kernel<1><<<g_nsm, D2_NTH, D2_SMEM_N(D2_NST_M1), st>>>(p);
    } else if (p.M >= 4) {   // 4 <= M <= 8: the w2 B section goes out dynamically
      cudaFuncSetAttribute(d2_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, D2_SMEM_N(D2_NST_M2));
      d2_kernel<2><<<g_nsm, D2_NTH, D2_SMEM_N(D2_NST_M2), st>>>(p);
    } else {                 // M <= 3: the static kernel (too few w2 B tiles per CTA to balance)
      cudaFuncSetAttribute(d2_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, D2_SMEM_N(D2_NST_M0));
      d2_kernel<0><<<g_nsm, D2_NTH, D2_SMEM_N(D2_NST_M0), st>>>(p);
    }
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "moe d2 launch failed: ", cudaGetErrorString(err));
    return;
  }
  if (th < 1000000 && dbg.numel() != 2) {   // debug paths: the separate wgmma kernel for experts with more than th tokens
    get_enc();
    GPrm gp;
    gp.x = p.x; gp.ids = p.ids; gp.gs13 = p.gs13; gp.gs2 = p.gs2; gp.nw1 = p.nw1;
    gp.xg = (__nv_bfloat16*)xg.data_ptr(); gp.gin = (__nv_bfloat16*)xg.data_ptr() + (size_t)(xg.size(0) / 2) * HD; gp.z = p.z; gp.ss = p.ss; gp.cnt = cntg.data_ptr<int>();
    gp.M = p.M; gp.lo = p.lo; gp.MW = p.MW; gp.TH = p.TH; gp.dbg = dbg.numel() > 2 ? (long long*)dbg.data_ptr() : nullptr;
    GMaps maps;
    const uint64_t E = w13p.size(0);
    mk_w(&maps.w13c, w13p.data_ptr(), E * 512, 256); mk_w(&maps.w13s, w13p.data_ptr(), E * 512, 64);
    mk_w(&maps.w2c, w2p.data_ptr(), E * 256, 256); mk_w(&maps.w2s, w2p.data_ptr(), E * 256, 64);
    const size_t gsm = G_SSQ + 256;
    TORCH_CHECK(32 * p.MW * 4 + ((16 * p.M + 15) / 16) * 16 <= G_NWS * G_WST && gsm <= 232448, "moe: M too large for smem (G)");
    cudaFuncSetAttribute(g_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    g_kernel<<<g_nsm, G_NTH, gsm, st>>>(gp, maps);
  }
  const size_t smem = RING_OFF + (size_t)NST * TILE + NST * NCW * 32 * 16 + 2 * 32 * p.MW * 4 + ((16 * p.M + 15) / 16) * 16;
  TORCH_CHECK(smem <= 232448, "moe: M too large for smem");
  if (dbg.numel() == 1) return;   // debug: G kernel only
  cudaFuncSetAttribute(moe_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
  moe_kernel<1><<<g_nsm, NTH, smem, st>>>(p);
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "moe launch failed: ", cudaGetErrorString(err));
}
"""

_m1_CPP_SRC = ("void moe_fwd(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13,"
           " torch::Tensor gs2, torch::Tensor nw1, torch::Tensor inter, torch::Tensor z, torch::Tensor ss, torch::Tensor cnt,"
           " torch::Tensor out, int64_t lo, int64_t ntmax, torch::Tensor dbg, int64_t th, torch::Tensor xg, torch::Tensor cntg,"
           " torch::Tensor rt, torch::Tensor zl, torch::Tensor ssl);")

_M1_TILEB = 35840
_M1_SC6_FN = r"""
// SC6: this lane's 16 block scales (kk-major, rows g / g+8) as 12 bytes: planes X, Y, Z (4 B per lane each): byte = (v << 2) | 2-bit piece of v12..v15
template <int NT, int NTMAX>
__device__ __forceinline__ void tile_compute6(const uint8_t* st, int w, int lane, const uint32_t (&B)[NTMAX][8][4][2], float (&acc)[NTMAX][4], uint32_t m20) {
  const uint4* cw = (const uint4*)(st + w * 4096) + lane;
  const uint32_t* scp = (const uint32_t*)(st + CODEB + w * 384) + lane;
  const uint32_t X = scp[0], Y = scp[32], Z = scp[64];
  const uint32_t T = (X & 0x03030303u) | ((Y & 0x03030303u) << 2) | ((Z & 0x03030303u) << 4);
  const uint32_t X6 = X & 0xFCFCFCFCu, Y6 = Y & 0xFCFCFCFCu, Z6 = Z & 0xFCFCFCFCu;
  float cc[NT][2][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int h = 0; h < 2; h++) cc[n][h][0] = cc[n][h][1] = cc[n][h][2] = cc[n][h][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 8; kk++) {
    const uint4 q = cw[kk * 32];
    uint32_t pr;
    {
      const uint32_t sw = (kk < 2) ? X6 : (kk < 4) ? Y6 : (kk < 6) ? Z6 : T;
      pr = __byte_perm(sw, 0, (kk & 1) ? 0x4342 : 0x4140) * (kk < 6 ? 4u : 16u) + 0x7B807B80u;
    }
    uint32_t sg, sg8;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; mov.b32 %0, {lo, lo}; mov.b32 %1, {hi, hi}; }" : "=r"(sg), "=r"(sg8) : "r"(pr));
    const uint32_t qa[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const uint32_t x = qa[jj];
      const uint32_t r0 = x & 0x81C081C0u;
      const uint32_t r1 = (x << 4) & 0x81C081C0u;
      const uint32_t r2 = __funnelshift_r(x, x, 6) & 0x81C081C0u;
      const uint32_t r3 = (__funnelshift_r(x, x, 2) & 0x81808180u) | ((x << 6) & 0x00400040u);
      const uint32_t a0 = bmul(r0, sg), a1 = bmul(r1, sg8), a2 = bmul(r2, sg), a3 = bmul(r3, sg8);
#pragma unroll
      for (int n = 0; n < NT; n++) mma16816(cc[n][jj & 1], a0, a1, a2, a3, B[n][kk][jj][0], B[n][kk][jj][1]);
    }
  }
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[n][i] = cc[n][0][i] + cc[n][1][i];
}
"""


def _m1_sc6_patch(src):
    a = src.index("#define D2_NST 4")
    b = src.index("static PFN_cuTensorMapEncodeTiled_v12000 g_enc")
    r = src[a:b]
    pairs = [("mbar_expect(full + s, TILE);", "mbar_expect(full + s, TILEB);"),
             ("mbar_expect(full, TILE);", "mbar_expect(full, TILEB);"),
             ("mbar_expect(full + q, TILE);", "mbar_expect(full + q, TILEB);"),
             ("* TILE, TILE, full + s);", "* TILEB, TILEB, full + s);"),
             ("(i0 & 511)) * TILE;", "(i0 & 511)) * TILEB;"),
             ("bulk_w(ring, wb, TILE, full);", "bulk_w(ring, wb, TILEB, full);"),
             ("wb + (size_t)q * TILE, TILE, full + q);", "wb + (size_t)q * TILEB, TILEB, full + q);"),
             ("tile_compute<1, 1>(", "tile_compute6<1, 1>(")]
    for o, n in pairs:
        assert r.count(o) >= 1, o
        r = r.replace(o, n)
    return src[:a] + "#define TILEB %d" % _M1_TILEB + "\n" + _M1_SC6_FN + r + src[b:]


_m1_CUDA_SRC6 = _m1_sc6_patch(_m1_CUDA_SRC)
_EXT = None
_EXT6 = None
_NODBG = None
_PROF = False
_TAG = "F"        # extension name suffix of generated variants
_TS = False        # -DMOE_TS: start-phase stamps
_DEFS = []         # extra -D flags of generated variants


def _m1__ext(sc6=False):
    global _EXT, _EXT6
    if sc6:
        if _EXT6 is None:
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + _DEFS
            _EXT6 = load_inline(name="okc_moe_opC_M1" + _TAG + "sc6", cpp_sources=_m1_CPP_SRC, cuda_sources=_m1_CUDA_SRC6,
                                functions=["moe_fwd"], extra_cuda_cflags=flags, verbose=False)
        return _EXT6
    if _EXT is None:
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + (["-DMOE_PROF"] if _PROF else []) + (["-DMOE_TS"] if _TS else []) + _DEFS
        _EXT = load_inline(name="okc_moe_opC_M1" + _TAG + ("_prof" if _PROF else ""), cpp_sources=_m1_CPP_SRC, cuda_sources=_m1_CUDA_SRC,
                           functions=["moe_fwd"], extra_cuda_cflags=flags, verbose=False)
    return _EXT


_m1__ext(True)   # the 6-bit-scale build (fallback: the 8-bit build, compiled only if prepare() finds scales outside 0x40..0x7E)

# Code bit placement: (sign, e1, e0, m) of each of a lane's 8 codes -> bit positions of the 32-bit word.
_m1__POS = {("A", 0): (15, 8, 7, 6), ("A", 1): (31, 24, 23, 22), ("B", 0): (11, 4, 3, 2), ("B", 1): (27, 20, 19, 18),
        ("A", 2): (21, 14, 13, 12), ("A", 3): (5, 30, 29, 28), ("B", 2): (17, 10, 9, 0), ("B", 3): (1, 26, 25, 16)}


def _canon(codes, sf):
    """Lossless canonical form for the decode. Every E4M3 block scale becomes an 8-bit encoding of the same value with a
    5-bit exponent (bias 9) and the 3-bit mantissa, so normal and subnormal scales both decode exactly by bit placement
    (normal: byte + 16; subnormal m * 2^-9: normalised); a negative scale moves its sign into the block's 16 codes; a zero
    scale zeroes them (the block's values are 0 either way). NaN scales are rejected."""
    R = codes.shape[0]
    s = sf.view(torch.uint8).to(torch.int32)
    neg, mag = ((s >> 7) & 1).bool(), s & 0x7F
    assert int((mag == 0x7F).sum()) == 0, "NaN block scale"
    zero = mag == 0
    sub = (mag < 8) & ~zero
    lut = torch.tensor([0, 0, 8, 12, 16, 18, 20, 22], dtype=torch.int32, device=s.device)
    nb = torch.where(sub, lut[mag & 7], mag + 16)
    nb = torch.where(zero, torch.zeros_like(nb), nb).to(torch.uint8)
    cb = codes.view(R, 256, 8)
    cb = torch.where(neg[..., None], cb ^ 0x88, cb)
    cb = torch.where(zero[..., None], torch.zeros_like(cb), cb)
    return cb.reshape(R, 2048), nb


def _sc6_planes(sc):
    """sc uint8 [ntile, 4096] (m1 canonical scales: [w][g][t][kk][2] = [w][lane][16]) -> uint8 [ntile, 3072]: per (tile, w) planes X, Y, Z of 32 lanes x 4 bytes."""
    n = sc.shape[0]
    v = (sc.view(n, 8, 32, 16).to(torch.int32) - 0x50)
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    p = v[..., 12:16]
    X = (v[..., 0:4] << 2) | (p & 3)
    Y = (v[..., 4:8] << 2) | ((p >> 2) & 3)
    Z = (v[..., 8:12] << 2) | ((p >> 4) & 3)
    return torch.stack((X, Y, Z), 2).to(torch.uint8).contiguous().view(n, 3072)


def _pack(codes, sf, gate_up, sc6=False):
    """codes uint8 [R, 2048] (2 E2M1 per byte, low nibble first), sf e4m3 [R, 256] -> uint8 [R/16, 36864] tiles (sc6: [R/16, 35840])."""
    R = codes.shape[0]
    codes, s = _canon(codes, sf)
    n = torch.stack((codes & 0xF, codes >> 4), -1).view(R, 4096).to(torch.int64)
    if gate_up:
        A, Bm = n[:R // 2], n[R // 2:]
        sA, sB = s[:R // 2], s[R // 2:]
    else:
        v = n.view(R // 16, 16, 4096)
        A, Bm = v[:, :8].reshape(-1, 4096), v[:, 8:].reshape(-1, 4096)
        vs = s.view(R // 16, 16, 256)
        sA, sB = vs[:, :8].reshape(-1, 256), vs[:, 8:].reshape(-1, 256)
    A = A.reshape(-1, 8, 8, 8, 4, 4, 4)    # tile, g, w, kk, t, jj, q
    Bm = Bm.reshape(-1, 8, 8, 8, 4, 4, 4)
    word = torch.zeros(A.shape[:-1], dtype=torch.int64, device=codes.device)
    for (m, q), pos in _m1__POS.items():
        c = (A if m == "A" else Bm)[..., q]
        for b, ps in zip((3, 2, 1, 0), pos):
            word |= ((c >> b) & 1) << ps
    word = word.permute(0, 2, 3, 1, 4, 5).contiguous()           # tile, w, kk, g, t, jj
    w32 = word.view(torch.int32)[..., ::2].contiguous()           # low 32 bits (little endian)
    cb = w32.view(torch.uint8).view(-1, 32768)
    sc = torch.stack((sA.reshape(-1, 8, 8, 8, 4), sB.reshape(-1, 8, 8, 8, 4)), -1)   # tile, g, w, kk, t, 2
    sc = sc.permute(0, 2, 1, 4, 3, 5).contiguous().view(-1, 4096)                     # tile, w, g, t, kk, 2
    if sc6:
        sc = _sc6_planes(sc)
    return torch.cat((cb, sc), 1)


def _m1_prepare(weights):
    dev = weights["w13"].device
    E = weights["w13"].shape[0]
    sf13, sf2 = weights["w13_sf"].view(torch.uint8), weights["w2_sf"].view(torch.uint8)
    sc6 = bool(((sf13 >= 0x40) & (sf13 <= 0x7E)).all()) and bool(((sf2 >= 0x40) & (sf2 <= 0x7E)).all())   # every scale a positive normal e4m3 with exponent 8..15
    TB = 35840 if sc6 else 36864
    w13p = torch.empty((E, 512, TB), dtype=torch.uint8, device=dev)
    w2p = torch.empty((E, 256, TB), dtype=torch.uint8, device=dev)
    for e in range(E):
        w13p[e] = _pack(weights["w13"][e], weights["w13_sf"][e], True, sc6)
        w2p[e] = _pack(weights["w2"][e], weights["w2_sf"][e], False, sc6)
    torch.cuda.synchronize()
    return {"sc6": sc6, "w13p": w13p, "w2p": w2p, "gs13": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
            "nw1": (1.0 + weights["post_norm_w"].float()).contiguous(), "cnt": torch.zeros(512, dtype=torch.int32, device=dev),
            "cntg": torch.zeros(128, dtype=torch.int32, device=dev), "bufs": {}, "nodbg": torch.empty(0, dtype=torch.int64, device=dev)}


def _m1_kernel_fn(data, state):
    x = data["hidden_states"].contiguous()
    cfg = data["config"]
    M = x.shape[0]
    bufs = state["bufs"].get(M)
    if bufs is None:
        R = 8 * M
        bufs = (torch.empty((R, 4096), dtype=torch.bfloat16, device=x.device), torch.empty((R, 4096), dtype=torch.float32, device=x.device),
                torch.zeros((R,), dtype=torch.float32, device=x.device), torch.empty((2 * (R + 256), 4096), dtype=torch.bfloat16, device=x.device),
                torch.empty((R,), dtype=torch.int32, device=x.device),
                torch.zeros((R if M < 64 else 1, 4096), dtype=torch.int64, device=x.device),    # tagged z (D2)
                torch.zeros((R if M < 64 else 1, 256), dtype=torch.int64, device=x.device))     # tagged per-tile sums of squares
        state["bufs"][M] = bufs
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    _m1__ext(state["sc6"]).moe_fwd(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), state["w13p"], state["w2p"], state["gs13"],
                   state["gs2"], state["nw1"], bufs[0], bufs[1], bufs[2], state["cnt"], out, int(cfg["local_start"]),
                   1 if (M <= state.get("nt1max", 128) or M >= state.get("gmin", 64)) else 2, state.get("dbg", state["nodbg"]),
                   state.get("gth", 8) if M >= state.get("gmin", 64) else (1 << 30), bufs[3], state["cntg"], bufs[4], bufs[5], bufs[6])
    return out


def moe_forward(x, topk_ids, topk_weights, state, local_start=0):
    """Reusable entry point: x bf16 [M, 4096], topk_ids int32 [M, 8] (global ids), topk_weights fp32 [M, 8] ->
    bf16 [M, 4096] = sum over local routes of w * post_norm(expert(x)). state = prepare(weights) of this file."""
    cfg = {"local_start": local_start}
    return _m1_kernel_fn({"hidden_states": x, "topk_ids": topk_ids, "topk_weights": topk_weights, "config": cfg}, state)


# =================== part 2: keell0renz (bs > 56) ===================
# ps1: st1f4 + a dedicated bs8 build with the ring-issuer warp (wsi, E418; multi-seed farm +1.2-1.7% at bs8, E447). Other sizes = st1f4.
# mf_a: ms_b1_snap1 + MFIN (per-expert completion counters, no grid barrier) + B4L (single-read final) in the WGS MAIN build (moe-fin, make_moefin.py, E300+).
# st1f4: st1 with OKC_WGSFCI 4.
# st1: ybf.py + OKC_WGSFCI 5 + weight-ring pacing at M <= 64 (E372).
# ybf: cepi_u80.py + WGS ybuf in bf16 (epilogue store + final-pass reads; make_ybf.py).
# cepi_u80: mf_all3_noab + per-unit stream-K cost U = 80 (A) / 70 (B), zhebrak SK_CEPI (make_cepi.py).
# mf_all3_noab: mf_all3_snap1 with the in-prepare A/B off (no twin builds, no second WGS weight copy w_ns); timed kernels unchanged (theory sprint FRAMEWORK.md MoE bet 1, 2026-10-30)
# sc6_a: ms_b1_snap1 + lossless 6-bit block scales in the WGS stages (bs >= 17) (moe-scale E260+; make_sc6.py).
# draw 2
# ms_b1: aly.py + data-flag A->B hand-off in the bs 9..16 build only (moe-small E170+; make_ms_b1.py).
# ms_base: aly.py with the helper0 CUDA twin derived from CUDA_SRC at import (moe-small E170+, small-T MoE edge work).
# + alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py (Apache-2.0, commit 6cae49a), unchanged; header below is theirs.
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel.

Algorithm
---------
For each token, up to ``TOP_K`` of the 256 experts are active, and this rank
owns ``LOCAL_EXPERTS`` of them. The work is a gated MLP per expert:

1.  Routing (``route`` in the CUDA source): every CTA redundantly builds the
    same per-expert token lists from ``topk_ids`` -- counts, offsets, and a
    sorted ``(token, slot)`` entry list -- plus a job list. An expert with
    more than ``SKINNY_MAX_TOKENS`` tokens becomes one or more *fat* jobs
    (chunks of ``FAT_MAX_TOKENS`` tokens); the rest become *skinny* jobs.
    Fat jobs are listed first, largest first.
2.  Phase A (gate + up, ``GEMM1 + SwiGLU``): each job's tokens are
    multiplied by the expert's packed NVFP4 gate/up weights. A *skinny* unit
    is 16 rows x full K with warps splitting K and ``mma.sync``; a *fat*
    unit is 256 rows x full K streamed through shared memory in K-stages.
    The SwiGLU output lands in ``inter`` (bf16).
3.  Phase B (down, ``GEMM2``): the same jobs run again with the expert's
    down weights, reading ``inter``. The epilogue multiplies by
    ``1 + post_norm_w`` (the post-expert RMSNorm weight, kept bf16 as given)
    and writes fp32 rows to ``ybuf`` plus each route's sum of squares to
    ``ss`` (double-buffered per launch generation).
4.  Final pass: ``out[t] = sum_s topk_w[t, s] * rsqrt(ss[pos] / HIDDEN + eps)
    * ybuf[pos]``. A grid barrier between the phases and the final pass
    makes every CTA's phase-B writes visible to every CTA.

Scheduling: one persistent grid (one CTA per SM) runs both phases. Fat
units go first (round-robin over CTAs); skinny units are split by cost so
every CTA carries the same total cost, with a small run-time pool of tail
units claimed atomically (stream-K). With no fat jobs, phase A's last ring
refills already prefetch this CTA's first phase-B units (cross-phase
prefill).

Which kernel runs depends on the batch: ``kernel_fn`` picks one of four
compile-time variants of the same source (``MAIN`` / ``TINY`` / ``TINY2`` /
``MID``), selected by token count; the large-batch variant additionally
switches to an RS-wgmma implementation (``OKC_WGS``) for the main band.
Weights are only repacked (bit/byte permutations) in ``prepare`` -- never
requantized -- into the four layouts the kernel reads: packed
mma.sync order, fat order, unit-contiguous order, and natural-k / WGS
order.

Constraints the code preserves (OKC rules)
------------------------------------------
* One Python file; native CUDA only, via ``torch.utils.cpp_extension.
  load_inline``.
* CUDA-graph capturable: no host synchronisation in the timed path.
  ``kernel_fn`` allocates a fresh ``out`` every call, reads no tensor
  back to host, and launches only ``okc_run``. Host syncs exist only in
  ``prepare`` (one-time setup), outside the timed path.
* Fresh inputs each call, no caching across calls: the only
  module-level cache is ``_EXTS``, which maps a compile-time define
  tuple to its compiled extension module. It caches compiled code,
  never activations, weights, or outputs.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config


# ---------------------------------------------------------------- model shape
# These are the task's model dimensions, not tunables. The CUDA source has
# its own copies (HD / ID) because it is compiled standalone; keep them in
# sync by hand -- there is no mechanism to share a constant across the
# Python/CUDA boundary in a load_inline submission.
HIDDEN = 4096            # d_hidden and d_expert (the MoE is square)
TOP_K = 8                # routes per token
N_EXPERTS_TOTAL = 256    # experts across all ranks
LOCAL_START = 0          # first expert owned by this rank
LOCAL_EXPERTS = 32       # experts owned by this rank (ep8 sharding)
SHARDING = "ep8"

# ------------------------------------------------------- per-call chunking
# kernel_fn runs the kernel in slices of at most this many tokens: the
# kernel's scratch (inter / ybuf / ss) is sized for this bound.
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K          # max (token, route) entries per chunk
JMAX = 32 + EMAX // 64 + 8           # max jobs per chunk (upper bound)

# ------------------------------------------------------------- WGS scratch
# Stream-K fixup area: mirror of the CUDA-side WGS_FIXF / WGS_XROWS.
WGS_SLOTS = 160                      # fixup slots per phase (>= grid + 1)
WGS_FIXW = 4096                      # floats per (slot, warpgroup) fixup
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)

# ------------------------------------------- compile-time variant selection
# The four variants are the same CUDA source compiled with different
# -D flags -- i.e. different tile / scheduling choices, not different code.
# Flag tuples are part of the submission's tuned behaviour; do not edit
# them without re-gating on GPU. kernel_fn picks by token count M.
MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
# M <= TINY_MAX_M: skinny-only build; a job never has more than M tokens,
# so there are no fat units.
TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M: a second skinny-only build with a shorter
# helper-warp tail.
TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",
                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")
TINY2_MAX_M = 8
# TINY2_MAX_M < M <= MID_MAX_M: tiny-style build with experts of more than
# SKINNY_MAX_TOKENS tokens split into <= SKINNY_MAX_TOKENS-token jobs.
MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",
               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",
               "-DOKC_FINPF=1")
MID_MAX_M = 16
# M 17..63 runs on the WGS MAIN build; M >= 64 is MAIN by default below.
# The skinny ring's slot count when the caller does not pin -DOKC_NS.
MAIN_NS = 3

# The M >= 64 build used when the scale bytes rule out the PRMT decode
# (the WGS kernel needs it): the mma.sync kernel with the same shapes.
MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",
                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")

# ------------------------------------------------------------- feature flags
# Programmatic dependent launch for embedders whose graph runs this kernel
# right after other kernels (the kernel waits on griddepcontrol.wait before
# touching their outputs). Off: one launch per call gains nothing.
PDL = False
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when
# every block-scale byte of the local experts is a positive normal e4m3
# value (0x08..0x7E). prepare() checks the actual weights and keeps the
# LUT build otherwise.
PRMT_SCALES = True
# DQ7: the bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights
# (the kernel gets -DOKC_DQ7=1 via _ext).
DQ7 = True

# SC6 (make_sc6.py): lossless 6-bit block scales (checked on the actual weights in prepare(): every byte in 0x40..0x7F)
SC6_WGS = True      # WGS stages (bs >= 17)
SC6_SKINNY = False   # skinny units (TINY / TINY2 / MID builds)

# Extension-point: "@name" in a defines tuple swaps the compiled source to ALT_SRCS[name].
ALT_SRCS = {}

# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of
# one lane: register R (0..3) is (h, j0) = (0,0) (1,0) (0,2) (1,2): rows
# g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)
# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the
# per-register rotation used by dq4().
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


_kl_CUDA_SRC = r'''
// ---------------------------------------------------------------- roadmap
// Compile-time knobs (the OKC_* values the host actually passes, plus
// defaults for the rest) -> Params / Smem -> small helpers (dequant,
// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:
// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +
// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,
// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.
// v2: dead #if branches pruned for the only builds the host compiles
// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus
// the MAIN fallback; BW with no -D), sm_90a only; dead functions,
// defines and BW switch cases removed. Taken-path code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_MFIN
#define OKC_MFIN 1   // WGS: per-expert completion counters instead of the grid barrier before the final pass
#endif
#ifndef OKC_B4L
#define OKC_B4L 0    // WGS: sum-of-squares partials from the phase-B epilogue, single-read final pass
#endif
#ifndef OKC_MFP
#define OKC_MFP 15
#endif
#ifndef OKC_MFS
#define OKC_MFS 0    // nanosleep ns in the final-pass readiness poll (0: none)
#endif
#ifndef OKC_MFQ
#define OKC_MFQ 47   // 1 doneAs parity, 2 xready parity, 4 no grid barrier, 8 launch parity / zeroing, 32 volatile S.gen loads
#endif
#if !OKC_WGS
#undef OKC_MFIN
#define OKC_MFIN 0
#undef OKC_B4L
#define OKC_B4L 0
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#define OKC_NOLOAD 0

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x1000000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x1000000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0), NTLL = OKC_WGS ? NT + 128 : NTL;  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  int* mfl;                              // MFIN flag region (cE / exit counter / xready / doneAs, two parities)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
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
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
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

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}


// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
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
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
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
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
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
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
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
  CTA_SYNC();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
// returns per-token partial sum of squares (2 values) for this lane's two tokens
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}



// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
#ifndef OKC_SC6S
#define OKC_SC6S 0   // skinny units carry 6-bit scales (3072 B instead of 4096 B)
#endif
#ifndef OKC_SC6W
#define OKC_SC6W 0   // WGS stages carry 6-bit scales (768 B instead of 1024 B per warpgroup piece)
#endif
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6S ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#if OKC_SC6S
// SC6: the scale bytes come as 4 v (v = byte - 0x40, 6 bits): * 4 + 0x6000 per half == (0x40 + v) * 16 + 0x5C00
#undef SCDK
#define SCDK(word, b, k4) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k4) + 0x60006000u)
#endif
#endif
#define SCK ((OKC_SC6S ? 4u : 16u))
// a lane's 16 scale bytes of a skinny unit as 4 words (the layout of the old uint4): SC6 rebuilds them from 3 words
__device__ __forceinline__ uint4 sc_load(const unsigned char* slot, int warp, int lane) {
#if OKC_SC6S
  const unsigned char* b = slot + UNIT_CODES + warp * 128 + lane * 4;
  const uint32_t w0 = *reinterpret_cast<const uint32_t*>(b), w1 = *reinterpret_cast<const uint32_t*>(b + 1024),
                 w2 = *reinterpret_cast<const uint32_t*>(b + 2048);
  uint4 r;
  r.x = w0 & 0xFCFCFCFCu; r.y = w1 & 0xFCFCFCFCu; r.z = w2 & 0xFCFCFCFCu;
  r.w = ((w0 << 2) & 0x0C0C0C0Cu) | ((w1 << 4) & 0x30303030u) | ((w2 << 6) & 0xC0C0C0C0u);
  return r;
#else
  return *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
}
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

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units
// from a run-time atomic pool, the #else variant issues a fixed static
// range. The bodies share most of their epilogue code, but the pool-claim
// logic interleaves with the ring refill in ways a merge would risk
// changing; keep them in sync by hand.
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = SCK + p.zero;  // opaque 16 (4 with SC6S): the scale decode IMAD
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = sc_load(slot, warp, lane);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else  // static skinny_ring: fixed range, no run-time pool
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = SCK + p.zero;  // opaque 16 (4 with SC6S): the scale decode IMAD
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = sc_load(slot, warp, lane);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = SCK + p.zero;  // opaque 16 (4 with SC6S): the scale decode IMAD
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  long long dbgw = 0, dbgw1 = 0;   // OKC_DEBUG: phase-B doneA waits of warp 0 / lane 0 (clock64)
  int dbgn = 0;
  uint4 x0[2 * NCH];
  int curj = -1;
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB) {
        const long long tw0 = OKC_DEBUG ? clock64() : 0;
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
        if (OKC_DEBUG) { const long long dt = clock64() - tw0; dbgw += dt; if (dbgn == 0) { dbgw1 = dt; if (tid == 0 && p.dbg) p.dbg[blockIdx.x * 8 + 7] = gtimer(); } ++dbgn; }
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    if (OKC_DEBUG && !PB && i < 4 && tid == 0 && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 32 + 24 + i] = gtimer();  // data of A unit i landed
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = sc_load(slot, warp, lane);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
  }
  if (OKC_DEBUG && PB && tid == 0 && p.dbg) {
    unsigned long long* pd = p.dbg + gridDim.x * 8 + blockIdx.x * 32 + 20;
    pd[0] = (unsigned long long)dbgw; pd[1] = (unsigned long long)dbgw1; pd[2] = (unsigned long long)dbgn;
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
          if (OKC_DEBUG && p.dbg) p.dbg[blockIdx.x * 8 + 6] = gtimer();
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#define OKC_WGSNX 3                             // x ring slots
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;  // one warpgroup's weights in a stage (SC6: 8 KB codes + 768 B scales)
constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;  // bytes of a stage in global memory (the smem slot keeps UNIT_BYTES)
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
// phase-A hand-off flags: one set per launch parity under MFIN (the old code zeroed them after the grid barrier)
// (volatile shared load: a plain S.gen load is loop-invariant and would stay live in a register across the stage loops)
__device__ __forceinline__ int mf_gen(const Smem& S) {
#if OKC_MFQ & 32
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
#else
  return S.gen;
#endif
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + ((OKC_MFIN && (OKC_MFQ & 2)) ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + ((OKC_MFIN && (OKC_MFQ & 1)) ? mf_gen(S) * (JMAX * 16) : 0); }
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSFCI 2  // sweep around wf5
#define OKC_WGSGS 4  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit's
// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase
// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the
// order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      // st1 (wp2s): at M <= 64 stage n is issued only once stage n - 2 has landed (no 3-stage burst; E371 / E372)
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, 5000 + gs); }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
#if !OKC_B4FIN
#define OKC_YBF 1   // ybf: WGS ybuf in bf16
#else
#define OKC_YBF 0
#endif
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
#if OKC_YBF
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));
#else
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
#endif
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
#if OKC_MFIN && (OKC_MFP & 1)
  if (pd.kind == 4) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + ((OKC_MFP & 8) ? pd.slot : (int)(mf_gen(S) * 32 + S.jE[j]))), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
#endif
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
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
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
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
#if OKC_MFIN && (OKC_MFP & 2)
  if (PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
  }
#endif
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;  // opaque 16 (4 with SC6W): the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
#if OKC_SC6W
    // SC6: 768 B of scales per piece: plane W (uint32 per thread) | plane H (uint16 per thread); the 4 scale pairs of the stage
    // (bytes of 4 v, see make_sc6.py) are built here once and stay in registers for the 4 load groups
    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
    }
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !OKC_SC6W
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_SC6W
          const uint32_t sgp = sgs[js];
#else
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
#if OKC_MFIN && (OKC_MFP & 1)
  else pd = WgsPend{4, u, (OKC_MFP & 8) ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};  // phase B: the expert counter, same deferral
#endif
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
#define OKC_WGSU 80   // cepi: per-unit cost, phase A (zhebrak SK_CEPI)
#define OKC_WGSUB 70  // cepi: per-unit cost, phase B
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + OKC_WGSU) << 5;  // cepi: 32 units x (16 stages + unit cost)
    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + OKC_WGSUB) << 4;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);  // cepi: the unit cost sits before its stage 0
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = (uint32_t)wgs_unitc(pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;  // cepi
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTLL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else if (tid < NT + 64) wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
  if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
#if OKC_MFIN && (OKC_MFQ & 8)
    // launch parity: the exit counter wraps at 2 G and every CTA bumps it once at its start, so it reads G * n (mod 2 G) plus
    // the CTAs of this launch that got here first (< G): >= G exactly in odd launches
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
#else
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
#endif
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
#if OKC_MFIN && OKC_WGS && (OKC_MFQ & 8)
  {  // the other parity's counters and hand-off flags belong to the next launch (the previous launch is over): zero them
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
  }
#else
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
#if !(OKC_MFIN && OKC_WGS && (OKC_MFQ & 4))
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
#if OKC_MFIN && (OKC_MFP & 4)
      if (tid < 8) {  // the token's local experts are complete when all their jobs' units were counted by all 4 warpgroups
        if (S.pos[tk * 8 + tid] >= 0) {
          const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
          for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) { if (OKC_MFS) __nanosleep(OKC_MFS); }
        }
      }
      CTA_SYNC();
      if (tk == blockIdx.x) DBG(4);
#endif
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
#if OKC_YBF
          const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
#else
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
#if OKC_YBF
          const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
#else
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace okc

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

std::vector<int64_t> okc_attrs() {
  cudaFuncAttributes a0, a1;
  cudaFuncGetAttributes(&a0, okc::moe_fused<false>);
  cudaFuncGetAttributes(&a1, okc::moe_fused<true>);
  return {a0.numRegs, (int64_t)a0.localSizeBytes, (int64_t)a0.sharedSizeBytes, a1.numRegs, (int64_t)a1.localSizeBytes, (int64_t)a1.sharedSizeBytes};
}

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
#if OKC_WGS
  p.mfl = ib + 8 + 1024 + okc::EMAX;
#else
  p.mfl = nullptr;
#endif
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
#if OKC_MFIN
  p.xready = p.mfl + okc::MF_XR;
#endif
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#if OKC_MFIN
  p.doneAs = p.mfl + okc::MF_DA;
#endif
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + okc::EMAX + okc::MF_INTS), "MFIN needs the flag region in scratch[0]");
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTLL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTLL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTLL, sm, st>>>(p);
}


'''

# CUDA source of the small builds (TINY / TINY2 / MID): the base source plus this variant's patches
VAR_SRC = r'''
// ---------------------------------------------------------------- roadmap
// Compile-time knobs (the OKC_* values the host actually passes, plus
// defaults for the rest) -> Params / Smem -> small helpers (dequant,
// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:
// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +
// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,
// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.
// v2: dead #if branches pruned for the only builds the host compiles
// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus
// the MAIN fallback; BW with no -D), sm_90a only; dead functions,
// defines and BW switch cases removed. Taken-path code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#define OKC_NOLOAD 0
#ifndef OKC_DF
#define OKC_DF 1   // data-flag A->B hand-off (make_ms_df.py)
#endif
#define INTER_SENT_ROWS 128

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x1000000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x1000000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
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
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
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

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}


// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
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
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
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
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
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
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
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
  CTA_SYNC();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
// returns per-token partial sum of squares (2 values) for this lane's two tokens
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}



// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
#ifndef OKC_SC6S
#define OKC_SC6S 0   // skinny units carry 6-bit scales (3072 B instead of 4096 B)
#endif
#ifndef OKC_SC6W
#define OKC_SC6W 0   // WGS stages carry 6-bit scales (768 B instead of 1024 B per warpgroup piece)
#endif
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6S ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#if OKC_SC6S
// SC6: the scale bytes come as 4 v (v = byte - 0x40, 6 bits): * 4 + 0x6000 per half == (0x40 + v) * 16 + 0x5C00
#undef SCDK
#define SCDK(word, b, k4) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k4) + 0x60006000u)
#endif
#endif
#define SCK ((OKC_SC6S ? 4u : 16u))
// a lane's 16 scale bytes of a skinny unit as 4 words (the layout of the old uint4): SC6 rebuilds them from 3 words
__device__ __forceinline__ uint4 sc_load(const unsigned char* slot, int warp, int lane) {
#if OKC_SC6S
  const unsigned char* b = slot + UNIT_CODES + warp * 128 + lane * 4;
  const uint32_t w0 = *reinterpret_cast<const uint32_t*>(b), w1 = *reinterpret_cast<const uint32_t*>(b + 1024),
                 w2 = *reinterpret_cast<const uint32_t*>(b + 2048);
  uint4 r;
  r.x = w0 & 0xFCFCFCFCu; r.y = w1 & 0xFCFCFCFCu; r.z = w2 & 0xFCFCFCFCu;
  r.w = ((w0 << 2) & 0x0C0C0C0Cu) | ((w1 << 4) & 0x30303030u) | ((w2 << 6) & 0xC0C0C0C0u);
  return r;
#else
  return *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
}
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

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

// DF: phase-B x rows (the job's inter) straight from L2 until every value is written (sentinel 0xFFFF = bf16 NaN)
__device__ __forceinline__ uint32_t df_bad(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t b = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) b |= (uint32_t)(((w[i] & 0xFFFFu) == 0xFFFFu) | ((w[i] >> 16) == 0xFFFFu));
  return b;
}
__device__ __forceinline__ void load_x_inter_df(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const bool act = g < cnt;
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(st + (act ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0;; ++spin) {
    uint32_t bad = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = act ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = act ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      bad |= df_bad(x[2 * c]) | df_bad(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, bad != 0) || spin > 200000) break;
    __nanosleep(32);
  }
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units
// from a run-time atomic pool, the #else variant issues a fixed static
// range. The bodies share most of their epilogue code, but the pool-claim
// logic interleaves with the ring refill in ways a merge would risk
// changing; keep them in sync by hand.
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = SCK + p.zero;  // opaque 16 (4 with SC6S): the scale decode IMAD
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = sc_load(slot, warp, lane);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else  // static skinny_ring: fixed range, no run-time pool
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = SCK + p.zero;  // opaque 16 (4 with SC6S): the scale decode IMAD
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = sc_load(slot, warp, lane);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = SCK + p.zero;  // opaque 16 (4 with SC6S): the scale decode IMAD
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  long long dbgw = 0, dbgw1 = 0;   // OKC_DEBUG: phase-B doneA waits of warp 0 / lane 0 (clock64)
  int dbgn = 0;
  uint4 x0[2 * NCH];
  int curj = -1;
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB && OKC_DF) {
        const long long tw0 = OKC_DEBUG ? clock64() : 0;
        load_x_inter_df(p, S, j, lane, warp, x0);
        if (OKC_DEBUG) { const long long dt = clock64() - tw0; dbgw += dt; if (dbgn == 0) { dbgw1 = dt; if (tid == 0 && p.dbg) p.dbg[blockIdx.x * 8 + 7] = gtimer(); } ++dbgn; }
      } else {
        if (PB) {
          const long long tw0 = OKC_DEBUG ? clock64() : 0;
          if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
          __syncwarp();
          if (OKC_DEBUG) { const long long dt = clock64() - tw0; dbgw += dt; if (dbgn == 0) { dbgw1 = dt; if (tid == 0 && p.dbg) p.dbg[blockIdx.x * 8 + 7] = gtimer(); } ++dbgn; }
        }
        load_x_regs<PB>(p, S, j, lane, warp, x0);
      }
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    if (OKC_DEBUG && !PB && i < 4 && tid == 0 && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 32 + 24 + i] = gtimer();  // data of A unit i landed
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = sc_load(slot, warp, lane);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
  }
  if (OKC_DEBUG && PB && tid == 0 && p.dbg) {
    unsigned long long* pd = p.dbg + gridDim.x * 8 + blockIdx.x * 32 + 20;
    pd[0] = (unsigned long long)dbgw; pd[1] = (unsigned long long)dbgw1; pd[2] = (unsigned long long)dbgn;
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (!OKC_DF && q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
          if (OKC_DEBUG && p.dbg) p.dbg[blockIdx.x * 8 + 6] = gtimer();
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#define OKC_WGSNX 3                             // x ring slots
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;  // one warpgroup's weights in a stage (SC6: 8 KB codes + 768 B scales)
constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;  // bytes of a stage in global memory (the smem slot keeps UNIT_BYTES)
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSFCI 3
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit's
// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase
// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the
// order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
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
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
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
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;  // opaque 16 (4 with SC6W): the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
#if OKC_SC6W
    // SC6: 768 B of scales per piece: plane W (uint32 per thread) | plane H (uint16 per thread); the 4 scale pairs of the stage
    // (bytes of 4 v, see make_sc6.py) are built here once and stay in registers for the 4 load groups
    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
    }
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !OKC_SC6W
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_SC6W
          const uint32_t sgp = sgs[js];
#else
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
  if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#if !OKC_WGS
  if (OKC_DF) {  // every CTA is past phase B: inter is dead until the next launch; give it back its "not yet written" sentinel
    const int rows = min(INTER_SENT_ROWS, p.M * 8);
    uint4* ip = reinterpret_cast<uint4*>(p.inter);
    for (int i = blockIdx.x * NT + tid; i < rows * (ID / 8); i += gridDim.x * NT) ip[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace okc

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

std::vector<int64_t> okc_attrs() {
  cudaFuncAttributes a0, a1;
  cudaFuncGetAttributes(&a0, okc::moe_fused<false>);
  cudaFuncGetAttributes(&a1, okc::moe_fused<true>);
  return {a0.numRegs, (int64_t)a0.localSizeBytes, (int64_t)a0.sharedSizeBytes, a1.numRegs, (int64_t)a1.localSizeBytes, (int64_t)a1.sharedSizeBytes};
}

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_DF
  p.inter += (size_t)128 * 4096;   // DF sentinel rows [128, 256) of the scratch: only DF launches (MID) use them
#endif
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
}


'''



_kl_CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_attrs();
'''


# ------------------------------------------------------------------ extension
# Compiled extensions, keyed by their define tuple. This caches compiled
# code only -- never weights, activations, or outputs.
_EXTS = {}


def _kl__ext(defines=None):
    """Compile (once per define tuple) and return the extension module."""
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if defines not in _EXTS:
        src = _kl_CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        if torch.cuda.get_device_capability()[0] < 9:
            # Small-smem dev GPUs: keep the ring at 1 slot.
            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
        for d in defines:
            if d.startswith("@"):
                src = ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
        if len(tag) > 100:  # long module names broke the import (PyInit symbol); hash them
            import hashlib
            tag = "h" + hashlib.sha1(tag.encode()).hexdigest()[:16]
        _EXTS[defines] = load_inline(
            name=f"okc_moe_w4a16_ms{__import__('hashlib').sha1(src.encode()).hexdigest()[:8]}_{tag}_sm{arch}",  # source hash: variants share builds of identical text
            cpp_sources=_kl_CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl", "okc_attrs"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        _EXTS[defines].okc_set_pdl(1 if PDL else 0)
    return _EXTS[defines]


# ------------------------------------------------------------- weight packing
def _scales_prmt_exact(*sfs):
    """True if every scale byte is a positive normal e4m3 value (0x08..0x7E),
    which is what makes the PRMT scale decode exact."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word.

    The packers scatter each 4-bit code's bits into a 32-bit word at these
    positions; the kernel's dq4() rotates them back. The positions must be
    a permutation of 0..31, which the assert checks.
    """
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                if DQ7:
                    # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                    # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28   # m via rotr 4, (e0, e1, s) via rotl 4 == rotr 28
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_kl__POS = _stored_pos()


def _split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.
    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _kl__POS[(reg, up, b)]
    return word


def _pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t
    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _sc6_ok(*sfs):
    """SC6: every scale byte is in 0x40..0x7F (bits 7:6 == 01), so byte - 0x40 is a lossless 6-bit value."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _sc6_unit(s):
    """SC6 skinny unit: [nblk, 4096] scale bytes ([warp 8][lane 32][16 scales]) -> [nblk, 3072]: three planes [warp][lane] of 4 bytes,
    plane w byte n = 4 v_(4w+n) | (v_(12+n) >> 2w) & 3 with v = scale byte - 0x40 (lossless; the kernel's sc_load rebuilds the 4 words)."""
    nblk = s.shape[0]
    v = s.view(nblk, 8, 32, 16).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    planes = [torch.stack([(v[..., 4 * w + n] << 2) | ((v[..., 12 + n] >> (2 * w)) & 3) for n in range(4)], -1).to(torch.uint8) for w in range(3)]
    return torch.stack(planes, 1).reshape(nblk, 3072).contiguous()


def _sc6_wgs(s):
    """SC6 WGS piece scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W (t * 4 B: bytes 4 v_n | piece_n,
    n = 0..3) then plane H (t * 2 B: bytes 4 v_(4+n) | piece_(4+n)); v6 = pieces 0..2, v7 = pieces 3..5 (see make_sc6.py)."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()



def _fat_order(codes, scales):
    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:
    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def _unit_order(codes, scales, sc6=False):
    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (3 KB with sc6; one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    if sc6:
        s = _sc6_unit(s)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows, sc6=False):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h (KPERM3)
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _main_defines(sfx):
    """The MAIN variant's defines for this weight set: the WGS build needs
    the PRMT scale decode, so without it fall back to the mma.sync build."""
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN_DEFINES


def _wgs_on():
    """True if any compiled variant uses the WGS (RS-wgmma) kernel, which
    needs the extra WGS weight copies in state["w"]."""
    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))


# ---------------------------------------------------------------------- setup
def _kl_prepare(weights):
    """Repack weights (bit/byte permutations only, never requantized) into
    the layouts the kernel reads, allocate scratch, and compile the
    variants kernel_fn may pick. Called once; not on the timed path."""
    dev = weights["w13"].device
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    I = weights["w13"].shape[1] // 2   # gate+up rows: w13 stacks [gate; up]
    H = weights["w2"].shape[1]         # down rows
    assert I == HIDDEN and H == HIDDEN
    assert weights["post_norm_w"].dtype == torch.bfloat16  # kept as given (TASK.md: BF16 weights stay BF16)
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  # stored as given
    # rowsA: gate rows and up rows interleaved in 8-row groups (the mma
    # row-group size); rowsB: down rows in order.
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sc6 = bool(prmt) and _sc6_ok(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sc6w, sc6s = sc6 and SC6_WGS and _wgs_on(), sc6 and SC6_SKINNY
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(weights["w13"][e], rowsA))
        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_pack_codes(weights["w2"][e], rowsB))
        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
    # LUT: fp8 e4m3 byte -> bf16x2(value * 2^64), packed into one int32.
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {
        # w: [packed gate/up codes, scales, group scales,
        #     packed down codes, scales, group scales,
        #     e4m3 LUT, post_norm_w (bf16 as given; kernel forms 1 + w in FP32),
        #     fat-order gate/up, fat-order down,
        #     unit-order gate/up, unit-order down,
        #     (+ WGS copies appended below, w[12] / w[13], when any variant uses WGS)]
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_unit_order(a, b, sc6s) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b, sc6s) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA), sc6w) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, sc6w) for e in range(lo, lo + cnt)]))
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    state["sfxm"] = state["sfx"] + (("-DOKC_SC6W=1",) if sc6w else ())
    state["sfxs"] = state["sfx"] + (("-DOKC_SC6S=1",) if sc6s else ())
    mods = [tuple(_main_defines(state["sfx"])) + state["sfxm"]]
    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode
            mods.append(tuple(d) + state["sfxs"])
    import concurrent.futures
    _todo = []
    for d in mods:
        if tuple(d) not in _todo:
            _todo.append(tuple(d))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as _pool:
        list(_pool.map(_kl__ext, _todo))
    torch.cuda.synchronize()
    return state


def _inter_sentinel(inter):
    """DF: the first INTER_SENT_ROWS rows of inter start (and, after every launch, end) as bf16 0xFFFF = not yet written."""
    inter[128 * HIDDEN:256 * HIDDEN].view(torch.int16).fill_(-1)
    return inter


def _make_scratch(dev):
    """Per-call scratch, sized for CHUNK_TOKENS tokens. Layout is fixed by
    the CUDA launcher (okc_run), which indexes scratch[0]/[1]/[2] as:
    [0] int32: 8 counters + 1024 doneA slots + the second ss copy
    (ss1, EMAX floats viewed as int32 -- the launcher takes its address
    as ib + 8 + 1024);
    [1] fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + WGS stream-K fixups;
    [2] bf16: inter (EMAX x HIDDEN) + WGS xA / xB (2 x WGS_XROWS x HIDDEN).
    Zeroed here so the first call starts from a clean grid barrier state;
    the kernel re-zeroes what it needs between launches.
    """
    return [torch.zeros(8 + 1024 + EMAX + 4096, dtype=torch.int32, device=dev),
            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
            _inter_sentinel(torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev))]


# ------------------------------------------------------------------ timed path
def _kl_kernel_fn(data, state):
    """Run one MoE layer. Fresh output every call; no host syncs; the only
    per-call work is picking the compiled variant by token count and
    launching it in CHUNK_TOKENS-token slices."""
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    sfxm, sfxs = state.get("sfxm", sfx), state.get("sfxs", sfx)
    if TINY_DEFINES and M <= TINY_MAX_M:
        ext = _kl__ext(tuple(TINY_DEFINES) + sfxs)
    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        ext = _kl__ext(tuple(TINY2_DEFINES) + sfxs)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _kl__ext(tuple(MID_DEFINES) + sfxs)
    else:
        ext = _kl__ext(tuple(_main_defines(sfx)) + sfxm)
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


# Independently implemented helper-warp rotation from research team; only MID uses this source.
def _helper0_src(src):
    """WSH0 twin of the CUDA source: every threadIdx.x becomes TIDX = (threadIdx.x + NT) % NTL, so the TMA helper warp
    (launched last) is thread 0..31 of the CTA's thread numbering (warp scheduler slot 0). Same text as alygg77's
    separately stored copy except for its WGS-only regions, which MID never compiles."""
    s = src.replace("threadIdx.x", "TIDX")
    anchor = "constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);"
    k = s.index(anchor)
    k = s.index("\n", k) + 1
    blk = ("#ifndef OKC_WSH0\n#define OKC_WSH0 0\n#endif\n#if OKC_WSH0\n#define TIDX ((int)((threadIdx.x + NT) % NTL))\n"
           "#else\n#define TIDX ((int)threadIdx.x)\n#endif\n")
    return s[:k] + blk + s[k:]


ALT_SRCS["var"] = VAR_SRC
ALT_SRCS["helper0"] = _helper0_src(VAR_SRC)
TINY_DEFINES += ("-DOKC_DF=0", "@var")
TINY2_DEFINES += ("-DOKC_DF=0", "@var")
MID_DEFINES += ("-DOKC_WSH0=1", "@helper0")


# Per-thread device bind: the outer kernel_fn makes the input's device current in the calling thread first (torch only), then
# runs the unchanged kernel_fn.
import threading as _ContextThreading

_CONTEXT_TLS = _ContextThreading.local()


def _bind_context(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_CONTEXT_TLS, "device", None) == index:
        return
    torch.cuda.set_device(index)
    _CONTEXT_TLS.device = index


_context_parent_kernel = _kl_kernel_fn


def _kl_kernel_fn(data, state):
    _bind_context(data["hidden_states"])
    return _context_parent_kernel(data, state)


# ------------------------------------------------------- per-batch-size builds (generated by make_ps.py)
# A fixed set of batch sizes is served; each size listed here runs its own build (branching on shapes is allowed).
# Every other size keeps the dispatch above.
PS_SHAPES = {8: ('tiny2', {}, 't2_wsi')}
PS_PATCHES = {'t2_wsi': ('var', [('\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n', '\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\n#ifndef OKC_WSI\n#define OKC_WSI 1   // wsi: dedicated ring-issuer warp in the skinny WS builds (make_wsi.py)\n#endif\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_WSI ? 64 : 32) : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n'), ("        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0\n", "        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#if OKC_WSI\n    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wse + sl);   // wsi: this warp's last read of the slot; the issuer warp may refill it\n#endif\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0\n"), ('    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n', '    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (!OKC_WSI && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n'), ('  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n', '  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (!OKC_WSI && lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n'), ('  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\n', "  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\n#if OKC_WS && OKC_WSI\n// wsi: the issuer warp. Fills the ring (after FAST1's pre-issued units), then refills each slot with unit u as soon as\n// every compute warp has released it from unit u - NS (S.wse, count NW): the refill leaves the compute warps' critical\n// path and goes out before their accumulator reduce, partial store and CTA barrier instead of after them.\n__device__ void ws_issuer(const Params& p, Smem& S, unsigned char* ring) {\n  const int lane = threadIdx.x & 31;\n  WS_JOIN();  // routing tables and this CTA's ranges are ready (same join as the helper warp's first)\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  if (lane == 0) {\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n    for (int u = OKC_NS; u < N; ++u) {\n      const int q = u - OKC_NS;\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\n      ws_issue(p, S, u, nA, a0, b0, ring);\n    }\n  }\n  __syncwarp();\n  WS_JOIN();  // pairs with the compute warps' and the helper's last join\n}\n#endif\n\n"), ('  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n', '  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n#if OKC_WSI\n  if (tid >= NT + 32) { ws_issuer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n')])}

for _fn, (_from, _edits) in PS_PATCHES.items():
    _s = _kl_CUDA_SRC if _from == "main" else ALT_SRCS[_from]
    for _old, _new in _edits:
        assert _s.count(_old) >= 1, f"ps patch {_fn}: anchor not found: {_old[:80]!r}"
        _s = _s.replace(_old, _new)
    ALT_SRCS[_fn] = _s


def _ps_defs(M, state):
    build, over, alt = PS_SHAPES[M]
    base = tuple(_main_defines(state["sfx"])) if build == "main" else {"tiny": TINY_DEFINES, "tiny2": TINY2_DEFINES, "mid": MID_DEFINES}[build]
    out = []
    for d in base:
        if d.startswith("-D") and d[2:].split("=")[0] in over:
            continue
        if d.startswith("@") and alt:
            continue
        out.append(d)
    out += [f"-D{k}={v}" for k, v in over.items() if v is not None]
    if alt:
        out.append("@" + alt)
    sfx = tuple(state["sfxm"] if build == "main" else state.get("sfxs", state["sfx"]))
    return tuple(out) + sfx


_ps_parent_prepare = _kl_prepare


def _kl_prepare(weights):
    import concurrent.futures
    state = _ps_parent_prepare(weights)
    defs = {M: _ps_defs(M, state) for M in PS_SHAPES}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_kl__ext, list(dict.fromkeys(defs.values()))))
    state["ps"] = defs
    return state


_ps_parent_kernel = _kl_kernel_fn


def _kl_kernel_fn(data, state):
    ps = state.get("ps")
    M = data["hidden_states"].shape[0]
    if ps is None or M not in ps or M > CHUNK_TOKENS:
        return _ps_parent_kernel(data, state)
    _bind_context(data["hidden_states"])  # as the base wrapper does (fresh OS threads, E427)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    _kl__ext(ps[M]).okc_run(state["w"], state["scratch"], x, ids, tw, out, state["lo"], state["cnt"], state["grid"])
    return out


# ---- hybrid: his small-batch builds are never used here (our m1 serves bs <= 56), so they are not compiled ----
TINY_DEFINES = ()
TINY2_DEFINES = ()
MID_DEFINES = ()
PS_SHAPES = {}


# ---- hybrid dispatch ----
_HYB_XOVER = 56


def prepare(weights):
    return {"a": _m1_prepare(weights), "b": _kl_prepare(weights)}


def kernel_fn(data, state):
    if data["hidden_states"].shape[0] <= _HYB_XOVER:
        return _m1_kernel_fn(data, state["a"])
    return _kl_kernel_fn(data, state["b"])

# lab tag final1
