# okc: problem=muse_attention_decode
"""ATT_R5 pvxnf (2026-11-02): v1f's per-request q_len-8 consumer (non-flat path only) keeps tile i's PV wgmma in flight across the loop edge (retired by tile i+1's QK wait); the flat kernels are unchanged; same math.
ATT_A6 (2026-11-01): SM-slot-aware share split for vjeux's flat verify kernel (v16f / v32f): the two CTAs of an
SM register on a carried per-SM word (VJ_A6REG, zero at rest), learn each other's blockIdx, and the lower blockIdx
(the older slot, which the att_probe stamps measured at 15.8 GB/s against the younger slot's 13.3) takes
(1000 + 50)/2000 of the SM pair's key range. Credit: the att_probe stamp rounds (a3_full2.log) for the mechanism.
HYBRID (att_e2e, 2026-10-31): s5 (v103 lineage + mg softmax trim + s5 uniform-datapath ring) for every sliding case and
for decode batch-1 full (d1f), plus the flat full-case kernels of vjeux's public okc_attn_v298 (Apache-2.0,
https://github.com/vjeux/okc-2026, file muse_attention_decode.py; copied as a second load_inline module, names prefixed VJ,
speculative-length builds removed) for d16f / d32f / v16f / v32f and v1f.

CARRY-OVER STATE (allowed by the rules since 2026-10-31; 'all counters zero between calls'): the vjeux module keeps one
persistent fp32 workspace per device (accumulators, row sums, key tickets) that is ZERO BETWEEN CALLS: the last CTA of a
request normalizes, writes the output and zeroes what it used, and the grid-barrier counters reset themselves. A call that is
killed mid-flight leaves it dirty. Nothing derived from the inputs survives a call (no output caching or replay). Our own
kernels keep no state across calls except the NaN-filled partial buffers they fully rewrite and the unused counter tensor
_CTR (zero; used only by the one-node d1f / verify_ws variants, which are compiled out here: FUSE_D1F = FUSE_WS = 0).
No sequence length is guessed from the page-table width (vjeux's SPEC builds are removed).
The text below is the s5 docstring.

reval str2takn = v102 + stack of r2ta + kn.
v102 = v101 + r1_d1f-1 (one-pass d1f_cmb merge for decode batch-1 full: running max per thread, one rescaled
pair step and one barrier; direct A/B −0.33/−0.35 µs on case 1). Diagnostic timer stamps compiled out.
cmb_pack (round 65 stages 1-2) on b1s_tail-4 (v100): X65_CDYN 0 KB v1f combine dynamic smem (1 CTA/SM), X65_SF 1 verify_span prep fold.
d1c2 = v96 (loop stack-2) + b1_struct C2s1: decode batch-1 full as 66 clusters of 2 on all 132 SMs with a PDL-dependent
16-CTA combine (no zero kernel, counters or atomics).
v95 = x26 (per-shape compile-time chains + per-case settings; v1 sliding stays generic) + x27 attend prep fold
(d16/d32 full) + x29 bank-conflict-free V^T in verify_span.
x27 = v94 + exp27 trims (rounds/exp27_trims_results.md), each a compile-time flag:
- X27_FOLD: x23 depth I on the LT 1 attend (d16 / d32 full decode): no prep kernel; attend computes its own E4M3
  queries, the CTA holding the request's last tile writes the new K/V row, and attend launches without PDL.
- X27_RES: t16 (batch <= 3 sliding decode) with residue-class key ownership: warp R = c NW + warp owns the
  positions 16 R + j (mod 2048), so its page-table slice is loaded (cp.async into smem) beside seq_lens.

v94 = v93 + exp24 batched sliding verify (one cluster per (request, KV head), C=3 at v16 / C=2 at v32).
v93 = v92 + exp22 v90p (stateless D3 batch-1 full decode: per-call scratch zeroed by a PDL-overlapped 1-CTA kernel).
v92 = v91 (v89 + v1s clusters of 6) + x17 span split for verify on full layers (exp17).
x19 = v89 + exp19: verify on sliding windows (v1s) on clusters of 6 CTAs (exp19_v1sg.cuh, 8 warps,
1 CTA/SM) when B * L * Hkv <= max active C6 clusters (17 on H200: B = 1), else CL 4 (<= 30), else CL 2 (<= 66), else
the split path, as in v89.

v89 = v88 (x14 verify trims) + exp13 batched sliding decode (2-CTA clusters per (request, KV head)).
x14 (exp14): v87 with verify_ws_kernel's front and tail trimmed, same math (outputs bit-identical to v87 on all 12
scored cases). Shipped as X14_MODE 11 = front + tail + 56-register producers:
- front: for B <= 32 every warp derives the CTA's request split in registers (no tile_prefix / request_ctas smem +
  barriers); the V^T ones rows are written before the PDL wait; producers look up the page table and gather the
  block's old rows before griddepcontrol.wait, waiting only before the first tile that holds a new row (position >= seq);
- tail: the odd-tile warpgroup hands O, m, l to the even-tile one through an odd stage + its own V^T buffer (thread to
  thread, float4); the even one merges with one ex2 pair per row and stores the partials straight from registers;
- producers keep 56 registers (setmaxnreg.dec 56, not 40): at 40 the front's extra live state spilled (ptxas: 32 B
  stores / 112 B loads) and cost +8..10% at verify 16/32 full; at 56 nothing spills (512 x 104 + 128 x 56 <= 640 x 96).
Bit 2 (page-table lookups in two alternating block buffers) is built but off: it lost 3-5% at verify 16/32 full.

x7pu3: x7pu2 with one load per lane per round (U = 1, the v82 loop shape plus the gate preload) on the
warp-specialized verify path when a request has <= 15 partials (verify 16/32: exp8 run 2, P beat PU2 there).

x7pu2: v82 + round 37 pick 1 (combine: gate/v_scale loaded before the PDL wait, one round of
predicated partial loads), with the combine capped at 64 registers for SL <= 8 so its 512-CTA grids at
verify 16/32 stay one wave (exp8 run 1: 80 registers -> 3 CTAs/SM -> a second wave, +1.5 us at v32 full).
Everything else is v82.

Gated attention decode / verify as three PDL-chained CUDA kernels: prep (QK-norm, RoPE, E4M3 queries,
the new FP8 cache entries), attend (the batch's key tiles split evenly over one wave of CTAs, FP8
mma.sync for QK^T and PV, online softmax), and combine (merge the splits, RMSNorm x sigmoid(gate)).
Sliding-window decode at small batch runs instead as one kernel of 16-CTA clusters (T16_SRC)."""

import math
from typing import TypedDict

import torch


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


X27_FOLD = 1  # exp27 trim 1
X27_RES = 0  # exp27 trim 2
X47_FOLD = 1  # round 47 F: prep folded into verify_ws for the x26 B = 1 instance
X47_NOWAIT = 0  # 1: producers drop the (no-op) k == kw griddepcontrol.wait under the fold
# att_e2e: one-node full-layer paths (the combine kernel fused into the main kernel; carry-over rendezvous words).
VJ_BATCH = 1  # d16f/d32f/v16f/v32f on vjeux's flat kernels
VJ_B1 = 2  # d1f/v1f on vjeux (no SPEC)
FUSE_WS = 0    # v1f: verify_ws + merge by the last 128 arrivers (spec instance, B = 1)
FUSE_D1F = 0   # d1f: d1f_kernel + head merge by the last 16 arrivers
FUSE_ATT = 0   # d16f / d32f: attend + per-request merge by the last arrivers of the request
FUSE_SPAN = 0  # v16f / v32f: verify_span + per-request merge by the last arrivers of the request
X27_DEFS = (f"#define X27_FOLD {X27_FOLD}\n#define X27_RES {X27_RES}\n#define X47_FOLD {X47_FOLD}\n#define X47_NOWAIT {X47_NOWAIT}\n"
            f"#define X66_WS {FUSE_WS}\n#define X66_ATT {FUSE_ATT}\n#define X66_SPAN {FUSE_SPAN}\n")
X27_NAME = "okc_attn_e2e_tp"

CUDA_SRC = X27_DEFS + r"""// Gated attention decode / verify over a paged FP8 KV cache (H200, sm_90). Three kernels chained with
// programmatic dependent launch:
//   prep:    QK-norm (+RoPE) of the block's queries and new keys, E4M3 queries, new K/V into the cache.
//   attend:  key tiles of the whole batch split evenly over one wave of CTAs (a CTA may span requests),
//            gathered with cp.async while prep runs, FP8 mma.sync for QK^T and PV, online softmax.
//            A CTA that holds a whole request finishes it; others write partials.
//   combine: merges a request's partials, then RMSNorm x sigmoid(gate).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cooperative_groups.h>

// x14: X14_MODE bit 0 = front (warp-level split, gathers before griddepcontrol.wait), bit 1 = tail (register merge),
// bit 2 = page-table lookups one 8-tile block ahead in two alternating register buffers (4 loads per lane per block),
// bit 3 = producers keep 56 registers instead of 40 (512 x 104 + 128 x 56 <= 640 x 96).
#ifndef X14_MODE
#define X14_MODE 11
#endif
#define X14_FRONT (X14_MODE & 1)
#define X14_TAIL ((X14_MODE >> 1) & 1)
#define X14_PT2 ((X14_MODE >> 2) & 1)
#define X14_PREG ((X14_MODE >> 3) & 1)
// x17: X17_FIX bit 0 = wgmma.wait_group 0 before a segment end reads the accumulators, bit 1 = per-segment tile loops
// (the segment end outside the tile loop). Without them ptxas serializes every wgmma of verify_span_kernel (C7514).
#ifndef X17_FIX
#define X17_FIX 3
#endif
// x65 (cmb_pack): X65_CDYN = dynamic smem (bytes) of the v1f combine, so its CTAs spread 1/SM (0: off);
// X65_SF = verify_span preps itself (no prep node on B >= 2 full verify).
#define X65_CDYN (0 * 1024)
#define X65_SF 1

namespace cg = cooperative_groups;

namespace fa {

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, (2Hq + 2Hkv) * 64]
  const int64_t* cache_loc;  // [B*L]
  uint8_t* k_cache;          // [rows, Hkv * 64]
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const int* page_table;     // [B, max_pages]
  const int* seq_lens;       // [B]
  const float* inv_freq;     // [32], RoPE when window > 0
  __nv_bfloat16* out;        // [B*L, Hq * 64]
  uint8_t* q8;               // [B*L, Hq, 64] E4M3 queries (prep -> attend)
  float* part_o;             // [P, N + B, PR, 64]: slot = CTA + request
  float* part_ml;            // [P, N + B, PR, 2]
  unsigned long long* ctr;   // att_e2e: carry-over rendezvous words (zero at rest)
  int max_pages, B, L, Hq, Hkv, page_size, window;
  int N;                     // attention CTAs per head pair
  float scale_log2;          // sm_scale * qk_scale_factor * log2(e)
};

constexpr float RMS_EPS = 1e-5f;

// x26: per-shape compile-time specialization. XS = 0 is the runtime-generic path (any shape; v94's kernels unchanged).
// XS > 0 is one scored layout (Hq 16, Hkv 2, page 1, full attention, no RoPE): B = XS & 63, L = 8 if bit 6 else 1,
// N = XS >> 7 CTAs per head pair (the host's split). specref<XS> hands the kernel its own Params at XS = 0 and a copy
// with those fields constant otherwise, so p.B, p.L, p.Hkv, p.page_size, p.window, ... fold.
template <int XS>
struct Sp {
  static constexpr int B = XS & 63, L = ((XS >> 6) & 1) ? 8 : 1, N = XS >> 7;
};
template <int XS>
__device__ __forceinline__ const Params& specref(const Params& q, Params& tmp) {
  if constexpr (XS == 0) {
    return q;
  } else {
    tmp = q;
    tmp.B = Sp<XS>::B; tmp.L = Sp<XS>::L; tmp.N = Sp<XS>::N; tmp.Hq = 16; tmp.Hkv = 2; tmp.page_size = 1;
    tmp.window = 0; tmp.inv_freq = nullptr;
    return tmp;
  }
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool fill) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  int n = fill ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n"); }

// Exact round-to-nearest E4M3 (matches torch's cast), for queries and cache entries.
__device__ __forceinline__ uint16_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(r) : "f"(lo), "f"(hi));
  return r;
}
// P to E4M3 through f16x2: two native conversions instead of sm_90's emulated f32 path.
__device__ __forceinline__ uint16_t p_to_e4m3x2(float lo, float hi) {
  uint32_t h;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(h) : "f"(lo), "f"(hi));
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

// ---------------------------------------------------------------------------------------------------
// att_e2e: one-node full-layer calls. The combine kernel is gone: the arrivals at a request's partials are counted in a
// CARRY-OVER rendezvous word (one u64 of Params::ctr; ZERO AT REST, see the header of this file). Low 32 bits = arrivals,
// high 32 bits = departures of the duty arrivals. The last K of the NA arrivals are the duty CTAs: each merges its share
// of the rows (the last arriver at once, the others after the counter reaches NA), then the last duty departure
// resets the word to 0 for the next call.
__device__ __forceinline__ unsigned long long ru_atom(unsigned long long* a, unsigned long long v) {  // acq_rel
  unsigned long long r;
  asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(r) : "l"(a), "l"(v) : "memory");
  return r;
}
__device__ __forceinline__ unsigned long long ru_atom_rlx(unsigned long long* a, unsigned long long v) {
  unsigned long long r;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(r) : "l"(a), "l"(v) : "memory");
  return r;
}
__device__ __forceinline__ unsigned long long ru_ld(const unsigned long long* a) {
  unsigned long long r;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(r) : "l"(a) : "memory");
  return r;
}
__device__ __forceinline__ void ru_st0(unsigned long long* a) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(a), "l"(0ull) : "memory");
}
__device__ __forceinline__ void ru_fence() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
__device__ __forceinline__ void bsync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

// Every one of the NT threads of the arriving group calls this after its partial stores. Returns the ticket
// t in [0, NA) (all threads). sh: 1 shared word, only touched between two barriers.
template <int NT>
__device__ __forceinline__ unsigned rv_arrive(unsigned long long* word, unsigned NA, unsigned* sh, int bar) {
  (void)NA;
  ru_fence();  // this thread's stores are visible before the group's arrival
  bsync(bar, NT);
  if (threadIdx.x == 0) *sh = (unsigned)ru_atom(word, 1ull);
  bsync(bar, NT);
  return *sh;
}
// Duty CTAs, all NT threads: wait for the NA-th arrival (the last arriver does not wait), then depart. od: thread 0's
// departure ticket (read by rv_finish).
template <int NT>
__device__ __forceinline__ void rv_wait(unsigned long long* word, unsigned NA, unsigned t, int bar, unsigned long long& od) {
  if (threadIdx.x == 0) {
    if (t != NA - 1) {
      unsigned spins = 0;
      while ((unsigned)ru_ld(word) != NA)
        if (++spins > (1u << 21)) break;  // hang guard (a call that cannot complete is already broken)
    }
    ru_fence();
    od = ru_atom_rlx(word, 1ull << 32);  // every duty CTA has seen the NA-th arrival once this is counted
  }
  bsync(bar, NT);
}
// After the merge: the last of the K duty departures puts the word back to 0.
__device__ __forceinline__ void rv_finish(unsigned long long* word, unsigned K, unsigned long long od) {
  if (threadIdx.x == 0 && (unsigned)(od >> 32) == K - 1) ru_st0(word);
}

// The merge of the former combine kernel (same thread layout and arithmetic as combine_kernel with SL <= 16): NT = RPC
// rows x SL split lanes x 16 float4 columns; rows pr_base .. pr_base + RPC - 1 of request b, head pair hp, merged over the S
// partials rowbase + k PR + pr, then RMSNorm x sigmoid(gate). so: RPC SL 16 float4, sml: RPC SL float2 (shared).
template <int SL, int NT>
__device__ __forceinline__ void merge_gate(const Params& p, int pr_base, int b, int hp, int QR, uint2& graw, float& vsc) {
  constexpr int RPC = NT / (16 * SL);
  const int tid = threadIdx.x, d4 = tid & 15, sl = (tid >> 4) % SL, rl = (tid >> 4) / SL;
  const int pr = pr_base + rl;
  const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
  const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
  const size_t tok = (size_t)(b * p.L + j);
  graw = make_uint2(0u, 0u);
  vsc = 0.f;
  if (sl == 0) {
    vsc = *p.v_scale;
    if (j < p.L) graw = *(const uint2*)(p.qkv + tok * W + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 4 * d4);
  }
  (void)RPC;
}
template <int SL, int U, int NT>
__device__ __forceinline__ void merge_rows(const Params& p, float4* so, float2* sml, int bar, int pr_base, int b, int hp,
                                           size_t rowbase, int S, int QR, int PR, uint2 graw, float vsc) {
  constexpr int RPC = NT / (16 * SL);
  static_assert(SL <= 16 && RPC >= 1 && RPC * SL * 16 == NT, "merge_rows layout");
  const int tid = threadIdx.x, d4 = tid & 15, sl = (tid >> 4) % SL, rl = (tid >> 4) / SL;
  const int pr = pr_base + rl;
  const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
  const size_t tok = (size_t)(b * p.L + j);
  float m = -INFINITY, l = 0.f;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k0 = sl; k0 < S; k0 += U * SL) {
    float2 ml[U];
    float4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {  // all loads issued before the first use
      const int k = k0 + u * SL;
      ml[u] = make_float2(-INFINITY, 0.f);
      v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (k < S) {
        const size_t at = rowbase + (size_t)k * PR + pr;
        ml[u] = __ldcg((const float2*)(p.part_ml + at * 2));
        v[u] = __ldcg((const float4*)(p.part_o + at * 64) + d4);
      }
    }
    float mn = m;
#pragma unroll
    for (int u = 0; u < U; ++u) mn = fmaxf(mn, ml[u].x);
    if (mn == -INFINITY) continue;
    const float al = ex2(m - mn);
    l *= al;
    o = make_float4(o.x * al, o.y * al, o.z * al, o.w * al);
#pragma unroll
    for (int u = 0; u < U; ++u) {  // empty slots: e = 0 and v = 0
      const float e = ex2(ml[u].x - mn);
      l += ml[u].y * e;
      o = make_float4(o.x + v[u].x * e, o.y + v[u].y * e, o.z + v[u].z * e, o.w + v[u].w * e);
    }
    m = mn;
  }
  if (SL > 1) {
    so[(rl * SL + sl) * 16 + d4] = o;
    if (d4 == 0) sml[rl * SL + sl] = make_float2(m, l);
    bsync(bar, NT);
    if (sl) return;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < SL; ++k) M = fmaxf(M, sml[rl * SL + k].x);
    if (M == -INFINITY) M = 0.f;
    o = make_float4(0.f, 0.f, 0.f, 0.f);
    l = 0.f;
#pragma unroll
    for (int k = 0; k < SL; ++k) {
      const float e = ex2(sml[rl * SL + k].x - M);
      const float4 v = so[(rl * SL + k) * 16 + d4];
      l += sml[rl * SL + k].y * e;
      o = make_float4(o.x + v.x * e, o.y + v.y * e, o.z + v.z * e, o.w + v.w * e);
    }
  }
  // 16 consecutive lanes hold the row's 64 values: RMSNorm x sigmoid(gate).
  const float inv = l > 0.f ? vsc / l : 0.f;
  o = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
  float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
#pragma unroll
  for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffu << (threadIdx.x & 16), ss, k, 16);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  if (j >= p.L) return;
  const float2 ga = __bfloat1622float2(*(const __nv_bfloat162*)&graw.x);
  const float2 gb = __bfloat1622float2(*(const __nv_bfloat162*)&graw.y);
  auto sig = [](float x) { return 1.f / (1.f + __expf(-x)); };
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(o.x * rr * sig(ga.x), o.y * rr * sig(ga.y));
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(o.z * rr * sig(gb.x), o.w * rr * sig(gb.y));
  uint2 res;
  res.x = *(const uint32_t*)&r0;
  res.y = *(const uint32_t*)&r1;
  *(uint2*)(p.out + tok * p.Hq * 64 + head * 64 + 4 * d4) = res;
}

__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// Two E4M3 bytes to f16x2 (exact), and two floats to f16x2.
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint16_t x) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x));
  return r;
}

// carry: e4m3x2 -> f16x2 of a word's high 16 bits through the .H1 operand form (no shift instruction)
__device__ __forceinline__ uint32_t cvhi8(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t f2_to_h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// wgmma (sm_90a): f32 += f16 x f16, m64n64k16. B (and A when from shared memory) are K-major tiles of
// 64 f16 (128 bytes) per row with the 128-byte swizzle, 1024-byte aligned; +32 bytes steps 16 along K.
__device__ __forceinline__ uint64_t desc_sw128(const void* tile) {
  const uint64_t a = (uint32_t)__cvta_generic_to_shared(tile);
  return ((a & 0x3FFFFull) >> 4) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
#define WG_D32(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),        \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),      \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
__device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : WG_D32(d) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_e4m3_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
               : WG_D32(d) : "l"(da), "l"(db));
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : WG_D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

// Swizzled byte offset of 16-byte chunk c of a 128-byte tile row r.
__device__ __forceinline__ int swz(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }

// RMSNorm and interleaved RoPE (when inv_freq) of one 64-wide head row, two values per lane.
__device__ __forceinline__ float2 norm_rope(float2 x, const float* inv_freq, int lane, int pos) {
  const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + RMS_EPS);
  x.x *= r;
  x.y *= r;
  if (inv_freq) {
    float s, c;
    sincosf((float)pos * inv_freq[lane], &s, &c);
    x = make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
  }
  return x;
}

// x23 (depth I): the in-kernel prep shared by every attend CTA. Explicit _rn intrinsics are never contracted or
// reassociated, and the xor butterfly leaves the same sum in every lane, so every CTA that needs a (token, head) row
// computes bit-identical E4M3 bytes. Lane holds dims 2 lane, 2 lane + 1.
__device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float2 rms_rope_rn(float2 x, bool rope, float s, float c) {
  const float ss = warp_sum_rn(__fmaf_rn(x.x, x.x, __fmul_rn(x.y, x.y)));
  const float r = rsqrtf(__fmaf_rn(ss, 1.f / 64.f, RMS_EPS));
  x = make_float2(__fmul_rn(x.x, r), __fmul_rn(x.y, r));
  if (rope) x = make_float2(__fmaf_rn(x.x, c, -__fmul_rn(x.y, s)), __fmaf_rn(x.x, s, __fmul_rn(x.y, c)));
  return x;
}
__device__ __forceinline__ uint16_t q_e4m3(uint32_t raw, bool rope, float s, float c) {  // query: no scale
  const float2 x = rms_rope_rn(__bfloat1622float2(*(const __nv_bfloat162*)&raw), rope, s, c);
  return f2_to_e4m3x2(x.x, x.y);
}
__device__ __forceinline__ uint16_t kv_e4m3(uint32_t raw, bool key, bool rope, float s, float c, float inv_scale) {
  float2 x = __bfloat1622float2(*(const __nv_bfloat162*)&raw);
  if (key) x = rms_rope_rn(x, rope, s, c);
  return f2_to_e4m3x2(__fmul_rn(x.x, inv_scale), __fmul_rn(x.y, inv_scale));
}

// ---------------------------------------------------------------------------------------------------
// prep: one warp per (token, head row): Hq query rows, then Hkv key rows, then Hkv value rows.
template <int XS = 0>
__global__ void __launch_bounds__(256) prep_kernel(const Params p_) {
  Params tmp_;
  const Params& p = specref<XS>(p_, tmp_);
  pdl_trigger();
  const int lane = threadIdx.x & 31;
  const int rows = p.Hq + 2 * p.Hkv;
  const int gw = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (gw >= p.B * p.L * rows) return;
  const int tok = gw / rows, h = gw % rows;
  const int pos = p.seq_lens[tok / p.L] + tok % p.L;
  const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
  float2 x = __bfloat1622float2(*(const __nv_bfloat162*)(p.qkv + (size_t)tok * W + h * 64 + 2 * lane));
  if (h < p.Hq + p.Hkv) {  // queries and keys: RMSNorm, RoPE on sliding layers
    const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + RMS_EPS);
    x.x *= r;
    x.y *= r;
    if (p.window) {
      float s, c;
      sincosf((float)pos * p.inv_freq[lane], &s, &c);
      x = make_float2(x.x * c - x.y * s, x.x * s + x.y * c);
    }
  }
  if (h < p.Hq) {
    *(uint16_t*)(p.q8 + ((size_t)tok * p.Hq + h) * 64 + 2 * lane) = f2_to_e4m3x2(x.x, x.y);
  } else {
    const bool key = h < p.Hq + p.Hkv;
    const int kh = h - p.Hq - (key ? 0 : p.Hkv);
    const float sc = 1.f / *(key ? p.k_scale : p.v_scale);
    uint8_t* dst = (key ? p.k_cache : p.v_cache) + (size_t)p.cache_loc[tok] * p.Hkv * 64 + kh * 64;
    *(uint16_t*)(dst + 2 * lane) = f2_to_e4m3x2(x.x * sc, x.y * sc);
  }
}

// ---------------------------------------------------------------------------------------------------
// Warp layout: 2 KV heads x WT key slices x WQ query-row groups. Decode splits a tile's keys across
// warps; verify gives each warp all of a tile's keys for 16 query rows, so O isn't duplicated.
__host__ __device__ constexpr int warps_q(int LT) { return LT == 1 ? 1 : LT / 2; }
__host__ __device__ constexpr int warps_t(int LT, int T) { return LT == 1 ? T / 32 : 1; }
// Stages (FP8 K|V rows), queries, row stats, and for verify the tile's K and V converted to f16.
template <int LT, int T>
__host__ __device__ constexpr int smem_bytes(int NST) {
  return NST * T * 256 + 2 * 8 * LT * 64 + warps_t(LT, T) * 16 * LT * 2 * 4 + (LT == 1 ? 0 : T * 256 + 16384);
}

// Key tiles per request and their prefix sums over the batch, in shared memory (pre[0..B]).
template <int T>
__device__ __forceinline__ void tile_prefix(const Params& p, int* pre) {
  const int lane = threadIdx.x & 31;
  if (threadIdx.x < 32) {
    int carry = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + lane;
      int n = 0;
      if (b < p.B) {
        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - p.window + 1) : 0;
        n = (seq + p.L - lo + T - 1) / T;
      }
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (b < p.B) pre[b + 1] = carry + x;
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) pre[0] = 0;
  }
  __syncthreads();
}

// The CTA (of N over TT tiles) whose range holds global tile x.
__device__ __forceinline__ int owner(int x, int N, int TT) { return (int)(((unsigned)(x + 1) * N - 1) / (unsigned)TT); }

// Attends request b's key tiles [t0, t1) (of ntiles) for head pair hp. A segment covering the whole
// request finishes its rows; otherwise it writes a partial to `slot`. `first` is the CTA's first
// segment: only it overlaps the prep kernel, so only it defers the block's new rows.
// CL: the CTA is one rank of a cluster that owns the request. The cluster does its own prep (rows
// spread over ranks, shared through distributed shared memory) and reduces the ranks' partials itself.
// FR (x23 / exp27, LT == 1 only): no prep kernel. The CTA computes its own queries from qkv, and the CTA whose
// range ends at the request's last tile (it holds position seq, the only new key) writes the new K/V row.
template <int LT, int T, int NST, bool CL = false, bool FR = false, int FZU = 0>
__device__ __forceinline__ void attn_segment(const Params& p, uint8_t* smem, int b, int hp, int t0, int t1,
                                             int ntiles, int slot, bool first, int fzs = 0, int fzslot0 = 0) {
  constexpr int QR = 8 * LT;                       // query rows per KV head: token-major, head-minor
  constexpr int PR = 2 * QR;                       // rows per head pair
  constexpr int WQ = warps_q(LT);
  constexpr int MTW = LT == 1 ? 1 : QR / 16 / WQ;  // 16-row m-tiles per warp
  constexpr int HALVES = LT == 1 ? 1 : 2;          // live 8-row halves of an m-tile
  constexpr int WT = warps_t(LT, T);
  constexpr int NW = 2 * WT * WQ;
  constexpr int NT = NW * 32;
  constexpr int STAGE = T * 256;                   // K rows then V rows, 128 bytes each (two KV heads)
  constexpr int KW = T / WT;                       // keys per warp per tile
  constexpr int NTN = KW / 8;                      // 8-key n-tiles of S
  constexpr int NKG = KW / 32;                     // 32-key groups of PV
  constexpr int NR = T * 8 / NT;                   // tile rows each thread gathers

  uint8_t* stages = smem;
  uint8_t* sQ = smem + NST * STAGE;                // [2][QR][64] e4m3
  float* sML = (float*)(sQ + 2 * QR * 64);         // [WT][PR][2]
  float* sO = (float*)stages;                      // [WT][PR][64], after the main loop

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const int kvh = w & 1, wt = (w >> 1) % WT, wq = (w >> 1) / WT;
  const int Lr = p.L, ps = p.page_size;
  const int seq = p.seq_lens[b];
  const int hi = seq + Lr;
  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
  const size_t row_bytes = (size_t)p.Hkv * 64;
  const int* pt = p.page_table + (size_t)b * p.max_pages;

  // Each thread gathers 16-byte chunk (tid & 7) of NR key rows and the same value rows per tile.
  // Physical rows are looked up one tile ahead so the page table's latency hides behind compute.
  // Row codes: >= 0 cache row, -1 past the block's end (zero-filled).
  auto lookup = [&](int tile, int (&rows)[NR]) {
    const int base = lo + tile * T;
#pragma unroll
    for (int k = 0; k < NR; ++k) {
      const int kp = base + (tid >> 3) + k * (NT / 8);
      rows[k] = kp < hi ? (ps == 1 ? pt[kp] : pt[kp / ps] * ps + kp % ps) : -1;
    }
  };
  // defer: skip the block's new rows (positions >= seq), which prep may still be writing.
  auto issue = [&](int stage, int tile, const int (&rows)[NR], bool defer) {
    uint8_t* st = stages + stage * STAGE;
    const int c = tid & 7;
    const int base = lo + tile * T;
#pragma unroll
    for (int k = 0; k < NR; ++k) {
      const int r = (tid >> 3) + k * (NT / 8);
      if (defer && base + r >= seq && rows[k] >= 0) continue;
      const bool valid = rows[k] >= 0;
      const size_t off = valid ? (size_t)rows[k] * row_bytes + hp * 128 + c * 16 : 0;
      cp_async16(st + swz(r, c), p.k_cache + off, valid);
      cp_async16(st + T * 128 + swz(r, c), p.v_cache + off, valid);
    }
  };
  uint8_t* sNew = smem + smem_bytes<LT, T>(NST);  // CL: the block's new rows [LT][K pair | V pair]
  auto fill_new = [&](int tile, int stage) {
    const int base = lo + tile * T;
    uint8_t* st = stages + stage * STAGE;
    for (int idx = tid; idx < Lr * 16; idx += NT) {
      const int j = idx >> 4, kv = (idx >> 3) & 1, c = idx & 7;
      const int r = seq + j - base;
      if (r >= 0 && r < T)
        *(uint4*)(st + kv * T * 128 + swz(r, c)) = *(const uint4*)(sNew + j * 256 + kv * 128 + c * 16);
    }
  };

  static_assert(!FR || (LT == 1 && NW == 4 && !CL), "FR: decode, 4 warps");
  const bool own_new = FR && t1 == ntiles;  // LT == 1: the only new key, seq, is in the request's last tile
  uint32_t qraw[4] = {0u, 0u, 0u, 0u}, kvraw = 0u;
  int64_t crow = 0;
  float fr = 0.f;
  if constexpr (FR) {  // raw loads in flight together with the page-table lookups below
    const uint32_t* src = (const uint32_t*)(p.qkv + (size_t)b * ((2 * p.Hq + 2 * p.Hkv) * 64)) + lane;
#pragma unroll
    for (int u = 0; u < 4; ++u) qraw[u] = src[(16 * hp + w + 4 * u) * 32];  // pair-local q head w + 4u
    if (p.window) fr = p.inv_freq[lane];
    if (own_new) {  // warp w: K0, K1, V0, V1 of this pair
      kvraw = src[((w >> 1) ? p.Hq + p.Hkv : p.Hq) * 32 + (2 * hp + (w & 1)) * 32];
      crow = p.cache_loc[b];
    }
  }
  int rows0[NST - 1][NR];
#pragma unroll
  for (int i = 0; i < NST - 1; ++i)
    if (t0 + i < t1) lookup(t0 + i, rows0[i]);
#pragma unroll
  for (int i = 0; i < NST - 1; ++i) {
    if (t0 + i < t1) issue(i, t0 + i, rows0[i], CL || (FR ? own_new : first));  // CL: this kernel writes the new rows itself
    cp_commit();
  }
  int nrows[NR];
  if (t0 + NST - 1 < t1) lookup(t0 + NST - 1, nrows);

  if constexpr (CL) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), rank = (int)cl.block_rank();
    const float ks = 1.f / *p.k_scale, vs = 1.f / *p.v_scale;
    const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
    const float* rope = p.window ? p.inv_freq : nullptr;
    // 16 L query rows then 4 L new K/V rows of this pair, spread over the cluster's warps.
    for (int x = rank * NW + w; x < 20 * Lr; x += C * NW) {
      const int j = x < 16 * Lr ? x >> 4 : (x - 16 * Lr) >> 2;
      const size_t tok = (size_t)(b * Lr + j) * W;
      if (x < 16 * Lr) {
        const int hh = x & 15;
        const float2 q = norm_rope(
            __bfloat1622float2(*(const __nv_bfloat162*)(p.qkv + tok + (16 * hp + hh) * 64 + 2 * lane)), rope, lane, seq + j);
        const uint16_t v = f2_to_e4m3x2(q.x, q.y);
        uint8_t* dst = sQ + ((hh >> 3) * QR + j * 8 + (hh & 7)) * 64 + 2 * lane;
        for (int k = 0; k < C; ++k) *(uint16_t*)cl.map_shared_rank(dst, k) = v;
      } else {
        const int y = x - 16 * Lr, kv = (y >> 1) & 1, kh = y & 1;
        float2 v2 = __bfloat1622float2(
            *(const __nv_bfloat162*)(p.qkv + tok + (kv ? p.Hq + p.Hkv : p.Hq) * 64 + (2 * hp + kh) * 64 + 2 * lane));
        if (!kv) v2 = norm_rope(v2, rope, lane, seq + j);
        const float sc = kv ? vs : ks;
        const uint16_t v = f2_to_e4m3x2(v2.x * sc, v2.y * sc);
        *(uint16_t*)((kv ? p.v_cache : p.k_cache) + (size_t)p.cache_loc[b * Lr + j] * row_bytes + hp * 128 + kh * 64 +
                     2 * lane) = v;
        uint8_t* dst = sNew + j * 256 + kv * 128 + kh * 64 + 2 * lane;
        for (int k = 0; k < C; ++k) *(uint16_t*)cl.map_shared_rank(dst, k) = v;
      }
    }
    for (int idx = tid; idx < 2 * QR * 4; idx += NT) {  // padding query rows (tokens past L)
      const int row = idx >> 2, r = row % QR;
      if ((r >> 3) >= Lr) *(uint4*)(sQ + row * 64 + (idx & 3) * 16) = make_uint4(0, 0, 0, 0);
    }
    cl.sync();
#pragma unroll
    for (int i = 0; i < NST - 1; ++i)
      if (t0 + i < t1) fill_new(t0 + i, i);
  } else if constexpr (FR) {
    float s = 0.f, c = 1.f;
    if (p.window) sincosf((float)seq * fr, &s, &c);
#pragma unroll
    for (int u = 0; u < 4; ++u)  // sQ row = pair-local head (QR = 8, token 0)
      *(uint16_t*)(sQ + (w + 4 * u) * 64 + 2 * lane) = q_e4m3(qraw[u], p.window != 0, s, c);
    if (own_new) {
      const int kv = w >> 1, kh = w & 1;
      const uint16_t e = kv_e4m3(kvraw, !kv, !kv && p.window, s, c, 1.f / *(kv ? p.v_scale : p.k_scale));
      *(uint16_t*)((kv ? p.v_cache : p.k_cache) + (size_t)crow * row_bytes + hp * 128 + kh * 64 + 2 * lane) = e;
      const int tn = ntiles - 1 - t0;  // CTA-relative tile of the new key
      if (tn < NST - 1) {              // a prologue tile: its cp.async skipped this row, so fill it from registers
        const int r = seq - (lo + (ntiles - 1) * T);
        *(uint16_t*)(stages + tn * STAGE + kv * T * 128 + swz(r, kh * 4 + (lane >> 3)) + (lane & 7) * 2) = e;
      }
      // A main-loop tile reloads the row from the cache with cp.async after the __syncthreads below (its own write).
    }
  } else {
  if (first) pdl_wait();  // prep's queries and cache rows are visible from here on
  // Queries of this head pair: [kvh][j * 8 + head][64].
  for (int idx = tid; idx < 2 * QR * 4; idx += NT) {
    const int row = idx >> 2, c = idx & 3;
    const int kh = row / QR, r = row % QR, j = r >> 3;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (j < Lr) v = *(const uint4*)(p.q8 + ((size_t)(b * Lr + j) * p.Hq + 16 * hp + kh * 8 + (r & 7)) * 64 + c * 16);
    *(uint4*)(sQ + row * 64 + c * 16) = v;
  }
  if (first) {  // the deferred new rows of the prologue tiles
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) {
      if (t0 + i >= t1) continue;
      const int base = lo + (t0 + i) * T;
      uint8_t* st = stages + i * STAGE;
      const int c = tid & 7;
#pragma unroll
      for (int k = 0; k < NR; ++k) {
        const int r = (tid >> 3) + k * (NT / 8);
        if (base + r < seq || rows0[i][k] < 0) continue;
        const size_t off = (size_t)rows0[i][k] * row_bytes + hp * 128 + c * 16;
        *(uint4*)(st + swz(r, c)) = *(const uint4*)(p.k_cache + off);
        *(uint4*)(st + T * 128 + swz(r, c)) = *(const uint4*)(p.v_cache + off);
      }
    }
  }
  }
  __syncthreads();

  if constexpr (LT == 1) {
  // Query fragments (A of S = Q K^T): row g / g+8 of each m-tile, k = 4t.. (+16).
  uint32_t qa[MTW][2][4];
#pragma unroll
  for (int i = 0; i < MTW; ++i) {
    const int r0 = (wq * MTW + i) * 16 + g;
    const uint8_t* q0 = sQ + (kvh * QR + r0) * 64;
    const uint8_t* q1 = q0 + 8 * 64;
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      qa[i][kc][0] = *(const uint32_t*)(q0 + kc * 32 + 4 * t);
      qa[i][kc][2] = *(const uint32_t*)(q0 + kc * 32 + 16 + 4 * t);
      qa[i][kc][1] = LT == 1 ? 0u : *(const uint32_t*)(q1 + kc * 32 + 4 * t);
      qa[i][kc][3] = LT == 1 ? 0u : *(const uint32_t*)(q1 + kc * 32 + 16 + 4 * t);
    }
  }

  const float scale = p.scale_log2 * *p.k_scale;
  float m_run[MTW][2], l_run[MTW][2];
  float oacc[4][MTW * HALVES][4];
#pragma unroll
  for (int i = 0; i < MTW; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) m_run[i][h] = -INFINITY, l_run[i][h] = 0.f;
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int n = 0; n < MTW * HALVES; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) oacc[a][n][e] = 0.f;

  // Every fragment row a lane reads has a fixed (row & 7), so its swizzled offsets are per-lane
  // constants plus compile-time row offsets. K: row g, chunk kvh*4 + 2kc + half, word t.
  // V: row 2t+e, chunk kvh*4 + 2db + (g >> 2), word g & 3.
  int koff[2][2], voff[2][2];
#pragma unroll
  for (int x = 0; x < 2; ++x)
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      koff[x][y] = g * 128 + (((kvh * 4 + 2 * x + y) ^ g) << 4) + 4 * t;
      const int r = 2 * t + y;
      voff[x][y] = r * 128 + (((kvh * 4 + 2 * x + (g >> 2)) ^ (r & 7)) << 4) + (g & 3) * 4;
    }

  int cur = 0;  // stage of tile `it`
  for (int it = t0; it < t1; ++it) {
    cp_wait<NST - 2>();
    __syncthreads();
    {
      const int nxt = it + NST - 1;
      const int nst = cur == 0 ? NST - 1 : cur - 1;
      if (nxt < t1) {
        issue(nst, nxt, nrows, CL);
        if (CL) fill_new(nxt, nst);
      }
      cp_commit();
      if (nxt + 1 < t1) lookup(nxt + 1, nrows);
    }
    const uint8_t* sk = stages + cur * STAGE + wt * KW * 128;
    const uint8_t* sv = sk + T * 128;
    cur = cur == NST - 1 ? 0 : cur + 1;
    const int tbase = lo + it * T;

    // S = Q K^T over this warp's KW keys.
    float sc[MTW][NTN][4];
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
      for (int nt = 0; nt < NTN; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[i][nt][e] = 0.f;
#pragma unroll
    for (int nt = 0; nt < NTN; ++nt)
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        const uint32_t b0 = *(const uint32_t*)(sk + nt * 1024 + koff[kc][0]);
        const uint32_t b1 = *(const uint32_t*)(sk + nt * 1024 + koff[kc][1]);
#pragma unroll
        for (int i = 0; i < MTW; ++i) mma_e4m3(sc[i][nt], qa[i][kc], b0, b1);
      }
    if (!(tbase + T - 1 <= seq && (!p.window || tbase >= hi - p.window))) {
      const int base = tbase + wt * KW;
#pragma unroll
      for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int h = 0; h < HALVES; ++h) {
          const int j = LT == 1 ? 0 : 2 * (wq * MTW + i) + h;
          const int qp = seq + j;
#pragma unroll
          for (int nt = 0; nt < NTN; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int kp = base + nt * 8 + 2 * t + e;
              const bool ok = j < Lr && kp <= qp && (!p.window || kp > qp - p.window);
              if (!ok) sc[i][nt][2 * h + e] = -INFINITY;
            }
        }
    }

    // Online softmax per query row. P is kept as 256 * exp2(s - m) (the 256 folded into the exponent;
    // it cancels in O / l) and rounded to E4M3 straight into PV B-fragments.
    uint32_t pb[MTW * HALVES][NKG][2];
    float alpha[MTW][2];
    bool moved = false;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
      for (int h = 0; h < HALVES; ++h) {
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NTN; ++nt) mx = fmaxf(mx, fmaxf(sc[i][nt][2 * h], sc[i][nt][2 * h + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run[i][h], mx * scale);
        const float m_use = m_new == -INFINITY ? 0.f : m_new;
        moved |= m_new != m_run[i][h];
        alpha[i][h] = ex2(m_run[i][h] - m_use);
        m_run[i][h] = m_new;
        const float m8 = m_use - 8.f;
        float sum = 0.f;
        const int n = i * HALVES + h;
#pragma unroll
        for (int kg = 0; kg < NKG; ++kg)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int nt = kg * 4 + hf * 2;
            const float p0 = ex2(fmaf(sc[i][nt][2 * h], scale, -m8));
            const float p1 = ex2(fmaf(sc[i][nt][2 * h + 1], scale, -m8));
            const float p2 = ex2(fmaf(sc[i][nt + 1][2 * h], scale, -m8));
            const float p3 = ex2(fmaf(sc[i][nt + 1][2 * h + 1], scale, -m8));
            sum += (p0 + p1) + (p2 + p3);
            pb[n][kg][hf] = (uint32_t)p_to_e4m3x2(p0, p1) | ((uint32_t)p_to_e4m3x2(p2, p3) << 16);
          }
        l_run[i][h] = l_run[i][h] * alpha[i][h] + sum;
      }
    // Rescale O only when some row's max moved (rare once a long context has warmed up).
    if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
      for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int h = 0; h < HALVES; ++h) {
          // O^T columns 2t, 2t+1 of this n-tile are query rows held by lanes 8t and 8t+4.
          const float a_lo = __shfl_sync(0xffffffffu, alpha[i][h], 8 * t);
          const float a_hi = __shfl_sync(0xffffffffu, alpha[i][h], 8 * t + 4);
          const int n = i * HALVES + h;
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            oacc[a][n][0] *= a_lo;
            oacc[a][n][1] *= a_hi;
            oacc[a][n][2] *= a_lo;
            oacc[a][n][3] *= a_hi;
          }
        }
    }

    // O^T += V^T P^T. Key k = 4t+j of a 16-key group is key {2t, 2t+1, 8+2t, 9+2t}[j], matching the
    // S fragments; V words are transposed 4x4 bytes so A row g / g+8 is dim db+4g+2pp / +1.
#pragma unroll
    for (int kg = 0; kg < NKG; ++kg)
#pragma unroll
      for (int db = 0; db < 2; ++db) {
        uint32_t R[2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const uint8_t* v = sv + kg * 4096 + hf * 2048;
          const uint32_t W0 = *(const uint32_t*)(v + voff[db][0]);
          const uint32_t W1 = *(const uint32_t*)(v + voff[db][1]);
          const uint32_t W2 = *(const uint32_t*)(v + 1024 + voff[db][0]);
          const uint32_t W3 = *(const uint32_t*)(v + 1024 + voff[db][1]);
          const uint32_t x0 = prmt(W0, W1, 0x5140), x1 = prmt(W2, W3, 0x5140);
          const uint32_t x2 = prmt(W0, W1, 0x7362), x3 = prmt(W2, W3, 0x7362);
          R[hf][0] = prmt(x0, x1, 0x5410);
          R[hf][1] = prmt(x0, x1, 0x7632);
          R[hf][2] = prmt(x2, x3, 0x5410);
          R[hf][3] = prmt(x2, x3, 0x7632);
        }
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const uint32_t va[4] = {R[0][2 * pp], R[0][2 * pp + 1], R[1][2 * pp], R[1][2 * pp + 1]};
#pragma unroll
          for (int n = 0; n < MTW * HALVES; ++n) mma_e4m3(oacc[db * 2 + pp][n], va, pb[n][kg][0], pb[n][kg][1]);
        }
      }
  }
  cp_wait<0>();
  __syncthreads();

  // Per-CTA merge of the WT key slices through shared memory.
#pragma unroll
  for (int i = 0; i < MTW; ++i)
#pragma unroll
    for (int h = 0; h < HALVES; ++h) {
      float l = l_run[i][h];
      l += __shfl_xor_sync(0xffffffffu, l, 1);
      l += __shfl_xor_sync(0xffffffffu, l, 2);
      const int pr = kvh * QR + (wq * MTW + i) * 16 + h * 8 + g;
      if (t == 0) {
        sML[(wt * PR + pr) * 2] = m_run[i][h];
        sML[(wt * PR + pr) * 2 + 1] = l;
      }
      const int n = i * HALVES + h;
      const int prc = kvh * QR + (wq * MTW + i) * 16 + h * 8 + 2 * t;
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        const int d = (a >> 1) * 32 + 4 * g + 2 * (a & 1);
        float* o = sO + (size_t)(wt * PR + prc) * 64;
        o[d] = oacc[a][n][0];
        o[64 + d] = oacc[a][n][1];
        o[d + 1] = oacc[a][n][2];
        o[64 + d + 1] = oacc[a][n][3];
      }
    }
  __syncthreads();

  } else {
  // Verify with wgmma: warpgroup kvh owns KV head kvh's 64 query rows (one m64 tile); its warp wq holds
  // rows wq*16 .. +15, i.e. tokens 2wq and 2wq+1. S = Q K^T is native FP8 wgmma straight from the
  // gathered stage (128-byte K rows, both heads, already 128-byte swizzled); head kvh uses k-steps over its
  // 64 bytes. P V runs in f16 against Vt16[head][dim][64 keys], converted once per tile.
  uint8_t* Vt16 = (uint8_t*)(sML + WT * PR * 2);  // 1024-byte aligned
  uint8_t* QA = Vt16 + 2 * 64 * 128;              // [head][64 rows][128 bytes]: the head's dims at 64 * head
  const int kvh2 = w >> 2, wq2 = w & 3, tok0 = 2 * wq2;
  for (int idx = tid; idx < 2 * 64 * 4; idx += NT) {  // queries: head, row, 16-byte chunk
    const int row = idx >> 2, c = idx & 3, h = row >> 6, r = row & 63;
    *(uint4*)(QA + row * 128 + (((4 * h + c) ^ (r & 7)) << 4)) = *(const uint4*)(sQ + row * 64 + c * 16);
  }
  fence_async_smem();
  const uint64_t dq = desc_sw128(QA + kvh2 * 8192) + 4 * kvh2, dv = desc_sw128(Vt16 + kvh2 * 8192);

  const float scale = p.scale_log2 * *p.k_scale;
  float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
  float oacc[32];
#pragma unroll
  for (int e = 0; e < 32; ++e) oacc[e] = 0.f;

  int cur = 0;
  for (int it = t0; it < t1; ++it) {
    cp_wait<NST - 2>();
    __syncthreads();
    {
      const int nxt = it + NST - 1;
      const int nst = cur == 0 ? NST - 1 : cur - 1;
      if (nxt < t1) {
        issue(nst, nxt, nrows, CL);
        if (CL) fill_new(nxt, nst);
      }
      cp_commit();
      if (nxt + 1 < t1) lookup(nxt + 1, nrows);
    }
    {
      const uint8_t* st = stages + cur * STAGE;
      // V transposed: keys 2kp, 2kp+1 x 8 dims -> 8 f16 pairs along keys.
#pragma unroll
      for (int k = 0; k < (2 * 32 * 8) / NT; ++k) {
        const int idx = tid + k * NT, h = idx >> 8, kp = (idx >> 3) & 31, c = idx & 7;
        const uint8_t* sv = st + T * 128;
        const int off = ((h * 4 + (c >> 1)) << 4) + (c & 1) * 8;
        const int r0 = 2 * kp, r1 = r0 + 1;
        const uint2 x0 = *(const uint2*)(sv + r0 * 128 + (off ^ ((r0 & 7) << 4)));
        const uint2 x1 = *(const uint2*)(sv + r1 * 128 + (off ^ ((r1 & 7) << 4)));
        const uint32_t a[4] = {e4m3x2_to_h2((uint16_t)x0.x), cvhi8(x0.x),
                               e4m3x2_to_h2((uint16_t)x0.y), cvhi8(x0.y)};
        const uint32_t bb[4] = {e4m3x2_to_h2((uint16_t)x1.x), cvhi8(x1.x),
                                e4m3x2_to_h2((uint16_t)x1.y), cvhi8(x1.y)};
        uint8_t* vt = Vt16 + h * 8192;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int d0 = 8 * c + 2 * i, d1 = d0 + 1;
          *(uint32_t*)(vt + d0 * 128 + (((kp >> 2) ^ (d0 & 7)) << 4) + (kp & 3) * 4) = prmt(a[i], bb[i], 0x5410);
          *(uint32_t*)(vt + d1 * 128 + (((kp >> 2) ^ (d1 & 7)) << 4) + (kp & 3) * 4) = prmt(a[i], bb[i], 0x7632);
        }
      }
    }
    fence_async_smem();
    const uint64_t dk = desc_sw128(stages + cur * STAGE) + 4 * kvh2;
    cur = cur == NST - 1 ? 0 : cur + 1;
    __syncthreads();
    const int tbase = lo + it * T;

    float sc[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) sc[e] = 0.f;
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) wgmma_e4m3_ss(sc, dq + 2 * ks, dk + 2 * ks);
    wg_commit();
    wg_wait0();

    if (!(tbase + T - 1 <= seq && (!p.window || tbase >= hi - p.window))) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = tok0 + h, qp = seq + j;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kp = tbase + nt * 8 + 2 * t + e;
            if (!(j < Lr && kp <= qp && (!p.window || kp > qp - p.window))) sc[4 * nt + 2 * h + e] = -INFINITY;
          }
      }
    }
    float alpha[2];
    bool moved = false;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) mx = fmaxf(mx, fmaxf(sc[4 * nt + 2 * h], sc[4 * nt + 2 * h + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float m_new = fmaxf(m_run[h], mx * scale);
      const float m_use = m_new == -INFINITY ? 0.f : m_new;
      moved |= m_new != m_run[h];
      alpha[h] = ex2(m_run[h] - m_use);
      m_run[h] = m_new;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const float p0 = ex2(fmaf(sc[4 * nt + 2 * h], scale, -m_use));
        const float p1 = ex2(fmaf(sc[4 * nt + 2 * h + 1], scale, -m_use));
        sc[4 * nt + 2 * h] = p0;
        sc[4 * nt + 2 * h + 1] = p1;
        s0 += p0;
        s1 += p1;
      }
      l_run[h] = l_run[h] * alpha[h] + (s0 + s1);
    }
    if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        oacc[4 * nt] *= alpha[0];
        oacc[4 * nt + 1] *= alpha[0];
        oacc[4 * nt + 2] *= alpha[1];
        oacc[4 * nt + 3] *= alpha[1];
      }
    }
    uint32_t pa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pa[ks][0] = f2_to_h2(sc[8 * ks], sc[8 * ks + 1]);
      pa[ks][1] = f2_to_h2(sc[8 * ks + 2], sc[8 * ks + 3]);
      pa[ks][2] = f2_to_h2(sc[8 * ks + 4], sc[8 * ks + 5]);
      pa[ks][3] = f2_to_h2(sc[8 * ks + 6], sc[8 * ks + 7]);
    }
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_rs(oacc, pa[ks], dv + 2 * ks);
    wg_commit();
    wg_wait0();
  }
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float l = l_run[h];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const int pr = kvh2 * QR + wq2 * 16 + h * 8 + g;
    if (t == 0) {
      sML[pr * 2] = m_run[h];
      sML[pr * 2 + 1] = l;
    }
    float* o = sO + (size_t)pr * 64;
#pragma unroll
    for (int n = 0; n < 8; ++n) *(float2*)(o + n * 8 + 2 * t) = make_float2(oacc[4 * n + 2 * h], oacc[4 * n + 2 * h + 1]);
  }
  __syncthreads();
  }

  if constexpr (CL) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), rank = (int)cl.block_rank();
    // Merge the WT key slices into slice 0 of sO, row stats into sMLc.
    float* sMLc = (float*)sNew;
    for (int idx = tid; idx < PR * 64; idx += NT) {
      const int pr = idx >> 6, d = idx & 63;
      float M = -INFINITY;
#pragma unroll
      for (int k = 0; k < WT; ++k) M = fmaxf(M, sML[(k * PR + pr) * 2]);
      const float Mu = M == -INFINITY ? 0.f : M;
      float o = 0.f, l = 0.f;
#pragma unroll
      for (int k = 0; k < WT; ++k) {
        const float e = ex2(sML[(k * PR + pr) * 2] - Mu);
        o += e * sO[(size_t)(k * PR + pr) * 64 + d];
        l += e * sML[(k * PR + pr) * 2 + 1];
      }
      sO[pr * 64 + d] = o;
      if (d == 0) {
        sMLc[pr * 2] = M;
        sMLc[pr * 2 + 1] = l;
      }
    }
    cl.sync();
    const float vsc = *p.v_scale;
    const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
    for (int pr = rank * NW + w; pr < PR; pr += C * NW) {
      const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
      if (j >= Lr) continue;
      float mk = -INFINITY;
      if (lane < C) mk = ((const float*)cl.map_shared_rank(sMLc, lane))[pr * 2];
      float M = mk;
#pragma unroll
      for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      if (M == -INFINITY) M = 0.f;
      float l = 0.f;
      float2 o = make_float2(0.f, 0.f);
      for (int k = 0; k < C; ++k) {
        const float* rml = (const float*)cl.map_shared_rank(sMLc, k);
        const float e = ex2(rml[pr * 2] - M);
        const float2 v = *(const float2*)((const float*)cl.map_shared_rank(sO, k) + pr * 64 + 2 * lane);
        l += e * rml[pr * 2 + 1];
        o.x += e * v.x;
        o.y += e * v.y;
      }
      const float inv = l > 0.f ? vsc / l : 0.f;
      const float2 a = make_float2(o.x * inv, o.y * inv);
      const float rr = rsqrtf(warp_sum(a.x * a.x + a.y * a.y) * (1.f / 64.f) + RMS_EPS);
      const size_t tok = (size_t)(b * Lr + j);
      const float2 gt = __bfloat1622float2(
          *(const __nv_bfloat162*)(p.qkv + tok * W + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 2 * lane));
      const float g0 = 1.f / (1.f + __expf(-gt.x)), g1 = 1.f / (1.f + __expf(-gt.y));
      *(__nv_bfloat162*)(p.out + tok * p.Hq * 64 + head * 64 + 2 * lane) =
          __floats2bfloat162_rn(a.x * rr * g0, a.y * rr * g1);
    }
    cl.sync();  // peers may still be reading this CTA's shared memory
    return;
  }

  if (t0 == 0 && t1 == ntiles) {  // the whole request: RMSNorm x sigmoid(gate), one warp per row
    const float vsc = *p.v_scale;
    const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
    for (int pr = w; pr < PR; pr += NW) {
      const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
      if (j >= Lr) continue;
      float M = -INFINITY;
#pragma unroll
      for (int k = 0; k < WT; ++k) M = fmaxf(M, sML[(k * PR + pr) * 2]);
      if (M == -INFINITY) M = 0.f;
      float l = 0.f;
      float2 o = make_float2(0.f, 0.f);
#pragma unroll
      for (int k = 0; k < WT; ++k) {
        const float e = ex2(sML[(k * PR + pr) * 2] - M);
        l += e * sML[(k * PR + pr) * 2 + 1];
        const float2 v = *(const float2*)(sO + (size_t)(k * PR + pr) * 64 + 2 * lane);
        o.x += e * v.x;
        o.y += e * v.y;
      }
      const float inv = l > 0.f ? vsc / l : 0.f;
      const float2 a = make_float2(o.x * inv, o.y * inv);
      const float rr = rsqrtf(warp_sum(a.x * a.x + a.y * a.y) * (1.f / 64.f) + RMS_EPS);
      const size_t tok = (size_t)(b * Lr + j);
      const float2 gt = __bfloat1622float2(
          *(const __nv_bfloat162*)(p.qkv + tok * W + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 2 * lane));
      const float g0 = 1.f / (1.f + __expf(-gt.x)), g1 = 1.f / (1.f + __expf(-gt.y));
      *(__nv_bfloat162*)(p.out + tok * p.Hq * 64 + head * 64 + 2 * lane) =
          __floats2bfloat162_rn(a.x * rr * g0, a.y * rr * g1);
    }
    return;
  }

  // This segment's partial (unnormalized O, m, l).
  for (int idx = tid; idx < PR * 16; idx += NT) {
    const int pr = idx >> 4, d4 = idx & 15;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < WT; ++k) M = fmaxf(M, sML[(k * PR + pr) * 2]);
    const float Mu = M == -INFINITY ? 0.f : M;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float l = 0.f;
#pragma unroll
    for (int k = 0; k < WT; ++k) {
      const float e = ex2(sML[(k * PR + pr) * 2] - Mu);
      const float4 v = *(const float4*)(sO + (size_t)(k * PR + pr) * 64 + 4 * d4);
      o.x += e * v.x;
      o.y += e * v.y;
      o.z += e * v.z;
      o.w += e * v.w;
      l += e * sML[(k * PR + pr) * 2 + 1];
    }
    const size_t at = (size_t)slot * PR + pr;
    __stcg((float4*)(p.part_o + at * 64) + d4, o);
    if (d4 == 0) __stcg((float2*)(p.part_ml + at * 2), make_float2(M, l));
  }
  if constexpr (FZU > 0) {  // att_e2e: one node. The last KD of the request's fzs arrivals merge its rows (the former combine).
    static_assert(LT == 1 && !CL && NT == 128, "FZ attend: decode, 128 threads");
    constexpr int SLM = 8;
    __shared__ unsigned sRv;
    unsigned long long* const word = p.ctr + 16 + hp * 64 + b;
    const unsigned S = (unsigned)fzs, KD = min(S, (unsigned)PR);
    const unsigned tk = rv_arrive<NT>(word, S, &sRv, 1);
    if (tk >= S - KD) {
      const unsigned e = tk - (S - KD);
      uint2 graw;
      float vsc;
      merge_gate<SLM, NT>(p, (int)e, b, hp, QR, graw, vsc);  // inputs no one writes: loaded before the wait
      unsigned long long od = 0;
      rv_wait<NT>(word, S, tk, 1, od);
      for (int pr0 = (int)e;;) {
        merge_rows<SLM, FZU, NT>(p, (float4*)stages, (float2*)((uint8_t*)stages + 2048), 1, pr0, b, hp,
                                 (size_t)fzslot0 * PR, (int)S, QR, PR, graw, vsc);
        pr0 += (int)KD;
        if (pr0 >= PR) break;
        bsync(1, NT);  // every lane has finished reading the previous row's shared scratch
        merge_gate<SLM, NT>(p, pr0, b, hp, QR, graw, vsc);
      }
      rv_finish(word, KD, od);
    }
  }
}

// Grid (N, Hkv/2): CTA i attends global key tiles [i TT / N, (i+1) TT / N) of the batch's requests laid
// end to end, one segment per request it touches. Partial slots are i + b, unique per (CTA, request).
template <int LT, int T, int NST, int XS = 0, int FZU = 0>
__global__ void __launch_bounds__(2 * warps_t(LT, T) * warps_q(LT) * 32, LT == 1 ? 4 : 2)
attend_kernel(const Params p_) {
  Params tmp_;
  const Params& p = specref<XS>(p_, tmp_);
  extern __shared__ __align__(128) uint8_t smem[];
  int* pre = (int*)(smem + smem_bytes<LT, T>(NST));
  tile_prefix<T>(p, pre);
  // Partition over at most TT CTAs, so every CTA that owns a partial slot writes it.
  const int TT = pre[p.B];
  const int i = blockIdx.x, hp = blockIdx.y;
  constexpr int SN = XS ? Sp<XS>::N : 1;
  int N, gt, gend;
  if (XS != 0 && TT >= SN) {  // x26: the host's split (gridDim.x == SN <= TT): constant divisor
    N = SN;
    gt = (int)((long long)i * TT / SN);
    gend = (int)((long long)(i + 1) * TT / SN);
  } else {
    N = min((int)gridDim.x, TT);
    gt = i < N ? (int)((long long)i * TT / N) : TT;
    gend = i < N ? (int)((long long)(i + 1) * TT / N) : TT;
  }
  if (!(X27_FOLD && LT == 1) && gt >= gend) pdl_wait();  // an idle CTA still orders itself after prep (FR: none)
  pdl_trigger();  // let combine's CTAs launch and run their prologue now; its griddepcontrol.wait still waits for us
  int b = 0;
  bool first = true;
  while (gt < gend) {
    while (pre[b + 1] <= gt) ++b;
    const int t0 = gt - pre[b], t1 = min(gend, pre[b + 1]) - pre[b];
    int fzs = 0, fzslot0 = 0;
    if constexpr (FZU > 0) {  // a request split over several CTAs: arrivals = the CTAs that own its tiles (the combine's S)
      if (!(t0 == 0 && t1 == pre[b + 1] - pre[b])) {
        const int c0 = owner(pre[b], N, TT), c1 = owner(pre[b + 1] - 1, N, TT);
        fzs = c1 - c0 + 1;
        fzslot0 = hp * (N + p.B) + c0 + b;
      }
    }
    attn_segment<LT, T, NST, false, X27_FOLD && LT == 1, FZU>(p, smem, b, hp, t0, t1, pre[b + 1] - pre[b],
                                                              hp * (N + p.B) + i + b, first, fzs, fzslot0);
    first = false;
    gt = pre[b] + t1;
    __syncthreads();
  }
}

// Grid (C, B, Hkv/2) in clusters of C: the cluster owns request b's pair hp; rank r attends its share of
// the request's key tiles. Used for sliding windows, where one cluster covers a whole request.
template <int LT, int T, int NST>
__global__ void __launch_bounds__(2 * warps_t(LT, T) * warps_q(LT) * 32, LT == 1 ? 3 : 2)
attend_cluster_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  cg::cluster_group cl = cg::this_cluster();
  const int C = (int)cl.num_blocks(), rank = (int)cl.block_rank();
  const int b = blockIdx.y, hp = blockIdx.z;
  const int seq = p.seq_lens[b];
  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
  const int ntiles = (seq + p.L - lo + T - 1) / T;
  attn_segment<LT, T, NST, true>(p, smem, b, hp, rank * ntiles / C, (rank + 1) * ntiles / C, ntiles, 0, false);
}


// ---------------------------------------------------------------------------------------------------
}  // namespace fa
// fp8_pv_proposal.cuh: an FP8 P·V for verify_ws_kernel (attn_v19.cu), written by the prefill session as a proposal.
// It replaces the per-tile V^T e4m3->f16 conversion (attn_v19.cu L1057-1076) and the f16 PV wgmma_rs (L1140-1152).
// Nothing in attn_v19.cu is changed.
//
// What it does, per consumer warpgroup and 64-key tile:
//   1. vt_fp8_transpose(): the stage's V rows (e4m3, [64 keys][128 B], both kv heads, 128B-swizzled by swz())
//      become this warpgroup's V^T [64 dims][64 keys] e4m3 in a 64B-swizzled 4 KB buffer. Each warp does two
//      ldmatrix.x4, 8 prmt and 4 st.shared.b32 per ldmatrix: about 26 instructions per thread, against about
//      60 for the f16 conversion, with half the smem (4 KB instead of 8 KB).
//   2. pv_fp8(): P (the QK accumulator after the online-softmax exp, already scaled by 2^8, see below) is packed
//      to e4m3 A fragments straight from the accumulator registers (no shuffles). Then two
//      wgmma m64n64k32.f32.e4m3.e4m3 (A from registers, B = V^T from smem, K-major, SW64 descriptor) accumulate
//      into oacc[32], whose layout matches attn_v19's oacc.
//
// Key-order trick: the K dimension of P·V can be visited in any order, as long as P and V^T agree. The QK
// accumulator gives thread (g, t) keys {8j + 2t, 8j + 2t + 1}, while an m64k32 e4m3 A fragment wants 4 consecutive
// "logical" k per register. So logical k is defined by the accumulator layout, and V^T is written in that
// logical order. ldmatrix takes an arbitrary row address per lane, so the transpose reads V rows directly in
// logical order, with no extra cost.
//   Within a 32-key k-step s, logical group q = k' / 4 (q = 0..7) holds physical local keys
//     rowkey(m, q) = base(q) + (m & 1) + 8 * (m >> 1),   base(q) = q < 4 ? 2q : 2q + 8,   m = byte 0..3
//   so A fragments, from the QK accumulator sc[4j + {0..3}] = (g, 8j+2t), (g, 8j+2t+1), (g+8, 8j+2t), (g+8, 8j+2t+1):
//     a0 = e4m3(sc[16s+0], sc[16s+1], sc[16s+4],  sc[16s+5])    row g,   logical k  4t..4t+3
//     a1 = e4m3(sc[16s+2], sc[16s+3], sc[16s+6],  sc[16s+7])    row g+8, logical k  4t..4t+3
//     a2 = e4m3(sc[16s+8], sc[16s+9], sc[16s+12], sc[16s+13])   row g,   logical k 16+4t..
//     a3 = e4m3(sc[16s+10],sc[16s+11],sc[16s+14], sc[16s+15])   row g+8, logical k 16+4t..
//
// P scale: compute p' = ex2(fma(s, scale, 8 - m_use)) = 2^8 * p, so p' <= 256 < 448 (e4m3 max). Values of p below
// 2^-17 flush to 0 (e4m3 subnormal floor 2^-9 / 2^8). Accumulate l from the same FP32 p'. Then O / l is unchanged
// and the epilogue needs no extra rescale. This is FA3's FP8 path; your v6 PV_FP8 note uses the same 2^8 scaling.
// Check it against the verify-full error bounds before shipping.
//
// V^T smem layout (per warpgroup, 4096 B, 512-byte aligned): row = dim d (0..63), 64 bytes = logical keys.
//   byte (d, k) at  d * 64 + ((((k >> 4) ^ ((d >> 1) & 3)) << 4) | (k & 15))     (CUTLASS Swizzle<2,4,3>, SW64)
// Descriptor: start >> 4, LBO 1 (unused for swizzled K-major), SBO = 512 >> 4 (8-row groups), layout type 2 (64B
// swizzle) in bits 62-63. Per 32-key k-step: +32 bytes = +2 in the start field (stays inside the 64 B row).
//
// Caller's obligations (unchanged from attn_v19):
//   - wait for the previous PV wgmma reading this V^T buffer (wgmma.wait_group) before vt_fp8_transpose()
//     overwrites it (or double-buffer it);
//   - fence.proxy.async.shared::cta, then the warpgroup's named barrier, between the transpose and pv_fp8();
//   - wg_fence() is done inside pv_fp8(); commit/wait is left to the caller, so it can defer the wait.
//
// Host self-test: g++ -std=c++17 -x c++ -DFP8PV_HOST_TEST fp8_pv_proposal.cuh -o t && ./t
// It emulates ldmatrix, prmt, the SW64 stores, the A-fragment packing and the wgmma operand reads, and checks
// O = P V exactly with integer stand-ins for the byte values.
#ifndef FP8PV_HOST_TEST
#pragma once
#endif
#include <stdint.h>

#ifdef __CUDACC__
#define FP8PV_HD __host__ __device__
#else
#define FP8PV_HD
#endif

namespace fp8pv {

// ---- index math shared by device code and host test ------------------------------------------------------------
// Stage V rows: attn_v19 swz(r, c) = r * 128 + ((c ^ (r & 7)) << 4), chunk c = 16 dims (head kvh: c = 4 kvh .. +3).
FP8PV_HD inline constexpr int stage_off(int key, int chunk) { return key * 128 + ((chunk ^ (key & 7)) << 4); }
FP8PV_HD inline constexpr int vt_off(int d, int k) { return d * 64 + ((((k >> 4) ^ ((d >> 1) & 3)) << 4) | (k & 15)); }
FP8PV_HD inline constexpr int rowkey(int m, int q) { return (q < 4 ? 2 * q : 2 * q + 8) + (m & 1) + 8 * (m >> 1); }

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t pv_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t pv_su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// sv: the stage's V block (stage + T * 128 in attn_v19). vt: this warpgroup's 4 KB V^T buffer (512 B aligned).
// wq: warp within the warpgroup (0..3); warp wq covers k-step s = wq >> 1 and head chunks cb = 2 (wq & 1) + {0, 1}.
__device__ __forceinline__ void vt_fp8_transpose(const uint8_t* sv, uint8_t* vt, int kvh, int wq, int lane) {
  const int s = wq >> 1, g = lane >> 2, t = lane & 3;
  const int m = lane >> 3, r = lane & 7;            // this lane supplies row r of matrix m
  const int key = 32 * s + rowkey(m, r);            // logical group q = r
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int cb = 2 * (wq & 1) + h;                // 16-dim chunk of this head
    uint32_t R0, R1, R2, R3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)
                 : "r"(pv_su32(sv + stage_off(key, 4 * kvh + cb))));
    // Rm = dims 4t..4t+3 (of this chunk) of physical key 32 s + rowkey(m, g): 4x4 byte transpose
    const uint32_t x0 = pv_prmt(R0, R1, 0x5140), x1 = pv_prmt(R0, R1, 0x7362);
    const uint32_t y0 = pv_prmt(R2, R3, 0x5140), y1 = pv_prmt(R2, R3, 0x7362);
    const uint32_t W[4] = {pv_prmt(x0, y0, 0x5410), pv_prmt(x0, y0, 0x7632),
                           pv_prmt(x1, y1, 0x5410), pv_prmt(x1, y1, 0x7632)};
#pragma unroll
    for (int dd = 0; dd < 4; ++dd) {                // W[dd]: dim 16 cb + 4t + dd, logical keys 32 s + 4g .. +3
      const int d = 16 * cb + 4 * t + dd;
      *reinterpret_cast<uint32_t*>(vt + vt_off(d, 32 * s + 4 * g)) = W[dd];
    }
  }
}
// The same transpose with the per-thread offsets precomputed and packed (16 bits each), so the loop
// does not rebuild them from the thread index every tile: src = the two ldmatrix row offsets (h = 0, 1)
// within the V half of a stage, dst = V^T offsets of dims 4t (dd 0, 1) and 4t + 2 (dd 2, 3) for h = 0
// (h = 1 is 16 dims, 1024 bytes, further on with the same swizzle).
__device__ __forceinline__ void vt_pack(int kvh, int wq, int lane, uint32_t& src, uint32_t& dst) {
  const int s = wq >> 1, g = lane >> 2, t = lane & 3, m = lane >> 3, r = lane & 7;
  const int key = 32 * s + rowkey(m, r), cb = 2 * (wq & 1), d = 16 * cb + 4 * t;
  const uint32_t a = (uint32_t)stage_off(key, 4 * kvh + cb) | ((uint32_t)stage_off(key, 4 * kvh + cb + 1) << 16);
  const uint32_t b = (uint32_t)vt_off(d, 32 * s + 4 * g) | ((uint32_t)vt_off(d + 2, 32 * s + 4 * g) << 16);
  asm volatile("mov.b32 %0, %1;" : "=r"(src) : "r"(a));  // opaque: keep the packed value live, not rematerialized
  asm volatile("mov.b32 %0, %1;" : "=r"(dst) : "r"(b));
}
__device__ __forceinline__ void vt_fp8_transpose_p(uint32_t sv, uint32_t vt, uint32_t src, uint32_t dst) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R0, R1, R2, R3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)
                 : "r"(sv + (h ? src >> 16 : src & 0xffffu)));
    const uint32_t x0 = pv_prmt(R0, R1, 0x5140), x1 = pv_prmt(R0, R1, 0x7362);
    const uint32_t y0 = pv_prmt(R2, R3, 0x5140), y1 = pv_prmt(R2, R3, 0x7362);
    const uint32_t a0 = vt + (dst & 0xffffu) + 1024 * h, a2 = vt + (dst >> 16) + 1024 * h;
    asm volatile("st.shared.b32 [%0], %1;\n st.shared.b32 [%0+64], %2;\n st.shared.b32 [%3], %4;\n st.shared.b32 [%3+64], %5;"
                 :: "r"(a0), "r"(pv_prmt(x0, y0, 0x5410)), "r"(pv_prmt(x0, y0, 0x7632)),
                    "r"(a2), "r"(pv_prmt(x1, y1, 0x5410)), "r"(pv_prmt(x1, y1, 0x7632)) : "memory");
  }
}
// x29 (exp29): conflict-free V^T for verify_span. V half of a stage: chunk ^ fv(key); stores ordered by t >> 1.
__host__ __device__ inline constexpr int fv(int key) { return ((key >> 1) & 3) | ((key >> 2) & 4); }
__host__ __device__ inline constexpr int stage_off_v(int key, int chunk) { return key * 128 + ((chunk ^ fv(key)) << 4); }
__device__ __forceinline__ void vt_pack_cv(int kvh, int wq, int lane, uint32_t& src, uint32_t& dst, uint32_t& sel,
                                           uint32_t& dd) {
  const int s = wq >> 1, g = lane >> 2, t = lane & 3, m = lane >> 3, r = lane & 7;
  const int key = 32 * s + rowkey(m, r), cb = 2 * (wq & 1), d = 16 * cb + 4 * t, par = (t >> 1) & 1;
  const uint32_t a = (uint32_t)stage_off_v(key, 4 * kvh + cb) | ((uint32_t)stage_off_v(key, 4 * kvh + cb + 1) << 16);
  const uint32_t b = (uint32_t)(vt_off(d, 32 * s + 4 * g) + 64 * par) | ((uint32_t)(vt_off(d + 2, 32 * s + 4 * g) + 64 * par) << 16);
  asm volatile("mov.b32 %0, %1;" : "=r"(src) : "r"(a));
  asm volatile("mov.b32 %0, %1;" : "=r"(dst) : "r"(b));
  asm volatile("mov.b32 %0, %1;" : "=r"(sel) : "r"(par ? 0x7632u : 0x5410u));
  asm volatile("mov.b32 %0, %1;" : "=r"(dd) : "r"(par ? (uint32_t)-64 : 64u));
}
__device__ __forceinline__ void vt_fp8_transpose_cv(uint32_t sv, uint32_t vt, uint32_t src, uint32_t dst, uint32_t sel,
                                                    uint32_t dd) {
  const uint32_t selb = sel ^ 0x2222u;  // 0x5410 <-> 0x7632
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R0, R1, R2, R3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)
                 : "r"(sv + (h ? src >> 16 : src & 0xffffu)));
    const uint32_t x0 = pv_prmt(R0, R1, 0x5140), x1 = pv_prmt(R0, R1, 0x7362);
    const uint32_t y0 = pv_prmt(R2, R3, 0x5140), y1 = pv_prmt(R2, R3, 0x7362);
    const uint32_t a0 = vt + (dst & 0xffffu) + 1024 * h, a2 = vt + (dst >> 16) + 1024 * h;
    asm volatile("st.shared.b32 [%0], %1;\n st.shared.b32 [%2], %3;\n st.shared.b32 [%4], %5;\n st.shared.b32 [%6], %7;"
                 :: "r"(a0), "r"(pv_prmt(x0, y0, sel)), "r"(a0 + dd), "r"(pv_prmt(x0, y0, selb)),
                    "r"(a2), "r"(pv_prmt(x1, y1, sel)), "r"(a2 + dd), "r"(pv_prmt(x1, y1, selb)) : "memory");
  }
}

// exp31 (round 46): FA3 copy_Vt_to_V transpose. One unit = 16 dims x 32 keys of one head: ldmatrix.x4.trans.b16 +
// 4 prmt + stmatrix.x4. Stage V half in plain swz (stage_off). Lane offsets for "transposer" tw (head tw >> 1,
// chunks 2 (tw & 1) + {0, 1}); chunk + 1 is src1 / dst + 1024; k-step 1 is src + 4096 / dst1. Host-verified
// (exp31_vt_offpath.cu): same V^T bytes as vt_fp8_transpose_cv, 0 of 128 matrices bank-conflicted.
struct VtxLane { uint32_t src0, src1, dst0, dst1, sel; };
__device__ __forceinline__ VtxLane vtx_lane(int tw, int lane) {
  const int h = tw >> 1, c0 = 2 * (tw & 1);
  const int mi = lane >> 3, r = lane & 7;
  const int key = 8 * mi + r;
  const int G = mi >> 1, odd = (mi & 1) ^ (r >= 4 ? 1 : 0);
  const int d = 16 * c0 + 2 * r + odd;
  VtxLane v;
  v.src0 = (uint32_t)stage_off(key, 4 * h + c0);
  v.src1 = (uint32_t)stage_off(key, 4 * h + c0 + 1);
  v.dst0 = (uint32_t)vt_off(d, 16 * G);
  v.dst1 = (uint32_t)vt_off(d, 16 * (2 + G));
  v.sel = (lane >> 2) < 4 ? 0x6420u : 0x7531u;
  return v;
}
__device__ __forceinline__ void ldsm_t4(uint32_t (&R)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3]) : "r"(a));
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(x0), "r"(x1), "r"(x2),
               "r"(x3) : "memory");
}
// Both k-steps (keys 0..31, 32..63) of one 16-dim chunk: src = LDSM.T row address of k-step 0, dst0 / dst1 = STSM
// row addresses of k-step 0 / 1.
__device__ __forceinline__ void vtx_unit2(uint32_t src, uint32_t dst0, uint32_t dst1, uint32_t selE) {
  const uint32_t selO = selE ^ 0x1111u;
  uint32_t A[4], B[4];
  ldsm_t4(A, src);
  ldsm_t4(B, src + 4096);
  stsm4(dst0, pv_prmt(A[0], A[1], selE), pv_prmt(A[0], A[1], selO), pv_prmt(A[2], A[3], selE), pv_prmt(A[2], A[3], selO));
  stsm4(dst1, pv_prmt(B[0], B[1], selE), pv_prmt(B[0], B[1], selO), pv_prmt(B[2], B[3], selE), pv_prmt(B[2], B[3], selO));
}

__device__ __forceinline__ uint64_t desc_mk(uint32_t lo, uint32_t hi) {
  uint64_t r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi));
  return r;
}
__device__ __forceinline__ uint32_t opaque(uint32_t x) {
  asm volatile("mov.b32 %0, %0;" : "+r"(x));
  return x;
}
__device__ __forceinline__ uint64_t desc_sw64(const void* tile) {
  const uint64_t a = pv_su32(tile);
  return ((a & 0x3FFFFull) >> 4) | (1ull << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}

// e4m3 x4 from four floats, byte i = x_i (satfinite, round to nearest even).
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));  // upper = first operand
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// oacc += P V for this warpgroup's 64 rows x 64 dims. sc: QK accumulator holding p' = 2^8 p (FP32).
__device__ __forceinline__ void pv_fp8(float (&oacc)[32], const float (&sc)[32], const uint8_t* vt) {
  const uint64_t dv = desc_sw64(vt);
  uint32_t a[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const float* q = sc + 16 * s;
    a[s][0] = e4m3x4(q[0], q[1], q[4], q[5]);
    a[s][1] = e4m3x4(q[2], q[3], q[6], q[7]);
    a[s][2] = e4m3x4(q[8], q[9], q[12], q[13]);
    a[s][3] = e4m3x4(q[10], q[11], q[14], q[15]);
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,"
        "%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
        : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3]), "+f"(oacc[4]), "+f"(oacc[5]), "+f"(oacc[6]),
          "+f"(oacc[7]), "+f"(oacc[8]), "+f"(oacc[9]), "+f"(oacc[10]), "+f"(oacc[11]), "+f"(oacc[12]),
          "+f"(oacc[13]), "+f"(oacc[14]), "+f"(oacc[15]), "+f"(oacc[16]), "+f"(oacc[17]), "+f"(oacc[18]),
          "+f"(oacc[19]), "+f"(oacc[20]), "+f"(oacc[21]), "+f"(oacc[22]), "+f"(oacc[23]), "+f"(oacc[24]),
          "+f"(oacc[25]), "+f"(oacc[26]), "+f"(oacc[27]), "+f"(oacc[28]), "+f"(oacc[29]), "+f"(oacc[30]),
          "+f"(oacc[31])
        : "r"(a[s][0]), "r"(a[s][1]), "r"(a[s][2]), "r"(a[s][3]), "l"(dv + 2 * s));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
// As pv_fp8, with N = 72: V^T rows 64..71 are a constant row of ones then zeros, so accumulator column 64
// collects l = sum of the same E4M3-rounded P that feeds O (no FP32 row sums in the softmax).
__device__ __forceinline__ void pv_fp8_l(float (&oacc)[36], const float (&sc)[32], const uint8_t* vt) {
  const uint64_t dv = desc_sw64(vt);
  uint32_t a[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const float* q = sc + 16 * s;
    a[s][0] = e4m3x4(q[0], q[1], q[4], q[5]);
    a[s][1] = e4m3x4(q[2], q[3], q[6], q[7]);
    a[s][2] = e4m3x4(q[8], q[9], q[12], q[13]);
    a[s][3] = e4m3x4(q[10], q[11], q[14], q[15]);
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
                 : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3]), "+f"(oacc[4]), "+f"(oacc[5]), "+f"(oacc[6]), "+f"(oacc[7]), "+f"(oacc[8]), "+f"(oacc[9]), "+f"(oacc[10]), "+f"(oacc[11]), "+f"(oacc[12]), "+f"(oacc[13]), "+f"(oacc[14]), "+f"(oacc[15]), "+f"(oacc[16]), "+f"(oacc[17]), "+f"(oacc[18]), "+f"(oacc[19]), "+f"(oacc[20]), "+f"(oacc[21]), "+f"(oacc[22]), "+f"(oacc[23]), "+f"(oacc[24]), "+f"(oacc[25]), "+f"(oacc[26]), "+f"(oacc[27]), "+f"(oacc[28]), "+f"(oacc[29]), "+f"(oacc[30]), "+f"(oacc[31]), "+f"(oacc[32]), "+f"(oacc[33]), "+f"(oacc[34]), "+f"(oacc[35])
                 : "r"(a[s][0]), "r"(a[s][1]), "r"(a[s][2]), "r"(a[s][3]), "l"(dv + 2 * s));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void pv_fp8_ld(float (&oacc)[36], const float (&sc)[32], uint64_t dv) {
  uint32_t a[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const float* q = sc + 16 * s;
    a[s][0] = e4m3x4(q[0], q[1], q[4], q[5]);
    a[s][1] = e4m3x4(q[2], q[3], q[6], q[7]);
    a[s][2] = e4m3x4(q[8], q[9], q[12], q[13]);
    a[s][3] = e4m3x4(q[10], q[11], q[14], q[15]);
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
                 : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3]), "+f"(oacc[4]), "+f"(oacc[5]), "+f"(oacc[6]), "+f"(oacc[7]), "+f"(oacc[8]), "+f"(oacc[9]), "+f"(oacc[10]), "+f"(oacc[11]), "+f"(oacc[12]), "+f"(oacc[13]), "+f"(oacc[14]), "+f"(oacc[15]), "+f"(oacc[16]), "+f"(oacc[17]), "+f"(oacc[18]), "+f"(oacc[19]), "+f"(oacc[20]), "+f"(oacc[21]), "+f"(oacc[22]), "+f"(oacc[23]), "+f"(oacc[24]), "+f"(oacc[25]), "+f"(oacc[26]), "+f"(oacc[27]), "+f"(oacc[28]), "+f"(oacc[29]), "+f"(oacc[30]), "+f"(oacc[31]), "+f"(oacc[32]), "+f"(oacc[33]), "+f"(oacc[34]), "+f"(oacc[35])
                 : "r"(a[s][0]), "r"(a[s][1]), "r"(a[s][2]), "r"(a[s][3]), "l"(dv + 2 * s));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void pv_fp8_ld2(float (&oacc)[36], const float (&sc)[32], uint64_t dv0, uint64_t dv1) {
  uint32_t a[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const float* q = sc + 16 * s;
    a[s][0] = e4m3x4(q[0], q[1], q[4], q[5]);
    a[s][1] = e4m3x4(q[2], q[3], q[6], q[7]);
    a[s][2] = e4m3x4(q[8], q[9], q[12], q[13]);
    a[s][3] = e4m3x4(q[10], q[11], q[14], q[15]);
  }
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
                 : "+f"(oacc[0]), "+f"(oacc[1]), "+f"(oacc[2]), "+f"(oacc[3]), "+f"(oacc[4]), "+f"(oacc[5]), "+f"(oacc[6]), "+f"(oacc[7]), "+f"(oacc[8]), "+f"(oacc[9]), "+f"(oacc[10]), "+f"(oacc[11]), "+f"(oacc[12]), "+f"(oacc[13]), "+f"(oacc[14]), "+f"(oacc[15]), "+f"(oacc[16]), "+f"(oacc[17]), "+f"(oacc[18]), "+f"(oacc[19]), "+f"(oacc[20]), "+f"(oacc[21]), "+f"(oacc[22]), "+f"(oacc[23]), "+f"(oacc[24]), "+f"(oacc[25]), "+f"(oacc[26]), "+f"(oacc[27]), "+f"(oacc[28]), "+f"(oacc[29]), "+f"(oacc[30]), "+f"(oacc[31]), "+f"(oacc[32]), "+f"(oacc[33]), "+f"(oacc[34]), "+f"(oacc[35])
                 : "r"(a[s][0]), "r"(a[s][1]), "r"(a[s][2]), "r"(a[s][3]), "l"(s ? dv1 : dv0));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
#endif  // __CUDACC__
}  // namespace fp8pv

#ifdef FP8PV_HOST_TEST
// ---- CPU emulation of the whole data path ----------------------------------------------------------------------
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace fp8pv_test {
using namespace fp8pv;
static uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint8_t src[8];
  for (int i = 0; i < 4; ++i) { src[i] = (a >> (8 * i)) & 0xFF; src[4 + i] = (b >> (8 * i)) & 0xFF; }
  uint32_t d = 0;
  for (int i = 0; i < 4; ++i) d |= (uint32_t)src[(sel >> (4 * i)) & 7] << (8 * i);
  return d;
}
static int run() {
  // Bytes stand for values: V[key][dim] = small ints in a byte; P[row][key] = small ints.
  static uint8_t stage[64 * 128], vt[4096], wrote[4096];
  int V[64][128], P[64][64];
  srand(7);
  for (int k = 0; k < 64; ++k)
    for (int c = 0; c < 128; ++c) V[k][c] = rand() % 251;
  for (int r = 0; r < 64; ++r)
    for (int k = 0; k < 64; ++k) P[r][k] = rand() % 7;
  for (int kvh = 0; kvh < 2; ++kvh) {
    for (int k = 0; k < 64; ++k)
      for (int c = 0; c < 8; ++c)
        for (int b = 0; b < 16; ++b) stage[stage_off(k, c) + b] = (uint8_t)V[k][16 * c + b];
    memset(vt, 0, sizeof vt);
    memset(wrote, 0, sizeof wrote);
    // transpose: every warp wq, every lane, emulating ldmatrix.x4 (row addresses from lanes 8m + r)
    for (int wq = 0; wq < 4; ++wq)
      for (int h = 0; h < 2; ++h) {
        uint32_t R[32][4];
        const int s = wq >> 1, cb = 2 * (wq & 1) + h;
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2, t = lane & 3;
          for (int m = 0; m < 4; ++m) {
            // row g of matrix m comes from the address supplied by lane 8m + g
            const int key = 32 * s + rowkey(m, g);
            const uint8_t* row = stage + stage_off(key, 4 * kvh + cb);
            R[lane][m] = row[4 * t] | row[4 * t + 1] << 8 | row[4 * t + 2] << 16 | (uint32_t)row[4 * t + 3] << 24;
          }
        }
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2, t = lane & 3;
          const uint32_t x0 = prmt(R[lane][0], R[lane][1], 0x5140), x1 = prmt(R[lane][0], R[lane][1], 0x7362);
          const uint32_t y0 = prmt(R[lane][2], R[lane][3], 0x5140), y1 = prmt(R[lane][2], R[lane][3], 0x7362);
          const uint32_t W[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
          for (int dd = 0; dd < 4; ++dd) {
            const int d = 16 * cb + 4 * t + dd;
            memcpy(vt + vt_off(d, 32 * s + 4 * g), &W[dd], 4);
            for (int i = 0; i < 4; ++i) wrote[vt_off(d, 32 * s + 4 * g) + i]++;
          }
        }
      }
    for (int i = 0; i < 4096; ++i)
      if (wrote[i] != 1) { printf("FAIL kvh %d: V^T byte %d written %d times\n", kvh, i, wrote[i]); return 1; }
    // accumulator layout of P per warp/lane -> A fragments -> emulated wgmma (B read through the SW64 mapping)
    int O[64][64] = {};
    for (int wq = 0; wq < 4; ++wq)
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3;
        int sc[32];
        for (int j = 0; j < 8; ++j) {
          sc[4 * j + 0] = P[16 * wq + g][8 * j + 2 * t];
          sc[4 * j + 1] = P[16 * wq + g][8 * j + 2 * t + 1];
          sc[4 * j + 2] = P[16 * wq + g + 8][8 * j + 2 * t];
          sc[4 * j + 3] = P[16 * wq + g + 8][8 * j + 2 * t + 1];
        }
        for (int s = 0; s < 2; ++s) {
          const int* q = sc + 16 * s;
          // A fragment, logical k: a0 row g k 4t+i, a1 row g+8 k 4t+i, a2 row g k 16+4t+i, a3 row g+8 k 16+4t+i
          const int a[4][4] = {{q[0], q[1], q[4], q[5]}, {q[2], q[3], q[6], q[7]},
                               {q[8], q[9], q[12], q[13]}, {q[10], q[11], q[14], q[15]}};
          for (int reg = 0; reg < 4; ++reg)
            for (int i = 0; i < 4; ++i) {
              const int row = 16 * wq + g + 8 * (reg & 1), k = 32 * s + 16 * (reg >> 1) + 4 * t + i;
              for (int n = 0; n < 64; ++n) O[row][n] += a[reg][i] * vt[vt_off(n, k)];
            }
        }
      }
    for (int r = 0; r < 64; ++r)
      for (int n = 0; n < 64; ++n) {
        int ref = 0;
        for (int k = 0; k < 64; ++k) ref += P[r][k] * V[k][64 * kvh + n];
        if (ref != O[r][n]) { printf("FAIL kvh %d: O[%d][%d] = %d, want %d\n", kvh, r, n, O[r][n], ref); return 1; }
      }
  }
  // the rowkey map must be a permutation of 0..31
  int seen[32] = {};
  for (int q = 0; q < 8; ++q)
    for (int m = 0; m < 4; ++m) seen[rowkey(m, q)]++;
  for (int i = 0; i < 32; ++i)
    if (seen[i] != 1) { printf("FAIL: rowkey not a permutation at %d\n", i); return 1; }
  printf("PASS: transpose + A-fragment mapping reproduce O = P V for both kv heads\n");
  return 0;
}
}  // namespace fp8pv_test
int main() { return fp8pv_test::run(); }
#endif

namespace fa {
using namespace fp8pv;

// Verify on full layers, warp-specialized. Requests get whole CTAs (at least one each, the rest in
// proportion to their key tiles), so a CTA attends one request's tile range. One producer warp gathers
// tiles into NST FP8 stages (cp.async completing on mbarriers); four consumer warpgroups = KV head x tile
// parity run independent chains (V^T to f16, FP8 wgmma QK^T straight from the stage, softmax, f16 wgmma
// PV) and release stages through "empty" mbarriers. Both parities of a head merge at the end.
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n.reg .pred P;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra WAIT_%=;\n}\n" ::"r"(
          su32(b)),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

// cs[b]: first CTA of request b (cs[B] = N), from the tile prefix sums; every request gets >= 1 CTA.
// Warp 0, 32-bit math: cs[b] = min(max over b' <= b of (c[b'] - b') + b, N - (B - b)) with
// c[b] = pre[b] N / TT, the closed form of cs[b] = min(max(c[b], cs[b-1] + 1), N - (B - b)).
__device__ __forceinline__ void request_ctas_fp(const Params& p, const int* pre, int* cs, int N) {
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const unsigned TT = (unsigned)pre[p.B];
    int carry = -0x40000000;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + lane;
      int x = b < p.B ? (int)((unsigned)pre[b] * (unsigned)N / TT) - b : -0x40000000;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x = max(x, y);
      }
      x = max(x, carry);
      if (b < p.B) cs[b] = min(x + b, N - (p.B - b));
      carry = __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) cs[p.B] = N;
  }
  __syncthreads();
}

__device__ __forceinline__ void request_ctas_mm(const Params& p, const int* pre, int* cs, int N) {
  // Min-max split (v80): the smallest per-CTA load lam (in tiles) with sum_b ceil(t_b / lam) <= N, by binary search
  // in warp 0; leftover CTAs go one at a time to requests that still have more tiles than CTAs. B <= 64 (host).
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x, B = p.B;
    int t[2], ns[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int b = lane + 32 * k;
      t[k] = b < B ? pre[b + 1] - pre[b] : 0;
    }
    int tmax = max(t[0], t[1]);
#pragma unroll
    for (int o = 16; o; o >>= 1) tmax = max(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
    const int TT = pre[B];
    int lo = max(1, (TT + N - 1) / N), hi = max(lo, tmax);
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      int s = (t[0] + mid - 1) / mid + (t[1] + mid - 1) / mid;
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (s <= N) hi = mid; else lo = mid + 1;
    }
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int b = lane + 32 * k;
      ns[k] = b < B ? max(1, (t[k] + lo - 1) / lo) : 0;
      sum += ns[k];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    int rem = N - sum;
    while (rem > 0) {
      int gave = 0;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int b = lane + 32 * k;
        const bool el = b < B && ns[k] < t[k];
        const unsigned m = __ballot_sync(0xffffffffu, el);
        const int rank = __popc(m & ((1u << lane) - 1u));
        if (el && gave + rank < rem) ++ns[k];
        gave += __popc(m);
      }
      if (gave == 0) break;  // every request has one CTA per tile (N <= TT on this path, so not reached)
      rem -= min(gave, rem);
    }
    int carry = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int b = lane + 32 * k;
      int x = ns[k];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      if (b < B) cs[b] = carry + x - ns[k];
      carry += __shfl_sync(0xffffffffu, x, 31);
    }
    if (lane == 0) cs[B] = N;
  }
  __syncthreads();
}

// v81: the min-max split only where requests differ in length and outnumber CTAs per request (full layers, B >= 24);
// elsewhere the floor-prefix split, whose prologue is cheaper.
__device__ __forceinline__ void request_ctas(const Params& p, const int* pre, int* cs, int N) {
  if (p.window == 0 && p.B >= 24) request_ctas_mm(p, pre, cs, N);
  else request_ctas_fp(p, pre, cs, N);
}

constexpr int WS_PRODUCERS = 4, WS_WARPS = 16 + WS_PRODUCERS, WS_THREADS = WS_WARPS * 32;
template <int NST>
constexpr int ws_smem(int B) { return NST * 64 * 256 + 4 * 4608 + 2 * 8192 + 2 * NST * 8 + 2 * (B + 1) * 4; }

// x14 front: for B <= 32, every warp derives its CTA's request and tile range in registers, one request per lane.
// The arithmetic is tile_prefix + request_ctas (fp, or mm on full layers at B >= 24) exactly, which combine still
// runs itself, but with no shared memory and no CTA barrier: one seq_lens load, three warp scans.
template <int T, int XS = 0>
__device__ __forceinline__ void split_warp(const Params& p, int N, int i, int& b, int& ns, int& sidx, int& tiles,
                                           int& seq) {
  if constexpr (XS != 0 && Sp<XS>::B == 1) {  // x26: one request owns all N CTAs (what the scans give at B = 1)
    const int sq = p.seq_lens[0];
    b = 0; ns = N; sidx = i; seq = sq; tiles = (sq + p.L + T - 1) / T;
    return;
  }
  const unsigned FULL = 0xffffffffu;
  const int lane = threadIdx.x & 31, B = p.B;
  const bool in = lane < B;
  const int sq = p.seq_lens[in ? lane : 0];
  const int lo = p.window ? max(0, sq - p.window + 1) : 0;
  const int n = in ? (sq + p.L - lo + T - 1) / T : 0;
  int x = n;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(FULL, x, o);
    if (lane >= o) x += y;
  }
  const int TT = __shfl_sync(FULL, x, 31);
  const int pre = x - n;
  int cs;
  if (p.window == 0 && B >= 24) {  // request_ctas_mm, one request per lane
    int tmax = n;
#pragma unroll
    for (int o = 16; o; o >>= 1) tmax = max(tmax, __shfl_xor_sync(FULL, tmax, o));
    int lo2 = max(1, (TT + N - 1) / N), hi2 = max(lo2, tmax);
    while (lo2 < hi2) {
      const int mid = (lo2 + hi2) >> 1;
      int s = (n + mid - 1) / mid;
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
      if (s <= N) hi2 = mid; else lo2 = mid + 1;
    }
    int nsb = in ? max(1, (n + lo2 - 1) / lo2) : 0;
    int sum = nsb;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(FULL, sum, o);
    int rem = N - sum;
    while (rem > 0) {
      const bool el = in && nsb < n;
      const unsigned m = __ballot_sync(FULL, el);
      const int rank = __popc(m & ((1u << lane) - 1u));
      if (el && rank < rem) ++nsb;
      const int gave = __popc(m);
      if (gave == 0) break;
      rem -= min(gave, rem);
    }
    int y = nsb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int z = __shfl_up_sync(FULL, y, o);
      if (lane >= o) y += z;
    }
    cs = y - nsb;
  } else {  // request_ctas_fp
    int y = in ? (int)((unsigned)pre * (unsigned)N / (unsigned)TT) - lane : -0x40000000;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int z = __shfl_up_sync(FULL, y, o);
      if (lane >= o) y = max(y, z);
    }
    cs = min(y + lane, N - (B - lane));
  }
  b = __popc(__ballot_sync(FULL, lane >= 1 && in && cs <= i));
  const int c0 = __shfl_sync(FULL, cs, b);
  const int c1n = __shfl_sync(FULL, cs, min(b + 1, 31));
  const int c1 = b + 1 < B ? c1n : N;
  ns = c1 - c0;
  sidx = i - c0;
  tiles = __shfl_sync(FULL, n, b);
  seq = __shfl_sync(FULL, sq, b);
}

__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

template <int NST, int XS = 0, bool FZ = false>
__global__ void __launch_bounds__(WS_THREADS, 1) verify_ws_kernel(const Params p_) {
  Params tmp_;
  const Params& p = specref<XS>(p_, tmp_);
  constexpr int T = 64, STAGE = T * 256, QR = 64, PR = 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* stages = smem;
  uint8_t* Vt = stages + NST * STAGE;  // [warpgroup][64 dims][64 keys] e4m3, 4 KB each
  uint8_t* QA = Vt + 4 * 4608;         // [head][64 rows][128 bytes] e4m3, head h's dims at 64 h
  uint64_t* full = (uint64_t*)(QA + 2 * 8192);
  uint64_t* empty = full + NST;
  int* pre = (int*)(empty + NST);
  int* cs = pre + p.B + 1;
  float* mO = (float*)stages;  // after the loop: [warpgroup][64 rows][64]
  float* mML = (float*)Vt;     // after the loop: [warpgroup][64 rows][2]

  const int N = XS ? Sp<XS>::N : (int)gridDim.x, i = blockIdx.x, hp = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // x47 (round 47 F): at B = 1 (x26 instance) there is no prep kernel. Consumers build QA from qkv; the CTA(s) whose
  // range holds positions >= seq compute the 32 new K/V rows (prep's per-warp code), write the ones in their range to
  // the cache and patch them into the stage after `full`. Producers never read positions >= seq (zero fill).
  constexpr bool FOLD = X47_FOLD && XS != 0 && Sp<XS>::B == 1;
  uint4 fq0 = make_uint4(0, 0, 0, 0), fq1 = make_uint4(0, 0, 0, 0);
  uint32_t fn0 = 0, fn1 = 0;
  long long fc0 = 0, fc1 = 0;
  float fsc = 0.f;
  if constexpr (FOLD) {
    if (w < 16) {  // raw loads first: this thread's 16 query dims, this warp's two new rows and their cache slots
      const int row = tid >> 2, c = tid & 3, h = row >> 6, r = row & 63, j = r >> 3;
      const uint4* src = (const uint4*)(p.qkv + (size_t)j * 2304 + (16 * hp + 8 * h + (r & 7)) * 64 + 16 * c);
      fq0 = __ldg(src);
      fq1 = __ldg(src + 1);
      const int q0 = 2 * w, j0 = q0 & 7, s0 = q0 >> 3;  // rows q: j = q & 7, s = q >> 3 (K h0, K h1, V h0, V h1)
      const __nv_bfloat16* nb = p.qkv + (size_t)j0 * 2304 + (16 + s0) * 64 + 2 * lane;  // Hq 16, Hkv 2: column 16 + s0
      fn0 = __ldg((const unsigned int*)nb);
      fn1 = __ldg((const unsigned int*)(nb + 2304));
      fc0 = __ldg((const long long*)p.cache_loc + j0);
      fc1 = __ldg((const long long*)p.cache_loc + j0 + 1);
      fsc = __ldg(s0 < 2 ? p.k_scale : p.v_scale);
    }
  }
#if X14_FRONT
  if (tid == 0) {
    for (int k = 0; k < NST; ++k) {
      mbar_init(&full[k], 32 * WS_PRODUCERS);
      mbar_init(&empty[k], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  int b, ns, sidx, tiles, seq;
  if (p.B <= 32) {
    split_warp<T, XS>(p, N, i, b, ns, sidx, tiles, seq);
  } else {
    tile_prefix<T>(p, pre);
    request_ctas(p, pre, cs, N);
    b = 0;
    while (cs[b + 1] <= i) ++b;
    ns = cs[b + 1] - cs[b];
    sidx = i - cs[b];
    tiles = pre[b + 1] - pre[b];
    seq = p.seq_lens[b];
  }
#else
  tile_prefix<T>(p, pre);
  request_ctas(p, pre, cs, N);
  int b = 0;
  while (cs[b + 1] <= i) ++b;
  const int ns = cs[b + 1] - cs[b], sidx = i - cs[b], tiles = pre[b + 1] - pre[b];
  const int seq = p.seq_lens[b];
#endif
  const int t0 = (int)((long long)sidx * tiles / ns), t1 = (int)((long long)(sidx + 1) * tiles / ns);
  const int nt = t1 - t0;
  const int Lr = p.L, ps = p.page_size;
  const int hi = seq + Lr;
  const int hip = FOLD ? seq : hi;  // x47: new rows are never gathered (zero-filled, patched by the consumers)
  const int lo = p.window ? max(0, seq - p.window + 1) : 0;
#if X14_FRONT
  // Prep-independent setup first: V^T ones rows (each warpgroup writes its own), then one CTA barrier for the
  // mbarrier init. Producers look up and gather the block's old rows before griddepcontrol.wait; only a tile that
  // holds a new row (position >= seq, written by prep) waits for prep. Consumers wait for prep's queries.
  if (w < 16) {
    const int wgi = tid >> 7, row = 64 + ((tid >> 4) & 7), c = tid & 15;
    *(uint32_t*)(Vt + wgi * 4608 + row * 64 + c * 4) = row == 64 ? 0x38383838u : 0u;
  }
#else
  if (tid == 0) {
    for (int k = 0; k < NST; ++k) {
      mbar_init(&full[k], 32 * WS_PRODUCERS);
      mbar_init(&empty[k], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  pdl_wait();  // prep's queries and new cache rows
  pdl_trigger();  // combine may launch early; it waits for this grid before reading partials
  for (int idx = tid; idx < 2 * 64 * 4; idx += WS_THREADS) {
    const int row = idx >> 2, c = idx & 3, h = row >> 6, r = row & 63, j = r >> 3;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (j < Lr) v = *(const uint4*)(p.q8 + ((size_t)(b * Lr + j) * p.Hq + 16 * hp + h * 8 + (r & 7)) * 64 + c * 16);
    *(uint4*)(QA + row * 128 + (((4 * h + c) ^ (r & 7)) << 4)) = v;
  }
  // V^T rows 64..71 of every warpgroup: e4m3 ones (0x38) then zeros, for the l column of PV.
  for (int idx = tid; idx < 4 * 8 * 16; idx += WS_THREADS) {
    const int wgi = idx >> 7, row = 64 + ((idx >> 4) & 7), c = idx & 15;
    *(uint32_t*)(Vt + wgi * 4608 + row * 64 + c * 4) = row == 64 ? 0x38383838u : 0u;
  }
  fence_async_smem();
  __syncthreads();
#endif

  const int wg = w >> 2, kvh = wg & 1, par = wg >> 1, wq = w & 3;

  if (w >= 16) {  // producers: warp w - 16 gathers key rows 16 (w - 16) .. +15 of each tile, K and V
#if X14_PREG
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");
#else
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
#endif
    const uint32_t rb = (uint32_t)p.Hkv * 64;
    const int* pt = p.page_table + (size_t)b * p.max_pages;
    // Page-table rows are looked up LA tiles ahead in a register ring, so one warp keeps issuing; the
    // ring holds raw rows (-1 past the end), scaled only when used so no load is waited on early.
    constexpr int LA = 8;
    const int pw = w - 16, c = lane & 7;
    const uint8_t* kb = p.k_cache + hp * 128 + c * 16;
    const uint8_t* vb = p.v_cache + hp * 128 + c * 16;
    int rows[LA];
    // (exp14 run 1: a clamped load followed by `cond ? v : -1` makes every lookup synchronous, +0.5 us per tile;
    // the predicated form below leaves the loaded register untouched until the shfl.)
    auto look = [&](int k, int& rr) {
      const int kp = lo + (t0 + k) * T + 16 * pw + (lane & 15);
      rr = k < nt && kp < hip ? (ps == 1 ? pt[kp] : pt[kp / ps] * ps + kp % ps) : -1;
    };
#if X14_PT2
    // Lane 4u + e holds the raw page entries of keys e + 4q (q = 0..3) of this warp's 16-key slice of tile u of an
    // 8-tile block; validity and page scaling are applied by the receiving lane after the shfl, so nothing waits on
    // a load before its use. Block j + 1 is loaded into the other buffer right after block j's first tile has read
    // its own buffer, so the first shfl of a block waits only for loads issued ~7 tiles earlier.
    auto lookb = [&](int k0, int (&R)[4]) {
      const int base = lo + (t0 + k0 + (lane >> 2)) * T + 16 * pw + (lane & 3);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int kp = base + 4 * q;
        if (kp < hi) R[q] = pt[ps == 1 ? kp : kp / ps];
      }
    };
    int RA[4] = {0, 0, 0, 0}, RB[4] = {0, 0, 0, 0};
    lookb(0, RA);
    (void)rows;
#else
#pragma unroll
    for (int u = 0; u < LA; ++u) look(u, rows[u]);
#endif
#if X14_FRONT
    named_bar(8, WS_THREADS);  // the mbarriers are initialized
    // The first tile of this CTA that holds a position >= seq (a new row): kw = floor((seq - lo) / T) - t0, at
    // least 0. One register in the loop (exp14 run 2: seq + a flag there cost +56..62% at verify 16/32 full).
    const int kw = max(0, (seq - lo) / T - t0);
#endif
    // Coalesced: 8 consecutive lanes copy one 128-byte row (chunk c); the row's offset comes from the
    // lane that looked it up (row r lives in lane r & 31, slot r >> 5).
    uint32_t dsto[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) dsto[q] = pv_su32(stages) + swz(16 * pw + (lane >> 3) + 4 * q, c);
    int st = 0, ph = 1;  // stage of tile k, and the empty-barrier phase to wait for (none on the first pass)
#if X14_PT2
    auto block = [&](int k0, int (&R)[4], int (&Rn)[4]) {
#pragma unroll
      for (int u = 0; u < LA; ++u) {
        const int k = k0 + u;
        if (k >= nt) break;
        if (k >= NST) mbar_wait(&empty[st], ph);
#if X14_FRONT
        if (k == kw) pdl_wait();  // this tile holds a new row: prep must have written it
#endif
        const uint32_t so = st * STAGE;
        const int kpb = lo + (t0 + k) * T + 16 * pw + (lane >> 3);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int raw = __shfl_sync(0xffffffffu, R[q], 4 * u + (lane >> 3));
          const int kp = kpb + 4 * q;
          const int n = kp < hi ? 16 : 0;
          const uint32_t off = n ? (uint32_t)(ps == 1 ? raw : raw * ps + kp % ps) * rb : 0u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dsto[q] + so), "l"(kb + off), "r"(n));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dsto[q] + so + T * 128), "l"(vb + off), "r"(n));
        }
        cp_mbar_arrive(&full[st]);
        if (u == 0) lookb(k0 + LA, Rn);
        if (++st == NST) st = 0, ph ^= 1;
      }
    };
    for (int k0 = 0; k0 < nt; k0 += 2 * LA) {
      block(k0, RA, RB);
      if (k0 + LA >= nt) break;
      block(k0 + LA, RB, RA);
    }
    if (false)
#endif
    for (int k0 = 0; k0 < nt; k0 += LA) {
#pragma unroll
      for (int u = 0; u < LA; ++u) {
        const int k = k0 + u;
        if (k >= nt) break;
        if (k >= NST) mbar_wait(&empty[st], ph);
#if X14_FRONT
        if (k == kw) pdl_wait();  // this tile holds a new row: prep must have written it
#endif
        const uint32_t so = st * STAGE;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int row = __shfl_sync(0xffffffffu, rows[u], (lane >> 3) + 4 * q);
          const int n = row >= 0 ? 16 : 0;
          const uint32_t off = n ? (uint32_t)row * rb : 0u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dsto[q] + so), "l"(kb + off), "r"(n));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dsto[q] + so + T * 128), "l"(vb + off), "r"(n));
        }
        cp_mbar_arrive(&full[st]);
        look(k + LA, rows[u]);
        if (++st == NST) st = 0, ph ^= 1;
      }
    }
    cp_wait<0>();
    return;  // the consumers merge and write everything below
  }
#if X14_FRONT
  named_bar(8, WS_THREADS);  // the mbarriers are initialized
#endif
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
#if X14_FRONT
  if constexpr (FOLD) {
    pdl_trigger();  // combine may launch early; it waits for this grid before reading partials
    {  // x47: E4M3 queries from the raw rows (RMSNorm over the 4 threads of a row, no RoPE on full layers)
      const int row = tid >> 2, c = tid & 3, h = row >> 6, r = row & 63;
      const uint32_t u[8] = {fq0.x, fq0.y, fq0.z, fq0.w, fq1.x, fq1.y, fq1.z, fq1.w};
      float2 x[8];
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        x[e] = __bfloat1622float2(*(const __nv_bfloat162*)&u[e]);
        ss = fmaf(x[e].x, x[e].x, fmaf(x[e].y, x[e].y, ss));
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      uint32_t o[4];
#pragma unroll
      for (int e = 0; e < 4; ++e)
        o[e] = (uint32_t)f2_to_e4m3x2(x[2 * e].x * rr, x[2 * e].y * rr) |
               ((uint32_t)f2_to_e4m3x2(x[2 * e + 1].x * rr, x[2 * e + 1].y * rr) << 16);
      *(uint4*)(QA + row * 128 + (((4 * h + c) ^ (r & 7)) << 4)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (nt > 0 && lo + (t0 + nt) * T > seq) {  // this CTA's range holds new rows: prep's per-warp code, 2 rows/warp
      const int q0 = 2 * w, s0 = q0 >> 3, kh = s0 & 1;
      const bool key = s0 < 2;
      const int rlo = lo + t0 * T, rhi = lo + (t0 + nt) * T;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = (q0 & 7) + e;
        const uint32_t raw = e ? fn1 : fn0;
        float2 x = __bfloat1622float2(*(const __nv_bfloat162*)&raw);
        if (key) {
          const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + RMS_EPS);
          x.x *= r;
          x.y *= r;
        }
        const float sc = 1.f / fsc;
        const uint16_t v8 = f2_to_e4m3x2(x.x * sc, x.y * sc);
        const int pos = seq + j;
        if (pos >= rlo && pos < rhi)
          *(uint16_t*)((key ? p.k_cache : p.v_cache) + (size_t)(e ? fc1 : fc0) * 128 + kh * 64 + 2 * lane) = v8;
        const int R = kh * 64 + (key ? 0 : 8) + j;  // QA's unused half of head kh: K rows 0-7, V rows 8-15
        *(uint16_t*)(QA + R * 128 + (((4 * (1 - kh) + (lane >> 3)) ^ j) << 4) + ((2 * lane) & 15)) = v8;
      }
    }
  } else {
  pdl_wait();  // prep's queries
  pdl_trigger();  // combine may launch early; it waits for this grid before reading partials
  {
    const int row = tid >> 2, c = tid & 3, h = row >> 6, r = row & 63, j = r >> 3;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (j < Lr) v = *(const uint4*)(p.q8 + ((size_t)(b * Lr + j) * p.Hq + 16 * hp + h * 8 + (r & 7)) * 64 + c * 16);
    *(uint4*)(QA + row * 128 + (((4 * h + c) ^ (r & 7)) << 4)) = v;
  }
  }
  fence_async_smem();
  named_bar(5, 512);
#endif
  float m_run[2] = {-INFINITY, -INFINITY};
  float oacc[36];  // 64 dims + the l column (64) and 7 zero columns
  int st = par - 2, ph = 0;  // NST is even: a parity's tiles keep to alternate stages
  {
#pragma unroll
    for (int e = 0; e < 36; ++e) oacc[e] = 0.f;
    const int tl = tid & 127, tok0 = 2 * wq;
    uint8_t* myVt = Vt + wg * 4608;
    // Descriptor low words, built once (opaque so the loop does not rebuild them from the thread
    // index); the high words are constants: SW128 (SBO 1024) and SW64 (SBO 512).
    constexpr uint32_t HI128 = 0x40000040u, HI64 = 0x80000020u;
    const uint32_t dq_lo = opaque((uint32_t)desc_sw128(QA + kvh * 8192) + 4 * kvh);
    const uint32_t dk_lo0 = opaque((uint32_t)desc_sw128(stages) + 4 * kvh);
    const uint32_t dv_lo = opaque((uint32_t)desc_sw64(myVt));
    const int bar_id = (int)opaque(1 + wg);
    const float scale = p.scale_log2 * *p.k_scale;
    uint32_t tsrc, tdst;
    vt_pack(kvh, wq, lane, tsrc, tdst);
    const uint32_t vt_s = pv_su32(myVt), st_s = pv_su32(stages) + T * 128;
    (void)tl;
    for (int k = par; k < nt; k += 2) {
      st += 2;
      if (st >= NST) st -= NST, ph ^= 1;
      mbar_wait(&full[st], ph);
      if constexpr (FOLD) {  // x47: this head's new K/V rows (zero-filled by the producers) from QA into the stage
        const int tb = lo + (t0 + k) * T;
        if (tb + T > seq) {
          const int tq = tid & 127, kv = tq >> 5, j = (tq >> 2) & 7, cc = tq & 3, kk = seq + j - tb;
          if (tq < 64 && kk >= 0 && kk < T)
            *(uint4*)(stages + st * STAGE + kv * (T * 128) + swz(kk, 4 * kvh + cc)) =
                *(const uint4*)(QA + (kvh * 64 + kv * 8 + j) * 128 + (((4 * (1 - kvh) + cc) ^ j) << 4));
          named_bar(bar_id, 128);
        }
      }
      vt_fp8_transpose_p(st_s + st * STAGE, vt_s, tsrc, tdst);  // e4m3 V^T, 4 KB
      fence_async_smem();
      named_bar(bar_id, 128);
      float sc[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) sc[e] = 0.f;
      const uint32_t dk_lo = dk_lo0 + st * (STAGE >> 4);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) wgmma_e4m3_ss(sc, desc_mk(dq_lo + 2 * ks, HI128), desc_mk(dk_lo + 2 * ks, HI128));
      wg_commit();
      wg_wait0();
      mbar_arrive(&empty[st]);  // K and V of this stage are consumed

      const int tbase = lo + (t0 + k) * T;
      if (!(tbase + T - 1 <= seq && (!p.window || tbase >= hi - p.window))) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // Row h sees keys [first, last] relative to this thread's column 2t: one range test per element.
          const int j = tok0 + h, qp = seq + j;
          const int first = (p.window ? qp - p.window + 1 : -0x40000000) - tbase - 2 * t;
          const int last = (j < Lr ? qp : -0x40000000) - tbase - 2 * t;
#pragma unroll
          for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int kk = n * 8 + e;
              if (kk < first || kk > last) sc[4 * n + 2 * h + e] = -INFINITY;
            }
        }
      }
      float alpha[2];
      bool moved = false;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) mx = fmaxf(mx, fmaxf(sc[4 * n + 2 * h], sc[4 * n + 2 * h + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run[h], mx * scale);
        const float m_use = m_new == -INFINITY ? 0.f : m_new;
        moved |= m_new != m_run[h];
        alpha[h] = ex2(m_run[h] - m_use);
        m_run[h] = m_new;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          // P kept as 2^8 p (<= 256) for its E4M3 rounding; the factor cancels in O / l.
          const float p0 = ex2(fmaf(sc[4 * n + 2 * h], scale, 8.f - m_use));
          const float p1 = ex2(fmaf(sc[4 * n + 2 * h + 1], scale, 8.f - m_use));
          sc[4 * n + 2 * h] = p0;
          sc[4 * n + 2 * h + 1] = p1;
        }
      }
      if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
        for (int n = 0; n < 9; ++n) {
          oacc[4 * n] *= alpha[0];
          oacc[4 * n + 1] *= alpha[0];
          oacc[4 * n + 2] *= alpha[1];
          oacc[4 * n + 3] *= alpha[1];
        }
      }
      pv_fp8_ld(oacc, sc, desc_mk(dv_lo, HI64));
      wg_commit();
      wg_wait0();
    }
  }
#if X14_TAIL
  if (ns != 1) {
    // x14 tail: the odd-tile warpgroup (par 1) of KV head kvh hands its state to the even-tile one (par 0) in
    // registers' own layout (thread tl <-> thread tl, float4 per 4 accumulators, no bank conflicts): O through
    // stage 1 + 2 kvh (an odd stage, free once both par-1 warpgroups consumed their last tile), m and l through its
    // own V^T buffer. par 0 merges with one ex2 pair per row and stores its rows' partials straight from registers.
    const int tl = tid & 127;
    float4* xo = (float4*)(stages + (1 + 2 * kvh) * STAGE);
    float4* xml = (float4*)(Vt + (2 + kvh) * 4608);
    float l[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) l[h] = __shfl_sync(0xffffffffu, oacc[32 + 2 * h], lane & ~3);  // column 64, t == 0
    if (par) {
      if (st >= 0) mbar_wait(&empty[st], ph);  // the other head's par-1 warpgroup consumed its last (odd) tile too
#pragma unroll
      for (int q = 0; q < 8; ++q) xo[q * 128 + tl] = make_float4(oacc[4 * q], oacc[4 * q + 1], oacc[4 * q + 2], oacc[4 * q + 3]);
      xml[tl] = make_float4(m_run[0], m_run[1], l[0], l[1]);
      named_arrive(6 + kvh, 256);
      return;
    }
    named_bar(6 + kvh, 256);
    const float4 pml = xml[tl];
    const float mc[2] = {pml.x, pml.y}, lc[2] = {pml.z, pml.w};
    float ea[2], ec[2], M[2], L[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      M[h] = fmaxf(m_run[h], mc[h]);
      const float Mu = M[h] == -INFINITY ? 0.f : M[h];
      ea[h] = ex2(m_run[h] - Mu);
      ec[h] = ex2(mc[h] - Mu);
      L[h] = ea[h] * l[h] + ec[h] * lc[h];
    }
    const size_t slot = (size_t)(hp * N + i) * PR;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 v = xo[q * 128 + tl];
      oacc[4 * q] = ea[0] * oacc[4 * q] + ec[0] * v.x;
      oacc[4 * q + 1] = ea[0] * oacc[4 * q + 1] + ec[0] * v.y;
      oacc[4 * q + 2] = ea[1] * oacc[4 * q + 2] + ec[1] * v.z;
      oacc[4 * q + 3] = ea[1] * oacc[4 * q + 3] + ec[1] * v.w;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pr = kvh * 64 + wq * 16 + h * 8 + g;
      float* dst = p.part_o + (slot + pr) * 64 + 2 * t;
#pragma unroll
      for (int n = 0; n < 8; ++n) __stcg((float2*)(dst + n * 8), make_float2(oacc[4 * n + 2 * h], oacc[4 * n + 2 * h + 1]));
      if (t == 0) __stcg((float2*)(p.part_ml + (slot + pr) * 2), make_float2(M[h], L[h]));
    }
    if constexpr (FZ) {  // att_e2e: one-node call. The last 128 of the N arrivals merge one row each (the former combine).
      static_assert(XS != 0 && Sp<XS>::B == 1 && Sp<XS>::L == 8, "FZ: the B = 1 verify instance");
      constexpr unsigned NA = Sp<XS>::N, KD = 128;
      __shared__ unsigned sRv;
      unsigned long long* const word = p.ctr + 1 + hp;
      const unsigned tk = rv_arrive<256>(word, NA, &sRv, 11);
      if (tk >= NA - KD) {
        const int e = (int)(tk - (NA - KD));
        uint2 graw;
        float vsc;
        merge_gate<16, 256>(p, e, 0, hp, QR, graw, vsc);  // inputs no one writes: loaded before the wait
        unsigned long long od = 0;
        rv_wait<256>(word, NA, tk, 11, od);
        merge_rows<16, 9, 256>(p, (float4*)stages, (float2*)(stages + 4096), 11, e, 0, hp, (size_t)(hp * N) * PR, N, QR, PR,
                               graw, vsc);
        rv_finish(word, KD, od);
      }
    }
    return;
  }
#endif
  named_bar(5, 512);  // all stages consumed (so all gathers landed): stages and Vt are reused below
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float l = __shfl_sync(0xffffffffu, oacc[32 + 2 * h], lane & ~3);  // column 64, held by t == 0
    const int r = wq * 16 + h * 8 + g;
    if (t == 0) {
      mML[(wg * 64 + r) * 2] = m_run[h];
      mML[(wg * 64 + r) * 2 + 1] = l;
    }
    float* o = mO + (size_t)(wg * 64 + r) * 64;
#pragma unroll
    for (int n = 0; n < 8; ++n) *(float2*)(o + n * 8 + 2 * t) = make_float2(oacc[4 * n + 2 * h], oacc[4 * n + 2 * h + 1]);
  }
  named_bar(5, 512);
  // Pair row pr = head * 64 + r merges warpgroups head (even tiles) and head + 2 (odd tiles).
  auto merged = [&](int pr, int d, float& M, float& l, float& o) {
    const int h = pr >> 6, r = pr & 63, a = h * 64 + r, c = (h + 2) * 64 + r;
    const float ma = mML[a * 2], mc = mML[c * 2];
    M = fmaxf(ma, mc);
    const float Mu = M == -INFINITY ? 0.f : M;
    const float ea = ex2(ma - Mu), ec = ex2(mc - Mu);
    l = ea * mML[a * 2 + 1] + ec * mML[c * 2 + 1];
    o = ea * mO[a * 64 + d] + ec * mO[c * 64 + d];
  };
  if (ns == 1) {
    const float vsc = *p.v_scale;
    const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
    for (int pr = w; pr < PR; pr += 16) {
      const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
      if (j >= Lr) continue;
      float M, l0, l1, o0, o1;
      merged(pr, 2 * lane, M, l0, o0);
      merged(pr, 2 * lane + 1, M, l1, o1);
      const float inv = l0 > 0.f ? vsc / l0 : 0.f;
      const float2 a = make_float2(o0 * inv, o1 * inv);
      const float rr = rsqrtf(warp_sum(a.x * a.x + a.y * a.y) * (1.f / 64.f) + RMS_EPS);
      const size_t tok = (size_t)(b * Lr + j);
      const float2 gt = __bfloat1622float2(
          *(const __nv_bfloat162*)(p.qkv + tok * W + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 2 * lane));
      const float g0 = 1.f / (1.f + __expf(-gt.x)), g1 = 1.f / (1.f + __expf(-gt.y));
      *(__nv_bfloat162*)(p.out + tok * p.Hq * 64 + head * 64 + 2 * lane) =
          __floats2bfloat162_rn(a.x * rr * g0, a.y * rr * g1);
    }
  } else {
    const size_t slot = (size_t)(hp * N + i) * PR;
    for (int idx = tid; idx < PR * 64; idx += 512) {
      const int pr = idx >> 6, d = idx & 63;
      float M, l, o;
      merged(pr, d, M, l, o);
      __stcg(p.part_o + (slot + pr) * 64 + d, o);
      if (d == 0) __stcg((float2*)(p.part_ml + (slot + pr) * 2), make_float2(M, l));
    }
  }
}

// ---------------------------------------------------------------------------------------------------
// x17: verify on full layers (window == 0, B >= 2) with the span split. CTA i owns global key tiles
// [i TT / Ne, (i+1) TT / Ne) of the batch's requests laid end to end (Ne = min(N, TT)), one segment per request it
// touches. Producers walk the range across request boundaries (the page-table lookahead keeps its own request
// cursor). A consumer warpgroup ends a non-final segment by storing its own partial from registers: parity 0 to slot
// i + b, parity 1 to the request's aux slot Ne + B + b (only the CTA holding request b's last tile can have a
// non-final segment in b), then resets and switches to the other Q buffer. The final segment ends as in x14 (register
// merge, slot i + b), or finishes its rows itself when it covers the whole request. Slots per head pair: Ne + 2B.
template <int NST>
constexpr int span_smem() { return NST * 64 * 256 + 4 * 4608 + 4 * 8192 + 2 * NST * 8 + 4 * NST * 64; }  // att_more spt

// The CTA's span in registers, identical in every warp: lane holds requests lane and lane + 32 (host: B <= 64).
template <int T, int XS = 0>
__device__ __forceinline__ void span_warp(const Params& p, int i, int& Ne, int& b0, int& t0, int& nt, int& seq0,
                                          int& n0, int& nseq) {
  const unsigned FULL = 0xffffffffu;
  const int lane = threadIdx.x & 31, B = p.B;
  int sq[2], n[2], pre[2], carry = 0;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int b = lane + 32 * h;
    sq[h] = b < B ? p.seq_lens[b] : 0;
    n[h] = b < B ? (sq[h] + p.L + T - 1) / T : 0;
    int x = n[h];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(FULL, x, o);
      if (lane >= o) x += y;
    }
    pre[h] = carry + x - n[h];
    carry += __shfl_sync(FULL, x, 31);
  }
  const int TT = carry;
  constexpr int SN = XS ? Sp<XS>::N : 1;
  int gt, ge;
  if (XS != 0 && TT >= SN) {  // x26: constant divisor
    Ne = SN;
    gt = (int)((long long)i * TT / SN);
    ge = (int)((long long)(i + 1) * TT / SN);
  } else {
    Ne = min((int)gridDim.x, TT);
    gt = (int)((long long)i * TT / Ne);
    ge = (int)((long long)(i + 1) * TT / Ne);
  }
  nt = ge - gt;
  int bb = __popc(__ballot_sync(FULL, n[0] > 0 && pre[0] + n[0] <= gt)) +
           __popc(__ballot_sync(FULL, n[1] > 0 && pre[1] + n[1] <= gt));
  bb = min(bb, B - 1);
  const int hb = bb >> 5, lb = bb & 31;
  const int preb = __shfl_sync(FULL, hb ? pre[1] : pre[0], lb);
  n0 = __shfl_sync(FULL, hb ? n[1] : n[0], lb);
  seq0 = __shfl_sync(FULL, hb ? sq[1] : sq[0], lb);
  const int b1 = min(bb + 1, B - 1);
  const int s1 = __shfl_sync(FULL, (b1 >> 5) ? sq[1] : sq[0], b1 & 31);
  nseq = bb + 1 < B ? s1 : 0;
  t0 = gt - preb;
  b0 = bb;
}

template <int NST, int XS = 0, bool SF = false>
__global__ void __launch_bounds__(WS_THREADS, 1) verify_span_kernel(const Params p_) {
  Params tmp_;
  const Params& p = specref<XS>(p_, tmp_);
  constexpr int T = 64, STAGE = T * 256, QR = 64, PR = 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* stages = smem;
  uint8_t* Vt = stages + NST * STAGE;  // [warpgroup][64 dims][64 keys] e4m3, 4 KB each
  uint8_t* QA = Vt + 4 * 4608;         // 2 buffers x [head][64 rows][128 bytes] e4m3; segment s uses buffer s & 1
  uint64_t* full = (uint64_t*)(QA + 4 * 8192);
  uint64_t* empty = full + NST;
  float* mO = (float*)stages;  // after the loop: [warpgroup][64 rows][64]
  float* mML = (float*)Vt;     // after the loop: [warpgroup][64 rows][2]

  const int i = blockIdx.x, hp = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int Ne, b0, t0, nt, seq0, n0, nseq0;
  span_warp<T, XS>(p, i, Ne, b0, t0, nt, seq0, n0, nseq0);
  if (i >= Ne) {  // more CTAs than tiles: idle, still ordered after prep
    pdl_wait();
    return;
  }
  if (tid == 0) {
    for (int k = 0; k < NST; ++k) {
      mbar_init(&full[k], 32 * WS_PRODUCERS);
      mbar_init(&empty[k], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const int Lr = p.L, ps = p.page_size, B = p.B;
  const int ke0 = min(nt, n0 - t0);  // CTA-local end of the first segment
  // x65 SF: raw loads first (consumer warps): this thread's 16 query dims of segments 0 and 1 (buffers 0 / 1), and this
  // warp's 4 new K/V rows (rows q = 4 w .. +3 of 64: segment q >> 5, then K h0, K h1, V h0, V h1 x 8 tokens).
  uint4 fq[2][2];
  uint32_t fn[4];
  long long fc[4];
  float fsc = 0.f;
  const int Wq = (2 * p.Hq + 2 * p.Hkv) * 64;
  if constexpr (SF) {
    if (w < 16) {
      const bool two = ke0 < nt;
      {
        const int row = tid >> 2, c = tid & 3, h = row >> 6, r = row & 63, j = r >> 3;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          fq[s][0] = fq[s][1] = make_uint4(0, 0, 0, 0);
          if (j < Lr && (s == 0 || two)) {
            const uint4* q = (const uint4*)(p.qkv + (size_t)((b0 + s) * Lr + j) * Wq + (16 * hp + 8 * h + (r & 7)) * 64 + 16 * c);
            fq[s][0] = __ldg(q);
            fq[s][1] = __ldg(q + 1);
          }
        }
      }
      const int q0 = 4 * w, sgq = q0 >> 5, s0 = (q0 & 31) >> 3, j0 = q0 & 7, kh = 2 * hp + (s0 & 1);
      const int col = (s0 < 2 ? p.Hq + kh : p.Hq + p.Hkv + kh) * 64;
      const bool ok = sgq == 0 || two;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        fn[e] = 0u;
        fc[e] = 0;
        if (ok && j0 + e < Lr) {
          const size_t tok = (size_t)(b0 + sgq) * Lr + j0 + e;
          fn[e] = __ldg((const unsigned int*)(p.qkv + tok * Wq + col + 2 * lane));
          fc[e] = __ldg((const long long*)p.cache_loc + tok);
        }
      }
      fsc = __ldg(s0 < 2 ? p.k_scale : p.v_scale);
    }
  }
  if (w < 16) {
    const int wgi = tid >> 7, row = 64 + ((tid >> 4) & 7), c = tid & 15;
    *(uint32_t*)(Vt + wgi * 4608 + row * 64 + c * 4) = row == 64 ? 0x38383838u : 0u;
  }
  const size_t sbase = (size_t)hp * (Ne + 2 * B);

  if (w >= 16) {  // producers: warp w - 16 gathers key rows 16 (w - 16) .. +15 of each tile, K and V
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");
    const uint32_t rb = (uint32_t)p.Hkv * 64;
    constexpr int LA = 4;  // att_more spt la4: lookahead = ring depth (wait_group LA-1 never limits the ring)
    const int pw = w - 16, c = lane & 7;
    const uint32_t ptS = pv_su32(empty + NST) + pw * (LA * 64);  // [warp][slot][16] int, entry r at 4 (r & 3) + (r >> 2)
    const uint8_t* kb = p.k_cache + hp * 128 + c * 16;
    const uint8_t* vb = p.v_cache + hp * 128 + c * 16;
    // Lookahead cursor (LA tiles ahead of the issue): request lb, its CTA-local end lke, tile offset loff
    // (request-local tile = k + loff), key bound lhi; lns = the next request's seq.
    int lb = b0, lke = ke0, loff = t0, lhi = seq0 + (SF ? 0 : Lr), lns = nseq0;  // x65 SF: new rows never gathered
    auto look = [&](int k, int slot) {
      if (k >= lke && k < nt) {
        ++lb;
        loff = -lke;
        lhi = lns + (SF ? 0 : Lr);
        lke = min(nt, lke + (lns + Lr + T - 1) / T);
        lns = lb + 1 < B ? p.seq_lens[lb + 1] : 0;
      }
      const int* pt = p.page_table + (size_t)lb * p.max_pages;
      const int kp = (k + loff) * T + 16 * pw + (lane & 15);
      const bool okp = k < nt && kp < lhi;
      if (lane < 16) {
        const uint32_t dst = ptS + slot * 64 + 4 * (4 * (lane & 3) + (lane >> 2));
        if (ps == 1 && okp) {
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(pt + kp) : "memory");
        } else {
          const int v = okp ? pt[kp / ps] * ps + kp % ps : -1;
          asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(dst), "r"(v) : "memory");
        }
      }
    };
#pragma unroll
    for (int u = 0; u < LA; ++u) {
      look(u, u);
      cp_commit();
    }
    named_bar(8, WS_THREADS);  // the mbarriers are initialized
    // The first tile holding a new row (position >= seq, written by prep) is in the first segment: a non-final first
    // segment ends with its request's last tile, which holds the new rows.
    const int kw = max(0, seq0 / T - t0);
    uint32_t dsto[4], dstv[4];  // x29: V rows use the stage_off_v layout
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      dsto[q] = pv_su32(stages) + swz(16 * pw + (lane >> 3) + 4 * q, c);
      dstv[q] = pv_su32(stages) + T * 128 + swz(16 * pw + (lane >> 3) + 4 * q, c);  // exp31: plain swz
    }
    int st = 0, ph = 1;
    for (int k0 = 0; k0 < nt; k0 += LA) {
#pragma unroll
      for (int u = 0; u < LA; ++u) {
        const int k = k0 + u;
        if (k >= nt) break;
        if (k >= NST) mbar_wait(&empty[st], ph);
        if (k == kw) pdl_wait();  // this tile holds a new row: prep must have written it
        const uint32_t so = st * STAGE;
        cp_wait<LA - 1>();  // slot u's entries (group of tile k - LA) have landed
        __syncwarp();
        int4 rv;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(rv.x), "=r"(rv.y), "=r"(rv.z), "=r"(rv.w) : "r"(ptS + u * 64 + 16 * (lane >> 3)) : "memory");
        __syncwarp();  // every lane has read slot u before it is refilled
        const int rvq[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int row = rvq[q];
          const int n = row >= 0 ? 16 : 0;
          const uint32_t off = n ? (uint32_t)row * rb : 0u;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dsto[q] + so), "l"(kb + off), "r"(n));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dstv[q] + so), "l"(vb + off), "r"(n));
        }
        cp_mbar_arrive(&full[st]);
        look(k + LA, u);
        cp_commit();
        if (++st == NST) st = 0, ph ^= 1;
      }
    }
    cp_wait<0>();
    return;  // the consumers merge and write everything below
  }
  named_bar(8, WS_THREADS);  // the mbarriers are initialized
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
  const int wu = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);  // att_more inl: warp-uniform
  const int wg = wu >> 2, kvh = wg & 1, par = wg >> 1, wq = wu & 3;
  if constexpr (SF) {
  pdl_trigger();  // combine may launch early; it waits for this grid before reading partials
  {  // x65 SF: E4M3 queries of segments 0 / 1 from the raw rows (RMSNorm over the 4 threads of a row; full layer, no RoPE)
    const int row = tid >> 2, c = tid & 3, h = row >> 6, r = row & 63;
    const int so = row * 128 + (((4 * h + c) ^ (r & 7)) << 4);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint32_t u[8] = {fq[s][0].x, fq[s][0].y, fq[s][0].z, fq[s][0].w, fq[s][1].x, fq[s][1].y, fq[s][1].z, fq[s][1].w};
      float2 x[8];
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        x[e] = __bfloat1622float2(*(const __nv_bfloat162*)&u[e]);
        ss = fmaf(x[e].x, x[e].x, fmaf(x[e].y, x[e].y, ss));
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      uint32_t o[4];
#pragma unroll
      for (int e = 0; e < 4; ++e)
        o[e] = (uint32_t)f2_to_e4m3x2(x[2 * e].x * rr, x[2 * e].y * rr) |
               ((uint32_t)f2_to_e4m3x2(x[2 * e + 1].x * rr, x[2 * e + 1].y * rr) << 16);
      *(uint4*)(QA + s * 16384 + so) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  {  // x65 SF: this warp's 4 new rows (prep's per-warp code): QA's unused half of the segment's buffer, and the cache
     // when the position lies in the segment's range of this CTA
    const int q0 = 4 * w, sgq = q0 >> 5, s0 = (q0 & 31) >> 3, j0 = q0 & 7, kh = s0 & 1;
    const bool key = s0 < 2;
    const int sq = sgq ? nseq0 : seq0;
    const int ke1 = min(nt, ke0 + (nseq0 + Lr + T - 1) / T);
    const int rlo = sgq ? 0 : t0 * T, rhi = sgq ? (ke1 - ke0) * T : (t0 + ke0) * T;
    const bool ok = sgq == 0 || ke0 < nt;
    const float sc = 1.f / fsc;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int j = j0 + e;
      float2 x = __bfloat1622float2(*(const __nv_bfloat162*)&fn[e]);
      if (key) {
        const float r = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + RMS_EPS);
        x.x *= r;
        x.y *= r;
      }
      const uint16_t v8 = f2_to_e4m3x2(x.x * sc, x.y * sc);
      const int pos = sq + j;
      if (ok && j < Lr && pos >= rlo && pos < rhi)
        *(uint16_t*)((key ? p.k_cache : p.v_cache) + (size_t)fc[e] * p.Hkv * 64 + (2 * hp + kh) * 64 + 2 * lane) = v8;
      const int R = kh * 64 + (key ? 0 : 8) + j;  // QA's unused half of head kh: K rows 0-7, V rows 8-15
      *(uint16_t*)(QA + sgq * 16384 + R * 128 + (((4 * (1 - kh) + (lane >> 3)) ^ j) << 4) + ((2 * lane) & 15)) = v8;
    }
  }
  } else {
  pdl_wait();  // prep's queries
  pdl_trigger();  // combine may launch early; it waits for this grid before reading partials
  {  // Q of the first segment's request into buffer 0, of the second's (if any) into buffer 1
    const int row = tid >> 2, c = tid & 3, h = row >> 6, r = row & 63, j = r >> 3;
    const int so = row * 128 + (((4 * h + c) ^ (r & 7)) << 4);
    uint4 v = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
    if (j < Lr) {
      v = *(const uint4*)(p.q8 + ((size_t)(b0 * Lr + j) * p.Hq + 16 * hp + h * 8 + (r & 7)) * 64 + c * 16);
      if (ke0 < nt) v1 = *(const uint4*)(p.q8 + ((size_t)((b0 + 1) * Lr + j) * p.Hq + 16 * hp + h * 8 + (r & 7)) * 64 + c * 16);
    }
    *(uint4*)(QA + so) = v;
    *(uint4*)(QA + 16384 + so) = v1;
  }
  }
  fence_async_smem();
  named_bar(5, 512);
  float m_run[2] = {-1e30f, -1e30f};  // att_next: finite floor, no -inf guard
  float oacc[36];  // 64 dims + the l column (64) and 7 zero columns
  int st = par - 2, ph = 0;  // NST is even: a parity's tiles keep to alternate stages
  // Current segment: request b, CTA-local end ke, request-local tile = k + toff, its seq; nseq = the next request's.
  int b = b0, sg = 0, ke = ke0, toff = t0, seq = seq0, nseq = nseq0;
  {
#pragma unroll
    for (int e = 0; e < 36; ++e) oacc[e] = 0.f;
    const int tok0 = 2 * wq;
    uint8_t* myVt = Vt + wg * 4608;
    constexpr uint32_t HI128 = 0x40000040u, HI64 = 0x80000020u;
    uint32_t dq_lo = opaque((uint32_t)desc_sw128(QA + kvh * 8192) + 4 * kvh);
    const uint32_t dk_lo0 = opaque((uint32_t)desc_sw128(stages) + 4 * kvh);
    const uint32_t dv_lo = opaque((uint32_t)desc_sw64(myVt));
    const uint64_t dv0 = desc_mk(dv_lo, HI64), dv1 = desc_mk(dv_lo + 2, HI64);  // att_more u2
    const int bar_id = (int)opaque(1 + wg);
    const float scale = p.scale_log2 * *p.k_scale;
    // x31lt: this warp transposes chunk wq of its head, both k-steps (LDSM.T + PRMT + STSM)
    uint32_t tsrc, tdst0, tdst1, tsel;
    {
      const VtxLane L = vtx_lane(2 * kvh + (wq >> 1), lane);
      asm volatile("mov.b32 %0, %1;" : "=r"(tsrc) : "r"((wq & 1) ? L.src1 : L.src0));
      asm volatile("mov.b32 %0, %1;" : "=r"(tdst0) : "r"(pv_su32(myVt) + L.dst0 + 1024 * (wq & 1)));
      asm volatile("mov.b32 %0, %1;" : "=r"(tdst1) : "r"(pv_su32(myVt) + L.dst1 + 1024 * (wq & 1)));
      asm volatile("mov.b32 %0, %1;" : "=r"(tsel) : "r"(L.sel));
    }
    const uint32_t st_s = pv_su32(stages) + T * 128;
    // End of a non-final segment: this warpgroup's partial straight from registers, then the next request.
    auto seg_end = [&]() {
      if (X17_FIX & 1) wg_wait0();  // nothing in flight: tells ptxas the accumulators are settled
      const size_t slot = (sbase + (par ? Ne + B + b : i + b)) * PR;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float l = __shfl_sync(0xffffffffu, oacc[32 + 2 * h], lane & ~3);  // column 64, held by t == 0
        const int pr = kvh * 64 + wq * 16 + h * 8 + g;
        float* dst = p.part_o + (slot + pr) * 64 + 2 * t;
#pragma unroll
        for (int n = 0; n < 8; ++n) __stcg((float2*)(dst + n * 8), make_float2(oacc[4 * n + 2 * h], oacc[4 * n + 2 * h + 1]));
        if (t == 0) __stcg((float2*)(p.part_ml + (slot + pr) * 2), make_float2(m_run[h], l));
        m_run[h] = -1e30f;
      }
#pragma unroll
      for (int e = 0; e < 36; ++e) oacc[e] = 0.f;
      ++b;
      ++sg;
      seq = nseq;
      nseq = b + 1 < B ? p.seq_lens[b + 1] : 0;
      toff = -ke;
      ke = min(nt, ke + (seq + Lr + T - 1) / T);
      dq_lo = (sg & 1) ? dq_lo + (16384 >> 4) : dq_lo - (16384 >> 4);
      if (sg >= 2) {  // a third segment (short requests only): the head's two warpgroups reload this buffer
        named_bar(9 + kvh, 256);
        const int tp = (tid & 127) + 128 * par, r = tp >> 2, c = tp & 3, j = r >> 3;
        if constexpr (SF) {  // x65 SF: Q from qkv, and this head's 16 new rows (2 per warp) as at the start
          uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
          const int wv = tp >> 5;
          uint32_t nr[2] = {0u, 0u};
          long long cl[2] = {0, 0};
          if (j < Lr) {
            const uint4* q = (const uint4*)(p.qkv + (size_t)(b * Lr + j) * Wq + (16 * hp + 8 * kvh + (r & 7)) * 64 + 16 * c);
            a0 = __ldg(q);
            a1 = __ldg(q + 1);
          }
          const bool key = wv < 4;
          const int col = (key ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * hp + kvh) * 64;
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jj = (2 * wv + e) & 7;
            if (jj < Lr) {
              const size_t tok = (size_t)b * Lr + jj;
              nr[e] = __ldg((const unsigned int*)(p.qkv + tok * Wq + col + 2 * lane));
              cl[e] = __ldg((const long long*)p.cache_loc + tok);
            }
          }
          const float sc = 1.f / __ldg(key ? p.k_scale : p.v_scale);
          {
            const uint32_t u[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float2 x[8];
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              x[e] = __bfloat1622float2(*(const __nv_bfloat162*)&u[e]);
              ss = fmaf(x[e].x, x[e].x, fmaf(x[e].y, x[e].y, ss));
            }
            ss += __shfl_xor_sync(0xffffffffu, ss, 1);
            ss += __shfl_xor_sync(0xffffffffu, ss, 2);
            const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
            uint32_t o[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
              o[e] = (uint32_t)f2_to_e4m3x2(x[2 * e].x * rr, x[2 * e].y * rr) |
                     ((uint32_t)f2_to_e4m3x2(x[2 * e + 1].x * rr, x[2 * e + 1].y * rr) << 16);
            *(uint4*)(QA + (sg & 1) * 16384 + (kvh * 64 + r) * 128 + (((4 * kvh + c) ^ (r & 7)) << 4)) =
                make_uint4(o[0], o[1], o[2], o[3]);
          }
          const int rhi = (ke + toff) * T;  // this segment covers request-local positions [0, rhi)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int jj = (2 * wv + e) & 7;
            float2 x = __bfloat1622float2(*(const __nv_bfloat162*)&nr[e]);
            if (key) {
              const float rr = rsqrtf(warp_sum(x.x * x.x + x.y * x.y) * (1.f / 64.f) + RMS_EPS);
              x.x *= rr;
              x.y *= rr;
            }
            const uint16_t v8 = f2_to_e4m3x2(x.x * sc, x.y * sc);
            if (jj < Lr && seq + jj < rhi)
              *(uint16_t*)((key ? p.k_cache : p.v_cache) + (size_t)cl[e] * p.Hkv * 64 + (2 * hp + kvh) * 64 + 2 * lane) = v8;
            const int R = kvh * 64 + (key ? 0 : 8) + jj;
            *(uint16_t*)(QA + (sg & 1) * 16384 + R * 128 + (((4 * (1 - kvh) + (lane >> 3)) ^ jj) << 4) + ((2 * lane) & 15)) = v8;
          }
        } else {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (j < Lr) v = *(const uint4*)(p.q8 + ((size_t)(b * Lr + j) * p.Hq + 16 * hp + kvh * 8 + (r & 7)) * 64 + c * 16);
        *(uint4*)(QA + (sg & 1) * 16384 + (kvh * 64 + r) * 128 + (((4 * kvh + c) ^ (r & 7)) << 4)) = v;
        }
        fence_async_smem();
        named_bar(9 + kvh, 256);
      }
    };
    auto tile = [&](int k) {
      st += 2;
      if (st >= NST) st -= NST, ph ^= 1;
      mbar_wait(&full[st], ph);
      if constexpr (SF) {  // x65 SF: this head's new K/V rows (zero-filled by the producers) from QA into the stage
        const int tb = (k + toff) * T;
        if (tb + T > seq) {
          const int tq = tid & 127, kv = tq >> 5, j = (tq >> 2) & 7, cc = tq & 3, kk = seq + j - tb;
          if (tq < 64 && j < Lr && kk >= 0 && kk < T)
            *(uint4*)(stages + st * STAGE + kv * (T * 128) + swz(kk, 4 * kvh + cc)) =
                *(const uint4*)(QA + (sg & 1) * 16384 + (kvh * 64 + kv * 8 + j) * 128 + (((4 * (1 - kvh) + cc) ^ j) << 4));
          named_bar(bar_id, 128);
        }
      }
      vtx_unit2(st_s + st * STAGE + tsrc, tdst0, tdst1, tsel);  // x31lt: e4m3 V^T, 4 KB (FA3 LDSM.T recipe)
      fence_async_smem();
      named_bar(bar_id, 128);
      float sc[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) sc[e] = 0.f;
      const uint32_t dk_lo = dk_lo0 + st * (STAGE >> 4);
      const uint64_t dq0 = desc_mk(dq_lo, HI128), dq1 = desc_mk(dq_lo + 2, HI128);  // att_more u3
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) wgmma_e4m3_ss(sc, ks ? dq1 : dq0, desc_mk(dk_lo + 2 * ks, HI128));
      wg_commit();
      wg_wait0();
      mbar_arrive(&empty[st]);  // K and V of this stage are consumed

      const int tbase = (k + toff) * T;
      if (tbase + T - 1 > seq) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int j = tok0 + h;
          const int last = (j < Lr ? seq + j : -0x40000000) - tbase - 2 * t;
#pragma unroll
          for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int kk = n * 8 + e;
              if (kk > last) sc[4 * n + 2 * h + e] = -INFINITY;
            }
        }
      }
      float alpha[2];
      bool moved = false;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = fmaxf(sc[2 * h], sc[2 * h + 1]);
#pragma unroll
        for (int n = 1; n < 8; ++n) mx = fmaxf(mx, fmaxf(sc[4 * n + 2 * h], sc[4 * n + 2 * h + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run[h], mx * scale);
        const float m_use = m_new;  // >= -1e30: finite
        moved |= m_new != m_run[h];
        alpha[h] = ex2(m_run[h] - m_use);
        m_run[h] = m_new;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float p0 = ex2(fmaf(sc[4 * n + 2 * h], scale, 8.f - m_use));
          const float p1 = ex2(fmaf(sc[4 * n + 2 * h + 1], scale, 8.f - m_use));
          sc[4 * n + 2 * h] = p0;
          sc[4 * n + 2 * h + 1] = p1;
        }
      }
      if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
        for (int n = 0; n < 9; ++n) {
          oacc[4 * n] *= alpha[0];
          oacc[4 * n + 1] *= alpha[0];
          oacc[4 * n + 2] *= alpha[1];
          oacc[4 * n + 3] *= alpha[1];
        }
      }
      pv_fp8_ld2(oacc, sc, dv0, dv1);
      wg_commit();
      wg_wait0();
    };
#if X17_FIX & 2
    int k = par;
    for (;;) {  // one tile loop per segment; a segment this parity has no tile in just ends
      for (; k < ke; k += 2) tile(k);
      if (ke >= nt) break;
      seg_end();
    }
#else
    for (int k = par; k < nt; k += 2) {
      while (k >= ke) seg_end();
      tile(k);
    }
    while (ke < nt) seg_end();  // segments after this parity's last tile
#endif
  }
  // The final segment covers its whole request (it starts at the request's first tile and the CTA ends with the
  // request): combine skips the request, so finish its rows here (v88's ns == 1 path).
  const bool whole = (sg > 0 || t0 == 0) && nt + toff == (seq + Lr + T - 1) / T;
  if (!whole) {  // x14 tail: register merge of the two parities, partial to slot i + b
    const int tl = tid & 127;
    float4* xo = (float4*)(stages + (1 + 2 * kvh) * STAGE);
    float4* xml = (float4*)(Vt + (2 + kvh) * 4608);
    float l[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) l[h] = __shfl_sync(0xffffffffu, oacc[32 + 2 * h], lane & ~3);  // column 64, t == 0
    if (par) {
      if (st >= 0) mbar_wait(&empty[st], ph);  // the other head's par-1 warpgroup consumed its last (odd) tile too
#pragma unroll
      for (int q = 0; q < 8; ++q) xo[q * 128 + tl] = make_float4(oacc[4 * q], oacc[4 * q + 1], oacc[4 * q + 2], oacc[4 * q + 3]);
      xml[tl] = make_float4(m_run[0], m_run[1], l[0], l[1]);
      named_arrive(6 + kvh, 256);
      return;
    }
    named_bar(6 + kvh, 256);
    const float4 pml = xml[tl];
    const float mc[2] = {pml.x, pml.y}, lc[2] = {pml.z, pml.w};
    float ea[2], ec[2], M[2], L[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      M[h] = fmaxf(m_run[h], mc[h]);
      const float Mu = M[h] == -INFINITY ? 0.f : M[h];
      ea[h] = ex2(m_run[h] - Mu);
      ec[h] = ex2(mc[h] - Mu);
      L[h] = ea[h] * l[h] + ec[h] * lc[h];
    }
    const size_t slot = (sbase + i + b) * PR;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 v = xo[q * 128 + tl];
      oacc[4 * q] = ea[0] * oacc[4 * q] + ec[0] * v.x;
      oacc[4 * q + 1] = ea[0] * oacc[4 * q + 1] + ec[0] * v.y;
      oacc[4 * q + 2] = ea[1] * oacc[4 * q + 2] + ec[1] * v.z;
      oacc[4 * q + 3] = ea[1] * oacc[4 * q + 3] + ec[1] * v.w;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pr = kvh * 64 + wq * 16 + h * 8 + g;
      float* dst = p.part_o + (slot + pr) * 64 + 2 * t;
#pragma unroll
      for (int n = 0; n < 8; ++n) __stcg((float2*)(dst + n * 8), make_float2(oacc[4 * n + 2 * h], oacc[4 * n + 2 * h + 1]));
      if (t == 0) __stcg((float2*)(p.part_ml + (slot + pr) * 2), make_float2(M[h], L[h]));
    }
    return;
  }
  named_bar(5, 512);  // all stages consumed (so all gathers landed): stages and Vt are reused below
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float l = __shfl_sync(0xffffffffu, oacc[32 + 2 * h], lane & ~3);  // column 64, held by t == 0
    const int r = wq * 16 + h * 8 + g;
    if (t == 0) {
      mML[(wg * 64 + r) * 2] = m_run[h];
      mML[(wg * 64 + r) * 2 + 1] = l;
    }
    float* o = mO + (size_t)(wg * 64 + r) * 64;
#pragma unroll
    for (int n = 0; n < 8; ++n) *(float2*)(o + n * 8 + 2 * t) = make_float2(oacc[4 * n + 2 * h], oacc[4 * n + 2 * h + 1]);
  }
  named_bar(5, 512);
  auto merged = [&](int pr, int d, float& M, float& l, float& o) {
    const int h = pr >> 6, r = pr & 63, a = h * 64 + r, c = (h + 2) * 64 + r;
    const float ma = mML[a * 2], mc = mML[c * 2];
    M = fmaxf(ma, mc);
    const float Mu = M == -INFINITY ? 0.f : M;
    const float ea = ex2(ma - Mu), ec = ex2(mc - Mu);
    l = ea * mML[a * 2 + 1] + ec * mML[c * 2 + 1];
    o = ea * mO[a * 64 + d] + ec * mO[c * 64 + d];
  };
  const float vsc = *p.v_scale;
  const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
  for (int pr = w; pr < PR; pr += 16) {
    const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
    if (j >= Lr) continue;
    float M, l0, l1, o0, o1;
    merged(pr, 2 * lane, M, l0, o0);
    merged(pr, 2 * lane + 1, M, l1, o1);
    const float inv = l0 > 0.f ? vsc / l0 : 0.f;
    const float2 a = make_float2(o0 * inv, o1 * inv);
    const float rr = rsqrtf(warp_sum(a.x * a.x + a.y * a.y) * (1.f / 64.f) + RMS_EPS);
    const size_t tok = (size_t)(b * Lr + j);
    const float2 gt = __bfloat1622float2(
        *(const __nv_bfloat162*)(p.qkv + tok * W + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 2 * lane));
    const float g0 = 1.f / (1.f + __expf(-gt.x)), g1 = 1.f / (1.f + __expf(-gt.y));
    *(__nv_bfloat162*)(p.out + tok * p.Hq * 64 + head * 64 + 2 * lane) =
        __floats2bfloat162_rn(a.x * rr * g0, a.y * rr * g1);
  }
}

// ---------------------------------------------------------------------------------------------------
// combine: grid (PR / RPC, B, Hkv/2), 256 threads = RPC rows x SL split lanes x 16 float4 columns.
// Each thread merges every SL-th partial of its row, U loads per round, then the SL lanes merge in shared memory.
// x7 (round 37 H1 + H2): the gate row and v_scale are inputs that neither prep nor attend writes, so they are
// loaded before griddepcontrol.wait; and each lane issues all U of its partial loads (predicated on k < S) before
// any merge math, so a request with S <= U * SL partials costs one dependent L2 round instead of 2-4.
// x17 AUX (with WS false): the span-split verify layout, slots hp (N + 2B) + c + b plus request b's aux slot
// hp (N + 2B) + N + B + b, read when the CTA holding b's last tile continues into b + 1.
template <int T, int SL, bool WS, int U, bool AUX = false, int XS = 0>
__global__ void __launch_bounds__(SL > 16 ? SL * 16 : 256, SL <= 8 ? (U >= 8 ? 2 : 4) : 1) combine_kernel(const Params p_, int PR_, int QR_) {
  Params tmp_;
  const Params& p = specref<XS>(p_, tmp_);
  const int PR = XS ? 16 * Sp<XS>::L : PR_, QR = XS ? 8 * Sp<XS>::L : QR_;
  constexpr int RPC = SL > 16 ? 1 : 16 / SL;
  __shared__ int pre[65], cs[65];
  __shared__ float4 so[RPC][SL][16];
  __shared__ float2 sml[RPC][SL];
  tile_prefix<T>(p, pre);
  const int TT = pre[p.B];
  const int b = blockIdx.y, hp = blockIdx.z, N = WS ? p.N : min(p.N, TT);
  int c0, c1;
  if (WS) {
    request_ctas(p, pre, cs, N);
    c0 = cs[b];
    c1 = cs[b + 1] - 1;
  } else {
    c0 = owner(pre[b], N, TT);
    c1 = owner(pre[b + 1] - 1, N, TT);
  }
  int aux = 0;
  if constexpr (AUX) aux = b + 1 < p.B && owner(pre[b + 1], N, TT) == c1;
  if (c0 == c1 && !aux) {  // one CTA finished this request itself; still order this grid after the attend grid
    pdl_wait();
    return;
  }
  const int tid = threadIdx.x, d4 = tid & 15, sl = (tid >> 4) % SL, rl = (tid >> 4) / SL;
  const int pr = blockIdx.x * RPC + rl;
  const int kh = pr / QR, r = pr % QR, j = r >> 3, head = 16 * hp + kh * 8 + (r & 7);
  const int Sn = c1 - c0 + 1, S = Sn + aux;
  const int W = (2 * p.Hq + 2 * p.Hkv) * 64;
  const size_t tok = (size_t)(b * p.L + j);
  const __nv_bfloat16* gptr = p.qkv + tok * W + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 4 * d4;
  uint2 graw = make_uint2(0u, 0u);
  float vsc = 0.f;
  if (sl == 0) {  // only split lane 0 of a row finishes it
    vsc = *p.v_scale;
    if (j < p.L) graw = *(const uint2*)gptr;
  }
  pdl_wait();  // the attend grid's partials are visible from here on
  const size_t first = WS ? (size_t)(hp * N + c0) * PR + pr
                     : AUX ? (size_t)(hp * (N + 2 * p.B) + c0 + b) * PR + pr : (size_t)(hp * (N + p.B) + c0 + b) * PR + pr;
  const size_t auxat = (size_t)(hp * (N + 2 * p.B) + N + p.B + b) * PR + pr;
  (void)Sn;
  (void)auxat;
  float m = -INFINITY, l = 0.f;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    for (int k0 = sl; k0 < S; k0 += U * SL) {
      float2 ml[U > 0 ? U : 1];
      float4 v[U > 0 ? U : 1];
#pragma unroll
      for (int u = 0; u < U; ++u) {  // all loads issued before the first use
        const int k = k0 + u * SL;
        ml[u] = make_float2(-INFINITY, 0.f);
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < S) {
          size_t at = first + (size_t)k * PR;
          if constexpr (AUX) at = k >= Sn ? auxat : at;
          ml[u] = __ldcg((const float2*)(p.part_ml + at * 2));
          v[u] = __ldcg((const float4*)(p.part_o + at * 64) + d4);
        }
      }
      float mn = m;
#pragma unroll
      for (int u = 0; u < U; ++u) mn = fmaxf(mn, ml[u].x);
      if (mn == -INFINITY) continue;
      const float al = ex2(m - mn);
      l *= al;
      o = make_float4(o.x * al, o.y * al, o.z * al, o.w * al);
#pragma unroll
      for (int u = 0; u < U; ++u) {  // empty slots: e = 0 and v = 0
        const float e = ex2(ml[u].x - mn);
        l += ml[u].y * e;
        o = make_float4(o.x + v[u].x * e, o.y + v[u].y * e, o.z + v[u].z * e, o.w + v[u].w * e);
      }
      m = mn;
    }
  }
  if (SL > 1) {
    so[rl][sl][d4] = o;
    if (d4 == 0) sml[rl][sl] = make_float2(m, l);
    __syncthreads();
    if constexpr (SL > 16) {  // first fold groups of 8 lanes, so lane 0 merges SL / 8 entries
      float M8 = -INFINITY, l8 = 0.f;
      float4 o8 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (!(sl & 7)) {
#pragma unroll
        for (int k = 0; k < 8; ++k) M8 = fmaxf(M8, sml[rl][sl + k].x);
        const float Mu = M8 == -INFINITY ? 0.f : M8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float e = ex2(sml[rl][sl + k].x - Mu);
          const float4 v = so[rl][sl + k][d4];
          l8 += sml[rl][sl + k].y * e;
          o8 = make_float4(o8.x + v.x * e, o8.y + v.y * e, o8.z + v.z * e, o8.w + v.w * e);
        }
      }
      __syncthreads();
      if (!(sl & 7)) {
        so[rl][sl][d4] = o8;
        if (d4 == 0) sml[rl][sl] = make_float2(M8, l8);
      }
      __syncthreads();
    }
    if (sl) return;
    constexpr int SS = SL > 16 ? 8 : 1;
    float M = -INFINITY;
#pragma unroll
    for (int k = 0; k < SL; k += SS) M = fmaxf(M, sml[rl][k].x);
    if (M == -INFINITY) M = 0.f;
    o = make_float4(0.f, 0.f, 0.f, 0.f);
    l = 0.f;
#pragma unroll
    for (int k = 0; k < SL; k += SS) {
      const float e = ex2(sml[rl][k].x - M);
      const float4 v = so[rl][k][d4];
      l += sml[rl][k].y * e;
      o = make_float4(o.x + v.x * e, o.y + v.y * e, o.z + v.z * e, o.w + v.w * e);
    }
  }
  // 16 consecutive lanes hold the row's 64 values: RMSNorm x sigmoid(gate).
  const float inv = l > 0.f ? vsc / l : 0.f;
  o = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
  float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
#pragma unroll
  for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffu << (threadIdx.x & 16), ss, k, 16);
  const float rr = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  if (j >= p.L) return;
  const float2 ga = __bfloat1622float2(*(const __nv_bfloat162*)&graw.x);
  const float2 gb = __bfloat1622float2(*(const __nv_bfloat162*)&graw.y);
  auto sig = [](float x) { return 1.f / (1.f + __expf(-x)); };
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(o.x * rr * sig(ga.x), o.y * rr * sig(ga.y));
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(o.z * rr * sig(gb.x), o.w * rr * sig(gb.y));
  uint2 res;
  res.x = *(const uint32_t*)&r0;
  res.y = *(const uint32_t*)&r1;
  *(uint2*)(p.out + tok * p.Hq * 64 + head * 64 + 4 * d4) = res;
}

static cudaLaunchAttribute pdl_attr() {
  cudaLaunchAttribute a;
  a.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a.val.programmaticStreamSerializationAllowed = 1;
  return a;
}

template <int T, int SL, bool WS, int U, bool AUX = false, int XS = 0>
static void launch_combine(const Params& p, int PR, int QR, cudaStream_t st, int dyn = 0) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(SL > 16 ? PR : PR / (16 / SL), p.B, p.Hkv / 2);
  cfg.blockDim = dim3(SL > 16 ? SL * 16 : 256);
  cfg.stream = st;
  if (dyn) {  // x65: the dynamic smem only keeps two CTAs off one SM (the kernel never touches it)
    auto k = combine_kernel<T, SL, WS, U, AUX, XS>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cfg.dynamicSmemBytes = dyn;
  }
  cudaLaunchAttribute attr[1] = {pdl_attr()};
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, combine_kernel<T, SL, WS, U, AUX, XS>, p, PR, QR);
}

// Host code = SL + 256 U (from _split_lanes). The WS path has no 1024-thread combine (64 -> 16 lanes x 9 loads).
template <int T, bool WS>
static void launch_combine_sel(const Params& p, int PR, int QR, cudaStream_t st, int code) {
  switch (code) {
    case 1 + 256 * 1: launch_combine<T, 1, WS, 1>(p, PR, QR, st); break;
    case 2 + 256 * 1: launch_combine<T, 2, WS, 1>(p, PR, QR, st); break;
    case 4 + 256 * 1: launch_combine<T, 4, WS, 1>(p, PR, QR, st); break;
    case 1 + 256 * 4: launch_combine<T, 1, WS, 4>(p, PR, QR, st); break;
    case 2 + 256 * 4: launch_combine<T, 2, WS, 4>(p, PR, QR, st); break;
    case 4 + 256 * 4: launch_combine<T, 4, WS, 4>(p, PR, QR, st); break;
    case 8 + 256 * 4: launch_combine<T, 8, WS, 4>(p, PR, QR, st); break;
    case 16 + 256 * 4: launch_combine<T, 16, WS, 4>(p, PR, QR, st); break;
    case 64 + 256 * 5:
      if constexpr (WS) launch_combine<T, 16, true, 9>(p, PR, QR, st);
      else launch_combine<T, 64, false, 5>(p, PR, QR, st);
      break;
    default: launch_combine<T, 16, WS, 9>(p, PR, QR, st); break;
  }
}

// x17: span-split verify combine (code SL + 256 U from _split_lanes_span: U = 2 at SL <= 4, else 16 x 9).
template <int T>
static void launch_combine_aux(const Params& p, int PR, int QR, cudaStream_t st, int code) {
  switch (code) {
    case 1 + 256 * 2: launch_combine<T, 1, false, 2, true>(p, PR, QR, st); break;
    case 2 + 256 * 2: launch_combine<T, 2, false, 2, true>(p, PR, QR, st); break;
    case 4 + 256 * 2: launch_combine<T, 4, false, 2, true>(p, PR, QR, st); break;
    case 2 + 256 * 4: launch_combine<T, 2, false, 4, true>(p, PR, QR, st); break;
    case 2 + 256 * 8: launch_combine<T, 2, false, 8, true>(p, PR, QR, st); break;
    default: launch_combine<T, 16, false, 9, true>(p, PR, QR, st); break;
  }
}

template <int WNST, int XS = 0, bool SF = false>
static void launch_span(const Params& p, cudaStream_t st) {
  const int smem = span_smem<WNST>();
  auto k = verify_span_kernel<WNST, XS, SF>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.N, p.Hkv / 2);
  cfg.blockDim = dim3(WS_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1] = {pdl_attr()};
  cfg.attrs = attr;
  cfg.numAttrs = SF ? 0 : 1;  // x65 SF: verify_span preps itself and is the call's first kernel
  cudaLaunchKernelEx(&cfg, k, p);
}

template <int WNST, int XS = 0, bool ROOT = false, bool FZ = false>
static void launch_ws(const Params& p, cudaStream_t st) {
  const int smem = ws_smem<WNST>(p.B);
  auto k = verify_ws_kernel<WNST, XS, FZ>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.N, p.Hkv / 2);
  cfg.blockDim = dim3(WS_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1] = {pdl_attr()};
  cfg.attrs = attr;
  cfg.numAttrs = ROOT ? 0 : 1;  // x47: the folded B = 1 verify is the call's first kernel
  cudaLaunchKernelEx(&cfg, k, p);
}

// The attend launch (FZU > 0: att_e2e one node, the combine is fused into the kernel's tail; FZU = U loads per merge lane).
template <int LT, int T, int NST, int FZU>
static void launch_attend(const Params& p, int smem, cudaStream_t st) {
  constexpr int NW = 2 * warps_t(LT, T) * warps_q(LT);
  if constexpr (FZU > 0 && LT != 1) return;
  else {
    auto k = attend_kernel<LT, T, NST, 0, FZU>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.N, p.Hkv / 2);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1] = {pdl_attr()};
    cfg.attrs = attr;
    cfg.numAttrs = (X27_FOLD && LT == 1) ? 0 : 1;  // FR: attend is the call's first kernel (no prep before it)
    cudaLaunchKernelEx(&cfg, k, p);
  }
}

// fl bit 0: skip prep; bit 1: skip combine (timing only); bit 2: x17 span-split verify; bits 4-6: att_e2e fused attend (U).
// wnst: verify ring depth.
template <int LT, int T, int NST>
static cudaError_t launch_t(const Params& p, int sl, int cluster, cudaStream_t st, int fl, int wnst) {
  constexpr int NW = 2 * warps_t(LT, T) * warps_q(LT);
  constexpr int PR = 16 * LT;
  if constexpr (NST == 4) if (cluster > 0) {
    const int smem = smem_bytes<LT, T>(NST) + LT * 256;
    auto k = attend_cluster_kernel<LT, T, NST>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (cluster > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cluster, p.B, p.Hkv / 2);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cluster;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, p);
    return cudaGetLastError();
  }
  const int rows = p.B * p.L * (p.Hq + 2 * p.Hkv);
  constexpr bool SF = X65_SF && LT == 8;  // x65: span verify preps itself
  if (!(X27_FOLD && LT == 1) && !(fl & 1) && !(SF && cluster < 0 && (fl & 4)))
    prep_kernel<0><<<(rows + 7) / 8, 256, 0, st>>>(p);  // FR: attend preps
  if (LT == 8 && cluster < 0 && (fl & 4)) {  // x17: span-split verify on full layers (host: window 0, 2 <= B <= 64)
    if (wnst == 8) launch_span<8, 0, SF>(p, st);
    else launch_span<10, 0, SF>(p, st);
    if (!(fl & 2)) launch_combine_aux<T>(p, PR, 8 * LT, st, sl);
    return cudaGetLastError();
  }
  if (LT == 8 && cluster < 0) {  // warp-specialized verify (host guarantees N >= B)
    switch (wnst) {
      case 4: launch_ws<4>(p, st); break;
      case 6: launch_ws<6>(p, st); break;
      case 8: launch_ws<8>(p, st); break;
      case 10: launch_ws<10>(p, st); break;
      default: launch_ws<12>(p, st); break;
    }
    if (!(fl & 2)) launch_combine_sel<T, true>(p, PR, 8 * LT, st, sl);
    return cudaGetLastError();
  }

  const int smem = smem_bytes<LT, T>(NST) + (p.B + 1) * 4;
  const int fzu = X66_ATT && LT == 1 && p.N > 1 ? (fl >> 4) & 7 : 0;  // att_e2e: one node, U loads per merge lane
  switch (fzu) {
    case 3: launch_attend<LT, T, NST, 3>(p, smem, st); break;
    case 4: launch_attend<LT, T, NST, 4>(p, smem, st); break;
    case 5: launch_attend<LT, T, NST, 5>(p, smem, st); break;
    default: launch_attend<LT, T, NST, 0>(p, smem, st); break;
  }
  if (p.N > 1 && !(fl & 2) && !fzu) launch_combine_sel<T, false>(p, PR, 8 * LT, st, sl);
  return cudaGetLastError();
}

}  // namespace fa

namespace fa {
// x26: the chain of one scored full-layer shape, every launch compile-time (host: Params match Sp<XS>).
// CSL / CU: the combine's split lanes and loads per lane (the host's _split_lanes / _split_lanes_span code).
template <int XS, int NST, int WNST, int CSL, int CU>
static cudaError_t launch_spec(const Params& p, cudaStream_t st) {
  constexpr int LT = Sp<XS>::L, T = 64, PR = 16 * LT, B = Sp<XS>::B;
  constexpr int rows = B * LT * 20;
  constexpr bool VF = X47_FOLD && LT == 8 && B == 1;  // x47: verify_ws preps itself
  if constexpr (!(X27_FOLD && LT == 1) && !VF) prep_kernel<XS><<<(rows + 7) / 8, 256, 0, st>>>(p);  // FR: attend preps
  if constexpr (LT == 8) {
    if constexpr (B >= 2) {  // x17 span split + aux combine
      launch_span<WNST, XS>(p, st);
      launch_combine<T, CSL, false, CU, true, XS>(p, PR, 8 * LT, st);
    } else {  // warp-specialized verify, one request
      if constexpr (VF && X66_WS) {  // att_e2e: one node (the last 128 arrivals merge)
        launch_ws<WNST, XS, VF, true>(p, st);
      } else {
        launch_ws<WNST, XS, VF>(p, st);
        launch_combine<T, CSL, true, CU, false, XS>(p, PR, 8 * LT, st, X65_CDYN);
      }
    }
  } else {
    constexpr int NW = 2 * warps_t(LT, T) * warps_q(LT);
    const int smem = smem_bytes<LT, T>(NST) + (B + 1) * 4;
    auto k = attend_kernel<LT, T, NST, XS>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(Sp<XS>::N, 1);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1] = {pdl_attr()};
    cfg.attrs = attr;
    cfg.numAttrs = X27_FOLD ? 0 : 1;  // FR: attend is the call's first kernel
    cudaLaunchKernelEx(&cfg, k, p);
    launch_combine<T, CSL, false, CU, false, XS>(p, PR, 8 * LT, st);
  }
  return cudaGetLastError();
}
}  // namespace fa

extern "C" int fa_launch(const void* qkv, const int64_t* cache_loc, void* k_cache, void* v_cache,
                         const float* k_scale, const float* v_scale, const int* page_table, int max_pages,
                         const int* seq_lens, const float* inv_freq, void* out, void* q8, float* part_o,
                         float* part_ml, int B, int L, int Hq, int Hkv, int page_size, int window, int N, int sl,
                         int cluster, float scale_log2, void* stream, int fl, int nst, int wnst, void* ms_buf,
                         long long ms_bytes, int spec_id, unsigned long long* ctr) {
  if (ms_bytes > 0) cudaMemsetAsync(ms_buf, 0, (size_t)ms_bytes, (cudaStream_t)stream);
  fa::Params p;
  p.qkv = (const __nv_bfloat16*)qkv;
  p.cache_loc = cache_loc;
  p.k_cache = (uint8_t*)k_cache;
  p.v_cache = (uint8_t*)v_cache;
  p.k_scale = k_scale;
  p.v_scale = v_scale;
  p.page_table = page_table;
  p.seq_lens = seq_lens;
  p.inv_freq = inv_freq;
  p.out = (__nv_bfloat16*)out;
  p.q8 = (uint8_t*)q8;
  p.part_o = part_o;
  p.part_ml = part_ml;
  p.ctr = ctr;
  p.max_pages = max_pages;
  p.B = B;
  p.L = L;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.page_size = page_size;
  p.window = window;
  p.N = N;
  p.scale_log2 = scale_log2;
  cudaStream_t st = (cudaStream_t)stream;
  cudaError_t e;
  switch (spec_id) {  // x26: compile-time chains (X26_SPECS, defined by the host from its table)
#define X26_CASE(ID, XS, NST, WNST, CSL, CU) \
  case ID: return (int)fa::launch_spec<XS, NST, WNST, CSL, CU>(p, st);
    X26_SPECS(X26_CASE)
#undef X26_CASE
    default: break;
  }
  if (L == 1) {
    switch (nst) {
      case 3: e = fa::launch_t<1, 64, 3>(p, sl, cluster, st, fl, wnst); break;
      case 2: e = fa::launch_t<1, 64, 2>(p, sl, cluster, st, fl, wnst); break;
      default: e = fa::launch_t<1, 64, 4>(p, sl, cluster, st, fl, wnst); break;
    }
  } else {
    e = fa::launch_t<8, 64, 4>(p, sl, cluster, st, fl, wnst);
  }
  return (int)e;
}

extern "C" int fa_memset(void* buf, long long n, void* stream) {
  return (int)cudaMemsetAsync(buf, 0, (size_t)n, (cudaStream_t)stream);
}

// Prep only (queries to q8, new K/V into the cache), for callers that attend with another kernel.
extern "C" int fa_prep_launch(const void* qkv, const int64_t* cache_loc, void* k_cache, void* v_cache,
                              const float* k_scale, const float* v_scale, const int* seq_lens,
                              const float* inv_freq, void* q8, int B, int L, int Hq, int Hkv, int window,
                              void* stream) {
  fa::Params p = {};
  p.qkv = (const __nv_bfloat16*)qkv;
  p.cache_loc = cache_loc;
  p.k_cache = (uint8_t*)k_cache;
  p.v_cache = (uint8_t*)v_cache;
  p.k_scale = k_scale;
  p.v_scale = v_scale;
  p.seq_lens = seq_lens;
  p.inv_freq = inv_freq;
  p.q8 = (uint8_t*)q8;
  p.B = B;
  p.L = L;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.window = window;
  const int rows = B * L * (Hq + 2 * Hkv);
  fa::prep_kernel<0><<<(rows + 7) / 8, 256, 0, (cudaStream_t)stream>>>(p);
  return (int)cudaGetLastError();
}
"""

# ---- x26: per-shape compile-time chains for the full-layer fa path (scored layouts: Hq 16, Hkv 2, page 1, window 0).
# (id, B, L, N, NST, WNST, CSL, CU): N = CTAs per head pair, NST = decode ring, WNST = verify ring, CSL / CU = the
# combine's split lanes and loads per lane. A call uses a chain only when every one of these equals what the generic
# host logic below computes for it; anything else (other batch, page 64, dp heads, ...) runs the generic kernels.
X26_SPECS = [[3, 1, 8, 132, 4, 10, 16, 9]]  # x47: F + verify ring 10
X26_SPEC = True   # use compile-time instances where one matches (False: v94's runtime-generic kernels only)
# Per-case overrides of the tunables, keyed "batch,q_len,layer" (exp26 sweep): nst / n (decode full: ring, CTAs per
# head pair), wnst / ws_n (verify full: ring, CTAs per head pair), vsl_c (sliding verify cluster), bs_arm, v1s_cl.
OVR = {"16,1,sliding": {"bs_arm": 23}, "32,1,sliding": {"bs_arm": 23},
       "1,8,sliding": {"nospec": True}, "1,8,full": {"wnst": 10}}  # v95: v1sg SP instance read +2.6/+3.1% in two A/Bs; v94 generic
OVR.update({"16,8,full": {"code": 2050, "wnst": 8}, "32,8,full": {"code": 1026, "wnst": 10}})  # knobs: span aux combine one round (v16 SL2xU8, v32 SL2xU4) + v16 span ring 8
OVR.update({"16,1,full": {"n": 528, "nst": 2}, "32,1,full": {"n": 528, "nst": 2}})  # carry c_h1n528
# att_e2e: "fz" = U (loads per merge lane) of the one-node attend: the combine is fused into attend's tail. A request has
# <= ceil(528 / B) + 1 partials (34 at B = 16, 18 at B = 32); the merge has 8 split lanes, so U = 5 / 3 keeps it one round.
if FUSE_ATT:
    OVR["16,1,full"]["fz"] = 5
    OVR["32,1,full"]["fz"] = 3


def _x26_s(b, l, n):
    return b + (64 if l == 8 else 0) + 128 * n


CUDA_SRC = ("#define X26_SPECS(X) " + " ".join(
    f"X({i}, {_x26_s(b, l, n)}, {nst}, {wnst}, {csl}, {cu})" for i, b, l, n, nst, wnst, csl, cu in X26_SPECS)
    + "\n" + CUDA_SRC)


def _x26_ovr(cfg):
    return OVR.get(f"{cfg['batch']},{cfg['q_len']},{'sliding' if cfg['window'] else 'full'}", {})


def _x26_lay(cfg):
    """The scored layout every x26 instance assumes."""
    return (X26_SPEC and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
            and cfg["head_dim"] == 64)


def _x26_spec_id(cfg, batch, length, splits, nst, wnst, code, span):
    if not _x26_lay(cfg) or cfg["window"] or _x26_ovr(cfg).get("nospec"):
        return 0
    for i, b, l, n, nst_, wnst_, csl, cu in X26_SPECS:
        if (b, l, n) != (batch, length, splits) or code != csl + 256 * cu:
            continue
        if l == 1 and nst_ == nst and splits > 1:
            return i
        if l == 8 and wnst_ == wnst and span == (b >= 2):
            return i
    return 0


# Sliding decode (q_len 1, window 2048, Hq 16, Hkv 2, D 64) at small batch: one kernel, no prep or combine launch.
T16_SRC = r"""// t16: sliding-window decode as one launch of 16-CTA clusters, one cluster per (request, KV head).
// Each CTA holds 128 of the window's 2048 slots: 8 warps x 16 keys, gathered straight into registers, f16 mma.sync
// for QK^T and PV, exact per-warp softmax, then an 8-warp fold in shared memory. Warp w of every CTA pushes its
// head-w partial (o, m, l) with st.async into rank w, whose warp w merges the 16 partials and finalizes the head
// (1/L, v_scale, RMSNorm x sigmoid(gate)). Window slot 2047 is the new token: the warp that holds it computes the new
// K (RMSNorm, RoPE, E4M3) and V (E4M3), writes both to cache_loc and uses them from registers.
namespace t16 {
constexpr float NEG = -1e30f;
constexpr int CL = 16;            // CTAs per cluster
constexpr int NW = 8;             // warps per CTA, 16 keys each
constexpr int KPC = NW * 16;      // keys per CTA
constexpr int SL = 68;            // floats per partial slot: o[64] | m | l | pad 2 (272 B)
constexpr int PADB = 120 * 1024;  // dynamic smem pad: one CTA per SM

struct P {
  const __nv_bfloat16* qkv;   // [B, 2304]: q 1024 | k 128 | v 128 | gate 1024
  const int* pt;              // [B, pt_ld]
  const int* seq_lens;        // [B]: the new token's position
  uint8_t* kc;                // [rows, 2, 64] e4m3
  uint8_t* vc;
  const int64_t* cache_loc;   // [B]
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;      // [32]
  __nv_bfloat16* out;         // [B, 1024]
  int pt_ld;
  int pshift;                 // log2(page_size)
  float scale_log2;           // sm_scale * qk_scale_factor * log2(e)
  int seq_g;                  // b1_sliding: guess of seq_lens[0] (B 1, page 1), -1 none
  int nh;                      // r2_t16: helper CTAs ahead of the workers (0 or a multiple of CL)
};

__device__ __forceinline__ int ldnc_s32(const int* p) {
  int r; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ long long ldnc_s64(const int64_t* p) {
  long long r; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(r) : "l"(p)); return r;
}
__device__ __forceinline__ float ldnc_f32(const float* p) {
  float r; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint4 ldnc4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldna4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldna2(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r;
}
__device__ __forceinline__ float ex2(float x) {
  float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x16) {
  uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)x16)); return r;
}

// carry: e4m3x2 -> f16x2 of a word's high 16 bits through the .H1 operand form (no shift instruction)
__device__ __forceinline__ uint32_t cvhi8(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t f2_to_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t smaddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(bar) : "memory");
}

// b1_sliding: sin / cos of an fp32 angle without sincosf's Payne-Hanek path and its stack frame (whose c[0x28]
// constant load heads the kernel): pi/2 reduction in double (exact enough for any fp32 angle the window can make),
// MUFU sin / cos on |r| <= pi/4 (abs error ~4e-7), quadrant fix-up.
__device__ __forceinline__ void sincos_ns(float x, float* s, float* c) {
  const double xd = (double)x;
  const double kq = rint(xd * 0.63661977236758134308);
  const double r = fma(-kq, 6.123233995736766036e-17, fma(-kq, 1.5707963267948966192, xd));
  const float rf = (float)r;
  const float s0 = __sinf(rf), c0 = __cosf(rf);
  const int q = (int)(((long long)kq) & 3);
  *s = q == 0 ? s0 : q == 1 ? c0 : q == 2 ? -s0 : -c0;
  *c = q == 0 ? c0 : q == 1 ? -s0 : q == 2 ? -c0 : s0;
}

// b1s_tail: the request's page-table row [ptb, ptb + n) prefetched into L2 at kernel entry, split over the request's
// nq CTAs (CTA q takes its share of the row's 128 B lines; prefetch.global.L2 per line). The whole row, every call:
// no guess of seq. Rows wider than 128K entries skip it. Measured (b1s_tail harness, 1 GiB flush): v1 sliding -0.3,
// d1 sliding -0.1 us; the later page-table loads hit L2.
__device__ __forceinline__ void pt_row_prefetch(const int* ptb, int n, int q, int nq, int tid, int nthr) {
  if (n > 131072) return;
  const uintptr_t s0 = (uintptr_t)ptb & ~(uintptr_t)127, e0 = (uintptr_t)(ptb + n);
  const int nl = (int)((e0 - s0 + 127) >> 7);
  const int a0 = nl * q / nq, a1 = nl * (q + 1) / nq;
  for (int i = a0 + tid; i < a1; i += nthr)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"((const void*)(s0 + 128 * (uintptr_t)i)));
}

// x26: SP = the scored layout (page size 1): the page shift folds to 0.
template <bool SP>
__device__ __forceinline__ const P& specref(const P& q, P& tmp) {
  if constexpr (!SP) {
    return q;
  } else {
    tmp = q;
    tmp.pshift = 0;
    return tmp;
  }
}

// r2_t16: helper CTAs (blockIdx < p.nh, whole clusters) warm L2 with the window's K/V rows: one (slot, K|V) item per
// thread, seq -> page table -> prefetch.global.L2 of the 128 B row (both KV heads). No writes, no merge part.
__device__ __forceinline__ void t16_helper(const P& p, int h) {
  const int nw = (int)gridDim.x - p.nh, B = nw / (2 * CL);
  const int sh = p.pshift, msk = (1 << sh) - 1;
  const int n = B * 4096;
  const int a0 = (int)((long long)n * h / p.nh), a1 = (int)((long long)n * (h + 1) / p.nh);
  for (int i = a0 + (int)threadIdx.x; i < a1; i += 256) {
    const int kv = i & 1, s = (i >> 1) & 2047, b = i >> 12;
    const int seq = ldnc_s32(p.seq_lens + b);
    const int pos = seq - 2047 + s;
    if (pos >= 0 && pos < seq) {
      const int row = (ldnc_s32(p.pt + (size_t)b * p.pt_ld + (pos >> sh)) << sh) | (pos & msk);
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"((kv ? p.vc : p.kc) + (size_t)row * 128));
    }
  }
}

template <bool SP>
__global__ void __launch_bounds__(256, 1) t16_kernel(const P p_) {
  if ((int)blockIdx.x < p_.nh) { t16_helper(p_, (int)blockIdx.x); return; }   // r2_t16
  P tmp_;
  const P& p = specref<SP>(p_, tmp_);
  __shared__ __align__(16) float sW[NW * 8 * SL];   // per-warp o of the 8 heads
  __shared__ __align__(16) float2 sML[NW * 8];      // per-warp (m, l) of the 8 heads
  __shared__ __align__(16) float sR[CL * SL];       // owner: the 16 ranks' partials of its head
  __shared__ __align__(8) uint64_t sbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = (int)cluster_rank();
  const int cl = ((int)blockIdx.x - p_.nh) / CL;
  const int b = cl >> 1, hb = cl & 1;

  // r1_t16 (att_climbB port): seq_lens' load goes out first, ahead of the mbarrier init / fence / cluster arrive
  const int seq = ldnc_s32(p.seq_lens + b);   // (b already accounts for the r2_t16 helper CTAs)
  if (tid == 0) {                                   // the owner's mbarrier: one arrival plus 16 x 264 bytes
    const uint32_t bar = smaddr(&sbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(CL * 264) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

  // every independent load in one burst
  const __nv_bfloat16* tok = p.qkv + (size_t)b * 2304;
  uint4 qr[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) qr[u] = ldnc4(tok + (8 * hb + g) * 64 + 16 * t + 8 * u);
  const uint32_t gw = (uint32_t)ldnc_s32(reinterpret_cast<const int*>(tok + 1280 + (8 * hb + warp) * 64 + 2 * lane));
  const float ks = ldnc_f32(p.k_scale), vs = ldnc_f32(p.v_scale);
  const float invf = ldnc_f32(p.inv_freq + lane);
  const bool own_new = c == CL - 1 && warp == NW - 1;          // window slot 2047 = the new token
  uint4 kr[2], vr;
  long long cloc = 0;
  kr[0] = kr[1] = vr = make_uint4(0, 0, 0, 0);
  if (own_new) {
#pragma unroll
    for (int u = 0; u < 2; ++u) kr[u] = ldnc4(tok + 1024 + hb * 64 + 16 * t + 8 * u);
    vr = ldnc4(tok + 1152 + hb * 64 + 8 * g);
    cloc = ldnc_s64(p.cache_loc + b);
  }
  pt_row_prefetch(p.pt + (size_t)b * p.pt_ld, p.pt_ld, hb * CL + c, 2 * CL, tid, 256);   // b1s_tail

  // rows. End-aligned window: slot s <-> pos = seq - 2047 + s. -1 masked (pos < 0), -2 the new token (registers)
  const int lo = 2047 - seq;
  const int slot0 = c * KPC + warp * 16;
  const int* ptb = p.pt + (size_t)b * p.pt_ld;
  const int sh = p.pshift, msk = (1 << sh) - 1;
  int rk[2], rv[4];
  // b1_sliding: with a guess of seq (host: the page table's width at B 1, page 1) the page-table loads go out with
  // seq_lens' instead of after it; a wrong guess reloads with the real seq (same rows, one hop later).
  [[maybe_unused]] auto rows_for = [&](int sq) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int pos = sq - 2047 + slot0 + g + 8 * e;
      rk[e] = pos < 0 ? -1 : pos == sq ? -2 : ((ldnc_s32(ptb + (pos >> sh)) << sh) | (pos & msk));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int pos = sq - 2047 + slot0 + 2 * t + (e & 1) + 8 * (e >> 1);
      rv[e] = pos < 0 ? -1 : pos == sq ? -2 : ((ldnc_s32(ptb + (pos >> sh)) << sh) | (pos & msk));
    }
  };
  // r1_t16 (att_climbB port): branch-free page-table loads (clamped positions, all 6 issued back to back, masks
  // selected after); the seq guess path is unused (seq_g = -1)
  {
    const int pmax = seq > 0 ? seq - 1 : 0;
    int pk[2], pv[4];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int pos = seq - 2047 + slot0 + g + 8 * e;
      pk[e] = ldnc_s32(ptb + (min(max(pos, 0), pmax) >> sh));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int pos = seq - 2047 + slot0 + 2 * t + (e & 1) + 8 * (e >> 1);
      pv[e] = ldnc_s32(ptb + (min(max(pos, 0), pmax) >> sh));
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int pos = seq - 2047 + slot0 + g + 8 * e;
      rk[e] = pos < 0 ? -1 : pos == seq ? -2 : ((pk[e] << sh) | (pos & msk));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int pos = seq - 2047 + slot0 + 2 * t + (e & 1) + 8 * (e >> 1);
      rv[e] = pos < 0 ? -1 : pos == seq ? -2 : ((pv[e] << sh) | (pos & msk));
    }
  }

  // register-direct gather, issued before the q prep
  uint4 kb[2];
  uint2 vb[4];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = rk[e];
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r >= 0) v = ldna4(p.kc + ((size_t)r * 2 + hb) * 64 + 16 * t);
    kb[e] = v;
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = rv[e];
    uint2 v = make_uint2(0, 0);
    if (r >= 0) v = ldna2(p.vc + ((size_t)r * 2 + hb) * 64 + 8 * g);
    vb[e] = v;
  }

  // q prep under the KV round trip: RMS, RoPE (one sincosf per lane = frequency lane), f16. Lane (g, t) holds
  // head 8 hb + g, dims 16 t .. 16 t + 15.
  uint32_t qb[4][2];
  const float sl2 = p.scale_log2 * ks;
  float sn, cs;
  sincos_ns((float)seq * invf, &sn, &cs);
  {
    float qf[16];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        qf[8 * u + 2 * w] = bf_lo(w4(qr[u], w)); qf[8 * u + 2 * w + 1] = bf_hi(w4(qr[u], w));
      }
    float sq = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) sq += qf[d] * qf[d];
    sq += __shfl_xor_sync(~0u, sq, 1); sq += __shfl_xor_sync(~0u, sq, 2);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int d = 0; d < 16; ++d) qf[d] *= rq;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
      const float e = qf[2 * jp], o = qf[2 * jp + 1];
      qf[2 * jp] = e * cc - o * ss; qf[2 * jp + 1] = e * ss + o * cc;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qb[w][0] = f2_to_h2(qf[4 * w], qf[4 * w + 1]);
      qb[w][1] = f2_to_h2(qf[4 * w + 2], qf[4 * w + 3]);
    }
  }
  // b1s_tail: the gate's sigmoid now, off the owner's tail
  const float sg0 = __fdividef(1.f, 1.f + __expf(-bf_lo(gw))), sg1 = __fdividef(1.f, 1.f + __expf(-bf_hi(gw)));
  // the new token (one warp): K = e4m3(RoPE(RMS(k)) / k_scale), V = e4m3(v / v_scale); write to cache_loc, substitute
  if (own_new) {
    float kf[16];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        kf[8 * u + 2 * w] = bf_lo(w4(kr[u], w)); kf[8 * u + 2 * w + 1] = bf_hi(w4(kr[u], w));
      }
    float sk = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) sk += kf[d] * kf[d];
    sk += __shfl_xor_sync(~0u, sk, 1); sk += __shfl_xor_sync(~0u, sk, 2);
    const float rk2 = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int d = 0; d < 16; ++d) kf[d] *= rk2;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
      const float e = kf[2 * jp], o = kf[2 * jp + 1];
      kf[2 * jp] = e * cc - o * ss; kf[2 * jp + 1] = e * ss + o * cc;
    }
    const float iks = 1.f / ks, ivs = 1.f / vs;
    uint32_t kw[4];
#pragma unroll
    for (int w = 0; w < 4; ++w)
      kw[w] = f2_to_e4m3x2(kf[4 * w] * iks, kf[4 * w + 1] * iks) |
              (f2_to_e4m3x2(kf[4 * w + 2] * iks, kf[4 * w + 3] * iks) << 16);
    const uint4 kn8 = make_uint4(kw[0], kw[1], kw[2], kw[3]);
    uint32_t vw[2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t a = w4(vr, 2 * w), bq = w4(vr, 2 * w + 1);
      vw[w] = f2_to_e4m3x2(bf_lo(a) * ivs, bf_hi(a) * ivs) | (f2_to_e4m3x2(bf_lo(bq) * ivs, bf_hi(bq) * ivs) << 16);
    }
    const uint2 vn8 = make_uint2(vw[0], vw[1]);
    if (g == 0) *reinterpret_cast<uint4*>(p.kc + ((size_t)cloc * 2 + hb) * 64 + 16 * t) = kn8;
    if (t == 0) *reinterpret_cast<uint2*>(p.vc + ((size_t)cloc * 2 + hb) * 64 + 8 * g) = vn8;
#pragma unroll
    for (int e = 0; e < 2; ++e)
      if (rk[e] == -2) kb[e] = kn8;
#pragma unroll
    for (int e = 0; e < 4; ++e)
      if (rv[e] == -2) vb[e] = vn8;
  }

  // the warp's 16 keys: exact softmax (log2 domain). A fully masked warp keeps m = NEG, l = 0, o = 0.
  float m[2] = {NEG, NEG}, o[4][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[mt][e] = 0.f;
  if (slot0 + 15 >= lo) {                                       // warp-uniform
    float sc[4] = {0.f, 0.f, 0.f, 0.f}, sc2[4] = {0.f, 0.f, 0.f, 0.f};   // b1s_tail: two QK chains of 2 mma
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t wg = w4(kb[0], kk), wg8 = w4(kb[1], kk);
      mma_f16(kk < 2 ? sc : sc2, e4m3x2_to_h2(wg & 0xFFFF), e4m3x2_to_h2(wg8 & 0xFFFF), cvhi8(wg),
              cvhi8(wg8), qb[kk][0], qb[kk][1]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      sc[e] = (sc[e] + sc2[e]) * sl2;
      if (slot0 + (e < 2 ? g : g + 8) < lo) sc[e] = NEG;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float mx = fmaxf(sc[j], sc[j + 2]);
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 16));
      m[j] = mx;
    }
    const uint32_t P0 = f2_to_h2(ex2(sc[0] - m[0]), ex2(sc[1] - m[1]));
    const uint32_t P1 = f2_to_h2(ex2(sc[2] - m[0]), ex2(sc[3] - m[1]));
    const uint32_t b0 = movtrans(P0), b1 = movtrans(P1);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int j = 2 * mt;
      const uint32_t sel = (j & 3) == 0 ? 0x5140u : 0x7362u;
      const uint32_t x0 = j < 4 ? vb[0].x : vb[0].y, x1 = j < 4 ? vb[1].x : vb[1].y;
      const uint32_t x8 = j < 4 ? vb[2].x : vb[2].y, x9 = j < 4 ? vb[3].x : vb[3].y;
      const uint32_t w01 = __byte_perm(x0, x1, sel), w89 = __byte_perm(x8, x9, sel);
      mma_f16(o[mt], e4m3x2_to_h2(w01 & 0xFFFF), cvhi8(w01), e4m3x2_to_h2(w89 & 0xFFFF),
              cvhi8(w89), b0, b1);
    }
    mma_f16(la, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, b0, b1);
  }

  // in-CTA fold: per-warp (m, l, o) -> smem; warp w folds head w over the 8 warps.
  // o[mt][e] = dim 8g + 4(mt >> 1) + 2(mt & 1) + (e >> 1), head 2t + (e & 1)
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float* d = sW + (warp * 8 + 2 * t + j) * SL + 8 * g;
    *reinterpret_cast<float4*>(d) = make_float4(o[0][j], o[0][j + 2], o[1][j], o[1][j + 2]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(o[2][j], o[2][j + 2], o[3][j], o[3][j + 2]);
    if (g == 0) sML[warp * 8 + 2 * t + j] = make_float2(m[j], la[j]);
  }
  __syncthreads();
  float y0, y1, Mh, Lh;
  {
    float M = NEG;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) M = fmaxf(M, sML[ww * 8 + warp].x);
    float L = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      const float2 ml = sML[ww * 8 + warp];
      const float f = ex2(ml.x - M);
      const float2 v = *reinterpret_cast<const float2*>(sW + (ww * 8 + warp) * SL + 2 * lane);
      L += ml.y * f; a += v.x * f; bb += v.y * f;
    }
    y0 = a; y1 = bb; Mh = M; Lh = L;
  }

  // push the head-w partial into rank w (st.async, complete_tx on its mbarrier); senders exit at once
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");   // every rank's mbarrier is initialised
  const uint32_t mybar = smaddr(&sbar);
  {
    const uint32_t dst = mapa(smaddr(sR + c * SL), (uint32_t)warp), rb = mapa(mybar, (uint32_t)warp);
    st_async2(dst + 8 * lane, y0, y1, rb);
    if (lane == 0) st_async2(dst + 256, Mh, Lh, rb);
  }
  if (warp != c) return;

  // owner (rank w, warp w): wait for the 16 partials, exact LSE merge, finalize head 8 hb + w
  asm volatile(
      "{\n .reg .pred P;\nW_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0;\n"
      " @!P bra W_%=;\n}\n" ::"r"(mybar) : "memory");
  float M = NEG;
#pragma unroll
  for (int k = 0; k < CL; ++k) M = fmaxf(M, sR[k * SL + 64]);
  float L = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
  for (int k = 0; k < CL; ++k) {
    const float2 ml = *reinterpret_cast<const float2*>(sR + k * SL + 64);
    const float2 v = *reinterpret_cast<const float2*>(sR + k * SL + 2 * lane);
    const float f = ex2(ml.x - M);
    L += ml.y * f; a += v.x * f; bb += v.y * f;
  }
  const float inv = L > 0.f ? __fdividef(vs, L) : 0.f;
  a *= inv; bb *= inv;
  float ss = a * a + bb * bb;
#pragma unroll
  for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float z0 = a * rr * sg0;
  const float z1 = bb * rr * sg1;
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * 1024 + (8 * hb + warp) * 64 + 2 * lane) =
      __floats2bfloat162_rn(z0, z1);
}

static cudaLaunchConfig_t config(int B, cudaStream_t s, cudaLaunchAttribute* at, int nh = 0) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(t16_kernel<false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(t16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PADB);
    cudaFuncSetAttribute(t16_kernel<true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(t16_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PADB);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * 2 * CL + nh);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = PADB;
  cfg.stream = s;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}
}  // namespace t16

extern "C" int t16_launch(const void* qkv, const int* pt, int pt_ld, const int* seq_lens, void* kc, void* vc,
                          const int64_t* cache_loc, const float* k_scale, const float* v_scale, const float* inv_freq,
                          void* out, int B, int pshift, float scale_log2, void* stream, int sp, int seq_g) {
  t16::P p;
  p.qkv = (const __nv_bfloat16*)qkv; p.pt = pt; p.seq_lens = seq_lens; p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc;
  p.cache_loc = cache_loc; p.k_scale = k_scale; p.v_scale = v_scale; p.inv_freq = inv_freq;
  p.out = (__nv_bfloat16*)out; p.pt_ld = pt_ld; p.pshift = pshift; p.scale_log2 = scale_log2;
  p.seq_g = seq_g;
  // r2_t16: NHC helper clusters when they fit beside the 2 B working clusters (capacity queried once per process)
  static int maxcl = -1;
  if (maxcl < 0) {
    cudaLaunchAttribute a1[1];
    cudaLaunchConfig_t c1 = t16::config(1, 0, a1);
    if (cudaOccupancyMaxActiveClusters(&maxcl, (void*)t16::t16_kernel<false>, &c1) != cudaSuccess) maxcl = 0;
    cudaGetLastError();
  }
  p.nh = 2 * B + 2 <= maxcl ? 2 * t16::CL : 0;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = t16::config(B, (cudaStream_t)stream, at, p.nh);
  if (sp) cudaLaunchKernelEx(&cfg, t16::t16_kernel<true>, p);
  else cudaLaunchKernelEx(&cfg, t16::t16_kernel<false>, p);
  return (int)cudaGetLastError();
}

// 16-CTA clusters of t16_kernel that fit on the GPU at once (shape-independent; queried once per process).
extern "C" int t16_max_clusters() {
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = t16::config(1, 0, at);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)t16::t16_kernel<false>, &cfg) != cudaSuccess) n = 0;
  cudaGetLastError();
  return n;
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

extern "C" int fa_launch(const void* qkv, const int64_t* cache_loc, void* k_cache, void* v_cache,
                         const float* k_scale, const float* v_scale, const int* page_table, int max_pages,
                         const int* seq_lens, const float* inv_freq, void* out, void* q8, float* part_o,
                         float* part_ml, int B, int L, int Hq, int Hkv, int page_size, int window, int N, int sl,
                         int cluster, float scale_log2, void* stream, int fl, int nst, int wnst, void* ms_buf,
                         long long ms_bytes, int spec_id, unsigned long long* ctr);
extern "C" int fa_memset(void* buf, long long n, void* stream);

void memset_only(torch::Tensor buf, int64_t n) {
  int e = fa_memset(buf.data_ptr(), (long long)n, (void*)at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(e == 0, "memset failed: ", e);
}

void run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
         torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor page_table, torch::Tensor seq_lens,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor q8, torch::Tensor part_o, torch::Tensor part_ml,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window, int64_t N, int64_t sl,
         int64_t cluster, double scale_log2, int64_t fl, int64_t nst, int64_t wnst, torch::Tensor ms_buf,
         int64_t ms_bytes, int64_t spec_id, torch::Tensor ctr) {
  int e = fa_launch(qkv.data_ptr(), cache_loc.data_ptr<int64_t>(), k_cache.data_ptr(), v_cache.data_ptr(),
                    k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), page_table.data_ptr<int>(),
                    (int)page_table.size(1), seq_lens.data_ptr<int>(),
                    window ? inv_freq.data_ptr<float>() : nullptr, out.data_ptr(), q8.data_ptr(),
                    part_o.data_ptr<float>(), part_ml.data_ptr<float>(), (int)B, (int)L, (int)Hq, (int)Hkv,
                    (int)page_size, (int)window, (int)N, (int)sl, (int)cluster, (float)scale_log2,
                    (void*)at::cuda::getCurrentCUDAStream().stream(), (int)fl, (int)nst, (int)wnst,
                    ms_buf.data_ptr(), (long long)ms_bytes, (int)spec_id, (unsigned long long*)ctr.data_ptr<int64_t>());
  TORCH_CHECK(e == 0, "fused attention launch failed: ", e);
}

extern "C" int fa_prep_launch(const void* qkv, const int64_t* cache_loc, void* k_cache, void* v_cache,
                              const float* k_scale, const float* v_scale, const int* seq_lens,
                              const float* inv_freq, void* q8, int B, int L, int Hq, int Hkv, int window,
                              void* stream);

void prep(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
          torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor seq_lens, torch::Tensor inv_freq,
          torch::Tensor q8, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t window) {
  int e = fa_prep_launch(qkv.data_ptr(), cache_loc.data_ptr<int64_t>(), k_cache.data_ptr(), v_cache.data_ptr(),
                         k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), seq_lens.data_ptr<int>(),
                         window ? inv_freq.data_ptr<float>() : nullptr, q8.data_ptr(), (int)B, (int)L, (int)Hq,
                         (int)Hkv, (int)window, (void*)at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(e == 0, "prep launch failed: ", e);
}
extern "C" int t16_launch(const void* qkv, const int* pt, int pt_ld, const int* seq_lens, void* kc, void* vc,
                          const int64_t* cache_loc, const float* k_scale, const float* v_scale, const float* inv_freq,
                          void* out, int B, int pshift, float scale_log2, void* stream, int sp, int seq_g);
extern "C" int t16_max_clusters();

void t16_run(torch::Tensor qkv, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor k_cache,
             torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
             torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t pshift, double scale_log2, int64_t sp) {
  int e = t16_launch(qkv.data_ptr(), page_table.data_ptr<int>(), (int)page_table.stride(0), seq_lens.data_ptr<int>(),
                     k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(),
                     v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), out.data_ptr(), (int)B, (int)pshift,
                     (float)scale_log2, (void*)at::cuda::getCurrentCUDAStream().stream(), (int)sp,
                     -1);  // no seq guess (clean variant)
  TORCH_CHECK(e == 0, "t16 launch failed: ", e);
}

int64_t t16_occ() { return t16_max_clusters(); }
"""

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name=X27_NAME, cpp_sources=[CPP_SRC], cuda_sources=[CUDA_SRC, T16_SRC],
            functions=["run", "prep", "memset_only", "t16_run", "t16_occ"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "--expt-relaxed-constexpr",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False)
        print(X27_NAME + " built", flush=True)
    return _EXT


TILE = 64
SMS = 132
_INV_FREQ = {}
_SCRATCH = {}


_CTR = {}


def _ctr(device):
    """Carry-over rendezvous words of the one-node full-layer kernels (att_e2e). One persistent int64 tensor per device,
    allocated and zeroed once; EVERY word is 0 between calls (the last duty departure of a call writes it back to 0).
    Words: 0 = d1f, 1 = verify_ws (B = 1), 16 + 64 hp + b = attend / verify_span, request b of head pair hp."""
    t = _CTR.get(device)
    if t is None:
        t = _CTR[device] = torch.zeros(1024, dtype=torch.int64, device=device)
    return t


def _inv_freq(theta, device):
    f = _INV_FREQ.get(theta)
    if f is None:
        f = _INV_FREQ[theta] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return f


_T16_CLUSTERS = None


def _t16_fits(batch):
    """t16 runs two 16-CTA clusters per request in one resident wave. The GPU's cluster capacity is queried once per
    process (it depends on the kernel's resources only, never on the inputs)."""
    global _T16_CLUSTERS
    if _T16_CLUSTERS is None:
        _T16_CLUSTERS = int(_ext().t16_occ())
    return 2 * batch <= _T16_CLUSTERS


def _t16(data):
    """Sliding decode in one kernel (see T16_SRC): the new K/V rows, attention over the 2048-slot window and the gated
    norm."""
    cfg = data["config"]
    batch, qkv = cfg["batch"], data["qkv"]
    out = torch.empty((batch, 1, 1024), dtype=torch.bfloat16, device=qkv.device)
    _ext().t16_run(qkv, data["page_table"], data["seq_lens"], data["k_cache"], data["v_cache"], data["cache_loc"],
                   data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, batch,
                   cfg["page_size"].bit_length() - 1, cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e),
                   int(_x26_lay(cfg) and not _x26_ovr(cfg).get("nospec")))
    return out


def _splits(batch, pairs, q_len, nkeys):
    """Attention CTAs per head pair: one resident wave, or fewer when the batch has fewer tiles."""
    tiles = batch * max(1, math.ceil(nkeys / TILE))
    return max(1, min(tiles, SMS * (3 if q_len == 1 else 2) // pairs))


def _cluster(batch, pairs, q_len, window):
    """Decode on sliding windows: one cluster of CTAs per request and head pair, within one resident wave.
    Verify keeps the batch-wide split: its per-tile compute wants more CTAs than a cluster per request."""
    if not window or q_len > 1:
        return 0
    wave = SMS * (3 if q_len == 1 else 2)
    return 16 if batch * pairs * 16 <= wave else 8


def _split_lanes(batch, splits, ws=False):
    """Combine code SL + 256 U: SL partials walked in parallel per row (about a request's splits / 4, a power of
    two) and U predicated loads per lane issued in one round (round 37 H2), so S <= U * SL partials take one
    dependent L2 round. per >= 256 (batch-1 decode full) is the 1024-thread combine with 5 loads per lane."""
    per = math.ceil(splits / batch) + 1
    sl = 1
    while sl < 16 and sl * 4 < per:
        sl *= 2
    if per >= 256:
        return 64 + 256 * 5
    if ws and per <= 16:  # verify 16/32: 512 small combine CTAs, where occupancy beats load batching (exp8)
        return sl + 256
    return sl + 256 * (4 if per <= 4 * sl else 9)


SPAN = True  # x17 span split for verify on full layers


def _split_lanes_span(batch, splits):
    """x17 combine code for the span split: a request has about splits / batch + 1 partials plus its aux slot; SL as
    _split_lanes, U = 2 loads per lane in one round at SL <= 4 (else the 16 x 9 combine)."""
    per = math.ceil(splits / batch) + 2
    sl = 1
    while sl < 16 and sl * 4 < per:
        sl *= 2
    return sl + 256 * 2 if sl <= 4 else 16 + 256 * 9


def _scratch(batch, length, hq, pairs, splits, rows, device):
    key = (batch, length, hq, pairs, splits, rows, device)
    buf = _SCRATCH.get(key)
    if buf is None:
        n = pairs * (splits + batch) * rows
        # NaN-filled once, so a partial that is read but never written can't pass as zeros.
        buf = _SCRATCH[key] = (torch.full((n * 64,), float("nan"), dtype=torch.float32, device=device),
                               torch.full((n * 2,), float("nan"), dtype=torch.float32, device=device),
                               torch.empty(batch * length * hq * 64, dtype=torch.uint8, device=device))
    return buf



# ---- exp12: verify on sliding windows (q_len 2..8, window 2048) as one cluster per (request, token, KV head)
# (exp12_v1s.cu, KO 4 = page table through per-warp smem): CL 4 when the batch's clusters fit in one wave, else CL 2.
V1S_SRC = r"""
// exp12_v1s.cu: v1-sliding (verify, q_len <= 8) token-owned cluster kernel, following exp9 v1_b (round 38 H2).
// One cluster of CL CTAs per (request b, token j, KV head h). Token j sits at position seq + j and attends the 2,048
// positions seq + j - 2047 .. seq + j (its own window; causal inside the block is implied). Window slot s <-> position
// seq + j - 2047 + s; rank c of the cluster owns slots [c * 2048 / CL, (c + 1) * 2048 / CL), warp w of a CTA owns a
// contiguous KPW-slot slice. Each warp: page-table loads (8 lanes per key), cp.async 16 B of its K and V rows into its
// own smem slice (zero-fill for positions < 0, nothing for the in-block new positions >= seq), per-warp q prep (RMS,
// RoPE at seq + j, f16) under the round trip, then per 16-key chunk the exp7 swap-AB f16 mma.sync math (8 q heads = n8,
// exact online softmax, log2 domain). In-block new keys (positions seq .. seq + j) only fall in the last 8 slots, i.e.
// the last warp of rank CL - 1: that warp builds new K (RMS, RoPE at seq + j', e4m3 / k_scale) and new V (e4m3 / v_scale)
// for tokens j' <= j from qkv itself and stores them into its smem slice. It also writes token j's own new row to
// cache_loc[b, j] (exactly one writer per new row; no CTA ever reads a cache row at a position >= seq).
// 8-warp fold in smem (exp7), then the exp7 A16 owner push: warp w's partial (o[64], m, l) goes by st.async complete_tx
// to rank w / (8 / CL); owners wait on their mbarrier, LSE-merge, v_scale / L, RMSNorm x sigmoid(gate), bf16 store.
// Run-3 version (fixes from the run-2 stamps): page-table loads are unconditional (clamped index, then select), so they
// issue back to back instead of one dependent round trip each (5.7 -> ~1 us); the new rows' RoPE reuses the q prep's
// precise sincos at seq + j and rotates by (j' - j) with __sincosf (no 8 x sincosf slow path: 0.9 us on the owner rank);
// the math runs one softmax step per 32 keys (2 chunks) with split QK accumulators (half the serial chains).
// KO (knockout / variant) bits and clock64 stamps (ST) for diagnosis.
//   KO 1: skip the chunk math (waits kept; output wrong)   KO 2: no sincosf (cos 1, sin 0; output wrong)
//   KO 4: page table staged per warp through smem with coalesced loads (correct variant)
//   KO 8: no cluster merge: every warp stores its fold with plain stores, owner logic skipped (output wrong)
// Layout: page_size a power of two, Hq = 8 Hkv, D 64, window 2048, q_len <= 8.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

namespace v12 {
constexpr float NEG = -1e30f;
constexpr int SL = 68;            // floats per head slot: o[64] | m | l | pad 2 (272 B)
constexpr int PADB = 120 * 1024;  // minimum dynamic smem: forces 1 CTA/SM

struct P {
  const __nv_bfloat16* qkv;   // [B * L, QW]
  const int* pt;              // [B, pt_ld]
  const int* seq_lens;        // [B], cache length before the block
  uint8_t* kc;                // [rows, Hkv, 64] e4m3
  uint8_t* vc;
  const int64_t* cache_loc;   // [B * L]
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;      // [32]
  __nv_bfloat16* out;         // [B * L, Hq * 64]
  long long* dbg;             // [CTAs][2][16]
  int pt_ld, L, Hkv, pshift;
  float scale_log2;           // sm_scale * qk_scale_factor * log2(e)
};

__device__ __forceinline__ int ldnc_s32(const int* p) {
  int r; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ long long ldnc_s64(const int64_t* p) {
  long long r; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(r) : "l"(p)); return r;
}
__device__ __forceinline__ float ldnc_f32(const float* p) {
  float r; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint4 ldnc4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 lds4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cpa16(uint32_t d, const void* s, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void waitg() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void waitg_rt(int n) {
  switch (n) {
    case 0: waitg<0>(); break;
    case 1: waitg<1>(); break;
    case 2: waitg<2>(); break;
    case 3: waitg<3>(); break;
    default: waitg<0>(); break;
  }
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r;
}
__device__ __forceinline__ float ex2(float x) {
  float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x16) {
  uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)x16)); return r;
}

// carry: e4m3x2 -> f16x2 of a word's high 16 bits through the .H1 operand form (no shift instruction)
__device__ __forceinline__ uint32_t cvhi8(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t f2_to_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t smaddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_wait0(uint32_t bar) {
  asm volatile(
      "{\n .reg .pred P;\nW_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0;\n"
      " @!P bra W_%=;\n}\n" ::"r"(bar) : "memory");
}

// 16 bf16 (two uint4) -> RMS over the 64 dims held by the 4 lanes t of a quad
__device__ __forceinline__ void unpack16(const uint4& a, const uint4& b, float (&f)[16]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    f[2 * w] = bf_lo(w4(a, w)); f[2 * w + 1] = bf_hi(w4(a, w));
    f[8 + 2 * w] = bf_lo(w4(b, w)); f[8 + 2 * w + 1] = bf_hi(w4(b, w));
  }
}
__device__ __forceinline__ void rms16(float (&f)[16]) {
  float sq = 0.f;
#pragma unroll
  for (int d = 0; d < 16; ++d) sq += f[d] * f[d];
  sq += __shfl_xor_sync(~0u, sq, 1); sq += __shfl_xor_sync(~0u, sq, 2);
  const float r = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int d = 0; d < 16; ++d) f[d] *= r;
}
__device__ __forceinline__ uint4 e4m3_16(const float (&f)[16], float s) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w[i] = f2_to_e4m3x2(f[4 * i] * s, f[4 * i + 1] * s) | (f2_to_e4m3x2(f[4 * i + 2] * s, f[4 * i + 3] * s) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Diagnostic stamps are compiled out: clk / clkd / gtimer return 0 and read no timer.
__device__ __forceinline__ long long clk() { return 0; }
__device__ __forceinline__ long long clkd(uint32_t) { return 0; }
__device__ __forceinline__ long long gtimer() { return 0; }
__device__ __forceinline__ unsigned smid() {
  unsigned r; asm volatile("mov.u32 %0, %%smid;\n" : "=r"(r)); return r;
}

template <int CL, int KO, bool ST>
__global__ void __launch_bounds__(256, 1) v1s_kernel(const P p) {
  constexpr int NW = 8, KPC = 2048 / CL, KPW = KPC / NW, CH = KPW / 16, NG = CH / 2, HPO = 8 / CL, NS = KPW / 4;
  static_assert(NG >= 1 && NG <= 4 && CH % 2 == 0, "shape");
  extern __shared__ __align__(128) uint8_t dsm[];  // per warp: K [KPW][64] | V [KPW][64] (V rows pair-swapped)
  __shared__ __align__(16) float sW[NW * 8 * SL];
  __shared__ __align__(16) float2 sML[NW * 8];
  __shared__ __align__(16) float sR[HPO * CL * SL];
  __shared__ __align__(8) uint64_t sbar;
  __shared__ int sPT[(KO & 4) ? 2048 / CL : 1];
  long long stp[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, gt0 = 0;
  uint32_t dep = 0;
  if (ST) { gt0 = gtimer(); stp[0] = clk(); }
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = (int)cluster_rank();
  const int cl = blockIdx.x / CL;
  const int Hkv = p.Hkv, L = p.L, Hq = 8 * Hkv;
  const int h = cl % Hkv, bj = cl / Hkv, b = bj / L, j = bj % L;
  const int QW = 2 * Hq * 64 + 2 * Hkv * 64;

  if (tid == 0) {                                     // this CTA's owner mbarrier: HPO heads x CL partials x 264 B
    const uint32_t bar = smaddr(&sbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(HPO * CL * 264) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cl_arrive_relaxed();

  // ---- hop 1: seq, q, gate, scales (independent loads in one burst)
  const __nv_bfloat16* tok = p.qkv + (size_t)bj * QW;
  const int seq = ldnc_s32(p.seq_lens + b);
  uint4 qr0 = ldnc4(tok + (8 * h + g) * 64 + 16 * t), qr1 = ldnc4(tok + (8 * h + g) * 64 + 16 * t + 8);
  const uint32_t gw = (uint32_t)ldnc_s32(reinterpret_cast<const int*>(tok + Hq * 64 + 2 * Hkv * 64 + (8 * h + warp) * 64 + 2 * lane));
  const float ks = ldnc_f32(p.k_scale), vs = ldnc_f32(p.v_scale);
  const float invf = ldnc_f32(p.inv_freq + lane);
  const bool own_new = c == CL - 1 && warp == NW - 1;  // the only warp whose slots reach positions >= seq
  // new k / v of token j' = g (lane quad), loaded in hop 1 (run 4: was after the cp.async issue, a cold round trip late)
  uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv0 = nk0, nv1 = nk0;
  long long cloc = 0;
  if (own_new) {
    const __nv_bfloat16* tn = p.qkv + (size_t)(b * L + (g <= j ? g : j)) * QW;
    nk0 = ldnc4(tn + Hq * 64 + h * 64 + 16 * t); nk1 = ldnc4(tn + Hq * 64 + h * 64 + 16 * t + 8);
    nv0 = ldnc4(tn + Hq * 64 + Hkv * 64 + h * 64 + 16 * t); nv1 = ldnc4(tn + Hq * 64 + Hkv * 64 + h * 64 + 16 * t + 8);
    if (g == j) cloc = ldnc_s64(p.cache_loc + (size_t)b * L + j);
  }
  auto stamp_out = [&](int flag) {
    if (ST && lane == 0 && (warp == 0 || warp == NW - 1)) {
      long long* d = p.dbg + ((size_t)blockIdx.x * 2 + (warp ? 1 : 0)) * 16;
#pragma unroll
      for (int i = 0; i < 10; ++i) d[i] = stp[i];
      d[10] = gt0; d[11] = gtimer(); d[12] = smid(); d[13] = flag | (c << 4);
    }
  };

  // ---- hop 2: page table (step s: key 4s + lane / 8, piece lane % 8), then cp.async of every K / V row
  const int sbase = c * KPC + warp * KPW;
  const int pbase = seq + j - 2047 + sbase;          // position of this warp's first slot
  const uint32_t Kw = smaddr(dsm) + warp * (2 * KPW * 64), Vw = Kw + KPW * 64;
  const int* ptb = p.pt + (size_t)b * p.pt_ld;
  const int pmask = (1 << p.pshift) - 1;
  const int kq = lane >> 3, pc = lane & 7;
  int rows[NS];
  if constexpr ((KO & 4) != 0) {
    int* sp = sPT + warp * KPW;
#pragma unroll
    for (int u = 0; u < KPW / 32; ++u) {
      const int pos = pbase + 32 * u + lane;
      const int pv = ldnc_s32(ptb + (min(max(pos, 0), max(seq - 1, 0)) >> p.pshift));
      sp[32 * u + lane] = pos < 0 ? -1 : pos >= seq ? -2 : ((pv << p.pshift) | (pos & pmask));
    }
    __syncwarp();
#pragma unroll
    for (int s = 0; s < NS; ++s) rows[s] = sp[4 * s + kq];
  } else {
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const int pos = pbase + 4 * s + kq;
      const int pv = ldnc_s32(ptb + (min(max(pos, 0), max(seq - 1, 0)) >> p.pshift));
      rows[s] = pos < 0 ? -1 : pos >= seq ? -2 : ((pv << p.pshift) | (pos & pmask));
    }
  }
  if (ST) {
#pragma unroll
    for (int s = 0; s < NS; ++s) dep ^= (uint32_t)rows[s];
    stp[1] = clkd(dep);
  }
  {
    const uint8_t* src0 = (pc < 4 ? p.kc : p.vc) + h * 64 + (pc & 3) * 16;
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
#pragma unroll
      for (int s = 8 * gi; s < 8 * gi + 8; ++s) {
        const int k = 4 * s + kq, r = rows[s];
        const uint32_t d = pc < 4 ? Kw + k * 64 + pc * 16 : Vw + (k ^ ((k >> 1) & 1)) * 64 + (pc & 3) * 16;
        if (r != -2) cpa16(d, src0 + (size_t)(r < 0 ? 0 : r) * Hkv * 64, r < 0 ? 0 : 16);
      }
      cp_commit();
    }
  }
  if (ST) stp[2] = clk();

  // ---- q prep under the round trip: RMS, RoPE at seq + j (one sincosf per lane = frequency lane), f16
  uint32_t qb[4][2];
  const float sl2 = p.scale_log2 * ks;
  float sn = 0.f, cs = 1.f;                           // RoPE at seq + j for frequency `lane`
  {
    if constexpr ((KO & 2) == 0) sincosf((float)(seq + j) * invf, &sn, &cs);
    float qf[16];
    unpack16(qr0, qr1, qf);
    rms16(qf);
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
      const float e = qf[2 * jp], o = qf[2 * jp + 1];
      qf[2 * jp] = e * cc - o * ss; qf[2 * jp + 1] = e * ss + o * cc;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qb[w][0] = f2_to_h2(qf[4 * w], qf[4 * w + 1]);
      qb[w][1] = f2_to_h2(qf[4 * w + 2], qf[4 * w + 3]);
    }
  }
  if (ST) { dep ^= qb[0][0] ^ qb[3][1]; stp[3] = clkd(dep); }

  // ---- the block's new rows (one warp): lane (g, t) builds token j' = g, dims 16t .. 16t + 15
  if (own_new) {
    const int jn = g;
    const bool valid = jn <= j;
    float kf[16], vf[16];
    unpack16(nk0, nk1, kf);
    unpack16(nv0, nv1, vf);
    rms16(kf);
    const float dj = (float)(jn - j);                // rotate seq + j by j' - j (|angle| <= 7)
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float f = __shfl_sync(~0u, invf, 8 * t + jp);
      const float cb = __shfl_sync(~0u, cs, 8 * t + jp), sb = __shfl_sync(~0u, sn, 8 * t + jp);
      float sd, cd;
      __sincosf(dj * f, &sd, &cd);
      const float cc = cb * cd - sb * sd, ss = sb * cd + cb * sd;
      const float e = kf[2 * jp], o = kf[2 * jp + 1];
      kf[2 * jp] = e * cc - o * ss; kf[2 * jp + 1] = e * ss + o * cc;
    }
    const uint4 kn = e4m3_16(kf, 1.f / ks), vn = e4m3_16(vf, 1.f / vs);
    if (valid) {
      const int k = KPW - 1 - j + jn;                 // slot 2047 - j + j'
      sts4(Kw + k * 64 + 16 * t, kn);
      sts4(Vw + (k ^ ((k >> 1) & 1)) * 64 + 16 * t, vn);
      if (jn == j) {
        *reinterpret_cast<uint4*>(p.kc + ((size_t)cloc * Hkv + h) * 64 + 16 * t) = kn;
        *reinterpret_cast<uint4*>(p.vc + ((size_t)cloc * Hkv + h) * 64 + 16 * t) = vn;
      }
    }
  }

  if (ST) stp[4] = clk();
  // ---- M: per 16-key chunk, exact online softmax per warp (log2 domain); swap-AB: keys = m16, 8 q heads = n8
  float m[2], o[4][4], la[4];
  m[0] = m[1] = NEG;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    la[e] = 0.f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) o[mt][e] = 0.f;
  }
#pragma unroll
  for (int gi = 0; gi < NG; ++gi) {
    waitg_rt(NG - 1 - gi);
    __syncwarp();
    if (ST && gi == 0) stp[5] = clk();
    if constexpr ((KO & 1) != 0) {
      o[0][0] += __uint_as_float(lds4(Kw + 16 * (2 * gi) * 64 + 16 * lane).x & 0x3fffffu);
      continue;
    }
    if (pbase + 32 * gi + 31 < 0) continue;           // both chunks fully masked (warp-uniform)
    float sc[2][4];
    uint2 vb[2][4];
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const int i = 2 * gi + ci;
      uint4 kb[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) kb[e] = lds4(Kw + (16 * i + g + 8 * e) * 64 + 16 * t);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = 16 * i + 2 * t + (e & 1) + 8 * (e >> 1);
        vb[ci][e] = lds2(Vw + (r ^ ((r >> 1) & 1)) * 64 + 8 * g);
      }
      float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t wg = w4(kb[0], kk), wg8 = w4(kb[1], kk);
        mma_f16(kk < 2 ? sa : sb2, e4m3x2_to_h2(wg & 0xFFFF), e4m3x2_to_h2(wg8 & 0xFFFF), cvhi8(wg),
                cvhi8(wg8), qb[kk][0], qb[kk][1]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sc[ci][e] = (sa[e] + sb2[e]) * sl2;
        if (pbase + 16 * i + (e < 2 ? g : g + 8) < 0) sc[ci][e] = NEG;
      }
    }
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      float mx = fmaxf(fmaxf(sc[0][jj], sc[0][jj + 2]), fmaxf(sc[1][jj], sc[1][jj + 2]));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 16));
      const float mn = fmaxf(m[jj], mx);
      const float al = ex2(m[jj] - mn);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][jj] *= al; o[mt][jj + 2] *= al; }
      la[jj] *= al; la[jj + 2] *= al;
      m[jj] = mn;
    }
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const uint32_t P0 = f2_to_h2(ex2(sc[ci][0] - m[0]), ex2(sc[ci][1] - m[1]));
      const uint32_t P1 = f2_to_h2(ex2(sc[ci][2] - m[0]), ex2(sc[ci][3] - m[1]));
      const uint32_t b0 = movtrans(P0), b1 = movtrans(P1);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int jx = 2 * mt;
        const uint32_t sel = (jx & 3) == 0 ? 0x5140u : 0x7362u;
        const uint32_t x0 = jx < 4 ? vb[ci][0].x : vb[ci][0].y, x1 = jx < 4 ? vb[ci][1].x : vb[ci][1].y;
        const uint32_t x8 = jx < 4 ? vb[ci][2].x : vb[ci][2].y, x9 = jx < 4 ? vb[ci][3].x : vb[ci][3].y;
        const uint32_t w01 = __byte_perm(x0, x1, sel), w89 = __byte_perm(x8, x9, sel);
        mma_f16(o[mt], e4m3x2_to_h2(w01 & 0xFFFF), cvhi8(w01), e4m3x2_to_h2(w89 & 0xFFFF),
                cvhi8(w89), b0, b1);
      }
      mma_f16(la, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, b0, b1);
    }
  }
  if (ST) { dep ^= __float_as_uint(o[0][0]) ^ __float_as_uint(la[0]); stp[6] = clkd(dep); }
  // ---- in-CTA fold: lane (g, t) holds heads 2t + jj, dims 8g .. 8g + 7; warp w folds head w over the 8 warps
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    float* d = sW + (warp * 8 + 2 * t + jj) * SL + 8 * g;
    *reinterpret_cast<float4*>(d) = make_float4(o[0][jj], o[0][jj + 2], o[1][jj], o[1][jj + 2]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(o[2][jj], o[2][jj + 2], o[3][jj], o[3][jj + 2]);
    if (g == 0) sML[warp * 8 + 2 * t + jj] = make_float2(m[jj], la[jj]);
  }
  __syncthreads();
  float y0, y1, Mh, Lh;
  {
    float M = NEG;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) M = fmaxf(M, sML[ww * 8 + warp].x);
    float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      const float2 ml = sML[ww * 8 + warp];
      const float f = ex2(ml.x - M);
      const float2 v = *reinterpret_cast<const float2*>(sW + (ww * 8 + warp) * SL + 2 * lane);
      Ls += ml.y * f; a += v.x * f; bb += v.y * f;
    }
    y0 = a; y1 = bb; Mh = M; Lh = Ls;
  }
  if (ST) { dep ^= __float_as_uint(y0) ^ __float_as_uint(Lh); stp[7] = clkd(dep); }
  if constexpr ((KO & 8) != 0) {
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)bj * Hq * 64 + (8 * h + warp) * 64 + 2 * lane) =
        __floats2bfloat162_rn(y0 * Mh, y1 * Lh);
    if (ST) stp[8] = stp[9] = clk();
    cl_wait();
    stamp_out(0);
    return;
  }

  // ---- owner push (st.async complete_tx): head w -> rank w / HPO, slot (w % HPO, c)
  cl_wait();                                          // every rank's mbarrier is initialised
  {
    const int ow = warp / HPO;
    const uint32_t dst = mapa(smaddr(sR + ((warp % HPO) * CL + c) * SL), (uint32_t)ow);
    const uint32_t rb = mapa(smaddr(&sbar), (uint32_t)ow);
    st_async2(dst + 8 * lane, y0, y1, rb);
    if (lane == 0) st_async2(dst + 256, Mh, Lh, rb);
  }
  if (ST) stp[8] = clk();
  if (warp / HPO != c) { if (ST) stp[9] = stp[8]; stamp_out(0); return; }
  mbar_wait0(smaddr(&sbar));
  float2 ov[CL], mv[CL];
#pragma unroll
  for (int k = 0; k < CL; ++k) {
    ov[k] = *reinterpret_cast<const float2*>(sR + ((warp % HPO) * CL + k) * SL + 2 * lane);
    mv[k] = *reinterpret_cast<const float2*>(sR + ((warp % HPO) * CL + k) * SL + 64);
  }
  float M = NEG;
#pragma unroll
  for (int k = 0; k < CL; ++k) M = fmaxf(M, mv[k].x);
  float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
  for (int k = 0; k < CL; ++k) {
    const float f = ex2(mv[k].x - M);
    Ls += mv[k].y * f; a += ov[k].x * f; bb += ov[k].y * f;
  }
  const float inv = vs / Ls;
  a *= inv; bb *= inv;
  float ss = a * a + bb * bb;
#pragma unroll
  for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float z0 = a * rr / (1.f + __expf(-bf_lo(gw)));
  const float z1 = bb * rr / (1.f + __expf(-bf_hi(gw)));
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)bj * Hq * 64 + (8 * h + warp) * 64 + 2 * lane) =
      __floats2bfloat162_rn(z0, z1);
  if (ST) stp[9] = clk();
  stamp_out(1);
}

template <int CL, int KO, bool ST>
static int dyn_smem() { const int need = 8 * 2 * (2048 / CL / 8) * 64; return need > PADB ? need : PADB; }

template <int CL, int KO, bool ST>
static void set_attr() {
  static bool init = false;
  if (init) return;
  cudaFuncSetAttribute(v1s_kernel<CL, KO, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem<CL, KO, ST>());
  init = true;
}

template <int CL, int KO, bool ST>
static cudaLaunchConfig_t cfg_for(int nclusters, cudaStream_t s, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nclusters * CL);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = dyn_smem<CL, KO, ST>();
  cfg.stream = s;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}

template <int CL, int KO, bool ST>
static void launch(const P& p, int nclusters, cudaStream_t s) {
  set_attr<CL, KO, ST>();
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = cfg_for<CL, KO, ST>(nclusters, s, at);
  cudaLaunchKernelEx(&cfg, v1s_kernel<CL, KO, ST>, p);
}

template <int CL, int KO, bool ST>
static std::vector<int64_t> attrs_t() {
  set_attr<CL, KO, ST>();
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, (const void*)v1s_kernel<CL, KO, ST>);
  int occ = -1;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = cfg_for<CL, KO, ST>(64, 0, at);
  cudaOccupancyMaxActiveClusters(&occ, (void*)v1s_kernel<CL, KO, ST>, &cfg);
  cudaGetLastError();
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)dyn_smem<CL, KO, ST>(), occ};
}
}  // namespace v12
// exp19: the exp12 v1-sliding kernel generalised to any cluster size CL (round 45 pick 1: CL 6 at 1 CTA/SM).
// Appended after exp12_v1s.cu's namespace v12 (reuses its helpers and P). Changes vs v12::v1s_kernel<CL, 4, ST>:
// - the window's 128 chunks of 16 keys are dealt contiguously: rank c gets 128 / CL (+1 for c < 128 % CL), warp w of
//   the rank gets rc / NW (+1 for w < rc % NW); the last rank and the last warp carry the fewest chunks (the new rows,
//   slots 2047 - j .. 2047, stay on warp NW - 1 of rank CL - 1). CL 6: ranks 22/22/21/21/21/21 chunks (<= 44 KB);
//   NW 8 -> <= 3 chunks per warp, NW 12 -> <= 2;
// - a group of 2 chunks may hold one chunk (odd counts): its missing half is neither loaded nor multiplied;
// - q head h's owner is rank h * CL / 8 (CL 6: ranks 0 and 3 own two heads); each owner expects its own count of pushes;
// - NW may exceed 8: warps >= 8 only stream keys (no fold, no push); the gate load is clamped to head 7;
// - page table always through per-warp smem (KO 4), all loads unconditional (clamped index), stores after;
// - MINB / PAD: PAD forces 1 CTA/SM with the 120 KB dynamic smem pad; MINB 2 + no pad allows 2 CTAs/SM (CL 8 arm);
// - ST: thread 0 writes %smid to dbg[blockIdx.x] (placement dump), nothing else.
namespace v19 {
using namespace v12;

__host__ __device__ constexpr int first_of(int r, int CL) { return (8 * r + CL - 1) / CL; }

template <int CL, int NW>
struct Shape {
  static constexpr int RCB = 128 / CL, RCX = 128 % CL, RCM = RCB + (RCX ? 1 : 0);
  static constexpr int MCH = (RCM + NW - 1) / NW, MKPW = 16 * MCH, MNS = MKPW / 4, MNG = (MCH + 1) / 2;
  static constexpr int MAXO = (8 + CL - 1) / CL;
};

// x26: SP = the scored layout (q_len 8, Hkv 2, page 1, no stamps): cluster ids, strides and page math fold.
template <bool SP>
__device__ __forceinline__ const P& specref(const P& q, P& tmp) {
  if constexpr (!SP) {
    return q;
  } else {
    tmp = q;
    tmp.pshift = 0; tmp.L = 8; tmp.Hkv = 2; tmp.dbg = nullptr;
    return tmp;
  }
}


// b1_sliding: sincos without sincosf's Payne-Hanek path and stack frame (see T16_SRC's sincos_ns)
__device__ __forceinline__ void sincos_ns(float x, float* s, float* c) {
  const double xd = (double)x;
  const double kq = rint(xd * 0.63661977236758134308);
  const double r = fma(-kq, 6.123233995736766036e-17, fma(-kq, 1.5707963267948966192, xd));
  const float rf = (float)r;
  const float s0 = __sinf(rf), c0 = __cosf(rf);
  const int q = (int)(((long long)kq) & 3);
  *s = q == 0 ? s0 : q == 1 ? c0 : q == 2 ? -s0 : -c0;
  *c = q == 0 ? c0 : q == 1 ? -s0 : q == 2 ? -c0 : s0;
}

// b1s_tail: the request's page-table row [ptb, ptb + n) prefetched into L2 at kernel entry, split over the request's
// nq CTAs (CTA q takes its share of the row's 128 B lines; prefetch.global.L2 per line). The whole row, every call:
// no guess of seq. Rows wider than 128K entries skip it. Measured (b1s_tail harness, 1 GiB flush): v1 sliding -0.3,
// d1 sliding -0.1 us; the later page-table loads hit L2.
__device__ __forceinline__ void pt_row_prefetch(const int* ptb, int n, int q, int nq, int tid, int nthr) {
  if (n > 131072) return;
  const uintptr_t s0 = (uintptr_t)ptb & ~(uintptr_t)127, e0 = (uintptr_t)(ptb + n);
  const int nl = (int)((e0 - s0 + 127) >> 7);
  const int a0 = nl * q / nq, a1 = nl * (q + 1) / nq;
  for (int i = a0 + tid; i < a1; i += nthr)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"((const void*)(s0 + 128 * (uintptr_t)i)));
}

template <int CL, int NW, int MINB, bool PAD, bool ST, bool SP = false>
__global__ void __launch_bounds__(NW * 32, MINB) v1sg_kernel(const P p_) {
  P tmp_;
  const P& p = specref<SP>(p_, tmp_);
  using S = Shape<CL, NW>;
  constexpr int MKPW = S::MKPW, MNS = S::MNS, MNG = S::MNG;
  static_assert(S::MCH >= 1 && MNG <= 2 && NW >= 8 && 128 / CL >= NW, "shape");
  extern __shared__ __align__(128) uint8_t dsm[];  // per warp: K [MKPW][64] | V [MKPW][64] (V rows pair-swapped)
  __shared__ __align__(16) float sW[NW * 8 * SL];
  __shared__ __align__(16) float2 sML[NW * 8];
  __shared__ __align__(16) float sR[S::MAXO * CL * SL];
  __shared__ __align__(8) uint64_t sbar;
  __shared__ int sPT[NW * MKPW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = (int)cluster_rank();
  const int cl = blockIdx.x / CL;
  const int Hkv = p.Hkv, L = p.L, Hq = 8 * Hkv;
  const int h = cl % Hkv, bj = cl / Hkv, b = bj / L, j = bj % L;
  const int QW = 2 * Hq * 64 + 2 * Hkv * 64;
  const int myfirst = first_of(c, CL), mycnt = first_of(c + 1, CL) - myfirst;

  if (tid == 0) {
    if (ST) p.dbg[blockIdx.x] = (long long)smid();
    const uint32_t bar = smaddr(&sbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(mycnt * CL * 264) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cl_arrive_relaxed();

  // ---- this warp's chunks
  const int rc = S::RCB + (c < S::RCX ? 1 : 0);
  const int rcs = c * S::RCB + min(c, S::RCX);
  const int wb = rc / NW, wx = rc % NW;
  const int nch = wb + (warp < wx ? 1 : 0);
  const int wcs = warp * wb + min(warp, wx);
  const int nk = 16 * nch, ng = (nch + 1) >> 1;

  // ---- hop 1
  const __nv_bfloat16* tok = p.qkv + (size_t)bj * QW;
  const int seq = ldnc_s32(p.seq_lens + b);
  uint4 qr0 = ldnc4(tok + (8 * h + g) * 64 + 16 * t), qr1 = ldnc4(tok + (8 * h + g) * 64 + 16 * t + 8);
  const int hw = warp < 8 ? warp : 7;
  const uint32_t gw = (uint32_t)ldnc_s32(reinterpret_cast<const int*>(tok + Hq * 64 + 2 * Hkv * 64 + (8 * h + hw) * 64 + 2 * lane));
  const float ks = ldnc_f32(p.k_scale), vs = ldnc_f32(p.v_scale);
  const float invf = ldnc_f32(p.inv_freq + lane);
  const bool own_new = c == CL - 1 && warp == NW - 1;
  uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv0 = nk0, nv1 = nk0;
  long long cloc = 0;
  if (own_new) {
    const __nv_bfloat16* tn = p.qkv + (size_t)(b * L + (g <= j ? g : j)) * QW;
    nk0 = ldnc4(tn + Hq * 64 + h * 64 + 16 * t); nk1 = ldnc4(tn + Hq * 64 + h * 64 + 16 * t + 8);
    nv0 = ldnc4(tn + Hq * 64 + Hkv * 64 + h * 64 + 16 * t); nv1 = ldnc4(tn + Hq * 64 + Hkv * 64 + h * 64 + 16 * t + 8);
    if (g == j) cloc = ldnc_s64(p.cache_loc + (size_t)b * L + j);
  }
  pt_row_prefetch(p.pt + (size_t)b * p.pt_ld, p.pt_ld, (cl - b * L * Hkv) * CL + c, L * Hkv * CL, tid, NW * 32);  // b1s_tail

  // ---- hop 2: page table through per-warp smem (unconditional clamped loads, then stores), then cp.async
  const int sbase = 16 * (rcs + wcs);
  const int pbase = seq + j - 2047 + sbase;
  const uint32_t Kw = smaddr(dsm) + warp * (2 * MKPW * 64), Vw = Kw + MKPW * 64;
  const int* ptb = p.pt + (size_t)b * p.pt_ld;
  const int pmask = (1 << p.pshift) - 1;
  const int kq = lane >> 3, pc = lane & 7;
  int rows[MNS];
  {
    int* sp = sPT + warp * MKPW;
    constexpr int NU = (MKPW + 31) / 32;
    int pv[NU];
#pragma unroll
    for (int u = 0; u < NU; ++u) {
      const int pos = pbase + min(32 * u + lane, nk - 1);
      pv[u] = ldnc_s32(ptb + (min(max(pos, 0), max(seq - 1, 0)) >> p.pshift));
    }
#pragma unroll
    for (int u = 0; u < NU; ++u) {
      const int i = 32 * u + lane, pos = pbase + i;
      if (i < nk) sp[i] = pos < 0 ? -1 : pos >= seq ? -2 : ((pv[u] << p.pshift) | (pos & pmask));
    }
    __syncwarp();
#pragma unroll
    for (int s = 0; s < MNS; ++s) rows[s] = sp[4 * s + kq];
  }
  {
    const uint8_t* src0 = (pc < 4 ? p.kc : p.vc) + h * 64 + (pc & 3) * 16;
#pragma unroll
    for (int gi = 0; gi < MNG; ++gi) {
      if (gi < ng) {
#pragma unroll
        for (int s = 8 * gi; s < 8 * gi + 8; ++s) {
          if (s < MNS && s < 4 * nch) {
            const int k = 4 * s + kq, r = rows[s];
            const uint32_t d = pc < 4 ? Kw + k * 64 + pc * 16 : Vw + (k ^ ((k >> 1) & 1)) * 64 + (pc & 3) * 16;
            if (r != -2) cpa16(d, src0 + (size_t)(r < 0 ? 0 : r) * Hkv * 64, r < 0 ? 0 : 16);
          }
        }
        cp_commit();
      }
    }
  }

  // ---- q prep
  uint32_t qb[4][2];
  const float sl2 = p.scale_log2 * ks;
  float sn = 0.f, cs = 1.f;
  {
    sincos_ns((float)(seq + j) * invf, &sn, &cs);
    float qf[16];
    unpack16(qr0, qr1, qf);
    rms16(qf);
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
      const float e = qf[2 * jp], o = qf[2 * jp + 1];
      qf[2 * jp] = e * cc - o * ss; qf[2 * jp + 1] = e * ss + o * cc;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qb[w][0] = f2_to_h2(qf[4 * w], qf[4 * w + 1]);
      qb[w][1] = f2_to_h2(qf[4 * w + 2], qf[4 * w + 3]);
    }
  }

  // b1s_tail: the gate's sigmoid now, off the owner's tail
  const float sg0 = __fdividef(1.f, 1.f + __expf(-bf_lo(gw))), sg1 = __fdividef(1.f, 1.f + __expf(-bf_hi(gw)));
  // ---- the block's new rows (warp NW - 1 of rank CL - 1)
  if (own_new) {
    const int jn = g;
    const bool valid = jn <= j;
    float kf[16], vf[16];
    unpack16(nk0, nk1, kf);
    unpack16(nv0, nv1, vf);
    rms16(kf);
    const float dj = (float)(jn - j);
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float f = __shfl_sync(~0u, invf, 8 * t + jp);
      const float cb = __shfl_sync(~0u, cs, 8 * t + jp), sb = __shfl_sync(~0u, sn, 8 * t + jp);
      float sd, cd;
      __sincosf(dj * f, &sd, &cd);
      const float cc = cb * cd - sb * sd, ss = sb * cd + cb * sd;
      const float e = kf[2 * jp], o = kf[2 * jp + 1];
      kf[2 * jp] = e * cc - o * ss; kf[2 * jp + 1] = e * ss + o * cc;
    }
    const uint4 kn = e4m3_16(kf, 1.f / ks), vn = e4m3_16(vf, 1.f / vs);
    if (valid) {
      const int k = nk - 1 - j + jn;                  // slot 2047 - j + j'
      sts4(Kw + k * 64 + 16 * t, kn);
      sts4(Vw + (k ^ ((k >> 1) & 1)) * 64 + 16 * t, vn);
      if (jn == j) {
        *reinterpret_cast<uint4*>(p.kc + ((size_t)cloc * Hkv + h) * 64 + 16 * t) = kn;
        *reinterpret_cast<uint4*>(p.vc + ((size_t)cloc * Hkv + h) * 64 + 16 * t) = vn;
      }
    }
  }

  // ---- math (as v12), groups of up to 2 chunks
  float m[2], o[4][4], la[4];
  m[0] = m[1] = NEG;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    la[e] = 0.f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) o[mt][e] = 0.f;
  }
#pragma unroll
  for (int gi = 0; gi < MNG; ++gi) {
    if (gi >= ng) break;
    waitg_rt(ng - 1 - gi);
    __syncwarp();
    const bool two = 2 * gi + 1 < nch;
    if (pbase + 32 * gi + (two ? 31 : 15) < 0) continue;  // every key of the group masked (warp-uniform)
    float sc[2][4];
    uint2 vb[2][4];
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      if (ci == 1 && !two) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { sc[1][e] = NEG; vb[1][e] = make_uint2(0, 0); }
        continue;
      }
      const int i = 2 * gi + ci;
      uint4 kb[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) kb[e] = lds4(Kw + (16 * i + g + 8 * e) * 64 + 16 * t);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = 16 * i + 2 * t + (e & 1) + 8 * (e >> 1);
        vb[ci][e] = lds2(Vw + (r ^ ((r >> 1) & 1)) * 64 + 8 * g);
      }
      float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t wg = w4(kb[0], kk), wg8 = w4(kb[1], kk);
        mma_f16(kk < 2 ? sa : sb2, e4m3x2_to_h2(wg & 0xFFFF), e4m3x2_to_h2(wg8 & 0xFFFF), cvhi8(wg),
                cvhi8(wg8), qb[kk][0], qb[kk][1]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sc[ci][e] = (sa[e] + sb2[e]) * sl2;
        if (pbase + 16 * i + (e < 2 ? g : g + 8) < 0) sc[ci][e] = NEG;
      }
    }
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      float mx = fmaxf(fmaxf(sc[0][jj], sc[0][jj + 2]), fmaxf(sc[1][jj], sc[1][jj + 2]));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 16));
      const float mn = fmaxf(m[jj], mx);
      const float al = ex2(m[jj] - mn);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) { o[mt][jj] *= al; o[mt][jj + 2] *= al; }
      la[jj] *= al; la[jj + 2] *= al;
      m[jj] = mn;
    }
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      if (ci == 1 && !two) break;
      const uint32_t P0 = f2_to_h2(ex2(sc[ci][0] - m[0]), ex2(sc[ci][1] - m[1]));
      const uint32_t P1 = f2_to_h2(ex2(sc[ci][2] - m[0]), ex2(sc[ci][3] - m[1]));
      const uint32_t b0 = movtrans(P0), b1 = movtrans(P1);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int jx = 2 * mt;
        const uint32_t sel = (jx & 3) == 0 ? 0x5140u : 0x7362u;
        const uint32_t x0 = jx < 4 ? vb[ci][0].x : vb[ci][0].y, x1 = jx < 4 ? vb[ci][1].x : vb[ci][1].y;
        const uint32_t x8 = jx < 4 ? vb[ci][2].x : vb[ci][2].y, x9 = jx < 4 ? vb[ci][3].x : vb[ci][3].y;
        const uint32_t w01 = __byte_perm(x0, x1, sel), w89 = __byte_perm(x8, x9, sel);
        mma_f16(o[mt], e4m3x2_to_h2(w01 & 0xFFFF), cvhi8(w01), e4m3x2_to_h2(w89 & 0xFFFF),
                cvhi8(w89), b0, b1);
      }
      mma_f16(la, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, b0, b1);
    }
  }
  // ---- in-CTA fold over the NW warps: warp w < 8 folds head w
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    float* d = sW + (warp * 8 + 2 * t + jj) * SL + 8 * g;
    *reinterpret_cast<float4*>(d) = make_float4(o[0][jj], o[0][jj + 2], o[1][jj], o[1][jj + 2]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(o[2][jj], o[2][jj + 2], o[3][jj], o[3][jj + 2]);
    if (g == 0) sML[warp * 8 + 2 * t + jj] = make_float2(m[jj], la[jj]);
  }
  __syncthreads();
  float y0 = 0.f, y1 = 0.f, Mh = NEG, Lh = 0.f;
  if (warp < 8) {
    float M = NEG;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) M = fmaxf(M, sML[ww * 8 + warp].x);
    float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      const float2 ml = sML[ww * 8 + warp];
      const float f = ex2(ml.x - M);
      const float2 v = *reinterpret_cast<const float2*>(sW + (ww * 8 + warp) * SL + 2 * lane);
      Ls += ml.y * f; a += v.x * f; bb += v.y * f;
    }
    y0 = a; y1 = bb; Mh = M; Lh = Ls;
  }

  // ---- owner push: head w -> rank w * CL / 8, slot ((w - first(owner)) * CL + c)
  cl_wait();
  if (warp >= 8) return;
  const int ow = warp * CL / 8;
  {
    const uint32_t dst = mapa(smaddr(sR + ((warp - first_of(ow, CL)) * CL + c) * SL), (uint32_t)ow);
    const uint32_t rb = mapa(smaddr(&sbar), (uint32_t)ow);
    st_async2(dst + 8 * lane, y0, y1, rb);
    if (lane == 0) st_async2(dst + 256, Mh, Lh, rb);
  }
  if (ow != c) return;
  mbar_wait0(smaddr(&sbar));
  const int lh = warp - myfirst;
  float2 ov[CL], mv[CL];
#pragma unroll
  for (int k = 0; k < CL; ++k) {
    ov[k] = *reinterpret_cast<const float2*>(sR + (lh * CL + k) * SL + 2 * lane);
    mv[k] = *reinterpret_cast<const float2*>(sR + (lh * CL + k) * SL + 64);
  }
  float M = NEG;
#pragma unroll
  for (int k = 0; k < CL; ++k) M = fmaxf(M, mv[k].x);
  float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
  for (int k = 0; k < CL; ++k) {
    const float f = ex2(mv[k].x - M);
    Ls += mv[k].y * f; a += ov[k].x * f; bb += ov[k].y * f;
  }
  const float inv = __fdividef(vs, Ls);
  a *= inv; bb *= inv;
  float ss = a * a + bb * bb;
#pragma unroll
  for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float z0 = a * rr * sg0;
  const float z1 = bb * rr * sg1;
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)bj * Hq * 64 + (8 * h + warp) * 64 + 2 * lane) =
      __floats2bfloat162_rn(z0, z1);
}

template <int CL, int NW, int MINB, bool PAD, bool ST, bool SP = false>
static int dyn_smem() {
  const int need = NW * 2 * Shape<CL, NW>::MKPW * 64;
  return PAD && need < PADB ? PADB : need;
}

template <int CL, int NW, int MINB, bool PAD, bool ST, bool SP = false>
static void set_attr() {
  static bool init = false;
  if (init) return;
  cudaFuncSetAttribute(v1sg_kernel<CL, NW, MINB, PAD, ST, SP>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       dyn_smem<CL, NW, MINB, PAD, ST, SP>());
  init = true;
}

template <int CL, int NW, int MINB, bool PAD, bool ST, bool SP = false>
static cudaLaunchConfig_t cfg_for(int nclusters, cudaStream_t s, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nclusters * CL);
  cfg.blockDim = dim3(NW * 32);
  cfg.dynamicSmemBytes = dyn_smem<CL, NW, MINB, PAD, ST, SP>();
  cfg.stream = s;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}

template <int CL, int NW, int MINB, bool PAD, bool ST, bool SP = false>
static void launch(const P& p, int nclusters, cudaStream_t s) {
  set_attr<CL, NW, MINB, PAD, ST, SP>();
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = cfg_for<CL, NW, MINB, PAD, ST, SP>(nclusters, s, at);
  cudaLaunchKernelEx(&cfg, v1sg_kernel<CL, NW, MINB, PAD, ST, SP>, p);
}

// regs, local bytes, static smem, dynamic smem, max active clusters, max CTAs/SM
template <int CL, int NW, int MINB, bool PAD, bool ST, bool SP = false>
static std::vector<int64_t> attrs_t() {
  set_attr<CL, NW, MINB, PAD, ST, SP>();
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, (const void*)v1sg_kernel<CL, NW, MINB, PAD, ST, SP>);
  int occ = -1, bpm = -1;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = cfg_for<CL, NW, MINB, PAD, ST, SP>(64, 0, at);
  cudaOccupancyMaxActiveClusters(&occ, (void*)v1sg_kernel<CL, NW, MINB, PAD, ST, SP>, &cfg);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, v1sg_kernel<CL, NW, MINB, PAD, ST, SP>, NW * 32,
                                                dyn_smem<CL, NW, MINB, PAD, ST, SP>());
  cudaGetLastError();
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)dyn_smem<CL, NW, MINB, PAD, ST, SP>(),
          occ, bpm};
}
}  // namespace v19


void v1s_run(int64_t cl, torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out, int64_t B,
             int64_t L, int64_t Hkv, int64_t pshift, double sl2, int64_t sp) {
  v12::P p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.pt = pt.data_ptr<int>(); p.seq_lens = seq.data_ptr<int>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr(); p.cache_loc = cloc.data_ptr<int64_t>();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>(); p.inv_freq = invf.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.pt_ld = (int)pt.stride(0); p.L = (int)L; p.Hkv = (int)Hkv;
  p.pshift = (int)pshift; p.scale_log2 = (float)sl2; p.dbg = nullptr;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int ncl = (int)(B * L * Hkv);
  if (cl == 6 && sp) v19::launch<6, 8, 1, true, false, true>(p, ncl, s);
  else if (cl == 6) v19::launch<6, 8, 1, true, false>(p, ncl, s);
  else if (cl == 4) v12::launch<4, 4, false>(p, ncl, s);
  else v12::launch<2, 4, false>(p, ncl, s);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "v1s launch failed: ", cudaGetErrorString(e));
}

std::vector<int64_t> v1s_attrs(int64_t sp) {
  return sp ? v19::attrs_t<6, 8, 1, true, false, true>() : v19::attrs_t<6, 8, 1, true, false>();
}

int64_t v1s_occ(int64_t cl) {
  if (cl == 7) return v19::attrs_t<6, 8, 1, true, false, true>()[4];
  return cl == 6 ? v19::attrs_t<6, 8, 1, true, false>()[4]
       : cl == 4 ? v12::attrs_t<4, 4, false>()[4] : v12::attrs_t<2, 4, false>()[4];
}
"""
V1S_CPP = r"""
#include <vector>
void v1s_run(int64_t cl, torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out, int64_t B,
             int64_t L, int64_t Hkv, int64_t pshift, double sl2, int64_t sp);
int64_t v1s_occ(int64_t cl);
std::vector<int64_t> v1s_attrs(int64_t sp);
"""
_V1S = None
_V1S_OCC = {}


def _v1s():
    global _V1S
    if _V1S is None:
        from torch.utils.cpp_extension import load_inline
        _V1S = load_inline(
            name="okc_attn_rvstr2takns", cpp_sources=[V1S_CPP], cuda_sources=[V1S_SRC], functions=["v1s_run", "v1s_occ"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False)
        for cl in (2, 4, 6, 7):
            _V1S_OCC[cl] = int(_V1S.v1s_occ(cl))
    return _V1S


def _v1s_cluster(batch, length, hkv):
    ext = _v1s()
    n = batch * length * hkv
    for cl in (6, 4, 2):
        if n <= _V1S_OCC[cl]:
            return cl
    return 0


# ---- exp13: batched sliding decode (exp13_bs.cu, one arm): one cluster of 2 CTAs per (request, KV head)
BS_ARMS = [[3, 1, 2, 8, 8, 4, 1, 0], [13, 1, 2, 8, 8, 4, 1, 1], [19, 1, 2, 16, 4, 2, 1, 1]]  # x26: (id, HPC, CL, NW, NCH, D, MINB, SP); 3 = v94 generic, 13 = its SP instance
BS_SRC = "#define BS13_ARMS(X) " + " ".join("X(%d, %d, %d, %d, %d, %d, %d, %s)" % (*a[:7], "true" if a[7] else "false") for a in BS_ARMS) + "\n" + r"""
// exp13_bs.cu: batched sliding-window decode (q_len 1, window 2048, Hq = 8 Hkv, D 64, page size any power of 2) as
// one launch of thread-block clusters, built from the exp7 / sub_v87 A16 kernel (t16).
//
// One cluster of CL CTAs per unit; a unit is (request, HPC KV heads): HPC = 1 is one cluster per (request, KV head),
// HPC = 2 one cluster per request with the two KV heads on alternate warps (sibling warps read both 64 B halves of each
// 128 B row at the same time). Warp w of a CTA serves KV head h0 + w % HPC and key group w / HPC; key group kg of rank c
// owns the KPW = 16 NCH consecutive window slots starting at c NWK KPW + kg KPW, where window slot s <-> position
// seq - 2047 + s (slot 2047 = the new token).
//
// Per warp (all of it is the A16 body, generalised from 1 to NCH chunks of 16 keys):
//  - hop 1: seq, q (head 8 h + g, dims 16 t ..), scales, inv_freq, the gate words this warp may finalize, and (only the
//    warp that holds slot 2047) the new k / v and cache_loc;
//  - page table: KPW / 32 unconditional clamped loads per lane (lane l holds the rows of keys l, l + 32, ...), handed to
//    the gather lanes with shuffles. Masked positions (< 0) and the new token read a valid clamped row, discarded later;
//  - register-direct gather, D chunks in flight (ring); K of chunks i + D is refilled right after the QK of chunk i,
//    V right after its PV;
//  - q prep under the round trip (RMS, RoPE with one sincosf per lane, f16); the new K (RMS, RoPE, e4m3 / k_scale) and
//    V (e4m3 / v_scale) are written to cache_loc and substituted into the registers of slot 2047;
//  - swap-AB f16 mma.sync (keys = m16, the 8 q heads = n8), exact online softmax per 32 keys (log2 domain).
// Merge: 8-warp fold in smem per q head, then the A16 owner push: q head qh of the cluster goes by st.async
// complete_tx to rank qh / HPO; owners LSE-merge the CL partials, v_scale / L, RMSNorm x sigmoid(gate), bf16 store.
// Optional dbg (per CTA: smid, start, end, rank; %globaltimer) for placement / span diagnosis.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

namespace bs13 {
constexpr float NEG = -1e30f;
constexpr int SL = 68;  // floats per partial slot: o[64] | m | l | pad 2 (272 B)

struct P {
  const __nv_bfloat16* qkv;   // [B, QW]: q Hq*64 | k Hkv*64 | v Hkv*64 | gate Hq*64
  const int* pt;              // [B, pt_ld]
  const int* seq_lens;        // [B]: the new token's position
  uint8_t* kc;                // [rows, Hkv, 64] e4m3
  uint8_t* vc;
  const int64_t* cache_loc;   // [B]
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;      // [32]
  __nv_bfloat16* out;         // [B, Hq * 64]
  long long* dbg;             // optional [CTAs][4]
  int pt_ld, Hkv, pshift;
  float scale_log2;           // sm_scale * qk_scale_factor * log2(e)
};

__device__ __forceinline__ int ldnc_s32(const int* p) {
  int r; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ long long ldnc_s64(const int64_t* p) {
  long long r; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(r) : "l"(p)); return r;
}
__device__ __forceinline__ float ldnc_f32(const float* p) {
  float r; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint4 ldnc4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldna4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldna2(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r;
}
__device__ __forceinline__ float ex2(float x) {
  float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x16) {
  uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)x16)); return r;
}

// carry: e4m3x2 -> f16x2 of a word's high 16 bits through the .H1 operand form (no shift instruction)
__device__ __forceinline__ uint32_t cvhi8(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t f2_to_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t smaddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_wait0(uint32_t bar) {
  asm volatile(
      "{\n .reg .pred P;\nW_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0;\n"
      " @!P bra W_%=;\n}\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ long long gtimer() { return 0; }   // diagnostic stamps compiled out
__device__ __forceinline__ unsigned smid() {
  unsigned r; asm volatile("mov.u32 %0, %%smid;\n" : "=r"(r)); return r;
}

// K fragment of one 16-key chunk: lane (g, t) holds keys g, g + 8, bytes 16 t .. 16 t + 15 of its head.
// The rows come from the page-table word held by lane `base + key` (rw = that chunk's word).
__device__ __forceinline__ void load_k(uint4 (&kb)[2], int rw, int base, int g, int t, const uint8_t* kbase,
                                       size_t rs) {
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int r = __shfl_sync(~0u, rw, base + g + 8 * e);
    kb[e] = ldna4(kbase + (size_t)r * rs + 16 * t);
  }
}
// V fragment: lane (g, t) holds keys 2t, 2t + 1, 2t + 8, 2t + 9, bytes 8 g .. 8 g + 7.
__device__ __forceinline__ void load_v(uint2 (&vb)[4], int rw, int base, int g, int t, const uint8_t* vbase,
                                       size_t rs) {
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int r = __shfl_sync(~0u, rw, base + 2 * t + (e & 1) + 8 * (e >> 1));
    vb[e] = ldna2(vbase + (size_t)r * rs + 8 * g);
  }
}

// x26: SP = the scored layout (Hkv 2, page 1, no stamps): unit decode, strides and page math fold.
template <bool SP>
__device__ __forceinline__ const P& specref(const P& q, P& tmp) {
  if constexpr (!SP) {
    return q;
  } else {
    tmp = q;
    tmp.pshift = 0; tmp.Hkv = 2; tmp.dbg = nullptr;
    return tmp;
  }
}


// b1_sliding: sincos without sincosf's Payne-Hanek path and stack frame (see T16_SRC's sincos_ns)
__device__ __forceinline__ void sincos_ns(float x, float* s, float* c) {
  const double xd = (double)x;
  const double kq = rint(xd * 0.63661977236758134308);
  const double r = fma(-kq, 6.123233995736766036e-17, fma(-kq, 1.5707963267948966192, xd));
  const float rf = (float)r;
  const float s0 = __sinf(rf), c0 = __cosf(rf);
  const int q = (int)(((long long)kq) & 3);
  *s = q == 0 ? s0 : q == 1 ? c0 : q == 2 ? -s0 : -c0;
  *c = q == 0 ? c0 : q == 1 ? -s0 : q == 2 ? -c0 : s0;
}

template <int HPC, int CL, int NW, int NCH, int D, int MINB, bool SP = false>
__global__ void __launch_bounds__(NW * 32, MINB) bs_kernel(const P p_) {
  P tmp_;
  const P& p = specref<SP>(p_, tmp_);
  constexpr int NWK = NW / HPC;                  // key groups (warps per KV head) per CTA
  constexpr int KPW = 16 * NCH;                  // window slots per warp
  static_assert(NW % HPC == 0 && CL * NWK * KPW == 2048, "geometry");
  static_assert(NCH % 2 == 0 && D % 2 == 0 && D <= NCH && D >= 2, "chunks");
  constexpr int QH = 8 * HPC;                    // q heads per cluster
  constexpr int HPO = QH >= CL ? QH / CL : 1;    // q heads per owner rank
  constexpr int NPT = KPW / 32;                  // page-table words per lane
  constexpr int FPW = (QH + NW - 1) / NW;        // q heads folded per warp (at most)
  __shared__ __align__(16) float sW[NW * 8 * SL];   // per-warp o of its 8 q heads
  __shared__ __align__(16) float2 sML[NW * 8];      // per-warp (m, l)
  __shared__ __align__(16) float sR[HPO * CL * SL]; // owner: the CL ranks' partials of its HPO heads
  __shared__ __align__(8) uint64_t sbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = (int)cluster_rank();
  const int unit = blockIdx.x / CL;
  const int Hkv = p.Hkv, UPR = Hkv / HPC, Hq = 8 * Hkv, QW = 2 * Hq * 64 + 2 * Hkv * 64;
  const int b = unit / UPR, h0 = (unit % UPR) * HPC;
  const int hd = warp % HPC, kg = warp / HPC, h = h0 + hd;
  const size_t rs = (size_t)Hkv * 64;            // bytes per cache row (all KV heads)

  if (tid == 0) {                                // the owner mbarrier: one arrival plus HPO x CL x 264 bytes
    const uint32_t bar = smaddr(&sbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(HPO * CL * 264) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (p.dbg) {
      long long* d = p.dbg + (size_t)blockIdx.x * 4;
      d[0] = smid(); d[1] = gtimer(); d[3] = c;
    }
  }
  cl_arrive_relaxed();

  // ---- hop 1: every independent load in one burst
  const __nv_bfloat16* tok = p.qkv + (size_t)b * QW;
  const int seq = ldnc_s32(p.seq_lens + b);
  const uint4 qr0 = ldnc4(tok + (8 * h + g) * 64 + 16 * t), qr1 = ldnc4(tok + (8 * h + g) * 64 + 16 * t + 8);
  const float ks = ldnc_f32(p.k_scale), vs = ldnc_f32(p.v_scale);
  const float invf = ldnc_f32(p.inv_freq + lane);
  uint32_t gw[FPW];
#pragma unroll
  for (int f = 0; f < FPW; ++f) {
    const int qh = warp + f * NW;
    gw[f] = 0;
    if (qh < QH && qh / HPO == c)
      gw[f] = (uint32_t)ldnc_s32(reinterpret_cast<const int*>(tok + Hq * 64 + 2 * Hkv * 64 + (8 * h0 + qh) * 64 + 2 * lane));
  }
  const bool own_new = c == CL - 1 && kg == NWK - 1;   // this warp's last slot is window slot 2047
  uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv = nk0;
  long long cloc = 0;
  if (own_new) {
    nk0 = ldnc4(tok + Hq * 64 + h * 64 + 16 * t);
    nk1 = ldnc4(tok + Hq * 64 + h * 64 + 16 * t + 8);
    nv = ldnc4(tok + Hq * 64 + Hkv * 64 + h * 64 + 8 * g);
    cloc = ldnc_s64(p.cache_loc + b);
  }

  // ---- hop 2: page table. Lane l holds the row of the warp's slot l + 32 u. Unconditional loads at a clamped
  // position (exp12: a guarded volatile load serializes); positions < 0 and the new token (pos = seq) map to a valid
  // row whose data is masked / replaced later.
  const int sbase = c * (NWK * KPW) + kg * KPW;
  const int pbase = seq - 2047 + sbase;
  const int* ptb = p.pt + (size_t)b * p.pt_ld;
  const int sh = p.pshift, msk = (1 << sh) - 1, pmax = max(seq - 1, 0);
  int rowv[NPT];
#pragma unroll
  for (int u = 0; u < NPT; ++u) {
    const int pc = min(max(pbase + 32 * u + lane, 0), pmax);
    rowv[u] = (ldnc_s32(ptb + (pc >> sh)) << sh) | (pc & msk);
  }

  // ---- register-direct gather: chunks 0 .. D - 1 now, the rest refilled inside the loop
  const uint8_t* kbase = p.kc + h * 64;
  const uint8_t* vbase = p.vc + h * 64;
  uint4 kb[D][2];
  uint2 vb[D][4];
#pragma unroll
  for (int i = 0; i < D; ++i) {
    load_k(kb[i], rowv[i >> 1], 16 * (i & 1), g, t, kbase, rs);
    load_v(vb[i], rowv[i >> 1], 16 * (i & 1), g, t, vbase, rs);
  }

  // ---- q prep under the KV round trip: RMS, RoPE (one sincosf per lane = frequency lane), f16.
  // Lane (g, t) holds q head 8 h + g, dims 16 t .. 16 t + 15.
  uint32_t qb[4][2];
  const float sl2 = p.scale_log2 * ks;
  float sn, cs;
  sincos_ns((float)seq * invf, &sn, &cs);
  {
    float qf[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qf[2 * w] = bf_lo(w4(qr0, w)); qf[2 * w + 1] = bf_hi(w4(qr0, w));
      qf[8 + 2 * w] = bf_lo(w4(qr1, w)); qf[8 + 2 * w + 1] = bf_hi(w4(qr1, w));
    }
    float sq = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) sq += qf[d] * qf[d];
    sq += __shfl_xor_sync(~0u, sq, 1); sq += __shfl_xor_sync(~0u, sq, 2);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int d = 0; d < 16; ++d) qf[d] *= rq;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
      const float e = qf[2 * jp], o = qf[2 * jp + 1];
      qf[2 * jp] = e * cc - o * ss; qf[2 * jp + 1] = e * ss + o * cc;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qb[w][0] = f2_to_h2(qf[4 * w], qf[4 * w + 1]);
      qb[w][1] = f2_to_h2(qf[4 * w + 2], qf[4 * w + 3]);
    }
  }
  // ---- the new token (one warp per KV head): K = e4m3(RoPE(RMS(k)) / k_scale), V = e4m3(v / v_scale) -> cache_loc
  uint4 kn8 = make_uint4(0, 0, 0, 0);
  uint2 vn8 = make_uint2(0, 0);
  if (own_new) {
    float kf[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      kf[2 * w] = bf_lo(w4(nk0, w)); kf[2 * w + 1] = bf_hi(w4(nk0, w));
      kf[8 + 2 * w] = bf_lo(w4(nk1, w)); kf[8 + 2 * w + 1] = bf_hi(w4(nk1, w));
    }
    float sk = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) sk += kf[d] * kf[d];
    sk += __shfl_xor_sync(~0u, sk, 1); sk += __shfl_xor_sync(~0u, sk, 2);
    const float rk2 = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int d = 0; d < 16; ++d) kf[d] *= rk2;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
      const float e = kf[2 * jp], o = kf[2 * jp + 1];
      kf[2 * jp] = e * cc - o * ss; kf[2 * jp + 1] = e * ss + o * cc;
    }
    const float iks = 1.f / ks, ivs = 1.f / vs;
    uint32_t kw[4];
#pragma unroll
    for (int w = 0; w < 4; ++w)
      kw[w] = f2_to_e4m3x2(kf[4 * w] * iks, kf[4 * w + 1] * iks) |
              (f2_to_e4m3x2(kf[4 * w + 2] * iks, kf[4 * w + 3] * iks) << 16);
    kn8 = make_uint4(kw[0], kw[1], kw[2], kw[3]);
    uint32_t vw[2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t a = w4(nv, 2 * w), bq = w4(nv, 2 * w + 1);
      vw[w] = f2_to_e4m3x2(bf_lo(a) * ivs, bf_hi(a) * ivs) | (f2_to_e4m3x2(bf_lo(bq) * ivs, bf_hi(bq) * ivs) << 16);
    }
    vn8 = make_uint2(vw[0], vw[1]);
    if (g == 0) *reinterpret_cast<uint4*>(p.kc + (size_t)cloc * rs + h * 64 + 16 * t) = kn8;
    if (t == 0) *reinterpret_cast<uint2*>(p.vc + (size_t)cloc * rs + h * 64 + 8 * g) = vn8;
  }

  // ---- the warp's NCH chunks, two per online-softmax step (log2 domain)
  float m[2] = {NEG, NEG}, o[4][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[mt][e] = 0.f;
#pragma unroll
  for (int s = 0; s < NCH / 2; ++s) {
    const int i0 = 2 * s, S0 = i0 % D, S1 = (i0 + 1) % D;
    if (i0 + 1 == NCH - 1 && own_new) {          // slot 2047 = key 15 of the last chunk
      if (g == 7) kb[S1][1] = kn8;
      if (t == 3) vb[S1][3] = vn8;
    }
    const bool active = pbase + 16 * i0 + 31 >= 0;   // warp-uniform: some key of the pair is in the window
    float sc[2][4];
#pragma unroll
    for (int ci = 0; ci < 2; ++ci)
#pragma unroll
      for (int e = 0; e < 4; ++e) sc[ci][e] = NEG;
    if (active) {
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const int S = ci ? S1 : S0, i = i0 + ci;
        float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t wg = w4(kb[S][0], kk), wg8 = w4(kb[S][1], kk);
          mma_f16(kk < 2 ? sa : sb2, e4m3x2_to_h2(wg & 0xFFFF), e4m3x2_to_h2(wg8 & 0xFFFF), cvhi8(wg),
                  cvhi8(wg8), qb[kk][0], qb[kk][1]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          sc[ci][e] = (sa[e] + sb2[e]) * sl2;
          if (pbase + 16 * i + (e < 2 ? g : g + 8) < 0) sc[ci][e] = NEG;
        }
      }
    }
    if (i0 + D < NCH) {                          // refill K of chunks i0 + D, i0 + D + 1
      load_k(kb[S0], rowv[(i0 + D) >> 1], 16 * ((i0 + D) & 1), g, t, kbase, rs);
      load_k(kb[S1], rowv[(i0 + D + 1) >> 1], 16 * ((i0 + D + 1) & 1), g, t, kbase, rs);
    }
    if (active) {
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        float mx = fmaxf(fmaxf(sc[0][jj], sc[0][jj + 2]), fmaxf(sc[1][jj], sc[1][jj + 2]));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 16));
        const float mn = fmaxf(m[jj], mx);
        const float al = ex2(m[jj] - mn);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) { o[mt][jj] *= al; o[mt][jj + 2] *= al; }
        la[jj] *= al; la[jj + 2] *= al;
        m[jj] = mn;
      }
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const int S = ci ? S1 : S0;
        const uint32_t P0 = f2_to_h2(ex2(sc[ci][0] - m[0]), ex2(sc[ci][1] - m[1]));
        const uint32_t P1 = f2_to_h2(ex2(sc[ci][2] - m[0]), ex2(sc[ci][3] - m[1]));
        const uint32_t b0 = movtrans(P0), b1 = movtrans(P1);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int jx = 2 * mt;
          const uint32_t sel = (jx & 3) == 0 ? 0x5140u : 0x7362u;
          const uint32_t x0 = jx < 4 ? vb[S][0].x : vb[S][0].y, x1 = jx < 4 ? vb[S][1].x : vb[S][1].y;
          const uint32_t x8 = jx < 4 ? vb[S][2].x : vb[S][2].y, x9 = jx < 4 ? vb[S][3].x : vb[S][3].y;
          const uint32_t w01 = __byte_perm(x0, x1, sel), w89 = __byte_perm(x8, x9, sel);
          mma_f16(o[mt], e4m3x2_to_h2(w01 & 0xFFFF), cvhi8(w01), e4m3x2_to_h2(w89 & 0xFFFF),
                  cvhi8(w89), b0, b1);
        }
        mma_f16(la, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, b0, b1);
      }
    }
    if (i0 + D < NCH) {                          // refill V
      load_v(vb[S0], rowv[(i0 + D) >> 1], 16 * ((i0 + D) & 1), g, t, vbase, rs);
      load_v(vb[S1], rowv[(i0 + D + 1) >> 1], 16 * ((i0 + D + 1) & 1), g, t, vbase, rs);
    }
  }

  // ---- in-CTA fold. o[mt][e] = dim 8g + 4(mt >> 1) + 2(mt & 1) + (e >> 1), q head 2t + (e & 1) of KV head h.
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float* d = sW + (warp * 8 + 2 * t + j) * SL + 8 * g;
    *reinterpret_cast<float4*>(d) = make_float4(o[0][j], o[0][j + 2], o[1][j], o[1][j + 2]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(o[2][j], o[2][j + 2], o[3][j], o[3][j + 2]);
    if (g == 0) sML[warp * 8 + 2 * t + j] = make_float2(m[j], la[j]);
  }
  __syncthreads();
  // warp folds q heads qh = warp + f NW of the cluster (KV head qh / 8 of the unit) over its NWK key-group warps
  float y0[FPW], y1[FPW], Mh[FPW], Lh[FPW];
#pragma unroll
  for (int f = 0; f < FPW; ++f) {
    const int qh = warp + f * NW;
    y0[f] = y1[f] = Lh[f] = 0.f; Mh[f] = NEG;
    if (qh < QH) {
      const int hq = qh >> 3, ql = qh & 7;
      float M = NEG;
#pragma unroll
      for (int k = 0; k < NWK; ++k) M = fmaxf(M, sML[(k * HPC + hq) * 8 + ql].x);
      float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
      for (int k = 0; k < NWK; ++k) {
        const int ww = k * HPC + hq;
        const float2 ml = sML[ww * 8 + ql];
        const float fct = ex2(ml.x - M);
        const float2 v = *reinterpret_cast<const float2*>(sW + (ww * 8 + ql) * SL + 2 * lane);
        Ls += ml.y * fct; a += v.x * fct; bb += v.y * fct;
      }
      y0[f] = a; y1[f] = bb; Mh[f] = M; Lh[f] = Ls;
    }
  }

  // ---- owner push: q head qh -> rank qh / HPO, slot (qh % HPO, c); senders exit at once
  cl_wait();                                     // every rank's mbarrier is initialised
  const uint32_t mybar = smaddr(&sbar);
#pragma unroll
  for (int f = 0; f < FPW; ++f) {
    const int qh = warp + f * NW;
    if (qh < QH) {
      const uint32_t ow = (uint32_t)(qh / HPO);
      const uint32_t dst = mapa(smaddr(sR + ((qh % HPO) * CL + c) * SL), ow), rb = mapa(mybar, ow);
      st_async2(dst + 8 * lane, y0[f], y1[f], rb);
      if (lane == 0) st_async2(dst + 256, Mh[f], Lh[f], rb);
    }
  }
  // ---- owners: wait for the partials, exact LSE merge, finalize
#pragma unroll
  for (int f = 0; f < FPW; ++f) {
    const int qh = warp + f * NW;
    if (qh < QH && qh / HPO == c) {
      mbar_wait0(mybar);
      const float* r0 = sR + (qh % HPO) * CL * SL;
      float M = NEG;
#pragma unroll
      for (int k = 0; k < CL; ++k) M = fmaxf(M, r0[k * SL + 64]);
      float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
      for (int k = 0; k < CL; ++k) {
        const float2 ml = *reinterpret_cast<const float2*>(r0 + k * SL + 64);
        const float2 v = *reinterpret_cast<const float2*>(r0 + k * SL + 2 * lane);
        const float fct = ex2(ml.x - M);
        Ls += ml.y * fct; a += v.x * fct; bb += v.y * fct;
      }
      const float inv = Ls > 0.f ? vs / Ls : 0.f;
      a *= inv; bb *= inv;
      float ss = a * a + bb * bb;
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
      const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const float z0 = a * rr / (1.f + __expf(-bf_lo(gw[f])));
      const float z1 = bb * rr / (1.f + __expf(-bf_hi(gw[f])));
      *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * Hq * 64 + (8 * h0 + qh) * 64 + 2 * lane) =
          __floats2bfloat162_rn(z0, z1);
    }
  }
  if (p.dbg && lane == 0)
    atomicMax(reinterpret_cast<unsigned long long*>(p.dbg + (size_t)blockIdx.x * 4 + 2), (unsigned long long)gtimer());
}

template <int HPC, int CL, int NW, int NCH, int D, int MINB, bool SP = false>
struct Arm {
  static void set_attr() {
    static bool init = false;
    if (init) return;
    if (CL > 8) cudaFuncSetAttribute(bs_kernel<HPC, CL, NW, NCH, D, MINB, SP>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  static cudaLaunchConfig_t cfg_for(int nunits, cudaStream_t s, cudaLaunchAttribute* at) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nunits * CL);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cfg;
  }
  static void launch(const P& p, int nunits, cudaStream_t s) {
    set_attr();
    cudaLaunchAttribute at[1];
    cudaLaunchConfig_t cfg = cfg_for(nunits, s, at);
    cudaLaunchKernelEx(&cfg, bs_kernel<HPC, CL, NW, NCH, D, MINB, SP>, p);
  }
  // regs, local bytes, static smem, max active clusters, max CTAs/SM, HPC, CL, NW
  static std::vector<int64_t> attrs() {
    set_attr();
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, (const void*)bs_kernel<HPC, CL, NW, NCH, D, MINB, SP>);
    int occ = -1, bpm = -1;
    cudaLaunchAttribute at[1];
    cudaLaunchConfig_t cfg = cfg_for(16, 0, at);
    cudaOccupancyMaxActiveClusters(&occ, (void*)bs_kernel<HPC, CL, NW, NCH, D, MINB, SP>, &cfg);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, bs_kernel<HPC, CL, NW, NCH, D, MINB, SP>, NW * 32, 0);
    cudaGetLastError();
    return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, occ, bpm, HPC, CL, NW};
  }
};

// arm table X(id, HPC, CL, NW, NCH, D, MINB); a submission pre-defines BS13_ARMS with the arm it dispatches.
#ifndef BS13_ARMS_UNUSED
#define BS13_ARMS_UNUSED(X)            \
  X(0, 1, 4, 8, 4, 4, 2)        \
  X(1, 2, 8, 8, 4, 4, 2)        \
  X(2, 1, 8, 4, 4, 4, 4)        \
  X(3, 1, 2, 8, 8, 4, 1)        \
  X(4, 2, 4, 8, 8, 4, 2)        \
  X(5, 1, 4, 4, 8, 4, 4)        \
  X(6, 1, 2, 16, 4, 4, 1)       \
  X(7, 1, 2, 8, 8, 8, 1)        \
  X(8, 1, 2, 8, 8, 6, 1)        \
  X(9, 1, 2, 16, 4, 2, 1)       \
  X(10, 1, 2, 8, 8, 2, 1)
#endif
}  // namespace bs13

namespace bs13 {
__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cpa16(uint32_t s, const void* gp) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gp) : "memory");
}
__device__ __forceinline__ void cpa8(uint32_t s, const void* gp) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gp) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cpa_wait_n(int n) {
  if (n <= 0) cpa_wait<0>(); else if (n == 1) cpa_wait<1>(); else if (n == 2) cpa_wait<2>(); else if (n == 3) cpa_wait<3>();
  else if (n == 4) cpa_wait<4>(); else if (n == 5) cpa_wait<5>(); else if (n == 6) cpa_wait<6>(); else cpa_wait<7>();
}

// e4m3x2 -> f16x2 of the low / high 16 bits of a word (the high form compiles to F2FP ... R.H1, no shift)
__device__ __forceinline__ uint32_t cvlo(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;\n}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t cvhi(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w)); return r;
}
// AD: page-table words pre-shifted to byte offsets (row << 7; the caller guarantees a pool below 4 GB), lane bases
// kl = kc + 64 h + 16 t, vl = vc + 64 h + 8 g: one shuffle and one 64-bit add per load
__device__ __forceinline__ void load_ka(uint4 (&kb)[2], uint32_t rw, int base, int g, const uint8_t* kl) {
#pragma unroll
  for (int e = 0; e < 2; ++e) kb[e] = ldna4(kl + __shfl_sync(~0u, rw, base + g + 8 * e));
}
__device__ __forceinline__ void load_va(uint2 (&vb)[4], uint32_t rw, int base, int t, const uint8_t* vl) {
#pragma unroll
  for (int e = 0; e < 4; ++e) vb[e] = ldna2(vl + __shfl_sync(~0u, rw, base + 2 * t + (e & 1) + 8 * (e >> 1)));
}
// q prep (RMS, RoPE, f16; optionally pre-scaled by sl2): lane (g, t) holds q head 8 h + g, dims 16 t .. 16 t + 15.
__device__ __forceinline__ void qprep(uint32_t (&qb)[4][2], const uint4& qr0, const uint4& qr1, float sn, float cs, int t,
                                      float pre) {
  float qf[16];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    qf[2 * w] = bf_lo(w4(qr0, w)); qf[2 * w + 1] = bf_hi(w4(qr0, w));
    qf[8 + 2 * w] = bf_lo(w4(qr1, w)); qf[8 + 2 * w + 1] = bf_hi(w4(qr1, w));
  }
  float sq = 0.f;
#pragma unroll
  for (int d = 0; d < 16; ++d) sq += qf[d] * qf[d];
  sq += __shfl_xor_sync(~0u, sq, 1); sq += __shfl_xor_sync(~0u, sq, 2);
  const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int d = 0; d < 16; ++d) qf[d] *= rq;
#pragma unroll
  for (int jp = 0; jp < 8; ++jp) {
    const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
    const float e = qf[2 * jp], o = qf[2 * jp + 1];
    qf[2 * jp] = (e * cc - o * ss) * pre; qf[2 * jp + 1] = (e * ss + o * cc) * pre;
  }
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    qb[w][0] = f2_to_h2(qf[4 * w], qf[4 * w + 1]);
    qb[w][1] = f2_to_h2(qf[4 * w + 2], qf[4 * w + 3]);
  }
}
// the new token: K = e4m3(RoPE(RMS(k)) / k_scale), V = e4m3(v / v_scale), written to cache_loc
__device__ __forceinline__ void newtok(uint4& kn8, uint2& vn8, const uint4& nk0, const uint4& nk1, const uint4& nv, float sn,
                                       float cs, float ks, float vs, int g, int t, uint8_t* kc, uint8_t* vc, long long cloc,
                                       size_t rs, int h) {
  float kf[16];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    kf[2 * w] = bf_lo(w4(nk0, w)); kf[2 * w + 1] = bf_hi(w4(nk0, w));
    kf[8 + 2 * w] = bf_lo(w4(nk1, w)); kf[8 + 2 * w + 1] = bf_hi(w4(nk1, w));
  }
  float sk = 0.f;
#pragma unroll
  for (int d = 0; d < 16; ++d) sk += kf[d] * kf[d];
  sk += __shfl_xor_sync(~0u, sk, 1); sk += __shfl_xor_sync(~0u, sk, 2);
  const float rk2 = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int d = 0; d < 16; ++d) kf[d] *= rk2;
#pragma unroll
  for (int jp = 0; jp < 8; ++jp) {
    const float cc = __shfl_sync(~0u, cs, 8 * t + jp), ss = __shfl_sync(~0u, sn, 8 * t + jp);
    const float e = kf[2 * jp], o = kf[2 * jp + 1];
    kf[2 * jp] = e * cc - o * ss; kf[2 * jp + 1] = e * ss + o * cc;
  }
  const float iks = 1.f / ks, ivs = 1.f / vs;
  uint32_t kw[4];
#pragma unroll
  for (int w = 0; w < 4; ++w)
    kw[w] = f2_to_e4m3x2(kf[4 * w] * iks, kf[4 * w + 1] * iks) | (f2_to_e4m3x2(kf[4 * w + 2] * iks, kf[4 * w + 3] * iks) << 16);
  kn8 = make_uint4(kw[0], kw[1], kw[2], kw[3]);
  uint32_t vw[2];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint32_t a = w4(nv, 2 * w), bq = w4(nv, 2 * w + 1);
    vw[w] = f2_to_e4m3x2(bf_lo(a) * ivs, bf_hi(a) * ivs) | (f2_to_e4m3x2(bf_lo(bq) * ivs, bf_hi(bq) * ivs) << 16);
  }
  vn8 = make_uint2(vw[0], vw[1]);
  if (g == 0) *reinterpret_cast<uint4*>(kc + (size_t)cloc * rs + h * 64 + 16 * t) = kn8;
  if (t == 0) *reinterpret_cast<uint2*>(vc + (size_t)cloc * rs + h * 64 + 8 * g) = vn8;
}

#define LDK(KB, RW, BASE) do { if constexpr (AD) load_ka(KB, (uint32_t)(RW), BASE, g, kl); else load_k(KB, RW, BASE, g, t, kbase, rs); } while (0)
#define LDV(VB, RW, BASE) do { if constexpr (AD) load_va(VB, (uint32_t)(RW), BASE, t, vl); else load_v(VB, RW, BASE, g, t, vbase, rs); } while (0)
template <int CL, int NW, int NCH, int D, int MODE>
__global__ void __launch_bounds__((NW + ((MODE & 8) ? 1 : 0)) * 32, 1) bsy_kernel(const P p) {
  constexpr bool ST = MODE & 1, PW = MODE & 8, TR = MODE & 16, CPA = MODE & 64, PF = MODE & 32, F16 = MODE & 128, FT = MODE & 256, F2 = MODE & 512, SK = MODE & 1024, VR = MODE & 2048, VRU = MODE & 4096, KR = MODE & 8192, IN = MODE & 16384, H1 = MODE & 32768, AD = MODE & 65536, NM = MODE & 131072;
  constexpr int KD = KR ? NCH : (CPA ? 2 : D);   // K ring depth
  constexpr int VD = (VR || VRU) ? NCH : (CPA ? 2 : D);   // V ring depth
  constexpr int NPART = F2 ? 2 * CL : CL;          // partial slots per owned head
  constexpr int NWK = NW, KPW = 16 * NCH, QH = 8, HPO = QH >= CL ? QH / CL : 1, NPT = KPW / 32;
  constexpr int FPW = (QH + NW - 1) / NW, Hkv = 2, Hq = 16, QW = 2 * Hq * 64 + 2 * Hkv * 64, NT = (NW + (PW ? 1 : 0)) * 32;
  constexpr size_t rs = 128;
  constexpr int DD = CPA ? 2 : D;                 // register ring depth (cp.async: the pair being computed)
  static_assert(CL * NWK * KPW == 2048, "geometry");
  static_assert(!F2 || NW == 16, "F2");
  static_assert(NW >= QH, "one fold warp per q head");
  static_assert(NCH % 2 == 0 && D % 2 == 0 && D <= NCH && D >= 2 && NCH <= 8, "chunks");
  __shared__ __align__(16) float sW[NW * 8 * SL];
  __shared__ __align__(16) float2 sML[NW * 8];
  __shared__ __align__(16) float sR[HPO * NPART * SL];
  __shared__ __align__(16) uint32_t sQ[PW ? 8 * 32 : 1];
  __shared__ __align__(16) uint4 sNK[PW ? 32 : 1];
  __shared__ __align__(16) uint2 sNV[PW ? 32 : 1];
  __shared__ __align__(8) uint64_t sbar;
  extern __shared__ __align__(128) uint8_t dyn[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = (int)cluster_rank();
  const int unit = blockIdx.x / CL;
  const int b = unit >> 1, h = unit & 1, h0 = h;
  if (tid == 0) {
    const uint32_t bar = smaddr(&sbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(HPO * NPART * 264) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cl_arrive_relaxed();
  const __nv_bfloat16* tok = p.qkv + (size_t)b * QW;
  const bool own_cta = c == CL - 1;

  if constexpr (PW) {
    if (warp == NW) {                              // ---- prep warp: q prep and the new token, once per CTA
      const int seq = ldnc_s32(p.seq_lens + b);
      const uint4 qr0 = ldnc4(tok + (8 * h + g) * 64 + 16 * t), qr1 = ldnc4(tok + (8 * h + g) * 64 + 16 * t + 8);
      const float ks = ldnc_f32(p.k_scale);
      const float invf = ldnc_f32(p.inv_freq + lane);
      uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv = nk0;
      long long cloc = 0;
      float vs = 1.f;
      if (own_cta) {
        nk0 = ldnc4(tok + Hq * 64 + h * 64 + 16 * t);
        nk1 = ldnc4(tok + Hq * 64 + h * 64 + 16 * t + 8);
        nv = ldnc4(tok + Hq * 64 + Hkv * 64 + h * 64 + 8 * g);
        cloc = ldnc_s64(p.cache_loc + b);
        vs = ldnc_f32(p.v_scale);
      }
      float sn, cs;
      sincosf((float)seq * invf, &sn, &cs);
      uint32_t qb[4][2];
      qprep(qb, qr0, qr1, sn, cs, t, TR ? p.scale_log2 * ks : 1.f);
#pragma unroll
      for (int w = 0; w < 4; ++w) { sQ[(2 * w) * 32 + lane] = qb[w][0]; sQ[(2 * w + 1) * 32 + lane] = qb[w][1]; }
      if (own_cta) {
        uint4 kn8; uint2 vn8;
        newtok(kn8, vn8, nk0, nk1, nv, sn, cs, ks, vs, g, t, p.kc, p.vc, cloc, rs, h);
        sNK[lane] = kn8; sNV[lane] = vn8;
      }
      nbar_arrive(1, NT);
      cl_wait();
      return;
    }
  }

  const int hd = 0, kg = warp;
  (void)hd;
  // ---- hop 1
  const int seq = ldnc_s32(p.seq_lens + b);
  uint4 qr0 = make_uint4(0, 0, 0, 0), qr1 = qr0;
  float invf = 0.f;
  if constexpr (!PW) {
    qr0 = ldnc4(tok + (8 * h + g) * 64 + 16 * t); qr1 = ldnc4(tok + (8 * h + g) * 64 + 16 * t + 8);
    invf = ldnc_f32(p.inv_freq + lane);
  }
  const float ks = (PW && TR) ? 1.f : ldnc_f32(p.k_scale);
  const float vs = ldnc_f32(p.v_scale);
  uint32_t gw[FPW];
#pragma unroll
  for (int f = 0; f < FPW; ++f) {
    const int qh = warp + f * NW;
    gw[f] = 0;
    if (qh < QH && qh / HPO == c)
      gw[f] = (uint32_t)ldnc_s32(reinterpret_cast<const int*>(tok + Hq * 64 + 2 * Hkv * 64 + (8 * h0 + qh) * 64 + 2 * lane));
  }
  const bool own_new = own_cta && kg == NWK - 1;
  uint4 nk0 = make_uint4(0, 0, 0, 0), nk1 = nk0, nv = nk0;
  long long cloc = 0;
  if (!PW && own_new) {
    nk0 = ldnc4(tok + Hq * 64 + h * 64 + 16 * t);
    nk1 = ldnc4(tok + Hq * 64 + h * 64 + 16 * t + 8);
    nv = ldnc4(tok + Hq * 64 + Hkv * 64 + h * 64 + 8 * g);
    cloc = ldnc_s64(p.cache_loc + b);
  }
  // ---- hop 2: page table
  const int sbase = c * (NWK * KPW) + kg * KPW;
  const int pbase = seq - 2047 + sbase;
  const int* ptb = p.pt + (size_t)b * p.pt_ld;
  const int pmax = max(seq - 1, 0);
  int rowv[NPT];
#pragma unroll
  for (int u = 0; u < NPT; ++u) {
    const int pc = min(max(pbase + 32 * u + lane, 0), pmax);
    rowv[u] = AD ? (int)((uint32_t)ldnc_s32(ptb + pc) << 7) : ldnc_s32(ptb + pc);
  }
  uint32_t qb[4][2];
  uint4 kn8 = make_uint4(0, 0, 0, 0);
  uint2 vn8 = make_uint2(0, 0);
  float sl2 = TR ? 1.f : p.scale_log2 * ks;
  if constexpr (!PW && IN) {                       // q prep and the new token under the page-table round trip
    float sn, cs;
    sincosf((float)seq * invf, &sn, &cs);
    qprep(qb, qr0, qr1, sn, cs, t, TR ? p.scale_log2 * ks : 1.f);
    if (TR) sl2 = 1.f;
    if (own_new) newtok(kn8, vn8, nk0, nk1, nv, sn, cs, ks, vs, g, t, p.kc, p.vc, cloc, rs, h);
  }
  const uint8_t* kbase = p.kc + h * 64;
  const uint8_t* vbase = p.vc + h * 64;
  const uint8_t* const kl = kbase + 16 * t;
  const uint8_t* const vl = vbase + 8 * g;
  uint4 kb[KD][2];
  uint2 vb[VD][4];
  uint8_t* const wslot = dyn + (size_t)warp * NCH * 2048;
  if constexpr (CPA) {                             // every chunk requested now, one cp.async group per chunk
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
      const uint32_t sb = smaddr(wslot + i * 2048);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int r = __shfl_sync(~0u, rowv[i >> 1], 16 * (i & 1) + g + 8 * e);
        cpa16(sb + e * 512 + lane * 16, kbase + (size_t)r * rs + 16 * t);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = __shfl_sync(~0u, rowv[i >> 1], 16 * (i & 1) + 2 * t + (e & 1) + 8 * (e >> 1));
        cpa8(sb + 1024 + (e >> 1) * 512 + lane * 16 + (e & 1) * 8, vbase + (size_t)r * rs + 8 * g);
      }
      cpa_commit();
    }
  } else {
#pragma unroll
    for (int i = 0; i < DD; ++i) {
      LDK(kb[i], rowv[i >> 1], 16 * (i & 1));
      LDV(vb[i], rowv[i >> 1], 16 * (i & 1));
    }
    if constexpr (VRU) {
#pragma unroll
      for (int i = DD; i < NCH; ++i) LDV(vb[i], rowv[i >> 1], 16 * (i & 1));
    }
    if constexpr (PF) {                            // L2 prefetch of the chunks the ring refills later (no registers)
#pragma unroll
      for (int i = DD; i < NCH; ++i) {
        const int r = __shfl_sync(~0u, rowv[i >> 1], 16 * (i & 1) + (lane & 15));
        const uint8_t* a = (lane < 16 ? kbase : vbase) + (size_t)r * rs;
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a));
      }
    }
  }
  if constexpr (!PW && !IN) {
    float sn, cs;
    sincosf((float)seq * invf, &sn, &cs);
    qprep(qb, qr0, qr1, sn, cs, t, TR ? sl2 * 0.f + p.scale_log2 * ks : 1.f);
    if (TR) sl2 = 1.f;
    if (own_new) newtok(kn8, vn8, nk0, nk1, nv, sn, cs, ks, vs, g, t, p.kc, p.vc, cloc, rs, h);
  } else if constexpr (PW) {
    nbar_sync(1, NT);
#pragma unroll
    for (int w = 0; w < 4; ++w) { qb[w][0] = sQ[(2 * w) * 32 + lane]; qb[w][1] = sQ[(2 * w + 1) * 32 + lane]; }
    if (own_new) { kn8 = sNK[lane]; vn8 = sNV[lane]; }
  }

  float m[2] = {NEG, NEG}, o[4][4], la[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[mt][e] = 0.f;
#pragma unroll
  for (int s = 0; s < NCH / 2; ++s) {
    const int i0 = 2 * s;
    int S0 = i0 % KD, S1 = (i0 + 1) % KD;
    if constexpr (CPA) {
      S0 = 0; S1 = 1;
      cpa_wait_n(NCH - 2 - i0);
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const uint8_t* sb = wslot + (i0 + ci) * 2048;
        kb[ci][0] = *reinterpret_cast<const uint4*>(sb + lane * 16);
        kb[ci][1] = *reinterpret_cast<const uint4*>(sb + 512 + lane * 16);
        const uint4 v01 = *reinterpret_cast<const uint4*>(sb + 1024 + lane * 16);
        const uint4 v23 = *reinterpret_cast<const uint4*>(sb + 1536 + lane * 16);
        vb[ci][0] = make_uint2(v01.x, v01.y); vb[ci][1] = make_uint2(v01.z, v01.w);
        vb[ci][2] = make_uint2(v23.x, v23.y); vb[ci][3] = make_uint2(v23.z, v23.w);
      }
    }
    if (!CPA && SK && s == 0) { m[0] = m[1] = NEG; }
    const int V0 = CPA ? 0 : i0 % VD, V1 = CPA ? 1 : (i0 + 1) % VD;
    if constexpr (KR && !CPA) {
      if (s == 0) {
#pragma unroll
        for (int i = DD; i < NCH; ++i) LDK(kb[i], rowv[i >> 1], 16 * (i & 1));
      }
    }
    if constexpr (VR && !CPA) {
      if (s == 0) {
#pragma unroll
        for (int i = DD; i < NCH; ++i) LDV(vb[i], rowv[i >> 1], 16 * (i & 1));
      }
    }
    if (i0 + 1 == NCH - 1 && own_new) {
      if (g == 7) kb[S1][1] = kn8;
      if (t == 3) vb[V1][3] = vn8;
    }
    const bool active = pbase + 16 * i0 + 31 >= 0;
    const bool edge = pbase + 16 * i0 < 0;
    float sc[2][4];
    if constexpr (!NM) {
#pragma unroll
    for (int ci = 0; ci < 2; ++ci)
#pragma unroll
      for (int e = 0; e < 4; ++e) sc[ci][e] = NEG;
    }
    if (NM || active) {
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const int S = ci ? S1 : S0, i = i0 + ci;
        float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t wg = w4(kb[S][0], kk), wg8 = w4(kb[S][1], kk);
          if constexpr (H1)
            mma_f16(kk < 2 ? sa : sb2, cvlo(wg), cvlo(wg8), cvhi(wg), cvhi(wg8), qb[kk][0], qb[kk][1]);
          else
            mma_f16(kk < 2 ? sa : sb2, e4m3x2_to_h2(wg & 0xFFFF), e4m3x2_to_h2(wg8 & 0xFFFF), cvhi8(wg),
                    cvhi8(wg8), qb[kk][0], qb[kk][1]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          sc[ci][e] = TR ? sa[e] + sb2[e] : (sa[e] + sb2[e]) * sl2;
          if (!NM && (!TR || edge) && pbase + 16 * i + (e < 2 ? g : g + 8) < 0) sc[ci][e] = NEG;
        }
      }
    }
    if (NM && edge) {                              // the warp's window boundary (rare): mask keys before the window
#pragma unroll
      for (int ci = 0; ci < 2; ++ci)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (pbase + 16 * (i0 + ci) + (e < 2 ? g : g + 8) < 0) sc[ci][e] = NEG;
    }
    if (!CPA && !KR && i0 + DD < NCH) {
      LDK(kb[S0], rowv[(i0 + DD) >> 1], 16 * ((i0 + DD) & 1));
      LDK(kb[S1], rowv[(i0 + DD + 1) >> 1], 16 * ((i0 + DD + 1) & 1));
    }
    if (active) {
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        float mx = fmaxf(fmaxf(sc[0][jj], sc[0][jj + 2]), fmaxf(sc[1][jj], sc[1][jj + 2]));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 16));
        const float mn = fmaxf(m[jj], mx);
        if (!(SK && s == 0)) {
          const float al = ex2(m[jj] - mn);
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) { o[mt][jj] *= al; o[mt][jj + 2] *= al; }
          la[jj] *= al; la[jj + 2] *= al;
        }
        m[jj] = mn;
      }
#pragma unroll
      for (int ci = 0; ci < 2; ++ci) {
        const int S = ci ? V1 : V0;
        const uint32_t P0 = f2_to_h2(ex2(sc[ci][0] - m[0]), ex2(sc[ci][1] - m[1]));
        const uint32_t P1 = f2_to_h2(ex2(sc[ci][2] - m[0]), ex2(sc[ci][3] - m[1]));
        const uint32_t b0 = movtrans(P0), b1 = movtrans(P1);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int jx = 2 * mt;
          const uint32_t sel = (jx & 3) == 0 ? 0x5140u : 0x7362u;
          const uint32_t x0 = jx < 4 ? vb[S][0].x : vb[S][0].y, x1 = jx < 4 ? vb[S][1].x : vb[S][1].y;
          const uint32_t x8 = jx < 4 ? vb[S][2].x : vb[S][2].y, x9 = jx < 4 ? vb[S][3].x : vb[S][3].y;
          const uint32_t w01 = __byte_perm(x0, x1, sel), w89 = __byte_perm(x8, x9, sel);
          if constexpr (H1)
            mma_f16(o[mt], cvlo(w01), cvhi(w01), cvlo(w89), cvhi(w89), b0, b1);
          else
            mma_f16(o[mt], e4m3x2_to_h2(w01 & 0xFFFF), cvhi8(w01), e4m3x2_to_h2(w89 & 0xFFFF),
                    cvhi8(w89), b0, b1);
        }
        mma_f16(la, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, b0, b1);
      }
    }
    if (!CPA && !VR && !VRU && i0 + DD < NCH) {
      LDV(vb[S0], rowv[(i0 + DD) >> 1], 16 * ((i0 + DD) & 1));
      LDV(vb[S1], rowv[(i0 + DD + 1) >> 1], 16 * ((i0 + DD + 1) & 1));
    }
  }
  // ---- in-CTA fold
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float* d = sW + (warp * 8 + 2 * t + j) * SL + 8 * g;
    *reinterpret_cast<float4*>(d) = make_float4(o[0][j], o[0][j + 2], o[1][j], o[1][j + 2]);
    *reinterpret_cast<float4*>(d + 4) = make_float4(o[2][j], o[2][j + 2], o[3][j], o[3][j + 2]);
    if (g == 0) sML[warp * 8 + 2 * t + j] = make_float2(m[j], la[j]);
  }
  nbar_sync(2, NW * 32);
  // ---- fold. Base: warp qh (< 8) folds head qh over all NWK key groups. F2 (NW 16): warp w folds head w & 7 over
  // key groups 8 (w >> 3) .. + 7 and pushes that as its own partial (owners merge 2 CL partials).
  constexpr int KF = F2 ? NWK / 2 : NWK;
  const bool folder = F2 ? true : warp < QH;
  const int fh = F2 ? (warp & 7) : warp, k0 = F2 ? (warp >> 3) * KF : 0;
  float y0 = 0.f, y1 = 0.f, Mh = NEG, Lh = 0.f;
  if (folder) {
#pragma unroll
    for (int k = 0; k < KF; ++k) Mh = fmaxf(Mh, sML[(k0 + k) * 8 + fh].x);
#pragma unroll
    for (int k = 0; k < KF; ++k) {
      const float2 ml = sML[(k0 + k) * 8 + fh];
      const float fct = ex2(ml.x - Mh);
      const float2 v = *reinterpret_cast<const float2*>(sW + ((k0 + k) * 8 + fh) * SL + 2 * lane);
      Lh += ml.y * fct; y0 += v.x * fct; y1 += v.y * fct;
    }
  }
  cl_wait();
  const uint32_t mybar = smaddr(&sbar);
  if (folder) {
    const uint32_t ow = (uint32_t)(fh / HPO);
    const int slot = F2 ? (c * 2 + (warp >> 3)) : c;
    const uint32_t dst = mapa(smaddr(sR + ((fh % HPO) * NPART + slot) * SL), ow), rb = mapa(mybar, ow);
    st_async2(dst + 8 * lane, y0, y1, rb);
    if (lane == 0) st_async2(dst + 256, Mh, Lh, rb);
  }
  if (warp < QH && warp / HPO == c) {
    mbar_wait0(mybar);
    const float* r0 = sR + (warp % HPO) * NPART * SL;
    float M = NEG;
#pragma unroll
    for (int k = 0; k < NPART; ++k) M = fmaxf(M, r0[k * SL + 64]);
    float Ls = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
    for (int k = 0; k < NPART; ++k) {
      const float2 ml = *reinterpret_cast<const float2*>(r0 + k * SL + 64);
      const float2 v = *reinterpret_cast<const float2*>(r0 + k * SL + 2 * lane);
      const float fct = ex2(ml.x - M);
      Ls += ml.y * fct; a += v.x * fct; bb += v.y * fct;
    }
    const float inv = Ls > 0.f ? (FT ? __fdividef(vs, Ls) : vs / Ls) : 0.f;
    a *= inv; bb *= inv;
    float ss = a * a + bb * bb;
#pragma unroll
    for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float z0, z1;
    if constexpr (FT) {
      z0 = __fdividef(a * rr, 1.f + __expf(-bf_lo(gw[0])));
      z1 = __fdividef(bb * rr, 1.f + __expf(-bf_hi(gw[0])));
    } else {
      z0 = a * rr / (1.f + __expf(-bf_lo(gw[0])));
      z1 = bb * rr / (1.f + __expf(-bf_hi(gw[0])));
    }
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)b * Hq * 64 + (8 * h0 + warp) * 64 + 2 * lane) =
        __floats2bfloat162_rn(z0, z1);
  }
}
}  // namespace bs13

namespace bs13 {
// bs_front: arm 23 = bsy_kernel<CL, NW, NCH, D, MODE> (prep warp + fast finalize), scored layout only (Hkv 2, page 1)
template <int CL, int NW, int NCH, int D, int MODE>
struct PArm {
  static constexpr int NT = (NW + ((MODE & 8) ? 1 : 0)) * 32;
  static cudaLaunchConfig_t cfg_for(int nunits, cudaStream_t s, cudaLaunchAttribute* at) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nunits * CL);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cfg;
  }
  static void launch(const P& p, int nunits, cudaStream_t s) {
    cudaLaunchAttribute at[1];
    cudaLaunchConfig_t cfg = cfg_for(nunits, s, at);
    cudaLaunchKernelEx(&cfg, bsy_kernel<CL, NW, NCH, D, MODE>, p);
  }
  static std::vector<int64_t> attrs() {
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, (const void*)bsy_kernel<CL, NW, NCH, D, MODE>);
    int occ = -1, bpm = -1;
    cudaLaunchAttribute at[1];
    cudaLaunchConfig_t cfg = cfg_for(16, 0, at);
    cudaOccupancyMaxActiveClusters(&occ, (void*)bsy_kernel<CL, NW, NCH, D, MODE>, &cfg);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, bsy_kernel<CL, NW, NCH, D, MODE>, NT, 0);
    cudaGetLastError();
    return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, occ, bpm, 1, CL, NW};
  }
};
}  // namespace bs13

void bs_run(int64_t arm, torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out,
            torch::Tensor dbg, int64_t B, int64_t Hkv, int64_t pshift, double sl2) {
  bs13::P p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.pt = pt.data_ptr<int>(); p.seq_lens = seq.data_ptr<int>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr(); p.cache_loc = cloc.data_ptr<int64_t>();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>(); p.inv_freq = invf.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.pt_ld = (int)pt.stride(0); p.Hkv = (int)Hkv;
  p.pshift = (int)pshift; p.scale_log2 = (float)sl2;
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr<int64_t>() : nullptr;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  switch (arm) {
#define BS13_CASE(ID, HPC, CL, NW, NCH, D, MINB, SP) \
  case ID: bs13::Arm<HPC, CL, NW, NCH, D, MINB, SP>::launch(p, (int)(B * Hkv / HPC), s); break;
    BS13_ARMS(BS13_CASE)
#undef BS13_CASE
    case 23: bs13::PArm<2, 16, 4, 2, 33048>::launch(p, (int)(B * Hkv), s); break;
    default: TORCH_CHECK(false, "bad arm");
  }
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "bs launch failed: ", cudaGetErrorString(e));
}

std::vector<int64_t> bs_attrs(int64_t arm) {
  switch (arm) {
#define BS13_CASE(ID, HPC, CL, NW, NCH, D, MINB, SP) \
  case ID: return bs13::Arm<HPC, CL, NW, NCH, D, MINB, SP>::attrs();
    BS13_ARMS(BS13_CASE)
#undef BS13_CASE
    case 23: return bs13::PArm<2, 16, 4, 2, 33048>::attrs();
    default: return {};
  }
}

"""
BS_CPP = r"""
#include <vector>
void bs_run(int64_t arm, torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out,
            torch::Tensor dbg, int64_t B, int64_t Hkv, int64_t pshift, double sl2);
std::vector<int64_t> bs_attrs(int64_t arm);
"""
_BS_ARM = 3
_BS = None
_BS_OCC = None
_BS_DBG = None


def _bs_ext():
    global _BS, _BS_OCC
    if _BS is None:
        from torch.utils.cpp_extension import load_inline
        _BS = load_inline(
            name="okc_attn_rvstr2taknbs", cpp_sources=[BS_CPP], cuda_sources=[BS_SRC], functions=["bs_run", "bs_attrs"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False)
        _BS_OCC = {a[0]: int(_BS.bs_attrs(a[0])[3]) for a in BS_ARMS}
        _BS_OCC[23] = int(_BS.bs_attrs(23)[3])  # bs_front arm (scored layout only)
    return _BS


def _bs_fits(batch, hkv):
    """The kernel's clusters (one per request and KV head) must all be resident at once; the capacity is queried once
    per process and depends on the kernel's resources only."""
    _bs_ext()
    return batch * hkv <= _BS_OCC[_BS_ARM]


def _bs(data):
    global _BS_DBG
    cfg = data["config"]
    batch, qkv = cfg["batch"], data["qkv"]
    if _BS_DBG is None:
        _BS_DBG = torch.empty(0, dtype=torch.int64, device=qkv.device)
    out = torch.empty((batch, 1, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=qkv.device)
    arm = _BS_ARM
    if _x26_lay(cfg) and not _x26_ovr(cfg).get("nospec"):
        arm = _x26_ovr(cfg).get("bs_arm", 13)
        if arm not in _BS_OCC or batch * cfg["num_kv_heads"] > _BS_OCC[arm]:
            arm = _BS_ARM
    _BS.bs_run(arm, qkv, data["page_table"], data["seq_lens"], data["k_cache"], data["v_cache"], data["cache_loc"],
               data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device), out, _BS_DBG, batch,
               cfg["num_kv_heads"], cfg["page_size"].bit_length() - 1,
               cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e))
    return out


# ---- exp16 D3: batch-1 full-attention decode as one launch of 7 clusters of 16 CTAs (exp16_d1.cu, MERGE 3, ring 3)
D1F_SRC = f"#define D1F_FUSE {FUSE_D1F}\n" + r"""
// d1f: batch-1 full-attention decode (q_len 1, window 0, Hq 16, Hkv 2, D 64, page size a power of 2) in one launch.
// 132 CTAs x 8 warps as 66 clusters of 2 (b1_struct C2s1). CTA g owns keys [g S / 132, (g + 1) S / 132) of the S = seq + 1 positions,
// warp w a contiguous 1/8 of that, both KV heads per warp. Per warp: page-table entries in registers, a cp.async ring
// of 3 x 4 KB stages (16 keys: K 16 x 128 B | V 16 x 128 B, XOR-swizzled 16 B pieces), swap-AB f16 mma.sync (keys =
// m16, 8 q heads = n8), one online-softmax step per 16-key chunk per KV head. The last warp of the last CTA owns
// position seq (the new token): K = e4m3(RMS(k) / k_scale), V = e4m3(v / v_scale) (no RoPE on full layers) go to
// cache_loc and into its ring stage (that cache row is never read). 8-warp fold in smem; then st.async push of head ch
// to cluster rank ch % 2, whose warp ch / 2 LSE-merges the pair and writes the cluster's slot (every slot is written
// in every call before it is read). d1f_cmb, launched as this kernel's PDL dependent, waits for the whole grid with
// griddepcontrol.wait, then merges the 66 slots of each head and applies v_scale / L, RMSNorm x sigmoid(gate).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace d1f {
constexpr float NEG = -1e30f;
constexpr int SL = 68;            // floats per head slot: o[64] | m | l | pad 2 (272 B)
constexpr int NW = 8, KB = 96, STG = 4096, RING = 3;
constexpr int CL = 2, NCL = 66, G = CL * NCL;
constexpr int DYN = 120 * 1024;   // forces 1 CTA/SM (the ring needs 96 KB)

struct P {
  const __nv_bfloat16* qkv;   // [1, 2304]: q | k | v | gate
  const int* pt;
  const int* seq_lens;
  uint8_t* kc;                // [rows, 2, 64] e4m3
  uint8_t* vc;
  const int64_t* cache_loc;
  const float* k_scale;
  const float* v_scale;
  float* slot;                // [NCL][16][SL]
  unsigned long long* ctr;    // att_e2e: carry-over rendezvous word (D1F_FUSE; zero at rest)
  __nv_bfloat16* out;         // [1024]
  int pshift;
  float scale_log2;           // sm_scale * qk_scale_factor * log2(e)
};

__device__ __forceinline__ int ldnc_s32(const int* p) {
  int r; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint32_t ldnc_u32(const void* p) {
  uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint2 ldnc_u2(const void* p) {
  uint2 r; asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r;
}
__device__ __forceinline__ long long ldnc_s64(const int64_t* p) {
  long long r; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(r) : "l"(p)); return r;
}
__device__ __forceinline__ float ldnc_f32(const float* p) {
  float r; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint4 ldnc4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 lds4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts1(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void cpa16(uint32_t d, const void* s, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void waitg() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void stcg2(float* p, float a, float b) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};\n" ::"l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ float2 ldcg2(const float* p) {
  float2 r; asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n" : "=f"(r.x), "=f"(r.y) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ unsigned atom_inc_relaxed(unsigned* p, unsigned lim) {
  unsigned r; asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(lim) : "memory"); return r;
}
__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
// att_e2e: carry-over rendezvous word (u64, ZERO AT REST): low 32 bits = arrivals, high 32 bits = departures of the duty
// arrivals (the last KD of the NA). See the fa:: copies (ru_*, rv_*); here NT = 256 threads, named barrier 1.
__device__ __forceinline__ unsigned long long ru_atom(unsigned long long* a, unsigned long long v) {
  unsigned long long r;
  asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(r) : "l"(a), "l"(v) : "memory");
  return r;
}
__device__ __forceinline__ unsigned long long ru_atom_rlx(unsigned long long* a, unsigned long long v) {
  unsigned long long r;
  asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;\n" : "=l"(r) : "l"(a), "l"(v) : "memory");
  return r;
}
__device__ __forceinline__ unsigned long long ru_ld(const unsigned long long* a) {
  unsigned long long r;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(r) : "l"(a) : "memory");
  return r;
}
__device__ __forceinline__ void ru_st0(unsigned long long* a) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(a), "l"(0ull) : "memory");
}
__device__ __forceinline__ void bsync256() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ unsigned rv_arrive(unsigned long long* word, unsigned* sh) {
  fence_acq_rel();  // this thread's slot stores are visible before the CTA's arrival
  bsync256();
  if (threadIdx.x == 0) *sh = (unsigned)ru_atom(word, 1ull);
  bsync256();
  return *sh;
}
__device__ __forceinline__ void rv_wait(unsigned long long* word, unsigned NA, unsigned t, unsigned long long& od) {
  if (threadIdx.x == 0) {
    if (t != NA - 1) {
      unsigned spins = 0;
      while ((unsigned)ru_ld(word) != NA)
        if (++spins > (1u << 21)) break;  // hang guard
    }
    fence_acq_rel();
    od = ru_atom_rlx(word, 1ull << 32);
  }
  bsync256();
}
__device__ __forceinline__ void rv_finish(unsigned long long* word, unsigned K, unsigned long long od) {
  if (threadIdx.x == 0 && (unsigned)(od >> 32) == K - 1) ru_st0(word);
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r;
}
__device__ __forceinline__ float ex2(float x) {
  float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x16) {
  uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"((uint16_t)x16)); return r;
}

// carry: e4m3x2 -> f16x2 of a word's high 16 bits through the .H1 operand form (no shift instruction)
__device__ __forceinline__ uint32_t cvhi8(uint32_t w) {
  uint32_t r; asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}\n" : "=r"(r) : "r"(w)); return r;
}
__device__ __forceinline__ uint32_t f2_to_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t smaddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint32_t bar) {
  asm volatile(
      "{\n .reg .pred P;\nW_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0;\n"
      " @!P bra W_%=;\n}\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ float wsum(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o);
  return x;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  return f2_to_e4m3x2(a, b) | (f2_to_e4m3x2(c, d) << 16);
}

// x26: SP = page size 1: the page shift folds to 0.
template <bool SP>
__device__ __forceinline__ const P& specref(const P& q, P& tmp) {
  if constexpr (!SP) {
    return q;
  } else {
    tmp = q;
    tmp.pshift = 0;
    return tmp;
  }
}

// d1f_cmb: CTA c = q head c, 256 threads. Thread t loads float4 piece t % 16 of slots t / 16 + 16 u (u < 5) plus their
// (m, l); exact one-pass LSE merge over the 66 slots (r1_d1f: per-thread max, one rescaled pair step, one barrier), then v_scale / L, RMSNorm over the head's 64 dims, x sigmoid(gate), bf16.
// PDL dependent of d1f_kernel: griddepcontrol.wait returns once every d1f_kernel CTA has finished and its slot
// stores are visible.
template <class Wait>
__device__ __forceinline__ void cmb_body(const float* slot, const __nv_bfloat16* qkv, const float* v_scale,
                                         __nv_bfloat16* out, int c, Wait wait) {
  constexpr int NP = NCL, NSUB = 16, KPR = 16, U = (NP + KPR - 1) / KPR, NWW = 8;
  __shared__ __align__(16) float sA[NWW][64];
  __shared__ float sM[NWW], sL[NWW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int sub = tid % NSUB, k0 = tid / NSUB;
  const uint32_t gwd = ldnc_u32(qkv + 1280 + c * 64 + 2 * lane);
  const float vs = ldnc_f32(v_scale);
  wait();
  float4 dv[U]; float2 mv[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int k = k0 + KPR * u;
    if (k < NP) {
      const float* s = slot + ((size_t)k * 16 + c) * SL;
      asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(dv[u].x), "=f"(dv[u].y), "=f"(dv[u].z), "=f"(dv[u].w)
                   : "l"(s + 4 * sub) : "memory");
      mv[u] = ldcg2(s + 64);
    }
  }
  // r1_d1f one-pass merge: thread-local LSE over its slots, one rescaled pair step (lane ^ 16 holds the same dims),
  // one __syncthreads, warp 0 rescales the 8 warp partials to the CTA max.
  float M = NEG;
#pragma unroll
  for (int u = 0; u < U; ++u) if (k0 + KPR * u < NP) M = fmaxf(M, mv[u].x);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float L = 0.f;
#pragma unroll
  for (int u = 0; u < U; ++u)
    if (k0 + KPR * u < NP) {
      const float f = ex2(mv[u].x - M);
      acc.x += f * dv[u].x; acc.y += f * dv[u].y; acc.z += f * dv[u].z; acc.w += f * dv[u].w;
      L += f * mv[u].y;
    }
  {
    const float Mn = fmaxf(M, __shfl_xor_sync(~0u, M, 16));
    const float fs = ex2(M - Mn);
    acc.x *= fs; acc.y *= fs; acc.z *= fs; acc.w *= fs; L *= fs;
    acc.x += __shfl_xor_sync(~0u, acc.x, 16); acc.y += __shfl_xor_sync(~0u, acc.y, 16);
    acc.z += __shfl_xor_sync(~0u, acc.z, 16); acc.w += __shfl_xor_sync(~0u, acc.w, 16);
    L += __shfl_xor_sync(~0u, L, 16);
    M = Mn;
  }
  if (lane < NSUB) *reinterpret_cast<float4*>(&sA[warp][4 * lane]) = acc;
  if (lane == 0) { sM[warp] = M; sL[warp] = L; }
  __syncthreads();
  if (warp == 0) {
    float Mx = sM[0];
#pragma unroll
    for (int w = 1; w < NWW; ++w) Mx = fmaxf(Mx, sM[w]);
    float Lt = 0.f, y0 = 0.f, y1 = 0.f;
#pragma unroll
    for (int w = 0; w < NWW; ++w) {
      const float f = ex2(sM[w] - Mx);
      Lt += f * sL[w]; y0 += f * sA[w][2 * lane]; y1 += f * sA[w][2 * lane + 1];
    }
    const float inv = vs / Lt;
    y0 *= inv; y1 *= inv;
    const float rr = rsqrtf(wsum(y0 * y0 + y1 * y1) * (1.f / 64.f) + 1e-5f);
    const float z0 = y0 * rr / (1.f + __expf(-bf_lo(gwd)));
    const float z1 = y1 * rr / (1.f + __expf(-bf_hi(gwd)));
    *reinterpret_cast<__nv_bfloat162*>(out + c * 64 + 2 * lane) = __floats2bfloat162_rn(z0, z1);
  }
}

__global__ void __launch_bounds__(256, 1) d1f_cmb(const float* slot, const __nv_bfloat16* qkv, const float* v_scale,
                                                  __nv_bfloat16* out) {
  cmb_body(slot, qkv, v_scale, out, (int)blockIdx.x, [] { asm volatile("griddepcontrol.wait;\n" ::: "memory"); });
}

template <bool SP>
__global__ void __launch_bounds__(256, 1) d1f_kernel(const P p_) {
#if !D1F_FUSE
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // d1f_cmb launches now and waits
#endif
  P tmp_;
  const P& p = specref<SP>(p_, tmp_);
  extern __shared__ __align__(128) uint8_t dsm[];  // ring [warp][RING][STG]; after the loop: fold scratch
  __shared__ __align__(16) float sR[16 * SL];
  __shared__ __align__(16) uint32_t sQ[2][32][8];
  __shared__ __align__(8) uint64_t sbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;

  // ---- hop 1: every independent load in one burst
  const __nv_bfloat16* tok = p.qkv;
  const int seq = ldnc_s32(p.seq_lens);
  const float ks = ldnc_f32(p.k_scale), vs = ldnc_f32(p.v_scale);
  const bool own_new = cta == G - 1 && warp == NW - 1;
  uint4 qr0 = make_uint4(0, 0, 0, 0), qr1 = qr0;
  if (warp < 2) {                                     // warp h builds KV head h's q fragments: lane (g, t) = head 8h + g
    qr0 = ldnc4(tok + (8 * warp + g) * 64 + 16 * t);
    qr1 = ldnc4(tok + (8 * warp + g) * 64 + 16 * t + 8);
  }
  uint2 nkr = make_uint2(0, 0), nvr = nkr;
  long long cloc = 0;
  if (own_new) {                                      // lane l: dims 4 (l & 15) .. + 3 of KV head l >> 4
    nkr = ldnc_u2(tok + 1024 + 4 * lane);
    nvr = ldnc_u2(tok + 1152 + 4 * lane);
    cloc = ldnc_s64(p.cache_loc);
  }
  const int c = (int)cluster_rank();
  const int cl = cta / CL;

  // ---- this warp's keys
  const int St = seq + 1;
  const int c0 = (int)((long long)cta * St / G), c1 = (int)((long long)(cta + 1) * St / G);
  const int ncta = c1 - c0;
  const int wk0 = c0 + (warp * ncta) / NW, wk1 = c0 + ((warp + 1) * ncta) / NW;
  const int nk = wk1 - wk0;
  const int* ptb = p.pt;
  const int pmask = (1 << p.pshift) - 1;
  const uint32_t ring = smaddr(dsm) + warp * (RING * STG);

  int bs = 0;
  int nb = nk < KB ? nk : KB;
  int nc = (nb + 15) >> 4;
  int rows[3];
  auto load_rows = [&]() {
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int j = 32 * u + lane, pos = wk0 + bs + j;
      const int pc = min(max(pos, 0), max(seq - 1, 0));
      const int pv = ldnc_s32(ptb + (pc >> p.pshift));
      rows[u] = j >= nb ? -1 : (pos >= seq ? -2 : ((pv << p.pshift) | (pos & pmask)));
    }
  };
  // chunk issue: lane -> (row 2 s + lane / 16, piece lane % 16: K pieces 0..7, V pieces 8..15)
  auto issue = [&](int rsrc, int lbase, uint32_t st) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int row = 2 * s + (lane >> 4), q = lane & 15, qq = q & 7;
      const int r = __shfl_sync(~0u, rsrc, lbase + row);
      const bool isk = q < 8;
      const uint32_t d = st + (isk ? 0u : 2048u) + row * 128 + ((qq ^ (isk ? ((row & 1) << 2) : (row & 6))) << 4);
      const uint8_t* src = (isk ? p.kc : p.vc) + (size_t)(r < 0 ? 0 : r) * 128 + qq * 16;
      if (r != -2) cpa16(d, src, r < 0 ? 0 : 16);
    }
  };
  auto prologue = [&]() {
#pragma unroll
    for (int ci = 0; ci < RING - 1; ++ci) {
      if (ci < nc) issue(rows[ci >> 1], 16 * (ci & 1), ring + (ci % RING) * STG);
      cp_commit();
    }
  };

  load_rows();
  if (tid == 0) {                                     // owner mbarrier + relaxed cluster arrive, after the pt hop
    const uint32_t bar = smaddr(&sbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(16 * 264) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  prologue();

  // ---- q prep per CTA (warps 0 / 1), the new rows (one warp), under the KV round trip
  if (warp < 2) {
    float qf[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qf[2 * w] = bf_lo(w4(qr0, w)); qf[2 * w + 1] = bf_hi(w4(qr0, w));
      qf[8 + 2 * w] = bf_lo(w4(qr1, w)); qf[8 + 2 * w + 1] = bf_hi(w4(qr1, w));
    }
    float sq = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) sq += qf[d] * qf[d];
    sq += __shfl_xor_sync(~0u, sq, 1); sq += __shfl_xor_sync(~0u, sq, 2);
    const float rq = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      sQ[warp][lane][2 * w] = f2_to_h2(qf[4 * w] * rq, qf[4 * w + 1] * rq);
      sQ[warp][lane][2 * w + 1] = f2_to_h2(qf[4 * w + 2] * rq, qf[4 * w + 3] * rq);
    }
  }
  uint32_t kn8 = 0, vn8 = 0;
  if (own_new) {
    float kf[4] = {bf_lo(nkr.x), bf_hi(nkr.x), bf_lo(nkr.y), bf_hi(nkr.y)};
    float sk = kf[0] * kf[0] + kf[1] * kf[1] + kf[2] * kf[2] + kf[3] * kf[3];
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) sk += __shfl_xor_sync(~0u, sk, o);   // over the 16 lanes of this KV head
    const float rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f) / ks, iv = 1.f / vs;
    kn8 = e4m3x4(kf[0] * rk, kf[1] * rk, kf[2] * rk, kf[3] * rk);
    vn8 = e4m3x4(bf_lo(nvr.x) * iv, bf_hi(nvr.x) * iv, bf_lo(nvr.y) * iv, bf_hi(nvr.y) * iv);
    *reinterpret_cast<uint32_t*>(p.kc + (size_t)cloc * 128 + 4 * lane) = kn8;
    *reinterpret_cast<uint32_t*>(p.vc + (size_t)cloc * 128 + 4 * lane) = vn8;
  }
  __syncthreads();
  uint32_t qb[2][4][2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int w = 0; w < 4; ++w) { qb[h][w][0] = sQ[h][lane][2 * w]; qb[h][w][1] = sQ[h][lane][2 * w + 1]; }
  const float sl2 = p.scale_log2 * ks;

  // ---- main loop: per 16-key chunk, exact online softmax per KV head (log2 domain)
  float m[2][2], o[2][4][4], la[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    m[h][0] = m[h][1] = NEG;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      la[h][e] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) o[h][mt][e] = 0.f;
    }
  }
  while (nb > 0) {
#pragma unroll
    for (int ci = 0; ci < KB / 16; ++ci) {
      if (ci < nc) {                                  // warp-uniform
        const int cn = ci + RING - 1;
        if (cn < KB / 16 && cn < nc) issue(rows[(cn < KB / 16 ? cn : 0) >> 1], 16 * (cn & 1), ring + (cn % RING) * STG);
        cp_commit();
        waitg<RING - 1>();
        __syncwarp();
        const uint32_t stg = ring + (ci % RING) * STG;
        const int nv = nb - 16 * ci;                  // valid rows in this chunk (>= 1)
        if (own_new && bs + nb == nk && ci == ((nb - 1) >> 4)) {   // position seq: the new rows into the stage
          const int rr = (nb - 1) & 15, q = lane >> 2;
          sts1(stg + rr * 128 + ((q ^ ((rr & 1) << 2)) << 4) + 4 * (lane & 3), kn8);
          sts1(stg + 2048 + rr * 128 + ((q ^ (rr & 6)) << 4) + 4 * (lane & 3), vn8);
          __syncwarp();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t kq = (uint32_t)((4 * h + t) ^ ((g & 1) << 2)) << 4;
          const uint4 kb0 = lds4(stg + g * 128 + kq), kb1 = lds4(stg + (g + 8) * 128 + kq);
          uint2 vb[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int r = 2 * t + (e & 1) + 8 * (e >> 1);
            vb[e] = lds2(stg + 2048 + r * 128 + (((4 * h + (g >> 1)) ^ (r & 6)) << 4) + 8 * (g & 1));
          }
          float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint32_t wg = w4(kb0, kk), wg8 = w4(kb1, kk);
            mma_f16(sc, e4m3x2_to_h2(wg & 0xFFFF), e4m3x2_to_h2(wg8 & 0xFFFF), cvhi8(wg),
                    cvhi8(wg8), qb[h][kk][0], qb[h][kk][1]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            sc[e] *= sl2;
            if ((e < 2 ? g : g + 8) >= nv) sc[e] = NEG;
          }
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float mx = fmaxf(sc[j], sc[j + 2]);
            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 16));
            const float mn = fmaxf(m[h][j], mx);
            const float al = ex2(m[h][j] - mn);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) { o[h][mt][j] *= al; o[h][mt][j + 2] *= al; }
            la[h][j] *= al; la[h][j + 2] *= al;
            m[h][j] = mn;
          }
          const uint32_t P0 = f2_to_h2(ex2(sc[0] - m[h][0]), ex2(sc[1] - m[h][1]));
          const uint32_t P1 = f2_to_h2(ex2(sc[2] - m[h][0]), ex2(sc[3] - m[h][1]));
          const uint32_t b0 = movtrans(P0), b1 = movtrans(P1);
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const int jx = 2 * mt;
            const uint32_t sel = (jx & 3) == 0 ? 0x5140u : 0x7362u;
            const uint32_t x0 = jx < 4 ? vb[0].x : vb[0].y, x1 = jx < 4 ? vb[1].x : vb[1].y;
            const uint32_t x8 = jx < 4 ? vb[2].x : vb[2].y, x9 = jx < 4 ? vb[3].x : vb[3].y;
            const uint32_t w01 = __byte_perm(x0, x1, sel), w89 = __byte_perm(x8, x9, sel);
            mma_f16(o[h][mt], e4m3x2_to_h2(w01 & 0xFFFF), cvhi8(w01), e4m3x2_to_h2(w89 & 0xFFFF),
                    cvhi8(w89), b0, b1);
          }
          mma_f16(la[h], 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u, b0, b1);
        }
        __syncwarp();                                 // the stage is free for a later issue
      }
    }
    waitg<0>();
    bs += KB;
    nb = nk - bs < KB ? nk - bs : KB;
    if (nb <= 0) break;
    nc = (nb + 15) >> 4;
    load_rows();
    prologue();
  }

  // ---- in-CTA fold: lane (g, t) holds heads 2t + j, dims 8g .. 8g + 7; warp w folds q head w of each KV head
  __syncthreads();                                    // every ring is drained: reuse it
  float* sW = reinterpret_cast<float*>(dsm);
  float2* sML = reinterpret_cast<float2*>(dsm + NW * 2 * 8 * SL * 4);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float* d = sW + ((warp * 2 + h) * 8 + 2 * t + j) * SL + 8 * g;
      *reinterpret_cast<float4*>(d) = make_float4(o[h][0][j], o[h][0][j + 2], o[h][1][j], o[h][1][j + 2]);
      *reinterpret_cast<float4*>(d + 4) = make_float4(o[h][2][j], o[h][2][j + 2], o[h][3][j], o[h][3][j + 2]);
      if (g == 0) sML[(warp * 2 + h) * 8 + 2 * t + j] = make_float2(m[h][j], la[h][j]);
    }
  __syncthreads();
  float y0[2], y1[2], Mh[2], Lh[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float M = NEG;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) M = fmaxf(M, sML[(ww * 2 + h) * 8 + warp].x);
    float L = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) {
      const float2 ml = sML[(ww * 2 + h) * 8 + warp];
      const float f = ex2(ml.x - M);
      const float2 v = *reinterpret_cast<const float2*>(sW + ((ww * 2 + h) * 8 + warp) * SL + 2 * lane);
      L += ml.y * f; a += v.x * f; bb += v.y * f;
    }
    y0[h] = a; y1[h] = bb; Mh[h] = M; Lh[h] = L;
  }

  // ---- tail: push head ch = 8 h + warp to rank ch % CL; warp ch / CL of that rank merges the pair, writes the slot
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");   // every rank's mbarrier is initialised
  const uint32_t mybar = smaddr(&sbar);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int ch = 8 * h + warp;
    const uint32_t ow = (uint32_t)(ch % CL);
    const uint32_t dst = mapa(smaddr(sR + ((ch / CL) * CL + c) * SL), ow), rb = mapa(mybar, ow);
    st_async2(dst + 8 * lane, y0[h], y1[h], rb);
    if (lane == 0) st_async2(dst + 256, Mh[h], Lh[h], rb);
  }
  if (warp >= 16 / CL) return;
  const int cc = warp * CL + c;
  mbar_wait0(mybar);
  float M = NEG;
#pragma unroll
  for (int s = 0; s < CL; ++s) M = fmaxf(M, sR[(warp * CL + s) * SL + 64]);
  float L = 0.f, a = 0.f, bb = 0.f;
#pragma unroll
  for (int s = 0; s < CL; ++s) {
    const float2 ml = *reinterpret_cast<const float2*>(sR + (warp * CL + s) * SL + 64);
    const float2 v = *reinterpret_cast<const float2*>(sR + (warp * CL + s) * SL + 2 * lane);
    const float f = ex2(ml.x - M);
    L += ml.y * f; a += v.x * f; bb += v.y * f;
  }
  float* sl = p.slot + ((size_t)cl * 16 + cc) * SL;
  stcg2(sl + 2 * lane, a, bb);
  if (lane == 0) stcg2(sl + 64, M, L);
#if D1F_FUSE
  {  // one node: the last 16 of the 132 CTA arrivals merge one head each (the former d1f_cmb)
    constexpr unsigned NA = G, KD = 16;
    __shared__ unsigned sRv;
    unsigned long long* const word = p.ctr;
    const unsigned tk = rv_arrive(word, &sRv);
    if (tk >= NA - KD) {
      unsigned long long od = 0;
      cmb_body(p.slot, p.qkv, p.v_scale, p.out, (int)(tk - (NA - KD)), [&] { rv_wait(word, NA, tk, od); });
      rv_finish(word, KD, od);
    }
  }
#endif
}

static cudaLaunchConfig_t cfg_for(cudaStream_t s, cudaLaunchAttribute* la) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(d1f_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
    cudaFuncSetAttribute(d1f_kernel<false>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(d1f_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
    cudaFuncSetAttribute(d1f_kernel<true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = DYN;
  cfg.stream = s;
  cfg.attrs = la;
  cfg.numAttrs = 1;
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = CL; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  return cfg;
}
}  // namespace d1f

void d1f_run(torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor slot, torch::Tensor ctr,
             torch::Tensor out, int64_t pshift, double sl2, int64_t sp) {
  d1f::P p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.pt = pt.data_ptr<int>(); p.seq_lens = seq.data_ptr<int>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr(); p.cache_loc = cloc.data_ptr<int64_t>();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
  p.slot = slot.data_ptr<float>(); p.ctr = (unsigned long long*)ctr.data_ptr<int64_t>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.pshift = (int)pshift; p.scale_log2 = (float)sl2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  cudaLaunchConfig_t cfg = d1f::cfg_for(st, la);
  if (sp) cudaLaunchKernelEx(&cfg, d1f::d1f_kernel<true>, p);
  else cudaLaunchKernelEx(&cfg, d1f::d1f_kernel<false>, p);
#if !D1F_FUSE
  cudaLaunchConfig_t cc = {};
  cudaLaunchAttribute lc[1];
  cc.gridDim = dim3(16); cc.blockDim = dim3(256); cc.stream = st; cc.attrs = lc; cc.numAttrs = 1;
  lc[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  lc[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchKernelEx(&cc, d1f::d1f_cmb, (const float*)p.slot, p.qkv, p.v_scale, p.out);
#endif
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "d1f launch failed: ", cudaGetErrorString(e));
}

// 2-CTA clusters of d1f_kernel that fit on the GPU at once (shape-independent; queried once per process).
int64_t d1f_occ() {
  cudaLaunchAttribute la[1];
  cudaLaunchConfig_t cfg = d1f::cfg_for(0, la);
  int occ = 0;
  if (cudaOccupancyMaxActiveClusters(&occ, (void*)d1f::d1f_kernel<false>, &cfg) != cudaSuccess) occ = 0;
  cudaGetLastError();
  return occ;
}
"""
D1F_CPP = r"""
void d1f_run(torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor slot, torch::Tensor ctr,
             torch::Tensor out, int64_t pshift, double sl2, int64_t sp);
int64_t d1f_occ();
"""
_D1F = None
_D1F_OCC = 0


def _d1f_fits():
    """The 66 clusters of 2 run in one resident wave; the GPU's capacity is queried once per process (it depends on the
    kernel's resources only, never on the inputs)."""
    global _D1F, _D1F_OCC
    if _D1F is None:
        from torch.utils.cpp_extension import load_inline
        _D1F = load_inline(
            name="okc_attn_e2ed1", cpp_sources=[D1F_CPP], cuda_sources=[D1F_SRC], functions=["d1f_run", "d1f_occ"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False)
        _D1F_OCC = int(_D1F.d1f_occ())
    return _D1F_OCC >= 66


def _d1f_scratch(device):
    """Per-call workspace: slots [66][16][68] fp32, every one written in this call before d1f_cmb reads it (plus an
    unused tail for the kernel's ctr argument). Nothing in it survives into another call's result."""
    return torch.empty((66 * 16 * 68 + 512,), dtype=torch.float32, device=device)


def _d1f(data):
    """Batch-1 full-attention decode in one kernel (see D1F_SRC): the new K/V rows, attention over every cached key,
    the in-cluster pair merge (d1f_kernel) and the 66-slot merge + gated norm (d1f_cmb, its PDL dependent)."""
    cfg = data["config"]
    qkv = data["qkv"]
    scr = _d1f_scratch(qkv.device)
    out = torch.empty((1, 1, 1024), dtype=torch.bfloat16, device=qkv.device)
    _D1F.d1f_run(qkv, data["page_table"], data["seq_lens"], data["k_cache"], data["v_cache"], data["cache_loc"],
                 data["k_scale"], data["v_scale"], scr[:66 * 16 * 68], _ctr(qkv.device), out,
                 cfg["page_size"].bit_length() - 1,
                 cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e),
                 int(_x26_lay(cfg) and not _x26_ovr(cfg).get("nospec")))
    return out


# ---- exp24: batched sliding verify (exp24_vsl.cu): one cluster of C CTAs per (request, KV head), all L tokens x 8 q
# heads as one m64 wgmma tile, C = 3 when B * Hkv <= max active C3 clusters (39 on H200: v16), else C = 2 (<= 66: v32).
VSL_SRC = r"""#define X24_WIN 1
#define X24_PVDEFER 0
// exp24_vsl.cu: batched sliding-window verify (q_len 2..8, window 2048, Hq = 8 Hkv, D 64, page size a power of 2) as
// one launch of C-CTA clusters (round 40 pick 2 on exp18's S-W1 frame with its register tail).
//
// One cluster of C CTAs per (request b, KV head h); all L tokens x 8 q heads of the group are one m64 wgmma tile
// (row r = 8 j + head, as verify_ws). The union of the L windows [lo, seq + L), lo = max(0, seq - 2047), is N keys:
// a leading remainder of rr = N mod 64 keys (the "mini" tile, positions lo .. lo + rr - 1) and T = N / 64 full tiles
// (positions lo + rr + 64 k ..). Rank c owns full tiles [c T / C, (c + 1) T / C); the mini tile goes to the rank with
// the fewest tiles (first such). Within a CTA, warpgroup w owns tiles k = w (mod 4); the mini tile is an extra item
// on the warpgroup with the fewest tiles, issued together with its first tile.
//
// Front (exp18): mbarrier init + cluster arrive; seq, q rows, gates, scales, inv_freq, new K/V inputs; clamped
// page-table loads (staged in smem); q prep (RMS, RoPE at seq + j: one precise sincosf per frequency rotated by j,
// E4M3 into an SW64 QA tile); the new rows (RMS + RoPE + E4M3 / k_scale, E4M3 / v_scale) built by warp 15 of the rank
// holding positions seq .. seq + L - 1, stored into that tile's smem slots and to cache_loc (one writer per row).
// Gather: each warpgroup issues its own tiles with cp.async 16 B pieces into resident SW64 slots, 1 tile in flight
// (exp18 W1); invalid mini-tile keys are zero-filled (V must be finite under P = 0).
// Math (verify_ws's consumer): QK m64n64k32 e4m3 from smem (QA, K slot), per-token window masks, online softmax in the
// log2 domain with P = 2^8 p rounded to E4M3, V^T transposed per tile into the warpgroup's SW64 buffer, PV m64n72k32
// with V^T row 64 = ones (accumulator column 64 = l). A mini tile of rr <= 8 keys runs QK at n8 and one PV k-step.
// Tail (exp18 run 2): register fold of the 4 warpgroups, st.async push of non-owned token rows to the owner rank
// j C / 8, owner LSE merge, x v_scale / l, RMSNorm, x sigmoid(gate), bf16 store.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

#ifndef X24_WIN
#define X24_WIN 1      // tiles in flight per warpgroup (the mini tile rides along with the first)
#endif
#ifndef X24_PVDEFER
#define X24_PVDEFER 0  // 1: two V^T buffers per warpgroup, the PV wgmma's wait deferred into the next tile's QK wait
#endif
namespace x24 {
#define DEV __device__ __forceinline__
constexpr int PADB = 125 * 1024;
constexpr int SLOTB = 8192;  // K 4 KB [64 keys][64 B] SW64 | V 4 KB
constexpr int VTB = 4608;    // V^T [72 rows][64 B] SW64 per warpgroup (rows 64..71: ones, zeros)

struct P {
  const __nv_bfloat16* qkv;
  const int* pt;
  const int* seq_lens;
  uint8_t* kc;
  uint8_t* vc;
  const int64_t* cache_loc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  int pt_ld, L, Hkv, pshift;
  float scale_log2;
};

DEV int ldnc_s32(const int* p) { int r; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(r) : "l"(p)); return r; }
DEV long long ldnc_s64(const int64_t* p) {
  long long r; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(r) : "l"(p)); return r;
}
DEV float ldnc_f32(const float* p) { float r; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p)); return r; }
DEV uint4 ldnc4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory"); return v; }
DEV float4 ldsf4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
DEV float2 ldsf2(uint32_t a) {
  float2 v; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
}
DEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory"); }
DEV void sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void sts4f(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEV void sts2u(uint32_t a, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(a), "r"(x), "r"(y) : "memory");
}
DEV void cpa16(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
DEV void cpa16_zero(uint32_t d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(0) : "memory");
}
DEV void cpa16p(uint32_t d, const void* s, uint32_t sz, uint32_t on) {  // bl: predicated, zero-fill when sz == 0
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(d), "l"(s), "r"(sz), "r"(on) : "memory");
}
DEV void st_shared_f2(uint32_t a, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1,%2};\n" ::"r"(a), "f"(x), "f"(y) : "memory");
}
DEV uint2 lds64(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
DEV void waitg_rt(int n) {
  switch (n) {
    case 0: waitg<0>(); break;
    case 1: waitg<1>(); break;
    case 2: waitg<2>(); break;
    case 3: waitg<3>(); break;
    default: waitg<0>(); break;
  }
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
DEV uint32_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(r) : "f"(lo), "f"(hi)); return r;
}
// byte i = x_i
DEV uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  return f2_to_e4m3x2(x0, x1) | (f2_to_e4m3x2(x2, x3) << 16);
}
DEV float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEV float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
DEV uint32_t w4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
DEV uint32_t smaddr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
DEV void st_async4(uint32_t a, float x, float y, float z, float w, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(bar) : "memory");
}
DEV void st_async2(uint32_t a, float x, float y, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               ::"r"(a), "f"(x), "f"(y), "r"(bar) : "memory");
}
DEV void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void mbar_init(uint32_t bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(n) : "memory"); }
DEV void mbar_wait0(uint32_t bar) {
  asm volatile(
      "{\n .reg .pred P;\nW_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0;\n"
      " @!P bra W_%=;\n}\n" ::"r"(bar) : "memory");
}

// ---- wgmma (e4m3, K-major, SW64 descriptors: start >> 4 | LBO 1 | SBO 512 >> 4 | layout 2) ----
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
constexpr uint32_t HI64 = 0x80000020u;
DEV uint32_t dlo_sw64(uint32_t saddr) { return ((saddr & 0x3FFFFu) >> 4) | (1u << 16); }
DEV uint64_t desc_mk(uint32_t lo, uint32_t hi) {
  uint64_t r; asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi)); return r;
}
DEV uint32_t opaque(uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; }
#define X24_D32(d)                                                                                                  \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),      \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),        \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),       \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
DEV void wgmma_qk64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,"
               "%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
               : X24_D32(d) : "l"(da), "l"(db));
}
DEV void wgmma_qk8(float (&d)[4], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
}
DEV void wgmma_pv72(float (&o)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,"
               "%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
               "{%36,%37,%38,%39}, %40, 1, 1, 1;\n"
               : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]),
                 "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]),
                 "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]),
                 "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]),
                 "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}

// ---- V^T transpose (fp8_pv_proposal's, for a 64 B-row SW64 V tile of one head) ----
// Logical key order of P (from the QK accumulator layout): in k-step s, group q = k' / 4 holds physical keys
// rowkey(m, q) = base(q) + (m & 1) + 8 (m >> 1), base(q) = q < 4 ? 2 q : 2 q + 8.
DEV constexpr int rowkey(int m, int q) { return (q < 4 ? 2 * q : 2 * q + 8) + (m & 1) + 8 * (m >> 1); }
DEV constexpr int vt_off(int d, int k) { return d * 64 + ((((k >> 4) ^ ((d >> 1) & 3)) << 4) | (k & 15)); }
DEV constexpr int sw64_off(int key, int chunk) { return key * 64 + ((chunk ^ ((key >> 1) & 3)) << 4); }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
DEV void vt_pack(int wq, int lane, uint32_t& src, uint32_t& dst) {
  const int s = wq >> 1, g = lane >> 2, t = lane & 3, m = lane >> 3, r = lane & 7;
  const int key = 32 * s + rowkey(m, r), cb = 2 * (wq & 1), d = 16 * cb + 4 * t;
  const uint32_t a = (uint32_t)sw64_off(key, cb) | ((uint32_t)sw64_off(key, cb + 1) << 16);
  const uint32_t b = (uint32_t)vt_off(d, 32 * s + 4 * g) | ((uint32_t)vt_off(d + 2, 32 * s + 4 * g) << 16);
  src = opaque(a);
  dst = opaque(b);
}
DEV void vt_transpose(uint32_t sv, uint32_t vt, uint32_t src, uint32_t dst) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t R0, R1, R2, R3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)
                 : "r"(sv + (h ? src >> 16 : src & 0xffffu)));
    const uint32_t x0 = prmt(R0, R1, 0x5140), x1 = prmt(R0, R1, 0x7362);
    const uint32_t y0 = prmt(R2, R3, 0x5140), y1 = prmt(R2, R3, 0x7362);
    const uint32_t a0 = vt + (dst & 0xffffu) + 1024 * h, a2 = vt + (dst >> 16) + 1024 * h;
    asm volatile("st.shared.b32 [%0], %1;\n st.shared.b32 [%0+64], %2;\n st.shared.b32 [%3], %4;\n st.shared.b32 [%3+64], %5;"
                 :: "r"(a0), "r"(prmt(x0, y0, 0x5410)), "r"(prmt(x0, y0, 0x7632)),
                    "r"(a2), "r"(prmt(x1, y1, 0x5410)), "r"(prmt(x1, y1, 0x7632)) : "memory");
  }
}

// x31lt-style V^T transpose for a SW64 [64 keys][64 B] V slot: warp wq owns dims 16 wq .. 16 wq + 15, both k-steps
// (keys 0..31 at src, 32..63 at src + 2048): ldmatrix.x4.trans.b16 + 4 prmt + stmatrix.x4 per k-step (FA3 recipe).
DEV void vt_pack_lt(int wq, int lane, uint32_t& src, uint32_t& dst0, uint32_t& dst1, uint32_t& sel) {
  const int mi = lane >> 3, r = lane & 7, key = 8 * mi + r;
  const int G = mi >> 1, odd = (mi & 1) ^ (r >= 4 ? 1 : 0);
  const int d = 16 * wq + 2 * r + odd;
  src = opaque((uint32_t)sw64_off(key, wq));
  dst0 = opaque((uint32_t)vt_off(d, 16 * G));
  dst1 = opaque((uint32_t)vt_off(d, 16 * (2 + G)));
  sel = opaque((lane >> 2) < 4 ? 0x6420u : 0x7531u);
}
DEV void ldsm_t4(uint32_t (&R)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3]) : "r"(a));
}
DEV void stsm4(uint32_t a, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(x0), "r"(x1), "r"(x2),
               "r"(x3) : "memory");
}
DEV void vt_transpose_lt(uint32_t sv, uint32_t vt, uint32_t src, uint32_t dst0, uint32_t dst1, uint32_t selE) {
  const uint32_t selO = selE ^ 0x1111u;
  uint32_t A[4], B[4];
  ldsm_t4(A, sv + src);
  ldsm_t4(B, sv + src + 2048);
  stsm4(vt + dst0, prmt(A[0], A[1], selE), prmt(A[0], A[1], selO), prmt(A[2], A[3], selE), prmt(A[2], A[3], selO));
  stsm4(vt + dst1, prmt(B[0], B[1], selE), prmt(B[0], B[1], selO), prmt(B[2], B[3], selE), prmt(B[2], B[3], selO));
}

DEV void unpack8(const uint4& a, float (&f)[8]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) { f[2 * w] = bf_lo(w4(a, w)); f[2 * w + 1] = bf_hi(w4(a, w)); }
}
DEV void unpack16(const uint4& a, const uint4& b, float (&f)[16]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    f[2 * w] = bf_lo(w4(a, w)); f[2 * w + 1] = bf_hi(w4(a, w));
    f[8 + 2 * w] = bf_lo(w4(b, w)); f[8 + 2 * w + 1] = bf_hi(w4(b, w));
  }
}
DEV uint4 e4m3_16(const float (&f)[16], float s) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w[i] = f2_to_e4m3x2(f[4 * i] * s, f[4 * i + 1] * s) | (f2_to_e4m3x2(f[4 * i + 2] * s, f[4 * i + 3] * s) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}
DEV int jlo_of(int c, int C) { return (8 * c + C - 1) / C; }

template <int C>
struct Cfg {
  static constexpr int NSLOT = 32 / C + 1;
  static constexpr int QA_OFF = NSLOT * SLOTB;                   // 64 rows x 64 B e4m3, SW64
  static constexpr int NVT = X24_PVDEFER ? 2 : 1;               // V^T buffers per warpgroup
  static constexpr int VT_OFF = QA_OFF + 4096;                   // 4 x NVT x V^T
  static constexpr int RCV_OFF = VT_OFF + 4 * NVT * VTB;
  static constexpr int RCV_O = (C - 1) * 2 * 4 * 128 * 16;      // [k][e2][q][p] float4
  static constexpr int RCVB = RCV_O + (C - 1) * 2 * 128 * 8;     // + [k][e2][p] float2 (m, l)
  static constexpr int PT_OFF = RCV_OFF + RCVB;
  static constexpr int GATE_OFF = PT_OFF + NSLOT * 64 * 4;       // 64 rows x 128 B bf16 gate, 16 B chunks ^ (row & 7)
  static constexpr int NEED = GATE_OFF + 8192;
  static constexpr int DYN = (NEED > PADB ? NEED : PADB) + 1024;  // + runtime 1 KB alignment of the base
  static constexpr int NPT = (NSLOT * 64 + 511) / 512;
  static_assert((VT_OFF & 511) == 0 && (QA_OFF & 511) == 0, "SW64 tiles need 512 B alignment");
};

// x26: SP = the scored layout (q_len 8, Hkv 2, page 1): cluster ids, token tiling and page math fold.
template <bool SP>
__device__ __forceinline__ const P& specref(const P& q, P& tmp) {
  if constexpr (!SP) {
    return q;
  } else {
    tmp = q;
    tmp.pshift = 0; tmp.L = 8; tmp.Hkv = 2;
    return tmp;
  }
}


// b1_sliding: sincos without sincosf's Payne-Hanek path and stack frame (see T16_SRC's sincos_ns)
__device__ __forceinline__ void sincos_ns(float x, float* s, float* c) {
  const double xd = (double)x;
  const double kq = rint(xd * 0.63661977236758134308);
  const double r = fma(-kq, 6.123233995736766036e-17, fma(-kq, 1.5707963267948966192, xd));
  const float rf = (float)r;
  const float s0 = __sinf(rf), c0 = __cosf(rf);
  const int q = (int)(((long long)kq) & 3);
  *s = q == 0 ? s0 : q == 1 ? c0 : q == 2 ? -s0 : -c0;
  *c = q == 0 ? c0 : q == 1 ? -s0 : q == 2 ? -c0 : s0;
}

template <int C, bool SP = false>
__global__ void __launch_bounds__(640, 1) vsl_kernel(const P p_) {
  P tmp_;
  const P& p = specref<SP>(p_, tmp_);
  using K = Cfg<C>;
  constexpr int NSLOT = K::NSLOT, NPT = K::NPT;
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ __align__(16) float4 sMLX[4][128];
  __shared__ __align__(8) uint64_t sbar;
  __shared__ __align__(8) uint64_t sTB[K::NSLOT];  // r1: per-slot landed barriers (producer items)
  // SW64 tiles are read by wgmma through descriptors: the hardware swizzle uses absolute address bits, so the base is
  // aligned to 1 KB at run time (the static smem sits in front of the dynamic block).
  const uint32_t Sraw = smaddr(dsm), S0 = (Sraw + 1023u) & ~1023u;
  const uint32_t QA = S0 + K::QA_OFF, VT = S0 + K::VT_OFF, RCV = S0 + K::RCV_OFF, GATE = S0 + K::GATE_OFF;
  int* sPT = reinterpret_cast<int*>(dsm + (S0 - Sraw) + K::PT_OFF);
  (void)NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = (int)cluster_rank();
  const int cl = blockIdx.x / C;
  const int Hkv = p.Hkv, L = p.L, Hq = 8 * Hkv;
  const int b = cl / Hkv, hbase = cl % Hkv;
  const int QW = 2 * Hq * 64 + 2 * Hkv * 64;
  const int my_jlo = jlo_of(c, C), my_ntok = jlo_of(c + 1, C) - my_jlo;
  const int wg = warp >> 2, u = tid & 127, wi = warp & 3, g8 = lane >> 2, t4 = lane & 3;

  if (tid == 0) {
    const uint32_t bar = smaddr(&sbar);
    mbar_init(bar, 1);
#pragma unroll 1
    for (int i = 0; i < NSLOT; ++i) mbar_init(smaddr(&sTB[i]), 32);
    const int bytes = (C - 1) * my_ntok * 8 * 264;
    if (bytes > 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cl_arrive_relaxed();
  if (warp >= 16) {  // r1p4: producer warpgroup: warp 16 + w issues warpgroup w's chain items after its first ones
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int seq = ldnc_s32(p.seq_lens + b);
    const int lo = max(0, seq - 2047), N = seq + L - lo, T = N >> 6, rr = N & 63;
    const int t0 = c * T / C, nt = (c + 1) * T / C - t0;
    int c0 = 0, cmin = 1 << 30;
#pragma unroll
    for (int cc = 0; cc < C; ++cc) {
      const int cn = (cc + 1) * T / C - cc * T / C;
      if (cn < cmin) { cmin = cn; c0 = cc; }
    }
    const bool has_mini = rr > 0 && c == c0;
    int gmin = 0, cnt_min = 1 << 30;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int cn = (nt - w + 3) / 4;
      if (cn < cnt_min) { cnt_min = cn; gmin = w; }
    }
    asm volatile("bar.sync 0;\n" ::: "memory");  // the front's __syncthreads: sPT is complete
    const int piece = lane & 7, kk0 = lane >> 3;
    const uint8_t* src0 = (piece < 4 ? p.kc : p.vc) + hbase * 64 + (piece & 3) * 16;
    const uint32_t poff = (uint32_t)(piece >> 2) * 4096u;
    const int emax = (nt + 3) / 4;
    const int w = warp - 16;
#pragma unroll 1
    for (int e = 1; e <= emax; ++e) {
        const bool wm = has_mini && w == gmin;
        const int nchw = (nt - w + 3) / 4 + (wm ? 1 : 0);
        if (e < (wm ? 2 : 1)) continue;
        if (e >= nchw) break;
        const int s = wm ? w + 4 * (e - 1) : w + 4 * e;
        const uint32_t dst0 = S0 + s * SLOTB + poff;
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
          const int key = kk0 + 4 * i;
          const int row = sPT[s * 64 + key];
          cpa16p(dst0 + sw64_off(key, piece & 3), row >= 0 ? src0 + (size_t)row * Hkv * 64 : src0, row >= 0 ? 16u : 0u,
                 row != -2 ? 1u : 0u);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smaddr(&sTB[s])) : "memory");
      }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");

  // ---- hop 1
  const int seq = ldnc_s32(p.seq_lens + b);
  const int R = tid >> 3, q8 = tid & 7, jq = R >> 3;
  const bool gown = (jq * C / 8) == c && jq < L;  // this thread's gate chunk belongs to an owned (real) row
  uint4 qv = make_uint4(0, 0, 0, 0), gv = qv;
  if (jq < L) {
    const __nv_bfloat16* tk = p.qkv + (size_t)(b * L + jq) * QW;
    qv = ldnc4(tk + (hbase * 8 + (R & 7)) * 64 + 8 * q8);
    if (gown) gv = ldnc4(tk + Hq * 64 + 2 * Hkv * 64 + (hbase * 8 + (R & 7)) * 64 + 8 * q8);
  }
  const float ks = ldnc_f32(p.k_scale), vs = ldnc_f32(p.v_scale);
  const float invf = ldnc_f32(p.inv_freq + lane);
  const int ng = lane >> 2, nt4 = lane & 3;
  // nr8: warp w < L loads token w's new K / V pair (dims 2 lane, 2 lane + 1) and its cache row
  const bool nrw_w = warp < L;
  uint32_t nkp = 0, nvp = 0;
  long long cloc = 0;
  if (nrw_w) {
    const __nv_bfloat16* tn = p.qkv + (size_t)(b * L + warp) * QW;
    nkp = ldnc_s32(reinterpret_cast<const int*>(tn + Hq * 64 + hbase * 64 + 2 * lane));
    nvp = ldnc_s32(reinterpret_cast<const int*>(tn + Hq * 64 + Hkv * 64 + hbase * 64 + 2 * lane));
    cloc = ldnc_s64(p.cache_loc + (size_t)b * L + warp);
  }

  // ---- hop 2: this rank's tiles, page table (clamped, unconditional)
  const int lo = max(0, seq - 2047), N = seq + L - lo, T = N >> 6, rr = N & 63;
  const int t0 = c * T / C, nt = (c + 1) * T / C - t0;
  int c0 = 0, cmin = 1 << 30;
#pragma unroll
  for (int cc = 0; cc < C; ++cc) {
    const int cn = (cc + 1) * T / C - cc * T / C;
    if (cn < cmin) { cmin = cn; c0 = cc; }
  }
  const bool has_mini = rr > 0 && c == c0;
  const int nsl = nt + (has_mini ? 1 : 0);
  const int fbase = lo + rr + 64 * t0;
  const int* ptb = p.pt + (size_t)b * p.pt_ld;
  const int pmask = (1 << p.pshift) - 1;
  int gmin = 0, cnt_min = 1 << 30;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int cn = (nt - w + 3) / 4;
    if (cn < cnt_min) { cnt_min = cn; gmin = w; }
  }
  const bool wmini = has_mini && wg == gmin;
  const int nch = (nt - wg + 3) / 4 + (wmini ? 1 : 0);
  auto slot_of = [&](int e) -> int { return wmini ? (e == 0 ? nt : wg + 4 * (e - 1)) : wg + 4 * e; };
  int pv[NPT];
#pragma unroll
  for (int i = 0; i < NPT; ++i) {
    const int e = min(tid + 512 * i, max(nsl * 64 - 1, 0)), s = e >> 6, key = e & 63;
    const int pos = s < nt ? fbase + 64 * s + key : lo + key;
    pv[i] = ldnc_s32(ptb + (min(pos, seq - 1) >> p.pshift));
  }
  // F1B/KVS: this warpgroup's first chain items: page-table words loaded right behind the pv loads (thread u: keys
  // u / 4 + 32 i, 16 B piece u % 4 of both K and V), the cp.async issued after the q prep
  int ncom = 0;
  const int WIN = X24_WIN + (wmini ? 1 : 0);
  const bool kvsplit = !wmini && nch > 0;  // first item's K and V as separate groups
  int rws[2][2];
  {
    const int kk0 = u >> 2;
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        rws[e][i] = -3;
        if (e < nch && e < WIN) {
          const int s = slot_of(e), key = kk0 + 32 * i;
          const int pos = s < nt ? fbase + 64 * s + key : lo + key;
          const bool valid = s < nt || key < rr;
          rws[e][i] = !valid ? -3 : pos >= seq ? -2 : ((ldnc_s32(ptb + (pos >> p.pshift)) << p.pshift) | (pos & pmask));
        }
      }
  }

  float sn0, cs0;
  sincos_ns((float)seq * invf, &sn0, &cs0);
  {  // q prep: RMS, RoPE at seq + jq, E4M3 into QA (SW64)
    float f[8];
    unpack8(qv, f);
    float sq = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) sq += f[d] * f[d];
    sq += __shfl_xor_sync(~0u, sq, 1); sq += __shfl_xor_sync(~0u, sq, 2); sq += __shfl_xor_sync(~0u, sq, 4);
    const float rn = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int pp = 0; pp < 4; ++pp) {
      const int fi = 4 * q8 + pp;
      const float fq = __shfl_sync(~0u, invf, fi), cb = __shfl_sync(~0u, cs0, fi), sb = __shfl_sync(~0u, sn0, fi);
      float sd, cd;
      __sincosf((float)jq * fq, &sd, &cd);
      const float cc = cb * cd - sb * sd, ss = sb * cd + cb * sd;
      const float e = f[2 * pp] * rn, o = f[2 * pp + 1] * rn;
      f[2 * pp] = e * cc - o * ss; f[2 * pp + 1] = e * ss + o * cc;
    }
    const uint32_t a0 = f2_to_e4m3x2(f[0], f[1]) | (f2_to_e4m3x2(f[2], f[3]) << 16);
    const uint32_t a1 = f2_to_e4m3x2(f[4], f[5]) | (f2_to_e4m3x2(f[6], f[7]) << 16);
    sts2u(QA + R * 64 + ((((q8 >> 1) ^ ((R >> 1) & 3))) << 4) + (q8 & 1) * 8, a0, a1);
    if (gown) sts4(GATE + R * 128 + ((q8 ^ (R & 7)) << 4), gv);
  }
  {  // F1B/KVS: first chain items issued now
    const int pc = u & 3, kk0 = u >> 2;
#pragma unroll
    for (int e = 0; e < 2; ++e)
      if (e < nch && e < WIN) {
        const uint32_t dst0 = S0 + slot_of(e) * SLOTB;
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
          const uint8_t* src0 = (kv ? p.vc : p.kc) + hbase * 64 + pc * 16;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int key = kk0 + 32 * i, row = rws[e][i];
            const uint32_t d = dst0 + kv * 4096 + sw64_off(key, pc);
            cpa16p(d, row >= 0 ? src0 + (size_t)row * Hkv * 64 : src0, row >= 0 ? 16u : 0u, row != -2 ? 1u : 0u);
          }
          if (kv == 0 && kvsplit && e == 0) { cp_commit(); ++ncom; }
        }
        cp_commit();
        ++ncom;
      }
  }

  // new rows: positions seq .. seq + L - 1 are the last L keys of the union: the last full tile (rank C - 1) when
  // T >= 1, else the mini tile (rank c0)
  const int nr_rank = T > 0 ? C - 1 : c0;
  if (nrw_w && c == nr_rank) {  // nr8: token j = warp, RoPE pair lane (frequency lane: invf, cs0, sn0 are this lane's)
    const int j = warp;
    float k0 = bf_lo(nkp), k1 = bf_hi(nkp);
    float sq = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
    const float rn = rsqrtf(sq * (1.f / 64.f) + 1e-5f);
    float sd, cd;
    __sincosf((float)j * invf, &sd, &cd);
    const float cc = cs0 * cd - sn0 * sd, ss = sn0 * cd + cs0 * sd;
    const float e = k0 * rn, o = k1 * rn;
    const float iks = 1.f / ks, ivs = 1.f / vs;
    const uint32_t kn = f2_to_e4m3x2((e * cc - o * ss) * iks, (e * ss + o * cc) * iks);
    const uint32_t vn = f2_to_e4m3x2(bf_lo(nvp) * ivs, bf_hi(nvp) * ivs);
    const int s = T > 0 ? nt - 1 : nt, width = T > 0 ? 64 : rr;
    const int key = width - L + j;
    const uint32_t off = sw64_off(key, lane >> 3) + 2 * (lane & 7);
    asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(S0 + s * SLOTB + off), "h"((unsigned short)kn) : "memory");
    asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(S0 + s * SLOTB + 4096 + off), "h"((unsigned short)vn) : "memory");
    reinterpret_cast<unsigned short*>(p.kc + ((size_t)cloc * Hkv + hbase) * 64)[lane] = (unsigned short)kn;
    reinterpret_cast<unsigned short*>(p.vc + ((size_t)cloc * Hkv + hbase) * 64)[lane] = (unsigned short)vn;
  }

#pragma unroll
  for (int i = 0; i < NPT; ++i) {
    const int e = tid + 512 * i;
    if (e < nsl * 64) {
      const int s = e >> 6, key = e & 63;
      const int pos = s < nt ? fbase + 64 * s + key : lo + key;
      const bool valid = s < nt || key < rr;
      sPT[e] = !valid ? -3 : pos >= seq ? -2 : ((pv[i] << p.pshift) | (pos & pmask));
    }
  }
  {  // V^T rows 64..71 of this warpgroup's buffers: e4m3 ones (row 64), zeros
    const int row = 64 + (u >> 4), cw = u & 15;
#pragma unroll
    for (int vb = 0; vb < K::NVT; ++vb)
      sts32(VT + (wg * K::NVT + vb) * VTB + row * 64 + cw * 4, row == 64 ? 0x38383838u : 0u);
  }
  fence_async();
  __syncthreads();

  // ---- chains (layout computed in the front)
  auto issue = [&](int s) {
    const int piece = u & 7, kk0 = u >> 3;
    const uint8_t* src0 = (piece < 4 ? p.kc : p.vc) + hbase * 64 + (piece & 3) * 16;
    const uint32_t dst0 = S0 + s * SLOTB + (piece >> 2) * 4096;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = kk0 + 16 * i;
      const int row = sPT[s * 64 + key];
      const uint32_t d = dst0 + sw64_off(key, piece & 3);
      cpa16p(d, row >= 0 ? src0 + (size_t)row * Hkv * 64 : src0, row >= 0 ? 16u : 0u, row != -2 ? 1u : 0u);
    }
    cp_commit();
  };

  const int bar_id = 1 + wg;
  const int wq = wi, tok0 = 2 * wq;
  const float scale = p.scale_log2 * ks;
  const uint32_t myVt0 = VT + wg * K::NVT * VTB;
  const uint32_t dq_lo = opaque(dlo_sw64(QA));
  const uint32_t dv_lo0 = opaque(dlo_sw64(myVt0));
  uint32_t tsrc, tdst0, tdst1, tsel;
  vt_pack_lt(wq, lane, tsrc, tdst0, tdst1, tsel);

  float oacc[36];
#pragma unroll
  for (int e = 0; e < 36; ++e) oacc[e] = 0.f;
  float m_run[2] = {-INFINITY, -INFINITY};

  for (int e = 0; e < nch; ++e) {
    const int s = slot_of(e);
    if (e >= WIN) mbar_wait0(smaddr(&sTB[s]));  // r1: producer item
    else if (kvsplit && e == 0) waitg<1>();  // KVS: K of the first tile
    else if (min(nch, WIN) - e - 1 > 0) waitg<1>();  // mini + first full tile: the mini's group first
    else waitg<0>();
    fence_async();
    named_bar(bar_id, 128);  // the tile landed for the whole warpgroup; the previous PV is done in every warp
    const uint32_t sK = S0 + s * SLOTB;
    const int vb = X24_PVDEFER ? (e & 1) : 0;
    const uint32_t myVt = myVt0 + vb * VTB, dv_lo = dv_lo0 + vb * (VTB >> 4);
    const bool mini = s == nt;
    const int tbase = mini ? lo : fbase + 64 * s;
    const int width = mini ? rr : 64;
    const bool need_mask = mini || !(tbase + 63 <= seq && tbase >= seq + L - 2048);
    if (mini && rr <= 8) {
      // ---- narrow mini tile: QK n8, one PV k-step
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      wg_fence();
#pragma unroll
      for (int ks2 = 0; ks2 < 2; ++ks2)
        wgmma_qk8(sc, desc_mk(dq_lo + 2 * ks2, HI64), desc_mk(dlo_sw64(sK) + 2 * ks2, HI64));
      wg_commit();
      vt_transpose_lt(sK + 4096, myVt, tsrc, tdst0, tdst1, tsel);
      fence_async();
      wg_wait0();
      named_bar(bar_id, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = tok0 + h, qp = seq + j;
        const int first = qp - 2047 - tbase - 2 * t4;
        const int last = (j < L ? min(qp - tbase, width - 1) : -0x40000000) - 2 * t4;
#pragma unroll
        for (int ee = 0; ee < 2; ++ee)
          if (ee < first || ee > last) sc[2 * h + ee] = -INFINITY;
      }
      float alpha[2];
      bool moved = false;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = fmaxf(sc[2 * h], sc[2 * h + 1]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run[h], mx * scale);
        const float m_use = m_new == -INFINITY ? 0.f : m_new;
        moved |= m_new != m_run[h];
        alpha[h] = ex2(m_run[h] - m_use);
        m_run[h] = m_new;
        sc[2 * h] = ex2(fmaf(sc[2 * h], scale, 8.f - m_use));
        sc[2 * h + 1] = ex2(fmaf(sc[2 * h + 1], scale, 8.f - m_use));
      }
      if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
        for (int n = 0; n < 9; ++n) {
          oacc[4 * n] *= alpha[0]; oacc[4 * n + 1] *= alpha[0];
          oacc[4 * n + 2] *= alpha[1]; oacc[4 * n + 3] *= alpha[1];
        }
      }
      const uint32_t a0 = e4m3x4(sc[0], sc[1], 0.f, 0.f), a1 = e4m3x4(sc[2], sc[3], 0.f, 0.f);
      wg_fence();
      wgmma_pv72(oacc, a0, a1, 0u, 0u, desc_mk(dv_lo, HI64));
      wg_commit();
      if (!X24_PVDEFER) wg_wait0();
    } else {
      // ---- full tile
      float sc[32];
#pragma unroll
      for (int e2 = 0; e2 < 32; ++e2) sc[e2] = 0.f;
      wg_fence();
#pragma unroll
      for (int ks2 = 0; ks2 < 2; ++ks2)
        wgmma_qk64(sc, desc_mk(dq_lo + 2 * ks2, HI64), desc_mk(dlo_sw64(sK) + 2 * ks2, HI64));
      wg_commit();
      const bool kv0 = kvsplit && e == 0;
      if (!kv0) vt_transpose_lt(sK + 4096, myVt, tsrc, tdst0, tdst1, tsel);
      fence_async();
      wg_wait0();
      named_bar(bar_id, 128);
      if (kv0) {  // KVS: V of the first tile (the next item's group may still be pending)
        waitg<0>();
        named_bar(bar_id, 128);
        vt_transpose_lt(sK + 4096, myVt, tsrc, tdst0, tdst1, tsel);
        fence_async();
        named_bar(bar_id, 128);
      }
      if (need_mask) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int j = tok0 + h, qp = seq + j;
          const int first = qp - 2047 - tbase - 2 * t4;
          const int last = (j < L ? min(qp - tbase, width - 1) : -0x40000000) - 2 * t4;
#pragma unroll
          for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int ee = 0; ee < 2; ++ee) {
              const int kk = n * 8 + ee;
              if (kk < first || kk > last) sc[4 * n + 2 * h + ee] = -INFINITY;
            }
        }
      }
      float alpha[2];
      bool moved = false;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mx = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) mx = fmaxf(mx, fmaxf(sc[4 * n + 2 * h], sc[4 * n + 2 * h + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(m_run[h], mx * scale);
        const float m_use = m_new == -INFINITY ? 0.f : m_new;
        moved |= m_new != m_run[h];
        alpha[h] = ex2(m_run[h] - m_use);
        m_run[h] = m_new;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          sc[4 * n + 2 * h] = ex2(fmaf(sc[4 * n + 2 * h], scale, 8.f - m_use));
          sc[4 * n + 2 * h + 1] = ex2(fmaf(sc[4 * n + 2 * h + 1], scale, 8.f - m_use));
        }
      }
      if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
        for (int n = 0; n < 9; ++n) {
          oacc[4 * n] *= alpha[0]; oacc[4 * n + 1] *= alpha[0];
          oacc[4 * n + 2] *= alpha[1]; oacc[4 * n + 3] *= alpha[1];
        }
      }
      uint32_t a[2][4];
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2) {
        const float* q = sc + 16 * s2;
        a[s2][0] = e4m3x4(q[0], q[1], q[4], q[5]);
        a[s2][1] = e4m3x4(q[2], q[3], q[6], q[7]);
        a[s2][2] = e4m3x4(q[8], q[9], q[12], q[13]);
        a[s2][3] = e4m3x4(q[10], q[11], q[14], q[15]);
      }
      wg_fence();
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2)
        wgmma_pv72(oacc, a[s2][0], a[s2][1], a[s2][2], a[s2][3], desc_mk(dv_lo + 2 * s2, HI64));
      wg_commit();
      if (!X24_PVDEFER) wg_wait0();
    }
  }
  wg_wait0();
  named_bar(bar_id, 128);  // every warp of this warpgroup is past its last wgmma: its slots are free

  // ================= t1 tail: park the warpgroup partial, one CTA barrier, merge 4 -> 1 per (row, 8 dims)
  float2* sML = reinterpret_cast<float2*>(&sMLX[0][0]);  // [4 warpgroups][64 rows] (m, l)
  {
    float lr2[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) lr2[h] = __shfl_sync(0xffffffffu, oacc[32 + 2 * h], lane & ~3);  // column 64 (t4 == 0)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 16 * wi + g8 + 8 * h;
      const uint32_t rowb = S0 + (wg + 4 * (r >> 5)) * SLOTB + (r & 31) * 256;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int f = 2 * q + (t4 >> 1);  // 16 B chunk of columns 8 q + 2 t4 .. + 1
        st_shared_f2(rowb + ((f ^ ((r & 7) << 1)) << 4) + (t4 & 1) * 8, oacc[4 * q + 2 * h], oacc[4 * q + 2 * h + 1]);
      }
      if (t4 == 0) sML[wg * 64 + r] = make_float2(m_run[h], lr2[h]);
    }
  }
  named_bar(5, 512);  // r1: consumers only
  const int r = tid >> 3, qd = tid & 7, j = r >> 3, ow = j * C / 8;
  float y[8], M = -INFINITY, Ls = 0.f;
  {
    float2 ml[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) { ml[w] = sML[w * 64 + r]; M = fmaxf(M, ml[w].x); }
    const float Mu = M == -INFINITY ? 0.f : M;
#pragma unroll
    for (int d = 0; d < 8; ++d) y[d] = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float f = ex2(ml[w].x - Mu);
      Ls += ml[w].y * f;
      const uint32_t rowb = S0 + (w + 4 * (r >> 5)) * SLOTB + (r & 31) * 256;
      const int sw = (r & 7) << 1;
      const float4 a = ldsf4(rowb + ((qd ^ sw) << 4)), bq = ldsf4(rowb + (((qd + 8) ^ sw) << 4));
      y[0] += a.x * f; y[1] += a.y * f; y[2] += a.z * f; y[3] += a.w * f;
      y[4] += bq.x * f; y[5] += bq.y * f; y[6] += bq.z * f; y[7] += bq.w * f;
    }
  }
  cl_wait();
  const uint32_t RML = RCV + K::RCV_O;
  if (ow != c) {
    const int ssl = c < ow ? c : c - 1;
    const uint32_t rb = mapa(smaddr(&sbar), (uint32_t)ow);
    const uint32_t base = RCV + (ssl * 64 + r) * 256;
    st_async4(mapa(base + qd * 16, (uint32_t)ow), y[0], y[1], y[2], y[3], rb);
    st_async4(mapa(base + 128 + qd * 16, (uint32_t)ow), y[4], y[5], y[6], y[7], rb);
    if (qd == 0) st_async2(mapa(RML + (ssl * 64 + r) * 8, (uint32_t)ow), M, Ls, rb);
  } else if (j < L) {
    float gs8[8];  // sigmoid(gate) for dims 4 qd .. + 3 and 32 + 4 qd .. + 3, before the partner wait
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int ch = (4 * qd + 32 * hh) >> 3;
      const uint2 gw = lds64(GATE + r * 128 + ((ch ^ (r & 7)) << 4) + (qd & 1) * 8);
      gs8[4 * hh + 0] = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * bf_lo(gw.x)));
      gs8[4 * hh + 1] = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * bf_hi(gw.x)));
      gs8[4 * hh + 2] = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * bf_lo(gw.y)));
      gs8[4 * hh + 3] = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * bf_hi(gw.y)));
    }
    mbar_wait0(smaddr(&sbar));
    float2 mv[C - 1];
    float M2 = M;
#pragma unroll
    for (int k = 0; k < C - 1; ++k) { mv[k] = ldsf2(RML + (k * 64 + r) * 8); M2 = fmaxf(M2, mv[k].x); }
    const float Mu = M2 == -INFINITY ? 0.f : M2;
    const float f0 = ex2(M - Mu);
    Ls *= f0;
#pragma unroll
    for (int d = 0; d < 8; ++d) y[d] *= f0;
#pragma unroll
    for (int k = 0; k < C - 1; ++k) {
      const float f = ex2(mv[k].x - Mu);
      Ls += mv[k].y * f;
      const uint32_t base = RCV + (k * 64 + r) * 256;
      const float4 a = ldsf4(base + qd * 16), bq = ldsf4(base + 128 + qd * 16);
      y[0] += a.x * f; y[1] += a.y * f; y[2] += a.z * f; y[3] += a.w * f;
      y[4] += bq.x * f; y[5] += bq.y * f; y[6] += bq.z * f; y[7] += bq.w * f;
    }
    const float inv = Ls > 0.f ? vs / Ls : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) { y[d] *= inv; ss += y[d] * y[d]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1, 8); ss += __shfl_xor_sync(0xffffffffu, ss, 2, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4, 8);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat16* orow = p.out + (size_t)(b * L + j) * Hq * 64 + (hbase * 8 + (r & 7)) * 64 + 4 * qd;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const __nv_bfloat162 h0 = __floats2bfloat162_rn(y[4 * hh] * rn * gs8[4 * hh], y[4 * hh + 1] * rn * gs8[4 * hh + 1]);
      const __nv_bfloat162 h1 = __floats2bfloat162_rn(y[4 * hh + 2] * rn * gs8[4 * hh + 2], y[4 * hh + 3] * rn * gs8[4 * hh + 3]);
      uint2 v;
      v.x = *reinterpret_cast<const uint32_t*>(&h0);
      v.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(orow + 32 * hh) = v;
    }
  }
}

template <int C, bool SP = false>
static void set_attr() {
  static bool init = false;
  if (init) return;
  cudaFuncSetAttribute(vsl_kernel<C, SP>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<C>::DYN);
  init = true;
}

template <int C, bool SP = false>
static cudaLaunchConfig_t cfg_for(int nclusters, cudaStream_t s, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(nclusters * C);
  cfg.blockDim = dim3(640);
  cfg.dynamicSmemBytes = Cfg<C>::DYN;
  cfg.stream = s;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}

template <int C, bool SP = false>
static void launch(const P& p, int nclusters, cudaStream_t s) {
  set_attr<C, SP>();
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = cfg_for<C, SP>(nclusters, s, at);
  cudaLaunchKernelEx(&cfg, vsl_kernel<C, SP>, p);
}

template <int C, bool SP = false>
static std::vector<int64_t> attrs_t() {
  set_attr<C, SP>();
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, (const void*)vsl_kernel<C, SP>);
  int occ = -1;
  cudaLaunchAttribute at[1];
  cudaLaunchConfig_t cfg = cfg_for<C, SP>(16, 0, at);
  cudaOccupancyMaxActiveClusters(&occ, (void*)vsl_kernel<C, SP>, &cfg);
  cudaGetLastError();
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)Cfg<C>::DYN, occ, C};
}
#undef DEV
}  // namespace x24

void vsl_run(int64_t C, torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out, int64_t B,
             int64_t L, int64_t Hkv, int64_t pshift, double sl2, int64_t sp) {
  TORCH_CHECK(L >= 1 && L <= 8, "vsl: q_len 1..8");
  x24::P p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.pt = pt.data_ptr<int>(); p.seq_lens = seq.data_ptr<int>();
  p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr(); p.cache_loc = cloc.data_ptr<int64_t>();
  p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>(); p.inv_freq = invf.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.pt_ld = (int)pt.stride(0); p.L = (int)L; p.Hkv = (int)Hkv; p.pshift = (int)pshift; p.scale_log2 = (float)sl2;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int ncl = (int)(B * Hkv);
  if (C == 2 && sp) x24::launch<2, true>(p, ncl, s);
  else if (C == 3 && sp) x24::launch<3, true>(p, ncl, s);
  else if (C == 2) x24::launch<2>(p, ncl, s);
  else if (C == 3) x24::launch<3>(p, ncl, s);
  else TORCH_CHECK(false, "vsl: cluster size 2 or 3");
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "vsl launch failed: ", cudaGetErrorString(e));
}

std::vector<int64_t> vsl_attrs(int64_t C) {
  return C == 12 ? x24::attrs_t<2, true>() : C == 13 ? x24::attrs_t<3, true>()
       : C == 2 ? x24::attrs_t<2>() : x24::attrs_t<3>();
}
"""
VSL_CPP = r"""
#include <vector>
void vsl_run(int64_t C, torch::Tensor qkv, torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor cloc, torch::Tensor ks, torch::Tensor vs, torch::Tensor invf, torch::Tensor out, int64_t B,
             int64_t L, int64_t Hkv, int64_t pshift, double sl2, int64_t sp);
std::vector<int64_t> vsl_attrs(int64_t C);
"""
_VSL = None
_VSL_OCC = {}


def _vsl():
    global _VSL
    if _VSL is None:
        from torch.utils.cpp_extension import load_inline
        ext = load_inline(
            name="okc_attn_climbB_tpvsl", cpp_sources=[VSL_CPP], cuda_sources=[VSL_SRC], functions=["vsl_run", "vsl_attrs"],
            extra_cflags=["-O3", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False)
        for c in (2, 3, 12, 13):
            _VSL_OCC[c] = int(ext.vsl_attrs(c)[4])
        _VSL = ext
    return _VSL


def _vsl_cluster(batch, hkv):
    """Cluster size for batched sliding verify: every (request, KV head) cluster resident in one wave (the capacity is
    queried once per process and depends on the kernel's resources only), else 0 (v91's split path)."""
    _vsl()
    n = batch * hkv
    for c in (3, 2):
        if n <= _VSL_OCC[c]:
            return c
    return 0


# ====================================================================================================
# vjeux's flat full-case kernels (okc_attn_v298, https://github.com/vjeux/okc-2026, Apache-2.0), second module.
# Changes by us: the speculative-length (SPEC) builds are removed (no sequence length is guessed from the page-table
# width), names prefixed, entry points renamed. CARRY-OVER STATE (allowed by the rules, 2026-10-31): the module keeps one
# persistent fp32 workspace per device that is ZERO BETWEEN CALLS (the last CTA of a request zeroes what it used) and
# counters that reset themselves; a call killed mid-flight leaves it dirty. Nothing derived from inputs survives a call.
# ====================================================================================================
VJ_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = 2;   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: requests per call
constexpr int MAXSEG = 64;              // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;      // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  unsigned long long* reg;   // att_a6: per-SM registration words (256 x u64, zero at rest), null = off
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
// conformance sensitivity probe only : round the attention output, which SGLang keeps in
// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build
__device__ __forceinline__ float pr8(float x) {
  return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}

// the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence's
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}


// ---- per-warp phase profile of the main loops (diagnostic builds only: -DOKC_PROF=1) ----
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh (3 instructions; abs error ~2^-12,
// below the BF16 output's rounding) or exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}


__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}

// ---- thread-block clusters (sm_90: DSMEM; elsewhere emulated through global memory for testing) ----
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// float4 at byte offset `off` of peer `rank`'s partial buffer (`local` = this CTA's copy)
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  int pgc;            // page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
  int a6_slot, a6_rank, a6_mode;   // att_a6: SM slot, rank in the SM pair (0 = older), mode (0 off, 1 split)
  unsigned a6_old, a6_polls, a6_wid;
  // flat dynamic chunks : the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// Cluster mode, several clusters per request (Params::ncl > 1): add this CTA's reduced slice into the global
// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
// uses it, and keeping it out of the one-cluster epilogue keeps that code contiguous (cold instruction fetch).
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      // every cluster of the request arrives (empty ones with zero partials)
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}

// Cluster mode epilogue. Every CTA of the cluster has written its rescaled partial (PB: [L*16][64] o * 2^m,
// PL: [L*16] l * 2^m) into its own shared memory. CTA `rank` sums rows [rank*RPC, (rank+1)*RPC) over the
// cluster through DSMEM, then either finalizes them (one cluster per request) or accumulates them into the
// global workspace, where the last cluster to arrive for this slice finalizes.
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  // S.k and S.v are adjacent: PB [L*16*64] | PL [L*16, padded to 1024] | RB [RPC*64] | RL [RPC]
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;   // emulation: per-CTA scratch floats (PB, then PL at +L*16*64)
  cl_sync(p, 1);
  
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
       // dry pass: same code, no work
    
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {   // warp-uniform trip count
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
      } else
  {
  // compact: peers in groups of 4 (one loop body, warm after its first pass: this code runs once per launch)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  
  }
  
  cl_sync(p, 2);   // peers are done reading this CTA's partial

  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {   // warp-uniform trip count (shuffles below)
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
    
  }
}

// Gate rows of this CTA's cluster slice -> S.gst (cp.async, in the caller's commit group)
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined: this runs once per launch and is otherwise fetched cold.
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  // loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
  // rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}

// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
// common path of every tile
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
  // epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 2 clusters,
  // 3 cooperative; 0 = decided at run time (flat kernels)
  // MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!skip_init_) {   // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   // F2: one warpgroup per head takes each tile
        }
        
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = (L == 1);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
          
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      
      // tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      
      
      PROF_DUMP;
      
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      
      return true;
    }
  }
  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {   // past the range: masked out of S; V must be finite (P = 0 times V)
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
  auto ws_patch = [&](int i, int st) {   // the block's own new rows (positions >= seq) into tile i's stage
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {   // (speculative builds only) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {  // warm L2 with the gate rows for whichever CTA finishes last
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
            // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
      float sv, cv;
      // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products for
      // |k| < 2^19, angles up to ~3e6), then the hardware sin / cos on [-pi, pi]: ~5e-7 absolute, against
      // ~30 cold instructions (and a Payne-Hanek call above |x| ~ 1e5) for the accurate sincosf
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
    // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read (scout's census: ~90 instr / warp)
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (scout: quad order 0,2,1,3)
    if constexpr (WS) {   // in place over the raw row (same thread, same 16 bytes)
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);   // every lane of the warp (rows of both kinds share warps)
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
      } else {                          // exact for the power-of-two scales)
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();   // new keys written with st.shared, read by the QK wgmma
  }

  
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  // tiles with no window / causal / range edge skip the per-element mask
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (scout: chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (scout: unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {   // (scout: the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {   // (timing probe only, wrong results)
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;   // f16 staging, row = j*8 + g
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    // producer mode: in place in S.kvq, row j*16 + hk*8 + g
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {        // dims 32*ks + 16*hf + 4*tig .. +3
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
       // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier
    
    
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  // the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
     // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = !FLAT;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  // per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  

  // (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  // (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;   // S2: tiles 2jj and 2jj + 1; F2: claimed
    
      if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
        
       
      if (patched || i == 0) csync<WS, NT>();
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
    } else {
      cp_wait<STAGES - 2>();   // (timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }
      
    

    const int st = st_c;
    
    float s[32];
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
     
    wgmma_commit();
    if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;   // PV reads it asynchronously: double buffer
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;
    
      if (jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    
         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;   // row 16(2u+g2) + 2vw + vr0
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;   // row 16(2u+g2) + 2vw + 1 - vr0
        }
        }
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
     
      if (LSYNC || LSYNCN) {   // (/ N: fence + barrier just before the PV)
    } else wgsync(wgi);   // this head's V16 / V^T ready
                              // V16 ready
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (!FLAT) {
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));   // att_R5 pvxnf: previous PV's P live until here
    }
    
    
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      mbar_arrive(&S.empty[st]);
    }
    

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    // after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        
      }
    }
       // my turn for the exponentials
    
       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = PCHK;
      if constexpr (PK2) {
        auto pack2 = [&]() {   // both halves of P from the scores (32 independent chains)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the previous
            // tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
         
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (repeated once after a rare offset move; otherwise a single pass)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
              // state rescaled (half 0's PV wgmma finished first), this half repacked
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {   // (a PV wgmma may still accumulate into o)
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }   // (pack / check loop)
#undef EXQ
           // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          
          wgmma_commit();
        
      }
      
      
      float* od = &o[0][0][0];
      
           // att_R5 pvxnf: per-request path: the PV stays in flight across the loop edge (the next QK wait retires it)
          if constexpr (FLAT) {
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
        
          // (!PVSPLIT)
     
    PROF_TILE;
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
  }
  PROF_DUMP;
  pdl_launch_dependents();
  
  wgmma_wait<0>();
  
  
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
     // stream 1's state was merged into stream 0
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (outside cluster mode both halves add their own rescaled state to the workspace instead)
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
    // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
  if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
      // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) + 0..3)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        // even lane sends its t+1 pair, odd lane sends its t pair
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) -- selects,
        // one atomic, no branch
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!(mode1 || !mode1)) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;
        
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
    
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
     // consumers' shared memory is reused by the next segment
   __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
     // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else   if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. The page table's width is a shape: speculate seq = width - q_len and
    // issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {   // still part of its cluster: contributes an empty partial, finalizes its slice
        pdl_wait();     // (the gate rows are qkv)
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;   // (miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  // the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  
  
  // att_a6: SM-slot-aware share split (flat q_len 8). Thread 32 registers this CTA on its SM's word while warp 0
  // builds the prefix sums; the two CTAs of an SM learn each other's blockIdx and the lower one (the older slot, which
  // streams 15.8 GB/s against the younger slot's 13.3 while both run: att_probe stamps) takes the larger share of the
  // SM's key range. Guard: exactly two CTAs per SM (gridDim.x == 2 * %nsmid, one KV pair), else the posted partition.
  if constexpr (FLAT && (L == 8)) {
    if (threadIdx.x == 32) {
      unsigned sm_, nsm_, wid_;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));
      asm volatile("mov.u32 %0, %%nsmid;" : "=r"(nsm_));
      asm volatile("mov.u32 %0, %%warpid;" : "=r"(wid_));
      int mode = 0, rank = 0;
      unsigned old_a = 0, polls = 0;
      if (p.reg != nullptr && gridDim.y == 1 && gridDim.z == 1 && gridDim.x == 2u * nsm_ && nsm_ <= 256u && sm_ < nsm_) {
        unsigned long long* w = p.reg + sm_;
        const unsigned me = blockIdx.x + 1u;
        const unsigned long long old = atomicAdd(w, (1ull << 32) | (unsigned long long)me);
        old_a = (unsigned)(old >> 32);
        unsigned long long v = old + (1ull << 32) + me;
        if (old_a == 0u) {   // first arriver: the partner's registration lands within the dispatch skew
          for (;;) {
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(w) : "memory");
            if ((unsigned)(v >> 32) >= 2u) break;
            if (++polls > (1u << 20)) spin_fail();
          }
        }
        if (old_a <= 1u) {   // clean word: the partner's blockIdx from the id sum
          const unsigned partner = (unsigned)(v & 0xffffffffu) - me - 1u;
          rank = (blockIdx.x > partner) ? 1 : 0;
        } else {             // stale word (only after a killed call): arrival parity, self-corrects at the end
          rank = (int)(old_a & 1u);
        }
        mode = 1;
      }
      S.a6_slot = (int)sm_; S.a6_rank = rank; S.a6_mode = mode; S.a6_old = old_a; S.a6_polls = polls;
      S.a6_wid = wid_;
    }
  }
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;   // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {   // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  // (experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  if constexpr (FLAT && (L == 8)) {
    if (S.a6_mode == 1) {   // att_a6 (uniform): the SM pair's range, the older slot taking (1000 + d)/2000 of it
      const int h = G >> 1;
      const int64_t s0 = (int64_t)S.a6_slot * T / h, s1 = (int64_t)(S.a6_slot + 1) * T / h;
      constexpr int a6_delta = 50;
      const int64_t mid = s0 + (s1 - s0) * (1000 + a6_delta) / 2000;
      cs = (int)(S.a6_rank ? mid : s0);
      ce = (int)(S.a6_rank ? s1 : mid);
    }
  }
  
  int vc = c;
  
  
  if (!fpart) {   // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;   // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (FLAT && (L == 8)) { if (threadIdx.x == 0 && S.a6_mode != 0) *reinterpret_cast<volatile unsigned long long*>(p.reg + S.a6_slot) = 0ull; }
    if constexpr (L == 8) {
      if (p.coop) {   // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  
  
  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();   // (warp 0 wrote the list before the barrier above)
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      
    }
       // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (FLAT && (L == 8)) { if (threadIdx.x == 0 && S.a6_mode != 0) *reinterpret_cast<volatile unsigned long long*>(p.reg + S.a6_slot) = 0ull; }
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0;   // the coop ONE instance
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative)
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // att_e2e: vjeux's speculative-length builds (seq guessed from the page-table width) are NOT used: stays banned.
  if (q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;   // (one cluster CTA per SM)
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma, torch::Tensor reg) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.reg = (reg.numel() >= 256 && reg.scalar_type() == torch::kInt64) ? reinterpret_cast<unsigned long long*>(reg.data_ptr<int64_t>()) : nullptr;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  const bool pdl = ((tma >> 16) & 1);   // programmatic dependent launch (off by default)
  if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
  else launch<8>(p, grid, stream, (int)cs, pdl);
}
"""

VJ_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma, torch::Tensor reg);
"""

# ---- shapes the kernel supports (see VJ_supported) ----
VJHEAD_DIM = 64            # head_dim of the supported layout
VJQ_HEADS_PER_PAIR = 16    # query heads per KV-head pair (the kernel's unit of work)
VJSUPPORTED_Q_LENS = (1, 8)
VJMAX_BATCH = 512
VJMAX_REQUEST_PAIRS = 4096  # batch * (num_kv_heads // 2)

# ---- indexing ----
VJTILE_KEYS = 64            # keys per pipeline tile
VJINDEX_LIMIT = 1 << 31    # 32-bit indexing bound checked by _fits

# ---- scratch buffers ----
VJWORKSPACE_MIN_ROWS = 1 << 15  # VJ_workspace grows to at least this many rows

VJLOG2E = 1.4426950408889634  # log2(e), to full double precision

# ---- packed kernel-mode bitfield (the `tma` argument to run) ----
# bit 1: cooperative finalize; bit 16: PDL.
VJCOOP_BIT = 1   # bit 1: cooperative finalize
VJPDL_BIT = 16   # bit 16: programmatic dependent launch

# ---- per-(request, KV pair) launch grid: the per-request grids run slightly
# below the CTA target, leaving headroom for the finalize tail ----
VJPLAN_HEADROOM_NUM = 21
VJPLAN_HEADROOM_DEN = 22



VJ_MOD = None
VJ_INV_FREQ = {}
VJ_WS = {}
VJ_A6REG = {}   # att_a6: per-device SM registration words (256 x i64, zero at rest)
VJ_NUM_SMS = {}


def VJ_cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


# Per-shape launch overrides measured on the judge's H200:
# (batch, q_len, sliding, kv pairs) -> plan fields.
VJ_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}



def VJ_module():
    global VJ_MOD
    if VJ_MOD is None:
        from torch.utils.cpp_extension import load_inline

        VJ_MOD = load_inline(
            name="okc_attn_r5pvxnf_90a", cpp_sources=VJ_CPP_SRC, cuda_sources=VJ_CUDA_SRC, functions=["run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
            verbose=False)
    return VJ_MOD


def VJ_inv_freq(theta, device, n_pairs=VJHEAD_DIM // 2):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair."""

    def make():
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
        else:
            t = torch.zeros(n_pairs, device=device)
        return t.float().contiguous()

    return VJ_cached(VJ_INV_FREQ, (float(theta), str(device), n_pairs), make)


def VJ_a6reg(device):
    """att_a6: the per-SM registration words (carry-over, zero between calls: both CTAs of an SM zero theirs)."""
    key = str(device)
    t = VJ_A6REG.get(key)
    if t is None:
        t = torch.zeros(256, dtype=torch.int64, device=device)
        VJ_A6REG[key] = t
    return t


def VJ_workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = VJ_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * VJHEAD_DIM:
        n = max(n_rows, VJWORKSPACE_MIN_ROWS)
        ws = (torch.zeros(n * VJHEAD_DIM, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        VJ_WS[key] = ws
    return ws


def VJ_num_sms(device):
    return VJ_cached(VJ_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def VJ_splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def VJ_copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def VJ_headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return (target * VJPLAN_HEADROOM_NUM) // VJPLAN_HEADROOM_DEN


def VJ_plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = VJ_num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= VJMAX_BATCH:
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + VJTILE_KEYS - 1) // VJTILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM (clusters slower here).
        if L == 8:
            n = VJ_splits(tiles, VJ_headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=VJ_copies(n, 8))
        n = VJ_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=VJ_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        # Few requests, sliding: plain split-KV with one tile per CTA and a single workspace copy.
        n = VJ_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize
        # (every CTA normalizes a slice of the rows) beats clusters.
        n = VJ_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        # q_len 8, many requests: plain split-KV with about one CTA per SM, plus the cooperative finalize.
        n = VJ_splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # Many requests: clusters no longer fit one CTA per SM, so plain split-KV spreads evenly.
        n = VJ_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    # Sliding window: one cluster per (request, KV pair); keep the grid small enough that all
    # clusters are resident at once.
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16   # one CTA per SM: clusters of 8 fit 15 per 132 SMs, so stay below
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = VJ_splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=VJ_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=VJ_copies(ncl, 4))


def VJ_launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = VJ_plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = VJ_TUNED.get((B, L, bool(window), pairs))
    if tuned and not override:
        override = tuned
    if override:
        plan = dict(plan, **override)
        if "cs" in override and override["cs"] > 1:
            plan["flat"] = 0
            if "ncl" not in override:
                plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
            plan["n_splits"] = plan["cs"] * plan["ncl"]
            if "nc" not in override:
                plan["nc"] = VJ_copies(plan["ncl"], 4)
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else VJ_copies(plan["n_splits"], 4)
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # Cooperative finalize (all CTAs resident): only for the long single-request grids, whose last-CTA
    # finalize reads and zeroes tens of KB from one SM; the short sliding grids finalize faster in one CTA.
    if flat:   # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(L == 8 and
                                        n_splits * pairs <= 2 * VJ_num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * VJ_num_sms(device))))
    use_pdl = bool(pdl)
    # tma packs the kernel-mode bitfield: bit 1 = cooperative finalize, bit 16 = PDL.
    tma = int(plan.get("tma", 0)) | (coop << VJCOOP_BIT) | (int(use_pdl) << VJPDL_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = VJ_workspace(B * pairs * nc * L * VJQ_HEADS_PER_PAIR, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * VJLOG2E
    (_mod or VJ_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], VJ_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, tma, VJ_a6reg(device))
    return out


def VJ_supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == VJHEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in VJSUPPORTED_Q_LENS and cfg["batch"] <= VJMAX_BATCH and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= VJMAX_REQUEST_PAIRS)




def VJ_fits(data):
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < VJINDEX_LIMIT and data["page_table"].numel() < VJINDEX_LIMIT
            and out_elems < VJINDEX_LIMIT)


def _vj_ok(cfg, data):
    """Full-attention (no sliding window) cases served by vjeux's flat / split-KV kernels (see the header)."""
    if cfg["window"] or not VJ_supported(cfg) or not VJ_fits(data):
        return False
    if cfg["batch"] > 1:
        return bool(VJ_BATCH) and cfg["batch"] <= 64
    return VJ_B1 == 1 or (VJ_B1 == 2 and cfg["q_len"] == 8)  # 2: verify (v1f) only



def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    if d != 64 or hq != 8 * hkv or hkv % 2 or not 1 <= length <= 8 or batch > 64:
        return _torch_kernel(data)
    if length in (1, 8) and _vj_ok(cfg, data):
        return VJ_launch(data)
    if (batch == 1 and length == 1 and not cfg["window"] and not cfg["rope_theta"] and hq == 16 and hkv == 2
            and page in (1, 64) and data["qkv"].is_contiguous() and data["page_table"].stride(1) == 1 and _d1f_fits()):
        return _d1f(data)
    if (length == 1 and cfg["window"] == 2048 and cfg["rope_theta"] and hq == 16 and hkv == 2 and page in (1, 64)
            and data["qkv"].is_contiguous() and data["page_table"].stride(1) == 1 and _t16_fits(batch)):
        return _t16(data)
    if (length == 1 and cfg["window"] == 2048 and cfg["rope_theta"] and page & (page - 1) == 0
            and data["qkv"].is_contiguous() and data["page_table"].stride(1) == 1 and _bs_fits(batch, hkv)):
        return _bs(data)
    qkv = data["qkv"]
    device = qkv.device
    window = cfg["window"]
    if window == 2048 and length > 1 and page & (page - 1) == 0:
        cl = _v1s_cluster(batch, length, hkv)
        o = _x26_ovr(cfg)
        if cl and o.get("v1s_cl") and batch * length * hkv <= _V1S_OCC[o["v1s_cl"]]:
            cl = o["v1s_cl"]
        sp = int(_x26_lay(cfg) and length == 8 and cl == 6 and not o.get("nospec")
                 and batch * length * hkv <= _V1S_OCC[7])
        if cl:
            out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
            _V1S.v1s_run(cl, qkv, data["page_table"], data["seq_lens"], data["k_cache"], data["v_cache"],
                         data["cache_loc"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out,
                         batch, length, hkv, page.bit_length() - 1,
                         cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e), sp)
            return out
        if (cfg["rope_theta"] and qkv.is_contiguous() and data["page_table"].stride(1) == 1
                and _vsl_cluster(batch, hkv)):
            out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
            vc = _vsl_cluster(batch, hkv)
            if o.get("vsl_c") and batch * hkv <= _VSL_OCC[o["vsl_c"]]:
                vc = o["vsl_c"]
            sp = int(_x26_lay(cfg) and length == 8 and not o.get("nospec") and batch * hkv <= _VSL_OCC[10 + vc])
            _vsl().vsl_run(vc, qkv, data["page_table"], data["seq_lens"], data["k_cache"],
                           data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"],
                           _inv_freq(cfg["rope_theta"], device), out, batch, length, hkv, page.bit_length() - 1,
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e), sp)
            return out
    table = data["page_table"]
    nkeys = table.shape[1] * page
    if window:
        nkeys = min(nkeys, window + length - 1)
    pairs = hkv // 2
    splits = _splits(batch, pairs, length, nkeys)
    cluster = _cluster(batch, pairs, length, window)
    span = False
    if length > 1:
        if False:
            return _prep_fa3(data)
        # Warp-specialized verify: one CTA per SM, at least one whole CTA per request.
        ws = min(_x26_ovr(cfg).get("ws_n", SMS // pairs), batch * max(1, math.ceil(nkeys / TILE)))
        if ws >= batch:
            splits, cluster = ws, -1
            span = SPAN and not window and batch >= 2  # x17: span split on full layers
    # v82 ring depths and batch-1 split count (exp1: d1 full 264 splits + attend NST 2 −2.3 µs; d16/d32 full NST 3
    # −0.9..−1.3 µs; v32 full verify ring 8 −1.1..−1.5 µs); everything else as v81b.
    nst, wnst = 4, 12
    if length == 1 and not window:
        if batch == 1:
            nst, splits = 2, min(splits, 264)
        elif batch >= 16:
            nst = 3
    if length > 1 and not window and batch >= 24:
        wnst = 8
    fl = 0
    if span:  # two Q buffers: ring 12 no longer fits shared memory (12 -> 10); B + 1 more slots for the aux partials
        fl, wnst = 4, min(wnst, 10)
    o = _x26_ovr(cfg)
    if "nst" in o and length == 1:
        nst = o["nst"]
    if "n" in o and length == 1 and cluster == 0:
        splits = max(1, min(o["n"], batch * max(1, math.ceil(nkeys / TILE))))
    if "wnst" in o and length > 1:
        wnst = o["wnst"]
    if FUSE_ATT and length == 1 and not window and cluster == 0 and o.get("fz") and batch >= 2:
        fl |= o["fz"] << 4  # att_e2e: the one-node attend (no combine launch)
    lt = 1 if length == 1 else 8
    part_o, part_ml, q8 = _scratch(batch, length, hq, pairs, splits + (batch if span else 0), 16 * lt, device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    inv = _inv_freq(cfg["rope_theta"], device) if window else part_ml
    code = _split_lanes_span(batch, splits) if span else _split_lanes(batch, splits, cluster < 0)
    code = o.get("code", code)  # knobs: per-case combine code
    sid = _x26_spec_id(cfg, batch, length, splits, nst, wnst, code, span) if cluster <= 0 else 0
    _ext().run(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], table,
               data["seq_lens"], inv, out, q8, part_o, part_ml, batch, length, hq, hkv, page, window, splits,
               code, cluster, cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e),
               fl, nst, wnst, qkv, 0, sid, _ctr(device))
    return out


def _prep_fa3(data):
    """Full-attention verify at large batch: our fused prep (norms, RoPE, E4M3 queries, cache write), then
    FA3 and the gated norm, where FA3's tensor-core mainloop still beats our mma.sync kernel."""
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"]
    q8 = _scratch(batch, length, hq, 1, 1, 1, qkv.device)[2]
    _ext().prep(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
                data["seq_lens"], q8, q8, batch, length, hq, hkv, 0)
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q8.view(torch.float8_e4m3fn).view(tokens, hq, d), k_cache=data["k_cache"], v_cache=data["v_cache"],
        page_table=data["page_table"], cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv.view(tokens, -1)[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5,
                      has_norm=True)
    return o.view(batch, length, hq * d)


# Fallback for shapes the kernel doesn't cover: the plain PyTorch computation.
def _rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _torch_kernel(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _rope(q, pos, cfg["rope_theta"]), _rope(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16)
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = _rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)
