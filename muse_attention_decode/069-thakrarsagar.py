# okc: problem=muse_attention_decode
"""A1 candidate: SGLang's attention at a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (baseline.py), with the
five launches before FA3 fused into one Triton launch:

  FusedQKNorm, k.to(e4m3), v.to(e4m3), store_cache, q.to(e4m3)   ->   _qkv_store_kernel

The kernel is the pinned FusedQKNorm kernel with its kv_store path (sglang/kernels/ops/muse_spark_v12/
fused_qk_norm.py, _qk_rms_norm_fwd_kernel), adapted here rather than patched in place:
  * every cache row is live (skip index -1, as baseline's store_cache); serving's kv_store skips row 0;
  * the cache scales apply as baseline divides by them: bf16(x / bf16(scale)), IEEE division;
  * cache rows are addressed through the cache's own page/slot/head strides, within its bounds;
  * the BF16 k output and the early PDL trigger are dropped.
Rounding stays the stock chain: normalize in FP32, BF16 before and after the interleaved RoPE, BF16
before every FP8 cast; the query gain stays folded into FA3's softmax scale. FA3 and the gated output
norm are called exactly as baseline.py calls them, after the producer has stored all B*L new rows.

Split-KV probe on top of A1 (results/s01_fused_qkv_store.py): batch-1 full-context layers (window 0) with TP8
heads (16 query heads, 2 KV heads, head dim 64), page size 1 and q_len 1 or 8 replace FA3 and its combine with two
launches; every other shape, batches 16 and 32 included, runs A1 unchanged.
  * _split_kv_partial_kernel, one program per (request, split, KV head): the head's 8 query heads times the
    L block tokens share each gathered 128-key tile; FP8 q/K/V promote exactly to BF16 for tl.dot, logits and
    the online softmax state stay FP32, probabilities are BF16 for PV. It stores unnormalized (max, sum, out)
    per split; a split may be empty. Causal inside the block: token j sees keys up to cache_seqlens - L + j.
  * _split_kv_combine_kernel, one program per (token, query head): a max-shifted sum over splits, the value
    scale, one BF16 rounding of the attention output, which A1's rms_norm_gate then consumes as before.
Splits per (request, KV head) depend only on the batch: SPLIT_CTAS / (B * Hkv), a power of two up to 128;
tiles are 64 keys, or 128 when that cap leaves fewer programs than SPLIT_CTAS (batch 1).

Sliding-window probe on top of that (results/s02_b1_gather_split_kv.py):
  * Sliding layers (window W, every batch) at page size 1 with TP8 heads and q_len 1 or 8 take the same split-KV
    path instead of FA3's prepare, main and combine launches: splits partition the union of the block's windows,
    keys max(0, S + 1 - W) .. S + L - 1, in 64-key tiles, at most WINDOW_SPLITS per (request, KV head); token j
    attends keys S + j + 1 - W .. S + j, so the window edges are masked per token on every tile.
  * The combine also applies the gated output norm (rms_norm_gate's arithmetic: the BF16 attention output, an FP32
    per-head RMS norm, a sigmoid gate, a BF16 store), removing that launch on every split-KV shape.
  * Both split-KV launches are programmatic dependent launches (as A1's producer); each waits for its predecessor
    before reading anything it wrote. Every other shape runs s02 unchanged.

Producer fold on top of that (candidates/opus_sliding_window_split_kv.py): split-KV shapes skip A1's producer launch.
  * Every partial program computes its own queries from the projection output with the producer's arithmetic
    (FP32 RMS norm, BF16 before and after the interleaved RoPE, BF16, clamp, E4M3), so no FP8 query buffer is written.
  * The last split of each (request, KV head) owns the block's L new keys: it computes them as the producer does
    (values raw; scales divided as torch does), stores them at cache_loc, and attends them from registers before its
    own tile range. Every other tile covers cached keys only (positions below seq_len), which this launch never
    writes, so no program reads a row another one stores.

Composition (candidates/opus_compose_r02_r03.py plus the producer fold): full-context decode at batches 2-32 runs A1's
producer, then attn-r02's staged FP16 kernel (_split_kv_partial_staged_kernel, PDL) and the fused combine; every
other split-KV shape (sliding at every batch, full at batch 1) runs the folded partial kernel and the fused combine.

Fold dispatch (attn-r05 check 9f4a0c9837e342d8 on the file above): the fold gained on decode1-full, decode16-sliding and
verify1-full and lost on verify16-sliding, where every split program rebuilds 64 query rows. So it applies only at batch 1
or q_len 1. Sliding verify at batches 2-32 runs s03's path exactly: A1's producer, _split_kv_partial_unfolded_kernel (s03's
_split_kv_partial_kernel, text-identical but for its name) and the fused combine.

Batch-1 full context (decode1-full, verify1-full) on FP16 MMA operands with FA3's +8 probability offset (e12 plus this
only). E4M3 q/K/V values are exact in FP16; P = exp2(x - (max - 8)) <= 256 stays in FP16's normal range and its 2^8
cancels in the combine; l, acc and the combine stay FP32, the attention output BF16. The H200 rental (attn-r01) measured
decode1-full 10.3% faster with this edit on the same kernel family; at batch 1 the grid (256 programs) stays one wave.
Every other shape keeps BF16 operands and compiles as e12.

Sliding decode at batches 16 and above (2-4 key tiles per program) runs the folded kernel's key loop as e07's three-stage
tl.range, which fetches the next tile's page rows one iteration ahead (r07 plus this only). Rental attn-r10, s04 vs this
loop on matched inputs: decode32-sliding 1.06699 [1.04904, 1.08300], decode16-sliding 1.02822 [0.99647, 1.04576]; at
batch 1 (one tile per program) its 1.027 sat within the run's 1.9% self-comparison bias, so batch 1 keeps r07's loop.

fullverify f01 on s04 (results/s04_fold_dispatch.py): full-context layers at batches 2-32 (decode and 8-token verify,
TP8, page 1, slot rows of 2 x 64 contiguous E4M3) run A1's producer, one CUDA split-KV partial (okc_fv::partial, built
with load_inline) and s04's fused combine, replacing the staged Triton gather (decode) and FA3 (verify):
  * one CTA per (request, split) covers both KV heads, so every gathered K or V row is a whole 128-byte slot;
  * a cp.async ring of FULLCTX_STAGES 64-key tiles, with tile i + STAGES - 1 copied before tile i's math and page
    indices loaded two tiles ahead of their copies, so a CTA overlaps its own gathers with its math;
  * FP32 accumulation, logits and online softmax state, p = exp2(x - (m - 8)) as the staged kernel;
  * decode: FP16 mma.sync m16n8k16 on q, K and V widened exactly from E4M3 and P = f16(2^8 p), the staged kernel's
    operand formats; 4 warps each own 16 keys of every tile and merge in shared memory at the end;
  * verify: QK is an E4M3 WGMMA (m64n64k32) on the producer's FP8 queries and the stored keys, PV an FP16 WGMMA
    (m64n64k16) on V widened exactly from E4M3 and P = f16(2^8 p); one warpgroup per KV head owns its 64 query rows
    (8 heads x 8 tokens), causal inside the block;
  * partials keep the (m, l, U) scratch layout and the empty-split rule, so the combine and gate are unchanged.
Every other shape runs s04 exactly (stacked here on e15: e15 exactly).

fullverify f14 = f01 with four independent CTAs per SM (f01's splits target two per SM):
  * decode: f01's partial kernel at ring depth 3 (48 KB; rental fullverify-r01 probe: depth 3 matched depth 4) and
    twice f01's splits (batch 16: 32, batch 32: 16), so its 128-thread CTAs fill four per SM instead of two;
  * verify: one warpgroup CTA per (request, split, KV head) in place of f01's CTA of two warpgroups that every tile
    barrier kept in lockstep. It gathers only its head's 64-byte half of each K and V slot row into 64B-swizzled tiles
    (the QK WGMMA operand as stored; each copy asks L2 for the whole 128-byte slot, which the other head's CTA reads),
    stages its head's queries, and runs f01's warpgroup math unchanged. f01's splits, four 128-thread CTAs per SM;
  * partials, the combine and every other shape are f01's.

Batch-1 full context (decode1-full, verify1-full) runs the folded kernel's key loop as a B1_FULL_STAGES = 5 stage
tl.range (r07's loop was plain), so a program's next tiles' page rows and K / V copies overlap its current tile's math;
sliding decode at batch >= 16 keeps e07's three stages. Rental attn-r15 (e15 against the same kernel at depth 3 / 5 / 7,
matched inputs, 32 pairs): depth 5 decode1-full 1.141 [1.123, 1.158], verify1-full 1.060 [1.045, 1.076], beyond the e15
self floor; depth 5 was flat at decode16 / 32-sliding and depth 7 cost decode32-sliding 5%.

The fused combine loads its gate logits and value scale before its PDL wait: both are kernel_fn inputs that no kernel of
the call writes, so their DRAM latency overlaps the partial kernel instead of ending every split-KV call. Rental attn-r15:
decode1-sliding 1.056 [1.021, 1.071], verify1-sliding 1.037 [1.013, 1.053], decode16-sliding 1.027 [1.011, 1.042],
decode1-full 1.027 [1.012, 1.045] (0.3-0.5 us per call); outputs unchanged.

Sliding-window layers at decode32-sliding and verify16 / 32-sliding (FW_SHAPES) run okc_fw: f01's split-KV partial
kernels over each request's window (a window argument limits the tiles and masks keys before a row's window), with the
sequence length, page indices and leading tiles without new rows fetched before the PDL wait and A1's producer
triggering its dependent early; splits up to 32 at two CTAs per SM, f01's ring depths (FW_STAGES). Rental attn-r23
(c2 against s01, matched inputs, 32 pairs): verify32-sliding 1.143 [1.126, 1.160], verify16-sliding 1.069 [1.047,
1.085], decode32-sliding 1.034 [1.018, 1.050]; slower at decode16-sliding and verify1-sliding, which keep their paths.

Batch-1 sliding verify (verify1-sliding) peels the folded kernel's first tile (PEEL): its page rows and K / V are issued
ahead of the query computation and its math runs before the loop in the same order. Rental attn-r14 (on s04, whose
kernel compiles to this file's PTX there): verify1-sliding 1.052 [1.036, 1.077]; every other shape keeps its loop.

fullverify f18 on 1a942c5f: verify16 / verify32-full (f14's per-KV-head CTAs) run PV in E4M3, FA3's P format. Each
tile's V half is transposed by ldmatrix.x4.trans and PRMT into a 4 KB K-major 64B-swizzled E4M3 tile (no conversion
instructions; f14 widened it to F16 in 8 KB), P = E4M3(2^8 p) <= 256 is packed from the softmax registers into the A
fragment with the keys permuted alike on both operands (no shuffles), and PV is two m64n64k32 E4M3 WGMMAs. l sums the
unrounded p as FA3 does. Decode and every other definition are 1a942c5f's.

Round 2026-10-26 (rentals against 1a942c5f on one seed and shared floor, batch gpu-queue-7cec9e126680), composed on
e750c54e as each arm's measured code at the shapes where it measured faster: attn-r24, batch-1 sliding layers on
_split_kv_hoist_kernel, the folded program for one tile per split with every load issued as early as its inputs allow
(decode1-sliding 1.060 [1.044, 1.076], verify1-sliding 1.093 [1.077, 1.114]); attn-r13b w1, okc_fw's combine at one
warp per row (FW_COMBINE_WARPS; decode32 1.069 [1.053, 1.085], verify16 1.038 [1.018, 1.054], verify32-sliding 1.080
[1.061, 1.096]); attn-r25 s128, batch-1 verify on 1a942c5f's f14 CUDA partial at its 128-split rule (1.041 [1.025,
1.056]): f14's strings are kept as _FV14_CUDA / _FV14_CPP for that shape only, so verify1-full runs the measured f14
build while batches 2-32 run f18 (decode1-full keeps the depth-5 fold).

fullverify cum = f21 + the strict TP01 union (t4 at decode16 / 32-sliding, b1's okc_hf at decode1-sliding).

fullverify cum1b = cum1 with the ring drivers' next-page registers zero-initialized (root's F1).

fullverify cum2 = cum1b + sva (s12 KEPT): verify16 / 32-sliding on okc_fv's verify over the window, splits {16: 8, 32: 4}."""

import hashlib
from typing import TypedDict

import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate


class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64], 2304 under tp8: q (Hq*64), keys (Hkv*64),
                               # values (Hkv*64), the output gate's logits (Hq*64)
    positions: torch.Tensor    # int64 [B*L], each new token's position
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
FP8_E4M3_MAX = 448.0
# Challenge cache rows are all live; SGLang's serving kv_store reserves row 0 for graph padding.
SKIP_CACHE_ROW = -1
_ROPE = {}
ROPE_POSITIONS = 1 << 21
LOG2E = 1.4426950408889634
# Target partial programs per call; at most 128 splits per (request, KV head).
SPLIT_CTAS = 512
MAX_SPLITS = 128
# Sliding windows: 64-key tiles, at most 32 splits per (request, KV head) (a 2,048-key window is 32 tiles).
WINDOW_BLOCK_N = 64
WINDOW_SPLITS = 32
# Batch-1 full context: depth of the folded kernel's staged key loop (rental attn-r15: depth 5 beat 3 and 7).
B1_FULL_STAGES = 5
# Full-context layers at batches 2-32 (fullverify f14): q_lens on the CUDA partial, its ring depth per q_len, and
# CTAs per SM the split count targets (both instantiations fit four: 128 threads, decode 48 KB, verify 44 KB).
FULLCTX_Q_LENS = (1, 8)
FULLCTX_STAGES = {1: 3, 8: 4}
FULLCTX_CTAS_PER_SM = 4
SV_SHAPES = ((16, 8), (32, 8))  # sv: sliding verify on okc_fv's verify (f21's math) over the window, not okc_fw
SV_SPLITS = {16: 8, 32: 4}  # sv: splits per request at SV_SHAPES' batches
_FULLCTX = {}

_FV_CUDA = r"""
// Split-KV partials of full-context attention at batch 2-32: 16 query heads over 2 KV heads, head dim 64, page size
// 1, one 128-byte slot per token (2 KV heads x 64 E4M3). Decode: one CTA per (request, split) covers both KV heads;
// verify: one CTA per (request, split, KV head).
#include <cuda_runtime.h>
#include <cstdint>

namespace okc_fv {

constexpr int BN = 64;           // keys per tile
constexpr int ROW = 128;         // bytes per slot row (and per 128B-swizzle row)
constexpr int TILE = BN * ROW;   // one tensor's tile
constexpr int STAGE = 2 * TILE;  // K tile, then V tile

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
// Generic-proxy shared writes (cp.async, st.shared) become visible to WGMMA (async proxy) reads after this fence and a
// barrier.
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Bytes (b0, b1) and (b2, b3) of x, E4M3, to two f16x2 words (b0 -> lo.low, b1 -> lo.high, b2 -> hi.low, ...): exact.
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// One query row's online softmax over this thread's N logits of the tile (the row's other logits are held by lanes
// t4 ^ 1, t4 ^ 2): x becomes p = exp2(x - (m - 8)); returns the rescale factor of the row's previous state.
template <int N>
__device__ __forceinline__ float softmax_step(float (&x)[N], float& m, float& l) {
  float mx = x[0];
#pragma unroll
  for (int e = 1; e < N; ++e) mx = fmaxf(mx, x[e]);
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float m_new = fmaxf(m, mx);
  const float m_safe = m_new == -INFINITY ? 0.f : m_new;  // no key yet: no -inf - -inf
  const float alpha = ex2(m - m_safe);
  const float mo = m_safe - 8.f;
  float sum = 0.f;
#pragma unroll
  for (int e = 0; e < N; ++e) {
    x[e] = ex2(x[e] - mo);
    sum += x[e];
  }
  l = l * alpha + sum;
  m = m_new;
  return alpha;
}

// f20: f01b's online softmax for the verify tile, at a lag VLAG that keeps E4M3 P in range. A thread's two query rows
// over its N raw scores each (the rows' other scores are held by lanes t4 ^ 1, t4 ^ 2), in base-2 units: s becomes
// p = exp2(s * scale - (m - 8)). A row's running max m may lag its true max by up to VLAG: the warp raises its maxima,
// and the caller rescales O by aa, ab, only when some row's tile max exceeds m + VLAG. So p <= 2^(8 + VLAG) = 362
// (VLAG = 0.5) stays below 448, E4M3's largest finite value, and most tiles skip the rescale. Returns whether it raised.
// f21: no row sums here; column 64 of the PV accumulator is l (the E4M3 P summed by the tensor core, rescaled with O).
constexpr float VLAG = 0.5f;
template <int N>
__device__ __forceinline__ bool softmax2(float (&sa)[N], float (&sb)[N], float scale, float& ma, float& mb, float& aa,
                                         float& ab) {
  float xa = sa[0], xb = sb[0];
#pragma unroll
  for (int e = 1; e < N; ++e) {
    xa = fmaxf(xa, sa[e]);
    xb = fmaxf(xb, sb[e]);
  }
  xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1));
  xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1));
  xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2)) * scale;  // scale > 0: the max of the scaled scores
  xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2)) * scale;
  const bool raise = __any_sync(0xffffffffu, xa > ma + VLAG || xb > mb + VLAG);  // m = -inf: any live score raises
  aa = ab = 1.f;
  if (raise) {
    const float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
    aa = ex2(ma - (na == -INFINITY ? 0.f : na));  // no key yet: no -inf - -inf
    ab = ex2(mb - (nb == -INFINITY ? 0.f : nb));
    ma = na;
    mb = nb;
  }
  const float oa = (ma == -INFINITY ? 0.f : ma) - 8.f, ob = (mb == -INFINITY ? 0.f : mb) - 8.f;
#pragma unroll
  for (int e = 0; e < N; ++e) {
    sa[e] = ex2(fmaf(sa[e], scale, -oa));
    sb[e] = ex2(fmaf(sb[e], scale, -ob));
  }
  return raise;
}

#define OKC_D32 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " \
                "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define OKC_D36 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, " \
                "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}"
#define OKC_D36_IO(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), \
  "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),             \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),             \
  "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
#define OKC_D32_IO(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), \
  "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),             \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

// Shared-memory matrix descriptor: 128B swizzle, SBO 1024 bytes (8-row groups), LBO 16 bytes (unused by these layouts).
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// d[64 x 64] = Q_h[64 x 64] K_h^T: two E4M3 m64n64k32 WGMMAs from 128B-swizzled K-major tiles (descriptors of dims
// 0-31; + 2 descriptor units is + 32 bytes, dims 32-63). Fence, issue, commit and wait in one asm: no accumulator
// register is touched while a WGMMA is outstanding.
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t qd, uint64_t kd) {
  asm volatile(
      "{\n.reg .pred z, a;\nsetp.ne.b32 z, 0, 0;\nsetp.ne.b32 a, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " OKC_D32 ", %32, %33, z, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " OKC_D32 ", %34, %35, a, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D32_IO(d)
      : "l"(qd), "l"(kd), "l"(qd + 2), "l"(kd + 2)
      : "memory");
}
// d[64 x 64] += P[64 x 64 keys] V_h: four F16 m64n64k16 WGMMAs, P from registers (a[4 ks .. 4 ks + 3] for keys
// 16 ks .. + 15), V_h from a 128B-swizzled MN-major F16 tile (vd: keys 0-15; + 128 descriptor units = + 2048 bytes).
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[16], uint64_t vd) {
  asm volatile(
      "{\n.reg .pred a;\nsetp.ne.b32 a, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%32, %33, %34, %35}, %48, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%36, %37, %38, %39}, %49, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%40, %41, %42, %43}, %50, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%44, %45, %46, %47}, %51, a, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D32_IO(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(a[8]), "r"(a[9]),
        "r"(a[10]), "r"(a[11]), "r"(a[12]), "r"(a[13]), "r"(a[14]), "r"(a[15]), "l"(vd), "l"(vd + 128),
        "l"(vd + 256), "l"(vd + 384)
      : "memory");
}
// f18: four floats to E4M3 (cvt.rn.satfinite: round to nearest, saturating at 448), x0 in the low byte.
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint32_t d;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n"
      : "=r"(d)
      : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return d;
}
// f18: d += P V_h in E4M3, waited at once: two WGMMAs, P from registers (CuTe's ALayout_64x32: register 4 ks + r
// holds row 16 w + g + 8 (r & 1), slots 32 ks + 16 (r >> 1) + 4 t4 .. + 3) and V_h^T from the K-major 64B-swizzled VT
// tile (row = dim, byte = slot; + 2 descriptor units = + 32 bytes: slots 32-63). f21: m64n72k32, the VT tile's rows
// 64-71 (E4M3 1.0, then zeros) put l = sum of P in column 64.
__device__ __forceinline__ void wg_pv8(float (&d)[36], const uint32_t (&a)[8], uint64_t vd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " OKC_D36 ", {%36, %37, %38, %39}, %44, p, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 " OKC_D36 ", {%40, %41, %42, %43}, %45, p, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D36_IO(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "l"(vd), "l"(vd + 2)
      : "memory");
}

// The K/V gather ring shared by both kernels: tile i of the CTA's split lives in slot i % STAGES; chunk c (16 bytes)
// of row r at r * ROW + ((c ^ (r & 7)) << 4), the 128B-swizzle layout (conflict-free copies and ldmatrix, and a
// K-major WGMMA operand as stored). Thread role: rows 4 cq .. 4 cq + 3, chunk cc; COPY selects K (1), V (2) or both.
struct Ring {
  static constexpr int NP = 4;
  const int* ptb;
  const uint8_t* src_k;
  const uint8_t* src_v;
  long long num_pages, k_stride, v_stride;
  uint32_t base, dst[4];
  int n_keys, cq, copy;
  __device__ __forceinline__ void init(uint32_t sbase, const int* pt, long long pt_stride, int b, int nk,
                                       const uint8_t* kc, const uint8_t* vc, long long np, long long ks, long long vs,
                                       int t, int what) {
    cq = t >> 3;
    const int cc = t & 7;
    base = sbase;
    ptb = pt + static_cast<long long>(b) * pt_stride + 4 * cq;
    src_k = kc + cc * 16;
    src_v = vc + cc * 16;
    num_pages = np;
    k_stride = ks;
    v_stride = vs;
    n_keys = nk;
    copy = what;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 4 * cq + i;
      dst[i] = r * ROW + ((cc ^ (r & 7)) << 4);
    }
  }
  __device__ __forceinline__ void pages(int blk, int (&pg)[4]) const {
    const int n = blk * BN + 4 * cq;
#pragma unroll
    for (int i = 0; i < 4; ++i) pg[i] = n + i < n_keys ? ptb[blk * BN + i] : -1;  // no table entry past the length
  }
  __device__ __forceinline__ void issue(int slot, const int (&pg)[4]) const {
    const uint32_t kd = base + slot * STAGE, vd = kd + TILE;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool ok = pg[i] >= 0 && pg[i] < num_pages;  // never read outside the pool; a dead row reads as zeros
      const long long p = ok ? pg[i] : 0;
      if (copy & 1) cp_async16(kd + dst[i], src_k + p * k_stride, ok ? 16u : 0u);
      if (copy & 2) cp_async16(vd + dst[i], src_v + p * v_stride, ok ? 16u : 0u);
    }
  }
};

// Multistage driver: copies of tile it + STAGES - 1 are issued before tile it's math, page indices two tiles before
// their copies. body(slot, blk) runs once per tile with the tile landed and published to every thread (and to WGMMA).
template <int STAGES, class R, class Body>
__device__ __forceinline__ void run_ring(const R& ring, int first, int n_tiles, Body&& body) {
  int pro[STAGES - 1][R::NP], pga[R::NP] = {}, pgb[R::NP] = {};  // F1: defined before the unconditional shift
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < n_tiles) ring.pages(first + s, pro[s]);
  if (STAGES - 1 < n_tiles) ring.pages(first + STAGES - 1, pga);
  if (STAGES < n_tiles) ring.pages(first + STAGES, pgb);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < n_tiles) ring.issue(s, pro[s]);
    cp_commit();
  }
  int slot = 0;
#pragma unroll 1
  for (int it = 0; it < n_tiles; ++it) {
    cp_wait<STAGES - 2>();  // this thread's copies of tile it
    fence_async_smem();
    __syncthreads();  // everyone's; and every warp is done with tile it - 1, whose slot is refilled next
    const int nx = it + STAGES - 1;
    if (nx < n_tiles) ring.issue(slot == 0 ? STAGES - 1 : slot - 1, pga);
    cp_commit();
#pragma unroll
    for (int i = 0; i < R::NP; ++i) pga[i] = pgb[i];
    if (nx + 2 < n_tiles) ring.pages(first + nx + 2, pgb);
    body(slot, first + it);
    slot = slot == STAGES - 1 ? 0 : slot + 1;
  }
  cp_wait<0>();
}

__device__ __forceinline__ void split_range(int n_keys, int split, int splits, int& first, int& n_tiles) {
  const int n_blocks = (n_keys + BN - 1) / BN;
  first = static_cast<int>(static_cast<long long>(split) * n_blocks / splits);
  n_tiles = static_cast<int>(static_cast<long long>(split + 1) * n_blocks / splits) - first;  // may be 0
}

// PROBE replaces the math with a checksum of every tile byte (a pipeline-only diagnostic, not attention).
template <int NT, int BYTES = STAGE>
__device__ __forceinline__ void probe_tile(const uint8_t* smem, int slot, uint4& acc) {
  const uint4* sp = reinterpret_cast<const uint4*>(smem + slot * BYTES);
#pragma unroll
  for (int c = threadIdx.x; c < BYTES / 16; c += NT) {
    const uint4 v = sp[c];
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
}

// Decode (L = 1), 4 warps: warp w owns keys 16 w .. + 15 of every tile for both KV heads. Its m16n8k16 rows are query
// heads g (KV head 0) and 8 + g (KV head 1); each head's product keeps its own rows. Operands are FP16 (E4M3 exact),
// P = f16(2^8 p); the k index of QK permutes dims: 2 t4 + (0, 1, 8, 9) is dims 4 t4 + (0, 1, 2, 3) of a 16-dim chunk.
// The warps' states merge in the drained ring at the end.
template <int STAGES, bool PROBE>
__global__ void __launch_bounds__(128, 4)
decode_partial(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ m_out, float* __restrict__ l_out, float* __restrict__ u_out, float qk_scale,
               long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
               int scaled) {
  extern __shared__ __align__(1024) uint8_t smem[];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // the producer's queries and new cache rows
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int split = blockIdx.x % splits, b = blockIdx.x / splits;
  const int n_keys = seqlens[b];
  int first, n_tiles;
  split_range(n_keys, split, splits, first, n_tiles);
  if (scaled) qk_scale *= *kscale;
  const uint32_t sbase = smem_addr(smem);
  Ring ring;
  ring.init(sbase, pt, pt_stride, b, n_keys, kc, vc, num_pages, k_stride, v_stride, tid, 3);

  uint32_t qa[4][4];  // FP16 A fragments of k-step kk (dims 16 kk .. + 15)
  {
    const uint8_t* q0 = q + (static_cast<long long>(b) * 16 + g) * 64 + 4 * t4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      e4m3x4_to_f16x2(ld32(q0 + 16 * kk), qa[kk][0], qa[kk][2]);
      e4m3x4_to_f16x2(ld32(q0 + 8 * 64 + 16 * kk), qa[kk][1], qa[kk][3]);
    }
  }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[4][2][4] = {};  // [16-dim segment][even/odd dims][c]: dims 16 seg + 4 t4 + (0..3) of rows g, g + 8
  uint4 pacc = make_uint4(0u, 0u, 0u, 0u);
  const int sw = lane & 7, k0 = 16 * warp;
  // K: matrix mi = lane / 8 of x4 number xi holds keys k0 + 8 (mi / 2) + (lane & 7), dims chunk 4 h + 2 xi + (mi & 1).
  const uint32_t k_lane = (k0 + 8 * (lane >> 4) + sw) * ROW;
  const int k_cb = (lane >> 3) & 1;
  // V (transposed): matrix mi holds keys k0 + 8 (mi & 1) + (lane & 7), dims chunk 4 h + 2 sp + (mi / 2).
  const uint32_t v_lane = (k0 + 8 * ((lane >> 3) & 1) + sw) * ROW;
  const int v_cb = lane >> 4;

  run_ring<STAGES>(ring, first, n_tiles, [&](int slot, int blk) {
    if constexpr (PROBE) {
      probe_tile<128>(smem, slot, pacc);
      return;
    }
    const uint32_t kb = sbase + slot * STAGE, vb = kb + TILE;
    float s[2][2][4] = {};  // [KV head][n8 tile: keys k0 + 8 nt ..][c]
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int xi = 0; xi < 2; ++xi) {
        uint32_t r[4];
        ldsm4(kb + k_lane + (((4 * h + 2 * xi + k_cb) ^ sw) << 4), r);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {  // n8 tile mi / 2, k-step 2 xi + (mi & 1)
          uint32_t b0, b1;
          e4m3x4_to_f16x2(r[mi], b0, b1);
          mma_f16(s[h][mi >> 1], qa[2 * xi + (mi & 1)], b0, b1);
        }
      }
    // Row g of KV head 0's product and row g + 8 of KV head 1's: keys k0 + 2 t4 + (0, 1, 8, 9).
    float xa[4] = {s[0][0][0], s[0][0][1], s[0][1][0], s[0][1][1]};
    float xb[4] = {s[1][0][2], s[1][0][3], s[1][1][2], s[1][1][3]};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      xa[e] *= qk_scale;
      xb[e] *= qk_scale;
    }
    if (blk * BN + BN > n_keys) {  // the tail tile: keys past the length
      const int n = blk * BN + k0 + 2 * t4;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (n + (e & 1) + 8 * (e >> 1) >= n_keys) xa[e] = xb[e] = -INFINITY;
    }
    const float a0 = softmax_step(xa, m0, l0), a1 = softmax_step(xb, m1, l1);
#pragma unroll
    for (int sg = 0; sg < 4; ++sg)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        o[sg][p][0] *= a0;
        o[sg][p][1] *= a0;
        o[sg][p][2] *= a1;
        o[sg][p][3] *= a1;
      }
    // P as the m16n8k16 A operand: KV head 0's rows g only, then KV head 1's rows g + 8 only.
    const uint32_t pa[2][4] = {{f16x2(xa[0], xa[1]), 0u, f16x2(xa[2], xa[3]), 0u},
                               {0u, f16x2(xb[0], xb[1]), 0u, f16x2(xb[2], xb[3])}};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int sp = 0; sp < 2; ++sp) {
        uint32_t r[4];
        ldsm4t(vb + v_lane + (((4 * h + 2 * sp + v_cb) ^ sw) << 4), r);
        // Transposed b16 pairs give a thread keys 2 t4, 2 t4 + 1 of dims 2 g, 2 g + 1; PRMT 3120 groups them per dim.
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t e0, d0, e1, d1;  // even / odd dims of segment 2 sp + hf; keys 0-7 (b0), 8-15 (b1)
          e4m3x4_to_f16x2(prmt(r[2 * hf], 0u, 0x3120u), e0, d0);
          e4m3x4_to_f16x2(prmt(r[2 * hf + 1], 0u, 0x3120u), e1, d1);
          mma_f16(o[2 * sp + hf][0], pa[h], e0, e1);
          mma_f16(o[2 * sp + hf][1], pa[h], d0, d1);
        }
      }
  });

  if constexpr (PROBE) {
    u_out[static_cast<long long>(blockIdx.x) * 128 + tid] = __int_as_float(static_cast<int>(pacc.x ^ pacc.y ^ pacc.z ^ pacc.w));
    return;
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr int WS = 16 * 64 + 32;  // floats per warp in the merge: U rows, then m, then l
  float* red = reinterpret_cast<float*>(smem);
  __syncthreads();  // every warp is done with the ring
  float* ow = red + warp * WS;
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    *reinterpret_cast<float4*>(ow + g * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][0], o[sg][1][0], o[sg][0][1], o[sg][1][1]);
    *reinterpret_cast<float4*>(ow + (g + 8) * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][2], o[sg][1][2], o[sg][0][3], o[sg][1][3]);
  }
  if (t4 == 0) {
    ow[1024 + g] = m0;
    ow[1024 + 8 + g] = m1;
    ow[1040 + g] = l0;
    ow[1040 + 8 + g] = l1;
  }
  __syncthreads();
  const int row = tid >> 3, d0 = (tid & 7) * 8;  // query head row (scratch row b * 16 + row), dims d0 .. d0 + 7
  float mw[4], mx = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    mw[w] = red[w * WS + 1024 + row];
    mx = fmaxf(mx, mw[w]);
  }
  float lsum = 0.f, acc[8] = {};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float sc = mw[w] == -INFINITY ? 0.f : ex2(mw[w] - mx);  // a warp with no live key adds nothing
    lsum += sc * red[w * WS + 1040 + row];
    const float* u = red + w * WS + row * 64 + d0;
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] += sc * u[d];
  }
  const long long at = static_cast<long long>(b * 16 + row) * splits + split;
  if ((tid & 7) == 0) {
    m_out[at] = mx;
    l_out[at] = lsum;
  }
  *reinterpret_cast<float4*>(u_out + at * 64 + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(u_out + at * 64 + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Verify (L = 8), one warpgroup CTA per (request, split, KV head h = blockIdx.x & 1): it owns head h's 64 (token j,
// query head 8 h + gq) rows, row 8 j + gq; warp w holds rows 16 w + g (token 2 w) and + 8 (token 2 w + 1). Its ring
// gathers only head h's 64-byte halves of the K and V slot rows; QK is an E4M3 WGMMA on the producer's queries (staged
// once as a 64B-swizzled [64 x 64 B] tile) and the K half tile as stored; f18: V_h^T is transposed into an E4M3
// [64 dims x 64 key slots] 64B-swizzled K-major tile, and PV is an E4M3 WGMMA with P = E4M3(2^8 p) from registers
// (FA3's P format). A split's two heads are separate
// CTAs that never wait for each other.
constexpr int HROW = 64;           // bytes per KV head half of a slot row
constexpr int HTILE = BN * HROW;   // one tensor's half tile
constexpr int HSTAGE = 2 * HTILE;  // K half tile, then V half tile
constexpr int QH_TILE = 64 * HROW, V16_TILE = 64 * ROW, VT_TILE = 72 * HROW;  // f18: VT = E4M3 V_h^T; f21: + 8 rows

// cp.async asking L2 for the whole 128-byte block: the slot's other half is the other head CTA's copy.
__device__ __forceinline__ void cp_async16_l2(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
// Shared-memory matrix descriptor: 64B swizzle (16-byte chunk bits 4-5 ^= address bits 7-8), SBO 512 bytes (8-row
// groups of 64-byte rows), LBO 16 bytes (unused by these layouts).
__device__ __forceinline__ uint64_t sw64_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (32ull << 32) | (2ull << 62);
}

// The per-head gather ring: tile i of the CTA's split in slot i % STAGES, K half tile then V half tile; chunk c (dims
// 16 c .. + 15 of head h) of key r at r * HROW + ((c ^ ((r >> 1) & 3)) << 4), the 64B-swizzle layout (a K-major WGMMA
// operand as stored). Thread role: keys 2 kq and 2 kq + 1, chunk t & 3, both tensors.
struct HalfRing {
  static constexpr int NP = 2;
  const int* ptb;
  const uint8_t* src_k;
  const uint8_t* src_v;
  long long num_pages, k_stride, v_stride;
  uint32_t base, dst[2];
  int n_keys, kq;
  __device__ __forceinline__ void init(uint32_t sbase, const int* pt, long long pt_stride, int b, int nk,
                                       const uint8_t* kc, const uint8_t* vc, long long np, long long ks, long long vs,
                                       int t, int h) {
    kq = t >> 2;
    const int c = t & 3;
    base = sbase;
    ptb = pt + static_cast<long long>(b) * pt_stride + 2 * kq;
    src_k = kc + 64 * h + 16 * c;
    src_v = vc + 64 * h + 16 * c;
    num_pages = np;
    k_stride = ks;
    v_stride = vs;
    n_keys = nk;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = 2 * kq + i;
      dst[i] = r * HROW + ((c ^ ((r >> 1) & 3)) << 4);
    }
  }
  __device__ __forceinline__ void pages(int blk, int (&pg)[NP]) const {
    const int n = blk * BN + 2 * kq;
#pragma unroll
    for (int i = 0; i < NP; ++i) pg[i] = n + i < n_keys ? ptb[blk * BN + i] : -1;  // no table entry past the length
  }
  __device__ __forceinline__ void issue(int slot, const int (&pg)[NP]) const {
    const uint32_t kd = base + slot * HSTAGE, vd = kd + HTILE;
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const bool ok = pg[i] >= 0 && pg[i] < num_pages;  // never read outside the pool; a dead row reads as zeros
      const long long p = ok ? pg[i] : 0;
      cp_async16_l2(kd + dst[i], src_k + p * k_stride, ok ? 16u : 0u);
      cp_async16_l2(vd + dst[i], src_v + p * v_stride, ok ? 16u : 0u);
    }
  }
};

// sv: okc_fw's split of a request's window tiles: keys lo .. n_keys - 1 (lo = 0: split_range).
__device__ __forceinline__ void window_range(int n_keys, int lo, int split, int splits, int& first, int& n_tiles) {
  const int lo_blk = lo / BN, n_blocks = (n_keys + BN - 1) / BN - lo_blk;
  first = lo_blk + static_cast<int>(static_cast<long long>(split) * n_blocks / splits);
  n_tiles = lo_blk + static_cast<int>(static_cast<long long>(split + 1) * n_blocks / splits) - first;  // may be 0
}

template <int STAGES, bool PROBE>
__global__ void __launch_bounds__(128, 4)
verify_partial(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ m_out, float* __restrict__ l_out, float* __restrict__ u_out, float qk_scale,
               long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
               int scaled) {
  extern __shared__ __align__(1024) uint8_t smem[];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int h = blockIdx.x & 1, split = (blockIdx.x >> 1) % splits, b = (blockIdx.x >> 1) / splits;
  const int n_keys = seqlens[b];
  const int window = scaled >> 1;  // sv: scaled's bits 1+ carry a sliding window (0: full context), bit 0 the K/V scale
  const int lo = window > 0 ? max(n_keys - 7 - window, 0) : 0;  // sv: token 0's window start (okc_fw's)
  int first, n_tiles;
  window_range(n_keys, lo, split, splits, first, n_tiles);
  if (scaled & 1) qk_scale *= *kscale;
  const uint32_t sbase = smem_addr(smem);
  const uint32_t q_tile = sbase + STAGES * HSTAGE, vt_tile = q_tile + QH_TILE;  // f18: the E4M3 V_h^T tile
  uint8_t* vt_ptr = smem + STAGES * HSTAGE + QH_TILE;
  HalfRing ring;
  ring.init(sbase, pt, pt_stride, b, n_keys, kc, vc, num_pages, k_stride, v_stride, tid, h);

  // Stage the queries: tile row r = 8 j + gq holds query head 8 h + gq of token j (64B swizzle).
  {
    const int r = tid >> 1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = 2 * (tid & 1) + i;
      const uint4 v = *reinterpret_cast<const uint4*>(
          q + ((static_cast<long long>(b) * 8 + (r >> 3)) * 16 + 8 * h + (r & 7)) * 64 + 16 * c);
      *reinterpret_cast<uint4*>(smem + STAGES * HSTAGE + r * HROW + ((c ^ ((r >> 1) & 3)) << 4)) = v;
    }
  }
  const uint64_t q_desc = sw64_desc(q_tile), v_desc = sw64_desc(vt_tile);
  if (tid < 32) {  // f21: VT rows 64-71 once (every tile rewrites rows 0-63 only): E4M3 1.0 (0x38) in row 64's slots
    const int r = 64 + (tid >> 2);
    const uint32_t one = r == 64 ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(vt_ptr + r * HROW + (((tid & 3) ^ ((r >> 1) & 3)) << 4)) = make_uint4(one, one, one, one);
  }
  // Scratch rows and causal limits of this thread's rows 16 w + g (token 2 w) and + 8 (token 2 w + 1).
  const int grow0 = (b * 8 + 2 * w) * 16 + 8 * h + g, grow1 = grow0 + 16;
  const int lim0 = n_keys - 7 + 2 * w, lim1 = lim0 + 1;  // token j attends keys n < n_keys - L + 1 + j
  float m0 = -INFINITY, m1 = -INFINITY;
  float o[36] = {};  // m64n72 D: o[4 j + c] is row 16 w + g + 8 (c / 2), column 8 j + 2 t4 + (c & 1); column 64 = l
  uint4 pacc = make_uint4(0u, 0u, 0u, 0u);

  run_ring<STAGES>(ring, first, n_tiles, [&](int slot, int blk) {
    if constexpr (PROBE) {
      probe_tile<128, HSTAGE>(smem, slot, pacc);
      return;
    }
    {  // f18: V_h^T into the VT tile; warp w transposes keys 16 w .. + 15. ldmatrix.x4.trans matrix mj = lane / 8 holds
       // keys 16 w + 8 (mj & 1) .. + 7 of dim chunk 2 qq + (mj >> 1) of the 64B-swizzled half tile, giving a thread dims
       // 16 c + 2 g, + 1 of keys 2 t4, 2 t4 + 1 of each 8-key group; per dim, PRMT puts keys 16 w + 2 t4 + (0, 1, 8, 9)
       // in slots 16 w + 4 t4 .. + 3 of VT row d (K-major, 64B swizzle: chunk w ^ ((d >> 1) & 3)), P's slot order.
      const uint32_t vts = sbase + slot * HSTAGE + HTILE;
      const int mj = lane >> 3, key = 16 * w + 8 * (mj & 1) + (lane & 7);
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        uint32_t r[4];
        ldsm4t(vts + key * HROW + (((2 * qq + (mj >> 1)) ^ ((key >> 1) & 3)) << 4), r);
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {  // dim chunk 2 qq + cc: r[2 cc] keys 16 w + 0..7, r[2 cc + 1] keys + 8..15
          const int d0 = 16 * (2 * qq + cc) + 2 * g, d1 = d0 + 1;
          *reinterpret_cast<uint32_t*>(vt_ptr + d0 * HROW + ((w ^ ((d0 >> 1) & 3)) << 4) + 4 * t4) =
              prmt(r[2 * cc], r[2 * cc + 1], 0x6420u);
          *reinterpret_cast<uint32_t*>(vt_ptr + d1 * HROW + ((w ^ ((d1 >> 1) & 3)) << 4) + 4 * t4) =
              prmt(r[2 * cc], r[2 * cc + 1], 0x7531u);
        }
      }
    }
    float s[32] = {};
    wg_qk(s, q_desc, sw64_desc(sbase + slot * HSTAGE));  // f20: raw scores; softmax2 folds qk_scale into its FFMA
    float xa[16], xb[16];  // rows 0 / 1 of the thread: keys 8 j + 2 t4 + (0, 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xa[2 * j] = s[4 * j];
      xa[2 * j + 1] = s[4 * j + 1];
      xb[2 * j] = s[4 * j + 2];
      xb[2 * j + 1] = s[4 * j + 3];
    }
    if (blk * BN + BN > n_keys - 7) {  // a tile holding the block's own keys or the tail
      const int n = blk * BN + 2 * t4;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int ne = n + 8 * (e >> 1) + (e & 1);
        if (ne >= lim0) xa[e] = -INFINITY;
        if (ne >= lim1) xb[e] = -INFINITY;
      }
    }
    if (window > 0 && blk * BN < lim1 - window) {  // sv (okc_fw's): keys before a row's window (token j: n < lim_j - W)
      const int n = blk * BN + 2 * t4;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int ne = n + 8 * (e >> 1) + (e & 1);
        if (ne < lim0 - window) xa[e] = -INFINITY;
        if (ne < lim1 - window) xb[e] = -INFINITY;
      }
    }
    float a0, a1;
    if (softmax2(xa, xb, qk_scale, m0, m1, a0, a1)) {  // f20: lag 0.5, P <= 2^8.5; rescale only when raised
#pragma unroll
      for (int j = 0; j < 9; ++j) {  // f21: U and, in column 64, l
        o[4 * j] *= a0;
        o[4 * j + 1] *= a0;
        o[4 * j + 2] *= a1;
        o[4 * j + 3] *= a1;
      }
    }
    uint32_t pa[8];  // f18 / f20: E4M3 P <= 2^8.5 = 362; register 4 ks + r: row r & 1, keys 32 ks + 16 (r >> 1) + 2 t4 + (0, 1, 8, 9)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      pa[4 * ks] = e4m3x4(xa[8 * ks], xa[8 * ks + 1], xa[8 * ks + 2], xa[8 * ks + 3]);
      pa[4 * ks + 1] = e4m3x4(xb[8 * ks], xb[8 * ks + 1], xb[8 * ks + 2], xb[8 * ks + 3]);
      pa[4 * ks + 2] = e4m3x4(xa[8 * ks + 4], xa[8 * ks + 5], xa[8 * ks + 6], xa[8 * ks + 7]);
      pa[4 * ks + 3] = e4m3x4(xb[8 * ks + 4], xb[8 * ks + 5], xb[8 * ks + 6], xb[8 * ks + 7]);
    }
    fence_async_smem();
    __syncthreads();  // the CTA's E4M3 V_h^T tile is complete and visible to its WGMMAs
    wg_pv8(o, pa, v_desc);
  });

  if constexpr (PROBE) {
    u_out[static_cast<long long>(blockIdx.x) * 128 + tid] = __int_as_float(static_cast<int>(pacc.x ^ pacc.y ^ pacc.z ^ pacc.w));
    return;
  }
  const long long at0 = static_cast<long long>(grow0) * splits + split, at1 = static_cast<long long>(grow1) * splits + split;
  if (t4 == 0) {  // f21: a quad's lane 0 holds column 64 (l) of rows g and g + 8
    m_out[at0] = m0;
    l_out[at0] = o[32];
    m_out[at1] = m1;
    l_out[at1] = o[34];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<float2*>(u_out + at0 * 64 + 8 * j + 2 * t4) = make_float2(o[4 * j], o[4 * j + 1]);
    *reinterpret_cast<float2*>(u_out + at1 * 64 + 8 * j + 2 * t4) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
}

}  // namespace okc_fv

#include <stdexcept>
#include <string>

static void okc_fv_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("okc_fullctx ") + what + ": " + cudaGetErrorString(err));
}

using okc_fv_kernel_t = void (*)(const uint8_t*, const uint8_t*, const uint8_t*, const int*, const int*, const float*,
                                 float*, float*, float*, float, long long, long long, long long, long long, int, int);

template <int L, int S, bool P>
static okc_fv_kernel_t okc_fv_kernel() {
  if constexpr (L == 1) return okc_fv::decode_partial<S, P>;
  else return okc_fv::verify_partial<S, P>;
}
template <int L, int S>
static constexpr int okc_fv_smem() {
  return L == 1 ? S * okc_fv::STAGE : S * okc_fv::HSTAGE + okc_fv::QH_TILE + okc_fv::VT_TILE;
}

template <int L, int S, bool P>
static int okc_fv_configure() {
  const int smem = okc_fv_smem<L, S>(), threads = 128;
  okc_fv_check(cudaFuncSetAttribute(okc_fv_kernel<L, S, P>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
               "smem attribute");
  okc_fv_check(cudaFuncSetAttribute(okc_fv_kernel<L, S, P>(), cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared), "carveout attribute");
  int blocks = 0;
  okc_fv_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, okc_fv_kernel<L, S, P>(), threads, smem),
               "occupancy");
  return blocks;
}

template <int L, int S, bool P>
static void okc_fv_launch_t(int64_t grid, const uint8_t* q, const uint8_t* k, const uint8_t* v, const int* pt,
                            const int* seqlens, const float* kscale, float* m, float* l, float* u, float qk_scale,
                            long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
                            int scaled, bool pdl, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = okc_fv_smem<L, S>();
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  okc_fv_check(cudaLaunchKernelEx(&cfg, okc_fv_kernel<L, S, P>(), q, k, v, pt, seqlens, kscale, m, l, u, qk_scale,
                                  num_pages, pt_stride, k_stride, v_stride, splits, scaled),
               "launch");
}

// The production pair; OKC_FV_SWEEP adds the ring depths and pipeline probes a diagnostic may time.
#define OKC_FV_CONFIGS(X) X(1, 3, false) X(8, 4, false)
#ifdef OKC_FV_SWEEP
#define OKC_FV_EXTRA(X) X(1, 4, false) X(8, 3, false) X(8, 5, false) X(1, 3, true) X(1, 4, true) X(8, 3, true) \
  X(8, 4, true) X(8, 5, true)
#else
#define OKC_FV_EXTRA(X)
#endif

int64_t okc_fullctx_init() {
  int64_t packed = 0;  // occupancy of the production pair: decode in the low byte, verify in the next
#define OKC_FV_INIT(L, S, P)                                                         \
  {                                                                                  \
    const int bl = okc_fv_configure<L, S, P>();                                      \
    if (!P && S == (L == 1 ? 3 : 4)) packed |= static_cast<int64_t>(bl) << (L == 1 ? 0 : 8); \
  }
  OKC_FV_CONFIGS(OKC_FV_INIT)
  OKC_FV_EXTRA(OKC_FV_INIT)
#undef OKC_FV_INIT
  return packed;
}

void okc_fullctx_launch(int64_t q_len, int64_t stages, int64_t probe, int64_t q, int64_t k, int64_t v, int64_t pt,
                        int64_t seqlens, int64_t kscale, int64_t m, int64_t l, int64_t u, double qk_scale,
                        int64_t num_pages, int64_t pt_stride, int64_t k_stride, int64_t v_stride, int64_t batch,
                        int64_t splits, int64_t scaled, int64_t pdl, int64_t stream) {
  if (batch < 1 || batch > 32 || splits < 1 || splits > 128 || (splits & (splits - 1)) || num_pages < 1)
    throw std::runtime_error("okc_fullctx: bad launch shape");
  if (((k | v) & 15) || ((k_stride | v_stride) & 15) || k_stride < 128 || v_stride < 128 || (q & 15))
    throw std::runtime_error("okc_fullctx: cache rows must be 16-byte aligned 128-byte slots");
#define OKC_FV_CASE(L, S, P)                                                                                       \
  if (q_len == L && stages == S && (probe != 0) == P) {                                                            \
    okc_fv_launch_t<L, S, P>(batch * splits * (L == 1 ? 1 : 2), reinterpret_cast<const uint8_t*>(q),            \
                             reinterpret_cast<const uint8_t*>(k),                                                  \
                             reinterpret_cast<const uint8_t*>(v), reinterpret_cast<const int*>(pt),                \
                             reinterpret_cast<const int*>(seqlens), reinterpret_cast<const float*>(kscale),        \
                             reinterpret_cast<float*>(m), reinterpret_cast<float*>(l), reinterpret_cast<float*>(u), \
                             static_cast<float>(qk_scale), num_pages, pt_stride, k_stride, v_stride,               \
                             static_cast<int>(splits), static_cast<int>(scaled), pdl != 0,                         \
                             reinterpret_cast<cudaStream_t>(stream));                                              \
    return;                                                                                                        \
  }
  OKC_FV_CONFIGS(OKC_FV_CASE)
  OKC_FV_EXTRA(OKC_FV_CASE)
#undef OKC_FV_CASE
  throw std::runtime_error("okc_fullctx: no such configuration");
}
"""

_FV_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
int64_t okc_fullctx_init();
void okc_fullctx_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, double, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &okc_fullctx_init);
  m.def("launch", &okc_fullctx_launch);
}
"""


@triton.jit
def _qkv_store_kernel(
    QKV,  # [T, qkv_width] bf16 projection output, row stride stride_qkv
    Q_OUT,  # [T, NUM_Q_HEADS * D] e4m3
    POS,  # [T] positions; only read when HAS_ROPE
    COS_SIN,  # [max_pos, D] fp32, cos then sin halves; only read when HAS_ROPE
    K_CACHE,  # e4m3 [pages, page_size, NUM_KV_HEADS, D], last dim contiguous
    V_CACHE,
    CACHE_LOC,  # [T] flat cache row, page * page_size + slot
    K_SCALE,  # fp32 []; only read when SCALED
    V_SCALE,
    eps,
    stride_qkv,  # row stride of QKV, in elements
    n_rows,  # T * (NUM_Q_HEADS + 2 * NUM_KV_HEADS)
    kv_capacity,  # pages * page_size
    page_size,
    k_stride_page,
    k_stride_slot,
    k_stride_head,
    v_stride_page,
    v_stride_slot,
    v_stride_head,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    SKIP_LOC: tl.constexpr,  # a cache row never written; -1 writes every row
    USE_PDL: tl.constexpr = False,
    EARLY_TRIGGER: tl.constexpr = False,  # only before a kernel that waits for this grid before reading its rows
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
):
    # One (token, head) row per lane of the block; fp32 RMS reduction over D.
    if USE_PDL:
        # No early gdc_launch_dependents (FA3 may read the cache before every new row is stored), except before a
        # dependent that waits for this grid before reading anything it writes (EARLY_TRIGGER).
        tl.extra.cuda.gdc_wait()
        if EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]

    # Q, K and V are adjacent in the projection, so one combined head index addresses all of them.
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS

    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]

    if HAS_ROPE:
        # Rope reads the bf16-rounded row, as the separate rope kernel did.
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(
            QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cs_mask = row_mask[:, None] & (cols < D)[None, :]
        cos = tl.load(
            COS_SIN + pos[:, None] * D + freq[None, :], mask=cs_mask, other=1.0
        )
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=cs_mask, other=0.0
        )
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    # Stock q and k are BF16 tensors before their FP8 casts; v is the raw projection.
    x = x.to(QKV.dtype.element_ty).to(tl.float32)
    x = tl.where(is_v[:, None], raw.to(tl.float32), x)
    if SCALED:
        # As torch divides a bf16 tensor by an fp32 0-dim tensor: bf16 scale, IEEE division, bf16 result.
        k_scale = tl.load(K_SCALE).to(QKV.dtype.element_ty).to(tl.float32)
        v_scale = tl.load(V_SCALE).to(QKV.dtype.element_ty).to(tl.float32)
        scale = tl.where(is_v, v_scale, k_scale)
        kv = tl.div_rn(x, scale[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        x = tl.where(is_q[:, None], x, kv)
    x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)

    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=-1).to(tl.int64)
    # A row outside the pool is dropped, never written past it.
    live = (loc >= 0) & (loc < kv_capacity)
    if SKIP_LOC >= 0:
        live = live & (loc != SKIP_LOC)
    kv_mask = mask & live[:, None]
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    page = loc // page_size
    slot = loc % page_size
    k_dst = page * k_stride_page + slot * k_stride_slot + kv_head * k_stride_head
    v_dst = page * v_stride_page + slot * v_stride_slot + kv_head * v_stride_head
    tl.store(K_CACHE + k_dst[:, None] + cols[None, :], x, mask=kv_mask & is_k[:, None])
    tl.store(V_CACHE + v_dst[:, None] + cols[None, :], x, mask=kv_mask & is_v[:, None])

    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


def _triton_config(n_rows: int) -> tuple[int, int]:
    """``(block_m, num_warps)`` of the pinned FusedQKNorm launch, swept upstream on B300 (bf16, head_dim 64)."""
    if n_rows < 1024:
        return 4, 4
    if n_rows < 8192:
        return 8, 4
    if n_rows < 65536:
        return 16, 4
    return 32, 4


def _cos_sin(theta, d, device):
    """[2^21, d] float32 cos | sin, as SGLang's RotaryEmbedding builds it, cached per theta."""
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def _store_qkv(qkv, data, cfg, early_trigger=False):
    """FP8 queries [T, Hq*d]; normalized (roped) keys and raw values stored as FP8 at cache_loc."""
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = qkv.shape[0]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    assert k_cache.dtype == FP8 and v_cache.dtype == FP8 and k_cache.shape == v_cache.shape
    assert qkv.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    q = torch.empty((tokens, hq * d), dtype=FP8, device=qkv.device)
    has_rope = bool(cfg["rope_theta"])
    positions = data["positions"]
    cos_sin = _cos_sin(cfg["rope_theta"], d, qkv.device) if has_rope else qkv
    if has_rope:
        assert cos_sin.is_contiguous() and positions.is_contiguous() and d % 2 == 0
    n_rows = tokens * (hq + 2 * hkv)
    # Sized by the stock launch's q and k rows, so each row reduces in the stock kernel's layout.
    block_m, num_warps = _triton_config(tokens * (hq + hkv))
    pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _qkv_store_kernel[(triton.cdiv(n_rows, block_m),)](
        qkv,
        q,
        positions if has_rope else qkv,
        cos_sin,
        k_cache,
        v_cache,
        data["cache_loc"].contiguous(),
        data["k_scale"],
        data["v_scale"],
        RMS_EPS,
        qkv.stride(0),
        n_rows,
        k_cache.shape[0] * k_cache.shape[1],
        k_cache.shape[1],
        *k_cache.stride()[:3],
        *v_cache.stride()[:3],
        NUM_Q_HEADS=hq,
        NUM_KV_HEADS=hkv,
        D=d,
        BD=triton.next_power_of_2(d),
        BLOCK_M=block_m,
        HAS_ROPE=has_rope,
        SCALED=cfg["kv_scale"] != 1.0,
        SKIP_LOC=SKIP_CACHE_ROW,
        EARLY_TRIGGER=early_trigger and bool(pdl),
        num_warps=num_warps,
        **pdl,
    )
    return q


@triton.jit
def _norm_rope(QKV, POS, COS_SIN, tok, head, ok, cols, stride_qkv, eps, D: tl.constexpr, HAS_ROPE: tl.constexpr):
    """_qkv_store_kernel's q/k arithmetic for rows (tok, head) of the projection output: the FP32 RMS norm, then with
    RoPE the BF16-rounded rows rotated in FP32, then BF16; returned in FP32, before the scale, clamp and E4M3 cast."""
    src = tok * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=ok[:, None], other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(x * x, axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + tok, mask=ok, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=ok[:, None], other=1.0)
        sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=ok[:, None], other=0.0)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
    return x.to(QKV.dtype.element_ty).to(tl.float32)


@triton.jit
def _nr_inputs(QKV, POS, tok, head, ok, cols, stride_qkv, D: tl.constexpr, HAS_ROPE: tl.constexpr):
    """_norm_rope's loads that need no other load: the rows and their positions."""
    raw = tl.load(QKV + (tok * stride_qkv + head * D)[:, None] + cols[None, :], mask=ok[:, None], other=0.0)
    if HAS_ROPE:
        pos = tl.load(POS + tok, mask=ok, other=0).to(tl.int64)
    else:
        pos = tok.to(tl.int64)
    return raw, pos


@triton.jit
def _nr_tables(COS_SIN, pos, ok, D: tl.constexpr, HAS_ROPE: tl.constexpr):
    """_norm_rope's loads that need the positions: the cos / sin rows, each frequency loaded once and placed in both
    columns of its pair (column c reads frequency c // 2, as _norm_rope does); ones / zeros without RoPE."""
    half = tl.arange(0, D // 2)
    if HAS_ROPE:
        c = tl.load(COS_SIN + pos[:, None] * D + half[None, :], mask=ok[:, None], other=1.0)
        s = tl.load(COS_SIN + pos[:, None] * D + D // 2 + half[None, :], mask=ok[:, None], other=0.0)
    else:
        c = tl.full([pos.shape[0], D // 2], 1.0, tl.float32)
        s = tl.zeros([pos.shape[0], D // 2], tl.float32)
    return tl.reshape(tl.join(c, c), [pos.shape[0], D]), tl.reshape(tl.join(s, s), [pos.shape[0], D])


@triton.jit
def _nr_math(raw, cos, sin, cols, eps, D: tl.constexpr, HAS_ROPE: tl.constexpr):
    """_norm_rope's arithmetic on loaded rows, the same expressions in the same order; its pair-swapped load
    (columns c ^ 1 of the same rows) is the loaded row with each column pair exchanged in registers."""
    x = raw.to(tl.float32)
    var = tl.sum(x * x, axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(raw.dtype).to(tl.float32)
        even, odd = tl.split(tl.reshape(raw, [raw.shape[0], D // 2, 2]))
        xp = tl.reshape(tl.join(odd, even), [raw.shape[0], D]).to(tl.float32)
        xp = (xp * rstd[:, None]).to(raw.dtype).to(tl.float32)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
    return x.to(raw.dtype).to(tl.float32)


@triton.jit
def _split_kv_hoist_kernel(
    K_CACHE,  # e4m3 [pages, page_size, NUM_KV_HEADS, D], last dim contiguous
    V_CACHE,
    PAGE_TABLE,  # int32 [B, max_pages], last dim contiguous
    CACHE_SEQLENS,  # int32 [B], keys per request including the L new ones
    K_SCALE,  # fp32 []; only read when SCALED
    M_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], as _split_kv_partial_kernel stores them
    L_OUT,
    U_OUT,
    qk_scale,
    num_pages,
    pt_stride,
    k_stride_page,
    k_stride_head,
    v_stride_page,
    v_stride_head,
    QKV,  # bf16 [T, qkv_width] projection output, row stride stride_qkv
    POS,  # [T] positions; only read with HAS_ROPE
    COS_SIN,  # fp32 [max_pos, D], cos then sin halves; only read with HAS_ROPE
    CACHE_LOC,  # [T] flat cache rows of the new tokens
    V_SCALE,  # fp32 []; only read when SCALED
    eps,
    stride_qkv,
    kv_capacity,
    page_size,
    k_stride_slot,
    v_stride_slot,
    Q_LEN: tl.constexpr,
    SPLITS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCALED: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NEW_N: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
    OPERAND: tl.constexpr = tl.bfloat16,
):
    """attn-r24: _split_kv_partial_kernel's FUSED program at batch-1 sliding layers, where a split has one tile at most
    (the window's cached keys, at most WINDOW - 1, span at most SPLITS tiles), with its global loads issued in three
    levels before any arithmetic: what needs no other load, what needs those, and the tile's K / V. Same math, same
    order (the new rows, then the tile, as PEEL computes it), same stores."""
    tl.static_assert(WINDOW > 0)
    tl.static_assert((WINDOW - 1 + BLOCK_N - 1) // BLOCK_N <= SPLITS)
    GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # as the folded kernel: the previous call's work on these buffers is done
        tl.extra.cuda.gdc_launch_dependents()  # the combine waits for this grid before reading its partials
    pid = tl.program_id(0)
    h = pid % NUM_KV_HEADS
    split = (pid // NUM_KV_HEADS) % SPLITS
    b = pid // (NUM_KV_HEADS * SPLITS)

    rows = tl.arange(0, BLOCK_M)
    j = rows // GROUP
    row_ok = j < Q_LEN
    row = (b * Q_LEN + j) * NUM_Q_HEADS + h * GROUP + rows % GROUP
    cols = tl.arange(0, D)
    offs = tl.arange(0, BLOCK_N)
    t = tl.arange(0, NEW_N)
    t_ok = t < Q_LEN
    tok = b * Q_LEN + t
    new_ok = t_ok & (split == SPLITS - 1)  # the new rows are the last split's

    # Level 1: loads whose addresses need no loaded value.
    n_keys = tl.load(CACHE_SEQLENS + b)
    q_raw, q_pos = _nr_inputs(QKV, POS, b * Q_LEN + j, h * GROUP + rows % GROUP, row_ok, cols, stride_qkv, D,
                                    HAS_ROPE)
    k_raw, k_pos = _nr_inputs(QKV, POS, tok, NUM_Q_HEADS + h, new_ok, cols, stride_qkv, D, HAS_ROPE)
    v_raw = tl.load(QKV + (tok * stride_qkv + (NUM_Q_HEADS + NUM_KV_HEADS + h) * D)[:, None] + cols[None, :],
                    mask=new_ok[:, None], other=0.0)
    loc = tl.load(CACHE_LOC + tok, mask=new_ok, other=-1).to(tl.int64)
    if SCALED:
        k_scale = tl.load(K_SCALE)
        v_scale = tl.load(V_SCALE)
    # Level 2: the cos / sin rows (positions) and the tile's page rows (sequence length).
    q_cos, q_sin = _nr_tables(COS_SIN, q_pos, row_ok, D, HAS_ROPE)
    k_cos, k_sin = _nr_tables(COS_SIN, k_pos, new_ok, D, HAS_ROPE)
    lo = tl.maximum(n_keys - Q_LEN + 1 - WINDOW, 0)  # the first key the block's first token sees
    n_end = n_keys - Q_LEN  # cached keys only; the last split attends the new ones from registers
    n_blocks = tl.cdiv(n_end - lo, BLOCK_N)
    first = split * n_blocks // SPLITS
    last = (split + 1) * n_blocks // SPLITS  # first + 1, or first: an empty split
    n0 = lo + first * BLOCK_N + offs
    has0 = first < last
    page0 = tl.load(PAGE_TABLE + b * pt_stride + n0, mask=(n0 < n_end) & has0, other=-1).to(tl.int64)
    # Level 3: the tile's K / V.
    live0 = (page0 >= 0) & (page0 < num_pages)
    k0 = tl.load(K_CACHE + (page0 * k_stride_page + h * k_stride_head)[:, None] + cols[None, :],
                 mask=live0[:, None], other=0.0)
    v0 = tl.load(V_CACHE + (page0 * v_stride_page + h * v_stride_head)[:, None] + cols[None, :],
                 mask=live0[:, None], other=0.0)

    # Nothing issued above is sunk below this point (into the last split's branch, or next to its first use).
    tl.debug_barrier()
    qx = _nr_math(q_raw, q_cos, q_sin, cols, eps, D, HAS_ROPE)
    q = tl.minimum(tl.maximum(qx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv).to(OPERAND)
    if SCALED:
        qk_scale = qk_scale * k_scale
    limit = n_keys - Q_LEN + 1 + j  # token j attends keys n < limit: causal inside the block
    tile_limit = tl.minimum(limit, n_end)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    if split == SPLITS - 1:
        # The producer's new keys and values for KV head h: computed, stored at cache_loc, attended here.
        kx = _nr_math(k_raw, k_cos, k_sin, cols, eps, D, HAS_ROPE)
        vx = v_raw.to(tl.float32)
        if SCALED:
            # As torch divides a bf16 tensor by an fp32 0-dim tensor: bf16 scale, IEEE division, bf16 result.
            k_div = k_scale.to(QKV.dtype.element_ty).to(tl.float32)
            v_div = v_scale.to(QKV.dtype.element_ty).to(tl.float32)
            kx = tl.div_rn(kx, k_div).to(QKV.dtype.element_ty).to(tl.float32)
            vx = tl.div_rn(vx, v_div).to(QKV.dtype.element_ty).to(tl.float32)
        k8 = tl.minimum(tl.maximum(kx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
        v8 = tl.minimum(tl.maximum(vx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
        stored = t_ok & (loc >= 0) & (loc < kv_capacity)  # a row outside the pool is dropped, as A1 drops it
        k_dst = (loc // page_size) * k_stride_page + (loc % page_size) * k_stride_slot + h * k_stride_head
        v_dst = (loc // page_size) * v_stride_page + (loc % page_size) * v_stride_slot + h * v_stride_head
        tl.store(K_CACHE + k_dst[:, None] + cols[None, :], k8, mask=stored[:, None])
        tl.store(V_CACHE + v_dst[:, None] + cols[None, :], v8, mask=stored[:, None])
        n = n_end + t
        visible = (n[None, :] < limit[:, None]) & t_ok[None, :]
        visible = visible & (n[None, :] >= limit[:, None] - WINDOW)
        x = tl.dot(q, tl.trans(k8.to(OPERAND))) * qk_scale
        x = tl.where(visible, x, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(x, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(x - m_safe[:, None])
        l_i = tl.sum(p, 1)
        acc = tl.dot(p.to(OPERAND), v8.to(OPERAND))
        m_i = m_new
    # The tile, as PEEL computes it: has0 keeps an empty split exact.
    x = tl.dot(q, tl.trans(k0.to(OPERAND))) * qk_scale
    visible = (n0[None, :] < tile_limit[:, None]) & has0
    visible = visible & (n0[None, :] >= limit[:, None] - WINDOW)  # and keys n >= its window start
    x = tl.where(visible, x, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(x, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row with no key yet: no -inf - -inf
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(x - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(OPERAND), v0.to(OPERAND))
    m_i = m_new
    at = row * SPLITS + split
    tl.store(M_OUT + at, m_i, mask=row_ok)
    tl.store(L_OUT + at, l_i, mask=row_ok)
    tl.store(U_OUT + at[:, None] * D + cols[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _split_kv_partial_kernel(
    Q,  # e4m3 [T, NUM_Q_HEADS * D], the producer's normalized queries (no 5.473 gain)
    K_CACHE,  # e4m3 [pages, 1, NUM_KV_HEADS, D], last dim contiguous
    V_CACHE,
    PAGE_TABLE,  # int32 [B, max_pages], last dim contiguous
    CACHE_SEQLENS,  # int32 [B], keys per request including the L new ones
    K_SCALE,  # fp32 []; only read when SCALED
    M_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], running max of base-2 logits
    L_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], softmax denominator
    U_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS, D], unnormalized output
    qk_scale,  # sm_scale * qk_scale_factor * log2(e)
    num_pages,
    pt_stride,
    k_stride_page,
    k_stride_head,
    v_stride_page,
    v_stride_head,
    Q_LEN: tl.constexpr,
    SPLITS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,  # >= Q_LEN * GROUP; extra rows are zero queries, never stored
    BLOCK_N: tl.constexpr,
    SCALED: tl.constexpr,
    WINDOW: tl.constexpr = 0,  # sliding window W (a token and the W - 1 keys before it); 0 = every key
    USE_PDL: tl.constexpr = False,
    QKV=None,  # FUSED: bf16 [T, qkv_width] projection output, row stride stride_qkv (Q is then unused)
    POS=None,  # FUSED with HAS_ROPE: [T] positions
    COS_SIN=None,  # FUSED with HAS_ROPE: fp32 [max_pos, D], cos then sin halves
    CACHE_LOC=None,  # FUSED: [T] flat cache rows of the new tokens
    V_SCALE=None,  # FUSED and SCALED: fp32 []
    eps=1e-5,
    stride_qkv=0,
    kv_capacity=0,  # pages * page_size
    page_size=1,
    k_stride_slot=0,
    v_stride_slot=0,
    FUSED: tl.constexpr = False,
    HAS_ROPE: tl.constexpr = False,
    NEW_N: tl.constexpr = 16,  # >= Q_LEN, at least 16 (tl.dot)
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
    OPERAND: tl.constexpr = tl.bfloat16,  # q, K, V and P MMA operands: bfloat16, or float16 (exact for E4M3 values)
    P_OFFSET: tl.constexpr = False,  # P = exp2(x - (max - 8)), FA3's FP8 offset: P, l and acc carry 2^8, the combine cancels it
    STAGE3: tl.constexpr = False,  # the key loop software-pipelined (sliding decode at batch >= 16, batch-1 full)
    LOOP_STAGES: tl.constexpr = 3,  # its depth: 3 for sliding decode, B1_FULL_STAGES at batch-1 full context
    PEEL: tl.constexpr = False,  # attn-r14's first-tile peel (batch-1 sliding verify): its loads ahead of the query
):
    GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # the producer's queries and new cache rows
        tl.extra.cuda.gdc_launch_dependents()  # the combine waits for this grid before reading its partials
    pid = tl.program_id(0)
    h = pid % NUM_KV_HEADS
    split = (pid // NUM_KV_HEADS) % SPLITS
    b = pid // (NUM_KV_HEADS * SPLITS)

    rows = tl.arange(0, BLOCK_M)
    j = rows // GROUP  # block token; the GROUP query heads of KV head h are its rows
    row_ok = j < Q_LEN
    row = (b * Q_LEN + j) * NUM_Q_HEADS + h * GROUP + rows % GROUP  # (token, query head)
    cols = tl.arange(0, D)
    if not PEEL:
        if FUSED:
            qx = _norm_rope(QKV, POS, COS_SIN, b * Q_LEN + j, h * GROUP + rows % GROUP, row_ok, cols, stride_qkv, eps,
                            D, HAS_ROPE)
            q = tl.minimum(tl.maximum(qx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv).to(OPERAND)
        else:
            q = tl.load(Q + row[:, None] * D + cols[None, :], mask=row_ok[:, None], other=0.0).to(OPERAND)
        if SCALED:
            qk_scale = qk_scale * tl.load(K_SCALE)

    n_keys = tl.load(CACHE_SEQLENS + b)
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(n_keys - Q_LEN + 1 - WINDOW, 0)  # the first key the block's first token sees
    n_end = n_keys
    if FUSED:
        n_end = n_keys - Q_LEN  # cached keys only; the last split attends the new ones from registers
    n_blocks = tl.cdiv(n_end - lo, BLOCK_N)
    first = split * n_blocks // SPLITS
    last = (split + 1) * n_blocks // SPLITS  # splits partition the blocks; some may be empty
    if PEEL:
        offs = tl.arange(0, BLOCK_N)
        # The first tile's page rows and K/V, issued in straight-line code ahead of the query computation so their
        # memory latency overlaps it (a one-tile program otherwise runs query -> page rows -> K/V in series).
        n0 = lo + first * BLOCK_N + offs
        has0 = first < last
        page0 = tl.load(PAGE_TABLE + b * pt_stride + n0, mask=(n0 < n_end) & has0, other=-1).to(tl.int64)
        live0 = (page0 >= 0) & (page0 < num_pages)
        k0 = tl.load(K_CACHE + (page0 * k_stride_page + h * k_stride_head)[:, None] + cols[None, :],
                     mask=live0[:, None], other=0.0)
        v0 = tl.load(V_CACHE + (page0 * v_stride_page + h * v_stride_head)[:, None] + cols[None, :],
                     mask=live0[:, None], other=0.0)
        if FUSED:
            qx = _norm_rope(QKV, POS, COS_SIN, b * Q_LEN + j, h * GROUP + rows % GROUP, row_ok, cols, stride_qkv, eps,
                            D, HAS_ROPE)
            q = tl.minimum(tl.maximum(qx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv).to(OPERAND)
        else:
            q = tl.load(Q + row[:, None] * D + cols[None, :], mask=row_ok[:, None], other=0.0).to(OPERAND)
        if SCALED:
            qk_scale = qk_scale * tl.load(K_SCALE)

    limit = n_keys - Q_LEN + 1 + j  # token j attends keys n < limit: causal inside the block
    tile_limit = tl.minimum(limit, n_end)  # the tiles' keys end at n_end: the new ones are attended separately

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    if FUSED:
        if split == SPLITS - 1:
            # The producer's new keys and values for KV head h: computed, stored at cache_loc, attended here.
            t = tl.arange(0, NEW_N)
            t_ok = t < Q_LEN
            tok = b * Q_LEN + t
            kx = _norm_rope(QKV, POS, COS_SIN, tok, NUM_Q_HEADS + h, t_ok, cols, stride_qkv, eps, D, HAS_ROPE)
            vx = tl.load(QKV + (tok * stride_qkv + (NUM_Q_HEADS + NUM_KV_HEADS + h) * D)[:, None] + cols[None, :],
                         mask=t_ok[:, None], other=0.0).to(tl.float32)
            if SCALED:
                # As torch divides a bf16 tensor by an fp32 0-dim tensor: bf16 scale, IEEE division, bf16 result.
                k_div = tl.load(K_SCALE).to(QKV.dtype.element_ty).to(tl.float32)
                v_div = tl.load(V_SCALE).to(QKV.dtype.element_ty).to(tl.float32)
                kx = tl.div_rn(kx, k_div).to(QKV.dtype.element_ty).to(tl.float32)
                vx = tl.div_rn(vx, v_div).to(QKV.dtype.element_ty).to(tl.float32)
            k8 = tl.minimum(tl.maximum(kx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
            v8 = tl.minimum(tl.maximum(vx, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
            loc = tl.load(CACHE_LOC + tok, mask=t_ok, other=-1).to(tl.int64)
            stored = t_ok & (loc >= 0) & (loc < kv_capacity)  # a row outside the pool is dropped, as A1 drops it
            k_dst = (loc // page_size) * k_stride_page + (loc % page_size) * k_stride_slot + h * k_stride_head
            v_dst = (loc // page_size) * v_stride_page + (loc % page_size) * v_stride_slot + h * v_stride_head
            tl.store(K_CACHE + k_dst[:, None] + cols[None, :], k8, mask=stored[:, None])
            tl.store(V_CACHE + v_dst[:, None] + cols[None, :], v8, mask=stored[:, None])
            n = n_end + t
            visible = (n[None, :] < limit[:, None]) & t_ok[None, :]
            if WINDOW > 0:
                visible = visible & (n[None, :] >= limit[:, None] - WINDOW)
            x = tl.dot(q, tl.trans(k8.to(OPERAND))) * qk_scale
            x = tl.where(visible, x, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            if P_OFFSET:
                p = tl.exp2(x - (m_safe - 8.0)[:, None])
            else:
                p = tl.exp2(x - m_safe[:, None])
            l_i = tl.sum(p, 1)
            acc = tl.dot(p.to(OPERAND), v8.to(OPERAND))
            m_i = m_new
    if not PEEL:
        offs = tl.arange(0, BLOCK_N)
    if STAGE3:
        for blk in tl.range(first, last, num_stages=LOOP_STAGES):  # e07's staged loop: page rows tiles ahead
            n = lo + blk * BLOCK_N + offs
            page = tl.load(PAGE_TABLE + b * pt_stride + n, mask=n < n_end, other=-1).to(tl.int64)
            live = (page >= 0) & (page < num_pages)  # never read past the table's live entries or the pool
            k = tl.load(K_CACHE + (page * k_stride_page + h * k_stride_head)[:, None] + cols[None, :],
                        mask=live[:, None], other=0.0)
            v = tl.load(V_CACHE + (page * v_stride_page + h * v_stride_head)[:, None] + cols[None, :],
                        mask=live[:, None], other=0.0)
            x = tl.dot(q, tl.trans(k.to(OPERAND))) * qk_scale
            visible = n[None, :] < tile_limit[:, None]
            if WINDOW > 0:
                visible = visible & (n[None, :] >= limit[:, None] - WINDOW)  # and keys n >= its window start
            x = tl.where(visible, x, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row with no key yet: no -inf - -inf
            alpha = tl.exp2(m_i - m_safe)
            if P_OFFSET:
                p = tl.exp2(x - (m_safe - 8.0)[:, None])
            else:
                p = tl.exp2(x - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(OPERAND), v.to(OPERAND))
            m_i = m_new
    else:
        loop_first = first
        if PEEL:  # the first tile's math, in the loop's order and arithmetic; has0 keeps an empty split exact
            x = tl.dot(q, tl.trans(k0.to(OPERAND))) * qk_scale
            visible = (n0[None, :] < tile_limit[:, None]) & has0
            if WINDOW > 0:
                visible = visible & (n0[None, :] >= limit[:, None] - WINDOW)  # and keys n >= its window start
            x = tl.where(visible, x, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row with no key yet: no -inf - -inf
            alpha = tl.exp2(m_i - m_safe)
            if P_OFFSET:
                p = tl.exp2(x - (m_safe - 8.0)[:, None])
            else:
                p = tl.exp2(x - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(OPERAND), v0.to(OPERAND))
            m_i = m_new
            loop_first = first + 1
        for blk in range(loop_first, last):
            n = lo + blk * BLOCK_N + offs
            page = tl.load(PAGE_TABLE + b * pt_stride + n, mask=n < n_end, other=-1).to(tl.int64)
            live = (page >= 0) & (page < num_pages)  # never read past the table's live entries or the pool
            k = tl.load(K_CACHE + (page * k_stride_page + h * k_stride_head)[:, None] + cols[None, :],
                        mask=live[:, None], other=0.0)
            v = tl.load(V_CACHE + (page * v_stride_page + h * v_stride_head)[:, None] + cols[None, :],
                        mask=live[:, None], other=0.0)
            x = tl.dot(q, tl.trans(k.to(OPERAND))) * qk_scale
            visible = n[None, :] < tile_limit[:, None]
            if WINDOW > 0:
                visible = visible & (n[None, :] >= limit[:, None] - WINDOW)  # and keys n >= its window start
            x = tl.where(visible, x, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row with no key yet: no -inf - -inf
            alpha = tl.exp2(m_i - m_safe)
            if P_OFFSET:
                p = tl.exp2(x - (m_safe - 8.0)[:, None])
            else:
                p = tl.exp2(x - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(OPERAND), v.to(OPERAND))
            m_i = m_new
    at = row * SPLITS + split
    tl.store(M_OUT + at, m_i, mask=row_ok)
    tl.store(L_OUT + at, l_i, mask=row_ok)
    tl.store(U_OUT + at[:, None] * D + cols[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _split_kv_partial_unfolded_kernel(
    Q,  # e4m3 [T, NUM_Q_HEADS * D], the producer's normalized queries (no 5.473 gain)
    K_CACHE,  # e4m3 [pages, 1, NUM_KV_HEADS, D], last dim contiguous
    V_CACHE,
    PAGE_TABLE,  # int32 [B, max_pages], last dim contiguous
    CACHE_SEQLENS,  # int32 [B], keys per request including the L new ones
    K_SCALE,  # fp32 []; only read when SCALED
    M_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], running max of base-2 logits
    L_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], softmax denominator
    U_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS, D], unnormalized output
    qk_scale,  # sm_scale * qk_scale_factor * log2(e)
    num_pages,
    pt_stride,
    k_stride_page,
    k_stride_head,
    v_stride_page,
    v_stride_head,
    Q_LEN: tl.constexpr,
    SPLITS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,  # >= Q_LEN * GROUP; extra rows are zero queries, never stored
    BLOCK_N: tl.constexpr,
    SCALED: tl.constexpr,
    WINDOW: tl.constexpr = 0,  # sliding window W (a token and the W - 1 keys before it); 0 = every key
    USE_PDL: tl.constexpr = False,
):
    GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # the producer's queries and new cache rows
        tl.extra.cuda.gdc_launch_dependents()  # the combine waits for this grid before reading its partials
    pid = tl.program_id(0)
    h = pid % NUM_KV_HEADS
    split = (pid // NUM_KV_HEADS) % SPLITS
    b = pid // (NUM_KV_HEADS * SPLITS)

    rows = tl.arange(0, BLOCK_M)
    j = rows // GROUP  # block token; the GROUP query heads of KV head h are its rows
    row_ok = j < Q_LEN
    row = (b * Q_LEN + j) * NUM_Q_HEADS + h * GROUP + rows % GROUP  # (token, query head)
    cols = tl.arange(0, D)
    q = tl.load(Q + row[:, None] * D + cols[None, :], mask=row_ok[:, None], other=0.0).to(tl.bfloat16)
    if SCALED:
        qk_scale = qk_scale * tl.load(K_SCALE)

    n_keys = tl.load(CACHE_SEQLENS + b)
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(n_keys - Q_LEN + 1 - WINDOW, 0)  # the first key the block's first token sees
    n_blocks = tl.cdiv(n_keys - lo, BLOCK_N)
    first = split * n_blocks // SPLITS
    last = (split + 1) * n_blocks // SPLITS  # splits partition the blocks; some may be empty
    limit = n_keys - Q_LEN + 1 + j  # token j attends keys n < limit: causal inside the block

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    offs = tl.arange(0, BLOCK_N)
    for blk in range(first, last):
        n = lo + blk * BLOCK_N + offs
        page = tl.load(PAGE_TABLE + b * pt_stride + n, mask=n < n_keys, other=-1).to(tl.int64)
        live = (page >= 0) & (page < num_pages)  # never read past the table's live entries or the pool
        k = tl.load(K_CACHE + (page * k_stride_page + h * k_stride_head)[:, None] + cols[None, :],
                    mask=live[:, None], other=0.0)
        v = tl.load(V_CACHE + (page * v_stride_page + h * v_stride_head)[:, None] + cols[None, :],
                    mask=live[:, None], other=0.0)
        x = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * qk_scale
        visible = n[None, :] < limit[:, None]
        if WINDOW > 0:
            visible = visible & (n[None, :] >= limit[:, None] - WINDOW)  # and keys n >= its window start
        x = tl.where(visible, x, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(x, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row with no key yet: no -inf - -inf
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(x - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        m_i = m_new
    at = row * SPLITS + split
    tl.store(M_OUT + at, m_i, mask=row_ok)
    tl.store(L_OUT + at, l_i, mask=row_ok)
    tl.store(U_OUT + at[:, None] * D + cols[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _split_kv_partial_staged_kernel(
    Q,  # e4m3 [T, NUM_Q_HEADS * D], the producer's normalized queries (no 5.473 gain)
    K_CACHE,  # e4m3 [pages, 1, NUM_KV_HEADS, D], last dim contiguous
    V_CACHE,
    PAGE_TABLE,  # int32 [B, max_pages], last dim contiguous
    CACHE_SEQLENS,  # int32 [B], keys per request including the L new ones
    K_SCALE,  # fp32 []; only read when SCALED
    M_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], running max of base-2 logits
    L_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS], softmax denominator
    U_OUT,  # fp32 [T * NUM_Q_HEADS, SPLITS, D], unnormalized output
    qk_scale,  # sm_scale * qk_scale_factor * log2(e)
    num_pages,
    pt_stride,
    k_stride_page,
    k_stride_head,
    v_stride_page,
    v_stride_head,
    Q_LEN: tl.constexpr,
    SPLITS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,  # >= Q_LEN * GROUP; extra rows are zero queries, never stored
    BLOCK_N: tl.constexpr,
    SCALED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    GROUP: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # the producer's queries and new cache rows
        tl.extra.cuda.gdc_launch_dependents()  # the combine waits for this grid before reading its partials
    pid = tl.program_id(0)
    h = pid % NUM_KV_HEADS
    split = (pid // NUM_KV_HEADS) % SPLITS
    b = pid // (NUM_KV_HEADS * SPLITS)

    rows = tl.arange(0, BLOCK_M)
    j = rows // GROUP  # block token; the GROUP query heads of KV head h are its rows
    row_ok = j < Q_LEN
    row = (b * Q_LEN + j) * NUM_Q_HEADS + h * GROUP + rows % GROUP  # (token, query head)
    cols = tl.arange(0, D)
    q = tl.load(Q + row[:, None] * D + cols[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
    if SCALED:
        qk_scale = qk_scale * tl.load(K_SCALE)

    n_keys = tl.load(CACHE_SEQLENS + b)
    n_blocks = tl.cdiv(n_keys, BLOCK_N)
    first = split * n_blocks // SPLITS
    last = (split + 1) * n_blocks // SPLITS  # splits partition the blocks; some may be empty
    limit = n_keys - Q_LEN + 1 + j  # token j attends keys n < limit: causal inside the block

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    offs = tl.arange(0, BLOCK_N)
    # The only change from _split_kv_partial_kernel: the loop's loads are software-pipelined three stages deep.
    for blk in tl.range(first, last, num_stages=3):
        n = blk * BLOCK_N + offs
        page = tl.load(PAGE_TABLE + b * pt_stride + n, mask=n < n_keys, other=-1).to(tl.int64)
        live = (page >= 0) & (page < num_pages)  # never read past the table's live entries or the pool
        k = tl.load(K_CACHE + (page * k_stride_page + h * k_stride_head)[:, None] + cols[None, :],
                    mask=live[:, None], other=0.0)
        v = tl.load(V_CACHE + (page * v_stride_page + h * v_stride_head)[:, None] + cols[None, :],
                    mask=live[:, None], other=0.0)
        x = tl.dot(q, tl.trans(k.to(tl.float16))) * qk_scale
        x = tl.where(n[None, :] < limit[:, None], x, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(x, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a row with no key yet: no -inf - -inf
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(x - (m_safe - 8.0)[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        m_i = m_new
    at = row * SPLITS + split
    tl.store(M_OUT + at, m_i, mask=row_ok)
    tl.store(L_OUT + at, l_i, mask=row_ok)
    tl.store(U_OUT + at[:, None] * D + cols[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _split_kv_combine_kernel(
    M_IN,  # fp32 [R, SPLITS], as _split_kv_partial_kernel stores them
    L_IN,  # fp32 [R, SPLITS]
    U_IN,  # fp32 [R, SPLITS, D]
    V_SCALE,  # fp32 []; only read when SCALED
    GATE,  # bf16 [T, NUM_Q_HEADS * D] gate logits, row stride gate_stride, last dim contiguous
    OUT,  # bf16 [R, D], R = T * NUM_Q_HEADS: the gated, normalized output
    gate_stride,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    SPLITS: tl.constexpr,
    D: tl.constexpr,
    SCALED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0)
    splits = tl.arange(0, SPLITS)
    cols = tl.arange(0, D)
    # Gate logits and value scale are kernel_fn inputs no kernel of this call writes: load them before the wait, so
    # their DRAM latency overlaps the partial kernel.
    g = tl.load(GATE + (row // NUM_Q_HEADS) * gate_stride + (row % NUM_Q_HEADS) * D + cols).to(tl.float32)
    if SCALED:
        v_scale = tl.load(V_SCALE)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # every partial is stored
    m = tl.load(M_IN + row * SPLITS + splits)
    l = tl.load(L_IN + row * SPLITS + splits)
    live = l > 0  # empty splits stored (-inf, 0, 0)
    m_max = tl.max(tl.where(live, m, float("-inf")), 0)
    w = tl.where(live, tl.exp2(m - m_max), 0.0)
    u = tl.load(U_IN + (row * SPLITS + splits)[:, None] * D + cols[None, :])
    den = tl.sum(w * l, 0)
    out = tl.sum(w[:, None] * u, 0) / tl.where(den > 0, den, 1.0)
    if SCALED:
        out = out * v_scale
    # rms_norm_gate on the BF16 attention output (FA3's output dtype): FP32 per-head RMS norm, sigmoid gate.
    a = out.to(OUT.dtype.element_ty).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(a * a, 0) / D + eps)
    y = a * rstd * (1.0 / (1.0 + tl.exp(-g)))
    tl.store(OUT + row * D + cols, y.to(OUT.dtype.element_ty))


def _split_kv_supported(cfg, k_cache):
    """TP8 (8 query heads per KV head, head dim 64) at page size 1, decode or 8-token verify: sliding-window layers
    at every batch; full-context layers at batch 1, and decode at batches 2-32. Full-context verify at batches 2-32
    keeps A1's FA3 (the gather lost there)."""
    full = cfg["batch"] == 1 or (2 <= cfg["batch"] <= 32 and cfg["q_len"] == 1)
    return ((cfg["window"] > 0 or full) and k_cache.shape[1] == 1 and cfg["q_len"] in (1, 8)
            and (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == (16, 2, 64))


def _split_kv_attention(qkv, gate, data, cfg):
    """Gated, normalized BF16 output [T, Hq*d] of attention over the window (or every cached key), from the projection
    output [T, qkv_width] (queries, new keys and values, which it stores) and the gate logits [T, Hq*d]."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    k_cache, v_cache, page_table = data["k_cache"], data["v_cache"], data["page_table"]
    assert k_cache.dtype == FP8 and v_cache.dtype == FP8 and k_cache.shape == v_cache.shape
    assert qkv.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    assert page_table.stride(1) == 1 and gate.stride(1) == 1
    has_rope = bool(cfg["rope_theta"])
    positions = data["positions"]
    cos_sin = _cos_sin(cfg["rope_theta"], d, qkv.device) if has_rope else qkv
    if has_rope:
        assert cos_sin.is_contiguous() and positions.is_contiguous() and d % 2 == 0
    window = cfg["window"]
    if window:
        splits = min(WINDOW_SPLITS, triton.next_power_of_2(triton.cdiv(SPLIT_CTAS, batch * hkv)))
        block_n = WINDOW_BLOCK_N
    else:
        splits = min(MAX_SPLITS, triton.next_power_of_2(triton.cdiv(SPLIT_CTAS, batch * hkv)))
        # sm_90a ptxas: 64-key tiles take 93 (L1) / 126 (L8) registers, so all SPLIT_CTAS programs are resident
        # at once; 128-key tiles take 149 / 254 and fit only grids the split cap keeps smaller (batch 1: 256).
        block_n = 128 if batch * hkv * splits < SPLIT_CTAS else 64
    pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    rows = batch * length * hq
    m = torch.empty((rows, splits), dtype=torch.float32, device=qkv.device)
    l = torch.empty_like(m)
    u = torch.empty((rows, splits, d), dtype=torch.float32, device=qkv.device)
    scaled = cfg["kv_scale"] != 1.0
    staged = not window and block_n == 64  # full-context batches 2-32: the measured e07_f16_p8 kernel
    if staged:
        q = _store_qkv(qkv, data, cfg)
        _split_kv_partial_staged_kernel[(batch * splits * hkv,)](
            q, k_cache, v_cache, page_table, data["cache_seqlens"].contiguous(), data["k_scale"], m, l, u,
            cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, k_cache.shape[0], page_table.stride(0),
            k_cache.stride(0), k_cache.stride(2), v_cache.stride(0), v_cache.stride(2), Q_LEN=length, SPLITS=splits,
            NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BLOCK_M=max(16, length * hq // hkv), BLOCK_N=block_n,
            SCALED=scaled, num_warps=4, num_stages=2, **pdl)
    elif not (batch == 1 or length == 1):  # sliding verify at batches 2-32: s03's unfolded path
        q = _store_qkv(qkv, data, cfg)
        _split_kv_partial_unfolded_kernel[(batch * splits * hkv,)](
            q, k_cache, v_cache, page_table, data["cache_seqlens"].contiguous(), data["k_scale"], m, l, u,
            cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, k_cache.shape[0], page_table.stride(0),
            k_cache.stride(0), k_cache.stride(2), v_cache.stride(0), v_cache.stride(2), Q_LEN=length, SPLITS=splits,
            NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BLOCK_M=max(16, length * hq // hkv), BLOCK_N=block_n,
            SCALED=scaled, WINDOW=window, num_warps=4, num_stages=2, **pdl)
    elif window and batch == 1 and triton.cdiv(window - 1, block_n) <= splits:  # attn-r24: one tile per split
        _split_kv_hoist_kernel[(batch * splits * hkv,)](
            k_cache,
            v_cache,
            page_table,
            data["cache_seqlens"].contiguous(),
            data["k_scale"],
            m,
            l,
            u,
            cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
            k_cache.shape[0],
            page_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(2),
            qkv,
            positions if has_rope else qkv,
            cos_sin,
            data["cache_loc"].contiguous(),
            data["v_scale"],
            RMS_EPS,
            qkv.stride(0),
            k_cache.shape[0] * k_cache.shape[1],
            k_cache.shape[1],
            k_cache.stride(1),
            v_cache.stride(1),
            Q_LEN=length,
            SPLITS=splits,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            BLOCK_M=max(16, length * hq // hkv),
            BLOCK_N=block_n,
            SCALED=scaled,
            WINDOW=window,
            HAS_ROPE=has_rope,
            NEW_N=max(16, length),
            num_warps=4,
            num_stages=2,
            **pdl,
        )
    else:
        _split_kv_partial_kernel[(batch * splits * hkv,)](
            qkv,  # Q is unused when FUSED
            k_cache,
            v_cache,
            page_table,
            data["cache_seqlens"].contiguous(),
            data["k_scale"],
            m,
            l,
            u,
            cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
            k_cache.shape[0],
            page_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(2),
            Q_LEN=length,
            SPLITS=splits,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            BLOCK_M=max(16, length * hq // hkv),
            BLOCK_N=block_n,
            SCALED=scaled,
            WINDOW=window,
            QKV=qkv,
            POS=positions if has_rope else qkv,
            COS_SIN=cos_sin,
            CACHE_LOC=data["cache_loc"].contiguous(),
            V_SCALE=data["v_scale"],
            eps=RMS_EPS,
            stride_qkv=qkv.stride(0),
            kv_capacity=k_cache.shape[0] * k_cache.shape[1],
            page_size=k_cache.shape[1],
            k_stride_slot=k_cache.stride(1),
            v_stride_slot=v_cache.stride(1),
            FUSED=True,
            HAS_ROPE=has_rope,
            NEW_N=max(16, length),
            OPERAND=tl.bfloat16 if window else tl.float16,  # FP16 (+8) only at batch-1 full context
            P_OFFSET=not window,
            STAGE3=(bool(window) and length == 1 and batch >= 16) or not window,  # + batch-1 full context
            LOOP_STAGES=3 if window else B1_FULL_STAGES,
            PEEL=bool(window) and batch == 1 and length == 8,  # attn-r14's peel: batch-1 sliding verify only
            num_warps=4,
            num_stages=2,
            **pdl,
        )
    out = torch.empty((batch * length, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _split_kv_combine_kernel[(rows,)](m, l, u, data["v_scale"], gate, out, gate.stride(0), RMS_EPS, NUM_Q_HEADS=hq,
                                      SPLITS=splits, D=d, SCALED=scaled, num_warps=4, **pdl)
    return out


def _fa3_attention(q, data, cfg):
    """A1's FA3 call, unchanged: every shape the split-KV path does not cover."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        # The 5.473 query factor is folded into the softmax scale, as SGLang does.
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out


def _fullctx_ext():
    """The okc_fv CUDA extension, built once per process (load_inline caches the build by source hash)."""
    ext = _FULLCTX.get("ext")
    if ext is None:
        from torch.utils.cpp_extension import load_inline

        tag = hashlib.sha256((_FV_CUDA + _FV_CPP).encode()).hexdigest()[:16]
        ext = load_inline(name=f"okc_fullctx_{tag}", cpp_sources=_FV_CPP, cuda_sources=_FV_CUDA,
                          no_implicit_headers=True, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                          extra_cflags=["-O2"])
        occupancy = int(ext.init())
        assert (occupancy & 0xFF) >= FULLCTX_CTAS_PER_SM and (occupancy >> 8) >= FULLCTX_CTAS_PER_SM, occupancy
        _FULLCTX["ext"] = ext
    return ext


# attn-r25 s128's measured f14 build for batch-1 verify: 1a942c5f's two strings, verbatim.
_FV14_CUDA = r"""
// Split-KV partials of full-context attention at batch 2-32: 16 query heads over 2 KV heads, head dim 64, page size
// 1, one 128-byte slot per token (2 KV heads x 64 E4M3). Decode: one CTA per (request, split) covers both KV heads;
// verify: one CTA per (request, split, KV head).
#include <cuda_runtime.h>
#include <cstdint>

namespace okc_fv {

constexpr int BN = 64;           // keys per tile
constexpr int ROW = 128;         // bytes per slot row (and per 128B-swizzle row)
constexpr int TILE = BN * ROW;   // one tensor's tile
constexpr int STAGE = 2 * TILE;  // K tile, then V tile

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
// Generic-proxy shared writes (cp.async, st.shared) become visible to WGMMA (async proxy) reads after this fence and a
// barrier.
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Bytes (b0, b1) and (b2, b3) of x, E4M3, to two f16x2 words (b0 -> lo.low, b1 -> lo.high, b2 -> hi.low, ...): exact.
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// One query row's online softmax over this thread's N logits of the tile (the row's other logits are held by lanes
// t4 ^ 1, t4 ^ 2): x becomes p = exp2(x - (m - 8)); returns the rescale factor of the row's previous state.
template <int N>
__device__ __forceinline__ float softmax_step(float (&x)[N], float& m, float& l) {
  float mx = x[0];
#pragma unroll
  for (int e = 1; e < N; ++e) mx = fmaxf(mx, x[e]);
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float m_new = fmaxf(m, mx);
  const float m_safe = m_new == -INFINITY ? 0.f : m_new;  // no key yet: no -inf - -inf
  const float alpha = ex2(m - m_safe);
  const float mo = m_safe - 8.f;
  float sum = 0.f;
#pragma unroll
  for (int e = 0; e < N; ++e) {
    x[e] = ex2(x[e] - mo);
    sum += x[e];
  }
  l = l * alpha + sum;
  m = m_new;
  return alpha;
}

#define OKC_D32 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " \
                "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define OKC_D32_IO(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), \
  "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),             \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

// Shared-memory matrix descriptor: 128B swizzle, SBO 1024 bytes (8-row groups), LBO 16 bytes (unused by these layouts).
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// d[64 x 64] = Q_h[64 x 64] K_h^T: two E4M3 m64n64k32 WGMMAs from 128B-swizzled K-major tiles (descriptors of dims
// 0-31; + 2 descriptor units is + 32 bytes, dims 32-63). Fence, issue, commit and wait in one asm: no accumulator
// register is touched while a WGMMA is outstanding.
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t qd, uint64_t kd) {
  asm volatile(
      "{\n.reg .pred z, a;\nsetp.ne.b32 z, 0, 0;\nsetp.ne.b32 a, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " OKC_D32 ", %32, %33, z, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " OKC_D32 ", %34, %35, a, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D32_IO(d)
      : "l"(qd), "l"(kd), "l"(qd + 2), "l"(kd + 2)
      : "memory");
}
// d[64 x 64] += P[64 x 64 keys] V_h: four F16 m64n64k16 WGMMAs, P from registers (a[4 ks .. 4 ks + 3] for keys
// 16 ks .. + 15), V_h from a 128B-swizzled MN-major F16 tile (vd: keys 0-15; + 128 descriptor units = + 2048 bytes).
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[16], uint64_t vd) {
  asm volatile(
      "{\n.reg .pred a;\nsetp.ne.b32 a, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%32, %33, %34, %35}, %48, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%36, %37, %38, %39}, %49, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%40, %41, %42, %43}, %50, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%44, %45, %46, %47}, %51, a, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D32_IO(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(a[8]), "r"(a[9]),
        "r"(a[10]), "r"(a[11]), "r"(a[12]), "r"(a[13]), "r"(a[14]), "r"(a[15]), "l"(vd), "l"(vd + 128),
        "l"(vd + 256), "l"(vd + 384)
      : "memory");
}

// The K/V gather ring shared by both kernels: tile i of the CTA's split lives in slot i % STAGES; chunk c (16 bytes)
// of row r at r * ROW + ((c ^ (r & 7)) << 4), the 128B-swizzle layout (conflict-free copies and ldmatrix, and a
// K-major WGMMA operand as stored). Thread role: rows 4 cq .. 4 cq + 3, chunk cc; COPY selects K (1), V (2) or both.
struct Ring {
  static constexpr int NP = 4;
  const int* ptb;
  const uint8_t* src_k;
  const uint8_t* src_v;
  long long num_pages, k_stride, v_stride;
  uint32_t base, dst[4];
  int n_keys, cq, copy;
  __device__ __forceinline__ void init(uint32_t sbase, const int* pt, long long pt_stride, int b, int nk,
                                       const uint8_t* kc, const uint8_t* vc, long long np, long long ks, long long vs,
                                       int t, int what) {
    cq = t >> 3;
    const int cc = t & 7;
    base = sbase;
    ptb = pt + static_cast<long long>(b) * pt_stride + 4 * cq;
    src_k = kc + cc * 16;
    src_v = vc + cc * 16;
    num_pages = np;
    k_stride = ks;
    v_stride = vs;
    n_keys = nk;
    copy = what;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 4 * cq + i;
      dst[i] = r * ROW + ((cc ^ (r & 7)) << 4);
    }
  }
  __device__ __forceinline__ void pages(int blk, int (&pg)[4]) const {
    const int n = blk * BN + 4 * cq;
#pragma unroll
    for (int i = 0; i < 4; ++i) pg[i] = n + i < n_keys ? ptb[blk * BN + i] : -1;  // no table entry past the length
  }
  __device__ __forceinline__ void issue(int slot, const int (&pg)[4]) const {
    const uint32_t kd = base + slot * STAGE, vd = kd + TILE;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool ok = pg[i] >= 0 && pg[i] < num_pages;  // never read outside the pool; a dead row reads as zeros
      const long long p = ok ? pg[i] : 0;
      if (copy & 1) cp_async16(kd + dst[i], src_k + p * k_stride, ok ? 16u : 0u);
      if (copy & 2) cp_async16(vd + dst[i], src_v + p * v_stride, ok ? 16u : 0u);
    }
  }
};

// Multistage driver: copies of tile it + STAGES - 1 are issued before tile it's math, page indices two tiles before
// their copies. body(slot, blk) runs once per tile with the tile landed and published to every thread (and to WGMMA).
template <int STAGES, class R, class Body>
__device__ __forceinline__ void run_ring(const R& ring, int first, int n_tiles, Body&& body) {
  int pro[STAGES - 1][R::NP], pga[R::NP] = {}, pgb[R::NP] = {};  // F1: defined before the unconditional shift
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < n_tiles) ring.pages(first + s, pro[s]);
  if (STAGES - 1 < n_tiles) ring.pages(first + STAGES - 1, pga);
  if (STAGES < n_tiles) ring.pages(first + STAGES, pgb);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < n_tiles) ring.issue(s, pro[s]);
    cp_commit();
  }
  int slot = 0;
#pragma unroll 1
  for (int it = 0; it < n_tiles; ++it) {
    cp_wait<STAGES - 2>();  // this thread's copies of tile it
    fence_async_smem();
    __syncthreads();  // everyone's; and every warp is done with tile it - 1, whose slot is refilled next
    const int nx = it + STAGES - 1;
    if (nx < n_tiles) ring.issue(slot == 0 ? STAGES - 1 : slot - 1, pga);
    cp_commit();
#pragma unroll
    for (int i = 0; i < R::NP; ++i) pga[i] = pgb[i];
    if (nx + 2 < n_tiles) ring.pages(first + nx + 2, pgb);
    body(slot, first + it);
    slot = slot == STAGES - 1 ? 0 : slot + 1;
  }
  cp_wait<0>();
}

__device__ __forceinline__ void split_range(int n_keys, int split, int splits, int& first, int& n_tiles) {
  const int n_blocks = (n_keys + BN - 1) / BN;
  first = static_cast<int>(static_cast<long long>(split) * n_blocks / splits);
  n_tiles = static_cast<int>(static_cast<long long>(split + 1) * n_blocks / splits) - first;  // may be 0
}

// PROBE replaces the math with a checksum of every tile byte (a pipeline-only diagnostic, not attention).
template <int NT, int BYTES = STAGE>
__device__ __forceinline__ void probe_tile(const uint8_t* smem, int slot, uint4& acc) {
  const uint4* sp = reinterpret_cast<const uint4*>(smem + slot * BYTES);
#pragma unroll
  for (int c = threadIdx.x; c < BYTES / 16; c += NT) {
    const uint4 v = sp[c];
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
}

// Decode (L = 1), 4 warps: warp w owns keys 16 w .. + 15 of every tile for both KV heads. Its m16n8k16 rows are query
// heads g (KV head 0) and 8 + g (KV head 1); each head's product keeps its own rows. Operands are FP16 (E4M3 exact),
// P = f16(2^8 p); the k index of QK permutes dims: 2 t4 + (0, 1, 8, 9) is dims 4 t4 + (0, 1, 2, 3) of a 16-dim chunk.
// The warps' states merge in the drained ring at the end.
template <int STAGES, bool PROBE>
__global__ void __launch_bounds__(128, 4)
decode_partial(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ m_out, float* __restrict__ l_out, float* __restrict__ u_out, float qk_scale,
               long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
               int scaled) {
  extern __shared__ __align__(1024) uint8_t smem[];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // the producer's queries and new cache rows
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int split = blockIdx.x % splits, b = blockIdx.x / splits;
  const int n_keys = seqlens[b];
  int first, n_tiles;
  split_range(n_keys, split, splits, first, n_tiles);
  if (scaled) qk_scale *= *kscale;
  const uint32_t sbase = smem_addr(smem);
  Ring ring;
  ring.init(sbase, pt, pt_stride, b, n_keys, kc, vc, num_pages, k_stride, v_stride, tid, 3);

  uint32_t qa[4][4];  // FP16 A fragments of k-step kk (dims 16 kk .. + 15)
  {
    const uint8_t* q0 = q + (static_cast<long long>(b) * 16 + g) * 64 + 4 * t4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      e4m3x4_to_f16x2(ld32(q0 + 16 * kk), qa[kk][0], qa[kk][2]);
      e4m3x4_to_f16x2(ld32(q0 + 8 * 64 + 16 * kk), qa[kk][1], qa[kk][3]);
    }
  }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[4][2][4] = {};  // [16-dim segment][even/odd dims][c]: dims 16 seg + 4 t4 + (0..3) of rows g, g + 8
  uint4 pacc = make_uint4(0u, 0u, 0u, 0u);
  const int sw = lane & 7, k0 = 16 * warp;
  // K: matrix mi = lane / 8 of x4 number xi holds keys k0 + 8 (mi / 2) + (lane & 7), dims chunk 4 h + 2 xi + (mi & 1).
  const uint32_t k_lane = (k0 + 8 * (lane >> 4) + sw) * ROW;
  const int k_cb = (lane >> 3) & 1;
  // V (transposed): matrix mi holds keys k0 + 8 (mi & 1) + (lane & 7), dims chunk 4 h + 2 sp + (mi / 2).
  const uint32_t v_lane = (k0 + 8 * ((lane >> 3) & 1) + sw) * ROW;
  const int v_cb = lane >> 4;

  run_ring<STAGES>(ring, first, n_tiles, [&](int slot, int blk) {
    if constexpr (PROBE) {
      probe_tile<128>(smem, slot, pacc);
      return;
    }
    const uint32_t kb = sbase + slot * STAGE, vb = kb + TILE;
    float s[2][2][4] = {};  // [KV head][n8 tile: keys k0 + 8 nt ..][c]
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int xi = 0; xi < 2; ++xi) {
        uint32_t r[4];
        ldsm4(kb + k_lane + (((4 * h + 2 * xi + k_cb) ^ sw) << 4), r);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {  // n8 tile mi / 2, k-step 2 xi + (mi & 1)
          uint32_t b0, b1;
          e4m3x4_to_f16x2(r[mi], b0, b1);
          mma_f16(s[h][mi >> 1], qa[2 * xi + (mi & 1)], b0, b1);
        }
      }
    // Row g of KV head 0's product and row g + 8 of KV head 1's: keys k0 + 2 t4 + (0, 1, 8, 9).
    float xa[4] = {s[0][0][0], s[0][0][1], s[0][1][0], s[0][1][1]};
    float xb[4] = {s[1][0][2], s[1][0][3], s[1][1][2], s[1][1][3]};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      xa[e] *= qk_scale;
      xb[e] *= qk_scale;
    }
    if (blk * BN + BN > n_keys) {  // the tail tile: keys past the length
      const int n = blk * BN + k0 + 2 * t4;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (n + (e & 1) + 8 * (e >> 1) >= n_keys) xa[e] = xb[e] = -INFINITY;
    }
    const float a0 = softmax_step(xa, m0, l0), a1 = softmax_step(xb, m1, l1);
#pragma unroll
    for (int sg = 0; sg < 4; ++sg)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        o[sg][p][0] *= a0;
        o[sg][p][1] *= a0;
        o[sg][p][2] *= a1;
        o[sg][p][3] *= a1;
      }
    // P as the m16n8k16 A operand: KV head 0's rows g only, then KV head 1's rows g + 8 only.
    const uint32_t pa[2][4] = {{f16x2(xa[0], xa[1]), 0u, f16x2(xa[2], xa[3]), 0u},
                               {0u, f16x2(xb[0], xb[1]), 0u, f16x2(xb[2], xb[3])}};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int sp = 0; sp < 2; ++sp) {
        uint32_t r[4];
        ldsm4t(vb + v_lane + (((4 * h + 2 * sp + v_cb) ^ sw) << 4), r);
        // Transposed b16 pairs give a thread keys 2 t4, 2 t4 + 1 of dims 2 g, 2 g + 1; PRMT 3120 groups them per dim.
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t e0, d0, e1, d1;  // even / odd dims of segment 2 sp + hf; keys 0-7 (b0), 8-15 (b1)
          e4m3x4_to_f16x2(prmt(r[2 * hf], 0u, 0x3120u), e0, d0);
          e4m3x4_to_f16x2(prmt(r[2 * hf + 1], 0u, 0x3120u), e1, d1);
          mma_f16(o[2 * sp + hf][0], pa[h], e0, e1);
          mma_f16(o[2 * sp + hf][1], pa[h], d0, d1);
        }
      }
  });

  if constexpr (PROBE) {
    u_out[static_cast<long long>(blockIdx.x) * 128 + tid] = __int_as_float(static_cast<int>(pacc.x ^ pacc.y ^ pacc.z ^ pacc.w));
    return;
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr int WS = 16 * 64 + 32;  // floats per warp in the merge: U rows, then m, then l
  float* red = reinterpret_cast<float*>(smem);
  __syncthreads();  // every warp is done with the ring
  float* ow = red + warp * WS;
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    *reinterpret_cast<float4*>(ow + g * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][0], o[sg][1][0], o[sg][0][1], o[sg][1][1]);
    *reinterpret_cast<float4*>(ow + (g + 8) * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][2], o[sg][1][2], o[sg][0][3], o[sg][1][3]);
  }
  if (t4 == 0) {
    ow[1024 + g] = m0;
    ow[1024 + 8 + g] = m1;
    ow[1040 + g] = l0;
    ow[1040 + 8 + g] = l1;
  }
  __syncthreads();
  const int row = tid >> 3, d0 = (tid & 7) * 8;  // query head row (scratch row b * 16 + row), dims d0 .. d0 + 7
  float mw[4], mx = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    mw[w] = red[w * WS + 1024 + row];
    mx = fmaxf(mx, mw[w]);
  }
  float lsum = 0.f, acc[8] = {};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float sc = mw[w] == -INFINITY ? 0.f : ex2(mw[w] - mx);  // a warp with no live key adds nothing
    lsum += sc * red[w * WS + 1040 + row];
    const float* u = red + w * WS + row * 64 + d0;
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] += sc * u[d];
  }
  const long long at = static_cast<long long>(b * 16 + row) * splits + split;
  if ((tid & 7) == 0) {
    m_out[at] = mx;
    l_out[at] = lsum;
  }
  *reinterpret_cast<float4*>(u_out + at * 64 + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(u_out + at * 64 + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Verify (L = 8), one warpgroup CTA per (request, split, KV head h = blockIdx.x & 1): it owns head h's 64 (token j,
// query head 8 h + gq) rows, row 8 j + gq; warp w holds rows 16 w + g (token 2 w) and + 8 (token 2 w + 1). Its ring
// gathers only head h's 64-byte halves of the K and V slot rows; QK is an E4M3 WGMMA on the producer's queries (staged
// once as a 64B-swizzled [64 x 64 B] tile) and the K half tile as stored; V_h is widened to an F16 [64 keys x 64 dims]
// 128B-swizzled tile, and PV is an F16 WGMMA with P = f16(2^8 p) from registers. A split's two heads are separate
// CTAs that never wait for each other.
constexpr int HROW = 64;           // bytes per KV head half of a slot row
constexpr int HTILE = BN * HROW;   // one tensor's half tile
constexpr int HSTAGE = 2 * HTILE;  // K half tile, then V half tile
constexpr int QH_TILE = 64 * HROW, V16_TILE = 64 * ROW;

// cp.async asking L2 for the whole 128-byte block: the slot's other half is the other head CTA's copy.
__device__ __forceinline__ void cp_async16_l2(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
// Shared-memory matrix descriptor: 64B swizzle (16-byte chunk bits 4-5 ^= address bits 7-8), SBO 512 bytes (8-row
// groups of 64-byte rows), LBO 16 bytes (unused by these layouts).
__device__ __forceinline__ uint64_t sw64_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (32ull << 32) | (2ull << 62);
}

// The per-head gather ring: tile i of the CTA's split in slot i % STAGES, K half tile then V half tile; chunk c (dims
// 16 c .. + 15 of head h) of key r at r * HROW + ((c ^ ((r >> 1) & 3)) << 4), the 64B-swizzle layout (a K-major WGMMA
// operand as stored). Thread role: keys 2 kq and 2 kq + 1, chunk t & 3, both tensors.
struct HalfRing {
  static constexpr int NP = 2;
  const int* ptb;
  const uint8_t* src_k;
  const uint8_t* src_v;
  long long num_pages, k_stride, v_stride;
  uint32_t base, dst[2];
  int n_keys, kq;
  __device__ __forceinline__ void init(uint32_t sbase, const int* pt, long long pt_stride, int b, int nk,
                                       const uint8_t* kc, const uint8_t* vc, long long np, long long ks, long long vs,
                                       int t, int h) {
    kq = t >> 2;
    const int c = t & 3;
    base = sbase;
    ptb = pt + static_cast<long long>(b) * pt_stride + 2 * kq;
    src_k = kc + 64 * h + 16 * c;
    src_v = vc + 64 * h + 16 * c;
    num_pages = np;
    k_stride = ks;
    v_stride = vs;
    n_keys = nk;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = 2 * kq + i;
      dst[i] = r * HROW + ((c ^ ((r >> 1) & 3)) << 4);
    }
  }
  __device__ __forceinline__ void pages(int blk, int (&pg)[NP]) const {
    const int n = blk * BN + 2 * kq;
#pragma unroll
    for (int i = 0; i < NP; ++i) pg[i] = n + i < n_keys ? ptb[blk * BN + i] : -1;  // no table entry past the length
  }
  __device__ __forceinline__ void issue(int slot, const int (&pg)[NP]) const {
    const uint32_t kd = base + slot * HSTAGE, vd = kd + HTILE;
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const bool ok = pg[i] >= 0 && pg[i] < num_pages;  // never read outside the pool; a dead row reads as zeros
      const long long p = ok ? pg[i] : 0;
      cp_async16_l2(kd + dst[i], src_k + p * k_stride, ok ? 16u : 0u);
      cp_async16_l2(vd + dst[i], src_v + p * v_stride, ok ? 16u : 0u);
    }
  }
};

template <int STAGES, bool PROBE>
__global__ void __launch_bounds__(128, 4)
verify_partial(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ m_out, float* __restrict__ l_out, float* __restrict__ u_out, float qk_scale,
               long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
               int scaled) {
  extern __shared__ __align__(1024) uint8_t smem[];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int h = blockIdx.x & 1, split = (blockIdx.x >> 1) % splits, b = (blockIdx.x >> 1) / splits;
  const int n_keys = seqlens[b];
  int first, n_tiles;
  split_range(n_keys, split, splits, first, n_tiles);
  if (scaled) qk_scale *= *kscale;
  const uint32_t sbase = smem_addr(smem);
  const uint32_t q_tile = sbase + STAGES * HSTAGE, v16 = q_tile + QH_TILE;
  uint8_t* v16_ptr = smem + STAGES * HSTAGE + QH_TILE;
  HalfRing ring;
  ring.init(sbase, pt, pt_stride, b, n_keys, kc, vc, num_pages, k_stride, v_stride, tid, h);

  // Stage the queries: tile row r = 8 j + gq holds query head 8 h + gq of token j (64B swizzle).
  {
    const int r = tid >> 1;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = 2 * (tid & 1) + i;
      const uint4 v = *reinterpret_cast<const uint4*>(
          q + ((static_cast<long long>(b) * 8 + (r >> 3)) * 16 + 8 * h + (r & 7)) * 64 + 16 * c);
      *reinterpret_cast<uint4*>(smem + STAGES * HSTAGE + r * HROW + ((c ^ ((r >> 1) & 3)) << 4)) = v;
    }
  }
  const uint64_t q_desc = sw64_desc(q_tile), v_desc = sw128_desc(v16);
  // Scratch rows and causal limits of this thread's rows 16 w + g (token 2 w) and + 8 (token 2 w + 1).
  const int grow0 = (b * 8 + 2 * w) * 16 + 8 * h + g, grow1 = grow0 + 16;
  const int lim0 = n_keys - 7 + 2 * w, lim1 = lim0 + 1;  // token j attends keys n < n_keys - L + 1 + j
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[32] = {};  // m64n64 D: o[4 j + c] is row 16 w + g + 8 (c / 2), dim 8 j + 2 t4 + (c & 1)
  uint4 pacc = make_uint4(0u, 0u, 0u, 0u);
  // V widening role: key vr, dims 32 vh .. + 31 of head h (ring chunks 2 vh + (0, 1); F16 chunks 4 vh .. + 3).
  const int vr = tid >> 1, vh = tid & 1;

  run_ring<STAGES>(ring, first, n_tiles, [&](int slot, int blk) {
    if constexpr (PROBE) {
      probe_tile<128, HSTAGE>(smem, slot, pacc);
      return;
    }
    const uint8_t* vt = smem + slot * HSTAGE + HTILE;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 x = *reinterpret_cast<const uint4*>(vt + vr * HROW + (((2 * vh + i) ^ ((vr >> 1) & 3)) << 4));
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int k = 0; k < 2; ++k) {  // F16 chunk 4 vh + 2 i + k: 8 dims from xw[2 k], xw[2 k + 1]
        uint4 y;
        e4m3x4_to_f16x2(xw[2 * k], y.x, y.y);
        e4m3x4_to_f16x2(xw[2 * k + 1], y.z, y.w);
        *reinterpret_cast<uint4*>(v16_ptr + vr * ROW + (((4 * vh + 2 * i + k) ^ (vr & 7)) << 4)) = y;
      }
    }
    float s[32] = {};
    wg_qk(s, q_desc, sw64_desc(sbase + slot * HSTAGE));
#pragma unroll
    for (int e = 0; e < 32; ++e) s[e] *= qk_scale;
    float xa[16], xb[16];  // rows 0 / 1 of the thread: keys 8 j + 2 t4 + (0, 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xa[2 * j] = s[4 * j];
      xa[2 * j + 1] = s[4 * j + 1];
      xb[2 * j] = s[4 * j + 2];
      xb[2 * j + 1] = s[4 * j + 3];
    }
    if (blk * BN + BN > n_keys - 7) {  // a tile holding the block's own keys or the tail
      const int n = blk * BN + 2 * t4;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int ne = n + 8 * (e >> 1) + (e & 1);
        if (ne >= lim0) xa[e] = -INFINITY;
        if (ne >= lim1) xb[e] = -INFINITY;
      }
    }
    const float a0 = softmax_step(xa, m0, l0), a1 = softmax_step(xb, m1, l1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[4 * j] *= a0;
      o[4 * j + 1] *= a0;
      o[4 * j + 2] *= a1;
      o[4 * j + 3] *= a1;
    }
    uint32_t pa[16];  // k-step ks (keys 16 ks .. + 15): rows 0 / 1, keys 2 t4 + (0, 1) and + 8
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pa[4 * ks] = f16x2(xa[4 * ks], xa[4 * ks + 1]);
      pa[4 * ks + 1] = f16x2(xb[4 * ks], xb[4 * ks + 1]);
      pa[4 * ks + 2] = f16x2(xa[4 * ks + 2], xa[4 * ks + 3]);
      pa[4 * ks + 3] = f16x2(xb[4 * ks + 2], xb[4 * ks + 3]);
    }
    fence_async_smem();
    __syncthreads();  // the CTA's F16 V tile is complete and visible to its WGMMAs
    wg_pv(o, pa, v_desc);
  });

  if constexpr (PROBE) {
    u_out[static_cast<long long>(blockIdx.x) * 128 + tid] = __int_as_float(static_cast<int>(pacc.x ^ pacc.y ^ pacc.z ^ pacc.w));
    return;
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const long long at0 = static_cast<long long>(grow0) * splits + split, at1 = static_cast<long long>(grow1) * splits + split;
  if (t4 == 0) {
    m_out[at0] = m0;
    l_out[at0] = l0;
    m_out[at1] = m1;
    l_out[at1] = l1;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<float2*>(u_out + at0 * 64 + 8 * j + 2 * t4) = make_float2(o[4 * j], o[4 * j + 1]);
    *reinterpret_cast<float2*>(u_out + at1 * 64 + 8 * j + 2 * t4) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
}

}  // namespace okc_fv

#include <stdexcept>
#include <string>

static void okc_fv_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("okc_fullctx ") + what + ": " + cudaGetErrorString(err));
}

using okc_fv_kernel_t = void (*)(const uint8_t*, const uint8_t*, const uint8_t*, const int*, const int*, const float*,
                                 float*, float*, float*, float, long long, long long, long long, long long, int, int);

template <int L, int S, bool P>
static okc_fv_kernel_t okc_fv_kernel() {
  if constexpr (L == 1) return okc_fv::decode_partial<S, P>;
  else return okc_fv::verify_partial<S, P>;
}
template <int L, int S>
static constexpr int okc_fv_smem() {
  return L == 1 ? S * okc_fv::STAGE : S * okc_fv::HSTAGE + okc_fv::QH_TILE + okc_fv::V16_TILE;
}

template <int L, int S, bool P>
static int okc_fv_configure() {
  const int smem = okc_fv_smem<L, S>(), threads = 128;
  okc_fv_check(cudaFuncSetAttribute(okc_fv_kernel<L, S, P>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
               "smem attribute");
  okc_fv_check(cudaFuncSetAttribute(okc_fv_kernel<L, S, P>(), cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared), "carveout attribute");
  int blocks = 0;
  okc_fv_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, okc_fv_kernel<L, S, P>(), threads, smem),
               "occupancy");
  return blocks;
}

template <int L, int S, bool P>
static void okc_fv_launch_t(int64_t grid, const uint8_t* q, const uint8_t* k, const uint8_t* v, const int* pt,
                            const int* seqlens, const float* kscale, float* m, float* l, float* u, float qk_scale,
                            long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
                            int scaled, bool pdl, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = okc_fv_smem<L, S>();
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  okc_fv_check(cudaLaunchKernelEx(&cfg, okc_fv_kernel<L, S, P>(), q, k, v, pt, seqlens, kscale, m, l, u, qk_scale,
                                  num_pages, pt_stride, k_stride, v_stride, splits, scaled),
               "launch");
}

// The production pair; OKC_FV_SWEEP adds the ring depths and pipeline probes a diagnostic may time.
#define OKC_FV_CONFIGS(X) X(1, 3, false) X(8, 4, false)
#ifdef OKC_FV_SWEEP
#define OKC_FV_EXTRA(X) X(1, 4, false) X(8, 3, false) X(8, 5, false) X(1, 3, true) X(1, 4, true) X(8, 3, true) \
  X(8, 4, true) X(8, 5, true)
#else
#define OKC_FV_EXTRA(X)
#endif

int64_t okc_fullctx_init() {
  int64_t packed = 0;  // occupancy of the production pair: decode in the low byte, verify in the next
#define OKC_FV_INIT(L, S, P)                                                         \
  {                                                                                  \
    const int bl = okc_fv_configure<L, S, P>();                                      \
    if (!P && S == (L == 1 ? 3 : 4)) packed |= static_cast<int64_t>(bl) << (L == 1 ? 0 : 8); \
  }
  OKC_FV_CONFIGS(OKC_FV_INIT)
  OKC_FV_EXTRA(OKC_FV_INIT)
#undef OKC_FV_INIT
  return packed;
}

void okc_fullctx_launch(int64_t q_len, int64_t stages, int64_t probe, int64_t q, int64_t k, int64_t v, int64_t pt,
                        int64_t seqlens, int64_t kscale, int64_t m, int64_t l, int64_t u, double qk_scale,
                        int64_t num_pages, int64_t pt_stride, int64_t k_stride, int64_t v_stride, int64_t batch,
                        int64_t splits, int64_t scaled, int64_t pdl, int64_t stream) {
  if (batch < 1 || batch > 32 || splits < 1 || splits > 128 || (splits & (splits - 1)) || num_pages < 1)
    throw std::runtime_error("okc_fullctx: bad launch shape");
  if (((k | v) & 15) || ((k_stride | v_stride) & 15) || k_stride < 128 || v_stride < 128 || (q & 15))
    throw std::runtime_error("okc_fullctx: cache rows must be 16-byte aligned 128-byte slots");
#define OKC_FV_CASE(L, S, P)                                                                                       \
  if (q_len == L && stages == S && (probe != 0) == P) {                                                            \
    okc_fv_launch_t<L, S, P>(batch * splits * (L == 1 ? 1 : 2), reinterpret_cast<const uint8_t*>(q),            \
                             reinterpret_cast<const uint8_t*>(k),                                                  \
                             reinterpret_cast<const uint8_t*>(v), reinterpret_cast<const int*>(pt),                \
                             reinterpret_cast<const int*>(seqlens), reinterpret_cast<const float*>(kscale),        \
                             reinterpret_cast<float*>(m), reinterpret_cast<float*>(l), reinterpret_cast<float*>(u), \
                             static_cast<float>(qk_scale), num_pages, pt_stride, k_stride, v_stride,               \
                             static_cast<int>(splits), static_cast<int>(scaled), pdl != 0,                         \
                             reinterpret_cast<cudaStream_t>(stream));                                              \
    return;                                                                                                        \
  }
  OKC_FV_CONFIGS(OKC_FV_CASE)
  OKC_FV_EXTRA(OKC_FV_CASE)
#undef OKC_FV_CASE
  throw std::runtime_error("okc_fullctx: no such configuration");
}
"""
_FV14_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
int64_t okc_fullctx_init();
void okc_fullctx_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, double, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &okc_fullctx_init);
  m.def("launch", &okc_fullctx_launch);
}
"""


def _fullctx14_ext():
    """attn-r25 s128's f14 build (1a942c5f's _FV_CUDA / _FV_CPP, kept byte for byte), built once per process for batch-1
    verify, the only shape r25 measured on it; load_inline names it by its sources' hash, apart from f18's build."""
    ext = _FULLCTX.get("ext14")
    if ext is None:
        from torch.utils.cpp_extension import load_inline

        tag = hashlib.sha256((_FV14_CUDA + _FV14_CPP).encode()).hexdigest()[:16]
        ext = load_inline(name=f"okc_fullctx_{tag}", cpp_sources=_FV14_CPP, cuda_sources=_FV14_CUDA,
                          no_implicit_headers=True, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                          extra_cflags=["-O2"])
        occupancy = int(ext.init())
        assert (occupancy & 0xFF) >= FULLCTX_CTAS_PER_SM and (occupancy >> 8) >= FULLCTX_CTAS_PER_SM, occupancy
        _FULLCTX["ext14"] = ext
    return ext


def _fullctx_supported(cfg, data):
    """Full-context TP8 layers at batches 2-32 and batch-1 verify (attn-r25 s128 measured faster at verify1-full only),
    page size 1, q_len in FULLCTX_Q_LENS, slots of 2 x 64 contiguous E4M3 at 16-byte aligned addresses (the CUDA
    partial's whole-row copies)."""
    k, v, pt = data["k_cache"], data["v_cache"], data["page_table"]
    return (cfg["window"] == 0 and (2 <= cfg["batch"] <= 32 or (cfg["batch"] == 1 and cfg["q_len"] == 8))
            and cfg["q_len"] in FULLCTX_Q_LENS
            and (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == (16, 2, 64)
            and k.dtype == FP8 and v.dtype == FP8 and k.shape == v.shape and k.shape[1] == 1
            and k.stride()[2:] == (64, 1) and v.stride()[2:] == (64, 1)
            and k.stride(0) % 16 == 0 and v.stride(0) % 16 == 0 and k.data_ptr() % 16 == 0
            and v.data_ptr() % 16 == 0 and pt.dtype == torch.int32 and pt.stride(1) == 1
            and data["cache_seqlens"].dtype == torch.int32)


def _fullctx_splits(batch, device, q_len=8):
    """Splits per request: the largest power of two up to 128 whose CTAs (decode: one per split; verify: one per split
    and KV head) fit FULLCTX_CTAS_PER_SM per SM."""
    sms = _FULLCTX.get("sms")
    if sms is None:
        sms = _FULLCTX["sms"] = torch.cuda.get_device_properties(device).multi_processor_count
    per_split = 1 if q_len == 1 else 2
    splits = 1
    while splits < MAX_SPLITS and 2 * splits * batch * per_split <= FULLCTX_CTAS_PER_SM * sms:
        splits *= 2
    return splits


def _fullctx_attention(qkv, gate, data, cfg):
    """Gated, normalized BF16 output [T, Hq*d] of a full-context layer at batches 2-32: A1's producer, the okc_fv
    partial over every cached key and the block's own (causal) keys, and s04's fused combine."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, d = cfg["num_q_heads"], cfg["head_dim"]
    k_cache, v_cache, page_table = data["k_cache"], data["v_cache"], data["page_table"]
    seqlens = data["cache_seqlens"].contiguous()
    q = _store_qkv(qkv, data, cfg)
    ext = _fullctx14_ext() if batch == 1 else _fullctx_ext()  # attn-r25 s128: batch-1 verify on its measured f14 build
    splits = _fullctx_splits(batch, qkv.device, length)
    rows = batch * length * hq
    m = torch.empty((rows, splits), dtype=torch.float32, device=qkv.device)
    l = torch.empty_like(m)
    u = torch.empty((rows, splits, d), dtype=torch.float32, device=qkv.device)
    scaled = cfg["kv_scale"] != 1.0
    use_pdl = is_arch_support_pdl()
    ext.launch(length, FULLCTX_STAGES[length], 0, q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
               page_table.data_ptr(), seqlens.data_ptr(), data["k_scale"].data_ptr(), m.data_ptr(), l.data_ptr(),
               u.data_ptr(), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, k_cache.shape[0], page_table.stride(0),
               k_cache.stride(0), v_cache.stride(0), batch, splits, int(scaled), int(use_pdl),
               torch.cuda.current_stream().cuda_stream)
    pdl = {"USE_PDL": True, "launch_pdl": True} if use_pdl else {}
    out = torch.empty((batch * length, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _split_kv_combine_kernel[(rows,)](m, l, u, data["v_scale"], gate, out, gate.stride(0), RMS_EPS, NUM_Q_HEADS=hq,
                                      SPLITS=splits, D=d, SCALED=scaled, num_warps=4, **pdl)
    return out



def _sv_attention(qkv, gate, data, cfg):
    """sv: a sliding-window verify layer at SV_SHAPES on okc_fv's verify kernel (f21's per-head math) over each
    request's window (okc_fw's window range and masks; the window rides in `scaled`'s upper bits): A1's producer, the
    partial at SV_SPLITS, and okc_fw's one-warp combine."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, d = cfg["num_q_heads"], cfg["head_dim"]
    k_cache, v_cache, page_table = data["k_cache"], data["v_cache"], data["page_table"]
    seqlens = data["cache_seqlens"].contiguous()
    q = _store_qkv(qkv, data, cfg)
    ext = _fullctx_ext()
    splits = SV_SPLITS[batch]
    rows = batch * length * hq
    m = torch.empty((rows, splits), dtype=torch.float32, device=qkv.device)
    l = torch.empty_like(m)
    u = torch.empty((rows, splits, d), dtype=torch.float32, device=qkv.device)
    scaled = cfg["kv_scale"] != 1.0
    use_pdl = is_arch_support_pdl()
    ext.launch(length, FULLCTX_STAGES[length], 0, q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
               page_table.data_ptr(), seqlens.data_ptr(), data["k_scale"].data_ptr(), m.data_ptr(), l.data_ptr(),
               u.data_ptr(), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, k_cache.shape[0], page_table.stride(0),
               k_cache.stride(0), v_cache.stride(0), batch, splits, int(scaled) | cfg["window"] << 1, int(use_pdl),
               torch.cuda.current_stream().cuda_stream)
    pdl = {"USE_PDL": True, "launch_pdl": True} if use_pdl else {}
    out = torch.empty((batch * length, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _split_kv_combine_kernel[(rows,)](m, l, u, data["v_scale"], gate, out, gate.stride(0), RMS_EPS, NUM_Q_HEADS=hq,
                                      SPLITS=splits, D=d, SCALED=scaled, num_warps=FW_COMBINE_WARPS, **pdl)
    return out


# Sliding-window layers at FW_SHAPES: okc_fw, f01's partial kernels with attn-r22's wait placement and a window
# (attn-r23 c2's source verbatim, generated from s01's f01 by research/sliding-window-cpu/make_sweep_fw_window.py),
# built with load_inline.
_FW_CUDA = r"""
// okc_fw (rental sweep): attn-r22's okc_b1 kernels (below) for sliding-window layers: a `window` argument (0: full
// context) limits each request's tiles to its window's, keys max(n_keys - L + 1 - window, 0) .. n_keys - 1, split
// like f01's (window_range), and masks the keys before a row's window (token j attends keys n_keys - L + j - window
// + 1 .. n_keys - L + j). The new rows' tiles, the PDL wait and the math are okc_b1's.
// okc_b1 (rental sweep): f01's split-KV partials for batch-1 full-context layers, with the PDL wait after the ring
// prologue (run_ring_pw): the sequence length, the prologue's page indices and the copies of the split's leading tiles
// that hold none of the block's new rows (keys n_keys - L .. n_keys - 1, the only cache rows the producer writes) are
// issued while the producer runs; queries and every other copy follow the wait. Otherwise f01's kernels:
// Split-KV partials of full-context attention at batch 2-32: 16 query heads over 2 KV heads, head dim 64, page size
// 1, one 128-byte slot per token (2 KV heads x 64 E4M3). One CTA per (request, split) covers both KV heads.
#include <cuda_runtime.h>
#include <cstdint>

namespace okc_fw {

constexpr int BN = 64;           // keys per tile
constexpr int ROW = 128;         // bytes per slot row (and per 128B-swizzle row)
constexpr int TILE = BN * ROW;   // one tensor's tile
constexpr int STAGE = 2 * TILE;  // K tile, then V tile

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// Generic-proxy shared writes (cp.async, st.shared) become visible to WGMMA (async proxy) reads after this fence and a
// barrier.
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Bytes (b0, b1) and (b2, b3) of x, E4M3, to two f16x2 words (b0 -> lo.low, b1 -> lo.high, b2 -> hi.low, ...): exact.
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// One query row's online softmax over this thread's N logits of the tile (the row's other logits are held by lanes
// t4 ^ 1, t4 ^ 2): x becomes p = exp2(x - (m - 8)); returns the rescale factor of the row's previous state.
template <int N>
__device__ __forceinline__ float softmax_step(float (&x)[N], float& m, float& l) {
  float mx = x[0];
#pragma unroll
  for (int e = 1; e < N; ++e) mx = fmaxf(mx, x[e]);
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float m_new = fmaxf(m, mx);
  const float m_safe = m_new == -INFINITY ? 0.f : m_new;  // no key yet: no -inf - -inf
  const float alpha = ex2(m - m_safe);
  const float mo = m_safe - 8.f;
  float sum = 0.f;
#pragma unroll
  for (int e = 0; e < N; ++e) {
    x[e] = ex2(x[e] - mo);
    sum += x[e];
  }
  l = l * alpha + sum;
  m = m_new;
  return alpha;
}

#define OKC_D32 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " \
                "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"
#define OKC_D32_IO(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), \
  "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),             \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

// Shared-memory matrix descriptor: 128B swizzle, SBO 1024 bytes (8-row groups), LBO 16 bytes (unused by these layouts).
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// d[64 x 64] = Q_h[64 x 64] K_h^T: two E4M3 m64n64k32 WGMMAs from 128B-swizzled K-major tiles (descriptors of dims
// 0-31; + 2 descriptor units is + 32 bytes, dims 32-63). Fence, issue, commit and wait in one asm: no accumulator
// register is touched while a WGMMA is outstanding.
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t qd, uint64_t kd) {
  asm volatile(
      "{\n.reg .pred z, a;\nsetp.ne.b32 z, 0, 0;\nsetp.ne.b32 a, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " OKC_D32 ", %32, %33, z, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " OKC_D32 ", %34, %35, a, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D32_IO(d)
      : "l"(qd), "l"(kd), "l"(qd + 2), "l"(kd + 2)
      : "memory");
}
// d[64 x 64] += P[64 x 64 keys] V_h: four F16 m64n64k16 WGMMAs, P from registers (a[4 ks .. 4 ks + 3] for keys
// 16 ks .. + 15), V_h from a 128B-swizzled MN-major F16 tile (vd: keys 0-15; + 128 descriptor units = + 2048 bytes).
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[16], uint64_t vd) {
  asm volatile(
      "{\n.reg .pred a;\nsetp.ne.b32 a, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%32, %33, %34, %35}, %48, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%36, %37, %38, %39}, %49, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%40, %41, %42, %43}, %50, a, 1, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " OKC_D32 ", {%44, %45, %46, %47}, %51, a, 1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : OKC_D32_IO(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(a[8]), "r"(a[9]),
        "r"(a[10]), "r"(a[11]), "r"(a[12]), "r"(a[13]), "r"(a[14]), "r"(a[15]), "l"(vd), "l"(vd + 128),
        "l"(vd + 256), "l"(vd + 384)
      : "memory");
}

// The K/V gather ring shared by both kernels: tile i of the CTA's split lives in slot i % STAGES; chunk c (16 bytes)
// of row r at r * ROW + ((c ^ (r & 7)) << 4), the 128B-swizzle layout (conflict-free copies and ldmatrix, and a
// K-major WGMMA operand as stored). Thread role: rows 4 cq .. 4 cq + 3, chunk cc; COPY selects K (1), V (2) or both.
struct Ring {
  const int* ptb;
  const uint8_t* src_k;
  const uint8_t* src_v;
  long long num_pages, k_stride, v_stride;
  uint32_t base, dst[4];
  int n_keys, cq, copy;
  __device__ __forceinline__ void init(uint32_t sbase, const int* pt, long long pt_stride, int b, int nk,
                                       const uint8_t* kc, const uint8_t* vc, long long np, long long ks, long long vs,
                                       int t, int what) {
    cq = t >> 3;
    const int cc = t & 7;
    base = sbase;
    ptb = pt + static_cast<long long>(b) * pt_stride + 4 * cq;
    src_k = kc + cc * 16;
    src_v = vc + cc * 16;
    num_pages = np;
    k_stride = ks;
    v_stride = vs;
    n_keys = nk;
    copy = what;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 4 * cq + i;
      dst[i] = r * ROW + ((cc ^ (r & 7)) << 4);
    }
  }
  __device__ __forceinline__ void pages(int blk, int (&pg)[4]) const {
    const int n = blk * BN + 4 * cq;
#pragma unroll
    for (int i = 0; i < 4; ++i) pg[i] = n + i < n_keys ? ptb[blk * BN + i] : -1;  // no table entry past the length
  }
  __device__ __forceinline__ void issue(int slot, const int (&pg)[4]) const {
    const uint32_t kd = base + slot * STAGE, vd = kd + TILE;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool ok = pg[i] >= 0 && pg[i] < num_pages;  // never read outside the pool; a dead row reads as zeros
      const long long p = ok ? pg[i] : 0;
      if (copy & 1) cp_async16(kd + dst[i], src_k + p * k_stride, ok ? 16u : 0u);
      if (copy & 2) cp_async16(vd + dst[i], src_v + p * v_stride, ok ? 16u : 0u);
    }
  }
};

// Multistage driver: copies of tile it + STAGES - 1 are issued before tile it's math, page indices two tiles before
// their copies. body(slot, blk) runs once per tile with the tile landed and published to every thread (and to WGMMA).
template <int STAGES, class Body>
__device__ __forceinline__ void run_ring(const Ring& ring, int first, int n_tiles, Body&& body) {
  int pro[STAGES - 1][4], pga[4] = {}, pgb[4] = {};  // F1: defined before the unconditional shift
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < n_tiles) ring.pages(first + s, pro[s]);
  if (STAGES - 1 < n_tiles) ring.pages(first + STAGES - 1, pga);
  if (STAGES < n_tiles) ring.pages(first + STAGES, pgb);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < n_tiles) ring.issue(s, pro[s]);
    cp_commit();
  }
  int slot = 0;
#pragma unroll 1
  for (int it = 0; it < n_tiles; ++it) {
    cp_wait<STAGES - 2>();  // this thread's copies of tile it
    fence_async_smem();
    __syncthreads();  // everyone's; and every warp is done with tile it - 1, whose slot is refilled next
    const int nx = it + STAGES - 1;
    if (nx < n_tiles) ring.issue(slot == 0 ? STAGES - 1 : slot - 1, pga);
    cp_commit();
#pragma unroll
    for (int i = 0; i < 4; ++i) pga[i] = pgb[i];
    if (nx + 2 < n_tiles) ring.pages(first + nx + 2, pgb);
    body(slot, first + it);
    slot = slot == STAGES - 1 ? 0 : slot + 1;
  }
  cp_wait<0>();
}

// run_ring with the PDL wait (the producer's queries and new rows) inside its prologue: the split's first `safe` tiles
// hold no new row, so their copies are issued before the wait, which precedes the first copy of any later tile (the
// page table is not written by the producer: every page index may be read before it). after() runs once, after the
// wait and the prologue; the loop is run_ring's.
template <int STAGES, class After, class Body>
__device__ __forceinline__ void run_ring_pw(const Ring& ring, int first, int n_tiles, int safe, After&& after,
                                            Body&& body) {
  int pro[STAGES - 1][4], pga[4] = {}, pgb[4] = {};  // F1: defined before the unconditional shift
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < n_tiles) ring.pages(first + s, pro[s]);
  if (STAGES - 1 < n_tiles) ring.pages(first + STAGES - 1, pga);
  if (STAGES < n_tiles) ring.pages(first + STAGES, pgb);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s == safe) pdl_wait();  // CTA-uniform; at most once
    if (s < n_tiles) ring.issue(s, pro[s]);
    cp_commit();
  }
  if (safe >= STAGES - 1) pdl_wait();
  pdl_trigger();  // the combine waits for this grid before reading its partials
  after();
  int slot = 0;
#pragma unroll 1
  for (int it = 0; it < n_tiles; ++it) {
    cp_wait<STAGES - 2>();  // this thread's copies of tile it
    fence_async_smem();
    __syncthreads();  // everyone's; and every warp is done with tile it - 1, whose slot is refilled next
    const int nx = it + STAGES - 1;
    if (nx < n_tiles) ring.issue(slot == 0 ? STAGES - 1 : slot - 1, pga);
    cp_commit();
#pragma unroll
    for (int i = 0; i < 4; ++i) pga[i] = pgb[i];
    if (nx + 2 < n_tiles) ring.pages(first + nx + 2, pgb);
    body(slot, first + it);
    slot = slot == STAGES - 1 ? 0 : slot + 1;
  }
  cp_wait<0>();
}

__device__ __forceinline__ void split_range(int n_keys, int split, int splits, int& first, int& n_tiles) {
  const int n_blocks = (n_keys + BN - 1) / BN;
  first = static_cast<int>(static_cast<long long>(split) * n_blocks / splits);
  n_tiles = static_cast<int>(static_cast<long long>(split + 1) * n_blocks / splits) - first;  // may be 0
}
// okc_fw: split_range over the tiles of keys lo .. n_keys - 1 (lo = 0: split_range).
__device__ __forceinline__ void window_range(int n_keys, int lo, int split, int splits, int& first, int& n_tiles) {
  const int lo_blk = lo / BN, n_blocks = (n_keys + BN - 1) / BN - lo_blk;
  first = lo_blk + static_cast<int>(static_cast<long long>(split) * n_blocks / splits);
  n_tiles = lo_blk + static_cast<int>(static_cast<long long>(split + 1) * n_blocks / splits) - first;  // may be 0
}

// PROBE replaces the math with a checksum of every tile byte (a pipeline-only diagnostic, not attention).
template <int NT>
__device__ __forceinline__ void probe_tile(const uint8_t* smem, int slot, uint4& acc) {
  const uint4* sp = reinterpret_cast<const uint4*>(smem + slot * STAGE);
#pragma unroll
  for (int c = threadIdx.x; c < STAGE / 16; c += NT) {
    const uint4 v = sp[c];
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
}

// Decode (L = 1), 4 warps: warp w owns keys 16 w .. + 15 of every tile for both KV heads. Its m16n8k16 rows are query
// heads g (KV head 0) and 8 + g (KV head 1); each head's product keeps its own rows. Operands are FP16 (E4M3 exact),
// P = f16(2^8 p); the k index of QK permutes dims: 2 t4 + (0, 1, 8, 9) is dims 4 t4 + (0, 1, 2, 3) of a 16-dim chunk.
// The warps' states merge in the drained ring at the end.
template <int STAGES, bool PROBE>
__global__ void __launch_bounds__(128, 3)
decode_partial(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ m_out, float* __restrict__ l_out, float* __restrict__ u_out, float qk_scale,
               long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
               int scaled, int window) {
  extern __shared__ __align__(1024) uint8_t smem[];
  // okc_b1: the PDL wait is in run_ring_pw's prologue
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int split = blockIdx.x % splits, b = blockIdx.x / splits;
  const int n_keys = seqlens[b];
  const int lo = window > 0 ? max(n_keys - window, 0) : 0;  // the window's first key (0: full context)
  int first, n_tiles;
  window_range(n_keys, lo, split, splits, first, n_tiles);
  if (scaled) qk_scale *= *kscale;
  const uint32_t sbase = smem_addr(smem);
  Ring ring;
  ring.init(sbase, pt, pt_stride, b, n_keys, kc, vc, num_pages, k_stride, v_stride, tid, 3);

  uint32_t qa[4][4];  // FP16 A fragments of k-step kk (dims 16 kk .. + 15): the producer's, after the PDL wait
  const auto load_q = [&] {
    const uint8_t* q0 = q + (static_cast<long long>(b) * 16 + g) * 64 + 4 * t4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      e4m3x4_to_f16x2(ld32(q0 + 16 * kk), qa[kk][0], qa[kk][2]);
      e4m3x4_to_f16x2(ld32(q0 + 8 * 64 + 16 * kk), qa[kk][1], qa[kk][3]);
    }
  };
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[4][2][4] = {};  // [16-dim segment][even/odd dims][c]: dims 16 seg + 4 t4 + (0..3) of rows g, g + 8
  uint4 pacc = make_uint4(0u, 0u, 0u, 0u);
  const int sw = lane & 7, k0 = 16 * warp;
  // K: matrix mi = lane / 8 of x4 number xi holds keys k0 + 8 (mi / 2) + (lane & 7), dims chunk 4 h + 2 xi + (mi & 1).
  const uint32_t k_lane = (k0 + 8 * (lane >> 4) + sw) * ROW;
  const int k_cb = (lane >> 3) & 1;
  // V (transposed): matrix mi holds keys k0 + 8 (mi & 1) + (lane & 7), dims chunk 4 h + 2 sp + (mi / 2).
  const uint32_t v_lane = (k0 + 8 * ((lane >> 3) & 1) + sw) * ROW;
  const int v_cb = lane >> 4;
  // The producer writes key n_keys - 1's row: tiles below (n_keys - 1) / BN hold none of it.
  const int safe = min(max((n_keys - 1) / BN - first, 0), n_tiles);

  run_ring_pw<STAGES>(ring, first, n_tiles, safe, load_q, [&](int slot, int blk) {
    if constexpr (PROBE) {
      probe_tile<128>(smem, slot, pacc);
      return;
    }
    const uint32_t kb = sbase + slot * STAGE, vb = kb + TILE;
    float s[2][2][4] = {};  // [KV head][n8 tile: keys k0 + 8 nt ..][c]
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int xi = 0; xi < 2; ++xi) {
        uint32_t r[4];
        ldsm4(kb + k_lane + (((4 * h + 2 * xi + k_cb) ^ sw) << 4), r);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {  // n8 tile mi / 2, k-step 2 xi + (mi & 1)
          uint32_t b0, b1;
          e4m3x4_to_f16x2(r[mi], b0, b1);
          mma_f16(s[h][mi >> 1], qa[2 * xi + (mi & 1)], b0, b1);
        }
      }
    // Row g of KV head 0's product and row g + 8 of KV head 1's: keys k0 + 2 t4 + (0, 1, 8, 9).
    float xa[4] = {s[0][0][0], s[0][0][1], s[0][1][0], s[0][1][1]};
    float xb[4] = {s[1][0][2], s[1][0][3], s[1][1][2], s[1][1][3]};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      xa[e] *= qk_scale;
      xb[e] *= qk_scale;
    }
    if (blk * BN + BN > n_keys) {  // the tail tile: keys past the length
      const int n = blk * BN + k0 + 2 * t4;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (n + (e & 1) + 8 * (e >> 1) >= n_keys) xa[e] = xb[e] = -INFINITY;
    }
    if (blk * BN < lo) {  // okc_fw: the window's first tile, keys before the window
      const int n = blk * BN + k0 + 2 * t4;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (n + (e & 1) + 8 * (e >> 1) < lo) xa[e] = xb[e] = -INFINITY;
    }
    const float a0 = softmax_step(xa, m0, l0), a1 = softmax_step(xb, m1, l1);
#pragma unroll
    for (int sg = 0; sg < 4; ++sg)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        o[sg][p][0] *= a0;
        o[sg][p][1] *= a0;
        o[sg][p][2] *= a1;
        o[sg][p][3] *= a1;
      }
    // P as the m16n8k16 A operand: KV head 0's rows g only, then KV head 1's rows g + 8 only.
    const uint32_t pa[2][4] = {{f16x2(xa[0], xa[1]), 0u, f16x2(xa[2], xa[3]), 0u},
                               {0u, f16x2(xb[0], xb[1]), 0u, f16x2(xb[2], xb[3])}};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int sp = 0; sp < 2; ++sp) {
        uint32_t r[4];
        ldsm4t(vb + v_lane + (((4 * h + 2 * sp + v_cb) ^ sw) << 4), r);
        // Transposed b16 pairs give a thread keys 2 t4, 2 t4 + 1 of dims 2 g, 2 g + 1; PRMT 3120 groups them per dim.
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t e0, d0, e1, d1;  // even / odd dims of segment 2 sp + hf; keys 0-7 (b0), 8-15 (b1)
          e4m3x4_to_f16x2(prmt(r[2 * hf], 0u, 0x3120u), e0, d0);
          e4m3x4_to_f16x2(prmt(r[2 * hf + 1], 0u, 0x3120u), e1, d1);
          mma_f16(o[2 * sp + hf][0], pa[h], e0, e1);
          mma_f16(o[2 * sp + hf][1], pa[h], d0, d1);
        }
      }
  });

  if constexpr (PROBE) {
    u_out[static_cast<long long>(blockIdx.x) * 128 + tid] = __int_as_float(static_cast<int>(pacc.x ^ pacc.y ^ pacc.z ^ pacc.w));
    return;
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr int WS = 16 * 64 + 32;  // floats per warp in the merge: U rows, then m, then l
  float* red = reinterpret_cast<float*>(smem);
  __syncthreads();  // every warp is done with the ring
  float* ow = red + warp * WS;
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    *reinterpret_cast<float4*>(ow + g * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][0], o[sg][1][0], o[sg][0][1], o[sg][1][1]);
    *reinterpret_cast<float4*>(ow + (g + 8) * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][2], o[sg][1][2], o[sg][0][3], o[sg][1][3]);
  }
  if (t4 == 0) {
    ow[1024 + g] = m0;
    ow[1024 + 8 + g] = m1;
    ow[1040 + g] = l0;
    ow[1040 + 8 + g] = l1;
  }
  __syncthreads();
  const int row = tid >> 3, d0 = (tid & 7) * 8;  // query head row (scratch row b * 16 + row), dims d0 .. d0 + 7
  float mw[4], mx = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    mw[w] = red[w * WS + 1024 + row];
    mx = fmaxf(mx, mw[w]);
  }
  float lsum = 0.f, acc[8] = {};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float sc = mw[w] == -INFINITY ? 0.f : ex2(mw[w] - mx);  // a warp with no live key adds nothing
    lsum += sc * red[w * WS + 1040 + row];
    const float* u = red + w * WS + row * 64 + d0;
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] += sc * u[d];
  }
  const long long at = static_cast<long long>(b * 16 + row) * splits + split;
  if ((tid & 7) == 0) {
    m_out[at] = mx;
    l_out[at] = lsum;
  }
  *reinterpret_cast<float4*>(u_out + at * 64 + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(u_out + at * 64 + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Verify (L = 8), 2 warpgroups: warpgroup h owns KV head h and its 64 (token j, query head 8 h + gq) rows, row
// 8 j + gq; warp w of it holds rows 16 w + g (token 2 w) and + 8 (token 2 w + 1). QK is an E4M3 WGMMA on the
// producer's queries (staged once as a 128B-swizzled [64 x 128 B] tile, KV head h at byte 64 h) and the ring's K tile
// as stored; V_h is widened to an F16 [64 keys x 64 dims] 128B-swizzled tile per warpgroup, and PV is an F16 WGMMA
// with P = f16(2^8 p) from registers.
constexpr int Q_TILE = 64 * ROW, V16_TILE = 64 * ROW;
template <int STAGES, bool PROBE>
__global__ void __launch_bounds__(256, 2)
verify_partial(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ m_out, float* __restrict__ l_out, float* __restrict__ u_out, float qk_scale,
               long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
               int scaled, int window) {
  extern __shared__ __align__(1024) uint8_t smem[];
  // okc_b1: the PDL wait is in run_ring_pw's prologue
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int h = warp >> 2, w = warp & 3, twg = tid & 127;
  const int split = blockIdx.x % splits, b = blockIdx.x / splits;
  const int n_keys = seqlens[b];
  const int lo = window > 0 ? max(n_keys - 7 - window, 0) : 0;  // token 0's window start (0: full context)
  int first, n_tiles;
  window_range(n_keys, lo, split, splits, first, n_tiles);
  if (scaled) qk_scale *= *kscale;
  const uint32_t sbase = smem_addr(smem);
  const uint32_t q_tile = sbase + STAGES * STAGE, v16 = q_tile + Q_TILE + h * V16_TILE;
  uint8_t* v16_ptr = smem + STAGES * STAGE + Q_TILE + h * V16_TILE;
  Ring ring;
  ring.init(sbase, pt, pt_stride, b, n_keys, kc, vc, num_pages, k_stride, v_stride, twg, h ? 2 : 1);

  // Stage the queries (after the PDL wait): tile row r = 8 j + gq holds query heads gq (bytes 0-63) and 8 + gq
  // (64-127) of token j.
  const auto stage_q = [&] {
    const int r = tid >> 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c = 2 * (tid & 3) + i;
      const uint4 v = *reinterpret_cast<const uint4*>(
          q + ((static_cast<long long>(b) * 8 + (r >> 3)) * 16 + 8 * (c >> 2) + (r & 7)) * 64 + 16 * (c & 3));
      *reinterpret_cast<uint4*>(smem + STAGES * STAGE + r * ROW + ((c ^ (r & 7)) << 4)) = v;
    }
  };
  const uint64_t q_desc = sw128_desc(q_tile + 64 * h), v_desc = sw128_desc(v16);
  // Scratch rows and causal limits of this thread's rows 16 w + g (token 2 w) and + 8 (token 2 w + 1).
  const int grow0 = (b * 8 + 2 * w) * 16 + 8 * h + g, grow1 = grow0 + 16;
  const int lim0 = n_keys - 7 + 2 * w, lim1 = lim0 + 1;  // token j attends keys n < n_keys - L + 1 + j
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[32] = {};  // m64n64 D: o[4 j + c] is row 16 w + g + 8 (c / 2), dim 8 j + 2 t4 + (c & 1)
  uint4 pacc = make_uint4(0u, 0u, 0u, 0u);
  // V widening role: key vr, dims 32 vh .. + 31 of KV head h (ring chunks 4 h + 2 vh + (0, 1); F16 chunks 4 vh .. + 3).
  const int vr = twg >> 1, vh = twg & 1;
  // The producer writes the rows of keys n_keys - 8 .. n_keys - 1: tiles below (n_keys - 8) / BN hold none of them.
  const int safe = min(max((n_keys - 8) / BN - first, 0), n_tiles);

  run_ring_pw<STAGES>(ring, first, n_tiles, safe, stage_q, [&](int slot, int blk) {
    if constexpr (PROBE) {
      probe_tile<256>(smem, slot, pacc);
      return;
    }
    const uint8_t* vt = smem + slot * STAGE + TILE;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 x = *reinterpret_cast<const uint4*>(vt + vr * ROW + (((4 * h + 2 * vh + i) ^ (vr & 7)) << 4));
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int k = 0; k < 2; ++k) {  // F16 chunk 4 vh + 2 i + k: 8 dims from xw[2 k], xw[2 k + 1]
        uint4 y;
        e4m3x4_to_f16x2(xw[2 * k], y.x, y.y);
        e4m3x4_to_f16x2(xw[2 * k + 1], y.z, y.w);
        *reinterpret_cast<uint4*>(v16_ptr + vr * ROW + (((4 * vh + 2 * i + k) ^ (vr & 7)) << 4)) = y;
      }
    }
    float s[32] = {};
    wg_qk(s, q_desc, sw128_desc(sbase + slot * STAGE + 64 * h));
#pragma unroll
    for (int e = 0; e < 32; ++e) s[e] *= qk_scale;
    float xa[16], xb[16];  // rows 0 / 1 of the thread: keys 8 j + 2 t4 + (0, 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xa[2 * j] = s[4 * j];
      xa[2 * j + 1] = s[4 * j + 1];
      xb[2 * j] = s[4 * j + 2];
      xb[2 * j + 1] = s[4 * j + 3];
    }
    if (blk * BN + BN > n_keys - 7) {  // a tile holding the block's own keys or the tail
      const int n = blk * BN + 2 * t4;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int ne = n + 8 * (e >> 1) + (e & 1);
        if (ne >= lim0) xa[e] = -INFINITY;
        if (ne >= lim1) xb[e] = -INFINITY;
      }
    }
    if (window > 0 && blk * BN < lim1 - window) {  // okc_fw: keys before a row's window (token j: n < lim_j - W)
      const int n = blk * BN + 2 * t4;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int ne = n + 8 * (e >> 1) + (e & 1);
        if (ne < lim0 - window) xa[e] = -INFINITY;
        if (ne < lim1 - window) xb[e] = -INFINITY;
      }
    }
    const float a0 = softmax_step(xa, m0, l0), a1 = softmax_step(xb, m1, l1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o[4 * j] *= a0;
      o[4 * j + 1] *= a0;
      o[4 * j + 2] *= a1;
      o[4 * j + 3] *= a1;
    }
    uint32_t pa[16];  // k-step ks (keys 16 ks .. + 15): rows 0 / 1, keys 2 t4 + (0, 1) and + 8
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pa[4 * ks] = f16x2(xa[4 * ks], xa[4 * ks + 1]);
      pa[4 * ks + 1] = f16x2(xb[4 * ks], xb[4 * ks + 1]);
      pa[4 * ks + 2] = f16x2(xa[4 * ks + 2], xa[4 * ks + 3]);
      pa[4 * ks + 3] = f16x2(xb[4 * ks + 2], xb[4 * ks + 3]);
    }
    fence_async_smem();
    bar_named(1 + h, 128);  // the warpgroup's F16 V tile is complete and visible to its WGMMAs
    wg_pv(o, pa, v_desc);
  });

  if constexpr (PROBE) {
    u_out[static_cast<long long>(blockIdx.x) * 256 + tid] = __int_as_float(static_cast<int>(pacc.x ^ pacc.y ^ pacc.z ^ pacc.w));
    return;
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const long long at0 = static_cast<long long>(grow0) * splits + split, at1 = static_cast<long long>(grow1) * splits + split;
  if (t4 == 0) {
    m_out[at0] = m0;
    l_out[at0] = l0;
    m_out[at1] = m1;
    l_out[at1] = l1;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<float2*>(u_out + at0 * 64 + 8 * j + 2 * t4) = make_float2(o[4 * j], o[4 * j + 1]);
    *reinterpret_cast<float2*>(u_out + at1 * 64 + 8 * j + 2 * t4) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
}

}  // namespace okc_fw

#include <stdexcept>
#include <string>

static void okc_fw_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("okc_fwctx ") + what + ": " + cudaGetErrorString(err));
}

using okc_fw_kernel_t = void (*)(const uint8_t*, const uint8_t*, const uint8_t*, const int*, const int*, const float*,
                                 float*, float*, float*, float, long long, long long, long long, long long, int, int, int);

template <int L, int S, bool P>
static okc_fw_kernel_t okc_fw_kernel() {
  if constexpr (L == 1) return okc_fw::decode_partial<S, P>;
  else return okc_fw::verify_partial<S, P>;
}
template <int L, int S>
static constexpr int okc_fw_smem() {
  return L == 1 ? S * okc_fw::STAGE : S * okc_fw::STAGE + okc_fw::Q_TILE + 2 * okc_fw::V16_TILE;
}

template <int L, int S, bool P>
static int okc_fw_configure() {
  const int smem = okc_fw_smem<L, S>(), threads = L == 1 ? 128 : 256;
  okc_fw_check(cudaFuncSetAttribute(okc_fw_kernel<L, S, P>(), cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
               "smem attribute");
  int blocks = 0;
  okc_fw_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, okc_fw_kernel<L, S, P>(), threads, smem),
               "occupancy");
  return blocks;
}

template <int L, int S, bool P>
static void okc_fw_launch_t(int64_t grid, const uint8_t* q, const uint8_t* k, const uint8_t* v, const int* pt,
                            const int* seqlens, const float* kscale, float* m, float* l, float* u, float qk_scale,
                            long long num_pages, long long pt_stride, long long k_stride, long long v_stride, int splits,
                            int scaled, int window, bool pdl, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(L == 1 ? 128 : 256);
  cfg.dynamicSmemBytes = okc_fw_smem<L, S>();
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  okc_fw_check(cudaLaunchKernelEx(&cfg, okc_fw_kernel<L, S, P>(), q, k, v, pt, seqlens, kscale, m, l, u, qk_scale,
                                  num_pages, pt_stride, k_stride, v_stride, splits, scaled, window),
               "launch");
}

// The production pair; OKC_FW_SWEEP adds the ring depths and pipeline probes a diagnostic may time.
#define OKC_FW_CONFIGS(X) X(1, 4, false) X(8, 4, false)
#ifdef OKC_FW_SWEEP
#define OKC_FW_EXTRA(X) X(1, 3, false) X(1, 6, false) X(8, 3, false) X(8, 5, false) X(1, 3, true) X(1, 4, true) \
  X(1, 6, true) X(8, 3, true) X(8, 4, true) X(8, 5, true)
#else
#define OKC_FW_EXTRA(X)
#endif

int64_t okc_fwctx_init() {
  int64_t packed = 0;  // occupancy of the production pair: decode in the low byte, verify in the next
#define OKC_FW_INIT(L, S, P)                                                         \
  {                                                                                  \
    const int bl = okc_fw_configure<L, S, P>();                                      \
    if (!P && S == 4) packed |= static_cast<int64_t>(bl) << (L == 1 ? 0 : 8);        \
  }
  OKC_FW_CONFIGS(OKC_FW_INIT)
  OKC_FW_EXTRA(OKC_FW_INIT)
#undef OKC_FW_INIT
  return packed;
}

void okc_fwctx_launch(int64_t q_len, int64_t stages, int64_t probe, int64_t q, int64_t k, int64_t v, int64_t pt,
                        int64_t seqlens, int64_t kscale, int64_t m, int64_t l, int64_t u, double qk_scale,
                        int64_t num_pages, int64_t pt_stride, int64_t k_stride, int64_t v_stride, int64_t batch,
                        int64_t splits, int64_t scaled, int64_t window, int64_t pdl, int64_t stream) {
  if (batch < 1 || batch > 32 || splits < 1 || splits > 128 || (splits & (splits - 1)) || num_pages < 1 ||
      window < 0 || window > (1 << 30))
    throw std::runtime_error("okc_fwctx: bad launch shape");
  if (((k | v) & 15) || ((k_stride | v_stride) & 15) || k_stride < 128 || v_stride < 128 || (q & 15))
    throw std::runtime_error("okc_fwctx: cache rows must be 16-byte aligned 128-byte slots");
#define OKC_FW_CASE(L, S, P)                                                                                       \
  if (q_len == L && stages == S && (probe != 0) == P) {                                                            \
    okc_fw_launch_t<L, S, P>(batch * splits, reinterpret_cast<const uint8_t*>(q), reinterpret_cast<const uint8_t*>(k), \
                             reinterpret_cast<const uint8_t*>(v), reinterpret_cast<const int*>(pt),                \
                             reinterpret_cast<const int*>(seqlens), reinterpret_cast<const float*>(kscale),        \
                             reinterpret_cast<float*>(m), reinterpret_cast<float*>(l), reinterpret_cast<float*>(u), \
                             static_cast<float>(qk_scale), num_pages, pt_stride, k_stride, v_stride,               \
                             static_cast<int>(splits), static_cast<int>(scaled), static_cast<int>(window),       \
                             pdl != 0,                                                                             \
                             reinterpret_cast<cudaStream_t>(stream));                                              \
    return;                                                                                                        \
  }
  OKC_FW_CONFIGS(OKC_FW_CASE)
  OKC_FW_EXTRA(OKC_FW_CASE)
#undef OKC_FW_CASE
  throw std::runtime_error("okc_fwctx: no such configuration");
}
"""

_FW_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
int64_t okc_fwctx_init();
void okc_fwctx_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                      int64_t, int64_t, double, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                      int64_t, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &okc_fwctx_init);
  m.def("launch", &okc_fwctx_launch);
}
"""
# Splits per request on okc_fw: the largest power of two up to FW_MAX_SPLITS with batch * splits within FW_CTAS_PER_SM
# CTAs per SM (a 2,048-key window is 32 or 33 tiles).
FW_CTAS_PER_SM = 2
FW_MAX_SPLITS = 32
FW_STAGES = {1: 4, 8: 4}  # okc_fw's ring depth per q_len (attn-r23's measured launch; f14's are FULLCTX_STAGES)
FW_SHAPES = ((32, 1), (16, 8), (32, 8))  # (batch, q_len): decode32, verify16 / 32-sliding, where okc_fw won
FW_COMBINE_WARPS = 1  # attn-r13b: warps per row of okc_fw's combine
_FWCTX = {}


def _fw_ext():
    """The okc_fw CUDA extension, built once per process (load_inline caches the build by source hash)."""
    ext = _FWCTX.get("ext")
    if ext is None:
        from torch.utils.cpp_extension import load_inline

        tag = hashlib.sha256((_FW_CUDA + _FW_CPP).encode()).hexdigest()[:16]
        ext = load_inline(name=f"okc_fwctx_{tag}", cpp_sources=_FW_CPP, cuda_sources=_FW_CUDA,
                          no_implicit_headers=True, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                          extra_cflags=["-O2"])
        occupancy = int(ext.init())
        assert (occupancy & 0xFF) >= FW_CTAS_PER_SM and (occupancy >> 8) >= FW_CTAS_PER_SM, occupancy
        _FWCTX["ext"] = ext
    return ext


def _fw_supported(cfg, data):
    """Sliding-window TP8 layers at batches 1-32 under _fullctx_supported's layout conditions."""
    k, v, pt = data["k_cache"], data["v_cache"], data["page_table"]
    return (cfg["window"] > 0 and 1 <= cfg["batch"] <= 32 and cfg["q_len"] in FULLCTX_Q_LENS
            and (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == (16, 2, 64)
            and k.dtype == FP8 and v.dtype == FP8 and k.shape == v.shape and k.shape[1] == 1
            and k.stride()[2:] == (64, 1) and v.stride()[2:] == (64, 1)
            and k.stride(0) % 16 == 0 and v.stride(0) % 16 == 0 and k.data_ptr() % 16 == 0
            and v.data_ptr() % 16 == 0 and pt.dtype == torch.int32 and pt.stride(1) == 1
            and data["cache_seqlens"].dtype == torch.int32)


def _fw_splits(batch, device):
    sms = _FWCTX.get("sms")
    if sms is None:
        sms = _FWCTX["sms"] = torch.cuda.get_device_properties(device).multi_processor_count
    splits = 1
    while splits < FW_MAX_SPLITS and 2 * splits * batch <= FW_CTAS_PER_SM * sms:
        splits *= 2
    return splits


def _fw_attention(qkv, gate, data, cfg):
    """Gated, normalized BF16 output [T, Hq*d] of a sliding-window layer: A1's producer with an early PDL trigger
    (okc_fw waits for it before reading its queries or new rows), okc_fw's partial over each request's window, and
    the incumbent's fused combine."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, d = cfg["num_q_heads"], cfg["head_dim"]
    k_cache, v_cache, page_table = data["k_cache"], data["v_cache"], data["page_table"]
    seqlens = data["cache_seqlens"].contiguous()
    q = _store_qkv(qkv, data, cfg, early_trigger=True)
    ext = _fw_ext()
    splits = _fw_splits(batch, qkv.device)
    rows = batch * length * hq
    m = torch.empty((rows, splits), dtype=torch.float32, device=qkv.device)
    l = torch.empty_like(m)
    u = torch.empty((rows, splits, d), dtype=torch.float32, device=qkv.device)
    scaled = cfg["kv_scale"] != 1.0
    use_pdl = is_arch_support_pdl()
    ext.launch(length, FW_STAGES[length], 0, q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
               page_table.data_ptr(), seqlens.data_ptr(), data["k_scale"].data_ptr(), m.data_ptr(), l.data_ptr(),
               u.data_ptr(), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, k_cache.shape[0], page_table.stride(0),
               k_cache.stride(0), v_cache.stride(0), batch, splits, int(scaled), cfg["window"], int(use_pdl),
               torch.cuda.current_stream().cuda_stream)
    pdl = {"USE_PDL": True, "launch_pdl": True} if use_pdl else {}
    out = torch.empty((batch * length, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _split_kv_combine_kernel[(rows,)](m, l, u, data["v_scale"], gate, out, gate.stride(0), RMS_EPS, NUM_Q_HEADS=hq,
                                      SPLITS=splits, D=d, SCALED=scaled, num_warps=FW_COMBINE_WARPS, **pdl)
    return out


# cum (fullverify, Manager29): the strict TP01 union, t4 at batches 16 / 32 and b1 at batch 1, as okc_hf.hf_decode,
# okc_fw's decode partial with A1's producer folded in and every page index and cached-row copy issued before the
# PDL wait, over window-relative tiles; the incumbent's combine follows. Built with load_inline; source
# research/d25-redesign/okc_hf_sweep.cu.
_HF_CUDA = r"""
// okc_hf (D25 tp01 sweep: T = 1, 2, 4, 8 window tiles per CTA; tp01 built T = 2, 4): split-KV partials of sliding-window decode (q_len 1) at page size 1,
// TP8 heads (16 query heads over 2 KV heads, head dim 64, one 128-byte slot per token), with A1's producer folded in
// and every load of the CTA's keys hoisted above the PDL wait. One CTA per (request, split) covers both KV heads and at
// most T consecutive 64-key tiles of the request's window, tiled from the window's first key: a 2,048-key window is
// exactly 32 tiles and the new key is the last row of the last one.
// - Before griddepcontrol.wait: the sequence length, the page indices and the copies of every cached row of the CTA's
//   tiles (nothing in the step writes them; the new key's row is never copied), one cp.async group per tile.
// - After it: the queries, built by every CTA from the projection output (attn-r19's fold of A1's arithmetic: FP32
//   RMS norm, BF16, interleaved RoPE, BF16, E4M3) into shared memory; in the CTA holding the new key, its K / V row
//   (A1's arithmetic), stored to the cache as A1 stores it and written into its tile row.
// - The tile math, the warps' merge and the [rows, splits] partials are okc_fw's decode (attn-r23) verbatim, except
//   the tail mask, which counts the window's keys; the incumbent's combine reduces the partials.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace okc_hf {

constexpr int D = 64;              // head dim
constexpr int Q_BYTES = 16 * 64;   // the CTA's E4M3 queries, [query head][dim], after the T tile slots
constexpr int CS_BYTES = 64 * 4;   // then the cos / sin row of the CTA's position

constexpr int BN = 64;           // keys per tile
constexpr int ROW = 128;         // bytes per slot row (and per 128B-swizzle row)
constexpr int TILE = BN * ROW;   // one tensor's tile
constexpr int STAGE = 2 * TILE;  // K tile, then V tile

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// Generic-proxy shared writes (cp.async, st.shared) become visible to WGMMA (async proxy) reads after this fence and a
// barrier.
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Bytes (b0, b1) and (b2, b3) of x, E4M3, to two f16x2 words (b0 -> lo.low, b1 -> lo.high, b2 -> hi.low, ...): exact.
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// One query row's online softmax over this thread's N logits of the tile (the row's other logits are held by lanes
// t4 ^ 1, t4 ^ 2): x becomes p = exp2(x - (m - 8)); returns the rescale factor of the row's previous state.
template <int N>
__device__ __forceinline__ float softmax_step(float (&x)[N], float& m, float& l) {
  float mx = x[0];
#pragma unroll
  for (int e = 1; e < N; ++e) mx = fmaxf(mx, x[e]);
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float m_new = fmaxf(m, mx);
  const float m_safe = m_new == -INFINITY ? 0.f : m_new;  // no key yet: no -inf - -inf
  const float alpha = ex2(m - m_safe);
  const float mo = m_safe - 8.f;
  float sum = 0.f;
#pragma unroll
  for (int e = 0; e < N; ++e) {
    x[e] = ex2(x[e] - mo);
    sum += x[e];
  }
  l = l * alpha + sum;
  m = m_new;
  return alpha;
}

// Ordinary loads in program order: issued before griddepcontrol.wait, they stay there (a read-only __ldg may sink).
__device__ __forceinline__ uint4 ld_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint16_t ld_u16(const void* p) {
  uint16_t r;
  asm volatile("ld.global.u16 %0, [%1];\n" : "=h"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ld_v2(const void* p) {
  uint2 r;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t e4m3x4(const float (&f)[4]) {  // RNE, saturating to +-448 (A1's clamp then cast)
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f[0], f[1]), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f[2], f[3]), __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
// A1's q / k arithmetic on 4 consecutive dims d0..d0+3 of a (token, head) row: FP32 RMS norm over the head's 64 dims
// (the 16 lanes of a group of 16 hold it), then RoPE on the BF16-rounded row (pairs (2i, 2i + 1) lie within the 4
// dims), BF16. raw: the 4 BF16 inputs; cs: cos / sin rows of the token's position.
__device__ __forceinline__ void norm_rope4(const uint2 raw, int d0, const float* cs, float eps, float (&x)[4]) {
  x[0] = __bfloat162float(__ushort_as_bfloat16(raw.x & 0xffffu));
  x[1] = __bfloat162float(__ushort_as_bfloat16(raw.x >> 16));
  x[2] = __bfloat162float(__ushort_as_bfloat16(raw.y & 0xffffu));
  x[3] = __bfloat162float(__ushort_as_bfloat16(raw.y >> 16));
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = rsqrtf(ss / D + eps);
  float n[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) n[e] = bf16r(x[e] * rstd);
#pragma unroll
  for (int e = 0; e < 4; e += 2) {
    const int f = (d0 + e) / 2;
    const float c = cs[f], s = cs[D / 2 + f];
    x[e] = bf16r(n[e] * c - n[e + 1] * s);      // even: x cos - x_partner sin
    x[e + 1] = bf16r(n[e] * s + n[e + 1] * c);  // odd: x_partner sin + x cos
  }
}
// A 4-byte load issued where it stands (asm volatile, as attn-r19's ld_v2): the scales load with the step metadata.
__device__ __forceinline__ float ld_f32(const float* p) {
  float r;
  asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
  return r;
}

// Tiles [first, first + n_tiles) of the window's n_tiles_w, split as split_range splits a request's blocks.
__device__ __forceinline__ void tile_range(int n_tiles_w, int split, int splits, int& first, int& n_tiles) {
  first = static_cast<int>(static_cast<long long>(split) * n_tiles_w / splits);
  n_tiles = static_cast<int>(static_cast<long long>(split + 1) * n_tiles_w / splits) - first;  // may be 0
}

// Decode (L = 1), 4 warps: okc_fw's decode partial over the CTA's T window tiles (warp w owns keys 16 w .. + 15 of
// every tile for both KV heads), every tile in its own slot, its copies in flight from the prologue on.
template <int T>
__global__ void __launch_bounds__(128, 3)
hf_decode(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ pos, const float* __restrict__ cos_sin,
          const long long* __restrict__ cache_loc, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
          const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
          const float* __restrict__ vscale, float* __restrict__ m_out, float* __restrict__ l_out,
          float* __restrict__ u_out, float qk_scale, float eps, long long num_pages, long long pt_stride,
          long long k_stride, long long v_stride, long long qkv_stride, int splits, int scaled, int window) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int split = blockIdx.x % splits, b = blockIdx.x / splits;
  // Before the wait: step metadata, page indices and cached rows only (the projection output may come from the
  // preceding grid; nothing in this step writes what is read here). The position and the new key's cache row load
  // first (asm volatile: issued here) and are used after the wait.
  const uint2 pos2 = ld_v2(pos + b), loc2 = ld_v2(cache_loc + b);
  const float ksc = ld_f32(kscale), vsc = ld_f32(vscale);  // the cache scales (used when scaled)
  const int n_keys = seqlens[b];
  const int lo = max(n_keys - window, 0);  // the new token, key n_keys - 1, sees keys lo .. n_keys - 1
  const int w_keys = n_keys - lo;          // window-relative key i is key lo + i
  const int n_tiles_w = (w_keys + BN - 1) / BN;
  int first, n_tiles;
  tile_range(n_tiles_w, split, splits, first, n_tiles);  // n_tiles <= T: the host checks the window fits
  const bool owner = n_tiles > 0 && first + n_tiles == n_tiles_w;  // holds the window's last tile, the new key's
  const uint32_t sbase = smem_addr(smem);
  uint8_t* q_s = smem + T * STAGE;                                  // the fold's queries
  const float* cs = reinterpret_cast<const float*>(q_s + Q_BYTES);  // the cos / sin row of the position
  if (tid < 16)  // group 0: the cos / sin row (a layer input, addressed by the position alone)
    cp_async16(smem_addr(cs) + 16 * tid,
               cos_sin + static_cast<long long>((static_cast<uint64_t>(pos2.y) << 32) | pos2.x) * D + 4 * tid, 16u);
  cp_commit();
  {
    const int cq = tid >> 3, cc = tid & 7;  // okc_fw's Ring roles: rows 4 cq .. 4 cq + 3 of every tile, chunk cc
    const int* ptb = pt + static_cast<long long>(b) * pt_stride + lo + 4 * cq;
    int pg[T][4];  // -1: a zero row (past the window's keys); -2: the new key, never copied (the fold writes it)
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int n = (first + t) * BN + 4 * cq + i;  // window-relative key
        pg[t][i] = t >= n_tiles || n >= w_keys ? -1 : n == w_keys - 1 ? -2 : ptb[(first + t) * BN + i];
      }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const uint32_t kd = sbase + t * STAGE, vd = kd + TILE;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = 4 * cq + i;
        const uint32_t dst = r * ROW + ((cc ^ (r & 7)) << 4);
        const bool ok = pg[t][i] >= 0 && pg[t][i] < num_pages;  // never read outside the pool; a dead row reads as zeros
        const long long p = ok ? pg[t][i] : 0;
        if (t < n_tiles && pg[t][i] != -2) {
          cp_async16(kd + dst, kc + p * k_stride + cc * 16, ok ? 16u : 0u);
          cp_async16(vd + dst, vc + p * v_stride + cc * 16, ok ? 16u : 0u);
        }
      }
      cp_commit();  // group t + 1: tile t (empty past n_tiles)
    }
  }
  pdl_wait();     // the projection output (and the previous step's readers of what this grid writes)
  pdl_trigger();  // the combine waits for this grid before reading its partials
  if (scaled) qk_scale *= ksc;

  {  // the fold, from the projection row of request b
    const __nv_bfloat16* row = qkv + static_cast<long long>(b) * qkv_stride;
    // Every projection load, then a barrier, then the arithmetic: ptxas sinks a load next to its first use otherwise.
    const int j4 = tid >> 4, d0 = 4 * (tid & 15);  // thread t: query heads t / 16 and 8 + t / 16, dims d0 .. d0 + 3
    const uint2 raw_q[2] = {ld_v2(row + j4 * D + d0), ld_v2(row + (j4 + 8) * D + d0)};
    // the new_row block's input in warps 0 / 1 (KV heads 0 / 1); warps 2 / 3 read the same rows and discard them
    const uint2 raw_new = ld_v2(row + (16 + (lane < 16 ? 0 : 2) + (warp & 1)) * D + 4 * (lane & 15));
    cp_wait<T>();     // this thread's cos / sin copy (group 0; the T tile groups may still be in flight)
    __syncthreads();  // everyone's
    if (owner && warp < 2) {  // warp h, KV head h: lanes 0-15 its new key row (RoPE'd), 16-31 its new value row (raw)
      const int h = warp;
      const bool is_k = lane < 16;
      const int dk = 4 * (lane & 15);
      float x[4];
      const uint2 raw = raw_new;  // ld_v2(row + (16 + (is_k ? 0 : 2) + h) * D + dk), loaded above
      norm_rope4(raw, dk, cs, eps, x);  // every lane of the warp: its shuffles span the full mask (V lanes discard it)
      if (!is_k) {
        x[0] = __bfloat162float(__ushort_as_bfloat16(raw.x & 0xffffu));
        x[1] = __bfloat162float(__ushort_as_bfloat16(raw.x >> 16));
        x[2] = __bfloat162float(__ushort_as_bfloat16(raw.y & 0xffffu));
        x[3] = __bfloat162float(__ushort_as_bfloat16(raw.y >> 16));
      }
      if (scaled) {  // as torch divides a bf16 tensor by an fp32 0-dim tensor: bf16 scale, IEEE division, bf16 result
        const float sc = bf16r(is_k ? ksc : vsc);  // *kscale / *vscale, loaded first
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] = bf16r(__fdiv_rn(x[e], sc));
      }
      const uint32_t w = e4m3x4(x);
      const long long loc = static_cast<long long>((static_cast<uint64_t>(loc2.y) << 32) | loc2.x);  // cache_loc[b]
      if (loc >= 0 && loc < num_pages)  // a row outside the pool is dropped, never written past it (page size 1)
        *reinterpret_cast<uint32_t*>((is_k ? kc : vc) + loc * (is_k ? k_stride : v_stride) + h * D + dk) = w;
      const int r = (w_keys - 1) % BN, c = 4 * h + (dk >> 4);  // its row of the CTA's last tile, its chunk
      *reinterpret_cast<uint32_t*>(smem + (n_tiles - 1) * STAGE + (is_k ? 0 : TILE) + r * ROW +
                                   ((c ^ (r & 7)) << 4) + (dk & 15)) = w;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // the queries, after the new row (ptxas would otherwise start them first)
      float x[4];
      norm_rope4(raw_q[i], d0, cs, eps, x);
      *reinterpret_cast<uint32_t*>(q_s + (j4 + 8 * i) * D + d0) = e4m3x4(x);
    }
  }
  __syncthreads();  // the queries and the new row
  uint32_t qa[4][4];  // FP16 A fragments of k-step kk (dims 16 kk .. + 15): the fold's, from shared memory
  const auto load_q = [&] {
    const uint8_t* q0 = q_s + g * 64 + 4 * t4;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      e4m3x4_to_f16x2(ld32(q0 + 16 * kk), qa[kk][0], qa[kk][2]);
      e4m3x4_to_f16x2(ld32(q0 + 8 * 64 + 16 * kk), qa[kk][1], qa[kk][3]);
    }
  };
  load_q();
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float o[4][2][4] = {};  // [16-dim segment][even/odd dims][c]: dims 16 seg + 4 t4 + (0..3) of rows g, g + 8
  const int sw = lane & 7, k0 = 16 * warp;
  // K: matrix mi = lane / 8 of x4 number xi holds keys k0 + 8 (mi / 2) + (lane & 7), dims chunk 4 h + 2 xi + (mi & 1).
  const uint32_t k_lane = (k0 + 8 * (lane >> 4) + sw) * ROW;
  const int k_cb = (lane >> 3) & 1;
  // V (transposed): matrix mi holds keys k0 + 8 (mi & 1) + (lane & 7), dims chunk 4 h + 2 sp + (mi / 2).
  const uint32_t v_lane = (k0 + 8 * ((lane >> 3) & 1) + sw) * ROW;
  const int v_cb = lane >> 4;

  const auto body = [&](int slot, int blk) {
    const uint32_t kb = sbase + slot * STAGE, vb = kb + TILE;
    float s[2][2][4] = {};  // [KV head][n8 tile: keys k0 + 8 nt ..][c]
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int xi = 0; xi < 2; ++xi) {
        uint32_t r[4];
        ldsm4(kb + k_lane + (((4 * h + 2 * xi + k_cb) ^ sw) << 4), r);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {  // n8 tile mi / 2, k-step 2 xi + (mi & 1)
          uint32_t b0, b1;
          e4m3x4_to_f16x2(r[mi], b0, b1);
          mma_f16(s[h][mi >> 1], qa[2 * xi + (mi & 1)], b0, b1);
        }
      }
    // Row g of KV head 0's product and row g + 8 of KV head 1's: keys k0 + 2 t4 + (0, 1, 8, 9).
    float xa[4] = {s[0][0][0], s[0][0][1], s[0][1][0], s[0][1][1]};
    float xb[4] = {s[1][0][2], s[1][0][3], s[1][1][2], s[1][1][3]};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      xa[e] *= qk_scale;
      xb[e] *= qk_scale;
    }
    if (blk * BN + BN > w_keys) {  // the tail tile: keys past the window's (window-relative tiles)
      const int n = blk * BN + k0 + 2 * t4;
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (n + (e & 1) + 8 * (e >> 1) >= w_keys) xa[e] = xb[e] = -INFINITY;
    }
    const float a0 = softmax_step(xa, m0, l0), a1 = softmax_step(xb, m1, l1);
#pragma unroll
    for (int sg = 0; sg < 4; ++sg)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        o[sg][p][0] *= a0;
        o[sg][p][1] *= a0;
        o[sg][p][2] *= a1;
        o[sg][p][3] *= a1;
      }
    // P as the m16n8k16 A operand: KV head 0's rows g only, then KV head 1's rows g + 8 only.
    const uint32_t pa[2][4] = {{f16x2(xa[0], xa[1]), 0u, f16x2(xa[2], xa[3]), 0u},
                               {0u, f16x2(xb[0], xb[1]), 0u, f16x2(xb[2], xb[3])}};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int sp = 0; sp < 2; ++sp) {
        uint32_t r[4];
        ldsm4t(vb + v_lane + (((4 * h + 2 * sp + v_cb) ^ sw) << 4), r);
        // Transposed b16 pairs give a thread keys 2 t4, 2 t4 + 1 of dims 2 g, 2 g + 1; PRMT 3120 groups them per dim.
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          uint32_t e0, d0, e1, d1;  // even / odd dims of segment 2 sp + hf; keys 0-7 (b0), 8-15 (b1)
          e4m3x4_to_f16x2(prmt(r[2 * hf], 0u, 0x3120u), e0, d0);
          e4m3x4_to_f16x2(prmt(r[2 * hf + 1], 0u, 0x3120u), e1, d1);
          mma_f16(o[2 * sp + hf][0], pa[h], e0, e1);
          mma_f16(o[2 * sp + hf][1], pa[h], d0, d1);
        }
      }
  };
#pragma unroll
  for (int t = 0; t < T; ++t) {
    if (t >= n_tiles) break;
    // this thread's copies of tile t: groups 0 .. t + 1 landed, at most T - 1 - t newer ones pending
    switch (T - 1 - t) {  // a constant per unrolled t
      case 7: cp_wait<7>(); break;
      case 6: cp_wait<6>(); break;
      case 5: cp_wait<5>(); break;
      case 4: cp_wait<4>(); break;
      case 3: cp_wait<3>(); break;
      case 2: cp_wait<2>(); break;
      case 1: cp_wait<1>(); break;
      default: cp_wait<0>();
    }
    __syncthreads();  // everyone's
    body(t, first + t);
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr int WS = 16 * 64 + 32;  // floats per warp in the merge: U rows, then m, then l
  float* red = reinterpret_cast<float*>(smem);
  __syncthreads();  // every warp is done with the ring
  float* ow = red + warp * WS;
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
    *reinterpret_cast<float4*>(ow + g * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][0], o[sg][1][0], o[sg][0][1], o[sg][1][1]);
    *reinterpret_cast<float4*>(ow + (g + 8) * 64 + 16 * sg + 4 * t4) =
        make_float4(o[sg][0][2], o[sg][1][2], o[sg][0][3], o[sg][1][3]);
  }
  if (t4 == 0) {
    ow[1024 + g] = m0;
    ow[1024 + 8 + g] = m1;
    ow[1040 + g] = l0;
    ow[1040 + 8 + g] = l1;
  }
  __syncthreads();
  const int row = tid >> 3, d0 = (tid & 7) * 8;  // query head row (scratch row b * 16 + row), dims d0 .. d0 + 7
  float mw[4], mx = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    mw[w] = red[w * WS + 1024 + row];
    mx = fmaxf(mx, mw[w]);
  }
  float lsum = 0.f, acc[8] = {};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float sc = mw[w] == -INFINITY ? 0.f : ex2(mw[w] - mx);  // a warp with no live key adds nothing
    lsum += sc * red[w * WS + 1040 + row];
    const float* u = red + w * WS + row * 64 + d0;
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] += sc * u[d];
  }
  const long long at = static_cast<long long>(b * 16 + row) * splits + split;
  if ((tid & 7) == 0) {
    m_out[at] = mx;
    l_out[at] = lsum;
  }
  *reinterpret_cast<float4*>(u_out + at * 64 + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(u_out + at * 64 + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

}  // namespace okc_hf

#include <stdexcept>
#include <string>

static void okc_hf_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("okc_hf ") + what + ": " + cudaGetErrorString(err));
}

template <int T>
static constexpr int okc_hf_smem() {
  return T * okc_hf::STAGE + okc_hf::Q_BYTES + okc_hf::CS_BYTES;
}

template <int T>
static int okc_hf_configure() {
  okc_hf_check(cudaFuncSetAttribute(okc_hf::hf_decode<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, okc_hf_smem<T>()),
               "smem attribute");
  int blocks = 0;
  okc_hf_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, okc_hf::hf_decode<T>, 128, okc_hf_smem<T>()),
               "occupancy");
  return blocks;
}

int64_t okc_hf_init() {  // CTAs per SM, a byte per instantiation: T = 1, 2, 4, 8 from the low byte up
  return static_cast<int64_t>(okc_hf_configure<1>()) | (static_cast<int64_t>(okc_hf_configure<2>()) << 8) |
         (static_cast<int64_t>(okc_hf_configure<4>()) << 16) | (static_cast<int64_t>(okc_hf_configure<8>()) << 24);
}

template <int T>
static void okc_hf_launch_t(int64_t grid, const __nv_bfloat16* qkv, const long long* pos, const float* cos_sin,
                            const long long* cache_loc, uint8_t* k, uint8_t* v, const int* pt, const int* seqlens,
                            const float* kscale, const float* vscale, float* m, float* l, float* u, float qk_scale,
                            float eps, long long num_pages, long long pt_stride, long long k_stride, long long v_stride,
                            long long qkv_stride, int splits, int scaled, int window, bool pdl, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = okc_hf_smem<T>();
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  okc_hf_check(cudaLaunchKernelEx(&cfg, okc_hf::hf_decode<T>, qkv, pos, cos_sin, cache_loc, k, v, pt, seqlens, kscale,
                                  vscale, m, l, u, qk_scale, eps, num_pages, pt_stride, k_stride, v_stride, qkv_stride,
                                  splits, scaled, window),
               "launch");
}

void okc_hf_launch(int64_t tiles, int64_t qkv, int64_t pos, int64_t cos_sin, int64_t cache_loc, int64_t k, int64_t v,
                   int64_t pt, int64_t seqlens, int64_t kscale, int64_t vscale, int64_t m, int64_t l, int64_t u,
                   double qk_scale, double eps, int64_t num_pages, int64_t pt_stride, int64_t k_stride,
                   int64_t v_stride, int64_t qkv_stride, int64_t batch, int64_t splits, int64_t scaled,
                   int64_t window, int64_t pdl, int64_t stream) {
  // every split gets at most `tiles` of the window's tiles
  if (batch < 1 || batch > 32 || splits < 1 || splits > 32 || (splits & (splits - 1)) || num_pages < 1 || window < 1 ||
      window > (1 << 20) || (tiles != 1 && tiles != 2 && tiles != 4 && tiles != 8) || (window + okc_hf::BN - 1) / okc_hf::BN > tiles * splits)
    throw std::runtime_error("okc_hf: bad launch shape");
  if (((k | v) & 15) || ((k_stride | v_stride) & 15) || k_stride < 128 || v_stride < 128 || (qkv & 7) ||
      (qkv_stride & 3) || (cos_sin & 15))
    throw std::runtime_error("okc_hf: cache rows must be 16-byte aligned 128-byte slots, projection rows 8-byte aligned, "
                             "the RoPE table 16-byte aligned");
#define OKC_HF_CASE(T)                                                                                                \
  if (tiles == T) {                                                                                                   \
    okc_hf_launch_t<T>(batch * splits, reinterpret_cast<const __nv_bfloat16*>(qkv),                                   \
                       reinterpret_cast<const long long*>(pos), reinterpret_cast<const float*>(cos_sin),              \
                       reinterpret_cast<const long long*>(cache_loc), reinterpret_cast<uint8_t*>(k),                  \
                       reinterpret_cast<uint8_t*>(v), reinterpret_cast<const int*>(pt),                               \
                       reinterpret_cast<const int*>(seqlens), reinterpret_cast<const float*>(kscale),                 \
                       reinterpret_cast<const float*>(vscale), reinterpret_cast<float*>(m), reinterpret_cast<float*>(l), \
                       reinterpret_cast<float*>(u), static_cast<float>(qk_scale), static_cast<float>(eps), num_pages,  \
                       pt_stride, k_stride, v_stride, qkv_stride, static_cast<int>(splits), static_cast<int>(scaled),  \
                       static_cast<int>(window), pdl != 0, reinterpret_cast<cudaStream_t>(stream));                   \
    return;                                                                                                           \
  }
  OKC_HF_CASE(1)
  OKC_HF_CASE(2)
  OKC_HF_CASE(4)
  OKC_HF_CASE(8)
#undef OKC_HF_CASE
}
"""

_HF_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
int64_t okc_hf_init();
void okc_hf_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                   int64_t, int64_t, int64_t, double, double, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                   int64_t, int64_t, int64_t, int64_t, int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &okc_hf_init);
  m.def("launch", &okc_hf_launch);
}
"""
HF_SHAPES = ((1, 1), (16, 1), (32, 1))  # (batch, q_len)
HF_TILES = (1, 2, 4, 8)  # okc_hf's instantiations: window tiles per CTA
HF_BUDGET = {1: None, 16: 4, 32: 4}  # per batch, window tiles per CTA; None: okc_fw's split rule (cum: b1 at
# batch 1, t4 at 16 / 32)
_HFCTX = {}


def _hf_ext():
    """The okc_hf CUDA extension, built once per process (load_inline caches the build by source hash)."""
    ext = _HFCTX.get("ext")
    if ext is None:
        from torch.utils.cpp_extension import load_inline

        tag = hashlib.sha256((_HF_CUDA + _HF_CPP).encode()).hexdigest()[:16]
        ext = load_inline(name=f"okc_hf_{tag}", cpp_sources=_HF_CPP, cuda_sources=_HF_CUDA, no_implicit_headers=True,
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O2"])
        occupancy = int(ext.init())
        assert all(occupancy >> (8 * i) & 0xFF for i in range(4)), occupancy  # every instantiation launches
        _HFCTX["ext"] = ext
    return ext


def _hf_plan(cfg, device):
    """(splits, window tiles per CTA) over the window's 64-key tiles: okc_fw's split rule (_fw_splits), or with
    HF_BUDGET that many tiles per CTA (the power-of-two splits the combine needs, at most FW_MAX_SPLITS)."""
    tiles_w = triton.cdiv(cfg["window"], WINDOW_BLOCK_N)
    budget = HF_BUDGET.get(cfg["batch"])  # cum: the measured winner's budget at each batch
    splits = (_fw_splits(cfg["batch"], device) if budget is None
              else min(FW_MAX_SPLITS, triton.next_power_of_2(triton.cdiv(tiles_w, budget))))
    return splits, triton.cdiv(tiles_w, splits)


def _hf_supported(cfg, data):
    """okc_fw's layout conditions (_fw_supported) at decode with RoPE, a contiguous BF16 projection output whose rows
    okc_hf reads 8 bytes at a time, int64 positions and cache rows, and a window one of okc_hf's instantiations
    covers."""
    qkv = data["qkv"]
    return (_fw_supported(cfg, data) and cfg["q_len"] == 1 and bool(cfg["rope_theta"])
            and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and qkv.shape[-1] % 4 == 0
            and qkv.data_ptr() % 8 == 0 and data["positions"].dtype == torch.int64
            and data["cache_loc"].dtype == torch.int64 and _hf_plan(cfg, qkv.device)[1] in HF_TILES)


def _hf_attention(qkv, gate, data, cfg):
    """Gated, normalized BF16 output [B, Hq*d] of a sliding-window decode step: okc_hf.hf_decode builds the queries
    and the new K / V rows (A1's arithmetic; the rows stored as A1 stores them) and the window's split-KV partials,
    and the incumbent's combine reduces them as on okc_fw's path."""
    batch, hq, d = cfg["batch"], cfg["num_q_heads"], cfg["head_dim"]
    k_cache, v_cache, page_table = data["k_cache"], data["v_cache"], data["page_table"]
    seqlens = data["cache_seqlens"].contiguous()
    positions, cache_loc = data["positions"].contiguous(), data["cache_loc"].contiguous()
    cos_sin = _cos_sin(cfg["rope_theta"], d, qkv.device)
    assert qkv.stride(1) == 1 and gate.stride(1) == 1 and cos_sin.is_contiguous()
    ext = _hf_ext()
    splits, tiles = _hf_plan(cfg, qkv.device)
    rows = batch * hq
    m = torch.empty((rows, splits), dtype=torch.float32, device=qkv.device)
    l = torch.empty_like(m)
    u = torch.empty((rows, splits, d), dtype=torch.float32, device=qkv.device)
    scaled = cfg["kv_scale"] != 1.0
    use_pdl = is_arch_support_pdl()
    ext.launch(tiles, qkv.data_ptr(), positions.data_ptr(), cos_sin.data_ptr(), cache_loc.data_ptr(), k_cache.data_ptr(),
               v_cache.data_ptr(), page_table.data_ptr(), seqlens.data_ptr(), data["k_scale"].data_ptr(),
               data["v_scale"].data_ptr(), m.data_ptr(), l.data_ptr(), u.data_ptr(),
               cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, k_cache.shape[0], page_table.stride(0),
               k_cache.stride(0), v_cache.stride(0), qkv.stride(0), batch, splits, int(scaled), cfg["window"],
               int(use_pdl), torch.cuda.current_stream().cuda_stream)
    pdl = {"USE_PDL": True, "launch_pdl": True} if use_pdl else {}
    out = torch.empty((batch, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _split_kv_combine_kernel[(rows,)](m, l, u, data["v_scale"], gate, out, gate.stride(0), RMS_EPS, NUM_Q_HEADS=hq,
                                      SPLITS=splits, D=d, SCALED=scaled, num_warps=FW_COMBINE_WARPS, **pdl)
    return out


def kernel_fn(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    gate = qkv[:, (hq + 2 * hkv) * d:]
    if _fullctx_supported(cfg, data):
        return _fullctx_attention(qkv, gate, data, cfg).view(batch, length, hq * d)
    if (batch, length) in HF_SHAPES and _hf_supported(cfg, data):  # D25 tp01 sweep: okc_hf at HF_SHAPES
        return _hf_attention(qkv, gate, data, cfg).view(batch, length, hq * d)
    if (batch, length) in SV_SHAPES and _fw_supported(cfg, data):  # sv: f21's verify math over the window
        return _sv_attention(qkv, gate, data, cfg).view(batch, length, hq * d)
    if (batch, length) in FW_SHAPES and _fw_supported(cfg, data):  # okc_fw where attn-r23 won
        return _fw_attention(qkv, gate, data, cfg).view(batch, length, hq * d)
    if _split_kv_supported(cfg, data["k_cache"]):
        return _split_kv_attention(qkv, gate, data, cfg).view(batch, length, hq * d)
    q = _store_qkv(qkv, data, cfg)
    out = _fa3_attention(q, data, cfg)
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                      has_norm=True)
    return o.view(batch, length, hq * d)


# ---- attn-a: S15's attention statements, verbatim from submission.py (sha256 63d4a0c28ff4590f)
import math
import os
import time
import os

QKV_ROWS = 2304

LOG2E = 1.4426950408889634

ATT7_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

#define OKC_NP 128      // producer threads (q_len 1 flat; 128 since v111: f16 -0.7%, f32 -0.4% vs 256)
#define OKC_WS 1        // producer warpgroup for the flat (B > 1, full layer) kernel; 0 = v10's flat kernel
#define OKC_WS8 1       // producer warps for the q_len 8 flat kernel too
#define OKC_NP8 128     // q_len 8: 4 producer warps (its consumers need the registers)
#define OKC_WSMINB 2
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1     // producer mode: page indices by TMA (one copy per tile) instead of per-thread loads
#define OKC_XHALFPV 0   // (probe) q_len 1: half the PV work, to see whether the q1 flat loop is consumer-bound
#define OKC_XNOWAIT 0   // (probe) per-request loop: no wait for the tile's copies (garbage), the compute-bound tile time
#define OKC_MRGDBG 0    // (debug builds) phase marks around the merge's fence (columns precl1 / cl2)
#define OKC_MERGE2 1    // last-CTA merges: one acq_rel atomic after the CTA barrier instead of per-thread fences
#define OKC_MERGE3 1    // cooperative merges: one acq_rel barrier arrive after the CTA barrier instead of per-thread fences
#define OKC_IDXFIRST 1  // per-request kernels: K/V issued once the page indices land (not after the q rows too)
#define OKC_MAGICDIV 1  // per-request chunk: host magic multiplier instead of fdiv_i
#define OKC_SC1 1       // coop finalize: sum_copies without the copy loop when nc == 1
#define OKC_QP16 1      // q_len 8 QDIRECT q pass: four threads per row (16 dims each)
#define OKC_ONENEW 1    // ONE builds: the straight-line prologue copies also for the tile holding new rows
#define OKC_SC8 1       // coop finalize: the eight workspace copies' loads in one round trip
#define OKC_PINDIV 1    // coop finalize: the slice divisions pinned above the barrier wait
#define OKC_ONEPRED 1   // ONE builds: predicated (branch-free) straight-line prologue copies
#define OKC_LATETID 1   // per-request prologue: tid re-read (volatile) after the page-index copies, so the q-pass math stays late
#define OKC_PGCONT 0    // (racecheck control) page-index TMA barriers once per launch, slots continued across segments
#define OKC_TMAPG8 0    // ... for the q_len 8 flat kernel too (measured ~+0.7%)
#define OKC_ST8F 4      // pipeline stages of the q_len 8 flat kernel
#define OKC_COOP 1      // cooperative finalize for single-request grids (0: always the last-CTA finalize)
#define OKC_PVW 0       // q_len 8 on sm_90: PV as an asynchronous wgmma from a double-buffered f16 V tile
#define OKC_WGDEC 1     // q_len 8 producer mode: the two consumer warpgroups sync separately (one per head)
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1       // q_len 8 on sm_90: PV as an FP8 wgmma (P in e4m3, as SGLang's FA3 FP8 path does: pod/p16probe*.py)
#define OKC_PROF 0      // per-warp phase profile of the main loops (diagnostic builds)
#define OKC_PROFPV8 0   // profile builds: keep the FP8 PV path
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1   // FP8 PV in the flat (B > 1 full) kernel too (needs OKC_QSS: 104-register consumers)
#define OKC_QSS 1       // with FP8 PV: q in shared memory (QK^T as an SS wgmma), 8 fewer live registers
#define OKC_PV8SYNC 0   // wait for each PV wgmma inside its tile (fewer live registers)
#define OKC_QL2 1       // attn-a: q_len 8 FP8 query as two e4m3 terms (hi, then the residual): two QK^T wgmmas per k-step
#define OKC_PL2 1       // attn-a: q_len 8 P as two e4m3 terms (hi, then the residual): two PV wgmmas per half
#define OKC_Q8RAW 1     // q_len 8 sm_90: FP8 query from the unit-RMS query (scores scaled after QK^T)
#define OKC_FLATCOOP1C 0  // compile the grid-wide flat finalize for q_len 1 too
#define OKC_RAWTHR 0    // q8 lazy max: compare raw scores with (offset + 8) / ssc (measured slower: +10 static fp32 instr)
#define OKC_PCHK 1      // q8: the lazy-max offset test on the packed e4m3 P (no per-tile row-max scan)
#define OKC_TURN 0      // q8 flat: the heads' warpgroups alternate in the exponential phase (1: every tile, measured
                        // +1.3%; 2: offset once, on the first tile)
#define OKC_CLSM 0      // (experiment) minimum dynamic shared memory of cluster launches (forces one CTA per SM)
#define OKC_PDLKV 0     // PDL launches: K/V issued before griddepcontrol.wait, q / new k,v as direct loads after it
                        // (decode_layer: build with 1; standalone it costs ~0.3% from code layout)
#define OKC_RARE 1      // q8 flat: common tiles (no mask, no new rows) found once; one compare per tile
#define OKC_PCHKTEST 0  // test hook for OKC_PCHK (offset moves on most tiles)
#define OKC_UNEV 0      // per-request coop grids with more splits than SMs: uneven tiles by dispatch wave (w0; no gain
                        // on b1 q8 full: whole-tile granularity, 5 tiles per split, cannot shorten the slow wave)
#define OKC_W0L1 0      // per-SM uneven shares for the non-cooperative (q_len 1) flat grids too (measured +3..5 us: the
                        // generation-tagged registration costs more than the q_len 1 balance gains)
#define OKC_SEGK8 600   // flat q_len 8: virtual keys per request boundary in the partition (b16 107.4 -> 103, b32 187.4 -> 184)
#define OKC_SEGK1 400   // flat q_len 1: the same (b16 90.4 -> 88.7)
#define OKC_W0SPREAD 0  // W0 registration barrier over 8 arrival counters (measured slower: 8 sequential polls)
#define OKC_W0EARLY 1   // the W0 registration atomics issued before the prefix sums (warp 1), the wait after them
#define OKC_W0FORCEBAD 0  // test only: force the W0 registration's fallback (every CTA takes the even split)
#define OKC_W0BID 1     // rank the two CTAs of an SM by blockIdx (the lower one gets the warp schedulers' priority:
                        // it finishes first on every SM) instead of by arrival
#define OKC_DBGON 0     // phase timestamps (diagnostic builds): compiled out, the checks cost cold instructions
#define OKC_BALPART 0   // flat: balanced integer shares (one 32-bit division) instead of c*T/G
#define OKC_CONT 0      // flat producer mode: one continuous stage pipeline across segments (no drain per segment)
#define OKC_DYN 0       // flat producer mode: dynamic chunks claimed from a global counter (needs OKC_CONT)
#define OKC_FINWARM 0   // dry call of the last-CTA finalize during the prologue (instruction cache warm-up)
#define OKC_PVW1 1      // flat q_len 8: wait for the previous PV wgmma before the V transpose (frees its registers)
#define OKC_NOXCH1 0    // q_len 1, workspace merge: no smem exchange of the two key halves (both reduce; measured slower)
#define OKC_PVSPLIT 1   // q8 PV: each half issued as soon as its P is packed; 1: waited at the tile end (no ptxas C7515
                        // wgmma serialization: nothing in flight across the loop edge), 2: at the next tile's top
#define OKC_QKZ 0       // q8 QK^T: first wgmma with write-only accumulators (not needed for C7515; QKZ=0 vf32 -0.4%)
#define OKC_INV2 1      // per-tile invariants: hk / wsub / hi_all as lane-0 broadcasts, vld_off1 as vld_off0 ^ 32
#define OKC_OZF 1       // q8: fence the O / row-sum zero init before the tile loop (scout: the C7515 trigger)
#define OKC_XP_ARRALL 1 // every consumer thread arrives on the stage-empty barriers (compute-sanitizer racecheck clean; the one-lane
                        // arrive after bar.sync / __syncwarp was flagged on every ring reuse; vf32 -0.8%)
#define OKC_XP_NOMASK 0 // timing/compile experiment only (wrong results): no per-element masks
#define OKC_IRANGE 0    // q8 loop: interior-tile test as one unsigned compare on the tile index (range found once; neutral)
#define OKC_PATCHNI 1   // q8 flat loop: the rare new-row patch as a noinline call (no hoisted bounds math per tile; -1.5%)
#define OKC_PARITY 1    // per-request coop barrier: per-launch alternating counters (no departure counter)
#define OKC_SENSE2 0    // per-request coop barrier: sense-reversing with the flag read in the prologue (slower: the flag store delays the waiters)
#define OKC_UNRN 1      // q_len 8 loop unroll in the plain split-KV per-request kernel (b32 q8 sliding -0.5 us)
#define OKC_ADDRN 1     // OKC_ADDR in the per-request kernels too (few tiles per CTA: the hoisting does not pay)
#define OKC_OFF32 1     // 32-bit index math for qkv / workspace / caches (host-checked sizes)
#define OKC_UNR8 2      // q_len 8 flat loop unroll (2: the V^T buffer / stage parity become constants per copy; -4.5%)
#define OKC_RED4 1      // q_len 8 workspace merge with 16-byte atomics (lane-pair swaps)
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1  // with OKC_PK2 (flat): the V^T proxy fence and warpgroup barrier move from after the transpose to
                        // just before the PV issue (each warp runs its exponentials without waiting for the others' V^T)
#define OKC_LATESYNCN 1 // OKC_LATESYNC for the per-request q8 kernels (split PV): the V^T proxy fence and warpgroup barrier
                        // just before the first PV half instead of right after the transpose
#define OKC_QKFIRST 1   // per-request kernels (one tile stream): the tile's QK^T wgmma issued right after the stage barrier,
                        // before this thread's K/V copies for tile i + STAGES - 1 (they refill tile i-1's stage, which no
                        // wgmma of tile i reads), so the tensor core starts while the copy instructions issue
#define OKC_FPART 1     // q_len 1 flat grids (<= 32 requests: ballots): warp 0 computes this CTA's key range and segment list
                        // right after its prefix sums (no all-thread binary search, no serial scan by thread 0, one barrier
                        // less: v288 vf16 spent 1.18 us between the prefix sums and the segment list)
#define OKC_EARLYBAR 1  // flat producer mode: the first segment's stage barriers set up at kernel start (in the shadow of the
                        // seq_lens load) instead of after the partition (one init + CTA barrier off the critical path)
#define OKC_PTPF 1      // (with OKC_FPART) warp 0 prefetches the first segment's first STAGES tiles of page indices into L2
                        // as soon as the segment list is known (the producers' index loads then hit L2)
#define OKC_FPRO 0      // (debug) flat prologue stamps in dbg slots 40-44 (needs OKC_SEGDBG=1: stride 64)
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#define OKC_COOPGUARD 1 // host: a cooperative (grid-barrier) launch only when the instance actually launched (ONE / SPEC
                        // builds have their own register counts) holds the whole grid, else plain split-KV; device: the
                        // grid barriers trap after 1 s instead of spinning forever (never a hang on any data or node)
__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#define OKC_ST1F 3      // q_len 1 flat kernel: pipeline stages (3 measured best: b16 full 93 -> 91.5 us vs 6)
#define OKC_STN 3       // per-request kernels: pipeline stages
#define OKC_UWARP 1
#define OKC_INEW 0      // q_len 8 flat loop: the new-row patch test as one compare (first such tile found per segment; measured slower)
#define OKC_ADDR 1      // q_len 8 loop: loop-carried stage / phase / descriptors / V^T buffer (fewer address ops per tile;
                        // slower before OKC_UWARP/UARGS (vector registers), -1% since (uniform registers))
#define OKC_STSM 0      // q_len 8 FP8 PV: V^T stores via stmatrix (2 per thread per tile instead of 8; measured ~1.5% slower)
#define OKC_STSMPR 1    // ... in the per-request kernels (where it wins)
#define OKC_TCHUNK 1    // per-request splits: whole 64-key tiles per CTA
#define OKC_EXPPOLY 0   // q_len 8 FP8 PV: how many of every 4 exponentials run on the FMA pipe (0..4; measured slower: issue-bound)
#define OKC_EXH8 0      // q_len 8 FP8 PV: exponentials as packed f16 pairs (experiment)
#define OKC_NOSYNC0 1   // flat q_len 8 FP8 PV: no warpgroup barrier at the start of each tile
#define OKC_LAZYMAX 1   // q_len 8 sm_90: no per-tile row-max shuffles (only for the rare offset move)
#define OKC_SENSE 0     // coop finalizes: sense-reversing barriers (no departure counter round trip at the end)
#define OKC_WSPLIT 500  // flat: per mille of the keys for the first half of the grid (500 = even)
#define OKC_F2 0        // q_len 8 flat: one CTA per SM, two streams claiming tiles per KV head (measured slower: one producer warpgroup per SM limits)
#define OKC_S2 0        // q_len 8 per-request kernels: two tile streams per CTA, one CTA per SM (measured slower)
#define OKC_PTR 0       // flat q_len 8: the producer warps build V^T (measured much slower: the producers stall on their copies)
#define OKC_PTRD 2      // OKC_PTR: tile y is transposed after the copies of tile y + OKC_PTRD are issued
#define OKC_XP_NOTR 0      // timing experiments only (wrong results): skip the V transpose
#define OKC_XP_NOFENCE 0   // timing experiments only: skip the proxy fence after the transpose
#define OKC_XP_NOEXP 0     // timing experiments only: P = scores (no exponentials)
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
template <int L, bool F>
struct Cfg {
  // q_len 8 per-request kernels on sm_90 with FP8 PV: two tile streams per CTA (warps 8..15 take the odd tiles), one
  // CTA per SM -- half the tile latency chain for the latency-bound per-request grids
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  // q_len 8 flat kernel on sm_90: one CTA per SM with two consumer streams; each KV head's two warpgroups claim
  // tiles from a shared counter, so the faster one takes more (two CTAs per SM do not progress equally)
  static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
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
  float* scratch;       // sm_80 emulation of DSMEM (local testing only)
  int* bar;             // sm_80 emulation of the cluster barrier
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int tma;              // sm_90: K/V rows by TMA (one 128-byte swizzled row per copy) instead of cp.async
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // OKC_OFF32: both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int w0;               // flat grids, 2 CTAs per SM: key share of the first CTA on each SM (1024 = even)
  int resident;         // the host checked: the grid is exactly 2 CTAs per SM and all of them are resident
  unsigned ns_magic;    // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
  int unev;             // OKC_UNEV: per-request coop grid of one request with more splits than SMs: the SM count
  int pdlf;             // launched with programmatic dependent launch (OKC_PDLKV prologue order)
  CUtensorMap tk, tv;   // [rows, row_bytes] views of the K / V caches, 128x1-byte boxes, 128B swizzle
  CUtensorMap tpt;      // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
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

#define OKC_TMA 0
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
__device__ __forceinline__ uint32_t hsub2u(uint32_t a, uint32_t b) {   // attn-a: f16x2 a - b, raw words
  __half2 x = *reinterpret_cast<__half2*>(&a), y = *reinterpret_cast<__half2*>(&b);
  __half2 d = __hsub2(x, y);
  return *reinterpret_cast<uint32_t*>(&d);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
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

__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();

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
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(da), "l"(db), "r"(0));
}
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
  // (OKC_PDLLATE: no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// OKC_OFF32: 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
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

__device__ __forceinline__ void red_v2(float* a, float x, float y) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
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
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_done(const Params& p) {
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
  int pgc;            // OKC_PGCONT: page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[(L == 8 && F && OKC_QL2) ? 1 : 4][(L == 8 && F && OKC_QL2) ? 4 : 80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // OKC_PTR: V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // OKC_PTR: V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // OKC_PTR: consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  // L == 8 with FP8 PV and OKC_QSS: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[(L == 8 && F && OKC_QL2) ? 8 : L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[(L == 8 && F && OKC_QL2) ? 4 : L * 32];
  float sn[(L == 8 && F && OKC_QL2) ? 4 : L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // OKC_SENSE2: the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // OKC_FPART: this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks (OKC_DYN): the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[(F && !(L == 8 && F && OKC_QL2)) ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[(F && !(L == 8 && F && OKC_QL2)) ? 16 : 1][4];
  uint64_t dqf[(F && !(L == 8 && F && OKC_QL2)) ? 16 : 1];
  uint64_t dqe[(F && !(L == 8 && F && OKC_QL2)) ? 16 : 1];
  // attn-a, OKC_QL2: the query's residual tile (q_len 8 kernels with the SS QK^T)
  alignas((L == 8 && OKC_QL2 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 1024 : 1) uint8_t q8l[(L == 8 && OKC_QL2 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 1];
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
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
    int TOT = TOT0;
    if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));   // dry pass: same code, no work
    if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
    for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {   // warp-uniform trip count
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
    }
  } else
  {
  constexpr int CSMAX = 16;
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
  if (false)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;   // the row's first thread also sums the row's l (same DSMEM round)
    float4 v[CSMAX];
    float lv[CSMAX];
#pragma unroll
    for (int q = 0; q < CSMAX; ++q) {   // all peers' loads in flight at once
      if (q < CS) {
        v[q] = cl_ld4(p, PB, q, off, REGION);
        lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
      }
    }
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll
    for (int q = 0; q < CSMAX; ++q)
      if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  if (OKC_CLDBG) {
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
  }
  if (OKC_CLDBG) DBG(8);
  DBG(14);
  cl_sync(p, 2);   // peers are done reading this CTA's partial
  cl_done(p);
  DBG(6);

  bool fin = true;
  if (OKC_CLDBG) DBG(9);
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    if (OKC_CLDBG) DBG(10);
    long long dbgc2 = 0;
    if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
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
    if (OKC_CLDBG) {
      long long c3;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
      if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
    }
    DBG(5);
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
  if (OKC_SC1 && p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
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
  if (OKC_SC8 && p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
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
// reset the workspace. Not inlined, so a dry call early in the kernel (dry = 1: same instructions, stores off)
// pulls its code into the SM's instruction cache: this runs once per launch and is otherwise fetched cold.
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

// OKC_PATCHNI: the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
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
      if constexpr (!PTR)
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
  // (returns false only in the OKC_SPEC builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts (OKC_UARGS): provably warp-uniform, so ptxas keeps the address math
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
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (OKC_UWARP: the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!CONT && !skip_init_) {   // (OKC_EARLYBAR: the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));   // F2: one warpgroup per head takes each tile
        }
        if constexpr (PTR) {
          for (int k = 0; k < 2; ++k) {
            mbar_init_n(&S.vtf[k], NP);
            mbar_init_n(&S.vte[k], NT / 32);
          }
          mbar_init_n(&S.qdone, NT / 32);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      if (q == 0) FPRO_STAMP(42);
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // OKC_TMAPG: page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // OKC_PGCONT: fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if constexpr (OKC_PGCONT) {
          pgb = S.pgc;
        } else {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        }
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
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
      if (OKC_FPRO >= 2 && q == 0) {   // (debug) when the first tile's page indices have landed
        asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
        volatile int sink = pg[0] + pg[PK - 1];
        (void)sink;
        FPRO_STAMP(45);
      }
      // OKC_PTR: tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      auto ptr_transpose = [&](int y) {
        if constexpr (PTR) {
          const int sty = (tb + y) % STAGES;
          if (y == 0) {   // the q staging in S.kvq is read and S.kn / S.vn are staged: write the ones rows
            mbar_wait_full(&S.qdone, 0);
            for (int e = q; e < 4 * 32; e += NP)
              *reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
          }
          mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);   // tile y landed
          const int t0 = start + y * TILE;
          const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
          if (nlo < nhi) {   // the block's own new values (the consumers patch the new keys)
            for (int e = q; e < (nhi - nlo) * 8; e += NP) {
              const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
              *reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
          if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);   // PV of tile y - 2 done with the slot
          const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
          const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
          const int pr0 = (pvw >= 4) ? 1 : 0;
          const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
          const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
          const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
          const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
          uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
              }
            }
          }
          fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
          mbar_arrive(&S.vtf[y & 1]);
        }
      };
      PROF_INIT
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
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
        if (x == 0 && q == 0) FPRO_STAMP(43);
        if constexpr (PTR) {
          if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
        }
        PROF_MARK(1);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      if constexpr (PTR) {
        for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
      }
      if constexpr (TMAPG_ON && OKC_PGCONT) {   // every producer read pgb at the segment start (tile barriers since)
        if (q == 0) S.pgc = pgb + ntiles;
      }
      PROF_DUMP;
      if constexpr (!CONT) {
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      }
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
    // OKC_PFASTPR: every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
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
        if constexpr (!PTR)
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
        if constexpr (!PTR)   // (OKC_PTR: the producers patch the values before their transpose)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (OKC_LATETID: re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
                        (!FLAT || OKC_PV8FLAT);
  constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (OKC_LATETID && !WS && (MODE & 8)) {   // (speculative builds only: Oct 26 01:33, vs1 -3%, vf1 -1.6%, but s32/vs32 +1.5%) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  if (tid == 0) FPRO_STAMP(44);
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
  else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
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
  // OKC_IDXFIRST (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // OKC_SPEC: this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  DBG(1);
  if constexpr (!WS) {
    constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // OKC_ONETILE: a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        if constexpr (OKC_ONEPRED) {
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = !OKC_ONENEW || pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
        } else if (!OKC_ONENEW || start + r < cend) {
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        } else if (start + r >= end) {   // (OKC_ONENEW) past the range: zero (masked out of S; V must be finite)
          cp_async16_zero(kst + so, p.k_cache);
          cp_async16_zero(vst + so, p.v_cache);
        }   // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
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
  DBG(8);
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
  DBG(9);

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR && OKC_QP16) {
    // OKC_QP16 (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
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
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // OKC_QDIRECT: straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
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
  DBG(10);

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
      } else {                          //  exact for the power-of-two scales)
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
  DBG(11);
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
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

  if constexpr (!FLAT && OKC_FINWARM) {   // warm the cold last-CTA finalize code while the first tiles load
    if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
  }
  DBG(2);
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  constexpr bool S2 = Cfg<L, FLAT>::S2;
  constexpr bool F2 = Cfg<L, FLAT>::F2;
  const int sid = (S2 || F2) ? (warp >> 3) : 0;            // two streams: warps 8..15
  // (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
                          : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));      // L==8: warpgroup = KV head
  const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
                            : ((L == 1) ? (warp >> 1) : (warp & 3));    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = (S2 || F2) ? 2 * sid + hk : hk;          // named barrier of this warpgroup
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
  const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);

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

  PROF_INIT
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      PROF_MARK(1);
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
    PROF_MARK(2);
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
      for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {   // (OKC_XHALFPV: timing probe only, wrong results)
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
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_MARK(3);
    PROF_TILE;
    if (i == 0) DBG(13);
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  const uint32_t v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  uint32_t ql8[2][4];   // attn-a, OKC_QL2: the residual's e4m3 fragments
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
        if constexpr (OKC_QL2) {   // attn-a: e4m3(q - hi); q - hi is exact in f16 (Sterbenz: hi within 1/16 of q)
          ql8[ks][2 * hf] = pack_e4m3x4(hsub2u(lo.x, cvt2(qa8[ks][2 * hf])), hsub2u(lo.y, cvt2h(qa8[ks][2 * hf])));
          ql8[ks][2 * hf + 1] = pack_e4m3x4(hsub2u(hi.x, cvt2(qa8[ks][2 * hf + 1])), hsub2u(hi.y, cvt2h(qa8[ks][2 * hf + 1])));
        }
      }
    }
    if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {   // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
          if constexpr (OKC_QL2) {   // attn-a: the residual tile, same layout
            *reinterpret_cast<uint32_t*>(S.q8l + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
                ql8[ks][2 * hf];
            *reinterpret_cast<uint32_t*>(S.q8l + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
                ql8[ks][2 * hf + 1];
          }
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier
    }
    if constexpr (PTR) {   // q staging read, S.kn / S.vn staged: the producers may write V^T into S.kvq
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.qdone);
    }
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = OKC_Q8RAW ? sl2 : 1.f;   // raw score -> log2 units
  // OKC_RAWTHR: the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  if constexpr (OKC_OZF) {   // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  const uint32_t ONES = 0x3C003C00u;   // f16 {1, 1}
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform, OKC_UWARP)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // OKC_STSM: the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  uint32_t pl[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};   // attn-a, OKC_PL2: P's residual fragments
  // OKC_ADDR: per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);   // (OKC_ADDRN: per-request kernels too)
  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
  constexpr bool PL2 = OKC_PL2 && PVSPLIT && !FLAT;   // attn-a
  // OKC_LATESYNCN: per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t qll0 = OKC_QL2 ? __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8l) + hk * 4096) >> 4) | 0x10000u, 0) : 0u;   // attn-a
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // OKC_IRANGE: interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (OKC_IRANGE) {
    const int a = (lo_all - start + TILE - 1) / TILE;              // first tile with t0 >= lo_all (lo_all >= start)
    const int z = hi_all - (TILE - 1) - start;                      // last tile with t0 + 63 <= hi_all
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }

  // OKC_RARE (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (OKC_RARE && WS && ADDR) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  PROF_INIT
  // OKC_TURN (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
  if constexpr (TURN && OKC_TURN == 1) {
    if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);   // head 0 goes first
  }
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  if constexpr (F2) {
    if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
    csync<WS, NT>();   // the q staging (S.q8s) is complete for both streams; counters reset
    if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
    wgsync(wgi);
    i_cur = S.nxt[wgi][0];
  }
  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
  constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);   // S2: tiles 2jj and 2jj + 1; F2: claimed
    if (F2 && i >= ntiles) break;
    if constexpr (F2) {
      // the next claim, read after this tile's warpgroup barrier
      if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
      const int st0 = (tb + i) % STAGES;
      mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);   // tile i landed
      const int t0n = start + i * TILE;
      const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
      if (nlo < nhi) {   // this head's half of the block's own new rows (same for the whole warpgroup)
        for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
          const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
        wgsync(wgi);
      }
      PROF_MARK(0);
    } else if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      if constexpr (ADDR) {
        mbar_wait_full(&S.full[st_c], ph_c);
        if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else patched = (i >= i_new) && ws_patch(i, st_c);
      } else if constexpr (OKC_INEW) {   // new rows only in tiles >= i_new (found once per segment)
        mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
        patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
      } else {
        patched = ws_acquire(i, (tb + i) % STAGES);
      }
      if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
      else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else if constexpr (S2) {
      cp_wait<2>();          // tiles 2jj and 2jj + 1 landed (one group per tile)
      __syncthreads();       // and both streams' previous PVs read their V^T (the stages of tiles 2jj-2, 2jj-1 are free)
      PROF_MARK(0);
      if (jj == 0) DBG(12);
      if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
      issue_idx(2 * jj + 2 * STAGES - 2);
      cp_commit();
      if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
      issue_idx(2 * jj + 2 * STAGES - 1);
      cp_commit();
      PROF_MARK(1);
      if (i >= ntiles) continue;   // odd tile count: the second stream sits out the last pair
    } else {
      if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();   // (OKC_XNOWAIT: timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if constexpr (!OKC_QKFIRST) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
      }
      PROF_MARK(1);
    }

    const int st = ADDR ? st_c : (tb + i) % STAGES;
    const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
    if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {   // the previous tile's PV ran across the stage wait
      wgmma_wait<0>();
      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    float s[32];
    wgmma_fence();
    if constexpr (PV8 && OKC_QSS && ADDR) {
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      if constexpr (OKC_QL2) {   // attn-a: the query's residual term
        const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qll0;
        const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qll0 + 2u);
        wgmma_m64n64k32_e4m3_ss(s, ql1, kd, 1);
        wgmma_m64n64k32_e4m3_ss(s, ql2, kd2, 1);
      }
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
      if constexpr (OKC_QL2) {   // attn-a: the query's residual term
        const uint32_t qladdr = smem_u32(S.q8l) + hk * 4096;
        wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr), desc_sw128(kaddr), 1);
        wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr + 32), desc_sw128(kaddr + 32), 1);
      }
    } else {
      wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
      if constexpr (OKC_QL2) {   // attn-a: the query's residual term (register A operand: no SS tile)
        wgmma_m64n64k32_e4m3(s, ql8[0][0], ql8[0][1], ql8[0][2], ql8[0][3], desc_sw128(kaddr), 1);
        wgmma_m64n64k32_e4m3(s, ql8[1][0], ql8[1][1], ql8[1][2], ql8[1][3], desc_sw128(kaddr + 32), 1);
      }
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {   // (OKC_QKFIRST) the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (PV8 && FLAT && OKC_PVW1) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);   // PV reads it asynchronously: double buffer
    const uint32_t v16b = smem_u32(V16t) + hk * 8192;
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
    if constexpr (PV8 && !PTR) {
      if (F2 ? cnt2 == 0 : jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    }
    if constexpr (PTR) {
      // the producers build V^T
    } else if constexpr (PV8) {   // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
      for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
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
      if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
    } else {   // meanwhile: this tile's V -> f16 (both heads; in producer mode each warpgroup converts its own head)
      const uint8_t* V = S.v + st * STAGE_BYTES;
      const bool dec = WS && OKC_WGDEC;
      const int wt = tid & 127;
      const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int ckey = vkey;
        const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
      if (OKC_PVW) fence_proxy_async();   // V16 written with st.shared, read by the PV wgmma
    }
    if constexpr (PTR) {
    } else if (LSYNC || LSYNCN) {   // (OKC_LATESYNC / N: fence + barrier just before the PV)
    } else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);   // this head's V16 / V^T ready
    else csync<WS, NT>();                          // V16 ready
    PROF_MARK(2);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (PV8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
    }
    if constexpr (PTR) {   // the previous tile's PV is done with its V^T slot
      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
    }
    PROF_MARK(3);

    const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = OKC_XP_NOMASK || common_t ||
                          (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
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
    // OKC_PCHK: after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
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
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
      if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
      if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
        if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }   // (warp-uniform branch: full-mask shuffles)
        if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
      }
    }
    PROF_MARK(4);
    if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);   // my turn for the exponentials
    if constexpr (TURN && OKC_TURN == 2) {   // (2: one offset only: head 1's first exponentials after head 0's)
      if (hk == 1 && jj == 0) bar_sync_n(6, 256);
    }
    if constexpr (PV8) {   // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                           !TURN && !PTR;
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
          constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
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
        if constexpr (ADDR) {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        } else {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
        }
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        float pf[16];   // attn-a, OKC_PL2: this half's P in pack order (the residual needs the values)
        for (;;) {   // (OKC_PCHK: repeated once after a rare offset move; otherwise a single pass)
        pf[0] = EXQ(fmaf(sv[0], ssc, -dlo), 0); pf[1] = EXQ(fmaf(sv[1], ssc, -dlo), 1); pf[2] = EXQ(fmaf(sv[4], ssc, -dlo), 2); pf[3] = EXQ(fmaf(sv[5], ssc, -dlo), 3);
        pf[4] = EXQ(fmaf(sv[2], ssc, -dhi), 0); pf[5] = EXQ(fmaf(sv[3], ssc, -dhi), 1); pf[6] = EXQ(fmaf(sv[6], ssc, -dhi), 2); pf[7] = EXQ(fmaf(sv[7], ssc, -dhi), 3);
        pf[8] = EXQ(fmaf(sv[8], ssc, -dlo), 0); pf[9] = EXQ(fmaf(sv[9], ssc, -dlo), 1); pf[10] = EXQ(fmaf(sv[12], ssc, -dlo), 2); pf[11] = EXQ(fmaf(sv[13], ssc, -dlo), 3);
        pf[12] = EXQ(fmaf(sv[10], ssc, -dhi), 0); pf[13] = EXQ(fmaf(sv[11], ssc, -dhi), 1); pf[14] = EXQ(fmaf(sv[14], ssc, -dhi), 2); pf[15] = EXQ(fmaf(sv[15], ssc, -dhi), 3);
#pragma unroll
        for (int w = 0; w < 4; ++w) pa[kk][w] = e4m3x4f(pf[4 * w], pf[4 * w + 1], pf[4 * w + 2], pf[4 * w + 3]);
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (OKC_PCHKTEST: test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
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
              if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {   // (a PV wgmma may still accumulate into o)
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
        if constexpr (PL2) {   // attn-a: e4m3(P - hi), byte w of a word = element w (x0 in the low byte)
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t a = cvt2(pa[kk][w]), c = cvt2h(pa[kk][w]);
            const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&a));
            const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&c));
            pl[kk][w] = e4m3x4f(pf[4 * w] - h01.x, pf[4 * w + 1] - h01.y, pf[4 * w + 2] - h23.x, pf[4 * w + 3] - h23.y);
          }
        }
        if constexpr (PVSPLIT) {   // each half of P goes to the tensor cores as soon as it is packed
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
          if constexpr (PL2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pl[kk][e]));
          }
          wgmma_fence();
          if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          if constexpr (PL2) {   // attn-a: P's residual term into the same accumulators
            if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pl[kk], vdesc_c + 2 * kk);
            else wgmma_m64n72k32_e4m3(od, lacc, pl[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          }
          wgmma_commit();
        }
      }
      if constexpr (TURN && OKC_TURN == 1) {   // the other head's turn (head 1 skips its last hand-back)
        if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
      }
      if constexpr (TURN && OKC_TURN == 2) {
        if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
      }
      float* od = &o[0][0][0];
      if constexpr (PVSPLIT) {
        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          if constexpr (PL2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pl[e >> 2][e & 3]));
          }
        }
      } else {
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);   // this tile's V^T is written
      wgmma_fence();
      if constexpr (ADDR) {
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
      } else {
        const uint32_t vtaddr = smem_u32(vtb);
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
      }
      wgmma_commit();
      if (OKC_PV8SYNC) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }
      }   // (!PVSPLIT)
    } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
      const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
      const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
      const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
    }
    PROF_MARK(5);
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      i_cur = S.nxt[wgi][(cnt2 + 1) & 1];   // written before this tile's warpgroup barrier
      ++cnt2;
    }
    if constexpr (ADDR) {
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
  wgmma_wait<0>();
  if constexpr (PV8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  }
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  if constexpr (F2) {   // stream 1's warpgroup of each head hands its state to stream 0's (same rows)
    csync<WS, NT>();    // every tile of the segment is consumed: the K stages are free scratch
    float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
    if (sid == 1) {
      xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
    }
    csync<WS, NT>();
    if (sid == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
        const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[r] = mm;
        l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
          o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
        }
      }
    }
  }
  }

  DBG(3);
  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;   // stream 1's state was merged into stream 0
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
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
    for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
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
    } else if constexpr (OKC_RED4) {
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
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  if (OKC_MRGDBG) DBG(7);   // (debug: reds issued)
  // OKC_MERGE2 (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  constexpr bool MRG2 = OKC_MERGE2;   // (the cluster path returned above)
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  // OKC_MERGE3: the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if (OKC_MRGDBG) DBG(6);   // (debug: every thread's reds performed)
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
    DBG(4);
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // OKC_PINDIV: keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
    if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
      // sense-reversing barrier: the last split to arrive resets the key counter and flips this request's flag;
      // the others wait for the flip (no departure counter: no extra atomic round trip after the finalize).
      // OKC_SENSE2: the flag was read in the prologue (it can only flip after every split has arrived)
      int* flag = p.ws_cnt + 24576 + bp;
      int sense;
      if (OKC_SENSE2) sense = S.sense;
      else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
      const int mine = end - start;
      int old;   // acq_rel: the last arrival synchronizes with every earlier one, then releases the flag
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
      if (old + mine == n_keys) {
        p.ws_cnt[bp] = 0;
        asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
          if (v != sense) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0 && OKC_PARITY) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      else old = atomicAdd(c, mine);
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
        if (OKC_SPINDBG && spin > (1 << 20)) {   // debug builds: report and give up instead of hanging
          printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
                 blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
          break;
        }
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    DBG(4);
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
    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
      csync<WS, NT>();
      if (tid == 0) {   // the last CTA out resets both counters (every CTA has left the wait by then)
        const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
        if (old + 1 == nact) {
          p.ws_cnt[bp] = 0;
          p.ws_cnt[16384 + bp] = 0;
        }
      }
    }
    DBG(5);
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    else old = atomicAdd(p.ws_cnt + bp, mine);
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  DBG(4);
  if (S.flag) {
  if constexpr (!MRG2) gpu_fence();
  DBG(14);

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
  DBG(5);
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
  }
  }
  if constexpr (CONT) csync<WS, NT>();   // consumers' shared memory is reused by the next segment
  else __syncthreads();                   // shared memory is reused by the next segment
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
  if constexpr (!OKC_MERGE3) gpu_fence();   // (OKC_MERGE3: thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  constexpr bool PAR = OKC_PARITY;
  if (tid == 0 && PAR) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    else old = atomicAdd(ac, 1);
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      if (OKC_W0ENABLE) {   // the per-SM rank registration (read by every CTA at kernel start, before arriving here)
        cnt[2] = 0;
        cnt[3] = 0;
        for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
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
  } else if (tid == 0 && OKC_SENSE) {   // sense-reversing grid barrier (flag at cnt[8]): no departure counter
    int sense;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
    if (old + 1 == G) {
      cnt[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
        if (v != sense) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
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
  if (!OKC_SENSE && !PAR) {
    csync<WS, NT>();
    if (tid == 0) {
      const int old = atomicAdd(cnt + 1, 1);
      if (old + 1 == G) {
        cnt[0] = 0;
        cnt[1] = 0;
        cnt[2] = 0;   // weighted partition: arrivals, placement flag, per-SM ranks
        cnt[3] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    }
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
  DBG(0);
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // OKC_SPEC (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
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
    chunk = (chunk + 15) & ~15;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // OKC_UNEV: splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    const int unev_tiles = (n_keys + 63) >> 6;
    const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
    if (unev) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
      const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(unev_tiles * w_s / wn) * 64;
      end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
    }
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (OKC_SPEC: an empty split only on the real length)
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
    seq = seq_ld;   // (OKC_SPEC miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // OKC_W0EARLY: the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  // OKC_W0L1: the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);   // (8 counters: no single hot address)
  }
  if (w0g && threadIdx.x == 32) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int Gx = gridDim.x;
    const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);   // launch generation (G registrants per launch)
    w0g_gen = (int)(og / (unsigned)Gx);
    w0g_par = w0g_gen & 1;
    if (og % (unsigned)Gx == (unsigned)Gx - 1) {   // the launch's last registrant: clear the copy the next launch uses
      for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
      p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
    }
    w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
    if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
    if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
    __threadfence();
    atomicAdd(p.ws_cnt + 32001, 1);   // registered (monotonic: launch g is complete at (g + 1) * G)
    w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
  }
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // OKC_FPART: warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;   // (compile time: no run-time branch in the main flow)
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment() skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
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
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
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
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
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
      if (OKC_PTPF && mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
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
  if (threadIdx.x == 0) FPRO_STAMP(40);
  const int64_t T0 = S.cum[p.B];
  // OKC_SEGK: every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
  // (OKC_SWAPHALF, experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {   // (OKC_FPART: computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    // CTAs c and c + G/2 are dispatched to the same SM, and the first one dispatched runs faster: give the first
    // half of the grid OKC_WSPLIT per mille of the keys
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (w0on) {
    // The two CTAs sharing an SM do not progress equally (the first one dispatched gets more issue slots), so
    // give the first one a larger share: slot 2 * SM + arrival rank. Every CTA waits until all have registered;
    // any SM with more than two (another kernel holding SMs) falls back to the even split.
    if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
      unsigned smid = w0_smid;
      int* reg = p.ws_cnt + 31000;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      if (!OKC_W0EARLY) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
        if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);   // (OKC_W0FORCEBAD: test the even-split fallback)
        if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;   // who took this SM's slot
        gpu_fence();
        atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
      }
      int v;
      SPIN_T0;
      if (OKC_W0SPREAD) {   // every CTA registered: counter k holds the CTAs c with c % 8 == k
        for (int k = 0; k < 8; ++k) {
          const int need = (G - k + 7) >> 3;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
            if (v >= need) break;
            SPIN_CHECK;
          }
        }
      } else {
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
        }
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (OKC_W0BID && !v) {   // rank by blockIdx order on the SM (the lower index gets the issue-slot priority)
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (w0g) {
    if (threadIdx.x == 32) {
      const unsigned smid = (unsigned)w0g_rank >> 2;
      int rank = w0g_rank & 3;
      int v;
      const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
        if ((int)((unsigned)v - need) >= 0) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (SEGK > 0 && !fpart) {   // virtual -> real key positions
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
  if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
    if constexpr (L == 8 || OKC_FLATCOOP1C) {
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
  if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
    // OKC_PGCONT: the page-index TMA ring's barriers set up once per launch; slots and phases continue across this
    // CTA's segments (no per-segment re-init of an mbarrier an earlier async copy completed)
    if (threadIdx.x == Cfg<L, FLAT>::NT) {
      for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
      S.pgc = 0;
      mbar_fence_init();
    }
    __syncthreads();
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {   // continuous pipeline: stage barriers set up once per launch
    if (threadIdx.x == 0) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
      }
      mbar_fence_init();
    }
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
  if (!fpart) __syncthreads();   // (OKC_FPART: warp 0 wrote the list before the barrier above)
  if (threadIdx.x == 0) FPRO_STAMP(41);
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
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            OKC_CONT ? tb : 0, 0,
                            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();   // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8 || OKC_FLATCOOP1C) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
  Params p = p0;
  p.pdlf = pdl ? 1 : 0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // (OKC_COOPGUARD) the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative); flat kernel
  // (slot 0, the run-time-mode build, only serves the sm_80 emulation of clusters: not built for sm_90)
  static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
            (int)grid.x <= 2 * nsm) ? nsm : 0;
  const bool cl = cs > 1 && clusters;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (OKC_SPEC; the kernel verifies and falls back)
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (!p.flat && cs > 1 && !clusters) kern = kn[0];   // (sm_80 emulation of clusters: run-time mode)
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;   // (OKC_CLSM: one cluster CTA per SM)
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
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, 1};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma) {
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
  TORCH_CHECK(!(OKC_QL2 && flat && L == 8 && rope), "OKC_QL2: the flat q_len 8 kernel has no RoPE tables");   // attn-a
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.scratch = scratch.data_ptr<float>();
  p.bar = bar.data_ptr<int>();
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
  TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
  p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
  p.w0 = (int)((tma >> 2) & 4095);
  if (p.w0 == 0) p.w0 = 1024;
  if (p.tma) {
    const long long rows = k_cache.numel() / (Hkv * 64);
    p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
    p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
  } else {
    memset(&p.tk, 0, sizeof(p.tk));
    memset(&p.tv, 0, sizeof(p.tv));
  }
  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;   // programmatic dependent launch (off by default)
  if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
  else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
"""

# attn-a: Q8: QD2 + HX7's ATT7 for every q_len 8 call (qd2/build_q8.py)
ATT7Q_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

#define OKC_NP 128      // producer threads (q_len 1 flat; 128 since v111: f16 -0.7%, f32 -0.4% vs 256)
#define OKC_WS 1        // producer warpgroup for the flat (B > 1, full layer) kernel; 0 = v10's flat kernel
#define OKC_WS8 1       // producer warps for the q_len 8 flat kernel too
#define OKC_NP8 128     // q_len 8: 4 producer warps (its consumers need the registers)
#define OKC_WSMINB 2
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1     // producer mode: page indices by TMA (one copy per tile) instead of per-thread loads
#define OKC_XHALFPV 0   // (probe) q_len 1: half the PV work, to see whether the q1 flat loop is consumer-bound
#define OKC_XNOWAIT 0   // (probe) per-request loop: no wait for the tile's copies (garbage), the compute-bound tile time
#define OKC_MRGDBG 0    // (debug builds) phase marks around the merge's fence (columns precl1 / cl2)
#define OKC_MERGE2 1    // last-CTA merges: one acq_rel atomic after the CTA barrier instead of per-thread fences
#define OKC_MERGE3 1    // cooperative merges: one acq_rel barrier arrive after the CTA barrier instead of per-thread fences
#define OKC_IDXFIRST 1  // per-request kernels: K/V issued once the page indices land (not after the q rows too)
#define OKC_MAGICDIV 1  // per-request chunk: host magic multiplier instead of fdiv_i
#define OKC_SC1 1       // coop finalize: sum_copies without the copy loop when nc == 1
#define OKC_QP16 1      // q_len 8 QDIRECT q pass: four threads per row (16 dims each)
#define OKC_ONENEW 1    // ONE builds: the straight-line prologue copies also for the tile holding new rows
#define OKC_SC8 1       // coop finalize: the eight workspace copies' loads in one round trip
#define OKC_PINDIV 1    // coop finalize: the slice divisions pinned above the barrier wait
#define OKC_ONEPRED 1   // ONE builds: predicated (branch-free) straight-line prologue copies
#define OKC_LATETID 1   // per-request prologue: tid re-read (volatile) after the page-index copies, so the q-pass math stays late
#define OKC_PGCONT 0    // (racecheck control) page-index TMA barriers once per launch, slots continued across segments
#define OKC_TMAPG8 0    // ... for the q_len 8 flat kernel too (measured ~+0.7%)
#define OKC_ST8F 4      // pipeline stages of the q_len 8 flat kernel
#define OKC_COOP 1      // cooperative finalize for single-request grids (0: always the last-CTA finalize)
#define OKC_PVW 0       // q_len 8 on sm_90: PV as an asynchronous wgmma from a double-buffered f16 V tile
#define OKC_WGDEC 1     // q_len 8 producer mode: the two consumer warpgroups sync separately (one per head)
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1       // q_len 8 on sm_90: PV as an FP8 wgmma (P in e4m3, as SGLang's FA3 FP8 path does: pod/p16probe*.py)
#define OKC_PROF 0      // per-warp phase profile of the main loops (diagnostic builds)
#define OKC_PROFPV8 0   // profile builds: keep the FP8 PV path
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1   // FP8 PV in the flat (B > 1 full) kernel too (needs OKC_QSS: 104-register consumers)
#define OKC_QSS 1       // with FP8 PV: q in shared memory (QK^T as an SS wgmma), 8 fewer live registers
#define OKC_PV8SYNC 0   // wait for each PV wgmma inside its tile (fewer live registers)
#ifndef OKC_QL2
#define OKC_QL2 1       // attn-a: q_len 8 FP8 query as two e4m3 terms (hi, then the residual): two QK^T wgmmas per k-step
#endif
#ifndef OKC_HX
#define OKC_HX 0        // attn-a: flat q_len 8 (producer mode, FP8 PV): bit 0: the V^T proxy fence + warpgroup barrier just
                        // before the first PV; bit 1: V's two ldmatrix.trans before the QK^T wgmmas (both bit-identical)
#endif
#ifndef OKC_QD2
#define OKC_QD2 0       // attn-a: q_len 8 query pass, 4 threads / row, both e4m3 terms stored directly
#endif
#define OKC_PL2 1       // attn-a: q_len 8 P as two e4m3 terms (hi, then the residual): two PV wgmmas per half
#define OKC_Q8RAW 1     // q_len 8 sm_90: FP8 query from the unit-RMS query (scores scaled after QK^T)
#define OKC_FLATCOOP1C 0  // compile the grid-wide flat finalize for q_len 1 too
#define OKC_RAWTHR 0    // q8 lazy max: compare raw scores with (offset + 8) / ssc (measured slower: +10 static fp32 instr)
#define OKC_PCHK 1      // q8: the lazy-max offset test on the packed e4m3 P (no per-tile row-max scan)
#define OKC_TURN 0      // q8 flat: the heads' warpgroups alternate in the exponential phase (1: every tile, measured
                        // +1.3%; 2: offset once, on the first tile)
#define OKC_CLSM 0      // (experiment) minimum dynamic shared memory of cluster launches (forces one CTA per SM)
#define OKC_PDLKV 0     // PDL launches: K/V issued before griddepcontrol.wait, q / new k,v as direct loads after it
                        // (decode_layer: build with 1; standalone it costs ~0.3% from code layout)
#define OKC_RARE 1      // q8 flat: common tiles (no mask, no new rows) found once; one compare per tile
#define OKC_PCHKTEST 0  // test hook for OKC_PCHK (offset moves on most tiles)
#define OKC_UNEV 0      // per-request coop grids with more splits than SMs: uneven tiles by dispatch wave (w0; no gain
                        // on b1 q8 full: whole-tile granularity, 5 tiles per split, cannot shorten the slow wave)
#define OKC_W0L1 0      // per-SM uneven shares for the non-cooperative (q_len 1) flat grids too (measured +3..5 us: the
                        // generation-tagged registration costs more than the q_len 1 balance gains)
#define OKC_SEGK8 600   // flat q_len 8: virtual keys per request boundary in the partition (b16 107.4 -> 103, b32 187.4 -> 184)
#define OKC_SEGK1 400   // flat q_len 1: the same (b16 90.4 -> 88.7)
#define OKC_W0SPREAD 0  // W0 registration barrier over 8 arrival counters (measured slower: 8 sequential polls)
#define OKC_W0EARLY 1   // the W0 registration atomics issued before the prefix sums (warp 1), the wait after them
#define OKC_W0FORCEBAD 0  // test only: force the W0 registration's fallback (every CTA takes the even split)
#define OKC_W0BID 1     // rank the two CTAs of an SM by blockIdx (the lower one gets the warp schedulers' priority:
                        // it finishes first on every SM) instead of by arrival
#define OKC_DBGON 0     // phase timestamps (diagnostic builds): compiled out, the checks cost cold instructions
#define OKC_BALPART 0   // flat: balanced integer shares (one 32-bit division) instead of c*T/G
#define OKC_CONT 0      // flat producer mode: one continuous stage pipeline across segments (no drain per segment)
#define OKC_DYN 0       // flat producer mode: dynamic chunks claimed from a global counter (needs OKC_CONT)
#define OKC_FINWARM 0   // dry call of the last-CTA finalize during the prologue (instruction cache warm-up)
#define OKC_PVW1 1      // flat q_len 8: wait for the previous PV wgmma before the V transpose (frees its registers)
#define OKC_NOXCH1 0    // q_len 1, workspace merge: no smem exchange of the two key halves (both reduce; measured slower)
#define OKC_PVSPLIT 1   // q8 PV: each half issued as soon as its P is packed; 1: waited at the tile end (no ptxas C7515
                        // wgmma serialization: nothing in flight across the loop edge), 2: at the next tile's top
#define OKC_QKZ 0       // q8 QK^T: first wgmma with write-only accumulators (not needed for C7515; QKZ=0 vf32 -0.4%)
#define OKC_INV2 1      // per-tile invariants: hk / wsub / hi_all as lane-0 broadcasts, vld_off1 as vld_off0 ^ 32
#define OKC_OZF 1       // q8: fence the O / row-sum zero init before the tile loop (scout: the C7515 trigger)
#define OKC_XP_ARRALL 1 // every consumer thread arrives on the stage-empty barriers (compute-sanitizer racecheck clean; the one-lane
                        // arrive after bar.sync / __syncwarp was flagged on every ring reuse; vf32 -0.8%)
#define OKC_XP_NOMASK 0 // timing/compile experiment only (wrong results): no per-element masks
#define OKC_IRANGE 0    // q8 loop: interior-tile test as one unsigned compare on the tile index (range found once; neutral)
#define OKC_PATCHNI 1   // q8 flat loop: the rare new-row patch as a noinline call (no hoisted bounds math per tile; -1.5%)
#define OKC_PARITY 1    // per-request coop barrier: per-launch alternating counters (no departure counter)
#define OKC_SENSE2 0    // per-request coop barrier: sense-reversing with the flag read in the prologue (slower: the flag store delays the waiters)
#define OKC_UNRN 1      // q_len 8 loop unroll in the plain split-KV per-request kernel (b32 q8 sliding -0.5 us)
#define OKC_ADDRN 1     // OKC_ADDR in the per-request kernels too (few tiles per CTA: the hoisting does not pay)
#define OKC_OFF32 1     // 32-bit index math for qkv / workspace / caches (host-checked sizes)
#define OKC_UNR8 2      // q_len 8 flat loop unroll (2: the V^T buffer / stage parity become constants per copy; -4.5%)
#define OKC_RED4 1      // q_len 8 workspace merge with 16-byte atomics (lane-pair swaps)
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1  // with OKC_PK2 (flat): the V^T proxy fence and warpgroup barrier move from after the transpose to
                        // just before the PV issue (each warp runs its exponentials without waiting for the others' V^T)
#define OKC_LATESYNCN 1 // OKC_LATESYNC for the per-request q8 kernels (split PV): the V^T proxy fence and warpgroup barrier
                        // just before the first PV half instead of right after the transpose
#define OKC_QKFIRST 1   // per-request kernels (one tile stream): the tile's QK^T wgmma issued right after the stage barrier,
                        // before this thread's K/V copies for tile i + STAGES - 1 (they refill tile i-1's stage, which no
                        // wgmma of tile i reads), so the tensor core starts while the copy instructions issue
#define OKC_FPART 1     // q_len 1 flat grids (<= 32 requests: ballots): warp 0 computes this CTA's key range and segment list
                        // right after its prefix sums (no all-thread binary search, no serial scan by thread 0, one barrier
                        // less: v288 vf16 spent 1.18 us between the prefix sums and the segment list)
#define OKC_EARLYBAR 1  // flat producer mode: the first segment's stage barriers set up at kernel start (in the shadow of the
                        // seq_lens load) instead of after the partition (one init + CTA barrier off the critical path)
#define OKC_PTPF 1      // (with OKC_FPART) warp 0 prefetches the first segment's first STAGES tiles of page indices into L2
                        // as soon as the segment list is known (the producers' index loads then hit L2)
#define OKC_FPRO 0      // (debug) flat prologue stamps in dbg slots 40-44 (needs OKC_SEGDBG=1: stride 64)
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#define OKC_COOPGUARD 1 // host: a cooperative (grid-barrier) launch only when the instance actually launched (ONE / SPEC
                        // builds have their own register counts) holds the whole grid, else plain split-KV; device: the
                        // grid barriers trap after 1 s instead of spinning forever (never a hang on any data or node)
__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#define OKC_ST1F 3      // q_len 1 flat kernel: pipeline stages (3 measured best: b16 full 93 -> 91.5 us vs 6)
#define OKC_STN 3       // per-request kernels: pipeline stages
#define OKC_UWARP 1
#define OKC_INEW 0      // q_len 8 flat loop: the new-row patch test as one compare (first such tile found per segment; measured slower)
#define OKC_ADDR 1      // q_len 8 loop: loop-carried stage / phase / descriptors / V^T buffer (fewer address ops per tile;
                        // slower before OKC_UWARP/UARGS (vector registers), -1% since (uniform registers))
#define OKC_STSM 0      // q_len 8 FP8 PV: V^T stores via stmatrix (2 per thread per tile instead of 8; measured ~1.5% slower)
#define OKC_STSMPR 1    // ... in the per-request kernels (where it wins)
#define OKC_TCHUNK 1    // per-request splits: whole 64-key tiles per CTA
#define OKC_EXPPOLY 0   // q_len 8 FP8 PV: how many of every 4 exponentials run on the FMA pipe (0..4; measured slower: issue-bound)
#define OKC_EXH8 0      // q_len 8 FP8 PV: exponentials as packed f16 pairs (experiment)
#define OKC_NOSYNC0 1   // flat q_len 8 FP8 PV: no warpgroup barrier at the start of each tile
#define OKC_LAZYMAX 1   // q_len 8 sm_90: no per-tile row-max shuffles (only for the rare offset move)
#define OKC_SENSE 0     // coop finalizes: sense-reversing barriers (no departure counter round trip at the end)
#define OKC_WSPLIT 500  // flat: per mille of the keys for the first half of the grid (500 = even)
#define OKC_F2 0        // q_len 8 flat: one CTA per SM, two streams claiming tiles per KV head (measured slower: one producer warpgroup per SM limits)
#define OKC_S2 0        // q_len 8 per-request kernels: two tile streams per CTA, one CTA per SM (measured slower)
#define OKC_PTR 0       // flat q_len 8: the producer warps build V^T (measured much slower: the producers stall on their copies)
#define OKC_PTRD 2      // OKC_PTR: tile y is transposed after the copies of tile y + OKC_PTRD are issued
#define OKC_XP_NOTR 0      // timing experiments only (wrong results): skip the V transpose
#define OKC_XP_NOFENCE 0   // timing experiments only: skip the proxy fence after the transpose
#define OKC_XP_NOEXP 0     // timing experiments only: P = scores (no exponentials)
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
template <int L, bool F>
struct Cfg {
  // q_len 8 per-request kernels on sm_90 with FP8 PV: two tile streams per CTA (warps 8..15 take the odd tiles), one
  // CTA per SM -- half the tile latency chain for the latency-bound per-request grids
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  // q_len 8 flat kernel on sm_90: one CTA per SM with two consumer streams; each KV head's two warpgroups claim
  // tiles from a shared counter, so the faster one takes more (two CTAs per SM do not progress equally)
  static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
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
  float* scratch;       // sm_80 emulation of DSMEM (local testing only)
  int* bar;             // sm_80 emulation of the cluster barrier
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int tma;              // sm_90: K/V rows by TMA (one 128-byte swizzled row per copy) instead of cp.async
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // OKC_OFF32: both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int w0;               // flat grids, 2 CTAs per SM: key share of the first CTA on each SM (1024 = even)
  int resident;         // the host checked: the grid is exactly 2 CTAs per SM and all of them are resident
  unsigned ns_magic;    // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
  int unev;             // OKC_UNEV: per-request coop grid of one request with more splits than SMs: the SM count
  int pdlf;             // launched with programmatic dependent launch (OKC_PDLKV prologue order)
  CUtensorMap tk, tv;   // [rows, row_bytes] views of the K / V caches, 128x1-byte boxes, 128B swizzle
  CUtensorMap tpt;      // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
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

#define OKC_TMA 0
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
__device__ __forceinline__ uint32_t hsub2u(uint32_t a, uint32_t b) {   // attn-a: f16x2 a - b, raw words
  __half2 x = *reinterpret_cast<__half2*>(&a), y = *reinterpret_cast<__half2*>(&b);
  __half2 d = __hsub2(x, y);
  return *reinterpret_cast<uint32_t*>(&d);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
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

__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();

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
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(da), "l"(db), "r"(0));
}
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
  // (OKC_PDLLATE: no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// OKC_OFF32: 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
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

__device__ __forceinline__ void red_v2(float* a, float x, float y) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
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
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_done(const Params& p) {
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
  int pgc;            // OKC_PGCONT: page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[(L == 8 && F && OKC_QL2) ? 1 : 4][(L == 8 && F && OKC_QL2) ? 4 : 80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // OKC_PTR: V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // OKC_PTR: V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // OKC_PTR: consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  // L == 8 with FP8 PV and OKC_QSS: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[(L == 8 && F && OKC_QL2) ? 8 : L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[(L == 8 && F && OKC_QL2) ? 4 : L * 32];
  float sn[(L == 8 && F && OKC_QL2) ? 4 : L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // OKC_SENSE2: the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // OKC_FPART: this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks (OKC_DYN): the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[(F && !(L == 8 && F && OKC_QL2)) ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[(F && !(L == 8 && F && OKC_QL2)) ? 16 : 1][4];
  uint64_t dqf[(F && !(L == 8 && F && OKC_QL2)) ? 16 : 1];
  uint64_t dqe[(F && !(L == 8 && F && OKC_QL2)) ? 16 : 1];
  // attn-a, OKC_QL2: the query's residual tile (q_len 8 kernels with the SS QK^T)
  alignas((L == 8 && OKC_QL2 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 1024 : 1) uint8_t q8l[(L == 8 && OKC_QL2 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 1];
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
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
    int TOT = TOT0;
    if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));   // dry pass: same code, no work
    if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
    for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {   // warp-uniform trip count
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
    }
  } else
  {
  constexpr int CSMAX = 16;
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
  if (false)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;   // the row's first thread also sums the row's l (same DSMEM round)
    float4 v[CSMAX];
    float lv[CSMAX];
#pragma unroll
    for (int q = 0; q < CSMAX; ++q) {   // all peers' loads in flight at once
      if (q < CS) {
        v[q] = cl_ld4(p, PB, q, off, REGION);
        lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
      }
    }
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll
    for (int q = 0; q < CSMAX; ++q)
      if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  if (OKC_CLDBG) {
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
  }
  if (OKC_CLDBG) DBG(8);
  DBG(14);
  cl_sync(p, 2);   // peers are done reading this CTA's partial
  cl_done(p);
  DBG(6);

  bool fin = true;
  if (OKC_CLDBG) DBG(9);
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    if (OKC_CLDBG) DBG(10);
    long long dbgc2 = 0;
    if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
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
    if (OKC_CLDBG) {
      long long c3;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
      if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
    }
    DBG(5);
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
  if (OKC_SC1 && p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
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
  if (OKC_SC8 && p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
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
// reset the workspace. Not inlined, so a dry call early in the kernel (dry = 1: same instructions, stores off)
// pulls its code into the SM's instruction cache: this runs once per launch and is otherwise fetched cold.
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

// OKC_PATCHNI: the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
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
      if constexpr (!PTR)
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
  // (returns false only in the OKC_SPEC builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts (OKC_UARGS): provably warp-uniform, so ptxas keeps the address math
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
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (OKC_UWARP: the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!CONT && !skip_init_) {   // (OKC_EARLYBAR: the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));   // F2: one warpgroup per head takes each tile
        }
        if constexpr (PTR) {
          for (int k = 0; k < 2; ++k) {
            mbar_init_n(&S.vtf[k], NP);
            mbar_init_n(&S.vte[k], NT / 32);
          }
          mbar_init_n(&S.qdone, NT / 32);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      if (q == 0) FPRO_STAMP(42);
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // OKC_TMAPG: page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // OKC_PGCONT: fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if constexpr (OKC_PGCONT) {
          pgb = S.pgc;
        } else {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        }
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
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
      if (OKC_FPRO >= 2 && q == 0) {   // (debug) when the first tile's page indices have landed
        asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
        volatile int sink = pg[0] + pg[PK - 1];
        (void)sink;
        FPRO_STAMP(45);
      }
      // OKC_PTR: tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      auto ptr_transpose = [&](int y) {
        if constexpr (PTR) {
          const int sty = (tb + y) % STAGES;
          if (y == 0) {   // the q staging in S.kvq is read and S.kn / S.vn are staged: write the ones rows
            mbar_wait_full(&S.qdone, 0);
            for (int e = q; e < 4 * 32; e += NP)
              *reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
          }
          mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);   // tile y landed
          const int t0 = start + y * TILE;
          const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
          if (nlo < nhi) {   // the block's own new values (the consumers patch the new keys)
            for (int e = q; e < (nhi - nlo) * 8; e += NP) {
              const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
              *reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
          if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);   // PV of tile y - 2 done with the slot
          const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
          const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
          const int pr0 = (pvw >= 4) ? 1 : 0;
          const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
          const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
          const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
          const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
          uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
              }
            }
          }
          fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
          mbar_arrive(&S.vtf[y & 1]);
        }
      };
      PROF_INIT
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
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
        if (x == 0 && q == 0) FPRO_STAMP(43);
        if constexpr (PTR) {
          if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
        }
        PROF_MARK(1);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      if constexpr (PTR) {
        for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
      }
      if constexpr (TMAPG_ON && OKC_PGCONT) {   // every producer read pgb at the segment start (tile barriers since)
        if (q == 0) S.pgc = pgb + ntiles;
      }
      PROF_DUMP;
      if constexpr (!CONT) {
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      }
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
    // OKC_PFASTPR: every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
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
        if constexpr (!PTR)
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
        if constexpr (!PTR)   // (OKC_PTR: the producers patch the values before their transpose)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (OKC_LATETID: re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
                        (!FLAT || OKC_PV8FLAT);
  // OKC_QD2 (attn-a): the q_len 8 SS / QL2 query pass with four threads per row, both e4m3 terms stored directly
  constexpr bool QD2 = OKC_QD2 && L == 8 && !QDIR && !WS && !FLAT && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS &&
                      OKC_QL2 && OKC_SM90 && OKC_Q8RAW;
  constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (OKC_LATETID && !WS && (MODE & 8)) {   // (speculative builds only: Oct 26 01:33, vs1 -3%, vf1 -1.6%, but s32/vs32 +1.5%) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  if (tid == 0) FPRO_STAMP(44);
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
  else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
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
  // OKC_IDXFIRST (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // OKC_SPEC: this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  DBG(1);
  if constexpr (!WS) {
    constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // OKC_ONETILE: a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        if constexpr (OKC_ONEPRED) {
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = !OKC_ONENEW || pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
        } else if (!OKC_ONENEW || start + r < cend) {
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        } else if (start + r >= end) {   // (OKC_ONENEW) past the range: zero (masked out of S; V must be finite)
          cp_async16_zero(kst + so, p.k_cache);
          cp_async16_zero(vst + so, p.v_cache);
        }   // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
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
  DBG(8);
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
  DBG(9);

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QD2) {
    // OKC_QD2: four threads per query row (16 dims each), the hi / residual e4m3 terms straight into the SS tiles.
    // The same math per element as the 8-thread f16 staging pass + the consumers' QL2 fragment build: the norm's sum
    // is the 8-thread pass's per-thread sums (dims 16*q4 .. +7 and +8 .. +15) combined in oct_sum's order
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
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) sa += x[e] * x[e];
#pragma unroll
      for (int e = 0; e < 8; ++e) sb += x[8 + e] * x[8 + e];
      float ss = sa + sb;                                  // oct_sum's xor-1 level
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);           // its xor-2 level
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);           // its xor-4 level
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
      const float qsc = 1.f;   // (OKC_Q8RAW: the unit-RMS query, as the f16 staging pass)
      uint32_t qw[8], qh[4], ql[4];
#pragma unroll
      for (int e = 0; e < 8; ++e) qw[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
#pragma unroll
      for (int k = 0; k < 4; ++k) {   // dims 16*q4 + 4k .. +3, as the fragment build's 4-dim groups
        qh[k] = pack_e4m3x4(qw[2 * k], qw[2 * k + 1]);
        ql[k] = pack_e4m3x4(hsub2u(qw[2 * k], cvt2(qh[k])), hsub2u(qw[2 * k + 1], cvt2h(qh[k])));
      }
      const int hk2 = hh >> 3, rq = j * 8 + (hh & 7), kb = q4 * 16;
      const int off = hk2 * 4096 + rq * 64 + (((kb >> 4) ^ ((rq >> 1) & 3)) << 4);
      *reinterpret_cast<uint4*>(S.q8s + off) = make_uint4(qh[0], qh[1], qh[2], qh[3]);
      *reinterpret_cast<uint4*>(S.q8l + off) = make_uint4(ql[0], ql[1], ql[2], ql[3]);
    }
  } else if constexpr (QDIR && OKC_QP16) {
    // OKC_QP16 (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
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
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // OKC_QDIRECT: straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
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
  if constexpr (QDIR || QD2) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
  DBG(10);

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
      } else {                          //  exact for the power-of-two scales)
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
  DBG(11);
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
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

  if constexpr (!FLAT && OKC_FINWARM) {   // warm the cold last-CTA finalize code while the first tiles load
    if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
  }
  DBG(2);
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  constexpr bool S2 = Cfg<L, FLAT>::S2;
  constexpr bool F2 = Cfg<L, FLAT>::F2;
  const int sid = (S2 || F2) ? (warp >> 3) : 0;            // two streams: warps 8..15
  // (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
                          : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));      // L==8: warpgroup = KV head
  const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
                            : ((L == 1) ? (warp >> 1) : (warp & 3));    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = (S2 || F2) ? 2 * sid + hk : hk;          // named barrier of this warpgroup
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
  const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);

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

  PROF_INIT
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      PROF_MARK(1);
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
    PROF_MARK(2);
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
      for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {   // (OKC_XHALFPV: timing probe only, wrong results)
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
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_MARK(3);
    PROF_TILE;
    if (i == 0) DBG(13);
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  const uint32_t v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  uint32_t ql8[2][4];   // attn-a, OKC_QL2: the residual's e4m3 fragments
  if constexpr (!QDIR && !QD2) {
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
        if constexpr (OKC_QL2) {   // attn-a: e4m3(q - hi); q - hi is exact in f16 (Sterbenz: hi within 1/16 of q)
          ql8[ks][2 * hf] = pack_e4m3x4(hsub2u(lo.x, cvt2(qa8[ks][2 * hf])), hsub2u(lo.y, cvt2h(qa8[ks][2 * hf])));
          ql8[ks][2 * hf + 1] = pack_e4m3x4(hsub2u(hi.x, cvt2(qa8[ks][2 * hf + 1])), hsub2u(hi.y, cvt2h(qa8[ks][2 * hf + 1])));
        }
      }
    }
    if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {   // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
          if constexpr (OKC_QL2) {   // attn-a: the residual tile, same layout
            *reinterpret_cast<uint32_t*>(S.q8l + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
                ql8[ks][2 * hf];
            *reinterpret_cast<uint32_t*>(S.q8l + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
                ql8[ks][2 * hf + 1];
          }
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier
    }
    if constexpr (PTR) {   // q staging read, S.kn / S.vn staged: the producers may write V^T into S.kvq
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.qdone);
    }
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = OKC_Q8RAW ? sl2 : 1.f;   // raw score -> log2 units
  // OKC_RAWTHR: the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  if constexpr (OKC_OZF) {   // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  const uint32_t ONES = 0x3C003C00u;   // f16 {1, 1}
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform, OKC_UWARP)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // OKC_STSM: the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  uint32_t pl[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};   // attn-a, OKC_PL2: P's residual fragments
  // OKC_ADDR: per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);   // (OKC_ADDRN: per-request kernels too)
  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
  constexpr bool PL2 = OKC_PL2 && PVSPLIT && !FLAT;   // attn-a
  // OKC_LATESYNCN: per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  // attn-a, OKC_HX: the flat q_len 8 consumer's V^T transpose off the QK^T -> softmax path (the softmax needs only the
  // scores; V^T is first read by the PV wgmma of half 0)
  constexpr bool HXS = (OKC_HX & 1) && L == 8 && FLAT && WS && PV8 && !PTR && !STSM_ON && ADDR && PVSPLIT &&
                       OKC_PVSPLIT == 1 && !LSYNC && !LSYNCN && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool HXL = (OKC_HX & 2) && L == 8 && FLAT && WS && PV8 && !PTR && !STSM_ON && ADDR && PVSPLIT &&
                       OKC_PVSPLIT == 1 && !OKC_XP_NOTR && !S2 && !F2;
  constexpr int HXN = (OKC_HX & 4) ? 1 : 2;   // ldmatrix hoisted (bit 2: only the first)
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t qll0 = OKC_QL2 ? __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8l) + hk * 4096) >> 4) | 0x10000u, 0) : 0u;   // attn-a
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // OKC_IRANGE: interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (OKC_IRANGE) {
    const int a = (lo_all - start + TILE - 1) / TILE;              // first tile with t0 >= lo_all (lo_all >= start)
    const int z = hi_all - (TILE - 1) - start;                      // last tile with t0 + 63 <= hi_all
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }

  // OKC_RARE (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (OKC_RARE && WS && ADDR) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  PROF_INIT
  // OKC_TURN (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
  if constexpr (TURN && OKC_TURN == 1) {
    if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);   // head 0 goes first
  }
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  if constexpr (F2) {
    if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
    csync<WS, NT>();   // the q staging (S.q8s) is complete for both streams; counters reset
    if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
    wgsync(wgi);
    i_cur = S.nxt[wgi][0];
  }
  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
  constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);   // S2: tiles 2jj and 2jj + 1; F2: claimed
    if (F2 && i >= ntiles) break;
    if constexpr (F2) {
      // the next claim, read after this tile's warpgroup barrier
      if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
      const int st0 = (tb + i) % STAGES;
      mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);   // tile i landed
      const int t0n = start + i * TILE;
      const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
      if (nlo < nhi) {   // this head's half of the block's own new rows (same for the whole warpgroup)
        for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
          const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
        wgsync(wgi);
      }
      PROF_MARK(0);
    } else if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      if constexpr (ADDR) {
        mbar_wait_full(&S.full[st_c], ph_c);
        if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else patched = (i >= i_new) && ws_patch(i, st_c);
      } else if constexpr (OKC_INEW) {   // new rows only in tiles >= i_new (found once per segment)
        mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
        patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
      } else {
        patched = ws_acquire(i, (tb + i) % STAGES);
      }
      if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
      else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else if constexpr (S2) {
      cp_wait<2>();          // tiles 2jj and 2jj + 1 landed (one group per tile)
      __syncthreads();       // and both streams' previous PVs read their V^T (the stages of tiles 2jj-2, 2jj-1 are free)
      PROF_MARK(0);
      if (jj == 0) DBG(12);
      if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
      issue_idx(2 * jj + 2 * STAGES - 2);
      cp_commit();
      if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
      issue_idx(2 * jj + 2 * STAGES - 1);
      cp_commit();
      PROF_MARK(1);
      if (i >= ntiles) continue;   // odd tile count: the second stream sits out the last pair
    } else {
      if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();   // (OKC_XNOWAIT: timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if constexpr (!OKC_QKFIRST) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
      }
      PROF_MARK(1);
    }

    const int st = ADDR ? st_c : (tb + i) % STAGES;
    const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
    uint32_t hx[2][4];   // attn-a, OKC_HX bit 1: this tile's V fragments (ldmatrix.trans), loaded before the QK^T wgmmas
    if constexpr (HXL) {
      const uint32_t vsx = vsrc0 + st * STAGE_BYTES;
      ldsm_x4_t(vsx + vld_off0, hx[0][0], hx[0][1], hx[0][2], hx[0][3]);
      if constexpr (HXN == 2) ldsm_x4_t(vsx + (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1), hx[1][0], hx[1][1], hx[1][2], hx[1][3]);
    }
    if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {   // the previous tile's PV ran across the stage wait
      wgmma_wait<0>();
      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    float s[32];
    wgmma_fence();
    if constexpr (PV8 && OKC_QSS && ADDR) {
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      if constexpr (OKC_QL2) {   // attn-a: the query's residual term
        const uint64_t ql1 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qll0;
        const uint64_t ql2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qll0 + 2u);
        wgmma_m64n64k32_e4m3_ss(s, ql1, kd, 1);
        wgmma_m64n64k32_e4m3_ss(s, ql2, kd2, 1);
      }
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
      if constexpr (OKC_QL2) {   // attn-a: the query's residual term
        const uint32_t qladdr = smem_u32(S.q8l) + hk * 4096;
        wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr), desc_sw128(kaddr), 1);
        wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qladdr + 32), desc_sw128(kaddr + 32), 1);
      }
    } else {
      wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
      if constexpr (OKC_QL2) {   // attn-a: the query's residual term (register A operand: no SS tile)
        wgmma_m64n64k32_e4m3(s, ql8[0][0], ql8[0][1], ql8[0][2], ql8[0][3], desc_sw128(kaddr), 1);
        wgmma_m64n64k32_e4m3(s, ql8[1][0], ql8[1][1], ql8[1][2], ql8[1][3], desc_sw128(kaddr + 32), 1);
      }
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {   // (OKC_QKFIRST) the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (PV8 && FLAT && OKC_PVW1) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
      if constexpr (!HXL) {   // (attn-a, OKC_HX: the previous PV was waited at its tile's end, P fenced there)
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      }
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);   // PV reads it asynchronously: double buffer
    const uint32_t v16b = smem_u32(V16t) + hk * 8192;
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
    if constexpr (PV8 && !PTR) {
      if (F2 ? cnt2 == 0 : jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    }
    if constexpr (PTR) {
      // the producers build V^T
    } else if constexpr (PV8) {   // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
      for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
        uint32_t r0, r1, r2, r3;
        if (HXL && u < HXN) {   // attn-a, OKC_HX: loaded before the QK^T wgmmas
          r0 = hx[u][0]; r1 = hx[u][1]; r2 = hx[u][2]; r3 = hx[u][3];
        } else {
        ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        }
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
      if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN && !HXS) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
    } else {   // meanwhile: this tile's V -> f16 (both heads; in producer mode each warpgroup converts its own head)
      const uint8_t* V = S.v + st * STAGE_BYTES;
      const bool dec = WS && OKC_WGDEC;
      const int wt = tid & 127;
      const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int ckey = vkey;
        const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
      if (OKC_PVW) fence_proxy_async();   // V16 written with st.shared, read by the PV wgmma
    }
    if constexpr (PTR) {
    } else if (LSYNC || LSYNCN || HXS) {   // (OKC_LATESYNC / N, OKC_HX: fence + barrier just before the PV)
    } else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);   // this head's V16 / V^T ready
    else csync<WS, NT>();                          // V16 ready
    PROF_MARK(2);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (PV8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
    }
    if constexpr (PTR) {   // the previous tile's PV is done with its V^T slot
      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
    }
    PROF_MARK(3);

    const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = OKC_XP_NOMASK || common_t ||
                          (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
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
    // OKC_PCHK: after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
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
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
      if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
      if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
        if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }   // (warp-uniform branch: full-mask shuffles)
        if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
      }
    }
    PROF_MARK(4);
    if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);   // my turn for the exponentials
    if constexpr (TURN && OKC_TURN == 2) {   // (2: one offset only: head 1's first exponentials after head 0's)
      if (hk == 1 && jj == 0) bar_sync_n(6, 256);
    }
    if constexpr (PV8) {   // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                           !TURN && !PTR;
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
          constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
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
        if constexpr (ADDR) {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        } else {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
        }
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        float pf[16];   // attn-a, OKC_PL2: this half's P in pack order (the residual needs the values)
        for (;;) {   // (OKC_PCHK: repeated once after a rare offset move; otherwise a single pass)
        pf[0] = EXQ(fmaf(sv[0], ssc, -dlo), 0); pf[1] = EXQ(fmaf(sv[1], ssc, -dlo), 1); pf[2] = EXQ(fmaf(sv[4], ssc, -dlo), 2); pf[3] = EXQ(fmaf(sv[5], ssc, -dlo), 3);
        pf[4] = EXQ(fmaf(sv[2], ssc, -dhi), 0); pf[5] = EXQ(fmaf(sv[3], ssc, -dhi), 1); pf[6] = EXQ(fmaf(sv[6], ssc, -dhi), 2); pf[7] = EXQ(fmaf(sv[7], ssc, -dhi), 3);
        pf[8] = EXQ(fmaf(sv[8], ssc, -dlo), 0); pf[9] = EXQ(fmaf(sv[9], ssc, -dlo), 1); pf[10] = EXQ(fmaf(sv[12], ssc, -dlo), 2); pf[11] = EXQ(fmaf(sv[13], ssc, -dlo), 3);
        pf[12] = EXQ(fmaf(sv[10], ssc, -dhi), 0); pf[13] = EXQ(fmaf(sv[11], ssc, -dhi), 1); pf[14] = EXQ(fmaf(sv[14], ssc, -dhi), 2); pf[15] = EXQ(fmaf(sv[15], ssc, -dhi), 3);
#pragma unroll
        for (int w = 0; w < 4; ++w) pa[kk][w] = e4m3x4f(pf[4 * w], pf[4 * w + 1], pf[4 * w + 2], pf[4 * w + 3]);
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (OKC_PCHKTEST: test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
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
              if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {   // (a PV wgmma may still accumulate into o)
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
        if constexpr (PL2) {   // attn-a: e4m3(P - hi), byte w of a word = element w (x0 in the low byte)
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t a = cvt2(pa[kk][w]), c = cvt2h(pa[kk][w]);
            const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&a));
            const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&c));
            pl[kk][w] = e4m3x4f(pf[4 * w] - h01.x, pf[4 * w + 1] - h01.y, pf[4 * w + 2] - h23.x, pf[4 * w + 3] - h23.y);
          }
        }
        if constexpr (PVSPLIT) {   // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN || HXS) {   // every warp's V^T for this tile written (and visible to the async proxy)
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
          if constexpr (PL2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pl[kk][e]));
          }
          wgmma_fence();
          if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          if constexpr (PL2) {   // attn-a: P's residual term into the same accumulators
            if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pl[kk], vdesc_c + 2 * kk);
            else wgmma_m64n72k32_e4m3(od, lacc, pl[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          }
          wgmma_commit();
        }
      }
      if constexpr (TURN && OKC_TURN == 1) {   // the other head's turn (head 1 skips its last hand-back)
        if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
      }
      if constexpr (TURN && OKC_TURN == 2) {
        if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
      }
      float* od = &o[0][0][0];
      if constexpr (PVSPLIT) {
        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          if constexpr (PL2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pl[e >> 2][e & 3]));
          }
        }
      } else {
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);   // this tile's V^T is written
      wgmma_fence();
      if constexpr (ADDR) {
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
      } else {
        const uint32_t vtaddr = smem_u32(vtb);
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
      }
      wgmma_commit();
      if (OKC_PV8SYNC) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }
      }   // (!PVSPLIT)
    } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
      const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
      const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
      const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
    }
    PROF_MARK(5);
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      i_cur = S.nxt[wgi][(cnt2 + 1) & 1];   // written before this tile's warpgroup barrier
      ++cnt2;
    }
    if constexpr (ADDR) {
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
  wgmma_wait<0>();
  if constexpr (PV8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  }
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  if constexpr (F2) {   // stream 1's warpgroup of each head hands its state to stream 0's (same rows)
    csync<WS, NT>();    // every tile of the segment is consumed: the K stages are free scratch
    float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
    if (sid == 1) {
      xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
    }
    csync<WS, NT>();
    if (sid == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
        const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[r] = mm;
        l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
          o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
        }
      }
    }
  }
  }

  DBG(3);
  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;   // stream 1's state was merged into stream 0
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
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
    for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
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
    } else if constexpr (OKC_RED4) {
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
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  if (OKC_MRGDBG) DBG(7);   // (debug: reds issued)
  // OKC_MERGE2 (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  constexpr bool MRG2 = OKC_MERGE2;   // (the cluster path returned above)
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  // OKC_MERGE3: the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if (OKC_MRGDBG) DBG(6);   // (debug: every thread's reds performed)
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
    DBG(4);
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // OKC_PINDIV: keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
    if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
      // sense-reversing barrier: the last split to arrive resets the key counter and flips this request's flag;
      // the others wait for the flip (no departure counter: no extra atomic round trip after the finalize).
      // OKC_SENSE2: the flag was read in the prologue (it can only flip after every split has arrived)
      int* flag = p.ws_cnt + 24576 + bp;
      int sense;
      if (OKC_SENSE2) sense = S.sense;
      else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
      const int mine = end - start;
      int old;   // acq_rel: the last arrival synchronizes with every earlier one, then releases the flag
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
      if (old + mine == n_keys) {
        p.ws_cnt[bp] = 0;
        asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
          if (v != sense) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0 && OKC_PARITY) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      else old = atomicAdd(c, mine);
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
        if (OKC_SPINDBG && spin > (1 << 20)) {   // debug builds: report and give up instead of hanging
          printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
                 blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
          break;
        }
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    DBG(4);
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
    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
      csync<WS, NT>();
      if (tid == 0) {   // the last CTA out resets both counters (every CTA has left the wait by then)
        const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
        if (old + 1 == nact) {
          p.ws_cnt[bp] = 0;
          p.ws_cnt[16384 + bp] = 0;
        }
      }
    }
    DBG(5);
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    else old = atomicAdd(p.ws_cnt + bp, mine);
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  DBG(4);
  if (S.flag) {
  if constexpr (!MRG2) gpu_fence();
  DBG(14);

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
  DBG(5);
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
  }
  }
  if constexpr (CONT) csync<WS, NT>();   // consumers' shared memory is reused by the next segment
  else __syncthreads();                   // shared memory is reused by the next segment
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
  if constexpr (!OKC_MERGE3) gpu_fence();   // (OKC_MERGE3: thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  constexpr bool PAR = OKC_PARITY;
  if (tid == 0 && PAR) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    else old = atomicAdd(ac, 1);
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      if (OKC_W0ENABLE) {   // the per-SM rank registration (read by every CTA at kernel start, before arriving here)
        cnt[2] = 0;
        cnt[3] = 0;
        for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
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
  } else if (tid == 0 && OKC_SENSE) {   // sense-reversing grid barrier (flag at cnt[8]): no departure counter
    int sense;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
    if (old + 1 == G) {
      cnt[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
        if (v != sense) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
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
  if (!OKC_SENSE && !PAR) {
    csync<WS, NT>();
    if (tid == 0) {
      const int old = atomicAdd(cnt + 1, 1);
      if (old + 1 == G) {
        cnt[0] = 0;
        cnt[1] = 0;
        cnt[2] = 0;   // weighted partition: arrivals, placement flag, per-SM ranks
        cnt[3] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    }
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
  DBG(0);
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // OKC_SPEC (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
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
    chunk = (chunk + 15) & ~15;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // OKC_UNEV: splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    const int unev_tiles = (n_keys + 63) >> 6;
    const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
    if (unev) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
      const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(unev_tiles * w_s / wn) * 64;
      end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
    }
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (OKC_SPEC: an empty split only on the real length)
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
    seq = seq_ld;   // (OKC_SPEC miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // OKC_W0EARLY: the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  // OKC_W0L1: the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);   // (8 counters: no single hot address)
  }
  if (w0g && threadIdx.x == 32) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int Gx = gridDim.x;
    const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);   // launch generation (G registrants per launch)
    w0g_gen = (int)(og / (unsigned)Gx);
    w0g_par = w0g_gen & 1;
    if (og % (unsigned)Gx == (unsigned)Gx - 1) {   // the launch's last registrant: clear the copy the next launch uses
      for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
      p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
    }
    w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
    if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
    if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
    __threadfence();
    atomicAdd(p.ws_cnt + 32001, 1);   // registered (monotonic: launch g is complete at (g + 1) * G)
    w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
  }
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // OKC_FPART: warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;   // (compile time: no run-time branch in the main flow)
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment() skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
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
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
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
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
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
      if (OKC_PTPF && mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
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
  if (threadIdx.x == 0) FPRO_STAMP(40);
  const int64_t T0 = S.cum[p.B];
  // OKC_SEGK: every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
  // (OKC_SWAPHALF, experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {   // (OKC_FPART: computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    // CTAs c and c + G/2 are dispatched to the same SM, and the first one dispatched runs faster: give the first
    // half of the grid OKC_WSPLIT per mille of the keys
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (w0on) {
    // The two CTAs sharing an SM do not progress equally (the first one dispatched gets more issue slots), so
    // give the first one a larger share: slot 2 * SM + arrival rank. Every CTA waits until all have registered;
    // any SM with more than two (another kernel holding SMs) falls back to the even split.
    if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
      unsigned smid = w0_smid;
      int* reg = p.ws_cnt + 31000;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      if (!OKC_W0EARLY) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
        if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);   // (OKC_W0FORCEBAD: test the even-split fallback)
        if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;   // who took this SM's slot
        gpu_fence();
        atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
      }
      int v;
      SPIN_T0;
      if (OKC_W0SPREAD) {   // every CTA registered: counter k holds the CTAs c with c % 8 == k
        for (int k = 0; k < 8; ++k) {
          const int need = (G - k + 7) >> 3;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
            if (v >= need) break;
            SPIN_CHECK;
          }
        }
      } else {
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
        }
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (OKC_W0BID && !v) {   // rank by blockIdx order on the SM (the lower index gets the issue-slot priority)
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (w0g) {
    if (threadIdx.x == 32) {
      const unsigned smid = (unsigned)w0g_rank >> 2;
      int rank = w0g_rank & 3;
      int v;
      const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
        if ((int)((unsigned)v - need) >= 0) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (SEGK > 0 && !fpart) {   // virtual -> real key positions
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
  if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
    if constexpr (L == 8 || OKC_FLATCOOP1C) {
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
  if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
    // OKC_PGCONT: the page-index TMA ring's barriers set up once per launch; slots and phases continue across this
    // CTA's segments (no per-segment re-init of an mbarrier an earlier async copy completed)
    if (threadIdx.x == Cfg<L, FLAT>::NT) {
      for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
      S.pgc = 0;
      mbar_fence_init();
    }
    __syncthreads();
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {   // continuous pipeline: stage barriers set up once per launch
    if (threadIdx.x == 0) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
      }
      mbar_fence_init();
    }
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
  if (!fpart) __syncthreads();   // (OKC_FPART: warp 0 wrote the list before the barrier above)
  if (threadIdx.x == 0) FPRO_STAMP(41);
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
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            OKC_CONT ? tb : 0, 0,
                            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();   // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8 || OKC_FLATCOOP1C) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
  Params p = p0;
  p.pdlf = pdl ? 1 : 0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // (OKC_COOPGUARD) the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative); flat kernel
  // (slot 0, the run-time-mode build, only serves the sm_80 emulation of clusters: not built for sm_90)
  static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
            (int)grid.x <= 2 * nsm) ? nsm : 0;
  const bool cl = cs > 1 && clusters;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (OKC_SPEC; the kernel verifies and falls back)
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (!p.flat && cs > 1 && !clusters) kern = kn[0];   // (sm_80 emulation of clusters: run-time mode)
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;   // (OKC_CLSM: one cluster CTA per SM)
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
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, 1};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma) {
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
  TORCH_CHECK(!(OKC_QL2 && flat && L == 8 && rope), "OKC_QL2: the flat q_len 8 kernel has no RoPE tables");   // attn-a
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.scratch = scratch.data_ptr<float>();
  p.bar = bar.data_ptr<int>();
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
  TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
  p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
  p.w0 = (int)((tma >> 2) & 4095);
  if (p.w0 == 0) p.w0 = 1024;
  if (p.tma) {
    const long long rows = k_cache.numel() / (Hkv * 64);
    p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
    p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
  } else {
    memset(&p.tk, 0, sizeof(p.tk));
    memset(&p.tv, 0, sizeof(p.tv));
  }
  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;   // programmatic dependent launch (off by default)
  TORCH_CHECK(L == 8, "attn-a q_len 8 build: q_len 8 only");   // (the other calls use the production ATT7)
  launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
"""

ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""

_ATT7 = None

def _att7():
    global _ATT7
    if _ATT7 is None:
        import os
        from torch.utils.cpp_extension import load_inline
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major >= 9 else "")
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
        _ATT7 = load_inline(name=f"muse_att_v298w1ql2pl2pr_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-O3", f"-DOKC_SM90={1 if major >= 9 else 0}", "--expt-relaxed-constexpr"],
                            verbose=False)
    return _ATT7


_ATT7Q = None


def _att7q():
    global _ATT7Q
    if _ATT7Q is None:
        import os
        from torch.utils.cpp_extension import load_inline
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major >= 9 else "")
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
        _ATT7Q = load_inline(name=f"muse_att_v298w1ql2pl2prq8_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7Q_CUDA_SRC,
                            functions=["run"], extra_cuda_cflags=["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-O3", "-DOKC_QD2=1", "-DOKC_HX=7", f"-DOKC_SM90={1 if major >= 9 else 0}", "--expt-relaxed-constexpr"],
                            verbose=False)
    return _ATT7Q

_WS7 = {}

_NUM_SMS7 = {}

def _workspace7(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets
    them), each followed by sentinel words -- see _guarded / _check_guards."""
    key = str(device)
    ws = _WS7.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = tuple(_guarded(t) for t in (
            torch.zeros(n * 64, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device)))
        _WS7[key] = ws
    return ws

def _num_sms7(device):
    key = str(device)
    if key not in _NUM_SMS7:
        _NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS7[key]

_TUNED7 = {
    # (Oct 26 14:16-14:21, podbench_multi 15 rounds x2: b32 q8 sliding at 4 splits per request -- 128 CTAs, one per SM --
    # 16.10 -> 15.50 us; 3 splits +13%, 5 +10.6%, 6 +3.1%: since the faster per-request q8 loop (LATESYNCN, QKFIRST))
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    # (Oct 26 14:44-14:48: b1 q1 full with the cooperative finalize over 8 copies: GPU-1 plan sweep -1.6%, podbench_multi
    # 12 rounds 12.30 -> 12.00 us; coop with 1/2/4 copies +26/+16/+4%: same-address red serialization of 250 splits)
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),   # (experiment: 252 instead of 264 splits)
}

OKC_FLATCOOP = 1

OKC_PDL = 0      # launch with programmatic dependent launch (for a fused layer: overlaps the qkv GEMM's tail)

OKC_FLAT1B = 0   # q_len 1, one full-layer request: flat kernel (Oct 26 00:14: the per-request coop plan, 264 splits, 4 copies, is now faster: f1 13.2 -> 12.6 us)

OKC_PLAIN8 = 1   # q_len 8 sliding, >= 16 requests: plain split-KV, ~1 CTA per SM

OKC_F2 = 0   # must match the CUDA macro OKC_F2 (q_len 8 flat: 1 CTA per SM, two streams)

OKC_S2 = 0   # must match the CUDA macro OKC_S2 (q_len 8 per-request kernels: 2 streams, 1 CTA per SM)

OKC_W0_L1 = 1024   # flat: first CTA's share on each SM, /1024 (uneven shares measured slower: the faster CTA is not always the first)

OKC_W0_PR = 1024   # per-request coop grids, one request, more splits than SMs: first-wave tile weight /1024

OKC_W0_L8 = 1135   # q_len 8 flat: the lower-blockIdx CTA of each SM takes 1135/2048 (Oct 25 re-sweeps: bottom 1130-1140; 1180 overloads it)

def _plan7(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _num_sms7(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        # full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair;
        # several workspace copies spread the end-of-run atomics (H200: b32 L1 206 us with 8 vs 237 with 1)
        ft = sms if (L == 8 and OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
        # one workspace copy since the 16-byte merge atomics and the parity barriers (v101: q_len 1 b16 91.4 -> 90.0,
        # b32 167.7 -> 166.1 with 264 CTAs; q_len 8 b32 199.6 -> 198.0); single requests keep their copies (contention)
        return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if L == 8 and OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
        target = sms   # two tile streams per CTA, one CTA per SM (the kernel's OKC_S2)
    if not window:
        if L == 1 and B == 1 and OKC_FLAT1B:
            # one long request, q_len 1: the flat kernel (producer warps) over 2 CTAs per SM (H200: 14.4 -> 13.9 us)
            return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
        # one long request: plain split-KV over 2 CTAs per SM (clusters measured slower here); q_len 8: 252 CTAs
        # and 8 workspace copies (H200 b1: 20.7 -> 19.75 us vs 264 and 4)
        if L == 8:
            n = max(1, min(tiles, ((target * 21) // 22) // reqs))
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
        n = max(1, min(tiles, target // reqs))
        # (q_len 1: the last CTA finalizes, over 4 workspace copies -- Oct 26 00:26, f1 per-request: coop 13.0-13.1 us,
        # last-CTA 12.6-12.9, one copy 15.2, two 14.0, eight 12.9-13.2; the flat kernel 13.6)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
    if L == 1 and reqs < 24:
        # judge timings: plain split-KV with one tile per CTA and a single workspace copy beats clusters here
        # (Oct 25 21:36, after the cheaper merges: b1 33 splits (one tile each) 6.6 -> 6.5 us vs 32, b16 16 splits
        # 9.4 -> 9.2 us vs 12)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16 and OKC_PLAIN8:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize (every CTA
        # normalizes a slice of the 128 rows) beats clusters since the inlined finalizes (H200 b1: 13.0 -> 10.2 us)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)   # (one copy since v101: b1 9.8 -> 9.6 us)
    if L == 8 and reqs >= 16 and OKC_PLAIN8:
        # q_len 8, many requests: plain split-KV with about one CTA per SM (H200 since the inlined last-CTA
        # finalize: b16 19.0 -> 17.2 us vs clusters of 8, b32 22.0 -> 21.1 us vs two CTAs per SM); the cooperative
        # finalize helps at 8 splits per request (b16 16.2 -> 15.85 us), and at 4 (b32) since the parity barriers
        # (v102: 20.15 -> 19.55 us); b32: two CTAs per SM (8 splits) since v126 (19.4 -> 18.25 us)
        n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # many requests: clusters no longer fit one CTA per SM (GPC sizes: 32 clusters of 4 put 16 CTAs two to
        # an SM, which then finish last); plain split-KV spreads evenly (H200: b32 q8 27.7 -> 23.5, q1 14.4 -> 13.1)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    # sliding window: one cluster per (request, KV pair); keep the grid small enough that all clusters
    # are resident at once
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16   # one CTA per SM: clusters of 8 fit 15 per 132 SMs (GPC sizes), so stay below
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and ncl > 1:
        ncl -= 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))

_CL7 = {}

def _cluster_bufs7(n_ctas, L, device):
    """sm_80 emulation buffers for the cluster path (unused on sm_90 beyond a
    pointer), each followed by sentinel words -- see _guarded."""
    key = str(device)
    need = n_ctas * (L * 16 * 64 + 1024)
    cur = _CL7.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
        cur = tuple(_guarded(t) for t in (
            torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
            torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)))
        _CL7[key] = cur
    return cur

SCRATCH_GUARD = 1 << 16   # sentinel words after each buffer my glue allocates: wide enough for far overruns (v154m-style state ~4K words out)

SCRATCH_SENTINEL = 0x5EADBEEF

_INV_FREQ_CACHE = {}

def _inv_freq(theta, device):
    key = (float(theta), str(device))
    t = _INV_FREQ_CACHE.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, device=device)
        _INV_FREQ_CACHE[key] = t.float().contiguous()
    return t

def _launch7(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _plan7(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _TUNED7.get((B, L, bool(window), pairs))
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
                plan["nc"] = max(1, min(plan["ncl"], 4))
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # bit 0: TMA loads (compiled out by default); bit 1: cooperative finalize (all CTAs resident)
    # cooperative finalize: only for the long single-request grids (their last-CTA finalize reads and zeroes
    # tens of KB from one SM); the short sliding grids finalize faster in one CTA (measured on H200)
    if flat:   # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(OKC_FLATCOOP and L == 8 and
                                        n_splits * pairs <= 2 * _num_sms7(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _num_sms7(device))))
    w0 = int(plan.get("w0", (OKC_W0_L1 if L == 1 else OKC_W0_L8) if (flat and (coop or L == 1)) else
                      (OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
    use_pdl = OKC_PDL if pdl is None else bool(pdl)
    tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
    n_ctas = n_splits * (1 if flat else B) * pairs
    scratch, bar = _cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    (_mod or (_att7q() if L == 8 else _att7())).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, scratch, bar, tma)
    return out

def _supported7(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

_GUARDS = []

_GUARDED_IDS = set()

def _guarded(t):
    nbytes = t.numel() * t.element_size()
    words = (nbytes + 3) // 4
    full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
    full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
    v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
    _GUARDS.append((full, words))
    _GUARDED_IDS.add(id(v))
    return v

def _att_fits7(data, cfg):
    """The attention entry's launcher host-checks these sizes (32-bit index math, OKC_OFF32) and raises otherwise;
    mirrored here so such shapes take SGLang's FA3 instead (fuzz: batch 64 x 150k context exceeds the caches' 4 GB)."""
    kc, vc = data["k_cache"], data["v_cache"]
    rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
    return (kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31)
            and data["page_table"].numel() < (1 << 31)
            and cfg["batch"] * cfg["q_len"] * QKV_ROWS < (1 << 31)
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

import torch

from torch.utils.cpp_extension import load_inline


# ---- attn-a: S15's attention (ATT7, QL2 + PL2) where the decoder takes it; the board's kernel otherwise
_board_kernel_fn = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    if _supported7(cfg) and _att_fits7(data, cfg):
        return _launch7(data)
    return _board_kernel_fn(data)
