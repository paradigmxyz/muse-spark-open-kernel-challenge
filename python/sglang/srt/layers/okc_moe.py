"""NVFP4 W4A16 routed experts for Muse Spark on Hopper, from one weight bank (replaces the Marlin path).

Where it plugs in:
  * MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin calls process_weights_after_loading(layer) first.
    When this module accepts the layer, it builds the okc bank from the native NVFP4 parameters (a lossless
    reorder of the E2M1 codes and E4M3 scales; the global scales stay FP32; under ROUNDING "stock", blocks under an
    E4M3-subnormal scale take stock's effective value, 0, see below) and frees the natives. Marlin's
    tensors are never created, so the layer holds one copy of its experts, as stock does.
  * MuseSpark1xFp4Experts._forward_marlin calls forward(...) when the layer holds an okc bank. The output is the
    local experts' post-normed, routing-weighted sum [T, H] in BF16, the same tensor stock's Marlin path hands to
    the all-reduce that follows (nothing here crosses that all-reduce).
  * ENABLED = False restores stock behaviour exactly: no bank is built and every layer runs stock Marlin.

Paths by token count T (shape ranges only, never by data; path_for_tokens):
  T <= 256          decode: okc_moe_align_kernel (one CTA, this rank's local_start read in-kernel), okc_w4a16 GEMM 1
                    with SwiGLU in its epilogue, okc_w4a16 GEMM 2, okc_moe_post_norm_tile_kernel.
  256 < T < 512     pf_cold: every local expert through okc_w4a16 on a layout of the local pairs only
                    (pf_cold_align_kernel, align block 32).
  T >= 512          hybrid: experts with >= hot_min pairs in the step are dequantized per call to BF16 (exact
                    e2m1 x e4m3; the FP32 global scale is applied later in FP32) and run through torch._grouped_mm;
                    the rest run through okc_w4a16 (block 32 below 2048 tokens, 16 above).
  A process whose prefill self-tests fail runs T > 256 through the decode kernels with SGLang's own expert map and
  moe_align_block_size (decode_big), or, from 2048 tokens, all experts on the grouped GEMM (two_phase).

Self-test and fallback (once per process, in the first NVFP4 MoE layer's hook, while its native tensors exist):
  every okc_w4a16 config any T can pick, the align, the post-norm, the prefill paths and CUDA-graph replays are
  checked against FP32 references on synthetic routing with that layer's weights, then warm_all() compiles every
  NVRTC/Triton variant any T can launch. The outcome is one plan per process:
    level 0  a check the decode range needs failed -> this process declines every layer: stock Marlin, exactly as
             without this module (the natives are still there, nothing was freed).
    level 1  a layer whose E4M3 scales the kernels do not decode as stock does (the sign bit set, NaN, or +0 with
             nonzero codes: the decode reads +0 as 2^-15) is declined at its own hook: stock Marlin for that layer only.
    level 2  after load (natives freed), to_marlin(layer) rebuilds the native tensors from the okc bank (the reorder
             is a bijection: bit for bit, but for the zeroed subnormal-scale blocks under ROUNDING "stock", which stock
             computes as 0 either way) and runs SGLang's own Marlin preparation on them, then frees the okc bank.
             forward() does this itself if a launch fails before the first CUDA-graph capture. Transient: one layer's
             bank extra. Once a capture began, a failure re-raises instead (a graph may read every bank).
  No path ever holds two expert banks for a layer at rest.

Numerics (ROUNDING):
  "stock" (default): stock's rounding points, at stock's precision: the FP32 sum rounded to BF16, times the
           BF16-rounded global scale, rounded again; SwiGLU reads those BF16 values (fast-math SiLU); the post-norm
           uses stock's BF16 effective weight bf16(1 + w). Blocks under an E4M3-subnormal scale (bytes 0x01-0x07)
           are 0, as in stock: its E4M3-to-BF16 scale conversion is an exponent shift that is exact for normal scales
           and turns subnormal ones into ~1e-34, so their weights underflow to 0 in its BF16 dequant. Only FP32
           summation orders differ from stock's.
  "exact": FP32 accumulation, the FP32 global scale applied once to the FP32 sum, SwiGLU in FP32, one rounding to
           BF16 per GEMM; the post-norm gain 1 + w formed in FP32 from the BF16 parameter. Closer to the FP64 model,
           and further from stock's output than stock is from itself.
  Both keep every activation in BF16 or wider where stock does. gate/up share the gate column's global scale, as
  stock's Marlin path collapses them (the post-expert RMSNorm cancels the constant gain that leaves on each expert).

Vendored code (drop updated kernels in at the VENDOR markers; serving adaptations are marked "serving:"):
  muse_moe_w4a16/submission.py @ e4d31a7 (H-moe-6): _CU_SRC (okc_w4a16_d8: an 8-op E2M1 decode on the _D8_SLOTS
    bit layout, mma.sync m16n8k16 BF16 with FP32 accumulation; its XS1 variant okc_w4a16_d8x1 loads activations at
    use; DEC8 = 0 builds the previous 11-op decode on _LP_SLOTS, okc_w4a16_lp / _x1, for the self-test only),
    _CuKernel, _cu_kernel, _X1_CFG, _g1_cfg, _g2_cfg, _LP_SLOTS, _D8_SLOTS, _lp_as_bits, _cu_repack_w,
    _cu_repack_sf, _cu_repack, _cu_gemm, _block_size, okc_moe_post_norm_tile_kernel, the GEMM self-test helpers.
    From c7bbd90 (H-moe-5c): _G2_PARENT_KS4 and _PARENT_B16, whose bitwise checks the serving self-test keeps.
  muse_decode_layer/submission.py @ 66dc79c: okc_moe_align_kernel with local_start read in-kernel, ALIGN_MAX_NUMEL
    2048 and the self-test keyed by (config, align path).
  muse_prefill_layer/submission.py @ 420a3ce: the hybrid (pf_* kernels, _pf_layout, _pf_cold, _pf_experts, the
    thresholds and its self-tests); its dequant reads the _D8_SLOTS layout here.
"""

from __future__ import annotations

import gc
import logging
import time
import warnings
import weakref

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# ---- switches (module constants: no env var, no server flag) ------------------------------------------------
ENABLED = True           # False: every layer runs stock Marlin (the patch then changes nothing at runtime)
PREFILL_ENABLED = True   # False: T > 256 runs the decode kernels with SGLang's align (decode_big), no hybrid
ROUNDING = "stock"       # "stock" (stock's rounding points) or "exact" (see the module docstring)
K4_ENABLED = True        # GPT-6: load-time flag; block-16 agreement default (four contiguous K partials)
_K4_ACTIVE = K4_ENABLED  # preparation may fall back to old order on correctness failure, before any capture

N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32       # experts per rank under 8-way expert parallelism
HIDDEN = 4096            # the experts' hidden size (Muse's expert_hidden_size)
INTER = 4096             # moe intermediate size per expert
# The align block sizes, smallest first, capped at 16.
BLOCK_SIZE_M_CANDIDATES = (8, 16)
# okc_moe_align_kernel (one CTA) up to this many (token, expert) pairs; SGLang's expert map + moe_align_block_size
# above (only reachable when the prefill paths are off). The okc align takes numel <= this.
ALIGN_MAX_NUMEL = 2048
DECODE_MAX_TOKENS = ALIGN_MAX_NUMEL // TOP_K  # 256: every captured decode/verify graph is at or below this
POST_NORM_EPS = 1e-8
SELFTEST_LOCAL_START = 160  # the self-test's synthetic local_start (a multiple of 32 other than 0)
WARM_MAX_TOKENS = 16384     # warm_all() enumerates T = 1 .. this (every launch signature is constant above 2048)

_STOCK = ROUNDING == "stock"
# Self-test bound on rel L2 vs the FP32 reference. Stock rounding rounds where stock does (BF16 GEMM 1 output and
# global scales), which sits ~5e-3 from FP32 with a worst case near 8e-3 on H200; a broken kernel is off by O(1),
# and the bitwise checks against the 11-op decode guard the decode itself.
SELFTEST_REL_TOL = 2e-2 if _STOCK else 1e-2


def _log(*a):
    logger.info("[okc] " + " ".join(str(x) for x in a))


def _warn(*a):
    logger.warning("[okc] " + " ".join(str(x) for x in a))


def _cdiv(a, b):
    return -(-a // b)


def _np2(n):
    return 1 << max(0, int(n) - 1).bit_length()


# =================================================================================================================
# VENDOR: okc_moe_align_kernel (muse_decode_layer @ 66dc79c)
# =================================================================================================================

# serving: numel and n_blocks are not specialized on (no recompiles per token count beyond the constexprs).
@triton.jit(do_not_specialize=["numel", "n_blocks"])
def okc_moe_align_kernel(
    topk_ids_ptr,       # int32 [numel], global expert ids
    local_ids_ptr,      # int32 [numel] out: local expert id, -1 if not on this GPU
    sorted_ids_ptr,     # int32 [>= numel + local_count * (BLOCK_M - 1)] out
    block_experts_ptr,  # int32 [n_blocks] out
    n_padded_ptr,       # int32 [1] out
    scratch_ptr,        # int32 [2 * NUM_BINS] scratch: counters, then segment starts
    local_start_ptr,    # int32 [1], this GPU's first expert
    numel,
    local_count,
    n_blocks,
    BLOCK_M: tl.constexpr,   # the align block size
    NUM_BINS: tl.constexpr,  # power of 2 >= local_count
    NUMEL_P2: tl.constexpr,  # power of 2 >= numel and >= the CTA's thread count
    PAD_P2: tl.constexpr,    # power of 2 >= BLOCK_M
    NBLK_P2: tl.constexpr,   # power of 2 >= the most blocks the local experts can need
    N_EXP: tl.constexpr,     # 256: valid global IDs, with negative drop sentinels excluded
):
    # One CTA. Layout written (what moe_align_block_size gives Marlin): each local expert with
    # c > 0 pairs owns a segment of ceil(c / BLOCK_M) * BLOCK_M slots, in expert order, holding
    # its pair indices (t * top_k + k) and then the sentinel `numel`; block_experts[b] is the
    # expert of slots [b * BLOCK_M, (b + 1) * BLOCK_M), -1 past the end; n_padded the total.
    bins = tl.arange(0, NUM_BINS)
    tl.store(scratch_ptr + bins, tl.zeros([NUM_BINS], dtype=tl.int32))
    tl.debug_barrier()

    offs = tl.arange(0, NUMEL_P2)
    in_range = offs < numel
    gid = tl.load(topk_ids_ptr + offs, mask=in_range, other=-1)
    # Current stock preserves dropped global IDs; never wrap -1 into rank7 expert31.
    lid = gid - tl.load(local_start_ptr)
    is_local = in_range & (gid >= 0) & (gid < N_EXP) & (lid >= 0) & (lid < local_count)
    tl.store(local_ids_ptr + offs, tl.where(is_local, lid, -1), mask=in_range)
    lid0 = tl.where(is_local, lid, 0)
    # The counter's old value is the pair's rank within its expert.
    rank = tl.atomic_add(scratch_ptr + lid0, tl.full([NUMEL_P2], 1, tl.int32), mask=is_local)
    tl.debug_barrier()

    counts = tl.load(scratch_ptr + bins, volatile=True)
    counts = tl.where(bins < local_count, counts, 0)
    padded = (counts + (BLOCK_M - 1)) // BLOCK_M * BLOCK_M
    # Inclusive prefix sum over the experts, as a small masked matrix sum.
    ends = tl.sum(tl.where(bins[None, :] <= bins[:, None], padded[None, :], 0), axis=1)
    starts = ends - padded
    total = tl.sum(padded, axis=0)
    tl.store(n_padded_ptr, total)
    tl.store(scratch_ptr + NUM_BINS + bins, starts)
    tl.debug_barrier()

    base = tl.load(scratch_ptr + NUM_BINS + lid0, mask=is_local, other=0, volatile=True)
    tl.store(sorted_ids_ptr + base + rank, offs, mask=is_local)

    j = tl.arange(0, PAD_P2)
    pad_pos = (starts + counts)[:, None] + j[None, :]
    pad_mask = j[None, :] < (padded - counts)[:, None]
    tl.store(sorted_ids_ptr + pad_pos, tl.zeros([NUM_BINS, PAD_P2], dtype=tl.int32) + numel, mask=pad_mask)

    blk = tl.arange(0, NBLK_P2)
    blk_start = blk * BLOCK_M
    owner = tl.sum((ends[None, :] <= blk_start[:, None]).to(tl.int32), axis=1)
    owner = tl.where(blk_start < total, owner, -1)
    tl.store(block_experts_ptr + blk, owner, mask=blk < n_blocks)


# =================================================================================================================
# VENDOR: okc_moe_post_norm_tile_kernel (muse_moe_w4a16 @ e4d31a7)
# =================================================================================================================

@triton.jit
def okc_moe_post_norm_tile_kernel(
    y_ptr,        # bf16 [M, TOPK, H], the second expert GEMM's output (rows of non-local slots unwritten)
    local_ids_ptr,  # int32 [M * TOPK], -1 for non-local slots
    topk_w_ptr,   # fp32 [M * TOPK]
    norm_w_ptr,   # the post-expert RMSNorm's weight [H] (BF16 here; applied as gain + w in FP32)
    out_ptr,      # bf16 [M, H]
    eps,
    gain,         # serving: the norm's gain center (1.0 with the raw BF16 parameter, 0.0 with an effective weight)
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # One program per token loads all TOPK rows at once as one masked [TOPK, BLOCK_H] tile (non-local slots are
    # masked off, so they cost no memory traffic and their unwritten rows are never read), then takes the TOPK sums
    # of squares in one reduction and the weighted sum over the slots in another. FP32 math; the FP32 summation
    # order is a tree over the tile.
    t = tl.program_id(0)
    k = tl.arange(0, TOPK)
    cols = tl.arange(0, BLOCK_H)
    cmask = cols < H
    w = gain + tl.load(norm_w_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    lid = tl.load(local_ids_ptr + t * TOPK + k)
    g = tl.load(topk_w_ptr + t * TOPK + k)
    valid = lid >= 0
    rows = t * TOPK + k
    yk = tl.load(y_ptr + rows[:, None] * H + cols[None, :], mask=valid[:, None] & cmask[None, :], other=0.0)
    yk = yk.to(tl.float32) * w[None, :]
    ms = tl.sum(yk * yk, axis=1) / H
    coef = tl.where(valid, g / tl.sqrt(ms + eps), 0.0)
    acc = tl.sum(yk * coef[:, None], axis=0)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16), mask=cmask)


# =================================================================================================================
# VENDOR: okc_w4a16, NVFP4 W4A16 grouped GEMM in CUDA (muse_moe_w4a16 @ e4d31a7). Compiled in-process by NVRTC,
# launched with the driver API on torch's current stream, so CUDA-graph capture records it.
# serving: STOCK_ROUND (the ROUNDING = "stock" epilogue) is the only change to the source.
# =================================================================================================================

_CU_SRC = r'''


// Config macros, prepended by the host: KDIM NOUT NW TOPK_A BLK TS R D GATED KSPLIT NTHREADS MINB STOCK_ROUND,
// and KNAME (the kernel's name, okc_w4a16_lp_m<MINB> with DEC8 = 0, so a profile shows which occupancy config ran).
// DEC8 (decode, default 1) and XS1 when set; the 8-op decode's kernels are named okc_w4a16_d8[x1]_m<MINB>.
// serving: STOCK_ROUND = 1 (the stock-rounding epilogue) appends _sr to every kernel name.

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define KG (KDIM / 64)
#define NBW (NW / 16)
#define NRB (GATED ? 2 * R : R)
#define KGW (KG / KSPLIT)  // column groups per warp

static __device__ __forceinline__ uint4 ld_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// bf16x2 product, exact here (E2M1 x E4M3 fits BF16), subnormal inputs kept (no .ftz for bf16).
static __device__ __forceinline__ u32 bf2mul(u32 x, u32 s) {
  u32 d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(s), "r"(0x80008000u));
  return d;
}

// E2M1 -> bf16x2 equal to value * 2^-126 (Marlin's trick: a code's 3 magnitude bits sit on the low
// exponent bits and the top mantissa bit, bits 8-6 / 24-22, its sign on bit 15 / 31; code 1 is a
// subnormal). Lane-packed layout (prepare's _cu_repack_w, a lossless bit permutation within each
// 32-bit word): the 8 codes of a k-step are placed so that the 4 fragment registers come out as
//   a0 = W & M, a1 = (W << 6) & M, a2 = ((W << 3) & E) | ((W << 2) & S), a3 = ((W >> 4) & E) | ((W << 1) & S)
// (11 integer ops per 8 values, against 15 for 4 x Marlin's mask/shift/merge on shifted copies).
// Per 16-bit half, magnitude base bit / sign bit: a0 6 / 15, a1 0 / 9, a2 3 / 13, a3 10 / 14.
#define LP_E 0x01C001C0u
#define LP_S 0x80008000u
#define LP_M 0x81C081C0u

// DEC8 = 1 (default): an 8-op decode on a second lossless bit permutation (prepare's _D8_SLOTS):
//   a0 = W & M, a1 = (W << 6) & M, a2 = (W << 3) & M, a3 = (lo | hi) & M with {lo, hi} = mul.wide.u32(W & D8_L, 8452).
// a3's 8 bits sit at 10, 11, 13, 14, 26, 27, 29, 30; one 64-bit multiply by 2^2 + 2^8 + 2^13 places three shifted
// copies of them at once. The 24 copies land on distinct bit positions (no carries), and every M position gets a bit
// from exactly one of the two product words, so the OR and the mask leave exactly a3. 5 LOP3 + 2 shifts + 1 IMAD.WIDE
// per 8 values instead of 6 LOP3 + 5 shifts: the same BF16 operands bit for bit, 3 fewer instructions per word.
// (Credit: the technique, an 8-op E2M1 decode that uses a constant multiply as a carry-free bit gather, is from the
// public lee101/openkernels history; this layout, shifts, masks and multiplier were worked out separately.) DEC8 = 0: the 11-op decode above.
#ifndef DEC8
#define DEC8 1
#endif
#if DEC8
#define D8_L 0x6C006C00u
static __device__ __forceinline__ u32 d8_gather(u32 t) {
  u32 lo, hi;
  asm("{\n\t.reg .b64 p;\n\tmul.wide.u32 p, %2, 8452;\n\tmov.b64 {%0, %1}, p;\n\t}" : "=r"(lo), "=r"(hi) : "r"(t));
  return (lo | hi) & LP_M;
}
#endif

// Two E4M3 scales (low byte: row g, high byte: row g + 8) -> bf16x2 splats of scale * 2^119.
// cvt.rn.f16x2.e4m3x2 is exact (subnormals included); FP16 -> BF16 is a shift plus an exponent
// rebias (112) plus 119, exact for every non-negative nonzero E4M3 scale (all are normal FP16, and the top one,
// 448 * 2^119, is finite). The rebias also applies to +0, giving an effective scale of 2^-15 instead of 0: harmless
// when the block's codes are zero, as NVFP4 quantization writes them. Negative scales are not NVFP4 block scales.
static __device__ __forceinline__ void cvt_scales(u16 s2, u32& sg, u32& sg8) {
  u32 h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(s2));
  const u32 b = ((h >> 3) & 0x1FFF1FFFu) + 0x73807380u;
  sg = __byte_perm(b, 0u, 0x1010);
  sg8 = __byte_perm(b, 0u, 0x3232);
}

static __device__ __forceinline__ void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ u16 f2bf(float x) {
  u16 r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

#if STOCK_ROUND
// serving: x rounded to BF16 (nearest even) and widened back, for the stock-rounding epilogue.
static __device__ __forceinline__ float bfr(float x) { return __uint_as_float(((u32)f2bf(x)) << 16); }
#endif

static __device__ __forceinline__ u32 word4(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// One 64-column group: 4 k-steps x NRB row blocks x TS token subtiles of mma.
static __device__ __forceinline__ void kgroup(float (&acc)[NRB][TS][4], const uint4 (&w)[NRB],
                                              const u16 (&sv)[NRB], const uint4 (&x)[TS][2]) {
  u32 sg[NRB], sg8[NRB];
#pragma unroll
  for (int r = 0; r < NRB; ++r) cvt_scales(sv[r], sg[r], sg8[r]);
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int r = 0; r < NRB; ++r) {
      const u32 q = word4(w[r], ks);
      u32 a[4];
      a[0] = bf2mul(q & LP_M, sg[r]);                                  // row g,     k 2t, 2t+1
      a[1] = bf2mul((q << 6) & LP_M, sg8[r]);                          // row g + 8, k 2t, 2t+1
#if DEC8
      a[2] = bf2mul((q << 3) & LP_M, sg[r]);                           // row g,     k 2t+8, 2t+9
      a[3] = bf2mul(d8_gather(q & D8_L), sg8[r]);                      // row g + 8, k 2t+8, 2t+9
#else
      a[2] = bf2mul(((q << 3) & LP_E) | ((q << 2) & LP_S), sg[r]);     // row g,     k 2t+8, 2t+9
      a[3] = bf2mul(((q >> 4) & LP_E) | ((q << 1) & LP_S), sg8[r]);    // row g + 8, k 2t+8, 2t+9
#endif
#pragma unroll
      for (int s = 0; s < TS; ++s) {
        const uint4& x0 = x[s][ks >> 1];
        const u32 b0 = (ks & 1) ? x0.z : x0.x;
        const u32 b1 = (ks & 1) ? x0.w : x0.y;
        mma16816(acc[r][s], a, b0, b1);
      }
    }
  }
}

// Scale, optional SwiGLU, BF16 store of one unit's accumulators (warp-wide: uses __shfl_sync).
static __device__ __forceinline__ void epilogue(const float (&acc)[NRB][TS][4], const int (&mypair)[TS], int rg,
                                                float f, int numel, u16* __restrict__ OUT, int g, int t) {
#pragma unroll
  for (int s = 0; s < TS; ++s) {
    // C fragment columns 2t, 2t+1 are tokens s*8 + 2t (+1), whose pair ids lanes 8t (+4) hold.
    const int p0 = __shfl_sync(0xffffffffu, mypair[s], 8 * t);
    const int p1 = __shfl_sync(0xffffffffu, mypair[s], 8 * t + 4);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#if STOCK_ROUND
        // serving: stock's rounding points: the FP32 sum to BF16, times the BF16 global scale f, to BF16 again;
        // SwiGLU reads those BF16 values (SiLU with __expf and __fdividef, as a --use_fast_math build does).
        float x = bfr(bfr(acc[r][s][i] * 128.0f) * f);
#if GATED
        const float up = bfr(bfr(acc[r + R][s][i] * 128.0f) * f);
        x = __fdividef(x, 1.0f + __expf(-x)) * up;
#endif
#else
        float x = acc[r][s][i] * f;
#if GATED
        const float up = acc[r + R][s][i] * f;
        x = x / (1.0f + __expf(-x)) * up;
#endif
#endif
        v[i] = x;
      }
      const int n0 = (rg * R + r) * 16 + g;
      if (p0 < numel) {
        OUT[(u64)p0 * NOUT + n0] = f2bf(v[0]);
        OUT[(u64)p0 * NOUT + n0 + 8] = f2bf(v[2]);
      }
      if (p1 < numel) {
        OUT[(u64)p1 * NOUT + n0] = f2bf(v[1]);
        OUT[(u64)p1 * NOUT + n0 + 8] = f2bf(v[3]);
      }
    }
  }
}

// XS1 = 1 loads each column group's activation fragments where kgroup uses them, instead of one group
// ahead in a second register buffer (one-warp configs; the weight ring is unchanged).
#ifndef XS1
#define XS1 0
#endif

// Layouts (built in prepare):
//  Wq [E][NW/16][KDIM/64][32 lanes] uint4: lane (g, t) = 4g + t, word ks holds the 8 E2M1 codes of
//     its m16n8k16 A fragment for k-step ks of the 64-column group, bit-permuted as the decode reads.
//     Within a 64-column group, thread t's fragments for the 4 k-steps cover physical columns
//     [16t, 16t + 16) (a permutation of k applied to W here and to X below), so one 16-value scale
//     group per thread and row per column group, and its activations are 32 contiguous bytes.
//  Sq [E][NW/16][KDIM/64][32 lanes] u16: the two E4M3 scales (rows g, g + 8) of group 4kg + t.
// Work: a unit is (align block of BLK tokens, R row blocks of 16). KSPLIT == 1: one warp per unit,
// persistent over warps. KSPLIT > 1: one CTA (KSPLIT warps) per unit, persistent over CTAs; warp w
// takes column groups [w * KGW, (w + 1) * KGW) and the partial sums are added in SMEM in a fixed
// order (deterministic) before warp 0 runs the epilogue.
extern "C" __global__ void __launch_bounds__(NTHREADS, MINB)
KNAME(const u16* __restrict__ X, const uint4* __restrict__ Wq, const u16* __restrict__ Sq,
               const float* __restrict__ GS, u16* __restrict__ OUT, const int* __restrict__ sorted_ids,
               const int* __restrict__ block_experts, const int* __restrict__ n_padded, int numel) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
#if KSPLIT == 1
  const int u0 = blockIdx.x * (NTHREADS / 32) + (threadIdx.x >> 5);
  const int ustep = gridDim.x * (NTHREADS / 32);
  const int kgb = 0;
#else
  const int u0 = blockIdx.x;
  const int ustep = gridDim.x;
  const int wk = threadIdx.x >> 5;
  const int kgb = wk * KGW;
  __shared__ float red[KSPLIT][NRB * TS * 4][32];
#endif
  const int num_m = n_padded[0] / BLK;
  const int n_rg = NOUT / (16 * R);
  const int total = num_m * n_rg;
  for (int u = u0; u < total; u += ustep) {
    const int mb = u % num_m;
    const int rg = u / num_m;
    const int e = block_experts[mb];
    if (e < 0) continue;  // warp-uniform
    int mypair[TS];
    const uint4* xp[TS];
#pragma unroll
    for (int s = 0; s < TS; ++s) {
      const int j = s * 8 + g;
      int p = numel;
      if (j < BLK) p = sorted_ids[mb * BLK + j];
      mypair[s] = p;
      const int row = (p < numel) ? p / TOPK_A : 0;  // padding columns read row 0, never stored
      xp[s] = reinterpret_cast<const uint4*>(X + (u64)row * KDIM + t * 16) + kgb * 8;
    }
    const uint4* wp[NRB];
    const u16* sp[NRB];
#pragma unroll
    for (int r = 0; r < NRB; ++r) {
      const int nb = (r < R) ? rg * R + r : NOUT / 16 + rg * R + (r - R);
      const u64 base = ((u64)e * NBW + nb) * (u64)(KG * 32) + (u64)kgb * 32 + lane;
      wp[r] = Wq + base;
      sp[r] = Sq + base;
    }
    float acc[NRB][TS][4];
#pragma unroll
    for (int r = 0; r < NRB; ++r)
#pragma unroll
      for (int s = 0; s < TS; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][s][i] = 0.0f;

    // A register ring of D column groups of weights and scales (slot d holds group kg0 + d and
    // is refilled with group kg + D right after it is read), activations one group ahead in two
    // buffers alternating with the parity of d (D is even).
    uint4 wr[D][NRB];
    u16 sr[D][NRB];
#pragma unroll
    for (int d = 0; d < D; ++d) {
#pragma unroll
      for (int r = 0; r < NRB; ++r) {
        wr[d][r] = ld_stream(wp[r] + d * 32);
        sr[d][r] = __ldg(sp[r] + d * 32);
      }
    }
#if !XS1
    uint4 xa[TS][2], xb[TS][2];
#pragma unroll
    for (int s = 0; s < TS; ++s) {
      xa[s][0] = __ldg(xp[s]);
      xa[s][1] = __ldg(xp[s] + 1);
    }
#endif
#pragma unroll 1
    for (int kg0 = 0; kg0 < KGW; kg0 += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        const int kg = kg0 + d;
        uint4 w[NRB];
        u16 sv[NRB];
#pragma unroll
        for (int r = 0; r < NRB; ++r) {
          w[r] = wr[d][r];
          sv[r] = sr[d][r];
        }
        if (kg + D < KGW) {
#pragma unroll
          for (int r = 0; r < NRB; ++r) {
            wr[d][r] = ld_stream(wp[r] + (kg + D) * 32);
            sr[d][r] = __ldg(sp[r] + (kg + D) * 32);
          }
        }
#if XS1
        uint4 x[TS][2];
#pragma unroll
        for (int s = 0; s < TS; ++s) {
          x[s][0] = __ldg(xp[s] + kg * 8);
          x[s][1] = __ldg(xp[s] + kg * 8 + 1);
        }
        kgroup(acc, w, sv, x);
#else
        const bool more = kg + 1 < KGW;
        if (d & 1) {
          if (more) {
#pragma unroll
            for (int s = 0; s < TS; ++s) {
              xa[s][0] = __ldg(xp[s] + (kg + 1) * 8);
              xa[s][1] = __ldg(xp[s] + (kg + 1) * 8 + 1);
            }
          }
          kgroup(acc, w, sv, xb);
        } else {
          if (more) {
#pragma unroll
            for (int s = 0; s < TS; ++s) {
              xb[s][0] = __ldg(xp[s] + (kg + 1) * 8);
              xb[s][1] = __ldg(xp[s] + (kg + 1) * 8 + 1);
            }
          }
          kgroup(acc, w, sv, xa);
        }
#endif
      }
    }

#if STOCK_ROUND
    const float f = bfr(GS[e]);  // serving: the BF16 global scale (the 2^7 bias goes on the sum)
#else
    const float f = GS[e] * 128.0f;  // global scale, and 2^7 for the dequant bias
#endif
#if KSPLIT == 1
    epilogue(acc, mypair, rg, f, numel, OUT, g, t);
#else
#pragma unroll
    for (int r = 0; r < NRB; ++r)
#pragma unroll
      for (int s = 0; s < TS; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[wk][(r * TS + s) * 4 + i][lane] = acc[r][s][i];
    __syncthreads();
    if (wk == 0) {
#pragma unroll
      for (int r = 0; r < NRB; ++r)
#pragma unroll
        for (int s = 0; s < TS; ++s)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float v = red[0][(r * TS + s) * 4 + i][lane];
#pragma unroll
            for (int w = 1; w < KSPLIT; ++w) v += red[w][(r * TS + s) * 4 + i][lane];
            acc[r][s][i] = v;
          }
      epilogue(acc, mypair, rg, f, numel, OUT, g, t);
    }
    __syncthreads();
#endif
  }
}
'''

_CU_THREADS = 128
_CU_KERNELS = {}  # compiled modules, keyed by config (process-wide; nothing derived from data)


def _cu_api():
    try:
        from cuda.bindings import driver, nvrtc
    except ImportError:
        from cuda import cuda as driver, nvrtc
    return driver, nvrtc


class _CuKernel:
    """One okc_w4a16 kernel config: NVRTC -> cubin -> cuModuleLoadData -> cuLaunchKernel."""

    def __init__(self, defines):
        import numpy as np
        driver, nvrtc = _cu_api()
        self.driver, self.np = driver, np
        driver.cuInit(0)
        # The variant that loads activations at use is okc_w4a16_x1_m<MINB>, so a profile shows which ran.
        # The 8-op decode's kernels are okc_w4a16_d8_m<MINB> / okc_w4a16_d8x1_m<MINB>.
        xs1 = bool(int(defines.get('XS1', 0)))
        if int(defines.get('DEC8', 1)):
            self.name = f"okc_w4a16_d8{'x1' if xs1 else ''}_m{int(defines['MINB'])}"
        else:
            self.name = f"okc_w4a16_{'x1' if xs1 else 'lp'}_m{int(defines['MINB'])}"
        self.name += "_sr" if int(defines.get("STOCK_ROUND", 0)) else ""  # serving: the stock-rounding variant
        src = ("".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + f"#define KNAME {self.name}\n"
               + _CU_SRC)
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"okc_w4a16.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram {err}")
        opts = [b"--gpu-architecture=sm_90", b"-std=c++17"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, n = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * max(n, 2)  # >= 2 bytes: a 1-byte bytes object is an interpreter-wide shared singleton
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("nvrtc: " + log.decode(errors="replace")[-1500:])
        _, n = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = b" " * n
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        nvrtc.nvrtcDestroyProgram(prog)
        self._image = np.frombuffer(cubin, dtype=np.uint8).copy()
        err, self.mod = driver.cuModuleLoadData(self._image.ctypes.data)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData {err}")
        err, self.fn = driver.cuModuleGetFunction(self.mod, self.name.encode())
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction {err}")
        attr = driver.CUfunction_attribute
        self.regs = driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)[1]
        self.lmem = driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn)[1]
        self.minb = int(defines["MINB"])
        self.nthreads = int(defines["NTHREADS"])

    def __call__(self, num_sms, ptrs, numel):
        np, driver = self.np, self.driver
        vals = np.array([int(p) for p in ptrs] + [int(numel)], dtype=np.uint64)
        base = int(vals.ctypes.data)
        addrs = np.array([base + 8 * i for i in range(len(vals))], dtype=np.uint64)
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        args = (self.fn, num_sms * self.minb, 1, 1, self.nthreads, 1, 1, 0, stream, int(addrs.ctypes.data), 0)
        (err,) = driver.cuLaunchKernel(*args)
        if err == driver.CUresult.CUDA_ERROR_INVALID_CONTEXT:
            # serving: a thread without a current context: make the device's primary context (the one torch and
            # this module were loaded in) current, then launch again.
            _, dev = driver.cuDeviceGet(torch.cuda.current_device())
            _, ctx = driver.cuDevicePrimaryCtxRetain(dev)
            driver.cuCtxSetCurrent(ctx)
            (err,) = driver.cuLaunchKernel(*args)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel {err}")


def _cu_kernel(kdim, nout, nw, topk_a, blk, gated, r=1, d=4, minb=3, ksplit=1, xs1=0, dec8=1):
    key = (kdim, nout, nw, topk_a, blk, gated, r, d, minb, ksplit, xs1, dec8, _STOCK)  # serving: + the rounding variant
    if key not in _CU_KERNELS:
        defines = dict(KDIM=kdim, NOUT=nout, NW=nw, TOPK_A=topk_a, BLK=blk,
                       TS=max(1, blk // 8), R=r, D=d, GATED=int(gated), KSPLIT=ksplit,
                       NTHREADS=32 * ksplit if ksplit > 1 else _CU_THREADS, MINB=minb, DEC8=int(dec8),
                       STOCK_ROUND=int(_STOCK))
        if xs1:
            defines["XS1"] = 1
        _CU_KERNELS[key] = _CuKernel(defines)
    return _CU_KERNELS[key]


# okc_w4a16 configs by shape range (numel = 8 * T pairs, blk = the align block size: 8 for T <= 115, 16 above).
# Block 8 and T <= 32: few units per SM, so each unit's K is split over a CTA's 4 warps (more loads in flight,
# shorter per-warp chains). Otherwise one warp per unit, persistent.
# At block 16 (T >= 116) both GEMMs load activations at use (xs1) and run 4 CTAs (16 warps) per SM: the
# saved activation buffer brings them to 128 registers. The activation rows are shared by many concurrent units and
# mostly hit L1, so the one-group lookahead cost registers (occupancy) without hiding much latency.
# Serving default K4 uses four contiguous K partials per unit in this range for agreement.
# The old one-warp K order remains the load-time flag/correctness fallback; D=4 is retained in both modes.
_X1_CFG = dict(d=4, minb=4, xs1=1)


def _g1_cfg(numel, blk):
    """GEMM 1 (gate and up) + SwiGLU."""
    if blk <= 8:
        if numel <= 256:
            return dict(r=1, d=4, minb=4, ksplit=4)
        return dict(r=1, d=8, minb=3)
    return dict(r=1, ksplit=4, **_X1_CFG) if _K4_ACTIVE else dict(r=1, **_X1_CFG)


def _g2_cfg(numel, blk):
    """GEMM 2 (down). The KSPLIT 4 config (72 registers) runs 7 CTAs per SM: at these sizes each unit is
    latency-bound and a partial last round of units costs almost a full round, so more resident units means
    fewer rounds per GEMM."""
    if blk <= 8 and numel <= 256:
        return dict(r=1, d=4, minb=7, ksplit=4)
    if blk <= 8:
        return dict(r=2, d=4, minb=3)
    return dict(r=2, ksplit=4, **_X1_CFG) if _K4_ACTIVE else dict(r=2, **_X1_CFG)


# serving: kept from c7bbd90. The parent configs where the board changed them; the self-test checks the new ones against
# them bit for bit (same per-unit arithmetic and per-element order; only the grid or where the activations are loaded
# differ). It also checks every config against the same config with the previous decode (DEC8 = 0), as e4d31a7 does.
_G2_PARENT_KS4 = dict(r=1, d=4, minb=4, ksplit=4)
_PARENT_B16 = {"g1": dict(r=1, d=4, minb=3), "g2": dict(r=2, d=4, minb=3)}


def _g1_kernel(numel, blk, H, I, **cfg):
    return _cu_kernel(H, I, 2 * I, TOP_K, blk, True, **(cfg or _g1_cfg(numel, blk)))


def _g2_kernel(numel, blk, H, I, **cfg):
    return _cu_kernel(I, H, H, 1, blk, False, **(cfg or _g2_cfg(numel, blk)))


# Lane-packed bit layout of a fragment word (see the E2M1 notes in _CU_SRC): fragment register r takes
# its low-k code c[h, jl] and high-k code c[h, jh] (h: row g or g + 8; j: the 4 columns of the k-step);
# magnitude bits (e1 e0 m) at base..base+2 and the sign at sbit, +16 for the high-k code.
_LP_SLOTS = ((0, 0, 1, 6, 15), (1, 0, 1, 0, 9), (0, 2, 3, 3, 13), (1, 2, 3, 10, 14))
# The 8-op decode layout (DEC8 = 1): per fragment register (h, jl, jh) as above, then for the low-k and the
# high-k code the word bit of each code bit (mantissa, exponent bit 0, exponent bit 1, sign). Registers 0 and 1 are
# placed as in _LP_SLOTS; register 2 moves its sign to bit 12 / 28; register 3 uses the leftover bits for the gather.
_D8_SLOTS = ((0, 0, 1, (6, 7, 8, 15), (22, 23, 24, 31)),
             (1, 0, 1, (0, 1, 2, 9), (16, 17, 18, 25)),
             (0, 2, 3, (3, 4, 5, 12), (19, 20, 21, 28)),
             (1, 2, 3, (30, 26, 27, 13), (14, 10, 11, 29)))


def _lp_as_bits(slots):
    """_LP_SLOTS (base, sign bit) entries in _D8_SLOTS form."""
    return tuple((h, jl, jh, (b, b + 1, b + 2, sb), (b + 16, b + 17, b + 18, sb + 16)) for h, jl, jh, b, sb in slots)


def _cu_repack_w(w, slots=_D8_SLOTS):
    """uint8 [E, N, K/2] (values 2j, 2j+1 in byte j) -> int32 [E, N/16, K/64, 32, 4]: per lane
    (g, t) and k-step ks, the 8 codes of its A fragment; same bits, permuted (see _CU_SRC)."""
    e_n, n, kh = w.shape
    k = 2 * kh
    out = torch.empty((e_n, n // 16, k // 64, 32, 4), dtype=torch.int32, device=w.device)
    for e in range(e_n):
        p = w[e]
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(n, k).to(torch.int64)
        c = codes.view(n // 16, 2, 8, k // 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6)  # nb kg g t ks h j
        word = torch.zeros(c.shape[:-2], dtype=torch.int64, device=w.device)
        for h, jl, jh, lo_bits, hi_bits in slots:
            for j, bits in ((jl, lo_bits), (jh, hi_bits)):
                code = c[..., h, j]
                for i, b in enumerate(bits):  # code bit i (m, e0, e1, sign) -> word bit b
                    word |= ((code >> i) & 1) << b
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        out[e] = word.reshape(n // 16, k // 64, 32, 4)
    return out


def _cu_repack_sf(sf):
    """fp8 [E, N, K/16] -> uint8 [E, N/16, K/64, 32, 2]: lane (g, t) gets the scales of rows g and
    g + 8 for 16-value group 4kg + t; same values, reordered."""
    u = sf.view(torch.uint8)
    e_n, n, gr = u.shape
    return u.view(e_n, n // 16, 2, 8, gr // 4, 4).permute(0, 1, 4, 3, 5, 2).contiguous()


def _cu_repack(weights, start, count, w2=False):
    sl = slice(start, start + count)
    out = {"w13": _cu_repack_w(weights["w13"][sl]), "sf13": _cu_repack_sf(weights["w13_sf"][sl]),
           "gs13": weights["w13_gs"][sl].float().contiguous()}
    if w2:
        out.update({"w2": _cu_repack_w(weights["w2"][sl]), "sf2": _cu_repack_sf(weights["w2_sf"][sl]),
                    "gs2": weights["w2_gs"][sl].float().contiguous()})
    return out


def _cu_gemm(kern, x, w, sf, gs, out, sorted_ids, block_experts, n_padded, numel, num_sms):
    kern(num_sms, (x.data_ptr(), w.data_ptr(), sf.data_ptr(), gs.data_ptr(), out.data_ptr(),
                   sorted_ids.data_ptr(), block_experts.data_ptr(), n_padded.data_ptr()), numel)


# serving: the inverse of the reorder (level-2 fallback: the native tensors back, bit for bit).
def _cu_unpack_w(wr, slots=_D8_SLOTS):
    """int32 [E, N/16, K/64, 32, 4] (_cu_repack_w's layout for these slots) -> uint8 [E, N, K/2]."""
    e_n, nb, kg = wr.shape[:3]
    n, k = 16 * nb, 64 * kg
    out = torch.empty((e_n, n, k // 2), dtype=torch.uint8, device=wr.device)
    for e in range(e_n):
        word = wr[e].to(torch.int64) & 0xFFFFFFFF  # [nb, kg, 32, 4] = nb kg (g t) ks
        word = word.view(nb, kg, 8, 4, 4)
        c = torch.empty((nb, kg, 8, 4, 4, 2, 4), dtype=torch.int64, device=wr.device)  # nb kg g t ks h j
        for h, jl, jh, lo_bits, hi_bits in slots:
            for j, bits in ((jl, lo_bits), (jh, hi_bits)):
                code = torch.zeros_like(word)
                for i, b in enumerate(bits):  # word bit b -> code bit i (m, e0, e1, sign)
                    code |= ((word >> b) & 1) << i
                c[..., h, j] = code
        codes = c.permute(0, 5, 2, 1, 3, 4, 6).reshape(n, k)  # back to nb h g kg t ks j = (row, column)
        out[e] = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return out


def _cu_unpack_sf(sfr):
    """uint8 [E, N/16, K/64, 32, 2] (_cu_repack_sf's layout) -> fp8 [E, N, K/16]."""
    e_n, nb, kg = sfr.shape[:3]
    u = sfr.view(e_n, nb, kg, 8, 4, 2).permute(0, 1, 5, 3, 2, 4).reshape(e_n, 16 * nb, 4 * kg)
    return u.contiguous().view(torch.float8_e4m3fn)


# =================================================================================================================
# Self-test helpers (VENDOR: muse_moe_w4a16 @ c7bbd90; synthetic data only)
# =================================================================================================================

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _ref_routing(bs, seed, dev, skewed=False):
    """Routing like a top-8 router: top-8 of uniform scores plus a heavy-tailed per-expert popularity (or a few hot
    experts), rotated so experts 0-31 are the busiest GPU's."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, HIDDEN), generator=g, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS), generator=g, device=dev)
    if skewed:
        scores = scores + torch.rand((N_EXPERTS,), generator=g, device=dev).pow(6) * 4
    else:
        z = torch.randn((N_EXPERTS,), generator=g, device=dev)
        u = torch.rand((N_EXPERTS,), generator=g, device=dev).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    r = scores.topk(TOP_K, dim=-1)
    ids = r.indices
    per_gpu = torch.bincount((ids // 32).flatten(), minlength=N_EXPERTS // 32)
    ids = (ids - 32 * per_gpu.argmax()) % N_EXPERTS
    return x, ids.to(torch.int32).contiguous(), (r.values / r.values.sum(-1, keepdim=True)).float().contiguous()


def _ref_dq(p, sf, gs, lut):
    codes = torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2).long()
    v = lut[codes]
    n, k = v.shape
    return (v.view(n, k // 16, 16) * (sf.float() * gs.float()).unsqueeze(-1)).view(n, k)


def _ref_rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _ref_outputs(weights, x, lid, start, I, lut, w2=False):
    """FP32 references for the local pairs: h = x W13^T, inter = silu(gate) * up, y = bf16(inter) W2^T."""
    dev = x.device
    numel = lid.numel()
    loc = (lid >= 0).nonzero().flatten()
    experts = torch.unique(lid[loc]).tolist()
    h_ref = torch.zeros((numel, 2 * I), dtype=torch.float32, device=dev)
    for e in experts:
        pe = (lid == e).nonzero().flatten()
        w1 = _ref_dq(weights["w13"][start + e], weights["w13_sf"][start + e], weights["w13_gs"][start + e], lut)
        h_ref[pe] = x[pe // TOP_K].float() @ w1.T
        del w1
    inter_ref = torch.nn.functional.silu(h_ref[:, :I]) * h_ref[:, I:]
    y_ref = None
    if w2:
        inter_bf = inter_ref.to(torch.bfloat16)
        y_ref = torch.zeros((numel, weights["w2"].shape[1]), dtype=torch.float32, device=dev)
        for e in experts:
            pe = (lid == e).nonzero().flatten()
            wd = _ref_dq(weights["w2"][start + e], weights["w2_sf"][start + e], weights["w2_gs"][start + e], lut)
            y_ref[pe] = inter_bf[pe].float() @ wd.T
            del wd
    return loc, experts, h_ref, inter_ref, y_ref


# =================================================================================================================
# Decode/verify path (T <= 256; T > 256 as decode_big)
# =================================================================================================================

def _block_size(num_tokens, count):
    """The first candidate with fewer than 0.9 blocks' worth of pairs per expert, else the largest (SGLang's rule
    over BLOCK_SIZE_M_CANDIDATES). The pairs per expert count this GPU's share of the routes, min(1, 2 * count /
    N_EXPERTS), not all of them."""
    share = min(1.0, 2.0 * count / N_EXPERTS)
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K * share / count / block_size_m < 0.9:
            break
    return block_size_m


def _align_meta(numel, blk, count=LOCAL_EXPERTS):
    """okc_moe_align_kernel's buffer lengths and compile-time parameters for numel pairs at block blk (shape only).
    Buffer lengths as SGLang's moe_align_block_size allocates them (over N_EXPERTS + 1 buckets); only the first
    n_padded slots are read."""
    sorted_len = numel + (N_EXPERTS + 1) * (blk - 1)
    warps = 4 if numel <= 512 else 8
    return dict(sorted_len=sorted_len, n_blocks=_cdiv(sorted_len, blk), NUM_BINS=_np2(count),
                NUMEL_P2=max(_np2(numel), 32 * warps), PAD_P2=_np2(blk),
                NBLK_P2=_np2(_cdiv(numel + count * (blk - 1), blk)), num_warps=warps)


def _local_ids(topk_ids, local_start):
    """Current stock EP mapping, including all negative drop sentinels."""
    local = topk_ids - local_start
    valid = (topk_ids >= 0) & (topk_ids < N_EXPERTS) & (local >= 0) & (local < LOCAL_EXPERTS)
    return torch.where(valid, local, -1).to(torch.int32)


def _decode_layout(topk_ids, local_start, blk, bank):
    """(local ids [numel] (-1 off this GPU), sorted_ids, block_experts, n_padded) for okc_w4a16."""
    numel = topk_ids.numel()
    dev = topk_ids.device
    if numel > ALIGN_MAX_NUMEL:
        # SGLang's own layout: local ids from the expert map, then moe_align_block_size, which puts non-local pairs
        # in -1 blocks that the GEMMs skip.
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        lid = _local_ids(topk_ids, local_start).contiguous()
        sorted_ids, block_experts, n_padded = moe_align_block_size(lid, blk, N_EXPERTS)
        return lid.view(-1), sorted_ids, block_experts, n_padded
    m = _align_meta(numel, blk)
    local_ids = torch.empty((numel,), dtype=torch.int32, device=dev)
    sorted_ids = torch.empty((m["sorted_len"],), dtype=torch.int32, device=dev)
    block_experts = torch.empty((m["n_blocks"],), dtype=torch.int32, device=dev)
    n_padded = torch.empty((1,), dtype=torch.int32, device=dev)
    scratch = torch.empty((2 * m["NUM_BINS"],), dtype=torch.int32, device=dev)
    okc_moe_align_kernel[(1,)](
        topk_ids, local_ids, sorted_ids, block_experts, n_padded, scratch, local_start,
        numel, LOCAL_EXPERTS, m["n_blocks"],
        BLOCK_M=blk, NUM_BINS=m["NUM_BINS"], NUMEL_P2=m["NUMEL_P2"], PAD_P2=m["PAD_P2"],
        NBLK_P2=m["NBLK_P2"], N_EXP=N_EXPERTS, num_warps=m["num_warps"])
    return local_ids, sorted_ids, block_experts, n_padded


def _decode_experts(x, topk_weights, topk_ids, local_start, bank):
    """The local experts' post-normed weighted sum [T, H] BF16: align, GEMM 1 + SwiGLU, GEMM 2, post-norm tile."""
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    numel = num_tokens * TOP_K
    dev = x.device
    blk = _block_size(num_tokens, LOCAL_EXPERTS)
    local_ids, sorted_ids, block_experts, n_padded = _decode_layout(topk_ids, local_start, blk, bank)
    if x.data_ptr() % 16:
        x = x.clone()  # okc_w4a16 reads activations 16 B at a time (an address check, not data)
    cu = bank["cu"]
    inter = torch.empty((numel, size_n), device=dev, dtype=torch.bfloat16)
    y = torch.empty((numel, size_k), device=dev, dtype=torch.bfloat16)
    # GEMM 1 (gate and up) and SwiGLU in one launch, BF16 out; GEMM 2 (down), BF16 out [pairs, H].
    _cu_gemm(_g1_kernel(numel, blk, size_k, size_n), x, cu["w13"], cu["sf13"], cu["gs13"], inter,
             sorted_ids, block_experts, n_padded, numel, bank["num_sms"])
    _cu_gemm(_g2_kernel(numel, blk, size_k, size_n), inter, cu["w2"], cu["sf2"], cu["gs2"], y,
             sorted_ids, block_experts, n_padded, numel, bank["num_sms"])
    out = torch.empty((num_tokens, size_k), device=dev, dtype=torch.bfloat16)
    okc_moe_post_norm_tile_kernel[(num_tokens,)](
        y, local_ids, topk_weights, bank["post_w"], out, bank["post_eps"], bank["post_gain"],
        H=size_k, TOPK=TOP_K, BLOCK_H=_np2(size_k), num_warps=16)
    return out


# =================================================================================================================
# VENDOR: the prefill hybrid (muse_prefill_layer @ 420a3ce)
# =================================================================================================================

PF_MIN_TOKENS = 512        # the hybrid from this many tokens up (shape range); every expert on okc below
PF_TWO_PHASE_MIN = 2048    # all experts on the grouped GEMM from here up, if the cold path failed its self-test
PF_HOT_MIN = 128           # an expert with at least this many pairs in the step is hot (grouped GEMM) ...
PF_SMALL_MAX = 2048        # ... from this many tokens up; below it the cold path runs at block 32
PF_HOT_MIN_SMALL = 192     # and the hot threshold is this
# okc_w4a16's align blocks and configs for the cold experts: block 32 (4 token subtiles; at least 2 CTAs/SM for
# its registers) below PF_SMALL_MAX tokens, block 16 above. Each is self-tested; if one fails, the other runs at every T.
PF_COLD_CFGS = {32: {"g1": dict(r=1, d=4, minb=2), "g2": dict(r=2, d=4, minb=2)},
                16: {"g1": dict(r=1, d=4, minb=3), "g2": dict(r=2, d=4, minb=3)}}
PF_KGP = 4                 # 64-column K groups per dequant step (16 rows x 256 columns)
PF_DEQUANT_PROGS = 512     # dequant programs per expert, each looping over the expert's chunks
PF_ROW_PROGS_PER_SM = 8    # persistent programs per SM for the row kernels
PF_NEVER = 1 << 30         # a hot threshold no expert reaches (all cold)
PF7_MIN_TOKENS = 512       # okc_pf7 for PF7_MIN_TOKENS <= T < PF7_MAX_TOKENS (okc_pf7.in_range) when plan["pf7"]
PF7_MAX_TOKENS = 8192


@triton.jit
def _pf_e2m1(c, s):
    # c: int32 E2M1 codes (0..15); s: fp32 block scale * 2^14. Returns bf16(value * block scale): the code's bits in
    # an FP16 are value * 2^-14 exactly, and every E2M1 x E4M3 product is exact in BF16.
    bits = (((c & 8) << 12) | ((c & 7) << 9)).to(tl.int16)
    return (bits.to(tl.float16, bitcast=True).to(tl.float32) * s).to(tl.bfloat16)


@triton.jit
def pf_dequant_okc_kernel(wr_ptr, sfr_ptr, offs_ptr, out_ptr, nprog,
                          N: tl.constexpr, K: tl.constexpr, KGP: tl.constexpr):
    # Reads okc_w4a16's repack (_cu_repack_w / _cu_repack_sf): wr int32 [E, N/16, K/64, 32, 4], where lane 4 g + t,
    # k-step ks holds the 8 codes of rows nb*16 + g (h 0) and nb*16 + 8 + g (h 1) at columns kg*64 + 16 t + 4 ks + j
    # (j 0..3); sfr e4m3 [E, N/16, K/64, 8, 4, 2] (row g / h, 16-value group t); offs int32, offs[e] = cumulative hot
    # pairs up to expert e. Writes out bf16 [E, N, K] (row-major) = e2m1 * e4m3, exact in BF16 (at most 6 significant
    # bits, magnitudes 2^-10 .. 2688); the FP32 global scale is applied later (pf_silu_mul_kernel for W13,
    # pf_post_norm_kernel for W2). Program (pid, e) does chunks pid, pid + nprog, ... of 16 rows x 64 * KGP columns
    # of expert e, and nothing if e has no hot pairs (its slice is never read).
    pid = tl.program_id(0)
    e = tl.program_id(1)
    end = tl.load(offs_ptr + e)
    start = tl.load(offs_ptr + tl.maximum(e - 1, 0))
    start = tl.where(e > 0, start, 0)
    KG: tl.constexpr = K // 64
    CPR: tl.constexpr = KG // KGP
    n_iter = tl.where(end > start, (N // 16) * CPR, 0)
    r = tl.arange(0, 16)
    col = tl.arange(0, 64 * KGP)
    g = r % 8
    h = r // 8
    kgl = col // 64
    j = col % 4
    # serving: the 8-op decode's layout (_D8_SLOTS): the code of (row half h, column j) is in fragment register
    # q = 2 (j >> 1) + h, its mantissa bit at bm, exponent bits at be, be + 1 and sign at bs; odd j adds 16 to each,
    # except register 3, whose high-k code sits 16 bits below its low-k code's mantissa and exponent bits.
    q = 2 * (j >> 1)[None, :] + h[:, None]
    hi16 = 16 * (j & 1)[None, :]
    mag16 = tl.where(q == 3, -hi16, hi16)
    bm = tl.where(q == 0, 6, tl.where(q == 1, 0, tl.where(q == 2, 3, 30))) + mag16
    be = tl.where(q == 0, 7, tl.where(q == 1, 1, tl.where(q == 2, 4, 26))) + mag16
    bs = tl.where(q == 0, 15, tl.where(q == 1, 9, tl.where(q == 2, 12, 13))) + hi16
    w_off = (g * 16)[:, None] + (kgl * 128 + (col % 64) // 4)[None, :]
    s_off = (g * 8 + h)[:, None] + (kgl * 64 + ((col % 64) // 16) * 2)[None, :]
    rows = h * 8 + g
    e64 = e.to(tl.int64)
    for c in range(pid, n_iter, nprog):
        nb = c // CPR
        kg0 = (c % CPR) * KGP
        blk0 = (e64 * (N // 16) + nb) * KG + kg0
        word = tl.load(wr_ptr + blk0 * 128 + w_off)
        s = tl.load(sfr_ptr + blk0 * 64 + s_off).to(tl.float32) * 16384.0
        code = ((word >> bm) & 1) | (((word >> be) & 3) << 1) | (((word >> bs) & 1) << 3)
        v = _pf_e2m1(code, s)
        tl.store(out_ptr + (e64 * N + nb * 16 + rows[:, None]) * K + (kg0 * 64 + col)[None, :], v)


@triton.jit
def pf_gather_kernel(x_ptr, perm_ptr, offs_ptr, out_ptr, nprog,
                     K: tl.constexpr, TOPK: tl.constexpr, NE: tl.constexpr):
    # out[i] = x[perm[i] // TOPK] for i < offs[NE - 1]: the hot pairs' input rows, sorted by expert.
    pid = tl.program_id(0)
    total = tl.load(offs_ptr + NE - 1)
    cols = tl.arange(0, K)
    for i in range(pid, total, nprog):
        tok = tl.load(perm_ptr + i) // TOPK
        v = tl.load(x_ptr + tok * K + cols)
        tl.store(out_ptr + i.to(tl.int64) * K + cols, v)


@triton.jit
def pf_silu_mul_kernel(h_ptr, offs_ptr, out_ptr, key_ptr, perm_ptr, gs_ptr, nprog, I: tl.constexpr, NE: tl.constexpr,
                       STOCK: tl.constexpr):
    # For r < offs[NE - 1] (hot rows, expert-sorted): f = gs13[e] with e = key[perm[r]] (the row's expert), then
    # out[r] = silu(f * h[r, :I]) * (f * h[r, I:]) in FP32 -> BF16.
    # serving: STOCK (ROUNDING = "stock"): f rounded to BF16 and f * h rounded to BF16 before the SiLU, as stock.
    pid = tl.program_id(0)
    total = tl.load(offs_ptr + NE - 1)
    cols = tl.arange(0, I)
    for r in range(pid, total, nprog):
        row = r.to(tl.int64)
        f = tl.load(gs_ptr + tl.load(key_ptr + tl.load(perm_ptr + r)))
        if STOCK:
            f = f.to(tl.bfloat16).to(tl.float32)
        g = tl.load(h_ptr + row * (2 * I) + cols).to(tl.float32) * f
        u = tl.load(h_ptr + row * (2 * I) + I + cols).to(tl.float32) * f
        if STOCK:
            g = g.to(tl.bfloat16).to(tl.float32)
            u = u.to(tl.bfloat16).to(tl.float32)
            res = g / (1.0 + tl.exp(-g)) * u
        else:
            res = g * tl.sigmoid(g) * u
        tl.store(out_ptr + row * I + cols, res.to(tl.bfloat16))


@triton.jit(do_not_specialize=["numel"])
def pf_cold_align_kernel(perm_ptr, offs_ptr, sorted_ids_ptr, block_experts_ptr, n_padded_ptr, numel,
                         NE: tl.constexpr, BLK: tl.constexpr, CH: tl.constexpr):
    # okc_w4a16's layout for the cold pairs only: cold expert e's slots are perm[offs[NE - 1 + e] :
    # offs[NE + e]]. Per cold expert with c > 0 pairs, a segment of ceil(c / BLK) * BLK entries (its slot
    # ids, then the sentinel numel), in expert order; block_experts[b] = the expert of entries
    # [b * BLK, (b + 1) * BLK); n_padded = the total. No blocks for hot or other GPUs' pairs.
    # Program e writes expert e's segment and blocks; program 0 also writes n_padded.
    e = tl.program_id(0)
    ex = tl.arange(0, NE)
    starts = tl.load(offs_ptr + NE - 1 + ex)
    ends = tl.load(offs_ptr + NE + ex)
    counts = ends - starts
    padded = (counts + BLK - 1) // BLK * BLK
    pend = tl.cumsum(padded, axis=0)
    sel = ex == e
    c = tl.sum(tl.where(sel, counts, 0), axis=0)
    p = tl.sum(tl.where(sel, padded, 0), axis=0)
    p0 = tl.sum(tl.where(sel, pend - padded, 0), axis=0)
    s0 = tl.sum(tl.where(sel, starts, 0), axis=0)
    if e == 0:
        tl.store(n_padded_ptr, tl.sum(padded, axis=0))
    i = tl.arange(0, CH)
    for i0 in range(0, p, CH):
        idx = i0 + i
        live = idx < c
        v = tl.load(perm_ptr + s0 + idx, mask=live, other=0).to(tl.int32)
        tl.store(sorted_ids_ptr + p0 + idx, tl.where(live, v, numel), mask=idx < p)
    nb = p // BLK
    for b0 in range(0, nb, CH):
        b = b0 + i
        tl.store(block_experts_ptr + p0 // BLK + b, tl.zeros([CH], dtype=tl.int32) + e, mask=b < nb)


@triton.jit
def pf_post_norm_kernel(y_hot_ptr, y_cold_ptr, keys_ptr, inv_ptr, topk_w_ptr, gs2_ptr, norm_w_ptr, out_ptr, eps, gain,
                        H: tl.constexpr, TOPK: tl.constexpr, NE: tl.constexpr, STOCK: tl.constexpr):
    # out[t] = sum over t's local slots k of g[t, k] * rmsnorm(y_k * (gain + w)), in FP32.
    # key < NE: hot slot, y_k = gs2[key] * y_hot[inv[t, k]] (expert-sorted rows, W2 without its global scale);
    # NE <= key < 2 NE: cold slot, y_k = y_cold[t * TOPK + k] (rows by slot, okc_w4a16 applied gs2);
    # key = 2 NE: another GPU's expert, skipped (no load, no reduction).
    # serving: gain (as okc_moe_post_norm_tile_kernel); STOCK: the hot slot's gs2 product rounded as stock rounds it.
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    w = gain + tl.load(norm_w_ptr + cols).to(tl.float32)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        s = t * TOPK + k
        key = tl.load(keys_ptr + s)
        if key < 2 * NE:
            g = tl.load(topk_w_ptr + s)
            if key < NE:
                row = tl.load(inv_ptr + s).to(tl.int64)
                f = tl.load(gs2_ptr + key)
                if STOCK:
                    f = f.to(tl.bfloat16).to(tl.float32)
                    yk = (tl.load(y_hot_ptr + row * H + cols).to(tl.float32) * f).to(tl.bfloat16).to(tl.float32) * w
                else:
                    yk = tl.load(y_hot_ptr + row * H + cols).to(tl.float32) * f * w
            else:
                yk = tl.load(y_cold_ptr + s.to(tl.int64) * H + cols).to(tl.float32) * w
            ms = tl.sum(yk * yk, axis=0) / H
            acc += yk * (g / tl.sqrt(ms + eps))
    tl.store(out_ptr + t.to(tl.int64) * H + cols, acc.to(tl.bfloat16))


def _pf_layout(topk_ids, local_start, pf, hot_min):
    """key [T*8]: hot local expert e -> e, cold local expert e -> NE + e, another GPU's -> 2 NE
    (hot: >= hot_min pairs in this step); perm: slots sorted by key (stable); offs [2 NE] int32:
    cumulative ends by key (offs[:NE] covers the hot pairs only); inv: perm's inverse."""
    ne = LOCAL_EXPERTS
    local = _local_ids(topk_ids, local_start).reshape(-1)
    key0 = torch.where((local >= 0) & (local < ne), local, ne)
    counts = torch.zeros(ne + 1, dtype=torch.int32, device=local.device)
    counts.scatter_add_(0, key0.long(), torch.ones_like(key0))
    hot = counts >= hot_min
    key = torch.where(key0 == ne, 2 * ne, torch.where(hot[key0.long()], key0, key0 + ne)).to(torch.int32)
    sorted_keys, perm = torch.sort(key, stable=True)
    offs = torch.searchsorted(sorted_keys, pf["keys"], right=True, out_int32=True)
    inv = torch.empty_like(key)
    inv[perm] = torch.arange(key.numel(), dtype=torch.int32, device=key.device)
    return key, perm, offs, inv


def _pf_dequant(wr, sfr, offs, out):
    """BF16 [E, N, K] = e2m1 * e4m3 (exact) of the hot experts, from the repack; no global scale."""
    e, n, k = out.shape
    pf_dequant_okc_kernel[(PF_DEQUANT_PROGS, e)](wr, sfr.view(torch.float8_e4m3fn), offs, out,
                                                PF_DEQUANT_PROGS, N=n, K=k, KGP=PF_KGP, num_warps=4)


def _pf_cold_choice(tokens, cold_cfgs):
    """(align block, okc configs) for the cold path at this token count (shape range), from the passing configs."""
    blk = 32 if (tokens < PF_SMALL_MAX and 32 in cold_cfgs) or 16 not in cold_cfgs else 16
    return blk, cold_cfgs[blk]


def _pf_hot_min(tokens):
    """The hot threshold for this token count (shape range)."""
    return PF_HOT_MIN_SMALL if tokens < PF_SMALL_MAX else PF_HOT_MIN


def _pf_cold_buffers(numel, dev, blk, H, I):
    """The cold path's buffers: sorted_ids, block_experts, n_padded, the GEMM 1 output and y [numel, H] by slot."""
    return (torch.empty((numel + LOCAL_EXPERTS * blk,), dtype=torch.int32, device=dev),
            torch.empty((numel // blk + LOCAL_EXPERTS + 1,), dtype=torch.int32, device=dev),
            torch.empty((1,), dtype=torch.int32, device=dev),
            torch.empty((numel, I), dtype=torch.bfloat16, device=dev),
            torch.empty((numel, H), dtype=torch.bfloat16, device=dev))


def _pf_cold(x, perm, offs, numel, pf, cold_cfgs, bufs):
    """The cold experts' y (bufs[4], rows of other slots unwritten): okc_w4a16 GEMM 1 + SwiGLU, then GEMM 2, on a
    layout of the cold pairs only. x must be 16-B aligned."""
    sorted_ids, block_experts, n_padded, inter, y = bufs
    blk, cfg = _pf_cold_choice(numel // TOP_K, cold_cfgs)
    pf_cold_align_kernel[(LOCAL_EXPERTS,)](perm, offs, sorted_ids, block_experts, n_padded, numel,
                                           NE=LOCAL_EXPERTS, BLK=blk, CH=256, num_warps=4)
    cu = pf["cu"]
    H, I = x.shape[1], pf["size_n"]
    _cu_gemm(_g1_kernel(numel, blk, H, I, **cfg["g1"]), x, cu["w13"], cu["sf13"],
             cu["gs13"], inter, sorted_ids, block_experts, n_padded, numel, pf["num_sms"])
    _cu_gemm(_g2_kernel(numel, blk, H, I, **cfg["g2"]), inter, cu["w2"], cu["sf2"],
             cu["gs2"], y, sorted_ids, block_experts, n_padded, numel, pf["num_sms"])
    return y


def _pf_experts(x, topk_weights, topk_ids, local_start, pf, cold_cfgs, hot_min=PF_HOT_MIN):
    """The local experts' post-normed, weighted sum per token, [T, H] BF16: hot experts by the two-phase path, cold
    ones by okc_w4a16. hot_min = 0: all two-phase; PF_NEVER: all on okc_w4a16."""
    x = x.contiguous()
    tokens, H = x.shape
    I = pf["size_n"]
    n = tokens * TOP_K
    dev = x.device
    ne = LOCAL_EXPERTS
    rows = pf["row_progs"]
    topk_weights = topk_weights.to(torch.float32).contiguous()
    key, perm, offs, inv = _pf_layout(topk_ids, local_start, pf, hot_min)
    offs_hot = offs[:ne]
    y_cold = None
    if hot_min > 0:
        if x.data_ptr() % 16:
            x = x.clone()  # okc_w4a16 reads activations 16 B at a time (an address check, not data)
        y_cold = _pf_cold(x, perm, offs, n, pf, cold_cfgs,
                          _pf_cold_buffers(n, dev, _pf_cold_choice(tokens, cold_cfgs)[0], H, I))
    y_hot = None
    if hot_min < PF_NEVER:
        a1 = torch.empty((n, H), dtype=torch.bfloat16, device=dev)
        pf_gather_kernel[(rows,)](x, perm, offs_hot, a1, rows, K=H, TOPK=TOP_K, NE=ne, num_warps=4)
        wb = torch.empty((ne, 2 * I, H), dtype=torch.bfloat16, device=dev)
        _pf_dequant(pf["cu"]["w13"], pf["cu"]["sf13"], offs_hot, wb)
        h = torch._grouped_mm(a1, wb.transpose(1, 2), offs=offs_hot)
        inter = a1  # a1 is dead once GEMM 1 is done (same stream; I == H)
        pf_silu_mul_kernel[(rows,)](h, offs_hot, inter, key, perm, pf["cu"]["gs13"], rows, I=I, NE=ne,
                                    STOCK=_STOCK, num_warps=8)
        del h
        # W2 goes into the first half of wb, dead once GEMM 1 is done.
        w2b = wb.view(-1)[: ne * H * I].view(ne, H, I)
        _pf_dequant(pf["cu"]["w2"], pf["cu"]["sf2"], offs_hot, w2b)
        y_hot = torch._grouped_mm(inter, w2b.transpose(1, 2), offs=offs_hot)
    if y_hot is None:
        y_hot = y_cold
    if y_cold is None:
        y_cold = y_hot
    out = torch.empty((tokens, H), dtype=torch.bfloat16, device=dev)
    pf_post_norm_kernel[(tokens,)](y_hot, y_cold, key, inv, topk_weights, pf["cu"]["gs2"], pf["post_w"], out,
                                   pf["post_eps"], pf["post_gain"], H=H, TOPK=TOP_K, NE=ne, STOCK=_STOCK,
                                   num_warps=8)
    return out


# =================================================================================================================
# Dispatch (token count only)
# =================================================================================================================

_DECLINED = weakref.WeakSet()  # layers kept on stock Marlin (their own hook declined, or to_marlin)
_LOGGED = set()  # decline reasons already logged (once per process)
_PLAN = None  # the process's plan, from the first NVFP4 MoE layer's self-test (None: not decided yet)
_CU_OK = {}   # self-test result per (okc_w4a16 config, align path)


def path_for_tokens(tokens, plan):
    """The experts' path at this token count, for this process's self-test results. Depends on T only."""
    if tokens <= DECODE_MAX_TOKENS:
        return "decode"
    if plan.get("pf7") and PF7_MIN_TOKENS <= tokens < PF7_MAX_TOKENS:
        return "pf7"  # okc_pf7: one rule on T, only when this process's accuracy gate and the rank vote passed
    if plan["pf_cold"]:
        return "hybrid" if plan["pf_hot"] and tokens >= PF_MIN_TOKENS else "pf_cold"
    if plan["pf_hot"] and tokens >= PF_TWO_PHASE_MIN:
        return "two_phase"
    return "decode_big"


def _cu_key(name, numel, blk):
    # The align path is part of the key (SGLang's align above ALIGN_MAX_NUMEL pairs, so the self-test checks
    # okc_w4a16 on both layouts).
    align = "okc" if numel <= ALIGN_MAX_NUMEL else "sglang_align"
    return (name, *sorted((_g1_cfg if name == "g1" else _g2_cfg)(numel, blk).items()), blk, align)


def _decode_keys(tokens_range):
    return {_cu_key(name, t * TOP_K, _block_size(t, LOCAL_EXPERTS)) for t in tokens_range for name in ("g1", "g2")}


def launch_signature(tokens, plan):
    """Everything a forward at this T compiles or picks: the path, block sizes, okc_w4a16 configs and the Triton
    constexprs. warm_all() runs one T per distinct signature."""
    mode = path_for_tokens(tokens, plan)
    if mode in ("decode", "decode_big"):
        numel = tokens * TOP_K
        blk = _block_size(tokens, LOCAL_EXPERTS)
        if numel <= ALIGN_MAX_NUMEL:
            m = _align_meta(numel, blk)
            align = ("okc", m["NUMEL_P2"], m["PAD_P2"], m["NBLK_P2"], m["num_warps"])
        else:
            align = ("sglang_align",)
        return (mode, blk, align, _cu_key("g1", numel, blk), _cu_key("g2", numel, blk))
    if mode == "pf7":
        return ("pf7",)  # every Triton constexpr and both NVRTC modules are the same at every T in its range
    hot_min = {"hybrid": _pf_hot_min(tokens), "pf_cold": PF_NEVER, "two_phase": 0}[mode]
    cold = _pf_cold_choice(tokens, plan["pf_cold"])[0] if hot_min > 0 else None
    return (mode, cold, hot_min < PF_NEVER)


def warm_tokens(plan, max_tokens=WARM_MAX_TOKENS):
    """One token count per distinct launch signature over T = 1 .. max_tokens (the smallest T of each: every kernel of
    a path launches, and compiles, whatever the routing, so the smallest T is the cheapest representative)."""
    rep = {}
    for t in range(1, max_tokens + 1):
        rep.setdefault(launch_signature(t, plan), t)
    return sorted(rep.values())


def _experts(x, topk_weights, topk_ids, local_start, bank, plan):
    if x.dtype != torch.bfloat16:  # a dtype check only (no data read), so it is legal under capture
        raise TypeError(f"okc experts take BF16 activations, got {x.dtype}")
    mode = path_for_tokens(x.shape[0], plan)
    if mode == "pf7":
        from sglang.srt.layers import okc_pf7

        if torch.cuda.is_current_stream_capturing():
            return okc_pf7.experts(x, topk_weights, topk_ids, local_start, bank)
        try:
            return okc_pf7.experts(x, topk_weights, topk_ids, local_start, bank)
        except Exception as exc:  # noqa: BLE001 -- eager: this rank goes back to the hybrid for good
            plan["pf7"] = False
            reason = f"T={x.shape[0]} raised {type(exc).__name__}: {str(exc)[-300:]}"
            okc_pf7.mark_fallback(reason)
            _warn(f"[pf7] {reason}; this rank runs the hybrid for {PF7_MIN_TOKENS} <= T < {PF7_MAX_TOKENS} from now on")
            mode = path_for_tokens(x.shape[0], plan)
    if mode in ("decode", "decode_big"):
        return _decode_experts(x, topk_weights, topk_ids, local_start, bank)
    hot_min = {"hybrid": _pf_hot_min(x.shape[0]), "pf_cold": PF_NEVER, "two_phase": 0}[mode]
    return _pf_experts(x, topk_weights, topk_ids, local_start, bank, plan["pf_cold"], hot_min=hot_min)


def forward(layer, hidden_states, topk_scores, topk_ids, post_expert_norm=None):
    """MuseSpark1xFp4Experts._forward_marlin's result from the okc bank: the local experts' post-normed weighted sum
    [T, H] BF16 (hidden_states already pre-expert-normed). None if this layer just fell back to stock Marlin."""
    if _PF7_NOTED is not True:
        _pf7_note()
    bank = layer.okc_bank
    if post_expert_norm is not None and post_expert_norm is not bank["post_module"]:
        _bind_post_norm(bank, post_expert_norm)
    x = hidden_states.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_scores.to(torch.float32).contiguous()
    if _capture_started():
        # No per-layer fallback once a graph may read the banks: to_marlin could not free this bank, so each fallback
        # would add a Marlin bank (0.9 GB) the KV-pool sizing never saw, and as the layers share every kernel and
        # launch config, a failure here is systematic and would repeat in all 60 layers.
        try:
            return _experts(x, topk_weights, topk_ids, bank["local_start"], bank, _PLAN)
        except Exception as exc:  # noqa: BLE001
            _warn(f"forward T={x.shape[0]} raised after CUDA-graph capture began, re-raising (no per-layer fallback; "
                  f"ENABLED = False runs stock Marlin): {type(exc).__name__}: {str(exc)[-400:]}")
            raise
    try:
        return _experts(x, topk_weights, topk_ids, bank["local_start"], bank, _PLAN)
    except Exception as exc:  # noqa: BLE001 -- level 2: this layer goes back to stock Marlin, from its own bank
        _warn(f"FALLBACK T={x.shape[0]}: {type(exc).__name__}: "
              f"{str(exc)[-400:]}; rebuilding the native tensors and SGLang's Marlin layout from the okc bank")
    del bank  # release this frame's reference before native reconstruction and Marlin repacking
    to_marlin(layer)  # outside the except: the failed launch's tensors are released with its traceback first
    return None


_CAPTURE_STARTED = False  # sticky, see _capture_started
_PF7_NOTED = False  # okc_pf7's verdict re-logged: "early" after the first eager forward, True once also after capture


def _pf7_note():
    """okc_pf7's verdict as a WARNING at the first eager forward of any length, and again at the first eager forward
    after CUDA-graph capture began (the first served request, e.g. a short warm-up). Host-only; at most twice."""
    global _PF7_NOTED
    after = _CAPTURE_STARTED
    if _PF7_NOTED == "early" and not after:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

        if get_is_capture_mode():
            return
    except Exception:  # noqa: BLE001 -- cannot tell: log now
        pass
    _PF7_NOTED = True if after else "early"
    try:
        from sglang.srt.layers import okc_pf7

        okc_pf7.note_first_forward()
    except Exception:  # noqa: BLE001
        pass


def _capture_started():
    """True from the first forward that runs under SGLang's capture mode (the flag of model_capture_mode() and of the
    breakable prefill graphs, whose eager breaks read False on the stream query) or on a capturing stream. Every
    graph SGLang captures runs every MoE layer, so from then on a graph may read any layer's bank."""
    global _CAPTURE_STARTED
    if not _CAPTURE_STARTED and (torch.cuda.is_current_stream_capturing() or _sglang_capture_mode()):
        _CAPTURE_STARTED = True
    return _CAPTURE_STARTED


def _sglang_capture_mode():
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    except ImportError:
        return True  # cannot tell: no per-layer fallback (a loud failure, never a freed bank a graph reads)
    return get_is_capture_mode()


# =================================================================================================================
# Weights: the bank, the guard, the inverse
# =================================================================================================================

_NATIVE = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2",
           "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2")
_BUFFERS = ("okc_w13", "okc_sf13", "okc_gs13", "okc_w2", "okc_sf2", "okc_gs2", "okc_local_start", "okc_local_map")


def _collapse_gs13(scale_2):
    """One global scale per expert for gate and up: the gate column, as stock's Marlin preparation collapses it
    (modelopt_quant's Marlin branch). The constant gain that leaves on each expert's output is cancelled by the
    post-expert RMSNorm."""
    if scale_2.dim() == 1:
        return scale_2.float().contiguous()
    if scale_2.shape[1] >= 2 and not torch.allclose(scale_2[:, 0], scale_2[:, 1]):
        _log("w1_weight_scale_2 differs from w3_weight_scale_2; gate/up share the gate column's scale (as stock)")
    return scale_2[:, 0].float().contiguous()


def _unsupported(layer):
    """Why this layer stays on stock Marlin ('' if the okc path covers it)."""
    try:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            return "not an SM90 device"
        if layer in _DECLINED:
            return "declined earlier"
        if getattr(layer, "use_megamoe", False) or getattr(layer, "inference_moe_w13_interleaved", False):
            return "megamoe / interleaved w13"
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if parallel.moe_tp_size != 1 or parallel.moe_ep_size != 8:
            return "requires expert TP1 / EP8"
        if not layer.use_marlin:
            return "not the Marlin backend"
        if layer.local_expert_offset != parallel.moe_ep_rank * LOCAL_EXPERTS:
            return "expert offset differs from the current EP rank"
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if get_moe_a2a_backend().is_megamoe():
            return "megamoe a2a"
        if not (layer.moe_runner_config.is_gated and layer.quant_config.group_size == 16 and layer.top_k == TOP_K):
            return "not gated NVFP4 group 16 top-8"
        if (layer.global_num_experts, layer.num_local_experts) != (N_EXPERTS, LOCAL_EXPERTS):
            return f"experts {layer.global_num_experts}/{layer.num_local_experts}, not 256/32"
        if layer.params_dtype != torch.bfloat16:  # the kernels read and write BF16 activations only
            return f"params dtype {layer.params_dtype}, not bfloat16"
        e, h, i = LOCAL_EXPERTS, HIDDEN, INTER
        shapes = {"gate_up_proj": ((e, 2 * i, h // 2), torch.uint8), "down_proj": ((e, h, i // 2), torch.uint8),
                  "gate_up_proj_weight_scale": ((e, 2 * i, h // 16), torch.float8_e4m3fn),
                  "down_proj_weight_scale": ((e, h, i // 16), torch.float8_e4m3fn)}
        for name, (shape, dtype) in shapes.items():
            t = getattr(layer, name, None)
            if t is None or tuple(t.shape) != shape or t.dtype != dtype or not t.is_cuda:
                return f"{name} is not {dtype} {shape} on the GPU"
        post = layer.post_expert_norm
        from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

        if not isinstance(post, MuseSpark1xRMSNormWithInputScale) or post.weight is None:
            return "post-expert norm is not the weight-first RMSNorm"
        import numpy  # noqa: F401

        why = _nvrtc_probe()
        if why:
            return why
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return ""


_NVRTC_PROBE = {}  # the probe's verdict, once per process


def _nvrtc_probe():
    """'' if cuda-python's NVRTC works and the driver can load its cubins, else why not. The versions are logged once:
    a cuda-python / libnvrtc / driver mismatch would otherwise show only as a self-test compile or load error."""
    if "why" not in _NVRTC_PROBE:
        driver, nvrtc = _cu_api()
        err, major, minor = nvrtc.nvrtcVersion()
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _NVRTC_PROBE["why"] = f"nvrtcVersion failed: {err}"
            return _NVRTC_PROBE["why"]
        driver.cuInit(0)
        err, drv = driver.cuDriverGetVersion()
        if err != driver.CUresult.CUDA_SUCCESS:
            _NVRTC_PROBE["why"] = f"cuDriverGetVersion failed: {err}"
            return _NVRTC_PROBE["why"]
        info = (f"libnvrtc {major}.{minor} (via cuda-python {_package_version('cuda-bindings', 'cuda-python')}), "
                f"driver CUDA {drv // 1000}.{drv % 1000 // 10}")
        _log(info)
        if major > drv // 1000:
            _NVRTC_PROBE["why"] = f"{info}: this driver cannot load cubins from a newer major NVRTC"
        elif (major, minor) < (11, 8):
            _NVRTC_PROBE["why"] = f"{info}: NVRTC before 11.8 has no sm_90"
        else:
            _NVRTC_PROBE["why"] = ""
    return _NVRTC_PROBE["why"]


def _package_version(*names):
    from importlib import metadata

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "unknown"


def _bind_post_norm(bank, post):
    """The post-expert norm's weight as the post-norm kernels apply it (gain + w in FP32): "exact" binds the raw
    parameter and its gain center, "stock" binds stock's BF16 effective weight (what set_post_expert_norm caches)."""
    if _STOCK:
        w, gain = post._get_effective_weight().detach().to(torch.bfloat16), 0.0
    else:
        w = post.weight.detach()
        gain = float(post.gain_center) if post.zero_centered_gamma else 0.0
    bank.update(post_module=post, post_w=w.contiguous(), post_gain=gain, post_eps=float(post.eps))


def _scale_guard(w, sf):
    """Block scales the kernels' E4M3 conversion (cvt_scales) would not decode as stock does, counted per kind:
    +0 (byte 0x00) with a nonzero code in its block (the conversion's rebias turns +0 into 2^-15, not 0; exact
    when every code of the block is zero, as NVFP4 quantization writes them), the sign bit set (byte >= 0x80, -0 and
    the negative NaN included: not NVFP4 block scales, and their conversion is not checked), and NaN (0x7F). Also
    counts E4M3-subnormal scales (0x01-0x07; stock computes their blocks as 0, see _subnormal_blocks).
    Returns (zero_with_codes, sign_bit, nan, subnormal)."""
    zero = neg = nan = sub = 0
    for e in range(w.shape[0]):
        b = sf[e].view(torch.uint8)
        nz = ((w[e].view(w.shape[1], -1, 8) & 0x77) != 0).any(-1)  # per 16-value block: any nonzero code
        zero += int(((b == 0) & nz).sum())
        neg += int((b >= 0x80).sum())
        nan += int((b == 0x7F).sum())
        sub += int(((b > 0) & (b < 8)).sum())
    return zero, neg, nan, sub


def _weights_dict(layer, gs13):
    return {"w13": layer.gate_up_proj.data, "w13_sf": layer.gate_up_proj_weight_scale.data, "w13_gs": gs13,
            "w2": layer.down_proj.data, "w2_sf": layer.down_proj_weight_scale.data,
            "w2_gs": layer.down_proj_weight_scale_2.data.float().contiguous()}


def _subnormal_blocks(sf):
    """bool [..., N, K/16]: the 16-value blocks whose E4M3 scale byte is subnormal (0x01-0x07). Stock's Marlin path
    converts block scales to BF16 by an exponent shift (nvfp4_marlin_process_scales, then dequant_fp8_scales) that is
    exact for normal E4M3 values and maps subnormal ones to ~1e-34, so its BF16 dequant of their weights underflows
    to 0: stock computes these blocks as 0."""
    b = sf.view(torch.uint8)
    return (b > 0) & (b < 8)


def _bank_codes(w, sf, slots=_D8_SLOTS):
    """serving: _cu_repack_w of the codes w [E, N, K/2] (block scales sf [E, N, K/16]). Under ROUNDING "stock", the
    codes of the blocks under an E4M3-subnormal scale are set to 0 first, one expert at a time, so the bank holds
    stock's effective value of those blocks (0) and every path that reads it (decode, prefill dequant, cold GEMMs)
    computes them as stock does; the scale bytes are kept. "exact" decodes them exactly."""
    if not _STOCK:
        return _cu_repack_w(w, slots)
    out = None
    for e in range(w.shape[0]):
        we = w[e:e + 1].clone()
        we.view(1, w.shape[1], -1, 8)[_subnormal_blocks(sf[e:e + 1])] = 0  # the block's 8 bytes = its 16 codes
        word = _cu_repack_w(we, slots)
        if out is None:
            out = torch.empty((w.shape[0], *word.shape[1:]), dtype=word.dtype, device=word.device)
        out[e] = word[0]
    return out


def build_bank(layer, weights):
    """The okc bank of one layer from its native tensors (VENDOR _cu_repack: a lossless reorder; the codes through
    _bank_codes), plus the per-layer constants the forward reads. Registered on the layer as non-persistent buffers."""
    dev = weights["w13"].device
    cu = _cu_repack(weights, 0, LOCAL_EXPERTS, w2=True) if not _STOCK else {
        "w13": _bank_codes(weights["w13"], weights["w13_sf"]), "sf13": _cu_repack_sf(weights["w13_sf"]),
        "gs13": weights["w13_gs"].float().contiguous(), "w2": _bank_codes(weights["w2"], weights["w2_sf"]),
        "sf2": _cu_repack_sf(weights["w2_sf"]), "gs2": weights["w2_gs"].float().contiguous()}
    local_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=dev)
    local_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    local_start = torch.tensor([int(layer.local_expert_offset)], dtype=torch.int32, device=dev)
    props = torch.cuda.get_device_properties(dev)
    bank = {"cu": cu, "local_start": local_start, "local_map": local_map, "size_n": weights["w13"].shape[1] // 2,
            "num_sms": props.multi_processor_count, "row_progs": props.multi_processor_count * PF_ROW_PROGS_PER_SM,
            "keys": torch.arange(2 * LOCAL_EXPERTS, dtype=torch.int32, device=dev)}
    _bind_post_norm(bank, layer.post_expert_norm)
    return bank


def _attach(layer, bank):
    for name, t in zip(_BUFFERS, (bank["cu"]["w13"], bank["cu"]["sf13"], bank["cu"]["gs13"], bank["cu"]["w2"],
                                  bank["cu"]["sf2"], bank["cu"]["gs2"], bank["local_start"], bank["local_map"])):
        layer.register_buffer(name, t, persistent=False)
    layer.okc_bank = bank


def _free_natives(layer):
    """Drop the native expert tensors, as stock's _process_weights_for_marlin does after its repack."""
    for name in _NATIVE:
        if name in layer._parameters:
            del layer._parameters[name]
        elif hasattr(layer, name):
            delattr(layer, name)


def unpack_bank(bank):
    """The native NVFP4 tensors, bit for bit, from an okc bank (gate/up global scale: the collapsed gate column in
    both columns, which stock's Marlin preparation collapses back to the same values). Under ROUNDING "stock" the
    codes of E4M3-subnormal-scale blocks come back as 0; stock computes those blocks as 0 either way."""
    cu = bank["cu"]
    gs13 = cu["gs13"].float()
    return {"gate_up_proj": _cu_unpack_w(cu["w13"]), "gate_up_proj_weight_scale": _cu_unpack_sf(cu["sf13"]),
            "gate_up_proj_weight_scale_2": torch.stack((gs13, gs13), dim=1).contiguous(),
            "down_proj": _cu_unpack_w(cu["w2"]), "down_proj_weight_scale": _cu_unpack_sf(cu["sf2"]),
            "down_proj_weight_scale_2": cu["gs2"].float().contiguous()}


def to_marlin(layer):
    """Level 2: rebuild the native tensors from the okc bank, then run SGLang's own Marlin preparation on them
    (MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin, which this module now declines for the layer); the
    layer runs stock Marlin afterwards. The okc bank is freed (peak: natives + Marlin bank, as stock's own load).
    Refused once a CUDA-graph capture began (a graph may read the bank, so it could not be freed)."""
    if _CAPTURE_STARTED:
        raise RuntimeError("okc to_marlin after CUDA-graph capture began: a captured graph may read this bank")
    bank = layer.okc_bank
    natives = unpack_bank(bank)
    layer.okc_bank = None
    for name in _BUFFERS:
        layer._buffers.pop(name, None)
    del bank
    for name, t in natives.items():
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    _DECLINED.add(layer)
    layer.quant_method._process_weights_for_marlin(layer)
    torch.cuda.empty_cache()


# =================================================================================================================
# Self-test (first NVFP4 MoE layer, natives present) and warm_all
# =================================================================================================================

def _lp_copy(weights):
    """serving: this layer's W13 and W2 codes in the previous layout (_LP_SLOTS), which the self-test's DEC8 = 0 twins
    read (0.81 GB at real dims; _cu_selftest frees it before it returns)."""
    lp = _lp_as_bits(_LP_SLOTS)
    return {"w13": _bank_codes(weights["w13"], weights["w13_sf"], lp),
            "w2": _bank_codes(weights["w2"], weights["w2_sf"], lp)}


def _same_bits(kern, out, loc, a, w, sf, gs, layout, num_sms):
    """(equal, log tag): kern's output on the same inputs equals out on the local rows bit for bit."""
    sid, bexp, npad, numel = layout
    other = torch.full_like(out, float("nan"))
    _cu_gemm(kern, a, w, sf, gs, other, sid, bexp, npad, numel, num_sms)
    torch.cuda.synchronize()
    eq = torch.equal(out[loc], other[loc])
    return eq, f" =={kern.name}" if eq else f" DIFF-vs-{kern.name}"


def _cu_selftest(weights, bank):
    """Every okc_w4a16 config the decode path can pick (both GEMMs, every T range) against FP32 references on
    synthetic routing with this layer's weights: T 1, 4, 32, 64, 100, 128 skewed and not, 256, 257 (2056 pairs:
    SGLang's align). The routing goes through the align with a synthetic local_start; results are keyed by (config,
    align path). The 7-CTA GEMM 2 config is checked bit for bit against the 4-CTA one, the block-16 (x1) configs
    against lookahead configs at the same chosen K order, and every config against the same config with the previous 11-op decode
    (DEC8 = 0) on the previous layout (this layer's codes repacked for this check only, freed on return)."""
    global _K4_ACTIVE
    _K4_ACTIVE = bool(K4_ENABLED and _K4_ACTIVE)  # honor a pre-prepare flag-off; correctness fallback stays sticky
    lp = _lp_copy(weights)
    try:
        ok_now, msg = _cu_selftest_cases(weights, bank, lp)
        if _K4_ACTIVE and not all(ok_now.values()):
            _log("K4 selftest failed; checking old K order before capture")
            _K4_ACTIVE = False
            ok_now, msg = _cu_selftest_cases(weights, bank, lp)
    finally:
        lp.clear()  # the dict, not a name: also frees the copy while a traceback still holds the test's frame
        torch.cuda.empty_cache()
    for key, ok in ok_now.items():
        _CU_OK[key] = _CU_OK.get(key, True) and ok
    _log("gemm selftest", "PASS" if all(ok_now.values()) else "FAIL", " | ".join(msg))
    _log("K4 requested", K4_ENABLED, "active", _K4_ACTIVE,
         "block16 g1", _g1_cfg(1024, 16), "g2", _g2_cfg(1024, 16))


def _cu_selftest_cases(weights, bank, lp):
    msg = []
    cu = bank["cu"]
    I, H = bank["size_n"], HIDDEN
    dev = cu["w13"].device
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=dev)
    local_start = torch.tensor([SELFTEST_LOCAL_START], dtype=torch.int32, device=dev)
    ok_now = {}
    for bs, skewed in ((1, False), (4, False), (32, False), (64, False), (100, False), (128, True), (128, False),
                       (256, False), (257, False)):
        x, ids, _ = _ref_routing(bs, 7 + bs, dev, skewed)
        numel = bs * TOP_K
        blk = _block_size(bs, LOCAL_EXPERTS)
        gids = ((ids + SELFTEST_LOCAL_START) % N_EXPERTS).to(torch.int32).contiguous()
        lid, sid, bexp, npad = _decode_layout(gids, local_start, blk, bank)
        # The expected local ids from gids alone, (id - local_start) mod 256 if < 32 else -1, checked against the
        # align's; the reference is built from them, not from the ids under test.
        want = (gids.view(-1).long() - SELFTEST_LOCAL_START) % N_EXPERTS
        want = torch.where(want < LOCAL_EXPERTS, want, torch.full_like(want, -1))
        ids_ok = torch.equal(lid.long(), want)
        loc, _, _, inter_ref, y_ref = _ref_outputs(weights, x, want, 0, I, lut, w2=True)
        layout = (sid, bexp, npad, numel)
        for name in ("g1", "g2"):
            key = _cu_key(name, numel, blk)
            try:
                gk = _g1_kernel if name == "g1" else _g2_kernel
                if name == "g1":
                    kern, a, w, sf, gs, ref, width = (gk(numel, blk, H, I), x, cu["w13"], cu["sf13"], cu["gs13"],
                                                      inter_ref, I)
                else:
                    kern, a, w, sf, gs, ref, width = (gk(numel, blk, H, I), inter_ref.to(torch.bfloat16), cu["w2"],
                                                      cu["sf2"], cu["gs2"], y_ref, H)
                out = torch.full((numel, width), float("nan"), dtype=torch.bfloat16, device=dev)
                _cu_gemm(kern, a, w, sf, gs, out, sid, bexp, npad, numel, bank["num_sms"])
                torch.cuda.synchronize()
                err = _ref_rel(out[loc], ref[loc])
                fin = bool(torch.isfinite(out[loc].float()).all())
                ok = fin and err < SELFTEST_REL_TOL and ids_ok
                same = ""
                pcfg = None
                if name == "g2" and blk <= 8 and numel <= 256:
                    pcfg = _G2_PARENT_KS4  # the grid changes, a unit's arithmetic does not
                elif blk == 16:
                    # Same intentional K order for load-at-use/lookahead equality.
                    pcfg = dict(_PARENT_B16[name], ksplit=4) if _K4_ACTIVE else _PARENT_B16[name]
                if pcfg is not None:
                    eq, tag = _same_bits(gk(numel, blk, H, I, **pcfg), out, loc, a, w, sf, gs, layout, bank["num_sms"])
                    ok, same = ok and eq, same + tag
                # The same config with the previous decode on the previous layout must give the same bits.
                cfg0 = dict((_g1_cfg if name == "g1" else _g2_cfg)(numel, blk), dec8=0)
                eq, tag = _same_bits(gk(numel, blk, H, I, **cfg0), out, loc, a, lp["w13" if name == "g1" else "w2"], sf,
                                     gs, layout, bank["num_sms"])
                ok, same = ok and eq, same + tag
                msg.append(f"{name} T={bs}{'skew' if skewed else ''} blk={blk} {key[-1]} {kern.name} "
                           f"r{kern.regs}/l{kern.lmem} rel={err:.2e}{same}{'' if fin else ' NONFINITE'}"
                           f"{'' if ids_ok else ' LOCAL-IDS'}")
            except Exception as ex:  # noqa: BLE001
                ok = False
                msg.append(f"{name} T={bs} ERR {type(ex).__name__}: {str(ex)[-600:]}")
            ok_now[key] = ok_now.get(key, True) and ok
    return ok_now, msg


def _block_reference(x, ids, w, local_start, raw, post_w, eps):
    """FP32 reference of the local experts' post-normed weighted sum, from the native tensors (raw)."""
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=x.device)
    local = (ids.long() - local_start) % N_EXPERTS
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    I = raw["w13"].shape[1] // 2
    for e in torch.unique(local).tolist():
        if not 0 <= e < LOCAL_EXPERTS:
            continue
        tok, slot = (local == e).nonzero(as_tuple=True)
        w13 = _ref_dq(raw["w13"][e], raw["w13_sf"][e], raw["w13_gs"][e], lut)
        h = x[tok].float() @ w13.T
        del w13
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        w2 = _ref_dq(raw["w2"][e], raw["w2_sf"][e], raw["w2_gs"][e], lut)
        y = (inter @ w2.T) * post_w
        del w2
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        out.index_add_(0, tok, y * w[tok, slot, None])
    return out


def _pf_routing(tokens, counts, seed, dev, local_start=0):
    """Synthetic routing: local expert e gets counts[e] distinct tokens (a token keeps at most 8 local
    slots); every other slot gets another GPU's expert. Returns (ids int32 [T, 8], weights fp32 [T, 8])."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    ne = len(counts)
    member = torch.zeros((tokens, ne), dtype=torch.bool)
    for e, c in enumerate(counts):
        if c > 0:
            member[torch.randperm(tokens, generator=g)[: min(c, tokens)], e] = True
    rank = member.int().cumsum(1) - 1
    ids = LOCAL_EXPERTS + (torch.arange(tokens * TOP_K) % (N_EXPERTS - LOCAL_EXPERTS)).view(tokens, TOP_K)
    for e in range(ne):
        r = (member[:, e] & (rank[:, e] < TOP_K)).nonzero().flatten()
        ids[r, rank[r, e]] = e
    w = torch.rand((tokens, TOP_K), generator=g) + 0.05
    w = w / w.sum(-1, keepdim=True)
    ids = (ids + local_start) % N_EXPERTS
    return ids.to(torch.int32).to(dev), w.float().to(dev)


# Self-test routing: 2304 tokens; hot (>= 128) and cold experts, zero-pair experts at the front, middle
# and back, a 1-pair expert, a cold expert of 127 pairs (8 blocks of 16).
PF_TEST_TOKENS = 2304
PF_TEST_COUNTS = (0, 700, 500, 0, 300, 200, 127, 60, 30, 9, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                  0, 0, 17, 0)
# A turn-1-like routing (753 tokens): hot and cold at both thresholds.
PF_TEST_COUNTS_753 = (478, 281, 221, 195, 44, 28, 25, 25, 18, 17, 9, 5, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                      0, 0, 0, 0, 0, 0)


def _block_cases(bank, raw, cases, plan, run=None):
    """The whole expert block against the FP32 reference, for (tokens, counts or None, hot_min or mode) cases.
    counts None: _ref_routing at that T; a str hot_min: run that path through _experts with this plan."""
    dev = bank["keys"].device
    post = (bank["post_gain"] + bank["post_w"].float())
    ok = True
    for n, (tokens, counts, hot) in enumerate(cases):
        g = torch.Generator(device=dev).manual_seed(11 + n)
        x = torch.randn((tokens, HIDDEN), generator=g, device=dev).to(torch.bfloat16)
        if counts is None:
            _, ids, w = _ref_routing(tokens, 12 + n, dev, skewed=n % 2 == 1)
            ids = ((ids + SELFTEST_LOCAL_START) % N_EXPERTS).to(torch.int32).contiguous()
        else:
            ids, w = _pf_routing(tokens, counts, 12 + n, dev, SELFTEST_LOCAL_START)
        ls = torch.tensor([SELFTEST_LOCAL_START], dtype=torch.int32, device=dev)
        try:
            if isinstance(hot, str):
                out = _experts(x, w, ids, ls, bank, plan)
            else:
                out = _pf_experts(x, w, ids, ls, bank, plan["pf_cold"], hot_min=hot)
            ref = _block_reference(x, ids, w, SELFTEST_LOCAL_START, raw, post, bank["post_eps"])
            rel = _ref_rel(out, ref)
            finite = bool(torch.isfinite(out.float()).all())
        except Exception as exc:  # noqa: BLE001
            rel, finite = float("inf"), False
            _log(f"block selftest T {tokens} {hot}: ERROR {type(exc).__name__}: {str(exc)[-300:]}")
        good = finite and rel < 2e-2
        ok = ok and good
        _log(f"block selftest T {tokens} {hot}: {'PASS' if good else 'FAIL'} rel {rel:.3e} vs FP32, finite {finite}")
    return ok


def _pf_okc_selftest(bank, raw, blk, cfg):
    """Each cold okc_w4a16 config on the cold-only layout (pf_cold_align_kernel), every expert cold, against
    FP32 references per GEMM: GEMM 1 + SwiGLU (from x) and GEMM 2 (from the reference's BF16 SwiGLU output), at
    T = 1, 37, 300 and 2304."""
    dev = bank["keys"].device
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=dev)
    I, H = bank["size_n"], HIDDEN
    good = True
    for name in ("g1", "g2"):
        rels = []
        kern = None
        try:
            for n, (tokens, counts) in enumerate(((1, (1, 0, 1)), (37, (20, 0, 9, 5, 1)), (300, PF_TEST_COUNTS[:12]),
                                                  (2304, PF_TEST_COUNTS))):
                g = torch.Generator(device=dev).manual_seed(31 + n)
                x = torch.randn((tokens, H), generator=g, device=dev).to(torch.bfloat16)
                ids, _ = _pf_routing(tokens, tuple(min(c, tokens) for c in counts), 32 + n, dev, 0)
                numel = tokens * TOP_K
                _, perm, offs, _ = _pf_layout(ids, torch.zeros(1, dtype=torch.int32, device=dev), bank, PF_NEVER)
                sorted_ids, block_experts, n_padded, inter, y = _pf_cold_buffers(numel, dev, blk, H, I)
                pf_cold_align_kernel[(LOCAL_EXPERTS,)](perm, offs, sorted_ids, block_experts, n_padded, numel,
                                                       NE=LOCAL_EXPERTS, BLK=blk, CH=256, num_warps=4)
                local = ids.view(-1).long() % N_EXPERTS
                slots = (local < LOCAL_EXPERTS).nonzero().flatten()
                h_ref = torch.empty((slots.numel(), 2 * I), dtype=torch.float32, device=dev)
                for e in torch.unique(local[slots]).tolist():
                    sel = (local[slots] == e).nonzero().flatten()
                    w13 = _ref_dq(raw["w13"][e], raw["w13_sf"][e], raw["w13_gs"][e], lut)
                    h_ref[sel] = x[slots[sel] // TOP_K].float() @ w13.T
                    del w13
                inter_ref = torch.nn.functional.silu(h_ref[:, :I]) * h_ref[:, I:]
                cu = bank["cu"]
                if name == "g1":
                    kern = _g1_kernel(numel, blk, H, I, **cfg["g1"])
                    _cu_gemm(kern, x, cu["w13"], cu["sf13"], cu["gs13"], inter, sorted_ids, block_experts, n_padded,
                             numel, bank["num_sms"])
                    rels.append(_ref_rel(inter[slots], inter_ref))
                else:
                    inter[slots] = inter_ref.to(torch.bfloat16)
                    y_ref = torch.empty((slots.numel(), H), dtype=torch.float32, device=dev)
                    for e in torch.unique(local[slots]).tolist():
                        sel = (local[slots] == e).nonzero().flatten()
                        w2 = _ref_dq(raw["w2"][e], raw["w2_sf"][e], raw["w2_gs"][e], lut)
                        y_ref[sel] = inter[slots[sel]].float() @ w2.T
                        del w2
                    kern = _g2_kernel(numel, blk, H, I, **cfg["g2"])
                    _cu_gemm(kern, inter, cu["w2"], cu["sf2"], cu["gs2"], y, sorted_ids, block_experts, n_padded,
                             numel, bank["num_sms"])
                    rels.append(_ref_rel(y[slots], y_ref))
                torch.cuda.synchronize()
            ok = all(r < SELFTEST_REL_TOL for r in rels)
        except Exception as exc:  # noqa: BLE001
            ok = False
            _log(f"cold selftest {name} block {blk}: ERROR {type(exc).__name__}: {str(exc)[-300:]}")
        good = good and ok
        regs = f" regs {kern.regs} local {kern.lmem} B" if kern is not None else ""
        _log(f"cold selftest {name} block {blk} {cfg[name]}: {'PASS' if ok else 'FAIL'} rel "
             + " ".join(f"{r:.2e}" for r in rels) + regs)
    return good


_ABANDONED_GRAPHS = []  # CUDAGraphs whose capture failed: kept, never destroyed (see _abandon_capture)


def _abandon_capture(graph, stream, device, pool, reset_rng):
    """Clean up after a capture that raised in capture_begin or capture_end. torch 2.8's capture_end raises at
    cudaStreamEndCapture (an invalidated capture) before its own cleanup, and torch.cuda.graph's __exit__ then skips the
    stream restore. Restored here, each step tolerating that torch got past it itself:
      1. the thread's current stream: by the caller's `with torch.cuda.stream(stream)`, which always exits;
      2. the capture sequence, if still open (capture_begin raised after cudaStreamBeginCapture): ended with the driver
         API, since thread_local capture mode forbids this thread's cudaMalloc and syncs while it is open;
      3. the allocator: endAllocateToPool never ran, and while any pool is listed as recording the caching allocator
         defers the stream-use events of freed blocks (cross-stream memory is not recycled) and runs the pool's filter
         on every allocation;
      4. the pool's memory: the graph's destructor releases its pool only after a successful capture, so releasePool
         drops the capture's reference and empty_cache can return its blocks (a prefill capture holds GBs of scratch);
      5. the default CUDA generator: capture_begin put it in capture mode and only a successful capture_end takes it
         out (until then every eager CUDA RNG call raises): one empty capture that succeeds resets it, consuming no
         random offsets.
    The graph object is kept alive: if capture_end got as far as producing a graph, its destructor would release the
    pool a second time, and the allocator's recording filter refers to it."""
    _ABANDONED_GRAPHS.append(graph)
    with torch.cuda.stream(stream):
        open_capture = torch.cuda.is_current_stream_capturing()
    steps = [lambda: _end_stream_capture(stream)] if open_capture else []
    steps += [lambda: torch._C._cuda_endAllocateToPool(device, pool), lambda: torch._C._cuda_releasePool(device, pool)]
    if reset_rng:
        steps.append(_reset_rng_capture)
    for step in steps:
        try:
            step()
        except Exception as exc:  # noqa: BLE001 -- usually torch's own capture_end already did this step
            _warn(f"capture cleanup step {getattr(step, '__name__', 'step')} raised {type(exc).__name__}: {exc}")


def _end_stream_capture(stream):
    driver, _ = _cu_api()
    err, raw = driver.cuStreamEndCapture(driver.CUstream(stream.cuda_stream))
    if int(err) != 0:
        _warn(f"cuStreamEndCapture returned {err}")
    if raw is not None and int(raw):
        driver.cuGraphDestroy(raw)


def _reset_rng_capture():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The CUDA Graph is empty")
        _graph_capture(lambda: None, reset_rng=False)  # if this capture fails too, it is cleaned up the same way


def _graph_capture(fn, reset_rng=True):
    """(graph, out): fn() captured into a new CUDAGraph on a fresh stream, in thread_local mode (other threads' CUDA
    calls stay legal). Raises what fn or the capture raised; a failed capture is cleaned up by _abandon_capture."""
    device = torch.cuda.current_device()
    pool = torch.cuda.graph_pool_handle()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    gc.collect()  # as torch.cuda.graph's __enter__ does: free cached blocks before capture, so earlier
    torch.cuda.empty_cache()  # self-test captures and eager scratch can't push this one into OOM
    with torch.cuda.stream(stream):
        ended = False
        try:
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                out = fn()
            finally:
                graph.capture_end()
                ended = True
        finally:
            if not ended:
                _abandon_capture(graph, stream, device, pool, reset_rng)
    torch.cuda.current_stream().wait_stream(stream)
    return graph, out


def _capture_test(bank, plan, tokens, counts=None, hot=None):
    """Capture one forward in a CUDA graph, replay it on fresh inputs, compare with eager (bitwise expected: every
    path's per-pair arithmetic and summation order are independent of the routing's order). False on any exception,
    so only the path under test leaves the plan."""
    label = f"capture T {tokens} {hot if hot is not None else path_for_tokens(tokens, plan)}"
    error = None
    try:
        rel = _capture_replay(bank, plan, tokens, counts, hot)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[-300:]}"
    if error is not None:
        torch.cuda.empty_cache()  # outside the except: the failed capture's tensors are released with its traceback
        _log(f"{label}: FAIL: {error}")
        return False
    ok = rel < 1e-3
    _log(f"{label}: {'PASS' if ok else 'FAIL'}: graph replay vs eager rel {rel:.3e}")
    return ok


def _capture_replay(bank, plan, tokens, counts, hot):
    dev = bank["keys"].device
    g = torch.Generator(device=dev).manual_seed(21)
    x = torch.randn((tokens, HIDDEN), generator=g, device=dev).to(torch.bfloat16)
    ls = torch.tensor([SELFTEST_LOCAL_START], dtype=torch.int32, device=dev)

    def routing(seed, rev):
        if counts is None:
            _, ids, w = _ref_routing(tokens, seed, dev, skewed=rev)
            return ((ids + SELFTEST_LOCAL_START) % N_EXPERTS).to(torch.int32).contiguous(), w
        return _pf_routing(tokens, tuple(reversed(counts)) if rev else counts, seed, dev, SELFTEST_LOCAL_START)

    def run():
        if hot is None:
            return _experts(x, w, ids, ls, bank, plan)
        return _pf_experts(x, w, ids, ls, bank, plan["pf_cold"], hot_min=hot)

    ids, w = routing(22, False)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph, out = _graph_capture(run)
    ids2, w2 = routing(23, True)
    ids.copy_(ids2)
    w.copy_(w2)
    x.copy_(torch.randn((tokens, HIDDEN), generator=g, device=dev).to(torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    eager = run()
    rel = _ref_rel(out, eager)
    del graph, out
    return rel


def _make_plan(layer, weights, bank):
    """The process's plan from this layer's self-tests (see the module docstring)."""
    plan = {"decode": False, "big": False, "pf_cold": {}, "pf_hot": False, "ok": False}
    t0 = time.time()
    _CU_OK.clear()
    _cu_selftest(weights, bank)
    gemm_dec = all(_CU_OK.get(k, False) for k in _decode_keys(range(1, DECODE_MAX_TOKENS + 1)))
    gemm_big = all(_CU_OK.get(k, False) for k in _decode_keys(range(DECODE_MAX_TOKENS + 1, 4097)))
    probe = dict(plan, pf_cold={})  # decode/decode_big only
    if gemm_dec:
        plan["decode"] = (_block_cases(bank, weights, [(t, None, "decode") for t in (1, 8, 33, 128, 256)], probe)
                          and _capture_test(bank, probe, 8) and _capture_test(bank, probe, 256))
    if plan["decode"] and gemm_big:
        plan["big"] = (_block_cases(bank, weights, [(257, None, "decode_big"), (300, None, "decode_big")], probe)
                       and _capture_test(bank, probe, 320))
    if plan["decode"] and PREFILL_ENABLED:
        for blk, cfg in PF_COLD_CFGS.items():
            if _pf_okc_selftest(bank, weights, blk, cfg):
                plan["pf_cold"][blk] = cfg
        if hasattr(torch, "_grouped_mm"):
            plan["pf_hot"] = (_block_cases(bank, weights, [(PF_TEST_TOKENS, PF_TEST_COUNTS, 0)], plan)
                              and _capture_test(bank, plan, PF_TEST_TOKENS, PF_TEST_COUNTS, 0))
        if plan["pf_cold"]:
            cases = [(PF_TEST_TOKENS, PF_TEST_COUNTS, PF_NEVER), (753, PF_TEST_COUNTS_753, PF_NEVER),
                     (300, PF_TEST_COUNTS[:12], PF_NEVER), (37, (20, 0, 9, 5, 1), PF_NEVER)]
            if not (_block_cases(bank, weights, cases, plan)
                    and _capture_test(bank, plan, 300, PF_TEST_COUNTS[:12], PF_NEVER)):
                plan["pf_cold"] = {}
        if plan["pf_cold"] and plan["pf_hot"]:
            # The hybrid (hot and cold in one step): a failure drops the hot path only; cold-only covers every T > 256.
            cases = [(PF_TEST_TOKENS, PF_TEST_COUNTS, PF_HOT_MIN), (PF_TEST_TOKENS, PF_TEST_COUNTS, 1),
                     (PF_TEST_TOKENS, PF_TEST_COUNTS, 1 << 20), (753, PF_TEST_COUNTS_753, PF_HOT_MIN_SMALL)]
            plan["pf_hot"] = (_block_cases(bank, weights, cases, plan)
                              and _capture_test(bank, plan, PF_TEST_TOKENS, PF_TEST_COUNTS, PF_HOT_MIN)
                              and _capture_test(bank, plan, 753, PF_TEST_COUNTS_753, PF_HOT_MIN_SMALL))
    plan["ok"] = plan["decode"] and bool(plan["pf_cold"] or plan["big"])
    plan["selftest_s"] = round(time.time() - t0, 1)
    torch.cuda.empty_cache()
    return plan


def warm_all(bank, plan, max_tokens=WARM_MAX_TOKENS):
    """Compile every NVRTC module and Triton variant a forward at any T in 1 .. max_tokens can launch, by running one
    forward per distinct launch_signature on synthetic routing (before graph capture and before KV sizing)."""
    t0 = time.time()
    dev = bank["keys"].device
    tokens = warm_tokens(plan, max_tokens)
    g = torch.Generator(device=dev).manual_seed(5)  # not the default generator: stock's RNG offsets stay as they are
    for t in tokens:
        _, ids, w = _ref_routing(t, 5 + t, dev, skewed=False)
        x = torch.randn((t, HIDDEN), generator=g, device=dev).to(torch.bfloat16)
        _experts(x, w, ids, bank["local_start"], bank, plan)
    torch.cuda.synchronize()
    plan["warm_tokens"] = tokens
    plan["warm_s"] = round(time.time() - t0, 1)
    plan["nvrtc_modules"] = len(_CU_KERNELS)
    torch.cuda.empty_cache()


_PF7_VOTE = None  # this rank's pf7 vote result once cast (exactly one vote per process)


def _pf7_decide(bank, weights, plan):
    """okc_pf7's accuracy gate on this layer's real experts, then the TP ranks' vote. Never raises."""
    global _PF7_VOTE
    try:
        from sglang.srt.layers import okc_pf7
    except Exception as exc:  # noqa: BLE001 -- no vote is possible without the module; every rank imports the same file
        _warn(f"[pf7] FAIL: okc_pf7 did not import ({type(exc).__name__}: {exc}); the hybrid runs")
        _PF7_VOTE = False
        return False
    try:
        _PF7_VOTE = bool(okc_pf7.decide(bank, weights, plan))
    except Exception as exc:  # noqa: BLE001 -- decide() has voted before anything that could raise here
        _warn(f"[pf7] FAIL: decide raised {type(exc).__name__}: {exc}; the hybrid runs")
        _PF7_VOTE = False
    return _PF7_VOTE


def _pf7_vote_without_plan():
    """The first layer past _unsupported got no bank on this rank (scale guard or repack error): vote False now, so the
    other ranks, which vote at this same layer, never wait on this one."""
    if _PF7_VOTE is None and _PLAN is None:
        _pf7_decide(None, None, {"ok": False})


def plan_text(plan):
    probes = (1, 32, 256, 257, 511, 512, 2047, 2048, 8191, 8192, 16384)
    return ", ".join(f"T {t}: {path_for_tokens(t, plan)}" for t in probes)


def _layer_bank(layer):
    """(native weights, okc bank) of this layer, or (None, None) if the scale guard declines it."""
    gs13 = _collapse_gs13(layer.gate_up_proj_weight_scale_2.data)
    weights = _weights_dict(layer, gs13)
    zero, neg, nan, sub = (a + b for a, b in zip(_scale_guard(weights["w13"], weights["w13_sf"]),
                                                 _scale_guard(weights["w2"], weights["w2_sf"])))
    if zero or neg or nan:
        _warn(f"layer kept on stock Marlin: scale guard: {zero} block scales +0 with nonzero codes, {neg} with the "
              f"sign bit set, {nan} NaN (the okc decode reads +0 as 2^-15 and takes non-negative scales only)")
        return None, None
    if sub:
        _log(f"{sub} E4M3-subnormal block scales: " + ("taken at stock's effective value (0: stock's E4M3 scale "
             "conversion maps subnormal scales to ~0; their codes are 0 in the bank)" if _STOCK else "decoded exactly"))
    return weights, build_bank(layer, weights)


def process_weights_after_loading(layer):
    """The serving hook (MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin). True: the layer now holds an
    okc bank and none of its native or Marlin expert tensors. False: nothing was changed; stock Marlin runs."""
    global _PLAN
    if not ENABLED:
        return False
    why = _unsupported(layer)
    if why:
        if layer not in _DECLINED and why not in _LOGGED:
            _LOGGED.add(why)
            _log(f"layer kept on stock Marlin: {why}")
        return False
    if _PLAN is not None and not _PLAN["ok"]:
        return False
    t0 = time.time()
    error = None
    try:
        weights, bank = _layer_bank(layer)
    except Exception as exc:  # noqa: BLE001 -- level 1: the natives are untouched, stock Marlin repacks them
        error = f"{type(exc).__name__}: {str(exc)[-400:]}"
    if error is not None:
        # Outside the except: the traceback is gone, and with it any partial bank, so empty_cache returns its memory.
        _DECLINED.add(layer)
        torch.cuda.empty_cache()
        _warn(f"layer kept on stock Marlin: preparing its okc bank raised {error}")
        _pf7_vote_without_plan()
        return False
    if bank is None:
        _DECLINED.add(layer)
        _pf7_vote_without_plan()
        return False
    if _PLAN is None:
        try:
            plan = _make_plan(layer, weights, bank)
        except Exception as exc:  # noqa: BLE001
            plan = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[-400:]}"}
        if _PF7_VOTE is None:  # every rank votes once, at its first layer that passes _unsupported (same on all)
            plan["pf7"] = _pf7_decide(bank if plan["ok"] else None, weights, plan)
        else:  # this rank already voted False (its first layer's bank was declined or raised): pf7 is off everywhere
            plan["pf7"] = False
        try:
            if plan["ok"]:
                warm_all(bank, plan)
        except Exception as exc:  # noqa: BLE001
            plan = {"ok": False, "pf7": False, "error": f"{type(exc).__name__}: {str(exc)[-400:]}"}
        _PLAN = plan
        if not plan["ok"]:
            _warn(f"self-test did not pass ({plan}); this process runs stock Marlin on every layer")
            del bank
            torch.cuda.empty_cache()
            return False
        _log(f"plan: {plan_text(plan)}; cold blocks {sorted(plan['pf_cold'])}, hot {plan['pf_hot']}, "
             f"decode_big {plan['big']}; rounding {ROUNDING}; self-test {plan['selftest_s']} s, warm "
             f"{plan['warm_s']} s over {len(plan['warm_tokens'])} token counts, {plan['nvrtc_modules']} NVRTC modules")
    _attach(layer, bank)
    del weights
    _free_natives(layer)
    _log(f"layer bank built ({time.time() - t0:.2f} s), native tensors freed")
    return True


__all__ = ["ENABLED", "PREFILL_ENABLED", "ROUNDING", "K4_ENABLED", "forward", "process_weights_after_loading", "to_marlin",
           "unpack_bank", "path_for_tokens", "launch_signature", "warm_tokens", "warm_all"]
