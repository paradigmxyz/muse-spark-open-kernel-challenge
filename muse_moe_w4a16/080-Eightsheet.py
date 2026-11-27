# okc: problem=muse_moe_w4a16
"""Routed NVFP4 experts (W4A16), triton_fused_a4: a parallel routing kernel, two persistent Gluon
grouped GEMMs that dequantize NVFP4 straight into the tensor-core A-operand registers, and a
(token x H-chunk) parallel finalize that reads per-(pair, row-tile) sums of squares written once by
GEMM2's epilogue. a4 = a3 + STREAM (every CTA owns an equal range of k-steps, so there is no partly
empty last wave; items cut at range ends are summed deterministically by their last arriver) +
_route_kernel2 (shorter critical path).

Kernels per call (all CUDA-graph capturable; nothing derived from the inputs is cached; every
buffer is sized by the shape, never by values):
  1. _route_kernel2 (Triton; _route_kernel with ROUTE=1). CTAs 0..NRC-1 each own RB (token, slot) pairs. Every CTA histograms
     ALL local expert ids (total counts) and the ids before its block (prefix counts), so no CTA
     waits for another: pos[pair] = off[e] + before[e] + rank-in-block (stable, deterministic).
     It also writes ctok[chunk * BN + row] = token for GEMM1's activation gather. CTA 0 writes the
     chunk table (expert, first sorted row, rows <= BN) and meta[0] = number of chunks. CTAs >= NRC
     copy x into GEMM1's K order (a fixed permutation inside every 256-wide K step).
  2. _moe_gemm GEMM1 (Gluon): persistent grid; item = (TR-row tile of w13, chunk), TR = 16 x warps;
     STREAM: CTA p owns k-steps [s0(p), s0(p+1)) of all items' steps, else items p, p+G, ...
     Each CTA streams its items' weight tiles through a STAGES-deep cp.async ring (one flat
     pipeline across items; the next stage is issued right after the stage barrier, before the
     decode, and the next item's table entries are loaded one item ahead). E2M1 codes x E4M3
     scales are decoded with prmt/lop3 into BF16 registers that already are the wgmma (sm_90) /
     mma.sync (sm_8x local tests) A operand; swap-AB (tokens are N). Epilogue: x FP32 global scale,
     silu(gate) * up (gate/up rows interleaved per 8 in prepare) -> inter (BF16, as SGLang).
  3. _moe_gemm GEMM2: w2 over inter -> y (BF16, as SGLang) and ss[pair, tile] = sum over the
     tile's rows of (y * (1 + post_w))^2 in FP32 (each slot written exactly once).
  4. _finalize_kernel (Triton), grid (tokens, H / HC): out[t] = sum_k g_k * rsqrt(sum ss / H + eps)
     * y_k * (1 + post_w). Tokens without a local route get zeros.
On sm_90 kernels 2-4 use programmatic dependent launch: each runs griddepcontrol.wait before it
reads its predecessor's output; GEMM2 issues its first w2 tiles before that wait, and the finalize
loads its routing slots before it.

Weights are repacked losslessly in prepare(): codes stay 4-bit E2M1 codes and scales stay E4M3
bytes; only their order changes (tile-major, gate/up row interleave, and a bit permutation inside
each 32-bit word). Blocks whose scale is +-0 get zero codes and a +0 scale byte (identical values).

BENCH = True: prepare() also times config variants of these kernels on synthetic inputs of the 6
scored shapes (CUDA-graph replays, cold L2) and prints one table. kernel_fn never reads the bench:
its configs come from the static PROD table below.
"""

import math
import time
from typing import TypedDict

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import ampere
from triton.experimental.gluon.language.nvidia import hopper


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
# Production configs by batch-size bucket: the first row whose bound is >= M. Thresholds are
# bucket bounds (not exact scored shapes) so nearby shapes get the same kernels.
#   BN      tokens per chunk (MMA N), shared by both GEMMs
#   ST1/ST2 cp.async ring depth of GEMM1 / GEMM2
#   CPS1/2  max CTAs per SM (further capped by shared memory and registers)
#   NW1/2   warps per CTA: 4 -> 64-row weight tiles (one warpgroup), 8 -> 128-row tiles
#   SUB1/2  1: decode + MMA in 4 sub-steps of 64 K with async wgmma (fewer registers)
#   DEC     0: 9 ALU ops per 8 codes; 1: the 3 shifts as mul.hi (FMA pipe), 6 ALU ops
#   EARLY   1: issue the next stage right after the stage barrier (before the decode)
#   PING    1: even/odd ring stages in separate allocations (one CTA barrier per step; needs even
#           stages, odd ones fall back to a single ring)
#   PDL/G2PF  programmatic dependent launch / GEMM2 weight prefetch before its wait
#   MMAV2   1: mma.sync instead of wgmma on sm_90 (no generic->async proxy fence per step)
#   FENCE   0: timing diagnostic, no explicit proxy fence per step (the compiler still fences the
#           even ring)
#   HC      finalize H chunk per CTA
#   SK1/SK2 split-K of GEMM1 / GEMM2 (1, 2 or 4): K slices write FP32 partials, the last CTA of a
#           (tile, chunk) sums them in slice order and runs the epilogue (deterministic)
_SMALL = dict(BN=16, ST1=4, ST2=4, CPS1=3, CPS2=3, NW1=4, NW2=4, SUB1=0, SUB2=0, DEC=0, EARLY=1, PING=1)
_LARGE = dict(BN=32, ST1=4, ST2=4, CPS1=2, CPS2=2, NW1=4, NW2=4, SUB1=0, SUB2=0, DEC=0, EARLY=1, PING=1)
PROD = (
    # a5: per-bucket picks from the H200 bench of a4 (check faf4bdda, judge-like routings, us per
    # call, a3 -> pick). STREAM lost on the judge (a4 1.580x vs a3 1.683x), so it stays off except
    # GEMM1 at bs 13-24; a4's faster routing kernel (route 1.5-5.2 us vs 3.2-8.4) is kept everywhere.
    (4, dict(_SMALL, STREAM=0, SK2=2)),                                    # bs1 37.8 -> 35.8 (rr_sk2)
    (12, dict(_SMALL, MMAV2=1, BN=8, CPS1=4, CPS2=4, STREAM=0)),           # bs8 83.9 -> 82.3 (rr)
    (24, dict(_SMALL, MMAV2=1, BN=8, CPS1=4, CPS2=4, STREAM=1, STREAM2=0)),# bs16 112.6 -> 109.1 (g1only)
    (64, dict(_SMALL, MMAV2=1, BN=8, CPS1=4, CPS2=4, STREAM=0)),           # bs32 143.3 -> 141.9 (rr)
    (192, dict(_LARGE, BN=16, CPS1=3, CPS2=3, STREAM=0)),                  # bs128 257.9 -> 252.9 (rr)
    (1 << 30, dict(_LARGE, STREAM=0)),                                     # bs256 356.6 -> 353.5 (rr)
)
DEFAULTS = dict(BN=16, ST1=4, ST2=4, CPS1=3, CPS2=3, NW1=4, NW2=4, SUB1=0, SUB2=0, DEC=0, EARLY=1,
                PING=1, PDL=1, G2PF=1, DIAG=0, HC=512, RB=128, SK1=1, SK2=1, MMAV2=0, FENCE=1, STREAM=0,
                MINST=4, ROUTE=2)
FORCE_MMA_V2 = 0       # 1: mma.sync instead of wgmma on sm_90 (the path tested on sm_89)
ROUTE_ROW_CTAS = 512   # CTAs copying x into GEMM1's K order (beside the routing CTAs)
BENCH = False          # time config variants inside prepare() and print one table
BENCH_BUDGET_S = 200.0

POST_NORM_EPS = 1e-8
FK = 256    # K per pipeline step (one packed tile row = 128 bytes of codes)
PT = 64     # rows per packed weight tile
TILE_W = PT * FK // 2    # bytes of codes per (packed tile, k-step)
TILE_S = PT * FK // 16   # bytes of scales per (packed tile, k-step)
# BF16 high/low bytes of E2M1 values * 2^-126 for prmt: LUT_A indexed by (sign, e1), the immediate
# 0xC0804000 (LUT_B) by (e0, m)
LUT_A = 0x81800100
# pair q (0..3) of a decoded word sits at bits SHIFT[q] + 8v (+0,1: code & 3; +4,5: code >> 2)
_PAIR_SHIFT = (0, 2, 16, 18)


# ----------------------------------------------------------------------------------------------
# Gluon layouts (NW warps, 16 rows per warp)
# ----------------------------------------------------------------------------------------------

@gluon.constexpr_function
def _warp_rows(NW, ndim):
    out = []
    w = 16
    n = NW
    while n > 1:
        b = [0] * ndim
        b[0] = w
        out.append(b)
        w *= 2
        n //= 2
    return out


@gluon.constexpr_function
def _bytes_layout(NW):
    # [16NW, 128] uint8 codes of one (tile, k-step): thread (warp w, lane l) holds rows
    # 16w + (l >> 2) + {0, 8} and bytes 32 * (l & 3) + 0..31 (= words 8c..8c+7, c = l & 3)
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [8, 0]],
        lane_bases=[[0, 32], [0, 64], [1, 0], [2, 0], [4, 0]],
        warp_bases=_warp_rows(NW, 2), block_bases=[], shape=[16 * NW, 128])


@gluon.constexpr_function
def _scale3_layout(NW):
    # [16NW, 16, 8]: (row, 16-block, byte of the block's 8 code bytes); slice dim 2 -> scales
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 1, 0], [0, 2, 0], [8, 0, 0]],
        lane_bases=[[0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
        warp_bases=_warp_rows(NW, 3), block_bases=[], shape=[16 * NW, 16, 8])


@gluon.constexpr_function
def _mma_layout(BN, USE_V3, NW):
    if USE_V3:
        return gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    return gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[NW, 1], instr_shape=[16, 8])


@gluon.constexpr_function
def _act_copy_layout(VEC, NW):
    # [256, BN] activation tile, K (dim 0) fastest: VEC contiguous elements per thread
    return gl.BlockedLayout(size_per_thread=[VEC, 1], threads_per_warp=[32, 1], warps_per_cta=[1, NW],
                            order=[0, 1])


# ----------------------------------------------------------------------------------------------
# Gluon helpers
# ----------------------------------------------------------------------------------------------

@gluon.jit
def _gdc_wait_gl():
    # wait until the preceding kernel (PDL primary) has completed and its writes are visible
    gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                              pack=1)


@gluon.jit
def _gdc_launch_gl():
    # allow the next kernel (PDL secondary) to start launching its CTAs
    gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                              is_pure=False, pack=1)


@gluon.jit
def _proxy_fence_gl():
    gl.inline_asm_elementwise("fence.proxy.async.shared::cta; // dummy $0", "=r", [], dtype=gl.int32,
                              is_pure=False, pack=1)


@gluon.jit
def _dec_asm(words_b, sc, la, k16, k30, DEC: gl.constexpr, DIAG: gl.constexpr):
    """words_b uint8 [R, C] packed codes; sc int32 [R, C]: bf16x2 (scale * 2^110) twice, at every byte
    of its block; la/k16/k30 int32 [R, C]: loop-invariant constants in registers (LUT word, 2^16,
    2^30). Returns two bf16 [R, C] tensors (4 decoded bf16x2 registers per word)."""
    if DIAG == 1:
        # timing diagnostic: no decode (A = raw code words)
        r0, r1 = gl.inline_asm_elementwise(
            asm="mov.b32 $0, $4; mov.b32 $1, $4; mov.b32 $2, $4; mov.b32 $3, $4;",
            constraints="=r,=r,=r,=r,r", args=[words_b], dtype=(gl.bfloat16, gl.bfloat16),
            is_pure=True, pack=4)
    elif DEC == 0:
        r0, r1 = gl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 s0, s1, t, z;
            mov.b32 z, 0x80008000;
            lop3.b32 s0, $4, 0x33333333, 0x04040404, 0xea;
            shr.u32 t, $4, 2;
            lop3.b32 s1, t, 0x33333333, 0x04040404, 0xea;
            prmt.b32 $0, $9, 0xC0804000, s0;
            prmt.b32 $1, $9, 0xC0804000, s1;
            shr.u32 s0, s0, 16;
            shr.u32 s1, s1, 16;
            prmt.b32 $2, $9, 0xC0804000, s0;
            prmt.b32 $3, $9, 0xC0804000, s1;
            fma.rn.bf16x2 $0, $0, $5, z;
            fma.rn.bf16x2 $1, $1, $5, z;
            fma.rn.bf16x2 $2, $2, $5, z;
            fma.rn.bf16x2 $3, $3, $5, z;
            }
            """,
            constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r",
            args=[words_b, sc, la], dtype=(gl.bfloat16, gl.bfloat16), is_pure=True, pack=4)
    else:
        # DEC == 1: the three right shifts as mul.hi.u32 by register constants (IMAD.HI, FMA pipe):
        # x >> 2 == hi(x * 2^30), x >> 16 == hi(x * 2^16); the constants come from memory so ptxas
        # cannot turn them back into shifts.
        r0, r1 = gl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 s0, s1, t, z;
            mov.b32 z, 0x80008000;
            lop3.b32 s0, $4, 0x33333333, 0x04040404, 0xea;
            mul.hi.u32 t, $4, $17;
            lop3.b32 s1, t, 0x33333333, 0x04040404, 0xea;
            prmt.b32 $0, $9, 0xC0804000, s0;
            prmt.b32 $1, $9, 0xC0804000, s1;
            mul.hi.u32 s0, s0, $13;
            mul.hi.u32 s1, s1, $13;
            prmt.b32 $2, $9, 0xC0804000, s0;
            prmt.b32 $3, $9, 0xC0804000, s1;
            fma.rn.bf16x2 $0, $0, $5, z;
            fma.rn.bf16x2 $1, $1, $5, z;
            fma.rn.bf16x2 $2, $2, $5, z;
            fma.rn.bf16x2 $3, $3, $5, z;
            }
            """,
            constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
            args=[words_b, sc, la, k16, k30], dtype=(gl.bfloat16, gl.bfloat16), is_pure=True, pack=4)
    return r0, r1


@gluon.jit
def _decode(words_b, sc, la, k16, k30, DEC: gl.constexpr, DIAG: gl.constexpr):
    """One 256-K step: [R, 128] code bytes -> bf16 [R, 256] = e2m1 * scale * 2^-16 in dot order k'."""
    R: gl.constexpr = words_b.shape[0]
    r0, r1 = _dec_asm(words_b, sc, la, k16, k30, DEC, DIAG)
    x = gl.join(r0, r1)                      # [R, 128, 2]: (row, b = 32c + 4u + 2 i1 + i0, h)
    x = gl.reshape(x, [R, 4, 8, 2, 2, 2])    # (row, c, u, i1, i0, h)
    x = gl.permute(x, [0, 2, 3, 5, 1, 4])    # (row, u, i1, h, c, i0)
    return gl.reshape(x, [R, 256])           # k' = i0 + 2c + 8h + 16 i1 + 32u


@gluon.jit
def _decode_sub(words_b, sc, la, k16, k30, DEC: gl.constexpr, DIAG: gl.constexpr):
    """One 64-K sub-step: words_b uint8 [R, 32] (byte 8c + 4u' + 2 i1 + i0 of the sub-step).
    Returns bf16 [R, 64] in sub-step dot order k' = i0 + 2c + 8h + 16 i1 + 32u'."""
    R: gl.constexpr = words_b.shape[0]
    r0, r1 = _dec_asm(words_b, sc, la, k16, k30, DEC, DIAG)
    x = gl.join(r0, r1)                      # [R, 32, 2]: (row, b = 8c + 4u' + 2 i1 + i0, h)
    x = gl.reshape(x, [R, 4, 2, 2, 2, 2])    # (row, c, u', i1, i0, h)
    x = gl.permute(x, [0, 2, 3, 5, 1, 4])    # (row, u', i1, h, c, i0)
    return gl.reshape(x, [R, 64])


@gluon.jit
def _split4(v):
    """[R, 4 * W] whose column index is 4 * a + j (j a register dimension) -> 4 tensors [R, W]."""
    R: gl.constexpr = v.shape[0]
    W: gl.constexpr = v.shape[1] // 4
    v = gl.reshape(v, [R, W, 2, 2])          # (row, a, jh, jl)
    e, o = gl.split(v)                       # jl = 0 / 1: [R, W, 2(jh)]
    v0, v2 = gl.split(e)
    v1, v3 = gl.split(o)
    return v0, v1, v2, v3


@gluon.jit
def _split_sub(v):
    """[R, 128] in the layout of one 256-K step's code bytes (byte 32c + 8j + r8 of a row belongs to
    sub-step j) -> the 4 sub-steps' [R, 32] (index 8c + r8); register-only."""
    R: gl.constexpr = v.shape[0]
    return _split4(gl.reshape(gl.permute(gl.reshape(v, [R, 4, 4, 8]), [0, 1, 3, 2]), [R, 128]))


@gluon.jit
def _scale_pairs(s8, k16, SCALE_FAST: gl.constexpr):
    """uint8 E4M3 scale bytes [R, 16] -> int32 [R, 16] holding bf16x2 (s * 2^110, s * 2^110) (exact).
    Fast path (prepare() checked: every scale byte is +0 or a positive normal): one prmt puts the
    byte in both halves, one mad (by the register constant 16) shifts it into the BF16 exponent and
    adds the bias."""
    if SCALE_FAST:
        return gl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 t;
            prmt.b32 t, $4, 0, 0x4040;
            mad.lo.u32 $0, t, $5, 0x73007300;
            prmt.b32 t, $4, 0, 0x4141;
            mad.lo.u32 $1, t, $5, 0x73007300;
            prmt.b32 t, $4, 0, 0x4242;
            mad.lo.u32 $2, t, $5, 0x73007300;
            prmt.b32 t, $4, 0, 0x4343;
            mad.lo.u32 $3, t, $5, 0x73007300;
            }
            """,
            constraints="=r,=r,=r,=r,r,r,r,r,r", args=[s8, k16], dtype=gl.int32, is_pure=True, pack=4)
    else:
        f = s8.to(gl.float8e4nv, bitcast=True).to(gl.float32)
        b = (f * 1.2980742146337069e+33).to(gl.bfloat16)  # 2^110, exact
        u = b.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        return u | (u << 16)


@gluon.jit
def _kp_of_orig(o):
    return ((o & 1) + 2 * (o >> 6) + 8 * ((o >> 1) & 1) + 16 * ((o >> 2) & 1) + 32 * ((o >> 3) & 7))


@gluon.jit
def _item_info(item, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT: gl.constexpr, KS: gl.constexpr,
               BN: gl.constexpr, GEMM1: gl.constexpr, NW: gl.constexpr, SK: gl.constexpr):
    """Work item -> (first (packed tile, k-step) index of its K slice, activation row offsets [BN]
    (int64, K slice included), rows). Item = (row tile t, chunk c, K slice h): (t * TC + c) * SK + h.
    Items past the end give rows = 0 (they are never issued)."""
    valid = item < n_items
    tcs = gl.maximum(TC, 1)
    tcix = item // SK
    h = item % SK
    t = tcix // tcs
    c = gl.where(valid, tcix % tcs, 0)
    e = gl.load(chunk_ptr + c, mask=valid, other=0)
    start = gl.load(chunk_ptr + MAXC + c, mask=valid, other=0)
    n = gl.load(chunk_ptr + 2 * MAXC + c, mask=valid, other=0)
    PPT: gl.constexpr = NW // 4               # packed 64-row tiles per TR-row tile
    KSS: gl.constexpr = KS // SK
    tile = (e * (RT * PPT) + t * PPT).to(gl.int64) * KS + h * KSS
    K: gl.constexpr = KS * 256
    ACL: gl.constexpr = _act_copy_layout(8, NW)
    nn = gl.arange(0, BN, layout=gl.SliceLayout(0, ACL))
    if GEMM1:
        # x was copied in dot order k' by the routing launch; gather its rows by token
        tok = gl.load(ctok_ptr + c * BN + nn, mask=nn < n, other=0)
        arow = tok.to(gl.int64) * K + h * (KSS * 256)
    else:
        arow = (start + nn).to(gl.int64) * K + h * (KSS * 256)
    return tile, arow, n


@gluon.jit
def _issue_w(slot, tile, ks, w_ptr, s_ptr, w_smem, s_smem, KS: gl.constexpr, NW: gl.constexpr):
    """cp.async the codes (TR x 128 B) and scales (TR x 16 B) of (tile, k-step ks) into `slot`.
    Rows 64p..64p+63 of a TR-row tile are packed tile `tile/KS + p`."""
    R: gl.constexpr = 16 * NW
    WCL: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [NW, 1], [1, 0])
    wr = gl.arange(0, R, layout=gl.SliceLayout(1, WCL))
    wc = gl.arange(0, 128, layout=gl.SliceLayout(0, WCL))
    woff = ((wr // 64) * (KS * 8192) + (wr % 64) * 128)[:, None] + wc[None, :]
    ampere.async_copy.async_load(w_smem.index(slot), (w_ptr + (tile + ks) * 8192) + woff)
    SCL: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [NW, 1], [1, 0])
    sr = gl.arange(0, R, layout=gl.SliceLayout(1, SCL))
    sc = gl.arange(0, 16, layout=gl.SliceLayout(0, SCL))
    soff = ((sr // 64) * (KS * 1024) + (sr % 64) * 16)[:, None] + sc[None, :]
    ampere.async_copy.async_load(s_smem.index(slot), (s_ptr + (tile + ks) * 1024) + soff)


@gluon.jit
def _issue_a(slot, ks, arow, n, act_ptr, a_smem, BN: gl.constexpr, NW: gl.constexpr):
    """cp.async the activations [256 (k'), BN (tokens)] of k-step ks into `slot` (rows >= n zeroed)."""
    ACL: gl.constexpr = _act_copy_layout(8, NW)
    kk = gl.arange(0, 256, layout=gl.SliceLayout(1, ACL))
    nn = gl.arange(0, BN, layout=gl.SliceLayout(0, ACL))
    aptr = (act_ptr + ks * 256) + (arow[None, :] + kk[:, None])
    ampere.async_copy.async_load(a_smem.index(slot), aptr, mask=(nn < n)[None, :])


@gluon.jit
def _compute(wbuf, sbuf, abuf, acc, dsum, la, k16, k30, c16, BN: gl.constexpr, USE_V3: gl.constexpr,
             SCALE_FAST: gl.constexpr, SUB: gl.constexpr, NW: gl.constexpr, DEC: gl.constexpr, DIAG: gl.constexpr):
    """One 256-K step from one ring slot: decode the weight codes into A registers, acc += A x act."""
    TR: gl.constexpr = 16 * NW
    LB: gl.constexpr = _bytes_layout(NW)
    L3: gl.constexpr = _scale3_layout(NW)
    LS: gl.constexpr = gl.SliceLayout(2, L3)
    MMA: gl.constexpr = _mma_layout(BN, USE_V3, NW)
    DA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MMA, k_width=2)
    wb = wbuf.load(LB)
    if DIAG == 3:
        # timing diagnostic: stream only (fold the code words into one XOR per row, no decode/MMA)
        wv = gl.inline_asm_elementwise(
            asm="mov.b32 $0, $4; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0;",
            constraints="=r,=r,=r,=r,r", args=[wb], dtype=gl.int32, is_pure=True, pack=4)
        dsum = dsum ^ gl.xor_sum(wv, axis=1)
    else:
        s8 = sbuf.load(LS)
        sp = _scale_pairs(s8, c16, SCALE_FAST)
        sp3 = gl.broadcast(gl.expand_dims(sp, 2), gl.full([TR, 16, 8], 0, gl.int32, layout=L3))[0]
        scb = gl.convert_layout(gl.reshape(sp3, [TR, 128]), LB, assert_trivial=True)
        if SUB:
            # byte 32c + 8j + r8 of a row (and its scale) belongs to sub-step j: split in registers
            w0, w1, w2, w3 = _split_sub(wb)
            s0, s1, s2, s3 = _split_sub(scb)
            l0, l1, l2, l3 = _split_sub(la)
            m0, m1, m2, m3 = _split_sub(k16)
            n0, n1, n2, n3 = _split_sub(k30)
            if USE_V3:
                a0 = gl.convert_layout(_decode_sub(w0, s0, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = hopper.warpgroup_mma(a0, abuf.slice(0, 64, dim=0), acc, is_async=True)
                a1 = gl.convert_layout(_decode_sub(w1, s1, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = hopper.warpgroup_mma(a1, abuf.slice(64, 64, dim=0), acc, is_async=True)
                acc, a0 = hopper.warpgroup_mma_wait(1, deps=[acc, a0])
                a2 = gl.convert_layout(_decode_sub(w2, s2, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = hopper.warpgroup_mma(a2, abuf.slice(128, 64, dim=0), acc, is_async=True)
                acc, a1 = hopper.warpgroup_mma_wait(1, deps=[acc, a1])
                a3 = gl.convert_layout(_decode_sub(w3, s3, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = hopper.warpgroup_mma(a3, abuf.slice(192, 64, dim=0), acc, is_async=True)
                acc, a2, a3 = hopper.warpgroup_mma_wait(0, deps=[acc, a2, a3])
            else:
                DB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
                aj = gl.convert_layout(_decode_sub(w0, s0, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = ampere.mma_v2(aj, abuf.slice(0, 64, dim=0).load(DB), acc)
                aj = gl.convert_layout(_decode_sub(w1, s1, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = ampere.mma_v2(aj, abuf.slice(64, 64, dim=0).load(DB), acc)
                aj = gl.convert_layout(_decode_sub(w2, s2, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = ampere.mma_v2(aj, abuf.slice(128, 64, dim=0).load(DB), acc)
                aj = gl.convert_layout(_decode_sub(w3, s3, l0, m0, n0, DEC, DIAG), DA, assert_trivial=True)
                acc = ampere.mma_v2(aj, abuf.slice(192, 64, dim=0).load(DB), acc)
        else:
            a = gl.convert_layout(_decode(wb, scb, la, k16, k30, DEC, DIAG), DA, assert_trivial=True)
            if USE_V3:
                acc = hopper.warpgroup_mma(a, abuf, acc)
            else:
                DB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=2)
                acc = ampere.mma_v2(a, abuf.load(DB), acc)
    return acc, dsum


@gluon.jit
def _prefetch(g, total, ws, w_w, s_w, a_w, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n,
              w_ptr, s_ptr, act_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items, G,
              RT: gl.constexpr, KS: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, GEMM1: gl.constexpr,
              NW: gl.constexpr, SK: gl.constexpr):
    """Issue step g + STAGES - 1 (the prefetch cursor) into slot ws of (w_w, s_w, a_w); advance the
    cursor (the next item's table entries were loaded one item ahead)."""
    if g + (STAGES - 1) < total:
        _issue_w(ws, p_tile, p_ks, w_ptr, s_ptr, w_w, s_w, KS, NW)
        _issue_a(ws, p_ks, p_arow, p_n, act_ptr, a_w, BN, NW)
    ampere.async_copy.commit_group()
    p_ks += 1
    if p_ks == KS // SK:
        # G is the item stride of this CTA: the grid size (round robin) or 1 (STREAM)
        p_ks = 0
        p_item += G
        p_tile = n_tile
        p_arow = n_arow
        p_n = n_n
        n_tile, n_arow, n_n = _item_info(p_item + G, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT, KS, BN, GEMM1, NW, SK)
    return p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n


@gluon.jit
def _membar_gl():
    gl.inline_asm_elementwise("membar.gl; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _epilogue_out(acc, tcix, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC,
                  RT: gl.constexpr, BN: gl.constexpr, GEMM1: gl.constexpr, USE_V3: gl.constexpr, NW: gl.constexpr):
    """Outputs of a finished (row tile, chunk) tcix: x global scale; GEMM1 -> silu(gate) * up as BF16
    inter (GEMM2's dot order); GEMM2 -> BF16 y and the FP32 sum of squares of (y * w1) over the
    tile's rows (one slot per (pair row, tile), written once). Its table entries are L1 hits (the
    prefetch cursor read them)."""
    TR: gl.constexpr = 16 * NW
    MMA: gl.constexpr = _mma_layout(BN, USE_V3, NW)
    t = tcix // TC
    c = tcix % TC
    e = gl.load(chunk_ptr + c)
    start = gl.load(chunk_ptr + MAXC + c)
    n = gl.load(chunk_ptr + 2 * MAXC + c)
    gs = gl.load(gs_ptr + e)
    rr = gl.arange(0, TR, layout=gl.SliceLayout(1, MMA))
    nn = gl.arange(0, BN, layout=gl.SliceLayout(0, MMA))
    ncol = gl.broadcast(nn[None, :], rr[:, None])[0]
    y = acc * gs
    if GEMM1:
        I_OUT: gl.constexpr = RT * TR // 2
        ch = (TR // 2) * t + (rr // 16) * 8 + (rr % 8)
        chp = (ch // 256) * 256 + _kp_of_orig(ch % 256)
        off = (start + nn)[None, :].to(gl.int64) * I_OUT + chp[:, None]
        y4 = gl.permute(gl.reshape(y, [TR // 16, 2, 8, BN]), [0, 2, 3, 1])
        o4 = gl.permute(gl.reshape(off, [TR // 16, 2, 8, BN]), [0, 2, 3, 1])
        n4 = gl.permute(gl.reshape(ncol, [TR // 16, 2, 8, BN]), [0, 2, 3, 1])
        gt, up = gl.split(y4)
        og, ou = gl.split(o4)
        ng, nu = gl.split(n4)
        hv = gt / (1.0 + gl.exp(-gt)) * up
        gl.store(out_ptr + og, hv.to(gl.bfloat16), mask=ng < n)
    else:
        H_OUT: gl.constexpr = RT * TR
        off = (start + nn)[None, :].to(gl.int64) * H_OUT + (TR * t + rr)[:, None]
        gl.store(out_ptr + off, y.to(gl.bfloat16), mask=ncol < n)
        pw = gl.load(w1_ptr + TR * t + rr)
        z = y * pw[:, None]
        ssv = gl.sum(z * z, axis=0)
        gl.store(ss_ptr + (start + nn).to(gl.int64) * RT + t, ssv, mask=nn < n)


@gluon.jit
def _epilogue(acc, g, pid, G, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, part_ptr, cnt_ptr, s0,
              RT: gl.constexpr, KS: gl.constexpr, BN: gl.constexpr, GEMM1: gl.constexpr, USE_V3: gl.constexpr,
              NW: gl.constexpr, SK: gl.constexpr, STREAM: gl.constexpr):
    """Item (or item segment) done at step g.
    Split-K (SK > 1): every K slice stores its FP32 partial, then takes a ticket on the (tile, chunk)
    counter (zeroed by the routing kernel every call); the last one sums the SK partials in slice
    order (deterministic whoever arrives last) and runs the outputs.
    STREAM: a whole item runs the outputs here. A cut segment (an item shared with the CTA before or
    after) only stores its FP32 partial, in this CTA's slot 0 (its first segment) or 1 (its last);
    _stream_fixup takes the tickets after the main loop (keeps that code out of the hot loop)."""
    TR: gl.constexpr = 16 * NW
    MMA: gl.constexpr = _mma_layout(BN, USE_V3, NW)
    rr = gl.arange(0, TR, layout=gl.SliceLayout(1, MMA))
    nn = gl.arange(0, BN, layout=gl.SliceLayout(0, MMA))
    if STREAM:
        s = s0 + g
        item = s // KS
        ibeg = item * KS
        # the segment is the whole item iff it starts at the item's first step and ends at its last
        if (ibeg < s0) | ((s % KS) != KS - 1):
            poff = (rr * BN)[:, None] + nn[None, :]
            slot = gl.where(ibeg <= s0, 0, 1)   # the CTA's first segment starts at s0
            gl.store(part_ptr + (pid * 2 + slot).to(gl.int64) * (TR * BN) + poff, acc)
        else:
            _epilogue_out(acc, item, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, RT, BN, GEMM1, USE_V3, NW)
    elif SK > 1:
        item = pid + (g // (KS // SK)) * G
        tcix = item // SK
        poff = (rr * BN)[:, None] + nn[None, :]
        pbase = part_ptr + tcix.to(gl.int64) * (SK * TR * BN)
        gl.store(pbase + (item % SK) * (TR * BN) + poff, acc)
        _membar_gl()
        gl.barrier()
        ticket = gl.atomic_add(cnt_ptr + tcix, 1, sem="acq_rel", scope="gpu")
        if ticket % SK == SK - 1:   # modulo: also right if a timing graph replays without the zeroing
            _membar_gl()
            acc = gl.load(pbase + poff, cache_modifier=".cg")
            for h in gl.static_range(1, SK):
                acc += gl.load(pbase + h * (TR * BN) + poff, cache_modifier=".cg")
            _epilogue_out(acc, tcix, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, RT, BN, GEMM1, USE_V3, NW)
    else:
        item = pid + (g // KS) * G
        _epilogue_out(acc, item, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, RT, BN, GEMM1, USE_V3, NW)


@gluon.jit
def _stream_fixup(item, cut, G, q, r, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, part_ptr, cnt_ptr,
                  RT: gl.constexpr, KS: gl.constexpr, BN: gl.constexpr, GEMM1: gl.constexpr, USE_V3: gl.constexpr,
                  NW: gl.constexpr):
    """STREAM, after the main loop: for a cut segment of `item` (its partial is in this CTA's slot),
    take a ticket on the item's counter (zeroed by the routing kernel every call). The item's
    segments belong to CTAs pf..pl; the last arriver sums their partials in CTA (= K) order, so the
    result does not depend on who arrives last, and runs the outputs."""
    TR: gl.constexpr = 16 * NW
    MMA: gl.constexpr = _mma_layout(BN, USE_V3, NW)
    if cut:
        rr = gl.arange(0, TR, layout=gl.SliceLayout(1, MMA))
        nn = gl.arange(0, BN, layout=gl.SliceLayout(0, MMA))
        poff = (rr * BN)[:, None] + nn[None, :]
        _membar_gl()
        gl.barrier()
        ticket = gl.atomic_add(cnt_ptr + item, 1, sem="acq_rel", scope="gpu")
        # CTA of step t: t // (q + 1) for t < r (q + 1), else r + (t - r (q + 1)) // q
        ibeg = item * KS
        rq = r * (q + 1)
        t1 = ibeg + KS - 1
        pf = gl.where(ibeg < rq, ibeg // (q + 1), r + (ibeg - rq) // gl.maximum(q, 1))
        pl = gl.where(t1 < rq, t1 // (q + 1), r + (t1 - rq) // gl.maximum(q, 1))
        nseg = pl - pf + 1
        if ticket % nseg == nseg - 1:   # modulo: also right if a timing graph replays without the zeroing
            _membar_gl()
            acc = gl.zeros([TR, BN], gl.float32, layout=MMA)
            for p in range(pf, pl + 1):
                # CTA p's segment of the item is its first (slot 0) iff its range starts inside the item
                sl = gl.where(p * q + gl.minimum(p, r) < ibeg, 1, 0)
                acc += gl.load(part_ptr + (p * 2 + sl).to(gl.int64) * (TR * BN) + poff, cache_modifier=".cg")
            _epilogue_out(acc, item, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, RT, BN, GEMM1, USE_V3, NW)


@gluon.jit
def _step(g, total, rs, w_r, s_r, a_r, ws, w_w, s_w, a_w,
          acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n, la, k16, k30, c16,
          w_ptr, s_ptr, gs_ptr, act_ptr, out_ptr, ss_ptr, w1_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items, pid, G,
          part_ptr, cnt_ptr, GI, s0,
          RT: gl.constexpr, KS: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, GEMM1: gl.constexpr,
          USE_V3: gl.constexpr, SCALE_FAST: gl.constexpr, SUB: gl.constexpr, NW: gl.constexpr,
          DEC: gl.constexpr, EARLY: gl.constexpr, DIAG: gl.constexpr, SK: gl.constexpr, FENCE: gl.constexpr,
          STREAM: gl.constexpr):
    """Pipeline step g: wait for its slot (rs of w_r/s_r/a_r), refill slot ws of w_w/s_w/a_w with
    step g + STAGES - 1 (before the compute with EARLY, after it otherwise), compute, epilogue at the
    item's (segment's) last step. With PING the compiler's barrier after the wait is the only one per
    step (the refilled and the read slots are separate allocations, so its hazard analysis adds no
    other). GI: the prefetch cursor's item stride (G round robin, 1 with STREAM)."""
    # the compiler puts a CTA barrier right after the wait (every thread's copies of step g landed)
    ampere.async_copy.wait_group(STAGES - 2)
    if USE_V3 and FENCE:
        # generic-proxy (cp.async) writes -> async-proxy (wgmma) reads: a proxy fence after that
        # barrier in every step (the compiler's own fence pass only covers the even ring with PING).
        # Inline asm, so the hazard analysis does not add another barrier in front of it.
        _proxy_fence_gl()
    if EARLY:
        p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n = _prefetch(
            g, total, ws, w_w, s_w, a_w, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n,
            w_ptr, s_ptr, act_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items, GI, RT, KS, BN, STAGES, GEMM1, NW, SK)
    acc, dsum = _compute(w_r.index(rs), s_r.index(rs), a_r.index(rs), acc, dsum, la, k16, k30, c16,
                         BN, USE_V3, SCALE_FAST, SUB, NW, DEC, DIAG)
    if not EARLY:
        p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n = _prefetch(
            g, total, ws, w_w, s_w, a_w, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n,
            w_ptr, s_ptr, act_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items, GI, RT, KS, BN, STAGES, GEMM1, NW, SK)
    if STREAM:
        seg_end = (((s0 + g) % KS) == KS - 1) | (g == total - 1)
    else:
        seg_end = g % (KS // SK) == KS // SK - 1
    if seg_end:
        _epilogue(acc, g, pid, G, TC, gs_ptr, out_ptr, ss_ptr, w1_ptr, chunk_ptr, MAXC, part_ptr, cnt_ptr, s0,
                  RT, KS, BN, GEMM1, USE_V3, NW, SK, STREAM)
        acc = gl.zeros_like(acc)
    return acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n


@gluon.jit
def _moe_gemm(w_ptr, s_ptr, gs_ptr, act_ptr, out_ptr, ss_ptr, w1_ptr, ctok_ptr, chunk_ptr, meta_ptr, lut_ptr,
              part_ptr, cnt_ptr, MAXC,
              RT: gl.constexpr, KS: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr,
              GEMM1: gl.constexpr, USE_V3: gl.constexpr, SCALE_FAST: gl.constexpr, PDL: gl.constexpr,
              PREFETCH_W: gl.constexpr, SUB: gl.constexpr, NW: gl.constexpr, DEC: gl.constexpr,
              EARLY: gl.constexpr, DIAG: gl.constexpr, PING: gl.constexpr, SK: gl.constexpr,
              FENCE: gl.constexpr, STREAM: gl.constexpr, MINST: gl.constexpr):
    """GEMM1: w = w13 (rows gate/up interleaved per 8), act = x [M, H] in dot order gathered by
    token, out = inter [P, I] in GEMM2's dot order. GEMM2: w = w2, act = inter, out = y [P, H] and
    ss [P, RT] (per row tile: sum of (y * w1)^2 in FP32). RT = row tiles of TR = 16 * NW rows.

    Work split: round robin (item i -> CTA i mod G, SK K slices per item), or STREAM: the S = items x
    KS k-steps in item order (item = row tile x chunk count + chunk) are cut into G equal ranges, CTA p
    owns [p * S // G, (p + 1) * S // G). Every CTA then streams the same number of steps (+-1), so
    there is no partly empty last wave; items cut at range ends are summed by their last arriver.

    PING (STAGES even): even steps live in ring A, odd steps in ring B (separate allocations), the
    loop is unrolled by 2, so the slot refilled at step g (parity of g + STAGES - 1) is provably not
    the one read at step g and the compiler needs one CTA barrier per step instead of two.

    PDL: without PREFETCH_W, wait for the predecessor before anything else. With PREFETCH_W (GEMM2),
    the routing tables are already complete (kernel 1 finished before GEMM1 passed its own wait and
    released this launch), so the first STAGES-1 weight steps are issued before waiting for GEMM1's
    output; activations only after the wait."""
    if PDL:
        if not PREFETCH_W:
            _gdc_wait_gl()
            _gdc_launch_gl()
    TR: gl.constexpr = 16 * NW
    LB: gl.constexpr = _bytes_layout(NW)
    L3: gl.constexpr = _scale3_layout(NW)
    LS: gl.constexpr = gl.SliceLayout(2, L3)
    MMA: gl.constexpr = _mma_layout(BN, USE_V3, NW)
    WSL: gl.constexpr = gl.SwizzledSharedLayout(vec=16, per_phase=1, max_phase=8, order=[1, 0])
    SSL: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    ASL: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2, transposed=True)

    pid = gl.program_id(0)
    G = gl.num_programs(0)
    TC = gl.load(meta_ptr)
    n_items = TC * RT * SK
    if STREAM:
        S = n_items * KS
        # at most S // MINST CTAs take part (each >= MINST steps); the others get empty ranges.
        # CTA p < G owns q + (p < r) steps from s0(p) = p * q + min(p, r) (q = S // G, r = S % G).
        G = gl.minimum(gl.maximum(S // MINST, 1), G)
        q = S // G
        r = S % G
        s0 = pid * q + gl.minimum(pid, r)
        total = gl.where(pid < G, q + (pid < r).to(gl.int32), 0)
        GI = 1
        p_item = s0 // KS
        p_ks = s0 % KS
    else:
        q = n_items * 0
        r = q
        s0 = q
        my_items = (n_items - pid + G - 1) // G
        total = my_items * (KS // SK)
        GI = G
        p_item = pid
        p_ks = 0
    # constants for the decode, loaded so they live in ordinary registers
    la = gl.full([TR, 128], 0, gl.int32, layout=LB) + gl.load(lut_ptr)
    k16 = gl.full([TR, 128], 0, gl.int32, layout=LB) + gl.load(lut_ptr + 1)
    k30 = gl.full([TR, 128], 0, gl.int32, layout=LB) + gl.load(lut_ptr + 2)
    c16 = gl.full([TR, 16], 0, gl.int32, layout=LS) + gl.load(lut_ptr + 3)

    if PING:
        H2: gl.constexpr = STAGES // 2
        wA = gl.allocate_shared_memory(gl.uint8, [H2, TR, 128], WSL)
        sA = gl.allocate_shared_memory(gl.uint8, [H2, TR, 16], SSL)
        aA = gl.allocate_shared_memory(gl.bfloat16, [H2, 256, BN], ASL)
        wB = gl.allocate_shared_memory(gl.uint8, [H2, TR, 128], WSL)
        sB = gl.allocate_shared_memory(gl.uint8, [H2, TR, 16], SSL)
        aB = gl.allocate_shared_memory(gl.bfloat16, [H2, 256, BN], ASL)
    else:
        wA = gl.allocate_shared_memory(gl.uint8, [STAGES, TR, 128], WSL)
        sA = gl.allocate_shared_memory(gl.uint8, [STAGES, TR, 16], SSL)
        aA = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 256, BN], ASL)
        wB = wA
        sB = sA
        aB = aA

    # prefetch cursor: (item, k-step) of the next step to load (set above); prologue step s goes to
    # ring A/B slot s // 2 (PING, by parity) or slot s
    p_tile, p_arow, p_n = _item_info(p_item, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT, KS, BN, GEMM1, NW, SK)
    if PREFETCH_W:
        # weights of the first STAGES-1 steps (one commit group each), then the wait, then their
        # activations (one group each). wait_group(STAGES-2) below stays correct: at step g < STAGES-1
        # the newest STAGES-2 groups are the activation groups of steps > g and the steps issued since.
        q_item = p_item
        q_ks = p_ks
        q_tile = p_tile
        for s in gl.static_range(STAGES - 1):
            if s < total:
                if PING and s % 2 == 1:
                    _issue_w(s // 2, q_tile, q_ks, w_ptr, s_ptr, wB, sB, KS, NW)
                elif PING:
                    _issue_w(s // 2, q_tile, q_ks, w_ptr, s_ptr, wA, sA, KS, NW)
                else:
                    _issue_w(s, q_tile, q_ks, w_ptr, s_ptr, wA, sA, KS, NW)
            ampere.async_copy.commit_group()
            q_ks += 1
            if q_ks == KS // SK:
                q_ks = 0
                q_item += GI
                q_tile, q_arow, q_n = _item_info(q_item, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT, KS, BN,
                                                 GEMM1, NW, SK)
        if PDL:
            _gdc_wait_gl()
            _gdc_launch_gl()
        for s in gl.static_range(STAGES - 1):
            if s < total:
                if PING and s % 2 == 1:
                    _issue_a(s // 2, p_ks, p_arow, p_n, act_ptr, aB, BN, NW)
                elif PING:
                    _issue_a(s // 2, p_ks, p_arow, p_n, act_ptr, aA, BN, NW)
                else:
                    _issue_a(s, p_ks, p_arow, p_n, act_ptr, aA, BN, NW)
            ampere.async_copy.commit_group()
            p_ks += 1
            if p_ks == KS // SK:
                p_ks = 0
                p_item += GI
                p_tile, p_arow, p_n = _item_info(p_item, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT, KS, BN,
                                                 GEMM1, NW, SK)
    else:
        for s in gl.static_range(STAGES - 1):
            if s < total:
                if PING and s % 2 == 1:
                    _issue_w(s // 2, p_tile, p_ks, w_ptr, s_ptr, wB, sB, KS, NW)
                    _issue_a(s // 2, p_ks, p_arow, p_n, act_ptr, aB, BN, NW)
                elif PING:
                    _issue_w(s // 2, p_tile, p_ks, w_ptr, s_ptr, wA, sA, KS, NW)
                    _issue_a(s // 2, p_ks, p_arow, p_n, act_ptr, aA, BN, NW)
                else:
                    _issue_w(s, p_tile, p_ks, w_ptr, s_ptr, wA, sA, KS, NW)
                    _issue_a(s, p_ks, p_arow, p_n, act_ptr, aA, BN, NW)
            ampere.async_copy.commit_group()
            p_ks += 1
            if p_ks == KS // SK:
                p_ks = 0
                p_item += GI
                p_tile, p_arow, p_n = _item_info(p_item, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT, KS, BN,
                                                 GEMM1, NW, SK)
    # the item after the prefetch cursor's, loaded one item ahead (its loads land long before use)
    n_tile, n_arow, n_n = _item_info(p_item + GI, TC, n_items, ctok_ptr, chunk_ptr, MAXC, RT, KS, BN, GEMM1, NW, SK)

    acc = gl.full([TR, BN], 0.0, gl.float32, layout=MMA)
    dsum = gl.full([TR], 0, gl.int32, layout=gl.SliceLayout(1, LB))
    if PING:
        for g2 in range(0, total, 2):
            # even step: read ring A, refill ring B (step g2 + STAGES - 1 is odd)
            acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n = _step(
                g2, total, (g2 // 2) % H2, wA, sA, aA, ((g2 + STAGES - 1) // 2) % H2, wB, sB, aB,
                acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n, la, k16, k30, c16,
                w_ptr, s_ptr, gs_ptr, act_ptr, out_ptr, ss_ptr, w1_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items,
                pid, G, part_ptr, cnt_ptr, GI, s0, RT, KS, BN, STAGES, GEMM1, USE_V3, SCALE_FAST, SUB, NW, DEC,
                EARLY, DIAG,
                SK, FENCE, STREAM)
            if g2 + 1 < total:
                # odd step: read ring B, refill ring A
                acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n = _step(
                    g2 + 1, total, ((g2 + 1) // 2) % H2, wB, sB, aB, ((g2 + STAGES) // 2) % H2, wA, sA, aA,
                    acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n, la, k16, k30, c16,
                    w_ptr, s_ptr, gs_ptr, act_ptr, out_ptr, ss_ptr, w1_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items,
                    pid, G, part_ptr, cnt_ptr, GI, s0, RT, KS, BN, STAGES, GEMM1, USE_V3, SCALE_FAST, SUB, NW, DEC,
                EARLY, DIAG,
                SK, FENCE, STREAM)
    else:
        for g in range(total):
            acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n = _step(
                g, total, g % STAGES, wA, sA, aA, (g + STAGES - 1) % STAGES, wA, sA, aA,
                acc, dsum, p_item, p_ks, p_tile, p_arow, p_n, n_tile, n_arow, n_n, la, k16, k30, c16,
                w_ptr, s_ptr, gs_ptr, act_ptr, out_ptr, ss_ptr, w1_ptr, ctok_ptr, chunk_ptr, MAXC, TC, n_items,
                pid, G, part_ptr, cnt_ptr, GI, s0, RT, KS, BN, STAGES, GEMM1, USE_V3, SCALE_FAST, SUB, NW, DEC,
                EARLY, DIAG,
                SK, FENCE, STREAM)
    ampere.async_copy.wait_group(0)
    if STREAM:
        # the range's first and last segments, if cut: tickets and the last arriver's sum
        s1 = s0 + total
        f = s0 // KS
        lst = (s1 - 1) // KS
        _stream_fixup(f, (total > 0) & ((s0 % KS != 0) | (s1 < (f + 1) * KS)), G, q, r, TC, gs_ptr, out_ptr, ss_ptr,
                      w1_ptr, chunk_ptr, MAXC, part_ptr, cnt_ptr, RT, KS, BN, GEMM1, USE_V3, NW)
        _stream_fixup(lst, (total > 0) & (lst > f) & (s1 % KS != 0), G, q, r, TC, gs_ptr, out_ptr, ss_ptr,
                      w1_ptr, chunk_ptr, MAXC, part_ptr, cnt_ptr, RT, KS, BN, GEMM1, USE_V3, NW)
    if DIAG == 3:
        dr = gl.arange(0, TR, layout=gl.SliceLayout(1, LB))
        gl.store(ss_ptr + dr, dsum.to(gl.float32), mask=dsum == 0x5A5A5A5A)


# ----------------------------------------------------------------------------------------------
# Triton kernels: routing and finalize
# ----------------------------------------------------------------------------------------------

@triton.jit
def _gdc_wait_tl():
    tl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False,
                              pack=1)


@triton.jit
def _gdc_launch_tl():
    tl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _orig_of_kp_tl(kp):
    return (64 * ((kp >> 1) & 3) + 8 * (kp >> 5) + 4 * ((kp >> 4) & 1) + 2 * ((kp >> 3) & 1) + (kp & 1))


@triton.jit
def _route_kernel(ids_ptr, pos_ptr, ctok_ptr, chunk_ptr, meta_ptr, x_ptr, xp_ptr, cnt_ptr,
                  P, M, local_start, MAXC, NRC, NCNT,
                  E: tl.constexpr, EB: tl.constexpr, RB: tl.constexpr, NB: tl.constexpr, BN: tl.constexpr,
                  BLOCK_C: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr, TOPK: tl.constexpr,
                  PDL: tl.constexpr):
    """CTAs [0, NRC): routing of pairs [RB * pid, RB * (pid + 1)) (p = t * top_k + k). A local pair
    of expert e gets sorted position off[e] + (local pairs of e before it, in p order): stable and
    deterministic. Non-local pairs get position -1. Chunk c of expert e covers sorted rows
    [off[e] + BN * j, ...) (j = c - cbeg[e]) with min(BN, cnt[e] - BN * j) rows; CTA 0 writes that
    table and meta[0] = chunks. CTAs >= NRC: copy ROWS rows of x into xp in GEMM1's dot order, and
    zero the NCNT split-K tickets (cnt) between them."""
    if PDL:
        _gdc_launch_tl()
    pid = tl.program_id(0)
    if pid >= NRC:
        r0 = (pid - NRC) * ROWS
        kk = tl.arange(0, H)
        src = (kk // 256) * 256 + _orig_of_kp_tl(kk % 256)
        for r in range(r0, tl.minimum(r0 + ROWS, M)):
            v = tl.load(x_ptr + r.to(tl.int64) * H + src)
            tl.store(xp_ptr + r.to(tl.int64) * H + kk, v)
        ncp = tl.num_programs(0) - NRC
        zz = tl.arange(0, 1024)
        for z0 in range((pid - NRC) * 1024, NCNT, ncp * 1024):
            tl.store(cnt_ptr + z0 + zz, tl.zeros([1024], tl.int32), mask=z0 + zz < NCNT)
        return
    blk0 = pid * RB
    eidx = tl.arange(0, EB)
    tot = tl.zeros([EB], tl.int32)
    bef = tl.zeros([EB], tl.int32)
    for p0 in range(0, P, NB):
        p = p0 + tl.arange(0, NB)
        e = tl.load(ids_ptr + p, mask=p < P, other=-1) - local_start
        loc = (p < P) & (e >= 0) & (e < E)
        eb = tl.where(loc, e, E)
        tot += tl.histogram(eb, EB)
        bef += tl.histogram(tl.where(p < blk0, eb, E), EB)
    counts = tl.where(eidx < E, tot, 0)
    before = tl.where(eidx < E, bef, 0)
    offs = tl.cumsum(counts, axis=0) - counts
    nch = (counts + BN - 1) // BN
    cend = tl.cumsum(nch, axis=0)
    cbeg = cend - nch

    q = blk0 + tl.arange(0, RB)
    e = tl.load(ids_ptr + q, mask=q < P, other=-1) - local_start
    loc = (q < P) & (e >= 0) & (e < E)
    eb = tl.where(loc, e, E)
    qi = tl.arange(0, RB)
    same = (eb[:, None] == eb[None, :]) & loc[None, :] & (qi[None, :] < qi[:, None])
    rank = tl.sum(same.to(tl.int32), axis=1)
    r_in_e = tl.gather(before, eb, 0) + rank          # rank among all pairs of expert e
    pos = tl.where(loc, tl.gather(offs, eb, 0) + r_in_e, -1)
    tl.store(pos_ptr + q, pos, mask=q < P)
    c = tl.gather(cbeg, eb, 0) + r_in_e // BN
    tl.store(ctok_ptr + c * BN + r_in_e % BN, q // TOPK, mask=loc)

    if pid == 0:
        total = tl.sum(nch, axis=0)
        tl.store(meta_ptr, total)
        for c0 in range(0, MAXC, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            valid = cc < total
            e_of = tl.sum(((cend[None, :] <= cc[:, None]) & (eidx[None, :] < E)).to(tl.int32), axis=1)
            oh = (eidx[None, :] == e_of[:, None]).to(tl.int32)
            cb = tl.sum(oh * cbeg[None, :], axis=1)
            ob = tl.sum(oh * offs[None, :], axis=1)
            cn = tl.sum(oh * counts[None, :], axis=1)
            ch = cc - cb
            tl.store(chunk_ptr + cc, e_of, mask=valid)
            tl.store(chunk_ptr + MAXC + cc, ob + ch * BN, mask=valid)
            tl.store(chunk_ptr + 2 * MAXC + cc, tl.minimum(cn - ch * BN, BN), mask=valid)


@triton.jit
def _route_kernel2(ids_ptr, pos_ptr, ctok_ptr, chunk_ptr, meta_ptr, x_ptr, xp_ptr, cnt_ptr,
                   P, M, local_start, MAXC, NRC, NCNT,
                   E: tl.constexpr, EB: tl.constexpr, RB: tl.constexpr, NB: tl.constexpr, BN: tl.constexpr,
                   JB: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr, TOPK: tl.constexpr, PDL: tl.constexpr,
                   ONE: tl.constexpr):
    """_route_kernel with a shorter critical path (same outputs): no 'before' histogram when one
    routing CTA holds every pair (ONE), and CTA 0 writes the chunk table expert-parallel (expert e's
    chunks cbeg[e] + j, j < nch[e], as masked [EB, JB] stores) instead of searching every chunk's
    expert with [BLOCK_C, EB] reductions."""
    if PDL:
        _gdc_launch_tl()
    pid = tl.program_id(0)
    if pid >= NRC:
        r0 = (pid - NRC) * ROWS
        kk = tl.arange(0, H)
        src = (kk // 256) * 256 + _orig_of_kp_tl(kk % 256)
        for r in range(r0, tl.minimum(r0 + ROWS, M)):
            v = tl.load(x_ptr + r.to(tl.int64) * H + src)
            tl.store(xp_ptr + r.to(tl.int64) * H + kk, v)
        ncp = tl.num_programs(0) - NRC
        zz = tl.arange(0, 1024)
        for z0 in range((pid - NRC) * 1024, NCNT, ncp * 1024):
            tl.store(cnt_ptr + z0 + zz, tl.zeros([1024], tl.int32), mask=z0 + zz < NCNT)
        return
    blk0 = pid * RB
    eidx = tl.arange(0, EB)
    tot = tl.zeros([EB], tl.int32)
    bef = tl.zeros([EB], tl.int32)
    for p0 in range(0, P, NB):
        p = p0 + tl.arange(0, NB)
        e = tl.load(ids_ptr + p, mask=p < P, other=-1) - local_start
        loc = (p < P) & (e >= 0) & (e < E)
        eb = tl.where(loc, e, E)
        tot += tl.histogram(eb, EB)
        if not ONE:
            bef += tl.histogram(tl.where(p < blk0, eb, E), EB)
    counts = tl.where(eidx < E, tot, 0)
    before = tl.where(eidx < E, bef, 0)
    offs = tl.cumsum(counts, axis=0) - counts
    nch = (counts + BN - 1) // BN
    cend = tl.cumsum(nch, axis=0)
    cbeg = cend - nch

    q = blk0 + tl.arange(0, RB)
    e = tl.load(ids_ptr + q, mask=q < P, other=-1) - local_start
    loc = (q < P) & (e >= 0) & (e < E)
    eb = tl.where(loc, e, E)
    qi = tl.arange(0, RB)
    same = (eb[:, None] == eb[None, :]) & loc[None, :] & (qi[None, :] < qi[:, None])
    rank = tl.sum(same.to(tl.int32), axis=1)
    r_in_e = tl.gather(before, eb, 0) + rank          # rank among all pairs of expert e
    pos = tl.where(loc, tl.gather(offs, eb, 0) + r_in_e, -1)
    tl.store(pos_ptr + q, pos, mask=q < P)
    c = tl.gather(cbeg, eb, 0) + r_in_e // BN
    tl.store(ctok_ptr + c * BN + r_in_e % BN, q // TOPK, mask=loc)

    if pid == 0:
        tl.store(meta_ptr, tl.sum(nch, axis=0))
        jmax = tl.max(nch, axis=0)
        for j0 in range(0, jmax, JB):
            jj = j0 + tl.arange(0, JB)
            m = (eidx[:, None] < E) & (jj[None, :] < nch[:, None])
            cc = cbeg[:, None] + jj[None, :]
            tl.store(chunk_ptr + cc, eidx[:, None] + 0 * jj[None, :], mask=m)
            tl.store(chunk_ptr + MAXC + cc, offs[:, None] + jj[None, :] * BN, mask=m)
            tl.store(chunk_ptr + 2 * MAXC + cc, tl.minimum(counts[:, None] - jj[None, :] * BN, BN), mask=m)


@triton.jit
def _finalize_kernel(y_ptr, ss_ptr, pos_ptr, tw_ptr, w1_ptr, out_ptr, eps,
                     H: tl.constexpr, HC: tl.constexpr, NT: tl.constexpr, NTP: tl.constexpr,
                     TOPK: tl.constexpr, TKP: tl.constexpr, PDL: tl.constexpr):
    """out[t, chunk] = sum_k g_k * rsqrt(sum_j ss[pos_k, j] / H + eps) * y[pos_k, chunk] * w1[chunk]."""
    t = tl.program_id(0)
    hc = tl.program_id(1)
    kk = tl.arange(0, TKP)
    km = kk < TOPK
    # routing slots and weights: written before GEMM1 started (kernel 1) / inputs, safe before the wait
    pos = tl.load(pos_ptr + t * TOPK + kk, mask=km, other=-1)
    g = tl.load(tw_ptr + t * TOPK + kk, mask=km, other=0.0)
    hh = hc * HC + tl.arange(0, HC)
    w1 = tl.load(w1_ptr + hh)
    valid = pos >= 0
    prow = tl.where(valid, pos, 0).to(tl.int64)
    if PDL:
        _gdc_wait_tl()
    jj = tl.arange(0, NTP)
    ss = tl.load(ss_ptr + prow[:, None] * NT + jj[None, :], mask=valid[:, None] & (jj[None, :] < NT), other=0.0)
    y = tl.load(y_ptr + prow[:, None] * H + hh[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    r = tl.where(valid, g * tl.rsqrt(tl.sum(ss, axis=1) / H + eps), 0.0)
    acc = tl.sum(y * r[:, None], axis=0) * w1
    tl.store(out_ptr + t.to(tl.int64) * H + hh, acc.to(tl.bfloat16))


# ----------------------------------------------------------------------------------------------
# prepare(): lossless repack
# ----------------------------------------------------------------------------------------------

def _pack_tiles(q: torch.Tensor, s8: torch.Tensor):
    """q uint8 [R, K/2] packed E2M1 (element 2i in the low nibble), s8 uint8 [R, K/16] E4M3 bytes
    -> (codes uint8 [R/64, K/256, 64, 128], scales uint8 [R/64, K/256, 64, 16]).

    Word j (bytes 4j..4j+3 of a tile row) holds original elements 8j + w of the 256-wide K step,
    w = 4 i1 + 2 h + i0, as pair q = 2h + i1, lane v = i0: bits SHIFT[q] + 8v + {0,1} = code & 3,
    bits SHIFT[q] + 8v + {4,5} = code >> 2. Blocks with a +-0 scale get all-zero codes and the scale
    byte +0 (their values are 0 whatever the codes, so the decoded weights are identical)."""
    R, KH = q.shape
    K = KH * 2
    zero_blk = (s8 & 0x7F) == 0
    if bool(zero_blk.any()):
        q = q.view(R, K // 16, 8).masked_fill(zero_blk[:, :, None], 0).view(R, KH)
        s8 = s8.masked_fill(zero_blk, 0)
    b = q.view(R, KH // 4, 4).to(torch.int32)
    word = torch.zeros((R, KH // 4), dtype=torch.int32, device=q.device)
    for w in range(8):
        code = (b[:, :, w // 2] >> (4 * (w % 2))) & 0xF
        i1, h, i0 = w // 4, (w // 2) % 2, w % 2
        sh = _PAIR_SHIFT[2 * h + i1] + 8 * i0
        word |= (code & 3) << sh
        word |= (code >> 2) << (sh + 4)
    codes = word.view(torch.uint8).view(R // PT, PT, K // FK, FK // 2).permute(0, 2, 1, 3).contiguous()
    scales = s8.view(R // PT, PT, K // FK, FK // 16).permute(0, 2, 1, 3).contiguous()
    return codes, scales


def _scales_fast_ok(*sfs) -> bool:
    """Every scale byte is +-0 (canonicalized to +0 by _pack_tiles) or a positive normal E4M3."""
    for sf in sfs:
        s8 = sf.contiguous().view(torch.uint8)
        e = (s8 >> 3) & 0xF
        nonzero = (s8 & 0x7F) != 0
        bad = ((s8 & 0x80) != 0) & nonzero          # negative scale
        bad |= (e == 0) & nonzero                    # subnormal scale
        bad |= (s8 & 0x7F) == 0x7F                   # NaN
        if bool(bad.any()):
            return False
    return True


def _make_bank(weights, start: int, count: int):
    w13, sf13 = weights["w13"], weights["w13_sf"]
    w2, sf2 = weights["w2"], weights["w2_sf"]
    two_i, h_half = w13.shape[1], w13.shape[2]
    H, I = 2 * h_half, two_i // 2
    assert H % FK == 0 and I % FK == 0 and I % 64 == 0 and H % 128 == 0, (H, I)
    dev = w13.device
    sl = slice(start, start + count)
    fast = _scales_fast_ok(sf13[sl], sf2[sl])
    # gate/up interleave per 8 rows: tile row 16a + 8g + r <- gate (g=0) / up (g=1) channel 8a + r
    ar = torch.arange(I, device=dev).view(I // 8, 8)
    perm = torch.stack((ar, ar + I), dim=1).reshape(two_i)
    w13p = torch.empty((count, two_i // PT, H // FK, PT, FK // 2), dtype=torch.uint8, device=dev)
    s13p = torch.empty((count, two_i // PT, H // FK, PT, FK // 16), dtype=torch.uint8, device=dev)
    w2p = torch.empty((count, H // PT, I // FK, PT, FK // 2), dtype=torch.uint8, device=dev)
    s2p = torch.empty((count, H // PT, I // FK, PT, FK // 16), dtype=torch.uint8, device=dev)
    for i, ex in enumerate(range(start, start + count)):
        c, s = _pack_tiles(w13[ex][perm], sf13[ex].view(torch.uint8)[perm])
        w13p[i].copy_(c)
        s13p[i].copy_(s)
        c, s = _pack_tiles(w2[ex], sf2[ex].view(torch.uint8))
        w2p[i].copy_(c)
        s2p[i].copy_(s)
    props = torch.cuda.get_device_properties(dev) if dev.type == "cuda" else None
    try:
        cap = torch.cuda.get_device_capability(dev if dev.type == "cuda" else None)
    except Exception:  # noqa: BLE001  (CPU-only tooling)
        cap = (9, 0)
    hopper_ = tuple(cap)[0] == 9
    return {
        "w13": w13p, "s13": s13p, "w2": w2p, "s2": s2p,
        # 2^16 undoes the 2^-16 carried by the decoded values
        "gs13": (weights["w13_gs"][sl].float() * 65536.0).contiguous(),
        "gs2": (weights["w2_gs"][sl].float() * 65536.0).contiguous(),
        "w1": (1.0 + weights["post_norm_w"].float()).contiguous(),
        # LUT word, 2^16, 2^30, 16 (register constants of the decode)
        "lut": torch.tensor([LUT_A - (1 << 32), 1 << 16, 1 << 30, 16], dtype=torch.int32, device=dev),
        "H": H, "I": I, "count": count, "start": start, "scale_fast": fast,
        "use_v3": hopper_ and not FORCE_MMA_V2,
        "pdl": hopper_,
        "num_sms": props.multi_processor_count if props is not None else 132,
        "smem_sm": (props.shared_memory_per_multiprocessor if props is not None else 233472),
        "smem_blk": (props.shared_memory_per_block_optin if props is not None else 232448),
        "regs_sm": (getattr(props, "regs_per_multiprocessor", 65536) if props is not None else 65536),
        "occ": {},
    }


def prepare(weights):
    n_exp = weights["w13"].shape[0]
    count = min(32, n_exp)  # ep8: this GPU's 32 experts
    bank = _make_bank(weights, 0, count)
    print(f"[triton_fused_a4] prepared experts [0,{count}) H={bank['H']} I={bank['I']} "
          f"scale_fast={bank['scale_fast']} wgmma={bank['use_v3']} pdl={bank['pdl']} sms={bank['num_sms']}")
    state = {"banks": {(0, count): bank}, "weights": weights}
    if BENCH and torch.cuda.is_available() and weights["w13"].device.type == "cuda":
        try:
            _bench(state, bank)
        except Exception as exc:  # noqa: BLE001  (the bench must never break the run)
            print(f"BENCHERR|{type(exc).__name__}: {str(exc)[:300]}")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return state


# ----------------------------------------------------------------------------------------------
# kernel_fn
# ----------------------------------------------------------------------------------------------

def _resolve(M: int, over=None):
    """DEFAULTS, then the first PROD row whose bound is >= M, then the bench override (a dict, or a
    function of M; its key _TABLE replaces PROD)."""
    cfg = dict(DEFAULTS)
    o = (over(M) if callable(over) else over) if over else {}
    for bound, row in o.get("_TABLE", PROD):
        if M <= bound:
            cfg.update(row)
            break
    cfg.update({k: v for k, v in o.items() if k != "_TABLE"})
    return cfg


def _smem_bytes(BN, STAGES, NW):
    tr = 16 * NW
    return STAGES * (tr * 128 + tr * 16 + FK * BN * 2)


def _stages_fit(bank, BN, st, NW):
    while st > 2 and _smem_bytes(BN, st, NW) + 2048 > bank["smem_blk"]:
        st -= 1  # smaller-smem GPUs (local sm_89 tests)
    return st


def _grid(bank, BN, STAGES, NW, cps, max_items, key):
    smem = _smem_bytes(BN, STAGES, NW) + 2048
    per_sm = max(1, min(cps, bank["smem_sm"] // smem))
    regs = bank["occ"].get(key)
    if regs:
        rr = (regs + 7) // 8 * 8
        per_sm = max(1, min(per_sm, bank["regs_sm"] // (rr * 32 * NW), 64 // NW))
    return max(1, min(max_items, bank["num_sms"] * per_sm))


def _forward(data, bank, cfg, parts=None, bufs=None):
    """The whole pipeline with config `cfg`. parts / bufs (bench only): launch only these kernels, on
    these preallocated buffers."""
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    if not x.is_contiguous():
        x = x.contiguous()
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.float().contiguous()
    M, H = x.shape
    topk = ids.shape[1]
    E = bank["count"]
    I = bank["I"]
    P = M * topk
    dev = x.device
    BN = cfg["BN"]
    NW1, NW2 = cfg["NW1"], cfg["NW2"]
    ST1 = _stages_fit(bank, BN, cfg["ST1"], NW1)
    ST2 = _stages_fit(bank, BN, cfg["ST2"], NW2)
    MAXC = triton.cdiv(P, BN) + E
    pdl = bank["pdl"] and bool(cfg["PDL"])
    local_start = data["config"]["local_start"]

    rt1, rt2 = 2 * I // (16 * NW1), H // (16 * NW2)
    if bufs is None:
        bufs = _alloc(M, H, I, P, MAXC, BN, rt2, dev)
    pos, ctok, chunk, meta = bufs["pos"], bufs["ctok"], bufs["chunk"], bufs["meta"]
    xp, inter, ybuf, ss, out = bufs["xp"], bufs["inter"], bufs["y"], bufs["ss"], bufs["out"]

    RB = min(cfg["RB"], triton.next_power_of_2(max(P, 16)))
    nrc = triton.cdiv(P, RB)
    rows = max(1, triton.cdiv(M, ROUTE_ROW_CTAS))
    nb = min(1024, triton.next_power_of_2(max(P, 16)))
    eb = triton.next_power_of_2(E + 1)
    # STREAM1 / STREAM2 (bench overrides) pick the work split per GEMM; STREAM sets both
    st1 = bool(cfg["STREAM"] if cfg.get("STREAM1") is None else cfg["STREAM1"])
    st2 = bool(cfg["STREAM"] if cfg.get("STREAM2") is None else cfg["STREAM2"])
    SK1 = 1 if st1 else cfg["SK1"]
    SK2 = 1 if st2 else cfg["SK2"]
    while SK1 > 1 and (H // FK) % SK1:
        SK1 //= 2
    while SK2 > 1 and (I // FK) % SK2:
        SK2 //= 2
    use_v3 = bank["use_v3"] and not cfg["MMAV2"]
    common = dict(BN=BN, USE_V3=use_v3, SCALE_FAST=bank["scale_fast"], PDL=pdl, DEC=cfg["DEC"],
                  EARLY=cfg["EARLY"], DIAG=cfg["DIAG"], FENCE=bool(cfg["FENCE"]), MINST=int(cfg["MINST"]))
    if pdl:
        common["launch_pdl"] = True
    ping1 = bool(cfg["PING"]) and ST1 % 2 == 0
    ping2 = bool(cfg["PING"]) and ST2 % 2 == 0
    k1 = ("g1", BN, ST1, NW1, cfg["SUB1"], cfg["DEC"], cfg["EARLY"], cfg["DIAG"], pdl, ping1, SK1, use_v3, cfg["FENCE"],
          st1, cfg["MINST"])
    k2 = ("g2", BN, ST2, NW2, cfg["SUB2"], cfg["DEC"], cfg["EARLY"], cfg["DIAG"], pdl, cfg["G2PF"], ping2, SK2, use_v3,
          cfg["FENCE"], st2, cfg["MINST"])
    kw1 = dict(RT=rt1, KS=H // FK, STAGES=ST1, GEMM1=True, PREFETCH_W=False, SUB=bool(cfg["SUB1"]), NW=NW1,
               PING=ping1, SK=SK1, STREAM=st1, num_warps=NW1, **common)
    kw2 = dict(RT=rt2, KS=I // FK, STAGES=ST2, GEMM1=False, PREFETCH_W=bool(cfg["G2PF"]), SUB=bool(cfg["SUB2"]),
               NW=NW2, PING=ping2, SK=SK2, STREAM=st2, num_warps=NW2, **common)
    # registers (hence CTAs per SM) come from the compiled kernel; part/cnt are placeholders here
    if k1 not in bank["occ"]:
        bank["occ"][k1] = _regs_of(_moe_gemm.warmup(bank["w13"], bank["s13"], bank["gs13"], xp, inter, ss, bank["w1"],
                                                     ctok, chunk, meta, bank["lut"], ss, pos, MAXC, grid=(1,), **kw1))
    if k2 not in bank["occ"]:
        bank["occ"][k2] = _regs_of(_moe_gemm.warmup(bank["w2"], bank["s2"], bank["gs2"], inter, ybuf, ss, bank["w1"],
                                                     ctok, chunk, meta, bank["lut"], ss, pos, MAXC, grid=(1,), **kw2))
    ks1, ks2 = H // FK, I // FK
    # STREAM: a CTA per slot (up to the steps there can be); round robin: up to one per item / slice
    g1 = _grid(bank, BN, ST1, NW1, cfg["CPS1"], rt1 * MAXC * (ks1 if st1 else SK1), k1)
    g2 = _grid(bank, BN, ST2, NW2, cfg["CPS2"], rt2 * MAXC * (ks2 if st2 else SK2), k2)
    tb1, tb2 = 16 * NW1 * BN, 16 * NW2 * BN
    # STREAM: 2 FP32 partial slots per CTA and one ticket counter per item; split-K: SK slices per item
    need1 = g1 * 2 * tb1 if st1 else (rt1 * MAXC * SK1 * tb1 if SK1 > 1 else 0)
    need2 = g2 * 2 * tb2 if st2 else (rt2 * MAXC * SK2 * tb2 if SK2 > 1 else 0)
    ncnt1 = rt1 * MAXC if (st1 or SK1 > 1) else 0
    ncnt2 = rt2 * MAXC if (st2 or SK2 > 1) else 0
    ncnt = ncnt1 + ncnt2
    cnt = bufs.get("cnt")
    if ncnt and (cnt is None or cnt.numel() < ncnt):
        cnt = bufs["cnt"] = torch.empty((ncnt,), dtype=torch.int32, device=dev)
    part1 = part2 = ss
    cnt1 = cnt2 = pos
    if need1:
        part1 = bufs.get("part1")
        if part1 is None or part1.numel() < need1:
            part1 = bufs["part1"] = torch.empty((need1,), dtype=torch.float32, device=dev)
        cnt1 = cnt
    if need2:
        part2 = bufs.get("part2")
        if part2 is None or part2.numel() < need2:
            part2 = bufs["part2"] = torch.empty((need2,), dtype=torch.float32, device=dev)
        cnt2 = cnt[ncnt1:]
    if parts is None or "route" in parts:
        rargs = (ids, pos, ctok, chunk, meta, x, xp, cnt if ncnt else pos, P, M, local_start, MAXC, nrc, ncnt)
        if cfg["ROUTE"] == 2:
            _route_kernel2[(nrc + triton.cdiv(M, rows),)](
                *rargs, E=E, EB=eb, RB=RB, NB=nb, BN=BN, JB=min(32, triton.next_power_of_2(triton.cdiv(P, BN))),
                H=H, ROWS=rows, TOPK=topk, PDL=pdl, ONE=nrc == 1, num_warps=4)
        else:
            _route_kernel[(nrc + triton.cdiv(M, rows),)](
                *rargs, E=E, EB=eb, RB=RB, NB=nb, BN=BN, BLOCK_C=64, H=H, ROWS=rows, TOPK=topk, PDL=pdl,
                num_warps=4)
    a1 = (bank["w13"], bank["s13"], bank["gs13"], xp, inter, ss, bank["w1"], ctok, chunk, meta, bank["lut"], part1,
          cnt1, MAXC)
    a2 = (bank["w2"], bank["s2"], bank["gs2"], inter, ybuf, ss, bank["w1"], ctok, chunk, meta, bank["lut"], part2,
          cnt2, MAXC)
    if parts is None or "g1" in parts:
        _moe_gemm[(g1,)](*a1, **kw1)
    if parts is None or "g2" in parts:
        _moe_gemm[(g2,)](*a2, **kw2)
    hc = min(cfg["HC"], H)
    if parts is None or "fin" in parts:
        fin = dict(launch_pdl=True) if pdl else {}
        _finalize_kernel[(M, H // hc)](ybuf, ss, pos, tw, bank["w1"], out, POST_NORM_EPS, H=H, HC=hc, NT=rt2,
                                       NTP=triton.next_power_of_2(rt2), TOPK=topk,
                                       TKP=triton.next_power_of_2(topk), PDL=pdl, num_warps=4, **fin)
    return out


def _alloc(M, H, I, P, MAXC, BN, rt2, dev):
    return {
        "pos": torch.empty((P,), dtype=torch.int32, device=dev),
        "ctok": torch.empty((MAXC * BN,), dtype=torch.int32, device=dev),
        "chunk": torch.empty((3 * MAXC,), dtype=torch.int32, device=dev),
        "meta": torch.empty((1,), dtype=torch.int32, device=dev),
        "xp": torch.empty((M, H), dtype=torch.bfloat16, device=dev),
        "inter": torch.empty((P, I), dtype=torch.bfloat16, device=dev),
        "y": torch.empty((P, H), dtype=torch.bfloat16, device=dev),
        "ss": torch.empty((P, rt2), dtype=torch.float32, device=dev),
        "out": torch.empty((M, H), dtype=torch.bfloat16, device=dev),
    }


def _regs_of(k):
    try:
        if hasattr(k, "_init_handles"):
            k._init_handles()
        return int(getattr(k, "n_regs", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0


def kernel_fn(data, state):
    cfg = data["config"]
    key = (cfg["local_start"], cfg["local_count"])
    bank = state["banks"].get(key)
    if bank is None:  # only reached for a sharding prepare() did not see (not graph-safe)
        bank = _make_bank(state["weights"], *key)
        state["banks"][key] = bank
    M = data["hidden_states"].shape[0]
    return _forward(data, bank, _resolve(M))


# ----------------------------------------------------------------------------------------------
# In-prepare benchmark (BENCH = True): config variants on synthetic inputs, CUDA graphs, cold L2
# ----------------------------------------------------------------------------------------------

def _synth_input(bs, seed, H, device, dist="normal"):
    """The routing of the judge's generate_input re-implemented (no reference import): uniform scores
    plus a heavy-tailed per-expert popularity (normal) or a few hot experts (skewed), top-8 of 256,
    weights renormalized, expert ids rotated so experts 0-31 are the busiest GPU's."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    x = torch.randn((bs, H), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((256,), generator=gen, device=device)
        u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:
        heat = torch.rand((256,), generator=gen, device=device).pow(6) * 4
        scores = scores + heat
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous(),
            "config": {"bs": bs, "d_hidden": H, "d_expert": H, "n_experts": 256, "local_start": 0,
                       "local_count": 32, "top_k": 8, "sharding": "ep8"}}


# a3's production table (check of a3 in flight; the bench of check 385fa177 picked it): the baseline
# that the bench compares every a4 change against
A3_TABLE = (
    (4, dict(_SMALL, SK2=2, ROUTE=1)),
    (12, dict(_SMALL, MMAV2=1, BN=8, CPS1=4, CPS2=4, ROUTE=1)),
    (24, dict(_SMALL, MMAV2=1, BN=8, CPS1=4, CPS2=4, ROUTE=1)),
    (64, dict(_SMALL, MMAV2=1, BN=8, CPS1=4, CPS2=4, ROUTE=1)),
    (192, dict(_LARGE, BN=16, CPS1=3, CPS2=3, ROUTE=1)),
    (1 << 30, dict(_LARGE, ROUTE=1)),
)
# mean distinct local experts of generate_input (40 CPU seeds, dev/route_stats.py): the bench picks
# routings near these so its times compare with the judge's (a2's bs8 bench had 6 experts, the judge
# averages 8.6, and its bs8 time was 19% above the bench)
BENCH_EXPERTS = {1: 2.5, 8: 8.6, 16: 11.8, 32: 16.2, 128: 22.0, 256: 24.3}


def _bench_variants():
    """(name, override): a dict or a function M -> dict applied on top of PROD (key _TABLE: another
    table). Shape-specific variants return {} (= prod) outside their buckets."""
    def at(lo, hi, o):
        return lambda m: dict(o) if lo <= m <= hi else {}

    v2bn8 = {"MMAV2": 1, "BN": 8, "CPS1": 4, "CPS2": 4}
    return [
        ("prod", {}),
        ("a3", {"_TABLE": A3_TABLE}),                                   # a3 exactly (round robin, old route)
        ("rr", {"STREAM": 0}),                                          # prod without STREAM
        ("rr_sk2", at(1, 4, {"STREAM": 0, "SK2": 2})),                  # a3's bs<=4 split-K with the new route
        ("route1", {"ROUTE": 1}),                                       # prod with the old routing kernel
        ("g1only", {"STREAM2": 0}),                                     # STREAM in GEMM1 only
        ("g2only", {"STREAM1": 0}),                                     # STREAM in GEMM2 only
        ("mst8", {"MINST": 8}),                                         # >= 8 k-steps per CTA
        ("mst16", {"MINST": 16}),                                       # >= 16 k-steps per CTA
        ("sub", {"SUB1": 1, "SUB2": 1}),                                # async-wgmma sub-steps
        ("g2deep", at(1, 12, {"ST2": 6, "CPS2": 2})),                   # GEMM2 6 stages at bs <= 12
        ("s_bn8", at(1, 64, {"BN": 8, "CPS1": 4, "CPS2": 4, "MMAV2": 0})),   # wgmma BN 8, 4 CTAs/SM
        ("s_v2bn8", at(1, 4, v2bn8)),                                   # mma.sync BN 8 at bs <= 4
        ("s_wg16", at(5, 64, {"MMAV2": 0, "BN": 16, "CPS1": 3, "CPS2": 3})),  # wgmma BN 16 at 5..64
        ("s_v2bn16", at(5, 64, {"BN": 16, "CPS1": 3, "CPS2": 3})),       # mma.sync BN 16 at 5..64
        ("v2nw8", at(5, 64, {"NW1": 8, "NW2": 8, "CPS1": 2, "CPS2": 2})),     # mma.sync BN 8, 128-row tiles
        ("v2c3", at(5, 64, {"CPS1": 3, "CPS2": 3})),                    # mma.sync BN 8, 3 CTAs/SM
        ("g1c3", at(5, 64, {"CPS1": 3})),                               # room for a GEMM2 CTA beside GEMM1
        ("s_bn32", at(65, 192, {"BN": 32, "CPS1": 2, "CPS2": 2})),      # BN 32 at 65..192
        ("s_bn8l", at(65, 192, {"BN": 8, "CPS1": 4, "CPS2": 4})),       # wgmma BN 8 at 65..192
        ("s_bn16", at(193, 1 << 30, {"BN": 16, "CPS1": 3, "CPS2": 3})),  # BN 16 above 192
        ("nw8l", at(65, 1 << 30, {"NW1": 8, "NW2": 8, "SUB1": 1, "SUB2": 1, "ST1": 3, "ST2": 3,
                                  "CPS1": 2, "CPS2": 2})),              # 128-row tiles above 64
        ("nw8g1", at(65, 1 << 30, {"NW1": 8, "SUB1": 1, "ST1": 3, "CPS1": 2})),   # GEMM1 only
        ("dec1", {"DEC": 1}),
        ("d_nodec", {"DIAG": 1}),
        ("d_stream", {"DIAG": 3}),
    ]


def _bench_seeds(bs, H, dev, want=3, tries=24):
    """Seeds whose routing has a distinct local expert count closest to BENCH_EXPERTS[bs]."""
    target = BENCH_EXPERTS.get(bs)
    base = 7001 + 31 * bs
    if target is None:
        return [base + i for i in range(want)]
    cand = []
    for i in range(tries):
        d = _synth_input(bs, base + i, H, dev)
        ids = d["topk_ids"]
        cand.append((abs(int(torch.unique(ids[ids < 32]).numel()) - target), i, base + i))
    cand.sort()
    return [c[2] for c in cand[:want]]


def _bench(state, bank):
    """Times every variant of _bench_variants() on the 6 scored shapes x 3 routings (picked near the
    judge's mean expert count): each (variant, input) is one CUDA graph of the whole pipeline; rounds
    replay every graph once after a 256 MB read (cold L2), in a rotated / reversed order, behind a
    ~1 ms spin so the CPU stays ahead. The median per graph minus an empty graph's median is
    reported, averaged over the routings, with the max relative L2 difference against prod on the
    same input (d_* are timing diagnostics with wrong outputs). KERN lines: the kernels of prod, a3
    and rr (prod without STREAM) each alone in a graph on shared buffers, first routing only; TB/s
    counts the distinct local experts' NVFP4 bytes. Each shape's lines are printed when it is done,
    so a late failure keeps the earlier results."""
    t_start = time.time()
    dev = bank["w13"].device
    H, I = bank["H"], bank["I"]
    torch.cuda.synchronize()
    flush = torch.zeros(256 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    sink = torch.empty((1,), dtype=torch.float32, device=dev)
    shapes = (1, 16, 32, 8, 128, 256)
    reps = 25
    gate_cycles = 2_000_000
    variants = _bench_variants()
    per_bytes = {"g1": 2 * I * H * (0.5 + 1 / 16), "g2": H * I * (0.5 + 1 / 16)}

    def capture(fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            o = fn()
        return gr, o

    def time_graphs(graphs, nrep):
        ev = {k: [] for k in graphs}
        keys = list(graphs)
        for r in range(nrep):
            j = (r // 2) % len(keys)
            order = keys[j:] + keys[:j]
            if r % 2:
                order = order[::-1]
            torch.cuda._sleep(gate_cycles)
            pend = []
            for k in order:
                torch.sum(flush, 0, True, out=sink)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                graphs[k].replay()
                b.record()
                pend.append((k, a, b))
            torch.cuda.synchronize()
            for k, a, b in pend:
                ev[k].append(a.elapsed_time(b) * 1000.0)
        return {k: sorted(v)[len(v) // 2] for k, v in ev.items()}

    eg, _ = capture(lambda: torch.cuda._sleep(0))
    ov = time_graphs({"e": eg}, 21)["e"]
    del eg
    print(f"BENCHENV|sms={bank['num_sms']}|scale_fast={bank['scale_fast']}|wgmma={bank['use_v3']}"
          f"|pdl={bank['pdl']}|ov_us={ov:.2f}|reps={reps}x3|flush=256MB", flush=True)
    print("BENCH|variant|bs|us(mean of 3 routings)|per routing|maxrel", flush=True)
    errs, skipped = {}, []
    for bs in shapes:
        if time.time() - t_start > BENCH_BUDGET_S:
            skipped.append(str(bs))
            continue
        seeds = _bench_seeds(bs, H, dev)
        res, nds, kern = {}, [], []
        for si, seed in enumerate(seeds):
            data = _synth_input(bs, seed, H, dev)
            ids = data["topk_ids"]
            nd = int(torch.unique(ids[ids < 32]).numel())
            nds.append(nd)
            graphs, outs = {}, {}
            for name, over in variants:
                if time.time() - t_start > BENCH_BUDGET_S:
                    skipped.append(f"{bs}:{name}")
                    continue
                cfg = _resolve(bs, over)
                try:
                    gr, o = capture(lambda cfg=cfg: _forward(data, bank, cfg))
                    graphs[name], outs[name] = gr, o
                except Exception as exc:  # noqa: BLE001
                    errs.setdefault(name, f"bs{bs}: {type(exc).__name__}: {str(exc)[:160]}")
                    torch.cuda.synchronize()
            for gr in graphs.values():
                gr.replay()
            torch.cuda.synchronize()
            med = time_graphs(graphs, reps)
            ref = outs["prod"].float() if "prod" in outs else None
            for name in graphs:
                rel = float("nan")
                if ref is not None:
                    rel = float((outs[name].float() - ref).norm() / ref.norm().clamp(min=1e-12))
                res.setdefault(name, []).append((med[name] - ov, rel))
            del graphs, outs
            for kname, kover in (("prod", {}), ("a3", {"_TABLE": A3_TABLE}), ("rr", {"STREAM": 0})):
                if si != 0 or time.time() - t_start > BENCH_BUDGET_S:
                    break
                cfg = _resolve(bs, kover)
                P = 8 * bs
                rt2 = H // (16 * cfg["NW2"])
                bufs = _alloc(bs, H, I, P, triton.cdiv(P, cfg["BN"]) + bank["count"], cfg["BN"], rt2, dev)
                kg = {}
                for part in ("route", "g1", "g2", "fin"):
                    kg[part], _ = capture(lambda part=part: _forward(data, bank, cfg, parts={part}, bufs=bufs))
                kg["all"], _ = capture(lambda: _forward(data, bank, cfg, bufs=bufs))
                km = time_graphs(kg, reps)
                t1, t2 = km["g1"] - ov, km["g2"] - ov
                kern.append(f"KERN|{kname}|bs{bs}|experts {nd}|route {km['route'] - ov:.1f}"
                            f"|g1 {t1:.1f} ({nd * per_bytes['g1'] / max(t1, 0.1) / 1e6:.2f}TB/s)"
                            f"|g2 {t2:.1f} ({nd * per_bytes['g2'] / max(t2, 0.1) / 1e6:.2f}TB/s)"
                            f"|fin {km['fin'] - ov:.1f}|all {km['all'] - ov:.1f}")
                del kg, bufs
            torch.cuda.synchronize()
        lines = [f"BENCHROUTE|bs{bs}|experts {','.join(map(str, nds))}|judge mean {BENCH_EXPERTS.get(bs)}"]
        for name, _ in variants:
            v = res.get(name)
            if not v:
                continue
            rels = [r for _, r in v]
            mx = max(rels) if all(math.isfinite(r) for r in rels) else float("nan")
            lines.append(f"BENCH|{name}|bs{bs}|{sum(t for t, _ in v) / len(v):.1f}|"
                         + ",".join(f"{t:.1f}" for t, _ in v) + f"|{mx:.1e}")
        lines.extend(kern)
        print("\n".join(lines), flush=True)
    for name, msg in errs.items():
        print(f"BENCHERR|{name}|{msg}", flush=True)
    if skipped:
        print("BENCHSKIP|" + ",".join(skipped[:40]), flush=True)
    print(f"BENCHTIME|{time.time() - t_start:.1f}s", flush=True)
    del flush, sink
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
