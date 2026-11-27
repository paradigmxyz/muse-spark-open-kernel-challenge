# okc: problem=muse_attention_decode
"""Gated GQA decode over a paged FP8 cache: one Triton launch, or on large-batch full decode layers
a CUDA partial-attention kernel (decode: per-warp cp.async streams; verify: wgmma) plus one
Triton new-token / merge kernel.

Grid (slots, request x KV-head group). Each program normalizes (and on sliding layers
rotates) its group's queries, rounds them to FP8 E4M3 as FA3 does, and runs an
online-softmax pass over one slice of the cached keys. The block's new keys and values are
built in registers (norm, RoPE, FP8), stored into the cache and attended by one program, so
no program reads a cache row that is being written. Programs publish their partial softmax
state; the last to finish for a group (atomic counter, reset by that program) merges them
and applies the value scale, the per-head RMSNorm and the sigmoid gate. A group handled by
one program skips the partials entirely.

v29 (= v21_pdl + FP8 P@V on the large-batch verify-full kernel, `attn_ver8_kernel`): as SGLang's FA3
FP8 path does (hopper/softmax.h `Max_offset = 8` for FP8, P converted to the E4M3 Element before PV,
V transposed in-kernel to K-major E4M3), P = 2^(s * scale - (max - 8)) is rounded to E4M3
(cvt.rn.satfinite) and multiplied with the FP8 V tile by an E4M3 x E4M3 -> FP32 wgmma; the row sums
come from the unrounded FP32 P and the published max is max - 8, so the partials keep v21's
(m, l, o) convention and the merge is unchanged. Every other shape routes exactly as v21.

v31b (= v30 + new kernels for batch >= BIG_B = 9; every smaller batch routes exactly as v30). Inside v30's own
structure (all threads issue the cp.async ring, one __syncthreads per tile; no producer warp, after v31's
warp-specialized kernel lost on the judge):
- verify full: attn_ver9_kernel = attn_ver8_kernel with FA3's intra-warpgroup pipelining (QK(j) and PV(j - 1)
  issued together, softmax(j) while PV(j - 1) runs, PV waited only before the rescale; 2 CTAs / SM, 128
  registers), or with two S accumulators (V9_S2: QK(j + 1) and PV(j - 1) both run under softmax(j); 1 CTA / SM),
  row sums from the PV MMA (n72), optional length-balanced slices with a fused group tail.
- decode full: attn_dec3_kernel = attn_dec_kernel with 16- or 32-token warp tiles (a 6-stage ring of 16-token
  tiles keeps 25% more bytes in flight at the same shared memory) and length-balanced slices: each (request,
  KV-head pair) gets CTAs in proportion to its length, so the longest request no longer sets the tail.
The state contract is v30's: the only buffers are _COUNTERS (shared arrival counters; the CUDA tails use
[32768, 32768 + groups), bench stamps [49152, 50432)) and _FREQ, both bound per call by the layer glue.

v34_mix = v31c_ver9 (this file's v31b kernels with PICK_VER = 301: attn_ver9 'lsum' for verify full from batch 9;
PICK_DEC = None: v30's decode kernels there) + v33_b1's one-launch CUDA path (b1_dec_kernel / b1_ver_kernel, the
_B1_* blocks below, copied verbatim): T <= 8 shapes and sliding layers up to batch 64 wherever bench_v32 measured a
win (_b1_pick), v30's routes everywhere else. One extension module (okc_attn_v34). The T <= 8 path's counters are
[40960, 40960 + 2 pairs) and its sticky error word 65534 of the same _COUNTERS buffer: disjoint from v31b's.

v34b_mix = v34_mix with attn_ver10_kernel (from v31d_ws.py, code 512 = V10_ROLL: attn_ver9 'lsum' with one tile per
loop iteration) for verify full from batch 9 instead of code 301 (bench_v31d d184e2384cb24192: B16 133.8 / B32 242.1
us vs 301's 138.3 / 251.0, same error). Everything else is v34_mix's. The kernel uses no arrival counters; its only
_COUNTERS reference is v31b's error slot 65535, on a branch that is never taken. Module okc_attn_v34b.

v35_mix = v34b_mix with the T <= 8 path's two levers from bench_v32's stamps (b1_dec_kernel / b1_ver_kernel and
their python side; every other route is v34b's, byte for byte):
- the queries (and slice 0's new keys / values) are the first loads after griddepcontrol.wait; only npre K/V tiles
  go out before the wait, the rest right after the query loads (they had queued 1-4 us behind the K/V tiles);
- a faster merge: fp16 partials normalized (o / l: half the bytes), a two-phase reduction (the row max over every
  slot, then w = l 2^(m - max) and w o as independent terms), 8 threads x 8 dims per row, the gate loaded ahead of
  the waits; mode bit UNROLL selects unrolled merge loops at run time (rolled otherwise), so bench_v35 measures both;
- a cluster merge (mode bit CLUSTER): a pair's ns <= 16 slices form one thread-block cluster; each CTA keeps its
  partial in shared memory and, after one cluster barrier, merges R / ns rows from its peers through distributed
  shared memory: no global partials, no ticket, no waiting mergers, no counters.
Same state contract (_COUNTERS: the T <= 8 tickets [40960, 40960 + 2 pairs) and error word 65534, the cluster merge
uses neither; _FREQ). Module okc_attn_v35.

v35b_mix = v35_mix with bench_v35's per-class picks (check 7666a04e698b4c1a) in _b1_pick: v35's global merge with
the queries ahead of most of the K/V (and, at batch 1, the unrolled merge) for decode full B1 / B2, verify sliding
B1-B32 and verify full B1; v35's cluster merge for decode sliding B2-B16; v35's global merge for decode sliding
B17-64; v34b_mix's own T <= 8 kernels and plan (namespace okc34, attn_b1_34) for decode full B3-B8; v30 for decode
sliding B1. Module okc_attn_v35b.

v43_sl = v35b_mix.py + the v38 sliding-window path for the layer (tools/build_attn_sl.py; the CUDA in _SL_CUDA / _SL_HOST,
the python between the '# --- v38' marker and plan()). Sliding layers at batch 1 .. SL_MAX_B (decode and verify):
sl_dec_kernel (CTA = slice x KV-head pair x request, NW warps with tpw resident 32-token tiles each; QK^T and P V by
f16 m16n8k16 with the k dimension split between the pair's heads) and sl_ver_kernel (CTA = slice x KV head x request,
one or two warpgroups of b1_ver's wgmma tile over resident 64-token tiles). Before griddepcontrol.wait: seq_lens, the
page-table entries, every K / V row of the slice into shared memory, and (mode bit SLM_WARM) a rehearsal of the whole
post-wait path on a dummy query row with its stores off, so its code is fetched while the qkv projection runs. After
the wait: q / new k, v loads, norm + RoPE + E4M3, the new tokens' cache store (slice 0), QK^T / softmax / P V from
shared memory, each warp's / warpgroup's partial into shared memory, one cluster barrier, a DSMEM merge with the new
tokens, RMSNorm x sigmoid(gate), bf16 out. No global partials, counters or atomics. Batch-1 full layers: b1's kernels
at deeper rings (b1_dec<4, 5 / 6>, b1_ver<8 / 6>) through attn_slb1, so all (decode) / most (verify) of a slice is
requested before the wait. Per-shape picks in _sl_pick (unmeasured defaults; the labs decide); every other shape routes
as v35b_mix.py. Module okc_attn_v43.
v40 pieces: SLM_MBAR (the partials pushed by st.async onto the merging CTA's mbarrier; no cluster barrier or
MEMBAR.GPU between the partials and the merge) and the layer's pre-kernels (_attn_pre_fork, called by the layer ahead
of the qkv projection: sl_l2pf_kernel's L2 prefetch of the window / shared-memory carveout anchor, optionally a
warm-only launch of the route's kernel) on the side stream; picks in _SL_PICKS / _SL_PRE_PICKS.
v43 pieces: register-resident K / V kinds (42 / 43 / 44 sl_rdec_kernel<4, 1> / <4, 2> / <2, 2>, 52 sl_rver_kernel<4>):
each CTA's share goes from global memory straight into the MMA fragment registers before griddepcontrol.wait, with
5.8-11 KB of shared memory (queries, new tokens, the mbarrier merge inbox), so the CTAs can be resident beside the qkv
projection's under the default carveout. Picked per class by _SL_PICKS (kind 42 .. 52).
v44_v20 = v43_sl.py + attn_ver20_kernel (bench_v50's code 2014, check 77a363227cd64979: verify full kernel + merge
-13.4% at B16, -14.0% at B32, every CHECK line at 512's error): 128-token loop iterations, f16 QK accumulators (wgmma
m64n64k32.f16.e4m3.e4m3), the softmax in packed halves with the f16-exact reference u = f16(m - 8) published as the
partial's max (the merge, _newtok_merge, is unchanged), FA3 order with two Vt buffers, 4 stages, 2 CTAs / SM. Route:
verify full from batch BIG_B where 512 ran, for page 1, kv_scale 1 and two KV heads (the validated configuration;
_v20_route); every other configuration keeps 512. And the PDL rule: no CUDA kernel takes qkv as const __restrict__
any more, so no non-coherent load reads the projection's output (attn_dec / attn_ver10 / attn_part / attn_ver /
attn_ver8 / attn_dec3 / attn_ver9 did). Module okc_attn_v44.
v45_b1v = v44_v20.py + b1_ver20_kernel (bench_v52): the q_len 8 b1 / slb1 kernels (b1_ver at kinds 10 / 30) with
attn_ver20's loop (128-token iterations, f16 QK accumulators, the packed-half softmax, row sums from the PV MMA; PIPE =
FA3 order with two Vt buffers, SEQ = the rotated loop), the rest of b1_ver (slices, prologue, partials, merges) as it
was. Routed per class by _V20_B1_PICKS (host-only mode bits B1M_V20 / B1M_V20PIPE); other classes route as v44_v20.
Module okc_attn_v45.
v46_pn = v45_b1v.py + bench_v53's two-phase new-token merge in sl_merge (mode bit SLM_X_PNEW = 256, set by
_pnew_apply on the sliding attn_sl routes of _SL_PNEW_CLASSES = {(1, 8, True)}). Module okc_attn_v46.
v47_sl = v46_pn.py + bench_v57's sliding post-wait levers (.t3/scratch/attn-frontier-tools/f57_src.py): RT (mode bit
16384: the RoPE cos / sin computed before the PDL wait, registers at q_len 1, a shared table at q_len 8; bit-identical
outputs) and PRE (mode bit 32768, attn_sl kinds 40 / 42: one merge level fewer), set by _x_apply on the classes of
_SL_X_PICKS. Module okc_attn_v47.
v48_b1 = v47_sl.py + bench_v58's batch-1 full decode pick (_B1F_PICKS, applied by _b1f_apply where v47 took the slb1
route: attn_b1 b1_dec<4, 3> at chunk 640, npre 2). Module okc_attn_v48.
v49_board = v48_b1.py + standalone-measured picks (.t3/scratch/attnqw-tools/make_v49board.py): the lean-post sl_ver
for v1s (lp_ver_kernel<P1, 24>, the layer's v93+ production kernel; attn_sl selects it for kind 50, q_len 8, 16 slices,
the MBAR merge, no rehearsal), d32s b1 nm 1 (_B1N_PICKS / _v49_apply), d1f npre 1 (_B1F_PICKS). Module okc_attn_v49.
v50_board = v49_board.py + (.t3/scratch/attndeep-tools/make_v50board.py) dl_kernel<32, 2, 1, 3> (bench_v60 k7) for
d16f / d32f, d1s on sl kind 42 cl 16 mbar trig rt pre (bench_v59 k42), the d16f merge (16, 8, 4) (bench_v59 m1684);
scored geometry only (_v50_apply). Module okc_attn_v50."""

import math
from typing import TypedDict

import torch
import triton
import triton.language as tl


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


RMS_EPS = 1e-5
LOG2E = 1.4426950408889634
_INTERP = False  # set by the local CPU test harness only
_FORCE_MODULE = False  # local stub tests only: call the (stubbed) CUDA module under the interpreter


def _pdl_kw():
    """Programmatic dependent launch for Triton kernels on the GPU (not under the CPU interpreter)."""
    return {} if _INTERP else {"launch_pdl": True}


@triton.jit
def _to_e4m3(x, INTERP: tl.constexpr):
    if INTERP:
        # The CPU interpreter's fp32 -> e4m3 cast mis-rounds at binade edges; pre-round to
        # 3 mantissa bits (RNE) so its cast is exact. Never used on the GPU.
        bits = x.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
        x = bits.to(tl.float32, bitcast=True)
    return x.to(tl.float8e4nv)


@triton.jit
def _cos_sin(pos_f, f, INTERP: tl.constexpr):
    """cos and sin of the fp32 angle pos * f (as the reference rounds it), reduced to
    [-pi, pi] in fp64 so the hardware approximations stay accurate."""
    ang = pos_f * f
    if INTERP:
        cs = tl.cos(ang)
        sn = tl.sin(ang)
    else:
        a = ang.to(tl.float64)
        k = (a * 0.15915494309189535 + 0.5).to(tl.int64).to(tl.float64)
        r = (a - k * 6.283185307179586).to(tl.float32)
        cs = tl.inline_asm_elementwise("cos.approx.f32 $0, $1;", "=f,f", [r], dtype=tl.float32,
                                       is_pure=True, pack=1)
        sn = tl.inline_asm_elementwise("sin.approx.f32 $0, $1;", "=f,f", [r], dtype=tl.float32,
                                       is_pure=True, pack=1)
    return cs, sn


@triton.jit
def _fence(x, INTERP: tl.constexpr):
    if INTERP:
        y = x
    else:
        y = tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, $1;", "=r,r", [x],
                                      dtype=tl.int32, is_pure=False, pack=1)
    return y


@triton.jit
def _softmax_step(sc, valid, m_i, l_i, acc, v16):
    sc = tl.where(valid, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    m_sub = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_sub)
    p = tl.exp2(sc - m_sub[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v16)
    return m_new, l_i, acc




@triton.jit
def _rows(pt_row, t, end, PAGE: tl.constexpr):
    tv = t < end
    if PAGE == 1:
        row = tl.load(pt_row + t, mask=tv, other=0)
    else:
        pg = tl.load(pt_row + t // PAGE, mask=tv, other=0)
        row = pg * PAGE + (t % PAGE)
    return row


@triton.jit
def _kv(kc_ptr, vc_ptr, row, tv, col0, c, HKV: tl.constexpr, D: tl.constexpr):
    koff = row.to(tl.int64)[:, None] * (HKV * D) + col0 + c[None, :]
    k = tl.load(kc_ptr + koff, mask=tv[:, None], other=0.0)
    v = tl.load(vc_ptr + koff, mask=tv[:, None], other=0.0)
    return k, v


@triton.jit
def _kv32(kw_ptr, vw_ptr, row, tv, col0, c4, HKV: tl.constexpr, D: tl.constexpr):
    """K/V tiles through an int32 view of the cache: 4 packed E4M3 bytes per register."""
    koff = row.to(tl.int64)[:, None] * (HKV * D // 4) + col0 // 4 + c4[None, :]
    k = tl.load(kw_ptr + koff, mask=tv[:, None], other=0)
    v = tl.load(vw_ptr + koff, mask=tv[:, None], other=0)
    return k, v


@triton.jit
def _unpack_f16(w, BN: tl.constexpr, W: tl.constexpr, INTERP: tl.constexpr):
    """int32 [BN, W/4] of packed E4M3 bytes -> float16 [BN, W] (exact)."""
    if INTERP:
        f0 = (w & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        f1 = ((w >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        f2 = ((w >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        f3 = ((w >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float16)
    else:
        f0, f1, f2, f3 = tl.inline_asm_elementwise(
            "{ .reg .b16 lo, hi; .reg .b32 a, b; mov.b32 {lo, hi}, $4; "
            "cvt.rn.f16x2.e4m3x2 a, lo; cvt.rn.f16x2.e4m3x2 b, hi; "
            "mov.b32 {$0, $1}, a; mov.b32 {$2, $3}, b; }",
            "=h,=h,=h,=h,r", [w], dtype=(tl.float16, tl.float16, tl.float16, tl.float16),
            is_pure=True, pack=1)
    x = tl.join(tl.join(f0, f2), tl.join(f1, f3))
    return tl.reshape(x, [BN, W])


@triton.jit
def _tile32(q16, kw, vw, t, end, row_lo, scale, m_i, l_i, acc, WINDOW: tl.constexpr,
            BN: tl.constexpr, W: tl.constexpr, INTERP: tl.constexpr, SERIAL: tl.constexpr):
    if SERIAL:
        # Make this tile's operand staging depend on the previous tile's accumulator, so an
        # asynchronous wgmma still reading shared memory is waited for first.
        dep = (tl.max(tl.sum(acc, 1), 0) * 0.0).to(tl.int32)
        kw = kw + dep
        vw = vw + dep
    k = _unpack_f16(kw, BN, W, INTERP)
    sc = tl.dot(q16, tl.trans(k)) * scale
    valid = (t < end)[None, :]
    if WINDOW > 0:
        valid = valid & (t[None, :] >= row_lo[:, None])
    return _softmax_step(sc, valid, m_i, l_i, acc, _unpack_f16(vw, BN, W, INTERP))


@triton.jit
def _tile(q8, k, v, t, end, row_lo, scale, m_i, l_i, acc, WINDOW: tl.constexpr):
    sc = tl.dot(q8, tl.trans(k)) * scale
    valid = (t < end)[None, :]
    if WINDOW > 0:
        valid = valid & (t[None, :] >= row_lo[:, None])
    return _softmax_step(sc, valid, m_i, l_i, acc, v.to(tl.float16))


@triton.jit
def _merge(m_ptr, l_ptr, o_ptr, srow0, n, rvalid, R: tl.constexpr, D: tl.constexpr,
           BLOCK_M: tl.constexpr, SB: tl.constexpr):
    """Online merge of n partial states whose rows start at srow0 (stride R per slot).
    Returns (max, sum, unnormalized output) in the same convention as the partials."""
    sl = tl.arange(0, SB)
    d = tl.arange(0, D)
    mx = tl.full([BLOCK_M], float("-inf"), tl.float32)
    lsum = tl.zeros([BLOCK_M], tl.float32)
    o = tl.zeros([BLOCK_M, D], tl.float32)
    for s0 in range(0, n, SB):
        smask = ((s0 + sl)[:, None] < n) & rvalid[None, :]
        idx = srow0[None, :] + (s0 + sl)[:, None] * R
        mw = tl.load(m_ptr + idx, mask=smask, other=float("-inf"), cache_modifier=".cg")
        lw = tl.load(l_ptr + idx, mask=smask, other=0.0, cache_modifier=".cg")
        po = tl.load(o_ptr + idx.to(tl.int64)[:, :, None] * D + d[None, None, :],
                     mask=smask[:, :, None], other=0.0, cache_modifier=".cg")
        mnew = tl.maximum(mx, tl.max(mw, 0))
        msafe = tl.where(mnew == float("-inf"), 0.0, mnew)
        alpha = tl.exp2(mx - msafe)
        w = tl.where(smask, tl.exp2(mw - msafe[None, :]), 0.0)
        lsum = lsum * alpha + tl.sum(w * lw, 0)
        o = o * alpha[:, None] + tl.sum(po * w[:, :, None], 0)
        mx = mnew
    return mx, lsum, o


@triton.jit
def _epilogue(qkv_ptr, out_ptr, o, lsum, vs, gbase, obase, rvalid, D: tl.constexpr, EPS: tl.constexpr):
    d = tl.arange(0, D)
    a = o / lsum[:, None] * vs
    inv_o = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
    omask = rvalid[:, None] & (d[None, :] < D)
    gate = tl.load(qkv_ptr + gbase[:, None] + d[None, :], mask=omask, other=0.0).to(tl.float32)
    y = a * inv_o[:, None] * tl.sigmoid(gate)
    tl.store(out_ptr + obase[:, None] + d[None, :], y.to(tl.bfloat16), mask=omask)


@triton.jit
def _epilogue_g(out_ptr, o, lsum, vs, gate, obase, rvalid, D: tl.constexpr, EPS: tl.constexpr):
    """_epilogue with the gate already loaded (fp32 [rows, D])."""
    d = tl.arange(0, D)
    a = o / lsum[:, None] * vs
    inv_o = tl.rsqrt(tl.sum(a * a, 1) / D + EPS)
    omask = rvalid[:, None] & (d[None, :] < D)
    y = a * inv_o[:, None] * tl.sigmoid(gate)
    tl.store(out_ptr + obase[:, None] + d[None, :], y.to(tl.bfloat16), mask=omask)


@triton.jit
def _attn_fused(
    qkv_ptr, seq_ptr, loc_ptr, pt_ptr, kc_ptr, vc_ptr, kw_ptr, vw_ptr, ks_ptr, vs_ptr, freq_ptr,
    o_ptr, m_ptr, l_ptr, o2_ptr, m2_ptr, l2_ptr, cnt_ptr, out_ptr,
    stride_qkv, stride_pt, scale_log2, NS, GS,
    HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
    HPP: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
    ROPE: tl.constexpr, FUSE_NEW: tl.constexpr, DIRECT: tl.constexpr, U: tl.constexpr,
    RING: tl.constexpr, PF: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_NEW: tl.constexpr,
    SB: tl.constexpr, EPS: tl.constexpr, INTERP: tl.constexpr, GPF: tl.constexpr = False,
):
    if not INTERP:
        tl.extra.cuda.gdc_launch_dependents()   # PDL: the next kernel may launch (it waits for us)
    s = tl.program_id(0)
    pair = tl.program_id(1)
    NPAIR: tl.constexpr = HKV // HPP
    R: tl.constexpr = L * G
    W: tl.constexpr = HPP * D
    b = pair // NPAIR
    h0 = (pair % NPAIR) * HPP
    if FUSE_NEW:
        NSLOT = NS
    else:
        NSLOT = NS + 1

    # Query rows r = hh * R + j * G + g, columns c = head-in-group * D + d (block diagonal).
    r = tl.arange(0, BLOCK_M)
    c = tl.arange(0, W)
    hh = r // R
    rr = r % R
    j = rr // G
    g = rr % G
    ch = c // D
    cd = c % D
    rvalid = r < HPP * R
    qmask = rvalid[:, None] & (ch[None, :] == hh[:, None])
    tok = (b * L + j).to(tl.int64)
    qbase = tok[:, None] * stride_qkv + (((h0 + hh) * G + g) * D)[:, None]
    seq = tl.load(seq_ptr + b)

    # This program's slice of the cached keys (empty for the new-token program), and the
    # first tiles' loads, issued before any other work.
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, NS), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    offs_n = tl.arange(0, BLOCK_N)
    pt_row = pt_ptr + b.to(tl.int64) * stride_pt
    col0 = h0 * D
    t_a = start + offs_n
    c4 = tl.arange(0, W // 4)
    if U > 0 and RING == 0:
        # U independent K/V buffers for tiles 0..U-1 and page-table rows for tiles U..2U-1,
        # issued before any other work.
        r0 = _rows(pt_row, t_a, end, PAGE)
        k0, v0 = _kv32(kw_ptr, vw_ptr, r0, t_a < end, col0, c4, HKV, D)
        r1 = _rows(pt_row, t_a + BLOCK_N, end, PAGE)
        k1, v1 = _kv32(kw_ptr, vw_ptr, r1, t_a + BLOCK_N < end, col0, c4, HKV, D)
        if U == 4:
            r2 = _rows(pt_row, t_a + 2 * BLOCK_N, end, PAGE)
            k2, v2 = _kv32(kw_ptr, vw_ptr, r2, t_a + 2 * BLOCK_N < end, col0, c4, HKV, D)
            r3 = _rows(pt_row, t_a + 3 * BLOCK_N, end, PAGE)
            k3, v3 = _kv32(kw_ptr, vw_ptr, r3, t_a + 3 * BLOCK_N < end, col0, c4, HKV, D)
        r0 = _rows(pt_row, t_a + U * BLOCK_N, end, PAGE)
        r1 = _rows(pt_row, t_a + (U + 1) * BLOCK_N, end, PAGE)
        if U == 4:
            r2 = _rows(pt_row, t_a + (U + 2) * BLOCK_N, end, PAGE)
            r3 = _rows(pt_row, t_a + (U + 3) * BLOCK_N, end, PAGE)

    if RING > 0:
        # Prefetch: K/V for the first PF tiles, page-table rows for the RING tiles after.
        k_a, v_a = _kv(kc_ptr, vc_ptr, _rows(pt_row, t_a, end, PAGE), t_a < end, col0, c, HKV, D)
        if PF == 2:
            t_b = t_a + BLOCK_N
            k_b, v_b = _kv(kc_ptr, vc_ptr, _rows(pt_row, t_b, end, PAGE), t_b < end, col0, c, HKV, D)
        r1 = _rows(pt_row, t_a + PF * BLOCK_N, end, PAGE)
        if RING >= 2:
            r2 = _rows(pt_row, t_a + (PF + 1) * BLOCK_N, end, PAGE)
        if RING >= 3:
            r3 = _rows(pt_row, t_a + (PF + 2) * BLOCK_N, end, PAGE)
        if RING >= 4:
            r4 = _rows(pt_row, t_a + (PF + 3) * BLOCK_N, end, PAGE)
        if RING >= 5:
            r5 = _rows(pt_row, t_a + (PF + 4) * BLOCK_N, end, PAGE)
        if RING >= 6:
            r6 = _rows(pt_row, t_a + (PF + 5) * BLOCK_N, end, PAGE)

    if not INTERP:
        tl.extra.cuda.gdc_wait()   # PDL: qkv (the previous kernel's output) is complete past here
    x = tl.load(qkv_ptr + qbase + cd[None, :], mask=qmask, other=0.0).to(tl.float32)
    if GPF:
        # v31: the gate rows are loaded now, not at the merge, so the last arriver's epilogue does not wait a
        # DRAM round trip for them (merging programs only; the others drop them).
        gqhead = (h0 + hh) * G + g
        ggbase = tok * stride_qkv + (HQ + 2 * HKV) * D + gqhead * D
        gpre = tl.load(qkv_ptr + ggbase[:, None] + tl.arange(0, D)[None, :], mask=rvalid[:, None],
                       other=0.0).to(tl.float32)
    if ROPE:
        xp = tl.load(qkv_ptr + qbase + (cd ^ 1)[None, :], mask=qmask, other=0.0).to(tl.float32)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    scale = scale_log2 * ks
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    x = x * inv[:, None]
    pos_q = seq + j
    if ROPE:
        f = tl.load(freq_ptr + cd // 2)
        cs, sn = _cos_sin(pos_q.to(tl.float32)[:, None], f[None, :], INTERP)
        xp = xp * inv[:, None]
        x = tl.where((cd % 2 == 0)[None, :], x * cs - xp * sn, xp * sn + x * cs)
    q8 = _to_e4m3(x, INTERP)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, W], tl.float32)

    if FUSE_NEW:
        do_new = s == NS - 1
    else:
        do_new = s == NS
    if do_new:
        # The block's own tokens: norm (+ RoPE) the new keys, quantize, store, attend.
        i = tl.arange(0, BLOCK_NEW)
        iv = i < L
        tokn = (b * L + i).to(tl.int64)
        nmask = iv[:, None] & (c[None, :] < W)
        kbase = tokn[:, None] * stride_qkv + HQ * D + h0 * D
        kx = tl.load(qkv_ptr + kbase + c[None, :], mask=nmask, other=0.0).to(tl.float32)
        vx = tl.load(qkv_ptr + kbase + HKV * D + c[None, :], mask=nmask, other=0.0).to(tl.float32)
        loc = tl.load(loc_ptr + b * L + i, mask=iv, other=0).to(tl.int64)
        if ROPE:
            kp = tl.load(qkv_ptr + kbase + (c ^ 1)[None, :], mask=nmask, other=0.0).to(tl.float32)
        kinv = tl.zeros([BLOCK_NEW, W], tl.float32)
        for hseg in tl.static_range(HPP):
            seg = (ch == hseg)[None, :]
            ssum = tl.sum(tl.where(seg, kx * kx, 0.0), 1)
            kinv = tl.where(seg, tl.rsqrt(ssum / D + EPS)[:, None], kinv)
        kx = kx * kinv
        if ROPE:
            fk = tl.load(freq_ptr + cd // 2)
            csk, snk = _cos_sin((seq + i).to(tl.float32)[:, None], fk[None, :], INTERP)
            kp = kp * kinv
            kx = tl.where((cd % 2 == 0)[None, :], kx * csk - kp * snk, kp * snk + kx * csk)
        k8 = _to_e4m3(kx / ks, INTERP)
        v8 = _to_e4m3(vx / vs, INTERP)
        coff = loc[:, None] * (HKV * D) + h0 * D + c[None, :]
        tl.store(kc_ptr + coff, k8, mask=nmask)
        tl.store(vc_ptr + coff, v8, mask=nmask)
        sc = tl.dot(q8, tl.trans(k8)) * scale
        valid = iv[None, :] & (i[None, :] <= j[:, None])
        m_i, l_i, acc = _softmax_step(sc, valid, m_i, l_i, acc, v8.to(tl.float16))

    row_lo = pos_q - WINDOW + 1
    if U == 0 and RING == 0:
        # Plain loop; Triton's software pipeliner (num_stages > 1) handles the loads.
        for t0 in range(start, end, BLOCK_N):
            t = t0 + offs_n
            k, v = _kv(kc_ptr, vc_ptr, _rows(pt_row, t, end, PAGE), t < end, col0, c, HKV, D)
            m_i, l_i, acc = _tile(q8, k, v, t, end, row_lo, scale, m_i, l_i, acc, WINDOW)
    elif RING > 0:
            # K/V for tile i+PF and page-table rows for tiles up to i+PF+RING are in flight while
            # tile i is computed (register buffering; Triton's pipeliner is off, num_stages=1).
            for t0 in range(start, end, BLOCK_N):
                k = k_a
                v = v_a
                t_n = t0 + PF * BLOCK_N + offs_n
                if PF == 2:
                    k_a = k_b
                    v_a = v_b
                    k_b, v_b = _kv(kc_ptr, vc_ptr, r1, t_n < end, col0, c, HKV, D)
                else:
                    k_a, v_a = _kv(kc_ptr, vc_ptr, r1, t_n < end, col0, c, HKV, D)
                t_r = t_n + RING * BLOCK_N
                if RING == 1:
                    r1 = _rows(pt_row, t_r, end, PAGE)
                if RING == 2:
                    r1 = r2
                    r2 = _rows(pt_row, t_r, end, PAGE)
                if RING == 3:
                    r1 = r2
                    r2 = r3
                    r3 = _rows(pt_row, t_r, end, PAGE)
                if RING == 4:
                    r1 = r2
                    r2 = r3
                    r3 = r4
                    r4 = _rows(pt_row, t_r, end, PAGE)
                if RING == 5:
                    r1 = r2
                    r2 = r3
                    r3 = r4
                    r4 = r5
                    r5 = _rows(pt_row, t_r, end, PAGE)
                if RING == 6:
                    r1 = r2
                    r2 = r3
                    r3 = r4
                    r4 = r5
                    r5 = r6
                    r6 = _rows(pt_row, t_r, end, PAGE)
                t = t0 + offs_n
                sc = tl.dot(q8, tl.trans(k)) * scale
                valid = (t < end)[None, :]
                if WINDOW > 0:
                    valid = valid & (t[None, :] >= row_lo[:, None])
                m_i, l_i, acc = _softmax_step(sc, valid, m_i, l_i, acc, v.to(tl.float16))
    else:
        # Unrolled by U with U fixed buffers: each buffer is reloaded (U tiles ahead) right
        # after it is consumed, and rows run U tiles ahead of that, so loads have U tiles of
        # compute to land and no loop-carried register moves stall on them (num_stages=1).
        q16 = q8.to(tl.float16)
        for t0 in range(start, end, U * BLOCK_N):
            t = t0 + offs_n
            m_i, l_i, acc = _tile32(q16, k0, v0, t, end, row_lo, scale, m_i, l_i, acc, WINDOW, BLOCK_N, W, INTERP, BLOCK_M >= 64)
            k0, v0 = _kv32(kw_ptr, vw_ptr, r0, t + U * BLOCK_N < end, col0, c4, HKV, D)
            r0 = _rows(pt_row, t + 2 * U * BLOCK_N, end, PAGE)
            t = t + BLOCK_N
            m_i, l_i, acc = _tile32(q16, k1, v1, t, end, row_lo, scale, m_i, l_i, acc, WINDOW, BLOCK_N, W, INTERP, BLOCK_M >= 64)
            k1, v1 = _kv32(kw_ptr, vw_ptr, r1, t + U * BLOCK_N < end, col0, c4, HKV, D)
            r1 = _rows(pt_row, t + 2 * U * BLOCK_N, end, PAGE)
            if U == 4:
                t = t + BLOCK_N
                m_i, l_i, acc = _tile32(q16, k2, v2, t, end, row_lo, scale, m_i, l_i, acc, WINDOW, BLOCK_N, W, INTERP, BLOCK_M >= 64)
                k2, v2 = _kv32(kw_ptr, vw_ptr, r2, t + U * BLOCK_N < end, col0, c4, HKV, D)
                r2 = _rows(pt_row, t + 2 * U * BLOCK_N, end, PAGE)
                t = t + BLOCK_N
                m_i, l_i, acc = _tile32(q16, k3, v3, t, end, row_lo, scale, m_i, l_i, acc, WINDOW, BLOCK_N, W, INTERP, BLOCK_M >= 64)
                k3, v3 = _kv32(kw_ptr, vw_ptr, r3, t + U * BLOCK_N < end, col0, c4, HKV, D)
                r3 = _rows(pt_row, t + 2 * U * BLOCK_N, end, PAGE)

    qhead = (h0 + hh) * G + g
    obase = tok * (HQ * D) + qhead * D
    gbase = tok * stride_qkv + (HQ + 2 * HKV) * D + qhead * D
    if DIRECT:
        a = acc / l_i[:, None] * vs
        a3 = tl.where(qmask, a, 0.0)
        inv_o = tl.rsqrt(tl.sum(a3 * a3, 1) / D + EPS)
        gate = tl.load(qkv_ptr + gbase[:, None] + cd[None, :], mask=qmask, other=0.0).to(tl.float32)
        y = a * inv_o[:, None] * tl.sigmoid(gate)
        tl.store(out_ptr + obase[:, None] + cd[None, :], y.to(tl.bfloat16), mask=qmask)
    else:
        # Publish this slot's state (diagonal blocks only): [B, HKV, NSLOT, R, D].
        grp = b * HKV + h0 + hh
        srow = (grp * NSLOT + s) * R + rr
        tl.store(m_ptr + srow, m_i, mask=rvalid)
        tl.store(l_ptr + srow, l_i, mask=rvalid)
        tl.store(o_ptr + srow.to(tl.int64)[:, None] * D + cd[None, :], acc, mask=qmask)
        # Two-level merge: the last of each group of GS slots merges the group; the last
        # group merger merges the groups and writes the output.
        NG = tl.cdiv(NSLOT, GS)
        gi = s // GS
        gsz = tl.minimum(GS, NSLOT - gi * GS)
        cbase = cnt_ptr + pair * (NG + 1)
        _fence(s, INTERP)
        tl.debug_barrier()
        done = tl.atomic_add(cbase + 1 + gi, 1, sem="acq_rel", scope="gpu")
        if done == gsz - 1:
            _fence(s, INTERP)
            mg, lg, og = _merge(m_ptr, l_ptr, o_ptr, (grp * NSLOT + gi * GS) * R + rr, gsz, rvalid,
                                R, D, BLOCK_M, SB)
            tl.atomic_xchg(cbase + 1 + gi, 0)
            if NG == 1:
                if GPF:
                    _epilogue_g(out_ptr, og, lg, vs, gpre, obase, rvalid, D, EPS)
                else:
                    _epilogue(qkv_ptr, out_ptr, og, lg, vs, gbase, obase, rvalid, D, EPS)
            else:
                d = tl.arange(0, D)
                g2 = (grp * NG + gi) * R + rr
                tl.store(m2_ptr + g2, mg, mask=rvalid)
                tl.store(l2_ptr + g2, lg, mask=rvalid)
                tl.store(o2_ptr + g2.to(tl.int64)[:, None] * D + d[None, :], og,
                         mask=rvalid[:, None] & (d[None, :] < D))
                _fence(s, INTERP)
                tl.debug_barrier()
                done2 = tl.atomic_add(cbase, 1, sem="acq_rel", scope="gpu")
                if done2 == NG - 1:
                    _fence(s, INTERP)
                    mf, lf, of = _merge(m2_ptr, l2_ptr, o2_ptr, (grp * NG) * R + rr, NG, rvalid,
                                        R, D, BLOCK_M, SB)
                    if GPF:
                        _epilogue_g(out_ptr, of, lf, vs, gpre, obase, rvalid, D, EPS)
                    else:
                        _epilogue(qkv_ptr, out_ptr, of, lf, vs, gbase, obase, rvalid, D, EPS)
                    tl.atomic_xchg(cbase, 0)


_FREQ = {}
_COUNTERS = {}


def _inv_freq(theta, d, device):
    key = (theta, d, str(device))
    if key not in _FREQ:
        _FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return _FREQ[key]


def _counters(n, device):
    """Arrival counters; every launch leaves the ones it used at zero."""
    key = str(device)
    buf = _COUNTERS.get(key)
    if buf is None or buf.numel() < n:
        buf = torch.zeros(max(n, 1 << 16), dtype=torch.int32, device=device)
        _COUNTERS[key] = buf
    return buf


def _next_pow2(x):
    return 1 << max(0, (x - 1).bit_length())


SMS = 132


_ATTN_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace okca {

constexpr int TN = 64;   // tokens per pipeline tile
constexpr int HD = 64;   // head dim
constexpr int GQ = 8;    // query heads per KV head

__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// Two E4M3 bytes (lower byte -> lower half) to f16x2.
__device__ __forceinline__ uint32_t e4m3x2_h2(uint32_t pair16) {
  uint32_t d;
  uint16_t s = static_cast<uint16_t>(pair16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s));
  return d;
}
__device__ __forceinline__ uint16_t f2_e4m3x2(float lo, float hi) {
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float bf16f(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
// Byte offset of (token row, byte) in a swizzled [TN][128] stage: 16-byte chunks XOR the row's low bits.
__device__ __forceinline__ int swz(int tok, int byte) {
  return tok * 128 + ((((byte >> 4) ^ (tok & 7))) << 4) + (byte & 15);
}
__device__ __forceinline__ uint32_t lds(const uint8_t* base, int off) {
  return *reinterpret_cast<const uint32_t*>(base + off);
}

// Online-softmax update for one thread's share of two rows (g and g + 8 of a 16-row block), with lazy
// rescaling: the running max only moves when a row's tile max exceeds it by more than 8 (log2 units),
// decided warp-uniformly; otherwise p = 2^(s - m) <= 2^8 and nothing is rescaled. Exact: m, l and the
// output always share one reference max. Returns whether the caller must rescale its output by a0/a1.
template <int NV>
__device__ __forceinline__ bool softmax_rows(float (&v0)[NV], float (&v1)[NV], float& m0, float& m1, float& l0,
                                             float& l1, float& a0, float& a1) {
  float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    x0 = fmaxf(x0, v0[i]);
    x1 = fmaxf(x1, v1[i]);
  }
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
  x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
  x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
  const bool need = __any_sync(0xffffffffu, (x0 > m0 + 8.f) || (x1 > m1 + 8.f));
  a0 = a1 = 1.f;
  if (need) {
    const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
    const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
    a0 = ex2(m0 - u0);
    a1 = ex2(m1 - u1);
    m0 = n0;
    m1 = n1;
    l0 *= a0;
    l1 *= a1;
  }
  const float u0 = m0 == -INFINITY ? 0.f : m0, u1 = m1 == -INFINITY ? 0.f : m1;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    v0[i] = ex2(v0[i] - u0);
    v1[i] = ex2(v1[i] - u1);
    s0 += v0[i];
    s1 += v1[i];
  }
  l0 += s0;
  l1 += s1;
  return need;
}

// As softmax_rows, on raw scores v (scale > 0 applied inside): row max on raw values, m kept in the
// scaled domain, p = 2^(v * scale - m) in one FFMA. Same results, fewer instructions.
template <int NV>
__device__ __forceinline__ bool softmax_rows_sc(float (&v0)[NV], float (&v1)[NV], float scale, float& m0, float& m1,
                                                float& l0, float& l1, float& a0, float& a1) {
  float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    x0 = fmaxf(x0, v0[i]);
    x1 = fmaxf(x1, v1[i]);
  }
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
  x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
  x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
  x0 *= scale;
  x1 *= scale;
  const bool need = __any_sync(0xffffffffu, (x0 > m0 + 8.f) || (x1 > m1 + 8.f));
  a0 = a1 = 1.f;
  if (need) {
    const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
    const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
    a0 = ex2(m0 - u0);
    a1 = ex2(m1 - u1);
    m0 = n0;
    m1 = n1;
    l0 *= a0;
    l1 *= a1;
  }
  const float u0 = m0 == -INFINITY ? 0.f : m0, u1 = m1 == -INFINITY ? 0.f : m1;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    v0[i] = ex2(fmaf(v0[i], scale, -u0));
    v1[i] = ex2(fmaf(v1[i], scale, -u1));
    s0 += v0[i];
    s1 += v1[i];
  }
  l0 += s0;
  l1 += s1;
  return need;
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Partial attention states of one (request, KV-head pair, slice of the cached keys), for full-attention
// layers: rows of both KV heads' query groups, keys [start, end) of the request's cache, both heads'
// 128-byte K and V rows per token streamed through a DEPTH-stage cp.async ring (page-table entries run
// DEPTH tiles ahead in their own ring). Writes m (log2 domain, scale included), l and the unnormalized
// output per row, as the Triton merge expects: [B, HKV, NS, R, 64].
// DEC (q_len 1): 16 block-diagonal rows (8 per head), the 4 warps split each tile's tokens and are merged
// at the end. Verify (q_len 8): 8 warps, warp = (head, 16-row block of its 64 rows), all tokens.
template <bool DEC, int DEPTH>
__global__ void __launch_bounds__(DEC ? 128 : 256, DEC ? 3 : 2)
attn_part_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                 const int* __restrict__ pt, long long spt, int page, const uint8_t* __restrict__ kc,
                 const uint8_t* __restrict__ vc, int hkv, const float* __restrict__ ksp, float scale_log2,
                 int ns, int L, float* __restrict__ o_part, float* __restrict__ m_part,
                 float* __restrict__ l_part) {
  constexpr int NW = DEC ? 4 : 8;
  constexpr int NT = NW * 32;
  constexpr int NR = DEC ? 16 : 128;          // staged query rows
  constexpr int STAGE = TN * 256;             // K rows then V rows (128 B each)
  constexpr int NO = DEC ? 16 : 8;            // output n8 tiles per warp
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  int* idxr = reinterpret_cast<int*>(smem + DEPTH * STAGE);      // [2 * DEPTH][TN]
  uint8_t* qs = smem + DEPTH * STAGE + 2 * DEPTH * TN * 4;        // [NR][64] E4M3
  uint8_t* vh = qs + NR * 64;                                       // verify: [TN][128] f16, swizzled

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, pair = blockIdx.y, npair = hkv >> 1;
  const int b = pair / npair, h0 = (pair % npair) * 2;
  const int seq = seq_lens[b];
  const int R = L * GQ;
  int chunk = (seq + ns - 1) / ns;
  chunk = (chunk + TN - 1) / TN * TN;
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TN - 1) / TN : 0;
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int x) {
    if (tid < TN) {
      const int tt = start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < end);
      cp4(su32(idxr + (x % (2 * DEPTH)) * TN + tid), ok ? (ptb + tt / page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles) {
      const int* ix = idxr + (x % (2 * DEPTH)) * TN;
      uint8_t* st = ring + (x % DEPTH) * STAGE;
#pragma unroll
      for (int i = 0; i < 1024 / NT; ++i) {
        const int f = tid + NT * i;
        const int kv = f >> 9, tok = (f >> 3) & 63, c = f & 7;
        const int tt = start + x * TN + tok;
        const bool ok = tt < end;
        const long long row = static_cast<long long>(ix[tok]) * page + (tt % page);
        const uint8_t* src = (kv ? vc : kc) + (ok ? row * rowb + h0 * HD + c * 16 : 0);
        cp16(su32(st + kv * (TN * 128) + tok * 128 + ((c ^ (tok & 7)) << 4)), src, ok ? 16u : 0u);
      }
    }
  };

  // Page-table entries of the first DEPTH tiles, in flight while the queries are staged.
#pragma unroll 1
  for (int x = 0; x < DEPTH; ++x) issue_idx(x);
  cp_commit();

  // Queries: RMSNorm (eps 1e-5) then E4M3, as [NR][64] bytes. 8 threads per row, 8 values each.
#pragma unroll
  for (int p = 0; p < NR * 8 / NT; ++p) {
    const int f = tid + NT * p;
    const int r = f >> 3, sub = f & 7;
    int hh, jj, gg;
    if (DEC) {
      hh = r >> 3; jj = 0; gg = r & 7;
    } else {
      hh = r >> 6; jj = (r & 63) >> 3; gg = r & 7;
    }
    const long long tokn = static_cast<long long>(b) * L + jj;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + tokn * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0] * inv, x[1] * inv)) |
                  (static_cast<uint32_t>(f2_e4m3x2(x[2] * inv, x[3] * inv)) << 16);
    uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4] * inv, x[5] * inv)) |
                  (static_cast<uint32_t>(f2_e4m3x2(x[6] * inv, x[7] * inv)) << 16);
    *reinterpret_cast<uint2*>(qs + r * 64 + sub * 8) = make_uint2(lo, hi);
  }
  cp_wait<0>();
  __syncthreads();

  // Query A fragments (m16n8k32 E4M3, row-major): a0 row g cols 4t.., a1 row g+8, a2/a3 cols +16.
  constexpr int NKS = DEC ? 4 : 2;
  uint32_t qa[NKS][4];
  int hw = 0, rb = 0;
  if (DEC) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int base = 32 * (ks & 1);
      const bool ha = ks < 2;
      qa[ks][0] = ha ? lds(qs, g * 64 + base + 4 * t) : 0u;
      qa[ks][1] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 4 * t);
      qa[ks][2] = ha ? lds(qs, g * 64 + base + 16 + 4 * t) : 0u;
      qa[ks][3] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 16 + 4 * t);
    }
  } else {
    hw = warp >> 2;
    rb = warp & 3;
    const int r0 = hw * 64 + rb * 16 + g;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = lds(qs, r0 * 64 + 32 * ks + 4 * t);
      qa[ks][1] = lds(qs, (r0 + 8) * 64 + 32 * ks + 4 * t);
      qa[ks][2] = lds(qs, r0 * 64 + 32 * ks + 16 + 4 * t);
      qa[ks][3] = lds(qs, (r0 + 8) * 64 + 32 * ks + 16 + 4 * t);
    }
  }

  // Data prologue: tiles 0 .. DEPTH-2, and page-table entries DEPTH .. 2*DEPTH-2.
#pragma unroll 1
  for (int k = 0; k < DEPTH - 1; ++k) {
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }

  const float scale = scale_log2 * ksp[0];
  float o[NO][4];
#pragma unroll
  for (int j = 0; j < NO; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

#pragma unroll 1
  for (int j = 0; j < ntiles; ++j) {
    cp_wait<DEPTH - 2>();
    __syncthreads();
    issue_data(j + DEPTH - 1);
    issue_idx(j + 2 * DEPTH - 1);
    cp_commit();
    const uint8_t* Ks = ring + (j % DEPTH) * STAGE;
    const uint8_t* Vs = Ks + TN * 128;
    const int tbase = start + j * TN;
    if constexpr (DEC) {
      const int tw0 = warp * 16;
      float sc[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        const int tok = tw0 + 8 * nt + g;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          mma_e4m3(sc[nt], qa[ks], lds(Ks, swz(tok, 32 * ks + 4 * t)), lds(Ks, swz(tok, 32 * ks + 16 + 4 * t)));
      }
      float v0[4], v1[4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const bool ok = tbase + tw0 + 8 * nt + 2 * t + i < end;
          v0[2 * nt + i] = ok ? sc[nt][i] * scale : -INFINITY;
          v1[2 * nt + i] = ok ? sc[nt][2 + i] * scale : -INFINITY;
        }
      float a0, a1;
      if (softmax_rows<4>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
        for (int jn = 0; jn < NO; ++jn) {
          o[jn][0] *= a0; o[jn][1] *= a0; o[jn][2] *= a1; o[jn][3] *= a1;
        }
      }
      const uint32_t pa[4] = {pack_h2(v0[0], v0[1]), pack_h2(v1[0], v1[1]), pack_h2(v0[2], v0[3]),
                              pack_h2(v1[2], v1[3])};
      const int ta = tw0 + 2 * t;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int byte = 32 * q + 4 * g;
        const uint32_t wa = lds(Vs, swz(ta, byte)), wb = lds(Vs, swz(ta + 1, byte));
        const uint32_t wc = lds(Vs, swz(ta + 8, byte)), wd = lds(Vs, swz(ta + 9, byte));
        const uint32_t x1 = __byte_perm(wa, wb, 0x5140), y1 = __byte_perm(wa, wb, 0x7362);
        const uint32_t x2 = __byte_perm(wc, wd, 0x5140), y2 = __byte_perm(wc, wd, 0x7362);
        mma_f16(o[4 * q + 0], pa, e4m3x2_h2(x1), e4m3x2_h2(x2));
        mma_f16(o[4 * q + 1], pa, e4m3x2_h2(x1 >> 16), e4m3x2_h2(x2 >> 16));
        mma_f16(o[4 * q + 2], pa, e4m3x2_h2(y1), e4m3x2_h2(y2));
        mma_f16(o[4 * q + 3], pa, e4m3x2_h2(y1 >> 16), e4m3x2_h2(y2 >> 16));
      }
    } else {
      // V tile -> f16 once per CTA: thread = (token, 32-byte quarter of the 128-byte row).
      {
        const int tok = tid >> 2, part = tid & 3;
        const uint4 va = *reinterpret_cast<const uint4*>(Vs + tok * 128 + (((2 * part) ^ (tok & 7)) << 4));
        const uint4 vb = *reinterpret_cast<const uint4*>(Vs + tok * 128 + (((2 * part + 1) ^ (tok & 7)) << 4));
        const uint32_t w[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint4 hv = make_uint4(e4m3x2_h2(w[2 * k]), e4m3x2_h2(w[2 * k] >> 16), e4m3x2_h2(w[2 * k + 1]),
                                      e4m3x2_h2(w[2 * k + 1] >> 16));
          *reinterpret_cast<uint4*>(vh + tok * 256 + (((4 * part + k) ^ (tok & 7)) << 4)) = hv;
        }
      }
      float sc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        const int tok = 8 * nt + g;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int byte = hw * 64 + 32 * ks + 4 * t;
          mma_e4m3(sc[nt], qa[ks], lds(Ks, swz(tok, byte)), lds(Ks, swz(tok, byte + 16)));
        }
      }
      float v0[16], v1[16];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const bool ok = tbase + 8 * nt + 2 * t + i < end;
          v0[2 * nt + i] = ok ? sc[nt][i] * scale : -INFINITY;
          v1[2 * nt + i] = ok ? sc[nt][2 + i] * scale : -INFINITY;
        }
      float a0, a1;
      if (softmax_rows<16>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
        for (int jn = 0; jn < NO; ++jn) {
          o[jn][0] *= a0; o[jn][1] *= a0; o[jn][2] *= a1; o[jn][3] *= a1;
        }
      }
      __syncthreads();  // the f16 V tile is complete
      const uint32_t vbase = su32(vh);
      const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint32_t pa[4] = {pack_h2(v0[4 * kk], v0[4 * kk + 1]), pack_h2(v1[4 * kk], v1[4 * kk + 1]),
                                pack_h2(v0[4 * kk + 2], v0[4 * kk + 3]), pack_h2(v1[4 * kk + 2], v1[4 * kk + 3])};
        const int tok = 16 * kk + (mi & 1) * 8 + mr;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int chunk = (hw * 64 + 16 * np + (mi >> 1) * 8) >> 3;
          uint32_t r0, r1, r2, r3;
          ldsm_x4_t(r0, r1, r2, r3, vbase + tok * 256 + ((chunk ^ (tok & 7)) << 4));
          mma_f16(o[2 * np], pa, r0, r1);
          mma_f16(o[2 * np + 1], pa, r2, r3);
        }
      }
    }
  }
  cp_wait<0>();

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // Output column n of n8 tile jn = 4q + r holds head dim d = 4 * (8q + n) + r (the V fragments' order).
  if constexpr (!DEC) {
    const int grp = b * hkv + h0 + hw;
    const long long sr0 = (static_cast<long long>(grp) * ns + s) * R + rb * 16 + g;
    const long long sr1 = sr0 + 8;
    if (t == 0) {
      m_part[sr0] = m0; l_part[sr0] = l0;
      m_part[sr1] = m1; l_part[sr1] = l1;
    }
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) {
      const int d = 8 * jn + 2 * t;
      *reinterpret_cast<float2*>(o_part + sr0 * HD + d) = make_float2(o[jn][0], o[jn][1]);
      *reinterpret_cast<float2*>(o_part + sr1 * HD + d) = make_float2(o[jn][2], o[jn][3]);
    }
  } else {
    __syncthreads();  // every warp is done with the ring: reuse it as the merge scratch
    float* so = reinterpret_cast<float*>(smem);   // [4 warps][16 rows][128]
    float* sm = so + 4 * 16 * 128;                // [4][16]
    float* sl = sm + 64;
    if (t == 0) {
      sm[warp * 16 + g] = m0; sm[warp * 16 + 8 + g] = m1;
      sl[warp * 16 + g] = l0; sl[warp * 16 + 8 + g] = l1;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = 4 * (8 * q + 2 * t + i) + r;
          so[(warp * 16 + g) * 128 + d] = o[4 * q + r][i];
          so[(warp * 16 + 8 + g) * 128 + d] = o[4 * q + r][2 + i];
        }
    __syncthreads();
    const int row = tid >> 3, hh = row >> 3, dd = (tid & 7) * 8;
    float mm = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) mm = fmaxf(mm, sm[w * 16 + row]);
    const float mu = mm == -INFINITY ? 0.f : mm;
    float wt[4], ll = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      wt[w] = ex2(sm[w * 16 + row] - mu);
      ll += wt[w] * sl[w * 16 + row];
    }
    const int grp = b * hkv + h0 + hh;
    const long long sr = (static_cast<long long>(grp) * ns + s) * R + (row & 7);
    if ((tid & 7) == 0) {
      m_part[sr] = mm;
      l_part[sr] = ll;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) acc += wt[w] * so[(w * 16 + row) * 128 + hh * 64 + dd + e];
      o_part[sr * HD + dd + e] = acc;
    }
  }
}

template <bool DEC, int DEPTH>
constexpr size_t part_smem() {
  return static_cast<size_t>(DEPTH) * TN * 256 + 2 * DEPTH * TN * 4 + (DEC ? 16 : 128) * 64 + (DEC ? 0 : TN * 256);
}

// Decode (q_len 1) partial states with per-warp streams: each of the CTA's 4 warps owns tiles
// w, w + 4, ... of 32 tokens (both KV heads' 128-byte K and V rows), copied through its own DW-stage
// cp.async ring (and page-table ring, DW tiles further ahead), synchronized only by __syncwarp. Rows are
// the 16 block-diagonal query rows (8 per head). The warps are merged at the end.
template <int DW, bool P1>
__global__ void __launch_bounds__(128, 1)
attn_dec_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                const int* __restrict__ pt, long long spt, int page, const uint8_t* __restrict__ kc,
                const uint8_t* __restrict__ vc, int hkv, const float* __restrict__ ksp, float scale_log2,
                int ns, float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part) {
  constexpr int TW = 32;                    // tokens per warp tile
  constexpr int WSTAGE = TW * 256;          // K rows then V rows
  constexpr int WRING = DW * WSTAGE + 2 * DW * TW * 4;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* ring = smem + warp * WRING;
  int* idxr = reinterpret_cast<int*>(ring + DW * WSTAGE);   // [2 * DW][TW]
  uint8_t* qs = smem + 4 * WRING;                           // [16][64] E4M3

  const int s = blockIdx.x, pair = blockIdx.y, npair = hkv >> 1;
  const int b = pair / npair, h0 = (pair % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + ns - 1) / ns;
  chunk = (chunk + 4 * TW - 1) / (4 * TW) * (4 * TW);
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TW - 1) / TW : 0;
  const int nmine = ntiles > warp ? (ntiles - warp + 3) / 4 : 0;   // this warp's tiles: warp + 4k
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int k) {   // page-table entries of this warp's k-th tile (lane = token)
    const int tt = start + (warp + 4 * k) * TW + lane;
    const bool ok = (k < nmine) && (tt < end);
    const int* src = P1 ? ptb + tt : ptb + tt / page;
    cp4(su32(idxr + (k % (2 * DW)) * TW + lane), ok ? src : ptb, ok ? 4u : 0u);
  };
  // Lane = (token group of 4, 16-byte column c): tokens (lane >> 3) + 4i, i < 8; K and V share the row.
  const int cl = lane & 7, tl0 = lane >> 3;
  const uint8_t* kcol = kc + h0 * HD + cl * 16;
  const uint8_t* vcol = vc + h0 * HD + cl * 16;
  auto issue_data = [&](int k) {
    if (k < nmine) {
      const int* ix = idxr + (k % (2 * DW)) * TW;
      const uint32_t st = su32(ring + (k % DW) * WSTAGE);
      const int t0 = start + (warp + 4 * k) * TW;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tok = tl0 + 4 * i;
        const int tt = t0 + tok;
        const bool ok = tt < end;
        const long long row = P1 ? static_cast<long long>(ix[tok])
                                 : static_cast<long long>(ix[tok]) * page + (tt % page);
        const long long off = ok ? row * rowb : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kcol + off, ok ? 16u : 0u);
        cp16(dst + TW * 128, vcol + off, ok ? 16u : 0u);
      }
    }
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch
#pragma unroll 1
  for (int k = 0; k < DW; ++k) issue_idx(k);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  // First tiles' K/V (cache reads may precede the PDL wait), then wait for qkv.
#pragma unroll 1
  for (int k = 0; k < DW - 1; ++k) {
    issue_data(k);
    issue_idx(k + DW);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  // Queries (16 rows: 8 per head), RMSNorm then E4M3, staged once per CTA.
  {
    const int r = tid >> 3, sub = tid & 7, hh = r >> 3, gg = r & 7;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + static_cast<long long>(b) * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0] * inv, x[1] * inv)) |
                        (static_cast<uint32_t>(f2_e4m3x2(x[2] * inv, x[3] * inv)) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4] * inv, x[5] * inv)) |
                        (static_cast<uint32_t>(f2_e4m3x2(x[6] * inv, x[7] * inv)) << 16);
    *reinterpret_cast<uint2*>(qs + r * 64 + sub * 8) = make_uint2(lo, hi);
  }
  __syncthreads();
  uint32_t qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int base = 32 * (ks & 1);
    const bool ha = ks < 2;
    qa[ks][0] = ha ? lds(qs, g * 64 + base + 4 * t) : 0u;
    qa[ks][1] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 4 * t);
    qa[ks][2] = ha ? lds(qs, g * 64 + base + 16 + 4 * t) : 0u;
    qa[ks][3] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 16 + 4 * t);
  }

  const float scale = scale_log2 * ksp[0];
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  // Lane-constant parts of the swizzled offsets: K reads (token 8nt + g, byte 32ks + 4t [+16]) and
  // V reads (tokens 2t + {0, 1, 8, 9} [+16kk], byte 32q + 4g).
  int koff[4][2];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    koff[ks][0] = swz(g, 32 * ks + 4 * t);
    koff[ks][1] = swz(g, 32 * ks + 16 + 4 * t);
  }
  // V word (token 16kk + 2t + e + 8h, byte 32q + 4g) sits at voff[q][e] + 128 * (16kk + 8h).
  int voff[4][2];
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int e = 0; e < 2; ++e) voff[q][e] = swz(2 * t + e, 32 * q + 4 * g);

#pragma unroll 1
  for (int k = 0; k < nmine; ++k) {
    cp_wait<DW - 2>();
    __syncwarp();
    issue_data(k + DW - 1);
    issue_idx(k + 2 * DW - 1);
    cp_commit();
    const uint8_t* Ks = ring + (k % DW) * WSTAGE;
    const uint8_t* Vs = Ks + TW * 128;
    const int t0 = start + (warp + 4 * k) * TW;
    float v0[8], v1[8];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        mma_e4m3(sc, qa[ks], lds(Ks, nt * 1024 + koff[ks][0]), lds(Ks, nt * 1024 + koff[ks][1]));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[i] * scale;
        v1[2 * nt + i] = sc[2 + i] * scale;
      }
    }
    if (t0 + TW > end) {  // the slice's last, partial tile
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (t0 + 8 * nt + 2 * t + i >= end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    float a0, a1;
    if (softmax_rows<8>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int jn = 0; jn < 16; ++jn) {
        o[jn][0] *= a0; o[jn][1] *= a0; o[jn][2] *= a1; o[jn][3] *= a1;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint32_t pa[4] = {pack_h2(v0[4 * kk], v0[4 * kk + 1]), pack_h2(v1[4 * kk], v1[4 * kk + 1]),
                              pack_h2(v0[4 * kk + 2], v0[4 * kk + 3]), pack_h2(v1[4 * kk + 2], v1[4 * kk + 3])};
      const uint8_t* Vk = Vs + 128 * 16 * kk;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t wa = lds(Vk, voff[q][0]), wb = lds(Vk, voff[q][1]);
        const uint32_t wc = lds(Vk, voff[q][0] + 1024), wd = lds(Vk, voff[q][1] + 1024);
        const uint32_t x1 = __byte_perm(wa, wb, 0x5140), y1 = __byte_perm(wa, wb, 0x7362);
        const uint32_t x2 = __byte_perm(wc, wd, 0x5140), y2 = __byte_perm(wc, wd, 0x7362);
        mma_f16(o[4 * q + 0], pa, e4m3x2_h2(x1), e4m3x2_h2(x2));
        mma_f16(o[4 * q + 1], pa, e4m3x2_h2(x1 >> 16), e4m3x2_h2(x2 >> 16));
        mma_f16(o[4 * q + 2], pa, e4m3x2_h2(y1), e4m3x2_h2(y2));
        mma_f16(o[4 * q + 3], pa, e4m3x2_h2(y1 >> 16), e4m3x2_h2(y2 >> 16));
      }
    }
  }
  cp_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  __syncthreads();  // all warps done with their rings: reuse smem as the merge scratch
  float* so = reinterpret_cast<float*>(smem);   // [4][16][128]
  float* sm = so + 4 * 16 * 128;
  float* sl = sm + 64;
  if (t == 0) {
    sm[warp * 16 + g] = m0; sm[warp * 16 + 8 + g] = m1;
    sl[warp * 16 + g] = l0; sl[warp * 16 + 8 + g] = l1;
  }
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int d = 4 * (8 * q + 2 * t + i) + r;
        so[(warp * 16 + g) * 128 + d] = o[4 * q + r][i];
        so[(warp * 16 + 8 + g) * 128 + d] = o[4 * q + r][2 + i];
      }
  __syncthreads();
  const int row = tid >> 3, hh = row >> 3, dd = (tid & 7) * 8;
  float mm = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) mm = fmaxf(mm, sm[w * 16 + row]);
  const float mu = mm == -INFINITY ? 0.f : mm;
  float wt[4], ll = 0.f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    wt[w] = ex2(sm[w * 16 + row] - mu);
    ll += wt[w] * sl[w * 16 + row];
  }
  const int grp = b * hkv + h0 + hh;
  const long long sr = (static_cast<long long>(grp) * ns + s) * GQ + (row & 7);
  if ((tid & 7) == 0) {
    m_part[sr] = mm;
    l_part[sr] = ll;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) acc += wt[w] * so[(w * 16 + row) * 128 + hh * 64 + dd + e];
    o_part[sr * HD + dd + e] = acc;
  }
}

template <int DW>
constexpr size_t dec_smem() {
  return 4 * (static_cast<size_t>(DW) * 32 * 256 + 2 * DW * 32 * 4) + 16 * 64;
}

// ---- wgmma helpers (sm_90a) ----
// Shared-memory matrix descriptor, 128-byte swizzle (atoms of 8 rows x 128 B, 1024-byte aligned).
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t sbo) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(1) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3FFFu) << 32) | (static_cast<uint64_t>(1) << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
// S (+)= Q K^T for one warpgroup: wgmma m64n64k32 E4M3, A and B from shared-memory descriptors.
__device__ __forceinline__ void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(accum));
}
// O += P V for one warpgroup: wgmma m64n64k16 f16, A (P) from registers, B (V, MN-major) from shared memory.
__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}


// Verify blocks (q_len 8): partial states of one (request, KV-head pair, slice of the cached keys). Two
// warpgroups, one per KV head (its 64 query rows: 8 tokens x 8 heads). Both heads' 128-byte K and V rows
// stream through a DEPTH-stage cp.async ring (128-byte swizzled, which is the wgmma SW128 layout);
// QK^T is wgmma E4M3 straight from shared memory (queries staged the same way, both heads per 128-byte
// row); each warpgroup converts its head's V tile to f16 once (MN-major, swizzled) and PV is wgmma f16
// with P from registers. Writes [B, HKV, NS, 64, 64] partials like attn_part_kernel.
template <int DEPTH, bool P1>
__global__ void __launch_bounds__(256, 2)
attn_ver_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                const int* __restrict__ pt, long long spt, int page, const uint8_t* __restrict__ kc,
                const uint8_t* __restrict__ vc, int hkv, const float* __restrict__ ksp, float scale_log2,
                int ns, float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part) {
  constexpr int NT = 256;
  constexpr int STAGE = TN * 256;
  constexpr int R = 64;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 128-byte-swizzle descriptors need 1024-byte-aligned tiles: align the base explicitly.
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;                                    // [DEPTH][K 8 KB | V 8 KB]
  uint8_t* vh = smem + DEPTH * STAGE;                      // [2 heads][2 buffers][64 tok][128 B] f16, swizzled
  uint8_t* qt = vh + 4 * 8192;                             // [64 rows][128 B] E4M3, both heads, swizzled
  int* idxr = reinterpret_cast<int*>(qt + 8192);           // [2 * DEPTH][TN]

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3, tw = tid & 127;
  const int s = blockIdx.x, pair = blockIdx.y, npair = hkv >> 1;
  const int b = pair / npair, h0 = (pair % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + ns - 1) / ns;
  chunk = (chunk + TN - 1) / TN * TN;
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TN - 1) / TN : 0;
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int x) {
    if (tid < TN) {
      const int tt = start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < end);
      cp4(su32(idxr + (x % (2 * DEPTH)) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles) {
      const int* ix = idxr + (x % (2 * DEPTH)) * TN;
      const uint32_t st = su32(ring + (x % DEPTH) * STAGE);
      const int cl = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = (tid >> 3) + 32 * i;
        const int tt = start + x * TN + tok;
        const bool ok = tt < end;
        const long long row = P1 ? static_cast<long long>(ix[tok])
                                 : static_cast<long long>(ix[tok]) * page + (tt % page);
        const long long off = ok ? row * rowb + h0 * HD + cl * 16 : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kc + off, ok ? 16u : 0u);
        cp16(dst + TN * 128, vc + off, ok ? 16u : 0u);
      }
    }
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch
#pragma unroll 1
  for (int x = 0; x < DEPTH; ++x) issue_idx(x);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  // First tiles' K/V (cache reads may precede the PDL wait), then wait for qkv.
#pragma unroll 1
  for (int k = 0; k < DEPTH - 1; ++k) {
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  // Queries: 128 rows (head hh, row rr = j * 8 + g'), RMSNorm then E4M3, into qt[rr][64 * hh + d].
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int f = tid + NT * p;
    const int r = f >> 3, sub = f & 7;
    const int hh = r >> 6, rr = r & 63, jj = rr >> 3, gg = rr & 7;
    const long long tokn = static_cast<long long>(b) * 8 + jj;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + tokn * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0] * inv, x[1] * inv)) |
                        (static_cast<uint32_t>(f2_e4m3x2(x[2] * inv, x[3] * inv)) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4] * inv, x[5] * inv)) |
                        (static_cast<uint32_t>(f2_e4m3x2(x[6] * inv, x[7] * inv)) << 16);
    const int byte = 64 * hh + 8 * sub;
    *reinterpret_cast<uint2*>(qt + rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15)) = make_uint2(lo, hi);
  }
  fence_async_smem();
  __syncthreads();

  const float scale = scale_log2 * ksp[0];
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int vtok = tw >> 1, vhalf = tw & 1;
  uint32_t pa[4][4];
  // Descriptors built once; the encoded start address (bits 0-13, 16-byte units) is advanced by adds.
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint64_t vd0 = gdesc(su32(vh) + wg * 2 * 8192, 1024);
  const int vsrc0 = vtok * 128 + (((4 * wg + 2 * vhalf) ^ (vtok & 7)) << 4);
  const int vsrc1 = vtok * 128 + (((4 * wg + 2 * vhalf + 1) ^ (vtok & 7)) << 4);

#pragma unroll 1
  for (int j = 0; j < ntiles; ++j) {
    cp_wait<DEPTH - 2>();
    fence_async_smem();
    __syncthreads();
    issue_data(j + DEPTH - 1);
    issue_idx(j + 2 * DEPTH - 1);
    cp_commit();
    const uint8_t* Ks = ring + (j % DEPTH) * STAGE;
    const uint8_t* Vs = Ks + TN * 128;
    uint8_t* vhw = vh + (wg * 2 + (j & 1)) * 8192;   // double-buffered: PV(j-1) may still read the other
    // S = Q K^T (this head: k-steps at bytes 64 * wg and + 32 of each 128-byte row), issued first so the
    // tensor cores run while this warpgroup converts its V tile.
    float sc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sc[i] = 0.f;
    const uint64_t kd = kd0 + static_cast<uint64_t>((j % DEPTH) * (STAGE >> 4));
    wg_fence();
    wg_qk(sc, qd, kd, 0);
    wg_qk(sc, qd + 2, kd + 2, 1);
    wg_commit();
    // This head's V tile -> f16 [tok][64 d] (128-byte rows, chunk ^ (tok & 7)).
    {
      const uint4 va = *reinterpret_cast<const uint4*>(Vs + vsrc0);
      const uint4 vb = *reinterpret_cast<const uint4*>(Vs + vsrc1);
      const uint32_t w[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 hv = make_uint4(e4m3x2_h2(w[2 * k]), e4m3x2_h2(w[2 * k] >> 16), e4m3x2_h2(w[2 * k + 1]),
                                    e4m3x2_h2(w[2 * k + 1] >> 16));
        *reinterpret_cast<uint4*>(vhw + vtok * 128 + (((4 * vhalf + k) ^ (vtok & 7)) << 4)) = hv;
      }
      fence_async_smem();
    }
    wg_wait<0>();   // QK(j), and PV(j-1) before it: o and the P registers are free again
    const int tbase = start + j * TN;
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    if (tbase + TN > end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    float a0, a1;
    if (softmax_rows_sc<16>(v0, v1, scale, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      pa[kk][0] = pack_h2(v0[4 * kk], v0[4 * kk + 1]);
      pa[kk][1] = pack_h2(v1[4 * kk], v1[4 * kk + 1]);
      pa[kk][2] = pack_h2(v0[4 * kk + 2], v0[4 * kk + 3]);
      pa[kk][3] = pack_h2(v1[4 * kk + 2], v1[4 * kk + 3]);
    }
    bar_named(1 + wg, 128);   // this head's f16 V tile is complete
    wg_fence();
    const uint64_t vd = vd0 + static_cast<uint64_t>((j & 1) * (8192 >> 4));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wg_pv(o, pa[kk], vd + kk * (2048 >> 4));
    wg_commit();   // PV(j) completes under the next tile's barrier, copies and V conversion
  }
  wg_wait<0>();
  cp_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const int grp = b * hkv + h0 + wg;
  const long long sr0 = (static_cast<long long>(grp) * ns + s) * R + 16 * wl + g;
  const long long sr1 = sr0 + 8;
  if (t == 0) {
    m_part[sr0] = m0; l_part[sr0] = l0;
    m_part[sr1] = m1; l_part[sr1] = l1;
  }
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int d = 8 * nt + 2 * t;
    *reinterpret_cast<float2*>(o_part + sr0 * HD + d) = make_float2(o[4 * nt], o[4 * nt + 1]);
    *reinterpret_cast<float2*>(o_part + sr1 * HD + d) = make_float2(o[4 * nt + 2], o[4 * nt + 3]);
  }
}

template <int DEPTH>
constexpr size_t ver_smem() {
  return static_cast<size_t>(DEPTH) * TN * 256 + 4 * 8192 + 8192 + 2 * DEPTH * TN * 4 + 1024;
}

// ---- v29: FP8 P@V (FA3's FP8 scheme) ----
// Four floats -> four E4M3 bytes (a in the lowest byte), round to nearest, saturating at +-448.
__device__ __forceinline__ uint32_t f4_e4m3(float a, float b, float c, float d) {
  return static_cast<uint32_t>(f2_e4m3x2(a, b)) | (static_cast<uint32_t>(f2_e4m3x2(c, d)) << 16);
}
__device__ __forceinline__ void ldsm_x4_tm(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// O += P Vt for one warpgroup: wgmma m64n64k32 E4M3 x E4M3 -> f32, A (P, E4M3) from registers, B (Vt,
// K-major E4M3) from a shared-memory descriptor. FP8 wgmma has no transpose: both operands are K-major.
__device__ __forceinline__ void wg_pv8(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

// Online softmax for FP8 P (FA3 softmax.h, Max_offset): as softmax_rows_sc, but p = 2^(v * scale - (m - OFF))
// with OFF = 8 - SLACK, and the running max moves whenever a row's tile max exceeds it by more than SLACK
// (warp-uniform decision; SLACK 0 = FA3's strict update). Saturation bound: after the update every row of
// the warp has x <= m + SLACK (rows that moved have x <= m), so p <= 2^(SLACK + OFF) = 2^8 = 256 < 448, the
// E4M3 maximum: cvt.rn.satfinite never clips (ex2.approx's 2^-22 relative error rounds back to 256). The row
// sums l take the unrounded FP32 p, as FA3. m, l and the output share the reference max m - OFF.
template <int NV, int SLACK>
__device__ __forceinline__ bool softmax_rows_f8(float (&v0)[NV], float (&v1)[NV], float scale, float& m0, float& m1,
                                                float& l0, float& l1, float& a0, float& a1) {
  static_assert(SLACK >= 0 && SLACK <= 8, "offset 8 - SLACK must stay >= 0 and p <= 2^8");
  constexpr float OFF = 8.f - SLACK;
  float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    x0 = fmaxf(x0, v0[i]);
    x1 = fmaxf(x1, v1[i]);
  }
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
  x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
  x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
  x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
  x0 *= scale;
  x1 *= scale;
  const bool need = __any_sync(0xffffffffu, (x0 > m0 + static_cast<float>(SLACK)) || (x1 > m1 + static_cast<float>(SLACK)));
  a0 = a1 = 1.f;
  if (need) {
    const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
    const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
    a0 = ex2(m0 - u0);
    a1 = ex2(m1 - u1);
    m0 = n0;
    m1 = n1;
    l0 *= a0;
    l1 *= a1;
  }
  const float u0 = m0 == -INFINITY ? 0.f : m0 - OFF, u1 = m1 == -INFINITY ? 0.f : m1 - OFF;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    v0[i] = ex2(fmaf(v0[i], scale, -u0));
    v1[i] = ex2(fmaf(v1[i], scale, -u1));
    s0 += v0[i];
    s1 += v1[i];
  }
  l0 += s0;
  l1 += s1;
  return need;
}

// attn_ver_kernel with P@V in FP8 (FA3's FP8 forward):
// - P: the QK accumulator holds row g's tokens {8nt + 2t, 8nt + 2t + 1}; the E4M3 A fragment of k-step kb wants
//   logical k 4t..4t+3 (reg 0 / 1, rows g / g+8) and 16+4t.. (reg 2 / 3). Logical k 4t+i (+16) is mapped to token
//   32kb + 2t + (i & 1) + 8 (i >> 1) (+16), which makes each A register four consecutive accumulator values
//   (FA3 permute_Cregs_fp8: register renaming only, no shuffles).
// - V: each warpgroup transposes its head's [64 tok][64 d] E4M3 tile from the ring (2x ldmatrix.x4.trans b16,
//   8 byte_perm 0x6420 / 0x7531, 2x stmatrix.x4, FA3 transpose_V) into Vt: 64 rows of 128 bytes, SW128, row
//   p(d) = (d & 48) | (d & 1) << 3 | (d >> 1) & 7 (so every stmatrix phase is bank-conflict free), bytes
//   64 * (j & 1) + logical k (double-buffered in the two row halves; PV(j-1) may still read the other half).
//   The output column n of the PV accumulator is head dim d = (n & 48) | (n >> 3) & 1 | (n & 7) << 1, which makes
//   each thread's row values 16c + 4t + 0..3 contiguous: float4 stores.
// - Published max = m - OFF, so (m, l, o) stay in v21's convention (l, o sums of 2^(x - m_pub)).
// SLACK: see softmax_rows_f8 (0 = strict FA3 update with offset 8).
template <int DEPTH, bool P1, int SLACK>
__global__ void __launch_bounds__(256, 2)
attn_ver8_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                 const int* __restrict__ pt, long long spt, int page, const uint8_t* __restrict__ kc,
                 const uint8_t* __restrict__ vc, int hkv, const float* __restrict__ ksp, float scale_log2,
                 int ns, float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part) {
  constexpr int NT = 256;
  constexpr int STAGE = TN * 256;
  constexpr int R = 64;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;                                    // [DEPTH][K 8 KB | V 8 KB]
  uint8_t* vt = smem + DEPTH * STAGE;                      // [2 heads][64 rows p(d)][128 B] E4M3, SW128
  uint8_t* qt = vt + 2 * 8192;                             // [64 rows][128 B] E4M3, both heads, swizzled
  int* idxr = reinterpret_cast<int*>(qt + 8192);           // [2 * DEPTH][TN]

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
  const int s = blockIdx.x, pair = blockIdx.y, npair = hkv >> 1;
  const int b = pair / npair, h0 = (pair % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + ns - 1) / ns;
  chunk = (chunk + TN - 1) / TN * TN;
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TN - 1) / TN : 0;
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int x) {
    if (tid < TN) {
      const int tt = start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < end);
      cp4(su32(idxr + (x % (2 * DEPTH)) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles) {
      const int* ix = idxr + (x % (2 * DEPTH)) * TN;
      const uint32_t st = su32(ring + (x % DEPTH) * STAGE);
      const int cl = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = (tid >> 3) + 32 * i;
        const int tt = start + x * TN + tok;
        const bool ok = tt < end;
        const long long row = P1 ? static_cast<long long>(ix[tok])
                                 : static_cast<long long>(ix[tok]) * page + (tt % page);
        const long long off = ok ? row * rowb + h0 * HD + cl * 16 : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kc + off, ok ? 16u : 0u);
        cp16(dst + TN * 128, vc + off, ok ? 16u : 0u);
      }
    }
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch
#pragma unroll 1
  for (int x = 0; x < DEPTH; ++x) issue_idx(x);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  // First tiles' K/V (cache reads may precede the PDL wait), then wait for qkv.
#pragma unroll 1
  for (int k = 0; k < DEPTH - 1; ++k) {
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  // Queries: 128 rows (head hh, row rr = j * 8 + g'), RMSNorm then E4M3, into qt[rr][64 * hh + d].
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int f = tid + NT * p;
    const int r = f >> 3, sub = f & 7;
    const int hh = r >> 6, rr = r & 63, jj = rr >> 3, gg = rr & 7;
    const long long tokn = static_cast<long long>(b) * 8 + jj;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + tokn * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0] * inv, x[1] * inv)) |
                        (static_cast<uint32_t>(f2_e4m3x2(x[2] * inv, x[3] * inv)) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4] * inv, x[5] * inv)) |
                        (static_cast<uint32_t>(f2_e4m3x2(x[6] * inv, x[7] * inv)) << 16);
    const int byte = 64 * hh + 8 * sub;
    *reinterpret_cast<uint2*>(qt + rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15)) = make_uint2(lo, hi);
  }
  fence_async_smem();
  __syncthreads();

  const float scale = scale_log2 * ksp[0];
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  uint32_t pa[2][4];   // P (E4M3) A fragments of the two k32 steps; live until PV(j) has been waited for
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint64_t vd0 = gdesc(su32(vt) + wg * 8192, 1024);
  // V transpose, lane-constant parts. ldmatrix.x4.trans #q: lane L addresses token 32q + L of chunk 4wg + wl
  // (matrices: tokens 32q + 0-7, 8-15, 16-23, 24-31; 16 bytes = this warp's 16 head dims).
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  // stmatrix.x4 #q: lane L addresses Vt row p = 16wl + (L & 15), 16-byte chunk 4 (j & 1) + 2q + (L >> 4).
  const int prow = 16 * wl + (lane & 15);
  const uint32_t sdst = su32(vt) + wg * 8192 + prow * 128;

#pragma unroll 1
  for (int j = 0; j < ntiles; ++j) {
    cp_wait<DEPTH - 2>();
    fence_async_smem();
    __syncthreads();
    issue_data(j + DEPTH - 1);
    issue_idx(j + 2 * DEPTH - 1);
    cp_commit();
    const uint32_t Vs = su32(ring + (j % DEPTH) * STAGE + TN * 128);
    float sc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sc[i] = 0.f;
    const uint64_t kd = kd0 + static_cast<uint64_t>((j % DEPTH) * (STAGE >> 4));
    wg_fence();
    wg_qk(sc, qd, kd, 0);
    wg_qk(sc, qd + 2, kd + 2, 1);
    wg_commit();
    // This head's V tile -> Vt half (j & 1), while QK(j) runs.
    {
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * (j & 1) + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
      fence_async_smem();
    }
    wg_wait<0>();   // QK(j), and PV(j-1) before it: o and the P registers are free again
    const int tbase = start + j * TN;
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    if (tbase + TN > end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    float a0, a1;
    if (softmax_rows_f8<16, SLACK>(v0, v1, scale, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
      }
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      pa[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
      pa[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
      pa[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
      pa[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
    }
    bar_named(1 + wg, 128);   // this head's Vt half is complete (all four warps' stmatrix, fenced)
    wg_fence();
    const uint64_t vd = vd0 + static_cast<uint64_t>((j & 1) * (64 >> 4));
    wg_pv8(o, pa[0], vd);
    wg_pv8(o, pa[1], vd + (32 >> 4));
    wg_commit();   // PV(j) completes under the next tile's barrier, copies and V transpose
  }
  wg_wait<0>();
  cp_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr float OFF = 8.f - SLACK;
  const int grp = b * hkv + h0 + wg;
  const long long sr0 = (static_cast<long long>(grp) * ns + s) * R + 16 * wl + g;
  const long long sr1 = sr0 + 8;
  if (t == 0) {
    m_part[sr0] = m0 - OFF; l_part[sr0] = l0;   // -inf stays -inf (empty slice)
    m_part[sr1] = m1 - OFF; l_part[sr1] = l1;
  }
  // Accumulator column n = 8nt + 2t + i is head dim 16 (nt >> 1) + 4t + 2i + (nt & 1).
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float4*>(o_part + sr0 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c], o[8 * c + 4], o[8 * c + 1], o[8 * c + 5]);
    *reinterpret_cast<float4*>(o_part + sr1 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c + 2], o[8 * c + 6], o[8 * c + 3], o[8 * c + 7]);
  }
}

template <int DEPTH>
constexpr size_t ver8_smem() {
  return static_cast<size_t>(DEPTH) * TN * 256 + 2 * 8192 + 8192 + 2 * DEPTH * TN * 4 + 1024;
}

}  // namespace okca
"""

_ATTN_HOST = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <bool DEC, int DEPTH>
static void launch_part(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                        torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& o_part, torch::Tensor& m_part,
                        torch::Tensor& l_part, int64_t L, int64_t hkv, int64_t page, int64_t ns, double scale_log2) {
  constexpr size_t smem = okca::part_smem<DEC, DEPTH>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_part_kernel<DEC, DEPTH>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  okca::attn_part_kernel<DEC, DEPTH><<<grid, DEC ? 128 : 256, smem, stream>>>(
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
      static_cast<int>(L), o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>());
}

// Programmatic dependent launch: the kernel may start while the previous one finishes; it executes
// griddepcontrol.wait before reading that kernel's output.
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

template <int DW, bool P1>
static void launch_dec(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                       torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& o_part, torch::Tensor& m_part,
                       torch::Tensor& l_part, int64_t hkv, int64_t page, int64_t ns, double scale_log2) {
  constexpr size_t smem = okca::dec_smem<DW>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_dec_kernel<DW, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_dec_kernel<DW, P1>, grid, dim3(128), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
      o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>());
}

template <int DEPTH, bool P1>
static void launch_ver(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                       torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& o_part, torch::Tensor& m_part,
                       torch::Tensor& l_part, int64_t hkv, int64_t page, int64_t ns, double scale_log2) {
  constexpr size_t smem = okca::ver_smem<DEPTH>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_ver_kernel<DEPTH, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_ver_kernel<DEPTH, P1>, grid, dim3(256), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
      o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>());
}

template <int DEPTH, bool P1, int SLACK>
static void launch_ver8(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                        torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& o_part, torch::Tensor& m_part,
                        torch::Tensor& l_part, int64_t hkv, int64_t page, int64_t ns, double scale_log2) {
  constexpr size_t smem = okca::ver8_smem<DEPTH>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_ver8_kernel<DEPTH, P1, SLACK>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_ver8_kernel<DEPTH, P1, SLACK>, grid, dim3(256), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
      o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>());
}

void attn_partials(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
                   torch::Tensor ks, torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, int64_t L,
                   int64_t hkv, int64_t page, int64_t ns, double scale_log2, int64_t depth) {
#define OKCA_LAUNCH(DEC, DP) launch_part<DEC, DP>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, L, hkv, page, ns, scale_log2)
  // v29 FP8-PV verify kernel: depth 30 + DEPTH (strict max, offset 8), 40 + DEPTH (slack 2, offset 6).
  // The production build instantiates 34 only; the bench build (-DOKCA_BENCH_VARIANTS) adds 33 / 35 / 44.
#define OKCA_VER8(DP, SL) do { if (page == 1) launch_ver8<DP, true, SL>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, hkv, page, ns, scale_log2); \
                               else launch_ver8<DP, false, SL>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, hkv, page, ns, scale_log2); } while (0)
  if (L == 8 && depth >= 30) {
#ifdef OKCA_BENCH_VARIANTS
    if (depth == 33) OKCA_VER8(3, 0); else if (depth == 35) OKCA_VER8(5, 0); else if (depth == 44) OKCA_VER8(4, 2); else
#endif
    OKCA_VER8(4, 0);
#undef OKCA_VER8
  } else if (L == 8 && depth >= 20) {
#define OKCA_VER(DP) do { if (page == 1) launch_ver<DP, true>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, hkv, page, ns, scale_log2); \
                          else launch_ver<DP, false>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, hkv, page, ns, scale_log2); } while (0)
    if (depth == 23) OKCA_VER(3); else if (depth == 25) OKCA_VER(5); else OKCA_VER(4);
#undef OKCA_VER
  } else if (L == 1 && depth >= 10) {
#define OKCA_DEC(DW) do { if (page == 1) launch_dec<DW, true>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, hkv, page, ns, scale_log2); \
                          else launch_dec<DW, false>(qkv, seq_lens, pt, kc, vc, ks, o_part, m_part, l_part, hkv, page, ns, scale_log2); } while (0)
    if (depth == 13) OKCA_DEC(3); else if (depth == 14) OKCA_DEC(4); else OKCA_DEC(6);
#undef OKCA_DEC
  } else if (L == 1) {
    if (depth == 3) OKCA_LAUNCH(true, 3); else if (depth == 5) OKCA_LAUNCH(true, 5); else OKCA_LAUNCH(true, 4);
  } else {
    if (depth == 3) OKCA_LAUNCH(false, 3); else if (depth == 5) OKCA_LAUNCH(false, 5); else OKCA_LAUNCH(false, 4);
  }
#undef OKCA_LAUNCH
}
"""

_ATTN_CPP = r"""
void attn_partials(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
                   torch::Tensor ks, torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, int64_t L,
                   int64_t hkv, int64_t page, int64_t ns, double scale_log2, int64_t depth);
void attn_v31b(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part,
               torch::Tensor cnt, torch::Tensor loc, torch::Tensor out, int64_t hkv, int64_t page, int64_t ns,
               int64_t nsl, double scale_log2, int64_t code);
void attn_set_dbg(int64_t v);
"""


# --------------------------------------------------------------------- v32: the T <= 8 path (CUDA)
_B1_CUDA = r"""
namespace okca {

// ================================================================================================================
// v32 / v35: T <= 8 (batch 1 decode / verify, batch 2-8 decode) and sliding layers as ONE launch. CTA = (slice s of
// the cached keys, KV-head pair hp, request b): blockIdx = (s, hp, b), pair = b * hkv / 2 + hp. Rows of a pair:
// r = hh * 8L + j * 8 + g (head 2 hp + hh, block token j, query head g of the group), R = 16 L. The phases are
// force-inlined __device__ functions of (work item, context):
//   b1_item_predict / b1_item_resolve   slice bounds from shapes (seq = capl), checked against seq_lens
//   (kernel prologue)                   page-table entries at entry; a.npre K/V tiles before griddepcontrol.wait
//   b1_load_q / b1_finish_q             QK-norm, RoPE, E4M3 queries; v35: their loads are the first after the wait,
//                                       then the remaining K/V tiles are issued
//   b1_load_newkv / b1_finish_newkv     the block's new keys / values, built and stored once (slice 0)
//   (kernel main loop)                  QK^T, online softmax, P V over the slice
//   partial                             v35: o / l in fp16 (normalized), m and l in fp32
//   global merge (mode bit CLUSTER off) b1_arrive (acq_rel ticket, hang-guarded wait), b1_merge_g (the rows'
//                                       partials staged from L2), b1_merge_done (self-cleaning counters)
//   cluster merge (CLUSTER on, v35)     the pair's ns <= 16 CTAs are one thread-block cluster: each keeps its
//                                       partial in shared memory; after a cluster barrier CTA rank c merges rows
//                                       c R / ns .. from every peer's partial and slice 0's new keys / values through
//                                       distributed shared memory (no partials in global memory, no counters)
//   b1_merge_core                       v35: two phases (the row max over every slot, then w = l 2^(m - max) and
//                                       w o as independent terms), the block's new tokens, o-norm x sigmoid(gate);
//                                       mode bit UNROLL picks unrolled loops over the rolled ones at run time
// Global partials: o [pairs][R][ns][64] fp16 (o / l), m / l [pairs][R][nsp] fp32 (max in the log2 domain with the
// scale included). Only kernel inputs (seq_lens, page_table, cache_loc, the caches) ever form addresses.
// ================================================================================================================

constexpr int B1_NSTAMP = 16;
// Lab-only phase skips (B1Args::flags; read only in OKCB1_LAB builds). Timing diagnostics: outputs are garbage
// except with B1F_NO_SPEC.
constexpr int B1F_NO_KV = 1;      // no K/V copies (the loop computes on stale shared memory)
constexpr int B1F_NO_MMA = 2;     // no QK^T / softmax / P V in the main loop
constexpr int B1F_NO_MERGE = 4;   // mergers skip the slot reduction (they still stage, finish and reset)
constexpr int B1F_NO_SPEC = 8;    // no slice prediction: page-table entries only after seq_lens lands
constexpr int B1F_NO_NEWKV = 16;  // slice 0 skips building / storing the new keys and values
constexpr int B1F_FLAT_PT = 32;   // no page-table reads: cache row = position (valid rows, wrong keys)
// v35 run-time modes (B1Args::mode)
constexpr int B1M_CLUSTER = 1;    // the pair's CTAs are one cluster and merge through distributed shared memory
constexpr int B1M_UNROLL = 2;     // the merge's loops unrolled (else rolled: compact cold code)

#ifdef OKCB1_LAB
#define B1_STAMP(k) do { if (stm != nullptr && threadIdx.x == 0) stm[k] = clock64(); } while (0)
#else
#define B1_STAMP(k) do { } while (0)
#endif

struct B1Args {
  const uint16_t* qkv;   // [T][18 hkv 64] bf16: q (8 hkv) | k | v | gate (8 hkv)
  long long sq;          // qkv row stride (elements)
  const int* seq_lens;   // [B]
  const int* pt;         // [B][max_pages]
  long long spt;         // page-table row stride
  int page;
  uint8_t* kc;           // [rows][hkv][64] E4M3 (bytes)
  uint8_t* vc;
  int hkv;
  const float* ksp;      // k_scale, v_scale (device scalars)
  const float* vsp;
  const long long* loc;  // cache_loc [T]
  const float* freq;     // RoPE inverse frequencies [32], or null (no RoPE)
  float scale_log2;      // sm_scale * qk_scale_factor * log2(e)
  int ns;                // slices per pair (gridDim.x; the cluster size with B1M_CLUSTER)
  int nsp;               // ns rounded up to 4: the m / l row pitch
  int chunk;             // tokens per slice, from shapes
  int capl;              // longest cached length the page table holds: max_pages * page - L
  int nm;                // global merge: mergers per pair, a power of 2 dividing R, <= ns
  int window;            // sliding window (0: full attention)
  int npre;              // v35: K/V tiles issued before griddepcontrol.wait (the others after the query loads)
  int mode;              // v35: B1M_* bits
  uint16_t* o_part;      // global merge: fp16 o / l
  float* m_part;
  float* l_part;
  int* cnt;              // [pairs][2]: arrivals, finished merges (zero between launches)
  int* err;              // sticky error word: 1 a merger's wait timed out, 2 a corrupt ticket
  uint16_t* out;         // [T][8 hkv 64] bf16
  long long* stamps;     // lab: [grid][B1_NSTAMP] or null
  int flags;             // lab: B1F_* phase skips
  long long timeout_ns;  // hang guard of the mergers' waits
};

__device__ __forceinline__ unsigned long long b1_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
__device__ __forceinline__ int b1_smid() {
  int s;
  asm volatile("mov.u32 %0, %%smid;\n" : "=r"(s));
  return s;
}
__device__ __forceinline__ int b1_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int b1_ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int b1_atom_add(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void b1_fence() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
__device__ __forceinline__ void b1_prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ int b1_lg2(int x) { return 31 - __clz(x); }   // x a power of 2
// ---- v35: thread-block cluster primitives (sm_90). Arrive has release and wait acquire semantics (the defaults).
__device__ __forceinline__ int b1_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return static_cast<int>(r);
}
__device__ __forceinline__ void b1_cl_arrive() { asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory"); }
// No ordering: the final barrier only keeps every CTA's shared memory alive while its peers read it (their reads have
// returned: the values feed the shuffles that precede the arrive), so it skips the release's MEMBAR.GPU.
__device__ __forceinline__ void b1_cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void b1_cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
// The shared::cluster address of this CTA's shared address a in the cluster's CTA rank.
__device__ __forceinline__ uint32_t b1_mapa(uint32_t a, int rank) {
  uint32_t d;
  asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
__device__ __forceinline__ float b1_ldc_f32(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 b1_ldc_v2(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared::cluster.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 b1_ldc_v4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Four E4M3 bytes (lowest first) to floats (exact).
__device__ __forceinline__ void b1_e4m3x4(uint32_t w, float (&f)[4]) {
  const uint32_t lo = e4m3x2_h2(w & 0xffffu), hi = e4m3x2_h2(w >> 16);
  const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
__device__ __forceinline__ void b1_e4m3x8(uint2 w, float (&f)[8]) {
  float a[4], b[4];
  b1_e4m3x4(w.x, a);
  b1_e4m3x4(w.y, b);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    f[e] = a[e];
    f[4 + e] = b[e];
  }
}
// Eight fp16 (lowest first) to floats; eight floats x s to fp16 (round to nearest).
__device__ __forceinline__ void b1_h8(uint4 w, float (&f)[8]) {
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&u[e]));
    f[2 * e] = x.x;
    f[2 * e + 1] = x.y;
  }
}
__device__ __forceinline__ uint4 b1_pack_h8(const float (&x)[8], float s) {
  return make_uint4(pack_h2(x[0] * s, x[1] * s), pack_h2(x[2] * s, x[3] * s), pack_h2(x[4] * s, x[5] * s),
                    pack_h2(x[6] * s, x[7] * s));
}
__device__ __forceinline__ uint32_t b1_bf16(float x) {   // round to nearest even
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
// Interleaved RoPE on head dims d0 .. d0 + 7 (pairs (2i, 2i + 1) rotate by pos * freq[d0 / 2 + i]; fr = those four
// frequencies): the fp32 angle as the reference rounds it, reduced to [-pi, pi] in fp64, then the fast sin / cos.
__device__ __forceinline__ void b1_rope8(float (&x)[8], float pos, const float4 fr) {
  const float fq[4] = {fr.x, fr.y, fr.z, fr.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float ang = pos * fq[i];
    const double ad = static_cast<double>(ang);
    const double k = static_cast<double>(static_cast<long long>(ad * 0.15915494309189535 + 0.5));
    const float r = static_cast<float>(ad - k * 6.283185307179586);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float e = x[2 * i], o = x[2 * i + 1];
    x[2 * i] = e * cs - o * sn;
    x[2 * i + 1] = e * sn + o * cs;
  }
}
// Byte offset of pair row pr, dims d .. d + 3, in the staged E4M3 queries: q_len 1 [16][64] linear; q_len 8 [64][128]
// (both heads per 128-byte row, 16-byte chunks XOR row & 7: the wgmma SW128 layout).
template <int L>
__device__ __forceinline__ int b1_q8_off(int pr, int d) {
  if (L == 1) return pr * HD + d;
  const int hh = pr >> 6, rr = pr & 63, byte = 64 * hh + d;
  return rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15);
}

// ---- work item: (request b, KV-head pair hp, slice s) and its cached keys [start, end); pair = b * (hkv / 2) + hp
struct B1Item {
  int pair, b, h0, s;
  int seq, lo, start, end;
  int hit;   // 1: the shape-predicted slice held
};

// Bounds predicted from shapes alone (seq = capl), so the page-table entries can load alongside seq_lens.
__device__ __forceinline__ B1Item b1_item_predict(const B1Args& a, int b, int hp, int s) {
  B1Item it;
  it.pair = b * (a.hkv >> 1) + hp;
  it.b = b;
  it.h0 = 2 * hp;
  it.s = s;
  it.seq = a.capl;
  it.lo = a.window > 0 ? max(a.capl - a.window + 1, 0) : 0;
  it.start = it.lo + s * a.chunk;
  it.end = max(min(it.start + a.chunk, a.capl), it.start);
  it.hit = 1;
  return it;
}

// With the real cached length: keep the predicted bounds when the window start matches (batch 1 at page 1; every
// full layer), else re-slice [lo, seq) over the same ns slices in granules of G tokens. One request per CTA, so the
// outcome is CTA-uniform.
template <int G>
__device__ __forceinline__ void b1_item_resolve(const B1Args& a, B1Item& it, int seq) {
  seq = min(seq, a.capl);   // the inputs guarantee seq <= capl; never index past the page table if they did not
  const int lo = a.window > 0 ? max(seq - a.window + 1, 0) : 0;
  if (lo == it.lo && seq <= a.capl) {
    it.end = max(min(it.end, seq), it.start);
    it.hit = 1;
  } else {
    int ch = (seq - lo + a.ns - 1) / a.ns;
    ch = max((ch + G - 1) / G * G, a.chunk);
    it.lo = lo;
    it.start = lo + it.s * ch;
    it.end = max(min(it.start + ch, seq), it.start);
    it.hit = 0;
  }
  it.seq = seq;
}

// ---- queries: 16 L rows x 8 pieces of 8 dims (NP = 128 L pieces). Thread tid takes pieces (tid + NT k) mod NP; with
// NT > NP the extra warps duplicate pieces and do not store, so every warp runs the shuffles unconditionally (no
// convergence scaffolding). v35: the raw loads are the first memory operations after griddepcontrol.wait.
template <int L, int NT>
struct B1Q {
  static constexpr int NP = 16 * L * 8;
  static constexpr int PER = NP >= NT ? NP / NT : 1;
};
template <int L, int NT>
__device__ __forceinline__ void b1_load_q(const B1Args& a, const B1Item& it, int tid, uint4 (&raw)[B1Q<L, NT>::PER]) {
  constexpr int NP = B1Q<L, NT>::NP;
#pragma unroll
  for (int k = 0; k < B1Q<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const int r = f >> 3, sub = f & 7;
    const int hh = r / (8 * L), rr = r - hh * 8 * L, j = rr >> 3, gg = rr & 7;
    const long long tok = static_cast<long long>(it.b) * L + j;
    raw[k] = *reinterpret_cast<const uint4*>(a.qkv + tok * a.sq + ((it.h0 + hh) * GQ + gg) * HD + sub * 8);
  }
}
// RMSNorm (eps 1e-5), RoPE at position seq + j, E4M3, to q8 + b1_q8_off<L>(r, d). A row's 8 pieces are 8 consecutive
// lanes; every piece of thread tid has sub = tid & 7, so fr (v35: b1_freq4, loaded early) holds its frequencies.
template <int L, int NT>
__device__ __forceinline__ void b1_finish_q(const B1Args& a, const B1Item& it, int tid,
                                            const uint4 (&raw)[B1Q<L, NT>::PER], uint8_t* q8, const float4 fr) {
  constexpr int NP = B1Q<L, NT>::NP, PER = B1Q<L, NT>::PER;
  // Rolled (cold code: one copy of the RoPE math); the hoisted raw loads are picked by selects, not by indexing.
#pragma unroll 1
  for (int k = 0; k < PER; ++k) {
    uint4 cur = raw[0];
#pragma unroll
    for (int u = 1; u < PER; ++u)
      if (k == u) cur = raw[u];
    const int f = (tid + NT * k) & (NP - 1);
    const int r = f >> 3, sub = f & 7;
    const int j = (r % (8 * L)) >> 3;
    float x[8];
    const uint32_t w[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    if (a.freq != nullptr) b1_rope8(x, static_cast<float>(it.seq + j), fr);
    const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
    if (NP >= NT || tid < NP) *reinterpret_cast<uint2*>(q8 + b1_q8_off<L>(r, sub * 8)) = make_uint2(lo, hi);
  }
}

// v35: the RoPE frequencies of thread tid's pieces (dims (tid & 7) * 8 ..), loaded before the PDL wait and the K/V
// copies (the buffer is not the previous kernel's output; loaded after the wait they queued behind the copies).
__device__ __forceinline__ float4 b1_freq4(const B1Args& a, int tid) {
  return a.freq != nullptr ? *reinterpret_cast<const float4*>(a.freq + (tid & 7) * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
}

// ---- the block's new keys and values of the pair's two heads, built once (slice 0): (k / v) x head x token x piece,
// NP = 32 L pieces, distributed as the queries.
template <int L, int NT>
struct B1N {
  static constexpr int NP = 2 * 2 * L * 8;
  static constexpr int PER = NP >= NT ? NP / NT : 1;
};
template <int L, int NT>
__device__ __forceinline__ void b1_load_newkv(const B1Args& a, const B1Item& it, int tid,
                                              uint4 (&raw)[B1N<L, NT>::PER]) {
  constexpr int NP = B1N<L, NT>::NP;
#pragma unroll
  for (int k = 0; k < B1N<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const bool isv = f >= NP / 2;
    const int fl = f & (NP / 2 - 1);
    const int row = fl >> 3, sub = fl & 7, hh = row / L, i = row - hh * L;
    const long long tok = static_cast<long long>(it.b) * L + i;
    raw[k] = *reinterpret_cast<const uint4*>(a.qkv + tok * a.sq + (8 * a.hkv + (isv ? a.hkv : 0) + it.h0 + hh) * HD + sub * 8);
  }
}
// Keys: RMSNorm, RoPE at seq + i, x 1 / k_scale; values: x 1 / v_scale (iks / ivs: exact for power-of-2 scales);
// E4M3 (satfinite), stored at the step's cache rows, and (v35) into nkv [k / v][head][token][64] in this CTA's shared
// memory, where the cluster merge reads them.
template <int L, int NT>
__device__ __forceinline__ void b1_finish_newkv(const B1Args& a, const B1Item& it, int tid,
                                                const uint4 (&raw)[B1N<L, NT>::PER], float iks, float ivs,
                                                uint8_t* nkv, const float4 fr) {
  constexpr int NP = B1N<L, NT>::NP;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
#pragma unroll
  for (int k = 0; k < B1N<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const bool isv = f >= NP / 2;
    const int fl = f & (NP / 2 - 1);
    const int row = fl >> 3, sub = fl & 7, hh = row / L, i = row - hh * L;
    const long long tok = static_cast<long long>(it.b) * L + i;
    float x[8];
    const uint32_t w[4] = {raw[k].x, raw[k].y, raw[k].z, raw[k].w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[2 * e] = bf16f(w[e] & 0xffffu);
      x[2 * e + 1] = bf16f(w[e] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = isv ? ivs : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= inv;
    if (!isv) {
      if (a.freq != nullptr) b1_rope8(x, static_cast<float>(it.seq + i), fr);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= iks;
    }
    const uint32_t w0 = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
    const long long off = a.loc[tok] * rowb + (it.h0 + hh) * HD + sub * 8;
    if (NP >= NT || tid < NP) {
      *reinterpret_cast<uint2*>((isv ? a.vc : a.kc) + off) = make_uint2(w0, w1);
      *reinterpret_cast<uint2*>(nkv + (isv ? 2 * L * HD : 0) + (hh * L + i) * HD + sub * 8) = make_uint2(w0, w1);
    }
  }
}

// The pair's gate rows (read later by whichever CTAs merge) into L2: one 128-byte line per row.
template <int L>
__device__ __forceinline__ void b1_prefetch_gate(const B1Args& a, const B1Item& it, int tid) {
  if (tid < 16 * L) {
    const int hh = tid / (8 * L), rr = tid - hh * 8 * L, j = rr >> 3, gg = rr & 7;
    const long long tok = static_cast<long long>(it.b) * L + j;
    b1_prefetch_l2(a.qkv + tok * a.sq + 10 * a.hkv * HD + ((it.h0 + hh) * GQ + gg) * HD);
  }
}

// ---- arrival, hang guard, reset (global merge)
// Poll until *c >= target. Returns 0 on a timeout (sets err) or when another CTA has already set err.
__device__ __forceinline__ int b1_wait_ge(const int* c, int target, int* err, long long timeout_ns) {
  const unsigned long long t0 = b1_gtime();
  for (unsigned n = 0;; ++n) {
    if (b1_ld_acquire(c) >= target) return 1;
    if ((n & 7u) == 7u) {
      if (b1_ld_relaxed(err) != 0) return 0;
      if (static_cast<long long>(b1_gtime() - t0) > timeout_ns) {
        atomicOr(err, 1);
        return 0;
      }
    }
  }
}

// Every thread's partial stores (and slice 0's cache stores) precede the CTA's acq_rel ticket on the pair's arrival
// counter. The last nm arrivers merge. With nm == 1 the last one goes ahead and resets the counter at once (no CTA
// reads it again in this launch). With nm > 1 each waits, hang-guarded, for the remaining arrivals; at most nm <= 128
// CTAs ever wait, fewer than the grid's resident slots, and every other CTA finishes without waiting, so the
// arrivals they wait for always get an SM. Returns the merger index (0 .. nm - 1), or < 0: not a merger, or skipped
// after an error (sticky err: a timed-out launch leaves the counters dirty, so later launches skip their merges).
__device__ __forceinline__ int b1_arrive(const B1Args& a, int pair, int tid, int* sflag) {
  b1_fence();
  __syncthreads();
  if (tid == 0) {
    int* c = a.cnt + 2 * pair;
    const int ticket = b1_atom_add(c, 1);
    int mi = ticket - (a.ns - a.nm);
    if (mi >= a.nm) {
      atomicOr(a.err, 2);
      mi = -2;
    } else if (mi >= 0) {
      if (a.nm == 1) atomicExch(c, 0);
      // The error word first: after a timeout the counters stay dirty, and a ticket drawn from a dirty counter must
      // never lead to a merge of partials that are not all this launch's.
      if (b1_ld_relaxed(a.err) != 0) mi = -2;
      else if (a.nm > 1 && !b1_wait_ge(c, a.ns, a.err, a.timeout_ns)) mi = -2;
    }
    sflag[0] = mi;
    sflag[1] = ticket;
  }
  __syncthreads();
  const int mi = sflag[0];
  if (mi >= 0) b1_fence();   // acquire side, for every thread that reads the peers' data
  return mi;
}

// A merger has retired all its reads: the last of the nm resets both counters (nm > 1) for the next launch.
__device__ __forceinline__ void b1_merge_done(const B1Args& a, int pair, int tid) {
  if (a.nm > 1 && tid == 0) {
    int* c = a.cnt + 2 * pair;
    if (b1_atom_add(c + 1, 1) == a.nm - 1) {
      atomicExch(c, 0);
      atomicExch(c + 1, 0);
    }
  }
}

// ---- merge (v35). Sources of slot s's partial of local row lr (pair row r0 + lr): m, l and 8 fp16 dims of o / l; and
// the block's new key / value bytes of (head hh, token i), layout [k / v][head][token][64].
template <int L>
struct B1SrcS {   // global merge: everything staged in this CTA's shared memory
  const float* sm;
  const float* sl;
  const uint16_t* so;
  const uint8_t* nk;
  int nsp, ns;
  __device__ __forceinline__ float m(int lr, int s) const { return sm[lr * nsp + s]; }
  __device__ __forceinline__ float l(int lr, int s) const { return sl[lr * nsp + s]; }
  __device__ __forceinline__ uint4 o8(int lr, int s, int d8) const {
    return *reinterpret_cast<const uint4*>(so + (static_cast<size_t>(lr) * ns + s) * HD + d8);
  }
  __device__ __forceinline__ uint2 k8(int hh, int i, int d8) const {
    return *reinterpret_cast<const uint2*>(nk + (hh * L + i) * HD + d8);
  }
  __device__ __forceinline__ uint2 v8(int hh, int i, int d8) const {
    return *reinterpret_cast<const uint2*>(nk + (2 * L + hh * L + i) * HD + d8);
  }
};
template <int L>
struct B1SrcC {   // cluster merge: slot s = the cluster's CTA rank s, read through distributed shared memory
  uint32_t xo, xm, xl;   // this CTA's shared addresses of its partial (o [R][64] fp16, m [R], l [R]); every CTA
                         // keeps its partial at the same offsets
  uint32_t nk;           // this CTA's address of the new keys / values; rank 0 (slice 0) holds them
  int r0;
  __device__ __forceinline__ float m(int lr, int s) const { return b1_ldc_f32(b1_mapa(xm + (r0 + lr) * 4, s)); }
  __device__ __forceinline__ float l(int lr, int s) const { return b1_ldc_f32(b1_mapa(xl + (r0 + lr) * 4, s)); }
  __device__ __forceinline__ uint4 o8(int lr, int s, int d8) const {
    return b1_ldc_v4(b1_mapa(xo + (r0 + lr) * (HD * 2) + d8 * 2, s));
  }
  __device__ __forceinline__ uint2 k8(int hh, int i, int d8) const {
    return b1_ldc_v2(b1_mapa(nk + (hh * L + i) * HD + d8, 0));
  }
  __device__ __forceinline__ uint2 v8(int hh, int i, int d8) const {
    return b1_ldc_v2(b1_mapa(nk + (2 * L + hh * L + i) * HD + d8, 0));
  }
};

// One slot's weighted terms (the shared row max mu): w = l 2^(m - mu), o += w (o / l).
template <class S>
__device__ __forceinline__ void b1_wsum(const S& src, int lr, int s, int d8, float mu, float& ls, float (&o)[8]) {
  const float w = src.l(lr, s) * ex2(src.m(lr, s) - mu);
  float v[8];
  b1_h8(src.o8(lr, s, d8), v);
  ls += w;
#pragma unroll
  for (int e = 0; e < 8; ++e) o[e] = fmaf(w, v[e], o[e]);
}
// One stream's sums from the cross-group scratch.
__device__ __forceinline__ void b1_gsum(const float* go, const float* gl, int e, int d8, float& ls, float (&o)[8]) {
  ls += gl[e];
  const float4 x = *reinterpret_cast<const float4*>(go + e * HD + d8);
  const float4 y = *reinterpret_cast<const float4*>(go + e * HD + d8 + 4);
  o[0] += x.x; o[1] += x.y; o[2] += x.z; o[3] += x.w;
  o[4] += y.x; o[5] += y.y; o[6] += y.z; o[7] += y.w;
}
template <int L>
__device__ __forceinline__ void b1_row(const B1Item& it, int pr, int& hh, int& j, int& qhead, long long& tok) {
  hh = pr / (8 * L);
  const int rr = pr - hh * 8 * L;
  j = rr >> 3;
  qhead = (it.h0 + hh) * GQ + (rr & 7);
  tok = static_cast<long long>(it.b) * L + j;
}
// The gate of pair row pr, dims d8 .. d8 + 7 (8 bf16).
template <int L>
__device__ __forceinline__ uint4 b1_gate8(const B1Args& a, const B1Item& it, int pr, int d8) {
  int hh, j, qhead;
  long long tok;
  b1_row<L>(it, pr, hh, j, qhead, tok);
  return *reinterpret_cast<const uint4*>(a.qkv + tok * a.sq + 10 * a.hkv * HD + qhead * HD + d8);
}
// The row (offset from the merged block's first row) that thread tid finishes in the first pass (b1_merge_core).
template <int NT>
__device__ __forceinline__ int b1_fin_row(int rows, int tid) {
  constexpr int NG = NT / 8;
  const int P = rows < NG ? rows : NG, grp = tid >> 3;
  return grp < P ? grp : P - 1;
}

// Rows r0 .. r0 + rows - 1 of the pair over nslot partials, plus the block's new tokens (causal: token j sees new
// tokens i <= j), then out = RMSNorm(o v_scale / l) x sigmoid(gate) in bf16. Groups of 8 threads x 8 dims per row; P
// rows per pass, gpr slot streams per row (rows, NG powers of 2). Phase 1: every group takes its row's max over all
// slots (8 lanes stride them). Phase 2: each stream sums w = l 2^(m - max) and w (o / l) over its slots, independent
// terms (no rescaling chain); a row's streams add up through shared memory scr ([NG][64] + [NG] + [NG] floats).
// g0: this thread's first-pass gate, loaded by the caller ahead of its waits.
template <int NT, int L, class S>
__device__ void b1_merge_core(const B1Args& a, const B1Item& it, int r0, int rows, int nslot, int tid,
                              const uint8_t* q8s, float* scr, float ksv, float vsv, int flags, const S& src,
                              uint4 g0) {
  constexpr int NG = NT / 8, LGN = NT == 128 ? 4 : 5;
  static_assert(NT == 128 || NT == 256, "8-thread groups: 16 or 32 per CTA");
  const bool unr = (a.mode & B1M_UNROLL) != 0;
  const int grp = tid >> 3, l8 = tid & 7, d8 = l8 * 8;
  const int lgp = min(b1_lg2(rows), LGN), lgg = LGN - lgp;
  const int P = 1 << lgp, gpr = 1 << lgg;
  float* go = scr;
  float* gm = go + NG * HD;
  float* gl = gm + NG;
  const float scale = a.scale_log2 * ksv;
#pragma unroll 1
  for (int p0 = 0; p0 < rows; p0 += P) {
    const int lr = p0 + (grp >> lgg), sg = grp & (gpr - 1);
    // Group grp < P finishes row p0 + grp; the others repeat row p0 + P - 1 without storing, so the shuffles below
    // run in every warp unconditionally.
    const bool fin = grp < P;
    const int fg = fin ? grp : P - 1;
    const int pr = r0 + p0 + fg;
    const uint4 graw = p0 == 0 ? g0 : b1_gate8<L>(a, it, pr, d8);
    float mx = -INFINITY;
    if (unr) {
#pragma unroll 4
      for (int s = l8; s < nslot; s += 8) mx = fmaxf(mx, src.m(lr, s));
    } else {
#pragma unroll 1
      for (int s = l8; s < nslot; s += 8) mx = fmaxf(mx, src.m(lr, s));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const float mu = mx == -INFINITY ? 0.f : mx;   // every slot empty: all weights 0
    float ls = 0.f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.f;
    if (!(flags & B1F_NO_MERGE)) {
      if (unr) {
#pragma unroll 4
        for (int s = sg; s < nslot; s += gpr) b1_wsum(src, lr, s, d8, mu, ls, o);
      } else {
#pragma unroll 1
        for (int s = sg; s < nslot; s += gpr) b1_wsum(src, lr, s, d8, mu, ls, o);
      }
    }
    float mr = mx;
    if (gpr > 1) {   // a row's streams share its max: plain sums
      *reinterpret_cast<float4*>(go + grp * HD + d8) = make_float4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<float4*>(go + grp * HD + d8 + 4) = make_float4(o[4], o[5], o[6], o[7]);
      if (l8 == 0) {
        gm[grp] = mx;
        gl[grp] = ls;
      }
      __syncthreads();
      const int e0 = fg << lgg;
      mr = gm[e0];
      ls = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = 0.f;
      if (unr) {
#pragma unroll 4
        for (int e = 0; e < gpr; ++e) b1_gsum(go, gl, e0 + e, d8, ls, o);
      } else {
#pragma unroll 1
        for (int e = 0; e < gpr; ++e) b1_gsum(go, gl, e0 + e, d8, ls, o);
      }
    }
    int hh, j, qhead;
    long long tok;
    b1_row<L>(it, pr, hh, j, qhead, tok);
    float qf[8];
    b1_e4m3x8(*reinterpret_cast<const uint2*>(q8s + b1_q8_off<L>(pr, d8)), qf);
    if (unr) {   // every score first, then one rescale
      float x[L];
#pragma unroll
      for (int i = 0; i < L; ++i) {
        float kf[8];
        b1_e4m3x8(src.k8(hh, i, d8), kf);
        float dd = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) dd = fmaf(qf[e], kf[e], dd);
        dd += __shfl_xor_sync(0xffffffffu, dd, 1);
        dd += __shfl_xor_sync(0xffffffffu, dd, 2);
        dd += __shfl_xor_sync(0xffffffffu, dd, 4);
        x[i] = i <= j ? dd * scale : -INFINITY;
      }
      float mn = mr;
#pragma unroll
      for (int i = 0; i < L; ++i) mn = fmaxf(mn, x[i]);   // finite: token 0 is always attended
      const float al = ex2(mr - mn);
      ls *= al;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] *= al;
#pragma unroll
      for (int i = 0; i < L; ++i) {
        const float w = ex2(x[i] - mn);
        float vf[8];
        b1_e4m3x8(src.v8(hh, i, d8), vf);
        ls += w;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = fmaf(w, vf[e], o[e]);
      }
    } else {   // online, one token at a time (compact)
      float mm = mr;
#pragma unroll 1
      for (int i = 0; i < L; ++i) {
        float kf[8], vf[8];
        b1_e4m3x8(src.k8(hh, i, d8), kf);
        b1_e4m3x8(src.v8(hh, i, d8), vf);
        float dd = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) dd = fmaf(qf[e], kf[e], dd);
        dd += __shfl_xor_sync(0xffffffffu, dd, 1);
        dd += __shfl_xor_sync(0xffffffffu, dd, 2);
        dd += __shfl_xor_sync(0xffffffffu, dd, 4);
        const float x = i <= j ? dd * scale : -INFINITY;
        const float mn = fmaxf(mm, x);
        const float u = mn == -INFINITY ? 0.f : mn;
        const float al = ex2(mm - u), w = ex2(x - u);
        ls = ls * al + w;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = o[e] * al + w * vf[e];
        mm = mn;
      }
    }
    const float rl = __fdividef(vsv, ls);   // ls >= 1; the RMSNorm below cancels any rounding of this factor
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      o[e] *= rl;
      ss += o[e] * o[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t gw[4] = {graw.x, graw.y, graw.z, graw.w};
    uint32_t yb[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float ga = bf16f(gw[e] & 0xffffu), gb = bf16f(gw[e] >> 16);
      yb[2 * e] = b1_bf16(o[2 * e] * inv * __fdividef(1.f, 1.f + __expf(-ga)));
      yb[2 * e + 1] = b1_bf16(o[2 * e + 1] * inv * __fdividef(1.f, 1.f + __expf(-gb)));
    }
    if (fin)
      *reinterpret_cast<uint4*>(a.out + tok * (8 * a.hkv * HD) + qhead * HD + d8) =
          make_uint4(yb[0] | (yb[1] << 16), yb[2] | (yb[3] << 16), yb[4] | (yb[5] << 16), yb[6] | (yb[7] << 16));
    if (p0 + P < rows) __syncthreads();   // the next pass reuses the scratch
  }
}

// ---- global merge: rows r0 .. r0 + rpm - 1 (rpm = R / nm, r0 = mi rpm) of the pair over all ns slots. Everything is
// staged into shared memory first with cp.async.cg (L2, one round trip): the rows' fp16 partials (contiguous), their
// m / l rows and the new keys / values read back from the cache rows slice 0 stored; the gate loads meanwhile.
template <int NT, int L>
__device__ void b1_merge_g(const B1Args& a, const B1Item& it, int mi, int tid, const uint8_t* q8s, uint8_t* scr,
                           float ksv, float vsv, int flags) {
  constexpr int R = 16 * L;
  const int ns = a.ns, nsp = a.nsp;
  const int rpm = R >> b1_lg2(a.nm), r0 = mi * rpm;
  uint16_t* so = reinterpret_cast<uint16_t*>(scr);                                        // [rpm][ns][64] fp16
  float* sm = reinterpret_cast<float*>(scr + static_cast<size_t>(rpm) * ns * (HD * 2));   // [rpm][nsp]
  float* sl = sm + rpm * nsp;                                                             // [rpm][nsp]
  uint8_t* nk8 = reinterpret_cast<uint8_t*>(sl + rpm * nsp);                              // [2][2][L][64]
  float* gs = reinterpret_cast<float*>(nk8 + 4 * L * HD);                                 // the core's scratch
  const long long prow0 = static_cast<long long>(it.pair) * R + r0;
  {
    const uint8_t* osrc = reinterpret_cast<const uint8_t*>(a.o_part + prow0 * ns * HD);
    const int no = rpm * ns * 8;
#pragma unroll 1
    for (int c = tid; c < no; c += NT) cp16(su32(so) + c * 16, osrc + c * 16, 16u);
    const float* msrc = a.m_part + prow0 * nsp;
    const float* lsrc = a.l_part + prow0 * nsp;
    const int nml = rpm * nsp / 4;
#pragma unroll 1
    for (int c = tid; c < nml; c += NT) {
      cp16(su32(sm) + c * 16, msrc + c * 4, 16u);
      cp16(su32(sl) + c * 16, lsrc + c * 4, 16u);
    }
    if (tid < 16 * L) {   // (k / v, head, token, 16-byte quarter)
      const int kv = tid / (8 * L), rem = tid - kv * 8 * L, hh = rem / (4 * L), i = (rem >> 2) - hh * L, qq = rem & 3;
      const long long row = a.loc[static_cast<long long>(it.b) * L + i];
      cp16(su32(nk8 + kv * 2 * L * HD + (hh * L + i) * HD + qq * 16),
           (kv ? a.vc : a.kc) + row * (static_cast<long long>(a.hkv) * HD) + (it.h0 + hh) * HD + qq * 16, 16u);
    }
    cp_commit();
  }
  const uint4 g0 = b1_gate8<L>(a, it, r0 + b1_fin_row<NT>(rpm, tid), (tid & 7) * 8);
  cp_wait<0>();
  __syncthreads();
  const B1SrcS<L> src{sm, sl, so, nk8, nsp, ns};
  b1_merge_core<NT, L>(a, it, r0, rpm, ns, tid, q8s, gs, ksv, vsv, flags, src, g0);
}

#ifdef OKCB1_LAB
__device__ __forceinline__ void b1_stamps_flush(const B1Args& a, long long* stm, int tid, int hit, int mi, int ticket) {
  if (stm != nullptr && tid == 0) {
    stm[11] = static_cast<long long>(b1_gtime());
    stm[12] = clock64();
    stm[13] = ticket;
    stm[14] = hit | ((mi >= 0) ? 2 : 0) | ((mi == -2) ? 4 : 0);
    stm[15] = b1_smid();
    const long long cta = (static_cast<long long>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    long long* dst = a.stamps + cta * B1_NSTAMP;
    for (int k = 0; k < B1_NSTAMP; ++k) dst[k] = stm[k];
  }
}
#endif

// ================================================================================================================
// q_len 1: b1_dec_kernel<NW, DW, P1>. NW warps; each owns the 32-token tiles w, w + NW, ... of its slice (both KV
// heads' 128-byte K and V rows: one gather row per token) and streams them through its own DW-stage cp.async ring with
// DW tiles in flight (the stage of tile k is refilled with tile k + DW right after tile k is consumed), page-table
// entries 2 DW tiles ahead. 16 block-diagonal query rows (8 per head) as attn_dec_kernel: QK^T by E4M3 m16n8k32,
// lazily rescaled online softmax, P V by f16 m16n8k16 with P in fp16. The warps are combined in shared memory into
// one partial per CTA.
// ================================================================================================================
template <int NW, int DW>
struct B1Dec {
  static constexpr int NT = NW * 32;
  static constexpr int TW = 32;                          // tokens per warp tile
  static constexpr int WSTAGE = TW * 256;                // K rows then V rows (128 B each)
  static constexpr int IDXN = 2 * DW <= 4 ? 4 : (2 * DW <= 8 ? 8 : 16);   // page-table entry slots (tiles) per
                                                         // warp: >= 2 DW, a power of 2
  static constexpr int WRING = DW * WSTAGE + IDXN * TW * 4;
  static constexpr int QS = NW * WRING;                  // [16][64] E4M3 queries (kept for the merge)
  static constexpr int NKV = QS + 16 * 64;               // v35: [2][2][1][64] E4M3 new keys / values (slice 0)
  static constexpr int MISC = NKV + 4 * 64;              // 16 ints, then B1_NSTAMP stamps
  static constexpr int SMEM = MISC + 64 + 8 * B1_NSTAMP;
  static constexpr int MERGE_CAP = QS;                   // the global merge stages over the rings
  static constexpr int SOW = 132;                        // the warp combine's row pitch (floats)
  // v35, cluster merge, over the rings past the warp-combine scratch: this CTA's partial (o [16][64] fp16, m [16],
  // l [16]), which the peers read until the final cluster barrier, then the merge's own scratch.
  static constexpr int XP = (NW * 16 * SOW * 4 + 2 * NW * 16 * 4 + 127) / 128 * 128;
  static constexpr int XS = XP + 16 * HD * 2 + 2 * 16 * 4;
  static_assert(XS + (NT / 8) * (HD + 2) * 4 <= QS, "cluster merge scratch must fit over the rings");
};


// ---- f57 (bench_v57): the RoPE cos / sin before the PDL wait (RT), execution markers (lab builds)
#if defined(OKCB1_LAB) || defined(OKCSL_LAB)
__device__ unsigned int g_f57_marks[8];   // f57: [RT + 2 PRE] += 1 per CTA of an edited kernel (lab builds only)
#define F57_MARK(k) do { if (threadIdx.x == 0) atomicAdd(&g_f57_marks[(k)], 1u); } while (0)
#else
#define F57_MARK(k) do { } while (0)
#endif
// b1_rope8's angle math for one pair: (cos, sin) of pos * f
__device__ __forceinline__ float2 rt_cs1(float pos, float f) {
  const float ang = pos * f;
  const double ad = static_cast<double>(ang);
  const double k = static_cast<double>(static_cast<long long>(ad * 0.15915494309189535 + 0.5));
  const float r = static_cast<float>(ad - k * 6.283185307179586);
  float sn, cs;
  __sincosf(r, &sn, &cs);
  return make_float2(cs, sn);
}
struct RtReg {
  float c[4], s[4];
};
// q_len 1: the thread's 4 pairs (fr = their frequencies) at position pos
__device__ __forceinline__ RtReg rt_reg(float pos, const float4 fr) {
  RtReg r;
  const float fq[4] = {fr.x, fr.y, fr.z, fr.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = rt_cs1(pos, fq[i]);
    r.c[i] = v.x;
    r.s[i] = v.y;
  }
  return r;
}
// b1_rope8's rotation with the cos / sin given
__device__ __forceinline__ void rt_apply(float (&x)[8], const float (&cs)[4], const float (&sn)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float e = x[2 * i], o = x[2 * i + 1];
    x[2 * i] = e * cs[i] - o * sn[i];
    x[2 * i + 1] = e * sn[i] + o * cs[i];
  }
}
// q_len 8: tab[p][i] = (cos, sin) of (seq0 + p) * freq[i], p < npos, i < 32 (the CTA's threads cooperatively)
__device__ __forceinline__ void rt_build(float2* tab, const float* freq, int seq0, int npos, int tid, int nt) {
  for (int e = tid; e < npos * 32; e += nt) tab[e] = rt_cs1(static_cast<float>(seq0 + (e >> 5)), freq[e & 31]);
}
// the piece of dims sub * 8 .. sub * 8 + 7 at table position p
__device__ __forceinline__ void rt_apply_tab(float (&x)[8], const float2* tab, int p, int sub) {
  const float4* q = reinterpret_cast<const float4*>(tab + p * 32 + sub * 4);
  const float4 u = q[0], v = q[1];
  const float cs[4] = {u.x, u.z, v.x, v.z}, sn[4] = {u.y, u.w, v.y, v.w};
  rt_apply(x, cs, sn);
}

// f57: b1_finish_q / b1_finish_newkv with the rotation by a functor (RT)
template <int L, int NT, class Rope>
__device__ __forceinline__ void b1_finish_q_x(const B1Args& a, const B1Item& it, int tid,
                                            const uint4 (&raw)[B1Q<L, NT>::PER], uint8_t* q8, Rope rope) {
  constexpr int NP = B1Q<L, NT>::NP, PER = B1Q<L, NT>::PER;
  // Rolled (cold code: one copy of the RoPE math); the hoisted raw loads are picked by selects, not by indexing.
#pragma unroll 1
  for (int k = 0; k < PER; ++k) {
    uint4 cur = raw[0];
#pragma unroll
    for (int u = 1; u < PER; ++u)
      if (k == u) cur = raw[u];
    const int f = (tid + NT * k) & (NP - 1);
    const int r = f >> 3, sub = f & 7;
    const int j = (r % (8 * L)) >> 3;
    float x[8];
    const uint32_t w[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    if (a.freq != nullptr) rope(x, j);
    const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
    if (NP >= NT || tid < NP) *reinterpret_cast<uint2*>(q8 + b1_q8_off<L>(r, sub * 8)) = make_uint2(lo, hi);
  }
}
template <int L, int NT, class Rope>
__device__ __forceinline__ void b1_finish_newkv_x(const B1Args& a, const B1Item& it, int tid,
                                                const uint4 (&raw)[B1N<L, NT>::PER], float iks, float ivs,
                                                uint8_t* nkv, Rope rope) {
  constexpr int NP = B1N<L, NT>::NP;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
#pragma unroll
  for (int k = 0; k < B1N<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const bool isv = f >= NP / 2;
    const int fl = f & (NP / 2 - 1);
    const int row = fl >> 3, sub = fl & 7, hh = row / L, i = row - hh * L;
    const long long tok = static_cast<long long>(it.b) * L + i;
    float x[8];
    const uint32_t w[4] = {raw[k].x, raw[k].y, raw[k].z, raw[k].w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[2 * e] = bf16f(w[e] & 0xffffu);
      x[2 * e + 1] = bf16f(w[e] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = isv ? ivs : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= inv;
    if (!isv) {
      if (a.freq != nullptr) rope(x, i);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= iks;
    }
    const uint32_t w0 = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
    const long long off = a.loc[tok] * rowb + (it.h0 + hh) * HD + sub * 8;
    if (NP >= NT || tid < NP) {
      *reinterpret_cast<uint2*>((isv ? a.vc : a.kc) + off) = make_uint2(w0, w1);
      *reinterpret_cast<uint2*>(nkv + (isv ? 2 * L * HD : 0) + (hh * L + i) * HD + sub * 8) = make_uint2(w0, w1);
    }
  }
}

template <int NW, int DW, bool P1, bool RT = false>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 2 : 1)
b1_dec_kernel(const __grid_constant__ B1Args a) {
  using C = B1Dec<NW, DW>;
  constexpr int NT = C::NT, TW = C::TW;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* ring = smem + warp * C::WRING;
  int* idxr = reinterpret_cast<int*>(ring + DW * C::WSTAGE);   // [IDXN][TW]
  uint8_t* qs = smem + C::QS;
  int* misc = reinterpret_cast<int*>(smem + C::MISC);
#ifdef OKCB1_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  const int flags = a.flags;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < B1_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#else
  constexpr int flags = 0;
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch

  B1Item it = b1_item_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int nmine = 0;   // this warp's tiles: warp + NW k
  auto set_tiles = [&]() {
    const int ntl = it.end > it.start ? (it.end - it.start + TW - 1) / TW : 0;
    nmine = ntl > warp ? (ntl - warp + NW - 1) / NW : 0;
  };
  auto issue_idx = [&](int k) {   // page-table entries of this warp's k-th tile (lane = token)
    if (flags & B1F_FLAT_PT) return;
    const int tt = it.start + (warp + NW * k) * TW + lane;
    const bool ok = (k < nmine) && (tt < it.end);
    const int* src = P1 ? ptb + tt : ptb + tt / a.page;
    cp4(su32(idxr + (k & (C::IDXN - 1)) * TW + lane), ok ? src : ptb, ok ? 4u : 0u);
  };
  // Lane = (token group of 4, 16-byte column c): tokens (lane >> 3) + 4i, i < 8; K and V share the row.
  const int cl = lane & 7, tl0 = lane >> 3;
  const uint8_t* kcol = a.kc + it.h0 * HD + cl * 16;
  const uint8_t* vcol = a.vc + it.h0 * HD + cl * 16;
  auto issue_data = [&](int k) {   // K / V rows of this warp's k-th tile into stage k % DW
    if (k < nmine && !(flags & B1F_NO_KV)) {
      const int* ix = idxr + (k & (C::IDXN - 1)) * TW;
      const uint32_t st = su32(ring + (k % DW) * C::WSTAGE);
      const int t0 = it.start + (warp + NW * k) * TW;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tok = tl0 + 4 * i;
        const int tt = t0 + tok;
        const bool ok = tt < it.end;
        long long row;
        if (flags & B1F_FLAT_PT) row = tt;
        else row = P1 ? static_cast<long long>(ix[tok]) : static_cast<long long>(ix[tok]) * a.page + (tt % a.page);
        const long long off = ok ? row * rowb : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kcol + off, ok ? 16u : 0u);
        cp16(dst + TW * 128, vcol + off, ok ? 16u : 0u);
      }
    }
  };

  // Page-table entries of the predicted slice (2 DW tiles), in flight while seq_lens loads; re-fetched only if the
  // prediction missed.
  if (!(flags & B1F_NO_SPEC)) {
    set_tiles();
#pragma unroll 1
    for (int k = 0; k < C::IDXN; ++k) issue_idx(k);
    cp_commit();
    cp_wait<0>();
    __syncwarp();
    b1_item_resolve<TW>(a, it, seq_in);
    set_tiles();
    if (!it.hit) {
#pragma unroll 1
      for (int k = 0; k < C::IDXN; ++k) issue_idx(k);
      cp_commit();
      cp_wait<0>();
      __syncwarp();
    }
  } else {
    b1_item_resolve<TW>(a, it, seq_in);
    set_tiles();
#pragma unroll 1
    for (int k = 0; k < C::IDXN; ++k) issue_idx(k);
    cp_commit();
    cp_wait<0>();
    __syncwarp();
  }
  const float4 fr = b1_freq4(a, tid);   // v35: ahead of every K/V copy (the first cp.async stays at the top)
  B1_STAMP(2);
  RtReg rtr{};   // f57 RT: the thread's pairs' cos / sin at seq (q_len 1: every piece's position)
  if constexpr (RT) {
    if (a.freq != nullptr) rtr = rt_reg(static_cast<float>(it.seq), fr);
  }
  F57_MARK(RT ? 1 : 0);
  // v35: K / V of this warp's first npre tiles, one cp.async group each, before the PDL wait (the cache rows read here
  // were written before this launch; only qkv comes from the previous kernel); the rest after the query loads below.
  const int npre = min(a.npre, DW);
#pragma unroll 1
  for (int k = 0; k < npre; ++k) {
    issue_data(k);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // PDL: qkv is complete past here
  B1_STAMP(3);

  uint4 qraw[B1Q<1, NT>::PER];
  b1_load_q<1, NT>(a, it, tid, qraw);
  const bool owner = it.s == 0 && !(flags & B1F_NO_NEWKV);
  uint4 kraw[B1N<1, NT>::PER];
  if (owner) b1_load_newkv<1, NT>(a, it, tid, kraw);
  if (it.s == 0) b1_prefetch_gate<1>(a, it, tid);
#pragma unroll 1
  for (int k = npre; k < DW; ++k) {   // tile order (and so the cp.async group order) as before
    issue_data(k);
    cp_commit();
  }
  if constexpr (RT) {
    auto rope = [&](float (&x)[8], int) { rt_apply(x, rtr.c, rtr.s); };
    b1_finish_q_x<1, NT>(a, it, tid, qraw, qs, rope);
    if (owner) b1_finish_newkv_x<1, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv, smem + C::NKV, rope);
  } else {
    b1_finish_q<1, NT>(a, it, tid, qraw, qs, fr);
    if (owner) b1_finish_newkv<1, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv, smem + C::NKV, fr);
  }
  __syncthreads();
  B1_STAMP(4);

  // Query A fragments (m16n8k32 E4M3, row-major, block-diagonal: rows 0-7 head h0 on k bytes 0-63, rows 8-15 head
  // h0 + 1 on bytes 64-127).
  uint32_t qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int base = 32 * (ks & 1);
    const bool ha = ks < 2;
    qa[ks][0] = ha ? lds(qs, g * 64 + base + 4 * t) : 0u;
    qa[ks][1] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 4 * t);
    qa[ks][2] = ha ? lds(qs, g * 64 + base + 16 + 4 * t) : 0u;
    qa[ks][3] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 16 + 4 * t);
  }
  const float scale = a.scale_log2 * ksv;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  int koff[4][2];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    koff[ks][0] = swz(g, 32 * ks + 4 * t);
    koff[ks][1] = swz(g, 32 * ks + 16 + 4 * t);
  }
  int voff[4][2];
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int e = 0; e < 2; ++e) voff[q][e] = swz(2 * t + e, 32 * q + 4 * g);

#pragma unroll 1
  for (int k = 0; k < nmine; ++k) {
    cp_wait<DW - 1>();   // tile k's group (DW - 1 younger groups may still be in flight)
    __syncwarp();
    if (k == 0) B1_STAMP(5);
    if (!(flags & B1F_NO_MMA)) {
      const uint8_t* Ks = ring + (k % DW) * C::WSTAGE;
      const uint8_t* Vs = Ks + TW * 128;
      const int t0 = it.start + (warp + NW * k) * TW;
      float v0[8], v1[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          mma_e4m3(sc, qa[ks], lds(Ks, nt * 1024 + koff[ks][0]), lds(Ks, nt * 1024 + koff[ks][1]));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          v0[2 * nt + i] = sc[i] * scale;
          v1[2 * nt + i] = sc[2 + i] * scale;
        }
      }
      if (t0 + TW > it.end) {   // the slice's last, partial tile
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int i = 0; i < 2; ++i)
            if (t0 + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
      }
      float a0, a1;
      if (softmax_rows<8>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
        for (int jn = 0; jn < 16; ++jn) {
          o[jn][0] *= a0; o[jn][1] *= a0; o[jn][2] *= a1; o[jn][3] *= a1;
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint32_t pa[4] = {pack_h2(v0[4 * kk], v0[4 * kk + 1]), pack_h2(v1[4 * kk], v1[4 * kk + 1]),
                                pack_h2(v0[4 * kk + 2], v0[4 * kk + 3]), pack_h2(v1[4 * kk + 2], v1[4 * kk + 3])};
        const uint8_t* Vk = Vs + 128 * 16 * kk;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t wa = lds(Vk, voff[q][0]), wb = lds(Vk, voff[q][1]);
          const uint32_t wc = lds(Vk, voff[q][0] + 1024), wd = lds(Vk, voff[q][1] + 1024);
          const uint32_t x1 = __byte_perm(wa, wb, 0x5140), y1 = __byte_perm(wa, wb, 0x7362);
          const uint32_t x2 = __byte_perm(wc, wd, 0x5140), y2 = __byte_perm(wc, wd, 0x7362);
          mma_f16(o[4 * q + 0], pa, e4m3x2_h2(x1), e4m3x2_h2(x2));
          mma_f16(o[4 * q + 1], pa, e4m3x2_h2(x1 >> 16), e4m3x2_h2(x2 >> 16));
          mma_f16(o[4 * q + 2], pa, e4m3x2_h2(y1), e4m3x2_h2(y2));
          mma_f16(o[4 * q + 3], pa, e4m3x2_h2(y1 >> 16), e4m3x2_h2(y2 >> 16));
        }
      }
    }
    __syncwarp();            // every lane is done with stage k % DW
    issue_data(k + DW);      // refill it with tile k + DW (its entries landed with tile k's group or earlier)
    issue_idx(k + C::IDXN);  // and tile k's entry slot with tile k + IDXN's entries
    cp_commit();
  }
  cp_wait<0>();
  B1_STAMP(6);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

  // Combine the warps (shared memory, over the rings) into this CTA's partial of the pair's 16 rows. Rows of 128
  // columns padded to 132 floats: the float4 stores below are bank-conflict free.
  constexpr int SOW = C::SOW;
  __syncthreads();
  float* so = reinterpret_cast<float*>(smem);   // [NW][16][SOW]
  float* smx = so + NW * 16 * SOW;              // [NW][16]
  float* slx = smx + NW * 16;
  if (t == 0) {
    smx[warp * 16 + g] = m0; smx[warp * 16 + 8 + g] = m1;
    slx[warp * 16 + g] = l0; slx[warp * 16 + 8 + g] = l1;
  }
  // Output column n of n8 tile jn = 4q + r holds dim d = 4 (8q + n) + r (the V fragments' order): for fixed (q, n) the
  // four r are consecutive dims.
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int d = 4 * (8 * q + 2 * t + i);
      *reinterpret_cast<float4*>(so + (warp * 16 + g) * SOW + d) =
          make_float4(o[4 * q][i], o[4 * q + 1][i], o[4 * q + 2][i], o[4 * q + 3][i]);
      *reinterpret_cast<float4*>(so + (warp * 16 + 8 + g) * SOW + d) =
          make_float4(o[4 * q][2 + i], o[4 * q + 1][2 + i], o[4 * q + 2][2 + i], o[4 * q + 3][2 + i]);
    }
  __syncthreads();
  const bool clm = (a.mode & B1M_CLUSTER) != 0;
  uint16_t* xo = reinterpret_cast<uint16_t*>(smem + C::XP);   // cluster merge: this CTA's partial
  float* xm = reinterpret_cast<float*>(smem + C::XP + 16 * HD * 2);
  float* xl = xm + 16;
  if (tid < 128) {
    const int row = tid >> 3, hh = row >> 3, dd = (tid & 7) * 8;
    float mm = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w) mm = fmaxf(mm, smx[w * 16 + row]);
    const float mu = mm == -INFINITY ? 0.f : mm;
    float wt[NW], ll = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      wt[w] = ex2(smx[w * 16 + row] - mu);
      ll += wt[w] * slx[w * 16 + row];
    }
    const long long prow = static_cast<long long>(it.pair) * 16 + row;   // pair row hh * 8 + g
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc[e] = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) acc[e] += wt[w] * so[(w * 16 + row) * SOW + hh * 64 + dd + e];
    }
    const uint4 h = b1_pack_h8(acc, ll > 0.f ? __fdividef(1.f, ll) : 0.f);   // o / l (an empty slice: 0, l 0)
    if (clm) {
      *reinterpret_cast<uint4*>(xo + row * HD + dd) = h;
      if ((tid & 7) == 0) {
        xm[row] = mm;
        xl[row] = ll;
      }
    } else {
      *reinterpret_cast<uint4*>(a.o_part + (prow * a.ns + it.s) * HD + dd) = h;
      if ((tid & 7) == 0) {
        a.m_part[prow * a.nsp + it.s] = mm;
        a.l_part[prow * a.nsp + it.s] = ll;
      }
    }
  }
  B1_STAMP(7);
  int mi;
  if (clm) {
    b1_cl_arrive();   // this CTA's partial (slice 0: and the new keys / values) is in its shared memory
    const int rpc = 16 >> b1_lg2(a.ns), r0 = b1_ctarank() * rpc;   // this CTA's rows (cluster rank = slice)
    const uint4 g0 = b1_gate8<1>(a, it, r0 + b1_fin_row<NT>(rpc, tid), (tid & 7) * 8);
    b1_cl_wait();
    B1_STAMP(8);
    const B1SrcC<1> src{su32(xo), su32(xm), su32(xl), su32(smem + C::NKV), r0};
    b1_merge_core<NT, 1>(a, it, r0, rpc, a.ns, tid, qs, reinterpret_cast<float*>(smem + C::XS), ksv, vsv, flags,
                         src, g0);
    B1_STAMP(10);
    b1_cl_arrive_relaxed();   // no CTA of the cluster exits while a peer may still read its shared memory
    b1_cl_wait();
    mi = r0;
  } else {
    mi = b1_arrive(a, it.pair, tid, misc);
    B1_STAMP(8);
    if (mi >= 0) {
      b1_merge_g<NT, 1>(a, it, mi, tid, qs, smem, ksv, vsv, flags);
      B1_STAMP(10);
      b1_merge_done(a, it.pair, tid);
    }
  }
#ifdef OKCB1_LAB
  b1_stamps_flush(a, stm, tid, it.hit, mi, clm ? 0 : misc[1]);
#endif
}

// ================================================================================================================
// q_len 8 (batch 1): b1_ver_kernel<DEPTH, P1>, the attn_ver8_kernel tile (v29: two warpgroups, one per KV head, 64 rows
// each = 8 tokens x 8 query heads; E4M3 wgmma QK^T from the 128-byte-swizzled cp.async ring; P = 2^(x - (m - 8))
// rounded to E4M3 and an E4M3 wgmma P V against V transposed in shared memory; strict max update, P <= 256), on one
// slice, with RoPE'd queries (sliding layers) and per-row window bounds on the slice's first tile.
// ================================================================================================================
template <int DEPTH>
struct B1Ver {
  static constexpr int STAGE = TN * 256;                 // K 8 KB | V 8 KB (64 tokens, both heads)
  static constexpr int VT = DEPTH * STAGE;               // [2 heads][64 rows p(d)][128 B] E4M3, SW128
  static constexpr int QT = VT + 2 * 8192;               // [64 rows][128 B] E4M3 queries, both heads (kept for the merge)
  static constexpr int IDX = QT + 8192;                  // [IDXN][TN] page-table entries
  static constexpr int IDXN = 2 * DEPTH <= 8 ? 8 : 16;   // >= 2 DEPTH, a power of 2
  static constexpr int NKV = IDX + IDXN * TN * 4;        // v35: [2][2][8][64] E4M3 new keys / values (slice 0)
  static constexpr int MISC = NKV + 4 * 8 * 64;          // 16 ints, then B1_NSTAMP stamps
  static constexpr int SMEM = MISC + 64 + 8 * B1_NSTAMP + 1024;   // + 1024-byte alignment slack
  static constexpr int MERGE_CAP = QT;                   // the global merge stages over the ring and Vt
  // v35, cluster merge, over the ring: this CTA's partial (o [128][64] fp16, m [128], l [128]), then the merge's
  // scratch.
  static constexpr int XP = 0;
  static constexpr int XS = XP + 128 * HD * 2 + 2 * 128 * 4;
  static_assert(XS + 32 * (HD + 2) * 4 <= VT, "cluster merge scratch must fit over the ring");
};

template <int DEPTH, bool P1>
__global__ void __launch_bounds__(256, 2)
b1_ver_kernel(const __grid_constant__ B1Args a) {
  using C = B1Ver<DEPTH>;
  constexpr int NT = 256, STAGE = C::STAGE, R = 128;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;
  uint8_t* vt = smem + C::VT;
  uint8_t* qt = smem + C::QT;
  int* idxr = reinterpret_cast<int*>(smem + C::IDX);
  int* misc = reinterpret_cast<int*>(smem + C::MISC);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
#ifdef OKCB1_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  const int flags = a.flags;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < B1_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#else
  constexpr int flags = 0;
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch

  B1Item it = b1_item_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int ntiles = 0;
  auto set_tiles = [&]() { ntiles = it.end > it.start ? (it.end - it.start + TN - 1) / TN : 0; };
  auto issue_idx = [&](int x) {
    if (flags & B1F_FLAT_PT) return;
    if (tid < TN) {
      const int tt = it.start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < it.end);
      cp4(su32(idxr + (x & (C::IDXN - 1)) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / a.page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles && !(flags & B1F_NO_KV)) {
      const int* ix = idxr + (x & (C::IDXN - 1)) * TN;
      const uint32_t st = su32(ring + (x % DEPTH) * STAGE);
      const int cl = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = (tid >> 3) + 32 * i;
        const int tt = it.start + x * TN + tok;
        const bool ok = tt < it.end;
        long long row;
        if (flags & B1F_FLAT_PT) row = tt;
        else row = P1 ? static_cast<long long>(ix[tok]) : static_cast<long long>(ix[tok]) * a.page + (tt % a.page);
        const long long off = ok ? row * rowb + it.h0 * HD + cl * 16 : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, a.kc + off, ok ? 16u : 0u);
        cp16(dst + TN * 128, a.vc + off, ok ? 16u : 0u);
      }
    }
  };

  if (!(flags & B1F_NO_SPEC)) {
    set_tiles();
#pragma unroll 1
    for (int x = 0; x < DEPTH; ++x) issue_idx(x);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    b1_item_resolve<TN>(a, it, seq_in);
    set_tiles();
    if (!it.hit) {   // the prediction missed (CTA-uniform): this slice's entries again
#pragma unroll 1
      for (int x = 0; x < DEPTH; ++x) issue_idx(x);
      cp_commit();
      cp_wait<0>();
      __syncthreads();
    }
  } else {
    b1_item_resolve<TN>(a, it, seq_in);
    set_tiles();
#pragma unroll 1
    for (int x = 0; x < DEPTH; ++x) issue_idx(x);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  const float4 fr = b1_freq4(a, tid);   // v35: ahead of every K/V copy (the first cp.async stays at the top)
  B1_STAMP(2);
  // Data prologue: tiles 0 .. DEPTH - 2 and page-table entries DEPTH .. 2 DEPTH - 2; v35: the first npre of them
  // before the PDL wait, the rest after the query loads.
  const int npre = min(a.npre, DEPTH - 1);
#pragma unroll 1
  for (int k = 0; k < npre; ++k) {
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // PDL: qkv is complete past here
  B1_STAMP(3);

  uint4 qraw[B1Q<8, NT>::PER];
  b1_load_q<8, NT>(a, it, tid, qraw);
  const bool owner = it.s == 0 && !(flags & B1F_NO_NEWKV);
  uint4 kraw[B1N<8, NT>::PER];
  if (owner) b1_load_newkv<8, NT>(a, it, tid, kraw);
  if (it.s == 0) b1_prefetch_gate<8>(a, it, tid);
#pragma unroll 1
  for (int k = npre; k < DEPTH - 1; ++k) {   // tile order (and so the cp.async group order) as before
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }
  b1_finish_q<8, NT>(a, it, tid, qraw, qt, fr);
  if (owner) b1_finish_newkv<8, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv, smem + C::NKV, fr);
  fence_async_smem();
  __syncthreads();
  B1_STAMP(4);

  const float scale = a.scale_log2 * ksv;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  uint32_t pa[2][4];   // P (E4M3) A fragments of the two k32 steps; live until PV(j) has been waited for
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint64_t vd0 = gdesc(su32(vt) + wg * 8192, 1024);
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  const int prow = 16 * wl + (lane & 15);
  const uint32_t sdst = su32(vt) + wg * 8192 + prow * 128;
  // Rows 16 wl + g are block token 2 wl, rows 16 wl + 8 + g token 2 wl + 1: their first attended positions.
  const int lb0 = it.seq + 2 * wl - a.window + 1;

#pragma unroll 1
  for (int j = 0; j < ntiles; ++j) {
    cp_wait<DEPTH - 2>();
    fence_async_smem();
    __syncthreads();
    if (j == 0) B1_STAMP(5);
    issue_data(j + DEPTH - 1);
    issue_idx(j + 2 * DEPTH - 1);
    cp_commit();
    if (flags & B1F_NO_MMA) continue;
    const uint32_t Vs = su32(ring + (j % DEPTH) * STAGE + TN * 128);
    float sc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sc[i] = 0.f;
    const uint64_t kd = kd0 + static_cast<uint64_t>((j % DEPTH) * (STAGE >> 4));
    wg_fence();
    wg_qk(sc, qd, kd, 0);
    wg_qk(sc, qd + 2, kd + 2, 1);
    wg_commit();
    {   // this head's V tile -> Vt half (j & 1), while QK(j) runs
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * (j & 1) + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
      fence_async_smem();
    }
    wg_wait<0>();   // QK(j), and PV(j-1) before it
    const int tbase = it.start + j * TN;
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    if (tbase + TN > it.end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    if (a.window > 0 && tbase < it.lo + 8) {   // per-row window start (only the slice holding lo .. lo + 7)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tt = tbase + 8 * nt + 2 * t + i;
          if (tt < lb0) v0[2 * nt + i] = -INFINITY;
          if (tt < lb0 + 1) v1[2 * nt + i] = -INFINITY;
        }
    }
    float a0, a1;
    if (softmax_rows_f8<16, 0>(v0, v1, scale, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
      }
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      pa[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
      pa[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
      pa[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
      pa[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
    }
    bar_named(1 + wg, 128);   // this head's Vt half is complete
    wg_fence();
    const uint64_t vd = vd0 + static_cast<uint64_t>((j & 1) * (64 >> 4));
    wg_pv8(o, pa[0], vd);
    wg_pv8(o, pa[1], vd + (32 >> 4));
    wg_commit();   // PV(j) completes under the next tile's barrier, copies and V transpose
  }
  wg_wait<0>();
  cp_wait<0>();
  B1_STAMP(6);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr float OFF = 8.f;
  const bool clm = (a.mode & B1M_CLUSTER) != 0;
  const int rw = wg * 64 + 16 * wl + g;   // this thread's pair rows rw, rw + 8
  const long long p0 = static_cast<long long>(it.pair) * R + rw, p1 = p0 + 8;
  const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
  uint16_t* xo = reinterpret_cast<uint16_t*>(smem + C::XP);   // cluster merge: this CTA's partial
  float* xm = reinterpret_cast<float*>(smem + C::XP + R * HD * 2);
  float* xl = xm + R;
  uint16_t* o0p;
  uint16_t* o1p;
  if (clm) {
    __syncthreads();   // both warpgroups are past their last tile: the ring is free
    o0p = xo + rw * HD;
    o1p = o0p + 8 * HD;
    if (t == 0) {
      xm[rw] = m0 - OFF;   // -inf stays -inf (empty slice)
      xl[rw] = l0;
      xm[rw + 8] = m1 - OFF;
      xl[rw + 8] = l1;
    }
  } else {
    o0p = a.o_part + (p0 * a.ns + it.s) * HD;
    o1p = a.o_part + (p1 * a.ns + it.s) * HD;
    if (t == 0) {
      a.m_part[p0 * a.nsp + it.s] = m0 - OFF;
      a.l_part[p0 * a.nsp + it.s] = l0;
      a.m_part[p1 * a.nsp + it.s] = m1 - OFF;
      a.l_part[p1 * a.nsp + it.s] = l1;
    }
  }
  // Accumulator column n = 8nt + 2t + i is head dim 16 (nt >> 1) + 4t + 2i + (nt & 1); stored as o / l in fp16.
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<uint2*>(o0p + 16 * c + 4 * t) =
        make_uint2(pack_h2(o[8 * c] * i0, o[8 * c + 4] * i0), pack_h2(o[8 * c + 1] * i0, o[8 * c + 5] * i0));
    *reinterpret_cast<uint2*>(o1p + 16 * c + 4 * t) =
        make_uint2(pack_h2(o[8 * c + 2] * i1, o[8 * c + 6] * i1), pack_h2(o[8 * c + 3] * i1, o[8 * c + 7] * i1));
  }
  B1_STAMP(7);
  int mi;
  if (clm) {
    b1_cl_arrive();   // this CTA's partial (slice 0: and the new keys / values) is in its shared memory
    const int rpc = R >> b1_lg2(a.ns), r0 = b1_ctarank() * rpc;
    const uint4 g0 = b1_gate8<8>(a, it, r0 + b1_fin_row<NT>(rpc, tid), (tid & 7) * 8);
    b1_cl_wait();
    B1_STAMP(8);
    const B1SrcC<8> src{su32(xo), su32(xm), su32(xl), su32(smem + C::NKV), r0};
    b1_merge_core<NT, 8>(a, it, r0, rpc, a.ns, tid, qt, reinterpret_cast<float*>(smem + C::XS), ksv, vsv, flags,
                         src, g0);
    B1_STAMP(10);
    b1_cl_arrive_relaxed();   // no CTA of the cluster exits while a peer may still read its shared memory
    b1_cl_wait();
    mi = r0;
  } else {
    mi = b1_arrive(a, it.pair, tid, misc);
    B1_STAMP(8);
    if (mi >= 0) {
      b1_merge_g<NT, 8>(a, it, mi, tid, qt, smem, ksv, vsv, flags);
      B1_STAMP(10);
      b1_merge_done(a, it.pair, tid);
    }
  }
#ifdef OKCB1_LAB
  b1_stamps_flush(a, stm, tid, it.hit, mi, clm ? 0 : misc[1]);
#endif
}

// ==== v45: b1_ver20_kernel (bench_v52; .t3/scratch/attn-frontier-tools/f52_dev.cu): b1_ver_kernel with
// attn_ver20's loop. Launched by attn_b1 / attn_slb1 when the host-only mode bit B1M_V20 is set.
template <int DEPTH, int NVT>
struct B1Ver20 {
  static constexpr int STAGE = TN * 256;
  static constexpr int VTB = 9216;                       // one head's Vt: 72 rows x 128 B
  static constexpr int VT = DEPTH * STAGE;
  static constexpr int QT = VT + NVT * 2 * VTB;
  static constexpr int IDX = QT + 8192;
  static constexpr int IDXN = 2 * DEPTH <= 8 ? 8 : 16;
  static constexpr int NKV = IDX + IDXN * TN * 4;
  static constexpr int MISC = NKV + 4 * 8 * 64;
  static constexpr int SMEM = MISC + 64 + 8 * B1_NSTAMP + 1024;
  static constexpr int MERGE_CAP = QT;
  static constexpr int XP = 0;
  static constexpr int XS = XP + 128 * HD * 2 + 2 * 128 * 4;
  static_assert(XS + 32 * (HD + 2) * 4 <= VT, "cluster merge scratch must fit over the ring");
  static_assert(VT + 2 * 8192 <= QT, "the merge capacity is at least b1_ver's");
};

template <int DEPTH, bool P1, bool PIPE, bool RT = false>
__global__ void __launch_bounds__(256, 2)
b1_ver20_kernel(const __grid_constant__ B1Args a) {
  constexpr int NVT = PIPE ? 2 : 1;
  using C = B1Ver20<DEPTH, NVT>;
  constexpr int NT = 256, STAGE = C::STAGE, R = 128, NO = 36, VTB = C::VTB;
  static_assert(DEPTH >= 4, "two stages per iteration plus lookahead");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;
  uint8_t* vt = smem + C::VT;
  uint8_t* qt = smem + C::QT;
  int* idxr = reinterpret_cast<int*>(smem + C::IDX);
  int* misc = reinterpret_cast<int*>(smem + C::MISC);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
#ifdef OKCB1_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  const int flags = a.flags;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < B1_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#else
  constexpr int flags = 0;
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch

  B1Item it = b1_item_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int ntiles = 0;
  auto set_tiles = [&]() { ntiles = it.end > it.start ? (it.end - it.start + TN - 1) / TN : 0; };
  // the iterations' 64-token tiles: ntiles rounded up to even (tokens past `end` are zero-filled, never stale)
  auto nt64 = [&]() { return (ntiles + 1) & ~1; };
  auto issue_idx = [&](int x) {
    if (flags & B1F_FLAT_PT) return;
    if (tid < TN) {
      const int tt = it.start + x * TN + tid;
      const bool ok = (x < nt64()) && (tt < it.end);
      cp4(su32(idxr + (x & (C::IDXN - 1)) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / a.page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < nt64() && !(flags & B1F_NO_KV)) {
      const int* ix = idxr + (x & (C::IDXN - 1)) * TN;
      const uint32_t st = su32(ring + (x % DEPTH) * STAGE);
      const int cl = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = (tid >> 3) + 32 * i;
        const int tt = it.start + x * TN + tok;
        const bool ok = tt < it.end;
        long long row;
        if (flags & B1F_FLAT_PT) row = tt;
        else row = P1 ? static_cast<long long>(ix[tok]) : static_cast<long long>(ix[tok]) * a.page + (tt % a.page);
        const long long off = ok ? row * rowb + it.h0 * HD + cl * 16 : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, a.kc + off, ok ? 16u : 0u);
        cp16(dst + TN * 128, a.vc + off, ok ? 16u : 0u);
      }
    }
  };
  auto issue_tile = [&](int x) {
    issue_data(x);
    issue_idx(x + DEPTH);
    cp_commit();
  };

  if (!(flags & B1F_NO_SPEC)) {
    set_tiles();
#pragma unroll 1
    for (int x = 0; x < DEPTH; ++x) issue_idx(x);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    b1_item_resolve<TN>(a, it, seq_in);
    set_tiles();
    if (!it.hit) {   // the prediction missed (CTA-uniform): this slice's entries again
#pragma unroll 1
      for (int x = 0; x < DEPTH; ++x) issue_idx(x);
      cp_commit();
      cp_wait<0>();
      __syncthreads();
    }
  } else {
    b1_item_resolve<TN>(a, it, seq_in);
    set_tiles();
#pragma unroll 1
    for (int x = 0; x < DEPTH; ++x) issue_idx(x);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  const float4 fr = b1_freq4(a, tid);
  B1_STAMP(2);
  // f57 RT: [8 positions][32 pairs] cos / sin in Vt buffer 0 (nothing writes Vt before the finish below; the
  // loop's first transpose overwrites it after the barrier that follows the finish)
  float2* rtab = reinterpret_cast<float2*>(vt);
  if constexpr (RT) {
    if (a.freq != nullptr) rt_build(rtab, a.freq, it.seq, 8, tid, NT);
    __syncthreads();
  }
  F57_MARK(RT ? 1 : 0);
  const int npre = min(a.npre, DEPTH - 1);
#pragma unroll 1
  for (int k = 0; k < npre; ++k) issue_tile(k);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // PDL: qkv is complete past here
  B1_STAMP(3);

  uint4 qraw[B1Q<8, NT>::PER];
  b1_load_q<8, NT>(a, it, tid, qraw);
  const bool owner = it.s == 0 && !(flags & B1F_NO_NEWKV);
  uint4 kraw[B1N<8, NT>::PER];
  if (owner) b1_load_newkv<8, NT>(a, it, tid, kraw);
  if (it.s == 0) b1_prefetch_gate<8>(a, it, tid);
#pragma unroll 1
  for (int k = npre; k < DEPTH - 1; ++k) issue_tile(k);
  if constexpr (RT) {
    auto rope = [&](float (&x)[8], int p) { rt_apply_tab(x, rtab, p, tid & 7); };
    b1_finish_q_x<8, NT>(a, it, tid, qraw, qt, rope);
    if (owner) b1_finish_newkv_x<8, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv, smem + C::NKV, rope);
  } else {
    b1_finish_q<8, NT>(a, it, tid, qraw, qt, fr);
    if (owner) b1_finish_newkv<8, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv, smem + C::NKV, fr);
  }
#pragma unroll
  for (int vb = 0; vb < NVT; ++vb) {   // Vt rows 64-71 of both heads: E4M3 1.0 (the PV MMA's row-sum columns)
    const int hh = tid >> 7, off = (tid & 127) * 8;
    *reinterpret_cast<uint2*>(vt + (vb * 2 + hh) * VTB + 8192 + off) = make_uint2(0x38383838u, 0x38383838u);
  }
  fence_async_smem();
  __syncthreads();
  B1_STAMP(4);

  const int niter = (ntiles + 1) >> 1;
  const float scale = a.scale_log2 * ksv;
  const uint32_t scale_h2 = h2dup(scale);
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, u0 = -INFINITY, u1 = -INFINITY;
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  auto vt_head = [&](int vb) -> uint32_t { return su32(vt) + (vb * 2 + wg) * VTB; };
  const int lb0 = it.seq + 2 * wl - a.window + 1;   // rows 16 wl + g: block token 2 wl; + 8: token 2 wl + 1
  auto transpose = [&](int x, int half, int vb) {
    const uint32_t Vs = su32(ring + (x % DEPTH) * STAGE + TN * 128);
    const uint32_t sdst = vt_head(vb) + (16 * wl + (lane & 15)) * 128;
    uint32_t ra[4], rb[4];
    ldsm_x4_tm(ra, Vs + lsrc);
    ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
    const int cb = 4 * half + (lane >> 4);
    stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
            __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
    stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
            __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
  };
  uint32_t sh[2][16];
  auto qk = [&](int j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint64_t kd = kd0 + static_cast<uint64_t>(((2 * j + i) % DEPTH) * (STAGE >> 4));
      wg_qkh0(sh[i], qd, kd);
      wg_qkh1(sh[i], qd + 2, kd + 2);
    }
    wg_commit();
  };
  auto pv = [&](uint32_t (&p)[2][2][4], int vb) {
    const uint64_t vd = gdesc(vt_head(vb), 1024);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) wg_pvx<NO>(o, p[kb >> 1][kb & 1], vd + static_cast<uint64_t>(2 * kb));
    wg_commit();
  };
  // scores of tokens past the slice end, and (sliding) before each row's window start -> -inf (f16 0xFC00)
  auto mask = [&](int j) {
    const int tbase = it.start + j * 2 * TN;
    const bool tail = tbase + 2 * TN > it.end;
    const bool win = a.window > 0 && tbase < it.lo + 8;
    if (tail || win) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int tk = tbase + 64 * i + 8 * nt + 2 * t;
          const bool e0 = tk >= it.end, e1 = tk + 1 >= it.end;
          const uint32_t m0k = (e0 || (win && tk < lb0) ? 0x0000ffffu : 0u) | (e1 || (win && tk + 1 < lb0) ? 0xffff0000u : 0u);
          const uint32_t m1k = (e0 || (win && tk < lb0 + 1) ? 0x0000ffffu : 0u) |
                               (e1 || (win && tk + 1 < lb0 + 1) ? 0xffff0000u : 0u);
          sh[i][2 * nt] = (sh[i][2 * nt] & ~m0k) | (0xFC00FC00u & m0k);
          sh[i][2 * nt + 1] = (sh[i][2 * nt + 1] & ~m1k) | (0xFC00FC00u & m1k);
        }
    }
  };
  auto rescale = [&](float a0, float a1) {
#pragma unroll
    for (int nt = 0; nt < NO / 4; ++nt) {
      o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
    }
  };
  int* sflag = misc + 8;   // keep_p's never-written address
  auto keep2 = [&](uint32_t (&p)[2][2][4]) {
    keep_p(p[0], a.ns < 0, su32(sflag));
    keep_p(p[1], a.ns < 0, su32(sflag));
  };
  auto fence_p2 = [&](uint32_t (&p)[2][2][4]) {
    fence_regs_p(p[0]);
    fence_regs_p(p[1]);
  };
  uint32_t pc[2][2][4], pn[2][2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int r = 0; r < 4; ++r) pc[i][kb][r] = pn[i][kb][r] = 0u;

  if (niter > 0 && (flags & B1F_NO_MMA)) {   // lab: the copy schedule alone
    cp_wait<DEPTH - 3>();
    fence_async_smem();
    __syncthreads();
    B1_STAMP(5);
    issue_tile(DEPTH - 1);
#pragma unroll 1
    for (int j = 1; j < niter; ++j) {
      cp_wait<DEPTH - 4>();
      fence_async_smem();
      __syncthreads();
      issue_tile(2 * j + DEPTH - 2);
      issue_tile(2 * j + DEPTH - 1);
    }
  } else if (niter > 0 && !PIPE) {
    float a0, a1;
    cp_wait<DEPTH - 3>();
    fence_async_smem();
    __syncthreads();
    B1_STAMP(5);
    issue_tile(DEPTH - 1);
    wg_fence();
    qk(0);
    transpose(0, 0, 0);
    transpose(1, 1, 0);
    fence_async_smem();
    bar_named(1 + wg, 128);
    wg_wait<0>();
    fence_u(sh[0]);
    fence_u(sh[1]);
    mask(0);
#pragma unroll 1
    for (int j = 0; j < niter; ++j) {
      const bool need = soft20(sh, scale, scale_h2, m0, m1, u0, u1, a0, a1, 0, pc);
      fence_p2(pc);
      if (need) rescale(a0, a1);
      wg_fence();
      pv(pc, 0);
      if (j + 1 < niter) {
        const int jn = j + 1;
        cp_wait<DEPTH - 4>();
        fence_async_smem();
        __syncthreads();
        issue_tile(2 * jn + DEPTH - 2);
        issue_tile(2 * jn + DEPTH - 1);
        qk(jn);
        wg_wait<1>();
        keep2(pc);
        fence_regs(o);
        bar_named(1 + wg, 128);
        transpose(2 * jn, 0, 0);
        transpose(2 * jn + 1, 1, 0);
        fence_async_smem();
        bar_named(1 + wg, 128);
        wg_wait<0>();
        fence_u(sh[0]);
        fence_u(sh[1]);
        mask(jn);
      } else {
        wg_wait<0>();
        keep2(pc);
        fence_regs(o);
      }
    }
  } else if (niter > 0) {
    float a0, a1;
    cp_wait<DEPTH - 3>();
    fence_async_smem();
    __syncthreads();
    B1_STAMP(5);
    issue_tile(DEPTH - 1);
    wg_fence();
    qk(0);
    transpose(0, 0, 0);
    transpose(1, 1, 0);
    fence_async_smem();
    wg_wait<0>();
    fence_u(sh[0]);
    fence_u(sh[1]);
    mask(0);
    soft20(sh, scale, scale_h2, m0, m1, u0, u1, a0, a1, 0, pc);
    fence_p2(pc);
#pragma unroll 1
    for (int j = 1; j < niter; ++j) {
      cp_wait<DEPTH - 4>();
      fence_async_smem();
      __syncthreads();
      issue_tile(2 * j + DEPTH - 2);
      issue_tile(2 * j + DEPTH - 1);
      wg_fence();
      qk(j);
      pv(pc, (j - 1) & 1);
      transpose(2 * j, 0, j & 1);
      transpose(2 * j + 1, 1, j & 1);
      fence_async_smem();
      wg_wait<1>();
      fence_u(sh[0]);
      fence_u(sh[1]);
      mask(j);
      const bool need = soft20(sh, scale, scale_h2, m0, m1, u0, u1, a0, a1, 0, pn);
      fence_p2(pn);
      if (a.ns < 0) hang_trap(a.err, 97);   // never taken: ends the block so ptxas keeps the wait below
      wg_wait<0>();
      keep2(pc);
      fence_regs(o);
      fence_p2(pc);
      if (need) rescale(a0, a1);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
          for (int r = 0; r < 4; ++r) pc[i][kb][r] = pn[i][kb][r];
    }
    bar_named(1 + wg, 128);
    wg_fence();
    pv(pc, (niter - 1) & 1);
    wg_wait<0>();
    keep2(pc);
    fence_regs(o);
  }
  cp_wait<0>();
  B1_STAMP(6);
  const float l0 = o[32], l1 = o[34];
  const bool clm = (a.mode & B1M_CLUSTER) != 0;
  const int rw = wg * 64 + 16 * wl + g;   // this thread's pair rows rw, rw + 8
  const long long p0 = static_cast<long long>(it.pair) * R + rw, p1 = p0 + 8;
  const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
  uint16_t* xo = reinterpret_cast<uint16_t*>(smem + C::XP);
  float* xm = reinterpret_cast<float*>(smem + C::XP + R * HD * 2);
  float* xl = xm + R;
  uint16_t* o0p;
  uint16_t* o1p;
  if (clm) {
    __syncthreads();   // both warpgroups are past their last tile: the ring is free
    o0p = xo + rw * HD;
    o1p = o0p + 8 * HD;
    if (t == 0) {
      xm[rw] = u0;   // the reference (-inf: an empty slice)
      xl[rw] = l0;
      xm[rw + 8] = u1;
      xl[rw + 8] = l1;
    }
  } else {
    o0p = a.o_part + (p0 * a.ns + it.s) * HD;
    o1p = a.o_part + (p1 * a.ns + it.s) * HD;
    if (t == 0) {
      a.m_part[p0 * a.nsp + it.s] = u0;
      a.l_part[p0 * a.nsp + it.s] = l0;
      a.m_part[p1 * a.nsp + it.s] = u1;
      a.l_part[p1 * a.nsp + it.s] = l1;
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<uint2*>(o0p + 16 * c + 4 * t) =
        make_uint2(pack_h2(o[8 * c] * i0, o[8 * c + 4] * i0), pack_h2(o[8 * c + 1] * i0, o[8 * c + 5] * i0));
    *reinterpret_cast<uint2*>(o1p + 16 * c + 4 * t) =
        make_uint2(pack_h2(o[8 * c + 2] * i1, o[8 * c + 6] * i1), pack_h2(o[8 * c + 3] * i1, o[8 * c + 7] * i1));
  }
  B1_STAMP(7);
  int mi;
  if (clm) {
    b1_cl_arrive();
    const int rpc = R >> b1_lg2(a.ns), r0 = b1_ctarank() * rpc;
    const uint4 g0 = b1_gate8<8>(a, it, r0 + b1_fin_row<NT>(rpc, tid), (tid & 7) * 8);
    b1_cl_wait();
    B1_STAMP(8);
    const B1SrcC<8> src{su32(xo), su32(xm), su32(xl), su32(smem + C::NKV), r0};
    b1_merge_core<NT, 8>(a, it, r0, rpc, a.ns, tid, qt, reinterpret_cast<float*>(smem + C::XS), ksv, vsv, flags,
                         src, g0);
    B1_STAMP(10);
    b1_cl_arrive_relaxed();
    b1_cl_wait();
    mi = r0;
  } else {
    mi = b1_arrive(a, it.pair, tid, misc);
    B1_STAMP(8);
    if (mi >= 0) {
      b1_merge_g<NT, 8>(a, it, mi, tid, qt, smem, ksv, vsv, flags);
      B1_STAMP(10);
      b1_merge_done(a, it.pair, tid);
    }
  }
#ifdef OKCB1_LAB
  b1_stamps_flush(a, stm, tid, it.hit, mi, clm ? 0 : misc[1]);
#endif
}

}  // namespace okca
"""

_B1_HOST = r"""
// ---- v32 / v35: the T <= 8 launcher (one launch, PDL as the other kernels; v35: with B1M_CLUSTER as clusters of the
// pair's ns CTAs)
using B1Kernel = void (*)(okca::B1Args);
struct B1Launch {
  B1Kernel k;
  size_t smem;
  int threads;
};

// kind (python _b1_plan): q_len 1: 0 = 4 warps x 3 stages (2 CTAs / SM), 1 = 8 warps x 3 stages (1 CTA / SM);
// q_len 8: 10 = 4-stage ring (2 CTAs / SM).
static B1Launch b1_select(int64_t L, int64_t kind, bool p1) {
  if (L == 1) {
    if (kind == 1)
      return p1 ? B1Launch{okca::b1_dec_kernel<8, 3, true>, okca::B1Dec<8, 3>::SMEM, 256}
                : B1Launch{okca::b1_dec_kernel<8, 3, false>, okca::B1Dec<8, 3>::SMEM, 256};
    return p1 ? B1Launch{okca::b1_dec_kernel<4, 3, true>, okca::B1Dec<4, 3>::SMEM, 128}
              : B1Launch{okca::b1_dec_kernel<4, 3, false>, okca::B1Dec<4, 3>::SMEM, 128};
  }
  return p1 ? B1Launch{okca::b1_ver_kernel<4, true>, okca::B1Ver<4>::SMEM, 256}
            : B1Launch{okca::b1_ver_kernel<4, false>, okca::B1Ver<4>::SMEM, 256};
}


// v45: b1_ver20_kernel (bench_v52) for the q_len 8 kinds, chosen by the host-only mode bits B1M_V20 / B1M_V20PIPE
static B1Launch b1v20_select(int64_t kind, bool p1, bool pipe) {
  if (kind == 30) {
    if (pipe) return p1 ? B1Launch{okca::b1_ver20_kernel<8, true, true>, okca::B1Ver20<8, 2>::SMEM, 256}
                        : B1Launch{okca::b1_ver20_kernel<8, false, true>, okca::B1Ver20<8, 2>::SMEM, 256};
    TORCH_CHECK(p1, "b1v20: SEQ is built for page 1 only");
    return B1Launch{okca::b1_ver20_kernel<8, true, false>, okca::B1Ver20<8, 1>::SMEM, 256};
  }
  TORCH_CHECK(kind == 10, "b1v20: kind ", kind);
  if (pipe) return p1 ? B1Launch{okca::b1_ver20_kernel<4, true, true>, okca::B1Ver20<4, 2>::SMEM, 256}
                      : B1Launch{okca::b1_ver20_kernel<4, false, true>, okca::B1Ver20<4, 2>::SMEM, 256};
  TORCH_CHECK(p1, "b1v20: SEQ is built for page 1 only");
  return B1Launch{okca::b1_ver20_kernel<4, true, false>, okca::B1Ver20<4, 1>::SMEM, 256};
}

// f57: the RT instantiations (host-only mode bit 16384 of attn_b1: the RoPE cos / sin before the PDL wait)
static B1Launch f57_b1_select(bool v20, int64_t L, int64_t kind, bool p1, int64_t mode) {
  const bool pipe = (mode & 512) != 0;
  if (!(mode & 16384)) return v20 ? b1v20_select(kind, p1, pipe) : b1_select(L, kind, p1);
  if (!v20) {
    TORCH_CHECK(L == 1, "f57: RT at q_len 8 is built for b1_ver20 only");
    if (kind == 1)
      return p1 ? B1Launch{okca::b1_dec_kernel<8, 3, true, true>, okca::B1Dec<8, 3>::SMEM, 256}
                : B1Launch{okca::b1_dec_kernel<8, 3, false, true>, okca::B1Dec<8, 3>::SMEM, 256};
    return p1 ? B1Launch{okca::b1_dec_kernel<4, 3, true, true>, okca::B1Dec<4, 3>::SMEM, 128}
              : B1Launch{okca::b1_dec_kernel<4, 3, false, true>, okca::B1Dec<4, 3>::SMEM, 128};
  }
  if (kind == 30) {
    if (pipe) return p1 ? B1Launch{okca::b1_ver20_kernel<8, true, true, true>, okca::B1Ver20<8, 2>::SMEM, 256}
                        : B1Launch{okca::b1_ver20_kernel<8, false, true, true>, okca::B1Ver20<8, 2>::SMEM, 256};
    TORCH_CHECK(p1, "b1v20: SEQ is built for page 1 only");
    return B1Launch{okca::b1_ver20_kernel<8, true, false, true>, okca::B1Ver20<8, 1>::SMEM, 256};
  }
  TORCH_CHECK(kind == 10, "f57 b1v20: kind ", kind);
  if (pipe) return p1 ? B1Launch{okca::b1_ver20_kernel<4, true, true, true>, okca::B1Ver20<4, 2>::SMEM, 256}
                      : B1Launch{okca::b1_ver20_kernel<4, false, true, true>, okca::B1Ver20<4, 2>::SMEM, 256};
  TORCH_CHECK(p1, "b1v20: SEQ is built for page 1 only");
  return B1Launch{okca::b1_ver20_kernel<4, true, false, true>, okca::B1Ver20<4, 1>::SMEM, 256};
}

static void b1_configure(const B1Launch& s) {
  static const void* configured[64] = {};
  static int nconf = 0;
  for (int i = 0; i < nconf; ++i)
    if (configured[i] == reinterpret_cast<const void*>(s.k)) return;
  TORCH_CHECK(cudaFuncSetAttribute(s.k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(s.smem)) ==
                  cudaSuccess, "attn_b1: cannot set the shared-memory size");
  // clusters of up to 16 CTAs (above 8 is non-portable); a device that refuses keeps the portable sizes
  if (cudaFuncSetAttribute(s.k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess)
    (void)cudaGetLastError();
  if (nconf < 64) configured[nconf++] = reinterpret_cast<const void*>(s.k);
}

static void b1_launch(const B1Launch& s, dim3 grid, int cluster, const okca::B1Args& args) {
  b1_configure(s);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(s.threads);
  cfg.dynamicSmemBytes = s.smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  int na = 1;
  if (cluster > 0) {
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = static_cast<unsigned>(cluster);
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    na = 2;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, s.k, args);
  TORCH_CHECK(e == cudaSuccess, "attn_b1 launch: ", cudaGetErrorString(e));
}

void attn_b1(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq, torch::Tensor o_part,
             torch::Tensor m_part, torch::Tensor l_part, torch::Tensor cnt, torch::Tensor out, torch::Tensor stamps,
             int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk, int64_t capl, int64_t nm,
             double scale_log2, int64_t window, int64_t kind, int64_t flags, int64_t cnt_off, int64_t err_off,
             int64_t timeout_ns, int64_t npre, int64_t mode) {
  const bool clm = (mode & okca::B1M_CLUSTER) != 0;
  TORCH_CHECK(clm || o_part.scalar_type() == at::kHalf, "attn_b1: fp16 partials");
  TORCH_CHECK(!clm || (ns >= 1 && ns <= 16 && (ns & (ns - 1)) == 0 && (16 * L) % ns == 0),
              "attn_b1: a cluster merge needs ns a power of 2, at most 16");
  okca::B1Args a{};
  a.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  a.sq = qkv.stride(0);
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = pt.data_ptr<int>();
  a.spt = pt.stride(0);
  a.page = static_cast<int>(page);
  a.kc = kc.data_ptr<uint8_t>();
  a.vc = vc.data_ptr<uint8_t>();
  a.hkv = static_cast<int>(hkv);
  a.ksp = ks.data_ptr<float>();
  a.vsp = vs.data_ptr<float>();
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  a.freq = freq.numel() > 0 ? freq.data_ptr<float>() : nullptr;
  a.scale_log2 = static_cast<float>(scale_log2);
  a.ns = static_cast<int>(ns);
  a.nsp = static_cast<int>((ns + 3) / 4 * 4);
  a.chunk = static_cast<int>(chunk);
  a.capl = static_cast<int>(capl);
  a.nm = static_cast<int>(nm);
  a.window = static_cast<int>(window);
  a.npre = static_cast<int>(npre);
  a.mode = static_cast<int>(mode);
  a.o_part = reinterpret_cast<uint16_t*>(o_part.data_ptr());
  a.m_part = m_part.data_ptr<float>();
  a.l_part = l_part.data_ptr<float>();
  a.cnt = cnt.data_ptr<int>() + cnt_off;
  a.err = cnt.data_ptr<int>() + err_off;
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.stamps = stamps.numel() > 0 ? reinterpret_cast<long long*>(stamps.data_ptr<int64_t>()) : nullptr;
  a.flags = static_cast<int>(flags);
  a.timeout_ns = timeout_ns;
  const int B = static_cast<int>(seq_lens.size(0));
  const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(hkv / 2), static_cast<unsigned>(B));
  const bool v20 = (mode & 256) != 0 && L == 8;   // v45: B1M_V20 (host-only)
  b1_launch(f57_b1_select(v20, L, kind, page == 1, mode), grid,
            clm ? static_cast<int>(ns) : 0, a);
}

// v35: how many clusters of ns CTAs of this kernel fit on the device at once (0: the configuration cannot launch).
int64_t attn_b1_clusters(int64_t L, int64_t kind, int64_t ns, int64_t page) {
  const B1Launch s = b1_select(L, kind, page == 1);
  b1_configure(s);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(ns));
  cfg.blockDim = dim3(s.threads);
  cfg.dynamicSmemBytes = s.smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(ns);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, s.k, &cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return n;
}
"""

_B1_CPP = r"""
void attn_b1(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq, torch::Tensor o_part,
             torch::Tensor m_part, torch::Tensor l_part, torch::Tensor cnt, torch::Tensor out, torch::Tensor stamps,
             int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk, int64_t capl, int64_t nm,
             double scale_log2, int64_t window, int64_t kind, int64_t flags, int64_t cnt_off, int64_t err_off,
             int64_t timeout_ns, int64_t npre, int64_t mode);
int64_t attn_b1_clusters(int64_t L, int64_t kind, int64_t ns, int64_t page);
"""


# v35b: v34b_mix's T <= 8 decode kernels (namespace okc34) for the classes bench_v35 gave to v34b's route
_B1_CUDA_34 = r"""
namespace okc34 {
using namespace okca;   // v35b: v34b_mix's T <= 8 kernels, unchanged, for the classes bench_v35 gave to v34b's route

// ================================================================================================================
// v32: T <= 8 (batch 1 decode / verify, batch 2-8 decode) as ONE launch. CTA = (slice s of the cached keys, KV-head
// pair hp, request b): blockIdx = (s, hp, b), pair = b * hkv / 2 + hp. Rows of a pair: r = hh * 8L + j * 8 + g (head
// 2 hp + hh, block token j, query head g of the group), R = 16 L. The phases are force-inlined __device__ functions of
// (work item, context):
//   b1_item_predict / b1_item_resolve   slice bounds from shapes (seq = capl), checked against seq_lens
//   (kernel prologue)                   page-table entries at entry, K/V tiles before griddepcontrol.wait
//   b1_load_q / b1_finish_q             QK-norm, RoPE, E4M3 queries (every CTA, after the wait)
//   b1_load_newkv / b1_finish_newkv     the block's new keys / values, built and stored once (slice 0)
//   (kernel main loop)                  QK^T, online softmax, P V over the slice
//   b1_arrive                           partial published -> acq_rel ticket -> merger index (hang-guarded wait)
//   b1_merge                            R / nm rows: partials + the new tokens + o-norm x sigmoid(gate)
//   b1_merge_done                       self-cleaning counters
// Partials: o [pairs][R][ns][64] fp32, m / l [pairs][R][nsp] (max in the log2 domain with the scale included; l and
// o relative to it). Only kernel inputs (seq_lens, page_table, cache_loc, the caches) ever form addresses.
// ================================================================================================================

constexpr int B1_NSTAMP = 16;
// Lab-only phase skips (B1Args::flags; read only in OKCB1_LAB builds). Timing diagnostics: outputs are garbage
// except with B1F_NO_SPEC.
constexpr int B1F_NO_KV = 1;      // no K/V copies (the loop computes on stale shared memory)
constexpr int B1F_NO_MMA = 2;     // no QK^T / softmax / P V in the main loop
constexpr int B1F_NO_MERGE = 4;   // mergers skip the slot reduction (they still stage, finish and reset)
constexpr int B1F_NO_SPEC = 8;    // no slice prediction: page-table entries only after seq_lens lands
constexpr int B1F_NO_NEWKV = 16;  // slice 0 skips building / storing the new keys and values
constexpr int B1F_FLAT_PT = 32;   // no page-table reads: cache row = position (valid rows, wrong keys)

#ifdef OKCB1_LAB
#define B1_STAMP34(k) do { if (stm != nullptr && threadIdx.x == 0) stm[k] = clock64(); } while (0)
#else
#define B1_STAMP34(k) do { } while (0)
#endif

struct B1Args {
  const uint16_t* qkv;   // [T][10 hkv 64] bf16: q | k | v | gate
  long long sq;          // qkv row stride (elements)
  const int* seq_lens;   // [B]
  const int* pt;         // [B][max_pages]
  long long spt;         // page-table row stride
  int page;
  uint8_t* kc;           // [rows][hkv][64] E4M3 (bytes)
  uint8_t* vc;
  int hkv;
  const float* ksp;      // k_scale, v_scale (device scalars)
  const float* vsp;
  const long long* loc;  // cache_loc [T]
  const float* freq;     // RoPE inverse frequencies [32], or null (no RoPE)
  float scale_log2;      // sm_scale * qk_scale_factor * log2(e)
  int ns;                // slices per pair (gridDim.x)
  int nsp;               // ns rounded up to 4: the m / l row pitch
  int chunk;             // tokens per slice, from shapes
  int capl;              // longest cached length the page table holds: max_pages * page - L
  int nm;                // mergers per pair: a power of 2 dividing R, <= ns
  int window;            // sliding window (0: full attention)
  float* o_part;
  float* m_part;
  float* l_part;
  int* cnt;              // [pairs][2]: arrivals, finished merges (zero between launches)
  int* err;              // sticky error word: 1 a merger's wait timed out, 2 a corrupt ticket
  uint16_t* out;         // [T][8 hkv 64] bf16
  long long* stamps;     // lab: [grid][B1_NSTAMP] or null
  int flags;             // lab: B1F_* phase skips
  long long timeout_ns;  // hang guard of the mergers' waits
};

__device__ __forceinline__ unsigned long long b1_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
__device__ __forceinline__ int b1_smid() {
  int s;
  asm volatile("mov.u32 %0, %%smid;\n" : "=r"(s));
  return s;
}
__device__ __forceinline__ int b1_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int b1_ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int b1_atom_add(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void b1_fence() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
__device__ __forceinline__ void b1_prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
// Four E4M3 bytes (lowest first) to floats (exact).
__device__ __forceinline__ void b1_e4m3x4(uint32_t w, float (&f)[4]) {
  const uint32_t lo = e4m3x2_h2(w & 0xffffu), hi = e4m3x2_h2(w >> 16);
  const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  f[0] = x.x; f[1] = x.y; f[2] = y.x; f[3] = y.y;
}
__device__ __forceinline__ uint32_t b1_bf16(float x) {   // round to nearest even
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
// Interleaved RoPE on head dims d0 .. d0 + 7 (pairs (2i, 2i + 1) rotate by pos * freq[i]): the fp32 angle as the
// reference rounds it, reduced to [-pi, pi] in fp64, then the fast sin / cos.
__device__ __forceinline__ void b1_rope8(float (&x)[8], int d0, float pos, const float* __restrict__ freq) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float ang = pos * freq[d0 / 2 + i];
    const double ad = static_cast<double>(ang);
    const double k = static_cast<double>(static_cast<long long>(ad * 0.15915494309189535 + 0.5));
    const float r = static_cast<float>(ad - k * 6.283185307179586);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float e = x[2 * i], o = x[2 * i + 1];
    x[2 * i] = e * cs - o * sn;
    x[2 * i + 1] = e * sn + o * cs;
  }
}
// Byte offset of pair row pr, dims d .. d + 3, in the staged E4M3 queries: q_len 1 [16][64] linear; q_len 8 [64][128]
// (both heads per 128-byte row, 16-byte chunks XOR row & 7: the wgmma SW128 layout).
template <int L>
__device__ __forceinline__ int b1_q8_off(int pr, int d) {
  if (L == 1) return pr * HD + d;
  const int hh = pr >> 6, rr = pr & 63, byte = 64 * hh + d;
  return rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15);
}

// ---- work item: (request b, KV-head pair hp, slice s) and its cached keys [start, end); pair = b * (hkv / 2) + hp
struct B1Item {
  int pair, b, h0, s;
  int seq, lo, start, end;
  int hit;   // 1: the shape-predicted slice held
};

// Bounds predicted from shapes alone (seq = capl), so the page-table entries can load alongside seq_lens.
__device__ __forceinline__ B1Item b1_item_predict(const B1Args& a, int b, int hp, int s) {
  B1Item it;
  it.pair = b * (a.hkv >> 1) + hp;
  it.b = b;
  it.h0 = 2 * hp;
  it.s = s;
  it.seq = a.capl;
  it.lo = a.window > 0 ? max(a.capl - a.window + 1, 0) : 0;
  it.start = it.lo + s * a.chunk;
  it.end = max(min(it.start + a.chunk, a.capl), it.start);
  it.hit = 1;
  return it;
}

// With the real cached length: keep the predicted bounds when the window start matches (batch 1 at page 1; every
// full layer), else re-slice [lo, seq) over the same ns slices in granules of G tokens. One request per CTA, so the
// outcome is CTA-uniform.
template <int G>
__device__ __forceinline__ void b1_item_resolve(const B1Args& a, B1Item& it, int seq) {
  seq = min(seq, a.capl);   // the inputs guarantee seq <= capl; never index past the page table if they did not
  const int lo = a.window > 0 ? max(seq - a.window + 1, 0) : 0;
  if (lo == it.lo && seq <= a.capl) {
    it.end = max(min(it.end, seq), it.start);
    it.hit = 1;
  } else {
    int ch = (seq - lo + a.ns - 1) / a.ns;
    ch = max((ch + G - 1) / G * G, a.chunk);
    it.lo = lo;
    it.start = lo + it.s * ch;
    it.end = max(min(it.start + ch, seq), it.start);
    it.hit = 0;
  }
  it.seq = seq;
}

// ---- queries: 16 L rows x 8 pieces of 8 dims (NP = 128 L pieces). Thread tid takes pieces (tid + NT k) mod NP; with
// NT > NP the extra warps duplicate pieces and do not store, so every warp runs the shuffles unconditionally (no
// convergence scaffolding). The raw loads (after griddepcontrol.wait) come first so they overlap slice 0's new-key
// loads and the K/V copies in flight.
template <int L, int NT>
struct B1Q {
  static constexpr int NP = 16 * L * 8;
  static constexpr int PER = NP >= NT ? NP / NT : 1;
};
template <int L, int NT>
__device__ __forceinline__ void b1_load_q(const B1Args& a, const B1Item& it, int tid, uint4 (&raw)[B1Q<L, NT>::PER]) {
  constexpr int NP = B1Q<L, NT>::NP;
#pragma unroll
  for (int k = 0; k < B1Q<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const int r = f >> 3, sub = f & 7;
    const int hh = r / (8 * L), rr = r - hh * 8 * L, j = rr >> 3, gg = rr & 7;
    const long long tok = static_cast<long long>(it.b) * L + j;
    raw[k] = *reinterpret_cast<const uint4*>(a.qkv + tok * a.sq + ((it.h0 + hh) * GQ + gg) * HD + sub * 8);
  }
}
// RMSNorm (eps 1e-5), RoPE at position seq + j, E4M3, to q8 + b1_q8_off<L>(r, d). A row's 8 pieces are 8 consecutive
// lanes.
template <int L, int NT>
__device__ __forceinline__ void b1_finish_q(const B1Args& a, const B1Item& it, int tid,
                                            const uint4 (&raw)[B1Q<L, NT>::PER], uint8_t* q8) {
  constexpr int NP = B1Q<L, NT>::NP, PER = B1Q<L, NT>::PER;
  // Rolled (cold code: one copy of the RoPE math); the hoisted raw loads are picked by selects, not by indexing.
#pragma unroll 1
  for (int k = 0; k < PER; ++k) {
    uint4 cur = raw[0];
#pragma unroll
    for (int u = 1; u < PER; ++u)
      if (k == u) cur = raw[u];
    const int f = (tid + NT * k) & (NP - 1);
    const int r = f >> 3, sub = f & 7;
    const int j = (r % (8 * L)) >> 3;
    float x[8];
    const uint32_t w[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    if (a.freq != nullptr) b1_rope8(x, sub * 8, static_cast<float>(it.seq + j), a.freq);
    const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
    const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
    if (NP >= NT || tid < NP) *reinterpret_cast<uint2*>(q8 + b1_q8_off<L>(r, sub * 8)) = make_uint2(lo, hi);
  }
}

// ---- the block's new keys and values of the pair's two heads, built once (slice 0): (k / v) x head x token x piece,
// NP = 32 L pieces, distributed as the queries.
template <int L, int NT>
struct B1N {
  static constexpr int NP = 2 * 2 * L * 8;
  static constexpr int PER = NP >= NT ? NP / NT : 1;
};
template <int L, int NT>
__device__ __forceinline__ void b1_load_newkv(const B1Args& a, const B1Item& it, int tid,
                                              uint4 (&raw)[B1N<L, NT>::PER]) {
  constexpr int NP = B1N<L, NT>::NP;
#pragma unroll
  for (int k = 0; k < B1N<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const bool isv = f >= NP / 2;
    const int fl = f & (NP / 2 - 1);
    const int row = fl >> 3, sub = fl & 7, hh = row / L, i = row - hh * L;
    const long long tok = static_cast<long long>(it.b) * L + i;
    raw[k] = *reinterpret_cast<const uint4*>(a.qkv + tok * a.sq + (8 * a.hkv + (isv ? a.hkv : 0) + it.h0 + hh) * HD + sub * 8);
  }
}
// Keys: RMSNorm, RoPE at seq + i, x 1 / k_scale; values: x 1 / v_scale (iks / ivs: exact for power-of-2 scales);
// E4M3 (satfinite), stored at the step's cache rows.
template <int L, int NT>
__device__ __forceinline__ void b1_finish_newkv(const B1Args& a, const B1Item& it, int tid,
                                                const uint4 (&raw)[B1N<L, NT>::PER], float iks, float ivs) {
  constexpr int NP = B1N<L, NT>::NP;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
#pragma unroll
  for (int k = 0; k < B1N<L, NT>::PER; ++k) {
    const int f = (tid + NT * k) & (NP - 1);
    const bool isv = f >= NP / 2;
    const int fl = f & (NP / 2 - 1);
    const int row = fl >> 3, sub = fl & 7, hh = row / L, i = row - hh * L;
    const long long tok = static_cast<long long>(it.b) * L + i;
    float x[8];
    const uint32_t w[4] = {raw[k].x, raw[k].y, raw[k].z, raw[k].w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[2 * e] = bf16f(w[e] & 0xffffu);
      x[2 * e + 1] = bf16f(w[e] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = isv ? ivs : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= inv;
    if (!isv) {
      if (a.freq != nullptr) b1_rope8(x, sub * 8, static_cast<float>(it.seq + i), a.freq);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= iks;
    }
    const uint32_t w0 = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
    const long long off = a.loc[tok] * rowb + (it.h0 + hh) * HD + sub * 8;
    if (NP >= NT || tid < NP) *reinterpret_cast<uint2*>((isv ? a.vc : a.kc) + off) = make_uint2(w0, w1);
  }
}

// The pair's gate rows (read later by whichever CTAs merge) into L2: one 128-byte line per row.
template <int L>
__device__ __forceinline__ void b1_prefetch_gate(const B1Args& a, const B1Item& it, int tid) {
  if (tid < 16 * L) {
    const int hh = tid / (8 * L), rr = tid - hh * 8 * L, j = rr >> 3, gg = rr & 7;
    const long long tok = static_cast<long long>(it.b) * L + j;
    b1_prefetch_l2(a.qkv + tok * a.sq + 10 * a.hkv * HD + ((it.h0 + hh) * GQ + gg) * HD);
  }
}

// ---- arrival, hang guard, reset
// Poll until *c >= target. Returns 0 on a timeout (sets err) or when another CTA has already set err.
__device__ __forceinline__ int b1_wait_ge(const int* c, int target, int* err, long long timeout_ns) {
  const unsigned long long t0 = b1_gtime();
  for (unsigned n = 0;; ++n) {
    if (b1_ld_acquire(c) >= target) return 1;
    if ((n & 7u) == 7u) {
      if (b1_ld_relaxed(err) != 0) return 0;
      if (static_cast<long long>(b1_gtime() - t0) > timeout_ns) {
        atomicOr(err, 1);
        return 0;
      }
    }
  }
}

// Every thread's partial stores (and slice 0's cache stores) precede the CTA's acq_rel ticket on the pair's arrival
// counter. The last nm arrivers merge. With nm == 1 the last one goes ahead and resets the counter at once (no CTA
// reads it again in this launch). With nm > 1 each waits, hang-guarded, for the remaining arrivals; at most nm <= 128
// CTAs ever wait, fewer than the grid's resident slots, and every other CTA finishes without waiting, so the
// arrivals they wait for always get an SM. Returns the merger index (0 .. nm - 1), or < 0: not a merger, or skipped
// after an error (sticky err: a timed-out launch leaves the counters dirty, so later launches skip their merges).
__device__ __forceinline__ int b1_arrive(const B1Args& a, int pair, int tid, int* sflag) {
  b1_fence();
  __syncthreads();
  if (tid == 0) {
    int* c = a.cnt + 2 * pair;
    const int ticket = b1_atom_add(c, 1);
    int mi = ticket - (a.ns - a.nm);
    if (mi >= a.nm) {
      atomicOr(a.err, 2);
      mi = -2;
    } else if (mi >= 0) {
      if (a.nm == 1) atomicExch(c, 0);
      // The error word first: after a timeout the counters stay dirty, and a ticket drawn from a dirty counter must
      // never lead to a merge of partials that are not all this launch's.
      if (b1_ld_relaxed(a.err) != 0) mi = -2;
      else if (a.nm > 1 && !b1_wait_ge(c, a.ns, a.err, a.timeout_ns)) mi = -2;
    }
    sflag[0] = mi;
    sflag[1] = ticket;
  }
  __syncthreads();
  const int mi = sflag[0];
  if (mi >= 0) b1_fence();   // acquire side, for every thread that reads the peers' data
  return mi;
}

// A merger has retired all its reads: the last of the nm resets both counters (nm > 1) for the next launch.
__device__ __forceinline__ void b1_merge_done(const B1Args& a, int pair, int tid) {
  if (a.nm > 1 && tid == 0) {
    int* c = a.cnt + 2 * pair;
    if (b1_atom_add(c + 1, 1) == a.nm - 1) {
      atomicExch(c, 0);
      atomicExch(c + 1, 0);
    }
  }
}

// ---- merge: rows r0 .. r0 + rpm - 1 (rpm = R / nm, r0 = mi rpm) of the pair over all ns slots, plus the block's new
// tokens (causal: token j sees new tokens i <= j), then out = RMSNorm(o v_scale / l) x sigmoid(gate) in bf16.
// Everything is staged into shared memory first with cp.async.cg (L2, one round trip): the rows' partials, their
// m / l rows, and the new keys / values read back from the cache rows slice 0 stored. Then 16 threads x 4 dims per
// row stream: P rows per pass, gpr slot streams per row, an online merge from shared memory. Cold code (it runs once,
// at the end): loops are kept rolled.
__device__ __forceinline__ void b1_acc(float& M, float& Ls, float (&A)[4], float m, float l, const float (&v)[4]) {
  const float mn = fmaxf(M, m);
  const float u = mn == -INFINITY ? 0.f : mn;
  const float al = ex2(M - u), w = ex2(m - u);
  Ls = Ls * al + l * w;
#pragma unroll
  for (int e = 0; e < 4; ++e) A[e] = A[e] * al + v[e] * w;
  M = mn;
}

template <int NT, int L>
__device__ void b1_merge(const B1Args& a, const B1Item& it, int mi, int tid, const uint8_t* q8s, uint8_t* scr,
                         float ksv, float vsv, int flags) {
  constexpr int R = 16 * L, NG = NT / 16;
  const int ns = a.ns, nsp = a.nsp;
  const int rpm = R / a.nm, r0 = mi * rpm;
  float* so = reinterpret_cast<float*>(scr);                      // [rpm][ns][64]
  float* sm = so + static_cast<size_t>(rpm) * ns * HD;            // [rpm][nsp]
  float* sl = sm + rpm * nsp;                                     // [rpm][nsp]
  uint8_t* nk8 = reinterpret_cast<uint8_t*>(sl + rpm * nsp);     // [2][L][64]
  uint8_t* nv8 = nk8 + 2 * L * HD;
  float* gm = reinterpret_cast<float*>(nv8 + 2 * L * HD);        // [NG]
  float* gl = gm + NG;                                            // [NG]
  float* go = gl + NG;                                            // [NG][64]
  const long long prow0 = static_cast<long long>(it.pair) * R + r0;
  {
    const float* osrc = a.o_part + prow0 * ns * HD;
    const int no = rpm * ns * 16;
#pragma unroll 1
    for (int c = tid; c < no; c += NT) cp16(su32(so) + c * 16, osrc + c * 4, 16u);
    const float* msrc = a.m_part + prow0 * nsp;
    const float* lsrc = a.l_part + prow0 * nsp;
    const int nml = rpm * nsp / 4;
#pragma unroll 1
    for (int c = tid; c < nml; c += NT) {
      cp16(su32(sm) + c * 16, msrc + c * 4, 16u);
      cp16(su32(sl) + c * 16, lsrc + c * 4, 16u);
    }
    if (tid < 16 * L) {   // (k / v, head, token, 16-byte quarter)
      const int kv = tid / (8 * L), rem = tid - kv * 8 * L, hh = rem / (4 * L), i = (rem >> 2) - hh * L, qq = rem & 3;
      const long long row = a.loc[static_cast<long long>(it.b) * L + i];
      cp16(su32((kv ? nv8 : nk8) + (hh * L + i) * HD + qq * 16),
           (kv ? a.vc : a.kc) + row * (static_cast<long long>(a.hkv) * HD) + (it.h0 + hh) * HD + qq * 16, 16u);
    }
    cp_commit();
    cp_wait<0>();
  }
  __syncthreads();
  const int grp = tid >> 4, d4 = (tid & 15) * 4;
  const int P = rpm < NG ? rpm : NG;   // rows per pass (powers of 2: P divides rpm and NG)
  const int gpr = NG / P;              // slot streams per row
  const float scale = a.scale_log2 * ksv;
#pragma unroll 1
  for (int p0 = 0; p0 < rpm; p0 += P) {
    const int lr = p0 + grp / gpr, sg = grp & (gpr - 1);
    float M = -INFINITY, Ls = 0.f, A[4] = {0.f, 0.f, 0.f, 0.f};
    if (!(flags & B1F_NO_MERGE)) {
#pragma unroll 1
      for (int s = sg; s < ns; s += gpr) {
        const float4 ow = *reinterpret_cast<const float4*>(so + (static_cast<size_t>(lr) * ns + s) * HD + d4);
        const float v[4] = {ow.x, ow.y, ow.z, ow.w};
        b1_acc(M, Ls, A, sm[lr * nsp + s], sl[lr * nsp + s], v);
      }
    }
    if ((tid & 15) == 0) {
      gm[grp] = M;
      gl[grp] = Ls;
    }
    *reinterpret_cast<float4*>(go + grp * HD + d4) = make_float4(A[0], A[1], A[2], A[3]);
    __syncthreads();
    // Group grp < P finishes row p0 + grp; the others repeat row p0 + P - 1 without storing, so the shuffles below
    // run in every warp unconditionally.
    const bool fin = grp < P;
    const int fg = fin ? grp : P - 1;
    const int e0 = fg * gpr;
    const int pr = r0 + p0 + fg;
    const int hh = pr / (8 * L), rr = pr - hh * 8 * L, j = rr >> 3, gq = rr & 7;
    const int qhead = (it.h0 + hh) * GQ + gq;
    const long long tok = static_cast<long long>(it.b) * L + j;
    const uint2 graw = *reinterpret_cast<const uint2*>(a.qkv + tok * a.sq + 10 * a.hkv * HD + qhead * HD + d4);
    float qf[4];
    b1_e4m3x4(*reinterpret_cast<const uint32_t*>(q8s + b1_q8_off<L>(pr, d4)), qf);
    float Mx = -INFINITY, Lt = 0.f, O[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int e = 0; e < gpr; ++e) {
      const float4 ov = *reinterpret_cast<const float4*>(go + (e0 + e) * HD + d4);
      const float v[4] = {ov.x, ov.y, ov.z, ov.w};
      b1_acc(Mx, Lt, O, gm[e0 + e], gl[e0 + e], v);
    }
#pragma unroll 1
    for (int i = 0; i < L; ++i) {   // the block's own tokens
      float kf[4], vf[4];
      b1_e4m3x4(*reinterpret_cast<const uint32_t*>(nk8 + (hh * L + i) * HD + d4), kf);
      b1_e4m3x4(*reinterpret_cast<const uint32_t*>(nv8 + (hh * L + i) * HD + d4), vf);
      float dd = qf[0] * kf[0] + qf[1] * kf[1] + qf[2] * kf[2] + qf[3] * kf[3];
      dd += __shfl_xor_sync(0xffffffffu, dd, 1);
      dd += __shfl_xor_sync(0xffffffffu, dd, 2);
      dd += __shfl_xor_sync(0xffffffffu, dd, 4);
      dd += __shfl_xor_sync(0xffffffffu, dd, 8);
      b1_acc(Mx, Lt, O, i <= j ? dd * scale : -INFINITY, 1.f, vf);
    }
    const float rl = __fdividef(vsv, Lt);   // Lt >= 1; the RMSNorm below cancels any rounding of this factor
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      O[e] *= rl;
      ss += O[e] * O[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float gv[4] = {bf16f(graw.x & 0xffffu), bf16f(graw.x >> 16), bf16f(graw.y & 0xffffu), bf16f(graw.y >> 16)};
    uint32_t yb[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) yb[e] = b1_bf16(O[e] * inv * __fdividef(1.f, 1.f + __expf(-gv[e])));
    if (fin)
      *reinterpret_cast<uint2*>(a.out + tok * (8 * a.hkv * HD) + qhead * HD + d4) =
          make_uint2(yb[0] | (yb[1] << 16), yb[2] | (yb[3] << 16));
    __syncthreads();
  }
}

#ifdef OKCB1_LAB
__device__ __forceinline__ void b1_stamps_flush(const B1Args& a, long long* stm, int tid, int hit, int mi, int ticket) {
  if (stm != nullptr && tid == 0) {
    stm[11] = static_cast<long long>(b1_gtime());
    stm[12] = clock64();
    stm[13] = ticket;
    stm[14] = hit | ((mi >= 0) ? 2 : 0) | ((mi == -2) ? 4 : 0);
    stm[15] = b1_smid();
    const long long cta = (static_cast<long long>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    long long* dst = a.stamps + cta * B1_NSTAMP;
    for (int k = 0; k < B1_NSTAMP; ++k) dst[k] = stm[k];
  }
}
#endif

// ================================================================================================================
// q_len 1: b1_dec_kernel<NW, DW, P1>. NW warps; each owns the 32-token tiles w, w + NW, ... of its slice (both KV
// heads' 128-byte K and V rows: one gather row per token) and streams them through its own DW-stage cp.async ring with
// DW tiles in flight (the stage of tile k is refilled with tile k + DW right after tile k is consumed), page-table
// entries 2 DW tiles ahead. 16 block-diagonal query rows (8 per head) as attn_dec_kernel: QK^T by E4M3 m16n8k32,
// lazily rescaled online softmax, P V by f16 m16n8k16 with P in fp16. The warps are combined in shared memory into
// one partial per CTA.
// ================================================================================================================
template <int NW, int DW>
struct B1Dec {
  static constexpr int NT = NW * 32;
  static constexpr int TW = 32;                          // tokens per warp tile
  static constexpr int WSTAGE = TW * 256;                // K rows then V rows (128 B each)
  static constexpr int IDXN = 2 * DW <= 4 ? 4 : (2 * DW <= 8 ? 8 : 16);   // page-table entry slots (tiles) per
                                                         // warp: >= 2 DW, a power of 2
  static constexpr int WRING = DW * WSTAGE + IDXN * TW * 4;
  static constexpr int QS = NW * WRING;                  // [16][64] E4M3 queries (kept for the merge)
  static constexpr int MISC = QS + 16 * 64;              // 16 ints, then B1_NSTAMP stamps
  static constexpr int SMEM = MISC + 64 + 8 * B1_NSTAMP;
  static constexpr int MERGE_CAP = QS;                   // the merge stages over the rings
};

template <int NW, int DW, bool P1>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 2 : 1)
b1_dec_kernel(const __grid_constant__ B1Args a) {
  using C = B1Dec<NW, DW>;
  constexpr int NT = C::NT, TW = C::TW;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* ring = smem + warp * C::WRING;
  int* idxr = reinterpret_cast<int*>(ring + DW * C::WSTAGE);   // [IDXN][TW]
  uint8_t* qs = smem + C::QS;
  int* misc = reinterpret_cast<int*>(smem + C::MISC);
#ifdef OKCB1_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  const int flags = a.flags;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < B1_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#else
  constexpr int flags = 0;
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch

  B1Item it = b1_item_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int nmine = 0;   // this warp's tiles: warp + NW k
  auto set_tiles = [&]() {
    const int ntl = it.end > it.start ? (it.end - it.start + TW - 1) / TW : 0;
    nmine = ntl > warp ? (ntl - warp + NW - 1) / NW : 0;
  };
  auto issue_idx = [&](int k) {   // page-table entries of this warp's k-th tile (lane = token)
    if (flags & B1F_FLAT_PT) return;
    const int tt = it.start + (warp + NW * k) * TW + lane;
    const bool ok = (k < nmine) && (tt < it.end);
    const int* src = P1 ? ptb + tt : ptb + tt / a.page;
    cp4(su32(idxr + (k & (C::IDXN - 1)) * TW + lane), ok ? src : ptb, ok ? 4u : 0u);
  };
  // Lane = (token group of 4, 16-byte column c): tokens (lane >> 3) + 4i, i < 8; K and V share the row.
  const int cl = lane & 7, tl0 = lane >> 3;
  const uint8_t* kcol = a.kc + it.h0 * HD + cl * 16;
  const uint8_t* vcol = a.vc + it.h0 * HD + cl * 16;
  auto issue_data = [&](int k) {   // K / V rows of this warp's k-th tile into stage k % DW
    if (k < nmine && !(flags & B1F_NO_KV)) {
      const int* ix = idxr + (k & (C::IDXN - 1)) * TW;
      const uint32_t st = su32(ring + (k % DW) * C::WSTAGE);
      const int t0 = it.start + (warp + NW * k) * TW;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tok = tl0 + 4 * i;
        const int tt = t0 + tok;
        const bool ok = tt < it.end;
        long long row;
        if (flags & B1F_FLAT_PT) row = tt;
        else row = P1 ? static_cast<long long>(ix[tok]) : static_cast<long long>(ix[tok]) * a.page + (tt % a.page);
        const long long off = ok ? row * rowb : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kcol + off, ok ? 16u : 0u);
        cp16(dst + TW * 128, vcol + off, ok ? 16u : 0u);
      }
    }
  };

  // Page-table entries of the predicted slice (2 DW tiles), in flight while seq_lens loads; re-fetched only if the
  // prediction missed.
  if (!(flags & B1F_NO_SPEC)) {
    set_tiles();
#pragma unroll 1
    for (int k = 0; k < C::IDXN; ++k) issue_idx(k);
    cp_commit();
    cp_wait<0>();
    __syncwarp();
    b1_item_resolve<TW>(a, it, seq_in);
    set_tiles();
    if (!it.hit) {
#pragma unroll 1
      for (int k = 0; k < C::IDXN; ++k) issue_idx(k);
      cp_commit();
      cp_wait<0>();
      __syncwarp();
    }
  } else {
    b1_item_resolve<TW>(a, it, seq_in);
    set_tiles();
#pragma unroll 1
    for (int k = 0; k < C::IDXN; ++k) issue_idx(k);
    cp_commit();
    cp_wait<0>();
    __syncwarp();
  }
  B1_STAMP34(2);
  // K / V of this warp's first DW tiles, one cp.async group each, before the PDL wait (the cache rows read here were
  // written before this launch; only qkv comes from the previous kernel).
#pragma unroll 1
  for (int k = 0; k < DW; ++k) {
    issue_data(k);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // PDL: qkv is complete past here
  B1_STAMP34(3);

  uint4 qraw[B1Q<1, NT>::PER];
  b1_load_q<1, NT>(a, it, tid, qraw);
  const bool owner = it.s == 0 && !(flags & B1F_NO_NEWKV);
  uint4 kraw[B1N<1, NT>::PER];
  if (it.s == 0) b1_prefetch_gate<1>(a, it, tid);
  if (owner) b1_load_newkv<1, NT>(a, it, tid, kraw);
  b1_finish_q<1, NT>(a, it, tid, qraw, qs);
  if (owner) b1_finish_newkv<1, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv);
  __syncthreads();
  B1_STAMP34(4);

  // Query A fragments (m16n8k32 E4M3, row-major, block-diagonal: rows 0-7 head h0 on k bytes 0-63, rows 8-15 head
  // h0 + 1 on bytes 64-127).
  uint32_t qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int base = 32 * (ks & 1);
    const bool ha = ks < 2;
    qa[ks][0] = ha ? lds(qs, g * 64 + base + 4 * t) : 0u;
    qa[ks][1] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 4 * t);
    qa[ks][2] = ha ? lds(qs, g * 64 + base + 16 + 4 * t) : 0u;
    qa[ks][3] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 16 + 4 * t);
  }
  const float scale = a.scale_log2 * ksv;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  int koff[4][2];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    koff[ks][0] = swz(g, 32 * ks + 4 * t);
    koff[ks][1] = swz(g, 32 * ks + 16 + 4 * t);
  }
  int voff[4][2];
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int e = 0; e < 2; ++e) voff[q][e] = swz(2 * t + e, 32 * q + 4 * g);

#pragma unroll 1
  for (int k = 0; k < nmine; ++k) {
    cp_wait<DW - 1>();   // tile k's group (DW - 1 younger groups may still be in flight)
    __syncwarp();
    if (k == 0) B1_STAMP34(5);
    if (!(flags & B1F_NO_MMA)) {
      const uint8_t* Ks = ring + (k % DW) * C::WSTAGE;
      const uint8_t* Vs = Ks + TW * 128;
      const int t0 = it.start + (warp + NW * k) * TW;
      float v0[8], v1[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          mma_e4m3(sc, qa[ks], lds(Ks, nt * 1024 + koff[ks][0]), lds(Ks, nt * 1024 + koff[ks][1]));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          v0[2 * nt + i] = sc[i] * scale;
          v1[2 * nt + i] = sc[2 + i] * scale;
        }
      }
      if (t0 + TW > it.end) {   // the slice's last, partial tile
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int i = 0; i < 2; ++i)
            if (t0 + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
      }
      float a0, a1;
      if (softmax_rows<8>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
        for (int jn = 0; jn < 16; ++jn) {
          o[jn][0] *= a0; o[jn][1] *= a0; o[jn][2] *= a1; o[jn][3] *= a1;
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint32_t pa[4] = {pack_h2(v0[4 * kk], v0[4 * kk + 1]), pack_h2(v1[4 * kk], v1[4 * kk + 1]),
                                pack_h2(v0[4 * kk + 2], v0[4 * kk + 3]), pack_h2(v1[4 * kk + 2], v1[4 * kk + 3])};
        const uint8_t* Vk = Vs + 128 * 16 * kk;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint32_t wa = lds(Vk, voff[q][0]), wb = lds(Vk, voff[q][1]);
          const uint32_t wc = lds(Vk, voff[q][0] + 1024), wd = lds(Vk, voff[q][1] + 1024);
          const uint32_t x1 = __byte_perm(wa, wb, 0x5140), y1 = __byte_perm(wa, wb, 0x7362);
          const uint32_t x2 = __byte_perm(wc, wd, 0x5140), y2 = __byte_perm(wc, wd, 0x7362);
          mma_f16(o[4 * q + 0], pa, e4m3x2_h2(x1), e4m3x2_h2(x2));
          mma_f16(o[4 * q + 1], pa, e4m3x2_h2(x1 >> 16), e4m3x2_h2(x2 >> 16));
          mma_f16(o[4 * q + 2], pa, e4m3x2_h2(y1), e4m3x2_h2(y2));
          mma_f16(o[4 * q + 3], pa, e4m3x2_h2(y1 >> 16), e4m3x2_h2(y2 >> 16));
        }
      }
    }
    __syncwarp();            // every lane is done with stage k % DW
    issue_data(k + DW);      // refill it with tile k + DW (its entries landed with tile k's group or earlier)
    issue_idx(k + C::IDXN);  // and tile k's entry slot with tile k + IDXN's entries
    cp_commit();
  }
  cp_wait<0>();
  B1_STAMP34(6);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

  // Combine the warps (shared memory, over the rings) into this CTA's partial of the pair's 16 rows. Rows of 128
  // columns padded to 132 floats: the float4 stores below are bank-conflict free.
  constexpr int SOW = 132;
  __syncthreads();
  float* so = reinterpret_cast<float*>(smem);   // [NW][16][SOW]
  float* smx = so + NW * 16 * SOW;              // [NW][16]
  float* slx = smx + NW * 16;
  if (t == 0) {
    smx[warp * 16 + g] = m0; smx[warp * 16 + 8 + g] = m1;
    slx[warp * 16 + g] = l0; slx[warp * 16 + 8 + g] = l1;
  }
  // Output column n of n8 tile jn = 4q + r holds dim d = 4 (8q + n) + r (the V fragments' order): for fixed (q, n) the
  // four r are consecutive dims.
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int d = 4 * (8 * q + 2 * t + i);
      *reinterpret_cast<float4*>(so + (warp * 16 + g) * SOW + d) =
          make_float4(o[4 * q][i], o[4 * q + 1][i], o[4 * q + 2][i], o[4 * q + 3][i]);
      *reinterpret_cast<float4*>(so + (warp * 16 + 8 + g) * SOW + d) =
          make_float4(o[4 * q][2 + i], o[4 * q + 1][2 + i], o[4 * q + 2][2 + i], o[4 * q + 3][2 + i]);
    }
  __syncthreads();
  if (tid < 128) {
    const int row = tid >> 3, hh = row >> 3, dd = (tid & 7) * 8;
    float mm = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w) mm = fmaxf(mm, smx[w * 16 + row]);
    const float mu = mm == -INFINITY ? 0.f : mm;
    float wt[NW], ll = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      wt[w] = ex2(smx[w * 16 + row] - mu);
      ll += wt[w] * slx[w * 16 + row];
    }
    const long long prow = static_cast<long long>(it.pair) * 16 + row;   // pair row hh * 8 + g
    if ((tid & 7) == 0) {
      a.m_part[prow * a.nsp + it.s] = mm;
      a.l_part[prow * a.nsp + it.s] = ll;
    }
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc[e] = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) acc[e] += wt[w] * so[(w * 16 + row) * SOW + hh * 64 + dd + e];
    }
    float* op = a.o_part + (prow * a.ns + it.s) * HD + dd;
    *reinterpret_cast<float4*>(op) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(op + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
  }
  B1_STAMP34(7);
  const int mi = b1_arrive(a, it.pair, tid, misc);
  B1_STAMP34(8);
  if (mi >= 0) {
    b1_merge<NT, 1>(a, it, mi, tid, qs, smem, ksv, vsv, flags);
    B1_STAMP34(10);
    b1_merge_done(a, it.pair, tid);
  }
#ifdef OKCB1_LAB
  b1_stamps_flush(a, stm, tid, it.hit, mi, misc[1]);
#endif
}

// ================================================================================================================
// q_len 8 (batch 1): b1_ver_kernel<DEPTH, P1>, the attn_ver8_kernel tile (v29: two warpgroups, one per KV head, 64 rows
// each = 8 tokens x 8 query heads; E4M3 wgmma QK^T from the 128-byte-swizzled cp.async ring; P = 2^(x - (m - 8))
// rounded to E4M3 and an E4M3 wgmma P V against V transposed in shared memory; strict max update, P <= 256), on one
// slice, with RoPE'd queries (sliding layers) and per-row window bounds on the slice's first tile.
// ================================================================================================================
template <int DEPTH>
struct B1Ver {
  static constexpr int STAGE = TN * 256;                 // K 8 KB | V 8 KB (64 tokens, both heads)
  static constexpr int VT = DEPTH * STAGE;               // [2 heads][64 rows p(d)][128 B] E4M3, SW128
  static constexpr int QT = VT + 2 * 8192;               // [64 rows][128 B] E4M3 queries, both heads (kept for the merge)
  static constexpr int IDX = QT + 8192;                  // [IDXN][TN] page-table entries
  static constexpr int IDXN = 2 * DEPTH <= 8 ? 8 : 16;   // >= 2 DEPTH, a power of 2
  static constexpr int MISC = IDX + IDXN * TN * 4;       // 16 ints, then B1_NSTAMP stamps
  static constexpr int SMEM = MISC + 64 + 8 * B1_NSTAMP + 1024;   // + 1024-byte alignment slack
  static constexpr int MERGE_CAP = QT;                   // the merge stages over the ring and Vt
};

template <int DEPTH, bool P1>
__global__ void __launch_bounds__(256, 2)
b1_ver_kernel(const __grid_constant__ B1Args a) {
  using C = B1Ver<DEPTH>;
  constexpr int NT = 256, STAGE = C::STAGE, R = 128;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;
  uint8_t* vt = smem + C::VT;
  uint8_t* qt = smem + C::QT;
  int* idxr = reinterpret_cast<int*>(smem + C::IDX);
  int* misc = reinterpret_cast<int*>(smem + C::MISC);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
#ifdef OKCB1_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  const int flags = a.flags;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < B1_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#else
  constexpr int flags = 0;
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch

  B1Item it = b1_item_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int ntiles = 0;
  auto set_tiles = [&]() { ntiles = it.end > it.start ? (it.end - it.start + TN - 1) / TN : 0; };
  auto issue_idx = [&](int x) {
    if (flags & B1F_FLAT_PT) return;
    if (tid < TN) {
      const int tt = it.start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < it.end);
      cp4(su32(idxr + (x & (C::IDXN - 1)) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / a.page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles && !(flags & B1F_NO_KV)) {
      const int* ix = idxr + (x & (C::IDXN - 1)) * TN;
      const uint32_t st = su32(ring + (x % DEPTH) * STAGE);
      const int cl = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = (tid >> 3) + 32 * i;
        const int tt = it.start + x * TN + tok;
        const bool ok = tt < it.end;
        long long row;
        if (flags & B1F_FLAT_PT) row = tt;
        else row = P1 ? static_cast<long long>(ix[tok]) : static_cast<long long>(ix[tok]) * a.page + (tt % a.page);
        const long long off = ok ? row * rowb + it.h0 * HD + cl * 16 : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, a.kc + off, ok ? 16u : 0u);
        cp16(dst + TN * 128, a.vc + off, ok ? 16u : 0u);
      }
    }
  };

  if (!(flags & B1F_NO_SPEC)) {
    set_tiles();
#pragma unroll 1
    for (int x = 0; x < DEPTH; ++x) issue_idx(x);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    b1_item_resolve<TN>(a, it, seq_in);
    set_tiles();
    if (!it.hit) {   // the prediction missed (CTA-uniform): this slice's entries again
#pragma unroll 1
      for (int x = 0; x < DEPTH; ++x) issue_idx(x);
      cp_commit();
      cp_wait<0>();
      __syncthreads();
    }
  } else {
    b1_item_resolve<TN>(a, it, seq_in);
    set_tiles();
#pragma unroll 1
    for (int x = 0; x < DEPTH; ++x) issue_idx(x);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  B1_STAMP34(2);
  // Data prologue: tiles 0 .. DEPTH - 2 and page-table entries DEPTH .. 2 DEPTH - 2, before the PDL wait.
#pragma unroll 1
  for (int k = 0; k < DEPTH - 1; ++k) {
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // PDL: qkv is complete past here
  B1_STAMP34(3);

  uint4 qraw[B1Q<8, NT>::PER];
  b1_load_q<8, NT>(a, it, tid, qraw);
  const bool owner = it.s == 0 && !(flags & B1F_NO_NEWKV);
  uint4 kraw[B1N<8, NT>::PER];
  if (it.s == 0) b1_prefetch_gate<8>(a, it, tid);
  if (owner) b1_load_newkv<8, NT>(a, it, tid, kraw);
  b1_finish_q<8, NT>(a, it, tid, qraw, qt);
  if (owner) b1_finish_newkv<8, NT>(a, it, tid, kraw, 1.f / ksv, 1.f / vsv);
  fence_async_smem();
  __syncthreads();
  B1_STAMP34(4);

  const float scale = a.scale_log2 * ksv;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  uint32_t pa[2][4];   // P (E4M3) A fragments of the two k32 steps; live until PV(j) has been waited for
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint64_t vd0 = gdesc(su32(vt) + wg * 8192, 1024);
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  const int prow = 16 * wl + (lane & 15);
  const uint32_t sdst = su32(vt) + wg * 8192 + prow * 128;
  // Rows 16 wl + g are block token 2 wl, rows 16 wl + 8 + g token 2 wl + 1: their first attended positions.
  const int lb0 = it.seq + 2 * wl - a.window + 1;

#pragma unroll 1
  for (int j = 0; j < ntiles; ++j) {
    cp_wait<DEPTH - 2>();
    fence_async_smem();
    __syncthreads();
    if (j == 0) B1_STAMP34(5);
    issue_data(j + DEPTH - 1);
    issue_idx(j + 2 * DEPTH - 1);
    cp_commit();
    if (flags & B1F_NO_MMA) continue;
    const uint32_t Vs = su32(ring + (j % DEPTH) * STAGE + TN * 128);
    float sc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sc[i] = 0.f;
    const uint64_t kd = kd0 + static_cast<uint64_t>((j % DEPTH) * (STAGE >> 4));
    wg_fence();
    wg_qk(sc, qd, kd, 0);
    wg_qk(sc, qd + 2, kd + 2, 1);
    wg_commit();
    {   // this head's V tile -> Vt half (j & 1), while QK(j) runs
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * (j & 1) + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
      fence_async_smem();
    }
    wg_wait<0>();   // QK(j), and PV(j-1) before it
    const int tbase = it.start + j * TN;
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    if (tbase + TN > it.end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    if (a.window > 0 && tbase < it.lo + 8) {   // per-row window start (only the slice holding lo .. lo + 7)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tt = tbase + 8 * nt + 2 * t + i;
          if (tt < lb0) v0[2 * nt + i] = -INFINITY;
          if (tt < lb0 + 1) v1[2 * nt + i] = -INFINITY;
        }
    }
    float a0, a1;
    if (softmax_rows_f8<16, 0>(v0, v1, scale, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
      }
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      pa[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
      pa[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
      pa[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
      pa[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
    }
    bar_named(1 + wg, 128);   // this head's Vt half is complete
    wg_fence();
    const uint64_t vd = vd0 + static_cast<uint64_t>((j & 1) * (64 >> 4));
    wg_pv8(o, pa[0], vd);
    wg_pv8(o, pa[1], vd + (32 >> 4));
    wg_commit();   // PV(j) completes under the next tile's barrier, copies and V transpose
  }
  wg_wait<0>();
  cp_wait<0>();
  B1_STAMP34(6);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  constexpr float OFF = 8.f;
  const long long p0 = static_cast<long long>(it.pair) * R + wg * 64 + 16 * wl + g, p1 = p0 + 8;   // pair rows
  if (t == 0) {
    a.m_part[p0 * a.nsp + it.s] = m0 - OFF;   // -inf stays -inf (empty slice)
    a.l_part[p0 * a.nsp + it.s] = l0;
    a.m_part[p1 * a.nsp + it.s] = m1 - OFF;
    a.l_part[p1 * a.nsp + it.s] = l1;
  }
  // Accumulator column n = 8nt + 2t + i is head dim 16 (nt >> 1) + 4t + 2i + (nt & 1).
  float* o0p = a.o_part + (p0 * a.ns + it.s) * HD;
  float* o1p = a.o_part + (p1 * a.ns + it.s) * HD;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float4*>(o0p + 16 * c + 4 * t) = make_float4(o[8 * c], o[8 * c + 4], o[8 * c + 1], o[8 * c + 5]);
    *reinterpret_cast<float4*>(o1p + 16 * c + 4 * t) = make_float4(o[8 * c + 2], o[8 * c + 6], o[8 * c + 3], o[8 * c + 7]);
  }
  B1_STAMP34(7);
  const int mi = b1_arrive(a, it.pair, tid, misc);
  B1_STAMP34(8);
  if (mi >= 0) {
    b1_merge<NT, 8>(a, it, mi, tid, qt, smem, ksv, vsv, flags);
    B1_STAMP34(10);
    b1_merge_done(a, it.pair, tid);
  }
#ifdef OKCB1_LAB
  b1_stamps_flush(a, stm, tid, it.hit, mi, misc[1]);
#endif
}

}  // namespace okc34
"""

_B1_HOST_34 = r"""
// ---- v35b: v34b_mix's T <= 8 launcher (decode kinds 0 / 1), unchanged but for the names
template <typename K>
static void b1_go34(K kernel, size_t smem, int threads, dim3 grid, const okc34::B1Args& args) {
  static const void* configured[32] = {};
  static int nconf = 0;
  bool seen = false;
  for (int i = 0; i < nconf; ++i) seen = seen || configured[i] == reinterpret_cast<const void*>(kernel);
  if (!seen) {
    TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) ==
                    cudaSuccess, "attn_b1: cannot set the shared-memory size");
    if (nconf < 32) configured[nconf++] = reinterpret_cast<const void*>(kernel);
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args);
  TORCH_CHECK(e == cudaSuccess, "attn_b1 launch: ", cudaGetErrorString(e));
}

void attn_b1_34(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq, torch::Tensor o_part,
             torch::Tensor m_part, torch::Tensor l_part, torch::Tensor cnt, torch::Tensor out, torch::Tensor stamps,
             int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk, int64_t capl, int64_t nm,
             double scale_log2, int64_t window, int64_t kind, int64_t flags, int64_t cnt_off, int64_t err_off,
             int64_t timeout_ns) {
  okc34::B1Args a{};
  a.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  a.sq = qkv.stride(0);
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = pt.data_ptr<int>();
  a.spt = pt.stride(0);
  a.page = static_cast<int>(page);
  a.kc = kc.data_ptr<uint8_t>();
  a.vc = vc.data_ptr<uint8_t>();
  a.hkv = static_cast<int>(hkv);
  a.ksp = ks.data_ptr<float>();
  a.vsp = vs.data_ptr<float>();
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  a.freq = freq.numel() > 0 ? freq.data_ptr<float>() : nullptr;
  a.scale_log2 = static_cast<float>(scale_log2);
  a.ns = static_cast<int>(ns);
  a.nsp = static_cast<int>((ns + 3) / 4 * 4);
  a.chunk = static_cast<int>(chunk);
  a.capl = static_cast<int>(capl);
  a.nm = static_cast<int>(nm);
  a.window = static_cast<int>(window);
  a.o_part = o_part.data_ptr<float>();
  a.m_part = m_part.data_ptr<float>();
  a.l_part = l_part.data_ptr<float>();
  a.cnt = cnt.data_ptr<int>() + cnt_off;
  a.err = cnt.data_ptr<int>() + err_off;
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.stamps = stamps.numel() > 0 ? reinterpret_cast<long long*>(stamps.data_ptr<int64_t>()) : nullptr;
  a.flags = static_cast<int>(flags);
  a.timeout_ns = timeout_ns;
  const int B = static_cast<int>(seq_lens.size(0));
  const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(hkv / 2), static_cast<unsigned>(B));
  const bool p1 = page == 1;
#define B1_DEC(NW, DW) do { if (p1) b1_go34(okc34::b1_dec_kernel<NW, DW, true>, okc34::B1Dec<NW, DW>::SMEM, NW * 32, grid, a); \
                            else b1_go34(okc34::b1_dec_kernel<NW, DW, false>, okc34::B1Dec<NW, DW>::SMEM, NW * 32, grid, a); } while (0)
#define B1_VER(DP) do { if (p1) b1_go34(okc34::b1_ver_kernel<DP, true>, okc34::B1Ver<DP>::SMEM, 256, grid, a); \
                        else b1_go34(okc34::b1_ver_kernel<DP, false>, okc34::B1Ver<DP>::SMEM, 256, grid, a); } while (0)
  // kind (python _b1_plan): q_len 1: 0 = 4 warps x 3 stages (2 CTAs / SM), 1 = 8 warps x 3 stages (1 CTA / SM);
  // q_len 8: 10 = 4-stage ring. Bench builds add 2 = 4 warps x 2 stages, 3 = 8 warps x 2 stages, 4 = 4 warps x 4
  // stages, 11 / 12 = 3 / 5-stage rings.
  if (L == 1) {
    if (kind == 1) B1_DEC(8, 3);
    else B1_DEC(4, 3);
  } else {
    TORCH_CHECK(false, "attn_b1_34: v35b routes no q_len-8 class to v34b's kernels");
  }
#undef B1_DEC
#undef B1_VER
}
"""

_B1_CPP_34 = r"""
void attn_b1_34(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
             torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq, torch::Tensor o_part,
             torch::Tensor m_part, torch::Tensor l_part, torch::Tensor cnt, torch::Tensor out, torch::Tensor stamps,
             int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk, int64_t capl, int64_t nm,
             double scale_log2, int64_t window, int64_t kind, int64_t flags, int64_t cnt_off, int64_t err_off,
             int64_t timeout_ns);
"""

# v31b: the pipelined verify kernel, the decode kernel with balanced slices, the fused group tail. The long wgmma
# operand lists are generated (@@...@@ placeholders) so they cannot be mistyped.
_ATTN_CUDA_WS_SRC = r"""
namespace okca {

// ======================================================================================= v31
// Warp-specialized verify kernel (FA3-style), fused group tails, decode kernel with a fused tail.

#ifdef OKCA_BENCH_VARIANTS
__device__ int g_dbg = 0;   // exploration only: phase skips (bench build)
#endif
__device__ __forceinline__ int read_dbg() {
#ifdef OKCA_BENCH_VARIANTS
  return *reinterpret_cast<volatile int*>(&g_dbg);
#else
  return 0;
#endif
}

constexpr int STAMP_OFF = 49152;   // bench stamps (dbg bit 256): 5 x uint32 %globaltimer per CTA, CTAs < 256
constexpr int CNT_OFF = 32768;   // the fused tails' arrival counters: [CNT_OFF, CNT_OFF + groups) of the shared buffer
constexpr int ERR_IDX = 65535;   // error code slot (never written in normal operation)
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
// Never called in practice: a branch to it ends a basic block (see the verify loop), and it records a code.
__device__ __noinline__ void hang_trap(int* err, int code) {
  atomicExch(err, code);
  __threadfence_system();
  asm volatile("trap;\n");
}
// Pin registers an asynchronous wgmma reads or writes at this point of the program (CUTLASS's
// warpgroup_fence_operand): no use is moved across it.
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
// A real (never executed) PTX use of the P fragments of an in-flight PV wgmma after its wait: ptxas otherwise
// treats wgmma A registers as dead at the issue, may give them to the next tile's P, and then hoists the PV wait
// above the softmax to protect them. never must be false at run time but unknown to the compiler.
__device__ __forceinline__ void keep_p(const uint32_t (&r)[2][4], int never, uint32_t addr) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %8, 0;\n"
               "@q st.shared.v4.b32 [%9], {%0, %1, %2, %3};\n@q st.shared.v4.b32 [%9], {%4, %5, %6, %7};\n}\n"
               ::"r"(r[0][0]), "r"(r[0][1]), "r"(r[0][2]), "r"(r[0][3]), "r"(r[1][0]), "r"(r[1][1]), "r"(r[1][2]),
               "r"(r[1][3]), "r"(never), "r"(addr) : "memory");
}
__device__ __forceinline__ void fence_regs_p(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(r[i][k])::"memory");
}
// S = Q K^T, first k-step: scale-d = 0, so the accumulator's previous values are not read.
__device__ __forceinline__ void wg_qk0(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {@@R32@@}, %32, %33, p, 1, 1;\n}\n"
      : @@OUT32@@
      : "l"(da), "l"(db), "r"(0));
}
// O += P Vt with the row sums: n72 = 64 head dims + 8 rows of E4M3 ones (columns 64-71 accumulate sum(P)).
__device__ __forceinline__ void wg_pv8_72(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {@@R36@@}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : @@INOUT36@@
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <int N>
__device__ __forceinline__ void wg_pvx(float (&d)[N], const uint32_t (&a)[4], uint64_t db) {
  if constexpr (N == 36) {
    wg_pv8_72(d, a, db);
  } else {
    wg_pv8(d, a, db);
  }
}

__device__ __forceinline__ float max16(const float (&v)[16]) {
  const float a0 = fmaxf(v[0], v[1]), a1 = fmaxf(v[2], v[3]), a2 = fmaxf(v[4], v[5]), a3 = fmaxf(v[6], v[7]);
  const float a4 = fmaxf(v[8], v[9]), a5 = fmaxf(v[10], v[11]), a6 = fmaxf(v[12], v[13]), a7 = fmaxf(v[14], v[15]);
  return fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
}
__device__ __forceinline__ float sum16(const float (&v)[16]) {
  const float a0 = v[0] + v[1], a1 = v[2] + v[3], a2 = v[4] + v[5], a3 = v[6] + v[7];
  const float a4 = v[8] + v[9], a5 = v[10] + v[11], a6 = v[12] + v[13], a7 = v[14] + v[15];
  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}
// 2^x on the FMA pipe (x <= 8 here): round-to-nearest split (1.5 * 2^23 trick), degree-3 minimax polynomial on
// [-0.5, 0.5] (relative error ~1e-4, far below the E4M3 rounding P gets next), exponent added to the bits.
// Inputs below -126 give 2^-126 (rounds to 0 in E4M3).
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -126.f);
  const float t = x + 12582912.f;
  const float r = t - 12582912.f;
  const float f = x - r;
  const int ji = __float_as_int(t) - 0x4B400000;
  float p = fmaf(f, 0.055008132f, 0.24220926f);
  p = fmaf(p, f, 0.69328284f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + (ji << 23));
}

// FA3's FP8 online softmax (Max_offset 8, strict max update) for one thread's share of rows g and g + 8,
// as softmax_rows_f8<16, 0>: after the update every row has x <= m, so p = 2^(x - (m - 8)) <= 256 < 448.
// LSUM: no FP32 row sums (the PV MMA's ones columns carry them, rescaled with the output). EXPP: every
// fourth element's 2^x on the FMA pipe. dbg (bench phase skips): 1 no MUFU (p = x), 32 no max (fixed 0).
template <bool LSUM, bool EXPP>
__device__ __forceinline__ bool ws_softmax(float (&v0)[16], float (&v1)[16], float scale, float& m0, float& m1,
                                           float& l0, float& l1, float& a0, float& a1, int dbg) {
  bool need = false;
  a0 = a1 = 1.f;
  if (!(dbg & 32)) {
    float x0 = max16(v0), x1 = max16(v1);
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
    x0 *= scale;
    x1 *= scale;
    need = __any_sync(0xffffffffu, (x0 > m0) || (x1 > m1));
    if (need) {
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
      a0 = ex2(m0 - u0);
      a1 = ex2(m1 - u1);
      m0 = n0;
      m1 = n1;
      if (!LSUM) {
        l0 *= a0;
        l1 *= a1;
      }
    }
  }
  const float u0 = m0 == -INFINITY ? 0.f : m0 - 8.f, u1 = m1 == -INFINITY ? 0.f : m1 - 8.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float y0 = fmaf(v0[i], scale, -u0), y1 = fmaf(v1[i], scale, -u1);
    if (dbg & 1) {
      v0[i] = y0;
      v1[i] = y1;
    } else if (EXPP && (i & 3) == 3) {
      v0[i] = ex2_poly(y0);
      v1[i] = ex2_poly(y1);
    } else {
      v0[i] = ex2(y0);
      v1[i] = ex2(y1);
    }
  }
  if (!LSUM) {
    l0 += sum16(v0);
    l1 += sum16(v1);
  }
  return need;
}

// ---- fused group tail ----
__device__ __forceinline__ void e4m3x4_f(uint32_t w, float (&f)[4]) {
  const uint32_t a = e4m3x2_h2(w & 0xffffu), c = e4m3x2_h2(w >> 16);
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  const float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
  f[0] = fa.x; f[1] = fa.y; f[2] = fc.x; f[3] = fc.y;
}
__device__ __forceinline__ uint32_t bf16_rne(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
// Byte offset of query row pr (pair row: head hh x 8L + token j x 8 + group g), dims d .. d+3, in the staged
// E4M3 queries: decode [16][64] linear; verify [64][128] (both heads per row, 128-byte swizzle).
template <int L>
__device__ __forceinline__ int q8_off(int pr, int d) {
  if (L == 1) return pr * HD + d;
  const int hh = pr >> 6, rr = pr & 63, byte = 64 * hh + d;
  return rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15);
}
// The block's new keys and values of the pair's two KV heads (RMSNorm on keys, E4M3 with the cache scales,
// as _new_kv) into shared memory [2][L][64] each, and stored to their cache rows. 32 L pieces of 8 values:
// a warp is either wholly active or wholly idle, so the shuffles are safe.
template <int NT, int L>
__device__ __forceinline__ void tail_new_kv(const uint16_t* qkv, long long sq, int b, int h0, int hkv,
                                            float ks, float vs, const long long* __restrict__ loc, uint8_t* kc,
                                            uint8_t* vc, uint8_t* nk8, uint8_t* nv8) {
  constexpr int NK = 2 * L * 8;
#pragma unroll 1
  for (int f0 = 0; f0 < 2 * NK; f0 += NT) {
    const int f = f0 + static_cast<int>(threadIdx.x);
    if (f < 2 * NK) {
      const bool isv = f >= NK;
      const int fl = isv ? f - NK : f;
      const int row = fl >> 3, sub = fl & 7, hh = row / L, i = row - hh * L;
      const long long tok = static_cast<long long>(b) * L + i;
      const uint4 raw = *reinterpret_cast<const uint4*>(qkv + tok * sq + (8 * hkv + (isv ? hkv : 0) + h0 + hh) * HD + sub * 8);
      float x[8];
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[2 * k] = bf16f(w[k] & 0xffffu);
        x[2 * k + 1] = bf16f(w[k] >> 16);
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (!isv) {
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = x[k] * inv / ks;
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = x[k] / vs;
      }
      const uint32_t w0 = f4_e4m3(x[0], x[1], x[2], x[3]), w1 = f4_e4m3(x[4], x[5], x[6], x[7]);
      *reinterpret_cast<uint2*>((isv ? nv8 : nk8) + (hh * L + i) * HD + sub * 8) = make_uint2(w0, w1);
      const long long off = loc[tok] * (static_cast<long long>(hkv) * HD) + (h0 + hh) * HD + sub * 8;
      *reinterpret_cast<uint2*>((isv ? vc : kc) + off) = make_uint2(w0, w1);
    }
  }
}

// The last CTA of a (request, KV-head pair) group: merges the group's ns partial states [B * hkv][nsl][8L][64]
// (m in the log2 domain, l and o sums relative to it) with the block's own L tokens (causal, FP32), then writes
// RMSNorm(o / l * v_scale) * sigmoid(gate) as bf16. 16 threads per row (4 dims each), NT / 16 rows per pass.
// What _newtok_merge does, without its launch.
template <int L, int NT>
__device__ void group_tail(int ns, int nsl, int b, int h0, int hkv, const float* __restrict__ m_part,
                           const float* __restrict__ l_part, const float* __restrict__ o_part, const uint8_t* q8s,
                           const uint16_t* qkv, long long sq, const long long* __restrict__ loc,
                           uint8_t* kc, uint8_t* vc, float ks, float vs, float scale, uint16_t* __restrict__ out,
                           uint8_t* scratch) {
  constexpr int R = 8 * L, NR = 2 * R, RPP = NT / 16;
  const int tid = threadIdx.x;
  uint8_t* nk8 = scratch;
  uint8_t* nv8 = scratch + 2 * L * HD;
  tail_new_kv<NT, L>(qkv, sq, b, h0, hkv, ks, vs, loc, kc, vc, nk8, nv8);
  __syncthreads();
  const int d4 = (tid & 15) * 4;
  const unsigned hm = (tid & 16) ? 0xffff0000u : 0x0000ffffu;   // this 16-thread group's half-warp
#pragma unroll 1
  for (int p0 = 0; p0 < NR; p0 += RPP) {
    const int pr = p0 + (tid >> 4);
    if (pr < NR) {   // uniform over the half-warp
      const int hh = pr / R, rr = pr - hh * R, j = rr >> 3, g = rr & 7;
      const long long grp = static_cast<long long>(b) * hkv + h0 + hh;
      float M = -INFINITY, Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
      for (int s = 0; s < ns; ++s) {
        const long long sr = (grp * nsl + s) * R + rr;
        const float mw = __ldcg(m_part + sr), lw = __ldcg(l_part + sr);
        const float4 ow = __ldcg(reinterpret_cast<const float4*>(o_part + sr * HD + d4));
        const float mn = fmaxf(M, mw);
        const float u = mn == -INFINITY ? 0.f : mn;
        const float al = ex2(M - u), w = ex2(mw - u);
        Ls = Ls * al + lw * w;
        a0 = a0 * al + ow.x * w;
        a1 = a1 * al + ow.y * w;
        a2 = a2 * al + ow.z * w;
        a3 = a3 * al + ow.w * w;
        M = mn;
      }
      float qf[4];
      e4m3x4_f(*reinterpret_cast<const uint32_t*>(q8s + q8_off<L>(pr, d4)), qf);
      float sn[L];
      float mx = M;
#pragma unroll
      for (int i = 0; i < L; ++i) {
        float kf[4];
        e4m3x4_f(*reinterpret_cast<const uint32_t*>(nk8 + (hh * L + i) * HD + d4), kf);
        float dd = qf[0] * kf[0] + qf[1] * kf[1] + qf[2] * kf[2] + qf[3] * kf[3];
        dd += __shfl_xor_sync(hm, dd, 1);
        dd += __shfl_xor_sync(hm, dd, 2);
        dd += __shfl_xor_sync(hm, dd, 4);
        dd += __shfl_xor_sync(hm, dd, 8);
        sn[i] = i <= j ? dd * scale : -INFINITY;
        mx = fmaxf(mx, sn[i]);
      }
      const float u = mx == -INFINITY ? 0.f : mx;
      const float wc = ex2(M - u);
      float Lt = Ls * wc;
      a0 *= wc; a1 *= wc; a2 *= wc; a3 *= wc;
#pragma unroll
      for (int i = 0; i < L; ++i) {
        const float pw = ex2(sn[i] - u);
        float vf[4];
        e4m3x4_f(*reinterpret_cast<const uint32_t*>(nv8 + (hh * L + i) * HD + d4), vf);
        Lt += pw;
        a0 += pw * vf[0]; a1 += pw * vf[1]; a2 += pw * vf[2]; a3 += pw * vf[3];
      }
      const float il = vs / Lt;
      a0 *= il; a1 *= il; a2 *= il; a3 *= il;
      float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      ss += __shfl_xor_sync(hm, ss, 1);
      ss += __shfl_xor_sync(hm, ss, 2);
      ss += __shfl_xor_sync(hm, ss, 4);
      ss += __shfl_xor_sync(hm, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const int qhead = (h0 + hh) * GQ + g;
      const long long tok = static_cast<long long>(b) * L + j;
      const uint2 gr = *reinterpret_cast<const uint2*>(qkv + tok * sq + 10 * hkv * HD + qhead * HD + d4);
      const float y0 = a0 * rn / (1.f + __expf(-bf16f(gr.x & 0xffffu)));
      const float y1 = a1 * rn / (1.f + __expf(-bf16f(gr.x >> 16)));
      const float y2 = a2 * rn / (1.f + __expf(-bf16f(gr.y & 0xffffu)));
      const float y3 = a3 * rn / (1.f + __expf(-bf16f(gr.y >> 16)));
      *reinterpret_cast<uint2*>(out + (tok * (8 * hkv) + qhead) * HD + d4) =
          make_uint2(bf16_rne(y0) | (bf16_rne(y1) << 16), bf16_rne(y2) | (bf16_rne(y3) << 16));
    }
  }
}
// Arrival: every CTA of the group has stored its partial state; the last to arrive runs the tail. Returns true
// in the last CTA (all threads), which has then reset the group's counter for the next launch.
__device__ __forceinline__ bool group_arrive(int* counter, int ns, int* sflag) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int tk = atomicAdd(counter, 1);
    const bool last = tk == ns - 1;
    if (last) *counter = 0;
    *sflag = last ? 1 : 0;
  }
  __syncthreads();
  const bool last = *sflag != 0;
  if (last) __threadfence();
  return last;
}
// L2 prefetch of the lines the group tail reads last (thread i < 20 L): per block token, the 16 gate rows of the
// pair's query heads (128 B each) and the 2 x 2 key / value lines of its two KV heads.
template <int L>
__device__ __forceinline__ void prefetch_tail(const uint16_t* qkv, long long sq, int b, int h0, int hkv, int i) {
  constexpr int PER = 20;
  if (i < PER * L) {
    const int j = i / PER, k = i - j * PER;
    const long long tok = static_cast<long long>(b) * L + j;
    const uint16_t* p = k < 16 ? qkv + tok * sq + 10 * hkv * HD + ((h0 + (k >> 3)) * GQ + (k & 7)) * HD
                               : qkv + tok * sq + (8 * hkv + (k < 18 ? 0 : hkv) + h0 + (k & 1)) * HD;
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
  }
}

// ---- length-balanced slices (BAL) ----
// CTA cta of C = gridDim.x * gridDim.y. Every (request, KV-head pair) group g (G = B * npair; weight = its
// request's length) gets one CTA plus a share of the other C - G proportional to its weight, by cumulative
// rounding: first(g) = g + floor((C - G) * W(groups before g) / W), so the shares sum to exactly C and no CTA is
// idle. Each warp computes it on its own (lanes take 32 requests at a time). Returns the group, the CTA's slice
// index within it and the group's slice count (<= C - G + 1, the partial buffers' slot stride).
__device__ __forceinline__ void bal_slot(const int* __restrict__ seq_lens, int B, int npair, int cta, int C,
                                         int& g_out, int& s_out, int& n_out) {
  const int lane = threadIdx.x & 31;
  const int G = B * npair;
  const long long extra = C - G;
  long long W = 0;
#pragma unroll 1
  for (int b0 = 0; b0 < B; b0 += 32) {
    long long w = b0 + lane < B ? static_cast<long long>(seq_lens[b0 + lane]) : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    W += w;
  }
  W *= npair;
  // (all lengths 0: equal shares, so the C CTAs still map one to one)
  auto first = [&](long long pw, int g) -> long long { return g + (W > 0 ? extra * pw / W : extra * g / G); };
  long long carry = 0;
  int gg = 0, ss = 0, nn = 1;
#pragma unroll 1
  for (int b0 = 0; b0 < B; b0 += 32) {
    const int b = b0 + lane;
    const long long sb = b < B ? static_cast<long long>(seq_lens[b]) : 0;
    long long inc = sb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const long long y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    const long long before = carry + inc - sb;   // tokens of the requests before b
    bool hit = false;
    int hg = 0, hs = 0, hn = 1;
    if (b < B) {
      const long long lo = first(npair * before, b * npair), hi = first(npair * (before + sb), (b + 1) * npair);
      if (cta >= lo && cta < hi) {
#pragma unroll 1
        for (int p = 0; p < npair; ++p) {
          const long long f0 = first(npair * before + p * sb, b * npair + p);
          const long long f1 = first(npair * before + (p + 1) * sb, b * npair + p + 1);
          if (cta >= f0 && cta < f1) {
            hit = true;
            hg = b * npair + p;
            hs = static_cast<int>(cta - f0);
            hn = static_cast<int>(f1 - f0);
          }
        }
      }
    }
    const unsigned m = __ballot_sync(0xffffffffu, hit);
    if (m) {
      const int src = __ffs(m) - 1;
      gg = __shfl_sync(0xffffffffu, hg, src);
      ss = __shfl_sync(0xffffffffu, hs, src);
      nn = __shfl_sync(0xffffffffu, hn, src);
    }
    carry += __shfl_sync(0xffffffffu, inc, 31);
  }
  g_out = gg;
  s_out = ss;
  n_out = nn;
}

// ---- decode (q_len 1): v30's attn_dec_kernel with TW-token warp tiles (32, or 16 for a deeper ring at the same
// shared memory: DW 6 x 4 KB keeps 20 KB per warp in flight instead of 16) and FL bits: 1 fused group tail,
// 2 bench diagnostics (g_dbg: 64 no compute, 128 contiguous rows (page 1), 256 stamps), 4 length-balanced slices
// (BAL, implies the fused tail; slot stride nsl). ----
constexpr int D3_FUSE = 1, D3_DBG = 2, D3_BAL = 4;
template <int TW, int DW, bool P1, int FL>
__global__ void __launch_bounds__(128, 1)
attn_dec3_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                 const int* __restrict__ pt, long long spt, int page, uint8_t* kc, uint8_t* vc, int hkv,
                 const float* __restrict__ ksp, const float* __restrict__ vsp, float scale_log2, int ns, int nsl,
                 float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part, int* cnt,
                 const long long* __restrict__ loc, uint16_t* __restrict__ out) {
  static_assert(TW == 16 || TW == 32, "warp tile");
  constexpr int WSTAGE = TW * 256;
  constexpr int WRING = DW * WSTAGE + 2 * DW * TW * 4;
  constexpr int NTL = TW / 8, KKN = TW / 16, NVV = TW / 4;   // n8 tiles, k16 steps, values per row per thread
  constexpr bool BAL = (FL & D3_BAL) != 0, FUSE = BAL || (FL & D3_FUSE) != 0;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* ring = smem + warp * WRING;
  int* idxr = reinterpret_cast<int*>(ring + DW * WSTAGE);
  uint8_t* qs = smem + 4 * WRING;                           // [16][64] E4M3
  int* sflag = reinterpret_cast<int*>(qs + 16 * 64);
  const int dbg = (FL & D3_DBG) ? read_dbg() : 0;
  const bool ident = P1 && (dbg & 128);
  const int cta = blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t* stamp = ((dbg & 256) && cta < 256) ? reinterpret_cast<uint32_t*>(cnt + STAMP_OFF) + 5 * cta : nullptr;
  if (stamp && tid == 0) stamp[0] = static_cast<uint32_t>(gtime());

  const int npair = hkv >> 1;
  int s, gid, nslice;
  if constexpr (BAL) {
    bal_slot(seq_lens, gridDim.y / npair, npair, cta, gridDim.x * gridDim.y, gid, s, nslice);
  } else {
    s = blockIdx.x;
    gid = blockIdx.y;
    nslice = ns;
  }
  const int b = gid / npair, h0 = (gid % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + nslice - 1) / nslice;
  chunk = (chunk + 4 * TW - 1) / (4 * TW) * (4 * TW);
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TW - 1) / TW : 0;
  const int nmine = ntiles > warp ? (ntiles - warp + 3) / 4 : 0;
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int k) {
    if (lane < TW) {
      const int tt = start + (warp + 4 * k) * TW + lane;
      const bool ok = (k < nmine) && (tt < end);
      const int* src = P1 ? ptb + tt : ptb + tt / page;
      cp4(su32(idxr + (k % (2 * DW)) * TW + lane), ok ? src : ptb, ok ? 4u : 0u);
    }
  };
  const int cl = lane & 7, tl0 = lane >> 3;
  const uint8_t* kcol = kc + h0 * HD + cl * 16;
  const uint8_t* vcol = vc + h0 * HD + cl * 16;
  auto issue_data = [&](int k) {
    if (k < nmine) {
      const int* ix = idxr + (k % (2 * DW)) * TW;
      const uint32_t st = su32(ring + (k % DW) * WSTAGE);
      const int t0 = start + (warp + 4 * k) * TW;
#pragma unroll
      for (int i = 0; i < TW / 4; ++i) {
        const int tok = tl0 + 4 * i;
        const int tt = t0 + tok;
        const bool ok = tt < end;
        const long long row = ident ? static_cast<long long>(b) * spt + tt
                              : P1 ? static_cast<long long>(ix[tok])
                                   : static_cast<long long>(ix[tok]) * page + (tt % page);
        const long long off = ok ? row * rowb : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kcol + off, ok ? 16u : 0u);
        cp16(dst + TW * 128, vcol + off, ok ? 16u : 0u);
      }
    }
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll 1
  for (int k = 0; k < DW; ++k) issue_idx(k);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < DW - 1; ++k) {
    issue_data(k);
    issue_idx(k + DW);
    cp_commit();
  }
  if (stamp && tid == 0) stamp[1] = static_cast<uint32_t>(gtime());   // warp 0's first copies issued
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (FUSE && s == 0) prefetch_tail<1>(qkv, sq, b, h0, hkv, tid);

  {
    const int r = tid >> 3, sub = tid & 7, hh = r >> 3, gq = r & 7;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + static_cast<long long>(b) * sq + ((h0 + hh) * GQ + gq) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    *reinterpret_cast<uint2*>(qs + r * 64 + sub * 8) =
        make_uint2(f4_e4m3(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv), f4_e4m3(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv));
  }
  __syncthreads();
  uint32_t qa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int base = 32 * (ks & 1);
    const bool ha = ks < 2;
    qa[ks][0] = ha ? lds(qs, g * 64 + base + 4 * t) : 0u;
    qa[ks][1] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 4 * t);
    qa[ks][2] = ha ? lds(qs, g * 64 + base + 16 + 4 * t) : 0u;
    qa[ks][3] = ha ? 0u : lds(qs, (8 + g) * 64 + base + 16 + 4 * t);
  }

  const float scale = scale_log2 * ksp[0];
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  int koff[4][2];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    koff[ks][0] = swz(g, 32 * ks + 4 * t);
    koff[ks][1] = swz(g, 32 * ks + 16 + 4 * t);
  }
  int voff[4][2];
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int e = 0; e < 2; ++e) voff[q][e] = swz(2 * t + e, 32 * q + 4 * g);

#pragma unroll 1
  for (int k = 0; k < nmine; ++k) {
    cp_wait<DW - 2>();
    __syncwarp();
    if (stamp && k == 0 && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());   // first tile landed
    issue_data(k + DW - 1);
    issue_idx(k + 2 * DW - 1);
    cp_commit();
    if (dbg & 64) continue;   // pure gather
    const uint8_t* Ks = ring + (k % DW) * WSTAGE;
    const uint8_t* Vs = Ks + TW * 128;
    const int t0 = start + (warp + 4 * k) * TW;
    float v0[NVV], v1[NVV];
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        mma_e4m3(sc, qa[ks], lds(Ks, nt * 1024 + koff[ks][0]), lds(Ks, nt * 1024 + koff[ks][1]));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[i] * scale;
        v1[2 * nt + i] = sc[2 + i] * scale;
      }
    }
    if (t0 + TW > end) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (t0 + 8 * nt + 2 * t + i >= end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    float a0, a1;
    if (softmax_rows<NVV>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int jn = 0; jn < 16; ++jn) {
        o[jn][0] *= a0; o[jn][1] *= a0; o[jn][2] *= a1; o[jn][3] *= a1;
      }
    }
#pragma unroll
    for (int kk = 0; kk < KKN; ++kk) {
      const uint32_t pa[4] = {pack_h2(v0[4 * kk], v0[4 * kk + 1]), pack_h2(v1[4 * kk], v1[4 * kk + 1]),
                              pack_h2(v0[4 * kk + 2], v0[4 * kk + 3]), pack_h2(v1[4 * kk + 2], v1[4 * kk + 3])};
      const uint8_t* Vk = Vs + 128 * 16 * kk;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t wa = lds(Vk, voff[q][0]), wb = lds(Vk, voff[q][1]);
        const uint32_t wc = lds(Vk, voff[q][0] + 1024), wd = lds(Vk, voff[q][1] + 1024);
        const uint32_t x1 = __byte_perm(wa, wb, 0x5140), y1 = __byte_perm(wa, wb, 0x7362);
        const uint32_t x2 = __byte_perm(wc, wd, 0x5140), y2 = __byte_perm(wc, wd, 0x7362);
        mma_f16(o[4 * q + 0], pa, e4m3x2_h2(x1), e4m3x2_h2(x2));
        mma_f16(o[4 * q + 1], pa, e4m3x2_h2(x1 >> 16), e4m3x2_h2(x2 >> 16));
        mma_f16(o[4 * q + 2], pa, e4m3x2_h2(y1), e4m3x2_h2(y2));
        mma_f16(o[4 * q + 3], pa, e4m3x2_h2(y1 >> 16), e4m3x2_h2(y2 >> 16));
      }
    }
  }
  cp_wait<0>();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  __syncthreads();
  float* so = reinterpret_cast<float*>(smem);   // [4][16][128]
  float* sm = so + 4 * 16 * 128;
  float* sl = sm + 64;
  if (t == 0) {
    sm[warp * 16 + g] = m0; sm[warp * 16 + 8 + g] = m1;
    sl[warp * 16 + g] = l0; sl[warp * 16 + 8 + g] = l1;
  }
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int d = 4 * (8 * q + 2 * t + i) + r;
        so[(warp * 16 + g) * 128 + d] = o[4 * q + r][i];
        so[(warp * 16 + 8 + g) * 128 + d] = o[4 * q + r][2 + i];
      }
  __syncthreads();
  const int row = tid >> 3, hh = row >> 3, dd = (tid & 7) * 8;
  float mm = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) mm = fmaxf(mm, sm[w * 16 + row]);
  const float mu = mm == -INFINITY ? 0.f : mm;
  float wt[4], ll = 0.f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    wt[w] = ex2(sm[w * 16 + row] - mu);
    ll += wt[w] * sl[w * 16 + row];
  }
  const int grp = b * hkv + h0 + hh;
  const long long sr = (static_cast<long long>(grp) * nsl + s) * GQ + (row & 7);
  if ((tid & 7) == 0) {
    m_part[sr] = mm;
    l_part[sr] = ll;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) acc += wt[w] * so[(w * 16 + row) * 128 + hh * 64 + dd + e];
    o_part[sr * HD + dd + e] = acc;
  }
  if constexpr (FUSE) {
    if (group_arrive(cnt + CNT_OFF + gid, nslice, sflag)) {
      __syncthreads();
      group_tail<1, 128>(nslice, nsl, b, h0, hkv, m_part, l_part, o_part, qs, qkv, sq, loc, kc, vc, ksp[0], vsp[0],
                         scale_log2 * ksp[0], out, smem);
    }
  }
  if (stamp) {
    __syncthreads();
    if (tid == 0) stamp[4] = static_cast<uint32_t>(gtime());
  }
}

template <int TW, int DW>
constexpr size_t dec3_smem() {
  return 4 * (static_cast<size_t>(DW) * TW * 256 + 2 * DW * TW * 4) + 16 * 64 + 16;
}

// ---- verify (q_len 8): v30's attn_ver8_kernel (all 256 threads issue the cp.async ring, one __syncthreads per
// tile) with intra-warpgroup software pipelining. FL bits:
//   default (FA3 order): QK(j) and PV(j - 1) issued back to back, softmax(j) while PV(j - 1) runs, PV waited only
//     before the rescale; P alternates between two register sets (loop unrolled by two). 2 CTAs / SM.
//   V9_S2: two S accumulators: QK(j + 1) issued before softmax(j) (the next tile's stage is waited for in the
//     middle of iteration j), PV(j - 1) waited only before the rescale. 1 CTA / SM (about 150 registers).
//   V9_LSUM: row sums from the PV MMA (n72, ones rows); V9_FUSE: the group's last CTA merges (group_tail);
//   V9_BAL: length-balanced slices (implies FUSE); V9_DBG: bench phase skips / stamps (g_dbg bits 1 ex2,
//   2 V transpose, 4 QK, 8 PV, 16 K/V loads, 32 max / rescale, 256 stamps).
// Numerics as attn_ver8_kernel (strict max, offset 8, E4M3 P). ----
constexpr int V9_LSUM = 1, V9_FUSE = 2, V9_BAL = 4, V9_DBG = 8, V9_S2 = 16;
template <int DEPTH, int FL>
constexpr size_t ver9_smem() {
  return static_cast<size_t>(DEPTH) * TN * 256 + 2 * ((FL & V9_LSUM) ? 9216 : 8192) + 8192 + 2 * DEPTH * TN * 4 + 16 +
         1024;
}

template <int DEPTH, bool P1, int FL>
__global__ void __launch_bounds__(256, (FL & V9_S2) ? 1 : 2)
attn_ver9_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                 const int* __restrict__ pt, long long spt, int page, uint8_t* kc, uint8_t* vc, int hkv,
                 const float* __restrict__ ksp, const float* __restrict__ vsp, float scale_log2, int ns, int nsl,
                 float* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part, int* cnt,
                 const long long* __restrict__ loc, uint16_t* __restrict__ out) {
  constexpr bool LSUM = (FL & V9_LSUM) != 0, BAL = (FL & V9_BAL) != 0, FUSE = BAL || (FL & V9_FUSE) != 0;
  constexpr bool S2 = (FL & V9_S2) != 0;
  constexpr int NT = 256, STAGE = TN * 256, VTB = LSUM ? 9216 : 8192, NO = LSUM ? 36 : 32;
  static_assert(DEPTH >= 3, "ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;                                    // [DEPTH][K 8 KB | V 8 KB]
  uint8_t* vt = smem + DEPTH * STAGE;                      // [2 heads][64 (+8) rows p(d)][128 B] E4M3, SW128
  uint8_t* qt = vt + 2 * VTB;                              // [64 rows][128 B] E4M3, both heads, swizzled
  int* idxr = reinterpret_cast<int*>(qt + 8192);           // [2 * DEPTH][TN]
  int* sflag = idxr + 2 * DEPTH * TN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
  const int dbg = (FL & V9_DBG) ? read_dbg() : 0;
  const int cta = blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t* stamp = ((dbg & 256) && cta < 256) ? reinterpret_cast<uint32_t*>(cnt + STAMP_OFF) + 5 * cta : nullptr;
  if (stamp && tid == 0) stamp[0] = static_cast<uint32_t>(gtime());
  int* err = cnt + ERR_IDX;
  const int npair = hkv >> 1;
  int s, gid, nslice;
  if constexpr (BAL) {
    bal_slot(seq_lens, gridDim.y / npair, npair, cta, gridDim.x * gridDim.y, gid, s, nslice);
  } else {
    s = blockIdx.x;
    gid = blockIdx.y;
    nslice = ns;
  }
  const int b = gid / npair, h0 = (gid % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + nslice - 1) / nslice;
  chunk = (chunk + TN - 1) / TN * TN;
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TN - 1) / TN : 0;
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int x) {
    if (tid < TN) {
      const int tt = start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < end);
      cp4(su32(idxr + (x % (2 * DEPTH)) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles && !(dbg & 16)) {
      const int* ix = idxr + (x % (2 * DEPTH)) * TN;
      const uint32_t st = su32(ring + (x % DEPTH) * STAGE);
      const int cl = tid & 7;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = (tid >> 3) + 32 * i;
        const int tt = start + x * TN + tok;
        const bool ok = tt < end;
        const long long row = P1 ? static_cast<long long>(ix[tok])
                                 : static_cast<long long>(ix[tok]) * page + (tt % page);
        const long long off = ok ? row * rowb + h0 * HD + cl * 16 : 0;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kc + off, ok ? 16u : 0u);
        cp16(dst + TN * 128, vc + off, ok ? 16u : 0u);
      }
    }
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch
#pragma unroll 1
  for (int x = 0; x < DEPTH; ++x) issue_idx(x);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < DEPTH - 1; ++k) {
    issue_data(k);
    issue_idx(k + DEPTH);
    cp_commit();
  }
  if (stamp && tid == 0) stamp[1] = static_cast<uint32_t>(gtime());   // first copies issued
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (FUSE && s == 0) prefetch_tail<8>(qkv, sq, b, h0, hkv, tid);

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int f = tid + NT * p;
    const int r = f >> 3, sub = f & 7;
    const int hh = r >> 6, rr = r & 63, jj = rr >> 3, gg = rr & 7;
    const long long tokn = static_cast<long long>(b) * 8 + jj;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + tokn * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t lo = f4_e4m3(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    const uint32_t hi = f4_e4m3(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
    const int byte = 64 * hh + 8 * sub;
    *reinterpret_cast<uint2*>(qt + rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15)) = make_uint2(lo, hi);
  }
  if (LSUM) {   // Vt rows 64-71 of both heads: E4M3 1.0 (0x38) in every byte (256 threads x 8 B = 2 KB)
    const int hh = tid >> 7, off = (tid & 127) * 8;
    *reinterpret_cast<uint2*>(vt + hh * VTB + 8192 + off) = make_uint2(0x38383838u, 0x38383838u);
  }
  fence_async_smem();
  __syncthreads();

  const float scale = scale_log2 * ksp[0];
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint64_t vd0 = gdesc(su32(vt) + wg * VTB, 1024);
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  const uint32_t sdst = su32(vt) + wg * VTB + (16 * wl + (lane & 15)) * 128;

  auto transpose = [&](int j) {
    if (!(dbg & 2)) {
      const uint32_t Vs = su32(ring + (j % DEPTH) * STAGE + TN * 128);
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * (j & 1) + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
    }
    fence_async_smem();
  };
  auto qk = [&](float (&sc)[32], int j) {
    const uint64_t kd = kd0 + static_cast<uint64_t>((j % DEPTH) * (STAGE >> 4));
    if (!(dbg & 4)) {   // skipped: sc keeps stale values (timing only; zeroing them would serialize the wgmmas)
      wg_qk0(sc, qd, kd);
      wg_qk(sc, qd + 2, kd + 2, 1);
    }
    wg_commit();
  };
  auto pv = [&](uint32_t (&p)[2][4], int j) {
    if (!(dbg & 8)) {
      const uint64_t vd = vd0 + static_cast<uint64_t>((j & 1) * (64 >> 4));
      wg_pvx<NO>(o, p[0], vd);
      wg_pvx<NO>(o, p[1], vd + (32 >> 4));
    }
    wg_commit();
  };
  auto softmax_pack = [&](float (&sc)[32], int j, uint32_t (&p)[2][4], float& a0, float& a1) -> bool {
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    const int tbase = start + j * TN;
    if (tbase + TN > end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    const bool need = ws_softmax<LSUM, false>(v0, v1, scale, m0, m1, l0, l1, a0, a1, dbg);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      p[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
      p[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
      p[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
      p[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
    }
    return need;
  };
  auto rescale = [&](float a0, float a1) {
#pragma unroll
    for (int nt = 0; nt < NO / 4; ++nt) {
      o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
    }
  };
  // v30's per-tile synchronization: this thread's copies of tile x landed (all but the newest W groups), made
  // visible to the async proxy, then the CTA barrier (everyone's copies, everyone past their previous waits).
  auto sync_tile = [&](int first_stamp) {
    if constexpr (S2) cp_wait<DEPTH - 3>(); else cp_wait<DEPTH - 2>();
    fence_async_smem();
    __syncthreads();
    if (stamp && first_stamp && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());   // tile 0 landed
  };
  auto issue_next = [&](int j) {   // the tile DEPTH - 1 ahead goes into the stage tile j - 1 used
    issue_data(j + DEPTH - 1);
    issue_idx(j + 2 * DEPTH - 1);
    cp_commit();
  };

  uint32_t pc[2][4], pb[2][4];
  if (ntiles > 0) {
    float sc[32];
    float a0, a1;
    if constexpr (!S2) {
      cp_wait<DEPTH - 2>();
      fence_async_smem();
      __syncthreads();
      if (stamp && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());
      issue_next(0);
      wg_fence();
      qk(sc, 0);
      transpose(0);
      wg_wait<0>();
      fence_regs(sc);
      softmax_pack(sc, 0, pc, a0, a1);
      fence_regs_p(pc);
      auto step = [&](int j, uint32_t (&pcur)[2][4], uint32_t (&pnxt)[2][4]) {
        sync_tile(0);       // tile j landed; Vt(j - 1) published; PV(j - 2) done in every warp
        issue_next(j);
        wg_fence();
        qk(sc, j);
        pv(pcur, j - 1);
        transpose(j);       // Vt half (j & 1): its last reader PV(j - 2) is done
        wg_wait<1>();       // QK(j) done; PV(j - 1) may still run
        fence_regs(sc);
        const bool need = softmax_pack(sc, j, pnxt, a0, a1);
        fence_regs_p(pnxt);
        if (ns < 0) hang_trap(err, 99);   // never taken: ends the block so ptxas cannot hoist the wait below
        wg_wait<0>();       // PV(j - 1) done: o and pcur are free
        keep_p(pcur, ns < 0, su32(sflag));
        fence_regs(o);
        fence_regs_p(pcur);
        if (need) rescale(a0, a1);
      };
      int j = 1;
#pragma unroll 1
      for (; j + 1 < ntiles; j += 2) {
        step(j, pc, pb);
        step(j + 1, pb, pc);
      }
      const bool last_b = j < ntiles;
      if (last_b) step(j, pc, pb);
      bar_named(1 + wg, 128);   // Vt(ntiles - 1) complete in this warpgroup
      wg_fence();
      if (last_b) {
        pv(pb, ntiles - 1);
      } else {
        pv(pc, ntiles - 1);
      }
      wg_wait<0>();
      fence_regs(o);
    } else {
      // Two S accumulators (S(j) in sc for even j, sb for odd; P(j) in pc / pb likewise). Iteration j starts with
      // S(j) complete and issues QK(j + 1) and PV(j - 1) together, so both run under softmax(j); one wait<0> at the
      // end retires everything issued in the iteration (a wgmma in flight across the loop back-edge makes ptxas
      // serialize every wgmma: C7515), then the rescale.
      float sb[32];
      cp_wait<DEPTH - 2>();
      fence_async_smem();
      __syncthreads();
      if (stamp && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());
      wg_fence();
      qk(sc, 0);
      wg_wait<0>();
      fence_regs(sc);
      auto step2 = [&](int j, float (&scur)[32], float (&snxt)[32], uint32_t (&pcur)[2][4], uint32_t (&pnxt)[2][4]) {
        if (j + 1 < ntiles) {
          sync_tile(0);                  // tile j + 1 landed (cp_wait<DEPTH - 3>); Vt(j - 1) published; stage j - 1 free
          issue_next(j);
          wg_fence();
          qk(snxt, j + 1);
        } else {
          issue_next(j);
          bar_named(1 + wg, 128);        // Vt(j - 1) published in this warpgroup
          wg_fence();
        }
        if (j > 0) pv(pcur, j - 1);
        transpose(j);                    // half (j & 1): its last reader PV(j - 2) was retired in iteration j - 1
        const bool need = softmax_pack(scur, j, pnxt, a0, a1);
        fence_regs_p(pnxt);
        if (ns < 0) hang_trap(err, 99);
        wg_wait<0>();                    // QK(j + 1), PV(j - 1)
        keep_p(pcur, ns < 0, su32(sflag));
        fence_regs(o);
        fence_regs(snxt);
        fence_regs_p(pcur);
        if (need) rescale(a0, a1);
      };
      int j = 0;
#pragma unroll 1
      for (; j + 1 < ntiles; j += 2) {
        step2(j, sc, sb, pb, pc);
        step2(j + 1, sb, sc, pc, pb);
      }
      const bool odd = j < ntiles;   // ntiles odd: one more (even) tile, P in pc
      if (odd) step2(j, sc, sb, pb, pc);
      bar_named(1 + wg, 128);        // Vt(ntiles - 1) published
      wg_fence();
      if (odd) {
        pv(pc, ntiles - 1);
      } else {
        pv(pb, ntiles - 1);
      }
      wg_wait<0>();
      fence_regs(o);
    }
  }
  if (LSUM) {
    l0 = o[32 % NO];
    l1 = o[34 % NO];
  } else {
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  }
  const int grp = b * hkv + h0 + wg;
  const long long sr0 = (static_cast<long long>(grp) * nsl + s) * 64 + 16 * wl + g;
  const long long sr1 = sr0 + 8;
  if (t == 0) {
    m_part[sr0] = m0 - 8.f; l_part[sr0] = l0;   // -inf stays -inf (empty slice)
    m_part[sr1] = m1 - 8.f; l_part[sr1] = l1;
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float4*>(o_part + sr0 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c], o[8 * c + 4], o[8 * c + 1], o[8 * c + 5]);
    *reinterpret_cast<float4*>(o_part + sr1 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c + 2], o[8 * c + 6], o[8 * c + 3], o[8 * c + 7]);
  }
  if constexpr (FUSE) {
    if (group_arrive(cnt + CNT_OFF + gid, nslice, sflag)) {
      group_tail<8, 256>(nslice, nsl, b, h0, hkv, m_part, l_part, o_part, qt, qkv, sq, loc, kc, vc, ksp[0], vsp[0],
                         scale_log2 * ksp[0], out, ring);
    }
  }
  if (stamp) {
    __syncthreads();
    if (tid == 0) stamp[4] = static_cast<uint32_t>(gtime());
  }
}


// ==== v34b: attn_ver10_kernel (from v31d_ws.py; production config 512 = V10_ROLL, bench_v31d d184e2384cb24192)
// L2 prefetch of this CTA's share (blockIdx.x of gridDim.x) of page-table row r (spt entries of 4 bytes).
__device__ __forceinline__ void prefetch_pt_row(const int* pt, long long spt, int r, int nthreads) {
  const char* base = reinterpret_cast<const char*>(pt + static_cast<long long>(r) * spt);
  const long long lines = (spt * 4 + 127) / 128;
  const long long per = (lines + gridDim.x - 1) / gridDim.x;
  const long long l0 = static_cast<long long>(blockIdx.x) * per, l1 = min(lines, l0 + per);
  for (long long l = l0 + threadIdx.x; l < l1; l += nthreads) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(base + l * 128));
}

// ---- verify (q_len 8): attn_ver10_kernel = attn_ver9_kernel<4, P1, V9_LSUM> (code 301, v31c's verify kernel)
// with options against its per-tile fixed costs. FL bits:
//   V10_PTPF: before reading seq_lens, every CTA L2-prefetches its share of its request's page-table row (the
//     entries do not depend on the new tokens), so the first entry loads hit L2;
//   V10_IDXD: a 16-slot page-table ring, entries issued 16 - DEPTH tiles ahead of their data;
//   V10_PAIR: one cp.async wait, proxy fence and __syncthreads per tile pair (the pair's second tile only needs its
//     warpgroup's barrier for the transposed V); DEPTH >= 5 keeps the bytes in flight (requires IDXD);
//   V10_BAL: length-balanced slices; the partials go to _newtok_merge_bal (no fused tail: v31b's tail was a chain
//     of dependent L2 round trips, +29 us);
//   V10_DBG: phase skips / stamps (g_dbg bits as attn_ver9_kernel);
//   V10_ROLL: one tile per loop iteration (P copied between the two register sets) instead of the loop
//     unrolled by two: half the loop body (instruction-cache footprint ~6.6 KB instead of ~13 KB).
// Address math of the copies is hoisted (per-thread bases and swizzled offsets computed once). ----
constexpr int V10_PTPF = 1, V10_IDXD = 2, V10_PAIR = 4, V10_BAL = 8, V10_DBG = 16, V10_ROLL = 32;
template <int DEPTH, int FL>
__host__ __device__ constexpr int ver10_nidx() { return (FL & V10_IDXD) ? 16 : 2 * DEPTH; }
template <int DEPTH, int FL>
constexpr size_t ver10_smem() {
  return static_cast<size_t>(DEPTH) * TN * 256 + 2 * 9216 + 8192 + ver10_nidx<DEPTH, FL>() * TN * 4 + 16 + 1024;
}
template <int DEPTH, bool P1, int FL>
__global__ void __launch_bounds__(256, 2)
attn_ver10_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens,
                  const int* __restrict__ pt, long long spt, int page, uint8_t* kc, uint8_t* vc, int hkv,
                  const float* __restrict__ ksp, float scale_log2, int ns, int nsl, float* __restrict__ o_part,
                  float* __restrict__ m_part, float* __restrict__ l_part, int* cnt) {
  constexpr bool PTPF = (FL & V10_PTPF) != 0, IDXD = (FL & V10_IDXD) != 0, PAIR = (FL & V10_PAIR) != 0;
  constexpr bool BAL = (FL & V10_BAL) != 0, ROLL = (FL & V10_ROLL) != 0;
  constexpr int NT = 256, STAGE = TN * 256, VTB = 9216, NO = 36;
  constexpr int NIDX = ver10_nidx<DEPTH, FL>();
  constexpr int KIDX = NIDX - DEPTH;           // IDXD: entries of tile x + KIDX go with the data of tile x
  static_assert(DEPTH >= 3 && (!PAIR || (DEPTH >= 5 && IDXD)), "ring");
  static_assert(!IDXD || KIDX >= DEPTH - 1, "page-table lookahead");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;                                    // [DEPTH][K 8 KB | V 8 KB]
  uint8_t* vt = smem + DEPTH * STAGE;                      // [2 heads][72 rows][128 B] E4M3, SW128 (rows 64-71 ones)
  uint8_t* qt = vt + 2 * VTB;                              // [64 rows][128 B] E4M3, both heads, swizzled
  int* idxr = reinterpret_cast<int*>(qt + 8192);           // [NIDX][TN]
  int* sflag = idxr + NIDX * TN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
  const int dbg = (FL & V10_DBG) ? read_dbg() : 0;
  const int cta = blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t* stamp = ((dbg & 256) && cta < 256) ? reinterpret_cast<uint32_t*>(cnt + STAMP_OFF) + 5 * cta : nullptr;
  if (stamp && tid == 0) stamp[0] = static_cast<uint32_t>(gtime());
  int* err = cnt + ERR_IDX;
  const int npair = hkv >> 1;
  if constexpr (PTPF) prefetch_pt_row(pt, spt, blockIdx.y / npair, NT);
  int s, gid, nslice;
  if constexpr (BAL) {
    bal_slot(seq_lens, gridDim.y / npair, npair, cta, gridDim.x * gridDim.y, gid, s, nslice);
  } else {
    s = blockIdx.x;
    gid = blockIdx.y;
    nslice = ns;
  }
  const int b = gid / npair, h0 = (gid % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + nslice - 1) / nslice;
  chunk = (chunk + TN - 1) / TN * TN;
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TN - 1) / TN : 0;
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  // hoisted per-thread parts of the copies: tokens tok0 and tok0 + 32 share the swizzle (tok & 7)
  const int cl = tid & 7, tok0 = tid >> 3;
  const uint8_t* kbase = kc + h0 * HD + cl * 16;
  const uint8_t* vbase = vc + h0 * HD + cl * 16;
  const uint32_t dsto = static_cast<uint32_t>(tok0 * 128 + ((cl ^ (tok0 & 7)) << 4));
  const uint32_t ring0 = su32(ring);
  auto issue_idx = [&](int x) {
    if (tid < TN) {
      const int tt = start + x * TN + tid;
      const bool ok = (x < ntiles) && (tt < end);
      cp4(su32(idxr + (x % NIDX) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < ntiles && !(dbg & 16)) {
      const int* ix = idxr + (x % NIDX) * TN;
      const uint32_t st = ring0 + (x % DEPTH) * STAGE + dsto;
      const int tb = start + x * TN + tok0;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tt = tb + 32 * i;
        const bool ok = tt < end;
        const long long row = P1 ? static_cast<long long>(ix[tok0 + 32 * i])
                                 : static_cast<long long>(ix[tok0 + 32 * i]) * page + (tt % page);
        const long long off = ok ? row * rowb : 0;
        cp16(st + 32 * 128 * i, kbase + off, ok ? 16u : 0u);
        cp16(st + 32 * 128 * i + TN * 128, vbase + off, ok ? 16u : 0u);
      }
    }
  };
  // one data tile (+ its page-table entries) per commit group
  auto issue_tile = [&](int x) {
    issue_data(x);
    if constexpr (IDXD) issue_idx(x + KIDX); else issue_idx(x + DEPTH);
    cp_commit();
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch
  constexpr int NPRO = PAIR ? DEPTH - 2 : DEPTH - 1;   // data tiles in the prologue
#pragma unroll 1
  for (int x = 0; x < (IDXD ? KIDX : DEPTH); ++x) issue_idx(x);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < NPRO; ++k) issue_tile(k);
  if (stamp && tid == 0) stamp[1] = static_cast<uint32_t>(gtime());   // first copies issued
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int f = tid + NT * p;
    const int r = f >> 3, sub = f & 7;
    const int hh = r >> 6, rr = r & 63, jj = rr >> 3, gg = rr & 7;
    const long long tokn = static_cast<long long>(b) * 8 + jj;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + tokn * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t lo = f4_e4m3(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    const uint32_t hi = f4_e4m3(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
    const int byte = 64 * hh + 8 * sub;
    *reinterpret_cast<uint2*>(qt + rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15)) = make_uint2(lo, hi);
  }
  {   // Vt rows 64-71 of both heads: E4M3 1.0 (0x38) in every byte (the PV MMA's row-sum columns)
    const int hh = tid >> 7, off = (tid & 127) * 8;
    *reinterpret_cast<uint2*>(vt + hh * VTB + 8192 + off) = make_uint2(0x38383838u, 0x38383838u);
  }
  fence_async_smem();
  __syncthreads();

  const float scale = scale_log2 * ksp[0];
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint64_t vd0 = gdesc(su32(vt) + wg * VTB, 1024);
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  const uint32_t sdst = su32(vt) + wg * VTB + (16 * wl + (lane & 15)) * 128;

  auto transpose = [&](int j) {
    if (!(dbg & 2)) {
      const uint32_t Vs = ring0 + (j % DEPTH) * STAGE + TN * 128;
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * (j & 1) + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
    }
    fence_async_smem();
  };
  auto qk = [&](float (&sc)[32], int j) {
    const uint64_t kd = kd0 + static_cast<uint64_t>((j % DEPTH) * (STAGE >> 4));
    if (!(dbg & 4)) {
      wg_qk0(sc, qd, kd);
      wg_qk(sc, qd + 2, kd + 2, 1);
    }
    wg_commit();
  };
  auto pv = [&](uint32_t (&p)[2][4], int j) {
    if (!(dbg & 8)) {
      const uint64_t vd = vd0 + static_cast<uint64_t>((j & 1) * (64 >> 4));
      wg_pvx<NO>(o, p[0], vd);
      wg_pvx<NO>(o, p[1], vd + (32 >> 4));
    }
    wg_commit();
  };
  auto softmax_pack = [&](float (&sc)[32], int j, uint32_t (&p)[2][4], float& a0, float& a1) -> bool {
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    const int tbase = start + j * TN;
    if (tbase + TN > end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    const bool need = ws_softmax<true, false>(v0, v1, scale, m0, m1, l0, l1, a0, a1, dbg);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      p[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
      p[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
      p[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
      p[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
    }
    return need;
  };
  auto rescale = [&](float a0, float a1) {
#pragma unroll
    for (int nt = 0; nt < NO / 4; ++nt) {
      o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
    }
  };
  // CTA-wide sync on landed tiles: this thread's copies (all but the newest W groups), proxy fence, barrier.
  auto sync_cta = [&]() {
    if constexpr (PAIR) cp_wait<DEPTH - 4>(); else cp_wait<DEPTH - 2>();
    fence_async_smem();
    __syncthreads();
  };

  uint32_t pc[2][4], pb[2][4];
  if (ntiles > 0) {
    float sc[32];
    float a0, a1;
    // tile 0: QK, transpose, softmax (o is zero: nothing to rescale)
    sync_cta();
    if (stamp && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());
    if constexpr (PAIR) {
      issue_tile(DEPTH - 2);
      issue_tile(DEPTH - 1);
    } else {
      issue_tile(DEPTH - 1);
    }
    wg_fence();
    qk(sc, 0);
    transpose(0);
    wg_wait<0>();
    fence_regs(sc);
    softmax_pack(sc, 0, pc, a0, a1);
    fence_regs_p(pc);
    // tile j >= 1: QK(j) and PV(j - 1) together, softmax(j) while PV(j - 1) runs, PV waited before the rescale.
    // SYNC: the CTA barrier (and the next copies) before it, else (PAIR's odd tiles) the warpgroup's barrier.
    auto step = [&](int j, uint32_t (&pcur)[2][4], uint32_t (&pnxt)[2][4], bool cta_sync) {
      if (cta_sync) {
        sync_cta();       // tile j (and j + 1 with PAIR) landed; Vt(j - 1) published; PV(j - 2) done everywhere
        if constexpr (PAIR) {
          issue_tile(j + DEPTH - 2);   // into the stages of tiles j - 2 and j - 1
          issue_tile(j + DEPTH - 1);
        } else {
          issue_tile(j + DEPTH - 1);   // into the stage of tile j - 1
        }
      } else {
        bar_named(1 + wg, 128);   // Vt(j - 1) complete; PV(j - 2) done in the four warps
      }
      wg_fence();
      qk(sc, j);
      pv(pcur, j - 1);
      transpose(j);
      wg_wait<1>();
      fence_regs(sc);
      const bool need = softmax_pack(sc, j, pnxt, a0, a1);
      fence_regs_p(pnxt);
      if (ns < 0) hang_trap(err, 99);   // never taken: ends the block so ptxas cannot hoist the wait below
      wg_wait<0>();
      keep_p(pcur, ns < 0, su32(sflag));
      fence_regs(o);
      fence_regs_p(pcur);
      if (need) rescale(a0, a1);
    };
    bool last_b = false;
    if constexpr (ROLL) {
#pragma unroll 1
      for (int j = 1; j < ntiles; ++j) {
        step(j, pc, pb, !PAIR || !(j & 1));
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
          for (int r = 0; r < 4; ++r) pc[kb][r] = pb[kb][r];   // after the PV(j - 1) wait inside step
      }
    } else {
      int j = 1;
#pragma unroll 1
      for (; j + 1 < ntiles; j += 2) {
        step(j, pc, pb, !PAIR);    // odd tile: the second of the pair that tile j - 1 opened
        step(j + 1, pb, pc, true);   // even tile: opens a pair
      }
      last_b = j < ntiles;
      if (last_b) step(j, pc, pb, !PAIR);
    }
    bar_named(1 + wg, 128);   // Vt(ntiles - 1) complete in this warpgroup
    wg_fence();
    if (last_b) {
      pv(pb, ntiles - 1);
    } else {
      pv(pc, ntiles - 1);
    }
    wg_wait<0>();
    fence_regs(o);
  }
  l0 = o[32];
  l1 = o[34];
  const int grp = b * hkv + h0 + wg;
  const long long sr0 = (static_cast<long long>(grp) * nsl + s) * 64 + 16 * wl + g;
  const long long sr1 = sr0 + 8;
  if (t == 0) {
    m_part[sr0] = m0 - 8.f; l_part[sr0] = l0;   // -inf stays -inf (empty slice)
    m_part[sr1] = m1 - 8.f; l_part[sr1] = l1;
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float4*>(o_part + sr0 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c], o[8 * c + 4], o[8 * c + 1], o[8 * c + 5]);
    *reinterpret_cast<float4*>(o_part + sr1 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c + 2], o[8 * c + 6], o[8 * c + 3], o[8 * c + 7]);
  }
  if (stamp) {
    __syncthreads();
    if (tid == 0) stamp[4] = static_cast<uint32_t>(gtime());
  }
}

// ==== v44: attn_ver20_kernel (bench_v50 code 2014 = <4, P1, V20_PIPE>; check 77a363227cd64979). Verify full,
// CTA = (slice, request x KV-head pair) as attn_ver10, 128-token iterations, f16 QK accumulators, packed-half
// softmax with the f16-exact reference u = f16(m - 8) published as the partial's max (the merge is unchanged),
// FA3 order (QK(j) + PV(j - 1), softmax(j) under PV(j - 1)), two Vt buffers, 4 stages (113,680 B: 2 CTAs / SM).
// qkv read after griddepcontrol.wait with ld.global.cg (coherent). Source: .t3/scratch/attn-frontier-tools/.
constexpr int V20_DBG = 1, V20_PIPE = 2;
template <int DEPTH>
__host__ __device__ constexpr int v20_nidx() { return DEPTH == 4 ? 8 : 16; }
template <int DEPTH, int FL>
constexpr size_t ver20_smem() {
  return static_cast<size_t>(DEPTH) * TN * 256 + static_cast<size_t>((FL & V20_PIPE) ? 2 : 1) * 2 * 9216 + 8192 +
         static_cast<size_t>(v20_nidx<DEPTH>()) * TN * 4 + 16 + 1024;
}

__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t hex2u(uint32_t a) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}
// f16x2 -> two E4M3 bytes, round to nearest, saturating (the lower half -> the lower byte)
__device__ __forceinline__ uint32_t h2e4(uint32_t a) {
  uint16_t d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(d) : "r"(a));
  return static_cast<uint32_t>(d);
}
__device__ __forceinline__ float hlo(uint32_t a) {
  float f;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(f) : "r"(a));
  return f;
}
__device__ __forceinline__ float hhi(uint32_t a) {
  float f;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(f) : "r"(a));
  return f;
}
// x rounded to f16 (nearest), back in f32: the f16-exact reference u
__device__ __forceinline__ float f16r(float x) {
  float y;
  asm("{\n.reg .b16 h;\ncvt.rn.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(y) : "f"(x));
  return y;
}
// f16x2 with both halves = x (rounded to nearest)
__device__ __forceinline__ uint32_t h2dup(float x) {
  uint32_t d;
  asm("{\n.reg .b16 h;\ncvt.rn.f16.f32 h, %1;\nmov.b32 %0, {h, h};\n}\n" : "=r"(d) : "f"(x));
  return d;
}
__device__ __forceinline__ uint32_t ldg_cg_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_cg_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <int N>
__device__ __forceinline__ void fence_u(uint32_t (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");
}
// S = Q K^T, first k-step (scale-d 0: the accumulators are write-only) / later k-steps, f16 accumulators
__device__ __forceinline__ void wg_qkh0(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {@@R16@@}, %16, %17, p, 1, 1;\n}\n"
      : @@OUT16@@
      : "l"(da), "l"(db), "r"(0));
}
__device__ __forceinline__ void wg_qkh1(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {@@R16@@}, %16, %17, p, 1, 1;\n}\n"
      : @@INOUT16@@
      : "l"(da), "l"(db), "r"(1));
}

// The packed-half online softmax of one 128-token iteration for one thread's rows g and g + 8 (FA3's FP8 scheme,
// strict max, Max_offset 8). sh[i][2 nt + r] = S(row g + 8 r, tokens 64 i + 8 nt + 2 t, + 1) as f16x2. u0 / u1: the
// rows' references (f16-exact; -inf before the first finite score), m0 / m1 = u + 8 (the strict running max).
// After the update every score x of the iteration has x <= m (up to f16 rounding of u, < 0.03), so
// p = 2^(x - u) <= ~2^8.03 < 448. Returns whether the max moved (warp-uniform); a0 / a1 the output rescale.
// p[i][kb][4]: the PV A fragments of k-step kb of stage i, the byte order of attn_ver10's f4_e4m3 packing.
__device__ __forceinline__ bool soft20(uint32_t (&sh)[2][16], float scale, uint32_t scale_h2, float& m0, float& m1,
                                       float& u0, float& u1, float& a0, float& a1, int dbg, uint32_t (&p)[2][2][4]) {
  bool need = false;
  a0 = a1 = 1.f;
  if (!(dbg & 32)) {
    // max trees over the 16 f16x2 registers of each row (both halves are the same row)
    uint32_t r0[8], r1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = k >> 2, nt = (k & 3);
      r0[k] = hmax2u(sh[i][2 * nt], sh[i][2 * nt + 8]);
      r1[k] = hmax2u(sh[i][2 * nt + 1], sh[i][2 * nt + 9]);
    }
#pragma unroll
    for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
      for (int k = 0; k < w; ++k) {
        r0[k] = hmax2u(r0[k], r0[k + w]);
        r1[k] = hmax2u(r1[k], r1[k + w]);
      }
    // lo = row g, hi = row g + 8
    uint32_t c = hmax2u(__byte_perm(r0[0], r1[0], 0x5410), __byte_perm(r0[0], r1[0], 0x7632));
    c = hmax2u(c, __shfl_xor_sync(0xffffffffu, c, 1));
    c = hmax2u(c, __shfl_xor_sync(0xffffffffu, c, 2));
    const float x0 = hlo(c) * scale, x1 = hhi(c) * scale;
    need = __any_sync(0xffffffffu, (x0 > m0) || (x1 > m1));
    if (need) {
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float v0 = n0 == -INFINITY ? -INFINITY : f16r(n0 - 8.f);
      const float v1 = n1 == -INFINITY ? -INFINITY : f16r(n1 - 8.f);
      a0 = (u0 == -INFINITY) ? 0.f : ex2(u0 - v0);
      a1 = (u1 == -INFINITY) ? 0.f : ex2(u1 - v1);
      m0 = n0;
      m1 = n1;
      u0 = v0;
      u1 = v1;
    }
  }
  const uint32_t nu0 = h2dup(u0 == -INFINITY ? 0.f : -u0), nu1 = h2dup(u1 == -INFINITY ? 0.f : -u1);
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t e[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {   // n8 tiles 4 kb + q of stage i, rows g (e[2q]) and g + 8 (e[2q + 1])
        const uint32_t y0 = hfma2u(sh[i][2 * (4 * kb + q)], scale_h2, nu0);
        const uint32_t y1 = hfma2u(sh[i][2 * (4 * kb + q) + 1], scale_h2, nu1);
        e[2 * q] = (dbg & 1) ? y0 : hex2u(y0);
        e[2 * q + 1] = (dbg & 1) ? y1 : hex2u(y1);
      }
      // ver10: p[kb][0] = row g, tiles 4kb, 4kb+1; [1] row g + 8, same tiles; [2] row g, tiles 4kb+2, 4kb+3; [3] g + 8
      p[i][kb][0] = h2e4(e[0]) | (h2e4(e[2]) << 16);
      p[i][kb][1] = h2e4(e[1]) | (h2e4(e[3]) << 16);
      p[i][kb][2] = h2e4(e[4]) | (h2e4(e[6]) << 16);
      p[i][kb][3] = h2e4(e[5]) | (h2e4(e[7]) << 16);
    }
  return need;
}

template <int DEPTH, bool P1, int FL>
__global__ void __launch_bounds__(256, 2)
attn_ver20_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens, const int* __restrict__ pt,
                  long long spt, int page, const uint8_t* kc, const uint8_t* vc, int hkv,
                  const float* __restrict__ ksp, float scale_log2, int ns, int nsl, float* __restrict__ o_part,
                  float* __restrict__ m_part, float* __restrict__ l_part, int* cnt) {
  constexpr bool PIPE = (FL & V20_PIPE) != 0;
  constexpr int NT = 256, STAGE = TN * 256, VTB = 9216, NO = 36, NVT = PIPE ? 2 : 1;
  constexpr int NIDX = v20_nidx<DEPTH>();
  static_assert(DEPTH >= 4 && DEPTH <= 6, "ring");
  static_assert(NIDX >= 2 * DEPTH, "page-table slots");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* ring = smem;                                    // [DEPTH][K 8 KB | V 8 KB]
  uint8_t* vt = smem + DEPTH * STAGE;                      // [NVT][2 heads][72 rows][128 B] E4M3, SW128
  uint8_t* qt = vt + NVT * 2 * VTB;                        // [64 rows][128 B] E4M3, both heads, swizzled
  int* idxr = reinterpret_cast<int*>(qt + 8192);           // [NIDX][TN]
  int* sflag = idxr + NIDX * TN;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3;
  const int dbg = (FL & V20_DBG) ? read_dbg() : 0;
  const int cta = blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t* stamp = ((dbg & 256) && cta < 256) ? reinterpret_cast<uint32_t*>(cnt + STAMP_OFF) + 5 * cta : nullptr;
  if (stamp && tid == 0) stamp[0] = static_cast<uint32_t>(gtime());
  const int npair = hkv >> 1;
  const int s = blockIdx.x, gid = blockIdx.y;
  const int b = gid / npair, h0 = (gid % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + ns - 1) / ns;
  chunk = (chunk + 2 * TN - 1) / (2 * TN) * (2 * TN);
  const int start = min(s * chunk, seq);
  const int end = min(start + chunk, seq);
  const int niter = (end - start + 2 * TN - 1) / (2 * TN);
  const int nt64 = 2 * niter;                              // tiles of the iterations (past `end`: zero-filled)
  const long long rowb = static_cast<long long>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  const int cl = tid & 7, tok0 = tid >> 3;
  const uint8_t* kbase = kc + h0 * HD + cl * 16;
  const uint8_t* vbase = vc + h0 * HD + cl * 16;
  const uint32_t dsto = static_cast<uint32_t>(tok0 * 128 + ((cl ^ (tok0 & 7)) << 4));
  const uint32_t ring0 = su32(ring);
  auto issue_idx = [&](int x) {
    if (tid < TN) {
      const int tt = start + x * TN + tid;
      const bool ok = (x < nt64) && (tt < end);
      cp4(su32(idxr + (x % NIDX) * TN + tid), ok ? (P1 ? ptb + tt : ptb + tt / page) : ptb, ok ? 4u : 0u);
    }
  };
  auto issue_data = [&](int x) {
    if (x < nt64 && !(dbg & 16)) {
      const int* ix = idxr + (x % NIDX) * TN;
      const uint32_t st = ring0 + (x % DEPTH) * STAGE + dsto;
      const int tb = start + x * TN + tok0;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tt = tb + 32 * i;
        const bool ok = tt < end;
        const long long row = P1 ? static_cast<long long>(ix[tok0 + 32 * i])
                                 : static_cast<long long>(ix[tok0 + 32 * i]) * page + (tt % page);
        const long long off = ok ? row * rowb : 0;
        cp16(st + 32 * 128 * i, kbase + off, ok ? 16u : 0u);
        cp16(st + 32 * 128 * i + TN * 128, vbase + off, ok ? 16u : 0u);
      }
    }
  };
  auto issue_tile = [&](int x) {
    issue_data(x);
    issue_idx(x + DEPTH);
    cp_commit();
  };

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the next kernel may launch
#pragma unroll 1
  for (int x = 0; x < DEPTH; ++x) issue_idx(x);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < DEPTH - 1; ++k) issue_tile(k);
  if (stamp && tid == 0) stamp[1] = static_cast<uint32_t>(gtime());   // first copies issued
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  // queries: RMSNorm, E4M3 (no RoPE: full layers), both heads, as attn_ver10 (coherent loads after the wait)
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int f = tid + NT * p;
    const int r = f >> 3, sub = f & 7;
    const int hh = r >> 6, rr = r & 63, jj = rr >> 3, gg = rr & 7;
    const long long tokn = static_cast<long long>(b) * 8 + jj;
    const uint4 raw = ldg_cg_v4(qkv + tokn * sq + ((h0 + hh) * GQ + gg) * HD + sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t lo = f4_e4m3(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    const uint32_t hi = f4_e4m3(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
    const int byte = 64 * hh + 8 * sub;
    *reinterpret_cast<uint2*>(qt + rr * 128 + ((((byte >> 4) ^ (rr & 7))) << 4) + (byte & 15)) = make_uint2(lo, hi);
  }
#pragma unroll
  for (int vb = 0; vb < NVT; ++vb) {   // Vt rows 64-71 of both heads: E4M3 1.0 (the PV MMA's row-sum columns)
    const int hh = tid >> 7, off = (tid & 127) * 8;
    *reinterpret_cast<uint2*>(vt + (vb * 2 + hh) * VTB + 8192 + off) = make_uint2(0x38383838u, 0x38383838u);
  }
  fence_async_smem();
  __syncthreads();

  const float scale = scale_log2 * ksp[0];
  const uint32_t scale_h2 = h2dup(scale);
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, u0 = -INFINITY, u1 = -INFINITY;
  const uint64_t qd = gdesc(su32(qt) + 64 * wg, 1024);
  const uint64_t kd0 = gdesc(su32(ring) + 64 * wg, 1024);
  const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * wg + wl) ^ (lane & 7)) << 4));
  auto vt_head = [&](int vb) -> uint32_t { return su32(vt) + (vb * 2 + wg) * VTB; };

  // V of tile x (ring) -> columns 64 half .. of this head's Vt buffer vb (attn_ver10's transpose with j & 1 = half)
  auto transpose = [&](int x, int half, int vb) {
    if (!(dbg & 2)) {
      const uint32_t Vs = ring0 + (x % DEPTH) * STAGE + TN * 128;
      const uint32_t sdst = vt_head(vb) + (16 * wl + (lane & 15)) * 128;
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * half + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
    }
  };
  uint32_t sh[2][16];
  auto qk = [&](int j) {   // S(j) = Q K^T over tiles 2j, 2j + 1
    if (!(dbg & 4)) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint64_t kd = kd0 + static_cast<uint64_t>(((2 * j + i) % DEPTH) * (STAGE >> 4));
        wg_qkh0(sh[i], qd, kd);
        wg_qkh1(sh[i], qd + 2, kd + 2);
      }
    }
    wg_commit();
  };
  auto pv = [&](uint32_t (&p)[2][2][4], int vb) {   // O += P Vt over the iteration's 128 tokens (4 k-steps)
    if (!(dbg & 8)) {
      const uint64_t vd = gdesc(vt_head(vb), 1024);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) wg_pvx<NO>(o, p[kb >> 1][kb & 1], vd + static_cast<uint64_t>(2 * kb));
    }
    wg_commit();
  };
  auto tail_mask = [&](int j) {   // scores of tokens past `end` -> -inf (f16 0xFC00)
    const int tbase = start + j * 2 * TN;
    if (tbase + 2 * TN > end) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int tk = tbase + 64 * i + 8 * nt + 2 * t;
          const uint32_t mk = (tk >= end ? 0x0000ffffu : 0u) | (tk + 1 >= end ? 0xffff0000u : 0u);
          sh[i][2 * nt] = (sh[i][2 * nt] & ~mk) | (0xFC00FC00u & mk);
          sh[i][2 * nt + 1] = (sh[i][2 * nt + 1] & ~mk) | (0xFC00FC00u & mk);
        }
    }
  };
  auto rescale = [&](float a0, float a1) {
#pragma unroll
    for (int nt = 0; nt < NO / 4; ++nt) {
      o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
    }
  };
  auto keep2 = [&](uint32_t (&p)[2][2][4]) {
    keep_p(p[0], ns < 0, su32(sflag));
    keep_p(p[1], ns < 0, su32(sflag));
  };
  auto fence_p2 = [&](uint32_t (&p)[2][2][4]) {
    fence_regs_p(p[0]);
    fence_regs_p(p[1]);
  };

  uint32_t pc[2][2][4], pn[2][2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int r = 0; r < 4; ++r) pc[i][kb][r] = pn[i][kb][r] = 0u;
  if (niter > 0 && !PIPE) {
    // SEQ, rotated so every wgmma is retired inside the loop body that issued it (ptxas does not follow a wgmma across
    // the back-edge and would serialize them): the head of iteration 0 (barrier, copies, QK(0), Vt(0)) is peeled;
    // body j = softmax(j), PV(j), then the head of iteration j + 1 (barrier, copies, QK(j + 1), the PV(j) wait,
    // Vt(j + 1), the QK(j + 1) wait), or the PV(j) wait on the last.
    float a0, a1;
    cp_wait<DEPTH - 3>();
    fence_async_smem();
    __syncthreads();
    if (stamp && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());
    issue_tile(DEPTH - 1);
    wg_fence();
    qk(0);
    transpose(0, 0, 0);
    transpose(1, 1, 0);
    fence_async_smem();
    bar_named(1 + wg, 128);   // Vt(0) complete in this warpgroup before PV(0)
    wg_wait<0>();
    fence_u(sh[0]);
    fence_u(sh[1]);
    tail_mask(0);
#pragma unroll 1
    for (int j = 0; j < niter; ++j) {
      const bool need = soft20(sh, scale, scale_h2, m0, m1, u0, u1, a0, a1, dbg, pc);
      fence_p2(pc);
      if (need) rescale(a0, a1);
      wg_fence();
      pv(pc, 0);
      if (j + 1 < niter) {
        const int jn = j + 1;
        cp_wait<DEPTH - 4>();   // tiles 2jn, 2jn + 1 landed (this thread's copies)
        fence_async_smem();
        __syncthreads();        // everyone's copies
        issue_tile(2 * jn + DEPTH - 2);   // into the stages of tiles 2jn - 2 and 2jn - 1
        issue_tile(2 * jn + DEPTH - 1);
        qk(jn);
        wg_wait<1>();           // PV(j) (the older group) done in this warp
        keep2(pc);
        fence_regs(o);
        bar_named(1 + wg, 128);   // ... and in the warpgroup's other warps: Vt may be overwritten
        transpose(2 * jn, 0, 0);
        transpose(2 * jn + 1, 1, 0);
        fence_async_smem();
        bar_named(1 + wg, 128);   // Vt(jn) complete before PV(jn)
        wg_wait<0>();           // QK(jn)
        fence_u(sh[0]);
        fence_u(sh[1]);
        tail_mask(jn);
      } else {
        wg_wait<0>();           // PV(last)
        keep2(pc);
        fence_regs(o);
      }
    }
  }
  if (niter > 0 && PIPE) {
    float a0, a1;
    // ---- iteration 0: tiles 0, 1 (o is zero: nothing to rescale)
    cp_wait<DEPTH - 3>();
    fence_async_smem();
    __syncthreads();
    if (stamp && tid == 0) stamp[2] = stamp[3] = static_cast<uint32_t>(gtime());
    issue_tile(DEPTH - 1);
    wg_fence();
    qk(0);
    transpose(0, 0, 0);
    transpose(1, 1, 0);
    fence_async_smem();
    wg_wait<0>();
    fence_u(sh[0]);
    fence_u(sh[1]);
    tail_mask(0);
    soft20(sh, scale, scale_h2, m0, m1, u0, u1, a0, a1, dbg, pc);
    fence_p2(pc);
    // ---- iterations j >= 1
#pragma unroll 1
    for (int j = 1; j < niter; ++j) {
      cp_wait<DEPTH - 4>();   // tiles 2j, 2j + 1 landed (this thread's copies)
      fence_async_smem();
      __syncthreads();        // everyone's copies; Vt(j - 1) published and PV(j - 2) done everywhere
      issue_tile(2 * j + DEPTH - 2);   // into the stages of tiles 2j - 2 and 2j - 1
      issue_tile(2 * j + DEPTH - 1);
      {
        wg_fence();
        qk(j);
        pv(pc, (j - 1) & 1);
        transpose(2 * j, 0, j & 1);
        transpose(2 * j + 1, 1, j & 1);
        fence_async_smem();
        wg_wait<1>();          // QK(j)
        fence_u(sh[0]);
        fence_u(sh[1]);
        tail_mask(j);
        const bool need = soft20(sh, scale, scale_h2, m0, m1, u0, u1, a0, a1, dbg, pn);
        fence_p2(pn);
        if (ns < 0) hang_trap(cnt + ERR_IDX, 98);   // never taken: ends the block so ptxas keeps the wait below
        wg_wait<0>();          // PV(j - 1)
        keep2(pc);
        fence_regs(o);
        fence_p2(pc);
        if (need) rescale(a0, a1);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int kb = 0; kb < 2; ++kb)
#pragma unroll
            for (int r = 0; r < 4; ++r) pc[i][kb][r] = pn[i][kb][r];
      }
    }
    bar_named(1 + wg, 128);   // Vt(niter - 1) complete in this warpgroup
    wg_fence();
    pv(pc, (niter - 1) & 1);
    wg_wait<0>();
    keep2(pc);
    fence_regs(o);
  }
  const float l0 = o[32], l1 = o[34];
  const int grp = b * hkv + h0 + wg;
  const long long sr0 = (static_cast<long long>(grp) * nsl + s) * 64 + 16 * wl + g;
  const long long sr1 = sr0 + 8;
  if (t == 0) {
    m_part[sr0] = u0; l_part[sr0] = l0;   // the published reference = u (-inf: an empty slice)
    m_part[sr1] = u1; l_part[sr1] = l1;
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *reinterpret_cast<float4*>(o_part + sr0 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c], o[8 * c + 4], o[8 * c + 1], o[8 * c + 5]);
    *reinterpret_cast<float4*>(o_part + sr1 * HD + 16 * c + 4 * t) =
        make_float4(o[8 * c + 2], o[8 * c + 6], o[8 * c + 3], o[8 * c + 7]);
  }
  if (stamp) {
    __syncthreads();
    if (tid == 0) stamp[4] = static_cast<uint32_t>(gtime());
  }
}

}  // namespace okca
"""

_ATTN_HOST_WS = r"""

// ---- v31b host: attn_ver9_kernel (codes 300 + c) and attn_dec3_kernel (codes 400 + c); tables in _V9_CFG /
// _D3_CFG of the Python side. The production build has the OKCA_*2 entries for both page layouts; the bench build
// (-DOKCA_BENCH_VARIANTS) adds the OKCA_*1 entries, page 1 only. ----
template <int DEPTH, bool P1, int FL>
static void launch_ver9(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                        torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& vs, torch::Tensor& o_part,
                        torch::Tensor& m_part, torch::Tensor& l_part, torch::Tensor& cnt, torch::Tensor& loc,
                        torch::Tensor& out, int64_t hkv, int64_t page, int64_t ns, int64_t nsl, double scale_log2) {
  constexpr size_t smem = okca::ver9_smem<DEPTH, FL>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_ver9_kernel<DEPTH, P1, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_ver9_kernel<DEPTH, P1, FL>, grid, dim3(256), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), vs.data_ptr<float>(), static_cast<float>(scale_log2),
      static_cast<int>(ns), static_cast<int>(nsl), o_part.data_ptr<float>(), m_part.data_ptr<float>(),
      l_part.data_ptr<float>(), cnt.data_ptr<int>(), reinterpret_cast<const long long*>(loc.data_ptr<int64_t>()),
      reinterpret_cast<uint16_t*>(out.data_ptr()));
}

template <int TW, int DW, bool P1, int FL>
static void launch_dec3(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                        torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& vs, torch::Tensor& o_part,
                        torch::Tensor& m_part, torch::Tensor& l_part, torch::Tensor& cnt, torch::Tensor& loc,
                        torch::Tensor& out, int64_t hkv, int64_t page, int64_t ns, int64_t nsl, double scale_log2) {
  constexpr size_t smem = okca::dec3_smem<TW, DW>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_dec3_kernel<TW, DW, P1, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_dec3_kernel<TW, DW, P1, FL>, grid, dim3(128), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), vs.data_ptr<float>(), static_cast<float>(scale_log2),
      static_cast<int>(ns), static_cast<int>(nsl), o_part.data_ptr<float>(), m_part.data_ptr<float>(),
      l_part.data_ptr<float>(), cnt.data_ptr<int>(), reinterpret_cast<const long long*>(loc.data_ptr<int64_t>()),
      reinterpret_cast<uint16_t*>(out.data_ptr()));
}

template <int DEPTH, bool P1, int FL>
static void launch_ver10(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                         torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& vs, torch::Tensor& o_part,
                         torch::Tensor& m_part, torch::Tensor& l_part, torch::Tensor& cnt, torch::Tensor& loc,
                         torch::Tensor& out, int64_t hkv, int64_t page, int64_t ns, int64_t nsl, double scale_log2) {
  constexpr size_t smem = okca::ver10_smem<DEPTH, FL>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_ver10_kernel<DEPTH, P1, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_ver10_kernel<DEPTH, P1, FL>, grid, dim3(256), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
      static_cast<int>(nsl), o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>(),
      cnt.data_ptr<int>());
}


// v44: attn_ver20_kernel (code 2014, page 1 only; the arguments of launch_ver10)
template <int DEPTH, bool P1, int FL>
static void launch_ver20(torch::Tensor& qkv, torch::Tensor& seq_lens, torch::Tensor& pt, torch::Tensor& kc,
                         torch::Tensor& vc, torch::Tensor& ks, torch::Tensor& vs, torch::Tensor& o_part,
                         torch::Tensor& m_part, torch::Tensor& l_part, torch::Tensor& cnt, torch::Tensor& loc,
                         torch::Tensor& out, int64_t hkv, int64_t page, int64_t ns, int64_t nsl, double scale_log2) {
  constexpr size_t smem = okca::ver20_smem<DEPTH, FL>();
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(okca::attn_ver20_kernel<DEPTH, P1, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pdl(okca::attn_ver20_kernel<DEPTH, P1, FL>, grid, dim3(256), smem, stream,
      reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
      pt.data_ptr<int>(), pt.stride(0), static_cast<int>(page), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
      static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
      static_cast<int>(nsl), o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>(),
      cnt.data_ptr<int>());
}

// v34b: 500 + c = attn_ver10_kernel (_V10_CFG); production 512 (V10_ROLL)
void attn_v31b(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part,
               torch::Tensor cnt, torch::Tensor loc, torch::Tensor out, int64_t hkv, int64_t page, int64_t ns,
               int64_t nsl, double scale_log2, int64_t code) {
  using namespace okca;
#define OKCA_ARGS qkv, seq_lens, pt, kc, vc, ks, vs, o_part, m_part, l_part, cnt, loc, out, hkv, page, ns, nsl, scale_log2
#define OKCA_V9_2(C, D, F) case 300 + C: if (page == 1) launch_ver9<D, true, F>(OKCA_ARGS); \
                                         else launch_ver9<D, false, F>(OKCA_ARGS); return;
#define OKCA_V9_1(C, D, F) case 300 + C: if (page == 1) { launch_ver9<D, true, F>(OKCA_ARGS); return; } break;
#define OKCA_D3_2(C, TW, DW, F) case 400 + C: if (page == 1) launch_dec3<TW, DW, true, F>(OKCA_ARGS); \
                                              else launch_dec3<TW, DW, false, F>(OKCA_ARGS); return;
#define OKCA_D3_1(C, TW, DW, F) case 400 + C: if (page == 1) { launch_dec3<TW, DW, true, F>(OKCA_ARGS); return; } break;
#define OKCA_V10_2(C, D, F) case 500 + C: if (page == 1) launch_ver10<D, true, F>(OKCA_ARGS); \
                                          else launch_ver10<D, false, F>(OKCA_ARGS); return;
  switch (code) {
    OKCA_V9_2(1, 4, V9_LSUM)
    OKCA_V9_2(4, 4, V9_LSUM | V9_BAL)
    OKCA_V9_2(5, 8, V9_LSUM | V9_S2)
    OKCA_D3_2(2, 32, 3, D3_BAL)
    OKCA_D3_2(3, 16, 6, D3_BAL)
    OKCA_V10_2(12, 4, V10_ROLL)
    case 2014: if (page == 1) { launch_ver20<4, true, V20_PIPE>(OKCA_ARGS); return; } break;   // v44
#ifdef OKCA_BENCH_VARIANTS
    OKCA_V9_1(0, 4, 0)
    OKCA_V9_1(2, 5, V9_LSUM)
    OKCA_V9_1(3, 4, V9_LSUM | V9_FUSE)
    OKCA_V9_1(6, 12, V9_LSUM | V9_S2)
    OKCA_V9_1(7, 8, V9_LSUM | V9_S2 | V9_BAL)
    OKCA_V9_1(9, 4, V9_LSUM | V9_DBG)
    OKCA_V9_1(10, 8, V9_LSUM | V9_S2 | V9_DBG)
    OKCA_D3_1(0, 32, 3, 0)
    OKCA_D3_1(1, 16, 6, 0)
    OKCA_D3_1(4, 16, 6, D3_FUSE)
    OKCA_D3_1(5, 32, 3, D3_DBG)
    OKCA_D3_1(6, 16, 6, D3_DBG)
    OKCA_D3_1(8, 32, 3, D3_BAL | D3_DBG)
    OKCA_D3_1(9, 16, 6, D3_BAL | D3_DBG)
#endif
    default: break;
  }
#undef OKCA_ARGS
#undef OKCA_V9_2
#undef OKCA_V9_1
#undef OKCA_D3_2
#undef OKCA_D3_1
#undef OKCA_V10_2
  TORCH_CHECK(false, "attn_v31b: configuration not built: code ", code, " page ", page);
}

void attn_set_dbg(int64_t v) {
#ifdef OKCA_BENCH_VARIANTS
  const int iv = static_cast<int>(v);
  cudaMemcpyToSymbol(okca::g_dbg, &iv, sizeof(int));
#else
  TORCH_CHECK(v == 0, "attn_set_dbg: bench build only");
#endif
}
"""


def _asm_list(n, fmt):
    return ", ".join(fmt.format(i) for i in range(n))


_ATTN_CUDA_WS = (_ATTN_CUDA_WS_SRC
                 .replace("@@R32@@", _asm_list(32, "%{}"))
                 .replace("@@OUT32@@", _asm_list(32, '"=f"(d[{}])'))
                 .replace("@@R36@@", _asm_list(36, "%{}"))
                 .replace("@@INOUT36@@", _asm_list(36, '"+f"(d[{}])'))
                 .replace("@@R16@@", _asm_list(16, "%{}"))
                 .replace("@@OUT16@@", _asm_list(16, '"=r"(d[{}])'))
                 .replace("@@INOUT16@@", _asm_list(16, '"+r"(d[{}])')))


def _cuda_src():
    """The module's whole CUDA source (kernels, then host code), as load_inline compiles it."""
    return (_ATTN_CUDA + _ATTN_CUDA_WS + _B1_CUDA + _B1_CUDA_34 + _ATTN_HOST + _ATTN_HOST_WS + _B1_HOST
            + _B1_HOST_34)


_DL_CUDA = r"""
// ---- v50: dl_kernel (.t3/scratch/attndeep-tools/dl59.cu, probes removed)
// v50: the lean decode-full partial kernel (dl_kernel; bench_v60 lab kind k7 in production).
//
// dl_kernel = production attn_dec_kernel<DW, P1 = true> (d16f / d32f) with the same grid, per-warp cp.async rings,
// page-table rings, query prep, in-CTA merge and partial layout ([B, HKV, NS, 8, 64] fp32 o, m in the scaled log2
// domain, l), so production's Triton _newtok_merge runs unchanged after it. Only the math of a warp tile changes:
//   production: QK^T = E4M3 mma.sync m16n8k32 with both KV heads' rows block-diagonal in one m16 tile. sm_90 has no
//     FP8 mma.sync: ptxas emulates each one with 4-12 F2FP.F16.E4M3.UNPACK_B + 2 HMMA.16816 + 4 FADD, and half of the
//     tile is zeros; PV = f16 m16n8k16 over 128 output dims of which each row uses 64.
//   dl: swapped operands, one KV head per MMA, no zero blocks. S^T[tokens x 8 heads] = K Q^T (f16 m16n8k16, A = the K
//     rows straight from one LDS.128 per row, B = the head's queries, converted once before the loop); softmax per
//     column with lazy rescale (the warp-uniform branch only when a column max moves by > 8); P packed f16x2 and
//     transposed in registers by movmatrix into the B fragments of O^T[64 dims x 8 heads] += V^T P^T (A = V rows
//     paired by PRMT). Per 32-token warp tile: 32 HMMA (production 64), 128 + 8 F2FP (production ~185), no FADD
//     emulation.
// Template knobs: TW (warp tile tokens 16 / 32), DW (ring stages), CV (bit 0: V converted on the ALU, bit 1: K on the
// ALU: PRMT sign-replicate + SHL + LOP3 = exact f16 of e4m3 x 2^-8, the 2^8 folded into the score scale / output),
// MINB (__launch_bounds__ min blocks), FL (bit 0 loads only: no math, bit 1 math only: no copies).
// Page size 1 only (the scored layout); the host refuses other pages.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace okd59 {

constexpr int HD = 64;
constexpr int GQ = 8;

__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// Bytes 0-1 (HI = false) or 2-3 (HI = true) of w, E4M3 -> f16x2 (lower byte -> lower half). Exact.
template <bool HI>
__device__ __forceinline__ uint32_t e2h(uint32_t w) {
  uint32_t d;
  const uint16_t s = static_cast<uint16_t>(HI ? (w >> 16) : (w & 0xffffu));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(d) : "h"(s));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// The ALU conversion: h2 = two halfwords [sign-replicated byte : byte] (prmt with the selector's msb set), then
// (h2 << 7) & 0xBF80BF80 = the f16x2 of the two E4M3 values x 2^-8 (exact, denormals included; NaN codes not handled).
__device__ __forceinline__ uint32_t alu_h2(uint32_t h2) { return (h2 << 7) & 0xBF80BF80u; }
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float bf16f(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ uint32_t lds32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint32_t wsel(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

template <int TW, int DW>
constexpr size_t dl_smem() {
  return 4 * (static_cast<size_t>(DW) * TW * 256 + 2 * DW * TW * 4) + 16 * 64;
}

// Logical row r (0..7) of a 16-token m tile <-> physical token pi(r) = r ^ ((r & 1) << 2) (and r + 8 <-> pi(r) + 8):
// [0, 5, 2, 7, 4, 1, 6, 3]. With the stage's 16-byte-chunk swizzle (chunk ^ (token & 7)) this makes the K LDS.128
// (rows pi(g)) and the V LDS.64 (rows pi(2t), pi(2t + 1)) bank-conflict-free.
template <int TW, int DW, int CV, int MINB, int FL>
__global__ void __launch_bounds__(128, MINB)
dl_kernel(const uint16_t* qkv, long long sq, const int* __restrict__ seq_lens, const int* __restrict__ pt,
          long long spt, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, int hkv,
          const float* __restrict__ ksp, float scale_log2, int ns, float* __restrict__ o_part,
          float* __restrict__ m_part, float* __restrict__ l_part) {
  static_assert(TW == 16 || TW == 32, "TW");
  constexpr int MT = TW / 16;
  constexpr int WSTAGE = TW * 256;  // K rows then V rows, 128 B each
  constexpr int WRING = DW * WSTAGE + 2 * DW * TW * 4;
  constexpr bool VALU = (CV & 1) != 0, KALU = (CV & 2) != 0;
  constexpr bool NOMATH = (FL & 1) != 0, NOCOPY = (FL & 2) != 0;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* ring = smem + warp * WRING;
  int* idxr = reinterpret_cast<int*>(ring + DW * WSTAGE);  // [2 * DW][TW]
  uint8_t* qs = smem + 4 * WRING;                          // [16][64] E4M3

  const int s = blockIdx.x, pair = blockIdx.y, npair = hkv >> 1;
  const int b = pair / npair, h0 = (pair % npair) * 2;
  const int seq = seq_lens[b];
  int chunk = (seq + ns - 1) / ns;
  chunk = (chunk + 4 * TW - 1) / (4 * TW) * (4 * TW);
  const int start = s * chunk;
  const int end = min(start + chunk, seq);
  const int ntiles = end > start ? (end - start + TW - 1) / TW : 0;
  const int nmine = ntiles > warp ? (ntiles - warp + 3) / 4 : 0;  // this warp's tiles: warp + 4k
  const uint32_t rowb = static_cast<uint32_t>(hkv) * HD;
  const int* ptb = pt + static_cast<long long>(b) * spt;

  auto issue_idx = [&](int k) {  // page-table entries of this warp's k-th tile (lane = token; lanes >= TW idle)
    if (NOCOPY) return;
    if (TW == 32 || lane < TW) {
      const int tt = start + (warp + 4 * k) * TW + lane;
      const bool ok = (k < nmine) && (tt < end);
      cp4(su32(idxr + (k % (2 * DW)) * TW + lane), ok ? ptb + tt : ptb, ok ? 4u : 0u);
    }
  };
  const int cl = lane & 7, tl0 = lane >> 3;
  const uint8_t* kcol = kc + h0 * HD + cl * 16;
  const uint8_t* vcol = vc + h0 * HD + cl * 16;
  auto issue_data = [&](int k) {
    if (NOCOPY) return;
    if (k < nmine) {
      const int* ix = idxr + (k % (2 * DW)) * TW;
      const uint32_t st = su32(ring + (k % DW) * WSTAGE);
      const int t0 = start + (warp + 4 * k) * TW;
#pragma unroll
      for (int i = 0; i < TW / 4; ++i) {
        const int tok = tl0 + 4 * i;
        const int tt = t0 + tok;
        const bool ok = tt < end;
        // 32-bit byte offsets: the host refuses caches of 4 GB or more (one 64-bit add per copy instead of a
        // 64-bit multiply)
        const uint32_t off = ok ? static_cast<uint32_t>(ix[tok]) * rowb : 0u;
        const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
        cp16(dst, kcol + off, ok ? 16u : 0u);
        cp16(dst + TW * 128, vcol + off, ok ? 16u : 0u);
      }
    }
  };

  if (NOCOPY) {  // math only: a constant ring (E4M3 0x30 = 0.5) so the scores are stable
    uint32_t* r32 = reinterpret_cast<uint32_t*>(ring);
    for (int i = lane; i < DW * WSTAGE / 4; i += 32) r32[i] = 0x30303030u;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll 1
  for (int k = 0; k < DW; ++k) issue_idx(k);
  cp_commit();
  cp_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int k = 0; k < DW - 1; ++k) {
    issue_data(k);
    issue_idx(k + DW);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  // Queries (16 rows: 8 per KV head), RMSNorm then E4M3 (as production), staged once per CTA.
  {
    const int r = tid >> 3, sub = tid & 7, hh = r >> 3, gg = r & 7;
    const uint4 raw = *reinterpret_cast<const uint4*>(qkv + static_cast<long long>(b) * sq + ((h0 + hh) * GQ + gg) * HD +
                                                      sub * 8);
    float x[8];
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      x[2 * i] = bf16f(w[i] & 0xffffu);
      x[2 * i + 1] = bf16f(w[i] >> 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t pk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint16_t d;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(d) : "f"(x[2 * i + 1] * inv), "f"(x[2 * i] * inv));
      pk[i] = d;
    }
    *reinterpret_cast<uint2*>(qs + r * 64 + sub * 8) = make_uint2(pk[0] | (pk[1] << 16), pk[2] | (pk[3] << 16));
  }
  __syncthreads();
  // B fragments of S^T = K Q^T (m16n8k16, B = Q^T: k = dims, n = query head g of the group). k-step j holds dims
  // 16t + 4j + {0, 1} (b0) and + {2, 3} (b1): the order in which a thread's K LDS.128 delivers them.
  uint32_t qb[2][4][2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = lds32(qs + (h * 8 + g) * 64 + 16 * t + 4 * j);
      qb[h][j][0] = e2h<false>(w);
      qb[h][j][1] = e2h<true>(w);
    }

  const float scale = scale_log2 * ksp[0] * (KALU ? 256.f : 1.f);  // raw score -> log2 domain
  const float rscale = 1.f / scale;
  float o[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int d = 0; d < 4; ++d) o[h][d][0] = o[h][d][1] = o[h][d][2] = o[h][d][3] = 0.f;
  // Columns ci = 2h + e: KV head h, query head 2t + e. m in the log2 domain (the published max), l = this lane's
  // partial row sum (reduced over g at the end), thr = (m + 8) / scale in the raw score domain.
  float m[4], l[4], thr[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    m[c] = -INFINITY;
    l[c] = 0.f;
    thr[c] = -INFINITY;
  }
  const int pg = g ^ ((g & 1) << 2);  // pi(g)
  int kof[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) kof[h] = pg * 128 + (((4 * h + t) ^ pg) << 4);
  // V rows pi(2t) = 2t, pi(2t + 1) = (2t + 1) ^ 4, and the same + 8; this lane's bytes 8g .. 8g + 7 of head h.
  int vof[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int ra = 2 * t, rb = (2 * t + 1) ^ 4;
    const int rows[4] = {ra, rb, ra + 8, rb + 8};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      vof[h][i] = rows[i] * 128 + (((4 * h + (g >> 1)) ^ (rows[i] & 7)) << 4) + 8 * (g & 1);
  }

#pragma unroll 1
  for (int k = 0; k < nmine; ++k) {
    cp_wait<DW - 2>();
    __syncwarp();
    issue_data(k + DW - 1);
    issue_idx(k + 2 * DW - 1);
    cp_commit();
    if (NOMATH) continue;
    const uint8_t* Ks = ring + (k % DW) * WSTAGE;
    const uint8_t* Vs = Ks + TW * 128;
    const int t0 = start + (warp + 4 * k) * TW;
    float sc[MT][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 ka = lds128(Ks + mt * 2048 + kof[h]);
        const uint4 kb = lds128(Ks + mt * 2048 + kof[h] + 1024);
        float* c = sc[mt][h];
        c[0] = c[1] = c[2] = c[3] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t wa = wsel(ka, j), wb = wsel(kb, j);
          uint32_t a0, a1, a2, a3;
          if (KALU) {
            a0 = alu_h2(prmt(wa, wa, 0x9180u));
            a1 = alu_h2(prmt(wb, wb, 0x9180u));
            a2 = alu_h2(prmt(wa, wa, 0xB3A2u));
            a3 = alu_h2(prmt(wb, wb, 0xB3A2u));
          } else {
            a0 = e2h<false>(wa);
            a1 = e2h<false>(wb);
            a2 = e2h<true>(wa);
            a3 = e2h<true>(wb);
          }
          hmma(sc[mt][h], a0, a1, a2, a3, qb[h][j][0], qb[h][j][1]);
        }
      }
    if (t0 + TW > end) {  // the slice's last, partial tile
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if (t0 + 16 * mt + pg + (i >= 2 ? 8 : 0) >= end) sc[mt][h][i] = -INFINITY;
    }
    // Lazy rescale: only when some column's tile max exceeds its running max by more than 8 (log2 units).
    float x[4];
    bool need = false;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int h = c >> 1, e = c & 1;
      float v = fmaxf(sc[0][h][e], sc[0][h][2 + e]);
#pragma unroll
      for (int mt = 1; mt < MT; ++mt) v = fmaxf(v, fmaxf(sc[mt][h][e], sc[mt][h][2 + e]));
      x[c] = v;
      need |= v > thr[c];
    }
    if (__any_sync(0xffffffffu, need)) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float v = x[c];
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
        const float nm = fmaxf(m[c], v * scale);
        const float u = nm == -INFINITY ? 0.f : nm;
        const float a = ex2(m[c] - u);
        l[c] *= a;
        m[c] = nm;
        thr[c] = nm == -INFINITY ? -INFINITY : (nm + 8.f) * rscale;
        const int h = c >> 1, e = c & 1;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          o[h][d][e] *= a;
          o[h][d][2 + e] *= a;
        }
      }
    }
    float u[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) u[c] = m[c] == -INFINITY ? 0.f : m[c];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float* c = sc[mt][h];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          c[i] = ex2(fmaf(c[i], scale, -u[2 * h + (i & 1)]));
          l[2 * h + (i & 1)] += c[i];
        }
        // P^T B fragments: rows (tokens) g / g + 8 x columns (heads) 2t, 2t + 1, transposed by movmatrix.
        const uint32_t b0 = movt(pack_h2(c[0], c[1]));
        const uint32_t b1 = movt(pack_h2(c[2], c[3]));
        const uint8_t* V = Vs + mt * 2048;
        const uint2 wA = lds64(V + vof[h][0]), wB = lds64(V + vof[h][1]);
        const uint2 wC = lds64(V + vof[h][2]), wD = lds64(V + vof[h][3]);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const uint32_t uA = half ? wA.y : wA.x, uB = half ? wB.y : wB.x;
          const uint32_t uC = half ? wC.y : wC.x, uD = half ? wD.y : wD.x;
          // f16x2 token pairs (2t, 2t + 1) [p] and (2t + 8, 2t + 9) [q] of dims 8g + 4 half + dd
          uint32_t p[4], q[4];
          if (VALU) {
            p[0] = alu_h2(prmt(uA, uB, 0xC480u));
            p[1] = alu_h2(prmt(uA, uB, 0xD591u));
            p[2] = alu_h2(prmt(uA, uB, 0xE6A2u));
            p[3] = alu_h2(prmt(uA, uB, 0xF7B3u));
            q[0] = alu_h2(prmt(uC, uD, 0xC480u));
            q[1] = alu_h2(prmt(uC, uD, 0xD591u));
            q[2] = alu_h2(prmt(uC, uD, 0xE6A2u));
            q[3] = alu_h2(prmt(uC, uD, 0xF7B3u));
          } else {
            const uint32_t x01 = prmt(uA, uB, 0x5140u), x23 = prmt(uA, uB, 0x7362u);
            const uint32_t y01 = prmt(uC, uD, 0x5140u), y23 = prmt(uC, uD, 0x7362u);
            p[0] = e2h<false>(x01);
            p[1] = e2h<true>(x01);
            p[2] = e2h<false>(x23);
            p[3] = e2h<true>(x23);
            q[0] = e2h<false>(y01);
            q[1] = e2h<true>(y01);
            q[2] = e2h<false>(y23);
            q[3] = e2h<true>(y23);
          }
          // dim tile dt = 2 half + (dd >> 1): row g = dim 8g + 2dt, row g + 8 = dim 8g + 2dt + 1
          hmma(o[h][2 * half], p[0], p[1], q[0], q[1], b0, b1);
          hmma(o[h][2 * half + 1], p[2], p[3], q[2], q[3], b0, b1);
        }
      }
  }
  cp_wait<0>();
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    l[c] += __shfl_xor_sync(0xffffffffu, l[c], 4);
    l[c] += __shfl_xor_sync(0xffffffffu, l[c], 8);
    l[c] += __shfl_xor_sync(0xffffffffu, l[c], 16);
  }
  __syncthreads();  // every warp is done with its ring: reuse the shared memory as the merge scratch
  float* so = reinterpret_cast<float*>(smem);  // [4 warps][16 rows = 8h + n][64 dims]
  float* sm = so + 4 * 16 * 64;                // [4][16]
  float* sl = sm + 64;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = 8 * h + 2 * t + e;
      float* dst = so + (warp * 16 + row) * 64 + 8 * g;
      *reinterpret_cast<float4*>(dst) = make_float4(o[h][0][e], o[h][0][2 + e], o[h][1][e], o[h][1][2 + e]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(o[h][2][e], o[h][2][2 + e], o[h][3][e], o[h][3][2 + e]);
      if (g == 0) {
        sm[warp * 16 + row] = m[2 * h + e];
        sl[warp * 16 + row] = l[2 * h + e];
      }
    }
  __syncthreads();
  const int row = tid >> 3, hh = row >> 3, dd = (tid & 7) * 8;
  float mm = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) mm = fmaxf(mm, sm[w * 16 + row]);
  const float mu = mm == -INFINITY ? 0.f : mm;
  float wt[4], ll = 0.f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    wt[w] = ex2(sm[w * 16 + row] - mu);
    ll += wt[w] * sl[w * 16 + row];
  }
  const int grp = b * hkv + h0 + hh;
  const long long sr = (static_cast<long long>(grp) * ns + s) * GQ + (row & 7);
  if ((tid & 7) == 0) {
    m_part[sr] = mm;
    l_part[sr] = ll;
  }
  constexpr float OSC = VALU ? 256.f : 1.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) acc += wt[w] * so[(w * 16 + row) * 64 + dd + e];
    o_part[sr * HD + dd + e] = acc * OSC;
  }
}

}  // namespace okd59
"""

_DL_HOST = r"""
// ---- v50: dl_partials = dl_kernel<32, 2, 1, 3, 0> (bench_v60 kind k7), launched as attn_dec (PDL, grid (ns, pairs))
#include <c10/cuda/CUDAStream.h>
template <typename... KArgs, typename... Args>
static void dl_launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                          Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

void dl_partials(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
                 torch::Tensor ks, torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, int64_t hkv,
                 int64_t ns, double scale_log2) {
  TORCH_CHECK(hkv % 2 == 0, "dl_partials: even KV heads only");
  TORCH_CHECK(kc.numel() < (int64_t(1) << 32) && vc.numel() < (int64_t(1) << 32), "dl_partials: caches must be < 4 GB");
  TORCH_CHECK(pt.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32, "dl_partials: int32 page table / lengths");
  constexpr int TW = 32, DW = 2, CV = 1, MINB = 3;
  constexpr size_t smem = okd59::dl_smem<TW, DW>();
  auto kern = okd59::dl_kernel<TW, DW, CV, MINB, 0>;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    configured = true;
  }
  const int B = static_cast<int>(seq_lens.size(0));
  dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(B * (hkv / 2)));
  dl_launch_pdl(kern, grid, dim3(128), smem, c10::cuda::getCurrentCUDAStream().stream(),
                reinterpret_cast<const uint16_t*>(qkv.data_ptr()), qkv.stride(0), seq_lens.data_ptr<int>(),
                pt.data_ptr<int>(), pt.stride(0), kc.data_ptr<uint8_t>(), vc.data_ptr<uint8_t>(),
                static_cast<int>(hkv), ks.data_ptr<float>(), static_cast<float>(scale_log2), static_cast<int>(ns),
                o_part.data_ptr<float>(), m_part.data_ptr<float>(), l_part.data_ptr<float>());
}
"""

_DL_CPP = r"""
void dl_partials(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
                 torch::Tensor ks, torch::Tensor o_part, torch::Tensor m_part, torch::Tensor l_part, int64_t hkv,
                 int64_t ns, double scale_log2);
"""


def _attn_sources():
    """(cpp, cuda) sources exactly as load_inline compiles them (local compile checks use this too)."""
    cpp, cuda = _sl_sources((_ATTN_CPP + _B1_CPP + _B1_CPP_34, _cuda_src()))
    return cpp + _DL_CPP, cuda + _DL_CUDA + _DL_HOST   # v50: dl_kernel (make_v50board.py)


# --------------------------------------------------------------------- CUDA path (full layers)
# Large-batch full-attention layers: a CUDA kernel computes the old-cache partial states
# (cp.async ring, E4M3 mma for QK, f16 mma for PV), then one Triton kernel builds and stores the
# block's new keys and values, attends them, merges the partials and applies the norm-gate.

_ATTN_MOD = None
_ATTN_MOD_NAME = "okc_attn_v50"
_ATTN_MOD_FLAGS = []  # the bench build adds -DOKCA_BENCH_VARIANTS


def _attn_module():
    global _ATTN_MOD
    if _ATTN_MOD is None:
        from torch.utils.cpp_extension import load_inline

        cpp, cuda = _attn_sources()
        _ATTN_MOD = load_inline(
            name=_ATTN_MOD_NAME,
            cpp_sources=cpp,
            cuda_sources=cuda,
            functions=["attn_partials", "attn_v31b", "attn_set_dbg", "attn_b1", "attn_b1_clusters", "attn_b1_34", "attn_sl", "attn_sl_clusters", "attn_sl_smem", "attn_slb1", "attn_sl_mark", "attn_sl_spin", "attn_sl_probe", "attn_sl_l2pf", "attn_sl_pre_setup", "dl_partials"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"] + _ATTN_MOD_FLAGS,
            verbose=False,
        )
    return _ATTN_MOD


@triton.jit
def _q_tile(qkv_ptr, tok, qcol, rmask, cd, pos_f, freq_ptr, stride_qkv,
            D: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr, INTERP: tl.constexpr):
    """Normalized (and rotated) queries of one KV head's group, rounded to E4M3: [rows, D]."""
    base = tok[:, None] * stride_qkv + qcol[:, None]
    x = tl.load(qkv_ptr + base + cd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    x = x * inv[:, None]
    if ROPE:
        xp = tl.load(qkv_ptr + base + (cd ^ 1)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        xp = xp * inv[:, None]
        f = tl.load(freq_ptr + cd // 2)
        cs, sn = _cos_sin(pos_f[:, None], f[None, :], INTERP)
        x = tl.where((cd % 2 == 0)[None, :], x * cs - xp * sn, xp * sn + x * cs)
    return _to_e4m3(x, INTERP)


@triton.jit
def _new_kv(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h, seq, ks, vs, freq_ptr, stride_qkv, do_store,
            HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, D: tl.constexpr,
            BLOCK_NEW: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr, INTERP: tl.constexpr):
    """One KV head's new keys and values for the block (norm, RoPE, E4M3); stored when do_store."""
    i = tl.arange(0, BLOCK_NEW)
    cd = tl.arange(0, D)
    iv = i < L
    tokn = (b * L + i).to(tl.int64)
    kbase = tokn[:, None] * stride_qkv + HQ * D + h * D
    kx = tl.load(qkv_ptr + kbase + cd[None, :], mask=iv[:, None], other=0.0).to(tl.float32)
    vx = tl.load(qkv_ptr + kbase + HKV * D + cd[None, :], mask=iv[:, None], other=0.0).to(tl.float32)
    loc = tl.load(loc_ptr + b * L + i, mask=iv, other=0).to(tl.int64)
    inv = tl.rsqrt(tl.sum(kx * kx, 1) / D + EPS)
    kx = kx * inv[:, None]
    if ROPE:
        kp = tl.load(qkv_ptr + kbase + (cd ^ 1)[None, :], mask=iv[:, None], other=0.0).to(tl.float32)
        kp = kp * inv[:, None]
        f = tl.load(freq_ptr + cd // 2)
        cs, sn = _cos_sin((seq + i).to(tl.float32)[:, None], f[None, :], INTERP)
        kx = tl.where((cd % 2 == 0)[None, :], kx * cs - kp * sn, kp * sn + kx * cs)
    k8 = _to_e4m3(kx / ks, INTERP)
    v8 = _to_e4m3(vx / vs, INTERP)
    coff = loc[:, None] * (HKV * D) + h * D + cd[None, :]
    smask = iv[:, None] & do_store
    tl.store(kc_ptr + coff, k8, mask=smask)
    tl.store(vc_ptr + coff, v8, mask=smask)
    return k8, v8


@triton.jit
def _newtok_merge(
    qkv_ptr, seq_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, freq_ptr, o_ptr, m_ptr, l_ptr, out_ptr,
    stride_qkv, scale_log2, NS,
    HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    ROPE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_NEW: tl.constexpr, SB: tl.constexpr,
    EPS: tl.constexpr, INTERP: tl.constexpr,
):
    """Program (request x KV head, block of BLOCK_M query rows): the block's own tokens (built and
    stored once per head, attended causally), merged with the NS cached-key partial states
    [B, HKV, NS, R, D], then RMSNorm x sigmoid(gate)."""
    if not INTERP:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()   # PDL: the partials (and qkv) are complete past here
    hid = tl.program_id(0)
    rbi = tl.program_id(1)
    b = hid // HKV
    h = hid % HKV
    R: tl.constexpr = L * G
    rr = rbi * BLOCK_M + tl.arange(0, BLOCK_M)
    rvalid = rr < R
    j = rr // G
    g = rr % G
    cd = tl.arange(0, D)
    tok = (b * L + j).to(tl.int64)
    seq = tl.load(seq_ptr + b)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    scale = scale_log2 * ks
    q8 = _q_tile(qkv_ptr, tok, (h * G + g) * D, rvalid, cd, (seq + j).to(tl.float32), freq_ptr,
                 stride_qkv, D, ROPE, EPS, INTERP)
    k8, v8 = _new_kv(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h, seq, ks, vs, freq_ptr, stride_qkv, rbi == 0,
                     HQ, HKV, L, D, BLOCK_NEW, ROPE, EPS, INTERP)
    i = tl.arange(0, BLOCK_NEW)
    nvalid = (i < L)[None, :] & (i[None, :] <= j[:, None])
    m = tl.full([BLOCK_M], float("-inf"), tl.float32)
    lsum = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    m, lsum, acc = _softmax_step(tl.dot(q8, tl.trans(k8)) * scale, nvalid, m, lsum, acc, v8.to(tl.float16))
    base = hid * NS * R + rr
    sl = tl.arange(0, SB)
    for s0 in range(0, NS, SB):
        smask = ((s0 + sl)[:, None] < NS) & rvalid[None, :]
        idx = base[None, :] + (s0 + sl)[:, None] * R
        mw = tl.load(m_ptr + idx, mask=smask, other=float("-inf"))
        lw = tl.load(l_ptr + idx, mask=smask, other=0.0)
        po = tl.load(o_ptr + idx.to(tl.int64)[:, :, None] * D + cd[None, None, :], mask=smask[:, :, None],
                     other=0.0)
        mnew = tl.maximum(m, tl.max(mw, 0))
        msafe = tl.where(mnew == float("-inf"), 0.0, mnew)
        alpha = tl.exp2(m - msafe)
        w = tl.where(smask, tl.exp2(mw - msafe[None, :]), 0.0)
        lsum = lsum * alpha + tl.sum(w * lw, 0)
        acc = acc * alpha[:, None] + tl.sum(po * w[:, :, None], 0)
        m = mnew
    qhead = h * G + g
    obase = tok * (HQ * D) + qhead * D
    gbase = tok * stride_qkv + (HQ + 2 * HKV) * D + qhead * D
    _epilogue(qkv_ptr, out_ptr, acc, lsum, vs, gbase, obase, rvalid, D, EPS)


def _cuda_ok(cfg):
    # the CUDA partial kernels use unrotated queries for the cached keys: no RoPE (true of this model's full layers,
    # the only ones routed to them)
    return (cfg["num_kv_heads"] % 2 == 0 and cfg["head_dim"] == 64 and not cfg["rope_theta"]
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["q_len"] in (1, 8))


# ------------------------------------------------------------------ v31b kernel tables and picks
# attn_ver9 codes 300 + c: (ring stages, flags). Flags as the CUDA V9_* bits. attn_dec3 codes 400 + c: (warp-tile
# tokens, ring stages, flags as D3_*). The production build has _V9_PROD / _D3_PROD (both page layouts); the
# bench build adds the rest (page 1 only).
_V9_LSUM, _V9_FUSE, _V9_BAL, _V9_DBG, _V9_S2 = 1, 2, 4, 8, 16
_V9_CFG = {
    300: (4, 0),                                   # FA3-order pipelining, FP32 row sums
    301: (4, _V9_LSUM),                            # + row sums from the PV MMA
    302: (5, _V9_LSUM),                            # 5 stages
    303: (4, _V9_LSUM | _V9_FUSE),                 # + fused group tail
    304: (4, _V9_LSUM | _V9_BAL),                  # + length-balanced slices (fused tail)
    305: (8, _V9_LSUM | _V9_S2),                   # two S buffers: QK(j + 1) under softmax(j), 1 CTA / SM
    306: (12, _V9_LSUM | _V9_S2),
    307: (8, _V9_LSUM | _V9_S2 | _V9_BAL),
    309: (4, _V9_LSUM | _V9_DBG),                  # 301 + phase skips / stamps
    310: (8, _V9_LSUM | _V9_S2 | _V9_DBG),          # 305 + phase skips / stamps
}
_V9_PROD = (301, 304, 305)
_D3_FUSE, _D3_DBG, _D3_BAL = 1, 2, 4
_D3_CFG = {
    400: (32, 3, 0),                    # v30's decode kernel (copy)
    401: (16, 6, 0),                    # 16-token warp tiles, 6 stages: 20 KB in flight per warp instead of 16
    402: (32, 3, _D3_BAL),              # length-balanced slices + fused tail
    403: (16, 6, _D3_BAL),
    404: (16, 6, _D3_FUSE),
    405: (32, 3, _D3_DBG),              # diagnostics (gather-only, contiguous rows, stamps)
    406: (16, 6, _D3_DBG),
    408: (32, 3, _D3_BAL | _D3_DBG),
    409: (16, 6, _D3_BAL | _D3_DBG),
}
_D3_PROD = (402, 403)
# v34b: attn_ver10_kernel codes 500 + c (ring stages, V10_* flags), from v31d_ws.py; production has 512 only
_V10_PTPF, _V10_IDXD, _V10_PAIR, _V10_BAL, _V10_DBG, _V10_ROLL = 1, 2, 4, 8, 16, 32
_V10_CFG = {512: (4, _V10_ROLL)}   # 301 rolled: one tile per loop iteration (bench_v31d: -3.3% / -3.5% vs 301)
_V10_PROD = (512,)


def _code_flags(code):
    if code >= 2000:   # v44: attn_ver20
        return 0
    if code >= 500:
        return _V10_CFG[code][1]
    return _V9_CFG[code][1] if code < 400 else _D3_CFG[code][2]


def _code_fused(code):
    if code >= 2000:
        return False
    if code >= 500:
        return False
    f = _code_flags(code)
    return bool(f & (_V9_FUSE | _V9_BAL)) if code < 400 else bool(f & (_D3_FUSE | _D3_BAL))


def _code_bal(code):
    if code >= 2000:
        return False
    if code >= 500:
        return bool(_V10_CFG[code][1] & _V10_BAL)
    return bool(_code_flags(code) & (_V9_BAL if code < 400 else _D3_BAL))


def _code_minb(code):
    if code >= 2000:
        return 2
    return 1 if code < 400 and _V9_CFG[code][1] & _V9_S2 else 2


# Which kernels serve the large-batch full layers, from BIG_B requests up (batch <= 8 belongs to the T <= 8 work,
# v32_b1; below BIG_B every shape routes exactly as v30). PICK_VER: an attn_ver9 code or None (v30's attn_ver8 +
# _newtok_merge); PICK_DEC: an attn_dec3 code or None (v30's attn_dec + _newtok_merge). Set from bench_v31b's
# "[lab] pick" lines; the defaults are untested guesses.
BIG_B = 9
# picks from bench_v31b check b98026c09d2f4f74: ver9 lsum x0.958 over B16 / B32, decode keeps v30;
# v34b: bench_v31d check d184e2384cb24192: attn_ver10 rolled (512) 133.8 / 242.1 us vs 301's 138.3 / 251.0
PICK_VER = 512
PICK_DEC = None

# v44: attn_ver20 (code 2014) for verify full from BIG_B where it was validated (bench_v50, check 77a363227cd64979:
# page 1, kv_scale 1, two KV heads); None = 512 everywhere
PICK_VER20 = 2014


def _v20_route(cfg):
    return (PICK_VER20 is not None and cfg["page_size"] == 1 and float(cfg.get("kv_scale", 1.0)) == 1.0
            and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and cfg["q_len"] == 8)




def _ws_ns(npairs, span, minb):
    """Slices per (request, KV-head pair): one wave of CTAs (minb per SM), at least 256 keys each."""
    if minb == 1:
        return max(1, min(SMS // npairs, triton.cdiv(span, 256)))
    return max(1, min(triton.cdiv(256, npairs), triton.cdiv(span, 256)))


def _bal_slots(seq_lens, npair, C):
    """bal_slot (CUDA) in Python: per group g = b * npair + p, (first CTA, slice count)."""
    seqs = [int(x) for x in seq_lens]
    B = len(seqs)
    G = B * npair
    extra = C - G
    W = npair * sum(seqs)

    def first(pw, g):
        return g + (extra * pw // W if W > 0 else extra * g // G)
    out = []
    before = 0
    for b in range(B):
        for p in range(npair):
            f0 = first(npair * before + p * seqs[b], b * npair + p)
            f1 = first(npair * before + (p + 1) * seqs[b], b * npair + p + 1)
            out.append((f0, f1 - f0))
        before += seqs[b]
    return out


def _slide_override(p, ov):
    """A sliding-layer plan with overrides (bench only in v31b: sliding moved to the T <= 8 work)."""
    p = dict(p)
    if "NS" in ov:
        p["NS"] = max(1, int(ov["NS"]))
        p["FUSE_NEW"] = p["NS"] <= 2
        nslot = p["NS"] if p["FUSE_NEW"] else p["NS"] + 1
        p["GS"] = nslot if nslot <= 32 else math.isqrt(nslot - 1) + 1
    for k in ("GS", "num_warps", "num_stages", "GPF"):
        if k in ov:
            p[k] = ov[k]
    return p


def _run_cuda(data, p):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    G = HQ // HKV
    R = L * G
    qkv = data["qkv"].view(B * L, -1)
    device = qkv.device
    ns = p["NS"]
    code = p.get("CODE")
    # balanced slices: a group may get up to C - groups + 1 slices (the slot stride); only its own are written
    nsl = ns * B * (HKV // 2) - B * (HKV // 2) + 1 if code is not None and _code_bal(code) else ns
    o_part = torch.empty((B, HKV, nsl, R, D), dtype=torch.float32, device=device)
    m_part = torch.empty((B, HKV, nsl, R), dtype=torch.float32, device=device)
    l_part = torch.empty((B, HKV, nsl, R), dtype=torch.float32, device=device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=device)
    fused = code is not None and _code_fused(code)
    if _INTERP and not _FORCE_MODULE:
        _emulate_partials(data, qkv, o_part, m_part, l_part, scale_log2, code if code is not None else p.get("DEPTH", 4),
                          ns)
        if fused:
            _emulate_tail(data, qkv, o_part, m_part, l_part, scale_log2, out)
    elif code is None and p.get("DL") and data["k_cache"].numel() < (1 << 32) and data["v_cache"].numel() < (1 << 32):
        # v50: the lean decode-full partial kernel (bench_v60 k7); same NS and partial layout as attn_dec
        _attn_module().dl_partials(qkv, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                                   data["v_cache"].view(torch.uint8), data["k_scale"], o_part, m_part, l_part, HKV, ns,
                                   scale_log2)
    elif code is None:
        _attn_module().attn_partials(qkv, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                                     data["v_cache"].view(torch.uint8), data["k_scale"], o_part, m_part, l_part,
                                     L, HKV, page, ns, scale_log2, p.get("DEPTH", 4))
    else:
        # v31b kernels: arrival counters live in the shared counter buffer (state["attn"]["counters"] in the layer)
        _attn_module().attn_v31b(qkv, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                                 data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], o_part, m_part,
                                 l_part, _counters(1 << 16, device), data["cache_loc"], out, HKV, page, ns, nsl,
                                 scale_log2, code)
    if not fused:
        rope = bool(cfg["rope_theta"])
        freq = _inv_freq(cfg["rope_theta"], D, device) if rope else data["k_scale"]
        bm = p.get("SWM", (16, 4, 4))[0]   # v89: the sweep's merge pick (sw_hook.py)
        _newtok_merge[(B * HKV, triton.cdiv(R, bm))](
            qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
            data["v_scale"], freq, o_part, m_part, l_part, out, qkv.stride(0), scale_log2, ns,
            HQ=HQ, HKV=HKV, L=L, G=G, D=D, ROPE=rope, BLOCK_M=bm, BLOCK_NEW=16, SB=p.get("SWM", (16, 4, 4))[1], EPS=RMS_EPS,
            INTERP=_INTERP, num_warps=p.get("SWM", (16, 4, 4))[2], **_pdl_kw())
    return out.view(B, L, HQ * D)


_EMU_STATS = {"p_max": 0.0, "tiles": 0}  # local tests: the largest FP32 P the FP8 emulation produced


def _ex2_poly(x):
    """ex2_poly (CUDA) in torch: round-to-nearest split, degree-3 polynomial, exponent added."""
    x = torch.clamp(x, min=-126.0)
    r = torch.round(x)   # the 1.5 * 2^23 trick rounds to nearest even, as torch.round
    f = x - r
    p = ((0.055008132 * f + 0.24220926) * f + 0.69328284) * f + 1.0
    return torch.ldexp(p, r.to(torch.int32))


def _emulate_ver8(qs, kr, vr, scale_log2, slack, lsum=False, expp=False):
    """attn_ver8_kernel's / attn_ws_kernel's numerics for one (slice, head): 64-token tiles, warp-uniform (16-row)
    max updates with the given slack, P = 2^(x - (m - (8 - slack))) rounded to E4M3, row sums from the FP32 P
    (lsum: from the rounded P, as the n72 MMA), expp: a quarter of the 2^x by the FMA-pipe polynomial
    (tokens 9, 11, 13, 15 of every 16), published max m - (8 - slack)."""
    R = qs.shape[0]
    off = 8.0 - slack
    m = torch.full((R,), float("-inf"))
    l = torch.zeros(R)
    o = torch.zeros(R, vr.shape[1])
    for t0 in range(0, kr.shape[0], 64):
        x = (qs @ kr[t0:t0 + 64].T) * scale_log2
        tm = x.max(1).values
        need = (tm > m + slack).view(-1, 16).any(1).repeat_interleave(16)
        newm = torch.where(need, torch.maximum(m, tm), m)
        alpha = torch.where(need, torch.exp2(m - torch.where(newm == float("-inf"), 0.0, newm)), 1.0)
        o *= alpha[:, None]
        l *= alpha
        m = newm
        u = torch.where(m == float("-inf"), 0.0, m - off)
        y = x - u[:, None]
        pr = torch.exp2(y)
        if expp:
            sel = torch.zeros(y.shape[1], dtype=torch.bool)
            idx = torch.arange(y.shape[1])
            sel[(idx % 16 >= 8) & (idx % 2 == 1)] = True
            pr = torch.where(sel[None, :], _ex2_poly(y), pr)
        pmax = float(pr.max())
        assert pmax <= 256.0 * (1 + 1e-3), f"P {pmax} would saturate the E4M3 range budget"
        _EMU_STATS["p_max"] = max(_EMU_STATS["p_max"], pmax)
        _EMU_STATS["tiles"] += 1
        p8 = pr.to(torch.float8_e4m3fn).float()
        l += p8.sum(1) if lsum else pr.sum(1)
        o += p8 @ vr[t0:t0 + 64]
    return m - off, l, o


def _emulate_partials(data, qkv, o_part, m_part, l_part, scale_log2, depth=4, ns=None):
    """CPU-interpreter stand-in for the CUDA kernels (same slicing and outputs), for local tests. Depth codes
    30-49 (verify, FP8 P@V) and attn_ver9 codes (300+) emulate the FP8 numerics tile by tile; decode slices are
    whole 4-warp-tile groups (128 tokens, 64 for attn_dec3's 16-token tiles); balanced codes slice per
    _bal_slots and mark a group's unused slots empty."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    G = HQ // HKV
    nsl = o_part.shape[2]
    ns = nsl if ns is None else ns
    q = qkv[:, :HQ * D].float().view(B, L, HKV, G, D)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    q = q.to(torch.float8_e4m3fn).float()
    kf = data["k_cache"].view(-1, HKV, D).float() * data["k_scale"]
    vf = data["v_cache"].view(-1, HKV, D).float()
    if L == 1:
        gran = 64 if depth >= 400 and _D3_CFG[depth][0] == 16 else 128 if (depth >= 400 or 10 <= depth < 20) else 64
    else:
        gran = 64
    npair = HKV // 2
    bal = depth >= 300 and _code_bal(depth)
    slots = _bal_slots(data["seq_lens"], npair, ns * B * npair) if bal else None
    m_part.fill_(float("-inf"))
    l_part.zero_()
    o_part.zero_()
    for b in range(B):
        seq = int(data["seq_lens"][b])
        for h in range(HKV):
            n = slots[b * npair + h // 2][1] if bal else ns
            chunk = -(-(-(-seq // n)) // gran) * gran
            qs = q[b, :, h].reshape(L * G, D)
            for s in range(n):
                st, en = s * chunk, min(s * chunk + chunk, seq)
                if en <= st:
                    continue
                tt = torch.arange(st, en)
                rows = data["page_table"][b].long()[tt // page] * page + tt % page
                if L == 8 and (30 <= depth < 50 or 300 <= depth < 400 or depth >= 500):
                    if depth >= 300:
                        res = _emulate_ver8(qs, kf[rows, h], vf[rows, h], scale_log2, 0,
                                            depth >= 500 or bool(_V9_CFG[depth][1] & _V9_LSUM))
                    else:
                        res = _emulate_ver8(qs, kf[rows, h], vf[rows, h], scale_log2, 2 if depth >= 40 else 0)
                    m_part[b, h, s], l_part[b, h, s], o_part[b, h, s] = res
                    continue
                sc = (qs @ kf[rows, h].T) * scale_log2
                mx = sc.max(-1).values
                pr = torch.exp2(sc - mx[:, None])
                m_part[b, h, s] = mx
                l_part[b, h, s] = pr.sum(-1)
                o_part[b, h, s] = pr @ vf[rows, h]


def _emulate_tail(data, qkv, o_part, m_part, l_part, scale_log2, out):
    """group_tail (CUDA) in torch: the block's new keys / values (RMSNorm, E4M3 with the scales, stored), the
    merge of the partials with them in FP32, RMSNorm x sigmoid(gate)."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    G = HQ // HKV
    x = qkv.float().view(B, L, -1)
    kx = x[:, :, HQ * D:(HQ + HKV) * D].reshape(B, L, HKV, D)
    vx = x[:, :, (HQ + HKV) * D:(HQ + 2 * HKV) * D].reshape(B, L, HKV, D)
    gate = x[:, :, (HQ + 2 * HKV) * D:].reshape(B, L, HKV, G, D)
    ks, vs = data["k_scale"].float(), data["v_scale"].float()
    k8 = (kx * torch.rsqrt(kx.pow(2).mean(-1, keepdim=True) + RMS_EPS) / ks).to(torch.float8_e4m3fn)
    v8 = (vx / vs).to(torch.float8_e4m3fn)
    loc = data["cache_loc"].long().view(B, L)
    kc = data["k_cache"].view(-1, HKV, D)
    vc = data["v_cache"].view(-1, HKV, D)
    for b in range(B):
        kc[loc[b]] = k8[b]
        vc[loc[b]] = v8[b]
    q = x[:, :, :HQ * D].reshape(B, L, HKV, G, D)
    q8 = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.float8_e4m3fn).float()
    scale = scale_log2 * float(ks)
    res = torch.empty(B, L, HKV, G, D)
    causal = torch.arange(L)[None, :] <= torch.arange(L)[:, None]   # [j, i]
    for b in range(B):
        for h in range(HKV):
            mp = m_part[b, h].view(-1, L, G)                 # [ns, L, G]
            lp = l_part[b, h].view(-1, L, G)
            op = o_part[b, h].view(-1, L, G, D)
            sn = torch.einsum("jgd,id->jgi", q8[b, :, h], k8[b, :, h].float()) * scale
            sn = torch.where(causal[:, None, :], sn, float("-inf"))
            M = torch.maximum(mp.max(0).values, sn.max(-1).values)
            u = torch.where(M == float("-inf"), 0.0, M)
            w = torch.exp2(mp - u[None])
            pw = torch.exp2(sn - u[..., None])
            lt = (w * lp).sum(0) + pw.sum(-1)
            ot = (w[..., None] * op).sum(0) + torch.einsum("jgi,id->jgd", pw, v8[b, :, h].float())
            res[b, :, h] = ot / lt[..., None] * vs
    a = res
    y = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + RMS_EPS) * torch.sigmoid(gate)
    out.copy_(y.reshape(B * L, HQ * D).to(torch.bfloat16))


CUDA_FULL = True  # route large-batch full layers to the CUDA kernel


# --------------------------------------------------------------------- v32 / v35: the T <= 8 path (python side)
B1_PATH = True               # route the shapes _b1_ok accepts to the one-launch CUDA path
B1_MAX_B = 8                 # decode batches 1 .. B1_MAX_B at q_len 1 (sliding and full); verify full at batch 1
B1_SLIDE_MAX_B = 64          # sliding layers (q_len 1 and 8) up to this batch (the scored batch 16 / 32 included)
B1_CNT_OFF = 40960          # this path's counters in the shared _counters buffer, [40960, 40960 + 2 pairs) (every
                             # launch leaves them 0; clear of v31b's fused-tail counters at 32768+ and stamps at 49152+)
B1_ERR_OFF = (1 << 16) - 2   # its sticky error word in the same buffer (v31b's error slot is 65535)
B1_TIMEOUT_NS = 20_000_000   # hang guard of the mergers' waits (a normal wait is a few us)
B1M_CLUSTER, B1M_UNROLL = 1, 2   # v35 attn_b1 modes: merge in the pair's cluster (DSMEM); merge loops unrolled
# Kernel kinds (attn_b1): threads; resident CTAs per SM (cuda_occupancy.h); ring stages (decode: per-warp tiles in
# flight; verify: ring depth, DEPTH - 1 tiles ahead).
_B1_NT = {0: 128, 1: 256, 10: 256}
_B1_PER_SM = {0: 2, 1: 1, 10: 2}
_B1_DEC_SMEM = {0: (4, 3), 1: (8, 3)}   # kind -> (warps, stages)
_B1_STAGES = {0: 3, 1: 3, 10: 4}
_B1_CLUSTERS = {}            # (L, kind, ns, page 1) -> co-resident clusters of ns CTAs (module query, cached)


def _b1_merge_cap(kind):
    """Shared memory one global merger may stage into: the q_len 1 kernels' per-warp rings, the q_len 8 kernel's ring
    and Vt (its queries stay)."""
    if kind in _B1_DEC_SMEM:
        nw, dw = _B1_DEC_SMEM[kind]
        idxn = 4 if 2 * dw <= 4 else (8 if 2 * dw <= 8 else 16)
        return nw * (dw * 32 * 256 + idxn * 32 * 4)
    return _B1_STAGES[kind] * 64 * 256 + 2 * 8192


def _b1_merge_need(kind, L, ns, nm):
    """Shared-memory bytes one global merger stages: its rows' fp16 partials over every slot, their m / l rows, the new
    keys and values, and the merge's per-group scratch (8 threads per group)."""
    rpm = 16 * L // nm
    nsp = (ns + 3) // 4 * 4
    return rpm * ns * 128 + 2 * rpm * nsp * 4 + 4 * L * 64 + (_B1_NT[kind] // 8) * 66 * 4


# v45: b1_ver20_kernel (bench_v52) on the q_len 8 b1 / slb1 routes of these classes ((batch, q_len, sliding) -> {"v20":
# "pipe" | "seq", "kw": planner overrides}); the C++ side selects it by the host-only mode bits below.
B1M_V20, B1M_V20PIPE = 256, 512
_V20_B1_PICKS = {(1, 8, False): {'v20': 'pipe', 'kw': {'nm': 32}}, (16, 8, True): {'v20': 'seq', 'kw': {}}, (32, 8, True): {'v20': 'seq', 'kw': {}}}


def _v20_apply(cfg, max_pages, p):
    if p is None or cfg["q_len"] != 8 or not (p.get("B1") or p.get("SLB1")) or p.get("KIND") not in (10, 30):
        return p
    pk = _V20_B1_PICKS.get((cfg["batch"], cfg["q_len"], bool(cfg["window"])))
    if pk is None or (pk["v20"] == "seq" and cfg["page_size"] != 1):
        return p
    q = p
    kw = dict(pk.get("kw") or {})
    if kw:
        if p.get("SLB1"):
            q = _slb1_plan(cfg, max_pages, p["KIND"], chunk=kw.get("chunk", p["CHUNK"]), nm=kw.get("nm", p["NM"]),
                           npre=p["NPRE"], unroll=bool(p["MODE"] & B1M_UNROLL))
        else:
            q = _b1_plan(cfg, max_pages, kind=p["KIND"], npre=p["NPRE"], unroll=bool(p["MODE"] & B1M_UNROLL), **kw)
        if q is None or q["MODE"] & B1M_CLUSTER:
            q = p
    return dict(q, MODE=q["MODE"] | B1M_V20 | (B1M_V20PIPE if pk["v20"] == "pipe" else 0))


# v46: bench_v53's two-phase new-token merge (SLM_X_PNEW, mode bit 256 of attn_sl) on these classes'
# sliding attn_sl routes ((batch, q_len, sliding); check edd6ef20dae24b1e: v1s -0.54 us)
SLM_X_PNEW = 256
_SL_PNEW_CLASSES = {(1, 8, True)}


def _pnew_apply(cfg, p):
    if (p is not None and p.get("SL") and cfg["q_len"] == 8
            and (cfg["batch"], cfg["q_len"], bool(cfg["window"])) in _SL_PNEW_CLASSES):
        return dict(p, MODE=p["MODE"] | SLM_X_PNEW)
    return p


# v47: bench_v57's sliding post-wait picks per scored class ((batch, q_len, sliding) -> 'rt' | 'pre' | 'both'). Host-only
# mode bits (f57_src.py): SLM_X_RT (attn_sl / attn_b1) = the RoPE cos / sin before the PDL wait; SLM_X_PRE (attn_sl kinds
# 40 / 42) = the CTA's warp partials combined in the CTA, one push per row (one merge level fewer).
SLM_X_RT, SLM_X_PRE = 16384, 32768
_SL_X_PICKS = {(1, 1, True): 'both', (16, 1, True): 'both', (1, 8, True): 'rt', (16, 8, True): 'rt', (32, 8, True): 'rt'}


def _x_apply(cfg, p):
    pk = _SL_X_PICKS.get((cfg["batch"], cfg["q_len"], bool(cfg["window"])))
    if p is None or pk is None:
        return p
    rt, pre = pk in ("rt", "both"), pk in ("pre", "both")
    bits = 0
    if p.get("SL"):
        bits = (SLM_X_RT if rt and p["KIND"] in (40, 42, 50) else 0) | (SLM_X_PRE if pre and p["KIND"] in (40, 42) else 0)
    elif p.get("B1") and not p.get("V34") and not (p["MODE"] & B1M_CLUSTER):
        if rt and (cfg["q_len"] == 1 or p["MODE"] & B1M_V20):
            bits = SLM_X_RT
    return dict(p, MODE=p["MODE"] | bits) if bits else p


# v48: bench_v58's batch-1 full decode pick (check 25bb88529b234c17: k0_640_np2 -2.21 us behind qkv in L2): attn_b1's
# b1_dec<4, 3> (kind 0, 2 CTAs / SM) at chunk 640, npre 2, instead of attn_slb1's b1_dec<4, 5>; applied only where the
# slb1 route was taken (page 1, at most 132 slices), with the lab's plan formula.
_B1F_PICKS = {(1, 1, False): {'kind': 0, 'chunk': 640, 'nm': 16, 'npre': 1, 'v20': None, 'route': 'attn_b1'}}   # v49: npre 1 (bench_v58 alone)


def _b1f_apply(cfg, max_pages, p):  # noqa: ARG001
    pk = _B1F_PICKS.get((cfg["batch"], cfg["q_len"], bool(cfg["window"])))
    if (p is None or pk is None or not p.get("SLB1") or cfg["q_len"] != 1 or pk.get("v20")
            or pk.get("route") != "attn_b1" or pk["kind"] not in (0, 1)):
        return p
    L, kind, chunk = cfg["q_len"], pk["kind"], pk["chunk"]
    capl = p["CAPL"]
    ns = triton.cdiv(max(1, capl), chunk)
    nm = max(1, min(pk["nm"], 16 * L, 1 << (ns.bit_length() - 1)))
    while _b1_merge_need(kind, L, ns, nm) > _b1_merge_cap(kind):
        if nm * 2 > min(16 * L, ns):
            return p
        nm *= 2
    if cfg["batch"] * cfg["num_kv_heads"] // 2 * nm >= SMS * _B1_PER_SM[kind]:
        return p
    return dict(B1=True, NS=ns, CHUNK=chunk, CAPL=capl, NM=nm, KIND=kind, NPRE=max(0, min(pk["npre"], _B1_STAGES[kind])),
                MODE=B1M_UNROLL)


def _b1_ok(cfg):
    B, L, W = cfg["batch"], cfg["q_len"], cfg["window"]
    shape = ((L == 1 and 1 <= B <= B1_MAX_B) or (L == 8 and B == 1)
             or (W and L in (1, 8) and 1 <= B <= B1_SLIDE_MAX_B))
    return (B1_PATH and shape and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
            and cfg["num_kv_heads"] % 2 == 0 and (not W or W >= L) and not (_INTERP and not _FORCE_MODULE))


def _b1_cluster_ok(L, kind, ns, page):
    """v35: whether clusters of ns CTAs of this kernel can launch on the device (cached module query)."""
    key = (L, kind, ns, page == 1)
    if key not in _B1_CLUSTERS:
        try:
            _B1_CLUSTERS[key] = int(_attn_module().attn_b1_clusters(L, kind, ns, page))
        except Exception:   # an older driver / runtime: no cluster launch, the global merge instead
            _B1_CLUSTERS[key] = 0
    return _B1_CLUSTERS[key] > 0


def _b1_plan(cfg, max_pages, kind=None, chunk=None, nm=None, cmul=1, ctas=None, cl=0, npre=None, unroll=False):
    """The one-launch plan from shapes only: grid (ns slices, HKV / 2 pairs, B requests). Slices are sized from capl,
    the longest cached length the page table holds, so a CTA fetches its page-table entries before seq_lens lands (the
    kernel checks the prediction and re-slices when it is wrong: page 64, uneven lengths).
    q_len 1: kind 0 = 4 warps x 3-stage rings (2 CTAs / SM). Sliding: up to 16 slices of 128 tokens per pair (one
    32-token tile per warp), fewer when there are many pairs (about 264 CTAs, one wave); the last arriver merges
    (nm 1). Full (batch <= 8): about 264 CTAs over the batch, 16 mergers (one row each).
    q_len 8: kind 10 = the v29 wgmma tile (2 CTAs / SM). Sliding: 64-token slices at batch 1 (32 per pair), longer
    with more pairs; full (batch 1): about 264 CTAs, 128 mergers.
    nm is a power of 2 <= ns, raised until one merger's staging fits its shared memory, and kept so that at most
    pairs x nm CTAs ever wait, fewer than the resident CTA slots (deadlock freedom). None if no nm satisfies both.
    v33: cmul multiplies the default slice length (fewer, longer slices); ctas sets the CTA target that sizes the
    default slices (sliding verify: slices per pair = ctas / pairs, at most 32).
    v35: cl (a power of 2 <= 16) = the cluster merge: a pair's slices (whole 128-token granules at q_len 1, 64 at
    q_len 8; the fewest powers of 2 up to cl that cover the span) form one thread-block cluster that merges through
    distributed shared memory: no partials in global memory, no counters, no waiting CTAs (None if the device cannot
    launch such clusters). npre = K/V tiles each warp (q_len 1) / the CTA (q_len 8) issues before the PDL wait, the
    rest after the query loads (default: all of the ring, as v34). unroll: the merge's loops unrolled (else rolled)."""
    B, L, W, page, hkv = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"], cfg["num_kv_heads"]
    npairs = B * hkv // 2
    capl = max_pages * page - L
    span = max(1, min(W - 1, capl) if W else capl)
    kind = (0 if L == 1 else 10) if kind is None else kind
    top = _B1_STAGES[kind] if L == 1 else _B1_STAGES[kind] - 1
    npre = top if npre is None else max(0, min(npre, top))
    mode = B1M_UNROLL if unroll else 0
    if cl:
        assert cl in (1, 2, 4, 8, 16), cl
        gran = 128 if L == 1 else 64
        ns = 1
        while ns < cl and ns * gran < span:
            ns *= 2
        chunk = triton.cdiv(triton.cdiv(span, ns), gran) * gran
        if not _b1_cluster_ok(L, kind, ns, page):
            return None
        return dict(B1=True, NS=ns, CHUNK=chunk, CAPL=capl, NM=1, KIND=kind, NPRE=npre, MODE=mode | B1M_CLUSTER)
    if L == 1:
        slots = SMS * _B1_PER_SM[kind]
        if chunk is None:
            if W:
                spp = max(1, min(16, (ctas or slots) // npairs))
                chunk = triton.cdiv(triton.cdiv(span, spp), 128) * 128 * cmul
            else:
                chunk = triton.cdiv(triton.cdiv(span, max(1, (ctas or slots) // npairs)), 32) * 32 * cmul
        nm = (1 if W else 16) if nm is None else nm
    else:
        slots = SMS * _B1_PER_SM[kind]
        if chunk is None:
            spp = max(1, min(32, (ctas or slots) // npairs)) if W else max(1, (ctas or slots) // npairs)
            chunk = triton.cdiv(triton.cdiv(span, spp), 64) * 64 * cmul
        nm = (32 if W else 128) if nm is None else nm
    ns = triton.cdiv(span, chunk)
    R = 16 * L
    nm = max(1, min(nm, R, 1 << (ns.bit_length() - 1)))   # a power of 2, at most ns
    while _b1_merge_need(kind, L, ns, nm) > _b1_merge_cap(kind):
        if nm * 2 > min(R, ns):
            return None
        nm *= 2
    while nm > 1 and npairs * nm >= slots:
        if _b1_merge_need(kind, L, ns, nm // 2) > _b1_merge_cap(kind):
            return None
        nm //= 2
    return dict(B1=True, NS=ns, CHUNK=chunk, CAPL=capl, NM=nm, KIND=kind, NPRE=npre, MODE=mode)


def _b1_pick(cfg):
    """v35b: per-class picks from bench_v35 (check 7666a04e698b4c1a; lab us, cold L2, median of 25 interleaved
    rounds), a v35 variant only where it beat v30 / v34b_mix's route by >= 0.3 us. Returns _b1_plan overrides, "v34"
    (v34b_mix's own T <= 8 kernels and plan: _b1_route_34) or None (v30). 'fb': what to try when the first plan is None
    (a cluster size the device cannot launch): v34b_mix's route for that shape. Classes are (q_len, layer kind,
    batch); context enters through the slice sizing in _b1_plan; unmeasured batches take their measured neighbours'
    rule."""
    B, L, W = cfg["batch"], cfg["q_len"], cfg["window"]
    if L == 1 and W:   # decode, sliding window
        if B == 1:
            return None   # v30 7.68; v35's best (cluster 16, no K/V before the wait) 7.42 is inside the margin
        if B <= 3:
            return dict(cl=16, npre=0, fb="v34")   # B2: cluster 16 x 128 tokens, every K/V tile after the queries:
                                                   # 8.10 vs v30 8.80
        if B <= 8:   # cluster 16, every tile before the wait: B4 7.74 / B8 9.09 vs v34 9.22 / 9.76
            return dict(cl=16, fb="v34")
        if B <= 16:   # cluster 8, one tile before the wait, unrolled merge: B16 10.24 vs v34 11.58
            return dict(cl=8, npre=1, unroll=True, fb="v34")
        # global merge (8 x 256 tokens at batch 32, 4 mergers), one tile before the wait: B32 13.70 vs v34 14.75 (the
        # cluster merge ran in two waves there: 20.58)
        return dict(nm=4, npre=1)
    if L == 1:   # decode, full (batch <= 8: _b1_ok)
        if B == 1:
            return dict(cmul=2, npre=1, unroll=True)   # 125 x 640 tokens, 16 mergers: 14.69 vs v34 15.97
        if B == 2:
            return dict(npre=1, unroll=True)           # 128 x 672 tokens, 16 mergers: 19.87 vs v34 21.86
        return "v34"   # B4 / B8: v34 30.56 / 50.40 vs v35's best 31.52 / 52.35 (B3: between, inside the margin)
    if W:   # verify, sliding window: the global merge over about 128 CTAs (the cluster merge lost: 12.74 at batch 1)
        if B == 1:
            return dict(ctas=128, npre=1, unroll=True)   # 32 x 64 tokens, 32 mergers: 10.37 vs v34 11.36
        # B16: 8 x 256 tokens, 8 mergers: 15.94 vs v34 16.70; B32: 4 x 512, 4 mergers: 20.38 vs v30 21.76
        return dict(ctas=128, npre=1) if B <= 32 else None
    # verify, full (batch 1: _b1_ok): 125 x 640 tokens, 64 mergers, no K/V before the wait: 21.92 vs v34 23.26
    return dict(cmul=2, nm=64, npre=0, unroll=True) if B == 1 else None


def _b1_route(cfg, max_pages):
    """The T <= 8 plan of this shape (the pick, then its fallbacks), or None: the other routes."""
    kw = _b1_pick(cfg) if _b1_ok(cfg) else None
    while kw is not None:
        if kw == "v34":
            return _b1_route_34(cfg, max_pages)
        kw = dict(kw)
        fb = kw.pop("fb", None)
        p = _b1_plan(cfg, max_pages, **kw)
        if p is not None:
            return p
        kw = fb
    return None


def _b1_route_34(cfg, max_pages):
    """v35b: v34b_mix's own T <= 8 route (its kernels through attn_b1_34, its plan), or None: v30's."""
    kw = _b1_pick_34(cfg) if _b1_ok_34(cfg) else None
    p = _b1_plan_34(cfg, max_pages, **kw) if kw is not None else None
    return dict(p, V34=True) if p is not None else None


def _run_b1(data, p):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    R = 16 * L
    npairs = B * HKV // 2
    ns = p["NS"]
    nsp = (ns + 3) // 4 * 4
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    mode = p["MODE"]
    if mode & B1M_CLUSTER:   # the partials stay in shared memory
        o_part = torch.empty((1,), dtype=torch.float16, device=dev)
        m_part = l_part = torch.empty((1,), dtype=torch.float32, device=dev)
    else:
        o_part = torch.empty((npairs, R, ns, D), dtype=torch.float16, device=dev)
        m_part = torch.empty((npairs, R, nsp), dtype=torch.float32, device=dev)
        l_part = torch.empty((npairs, R, nsp), dtype=torch.float32, device=dev)
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    cnt = _counters(1 << 16, dev)
    freq = _inv_freq(cfg["rope_theta"], D, dev) if cfg["rope_theta"] else m_part.new_empty((0,))
    stamps = p.get("STAMPS")
    if stamps is None:
        stamps = torch.empty((0,), dtype=torch.int64, device=dev)
    _attn_module().attn_b1(qkv, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                           data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], data["cache_loc"],
                           freq, o_part, m_part, l_part, cnt, out, stamps, L, HKV, page, ns, p["CHUNK"], p["CAPL"],
                           p["NM"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, cfg["window"], p["KIND"],
                           p.get("FLAGS", 0), B1_CNT_OFF, B1_ERR_OFF, B1_TIMEOUT_NS, p["NPRE"], mode)
    return out.view(B, L, HQ * D)


# --------------------------------------------------------------------- v35b: v34b_mix's T <= 8 path (python side, renamed _*_34)
# Kernel kinds (attn_b1): threads; resident CTAs per SM (cuda_occupancy.h, 178-180 / 121 registers).
_B1_NT_34 = {0: 128, 1: 256, 2: 128, 3: 256, 4: 128, 10: 256, 11: 256, 12: 256}
_B1_PER_SM_34 = {0: 2, 1: 1, 2: 2, 3: 1, 4: 1, 10: 2, 11: 2, 12: 2}
_B1_DEC_SMEM_34 = {0: (4, 3), 1: (8, 3), 2: (4, 2), 3: (8, 2), 4: (4, 4)}   # kind -> (warps, stages)


def _b1_merge_cap_34(kind):
    """Shared memory one merger may stage into: the q_len 1 kernels' per-warp rings, the q_len 8 kernel's ring and
    Vt (its queries stay)."""
    if kind in _B1_DEC_SMEM_34:
        nw, dw = _B1_DEC_SMEM_34[kind]
        idxn = 4 if 2 * dw <= 4 else (8 if 2 * dw <= 8 else 16)
        return nw * (dw * 32 * 256 + idxn * 32 * 4)
    depth = {10: 4, 11: 3, 12: 5}[kind]
    return depth * 64 * 256 + 2 * 8192


def _b1_merge_need_34(kind, L, ns, nm):
    """Shared-memory bytes one merger stages: its rows' partials over every slot, their m / l rows, the new keys and
    values, and the per-group scratch."""
    rpm = 16 * L // nm
    nsp = (ns + 3) // 4 * 4
    return rpm * (ns * 256 + 8 * nsp) + 4 * L * 64 + (_B1_NT_34[kind] // 16) * 66 * 4


def _b1_ok_34(cfg):
    B, L, W = cfg["batch"], cfg["q_len"], cfg["window"]
    shape = ((L == 1 and 1 <= B <= B1_MAX_B) or (L == 8 and B == 1)
             or (W and L in (1, 8) and 1 <= B <= B1_SLIDE_MAX_B))
    return (B1_PATH and shape and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
            and cfg["num_kv_heads"] % 2 == 0 and (not W or W >= L) and not (_INTERP and not _FORCE_MODULE))


def _b1_plan_34(cfg, max_pages, kind=None, chunk=None, nm=None, cmul=1, ctas=None):
    """The one-launch plan from shapes only: grid (ns slices, HKV / 2 pairs, B requests). Slices are sized from capl,
    the longest cached length the page table holds, so a CTA fetches its page-table entries before seq_lens lands (the
    kernel checks the prediction and re-slices when it is wrong: page 64, uneven lengths).
    q_len 1: kind 0 = 4 warps x 3-stage rings (2 CTAs / SM). Sliding: up to 16 slices of 128 tokens per pair (one
    32-token tile per warp), fewer when there are many pairs (about 264 CTAs, one wave); the last arriver merges
    (nm 1). Full (batch <= 8): about 264 CTAs over the batch, 16 mergers (one row each).
    q_len 8: kind 10 = the v29 wgmma tile (2 CTAs / SM). Sliding: 64-token slices at batch 1 (32 per pair), longer
    with more pairs; full (batch 1): about 264 CTAs, 128 mergers.
    nm is a power of 2 <= ns, raised until one merger's staging fits its shared memory, and kept so that at most
    pairs x nm CTAs ever wait, fewer than the resident CTA slots (deadlock freedom). None if no nm satisfies both.
    v33: cmul multiplies the default slice length (fewer, longer slices); ctas sets the CTA target that sizes the
    default slices (sliding verify: slices per pair = ctas / pairs, at most 32)."""
    B, L, W, page, hkv = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"], cfg["num_kv_heads"]
    npairs = B * hkv // 2
    capl = max_pages * page - L
    span = max(1, min(W - 1, capl) if W else capl)
    if L == 1:
        kind = 0 if kind is None else kind
        slots = SMS * _B1_PER_SM_34[kind]
        if chunk is None:
            if W:
                spp = max(1, min(16, (ctas or slots) // npairs))
                chunk = triton.cdiv(triton.cdiv(span, spp), 128) * 128 * cmul
            else:
                chunk = triton.cdiv(triton.cdiv(span, max(1, (ctas or slots) // npairs)), 32) * 32 * cmul
        nm = (1 if W else 16) if nm is None else nm
    else:
        kind = 10 if kind is None else kind
        slots = SMS * _B1_PER_SM_34[kind]
        if chunk is None:
            spp = max(1, min(32, (ctas or slots) // npairs)) if W else max(1, (ctas or slots) // npairs)
            chunk = triton.cdiv(triton.cdiv(span, spp), 64) * 64 * cmul
        nm = (32 if W else 128) if nm is None else nm
    ns = triton.cdiv(span, chunk)
    R = 16 * L
    nm = max(1, min(nm, R, 1 << (ns.bit_length() - 1)))   # a power of 2, at most ns
    while _b1_merge_need_34(kind, L, ns, nm) > _b1_merge_cap_34(kind):
        if nm * 2 > min(R, ns):
            return None
        nm *= 2
    while nm > 1 and npairs * nm >= slots:
        if _b1_merge_need_34(kind, L, ns, nm // 2) > _b1_merge_cap_34(kind):
            return None
        nm //= 2
    return dict(B1=True, NS=ns, CHUNK=chunk, CAPL=capl, NM=nm, KIND=kind)


def _b1_pick_34(cfg):
    """v33: plan overrides per shape class from bench_v32 (check 570fc2c7e5694cec; lab us, cold L2, median of 25
    interleaved rounds; a class takes the new path only where it won by >= ~0.3 us), or None: v30's path.
    Classes are (q_len, layer kind, batch); context enters through the slice sizing in _b1_plan_34."""
    B, L, W = cfg["batch"], cfg["q_len"], cfg["window"]
    if L == 1 and W:   # decode, sliding window
        # v30 (Triton) won at batch 1 / 2: 7.71 / 8.61 vs 8.35 / 9.22 (the best new variant, 4 mergers). From batch 4
        # 4 mergers won: 8.99 / 9.73 / 11.52 / 14.82 at batch 4 / 8 / 16 / 32 vs v30 9.76 / 11.39 / 12.83 / 16.48
        # (at batch 32, half as many slices tied it at 14.82).
        return None if B <= 2 else dict(nm=4)
    if L == 1:   # decode, full (batch <= 8: _b1_ok_34)
        if B == 1:
            return dict(cmul=2)   # 125 x 640-token slices (~1 CTA / SM): 16.03 vs v30 17.47 (264 CTAs: 18.05)
        if B <= 5:
            return {}             # ~264 CTAs: 22.21 / 30.43 at batch 2 / 4 vs v30 25.02 / 37.57
        return dict(kind=1)       # 8-warp CTAs, ~132: 50.18 at batch 8 vs 51.46 (4 warps) and v30 55.30
    if W:   # verify, sliding window
        # about 128 CTAs: 32 x 64-token slices at batch 1 (11.42 vs v30 13.34), 8 x 256 per request at batch 16 (16.35
        # vs 18.56); v30 won at batch 32 (22.18 vs 22.75)
        return dict(ctas=128) if B <= 16 else None
    # verify, full (batch 1: _b1_ok_34): 125 x 640-token slices, 64 mergers: 22.85 vs v30 29.50 (250 x 320: 23.42)
    return dict(cmul=2, nm=64) if B == 1 else None


def _run_b1_34(data, p):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    R = 16 * L
    npairs = B * HKV // 2
    ns = p["NS"]
    nsp = (ns + 3) // 4 * 4
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    o_part = torch.empty((npairs, R, ns, D), dtype=torch.float32, device=dev)
    m_part = torch.empty((npairs, R, nsp), dtype=torch.float32, device=dev)
    l_part = torch.empty((npairs, R, nsp), dtype=torch.float32, device=dev)
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    cnt = _counters(1 << 16, dev)
    freq = _inv_freq(cfg["rope_theta"], D, dev) if cfg["rope_theta"] else o_part.new_empty((0,))
    stamps = p.get("STAMPS")
    if stamps is None:
        stamps = torch.empty((0,), dtype=torch.int64, device=dev)
    _attn_module().attn_b1_34(qkv, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                           data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], data["cache_loc"],
                           freq, o_part, m_part, l_part, cnt, out, stamps, L, HKV, page, ns, p["CHUNK"], p["CAPL"],
                           p["NM"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, cfg["window"], p["KIND"],
                           p.get("FLAGS", 0), B1_CNT_OFF, B1_ERR_OFF, B1_TIMEOUT_NS)
    return out.view(B, L, HQ * D)



# --------------------------------------------------------------------- v38 (tools/build_attn_sl.py)
_SL_CUDA = r"""namespace okca {

// ================================================================================================================
// v38: the sliding-window path designed for the layer (sl_dec_kernel q_len 1, sl_ver_kernel q_len 8). In the layer
// the qkv projection runs right in front of attention (PDL), and nothing but qkv depends on it. So everything else
// happens before griddepcontrol.wait, while the projection still runs:
//   seq_lens and the slice's page-table entries (predicted from shapes, re-fetched on a miss), then EVERY K / V row of
//   the CTA's slice into shared memory (cp.async, one commit group per tile: nothing streams after the wait), the RoPE
//   frequencies; and with mode bit SLM_WARM a rehearsal of the whole post-wait path. The rehearsal is the same code
//   (a two-pass loop: pass 0 rehearses, pass 1 is the real one) executed on a dummy query source with every global store
//   predicated off: the post-wait instructions are fetched (cold from DRAM after the judge's flush: ~5 us per 1K
//   instructions, lab57) while the projection still runs, and the real pass finds them in the SM's caches.
// After the wait only a short chain remains: the q / gate / new-k, v loads (L2-resident: the projection just wrote
// them), QK-norm, RoPE, E4M3, QK^T / softmax / P V over shared memory, each warp's (decode) or warpgroup's (verify)
// partial pushed by DSMEM stores into the inbox of the CTA that merges its rows (CTA rank c merges rows c R / ns ..),
// one cluster barrier, the merge from the CTA's own shared memory (every slot, then the block's new tokens), RMSNorm x
// sigmoid(gate), the bf16 store, and slice 0's store of the new tokens' cache rows. Nothing touches a peer's shared
// memory after the barrier, so the real pass needs no final barrier (the rehearsal has one: its inboxes are reused).
// Grids: decode (ns, hkv / 2, B), CTA = (slice, KV-head pair, request) with b1_dec's 128-byte K / V rows (both heads);
// verify (ns, hkv, B), CTA = (slice, KV head, request), one or two warpgroups running b1_ver's (v29's) wgmma tile on
// 64-token tiles of the head, two tiles per 128-byte-row stage (halves). Cluster (ns, 1, 1), ns a power of 2 <= 16.
// No global partials, no counters, no atomics. Every new-token key / value is built in registers by every CTA (it
// needs them for its merge rows) and stored to the cache by slice 0 only; no CTA reads those cache rows.
// PDL: the only reads of the previous kernel's output (qkv) come after griddepcontrol.wait, coherent (no .nc).
// v40 (iteration 2; the layer measured the CTAs entering only at the projection's end, ~9-10 us after its start):
//   SLM_MBAR: each partial piece to a peer is an st.async completing on the merging CTA's inbox mbarrier (initialized
//     at entry, expecting the peers' (ns - 1) x slots x rows x 136 bytes; one relaxed cluster arrive at entry and its
//     wait before the first push guarantee every peer's barrier exists); the own pieces are plain stores + one
//     __syncthreads. No cluster barrier between the partials and the merge (v38's compiled to MEMBAR.ALL.GPU +
//     UCGABAR), and the merge's stream combine first adds a warp's 4 groups by shuffles (sl_merge's shf).
//   SLM_ONLYWARM: the rehearsal alone (no wait, no qkv read, no store): the layer's warm-only launch on the side stream
//     at its start, so the post-wait code is in L2 when the real CTAs run it.
//   sl_l2pf_kernel: the window's K / V lines into L2 at the layer's start (and the shared-memory carveout anchor).
// ================================================================================================================

constexpr int SL_NSTAMP = 16;
constexpr int SLM_WARM = 1;        // rehearse the post-wait path before griddepcontrol.wait (same code, stores off)
constexpr int SLM_TRIG_WAIT = 4;   // lab: griddepcontrol.launch_dependents after the wait (default: at entry)
constexpr int SLM_ONLYWARM = 32;   // v40: the rehearsal only (with SLM_WARM), then exit: the code-warm launch at the
                                   // layer's start (no qkv read, no global store)
constexpr int SLM_MBAR = 64;       // v40: partials pushed by st.async onto the merging CTA's mbarrier (complete-tx
                                   // bytes) instead of plain DSMEM stores + a cluster barrier (no MEMBAR.GPU, no
                                   // cluster-wide wait: each merging CTA waits for exactly its own rows' bytes)
#ifdef OKCSL_LAB
constexpr int SLM_PROBE = 16;      // lab builds: wait for every pre-wait copy before the wait, stamp 10 = the landing
                                   // time (stamp 3 = the issue time), so the two are measured separately
#endif

#ifdef OKCSL_LAB
#define SL_STAMP(k) do { if (stm != nullptr && threadIdx.x == 0) stm[k] = clock64(); } while (0)
#else
#define SL_STAMP(k) do { } while (0)
#endif

struct SlArgs {
  const uint16_t* qkv;   // [T][18 hkv 64] bf16: q (8 hkv) | k | v | gate (8 hkv); read only after the PDL wait
  long long sq;          // qkv row stride (elements)
  const uint16_t* wsrc;  // the rehearsal's query source: one qkv row of readable memory (not the previous kernel's)
  const int* seq_lens;   // [B]
  const int* pt;         // [B][max_pages]
  long long spt;
  int page;
  uint8_t* kc;           // [rows][hkv][64] E4M3
  uint8_t* vc;
  int hkv;
  const float* ksp;
  const float* vsp;
  const long long* loc;  // cache_loc [T]
  const float* freq;     // RoPE inverse frequencies [32], or null
  float scale_log2;      // sm_scale * qk_scale_factor * log2(e)
  int ns;                // slices per pair (decode) / head (verify) = the cluster size
  int chunk;             // tokens per slice, from shapes (a multiple of the tile)
  int capl;              // longest cached length the page table holds: max_pages * page - L
  int window;            // sliding window (0: full attention)
  int tpw;               // resident tiles: decode per warp (32 tokens each); verify stages per CTA (2 x 64 tokens)
  int mode;              // SLM_* bits
  uint16_t* out;         // [T][8 hkv 64] bf16
  long long* stamps;     // lab: [grid][SL_NSTAMP] or null
  int* err;              // v40: sticky error word (an mbarrier wait timed out: 4)
  long long timeout_ns;  // v40: the mbarrier wait's hang guard
};

// cp.async.wait_group with a dynamic bound: at most n groups pending (n >= 7: at most 7, which waits for more)
__device__ __forceinline__ void sl_cp_wait(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}
__device__ __forceinline__ void sl_pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void sl_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// The RoPE frequencies of thread tid's 8-dim pieces (dims (tid & 7) * 8 ..; not the previous kernel's output)
__device__ __forceinline__ float4 sl_freq4(const float* freq, int tid) {
  return freq != nullptr ? *reinterpret_cast<const float4*>(freq + (tid & 7) * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
}

// ---- work item: (request b, first KV head h0 of the CTA, slice s), cached keys [start, end) of [lo, seq)
struct SlItem {
  int b, h0, s;
  int seq, lo, start, end;
  int hit;
};
__device__ __forceinline__ SlItem sl_predict(const SlArgs& a, int b, int h0, int s) {
  SlItem it;
  it.b = b;
  it.h0 = h0;
  it.s = s;
  it.seq = a.capl;
  it.lo = a.window > 0 ? max(a.capl - a.window + 1, 0) : 0;
  it.start = it.lo + s * a.chunk;
  it.end = max(min(it.start + a.chunk, a.capl), it.start);
  it.hit = 1;
  return it;
}
// b1_item_resolve's rule (the re-sliced chunk never exceeds a.chunk: seq - lo <= the span the layout was sized for).
template <int G>
__device__ __forceinline__ void sl_resolve(const SlArgs& a, SlItem& it, int seq) {
  seq = min(seq, a.capl);
  const int lo = a.window > 0 ? max(seq - a.window + 1, 0) : 0;
  if (lo == it.lo) {
    it.end = max(min(it.end, seq), it.start);
    it.hit = 1;
  } else {
    int ch = (seq - lo + a.ns - 1) / a.ns;
    ch = max((ch + G - 1) / G * G, a.chunk);
    it.lo = lo;
    it.start = lo + it.s * ch;
    it.end = max(min(it.start + ch, seq), it.start);
    it.hit = 0;
  }
  it.seq = seq;
}

// The generic address of p (this CTA's shared memory) in the cluster's CTA rank (distributed shared memory: plain
// generic stores write the peer's bytes).
__device__ __forceinline__ uint8_t* sl_peer(uint8_t* p, int rank) {
  uint64_t d;
  asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(d) : "l"(reinterpret_cast<uint64_t>(p)), "r"(rank));
  return reinterpret_cast<uint8_t*>(d);
}
__device__ __forceinline__ float sl_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// x * sigmoid(g) for the output gate (ex2 / rcp approximations, as __expf / __fdividef)
__device__ __forceinline__ float sl_gated(float x, float g) { return x * sl_rcp(1.f + ex2(-1.4426950408889634f * g)); }
// Two floats -> bf16x2 (round to nearest even; lo in the lower half)
__device__ __forceinline__ uint32_t sl_bf16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// ---- v40: the mbarrier push merge (the pattern of pc2's rd_kernel reduce-scatter, proven in the layer)
__device__ __forceinline__ void sl_mbar_init(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(a) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void sl_mbar_rearm(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool sl_mbar_try(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
// Wait for the phase of this parity (the peers' pushed bytes have landed); bounded: sets the error word and returns.
__device__ __noinline__ void sl_mbar_wait_slow(uint32_t a, uint32_t parity, int* err, long long timeout_ns) {
  const unsigned long long t0 = b1_gtime();
  for (int it = 1;; ++it) {
    if (sl_mbar_try(a, parity)) return;
    if ((it & 31) == 0 && static_cast<long long>(b1_gtime() - t0) > timeout_ns) {
      atomicCAS(err, 0, 4);
      return;
    }
  }
}
__device__ __forceinline__ void sl_mbar_wait(uint32_t a, uint32_t parity, int* err, long long timeout_ns) {
  if (!sl_mbar_try(a, parity)) sl_mbar_wait_slow(a, parity, err, timeout_ns);
}
// One piece of a partial into the inbox at offset off of CTA rank `owner`: the own CTA by a plain store; a peer by a
// plain DSMEM store (v38: ordered by the cluster barrier) or st.async completing on the peer's mbarrier (SLM_MBAR).
__device__ __forceinline__ void sl_put16(uint8_t* smem, int self, int owner, int off, uint4 v, uint32_t bar, bool mb) {
  if (!mb || owner == self) {
    *reinterpret_cast<uint4*>(sl_peer(smem, owner) + off) = v;
  } else {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 ::"r"(b1_mapa(su32(smem) + off, owner)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w),
                 "r"(b1_mapa(bar, owner)) : "memory");
  }
}
__device__ __forceinline__ void sl_put8(uint8_t* smem, int self, int owner, int off, uint2 v, uint32_t bar, bool mb) {
  if (!mb || owner == self) {
    *reinterpret_cast<uint2*>(sl_peer(smem, owner) + off) = v;
  } else {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                 ::"r"(b1_mapa(su32(smem) + off, owner)), "r"(v.x), "r"(v.y), "r"(b1_mapa(bar, owner)) : "memory");
  }
}
__device__ __forceinline__ void sl_put4(uint8_t* smem, int self, int owner, int off, float v, uint32_t bar, bool mb) {
  if (!mb || owner == self) {
    *reinterpret_cast<float*>(sl_peer(smem, owner) + off) = v;
  } else {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                 ::"r"(b1_mapa(su32(smem) + off, owner)), "r"(__float_as_uint(v)), "r"(b1_mapa(bar, owner)) : "memory");
  }
}

// Four E4M3 bytes -> two f16x2 (bytes 0, 1 -> lo; 2, 3 -> hi): the register halves feed the conversions directly.
__device__ __forceinline__ void sl_e4m3x4_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}

// ---- 8-dim pieces: bf16 -> fp32, RMSNorm over a 64-dim row held by 8 consecutive lanes, E4M3 (satfinite)
__device__ __forceinline__ void sl_bf8(const uint4 w, float (&x)[8]) {
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = bf16f(u[i] & 0xffffu);
    x[2 * i + 1] = bf16f(u[i] >> 16);
  }
}
__device__ __forceinline__ float sl_rms_inv8(const float (&x)[8]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  return rsqrtf(ss * (1.f / 64.f) + 1e-5f);
}
__device__ __forceinline__ uint2 sl_e4m3x8(const float (&x)[8]) {
  const uint32_t lo = static_cast<uint32_t>(f2_e4m3x2(x[0], x[1])) | (static_cast<uint32_t>(f2_e4m3x2(x[2], x[3])) << 16);
  const uint32_t hi = static_cast<uint32_t>(f2_e4m3x2(x[4], x[5])) | (static_cast<uint32_t>(f2_e4m3x2(x[6], x[7])) << 16);
  return make_uint2(lo, hi);
}

// ---- rows of a merge block: L == 1 the pair's 16 rows r = hh * 8 + g (head h0 + hh); L == 8 the head's 64 rows
// r = j * 8 + g (block token j, head h0). Staged queries: L == 1 [16][64] linear; L == 8 [64][128] SW128, bytes 0..63.
template <int L>
__device__ __forceinline__ void sl_row(const SlItem& it, int r, int& hh, int& j, int& qhead) {
  if (L == 1) {
    hh = r >> 3;
    j = 0;
    qhead = (it.h0 + hh) * GQ + (r & 7);
  } else {
    hh = 0;
    j = r >> 3;
    qhead = it.h0 * GQ + (r & 7);
  }
}
template <int L>
__device__ __forceinline__ int sl_q8_off(int r, int d) {
  if (L == 1) return r * HD + d;
  return r * 128 + ((((d >> 4) ^ (r & 7))) << 4) + (d & 15);
}
// New keys / values in shared memory: L == 1 [k / v][head hh][64]; L == 8 [k / v][token i][64]
template <int L>
__device__ __forceinline__ int sl_nk_off(int hh, int i) { return L == 1 ? hh * HD : i * HD; }
template <int L>
constexpr int sl_nv_base() { return L == 1 ? 2 * HD : 8 * HD; }

// ---- the merge (from b1_merge_core). Before the cluster barrier every warp (decode) / warpgroup (verify) PUSHES its
// partial rows into the inbox of the CTA that merges them (distributed shared memory stores: fire and forget, ordered
// by the barrier's release / acquire), so the merge itself reads only its own shared memory. Inbox of a CTA merging
// rows r0 .. r0 + rows - 1: slot s (s = rank x SUB + sub-slot) x local row lr at index s x rows + lr: o / l fp16
// [nslot x rows][64] at PART, m / l fp32 [nslot x rows] at PM / PL (nslot x rows = SUB x R: the regions' sizes).
// Groups of 8 threads x 8 dims per row; P rows per pass, gpr slot streams per row. Phase 1: the row max over every
// slot; phase 2: each stream sums w = l 2^(m - max) and w (o / l) over its slots (independent terms); the row's streams
// add up through scr. Then the block's new tokens (causal, from this CTA's own nkv) online, out = RMSNorm(o v_scale /
// l) x sigmoid(gate) in bf16, stored only when live (the rehearsal stores nothing). g0: this thread's first-pass gate,
// loaded by the caller. shf (v40, with SLM_MBAR): when a row has >= 4 streams (a warp's 4 groups are one row's), the
// warp first adds its 4 groups' sums by shuffles, so the scratch round holds gpr / 4 terms per row instead of gpr.
template <int NT, int L, int PART, int PM, int PL>
__device__ void sl_merge(const SlArgs& a, const SlItem& it, int r0, int rows, int nslot, int tid, const uint8_t* q8,
                         const uint8_t* nkv, float* scr, const uint8_t* sbase, float scale, float vsv, uint4 g0,
                         const uint16_t* gsrc, long long gsq, bool live, bool shf) {
  constexpr int NG = NT / 8, LGN = NT == 128 ? 4 : 5;
  static_assert(NT == 128 || NT == 256, "8-thread groups: 16 or 32 per CTA");
  const int grp = tid >> 3, l8 = tid & 7, d8 = l8 * 8;
  const int lgr = b1_lg2(rows);
  const int lgp = min(lgr, LGN), lgg = LGN - lgp;
  const int P = 1 << lgp, gpr = 1 << lgg;
  const float* im = reinterpret_cast<const float*>(sbase + PM);
  const float* il = reinterpret_cast<const float*>(sbase + PL);
  const uint8_t* io = sbase + PART + d8 * 2;
  float* go = scr;
  float* gm = go + NG * HD;
  float* gl = gm + NG;
#pragma unroll 1
  for (int p0 = 0; p0 < rows; p0 += P) {
    const int lr = p0 + (grp >> lgg), sg = grp & (gpr - 1);   // this group's stream: local row lr, slots sg + gpr k
    const bool fin = grp < P;
    const int pr = r0 + p0 + (fin ? grp : P - 1);              // the row this group finishes (or repeats)
    int hh, j, qhead;
    sl_row<L>(it, pr, hh, j, qhead);
    const long long tok = static_cast<long long>(it.b) * L + j;
    uint4 graw = g0;
    if (p0 > 0) graw = *reinterpret_cast<const uint4*>(gsrc + tok * gsq + 10 * a.hkv * HD + qhead * HD + d8);
    float mx = -INFINITY;
#pragma unroll 2
    for (int s = l8; s < nslot; s += 8) mx = fmaxf(mx, im[(s << lgr) + lr]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const float mu = mx == -INFINITY ? 0.f : mx;   // every slot empty: all weights 0
    float ls = 0.f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.f;
#pragma unroll 2
    for (int s = sg; s < nslot; s += gpr) {
      const int k = (s << lgr) + lr;
      const float w = il[k] * ex2(im[k] - mu);
      float v[8];
      b1_h8(*reinterpret_cast<const uint4*>(io + k * (HD * 2)), v);
      ls += w;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = fmaf(w, v[e], o[e]);
    }
    float mr = mx;
    if (gpr > 1) {   // a row's streams share its max: plain sums
      const bool sw = shf && gpr >= 4;   // v40: the warp's 4 groups (lane bits 3, 4) first, by shuffles
      if (sw) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          o[e] += __shfl_xor_sync(0xffffffffu, o[e], 8);
          o[e] += __shfl_xor_sync(0xffffffffu, o[e], 16);
        }
        ls += __shfl_xor_sync(0xffffffffu, ls, 8);
        ls += __shfl_xor_sync(0xffffffffu, ls, 16);
      }
      if (!sw || (grp & 3) == 0) {
        *reinterpret_cast<float4*>(go + grp * HD + d8) = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(go + grp * HD + d8 + 4) = make_float4(o[4], o[5], o[6], o[7]);
        if (l8 == 0) {
          gm[grp] = mx;
          gl[grp] = ls;
        }
      }
      __syncthreads();
      const int e0 = (fin ? grp : P - 1) << lgg;
      const int nst = sw ? gpr >> 2 : gpr, est = sw ? 4 : 1;   // the row's terms in the scratch, their stride
      mr = gm[e0];
      ls = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = 0.f;
#pragma unroll 1
      for (int ee = 0; ee < nst; ++ee) {
        const int e = ee * est;
        ls += gl[e0 + e];
        const float4 x = *reinterpret_cast<const float4*>(go + (e0 + e) * HD + d8);
        const float4 y = *reinterpret_cast<const float4*>(go + (e0 + e) * HD + d8 + 4);
        o[0] += x.x; o[1] += x.y; o[2] += x.z; o[3] += x.w;
        o[4] += y.x; o[5] += y.y; o[6] += y.z; o[7] += y.w;
      }
    }
    // the block's new tokens i <= j (online, one token at a time: compact code; f53 SLM_X_PNEW: two-phase)
    float qf[8];
    b1_e4m3x8(*reinterpret_cast<const uint2*>(q8 + sl_q8_off<L>(pr, d8)), qf);
    float mm = mr;
    if (a.mode & 256) {   // every score first (independent dot products), one max, one rescale, then every weight
      float xs[L];
#pragma unroll
      for (int i = 0; i < L; ++i) {
        float kf[8];
        b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nk_off<L>(hh, i) + d8), kf);
        float dd = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) dd = fmaf(qf[e], kf[e], dd);
        dd += __shfl_xor_sync(0xffffffffu, dd, 1);
        dd += __shfl_xor_sync(0xffffffffu, dd, 2);
        dd += __shfl_xor_sync(0xffffffffu, dd, 4);
        xs[i] = i <= j ? dd * scale : -INFINITY;
      }
      float mn = mm;
#pragma unroll
      for (int i = 0; i < L; ++i) mn = fmaxf(mn, xs[i]);   // finite: token 0 is always attended
      const float al = ex2(mm - mn);
      ls *= al;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] *= al;
#pragma unroll
      for (int i = 0; i < L; ++i) {
        const float w = ex2(xs[i] - mn);
        float vf[8];
        b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nv_base<L>() + sl_nk_off<L>(hh, i) + d8), vf);
        ls += w;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = fmaf(w, vf[e], o[e]);
      }
      mm = L;   // (unused below: mm only feeds the online loop)
    } else
#pragma unroll 1
    for (int i = 0; i < L; ++i) {
      float kf[8], vf[8];
      b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nk_off<L>(hh, i) + d8), kf);
      b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nv_base<L>() + sl_nk_off<L>(hh, i) + d8), vf);
      float dd = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) dd = fmaf(qf[e], kf[e], dd);
      dd += __shfl_xor_sync(0xffffffffu, dd, 1);
      dd += __shfl_xor_sync(0xffffffffu, dd, 2);
      dd += __shfl_xor_sync(0xffffffffu, dd, 4);
      const float x = i <= j ? dd * scale : -INFINITY;
      const float mn = fmaxf(mm, x);
      const float u = mn == -INFINITY ? 0.f : mn;
      const float al = ex2(mm - u), w = ex2(x - u);
      ls = ls * al + w;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = o[e] * al + w * vf[e];
      mm = mn;
    }
    const float rl = __fdividef(vsv, ls);   // ls >= 1 (the newest token alone weighs 1); RMSNorm cancels its rounding
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      o[e] *= rl;
      ss += o[e] * o[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t gw[4] = {graw.x, graw.y, graw.z, graw.w};
    uint32_t yb[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
      yb[e] = sl_bf16x2(sl_gated(o[2 * e] * inv, bf16f(gw[e] & 0xffffu)), sl_gated(o[2 * e + 1] * inv, bf16f(gw[e] >> 16)));
    if (fin && live)
      *reinterpret_cast<uint4*>(a.out + tok * (8 * a.hkv * HD) + qhead * HD + d8) = make_uint4(yb[0], yb[1], yb[2], yb[3]);
    if (p0 + P < rows) __syncthreads();   // the next pass reuses the scratch
  }
}

#ifdef OKCSL_LAB
__device__ __forceinline__ void sl_stamps_flush(const SlArgs& a, long long* stm, int tid, int hit, int units) {
  if (stm != nullptr && tid == 0) {
    stm[11] = static_cast<long long>(b1_gtime());
    stm[12] = clock64();
    stm[13] = hit | (units << 8);
    stm[14] = a.mode;
    stm[15] = b1_smid();
    const long long cta = (static_cast<long long>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    long long* dst = a.stamps + cta * SL_NSTAMP;
    for (int k = 0; k < SL_NSTAMP; ++k) dst[k] = stm[k];
  }
}
#endif


// ---- f57 PRE: one merge level fewer for the q_len 1 kinds. The CTA's NW warp partials of its 16 rows (staged in the
// CTA's own shared memory at part / pm / pl, slot w x 16 + row) are combined per (row, 8-dim piece) and ONE partial per
// row is pushed to the row's merging CTA: the inbox at inb holds [ns x rows = 16][64] fp16 o / l, then 16 fp32 m, 16 l
// (slot = the pushing CTA's rank). Empty warps (l = 0, m = -inf) weigh 0; an all-empty row pushes o = 0, m = -inf, l = 0.
constexpr int SL_PRE_BYTES = 16 * HD * 2 + 2 * 64;
template <int NT, int NW>
__device__ __forceinline__ void sl_pre_push(uint8_t* smem, int part, int pm, int pl, int inb, int tid, int lgr,
                                            uint32_t mbar, bool mb) {
  const float* pm_ = reinterpret_cast<const float*>(smem + pm);
  const float* pl_ = reinterpret_cast<const float*>(smem + pl);
  const int self = b1_ctarank(), rows = 1 << lgr;
#pragma unroll
  for (int f = tid; f < 128; f += NT) {
    const int r = f >> 3, l8 = f & 7, d8 = l8 * 8;
    float mw[NW], mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      mw[w] = pm_[w * 16 + r];
      mx = fmaxf(mx, mw[w]);
    }
    const float mu = mx == -INFINITY ? 0.f : mx;
    float ls = 0.f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float wt = pl_[w * 16 + r] * ex2(mw[w] - mu);
      float v[8];
      b1_h8(*reinterpret_cast<const uint4*>(smem + part + (w * 16 + r) * (HD * 2) + d8 * 2), v);
      ls += wt;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = fmaf(wt, v[e], o[e]);
    }
    const float il = ls > 0.f ? __fdividef(1.f, ls) : 0.f;
    const int owner = r >> lgr, k = (self << lgr) + (r & (rows - 1));
    sl_put16(smem, self, owner, inb + k * (HD * 2) + d8 * 2,
             make_uint4(pack_h2(o[0] * il, o[1] * il), pack_h2(o[2] * il, o[3] * il), pack_h2(o[4] * il, o[5] * il),
                        pack_h2(o[6] * il, o[7] * il)), mbar, mb);
    if (l8 == 0) {
      sl_put4(smem, self, owner, inb + 16 * HD * 2 + k * 4, mx, mbar, mb);
      sl_put4(smem, self, owner, inb + 16 * HD * 2 + 64 + k * 4, ls, mbar, mb);
    }
  }
}

// ================================================================================================================
// q_len 1: sl_dec_kernel<NW, P1>. NW warps; warp w owns the 32-token tiles w, w + NW, .. of its slice (at most a.tpw
// of them), each resident in its own 8 KB of shared memory (both heads' 128-byte K rows, then the V rows, 16-byte
// chunks XOR-swizzled by token as b1_dec). 16 block-diagonal query rows (8 per head), lazily rescaled online softmax as
// b1_dec. P V by f16 m16n8k16 with the k dimension split between the heads (k 0..7 = head h0's 8 tokens, k 8..15 =
// head h0 + 1's same 8 tokens, A block-diagonal), so a warp keeps 8 n8 tiles of accumulators (both heads' 64 dims)
// instead of 16; QK^T the same way in f16 (k = 8 dims of each head; E4M3 values are exact in f16, so the products and
// the fp32 sums are the E4M3 MMA's). Each warp's partial (o / l fp16, m, l) is a slot of the merge.
// ================================================================================================================
template <int NW>
struct SlDec {
  static constexpr int NT = NW * 32;
  static constexpr int Q8 = 0;                                // [16][64] E4M3 queries
  static constexpr int NKV = Q8 + 16 * HD;                    // [k / v][2 heads][64] E4M3 new keys / values
  static constexpr int PART = NKV + 4 * HD;                   // [NW][16][64] fp16 o / l
  static constexpr int PM = PART + NW * 16 * HD * 2;          // [NW][16] fp32 max (log2 domain, scale included)
  static constexpr int PL = PM + NW * 16 * 4;                 // [NW][16] fp32 sums
  static constexpr int MS = PL + NW * 16 * 4;                 // merge scratch [NT / 8][64] + [NT / 8] + [NT / 8]
  static constexpr int MISC = MS + (NT / 8) * (HD + 2) * 4;   // 16 ints, then SL_NSTAMP stamps
  static constexpr int IDX = (MISC + 64 + 8 * SL_NSTAMP + 127) / 128 * 128;   // [NW][tpw][32] page-table entries
  __host__ __device__ static constexpr int kv_off(int tpw) { return IDX + NW * tpw * 128; }
  __host__ __device__ static constexpr int smem(int tpw) { return kv_off(tpw) + NW * tpw * 8192; }
};

template <int NW, bool P1, bool RT = false, bool PRE = false>
__global__ void __launch_bounds__(NW * 32, (NW == 4 && !PRE) ? 4 : 2) sl_dec_kernel(const __grid_constant__ SlArgs a) {
  using C = SlDec<NW>;
  constexpr int NT = C::NT, TW = 32;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tpw = a.tpw;
  int* idxw = reinterpret_cast<int*>(smem + C::IDX) + warp * tpw * TW;
  uint8_t* kvw = smem + C::kv_off(tpw) + warp * tpw * 8192;
  uint8_t* q8 = smem + C::Q8;
  uint8_t* nkv = smem + C::NKV;
#ifdef OKCSL_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < SL_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#endif
  if (!(a.mode & SLM_TRIG_WAIT)) sl_pdl_trigger();   // the o projection may launch (and prefetch its weights)

  SlItem it = sl_predict(a, blockIdx.z, 2 * blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int nmine = 0;
  auto set_tiles = [&]() {
    const int ntl = it.end > it.start ? (it.end - it.start + TW - 1) / TW : 0;
    nmine = min(tpw, ntl > warp ? (ntl - warp + NW - 1) / NW : 0);
  };
  auto issue_idx = [&](int k) {   // page-table entries of this warp's k-th tile (lane = token)
    const int tt = it.start + (warp + NW * k) * TW + lane;
    const bool ok = (k < nmine) && (tt < it.end);
    const int* src = P1 ? ptb + tt : ptb + tt / a.page;
    cp4(su32(idxw + k * TW + lane), ok ? src : ptb, ok ? 4u : 0u);
  };
  const int cl = lane & 7, tl0 = lane >> 3;   // lane = (token group of 4, 16-byte column)
  const uint8_t* kcol = a.kc + it.h0 * HD + cl * 16;
  const uint8_t* vcol = a.vc + it.h0 * HD + cl * 16;
  auto issue_data = [&](int k) {   // K / V rows of this warp's k-th tile into its own 8 KB
    const int* ix = idxw + k * TW;
    const uint32_t st = su32(kvw + k * 8192);
    const int t0 = it.start + (warp + NW * k) * TW;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tok = tl0 + 4 * i;
      const int tt = t0 + tok;
      const bool ok = tt < it.end;
      const long long row = P1 ? static_cast<long long>(ix[tok]) : static_cast<long long>(ix[tok]) * a.page + (tt % a.page);
      const long long off = ok ? row * rowb : 0;
      const uint32_t dst = st + tok * 128 + ((cl ^ (tok & 7)) << 4);
      cp16(dst, kcol + off, ok ? 16u : 0u);
      cp16(dst + TW * 128, vcol + off, ok ? 16u : 0u);
    }
  };

  // The predicted slice's page-table entries, in flight with seq_lens; re-fetched only if the prediction missed.
  set_tiles();
#pragma unroll 1
  for (int k = 0; k < tpw; ++k) issue_idx(k);
  cp_commit();
  cp_wait<0>();
  __syncwarp();
  sl_resolve<TW>(a, it, seq_in);
  set_tiles();
  if (!it.hit) {
#pragma unroll 1
    for (int k = 0; k < tpw; ++k) issue_idx(k);
    cp_commit();
    cp_wait<0>();
    __syncwarp();
  }
  const float4 fr = sl_freq4(a.freq, tid);
  SL_STAMP(2);
  RtReg rtr{};   // f57 RT: the thread's pairs' cos / sin at seq (q_len 1: every piece's position)
  if constexpr (RT) {
    if (a.freq != nullptr) rtr = rt_reg(static_cast<float>(it.seq), fr);
  }
  F57_MARK((RT ? 1 : 0) + (PRE ? 2 : 0));
  const int inb = PRE ? (C::smem(tpw) + 127) / 128 * 128 : 0;   // f57 PRE: the inbox past the layout
#pragma unroll 1
  for (int k = 0; k < nmine; ++k) {   // every K / V row of the slice, before the PDL wait (one group per tile)
    issue_data(k);
    cp_commit();
  }
  // Slice 0 stores the new key / value bytes at the very end (no global store may be outstanding at the cluster
  // barrier: its release is a GPU-scope MEMBAR); its cache row is a layer input, read here.
  const long long locrow = (warp == 0 && it.s == 0) ? a.loc[it.b] : 0;
  // v40 SLM_MBAR: this CTA's inbox mbarrier expects the peers' pushed bytes of its rows (ns - 1 ranks x NW slots x rows
  // x (128 + 4 + 4) bytes); every peer's mbarrier is initialized before anyone pushes (the relaxed arrive here pairs
  // with the wait before the first push).
  static_assert(C::MISC % 8 == 0, "the inbox mbarrier is 8-byte aligned");
  const bool mb = (a.mode & SLM_MBAR) != 0;
  const uint32_t mbar = su32(smem + C::MISC);
  const uint32_t mbytes = static_cast<uint32_t>((a.ns - 1) * (PRE ? 1 : NW) * (16 >> b1_lg2(a.ns)) * (HD * 2 + 8));   // f57 PRE: one slot per CTA
  if (mb) {
    if (tid == 0) sl_mbar_init(mbar, mbytes);
    b1_cl_arrive_relaxed();
  }
  SL_STAMP(3);
#ifdef OKCSL_LAB
  if (a.mode & SLM_PROBE) {
    cp_wait<0>();
    __syncthreads();
    SL_STAMP(10);
  }
#endif

  const int lgns = b1_lg2(a.ns), lgr = 4 - lgns;
  const int rows = 16 >> lgns, r0 = b1_ctarank() * rows;   // this CTA's merge rows (cluster rank = slice)
  const float scale = a.scale_log2 * ksv;
  // K words swz(g, 64 h + 16 s + 4 t) = kb ^ (64 h + 16 s); V words swz(2 t + e, 64 h + 32 q + 4 g) = vb_e ^ (64 h + 32 q)
  const int kb = g * 128 + (g << 4) + 4 * t;
  const int vb0 = swz(2 * t, 4 * g), vb1 = swz(2 * t + 1, 4 * g);
  const int pass0 = (a.mode & SLM_WARM) ? 0 : 1, pass_end = (a.mode & SLM_ONLYWARM) ? 1 : 2;
#pragma unroll 1
  for (int pass = pass0; pass < pass_end; ++pass) {
    const bool live = pass != 0;
    if (live) {
      SL_STAMP(4);
      sl_pdl_wait();   // qkv is complete past here
      if (a.mode & SLM_TRIG_WAIT) sl_pdl_trigger();
      SL_STAMP(5);
    }
    // The first loads: queries, the new keys / values (warp 0); the gates load while the cluster barrier completes. The
    // rehearsal reads its dummy row instead (every token on row 0).
    const uint16_t* src = live ? a.qkv : a.wsrc;
    const long long sq = live ? a.sq : 0;
    const long long tokb = static_cast<long long>(it.b) * sq;
    const int fq = tid & 127, rq = fq >> 3, subq = fq & 7;
    const uint4 qraw = *reinterpret_cast<const uint4*>(src + tokb + ((it.h0 + (rq >> 3)) * GQ + (rq & 7)) * HD + subq * 8);
    const bool isv = lane >= 16;
    const int nhh = (lane >> 3) & 1, nsub = lane & 7;
    uint4 kraw = make_uint4(0u, 0u, 0u, 0u);
    if (warp == 0)
      kraw = *reinterpret_cast<const uint4*>(src + tokb + (8 * a.hkv + (isv ? a.hkv : 0) + it.h0 + nhh) * HD + nsub * 8);
    {   // queries: RMSNorm, RoPE at seq, E4M3 -> q8 [16][64]
      float x[8];
      sl_bf8(qraw, x);
      const float inv = sl_rms_inv8(x);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= inv;
      if (a.freq != nullptr) {   // f57 RT: the registers' cos / sin
        if constexpr (RT) rt_apply(x, rtr.c, rtr.s); else b1_rope8(x, static_cast<float>(it.seq), fr);
      }
      if (NT == 128 || tid < 128) *reinterpret_cast<uint2*>(q8 + rq * HD + subq * 8) = sl_e4m3x8(x);
    }
    if (warp == 0) {   // new key (RMSNorm, RoPE, x 1 / k_scale) / value (x 1 / v_scale), E4M3 -> nkv
      float x[8];
      sl_bf8(kraw, x);
      const float inv = sl_rms_inv8(x);
      const float sc = isv ? 1.f / vsv : inv;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= sc;
      if (!isv) {
        if (a.freq != nullptr) {   // f57 RT: the registers' cos / sin
        if constexpr (RT) rt_apply(x, rtr.c, rtr.s); else b1_rope8(x, static_cast<float>(it.seq), fr);
      }
        const float iks = 1.f / ksv;
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= iks;
      }
      *reinterpret_cast<uint2*>(nkv + (isv ? 2 * HD : 0) + nhh * HD + nsub * 8) = sl_e4m3x8(x);
    }
    __syncthreads();
    SL_STAMP(6);
    // Query A fragments in f16 (exact: E4M3 values). QK^T by m16n8k16 with k split between the heads: k-step (s, u)
    // takes dims 16 s + 4 t + 2 u + {0, 1}, k 0..7 of head h0 and k 8..15 of head h0 + 1, so a0 = row g (head h0),
    // a3 = row g + 8 (head h0 + 1), a1 = a2 = 0; b0 / b1 = the two heads' K words of token g (one 32-bit load per
    // head and s serves both u).
    uint32_t qh[4][2][2];
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      sl_e4m3x4_h2(lds(q8, g * 64 + 16 * s4 + 4 * t), qh[s4][0][0], qh[s4][1][0]);
      sl_e4m3x4_h2(lds(q8, (8 + g) * 64 + 16 * s4 + 4 * t), qh[s4][0][1], qh[s4][1][1]);
    }
    // o[q][r][c]: c 0 / 1 row g (head h0) dims 4 (8q + 2t) + r / 4 (8q + 2t + 1) + r; c 2 / 3 row g + 8 (head h0 + 1)
    float o[2][4][4];
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int r = 0; r < 4; ++r) o[q][r][0] = o[q][r][1] = o[q][r][2] = o[q][r][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < nmine; ++k) {
      sl_cp_wait(nmine - 1 - k);   // tile k's group (the later tiles' groups may still be in flight)
      __syncwarp();
      const uint8_t* Ks = kvw + k * 8192;
      const uint8_t* Vs = Ks + TW * 128;
      const int t0 = it.start + (warp + NW * k) * TW;
      float v0[8], v1[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          uint32_t k0l, k0h, k1l, k1h;
          sl_e4m3x4_h2(lds(Ks, nt * 1024 + (kb ^ (16 * s4))), k0l, k0h);
          sl_e4m3x4_h2(lds(Ks, nt * 1024 + (kb ^ (16 * s4 + 64))), k1l, k1h);
          const uint32_t pa0[4] = {qh[s4][0][0], 0u, 0u, qh[s4][0][1]};
          const uint32_t pa1[4] = {qh[s4][1][0], 0u, 0u, qh[s4][1][1]};
          mma_f16(sc, pa0, k0l, k1l);
          mma_f16(sc, pa1, k0h, k1h);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          v0[2 * nt + i] = sc[i] * scale;
          v1[2 * nt + i] = sc[2 + i] * scale;
        }
      }
      if (t0 + TW > it.end) {   // the slice's last, partial tile
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int i = 0; i < 2; ++i)
            if (t0 + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
      }
      float a0, a1;
      if (softmax_rows<8>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            o[q][r][0] *= a0; o[q][r][1] *= a0; o[q][r][2] *= a1; o[q][r][3] *= a1;
          }
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {   // tokens 8 kk .. 8 kk + 7 of the tile
        const uint32_t pa[4] = {pack_h2(v0[2 * kk], v0[2 * kk + 1]), 0u, 0u, pack_h2(v1[2 * kk], v1[2 * kk + 1])};
        const uint8_t* Vk = Vs + kk * 8 * 128;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t w00 = lds(Vk, vb0 ^ (32 * q)), w01 = lds(Vk, vb1 ^ (32 * q));
          const uint32_t w10 = lds(Vk, vb0 ^ (64 + 32 * q)), w11 = lds(Vk, vb1 ^ (64 + 32 * q));
          uint32_t x0l, x0h, y0l, y0h, x1l, x1h, y1l, y1h;
          sl_e4m3x4_h2(__byte_perm(w00, w01, 0x5140), x0l, x0h);
          sl_e4m3x4_h2(__byte_perm(w00, w01, 0x7362), y0l, y0h);
          sl_e4m3x4_h2(__byte_perm(w10, w11, 0x5140), x1l, x1h);
          sl_e4m3x4_h2(__byte_perm(w10, w11, 0x7362), y1l, y1h);
          mma_f16(o[q][0], pa, x0l, x1l);
          mma_f16(o[q][1], pa, x0h, x1h);
          mma_f16(o[q][2], pa, y0l, y1l);
          mma_f16(o[q][3], pa, y0h, y1h);
        }
      }
    }
    SL_STAMP(7);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (mb && pass == pass0) b1_cl_wait();   // every peer's inbox mbarrier is initialized
    if constexpr (PRE) {   // f57: stage locally, one CTA barrier, combine over the warps, one push per row
      const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
      uint8_t* stg = smem + C::PART;
      float* pm_ = reinterpret_cast<float*>(smem + C::PM);
      float* pl_ = reinterpret_cast<float*>(smem + C::PL);
      const int s0 = (warp * 16 + g) * (HD * 2), s1 = (warp * 16 + 8 + g) * (HD * 2);
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        *reinterpret_cast<uint4*>(stg + s0 + (32 * q + 8 * t) * 2) =
            make_uint4(pack_h2(o[q][0][0] * i0, o[q][1][0] * i0), pack_h2(o[q][2][0] * i0, o[q][3][0] * i0),
                       pack_h2(o[q][0][1] * i0, o[q][1][1] * i0), pack_h2(o[q][2][1] * i0, o[q][3][1] * i0));
        *reinterpret_cast<uint4*>(stg + s1 + (32 * q + 8 * t) * 2) =
            make_uint4(pack_h2(o[q][0][2] * i1, o[q][1][2] * i1), pack_h2(o[q][2][2] * i1, o[q][3][2] * i1),
                       pack_h2(o[q][0][3] * i1, o[q][1][3] * i1), pack_h2(o[q][2][3] * i1, o[q][3][3] * i1));
      }
      if (t == 0) {
        pm_[warp * 16 + g] = m0;
        pl_[warp * 16 + g] = l0;
        pm_[warp * 16 + 8 + g] = m1;
        pl_[warp * 16 + 8 + g] = l1;
      }
      __syncthreads();
      sl_pre_push<NT, NW>(smem, C::PART, C::PM, C::PL, inb, tid, lgr, mbar, mb);
    } else
    {   // this warp's partial (slot rank x NW + warp; rows g of head h0 and g + 8 of head h0 + 1, dims 32 q + 8 t ..
      // + 7 as o / l in fp16, m, l) pushed into the inboxes of the CTAs merging those rows (row r: rank r >> lgr)
      const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
      const int self = b1_ctarank();
      const int k0 = ((self * NW + warp) << lgr) + (g & (rows - 1));
      const int k1 = ((self * NW + warp) << lgr) + ((8 + g) & (rows - 1));
      const int w0 = g >> lgr, w1 = (8 + g) >> lgr;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        sl_put16(smem, self, w0, C::PART + k0 * (HD * 2) + (32 * q + 8 * t) * 2,
                 make_uint4(pack_h2(o[q][0][0] * i0, o[q][1][0] * i0), pack_h2(o[q][2][0] * i0, o[q][3][0] * i0),
                            pack_h2(o[q][0][1] * i0, o[q][1][1] * i0), pack_h2(o[q][2][1] * i0, o[q][3][1] * i0)),
                 mbar, mb);
        sl_put16(smem, self, w1, C::PART + k1 * (HD * 2) + (32 * q + 8 * t) * 2,
                 make_uint4(pack_h2(o[q][0][2] * i1, o[q][1][2] * i1), pack_h2(o[q][2][2] * i1, o[q][3][2] * i1),
                            pack_h2(o[q][0][3] * i1, o[q][1][3] * i1), pack_h2(o[q][2][3] * i1, o[q][3][3] * i1)),
                 mbar, mb);
      }
      if (t == 0) {
        sl_put4(smem, self, w0, C::PM + k0 * 4, m0, mbar, mb);
        sl_put4(smem, self, w0, C::PL + k0 * 4, l0, mbar, mb);
        sl_put4(smem, self, w1, C::PM + k1 * 4, m1, mbar, mb);
        sl_put4(smem, self, w1, C::PL + k1 * 4, l1, mbar, mb);
      }
    }
    if (!mb) b1_cl_arrive();   // v38: every pushed partial (release) ...
    const int gr = r0 + b1_fin_row<NT>(rows, tid);   // this thread's first merge-pass gate, while the pushes land
    const uint4 g0 = *reinterpret_cast<const uint4*>(src + tokb + 10 * a.hkv * HD +
                                                     ((it.h0 + (gr >> 3)) * GQ + (gr & 7)) * HD + (tid & 7) * 8);
    if (mb) {   // v40: the own pieces (plain stores) CTA-wide, the peers' bytes by the mbarrier phase
      __syncthreads();
      sl_mbar_wait(mbar, static_cast<uint32_t>(pass - pass0), a.err, a.timeout_ns);
    } else {
      b1_cl_wait();     // ... has landed in its inbox (acquire)
    }
    SL_STAMP(8);
    if constexpr (PRE)   // f57: ns slots (one per CTA) in the PRE inbox
      sl_merge<NT, 1, 0, 16 * HD * 2, 16 * HD * 2 + 64>(a, it, r0, rows, a.ns, tid, q8, nkv,
                                                       reinterpret_cast<float*>(smem + C::MS), smem + inb, scale,
                                                       vsv, g0, src, sq, live, mb);
    else
      sl_merge<NT, 1, C::PART, C::PM, C::PL>(a, it, r0, rows, a.ns * NW, tid, q8, nkv,
                                              reinterpret_cast<float*>(smem + C::MS), smem, scale, vsv, g0, src, sq, live, mb);
    SL_STAMP(9);
    if (live && it.s == 0 && warp == 0)   // slice 0: the new tokens' cache rows (nobody reads them in this kernel)
      *reinterpret_cast<uint2*>((isv ? a.vc : a.kc) + locrow * rowb + (it.h0 + nhh) * HD + nsub * 8) =
          *reinterpret_cast<const uint2*>(nkv + (isv ? 2 * HD : 0) + nhh * HD + nsub * 8);
    if (!live) {   // the rehearsal: no CTA pushes its real partials until every CTA has merged from its inbox
      if (mb && tid == 0 && pass + 1 < pass_end) sl_mbar_rearm(mbar, mbytes);   // the real pass's phase
      b1_cl_arrive_relaxed();
      b1_cl_wait();
    }
  }
#ifdef OKCSL_LAB
  sl_stamps_flush(a, stm, tid, it.hit, nmine);
#endif
}

// ================================================================================================================
// q_len 8: sl_ver_kernel<NWG, P1>. CTA = (slice, KV head h, request) with NWG warpgroups; the slice's tiles of 64
// tokens are resident in a.tpw stages of [64 tokens][128 B] K, then V: tile ti is stage ti >> 1, half ti & 1 (the
// head's 64 bytes of each token row; 16-byte chunks XOR-swizzled by token: the wgmma SW128 layout, as b1_ver's ring
// holds the two heads). Warpgroup wg runs tiles wg, wg + NWG, .. with b1_ver's tile (E4M3 wgmma QK^T, strict-max FP8
// softmax with offset 8, P rounded to E4M3, V transposed into its own double-buffered Vt, E4M3 wgmma P V) on the
// head's 64 rows (8 tokens x 8 query heads) and per-row window starts; each warpgroup issues its own tiles' copies (one
// commit group per tile) and synchronizes on its own named barriers. Each warpgroup's partial is a slot of the merge.
// ================================================================================================================
template <int NWG>
struct SlVer {
  static constexpr int NT = 128 * NWG;
  static constexpr int QT = 0;                                // [64][128] E4M3 queries, SW128, bytes 0..63
  static constexpr int VT = QT + 8192;                        // [NWG][64][128] E4M3 Vt (two halves)
  static constexpr int PART = VT + NWG * 8192;                // [NWG][64][64] fp16 o / l
  static constexpr int PM = PART + NWG * 64 * HD * 2;         // [NWG][64] fp32
  static constexpr int PL = PM + NWG * 64 * 4;
  static constexpr int NKV = PL + NWG * 64 * 4;               // [k / v][8 tokens][64] E4M3 new keys / values
  static constexpr int MS = NKV + 2 * 8 * HD;                 // merge scratch
  static constexpr int MISC = MS + (NT / 8) * (HD + 2) * 4;
  static constexpr int IDX = (MISC + 64 + 8 * SL_NSTAMP + 127) / 128 * 128;   // [2 tpw][64] page-table entries
  __host__ __device__ static constexpr int kv_off(int tpw) { return (IDX + 2 * tpw * 256 + 1023) / 1024 * 1024; }
  __host__ __device__ static constexpr int smem(int tpw) { return kv_off(tpw) + tpw * 16384 + 1024; }   // + align slack
};

template <int NWG, bool P1, bool RT = false>
__global__ void __launch_bounds__(128 * NWG, NWG == 1 ? 4 : 2) sl_ver_kernel(const __grid_constant__ SlArgs a) {
  using C = SlVer<NWG>;
  constexpr int NT = C::NT;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, wl = warp & 3, tw = tid & 127;
  const int tpw = a.tpw;
  int* idx = reinterpret_cast<int*>(smem + C::IDX);
  uint8_t* kv = smem + C::kv_off(tpw);
  uint8_t* qt = smem + C::QT;
  uint8_t* vt = smem + C::VT;
  uint8_t* nkv = smem + C::NKV;
#ifdef OKCSL_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < SL_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#endif
  if (!(a.mode & SLM_TRIG_WAIT)) sl_pdl_trigger();

  SlItem it = sl_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int ntiles = 0, units = 0;
  auto set_tiles = [&]() {
    ntiles = it.end > it.start ? min((it.end - it.start + TN - 1) / TN, 2 * tpw) : 0;
    units = NWG == 2 ? (ntiles + 1 - wg) >> 1 : ntiles;
  };
  auto issue_idx = [&]() {   // every tile's page-table entries (the CTA's threads cooperatively)
#pragma unroll 1
    for (int f = tid; f < 2 * tpw * TN; f += NT) {
      const int tt = it.start + f;
      const bool ok = (f < ntiles * TN) && (tt < it.end);
      cp4(su32(idx + f), ok ? (P1 ? ptb + tt : ptb + tt / a.page) : ptb, ok ? 4u : 0u);
    }
  };
  // Tile ti's K / V by this warpgroup: thread tw copies token tw >> 1, the head's 16-byte chunks 2 (tw & 1) + {0, 1}.
  const int ctok = tw >> 1, cc0 = (tw & 1) * 2;
  const uint8_t* kcol = a.kc + it.h0 * HD + cc0 * 16;
  const uint8_t* vcol = a.vc + it.h0 * HD + cc0 * 16;
  auto issue_tile = [&](int ti) {
    const int* ix = idx + ti * TN;
    const int tt = it.start + ti * TN + ctok;
    const bool ok = tt < it.end;
    const long long row = P1 ? static_cast<long long>(ix[ctok]) : static_cast<long long>(ix[ctok]) * a.page + (tt % a.page);
    const long long off = ok ? row * rowb : 0;
    const uint32_t st = su32(kv + (ti >> 1) * 16384) + ctok * 128;
    const int hf = ti & 1;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const uint32_t dst = st + ((((4 * hf + cc0 + e)) ^ (ctok & 7)) << 4);
      cp16(dst, kcol + off + 16 * e, ok ? 16u : 0u);
      cp16(dst + 8192, vcol + off + 16 * e, ok ? 16u : 0u);
    }
  };
  auto unit_tile = [&](int k) { return NWG == 2 ? 2 * k + wg : k; };

  set_tiles();
  issue_idx();
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  sl_resolve<TN>(a, it, seq_in);
  set_tiles();
  if (!it.hit) {
    issue_idx();
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  const float4 fr = sl_freq4(a.freq, tid);
  SL_STAMP(2);
  // f57 RT: [8 positions][32 pairs] cos / sin in the merge scratch (only the merge writes it; rebuilt per pass)
  static_assert(C::MS % 16 == 0 && (C::NT / 8) * (HD + 2) * 4 >= 8 * 32 * 8, "f57: the table fits in MS");
  float2* rtab = reinterpret_cast<float2*>(smem + C::MS);
  F57_MARK(RT ? 1 : 0);
#pragma unroll 1
  for (int k = 0; k < units; ++k) {   // every K / V row of the slice, before the PDL wait (one group per tile)
    issue_tile(unit_tile(k));
    cp_commit();
  }
  const int fn = tid & 127, nisv = fn >> 6, ni = (fn >> 3) & 7, nsub = fn & 7;   // this thread's new-token piece
  // slice 0 stores the new tokens' key / value bytes at the very end (see sl_dec_kernel); their rows are layer inputs
  const long long locrow = (it.s == 0 && tid < 128) ? a.loc[static_cast<long long>(it.b) * 8 + ni] : 0;
  static_assert(C::MISC % 8 == 0, "the inbox mbarrier is 8-byte aligned");
  const bool mb = (a.mode & SLM_MBAR) != 0;   // v40: see sl_dec_kernel
  const uint32_t mbar = su32(smem + C::MISC);
  const uint32_t mbytes = static_cast<uint32_t>((a.ns - 1) * NWG * (64 >> b1_lg2(a.ns)) * (HD * 2 + 8));
  if (mb) {
    if (tid == 0) sl_mbar_init(mbar, mbytes);
    b1_cl_arrive_relaxed();
  }
  SL_STAMP(3);
#ifdef OKCSL_LAB
  if (a.mode & SLM_PROBE) {
    cp_wait<0>();
    __syncthreads();
    SL_STAMP(10);
  }
#endif

  const int lgns = b1_lg2(a.ns), lgr = 6 - lgns;
  const int rows = 64 >> lgns, r0 = b1_ctarank() * rows;
  const float scale = a.scale_log2 * ksv;
  const uint64_t qd = gdesc(su32(qt), 1024);
  const uint64_t vd0 = gdesc(su32(vt) + wg * 8192, 1024);
  const int prow = 16 * wl + (lane & 15);
  const uint32_t sdst = su32(vt) + wg * 8192 + prow * 128;
  const int rw = 16 * wl + g;   // this thread's rows rw, rw + 8 of the head (tokens 2 wl, 2 wl + 1)
  const int pass0 = (a.mode & SLM_WARM) ? 0 : 1, pass_end = (a.mode & SLM_ONLYWARM) ? 1 : 2;
#pragma unroll 1
  for (int pass = pass0; pass < pass_end; ++pass) {
    const bool live = pass != 0;
    if constexpr (RT) {   // before the wait (the rehearsal's merge reuses MS: rebuilt per pass)
      if (a.freq != nullptr) rt_build(rtab, a.freq, it.seq, 8, tid, NT);
      __syncthreads();
    }
    if (live) {
      SL_STAMP(4);
      sl_pdl_wait();
      if (a.mode & SLM_TRIG_WAIT) sl_pdl_trigger();
      SL_STAMP(5);
    }
    const uint16_t* src = live ? a.qkv : a.wsrc;
    const long long sq = live ? a.sq : 0;
    // The first loads: the head's 64 query rows (512 pieces), its 8 new keys / values (128 pieces).
    constexpr int QPER = 512 / NT;
    uint4 qraw[QPER];
#pragma unroll
    for (int k = 0; k < QPER; ++k) {
      const int f = tid + NT * k, r = f >> 3, sub = f & 7;
      qraw[k] = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + (r >> 3)) * sq +
                                                (it.h0 * GQ + (r & 7)) * HD + sub * 8);
    }
    const uint4 kraw = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + ni) * sq +
                                                       (8 * a.hkv + (nisv ? a.hkv : 0) + it.h0) * HD + nsub * 8);
    // queries: RMSNorm, RoPE at seq + j, E4M3 -> qt (rolled: one copy of the RoPE code; the raw loads by selects)
#pragma unroll 1
    for (int k = 0; k < QPER; ++k) {
      uint4 cur = qraw[0];
#pragma unroll
      for (int u = 1; u < QPER; ++u)
        if (k == u) cur = qraw[u];
      const int f = tid + NT * k, r = f >> 3, sub = f & 7;
      float x[8];
      sl_bf8(cur, x);
      const float inv = sl_rms_inv8(x);
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= inv;
      if (a.freq != nullptr) {   // f57 RT: the table
        if constexpr (RT) rt_apply_tab(x, rtab, r >> 3, sub);
        else b1_rope8(x, static_cast<float>(it.seq + (r >> 3)), fr);
      }
      *reinterpret_cast<uint2*>(qt + sl_q8_off<8>(r, sub * 8)) = sl_e4m3x8(x);
    }
    {   // the head's new keys (RMSNorm, RoPE at seq + i, x 1 / k_scale) / values (x 1 / v_scale) -> nkv
      float x[8];
      sl_bf8(kraw, x);
      const float inv = sl_rms_inv8(x);
      const float sc = nisv ? 1.f / vsv : inv;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= sc;
      if (!nisv) {
        if (a.freq != nullptr) {   // f57 RT: the table
          if constexpr (RT) rt_apply_tab(x, rtab, ni, nsub);
          else b1_rope8(x, static_cast<float>(it.seq + ni), fr);
        }
        const float iks = 1.f / ksv;
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= iks;
      }
      const uint2 w = sl_e4m3x8(x);
      if (NT == 128 || tid < 128) *reinterpret_cast<uint2*>(nkv + (nisv ? 8 * HD : 0) + ni * HD + nsub * 8) = w;
    }
    fence_async_smem();   // qt is read by wgmma (the async proxy)
    __syncthreads();
    SL_STAMP(6);
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    uint32_t pa[2][4];
    const int lb0 = it.seq + 2 * wl - a.window + 1;   // rows rw: token 2 wl's first attended position (rw + 8: + 1)
#pragma unroll 1
    for (int k = 0; k < units; ++k) {
      const int ti = unit_tile(k), hf = ti & 1;
      sl_cp_wait(units - 1 - k);
      fence_async_smem();
      bar_named(3 + wg, 128);   // this warpgroup's copies of tile ti have landed (every thread waited for its own)
      const uint8_t* stg = kv + (ti >> 1) * 16384;
      const uint32_t Vs = su32(stg + 8192);
      float sc[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) sc[i] = 0.f;
      const uint64_t kd = gdesc(su32(stg) + 64 * hf, 1024);
      wg_fence();
      wg_qk(sc, qd, kd, 0);
      wg_qk(sc, qd + 2, kd + 2, 1);
      wg_commit();
      {   // this tile's V -> Vt half (k & 1), while QK runs (b1_ver's transpose, source chunks of half hf)
        const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * hf + wl) ^ (lane & 7)) << 4));
        uint32_t ra[4], rb[4];
        ldsm_x4_tm(ra, Vs + lsrc);
        ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
        const int cb = 4 * (k & 1) + (lane >> 4);
        stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
                __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
        stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
                __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
        fence_async_smem();
      }
      wg_wait<0>();   // QK(k), and PV(k - 1) before it
      const int tbase = it.start + ti * TN;
      float v0[16], v1[16];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          v0[2 * nt + i] = sc[4 * nt + i];
          v1[2 * nt + i] = sc[4 * nt + 2 + i];
        }
      if (tbase + TN > it.end) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int i = 0; i < 2; ++i)
            if (tbase + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
      }
      if (a.window > 0 && tbase < it.lo + 8) {   // per-row window start (only the tile holding lo .. lo + 7)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int tt = tbase + 8 * nt + 2 * t + i;
            if (tt < lb0) v0[2 * nt + i] = -INFINITY;
            if (tt < lb0 + 1) v1[2 * nt + i] = -INFINITY;
          }
      }
      float a0, a1;
      if (softmax_rows_f8<16, 0>(v0, v1, scale, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
        }
      }
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        pa[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
        pa[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
        pa[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
        pa[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
      }
      bar_named(1 + wg, 128);   // this warpgroup's Vt half is complete
      wg_fence();
      const uint64_t vd = vd0 + static_cast<uint64_t>((k & 1) * (64 >> 4));
      wg_pv8(o, pa[0], vd);
      wg_pv8(o, pa[1], vd + (32 >> 4));
      wg_commit();   // PV(k) completes under the next tile's QK
    }
    wg_wait<0>();
    SL_STAMP(7);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (mb && pass == pass0) b1_cl_wait();   // every peer's inbox mbarrier is initialized
    {   // this warpgroup's partial (slot rank x NWG + wg; rows rw, rw + 8; published max m - 8 (the FP8 P offset), l,
      // o / l in fp16) pushed into the inboxes of the CTAs merging those rows (row r: rank r >> lgr)
      constexpr float OFF = 8.f;
      const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
      const int self = b1_ctarank();
      const int k0 = ((self * NWG + wg) << lgr) + (rw & (rows - 1));
      const int k1 = ((self * NWG + wg) << lgr) + ((rw + 8) & (rows - 1));
      const int w0 = rw >> lgr, w1 = (rw + 8) >> lgr;
      if (t == 0) {
        sl_put4(smem, self, w0, C::PM + k0 * 4, m0 - OFF, mbar, mb);   // -inf stays -inf (empty slot)
        sl_put4(smem, self, w0, C::PL + k0 * 4, l0, mbar, mb);
        sl_put4(smem, self, w1, C::PM + k1 * 4, m1 - OFF, mbar, mb);
        sl_put4(smem, self, w1, C::PL + k1 * 4, l1, mbar, mb);
      }
      // Accumulator column n = 8nt + 2t + i is head dim 16 (nt >> 1) + 4t + 2i + (nt & 1) (b1_ver's mapping).
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        sl_put8(smem, self, w0, C::PART + (k0 * HD + 16 * c + 4 * t) * 2,
                make_uint2(pack_h2(o[8 * c] * i0, o[8 * c + 4] * i0), pack_h2(o[8 * c + 1] * i0, o[8 * c + 5] * i0)),
                mbar, mb);
        sl_put8(smem, self, w1, C::PART + (k1 * HD + 16 * c + 4 * t) * 2,
                make_uint2(pack_h2(o[8 * c + 2] * i1, o[8 * c + 6] * i1), pack_h2(o[8 * c + 3] * i1, o[8 * c + 7] * i1)),
                mbar, mb);
      }
    }
    if (!mb) b1_cl_arrive();
    const int gr = r0 + b1_fin_row<NT>(rows, tid);
    const uint4 g0 = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + (gr >> 3)) * sq +
                                                     10 * a.hkv * HD + (it.h0 * GQ + (gr & 7)) * HD + (tid & 7) * 8);
    if (mb) {
      __syncthreads();
      sl_mbar_wait(mbar, static_cast<uint32_t>(pass - pass0), a.err, a.timeout_ns);
    } else {
      b1_cl_wait();
    }
    SL_STAMP(8);
    sl_merge<NT, 8, C::PART, C::PM, C::PL>(a, it, r0, rows, a.ns * NWG, tid, qt, nkv,
                                            reinterpret_cast<float*>(smem + C::MS), smem, scale, vsv, g0, src, sq, live, mb);
    SL_STAMP(9);
    if (live && it.s == 0 && tid < 128)   // slice 0: the new tokens' cache rows
      *reinterpret_cast<uint2*>((nisv ? a.vc : a.kc) + locrow * rowb + it.h0 * HD + nsub * 8) =
          *reinterpret_cast<const uint2*>(nkv + (nisv ? 8 * HD : 0) + ni * HD + nsub * 8);
    if (!live) {   // the rehearsal: no CTA pushes its real partials until every CTA has merged from its inbox
      if (mb && tid == 0 && pass + 1 < pass_end) sl_mbar_rearm(mbar, mbytes);   // the real pass's phase
      b1_cl_arrive_relaxed();
      b1_cl_wait();
    }
  }
#ifdef OKCSL_LAB
  sl_stamps_flush(a, stm, tid, it.hit, units);
#endif
}

// lab: one thread stamps %globaltimer (the labs' marker in front of the qkv projection / the synthetic predecessor)
__global__ void sl_mark_kernel(long long* st, int slot) {
  if (threadIdx.x == 0) st[slot] = static_cast<long long>(b1_gtime());
}
// lab69: a probe launched in the layer right in front of the o projection (or the pooler) with that kernel's resident
// footprint (threads, registers via HEAVY, dynamic shared memory at launch): per CTA, st[2 c] = %globaltimer at entry
// (when such a CTA could become resident), st[2 c + 1] = when its PDL wait released. It triggers its own dependents at
// entry, so the real kernel follows it as it follows attention.
template <int NT, bool HEAVY>
__global__ void __launch_bounds__(NT, 1) sl_probe_kernel(long long* st) {
  const unsigned long long t0 = b1_gtime();
  constexpr int NX = HEAVY ? 52 : 1;
  float x[NX];
#pragma unroll
  for (int i = 0; i < NX; ++i) x[i] = static_cast<float>(threadIdx.x * (i + 1));
#pragma unroll
  for (int i = 0; i < NX; ++i) asm volatile("" : "+f"(x[i]));
  sl_pdl_trigger();
  sl_pdl_wait();
#pragma unroll
  for (int i = 0; i < NX; ++i) asm volatile("" : "+f"(x[i]));
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < NX; ++i) acc += x[i];
  if (threadIdx.x == 0) {
    st[2 * blockIdx.x] = static_cast<long long>(t0);
    st[2 * blockIdx.x + 1] = static_cast<long long>(b1_gtime()) + (acc == 1.2345e30f ? 1 : 0);
  }
}
// ================================================================================================================
// v43: register-resident K / V (sl_rdec_kernel q_len 1, sl_rver_kernel q_len 8). The layer measured the shared-memory
// kernels' CTAs entering only at the qkv projection's end: qkv's CTAs (128 threads x 61 registers, 2.6 KB) leave
// 24-32K registers per SM but only the small default shared-memory carveout. Here every K / V byte of a CTA's share
// goes straight from global memory into registers (plain coherent ld.global v4 / v2, before griddepcontrol.wait) in
// exactly the layout the m16n8k16 f16 MMAs consume, and shared memory holds only the queries, the new tokens, the
// merge inbox and the mbarrier (5.8-11 KB), so the CTAs can be resident beside qkv's and load during it.
//   QK^T: the head dimension is permuted (QK^T does not care): lane (g, t) holds dims 16 t .. 16 t + 15 of key token
//     g of each 8-token n tile (one 16-byte load per head), and the query A fragments read the same dims.
//   P V: lane (g, t) holds dims 8 g .. 8 g + 7 (one 8-byte load per head) of the two tokens 2 t, 2 t + 1 of each
//     8-token k step (decode) / 16-token k step halves (verify); the B fragments {V[2t][d], V[2t+1][d]} are byte
//     permutes of the two tokens' words, n tile j = dims 8 g + j, so the C fragment of a row holds dims 16 t .. +15.
//   Merge: the mbarrier push merge of v40 (always), into sl_merge_ns (no scratch: a row's <= 4 streams are one warp's
//     groups, added by shuffles).
// Decode: CTA (slice, KV-head pair, request), NW warps x TPW 32-token tiles (both heads, block-diagonal A as v38).
// Verify: CTA (slice, KV head, request), 4 warps = the head's 4 m16 tiles (rows 16 w .. : tokens 2 w, 2 w + 1 x 8 query
// heads), each over all TPW tiles of the slice (the share is loaded by every warp: L2 hits after the first).
// ================================================================================================================
template <int NW>
struct SlRDec {
  static constexpr int NT = NW * 32;
  static constexpr int Q8 = 0;                                // [16][64] E4M3 queries (natural dim order)
  static constexpr int NKV = Q8 + 16 * HD;                    // [k / v][2 heads][64] E4M3 new keys / values
  static constexpr int PART = NKV + 4 * HD;                   // inbox [ns x NW slots x rows][64] fp16 o / l
  static constexpr int PM = PART + NW * 16 * HD * 2;
  static constexpr int PL = PM + NW * 16 * 4;
  static constexpr int MISC = PL + NW * 16 * 4;               // the mbarrier, then SL_NSTAMP stamps
  static constexpr int SMEM = MISC + 64 + 8 * SL_NSTAMP;
};
struct SlRVer {
  static constexpr int NT = 128;
  static constexpr int Q8 = 0;                                // [rows <= 16][64] the merge rows' E4M3 queries
  static constexpr int NKV = Q8 + 16 * HD;                    // [k / v][8 tokens][64]
  static constexpr int PART = NKV + 2 * 8 * HD;               // inbox [ns slots x rows = 64][64] fp16
  static constexpr int PM = PART + 64 * HD * 2;
  static constexpr int PL = PM + 64 * 4;
  static constexpr int MISC = PL + 64 * 4;
  static constexpr int SMEM = MISC + 64 + 8 * SL_NSTAMP;
};

// The first-pass row of thread tid in sl_merge_ns (its gate is loaded by the caller, ahead of the inbox wait).
template <int NT>
__device__ __forceinline__ int sl_ns_row0(int rows, int tid) {
  constexpr int LGN = NT == 128 ? 4 : (NT == 256 ? 5 : 3);
  const int lgr = b1_lg2(rows), lgp = min(lgr, LGN), lgg = min(LGN - lgp, 2);
  return min((tid >> 3) >> lgg, (1 << lgp) - 1);
}

// sl_merge without scratch: P rows per pass, gpr <= 4 streams per row (the row's streams are consecutive groups of one
// warp: their sums add by shuffles), the stream sg == 0 finishes the row (all of the row's groups compute it, so the
// group shuffles stay converged). Groups past P x gpr (whole warps) idle. QLOC: q8 holds only the CTA's rows.
template <int NT, int L, int PART, int PM, int PL, bool QLOC>
__device__ void sl_merge_ns(const SlArgs& a, const SlItem& it, int r0, int rows, int nslot, int tid, const uint8_t* q8,
                            const uint8_t* nkv, const uint8_t* sbase, float scale, float vsv, uint4 g0,
                            const uint16_t* gsrc, long long gsq) {
  constexpr int LGN = NT == 128 ? 4 : (NT == 256 ? 5 : 3);
  const int grp = tid >> 3, l8 = tid & 7, d8 = l8 * 8;
  const int lgr = b1_lg2(rows);
  const int lgp = min(lgr, LGN), lgg = min(LGN - lgp, 2);
  const int P = 1 << lgp, gpr = 1 << lgg;
  const int ri = grp >> lgg, sg = grp & (gpr - 1);
  if (ri >= P) return;
  const float* im = reinterpret_cast<const float*>(sbase + PM);
  const float* il = reinterpret_cast<const float*>(sbase + PL);
  const uint8_t* io = sbase + PART + d8 * 2;
#pragma unroll 1
  for (int p0 = 0; p0 < rows; p0 += P) {
    const int lr = p0 + ri, pr = r0 + lr;
    int hh, j, qhead;
    sl_row<L>(it, pr, hh, j, qhead);
    const long long tok = static_cast<long long>(it.b) * L + j;
    uint4 graw = g0;
    if (p0 > 0) graw = *reinterpret_cast<const uint4*>(gsrc + tok * gsq + 10 * a.hkv * HD + qhead * HD + d8);
    float mx = -INFINITY;
#pragma unroll 2
    for (int s = l8; s < nslot; s += 8) mx = fmaxf(mx, im[(s << lgr) + lr]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const float mu = mx == -INFINITY ? 0.f : mx;
    float ls = 0.f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.f;
#pragma unroll 2
    for (int s = sg; s < nslot; s += gpr) {
      const int k = (s << lgr) + lr;
      const float w = il[k] * ex2(im[k] - mu);
      float v[8];
      b1_h8(*reinterpret_cast<const uint4*>(io + k * (HD * 2)), v);
      ls += w;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = fmaf(w, v[e], o[e]);
    }
    if (gpr >= 2) {
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] += __shfl_xor_sync(0xffffffffu, o[e], 8);
      ls += __shfl_xor_sync(0xffffffffu, ls, 8);
    }
    if (gpr >= 4) {
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] += __shfl_xor_sync(0xffffffffu, o[e], 16);
      ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    }
    float qf[8];
    b1_e4m3x8(*reinterpret_cast<const uint2*>(q8 + (QLOC ? (pr & (rows - 1)) * HD + d8 : sl_q8_off<L>(pr, d8))), qf);
    float mm = mx;
#pragma unroll 1
    for (int i = 0; i < L; ++i) {
      float kf[8], vf[8];
      b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nk_off<L>(hh, i) + d8), kf);
      b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nv_base<L>() + sl_nk_off<L>(hh, i) + d8), vf);
      float dd = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) dd = fmaf(qf[e], kf[e], dd);
      dd += __shfl_xor_sync(0xffffffffu, dd, 1);
      dd += __shfl_xor_sync(0xffffffffu, dd, 2);
      dd += __shfl_xor_sync(0xffffffffu, dd, 4);
      const float x = i <= j ? dd * scale : -INFINITY;
      const float mn = fmaxf(mm, x);
      const float u = mn == -INFINITY ? 0.f : mn;
      const float al = ex2(mm - u), w = ex2(x - u);
      ls = ls * al + w;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = o[e] * al + w * vf[e];
      mm = mn;
    }
    const float rl = __fdividef(vsv, ls);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      o[e] *= rl;
      ss += o[e] * o[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t gw[4] = {graw.x, graw.y, graw.z, graw.w};
    uint32_t yb[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
      yb[e] = sl_bf16x2(sl_gated(o[2 * e] * inv, bf16f(gw[e] & 0xffffu)), sl_gated(o[2 * e + 1] * inv, bf16f(gw[e] >> 16)));
    if (sg == 0)
      *reinterpret_cast<uint4*>(a.out + tok * (8 * a.hkv * HD) + qhead * HD + d8) = make_uint4(yb[0], yb[1], yb[2], yb[3]);
  }
}

// A cache row of token tt of the request's page table (pt entries: plain loads, a layer input).
template <bool P1>
__device__ __forceinline__ long long sl_rrow(const SlArgs& a, const int* ptb, int tt) {
  return P1 ? static_cast<long long>(ptb[tt]) : static_cast<long long>(ptb[tt / a.page]) * a.page + (tt % a.page);
}
__device__ __forceinline__ void sl_v_b(const uint2 va, const uint2 vb, uint32_t (&b)[8]) {
  // {V[token a][8 g + j], V[token b][8 g + j]} as f16x2, j = 0 .. 7 (the B fragment's k pair for n tile j)
  sl_e4m3x4_h2(__byte_perm(va.x, vb.x, 0x5140), b[0], b[1]);
  sl_e4m3x4_h2(__byte_perm(va.x, vb.x, 0x7362), b[2], b[3]);
  sl_e4m3x4_h2(__byte_perm(va.y, vb.y, 0x5140), b[4], b[5]);
  sl_e4m3x4_h2(__byte_perm(va.y, vb.y, 0x7362), b[6], b[7]);
}
__device__ __forceinline__ uint32_t sl_w4(const uint4 v, int s) { return s == 0 ? v.x : (s == 1 ? v.y : (s == 2 ? v.z : v.w)); }

// ---- q_len 1
template <int NW, int TPW, bool P1, bool RT = false, bool PRE = false>
__global__ void __launch_bounds__(NW * 32, 1) sl_rdec_kernel(const __grid_constant__ SlArgs a) {
  using C = SlRDec<NW>;
  constexpr int NT = C::NT, TW = 32;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* q8 = smem + C::Q8;
  uint8_t* nkv = smem + C::NKV;
#ifdef OKCSL_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < SL_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#endif
  if (!(a.mode & SLM_TRIG_WAIT)) sl_pdl_trigger();
  SlItem it = sl_predict(a, blockIdx.z, 2 * blockIdx.y, blockIdx.x);
  sl_resolve<TW>(a, it, a.seq_lens[it.b]);
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  const int ntl = it.end > it.start ? (it.end - it.start + TW - 1) / TW : 0;
  const int nmine = min(TPW, ntl > warp ? (ntl - warp + NW - 1) / NW : 0);
  const float4 fr = sl_freq4(a.freq, tid);
  SL_STAMP(2);
  RtReg rtr{};   // f57 RT: the thread's pairs' cos / sin at seq (q_len 1: every piece's position)
  if constexpr (RT) {
    if (a.freq != nullptr) rtr = rt_reg(static_cast<float>(it.seq), fr);
  }
  F57_MARK((RT ? 1 : 0) + (PRE ? 2 : 0));
  constexpr int inb = PRE ? (C::SMEM + 127) / 128 * 128 : 0;   // f57 PRE: the inbox past the layout
  // The share into registers: kr[k][nt][h] = token 8 nt + g of tile k, head h0 + h, dims 16 t .. 16 t + 15;
  // vr[k][kk][e][h] = token 8 kk + 2 t + e, head h0 + h, dims 8 g .. 8 g + 7. Absent tokens: zeros (finite).
  uint4 kr[TPW][4][2];
  uint2 vr[TPW][4][2][2];
  {
    long long krow[TPW][4], vrow[TPW][4][2];
#pragma unroll
    for (int k = 0; k < TPW; ++k) {
      const int t0 = it.start + (warp + NW * k) * TW;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tt = t0 + 8 * nt + g;
        krow[k][nt] = (k < nmine && tt < it.end) ? sl_rrow<P1>(a, ptb, tt) : -1;
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tt = t0 + 8 * kk + 2 * t + e;
          vrow[k][kk][e] = (k < nmine && tt < it.end) ? sl_rrow<P1>(a, ptb, tt) : -1;
        }
    }
    const uint8_t* kb = a.kc + it.h0 * HD;
    const uint8_t* vb = a.vc + it.h0 * HD;
#pragma unroll
    for (int k = 0; k < TPW; ++k) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          kr[k][nt][h] = krow[k][nt] >= 0 ? *reinterpret_cast<const uint4*>(kb + krow[k][nt] * rowb + h * HD + 16 * t)
                                          : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            vr[k][kk][e][h] = vrow[k][kk][e] >= 0
                                  ? *reinterpret_cast<const uint2*>(vb + vrow[k][kk][e] * rowb + h * HD + 8 * g)
                                  : make_uint2(0u, 0u);
    }
  }
  const long long locrow = (warp == 0 && it.s == 0) ? a.loc[it.b] : 0;
  const uint32_t mbar = su32(smem + C::MISC);
  const uint32_t mbytes = static_cast<uint32_t>((a.ns - 1) * (PRE ? 1 : NW) * (16 >> b1_lg2(a.ns)) * (HD * 2 + 8));   // f57 PRE: one slot per CTA
  if (tid == 0) sl_mbar_init(mbar, mbytes);
  b1_cl_arrive_relaxed();
  SL_STAMP(3);
#ifdef OKCSL_LAB
  if (a.mode & SLM_PROBE) {   // the share landed: a use of every loaded register
    uint32_t acc = 0u;
#pragma unroll
    for (int k = 0; k < TPW; ++k)
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          acc ^= kr[k][i][h].x ^ kr[k][i][h].w ^ vr[k][i][0][h].x ^ vr[k][i][1][h].y;
          acc ^= kr[k][i][h].y ^ kr[k][i][h].z ^ vr[k][i][0][h].y ^ vr[k][i][1][h].x;
        }
    if (acc == 0x9e3779b9u && a.mode == -1) stm[15] = acc;   // never true (mode is never -1): keeps the use
    __syncthreads();
    SL_STAMP(10);
  }
#endif
  const int lgns = b1_lg2(a.ns), lgr = 4 - lgns;
  const int rows = 16 >> lgns, r0 = b1_ctarank() * rows;
  const float scale = a.scale_log2 * ksv;
  SL_STAMP(4);
  sl_pdl_wait();
  if (a.mode & SLM_TRIG_WAIT) sl_pdl_trigger();
  SL_STAMP(5);
  const uint16_t* src = a.qkv;
  const long long sq = a.sq;
  const long long tokb = static_cast<long long>(it.b) * sq;
  constexpr int QPER = 128 / NT;   // query pieces (16 rows x 8) per thread
  uint4 qraw[QPER];
#pragma unroll
  for (int u = 0; u < QPER; ++u) {
    const int f = tid + NT * u, rq = f >> 3, subq = f & 7;
    qraw[u] = *reinterpret_cast<const uint4*>(src + tokb + ((it.h0 + (rq >> 3)) * GQ + (rq & 7)) * HD + subq * 8);
  }
  const bool isv = lane >= 16;
  const int nhh = (lane >> 3) & 1, nsub = lane & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u);
  if (warp == 0)
    kraw = *reinterpret_cast<const uint4*>(src + tokb + (8 * a.hkv + (isv ? a.hkv : 0) + it.h0 + nhh) * HD + nsub * 8);
#pragma unroll
  for (int u = 0; u < QPER; ++u) {   // queries: RMSNorm, RoPE at seq, E4M3 -> q8 [16][64]
    const int f = tid + NT * u, rq = f >> 3, subq = f & 7;
    float x[8];
    sl_bf8(qraw[u], x);
    const float inv = sl_rms_inv8(x);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= inv;
    if (a.freq != nullptr) {   // f57 RT: the registers' cos / sin
        if constexpr (RT) rt_apply(x, rtr.c, rtr.s); else b1_rope8(x, static_cast<float>(it.seq), fr);
      }
    *reinterpret_cast<uint2*>(q8 + rq * HD + subq * 8) = sl_e4m3x8(x);
  }
  if (warp == 0) {   // new key / value -> nkv
    float x[8];
    sl_bf8(kraw, x);
    const float inv = sl_rms_inv8(x);
    const float sc = isv ? 1.f / vsv : inv;
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= sc;
    if (!isv) {
      if (a.freq != nullptr) {   // f57 RT: the registers' cos / sin
        if constexpr (RT) rt_apply(x, rtr.c, rtr.s); else b1_rope8(x, static_cast<float>(it.seq), fr);
      }
      const float iks = 1.f / ksv;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= iks;
    }
    *reinterpret_cast<uint2*>(nkv + (isv ? 2 * HD : 0) + nhh * HD + nsub * 8) = sl_e4m3x8(x);
  }
  __syncthreads();
  SL_STAMP(6);
  // query A fragments, the permuted dims: k step (s, u) = dims 16 t + 4 s + 2 u + {0, 1} of each head
  uint32_t qh[4][2][2];
#pragma unroll
  for (int s4 = 0; s4 < 4; ++s4) {
    sl_e4m3x4_h2(lds(q8, g * 64 + 16 * t + 4 * s4), qh[s4][0][0], qh[s4][1][0]);
    sl_e4m3x4_h2(lds(q8, (8 + g) * 64 + 16 * t + 4 * s4), qh[s4][0][1], qh[s4][1][1]);
  }
  // o[j][c]: n tile j; c 0 / 1 row g dims 16 t + j / 16 t + 8 + j, c 2 / 3 row g + 8 (head h0 + 1)
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int k = 0; k < TPW; ++k) {
    if (k >= nmine) break;
    const int t0 = it.start + (warp + NW * k) * TW;
    float v0[8], v1[8];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) {
        uint32_t k0l, k0h, k1l, k1h;
        sl_e4m3x4_h2(sl_w4(kr[k][nt][0], s4), k0l, k0h);
        sl_e4m3x4_h2(sl_w4(kr[k][nt][1], s4), k1l, k1h);
        const uint32_t pa0[4] = {qh[s4][0][0], 0u, 0u, qh[s4][0][1]};
        const uint32_t pa1[4] = {qh[s4][1][0], 0u, 0u, qh[s4][1][1]};
        mma_f16(sc, pa0, k0l, k1l);
        mma_f16(sc, pa1, k0h, k1h);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[i] * scale;
        v1[2 * nt + i] = sc[2 + i] * scale;
      }
    }
    if (t0 + TW > it.end) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (t0 + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    float a0, a1;
    if (softmax_rows<8>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
      }
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {   // tokens 8 kk .. 8 kk + 7
      const uint32_t pa[4] = {pack_h2(v0[2 * kk], v0[2 * kk + 1]), 0u, 0u, pack_h2(v1[2 * kk], v1[2 * kk + 1])};
      uint32_t b0[8], b1[8];
      sl_v_b(vr[k][kk][0][0], vr[k][kk][1][0], b0);
      sl_v_b(vr[k][kk][0][1], vr[k][kk][1][1], b1);
#pragma unroll
      for (int j = 0; j < 8; ++j) mma_f16(o[j], pa, b0[j], b1[j]);
    }
  }
  SL_STAMP(7);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  b1_cl_wait();   // every peer's inbox mbarrier is initialized
  if constexpr (PRE) {   // f57: stage locally, one CTA barrier, combine over the warps, one push per row
    const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
    uint8_t* stg = smem + C::PART;
    float* pm_ = reinterpret_cast<float*>(smem + C::PM);
    float* pl_ = reinterpret_cast<float*>(smem + C::PL);
    const int s0 = (warp * 16 + g) * (HD * 2), s1 = (warp * 16 + 8 + g) * (HD * 2);
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      *reinterpret_cast<uint4*>(stg + s0 + (16 * t + 8 * c) * 2) =
          make_uint4(pack_h2(o[0][c] * i0, o[1][c] * i0), pack_h2(o[2][c] * i0, o[3][c] * i0),
                     pack_h2(o[4][c] * i0, o[5][c] * i0), pack_h2(o[6][c] * i0, o[7][c] * i0));
      *reinterpret_cast<uint4*>(stg + s1 + (16 * t + 8 * c) * 2) =
          make_uint4(pack_h2(o[0][2 + c] * i1, o[1][2 + c] * i1), pack_h2(o[2][2 + c] * i1, o[3][2 + c] * i1),
                     pack_h2(o[4][2 + c] * i1, o[5][2 + c] * i1), pack_h2(o[6][2 + c] * i1, o[7][2 + c] * i1));
    }
    if (t == 0) {
      pm_[warp * 16 + g] = m0;
      pl_[warp * 16 + g] = l0;
      pm_[warp * 16 + 8 + g] = m1;
      pl_[warp * 16 + 8 + g] = l1;
    }
    __syncthreads();
    sl_pre_push<NT, NW>(smem, C::PART, C::PM, C::PL, inb, tid, lgr, mbar, true);
  } else
  {   // this warp's partial: rows g (head h0) / g + 8 (head h0 + 1), dims 16 t .. 16 t + 15, pushed to their owners
    const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
    const int self = b1_ctarank();
    const int k0 = ((self * NW + warp) << lgr) + (g & (rows - 1));
    const int k1 = ((self * NW + warp) << lgr) + ((8 + g) & (rows - 1));
    const int w0 = g >> lgr, w1 = (8 + g) >> lgr;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      sl_put16(smem, self, w0, C::PART + k0 * (HD * 2) + (16 * t + 8 * c) * 2,
               make_uint4(pack_h2(o[0][c] * i0, o[1][c] * i0), pack_h2(o[2][c] * i0, o[3][c] * i0),
                          pack_h2(o[4][c] * i0, o[5][c] * i0), pack_h2(o[6][c] * i0, o[7][c] * i0)), mbar, true);
      sl_put16(smem, self, w1, C::PART + k1 * (HD * 2) + (16 * t + 8 * c) * 2,
               make_uint4(pack_h2(o[0][2 + c] * i1, o[1][2 + c] * i1), pack_h2(o[2][2 + c] * i1, o[3][2 + c] * i1),
                          pack_h2(o[4][2 + c] * i1, o[5][2 + c] * i1), pack_h2(o[6][2 + c] * i1, o[7][2 + c] * i1)),
               mbar, true);
    }
    if (t == 0) {
      sl_put4(smem, self, w0, C::PM + k0 * 4, m0, mbar, true);
      sl_put4(smem, self, w0, C::PL + k0 * 4, l0, mbar, true);
      sl_put4(smem, self, w1, C::PM + k1 * 4, m1, mbar, true);
      sl_put4(smem, self, w1, C::PL + k1 * 4, l1, mbar, true);
    }
  }
  const int gr = r0 + sl_ns_row0<NT>(rows, tid);
  const uint4 g0 = *reinterpret_cast<const uint4*>(src + tokb + 10 * a.hkv * HD +
                                                   ((it.h0 + (gr >> 3)) * GQ + (gr & 7)) * HD + (tid & 7) * 8);
  __syncthreads();
  sl_mbar_wait(mbar, 0u, a.err, a.timeout_ns);
  SL_STAMP(8);
  if constexpr (PRE)   // f57: ns slots (one per CTA) in the PRE inbox
    sl_merge_ns<NT, 1, 0, 16 * HD * 2, 16 * HD * 2 + 64, false>(a, it, r0, rows, a.ns, tid, q8, nkv, smem + inb,
                                                                scale, vsv, g0, src, sq);
  else
    sl_merge_ns<NT, 1, C::PART, C::PM, C::PL, false>(a, it, r0, rows, a.ns * NW, tid, q8, nkv, smem, scale, vsv, g0,
                                                      src, sq);
  SL_STAMP(9);
  if (it.s == 0 && warp == 0)   // slice 0: the new tokens' cache rows
    *reinterpret_cast<uint2*>((isv ? a.vc : a.kc) + locrow * rowb + (it.h0 + nhh) * HD + nsub * 8) =
        *reinterpret_cast<const uint2*>(nkv + (isv ? 2 * HD : 0) + nhh * HD + nsub * 8);
#ifdef OKCSL_LAB
  sl_stamps_flush(a, stm, tid, it.hit, nmine);
#endif
}

// ---- q_len 8
template <int TPW, bool P1>
__global__ void __launch_bounds__(128, 1) sl_rver_kernel(const __grid_constant__ SlArgs a) {
  using C = SlRVer;
  constexpr int NT = 128, TW = 32;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* q8 = smem + C::Q8;
  uint8_t* nkv = smem + C::NKV;
#ifdef OKCSL_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < SL_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#endif
  if (!(a.mode & SLM_TRIG_WAIT)) sl_pdl_trigger();
  SlItem it = sl_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  sl_resolve<TW>(a, it, a.seq_lens[it.b]);
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  const int ntl = it.end > it.start ? (it.end - it.start + TW - 1) / TW : 0;
  const int nmine = min(TPW, ntl);
  SL_STAMP(2);
  // kr[k][nt] = token 8 nt + g of tile k, dims 16 t .. + 15; vr[k][ks][hf][e] = token 16 ks + 8 hf + 2 t + e, dims 8 g ..
  uint4 kr[TPW][4];
  uint2 vr[TPW][2][2][2];
  {
    long long krow[TPW][4], vrow[TPW][2][2][2];
#pragma unroll
    for (int k = 0; k < TPW; ++k) {
      const int t0 = it.start + k * TW;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tt = t0 + 8 * nt + g;
        krow[k][nt] = (k < nmine && tt < it.end) ? sl_rrow<P1>(a, ptb, tt) : -1;
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int tt = t0 + 16 * ks + 8 * hf + 2 * t + e;
            vrow[k][ks][hf][e] = (k < nmine && tt < it.end) ? sl_rrow<P1>(a, ptb, tt) : -1;
          }
    }
    const uint8_t* kb = a.kc + it.h0 * HD;
    const uint8_t* vb = a.vc + it.h0 * HD;
#pragma unroll
    for (int k = 0; k < TPW; ++k) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        kr[k][nt] = krow[k][nt] >= 0 ? *reinterpret_cast<const uint4*>(kb + krow[k][nt] * rowb + 16 * t)
                                     : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            vr[k][ks][hf][e] = vrow[k][ks][hf][e] >= 0
                                   ? *reinterpret_cast<const uint2*>(vb + vrow[k][ks][hf][e] * rowb + 8 * g)
                                   : make_uint2(0u, 0u);
    }
  }
  const int fn = tid, nisv = fn >> 6, ni = (fn >> 3) & 7, nsub = fn & 7;   // this thread's new-token piece
  const long long locrow = it.s == 0 ? a.loc[static_cast<long long>(it.b) * 8 + ni] : 0;
  const uint32_t mbar = su32(smem + C::MISC);
  const int lgns = b1_lg2(a.ns), lgr = 6 - lgns;
  const int rows = 64 >> lgns, r0 = b1_ctarank() * rows;
  const uint32_t mbytes = static_cast<uint32_t>((a.ns - 1) * rows * (HD * 2 + 8));
  if (tid == 0) sl_mbar_init(mbar, mbytes);
  b1_cl_arrive_relaxed();
  SL_STAMP(3);
#ifdef OKCSL_LAB
  if (a.mode & SLM_PROBE) {
    uint32_t acc = 0u;
#pragma unroll
    for (int k = 0; k < TPW; ++k) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc ^= kr[k][i].x ^ kr[k][i].y ^ kr[k][i].z ^ kr[k][i].w;
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) acc ^= vr[k][i][h][0].x ^ vr[k][i][h][0].y ^ vr[k][i][h][1].x ^ vr[k][i][h][1].y;
    }
    if (acc == 0x9e3779b9u && a.mode == -1) stm[15] = acc;
    __syncthreads();
    SL_STAMP(10);
  }
#endif
  const float scale = a.scale_log2 * ksv;
  SL_STAMP(4);
  sl_pdl_wait();
  if (a.mode & SLM_TRIG_WAIT) sl_pdl_trigger();
  SL_STAMP(5);
  const uint16_t* src = a.qkv;
  const long long sq = a.sq;
  // this lane's query rows: rw = 16 warp + g (token 2 warp) and rw + 8 (token 2 warp + 1), head h0 GQ + g, dims 16 t ..
  const int rw = 16 * warp + g;
  uint4 qw[2][2];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int c = 0; c < 2; ++c)
      qw[r][c] = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + 2 * warp + r) * sq +
                                                 (it.h0 * GQ + g) * HD + 16 * t + 8 * c);
  const uint4 kraw = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + ni) * sq +
                                                     (8 * a.hkv + (nisv ? a.hkv : 0) + it.h0) * HD + nsub * 8);
  uint32_t qa[2][4];   // [row r][word s]: E4M3 dims 16 t + 4 s .. + 3 of row rw + 8 r
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float x[2][8];
    sl_bf8(qw[r][0], x[0]);
    sl_bf8(qw[r][1], x[1]);
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[c][e] * x[c][e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int e = 0; e < 8; ++e) x[c][e] *= inv;
      if (a.freq != nullptr)
        b1_rope8(x[c], static_cast<float>(it.seq + 2 * warp + r),
                 *reinterpret_cast<const float4*>(a.freq + (2 * t + c) * 4));
      const uint2 w = sl_e4m3x8(x[c]);
      qa[r][2 * c] = w.x;
      qa[r][2 * c + 1] = w.y;
    }
    const int row = rw + 8 * r;
    if ((row >> lgr) == b1_ctarank())   // a merge row of this CTA: its queries for the merge's new-token part
      *reinterpret_cast<uint4*>(q8 + (row & (rows - 1)) * HD + 16 * t) =
          make_uint4(qa[r][0], qa[r][1], qa[r][2], qa[r][3]);
  }
  {   // the head's new keys / values -> nkv
    float x[8];
    sl_bf8(kraw, x);
    const float inv = sl_rms_inv8(x);
    const float sc = nisv ? 1.f / vsv : inv;
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= sc;
    if (!nisv) {
      if (a.freq != nullptr) b1_rope8(x, static_cast<float>(it.seq + ni), sl_freq4(a.freq, tid));
      const float iks = 1.f / ksv;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] *= iks;
    }
    *reinterpret_cast<uint2*>(nkv + (nisv ? 8 * HD : 0) + ni * HD + nsub * 8) = sl_e4m3x8(x);
  }
  __syncthreads();
  SL_STAMP(6);
  uint32_t qf[4][4];   // A fragments per k step s: a0 / a2 row rw (dims +0,1 / +2,3), a1 / a3 row rw + 8
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    sl_e4m3x4_h2(qa[0][s], qf[s][0], qf[s][2]);
    sl_e4m3x4_h2(qa[1][s], qf[s][1], qf[s][3]);
  }
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int lb0 = it.seq + 2 * warp - a.window + 1;   // row rw's first attended position (rw + 8: + 1)
#pragma unroll
  for (int k = 0; k < TPW; ++k) {
    if (k >= nmine) break;
    const int t0 = it.start + k * TW;
    float v0[8], v1[8];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t bl, bh;
        sl_e4m3x4_h2(sl_w4(kr[k][nt], s), bl, bh);
        mma_f16(sc, qf[s], bl, bh);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[i] * scale;
        v1[2 * nt + i] = sc[2 + i] * scale;
      }
    }
    const bool lowb = a.window > 0 && t0 < lb0 + 1;
    if (t0 + TW > it.end || lowb) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tt = t0 + 8 * nt + 2 * t + i;
          if (tt >= it.end || (a.window > 0 && tt < lb0)) v0[2 * nt + i] = -INFINITY;
          if (tt >= it.end || (a.window > 0 && tt < lb0 + 1)) v1[2 * nt + i] = -INFINITY;
        }
    }
    float a0, a1;
    if (softmax_rows<8>(v0, v1, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
      }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {   // tokens 16 ks .. 16 ks + 15
      const uint32_t pa[4] = {pack_h2(v0[4 * ks], v0[4 * ks + 1]), pack_h2(v1[4 * ks], v1[4 * ks + 1]),
                              pack_h2(v0[4 * ks + 2], v0[4 * ks + 3]), pack_h2(v1[4 * ks + 2], v1[4 * ks + 3])};
      uint32_t b0[8], b1[8];
      sl_v_b(vr[k][ks][0][0], vr[k][ks][0][1], b0);
      sl_v_b(vr[k][ks][1][0], vr[k][ks][1][1], b1);
#pragma unroll
      for (int j = 0; j < 8; ++j) mma_f16(o[j], pa, b0[j], b1[j]);
    }
  }
  SL_STAMP(7);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  b1_cl_wait();
  {   // the CTA's partial of rows rw / rw + 8 (one slot per CTA), dims 16 t .. 16 t + 15, pushed to their owners
    const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
    const int self = b1_ctarank();
    const int k0 = (self << lgr) + (rw & (rows - 1));
    const int k1 = (self << lgr) + ((rw + 8) & (rows - 1));
    const int w0 = rw >> lgr, w1 = (rw + 8) >> lgr;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      sl_put16(smem, self, w0, C::PART + k0 * (HD * 2) + (16 * t + 8 * c) * 2,
               make_uint4(pack_h2(o[0][c] * i0, o[1][c] * i0), pack_h2(o[2][c] * i0, o[3][c] * i0),
                          pack_h2(o[4][c] * i0, o[5][c] * i0), pack_h2(o[6][c] * i0, o[7][c] * i0)), mbar, true);
      sl_put16(smem, self, w1, C::PART + k1 * (HD * 2) + (16 * t + 8 * c) * 2,
               make_uint4(pack_h2(o[0][2 + c] * i1, o[1][2 + c] * i1), pack_h2(o[2][2 + c] * i1, o[3][2 + c] * i1),
                          pack_h2(o[4][2 + c] * i1, o[5][2 + c] * i1), pack_h2(o[6][2 + c] * i1, o[7][2 + c] * i1)),
               mbar, true);
    }
    if (t == 0) {
      sl_put4(smem, self, w0, C::PM + k0 * 4, m0, mbar, true);
      sl_put4(smem, self, w0, C::PL + k0 * 4, l0, mbar, true);
      sl_put4(smem, self, w1, C::PM + k1 * 4, m1, mbar, true);
      sl_put4(smem, self, w1, C::PL + k1 * 4, l1, mbar, true);
    }
  }
  const int gr = r0 + sl_ns_row0<NT>(rows, tid);
  const uint4 g0 = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + (gr >> 3)) * sq +
                                                   10 * a.hkv * HD + (it.h0 * GQ + (gr & 7)) * HD + (tid & 7) * 8);
  __syncthreads();
  sl_mbar_wait(mbar, 0u, a.err, a.timeout_ns);
  SL_STAMP(8);
  sl_merge_ns<NT, 8, C::PART, C::PM, C::PL, true>(a, it, r0, rows, a.ns, tid, q8, nkv, smem, scale, vsv, g0, src, sq);
  SL_STAMP(9);
  if (it.s == 0)   // slice 0: the new tokens' cache rows
    *reinterpret_cast<uint2*>((nisv ? a.vc : a.kc) + locrow * rowb + it.h0 * HD + nsub * 8) =
        *reinterpret_cast<const uint2*>(nkv + (nisv ? 8 * HD : 0) + ni * HD + nsub * 8);
#ifdef OKCSL_LAB
  sl_stamps_flush(a, stm, tid, it.hit, nmine);
#endif
}

// ================================================================================================================
// v40: sl_l2pf_kernel, launched at the very start of the layer on the side stream (concurrently with the qkv
// projection): every K / V row of the attention's window (sliding: the last window - 1 cached positions of every
// request; batch-1 full: up to `span` positions) is requested into L2 (prefetch.global.L2 per 128-byte line; plain
// L2 priority, so the judge's flush between replays evicts them as any line). It reads seq_lens and the page-table
// entries (so they are L2-resident too). Nothing is written but its lab stamps. ANCHOR: the kernel carries the
// maximum-shared carveout preference (and optionally anchor_smem of dynamic shared memory, which forces that
// configuration), and holds its CTAs for hold_ns: an SM configured by it keeps that split while the projection's CTAs
// land beside it, so attention's CTAs (47+ KB of shared memory) can join the SM during the projection.
// ================================================================================================================
struct SlPfArgs {
  const int* seq_lens;
  const int* pt;
  long long spt;
  int page;
  const uint8_t* kc;
  const uint8_t* vc;
  int rowb;              // bytes of one cache row (hkv x 64)
  int B, span, window, capl;
  long long hold_ns;
  long long* stamps;     // lab: [grid] end times, or null
};
template <bool PREF>
__global__ void __launch_bounds__(256) sl_l2pf_kernel(const __grid_constant__ SlPfArgs a) {
  const unsigned long long t0 = b1_gtime();
  sl_pdl_trigger();
  const int n = a.B * a.span;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const int b = i / a.span, tr = i - b * a.span;
    const int seq = min(a.seq_lens[b], a.capl);
    const int lo = a.window > 0 ? max(seq - a.window + 1, 0) : max(seq - a.span, 0);
    const int tt = lo + tr;
    if (tt >= seq) continue;
    const int* pb = a.pt + static_cast<long long>(b) * a.spt;
    const long long row = a.page == 1 ? static_cast<long long>(pb[tt])
                                      : static_cast<long long>(pb[tt / a.page]) * a.page + (tt % a.page);
    for (int k = 0; k < a.rowb; k += 128) {   // per-lane line prefetches (the bulk form serializes a warp's lanes)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a.kc + row * a.rowb + k) : "memory");
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a.vc + row * a.rowb + k) : "memory");
    }
  }
  if (a.hold_ns > 0)
    while (static_cast<long long>(b1_gtime() - t0) < a.hold_ns) __nanosleep(256);
  if (a.stamps != nullptr && threadIdx.x == 0) a.stamps[blockIdx.x] = static_cast<long long>(b1_gtime());
}

// lab: a synthetic predecessor (bench_v38): triggers its dependents at entry, then sleeps until ns have passed.
// HEAVY: like the qkv projection's register-direct CTAs at <= 8 tokens (128 threads, ~64 registers kept live, no
// shared-memory carveout preference: the driver picks the SM's split); light: few registers, maximum shared carveout.
template <bool HEAVY>
__global__ void __launch_bounds__(128) sl_spin_kernel(long long ns, float* sink) {
  sl_pdl_trigger();
  constexpr int NX = HEAVY ? 52 : 1;
  float x[NX];
#pragma unroll
  for (int i = 0; i < NX; ++i) x[i] = static_cast<float>(threadIdx.x * (i + 1));
  const unsigned long long t0 = b1_gtime();
  while (static_cast<long long>(b1_gtime() - t0) < ns) {
    __nanosleep(200);
#pragma unroll
    for (int i = 0; i < NX; ++i) asm volatile("" : "+f"(x[i]));
  }
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < NX; ++i) acc += x[i];
  if (ns < 0) sink[threadIdx.x] = acc;   // never taken: keeps the NX values live (registers) through the sleep
}

// v93: lean-post sl_ver for v1s's route (lp_lab mreg_qu = LP 24, whole-layer PASS at v1s; attn_sl selects it)

// ================================================================================================================
// lean-post sl_ver (lp_cuda.py): see sl_ver_kernel; LP bits as LP_* below. q_len 8, NWG 1, the MBAR merge, no
// rehearsal; rows = 64 / ns per CTA (MREG: ns 16, 4 rows).
// ================================================================================================================
constexpr int LP_QTMA = 1, LP_NKVLATE = 2, LP_NEWPRE = 4, LP_MREG = 8, LP_QUNROLL = 16;
struct LpVer {
  using C = SlVer<1>;
  // QTMA staging past the K / V stages: [8 tokens][8 heads x 64] bf16 q, [8][64] k, [8][64] v (bytes 0, 8192, 9216)
  __host__ __device__ static constexpr int qs_off(int tpw) { return C::kv_off(tpw) + tpw * 16384; }
  __host__ __device__ static constexpr int smem(int tpw) { return qs_off(tpw) + 10240 + 1024; }   // + align slack
};

__device__ __forceinline__ void lp_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

// One 8-dim piece of a q row: RMSNorm, RoPE (table position p), E4M3 -> the SW128 staged queries
__device__ __forceinline__ void lp_q_piece(uint4 raw, int r, int sub, const float2* rtab, bool rope, uint8_t* qt) {
  float x[8];
  sl_bf8(raw, x);
  const float inv = sl_rms_inv8(x);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= inv;
  if (rope) rt_apply_tab(x, rtab, r >> 3, sub);
  *reinterpret_cast<uint2*>(qt + sl_q8_off<8>(r, sub * 8)) = sl_e4m3x8(x);
}

// The new key / value piece of thread fn (fn < 128): k: RMSNorm, RoPE at seq + ni, x 1 / k_scale; v: x 1 / v_scale
__device__ __forceinline__ void lp_nkv_piece(uint4 raw, int nisv, int ni, int nsub, const float2* rtab, bool rope,
                                             float ksv, float vsv, uint8_t* nkv) {
  float x[8];
  sl_bf8(raw, x);
  const float inv = sl_rms_inv8(x);
  const float sc = nisv ? 1.f / vsv : inv;
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= sc;
  if (!nisv) {
    if (rope) rt_apply_tab(x, rtab, ni, nsub);
    const float iks = 1.f / ksv;
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= iks;
  }
  *reinterpret_cast<uint2*>(nkv + (nisv ? 8 * HD : 0) + ni * HD + nsub * 8) = sl_e4m3x8(x);
}

// Row pr's (token j) new-token partial over its 8-lane group, dims d8 ..: scores against the 8 new keys (causal i <= j),
// its own max mn (log2 domain, scale included), sum ln and unnormalized o (as sl_merge's PNEW terms).
__device__ __forceinline__ void lp_newtok(const uint8_t* q8, const uint8_t* nkv, int pr, int j, int d8, float scale,
                                          float& mn, float& ln, float (&on)[8]) {
  float qf[8];
  b1_e4m3x8(*reinterpret_cast<const uint2*>(q8 + sl_q8_off<8>(pr, d8)), qf);
  float xs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float kf[8];
    b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nk_off<8>(0, i) + d8), kf);
    float dd = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) dd = fmaf(qf[e], kf[e], dd);
    dd += __shfl_xor_sync(0xffffffffu, dd, 1);
    dd += __shfl_xor_sync(0xffffffffu, dd, 2);
    dd += __shfl_xor_sync(0xffffffffu, dd, 4);
    xs[i] = i <= j ? dd * scale : -INFINITY;
  }
  mn = xs[0];   // token 0 is always attended: finite
#pragma unroll
  for (int i = 1; i < 8; ++i) mn = fmaxf(mn, xs[i]);
  ln = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) on[e] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float w = ex2(xs[i] - mn);
    float vf[8];
    b1_e4m3x8(*reinterpret_cast<const uint2*>(nkv + sl_nv_base<8>() + sl_nk_off<8>(0, i) + d8), vf);
    ln += w;
#pragma unroll
    for (int e = 0; e < 8; ++e) on[e] = fmaf(w, vf[e], on[e]);
  }
}

template <bool P1, int LP>
__global__ void __launch_bounds__(128, 4) lp_ver_kernel(const __grid_constant__ SlArgs a) {
  using C = SlVer<1>;
  constexpr int NT = C::NT;
  constexpr bool QTMA = (LP & LP_QTMA) != 0, NKVLATE = (LP & LP_NKVLATE) != 0, MREG = (LP & LP_MREG) != 0;
  constexpr bool NEWPRE = MREG && (LP & LP_NEWPRE) != 0, QUNROLL = QTMA || (LP & LP_QUNROLL) != 0;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wl = warp;
  const int tpw = a.tpw;
  int* idx = reinterpret_cast<int*>(smem + C::IDX);
  uint8_t* kv = smem + C::kv_off(tpw);
  uint8_t* qt = smem + C::QT;
  uint8_t* vt = smem + C::VT;
  uint8_t* nkv = smem + C::NKV;
  uint8_t* qs = smem + LpVer::qs_off(tpw);
#ifdef OKCSL_LAB
  long long* stm = a.stamps != nullptr ? reinterpret_cast<long long*>(smem + C::MISC + 64) : nullptr;
  if (stm != nullptr && tid == 0) {
    for (int k = 0; k < SL_NSTAMP; ++k) stm[k] = 0;
    stm[0] = static_cast<long long>(b1_gtime());
    stm[1] = clock64();
  }
#endif
  if (!(a.mode & SLM_TRIG_WAIT)) sl_pdl_trigger();
  const uint32_t qbar = su32(smem + C::MISC + 8);   // QTMA: the q / new-k, v bytes
  if (QTMA && tid == 0) sl_mbar_init(qbar, 10240u);

  SlItem it = sl_predict(a, blockIdx.z, blockIdx.y, blockIdx.x);
  const int seq_in = a.seq_lens[it.b];
  const float ksv = a.ksp[0], vsv = a.vsp[0];
  const int* ptb = a.pt + static_cast<long long>(it.b) * a.spt;
  const long long rowb = static_cast<long long>(a.hkv) * HD;
  int ntiles = 0, units = 0;
  auto set_tiles = [&]() {
    ntiles = it.end > it.start ? min((it.end - it.start + TN - 1) / TN, 2 * tpw) : 0;
    units = ntiles;
  };
  auto issue_idx = [&]() {   // every tile's page-table entries (the CTA's threads cooperatively)
#pragma unroll 1
    for (int f = tid; f < 2 * tpw * TN; f += NT) {
      const int tt = it.start + f;
      const bool ok = (f < ntiles * TN) && (tt < it.end);
      cp4(su32(idx + f), ok ? (P1 ? ptb + tt : ptb + tt / a.page) : ptb, ok ? 4u : 0u);
    }
  };
  const int ctok = tid >> 1, cc0 = (tid & 1) * 2;
  const uint8_t* kcol = a.kc + it.h0 * HD + cc0 * 16;
  const uint8_t* vcol = a.vc + it.h0 * HD + cc0 * 16;
  auto issue_tile = [&](int ti) {
    const int* ix = idx + ti * TN;
    const int tt = it.start + ti * TN + ctok;
    const bool ok = tt < it.end;
    const long long row = P1 ? static_cast<long long>(ix[ctok]) : static_cast<long long>(ix[ctok]) * a.page + (tt % a.page);
    const long long off = ok ? row * rowb : 0;
    const uint32_t st = su32(kv + (ti >> 1) * 16384) + ctok * 128;
    const int hf = ti & 1;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const uint32_t dst = st + ((((4 * hf + cc0 + e)) ^ (ctok & 7)) << 4);
      cp16(dst, kcol + off + 16 * e, ok ? 16u : 0u);
      cp16(dst + 8192, vcol + off + 16 * e, ok ? 16u : 0u);
    }
  };

  set_tiles();
  issue_idx();
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  sl_resolve<TN>(a, it, seq_in);
  set_tiles();
  if (!it.hit) {
    issue_idx();
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  SL_STAMP(2);
  float2* rtab = reinterpret_cast<float2*>(smem + C::MS);
#pragma unroll 1
  for (int k = 0; k < units; ++k) {   // every K / V row of the slice, before the PDL wait (one group per tile)
    issue_tile(k);
    cp_commit();
  }
  const int fn = tid & 127, nisv = fn >> 6, ni = (fn >> 3) & 7, nsub = fn & 7;   // this thread's new-token piece
  const long long locrow = (it.s == 0) ? a.loc[static_cast<long long>(it.b) * 8 + ni] : 0;
  const uint32_t mbar = su32(smem + C::MISC);
  const uint32_t mbytes = static_cast<uint32_t>((a.ns - 1) * (64 >> b1_lg2(a.ns)) * (HD * 2 + 8));
  if (tid == 0) sl_mbar_init(mbar, mbytes);
  b1_cl_arrive_relaxed();
  SL_STAMP(3);

  const int lgns = b1_lg2(a.ns), lgr = 6 - lgns;
  const int rows = 64 >> lgns, r0 = b1_ctarank() * rows;
  const float scale = a.scale_log2 * ksv;
  const uint64_t qd = gdesc(su32(qt), 1024);
  const uint64_t vd0 = gdesc(su32(vt), 1024);
  const int prow = 16 * wl + (lane & 15);
  const uint32_t sdst = su32(vt) + prow * 128;
  const int rw = 16 * wl + g;
  const bool rope = a.freq != nullptr;
  if (rope) rt_build(rtab, a.freq, it.seq, 8, tid, NT);   // before the wait (the merge scratch: MREG never writes it)
  __syncthreads();
  SL_STAMP(4);
  sl_pdl_wait();
  if (a.mode & SLM_TRIG_WAIT) sl_pdl_trigger();
  SL_STAMP(5);
  const uint16_t* src = a.qkv;
  const long long sq = a.sq;
  constexpr int QPER = 512 / NT;
  uint4 qraw[QPER];
  uint4 kraw;
  if constexpr (QTMA) {
    if (tid == 0) {
#pragma unroll 1
      for (int tk = 0; tk < 8; ++tk) {
        const uint16_t* row = src + (static_cast<long long>(it.b) * 8 + tk) * sq;
        lp_bulk(su32(qs) + tk * 1024, row + it.h0 * GQ * HD, 1024u, qbar);
        lp_bulk(su32(qs) + 8192 + tk * 128, row + (8 * a.hkv + it.h0) * HD, 128u, qbar);
        lp_bulk(su32(qs) + 9216 + tk * 128, row + (9 * a.hkv + it.h0) * HD, 128u, qbar);
      }
    }
    sl_mbar_wait(qbar, 0u, a.err, a.timeout_ns);
#pragma unroll
    for (int k = 0; k < QPER; ++k) qraw[k] = *reinterpret_cast<const uint4*>(qs + (tid + NT * k) * 16);
    kraw = *reinterpret_cast<const uint4*>(qs + 8192 + fn * 16);
  } else {
#pragma unroll
    for (int k = 0; k < QPER; ++k) {
      const int f = tid + NT * k, r = f >> 3, sub = f & 7;
      qraw[k] = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + (r >> 3)) * sq +
                                                (it.h0 * GQ + (r & 7)) * HD + sub * 8);
    }
    kraw = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + ni) * sq +
                                           (8 * a.hkv + (nisv ? a.hkv : 0) + it.h0) * HD + nsub * 8);
  }
  if constexpr (QUNROLL) {
#pragma unroll
    for (int k = 0; k < QPER; ++k) {
      const int f = tid + NT * k;
      lp_q_piece(qraw[k], f >> 3, f & 7, rtab, rope, qt);
    }
  } else {
#pragma unroll 1
    for (int k = 0; k < QPER; ++k) {   // rolled as production: one copy of the RoPE code, the raw loads by selects
      uint4 cur = qraw[0];
#pragma unroll
      for (int u = 1; u < QPER; ++u)
        if (k == u) cur = qraw[u];
      const int f = tid + NT * k;
      lp_q_piece(cur, f >> 3, f & 7, rtab, rope, qt);
    }
  }
  if constexpr (!NKVLATE) lp_nkv_piece(kraw, nisv, ni, nsub, rtab, rope, ksv, vsv, nkv);
  fence_async_smem();   // qt is read by wgmma (the async proxy)
  __syncthreads();
  SL_STAMP(6);
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  uint32_t pa[2][4];
  const int lb0 = it.seq + 2 * wl - a.window + 1;
#pragma unroll 1
  for (int k = 0; k < units; ++k) {
    const int ti = k, hf = ti & 1;
    sl_cp_wait(units - 1 - k);
    fence_async_smem();
    bar_named(3, 128);
    const uint8_t* stg = kv + (ti >> 1) * 16384;
    const uint32_t Vs = su32(stg + 8192);
    float sc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sc[i] = 0.f;
    const uint64_t kd = gdesc(su32(stg) + 64 * hf, 1024);
    wg_fence();
    wg_qk(sc, qd, kd, 0);
    wg_qk(sc, qd + 2, kd + 2, 1);
    wg_commit();
    {
      const uint32_t lsrc = static_cast<uint32_t>(lane * 128 + (((4 * hf + wl) ^ (lane & 7)) << 4));
      uint32_t ra[4], rb[4];
      ldsm_x4_tm(ra, Vs + lsrc);
      ldsm_x4_tm(rb, Vs + lsrc + 32 * 128);
      const int cb = 4 * (k & 1) + (lane >> 4);
      stsm_x4(sdst + (((cb + 0) ^ (lane & 7)) << 4), __byte_perm(ra[0], ra[1], 0x6420), __byte_perm(ra[0], ra[1], 0x7531),
              __byte_perm(ra[2], ra[3], 0x6420), __byte_perm(ra[2], ra[3], 0x7531));
      stsm_x4(sdst + (((cb + 2) ^ (lane & 7)) << 4), __byte_perm(rb[0], rb[1], 0x6420), __byte_perm(rb[0], rb[1], 0x7531),
              __byte_perm(rb[2], rb[3], 0x6420), __byte_perm(rb[2], rb[3], 0x7531));
      fence_async_smem();
    }
    wg_wait<0>();
    const int tbase = it.start + ti * TN;
    float v0[16], v1[16];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        v0[2 * nt + i] = sc[4 * nt + i];
        v1[2 * nt + i] = sc[4 * nt + 2 + i];
      }
    if (tbase + TN > it.end) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (tbase + 8 * nt + 2 * t + i >= it.end) v0[2 * nt + i] = v1[2 * nt + i] = -INFINITY;
    }
    if (a.window > 0 && tbase < it.lo + 8) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tt = tbase + 8 * nt + 2 * t + i;
          if (tt < lb0) v0[2 * nt + i] = -INFINITY;
          if (tt < lb0 + 1) v1[2 * nt + i] = -INFINITY;
        }
    }
    float a0, a1;
    if (softmax_rows_f8<16, 0>(v0, v1, scale, m0, m1, l0, l1, a0, a1)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        o[4 * nt] *= a0; o[4 * nt + 1] *= a0; o[4 * nt + 2] *= a1; o[4 * nt + 3] *= a1;
      }
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      pa[kb][0] = f4_e4m3(v0[8 * kb], v0[8 * kb + 1], v0[8 * kb + 2], v0[8 * kb + 3]);
      pa[kb][1] = f4_e4m3(v1[8 * kb], v1[8 * kb + 1], v1[8 * kb + 2], v1[8 * kb + 3]);
      pa[kb][2] = f4_e4m3(v0[8 * kb + 4], v0[8 * kb + 5], v0[8 * kb + 6], v0[8 * kb + 7]);
      pa[kb][3] = f4_e4m3(v1[8 * kb + 4], v1[8 * kb + 5], v1[8 * kb + 6], v1[8 * kb + 7]);
    }
    bar_named(1, 128);
    wg_fence();
    const uint64_t vd = vd0 + static_cast<uint64_t>((k & 1) * (64 >> 4));
    wg_pv8(o, pa[0], vd);
    wg_pv8(o, pa[1], vd + (32 >> 4));
    wg_commit();
  }
  wg_wait<0>();
  SL_STAMP(7);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  b1_cl_wait();   // every peer's inbox mbarrier is initialized
  {   // production's push: slot = rank; rows rw, rw + 8; published max m - 8, l, o / l fp16
    constexpr float OFF = 8.f;
    const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
    const int self = b1_ctarank();
    const int k0 = (self << lgr) + (rw & (rows - 1));
    const int k1 = (self << lgr) + ((rw + 8) & (rows - 1));
    const int w0 = rw >> lgr, w1 = (rw + 8) >> lgr;
    if (t == 0) {
      sl_put4(smem, self, w0, C::PM + k0 * 4, m0 - OFF, mbar, true);
      sl_put4(smem, self, w0, C::PL + k0 * 4, l0, mbar, true);
      sl_put4(smem, self, w1, C::PM + k1 * 4, m1 - OFF, mbar, true);
      sl_put4(smem, self, w1, C::PL + k1 * 4, l1, mbar, true);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      sl_put8(smem, self, w0, C::PART + (k0 * HD + 16 * c + 4 * t) * 2,
              make_uint2(pack_h2(o[8 * c] * i0, o[8 * c + 4] * i0), pack_h2(o[8 * c + 1] * i0, o[8 * c + 5] * i0)),
              mbar, true);
      sl_put8(smem, self, w1, C::PART + (k1 * HD + 16 * c + 4 * t) * 2,
              make_uint2(pack_h2(o[8 * c + 2] * i1, o[8 * c + 6] * i1), pack_h2(o[8 * c + 3] * i1, o[8 * c + 7] * i1)),
              mbar, true);
    }
  }
  if constexpr (NKVLATE) {
    lp_nkv_piece(kraw, nisv, ni, nsub, rtab, rope, ksv, vsv, nkv);
    if constexpr (NEWPRE) __syncthreads();   // nkv complete for the new-token partial
  }
  // MREG: warp w merges row r0 + w; lanes (stream sg = lane >> 3, dims d8 = 8 (lane & 7))
  const int sg = lane >> 3, l8 = lane & 7, d8 = l8 * 8;
  const int pr = r0 + (warp & (rows - 1));
  const int jr = pr >> 3, qhr = it.h0 * GQ + (pr & 7);
  const long long tokr = static_cast<long long>(it.b) * 8 + jr;
  float mn = -INFINITY, ln = 0.f, on[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) on[e] = 0.f;
  uint4 g0;
  if constexpr (MREG) {
    g0 = *reinterpret_cast<const uint4*>(src + tokr * sq + 10 * a.hkv * HD + qhr * HD + d8);
    if constexpr (NEWPRE) lp_newtok(qt, nkv, pr, jr, d8, scale, mn, ln, on);
  } else {
    const int gr = r0 + b1_fin_row<NT>(rows, tid);
    g0 = *reinterpret_cast<const uint4*>(src + (static_cast<long long>(it.b) * 8 + (gr >> 3)) * sq +
                                         10 * a.hkv * HD + (it.h0 * GQ + (gr & 7)) * HD + (tid & 7) * 8);
  }
  __syncthreads();
  sl_mbar_wait(mbar, 0u, a.err, a.timeout_ns);
  SL_STAMP(8);
  if constexpr (MREG) {
    const int nslot = a.ns, lr = pr - r0;
    const float* im = reinterpret_cast<const float*>(smem + C::PM);
    const float* il = reinterpret_cast<const float*>(smem + C::PL);
    const uint8_t* io = smem + C::PART + d8 * 2;
    float mx = -INFINITY;
#pragma unroll 2
    for (int s = l8; s < nslot; s += 8) mx = fmaxf(mx, im[(s << lgr) + lr]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    const float mu = mx == -INFINITY ? 0.f : mx;
    float ls = 0.f, ov[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) ov[e] = 0.f;
#pragma unroll 4
    for (int s = sg; s < nslot; s += 4) {
      const int k = (s << lgr) + lr;
      const float w = il[k] * ex2(im[k] - mu);
      float v[8];
      b1_h8(*reinterpret_cast<const uint4*>(io + k * (HD * 2)), v);
      ls += w;
#pragma unroll
      for (int e = 0; e < 8; ++e) ov[e] = fmaf(w, v[e], ov[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      ov[e] += __shfl_xor_sync(0xffffffffu, ov[e], 8);
      ov[e] += __shfl_xor_sync(0xffffffffu, ov[e], 16);
    }
    ls += __shfl_xor_sync(0xffffffffu, ls, 8);
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    if constexpr (!NEWPRE) lp_newtok(qt, nkv, pr, jr, d8, scale, mn, ln, on);
    const float M = fmaxf(mu, mn);   // mn finite
    const float as = mx == -INFINITY ? 0.f : ex2(mu - M), an = ex2(mn - M);
    const float lt = ls * as + ln * an;
    const float rl = __fdividef(vsv, lt);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      ov[e] = (ov[e] * as + on[e] * an) * rl;
      ss += ov[e] * ov[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t gw[4] = {g0.x, g0.y, g0.z, g0.w};
    uint32_t yb[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
      yb[e] = sl_bf16x2(sl_gated(ov[2 * e] * inv, bf16f(gw[e] & 0xffffu)), sl_gated(ov[2 * e + 1] * inv, bf16f(gw[e] >> 16)));
    if (sg == 0 && warp < rows)
      *reinterpret_cast<uint4*>(a.out + tokr * (8 * a.hkv * HD) + qhr * HD + d8) = make_uint4(yb[0], yb[1], yb[2], yb[3]);
  } else {
    sl_merge<NT, 8, C::PART, C::PM, C::PL>(a, it, r0, rows, a.ns, tid, qt, nkv,
                                            reinterpret_cast<float*>(smem + C::MS), smem, scale, vsv, g0, src, sq, true,
                                            true);
  }
  SL_STAMP(9);
  if (it.s == 0)   // slice 0: the new tokens' cache rows
    *reinterpret_cast<uint2*>((nisv ? a.vc : a.kc) + locrow * rowb + it.h0 * HD + nsub * 8) =
        *reinterpret_cast<const uint2*>(nkv + (nisv ? 8 * HD : 0) + ni * HD + nsub * 8);
#ifdef OKCSL_LAB
  sl_stamps_flush(a, stm, tid, it.hit, units);
#endif
}

}  // namespace okca
"""

_SL_HOST = r"""
// ---- v38: the sliding-window path's launchers (kinds: 40 / 41 decode 4 / 8 warps, 50 / 51 verify 1 / 2 warpgroups),
// and the batch-1 full-attention routes on b1's kernels at deeper rings (20 / 21 b1_dec<4, 5 / 6>, 30 / 31
// b1_ver<8 / 6>, page 1) through attn_b1's own argument block and launcher.
using SlKernel = void (*)(okca::SlArgs);
struct SlLaunch {
  SlKernel k;
  int threads;
  int smem_max;   // the largest dynamic shared memory any launch of it asks for (set once as its attribute)
};
static constexpr int SL_SMEM_MAX = 227 * 1024;

static SlLaunch sl_select(int64_t kind, bool p1) {
  switch (kind) {   // v43: 42 / 43 / 44 = sl_rdec_kernel<4, 1> / <4, 2> / <2, 2>, 52 = sl_rver_kernel<4> (register K / V)
    case 42: return p1 ? SlLaunch{okca::sl_rdec_kernel<4, 1, true>, 128, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_rdec_kernel<4, 1, false>, 128, SL_SMEM_MAX};
    case 43: return p1 ? SlLaunch{okca::sl_rdec_kernel<4, 2, true>, 128, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_rdec_kernel<4, 2, false>, 128, SL_SMEM_MAX};
    case 44: return p1 ? SlLaunch{okca::sl_rdec_kernel<2, 2, true>, 64, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_rdec_kernel<2, 2, false>, 64, SL_SMEM_MAX};
    case 52: return p1 ? SlLaunch{okca::sl_rver_kernel<4, true>, 128, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_rver_kernel<4, false>, 128, SL_SMEM_MAX};
    case 41: return p1 ? SlLaunch{okca::sl_dec_kernel<8, true>, 256, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_dec_kernel<8, false>, 256, SL_SMEM_MAX};
    case 50: return p1 ? SlLaunch{okca::sl_ver_kernel<1, true>, 128, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_ver_kernel<1, false>, 128, SL_SMEM_MAX};
    case 51: return p1 ? SlLaunch{okca::sl_ver_kernel<2, true>, 256, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_ver_kernel<2, false>, 256, SL_SMEM_MAX};
    default: return p1 ? SlLaunch{okca::sl_dec_kernel<4, true>, 128, SL_SMEM_MAX}
                       : SlLaunch{okca::sl_dec_kernel<4, false>, 128, SL_SMEM_MAX};
  }
}

static int64_t sl_smem(int64_t kind, int64_t tpw) {
  switch (kind) {
    case 42: case 43: return okca::SlRDec<4>::SMEM;
    case 44: return okca::SlRDec<2>::SMEM;
    case 52: return okca::SlRVer::SMEM;
    case 41: return okca::SlDec<8>::smem(static_cast<int>(tpw));
    case 50: return okca::SlVer<1>::smem(static_cast<int>(tpw));
    case 51: return okca::SlVer<2>::smem(static_cast<int>(tpw));
    default: return okca::SlDec<4>::smem(static_cast<int>(tpw));
  }
}

static void sl_configure(const SlLaunch& s) {
  static const void* configured[64] = {};
  static int nconf = 0;
  for (int i = 0; i < nconf; ++i)
    if (configured[i] == reinterpret_cast<const void*>(s.k)) return;
  TORCH_CHECK(cudaFuncSetAttribute(s.k, cudaFuncAttributeMaxDynamicSharedMemorySize, s.smem_max) == cudaSuccess,
              "attn_sl: cannot set the shared-memory size");
  if (cudaFuncSetAttribute(s.k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess)
    (void)cudaGetLastError();   // a device that refuses keeps the portable cluster sizes (<= 8)
  if (nconf < 64) configured[nconf++] = reinterpret_cast<const void*>(s.k);
}

// f57: the RT / PRE instantiations (host-only mode bits 16384 = RT, 32768 = PRE of attn_sl)
static SlLaunch sl_select_x(int64_t kind, bool p1, int64_t mode) {
  const bool rt = (mode & 16384) != 0, pre = (mode & 32768) != 0;
  if (!rt && !pre) return sl_select(kind, p1);
  TORCH_CHECK(!pre || kind == 40 || kind == 42, "f57: PRE is built for kinds 40 / 42");
  TORCH_CHECK(kind == 40 || kind == 42 || kind == 50, "f57: RT is built for kinds 40 / 42 / 50");
  if (kind == 40) {
    if (rt && pre) return p1 ? SlLaunch{okca::sl_dec_kernel<4, true, true, true>, 128, SL_SMEM_MAX}
                             : SlLaunch{okca::sl_dec_kernel<4, false, true, true>, 128, SL_SMEM_MAX};
    if (rt) return p1 ? SlLaunch{okca::sl_dec_kernel<4, true, true, false>, 128, SL_SMEM_MAX}
                      : SlLaunch{okca::sl_dec_kernel<4, false, true, false>, 128, SL_SMEM_MAX};
    return p1 ? SlLaunch{okca::sl_dec_kernel<4, true, false, true>, 128, SL_SMEM_MAX}
              : SlLaunch{okca::sl_dec_kernel<4, false, false, true>, 128, SL_SMEM_MAX};
  }
  if (kind == 42) {
    if (rt && pre) return p1 ? SlLaunch{okca::sl_rdec_kernel<4, 1, true, true, true>, 128, SL_SMEM_MAX}
                             : SlLaunch{okca::sl_rdec_kernel<4, 1, false, true, true>, 128, SL_SMEM_MAX};
    if (rt) return p1 ? SlLaunch{okca::sl_rdec_kernel<4, 1, true, true, false>, 128, SL_SMEM_MAX}
                      : SlLaunch{okca::sl_rdec_kernel<4, 1, false, true, false>, 128, SL_SMEM_MAX};
    return p1 ? SlLaunch{okca::sl_rdec_kernel<4, 1, true, false, true>, 128, SL_SMEM_MAX}
              : SlLaunch{okca::sl_rdec_kernel<4, 1, false, false, true>, 128, SL_SMEM_MAX};
  }
  return p1 ? SlLaunch{okca::sl_ver_kernel<1, true, true>, 128, SL_SMEM_MAX}
            : SlLaunch{okca::sl_ver_kernel<1, false, true>, 128, SL_SMEM_MAX};
}
// f57: the launch's dynamic shared memory (PRE: + the inbox, 128-aligned past the kind's layout)
static int64_t sl_smem_x(int64_t kind, int64_t tpw, int64_t mode) {
  const int64_t s = sl_smem(kind, tpw);
  return (mode & 32768) ? (s + 127) / 128 * 128 + okca::SL_PRE_BYTES : s;
}

void attn_sl(torch::Tensor qkv, torch::Tensor wsrc, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc,
             torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq,
             torch::Tensor out, torch::Tensor stamps, int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk,
             int64_t capl, double scale_log2, int64_t window, int64_t kind, int64_t tpw, int64_t mode,
             torch::Tensor cnt, int64_t err_off, int64_t timeout_ns) {
  const bool dec = kind == 40 || kind == 41 || kind == 42 || kind == 43 || kind == 44;
  const bool reg = kind == 42 || kind == 43 || kind == 44 || kind == 52;
  TORCH_CHECK((dec && L == 1) || ((kind == 50 || kind == 51 || kind == 52) && L == 8), "attn_sl: kind / q_len");
  TORCH_CHECK(!reg || (mode & (okca::SLM_WARM | okca::SLM_ONLYWARM)) == 0, "attn_sl: register kinds: no rehearsal");
  TORCH_CHECK(kind != 52 || ns >= 4, "attn_sl: kind 52 holds at most 16 merge rows' queries (ns >= 4)");
  TORCH_CHECK(!reg || tpw == (kind == 42 ? 1 : (kind == 52 ? 4 : 2)), "attn_sl: register kinds fix tpw");
  TORCH_CHECK(ns >= 1 && ns <= 16 && (ns & (ns - 1)) == 0, "attn_sl: the cluster size is a power of 2, at most 16");
  TORCH_CHECK(tpw >= 1 && sl_smem(kind, tpw) <= SL_SMEM_MAX, "attn_sl: resident tiles exceed shared memory");
  TORCH_CHECK(!dec || hkv % 2 == 0, "attn_sl: decode CTAs take KV-head pairs");
  TORCH_CHECK(wsrc.numel() >= qkv.size(1) && wsrc.scalar_type() == at::kBFloat16, "attn_sl: rehearsal row");
  TORCH_CHECK(sl_smem_x(kind, tpw, mode) <= SL_SMEM_MAX, "attn_sl: the f57 inbox exceeds shared memory");
  okca::SlArgs a{};
  a.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  a.sq = qkv.stride(0);
  a.wsrc = reinterpret_cast<const uint16_t*>(wsrc.data_ptr());
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = pt.data_ptr<int>();
  a.spt = pt.stride(0);
  a.page = static_cast<int>(page);
  a.kc = kc.data_ptr<uint8_t>();
  a.vc = vc.data_ptr<uint8_t>();
  a.hkv = static_cast<int>(hkv);
  a.ksp = ks.data_ptr<float>();
  a.vsp = vs.data_ptr<float>();
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  a.freq = freq.numel() > 0 ? freq.data_ptr<float>() : nullptr;
  a.scale_log2 = static_cast<float>(scale_log2);
  a.ns = static_cast<int>(ns);
  a.chunk = static_cast<int>(chunk);
  a.capl = static_cast<int>(capl);
  a.window = static_cast<int>(window);
  a.tpw = static_cast<int>(tpw);
  a.mode = static_cast<int>(mode);
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.stamps = stamps.numel() > 0 ? reinterpret_cast<long long*>(stamps.data_ptr<int64_t>()) : nullptr;
  TORCH_CHECK(cnt.scalar_type() == at::kInt && err_off >= 0 && err_off < cnt.numel(), "attn_sl: error word");
  a.err = cnt.data_ptr<int>() + err_off;
  a.timeout_ns = timeout_ns;
  TORCH_CHECK((mode & okca::SLM_ONLYWARM) == 0 || (mode & okca::SLM_WARM) != 0, "attn_sl: warm-only needs the warm");
  const int B = static_cast<int>(seq_lens.size(0));
  // v93: lean-post sl_ver (lp_lab mreg_qu, LP 24) for kind 50 on 16-CTA clusters with the MBAR merge, no rehearsal
  const bool lean = kind == 50 && L == 8 && ns == 16 && (mode & okca::SLM_MBAR) != 0 &&
                    (mode & (okca::SLM_WARM | okca::SLM_ONLYWARM)) == 0;
  TORCH_CHECK(!lean || okca::LpVer::smem(static_cast<int>(tpw)) <= SL_SMEM_MAX, "attn_sl: lean shared memory");
  const SlLaunch s = lean ? (page == 1 ? SlLaunch{okca::lp_ver_kernel<true, 24>, 128, SL_SMEM_MAX}
                                       : SlLaunch{okca::lp_ver_kernel<false, 24>, 128, SL_SMEM_MAX})
                          : sl_select_x(kind, page == 1, mode);
  sl_configure(s);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(ns), static_cast<unsigned>(dec ? hkv / 2 : hkv), static_cast<unsigned>(B));
  cfg.blockDim = dim3(s.threads);
  cfg.dynamicSmemBytes = static_cast<size_t>(lean ? okca::LpVer::smem(static_cast<int>(tpw))
                                                : sl_smem_x(kind, tpw, mode));
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;   // the warm-only launch: a plain launch
  attr[0].val.programmaticStreamSerializationAllowed = (mode & okca::SLM_ONLYWARM) ? 0 : 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = static_cast<unsigned>(ns);
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, s.k, a);
  TORCH_CHECK(e == cudaSuccess, "attn_sl launch: ", cudaGetErrorString(e));
}

// How many clusters of ns CTAs of this kind (with tpw resident tiles) fit on the device at once (0: cannot launch).
int64_t attn_sl_clusters(int64_t kind, int64_t ns, int64_t tpw, int64_t page) {
  if (tpw < 1 || sl_smem(kind, tpw) > SL_SMEM_MAX) return 0;
  const SlLaunch s = sl_select(kind, page == 1);
  sl_configure(s);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(ns));
  cfg.blockDim = dim3(s.threads);
  cfg.dynamicSmemBytes = static_cast<size_t>(sl_smem(kind, tpw));
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(ns);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, s.k, &cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return n;
}

// The shared-memory bytes of one CTA of this kind (the python mirror _sl_smem is checked against it).
int64_t attn_sl_smem(int64_t kind, int64_t tpw) { return sl_smem(kind, tpw); }

// b1's kernels at deeper rings for batch-1 full attention (page 1): kinds 20 / 21 = b1_dec<4, 5 / 6>, 30 / 31 =
// b1_ver<8 / 6>. Arguments, checks and launch exactly as attn_b1 (its global merge; the cluster merge is not offered).
static B1Launch slb1_select(int64_t kind) {
  switch (kind) {
    case 21: return B1Launch{okca::b1_dec_kernel<4, 6, true>, okca::B1Dec<4, 6>::SMEM, 128};
    case 30: return B1Launch{okca::b1_ver_kernel<8, true>, okca::B1Ver<8>::SMEM, 256};
    case 31: return B1Launch{okca::b1_ver_kernel<6, true>, okca::B1Ver<6>::SMEM, 256};
    default: return B1Launch{okca::b1_dec_kernel<4, 5, true>, okca::B1Dec<4, 5>::SMEM, 128};
  }
}

void attn_slb1(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq, torch::Tensor o_part,
               torch::Tensor m_part, torch::Tensor l_part, torch::Tensor cnt, torch::Tensor out, torch::Tensor stamps,
               int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk, int64_t capl, int64_t nm,
               double scale_log2, int64_t window, int64_t kind, int64_t flags, int64_t cnt_off, int64_t err_off,
               int64_t timeout_ns, int64_t npre, int64_t mode) {
  TORCH_CHECK(page == 1, "attn_slb1: page 1 only");
  TORCH_CHECK(((kind == 20 || kind == 21) && L == 1) || ((kind == 30 || kind == 31) && L == 8), "attn_slb1: kind");
  TORCH_CHECK((mode & okca::B1M_CLUSTER) == 0, "attn_slb1: global merge only");
  TORCH_CHECK(o_part.scalar_type() == at::kHalf, "attn_slb1: fp16 partials");
  okca::B1Args a{};
  a.qkv = reinterpret_cast<const uint16_t*>(qkv.data_ptr());
  a.sq = qkv.stride(0);
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = pt.data_ptr<int>();
  a.spt = pt.stride(0);
  a.page = static_cast<int>(page);
  a.kc = kc.data_ptr<uint8_t>();
  a.vc = vc.data_ptr<uint8_t>();
  a.hkv = static_cast<int>(hkv);
  a.ksp = ks.data_ptr<float>();
  a.vsp = vs.data_ptr<float>();
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  a.freq = freq.numel() > 0 ? freq.data_ptr<float>() : nullptr;
  a.scale_log2 = static_cast<float>(scale_log2);
  a.ns = static_cast<int>(ns);
  a.nsp = static_cast<int>((ns + 3) / 4 * 4);
  a.chunk = static_cast<int>(chunk);
  a.capl = static_cast<int>(capl);
  a.nm = static_cast<int>(nm);
  a.window = static_cast<int>(window);
  a.npre = static_cast<int>(npre);
  a.mode = static_cast<int>(mode);
  a.o_part = reinterpret_cast<uint16_t*>(o_part.data_ptr());
  a.m_part = m_part.data_ptr<float>();
  a.l_part = l_part.data_ptr<float>();
  a.cnt = cnt.data_ptr<int>() + cnt_off;
  a.err = cnt.data_ptr<int>() + err_off;
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.stamps = stamps.numel() > 0 ? reinterpret_cast<long long*>(stamps.data_ptr<int64_t>()) : nullptr;
  a.flags = static_cast<int>(flags);
  a.timeout_ns = timeout_ns;
  const int B = static_cast<int>(seq_lens.size(0));
  const dim3 grid(static_cast<unsigned>(ns), static_cast<unsigned>(hkv / 2), static_cast<unsigned>(B));
  const bool v20 = (mode & 256) != 0 && L == 8;   // v45: B1M_V20 (host-only)
  b1_launch(v20 ? b1v20_select(kind, true, (mode & 512) != 0) : slb1_select(kind), grid, 0, a);
}

// lab: a one-thread kernel that stamps %globaltimer into st[slot] (plain launch)
void attn_sl_mark(torch::Tensor st, int64_t slot) {
  TORCH_CHECK(st.scalar_type() == at::kLong && slot >= 0 && slot < st.numel(), "attn_sl_mark: stamp slot");
  okca::sl_mark_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<long long*>(st.data_ptr<int64_t>()), static_cast<int>(slot));
}

// lab: the synthetic predecessor (plain launch; it triggers its dependents at entry). heavy 0: light CTAs with the
// maximum shared-memory carveout preference; 1: qkv-projection-like CTAs (~64 registers, no carveout preference);
// 2 (v43): as 1 with qkv's 2,640 B of (dynamic) shared memory per CTA.
void attn_sl_spin(int64_t ns, int64_t ctas, int64_t threads, int64_t heavy) {
  TORCH_CHECK(ns >= 0 && ctas >= 1 && threads >= 32 && threads <= 128, "attn_sl_spin: arguments");
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(okca::sl_spin_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess)
      (void)cudaGetLastError();
    configured = true;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (heavy)
    okca::sl_spin_kernel<true><<<static_cast<unsigned>(ctas), static_cast<unsigned>(threads), heavy == 2 ? 2640 : 0,
                                  stream>>>(
        static_cast<long long>(ns), nullptr);
  else
    okca::sl_spin_kernel<false><<<static_cast<unsigned>(ctas), static_cast<unsigned>(threads), 0, stream>>>(
        static_cast<long long>(ns), nullptr);
}

// lab69: the footprint probe (PDL launch). kind 0: 1024 threads, ~64 registers (pc2's rd at 1 token: o oa / pooler pa);
// 1: 128 threads, few registers (Triton's skinny GEMM; its shared memory passed as smem); 2: 256 threads, ~64 registers
// (pc2's rdw). Returns 0, or the launch error.
int64_t attn_sl_probe(torch::Tensor st, int64_t ctas, int64_t kind, int64_t smem) {
  TORCH_CHECK(st.scalar_type() == at::kLong && st.numel() >= 2 * ctas && kind >= 0 && kind <= 2 && smem >= 0 &&
              smem <= SL_SMEM_MAX, "attn_sl_probe: arguments");
  using PK = void (*)(long long*);
  PK k = kind == 0 ? okca::sl_probe_kernel<1024, true> : (kind == 1 ? okca::sl_probe_kernel<128, false>
                                                                   : okca::sl_probe_kernel<256, true>);
  const int threads = kind == 0 ? 1024 : (kind == 1 ? 128 : 256);
  static bool configured[3] = {false, false, false};
  if (!configured[kind]) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SL_SMEM_MAX) != cudaSuccess)
      (void)cudaGetLastError();
    configured[kind] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(ctas));
  cfg.blockDim = dim3(static_cast<unsigned>(threads));
  cfg.dynamicSmemBytes = static_cast<size_t>(smem);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  long long* sp = reinterpret_cast<long long*>(st.data_ptr<int64_t>());
  const cudaError_t e = cudaLaunchKernelEx(&cfg, k, sp);
  if (e != cudaSuccess) (void)cudaGetLastError();
  return static_cast<int64_t>(e);
}

// v40: the pre-kernels' function attributes, set once outside any capture (attn_sl_pre_setup).
using SlPfKernel = void (*)(okca::SlPfArgs);
static void sl_pf_configure() {
  static bool done = false;
  if (done) return;
  const SlPfKernel ks[2] = {okca::sl_l2pf_kernel<false>, okca::sl_l2pf_kernel<true>};
  for (int i = 0; i < 2; ++i) {
    if (cudaFuncSetAttribute(ks[i], cudaFuncAttributeMaxDynamicSharedMemorySize, SL_SMEM_MAX) != cudaSuccess)
      (void)cudaGetLastError();
    if (i == 1 && cudaFuncSetAttribute(ks[i], cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared) != cudaSuccess)
      (void)cudaGetLastError();
  }
  done = true;
}

// Every attribute the pre-kernels' launches need (sl_l2pf_kernel's both forms, every attn_sl kernel for the warm-only
// launch), so that no cudaFuncSetAttribute happens inside a stream capture. Called by _attn_pre_fork on its first eager
// call.
void attn_sl_pre_setup() {
  sl_pf_configure();
  for (int64_t kind : {40, 41, 42, 43, 44, 50, 51, 52})
    for (bool p1 : {false, true}) sl_configure(sl_select(kind, p1));
}

// v40: the window's K / V rows into L2 at the layer's start (sl_l2pf_kernel; plain launch on the caller's stream, the
// side stream). span: rows per request (sliding: window - 1; batch-1 full: the last span rows); ctas x 256 threads;
// pref: the maximum-shared carveout preference (the anchor), anchor_smem bytes of dynamic shared memory, hold_ns.
void attn_sl_l2pf(torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, torch::Tensor stamps,
                  int64_t hkv, int64_t page, int64_t span, int64_t window, int64_t capl, int64_t ctas,
                  int64_t anchor_smem, int64_t hold_ns, int64_t pref) {
  TORCH_CHECK(ctas >= 1 && ctas <= 4096 && span >= 1 && anchor_smem >= 0 && anchor_smem <= SL_SMEM_MAX &&
              (hkv * 64) % 16 == 0, "attn_sl_l2pf: arguments");
  okca::SlPfArgs a{};
  a.seq_lens = seq_lens.data_ptr<int>();
  a.pt = pt.data_ptr<int>();
  a.spt = pt.stride(0);
  a.page = static_cast<int>(page);
  a.kc = kc.data_ptr<uint8_t>();
  a.vc = vc.data_ptr<uint8_t>();
  a.rowb = static_cast<int>(hkv * 64);
  a.B = static_cast<int>(seq_lens.size(0));
  a.span = static_cast<int>(span);
  a.window = static_cast<int>(window);
  a.capl = static_cast<int>(capl);
  a.hold_ns = hold_ns;
  a.stamps = stamps.numel() >= ctas ? reinterpret_cast<long long*>(stamps.data_ptr<int64_t>()) : nullptr;
  const SlPfKernel k = pref ? okca::sl_l2pf_kernel<true> : okca::sl_l2pf_kernel<false>;
  sl_pf_configure();   // once; attn_sl_pre_setup (an eager call) normally did it already
  k<<<static_cast<unsigned>(ctas), 256, static_cast<size_t>(anchor_smem), at::cuda::getCurrentCUDAStream()>>>(a);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "attn_sl_l2pf launch: ", cudaGetErrorString(e));
}
"""

_SL_CPP = r"""
void attn_sl(torch::Tensor qkv, torch::Tensor wsrc, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc,
             torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq,
             torch::Tensor out, torch::Tensor stamps, int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk,
             int64_t capl, double scale_log2, int64_t window, int64_t kind, int64_t tpw, int64_t mode,
             torch::Tensor cnt, int64_t err_off, int64_t timeout_ns);
int64_t attn_sl_clusters(int64_t kind, int64_t ns, int64_t tpw, int64_t page);
int64_t attn_sl_smem(int64_t kind, int64_t tpw);
void attn_slb1(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor freq, torch::Tensor o_part,
               torch::Tensor m_part, torch::Tensor l_part, torch::Tensor cnt, torch::Tensor out, torch::Tensor stamps,
               int64_t L, int64_t hkv, int64_t page, int64_t ns, int64_t chunk, int64_t capl, int64_t nm,
               double scale_log2, int64_t window, int64_t kind, int64_t flags, int64_t cnt_off, int64_t err_off,
               int64_t timeout_ns, int64_t npre, int64_t mode);
void attn_sl_mark(torch::Tensor st, int64_t slot);
void attn_sl_spin(int64_t ns, int64_t ctas, int64_t threads, int64_t heavy);
int64_t attn_sl_probe(torch::Tensor st, int64_t ctas, int64_t kind, int64_t smem);
void attn_sl_l2pf(torch::Tensor seq_lens, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, torch::Tensor stamps,
                  int64_t hkv, int64_t page, int64_t span, int64_t window, int64_t capl, int64_t ctas,
                  int64_t anchor_smem, int64_t hold_ns, int64_t pref);
void attn_sl_pre_setup();
"""


# --------------------------------------------------------------------- v38: the sliding-window path for the layer
# (python side). Sliding layers (decode and verify, batch 1 .. SL_MAX_B) take sl_dec_kernel / sl_ver_kernel: every K / V
# row of a CTA's slice lands in shared memory before griddepcontrol.wait, the merge is a cluster DSMEM merge (no global
# partials, no counters), optionally with a rehearsal of the post-wait path before the wait (SLM_WARM). Batch-1 full
# layers take b1's kernels at deeper rings (attn_slb1), so that all (decode) or most (verify) of the slice is requested
# before the wait. Everything else routes as the base file. _sl_pick holds the per-shape picks; _SL_FORCE lets the labs
# override them (a dict per (batch, q_len, sliding) class, "base" = the base file's route).
# v40: SLM_MBAR (the partials pushed by st.async onto the merging CTA's mbarrier: no cluster barrier, no MEMBAR.GPU,
# each merging CTA waits for its own rows' bytes only), and the pre-kernels at the layer's start (_attn_pre_fork, on
# the side stream concurrently with the qkv projection): sl_l2pf_kernel requests the window's K / V rows (and the
# page-table entries) into L2, optionally anchoring the SMs' shared-memory split (the maximum-shared carveout
# preference, anchor smem, a hold) so attention's CTAs can join the projection's SMs; optionally a warm-only launch of
# the route's kernel (its rehearsal on a dummy row: the post-wait code into L2 / the instruction caches).
SL_PATH = True               # route the shapes _sl_route takes to the v38 path
SL_MAX_B = 32                # sliding layers up to this batch (the scored 16 / 32 included); above: the base's routes
SL_FULL_B1 = True            # batch-1 full layers on attn_slb1 (deeper b1 rings, page 1)
SLM_WARM, SLM_TRIG_WAIT, SLM_PROBE = 1, 4, 16   # attn_sl mode bits: rehearsal before the PDL wait; trigger after
                                                # the wait (lab); stamp the copies' landing before the wait (lab)
SLM_ONLYWARM, SLM_MBAR = 32, 64                 # v40: the rehearsal only (the warm launch); the mbarrier push merge
SL_PRE = True                # v40: the pre-kernels of _sl_pre_pick / _SL_PRE_PICKS at the layer's start
SL_PF_THREADS = 256          # sl_l2pf_kernel's CTA
SL_KIND_NW = {40: 4, 41: 8, 42: 4, 43: 4, 44: 2}   # decode kinds: warps per CTA (each warp: tpw 32-token tiles)
SL_KIND_NWG = {50: 1, 51: 2, 52: 1}     # verify kinds: warpgroups per CTA (tpw stages of 2 x 64 tokens per CTA)
SL_REG = {42: (4, 1), 43: (4, 2), 44: (2, 2), 52: (4, 4)}   # v43 register kinds: (warps, 32-token tiles held per
                                 # warp (decode) / per CTA (verify: every warp holds all, one m16 tile each))
SL_SMEM_MAX = 227 * 1024
SLB1_DEC = {20: (4, 5), 21: (4, 6)}   # attn_slb1 kinds: b1_dec<warps, stages> (q_len 1)
SLB1_VER = {30: 8, 31: 6}             # b1_ver<DEPTH> (q_len 8)
_SL_CLUSTERS = {}            # (kind, ns, tpw, page 1) -> co-resident clusters (module query, cached)
_SL_PICKS = {(1, 1, True): {'kind': 40, 'cl': 16, 'mbar': True}, (1, 8, True): {'kind': 50, 'cl': 16, 'mbar': True}, (16, 1, True): {'kind': 42, 'cl': 16}, (32, 1, True): 'base', (16, 8, True): 'base', (32, 8, True): 'base', (1, 1, False): {'b1': True, 'kind': 20, 'npre': 1}, (1, 8, False): {'b1': True, 'kind': 30, 'cmul': 2, 'nm': 64, 'npre': 1}}  # measured picks per scored class (batch, q_len, sliding) -> pick (see _sl_pick) or "base",
                             # ahead of _sl_pick's defaults (tools/build_attn_sl.py --picks writes this line)
_SL_FORCE = {}               # labs only: (batch, q_len, sliding) -> pick, ahead of everything
_SL_LAB_STAMPS = {}          # labs only: (batch, q_len, sliding) -> an int64 stamp buffer for that class's kernels
_SL_PRE_PICKS = {(1, 1, True): None, (1, 8, True): None, (16, 1, True): None, (32, 1, True): None, (16, 8, True): None, (32, 8, True): None, (1, 1, False): None, (1, 8, False): None}  # measured pre-kernel picks per scored class -> pre pick (see _sl_pre_pick) or None,
                             # ahead of _sl_pre_pick's defaults (tools/build_attn_sl.py --pre-picks writes this line)
_SL_PRE_FORCE = {}           # labs only: (batch, q_len, sliding) -> pre pick, ahead of everything
_SL_PRE_STAMPS = {}          # labs only: (batch, q_len, sliding) -> an int64 buffer, sl_l2pf_kernel's CTA end times
_SL_PRE_READY = set()        # devices whose pre-kernel attributes are set (attn_sl_pre_setup, eager calls only)
_SL_PRE_LAST = {"forked": False}   # set when _attn_pre_fork forked the side stream (the labs' prefix calls join it)


def _sl_dec_smem(nw, tpw):
    """SlDec<NW>::smem(tpw) (the C++ layout; attn_sl_smem checks this mirror in the labs)."""
    nt = 32 * nw
    misc = 1024 + 256 + nw * 16 * 128 + 2 * nw * 64 + (nt // 8) * 66 * 4
    idx = (misc + 64 + 8 * 16 + 127) // 128 * 128
    return idx + nw * tpw * 128 + nw * tpw * 8192


def _sl_ver_smem(nwg, tpw):
    """SlVer<NWG>::smem(tpw)."""
    nt = 128 * nwg
    misc = 8192 + nwg * 8192 + nwg * 8192 + 2 * nwg * 256 + 1024 + (nt // 8) * 66 * 4
    idx = (misc + 64 + 8 * 16 + 127) // 128 * 128
    return (idx + 2 * tpw * 256 + 1023) // 1024 * 1024 + tpw * 16384 + 1024


def _sl_reg_smem(kind):
    """SlRDec<NW>::SMEM / SlRVer::SMEM (queries, new tokens, the merge inbox, the mbarrier, the lab stamps)."""
    if kind == 52:
        return 16 * 64 + 2 * 8 * 64 + 64 * 128 + 64 * 8 + 64 + 8 * 16
    nw = SL_REG[kind][0]
    return 16 * 64 + 4 * 64 + nw * 16 * 128 + nw * 16 * 8 + 64 + 8 * 16


def _sl_smem(kind, tpw):
    if kind in SL_REG:
        return _sl_reg_smem(kind)
    return _sl_dec_smem(SL_KIND_NW[kind], tpw) if kind in SL_KIND_NW else _sl_ver_smem(SL_KIND_NWG[kind], tpw)


def _sl_cluster_ok(kind, ns, tpw, page):
    key = (kind, ns, tpw, page == 1)
    if key not in _SL_CLUSTERS:
        try:
            _SL_CLUSTERS[key] = int(_attn_module().attn_sl_clusters(kind, ns, tpw, page))
        except Exception:   # no cluster launch on this driver / runtime: the base file's route instead
            _SL_CLUSTERS[key] = 0
    return _SL_CLUSTERS[key] > 0


def _sl_shape_ok(cfg):
    L, W = cfg["q_len"], cfg["window"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and L in (1, 8)
            and (L == 8 or cfg["num_kv_heads"] % 2 == 0) and (not W or W >= L)
            and not (_INTERP and not _FORCE_MODULE))


def _sl_plan(cfg, max_pages, kind=None, cl=None, tpw=None, warm=False, trig_wait=False, mbar=False):
    """attn_sl's launch layout from shapes: a cluster of ns slices per KV-head pair (decode) / KV head (verify), ns the fewest
    powers of 2 up to cl that cover the span at one resident unit per CTA (else cl); each slice (chunk tokens, a
    multiple of the tile) is resident in one CTA: decode kinds hold NW x tpw tiles of 32 tokens, verify kinds tpw stages
    of 2 x 64 tokens. tpw None = the fewest that hold the slice. None when the slice does not fit, the shared memory is
    exceeded or the device cannot launch such clusters."""
    B, L, W, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    capl = max_pages * page - L
    span = max(1, min(W - 1, capl) if W else capl)
    kind = (40 if L == 1 else 50) if kind is None else kind
    if (L == 1) != (kind in SL_KIND_NW) or cl not in (1, 2, 4, 8, 16):
        return None
    if kind in SL_REG:   # v43: a CTA holds nw x tpw (decode) / tpw (verify) 32-token tiles in registers
        nw, rt = SL_REG[kind]
        cap = 32 * rt * (nw if L == 1 else 1)
        ns = 4 if kind == 52 else 1   # verify: at most 16 merge rows per CTA (its query buffer)
        ns = min(ns, cl)
        while ns < cl and ns * cap < span:
            ns *= 2
        chunk = triton.cdiv(triton.cdiv(span, ns), 32) * 32
        if chunk > cap or (kind == 52 and ns < 4):
            return None
        if not _sl_cluster_ok(kind, ns, rt, page):
            return None
        return dict(SL=True, KIND=kind, NS=ns, CHUNK=chunk, CAPL=capl, TPW=rt, MODE=SLM_MBAR)
    gran = 32 if L == 1 else 64
    cap_t = 32 * SL_KIND_NW[kind] if L == 1 else 128     # tokens per resident unit of tpw
    ns = 1   # the fewest slices (a power of 2, at most cl) that cover the span at one unit per CTA, else cl
    while ns < cl and ns * cap_t < span:
        ns *= 2
    chunk = triton.cdiv(triton.cdiv(span, ns), gran) * gran
    need = triton.cdiv(chunk, cap_t)
    tpw = need if tpw is None else tpw
    if tpw < need or _sl_smem(kind, tpw) > SL_SMEM_MAX:
        return None
    if not _sl_cluster_ok(kind, ns, tpw, page):
        return None
    mode = (SLM_WARM if warm else 0) | (SLM_TRIG_WAIT if trig_wait else 0) | (SLM_MBAR if mbar else 0)
    return dict(SL=True, KIND=kind, NS=ns, CHUNK=chunk, CAPL=capl, TPW=tpw, MODE=mode)


def _slb1_plan(cfg, max_pages, kind, chunk=None, cmul=1, nm=None, npre=None, unroll=True):
    """attn_slb1's launch layout (batch-1 full layers, page 1): b1's global-merge layout on a deeper ring. Decode kinds keep every
    tile of a warp in its ring (npre = stages: the whole slice is requested before the wait when chunk <= warps x
    stages x 32); verify kinds DEPTH - 1 tiles ahead. Slices default to the ring's capacity (decode) / 640 tokens x cmul
    (verify); nm as _b1_plan (raised until a merger's staging fits, lowered until pairs x nm waiters < resident slots)."""
    B, L, W, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    if page != 1 or W or B != 1 or (L == 1) != (kind in SLB1_DEC) or not (L == 1 or kind in SLB1_VER):
        return None
    npairs = cfg["num_kv_heads"] // 2
    capl = max_pages * page - L
    span = max(1, capl)
    R = 16 * L
    if L == 1:
        nw, dw = SLB1_DEC[kind]
        top = dw
        chunk = (nw * dw * 32 if chunk is None else chunk)
        slots, nt = SMS, 32 * nw
        idxn = 4 if 2 * dw <= 4 else (8 if 2 * dw <= 8 else 16)
        cap = nw * (dw * 32 * 256 + idxn * 32 * 4)
        nm = 16 if nm is None else nm
    else:
        depth = SLB1_VER[kind]
        top = depth - 1
        chunk = (320 * cmul if chunk is None else chunk)
        slots, nt = SMS, 256
        cap = depth * 64 * 256 + 2 * 8192
        nm = 64 if nm is None else nm
    chunk = triton.cdiv(chunk, 32 if L == 1 else 64) * (32 if L == 1 else 64)
    ns = triton.cdiv(span, chunk)
    if ns > slots:   # every CTA resident in one wave (one per SM at these shared-memory sizes)
        return None
    npre = top if npre is None else max(0, min(npre, top))
    nsp = (ns + 3) // 4 * 4

    def need(m):
        rpm = R // m
        return rpm * ns * 128 + 2 * rpm * nsp * 4 + 4 * L * 64 + (nt // 8) * 66 * 4

    nm = max(1, min(nm, R, 1 << (ns.bit_length() - 1)))
    while need(nm) > cap:
        if nm * 2 > min(R, ns):
            return None
        nm *= 2
    while nm > 1 and npairs * nm >= slots:
        if need(nm // 2) > cap:
            return None
        nm //= 2
    return dict(SLB1=True, B1=True, NS=ns, CHUNK=chunk, CAPL=capl, NM=nm, KIND=kind, NPRE=npre,
                MODE=B1M_UNROLL if unroll else 0)


def _sl_pick(cfg):
    """Per-class picks (v40: lab69's measured picks at the scored batches 1 / 16 / 32, v38's defaults elsewhere; lab73
    and --picks override). A pick is a dict of _sl_plan
    keywords (sliding) or of _slb1_plan keywords with "b1" set (batch-1 full), or "base" (the base file's route).
    'fb': what to try when the first layout is None (a cluster size the device cannot launch): another pick or "base"."""
    B, L, W = cfg["batch"], cfg["q_len"], cfg["window"]
    if W:
        if B > SL_MAX_B:
            return "base"
        if (B, L) in ((32, 1), (32, 8)):   # lab69: B32 sliding stays on the base (d32s +2.1, v32s +16.7 us)
            return "base"
        if (B, L) == (1, 1):   # lab69: 16 x 128 tokens, 4 warps, no rehearsal
            return dict(kind=40, cl=16, fb=dict(kind=40, cl=8, fb="base"))
        if (B, L) == (1, 8):   # lab69: 16 x 128 tokens, one warpgroup, no rehearsal
            return dict(kind=50, cl=16, fb=dict(kind=50, cl=8, fb="base"))
        if (B, L) == (16, 1):  # lab69: 4 x 512 tokens
            return dict(kind=40, cl=4, fb="base")
        if L == 1:   # decode, sliding: 16 slices x 128 tokens (one 32-token tile per warp) per pair up to batch 8
            if B == 1:   # 4 CTAs x 8 warps x 2 tiles: few SMs, so the o projection's whole-SM CTAs (pc2 rd at 1
                # token: 1024 threads x 64 registers, 128 CTAs) all find a free SM and can start their prefetch early
                return dict(kind=41, cl=4, warm=True, fb=dict(kind=40, cl=4, warm=True, fb="base"))
            if B <= 8:
                return dict(kind=40, cl=16, fb=dict(kind=40, cl=8, fb="base"))
            return dict(kind=40, cl=8, fb=dict(kind=40, cl=4, fb="base"))   # 8 x 256 tokens (2 tiles per warp)
        if B == 1:   # verify, sliding: per KV head 16 slices x 128 tokens (one warpgroup, two 64-token tiles: 16K
            # registers per CTA, so the CTAs fit beside the qkv projection's 4-5 register-direct CTAs per SM)
            return dict(kind=50, cl=16, warm=True, fb=dict(kind=50, cl=8, warm=True, fb="base"))
        if B <= 16:
            return dict(kind=50, cl=8, fb=dict(kind=50, cl=4, fb="base"))   # 8 x 256 tokens, one warpgroup
        return dict(kind=50, cl=4, fb="base")                               # 4 x 512 tokens, one warpgroup
    if B == 1 and cfg["page_size"] == 1 and SL_FULL_B1:
        if L == 1:   # 125 x 640 tokens, 16 mergers; lab69: one tile per warp before the wait
            return dict(b1=True, kind=20, npre=1, fb="base")
        # 125 x 640 tokens, 64 mergers; lab69: one tile before the wait
        return dict(b1=True, kind=30, cmul=2, nm=64, npre=1, fb="base")
    return "base"


def _sl_route(cfg, max_pages):
    """The v38 launch layout of this shape (its pick, then the fallbacks), or None: the base file's routes."""
    if not (SL_PATH and _sl_shape_ok(cfg)):
        return None
    key = (cfg["batch"], cfg["q_len"], bool(cfg["window"]))
    kw = _SL_FORCE[key] if key in _SL_FORCE else (_SL_PICKS[key] if key in _SL_PICKS else _sl_pick(cfg))
    while isinstance(kw, dict):
        kw = dict(kw)
        fb = kw.pop("fb", "base")
        p = _slb1_plan(cfg, max_pages, **{k: v for k, v in kw.items() if k != "b1"}) if kw.get("b1") else \
            _sl_plan(cfg, max_pages, **kw)
        if p is not None:
            if key in _SL_LAB_STAMPS:   # labs: stamps (attn_sl: also the landing of the pre-wait copies)
                p = dict(p, STAMPS=_SL_LAB_STAMPS[key])
                if p.get("SL"):
                    p["MODE"] |= SLM_PROBE
            return p
        kw = fb
    return None


def _sl_sources(pair):
    """The base module's (cpp, cuda) plus the v38 pieces (the base's _attn_sources returns through this)."""
    cpp, cuda = pair
    return cpp + _SL_CPP, cuda + _SL_CUDA + _SL_HOST


def _run_sl(data, p):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    wsrc = torch.empty((qkv.shape[1],), dtype=torch.bfloat16, device=dev)   # the rehearsal's (dummy) query row
    freq = _inv_freq(cfg["rope_theta"], D, dev) if cfg["rope_theta"] else wsrc.new_empty((0,), dtype=torch.float32)
    stamps = p.get("STAMPS")
    if stamps is None:
        stamps = torch.empty((0,), dtype=torch.int64, device=dev)
    _attn_module().attn_sl(qkv, wsrc, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                           data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], data["cache_loc"],
                           freq, out, stamps, L, HKV, page, p["NS"], p["CHUNK"], p["CAPL"],
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, cfg["window"], p["KIND"], p["TPW"],
                           p["MODE"], _counters(1 << 16, dev), B1_ERR_OFF, B1_TIMEOUT_NS)
    return out.view(B, L, HQ * D)


def _run_slb1(data, p):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    R = 16 * L
    npairs = B * HKV // 2
    ns = p["NS"]
    nsp = (ns + 3) // 4 * 4
    qkv = data["qkv"].view(B * L, -1)
    dev = qkv.device
    o_part = torch.empty((npairs, R, ns, D), dtype=torch.float16, device=dev)
    m_part = torch.empty((npairs, R, nsp), dtype=torch.float32, device=dev)
    l_part = torch.empty((npairs, R, nsp), dtype=torch.float32, device=dev)
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=dev)
    cnt = _counters(1 << 16, dev)
    freq = _inv_freq(cfg["rope_theta"], D, dev) if cfg["rope_theta"] else m_part.new_empty((0,))
    stamps = p.get("STAMPS")
    if stamps is None:
        stamps = torch.empty((0,), dtype=torch.int64, device=dev)
    _attn_module().attn_slb1(qkv, data["seq_lens"], data["page_table"], data["k_cache"].view(torch.uint8),
                             data["v_cache"].view(torch.uint8), data["k_scale"], data["v_scale"], data["cache_loc"],
                             freq, o_part, m_part, l_part, cnt, out, stamps, L, HKV, page, ns, p["CHUNK"], p["CAPL"],
                             p["NM"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, cfg["window"], p["KIND"],
                             p.get("FLAGS", 0), B1_CNT_OFF, B1_ERR_OFF, B1_TIMEOUT_NS, p["NPRE"], p["MODE"])
    return out.view(B, L, HQ * D)


def _sl_run(data, p):
    """The v38 hook at the top of the base's dispatcher: the layout's launcher, or None (not a v38 layout)."""
    if p.get("SL"):
        return _run_sl(data, p)
    if p.get("SLB1"):
        return _run_slb1(data, p)
    cfg = data["config"]
    key = (cfg["batch"], cfg["q_len"], bool(cfg["window"]))
    if key in _SL_LAB_STAMPS and p.get("B1") and "STAMPS" not in p:   # labs: the base's own T <= 8 kernels stamped
        if p.get("V34") and "_run_b1_34" in globals():
            return _run_b1_34(data, dict(p, STAMPS=_SL_LAB_STAMPS[key]))
        if not p.get("V34") and "_run_b1" in globals():
            return _run_b1(data, dict(p, STAMPS=_SL_LAB_STAMPS[key]))
    return None


# ---------------------------------------------------------------- v40: the pre-kernels at the layer's start
def _sl_pre_pick(cfg, p):  # noqa: ARG001
    """Per-class pre-kernels (unmeasured defaults; lab73 / --pre-picks decide). A pre pick is None (nothing) or a dict:
    'pf': sl_l2pf_kernel with 'ctas' CTAs (None: one row per thread, at most SMS CTAs), 'span' rows per request (None:
    the window's / the whole cached sequence), 'pref' the maximum-shared carveout preference, 'anchor' bytes of
    dynamic shared memory per CTA, 'hold' ns the CTAs stay; 'warm': a warm-only launch of the route's attn_sl kernel
    ("one": a single cluster, "all": the route's whole grid). Default: nothing (bench_v40 3cb7000940bc4ca8: behind the
    qkv-like predecessor every pre-kernel variant added 0.9-3.9 us to the graph, although the anchor moved the attention
    CTAs' entry from 12.3 to 5.9 us); the labs' picks (_SL_PRE_PICKS) decide per class."""
    return None


def _sl_pre_alloc(cfg, pre, dev):
    """The pre-kernels' call-local tensors (allocated by the caller on its own stream, before the side-stream fork):
    the empty stamp buffer, and the warm launch's dummy query row (never initialized: every store of the warm-only
    launch is off)."""
    out = {"stamps": torch.empty((0,), dtype=torch.int64, device=dev)}
    if pre.get("warm"):
        n = (cfg["num_q_heads"] + 2 * cfg["num_kv_heads"]) * cfg["head_dim"] + cfg["num_q_heads"] * cfg["head_dim"]
        out["wsrc"] = torch.empty((1, n), dtype=torch.bfloat16, device=dev)
    return out


def _sl_pre_launch(data, cfg, p, pre, stamps=None, bufs=None, local=None):
    """The pre pick's kernels on the current stream (the caller forks it). data: seq_lens, page_table, k_cache, v_cache
    (+ cache_loc, k_scale, v_scale for the warm launch). bufs: the layer's attention buffers of this call (freq,
    counters: so no kernel reads a buffer outside this call's state), else the module's caches. local: _sl_pre_alloc's
    tensors (None: allocated here, on the current stream; eager callers only). Launches only: no attribute call, no
    synchronization (attn_sl_pre_setup ran before, eagerly)."""
    mod = _attn_module()
    B, L, W, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    pt = data["page_table"]
    capl = pt.shape[1] * page - L
    seq_lens, kc, vc = data["seq_lens"], data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8)
    local = local if local is not None else _sl_pre_alloc(cfg, pre, seq_lens.device)
    if pre.get("pf"):
        span = pre.get("span") or max(1, min(W - 1, capl) if W else capl)
        ctas = pre.get("ctas") or max(1, min(SMS, triton.cdiv(B * span, SL_PF_THREADS)))
        st = stamps if stamps is not None else local["stamps"]
        mod.attn_sl_l2pf(seq_lens, pt, kc, vc, st, cfg["num_kv_heads"], page, span, W, capl, ctas,
                         int(pre.get("anchor", 0)), int(pre.get("hold", 0)), int(bool(pre.get("pref", False))))
    warm = pre.get("warm")
    if warm and p is not None and p.get("SL"):
        HKV, D = cfg["num_kv_heads"], cfg["head_dim"]
        dev = seq_lens.device
        wsrc = local["wsrc"]   # the dummy query row (as the rehearsal's: stores off)
        sl = seq_lens[:1] if warm == "one" else seq_lens
        bufs = bufs or {}
        freq = bufs.get("freq") if cfg["rope_theta"] == globals().get("ROPE_THETA") and D == 64 else None
        if freq is None:
            freq = _inv_freq(cfg["rope_theta"], D, dev) if cfg["rope_theta"] else wsrc.new_empty((0,), dtype=torch.float32)
        cnt = bufs.get("counters")
        if cnt is None:
            cnt = _counters(1 << 16, dev)
        mod.attn_sl(wsrc, wsrc.view(-1), sl, pt, kc, vc, data["k_scale"], data["v_scale"], data["cache_loc"], freq,
                    wsrc, local["stamps"], L, HKV, page, p["NS"], p["CHUNK"],
                    p["CAPL"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, W, p["KIND"], p["TPW"],
                    (p["MODE"] & ~(SLM_PROBE | SLM_TRIG_WAIT)) | SLM_WARM | SLM_ONLYWARM, cnt, B1_ERR_OFF,
                    B1_TIMEOUT_NS)


def _attn_pre_fork(data, cfg, state):
    """The layer's hook ahead of the qkv projection: this shape's pre-kernels on state["side_stream"] (forked from the
    current stream; the layer's later router fork / join covers the side stream). Shapes only decide (no data-derived
    state is kept); the kernels write nothing the layer reads."""
    if not SL_PRE or not torch.cuda.is_available():
        return
    if not (SL_PATH and _sl_shape_ok(cfg)):
        return
    key = (cfg["batch"], cfg["q_len"], bool(cfg["window"]))
    p = _sl_route(cfg, data["page_table"].shape[1])
    pre = _SL_PRE_FORCE[key] if key in _SL_PRE_FORCE else (_SL_PRE_PICKS[key] if key in _SL_PRE_PICKS
                                                           else _sl_pre_pick(cfg, p))
    if not pre or not (pre.get("pf") or (pre.get("warm") and p is not None and p.get("SL"))):
        return   # nothing to launch (the warm-only launch exists for attn_sl routes only): no fork
    # Capture rules (lab73 cd32077cbdb3412d broke a capture): no attribute call or allocation on the side stream inside
    # a capture. The kernels' attributes are set once by an eager call (a capture before any eager call of a class
    # with pre-kernels simply runs without them); the call-local tensors come from the current stream; the side stream
    # is forked from the current (capturing) stream first and joined by the layer's router join (or by the labs'
    # prefix calls through _SL_PRE_LAST).
    dev = data["seq_lens"].device
    if dev not in _SL_PRE_READY:
        if torch.cuda.is_current_stream_capturing():
            return
        _attn_module().attn_sl_pre_setup()
        _SL_PRE_READY.add(dev)
    local = _sl_pre_alloc(cfg, pre, dev)
    side = state["side_stream"]
    side.wait_stream(torch.cuda.current_stream())
    _SL_PRE_LAST["forked"] = True
    with torch.cuda.stream(side):
        _sl_pre_launch(data, cfg, p, pre, _SL_PRE_STAMPS.get(key), state.get("attn"), local)


def _plan_v48(cfg, max_pages):
    """Launch configuration from shapes only (measured on H200).

    Three loop modes: Triton's pipeliner (U=0, RING=0), an unrolled multi-buffer loop over
    packed int32 tiles (U>0; mma.sync shapes only), and a register ring of page-table rows
    (RING>0). Occupancy hides the gather latency, so register caps matter. v31: from BIG_B requests up,
    the PICK_* kernels / overrides (everything below routes as v30). v34 / v35: first the T <= 8 / sliding path where
    its class takes it (_b1_route), then v31c's routes."""
    p = _sl_route(cfg, max_pages)  # v38: the sliding-window path first
    if p is not None:
        return _b1f_apply(cfg, max_pages, _x_apply(cfg, _pnew_apply(cfg, _v20_apply(cfg, max_pages, p))))   # v45-v48
    p = _b1_route(cfg, max_pages)
    if p is not None:
        return _x_apply(cfg, _v20_apply(cfg, max_pages, p))   # v45, v47
    B, L = cfg["batch"], cfg["q_len"]
    HKV, page, window = cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    max_len = max_pages * page
    span = min(max_len, window) if window else max_len
    heads = B * HKV  # (request, KV head) pairs
    big = B >= BIG_B
    p = dict(HPP=1, GS=32, U=0, RING=0, PF=1, BLOCK_N=64, num_warps=4, num_stages=3)
    # num_stages=5 is the first depth at which Triton's pipeliner multi-buffers these
    # gathers (async_wait num=3); below that every tile waits a full round trip.
    if L == 1 and heads <= 4:
        # Few long rows of work: one KV head per program, ~2 programs per SM.
        if window:
            ns = min(max(1, 32 // heads), triton.cdiv(span, 128))
            p.update(U=2, num_stages=1)
        else:
            ns = min(max(1, 2 * SMS // heads), triton.cdiv(span, 256))
            p.update(BLOCK_N=128, num_stages=5)
    elif CUDA_FULL and L == 1 and not window and heads > 4 and _cuda_ok(cfg):
        # Large-batch full decode layers: the CUDA per-warp-stream kernel (CTA = request x KV-head
        # pair x slice; 4 warps each stream their own 32-token tiles through a 3-stage cp.async ring,
        # 2 CTAs per SM) for the cached keys, then the Triton new-token + merge kernel. Measured on
        # H200: 3.3-3.7 TB/s vs Triton's 2.9-3.2. About 256 CTAs (two per SM).
        npairs = heads // 2
        ns = max(1, min(triton.cdiv(256, npairs), triton.cdiv(span, 256)))
        if big and PICK_DEC is not None:   # v31b: attn_dec3 (2 CTAs / SM, the same grid)
            return dict(CUDA=True, NS=ns, CODE=PICK_DEC)
        return dict(CUDA=True, NS=ns, DEPTH=13)
    elif CUDA_FULL and L == 8 and not window and heads > 4 and _cuda_ok(cfg):
        # Large-batch full verify layers: the CUDA wgmma kernel (CTA = request x KV-head pair x slice,
        # one warpgroup per head: E4M3 wgmma for QK^T from the swizzled cp.async ring, E4M3 wgmma for
        # PV with P rounded to E4M3 as FA3 does, V transposed in shared memory), then the Triton
        # new-token + merge kernel. About 256 CTAs (two per SM). DEPTH 24 = v21's f16-PV kernel.
        npairs = heads // 2
        if big and _v20_route(cfg):   # v44: attn_ver20 (2014)
            return dict(CUDA=True, NS=_ws_ns(npairs, span, 2), CODE=PICK_VER20)
        if big and PICK_VER is not None:   # v31b: attn_ver9 (pipelined v30 kernel)
            return dict(CUDA=True, NS=_ws_ns(npairs, span, _code_minb(PICK_VER)), CODE=PICK_VER)
        ns = max(1, min(triton.cdiv(256, npairs), triton.cdiv(span, 256)))
        return dict(CUDA=True, NS=ns, DEPTH=34)   # v29: attn_ver8_kernel (FP8 P@V), 4 stages, strict max
    elif L == 1:
        # Both KV heads of a request per program (one 128-byte row per token).
        p.update(HPP=2) if HKV % 2 == 0 else None
        npairs = heads // p["HPP"]
        if window:
            ns = min(max(1, 256 // npairs), triton.cdiv(span, 128))
        else:
            ns = min(triton.cdiv(256, npairs), triton.cdiv(span, 512))
            p.update(BLOCK_N=128, num_stages=5)
    elif window:
        ns = min(max(1, 128 // heads), triton.cdiv(span, 256))
        p.update(num_stages=5, maxnreg=128)
    elif heads <= 4:
        ns = min(max(1, 2 * SMS // heads), triton.cdiv(span, 256))
        p.update(num_stages=5, maxnreg=128)
    else:
        ns = min(triton.cdiv(512, heads), triton.cdiv(span, 256))
        p.update(num_stages=5, maxnreg=128)
    ns = max(1, ns)
    p.update(NS=ns, FUSE_NEW=ns <= 2)
    # Merge groups: one level up to 32 slots, else about sqrt(slots) per group so the group
    # mergers and the final merger each read about the same amount.
    nslot = ns if p["FUSE_NEW"] else ns + 1
    p["GS"] = nslot if nslot <= 32 else math.isqrt(nslot - 1) + 1
    return p


# ---- v49: standalone picks on top of v48's plan (make_v49board.py). The lean-post sl_ver for v1s needs no plan change
# (attn_sl selects it from v1s's own plan: kind 50, q_len 8, 16 slices, the MBAR merge, no rehearsal).
# _B1N_PICKS: the b1 merger count per class, applied only in the scored geometry (page 1, 2 KV heads, 16 query heads,
# head_dim 64, kv_scale 1) and only where v48 planned the matching non-cluster b1 route; the plan is re-made by
# _b1_plan with v48's own kind / chunk / npre / unroll and kept only if it is legal with exactly that nm and the same
# slices (else v48's plan stands). d32s: nm 1 (bench_v51 alone 13.22 vs 13.95 us).
_B1N_PICKS = {(32, 1, True): {'kind': 0, 'nm': 1}}


def _v49_env(cfg):
    return (cfg["page_size"] == 1 and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16 and cfg["head_dim"] == 64
            and float(cfg.get("kv_scale", 1.0)) == 1.0)


def _v49_apply(cfg, max_pages, p):
    pk = _B1N_PICKS.get((cfg["batch"], cfg["q_len"], bool(cfg["window"])))
    if (pk is None or p is None or not _v49_env(cfg) or not p.get("B1") or p.get("SLB1") or p.get("V34")
            or p.get("KIND") != pk["kind"] or p["MODE"] & B1M_CLUSTER or p["NM"] == pk["nm"]):
        return p
    q = _b1_plan(cfg, max_pages, kind=p["KIND"], chunk=p["CHUNK"], nm=pk["nm"], npre=p["NPRE"],
                 unroll=bool(p["MODE"] & B1M_UNROLL))
    if q is None or q["NM"] != pk["nm"] or q["NS"] != p["NS"] or q["CHUNK"] != p["CHUNK"] or q["MODE"] & B1M_CLUSTER:
        return p
    return dict(p, NM=q["NM"])


def _plan_v49(cfg, max_pages):
    """v49: v48's plan (_plan_v48) with the standalone b1 merger picks (_v49_apply)."""
    return _v49_apply(cfg, max_pages, _plan_v48(cfg, max_pages))


# ---- v50: standalone picks on top of v49's plan (.t3/scratch/attndeep-tools/make_v50board.py), scored geometry only
# (_v49_env: page 1, 2 KV heads, 16 query heads, head_dim 64, kv_scale 1).
# _V50_DL: decode-full classes routed to dl_kernel (bench_v60 k7) where v49 planned attn_dec (DEPTH 13); same NS.
# _V50_SL: d1s on sl kind 42 cl 16 mbar trig rt pre (bench_v59 k42), resolved as sw_hook._sw_resolve's sl branch.
# _V50_MERGE: the Triton merge's (BLOCK_M, SB, num_warps) per class (bench_v59 m1684 at d16f).
_V50_DL = {(16, 1, False), (32, 1, False)}
_V50_SL = {(1, 1, True): {'kind': 42, 'cl': 16, 'mbar': True, 'trig': True, 'rt': True, 'pre': True}}
_V50_MERGE = {(16, 1, False): (16, 8, 4)}


def _v50_sl(cfg, max_pages, pk):
    kind = pk["kind"]
    reg = kind in SL_REG
    if not _sl_shape_ok(cfg) or (reg and not pk.get("mbar", True)):
        return None
    p = _sl_plan(cfg, max_pages, kind=kind, cl=pk["cl"], warm=False, trig_wait=bool(pk.get("trig")) and not reg,
                 mbar=bool(pk.get("mbar", True)))
    if p is None:
        return None
    mode = p["MODE"]
    if reg and pk.get("trig"):
        mode |= SLM_TRIG_WAIT
    if pk.get("rt"):
        if kind not in (40, 42, 50):
            return None
        mode |= SLM_X_RT
    if pk.get("pre"):
        if kind not in (40, 42) or (_sl_smem(kind, p["TPW"]) + 127) // 128 * 128 + 2176 > SL_SMEM_MAX:
            return None
        mode |= SLM_X_PRE
    return dict(p, MODE=mode)


def _v50_apply(cfg, max_pages, p):
    key = (cfg["batch"], cfg["q_len"], bool(cfg["window"]))
    if p is None or not _v49_env(cfg):
        return p
    if key in _V50_SL and p.get("SL") and not p.get("SLB1"):
        q = _v50_sl(cfg, max_pages, _V50_SL[key])
        if q is not None:
            p = q
    if (key in _V50_DL and p.get("CUDA") and p.get("CODE") is None and p.get("DEPTH") == 13 and cfg["q_len"] == 1
            and not cfg["window"]):
        p = dict(p, DL=True)
    if key in _V50_MERGE and p.get("CUDA") and not (p.get("CODE") is not None and _code_fused(p["CODE"])):
        p = dict(p, SWM=_V50_MERGE[key])
    return p


def plan(cfg, max_pages):
    """v50: v49's plan (_plan_v49) with the picks of _v50_apply."""
    return _v50_apply(cfg, max_pages, _plan_v49(cfg, max_pages))


def run(data, p):
    _slr = _sl_run(data, p)  # v38
    if _slr is not None:
        return _slr
    if p.get("V34"):   # v35b: v34b_mix's own T <= 8 kernels
        return _run_b1_34(data, p)
    if p.get("B1"):
        return _run_b1(data, p)
    if p.get("CUDA"):
        return _run_cuda(data, p)
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    G = HQ // HKV
    R = L * G
    qkv = data["qkv"].view(B * L, -1)
    device = qkv.device
    rope = bool(cfg["rope_theta"])
    page_table = data["page_table"]
    hpp, ns, fuse, gs = p["HPP"], p["NS"], p["FUSE_NEW"], p["GS"]
    npairs = B * HKV // hpp
    nslot = ns if fuse else ns + 1
    ng = triton.cdiv(nslot, gs)
    BLOCK_M = max(p.get("BLOCK_M", 16), _next_pow2(hpp * R))
    u = p["U"] if (BLOCK_M < 64 or p.get("WG_UNROLL")) else 0  # packed loop: mma.sync tiles unless asked
    if nslot > 1:
        o_part = torch.empty((B, HKV, nslot, R, D), dtype=torch.float32, device=device)
        m_part = torch.empty((B, HKV, nslot, R), dtype=torch.float32, device=device)
        l_part = torch.empty((B, HKV, nslot, R), dtype=torch.float32, device=device)
    else:
        o_part = m_part = l_part = qkv
    if ng > 1:
        o2 = torch.empty((B, HKV, ng, R, D), dtype=torch.float32, device=device)
        m2 = torch.empty((B, HKV, ng, R), dtype=torch.float32, device=device)
        l2 = torch.empty((B, HKV, ng, R), dtype=torch.float32, device=device)
    else:
        o2 = m2 = l2 = o_part
    cnt = _counters(npairs * (ng + 1), device)
    freq = _inv_freq(cfg["rope_theta"], D, device) if rope else data["k_scale"]
    out = torch.empty((B * L, HQ * D), dtype=torch.bfloat16, device=device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    # Merge tile [SB, BLOCK_M, D] fp32: about 32 values per thread, so the merge never sets
    # the kernel's register count (occupancy is what hides the gather latency).
    sb = max(1, (32 * 32 * p["num_warps"]) // (BLOCK_M * D))
    _attn_fused[(nslot, npairs)](
        qkv, data["seq_lens"], data["cache_loc"], page_table, data["k_cache"], data["v_cache"],
        data["k_cache"].view(torch.int32), data["v_cache"].view(torch.int32), data["k_scale"], data["v_scale"], freq, o_part, m_part, l_part, o2, m2, l2, cnt, out,
        qkv.stride(0), page_table.stride(0), scale_log2, ns, gs,
        HQ=HQ, HKV=HKV, L=L, G=G, HPP=hpp, D=D, PAGE=page, WINDOW=cfg["window"], ROPE=rope,
        FUSE_NEW=fuse, DIRECT=nslot == 1, U=u, RING=p.get("RING", 0), PF=p.get("PF", 1), BLOCK_M=BLOCK_M, BLOCK_N=p["BLOCK_N"],
        BLOCK_NEW=16, SB=sb, EPS=RMS_EPS, INTERP=_INTERP, GPF=bool(p.get("GPF", False)),
        num_warps=p["num_warps"], num_stages=p["num_stages"] if (u > 0 or p["U"] == 0) else 3,
        **({"maxnreg": p["maxnreg"]} if p.get("maxnreg") else {}), **_pdl_kw(),
    )
    return out.view(B, L, HQ * D)


def kernel_fn(data: Inputs) -> torch.Tensor:
    return run(data, plan(data["config"], data["page_table"].shape[1]))
